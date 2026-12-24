#pragma once

#include <GigaLearnCPP/Learner.h>
#include <GigaLearnCPP/SkillTrackerConfig.h>
#include <GigaLearnCPP/Util/InferUnit.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>

#include <torch/script.h>
#include <torch/torch.h>

#include "CarnageAction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Carnage::Eval {
	inline constexpr float kNextoAnchorElo = 1500.0f;
	inline constexpr int kNextoNumEntities1v1 = 37; // 2 players + 1 ball + 34 boost pads
	inline constexpr int kNextoQueryDim = 32;
	inline constexpr int kNextoKVDim = 24;
	inline constexpr int kNextoNumActions = 90;

	namespace nexto_detail {
		// Exact feature indices from NectoFamily/nexto/nexto_obs.py
		inline constexpr int IS_SELF = 0;
		inline constexpr int IS_MATE = 1;
		inline constexpr int IS_OPP = 2;
		inline constexpr int IS_BALL = 3;
		inline constexpr int IS_BOOST = 4;
		inline constexpr int POS = 5;
		inline constexpr int LIN_VEL = 8;
		inline constexpr int FW = 11;
		inline constexpr int UP = 14;
		inline constexpr int ANG_VEL = 17;
		inline constexpr int BOOST = 20;
		inline constexpr int DEMO = 21;
		inline constexpr int ON_GROUND = 22;
		inline constexpr int HAS_FLIP = 23;
		inline constexpr int ACTIONS = 24;

		inline constexpr float kPosNorm = 2300.0f;
		inline constexpr float kVelNorm = 2300.0f;
		inline constexpr float kAngVelNorm = 5.5f;

		inline RocketSim::CarControls ToCarControls(const RLGC::Action& act) {
			RocketSim::CarControls c = {};
			c.throttle = act.throttle;
			c.steer = act.steer;
			c.pitch = act.pitch;
			c.yaw = act.yaw;
			c.roll = act.roll;
			c.boost = act.boost;
			c.jump = act.jump;
			c.handbrake = act.handbrake;
			return c;
		}

		inline std::array<RLGC::Action, kNextoNumActions> BuildNextoActionTable() {
			std::array<RLGC::Action, kNextoNumActions> table{};
			size_t idx = 0;
			// Ground (matches agent.py:make_lookup_table)
			for (int t : { -1, 0, 1 }) {
				for (int s : { -1, 0, 1 }) {
					for (int b : { 0, 1 }) {
						for (int h : { 0, 1 }) {
							if (b == 1 && t != 1)
								continue;
							RLGC::Action a = {};
							a.throttle = static_cast<float>(t != 0 ? t : b);
							a.steer = static_cast<float>(s);
							a.pitch = 0.f;
							a.yaw = static_cast<float>(s);
							a.roll = 0.f;
							a.jump = 0.f;
							a.boost = static_cast<float>(b);
							a.handbrake = static_cast<float>(h);
							table[idx++] = a;
						}
					}
				}
			}
			// Aerial
			for (int p : { -1, 0, 1 }) {
				for (int y : { -1, 0, 1 }) {
					for (int r : { -1, 0, 1 }) {
						for (int j : { 0, 1 }) {
							for (int b : { 0, 1 }) {
								if (j == 1 && y != 0)
									continue;
								if (p == 0 && r == 0 && j == 0)
									continue;
								const int h = (j == 1 && (p != 0 || y != 0 || r != 0)) ? 1 : 0;
								RLGC::Action a = {};
								a.throttle = static_cast<float>(b);
								a.steer = static_cast<float>(y);
								a.pitch = static_cast<float>(p);
								a.yaw = static_cast<float>(y);
								a.roll = static_cast<float>(r);
								a.jump = static_cast<float>(j);
								a.boost = static_cast<float>(b);
								a.handbrake = static_cast<float>(h);
								table[idx++] = a;
							}
						}
					}
				}
			}
			RG_ASSERT(idx == kNextoNumActions);
			return table;
		}

		inline const std::array<RLGC::Action, kNextoNumActions>& GetNextoActionTable() {
			static const auto kTable = BuildNextoActionTable();
			return kTable;
		}

		/**
		 * Bit-exact C++ port of NextoObsBuilder (nexto_obs.py) for a single 1v1 player perspective.
		 * Writes q[32], kv[37*24], and mask[37] (all 0.0f for 1v1) into caller-owned buffers.
		 */
		inline void BuildNextoObs1v1(
			const RLGC::GameState& state,
			int selfIdx,
			const RLGC::Action& prevAction,
			float* outQ,
			float* outKV,
			float* outMask
		) {
			std::fill_n(outQ, kNextoQueryDim, 0.f);
			std::fill_n(outKV, kNextoNumEntities1v1 * kNextoKVDim, 0.f);
			std::fill_n(outMask, kNextoNumEntities1v1, 0.f);

			const int nPlayers = static_cast<int>(state.players.size());
			RG_ASSERT(nPlayers == 2 && selfIdx >= 0 && selfIdx < 2);
			const int selBall = 2;
			const int selBoosts = 3;
			const bool inv = (state.players[selfIdx].team == Team::ORANGE);

			auto row = [&](int entityIdx) -> float* {
				return outKV + entityIdx * kNextoKVDim;
			};

			// Ball (entity 2)
			{
				float* b = row(selBall);
				b[IS_BALL] = 1.f;
				b[POS + 0] = state.ball.pos.x;
				b[POS + 1] = state.ball.pos.y;
				b[POS + 2] = state.ball.pos.z;
				b[LIN_VEL + 0] = state.ball.vel.x;
				b[LIN_VEL + 1] = state.ball.vel.y;
				b[LIN_VEL + 2] = state.ball.vel.z;
				b[ANG_VEL + 0] = state.ball.angVel.x;
				b[ANG_VEL + 1] = state.ball.angVel.y;
				b[ANG_VEL + 2] = state.ball.angVel.z;
			}

			// Boost pads (entities 3..36; CommonValues::BOOST_LOCATIONS matches nexto_obs.py order & heights)
			for (int i = 0; i < RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
				float* bp = row(selBoosts + i);
				const Vec& loc = RLGC::CommonValues::BOOST_LOCATIONS[i];
				const bool isBig = (loc.z > 72.f);
				bp[IS_BOOST] = 1.f;
				bp[POS + 0] = loc.x;
				bp[POS + 1] = loc.y;
				bp[POS + 2] = loc.z;
				bp[BOOST] = isBig ? 1.0f : 0.12f;
				bp[DEMO] = state.boostPads[i] ? 1.0f : 0.0f;
			}

			// Players (entities 0, 1)
			for (int i = 0; i < 2; i++) {
				const auto& p = state.players[i];
				float* pr = row(i);
				const bool isBlue = (p.team == Team::BLUE);
				pr[IS_SELF] = (i == selfIdx) ? 1.f : 0.f;
				pr[IS_MATE] = isBlue ? 1.f : 0.f;
				pr[IS_OPP] = isBlue ? 0.f : 1.f;
				pr[POS + 0] = p.pos.x;
				pr[POS + 1] = p.pos.y;
				pr[POS + 2] = p.pos.z;
				pr[LIN_VEL + 0] = p.vel.x;
				pr[LIN_VEL + 1] = p.vel.y;
				pr[LIN_VEL + 2] = p.vel.z;
				pr[FW + 0] = p.rotMat.forward.x;
				pr[FW + 1] = p.rotMat.forward.y;
				pr[FW + 2] = p.rotMat.forward.z;
				pr[UP + 0] = p.rotMat.up.x;
				pr[UP + 1] = p.rotMat.up.y;
				pr[UP + 2] = p.rotMat.up.z;
				pr[ANG_VEL + 0] = p.angVel.x;
				pr[ANG_VEL + 1] = p.angVel.y;
				pr[ANG_VEL + 2] = p.angVel.z;
				pr[BOOST] = p.boost / 100.f;
				pr[DEMO] = p.isDemoed ? 1.f : 0.f;
				pr[ON_GROUND] = p.isOnGround ? 1.f : 0.f;
				pr[HAS_FLIP] = p.HasFlipOrJump() ? 1.f : 0.f;
			}

			// Team inversion (matches nexto_obs.py:319-322) + normalization (line 324)
			for (int e = 0; e < kNextoNumEntities1v1; e++) {
				float* r = row(e);
				if (inv) {
					for (int base : { POS, LIN_VEL, FW, UP, ANG_VEL }) {
						r[base + 0] = -r[base + 0];
						r[base + 1] = -r[base + 1];
					}
					std::swap(r[IS_MATE], r[IS_OPP]);
				}
				for (int k = 0; k < 3; k++) {
					r[POS + k] /= kPosNorm;
					r[LIN_VEL + k] /= kVelNorm;
					r[ANG_VEL + k] /= kAngVelNorm;
				}
			}

			// Query vector = self entity (24) + previous action (8)
			const float* selfRow = row(selfIdx);
			std::copy_n(selfRow, kNextoKVDim, outQ);
			for (int k = 0; k < 8; k++)
				outQ[ACTIONS + k] = prevAction[k];

			// convert_to_relative (matches nexto_obs.py:244-258)
			const float qPosX = outQ[POS + 0];
			const float qPosY = outQ[POS + 1];
			const float qPosZ = outQ[POS + 2];
			const float theta = std::atan2(outQ[FW + 0], outQ[FW + 1]);
			const float ct = std::cos(theta);
			const float st = std::sin(theta);

			for (int e = 0; e < kNextoNumEntities1v1; e++) {
				float* r = row(e);
				r[POS + 0] -= qPosX;
				r[POS + 1] -= qPosY;
				r[POS + 2] -= qPosZ;
				for (int base : { POS, LIN_VEL, FW, UP, ANG_VEL }) {
					const float xs = r[base + 0];
					const float ys = r[base + 1];
					r[base + 0] = ct * xs - st * ys;
					r[base + 1] = st * xs + ct * ys;
				}
			}
		}

		inline float SolveSingleAnchorMle(
			const std::vector<float>& outcomes,
			float anchorRating,
			float prevRating,
			float priorWeight = 0.5f,
			int maxIter = 60
		) {
			if (outcomes.empty())
				return prevRating;
			float low = 0.0f;
			float high = std::min(3000.0f, anchorRating + 600.0f);
			auto gradAt = [&](float r) -> double {
				double g = static_cast<double>(priorWeight) * static_cast<double>(prevRating - r) / 400.0;
				const double diff = std::clamp(static_cast<double>(anchorRating - r) / 400.0, -10.0, 10.0);
				const double expected = 1.0 / (std::pow(10.0, diff) + 1.0);
				for (float s : outcomes)
					g += static_cast<double>(s) - expected;
				return g;
			};
			for (int iter = 0; iter < maxIter; iter++) {
				const float mid = 0.5f * (low + high);
				if (gradAt(mid) > 0.0)
					low = mid;
				else
					high = mid;
			}
			return std::clamp(0.5f * (low + high), 0.0f, 3000.0f);
		}
	}

	inline std::filesystem::path ResolveNextoModelPath(const std::filesystem::path& configured) {
		std::error_code ec;
		if (!configured.empty() && std::filesystem::exists(configured, ec))
			return std::filesystem::weakly_canonical(configured, ec);

		const std::vector<std::filesystem::path> candidates = {
			"nexto-model.pt",
			"assets/nexto-model.pt",
			"../assets/nexto-model.pt",
			"../../assets/nexto-model.pt",
			"botpack/NectoFamily/nexto/nexto-model.pt",
			"../botpack/NectoFamily/nexto/nexto-model.pt",
			"E:/New folder/RL BOT/botpack/NectoFamily/nexto/nexto-model.pt",
		};
		for (const auto& path : candidates) {
			if (std::filesystem::exists(path, ec))
				return std::filesystem::weakly_canonical(path, ec);
		}
		return {};
	}

	struct NextoAnchorConfig {
		std::filesystem::path modelPath;
		float anchorElo = kNextoAnchorElo;
		int numArenas = 100;
		float matchSeconds = 300.f;
		int tickSkip = 8;
		int actionDelay = 7;
		bool useGPU = false;
	};

	class NextoAnchorEvaluator {
		NextoAnchorConfig cfg;
		torch::jit::script::Module nextoModel;
		torch::Device device;
		bool loaded = false;

	public:
		explicit NextoAnchorEvaluator(const NextoAnchorConfig& config)
			: cfg(config), device(config.useGPU && torch::cuda::is_available() ? torch::kCUDA : torch::kCPU) {
			const auto resolved = ResolveNextoModelPath(cfg.modelPath);
			if (resolved.empty()) {
				RG_LOG("[NextoAnchor] nexto-model.pt not found; falling back to self-play anchor snapshots.");
				return;
			}
			try {
				nextoModel = torch::jit::load(resolved.string(), device);
				nextoModel.eval();
				cfg.modelPath = resolved;
				loaded = true;
				RG_LOG("[NextoAnchor] Loaded Nexto (" << resolved.string()
					<< ") on " << (device.is_cuda() ? "CUDA" : "CPU")
					<< " | pinned anchor Elo = " << cfg.anchorElo);
			} catch (const std::exception& e) {
				RG_LOG("[NextoAnchor] Failed loading " << resolved.string() << ": " << e.what());
			}
		}

		bool IsLoaded() const { return loaded; }

		GGL::ExternalSkillEvalResult Evaluate(
			const GGL::PartialModelConfig& policyConfig,
			const GGL::ExternalSkillEvalRequest& req
		) {
			GGL::ExternalSkillEvalResult res;
			if (!loaded)
				return res;

			const int numArenas = std::max(1, cfg.numArenas);
			const int tickSkip = std::max(1, req.tickSkip > 0 ? req.tickSkip : cfg.tickSkip);
			const int actionDelay = std::clamp(req.actionDelay > 0 ? req.actionDelay : cfg.actionDelay, 1, tickSkip);
			const int totalTicks = std::max(tickSkip, static_cast<int>(std::lround(cfg.matchSeconds * 120.f)));
			const auto& nextoActions = nexto_detail::GetNextoActionTable();

			// Build Carnage policy unit from exported eval folder (loads both POLICY.lt and RUNNING_STATS.json)
			auto obsBuilder = std::make_unique<RLGC::DefaultObsPadded>(3);
			auto actionParser = std::make_unique<RLGC::CarnageAction>();
			std::unique_ptr<GGL::InferUnit> carnageUnit;
			try {
				carnageUnit = std::make_unique<GGL::InferUnit>(
					obsBuilder.get(),
					165,
					actionParser.get(),
					GGL::PartialModelConfig{},
					policyConfig,
					req.currentPolicyFolder,
					device.is_cuda()
				);
			} catch (const std::exception& e) {
				RG_LOG("[NextoAnchor] Failed loading Carnage policy for eval: " << e.what());
				return res;
			}

			struct EvalArena {
				Arena* arena = nullptr;
				Car* cars[2] = { nullptr, nullptr };
				RLGC::GameState gs;
				RLGC::GameState prevGs;
				bool hasPrev = false;
				int carnageIdx = 0;
				int nextoIdx = 1;
				RLGC::Action carnageQueued{};
				RLGC::Action carnageActive{};
				RLGC::Action nextoActive{};
				std::vector<RLGC::Action> stepActions{ 2 };
				int carnageGoals = 0;
				int nextoGoals = 0;
			};

			RLGC::FuzzedKickoffState kickoff;
			std::vector<EvalArena> arenas(numArenas);
			for (int i = 0; i < numArenas; i++) {
				auto& a = arenas[i];
				a.arena = Arena::Create(GameMode::SOCCAR);
				a.cars[0] = a.arena->AddCar(Team::BLUE);
				a.cars[1] = a.arena->AddCar(Team::ORANGE);
				a.carnageIdx = (i & 1);
				a.nextoIdx = 1 - a.carnageIdx;
				kickoff.ResetArena(a.arena);
				a.gs.UpdateFromArena(a.arena, a.stepActions, nullptr);
			}

			// Preallocated batched Nexto input buffers
			torch::Tensor cpuQ = torch::empty({ numArenas, 1, kNextoQueryDim }, torch::kFloat32);
			torch::Tensor cpuKV = torch::empty({ numArenas, kNextoNumEntities1v1, kNextoKVDim }, torch::kFloat32);
			torch::Tensor cpuMask = torch::zeros({ numArenas, kNextoNumEntities1v1 }, torch::kFloat32);

			std::vector<RLGC::Player> carnagePlayers(numArenas);
			std::vector<RLGC::GameState> carnageStates(numArenas);

			c10::InferenceMode noGrad(true);
			int ticksSinceDecision = 0;
			for (int t = 0; t < totalTicks; t++) {
				if (t == 0 || ticksSinceDecision >= tickSkip) {
					ticksSinceDecision = 0;
					float* qBase = cpuQ.data_ptr<float>();
					float* kvBase = cpuKV.data_ptr<float>();
					float* mBase = cpuMask.data_ptr<float>();

					for (int i = 0; i < numArenas; i++) {
						auto& a = arenas[i];
						carnagePlayers[i] = a.gs.players[a.carnageIdx];
						carnageStates[i] = a.gs;
						nexto_detail::BuildNextoObs1v1(
							a.gs,
							a.nextoIdx,
							a.nextoActive,
							qBase + static_cast<size_t>(i) * kNextoQueryDim,
							kvBase + static_cast<size_t>(i) * kNextoNumEntities1v1 * kNextoKVDim,
							mBase + static_cast<size_t>(i) * kNextoNumEntities1v1
						);
					}

					const auto cActs = carnageUnit->BatchInferActions(carnagePlayers, carnageStates, true, 1.0f);
					std::vector<torch::jit::IValue> inputs;
					inputs.emplace_back(c10::ivalue::Tuple::create({
						cpuQ.to(device),
						cpuKV.to(device),
						cpuMask.to(device)
					}));
					auto outTuple = nextoModel.forward(inputs).toTuple();
					torch::Tensor nextoIdxTensor = outTuple->elements()[0].toTensor().argmax(-1).to(torch::kCPU);
					const int64_t* nIdxPtr = nextoIdxTensor.const_data_ptr<int64_t>();

					for (int i = 0; i < numArenas; i++) {
						auto& a = arenas[i];
						a.carnageQueued = cActs[i];
						const int64_t chosen = std::clamp<int64_t>(nIdxPtr[i], 0, kNextoNumActions - 1);
						a.nextoActive = nextoActions[static_cast<size_t>(chosen)];
					}
				}

				const bool applyCarnageQueued = (t == 0) || (ticksSinceDecision >= (actionDelay - 1));
				for (int i = 0; i < numArenas; i++) {
					auto& a = arenas[i];
					if (applyCarnageQueued)
						a.carnageActive = a.carnageQueued;
					a.stepActions[a.carnageIdx] = a.carnageActive;
					a.stepActions[a.nextoIdx] = a.nextoActive;
					a.cars[0]->controls = nexto_detail::ToCarControls(a.stepActions[0]);
					a.cars[1]->controls = nexto_detail::ToCarControls(a.stepActions[1]);
					a.prevGs = a.gs;
					a.hasPrev = true;
					a.arena->Step(1);
					a.gs.UpdateFromArena(a.arena, a.stepActions, a.hasPrev ? &a.prevGs : nullptr);

					if (a.gs.goalScored) {
						const Team conceded = RS_TEAM_FROM_Y(a.gs.ball.pos.y);
						if (conceded != a.gs.players[a.carnageIdx].team)
							a.carnageGoals++;
						else
							a.nextoGoals++;
						kickoff.ResetArena(a.arena);
						a.hasPrev = false;
						a.nextoActive = {};
						a.carnageActive = {};
						a.carnageQueued = {};
						std::fill(a.stepActions.begin(), a.stepActions.end(), RLGC::Action{});
						a.gs.UpdateFromArena(a.arena, a.stepActions, nullptr);
					}
				}
				ticksSinceDecision++;
			}

			int wins = 0, draws = 0, losses = 0, gf = 0, ga = 0;
			std::vector<float> outcomes;
			outcomes.reserve(numArenas);
			for (int i = 0; i < numArenas; i++) {
				auto& a = arenas[i];
				gf += a.carnageGoals;
				ga += a.nextoGoals;
				if (a.carnageGoals > a.nextoGoals) {
					wins++;
					outcomes.push_back(1.0f);
				} else if (a.carnageGoals < a.nextoGoals) {
					losses++;
					outcomes.push_back(0.0f);
				} else {
					draws++;
					outcomes.push_back(0.5f);
				}
				delete a.arena;
				a.arena = nullptr;
			}

			const float newElo = nexto_detail::SolveSingleAnchorMle(outcomes, cfg.anchorElo, req.currentRating);
			const float winRate = (wins + 0.5f * draws) / static_cast<float>(numArenas);
			const float goalShare = (gf + ga) > 0 ? static_cast<float>(gf) / static_cast<float>(gf + ga) : 0.5f;

			std::ostringstream ss;
			ss << "vs Nexto(" << std::fixed << std::setprecision(0) << cfg.anchorElo << "): "
				<< wins << "W-" << draws << "D-" << losses << "L "
				<< "(GF " << gf << " - GA " << ga
				<< ", WR=" << std::setprecision(1) << (winRate * 100.f) << "%)";

			res.handled = true;
			res.newRating = newElo;
			res.rankName = "NextoAnchor-1500";
			res.summaryLine = ss.str();
			res.extraMetrics.emplace_back("Rating/Nexto1500_WinRate", winRate);
			res.extraMetrics.emplace_back("Rating/Nexto1500_GoalShare", goalShare);
			return res;
		}
	};
}
