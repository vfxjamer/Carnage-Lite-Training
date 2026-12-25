#pragma once

#include <GigaLearnCPP/Learner.h>
#include <GigaLearnCPP/SkillTrackerConfig.h>
#include <GigaLearnCPP/Util/InferUnit.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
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
	inline constexpr float kNextoAnchorElo = 1102.0f; // Leaderboard #26
	inline constexpr float kRainAnchorElo = 1390.0f;  // Leaderboard #18
	inline constexpr float kKiraAnchorElo = 1402.0f;  // Leaderboard #16

	inline constexpr int kNextoNumEntities1v1 = 37; // 2 players + 1 ball + 34 boost pads
	inline constexpr int kNextoQueryDim = 32;
	inline constexpr int kNextoKVDim = 24;
	inline constexpr int kNextoNumActions = 90;
	inline constexpr int kNextoKickoffTicks = 168; // Exact 42x4 speedflip sequence from NectoFamily/nexto/bot.py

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

		/**
		 * Exact port of RainStream's AdvancedObsPadded(3) (231-dim).
		 * Preserves Rain's exact ownGoal/enemyGoal inversion quirk so POLICY.lt plays at true strength.
		 */
		class RainAdvancedObsPadded : public RLGC::ObsBuilder {
			int maxPlayersPerTeam;

			void AddPlayerToObs(RLGC::FList& obs, const RLGC::Player& player, bool inv, const PhysState& ball) {
				auto phys = RLGC::InvertPhys(player, inv);
				obs += phys.pos * RLGC::AdvancedObs::POS_COEF;
				obs += phys.rotMat.forward;
				obs += phys.rotMat.up;
				obs += phys.vel * RLGC::AdvancedObs::VEL_COEF;
				obs += phys.angVel * RLGC::AdvancedObs::ANG_VEL_COEF;
				obs += phys.rotMat.Dot(phys.angVel) * RLGC::AdvancedObs::ANG_VEL_COEF;
				obs += phys.rotMat.Dot(ball.pos - phys.pos) * RLGC::AdvancedObs::POS_COEF;
				obs += phys.rotMat.Dot(ball.vel - phys.vel) * RLGC::AdvancedObs::VEL_COEF;
				obs += player.boost / 100.0f;
				obs += player.isOnGround ? 1.0f : 0.0f;
				obs += player.HasFlipOrJump() ? 1.0f : 0.0f;
				obs += player.isDemoed ? 1.0f : 0.0f;
				obs += player.hasJumped ? 1.0f : 0.0f;
			}

		public:
			explicit RainAdvancedObsPadded(int maxPlayersPerTeam = 3)
				: maxPlayersPerTeam(maxPlayersPerTeam) {}

			RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
				RLGC::FList obs = {};
				const bool inv = (player.team == Team::ORANGE);
				const auto ball = RLGC::InvertPhys(state.ball, inv);
				const auto& pads = state.GetBoostPads(inv);
				const auto& padTimers = state.GetBoostPadTimers(inv);

				obs += ball.pos * RLGC::AdvancedObs::POS_COEF;
				obs += ball.vel * RLGC::AdvancedObs::VEL_COEF;
				obs += ball.angVel * RLGC::AdvancedObs::ANG_VEL_COEF;

				// Intentional verbatim parity with RainStream/inc/RLGymCPP/ObsBuilders/AdvancedObsPadded.cpp:46-47.
				const Vec ownGoal = inv ? RLGC::CommonValues::ORANGE_GOAL_BACK : RLGC::CommonValues::BLUE_GOAL_BACK;
				const Vec enemyGoal = inv ? RLGC::CommonValues::BLUE_GOAL_BACK : RLGC::CommonValues::ORANGE_GOAL_BACK;
				obs += (ownGoal - ball.pos) * RLGC::AdvancedObs::POS_COEF;
				obs += (enemyGoal - ball.pos) * RLGC::AdvancedObs::POS_COEF;

				for (int i = 0; i < RLGC::Action::ELEM_AMOUNT; i++)
					obs += player.prevAction[i];

				for (int i = 0; i < RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
					if (pads[i])
						obs += 1.f;
					else
						obs += 1.f / (1.f + padTimers[i]);
				}

				RLGC::FList selfObs = {};
				AddPlayerToObs(selfObs, player, inv, ball);
				obs += selfObs;
				const size_t playerObsSize = selfObs.size();

				std::vector<RLGC::FList> teammates, opponents;
				for (const auto& other : state.players) {
					if (other.carId == player.carId)
						continue;
					RLGC::FList relObs = {};
					AddPlayerToObs(relObs, other, inv, ball);
					if (other.team == player.team)
						teammates.push_back(std::move(relObs));
					else
						opponents.push_back(std::move(relObs));
				}

				while (teammates.size() > static_cast<size_t>(maxPlayersPerTeam - 1))
					teammates.pop_back();
				while (teammates.size() < static_cast<size_t>(maxPlayersPerTeam - 1))
					teammates.emplace_back(playerObsSize, 0.0f);

				while (opponents.size() > static_cast<size_t>(maxPlayersPerTeam))
					opponents.pop_back();
				while (opponents.size() < static_cast<size_t>(maxPlayersPerTeam))
					opponents.emplace_back(playerObsSize, 0.0f);

				for (const auto& t : teammates)
					obs += t;
				for (const auto& o : opponents)
					obs += o;
				return obs;
			}
		};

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

		// Exact verbatim port of NectoFamily/nexto/bot.py:21-29 (168 ticks = 1.40s at 120Hz).
		inline std::array<RLGC::Action, kNextoKickoffTicks> BuildNextoKickoffTable() {
			std::array<RLGC::Action, kNextoKickoffTicks> seq{};
			size_t idx = 0;
			auto pushRun = [&](int steps, float throttle, float steer, float pitch, float yaw, float roll, float jump, float boost) {
				RLGC::Action a = {};
				a.throttle = throttle;
				a.steer = steer;
				a.pitch = pitch;
				a.yaw = yaw;
				a.roll = roll;
				a.jump = jump;
				a.boost = boost;
				a.handbrake = 0.f;
				for (int k = 0; k < steps * 4; k++)
					seq[idx++] = a;
			};
			pushRun(11, 1.f,  0.f,  0.f,  0.f, 0.f, 0.f, 1.f);
			pushRun( 4, 1.f, -1.f,  0.f,  0.f, 0.f, 0.f, 1.f);
			pushRun( 2, 1.f,  0.f,  0.f,  0.f, 0.f, 1.f, 1.f);
			pushRun( 1, 1.f,  0.f,  0.f,  0.f, 0.f, 0.f, 1.f);
			pushRun( 1, 1.f,  0.f, -0.7f, 0.8f, 0.f, 1.f, 1.f);
			pushRun(13, 1.f,  0.f,  1.f,  0.f, 0.f, 0.f, 1.f);
			pushRun(10, 1.f,  0.f,  0.5f, 0.f, 1.f, 0.f, 0.f);
			RG_ASSERT(idx == kNextoKickoffTicks);
			return seq;
		}

		inline const std::array<RLGC::Action, kNextoKickoffTicks>& GetNextoKickoffTable() {
			static const auto kSeq = BuildNextoKickoffTable();
			return kSeq;
		}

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

			const float* selfRow = row(selfIdx);
			std::copy_n(selfRow, kNextoKVDim, outQ);
			for (int k = 0; k < 8; k++)
				outQ[ACTIONS + k] = prevAction[k];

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

		struct LadderMatchSample {
			float anchorRating = 0.f;
			float outcome = 0.5f;
		};

		inline float SolveMultiAnchorMle(
			const std::vector<LadderMatchSample>& samples,
			float prevRating,
			float priorWeight = 0.5f,
			int maxIter = 60
		) {
			if (samples.empty())
				return prevRating;

			float maxAnchor = samples[0].anchorRating;
			for (const auto& s : samples)
				maxAnchor = std::max(maxAnchor, s.anchorRating);

			float low = 0.0f;
			float high = std::min(3000.0f, maxAnchor + 600.0f);
			auto gradAt = [&](float r) -> double {
				double g = static_cast<double>(priorWeight) * static_cast<double>(prevRating - r) / 400.0;
				for (const auto& s : samples) {
					const double diff = std::clamp(static_cast<double>(s.anchorRating - r) / 400.0, -10.0, 10.0);
					const double expected = 1.0 / (std::pow(10.0, diff) + 1.0);
					g += static_cast<double>(s.outcome) - expected;
				}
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

		inline std::filesystem::path FindFirstExisting(const std::vector<std::filesystem::path>& candidates) {
			std::error_code ec;
			for (const auto& p : candidates) {
				if (!p.empty() && std::filesystem::exists(p, ec))
					return std::filesystem::weakly_canonical(p, ec);
			}
			return {};
		}

		inline bool HasGglModelDir(const std::filesystem::path& dir) {
			std::error_code ec;
			return !dir.empty()
				&& std::filesystem::is_regular_file(dir / "POLICY.lt", ec)
				&& std::filesystem::is_regular_file(dir / "SHARED_HEAD.lt", ec);
		}

		inline std::filesystem::path FindFirstModelDir(const std::vector<std::filesystem::path>& candidates) {
			std::error_code ec;
			for (const auto& dir : candidates) {
				if (HasGglModelDir(dir))
					return std::filesystem::weakly_canonical(dir, ec);
			}
			return {};
		}
	}

	inline std::filesystem::path ResolveNextoModelPath(const std::filesystem::path& configured) {
		return nexto_detail::FindFirstExisting({
			configured,
			"nexto-model.pt",
			"assets/nexto-model.pt",
			"../assets/nexto-model.pt",
			"../../assets/nexto-model.pt",
			"botpack/NectoFamily/nexto/nexto-model.pt",
			"../botpack/NectoFamily/nexto/nexto-model.pt",
			"E:/New folder/RL BOT/botpack/NectoFamily/nexto/nexto-model.pt",
		});
	}

	inline std::filesystem::path ResolveRainModelDir(const std::filesystem::path& nextoModelPath = {}) {
		std::vector<std::filesystem::path> candidates;
		if (!nextoModelPath.empty())
			candidates.push_back(nextoModelPath.parent_path() / "rain");
		candidates.push_back("assets/rain");
		candidates.push_back("../assets/rain");
		candidates.push_back("../../assets/rain");
		candidates.push_back("botpack/RainStream/rlbot/checkpoint_1v1");
		candidates.push_back("E:/New folder/RL BOT/botpack/RainStream/rlbot/checkpoint_1v1");
		return nexto_detail::FindFirstModelDir(candidates);
	}

	inline std::filesystem::path ResolveKiraModelDir(const std::filesystem::path& nextoModelPath = {}) {
		std::vector<std::filesystem::path> candidates;
		if (!nextoModelPath.empty())
			candidates.push_back(nextoModelPath.parent_path() / "kira");
		candidates.push_back("assets/kira");
		candidates.push_back("../assets/kira");
		candidates.push_back("../../assets/kira");
		candidates.push_back("botpack/Kira/rlbot");
		candidates.push_back("E:/New folder/RL BOT/botpack/Kira/rlbot");
		return nexto_detail::FindFirstModelDir(candidates);
	}

	struct NextoAnchorConfig {
		std::filesystem::path modelPath;
		float anchorElo = kNextoAnchorElo;
		int numArenas = 100;
		float matchSeconds = 300.f;
		int tickSkip = 8;
		int actionDelay = 7;
		float advanceWinRate = 0.50f;
		bool useGPU = false;
	};

	/**
	 * Progressive in-process C++ 1v1 anchor ladder (zero Python / RLBot subprocesses):
	 *   1. Nexto (1102) - TorchScript attention model (assets/nexto-model.pt)
	 *   2. Rain  (1390) - GGLBot 1v1 AdvancedObsPadded(3) + DefaultAction (assets/rain/)
	 *   3. Kira  (1402) - GGLBot AdvancedObs + DefaultAction (assets/kira/)
	 *
	 * Starts at the bottom rung, plays numArenas (100) parallel 1v1 matches, and only
	 * advances to the next rung when cleared (winRate > 0.50, or 0.50 with GF >= GA).
	 * Solves Elo via order-independent MAP-MLE across all played anchor matches.
	 */
	class NextoAnchorEvaluator {
		struct Rung {
			std::string name;
			float anchorElo = 0.f;
			int tickSkip = 8;
			int actionDelay = 7;
			bool isNexto = false;
			torch::jit::script::Module nextoModel;
			std::unique_ptr<RLGC::ObsBuilder> obsBuilder;
			std::unique_ptr<RLGC::ActionParser> actionParser;
			std::unique_ptr<GGL::InferUnit> gglUnit;
		};

		NextoAnchorConfig cfg;
		torch::Device device;
		std::vector<std::unique_ptr<Rung>> rungs;

		struct RungResult {
			std::string name;
			float anchorElo = 0.f;
			int wins = 0;
			int draws = 0;
			int losses = 0;
			int gf = 0;
			int ga = 0;
			float winRate = 0.f;
			bool passed = false;
		};

		RungResult RunRungMatches(
			GGL::InferUnit& carnageUnit,
			Rung& rung,
			std::vector<nexto_detail::LadderMatchSample>& allSamples
		) {
			const int numArenas = std::max(1, cfg.numArenas);
			const int cTickSkip = std::max(1, cfg.tickSkip);
			const int cActionDelay = std::clamp(cfg.actionDelay, 1, cTickSkip);
			const int oTickSkip = std::max(1, rung.tickSkip);
			const int oActionDelay = std::clamp(rung.actionDelay, 1, oTickSkip);
			const int totalTicks = std::max(cTickSkip, static_cast<int>(std::lround(cfg.matchSeconds * 120.f)));
			const auto& nextoActions = nexto_detail::GetNextoActionTable();
			const auto& nextoKickoff = nexto_detail::GetNextoKickoffTable();

			struct EvalArena {
				Arena* arena = nullptr;
				Car* cars[2] = { nullptr, nullptr };
				RLGC::GameState gs;
				RLGC::GameState prevGs;
				bool hasPrev = false;
				int carnageIdx = 0;
				int oppIdx = 1;
				int nextoKickoffTick = 0;
				RLGC::Action carnageQueued{};
				RLGC::Action carnageActive{};
				RLGC::Action oppQueued{};
				RLGC::Action oppActive{};
				std::vector<RLGC::Action> stepActions = std::vector<RLGC::Action>(2);
				int carnageGoals = 0;
				int oppGoals = 0;
			};

			std::vector<EvalArena> arenas(numArenas);
			for (int i = 0; i < numArenas; i++) {
				auto& a = arenas[i];
				a.arena = Arena::Create(GameMode::SOCCAR);
				a.cars[0] = a.arena->AddCar(Team::BLUE);
				a.cars[1] = a.arena->AddCar(Team::ORANGE);
				a.carnageIdx = (i & 1);
				a.oppIdx = 1 - a.carnageIdx;
				a.arena->ResetToRandomKickoff();
				a.gs.UpdateFromArena(a.arena, a.stepActions, nullptr);
			}

			torch::Tensor cpuQ, cpuKV, cpuMask;
			if (rung.isNexto) {
				cpuQ = torch::empty({ numArenas, 1, kNextoQueryDim }, torch::kFloat32);
				cpuKV = torch::empty({ numArenas, kNextoNumEntities1v1, kNextoKVDim }, torch::kFloat32);
				cpuMask = torch::zeros({ numArenas, kNextoNumEntities1v1 }, torch::kFloat32);
			}

			std::vector<RLGC::Player> carnagePlayers(numArenas), oppPlayers(numArenas);
			std::vector<RLGC::GameState> carnageStates(numArenas), oppStates(numArenas);

			c10::InferenceMode noGrad(true);
			int cTicks = 0;
			int oTicks = 0;
			for (int t = 0; t < totalTicks; t++) {
				if (t == 0 || cTicks >= cTickSkip) {
					cTicks = 0;
					for (int i = 0; i < numArenas; i++) {
						carnagePlayers[i] = arenas[i].gs.players[arenas[i].carnageIdx];
						carnageStates[i] = arenas[i].gs;
					}
					const auto cActs = carnageUnit.BatchInferActions(carnagePlayers, carnageStates, true, 1.0f);
					for (int i = 0; i < numArenas; i++)
						arenas[i].carnageQueued = cActs[i];
				}

				if (t == 0 || oTicks >= oTickSkip) {
					oTicks = 0;
					if (rung.isNexto) {
						float* qBase = cpuQ.data_ptr<float>();
						float* kvBase = cpuKV.data_ptr<float>();
						float* mBase = cpuMask.data_ptr<float>();
						for (int i = 0; i < numArenas; i++) {
							auto& a = arenas[i];
							nexto_detail::BuildNextoObs1v1(
								a.gs,
								a.oppIdx,
								a.oppActive,
								qBase + static_cast<size_t>(i) * kNextoQueryDim,
								kvBase + static_cast<size_t>(i) * kNextoNumEntities1v1 * kNextoKVDim,
								mBase + static_cast<size_t>(i) * kNextoNumEntities1v1
							);
						}
						// nexto-model.pt hardcodes CONSTANTS.c2 on CPU inside its traced graph.
						std::vector<torch::jit::IValue> inputs;
						inputs.emplace_back(c10::ivalue::Tuple::create({
							cpuQ,
							cpuKV,
							cpuMask
						}));
						auto outTuple = rung.nextoModel.forward(inputs).toTuple();
						torch::Tensor idxT = outTuple->elements()[0].toTensor().argmax(-1).contiguous();
						const int64_t* idxPtr = idxT.const_data_ptr<int64_t>();
						for (int i = 0; i < numArenas; i++) {
							const int64_t chosen = std::clamp<int64_t>(idxPtr[i], 0, kNextoNumActions - 1);
							arenas[i].oppQueued = nextoActions[static_cast<size_t>(chosen)];
						}
					} else {
						for (int i = 0; i < numArenas; i++) {
							oppPlayers[i] = arenas[i].gs.players[arenas[i].oppIdx];
							oppStates[i] = arenas[i].gs;
						}
						const auto oActs = rung.gglUnit->BatchInferActions(oppPlayers, oppStates, true, 1.0f);
						for (int i = 0; i < numArenas; i++)
							arenas[i].oppQueued = oActs[i];
					}
				}

				const bool applyC = (t == 0) || (cTicks >= (cActionDelay - 1));
				const bool applyO = (t == 0) || (oTicks >= (oActionDelay - 1));
				for (int i = 0; i < numArenas; i++) {
					auto& a = arenas[i];
					if (applyC)
						a.carnageActive = a.carnageQueued;
					if (applyO)
						a.oppActive = a.oppQueued;
					if (rung.isNexto && a.nextoKickoffTick >= 0) {
						const bool isKickoff = (std::abs(a.gs.ball.pos.x) < 1.0f)
							&& (std::abs(a.gs.ball.pos.y) < 1.0f)
							&& (a.gs.ball.vel.LengthSq() < 1.0f);
						if (isKickoff && a.nextoKickoffTick < kNextoKickoffTicks) {
							a.oppActive = nextoKickoff[static_cast<size_t>(a.nextoKickoffTick)];
							a.oppQueued = a.oppActive;
							a.nextoKickoffTick++;
						} else {
							a.nextoKickoffTick = -1;
						}
					}
					a.stepActions[a.carnageIdx] = a.carnageActive;
					a.stepActions[a.oppIdx] = a.oppActive;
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
							a.oppGoals++;
						a.arena->ResetToRandomKickoff();
						a.hasPrev = false;
						a.nextoKickoffTick = 0;
						a.carnageActive = {};
						a.carnageQueued = {};
						a.oppActive = {};
						a.oppQueued = {};
						std::fill(a.stepActions.begin(), a.stepActions.end(), RLGC::Action{});
						a.gs.UpdateFromArena(a.arena, a.stepActions, nullptr);
					}
				}
				cTicks++;
				oTicks++;
			}

			RungResult rr;
			rr.name = rung.name;
			rr.anchorElo = rung.anchorElo;
			for (int i = 0; i < numArenas; i++) {
				auto& a = arenas[i];
				rr.gf += a.carnageGoals;
				rr.ga += a.oppGoals;
				float outcome = 0.5f;
				if (a.carnageGoals > a.oppGoals) {
					rr.wins++;
					outcome = 1.0f;
				} else if (a.carnageGoals < a.oppGoals) {
					rr.losses++;
					outcome = 0.0f;
				} else {
					rr.draws++;
				}
				allSamples.push_back({ rung.anchorElo, outcome });
				delete a.arena;
				a.arena = nullptr;
			}
			rr.winRate = (rr.wins + 0.5f * rr.draws) / static_cast<float>(numArenas);
			rr.passed = (rr.winRate > cfg.advanceWinRate)
				|| (std::abs(rr.winRate - cfg.advanceWinRate) < 1e-6f && rr.gf >= rr.ga);
			return rr;
		}

	public:
		explicit NextoAnchorEvaluator(const NextoAnchorConfig& config)
			: cfg(config), device(config.useGPU && torch::cuda::is_available() ? torch::kCUDA : torch::kCPU) {
			// Rung 1: Nexto (1102)
			const auto nextoPath = ResolveNextoModelPath(cfg.modelPath);
			if (!nextoPath.empty()) {
				try {
					auto r = std::make_unique<Rung>();
					r->name = "Nexto";
					r->anchorElo = cfg.anchorElo;
					r->tickSkip = 8;
					r->actionDelay = 7; // Matches NectoFamily/nexto/bot.py:202 (ticks >= tick_skip - 1)
					r->isNexto = true;
					// Must stay on CPU: traced emb_convertor hardcodes CONSTANTS.c2 to device("cpu").
					r->nextoModel = torch::jit::load(nextoPath.string(), torch::kCPU);
					r->nextoModel.eval();
					rungs.push_back(std::move(r));
					RG_LOG("[AnchorLadder] Loaded Rung 1: Nexto (Elo " << cfg.anchorElo << ") from " << nextoPath.string());
				} catch (const std::exception& e) {
					RG_LOG("[AnchorLadder] Failed loading Nexto: " << e.what());
				}
			}

			// Rung 2: Rain 1v1 (1390)
			const auto anchorBase = nextoPath.empty() ? cfg.modelPath : nextoPath;
			const auto rainDir = ResolveRainModelDir(anchorBase);
			if (!rainDir.empty()) {
				try {
					auto r = std::make_unique<Rung>();
					r->name = "Rain";
					r->anchorElo = kRainAnchorElo;
					r->tickSkip = 6;
					r->actionDelay = 5;
					r->obsBuilder = std::make_unique<nexto_detail::RainAdvancedObsPadded>(3);
					r->actionParser = std::make_unique<RLGC::DefaultAction>();
					GGL::PartialModelConfig shCfg;
					shCfg.layerSizes = { 1280 };
					shCfg.addLayerNorm = true;
					shCfg.activationType = GGL::ModelActivationType::RELU;
					shCfg.addOutputLayer = false;
					GGL::PartialModelConfig polCfg;
					polCfg.layerSizes = { 1024, 768, 512, 256 };
					polCfg.addLayerNorm = true;
					polCfg.activationType = GGL::ModelActivationType::RELU;
					r->gglUnit = std::make_unique<GGL::InferUnit>(
						r->obsBuilder.get(), 231, r->actionParser.get(),
						shCfg, polCfg, rainDir, device.is_cuda()
					);
					rungs.push_back(std::move(r));
					RG_LOG("[AnchorLadder] Loaded Rung 2: Rain (Elo " << kRainAnchorElo << ") from " << rainDir.string());
				} catch (const std::exception& e) {
					RG_LOG("[AnchorLadder] Failed loading Rain: " << e.what());
				}
			}

			// Rung 3: Kira (1402)
			const auto kiraDir = ResolveKiraModelDir(anchorBase);
			if (!kiraDir.empty()) {
				try {
					auto r = std::make_unique<Rung>();
					r->name = "Kira";
					r->anchorElo = kKiraAnchorElo;
					r->tickSkip = 8;
					r->actionDelay = 7;
					r->obsBuilder = std::make_unique<RLGC::AdvancedObs>();
					r->actionParser = std::make_unique<RLGC::DefaultAction>();
					GGL::PartialModelConfig shCfg;
					shCfg.layerSizes = { 1024, 1024, 1024 };
					shCfg.addLayerNorm = true;
					shCfg.activationType = GGL::ModelActivationType::RELU;
					shCfg.addOutputLayer = false;
					GGL::PartialModelConfig polCfg;
					polCfg.layerSizes = { 1024, 1024, 512, 512 };
					polCfg.addLayerNorm = true;
					polCfg.activationType = GGL::ModelActivationType::RELU;
					r->gglUnit = std::make_unique<GGL::InferUnit>(
						r->obsBuilder.get(), 109, r->actionParser.get(),
						shCfg, polCfg, kiraDir, device.is_cuda()
					);
					rungs.push_back(std::move(r));
					RG_LOG("[AnchorLadder] Loaded Rung 3: Kira (Elo " << kKiraAnchorElo << ") from " << kiraDir.string());
				} catch (const std::exception& e) {
					RG_LOG("[AnchorLadder] Failed loading Kira: " << e.what());
				}
			}

			// Always sort bottom-up by anchor Elo.
			std::sort(rungs.begin(), rungs.end(), [](const auto& a, const auto& b) {
				return a->anchorElo < b->anchorElo;
			});
			if (rungs.empty()) {
				RG_LOG("[AnchorLadder] No anchor models found; falling back to self-play anchor snapshots.");
			}
		}

		bool IsLoaded() const { return !rungs.empty(); }
		size_t RungCount() const { return rungs.size(); }

		std::string LadderSummary() const {
			std::ostringstream ss;
			for (size_t i = 0; i < rungs.size(); i++) {
				if (i > 0) ss << " -> ";
				ss << rungs[i]->name << "(" << static_cast<int>(std::lround(rungs[i]->anchorElo)) << ")";
			}
			return ss.str();
		}

		GGL::ExternalSkillEvalResult Evaluate(
			const GGL::PartialModelConfig& policyConfig,
			const GGL::ExternalSkillEvalRequest& req
		) {
			GGL::ExternalSkillEvalResult res;
			if (rungs.empty())
				return res;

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
				RG_LOG("[AnchorLadder] Failed loading Carnage policy for eval: " << e.what());
				return res;
			}

			std::vector<nexto_detail::LadderMatchSample> allSamples;
			std::vector<RungResult> rungResults;
			std::string highestCleared = "none";

			for (auto& rung : rungs) {
				RungResult rr = RunRungMatches(*carnageUnit, *rung, allSamples);
				rungResults.push_back(rr);
				res.extraMetrics.emplace_back("Rating/Anchor_" + rr.name + "_WinRate", rr.winRate);
				res.extraMetrics.emplace_back("Rating/Anchor_" + rr.name + "_Passed", rr.passed ? 1.f : 0.f);
				if (rr.passed) {
					highestCleared = rr.name;
				} else {
					break; // Stop immediately on the first failed rung.
				}
			}

			const float newElo = nexto_detail::SolveMultiAnchorMle(allSamples, req.currentRating);
			std::ostringstream ss;
			for (size_t i = 0; i < rungResults.size(); i++) {
				const auto& r = rungResults[i];
				if (i > 0) ss << " | ";
				ss << r.name << "(" << static_cast<int>(std::lround(r.anchorElo)) << "):"
					<< (r.passed ? "PASS" : "FAIL")
					<< "(" << r.wins << "W-" << r.draws << "D-" << r.losses << "L "
					<< r.gf << ":" << r.ga << ")";
			}
			ss << " | highest=" << highestCleared;

			res.handled = true;
			res.newRating = newElo;
			res.highestTierCleared = highestCleared;
			res.rankName = "AnchorLadder:" + highestCleared;
			res.summaryLine = ss.str();
			return res;
		}
	};
}
