#include <GigaLearnCPP/Learner.h>
#include "TrainingSchedule.h"
#include <nlohmann/json.hpp>

#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ArenaHost.h"
#include "CarnageAction.h"
#include "CarnageRewards.h"
#include "CarnageStateSetters.h"
#include "NextoAnchor.h"
#include "TieredSkillEvaluator.h"

using namespace GGL;
using namespace RLGC;

namespace {
	// Optional W&B API key slot for private builds (leave empty on public remotes).
	constexpr const char* kDefaultWandbApiKey = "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";
	constexpr const char* kDefaultWandbRunID = "carnage-gco-v2";

	void SetEnvVar(const char* name, const std::string& value) {
#ifdef _WIN32
		_putenv_s(name, value.c_str());
#else
		setenv(name, value.c_str(), 1);
#endif
	}

	struct PhaseSettings {
		int64_t timestepsPerIteration;
		int64_t miniBatchSize;
		float policyLR;
		float criticLR;
		float gamma;
	};

	struct ArenaCachedMetric {
		std::string name;
		std::string firePrefix;
		EpisodeMetricReward* metric = nullptr;
		size_t rewardIndex = 0;
		float baseWeight = 0.f;
		bool keptInPhase4 = false;
	};

	struct PendingArenaStepRecord {
		int numPlayers = 0;
		bool terminal = false;
		bool goalScored = false;
		float ballSpeed = 0.f;
		std::vector<Carnage::Metrics::EpisodeRewardStats> episodeStats;
	};

	struct TrainingRuntime {
		Carnage::Training::GameMode mode = Carnage::Training::GameMode::OneVOne;
		uint64_t modeStartTimesteps = 0;
		uint64_t countedTimesteps = 0;
		int phase = 1;
		bool hasPolicyLROverride = false;
		bool hasPolicyTempOverride = false;
		bool hasEntropyScaleOverride = false;
		bool hasTeamSpiritOverride = false;
		float teamSpiritOverride = 0.f;
		Carnage::Training::EntropyControllerState entropyController = {};
		std::filesystem::path entropyStatePath;
		uint64_t entropyLogCounter = 0;
		std::filesystem::path rewardMetricsPath;
		bool writeCsvMetrics = false;
		uint64_t rewardMetricsInterval = Carnage::Training::kRewardMetricsIntervalTimesteps;
		Carnage::Metrics::RewardIntervalAccumulator rewardMetrics;
		std::vector<std::vector<ArenaCachedMetric>> arenaMetrics;
		std::vector<PendingArenaStepRecord> pendingArenaRecords;
		std::vector<ZeroSumReward*> zeroSumRewards;
	} runtime;

	const char* ModeName(Carnage::Training::GameMode mode) {
		return mode == Carnage::Training::GameMode::TwoVTwo ? "2v2" : "1v1";
	}

	PhaseSettings GetPhaseSettings(int phase, uint64_t totalTimesteps = 0) {
		if (!Carnage::Training::IsEnabledPhase(phase))
			throw std::invalid_argument("Phase must be between 1 and 4");
		const auto h = Carnage::Training::GetPhaseHyperparameters(phase);
		const int64_t batchSize = Carnage::Training::ScheduledBatchSize(phase, totalTimesteps);
		const float lr = Carnage::Training::ScheduledLR(phase, totalTimesteps);
		const float gamma = Carnage::Training::ScheduledGamma(phase, totalTimesteps);
		return { batchSize, h.miniBatchSize, lr, lr, gamma };
	}

	std::vector<WeightedReward> MakeRewards(
		int phase,
		const std::shared_ptr<KickoffOnlyContext>& kickoffOnlyCtx,
		float teamSpirit,
		uint64_t stageStartTimesteps = 0
	) {
		std::vector<WeightedReward> result;
		const bool isP4Transition = (phase == 4 && Carnage::Training::Phase4SubStage(stageStartTimesteps) == 0);
		const auto w = isP4Transition
			? Carnage::Training::GetPhaseRewardWeights(3)
			: Carnage::Training::GetPhaseRewardWeights(phase);
		const float nonGoalMult = isP4Transition
			? Carnage::Training::ScheduledPhase4NonGoalMultiplier(stageStartTimesteps)
			: 1.0f;
		const float zsScale = Carnage::Training::kZeroSumOpponentScale;
		auto addZeroSum = [&](const char* name, Reward* reward, float baseWeight, bool keptInP4 = false) {
			if (baseWeight <= 0.f) {
				delete reward;
				return;
			}
			const float effectiveWeight = keptInP4 ? baseWeight : (baseWeight * nonGoalMult);
			reward = new ZeroSumReward(reward, teamSpirit, zsScale);
			result.emplace_back(new EpisodeMetricReward(name, reward, effectiveWeight), effectiveWeight);
		};
		auto addNative = [&](const char* name, Reward* reward, float baseWeight, bool keptInP4 = false) {
			if (baseWeight <= 0.f) {
				delete reward;
				return;
			}
			const float effectiveWeight = keptInP4 ? baseWeight : (baseWeight * nonGoalMult);
			result.emplace_back(new EpisodeMetricReward(name, reward, effectiveWeight), effectiveWeight);
		};

		const bool p3OrP4 = (phase >= 3);
		auto addP3Solo = [&](const char* name, Reward* reward, float baseWeight, bool keptInP4 = false) {
			if (p3OrP4)
				addNative(name, reward, baseWeight, keptInP4);
			else
				addZeroSum(name, reward, baseWeight, keptInP4);
		};

		// P1-P2 keep ZeroSum(0.8); P3/P4 use Solo where configured below.
		addZeroSum("InAir", new AirReward(), w.inAir);
		addZeroSum("FaceBall", new FaceBallReward(), w.faceBall);
		addZeroSum("SpeedTowardBall", new SpeedTowardBallReward(), w.speedTowardBall);
		addZeroSum("AnyTouch", new TouchBallReward(), w.anyTouch);
		addZeroSum("TouchCooldown", new TouchCooldownReward(64ULL, 0.01f, false), w.touchCooldown);
		addZeroSum("TouchCooldownStrength", new TouchCooldownReward(64ULL, 0.01f, true, 130.f), w.touchCooldownStrength);
		addP3Solo("TouchAccel", new TouchAccelReward(p3OrP4 ? 216.f : 110.f), w.touchAccel);
		addZeroSum("StrongTouch", new StrongTouchReward(), w.strongTouch);
		addZeroSum("BallToGoal", new VelocityBallToGoalReward(), w.ballToGoal);
		addZeroSum("AirTouch", new AirTouchReward(), w.airTouch);
		addZeroSum("AerialChase", new AirApproachReward(), w.aerialChase);
		addP3Solo("WaveDash", new WaveDashReward(), w.waveDash);
		addP3Solo("WallWaveDash", new WallWaveDashReward(), w.wallWaveDash);
		addP3Solo("SpeedFlip", new SpeedFlipReward(), w.speedFlip);
		addP3Solo("BoostPickup", new CarnageBoostPickupReward(w.boostPickup, w.smallPadPickup), w.boostPickup);
		addZeroSum("SaveBoost", new BoostAmountReward(), w.saveBoost);
		addZeroSum("DemoBump", new DemoBumpReward(), w.demoBump);
		const float goalSpeedWeight = isP4Transition ? Carnage::Training::kPhase4GoalSpeedWeight : w.goalSpeed;
		addP3Solo("GoalSpeed", new GoalSpeedReward(), goalSpeedWeight, /*keptInP4=*/true);

		// Native +scale / -0.8*scale rewards (not double-wrapped in ZeroSumReward).
		// AerialGoalBonus is explicitly stripped to 0 during P4 Transition (11B->12B).
		addNative("AerialGoalBonus", new AerialGoalBonusReward(w.concedeScale), w.aerialGoalBonus, /*keptInP4=*/false);
		addNative("GoalAndConcede", new GoalReward(w.concedeScale), w.goalWeight, /*keptInP4=*/true);
		if (kickoffOnlyCtx)
			addNative("KickoffOnlyGoal", new KickoffOnlyGoalReward(kickoffOnlyCtx, w.concedeScale), w.goalWeight > 0.f ? w.goalWeight : 30.f, /*keptInP4=*/true);
		return result;
	}

	StateSetter* MakeStateSetter(
		int phase,
		const std::shared_ptr<KickoffOnlyContext>& kickoffOnlyCtx,
		bool forceKickoffOnly = false,
		uint64_t stageStartTimesteps = 0
	) {
		auto random = [] { return new RandomState(true, true, false); };
		auto kickoffOnly = [&] { return new KickoffOnlyState(kickoffOnlyCtx); };
		if (forceKickoffOnly) {
			return new KickoffOnlyDispatchSetter(kickoffOnly(), kickoffOnlyCtx);
		}

		switch (phase) {
		case 1:
			return random();
		case 2:
			return new CombinedState({
				{ random(), 75.f },
				{ new AerialShotState(), 12.5f },
				{ new WallAirDribbleState(), 12.5f }
			});
		case 3:
			return new CombinedState({
				{ random(), 50.f },
				{ new AerialShotState(), 25.f },
				{ new WallAirDribbleState(), 25.f }
			});
		case 4:
			if (Carnage::Training::Phase4SubStage(stageStartTimesteps) == 0) {
				return new CombinedState({
					{ random(), 50.f },
					{ new KickoffState(), 50.f }
				});
			}
			return new KickoffState();
		default:
			throw std::invalid_argument("Phase must be between 1 and 4");
		}
	}

	void LoadEntropyControllerState(const std::filesystem::path& path, Carnage::Training::EntropyControllerState& state) {
		if (path.empty() || !std::filesystem::exists(path))
			return;
		try {
			std::ifstream input(path);
			nlohmann::json j;
			input >> j;
			if (j.contains("current_scale"))
				state.currentScale = std::clamp(j["current_scale"].get<float>(), Carnage::Training::kEntropyScaleMin, Carnage::Training::kEntropyScaleMax);
			if (j.contains("ema_entropy"))
				state.emaEntropy = j["ema_entropy"].get<float>();
			if (j.contains("has_ema"))
				state.hasEma = j["has_ema"].get<bool>();
			if (j.contains("last_phase"))
				state.lastPhase = j["last_phase"].get<int>();
		} catch (const std::exception& e) {
			RG_LOG("Could not load entropy controller state from " << path.string() << ": " << e.what());
		}
	}

	void SaveEntropyControllerState(const std::filesystem::path& path, const Carnage::Training::EntropyControllerState& state) {
		if (path.empty())
			return;
		try {
			std::filesystem::create_directories(path.parent_path());
			const auto tmpPath = path.string() + ".tmp";
			nlohmann::json j = {
				{ "schema_version", 1 },
				{ "current_scale", state.currentScale },
				{ "ema_entropy", state.emaEntropy },
				{ "has_ema", state.hasEma },
				{ "last_phase", state.lastPhase }
			};
			{
				std::ofstream output(tmpPath, std::ios::trunc);
				if (!output.good())
					return;
				output << j.dump(2) << '\n';
				output.flush();
			}
			std::error_code ec;
			std::filesystem::rename(tmpPath, path, ec);
			if (ec) {
				std::filesystem::remove(path, ec);
				std::filesystem::rename(tmpPath, path, ec);
			}
		} catch (const std::exception& e) {
			RG_LOG("Could not save entropy controller state to " << path.string() << ": " << e.what());
		}
	}

	uint64_t FindLatestCheckpointStep(const std::filesystem::path& checkpointFolder) {
		uint64_t latest = 0;
		if (!std::filesystem::exists(checkpointFolder))
			return latest;

		for (const auto& entry : std::filesystem::directory_iterator(checkpointFolder)) {
			if (!entry.is_directory())
				continue;
			const auto name = entry.path().filename().string();
			if (!Carnage::Training::IsNumericCheckpointName(name))
				continue;
			try {
				latest = std::max(latest, static_cast<uint64_t>(std::stoull(name)));
			} catch (...) {
				// Non-numeric subdirectories, such as policy_versions, are not checkpoints.
			}
		}
		return latest;
	}

	uint64_t ResolveTwoVTwoStartStep(
		const std::filesystem::path& checkpointFolder,
		uint64_t latestCheckpoint,
		int64_t requestedStartStep,
		bool automaticMode
	) {
		const auto modeStatePath = checkpointFolder / "mode_state.json";
		const auto modeStateTempPath = checkpointFolder / "mode_state.json.tmp";
		const auto modeStateBackupPath = checkpointFolder / "mode_state.json.bak";
		uint64_t startStep = requestedStartStep >= 0
			? static_cast<uint64_t>(requestedStartStep)
			: latestCheckpoint;
		bool loadedPersistedStart = false;

		if (requestedStartStep < 0) {
			const std::array<std::filesystem::path, 2> modeStateCandidates = {
				modeStatePath,
				modeStateBackupPath
			};
			for (const auto& candidate : modeStateCandidates) {
				if (!std::filesystem::exists(candidate))
					continue;
				try {
					std::ifstream input(candidate);
					nlohmann::json state;
					input >> state;
					if (!state.contains("two_v_two_start_step"))
						continue;
					const uint64_t savedStart = state["two_v_two_start_step"].get<uint64_t>();
					const bool validBoundary = !automaticMode || savedStart >= Carnage::Training::kOneVOneTimesteps;
					if (savedStart <= latestCheckpoint && validBoundary) {
						startStep = savedStart;
						loadedPersistedStart = true;
						break;
					}
				} catch (...) {
					RG_LOG("Could not read " << candidate.filename().string()
						<< "; trying the other mode-state copy.");
				}
			}
		}

		if (automaticMode && startStep < Carnage::Training::kOneVOneTimesteps)
			startStep = latestCheckpoint;
		if (loadedPersistedStart)
			return startStep;

		nlohmann::json state = {
			{"schema_version", 1},
			{"two_v_two_start_step", startStep}
		};
		try {
			std::filesystem::create_directories(checkpointFolder);
			if (std::filesystem::exists(modeStateTempPath))
				std::filesystem::remove(modeStateTempPath);
			{
				std::ofstream output(modeStateTempPath, std::ios::trunc);
				if (!output.good())
					throw std::runtime_error("cannot open temporary mode-state file");
				output << state.dump(2) << '\n';
				output.flush();
				if (!output.good())
					throw std::runtime_error("failed to flush temporary mode-state file");
			}

			bool movedPreviousState = false;
			if (std::filesystem::exists(modeStatePath)) {
				if (std::filesystem::exists(modeStateBackupPath))
					std::filesystem::remove(modeStateBackupPath);
				std::filesystem::rename(modeStatePath, modeStateBackupPath);
				movedPreviousState = true;
			}
			try {
				std::filesystem::rename(modeStateTempPath, modeStatePath);
				if (std::filesystem::exists(modeStateBackupPath))
					std::filesystem::remove(modeStateBackupPath);
			} catch (...) {
				if (movedPreviousState && !std::filesystem::exists(modeStatePath)
					&& std::filesystem::exists(modeStateBackupPath))
					std::filesystem::rename(modeStateBackupPath, modeStatePath);
				throw;
			}
		} catch (const std::exception& e) {
			throw std::runtime_error(std::string("Could not persist mode_state.json safely: ") + e.what());
		}
		return startStep;
	}

	void UpdateTeamSpirit(float value) {
		for (ZeroSumReward* zs : runtime.zeroSumRewards)
			zs->SetTeamSpirit(value);
	}

	void InitArenaMetricCache(Learner* learner) {
		const size_t numArenas = learner->envSet->arenas.size();
		runtime.arenaMetrics.assign(numArenas, {});
		runtime.pendingArenaRecords.assign(numArenas, {});
		runtime.zeroSumRewards.clear();
		for (size_t i = 0; i < numArenas; i++) {
			auto& dst = runtime.arenaMetrics[i];
			const auto& rewVec = learner->envSet->rewards[i];
			dst.reserve(rewVec.size());
			for (size_t rIdx = 0; rIdx < rewVec.size(); rIdx++) {
				const auto& weighted = rewVec[rIdx];
				auto* metric = dynamic_cast<EpisodeMetricReward*>(weighted.reward);
				if (metric) {
					if (auto* zs = dynamic_cast<ZeroSumReward*>(metric->Child()))
						runtime.zeroSumRewards.push_back(zs);
				} else if (auto* zs = dynamic_cast<ZeroSumReward*>(weighted.reward)) {
					runtime.zeroSumRewards.push_back(zs);
				}
				if (!metric)
					continue;
				ArenaCachedMetric cached;
				cached.name = metric->GetName();
				cached.firePrefix = "FirePercent/" + cached.name;
				cached.metric = metric;
				cached.rewardIndex = rIdx;
				cached.baseWeight = weighted.weight;
				cached.keptInPhase4 = (cached.name == "GoalAndConcede" || cached.name == "GoalSpeed" || cached.name == "KickoffOnlyGoal");
				dst.push_back(std::move(cached));
			}
			runtime.pendingArenaRecords[i].episodeStats.reserve(dst.size());
		}
	}

	void ApplyPhase4RewardRamp(Learner* learner, uint64_t totalTs) {
		const float nonGoalMult = Carnage::Training::ScheduledPhase4NonGoalMultiplier(totalTs);
		const size_t numArenas = std::min(learner->envSet->rewards.size(), runtime.arenaMetrics.size());
		for (size_t i = 0; i < numArenas; i++) {
			auto& rewVec = learner->envSet->rewards[i];
			for (const auto& item : runtime.arenaMetrics[i]) {
				if (item.rewardIndex >= rewVec.size())
					continue;
				const float newWeight = item.keptInPhase4 ? item.baseWeight : (item.baseWeight * nonGoalMult);
				rewVec[item.rewardIndex].weight = newWeight;
				if (item.metric)
					item.metric->SetWeight(newWeight);
			}
		}
	}

	void RecordArenaStepHook(int arenaIdx, uint8_t finalTerm, const GameState& state) {
		auto& rec = runtime.pendingArenaRecords[arenaIdx];
		rec.numPlayers = static_cast<int>(state.players.size());
		rec.terminal = (finalTerm != TerminalType::NOT_TERMINAL);
		rec.goalScored = state.goalScored;
		rec.episodeStats.clear();
		if (rec.terminal) {
			const auto& metrics = runtime.arenaMetrics[arenaIdx];
			rec.episodeStats.resize(metrics.size());
			for (size_t k = 0; k < metrics.size(); k++)
				rec.episodeStats[k] = metrics[k].metric->TakeEpisodeStats();
		}
		if (rec.goalScored)
			rec.ballSpeed = state.ball.vel.Length();
	}

	void FlushRewardInterval(uint64_t boundaryTimesteps) {
		if (runtime.rewardMetrics.Entries().empty())
			return;

		const auto snapshot = runtime.rewardMetrics;
		if (runtime.writeCsvMetrics) {
			Carnage::Metrics::WriteRewardIntervalSummaryCsv(
				runtime.rewardMetricsPath,
				boundaryTimesteps,
				ModeName(runtime.mode),
				runtime.phase,
				runtime.rewardMetrics);
		} else {
			runtime.rewardMetrics.Reset();
		}

		RG_LOG("Reward metrics at " << boundaryTimesteps << " timesteps:");
		for (const auto& entry : snapshot.Entries()) {
			const char* teamName = entry.teamIndex == 0 ? "Blue" : "Orange";
			const double sharePercent = snapshot.SharePercent(entry);
			RG_LOG("  " << entry.rewardName << '/' << teamName
				<< " mean=" << entry.MeanPerPlayerStep()
				<< " ep_total=" << entry.EpisodeTotalPerPlayer()
				<< " fire=" << entry.FirePercent()
				<< "% share=" << sharePercent << '%');
		}
	}

	void FusedStepCallback(Learner* learner, int64_t, Report& report) {
		uint64_t collectedTimesteps = 0;
		const size_t numArenas = runtime.pendingArenaRecords.size();
		for (size_t i = 0; i < numArenas; i++) {
			const auto& rec = runtime.pendingArenaRecords[i];
			const uint64_t previousTimesteps = runtime.countedTimesteps + collectedTimesteps;
			collectedTimesteps += static_cast<uint64_t>(rec.numPlayers);

			if (rec.terminal) {
				const auto& metrics = runtime.arenaMetrics[i];
				const size_t n = std::min(metrics.size(), rec.episodeStats.size());
				double totalWeightedReward = 0.0;
				uint64_t totalPlayerCount = 0;
				for (size_t k = 0; k < n; k++) {
					const auto& episodeStats = rec.episodeStats[k];
					runtime.rewardMetrics.AddEpisode(metrics[k].name, episodeStats);
					uint64_t totalFired = 0;
					uint64_t totalSamples = 0;
					for (int teamIndex = 0; teamIndex < 2; teamIndex++) {
						const auto& stats = episodeStats.teams[teamIndex];
						totalFired += stats.firedCount;
						totalSamples += stats.sampleCount;
						totalWeightedReward += stats.weightedTotal;
						if (k == 0)
							totalPlayerCount += stats.playerCount;
					}
					if (totalSamples > 0)
						report.AddAvg(metrics[k].firePrefix, 100.0 * static_cast<double>(totalFired) / static_cast<double>(totalSamples));
				}
				if (totalPlayerCount > 0)
					report.AddAvg("Policy/Average Reward", static_cast<float>(totalWeightedReward / static_cast<double>(totalPlayerCount)));
			}

			const uint64_t currentTimesteps = runtime.countedTimesteps + collectedTimesteps;
			Carnage::Metrics::ForEachCrossedIntervalBoundary(
				previousTimesteps,
				currentTimesteps,
				runtime.rewardMetricsInterval,
				FlushRewardInterval
			);

			if (rec.goalScored) {
				report.AddAvg("Game/Goal Scored", 1.f);
				report.AddAvg("Game/Goal Speed", rec.ballSpeed);
			}
		}

		runtime.countedTimesteps += collectedTimesteps;
	}
}

int main(int argc, char* argv[]) {
	std::string meshesPath = "collision_meshes";
	std::string deviceStr = "cpu";
	std::string requestedMode = "1v1";
	int phase = 1;
	int numGames = 256;
	int64_t maxTotalTimesteps = 0;
	int64_t maxIterations = 0;
	int64_t modeStartTimesteps = -1;
	int64_t rewardMetricsInterval = static_cast<int64_t>(Carnage::Training::kRewardMetricsIntervalTimesteps);
	float policyLROverride = 0;
	std::string saveDir = "checkpoints";
	bool renderMode = true;
	bool arenaHostMode = false;
	bool forceKickoffOnly = false;
	bool autoPhase = true;
	bool disableWandb = false;
	bool writeCsvMetrics = false;
	std::string wandbProject = "Carnage-Phase4-Training";
	std::string wandbRunName = "Carnage-GCO-v2";
	std::string wandbRunID;
	std::string wandbApiKey;
	std::optional<bool> precisionAmpOverride;
	std::optional<float> entropyScaleOverride;
	std::optional<float> policyTempOverride;
	std::optional<float> teamSpiritOverride;
	Carnage::Eval::TieredSkillConfig tieredConfig;
	tieredConfig.executablePath = argc > 0 && argv[0] ? std::filesystem::path(argv[0]) : std::filesystem::path("Carnage");
	std::string nextoModelArg;
	int nextoGames = 100;

	auto nextArg = [&](int& index, const char* flag) -> std::string {
		if (index + 1 >= argc)
			throw std::invalid_argument(std::string("Missing value for ") + flag);
		return argv[++index];
	};

	try {
		for (int i = 1; i < argc; i++) {
			const std::string arg = argv[i];
			if (arg == "--device") deviceStr = nextArg(i, "--device");
			else if (arg == "--mode") requestedMode = nextArg(i, "--mode");
			else if (arg == "--phase") phase = Carnage::Training::ParsePhaseArg(nextArg(i, "--phase"));
			else if (arg == "--games") numGames = std::stoi(nextArg(i, "--games"));
			else if (arg == "--save-dir") saveDir = nextArg(i, "--save-dir");
			else if (arg == "--max-steps") maxTotalTimesteps = std::stoll(nextArg(i, "--max-steps"));
			else if (arg == "--max-iterations") maxIterations = std::stoll(nextArg(i, "--max-iterations"));
			else if (arg == "--reward-metrics-interval") rewardMetricsInterval = std::stoll(nextArg(i, "--reward-metrics-interval"));
			else if (arg == "--mode-start-step") modeStartTimesteps = std::stoll(nextArg(i, "--mode-start-step"));
			else if (arg == "--policy-lr") policyLROverride = std::stof(nextArg(i, "--policy-lr"));
			else if (arg == "--entropy-scale") entropyScaleOverride = std::stof(nextArg(i, "--entropy-scale"));
			else if (arg == "--policy-temp") policyTempOverride = std::stof(nextArg(i, "--policy-temp"));
			else if (arg == "--team-spirit") teamSpiritOverride = std::stof(nextArg(i, "--team-spirit"));
			else if (arg == "--no-render") renderMode = false;
			else if (arg == "--kickoff-only") forceKickoffOnly = true;
			else if (arg == "--auto-phase") autoPhase = true;
			else if (arg == "--no-auto-phase") autoPhase = false;
			else if (arg == "--no-wandb") disableWandb = true;
			else if (arg == "--wandb-project") wandbProject = nextArg(i, "--wandb-project");
			else if (arg == "--wandb-run") wandbRunName = nextArg(i, "--wandb-run");
			else if (arg == "--wandb-id") wandbRunID = nextArg(i, "--wandb-id");
			else if (arg == "--wandb-key") wandbApiKey = nextArg(i, "--wandb-key");
			else if (arg == "--csv-metrics") writeCsvMetrics = true;
			else if (arg == "--arena-host") arenaHostMode = true;
			else if (arg == "--tiered-elo") tieredConfig.enabled = true;
			else if (arg == "--self-play-elo") tieredConfig.enabled = false;
			else if (arg == "--botpack-dir") {
				tieredConfig.botpackDir = nextArg(i, "--botpack-dir");
				tieredConfig.enabled = true;
			}
			else if (arg == "--tiered-script") tieredConfig.scriptPath = nextArg(i, "--tiered-script");
			else if (arg == "--python-exe") tieredConfig.pythonExe = nextArg(i, "--python-exe");
			else if (arg == "--eval-games-per-bot") tieredConfig.gamesPerBot = std::stoi(nextArg(i, "--eval-games-per-bot"));
			else if (arg == "--nexto-model") nextoModelArg = nextArg(i, "--nexto-model");
			else if (arg == "--nexto-games") nextoGames = std::stoi(nextArg(i, "--nexto-games"));
			else if (arg == "--eval-match-seconds") tieredConfig.matchSeconds = std::stof(nextArg(i, "--eval-match-seconds"));
			else if (arg == "--eval-advance-win-rate") tieredConfig.advanceWinRate = std::stof(nextArg(i, "--eval-advance-win-rate"));
			else if (arg == "--include-non-1v1-tagged") tieredConfig.includeNon1v1Tagged = true;
			else if (arg == "--strict-1v1-tagged") tieredConfig.includeNon1v1Tagged = false;
			else if (arg == "--fp32") precisionAmpOverride = false;
			else if (arg == "--amp" || arg == "--fp16") precisionAmpOverride = true;
			else if (!arg.starts_with("--")) meshesPath = arg;
			else throw std::invalid_argument("Unknown option: " + arg);
		}
	} catch (const std::exception& e) {
		RG_LOG("Invalid command line: " << e.what());
		return EXIT_FAILURE;
	}

	if (arenaHostMode) {
		PartialModelConfig hostPolicyConfig;
		hostPolicyConfig.layerSizes = { 2048, 2048, 1024 };
		hostPolicyConfig.addLayerNorm = true;
		hostPolicyConfig.activationType = ModelActivationType::RELU;
		hostPolicyConfig.optimType = ModelOptimType::ADAM;
		return Carnage::Eval::RunArenaHostLoop(meshesPath, hostPolicyConfig);
	}

	if (!Carnage::Training::IsEnabledPhase(phase) || numGames <= 0 || rewardMetricsInterval <= 0) {
		RG_LOG("--phase must be between 1 and 4; --games and --reward-metrics-interval must be positive");
		return EXIT_FAILURE;
	}
	if (deviceStr != "cpu" && deviceStr != "cuda" && deviceStr != "auto") {
		RG_LOG("--device must be cpu, cuda, or auto");
		return EXIT_FAILURE;
	}
	if (requestedMode == "2v2") {
		RG_LOG("This build is 1v1-only; use --mode 1v1 (or omit --mode).");
		return EXIT_FAILURE;
	}
	if (requestedMode != "auto" && requestedMode != "mixed" && requestedMode != "1v1") {
		RG_LOG("--mode must be 1v1, auto, or mixed");
		return EXIT_FAILURE;
	}
	if (entropyScaleOverride.has_value() && (!std::isfinite(*entropyScaleOverride) || *entropyScaleOverride < 0.f)) {
		RG_LOG("--entropy-scale must be finite and non-negative");
		return EXIT_FAILURE;
	}
	if (policyTempOverride.has_value() && (!std::isfinite(*policyTempOverride) || *policyTempOverride <= 0.f)) {
		RG_LOG("--policy-temp must be finite and positive");
		return EXIT_FAILURE;
	}
	if (teamSpiritOverride.has_value() && (!std::isfinite(*teamSpiritOverride) || *teamSpiritOverride < 0.f)) {
		RG_LOG("--team-spirit must be finite and non-negative");
		return EXIT_FAILURE;
	}

	const bool mixedMode = false;
	const uint64_t latestCheckpoint = FindLatestCheckpointStep(saveDir);
	const int initialPhase = Carnage::Training::EffectivePhaseAt(phase, latestCheckpoint, autoPhase);
	auto computeNum1v1Arenas = [&](int) -> int {
		return numGames;
	};
	int num1v1Arenas = numGames;
	int num2v2Arenas = 0;
	runtime.hasTeamSpiritOverride = teamSpiritOverride.has_value();
	runtime.teamSpiritOverride = teamSpiritOverride.value_or(0.f);
	const float teamSpirit = runtime.hasTeamSpiritOverride
		? runtime.teamSpiritOverride
		: 0.f;
	runtime.mode = Carnage::Training::GameMode::OneVOne;
	runtime.phase = initialPhase;
	try {
		runtime.modeStartTimesteps = (num2v2Arenas > 0 && requestedMode == "2v2")
			? ResolveTwoVTwoStartStep(saveDir, latestCheckpoint, modeStartTimesteps, false)
			: 0;
	} catch (const std::exception& e) {
		RG_LOG("Cannot safely start 2v2 training: " << e.what());
		return EXIT_FAILURE;
	}
	runtime.countedTimesteps = latestCheckpoint;
	runtime.rewardMetricsInterval = static_cast<uint64_t>(rewardMetricsInterval);
	runtime.rewardMetricsPath = std::filesystem::path(saveDir) / "reward_episode_metrics.csv";
	runtime.entropyStatePath = std::filesystem::path(saveDir) / "entropy_controller.json";
	LoadEntropyControllerState(runtime.entropyStatePath, runtime.entropyController);
	const char* envApiKey = std::getenv("WANDB_API_KEY");
	const bool hasEnvApiKey = (envApiKey && envApiKey[0] != '\0');
	if (!wandbApiKey.empty()) {
		SetEnvVar("WANDB_API_KEY", wandbApiKey);
		if (disableWandb) {
			RG_LOG("W&B key provided via --wandb-key; overriding --no-wandb.");
			disableWandb = false;
		}
	} else if (kDefaultWandbApiKey[0] != '\0') {
		if (!hasEnvApiKey)
			SetEnvVar("WANDB_API_KEY", kDefaultWandbApiKey);
		if (disableWandb) {
			RG_LOG("W&B key configured in main.cpp (kDefaultWandbApiKey); overriding --no-wandb.");
			disableWandb = false;
		}
	}
	if (wandbRunID.empty()) {
		if (const char* envRunId = std::getenv("WANDB_RUN_ID"); envRunId && envRunId[0] != '\0')
			wandbRunID = envRunId;
		else
			wandbRunID = kDefaultWandbRunID;
	}
	if (!disableWandb && !wandbRunID.empty())
		SetEnvVar("WANDB_RUN_ID", wandbRunID);
	const bool resolvedWriteCsv = writeCsvMetrics || disableWandb || renderMode;
	runtime.writeCsvMetrics = resolvedWriteCsv;

	RG_LOG("Carnage-Lite");
	RG_LOG("Mode: " << (mixedMode
		? ("mixed (" + std::to_string(num1v1Arenas) + " 1v1 / " + std::to_string(num2v2Arenas) + " 2v2)")
		: ModeName(runtime.mode))
		<< " | teamSpirit: " << teamSpirit
		<< " | phase: " << Carnage::Training::PhaseDisplayName(initialPhase)
		<< " | checkpoint step: " << latestCheckpoint);

	SetEnvVar("ROCKETGPU_COLLISION_MESH_DIR", meshesPath);
	RocketSim::Init(meshesPath);

	std::shared_ptr<Carnage::Eval::NextoAnchorEvaluator> nextoAnchor;
	if (nextoModelArg != "none" && nextoModelArg != "off") {
		Carnage::Eval::NextoAnchorConfig nCfg;
		nCfg.modelPath = nextoModelArg;
		nCfg.anchorElo = Carnage::Eval::kNextoAnchorElo;
		nCfg.numArenas = std::max(1, nextoGames);
		nCfg.matchSeconds = 300.f;
		nCfg.tickSkip = 8;
		nCfg.actionDelay = 7;
		nCfg.useGPU = (deviceStr != "cpu");
		auto evaluator = std::make_shared<Carnage::Eval::NextoAnchorEvaluator>(nCfg);
		if (evaluator->IsLoaded())
			nextoAnchor = std::move(evaluator);
	}

	const uint64_t runMaxTimesteps = Carnage::Training::BoundedRunTimesteps(maxTotalTimesteps);
	uint64_t iterationsRan = 0;

	while (runMaxTimesteps == 0 || runtime.countedTimesteps < runMaxTimesteps) {
		const int activePhase = Carnage::Training::EffectivePhaseAt(phase, runtime.countedTimesteps, autoPhase);
		runtime.phase = activePhase;
		const auto phaseHyper = Carnage::Training::GetPhaseHyperparameters(activePhase);
		const float activeTeamSpirit = runtime.hasTeamSpiritOverride
			? runtime.teamSpiritOverride
			: phaseHyper.teamSpirit;
		num1v1Arenas = computeNum1v1Arenas(activePhase);
		num2v2Arenas = numGames - num1v1Arenas;
		uint64_t stageMaxTimesteps = Carnage::Training::PhaseRunLimitTimesteps(
			activePhase, runMaxTimesteps, autoPhase, runtime.countedTimesteps
		);
		if (mixedMode) {
			RG_LOG("Mixed arena split: " << num1v1Arenas << " 1v1 / " << num2v2Arenas << " 2v2"
				<< " (at " << runtime.countedTimesteps << " timesteps; stage limit " << stageMaxTimesteps << ")");
		}

		if (forceKickoffOnly) {
			RG_LOG("State setter: 100% StateSetter.Kickoff.Only");
		} else if (activePhase == 1) {
			RG_LOG("State setter: 100% RandomState(true, true, false)");
		} else if (activePhase == 2) {
			RG_LOG("State setter: 75% RandomState / 12.5% AerialShot / 12.5% WallAirDribble");
		} else if (activePhase == 3) {
			RG_LOG("State setter: 50% RandomState / 25% AerialShot / 25% WallAirDribble");
		} else if (activePhase == 4) {
			if (Carnage::Training::Phase4SubStage(runtime.countedTimesteps) == 0) {
				RG_LOG("State setter: 50% RandomState / 50% KickoffState (P4 Transition 11B->12B)");
			} else {
				RG_LOG("State setter: 100% KickoffState (P4 GCO+GoalSpeed)");
			}
		}

		const uint64_t stageStartTimesteps = runtime.countedTimesteps;
		const bool useLightArenas = (deviceStr == "cpu");
		auto envCreateFunc = [activePhase, num1v1Arenas, activeTeamSpirit, forceKickoffOnly, stageStartTimesteps, useLightArenas](int arenaIdx) -> EnvCreateResult {
			EnvCreateResult result = {};
			ArenaConfig arenaCfg = {};
			if (useLightArenas)
				arenaCfg.memWeightMode = ArenaMemWeightMode::LIGHT;
			result.arena = Arena::Create(GameMode::SOCCAR, arenaCfg);
			const int arenaPlayersPerTeam = (arenaIdx < num1v1Arenas) ? 1 : 2;
			for (int i = 0; i < arenaPlayersPerTeam; i++) {
				result.arena->AddCar(Team::BLUE);
				result.arena->AddCar(Team::ORANGE);
			}
			auto kickoffOnlyCtx = forceKickoffOnly
				? std::make_shared<RLGC::KickoffOnlyContext>()
				: nullptr;
			result.actionParser = new CarnageAction();
			result.obsBuilder = new DefaultObsPadded(3);
			result.stateSetter = MakeStateSetter(activePhase, kickoffOnlyCtx, forceKickoffOnly, stageStartTimesteps);
			result.terminalConditions = {
				new NoTouchCondition(10),
				new GoalScoreCondition()
			};
			if (kickoffOnlyCtx)
				result.terminalConditions.push_back(new KickoffOnlyTerminalCondition(kickoffOnlyCtx));
			result.rewards = MakeRewards(activePhase, kickoffOnlyCtx, activeTeamSpirit, stageStartTimesteps);
			return result;
		};

		LearnerConfig config = {};
		config.deviceType = deviceStr == "cpu" ? LearnerDeviceType::CPU
			: deviceStr == "cuda" ? LearnerDeviceType::GPU_CUDA : LearnerDeviceType::AUTO;
		config.renderMode = renderMode;
		config.tickSkip = 8;
		config.actionDelay = config.tickSkip - 1;
		config.numGames = numGames;
		config.checkpointFolder = saveDir;
		config.checkpointsToKeep = Carnage::Training::kCheckpointsToKeep;
		config.tsPerSave = Carnage::Training::kCheckpointTimesteps;
		config.tsPerVersion = static_cast<int64_t>(phaseHyper.tsPerVersion);
		config.maxOldVersions = Carnage::Training::kMaxOldVersions;
		config.trainAgainstOldVersions = (phaseHyper.oldVersionChance > 0.f);
		config.trainAgainstOldChance = phaseHyper.oldVersionChance;
		config.maxTotalTimesteps = static_cast<int64_t>(stageMaxTimesteps);
		config.maxIterations = maxIterations > 0
			? std::max<int64_t>(1, maxIterations - static_cast<int64_t>(iterationsRan))
			: 0;
		config.randomSeed = 123;
		config.standardizeReturns = true;
		config.addRewardsToMetrics = true;
		config.sendMetrics = !disableWandb;
		config.metricsProjectName = wandbProject;
		config.metricsGroupName = "carnage-phase4";
		config.metricsRunName = wandbRunName;
		config.metricsRunID = wandbRunID;
		config.writeCsvMetrics = resolvedWriteCsv;
		config.savePolicyVersions = true;
		config.skillTracker.enabled = (activePhase >= 2);
		config.skillTracker.num1v1Arenas = 100;
		config.skillTracker.num2v2Arenas = 0;
		config.skillTracker.numArenas = 100;
		config.skillTracker.simTime = 300.f;
		config.skillTracker.maxSimTime = 300.f;
		config.skillTracker.ratingInc = 16.f;
		config.skillTracker.initialRating = 0.f;
		config.skillTracker.deterministic = true;
		config.skillTracker.updateOnNewVersion = true;
		config.skillTracker.evalTimestepInterval = Carnage::Training::kEvalTimesteps;
		if (!config.skillTracker.enabled) {
			config.skillTracker.externalEvaluator = {};
		} else if (!(nextoAnchor && nextoAnchor->IsLoaded()) && tieredConfig.enabled) {
			RG_LOG("Note: RLBot v5 external tiered ELO is disabled; using built-in anchored self-play ELO.");
		}

		const auto phaseSettings = GetPhaseSettings(activePhase, stageStartTimesteps);
		if (phaseSettings.timestepsPerIteration % phaseSettings.miniBatchSize != 0) {
			RG_LOG("Invalid PPO batch configuration: batchSize (" << phaseSettings.timestepsPerIteration
				<< ") must be divisible by miniBatchSize (" << phaseSettings.miniBatchSize << ")");
			return EXIT_FAILURE;
		}
		config.ppo.tsPerItr = phaseSettings.timestepsPerIteration;
		config.ppo.batchSize = phaseSettings.timestepsPerIteration;
		config.ppo.miniBatchSize = phaseSettings.miniBatchSize;
		config.ppo.epochs = phaseHyper.epochs;
		runtime.hasEntropyScaleOverride = entropyScaleOverride.has_value();
		const float initialEntropyScale = entropyScaleOverride.has_value()
			? *entropyScaleOverride
			: (activePhase == 1
				? Carnage::Training::kPhase1EntropyScale
				: (runtime.entropyController.lastPhase == activePhase
					? runtime.entropyController.currentScale
					: std::max(runtime.entropyController.currentScale, Carnage::Training::kEntropyScaleSeedOnClimb)));
		config.ppo.entropyScale = initialEntropyScale;
		config.ppo.maskEntropy = true;
		runtime.hasPolicyTempOverride = policyTempOverride.has_value();
		config.ppo.policyTemperature = policyTempOverride.value_or(1.0f);
		config.ppo.clipRange = Carnage::Training::kPPOClipRange;
		config.ppo.gaeGamma = phaseSettings.gamma;
		config.ppo.gaeLambda = Carnage::Training::ScheduledGAELambda(activePhase);
		config.ppo.policyLR = policyLROverride > 0 ? policyLROverride : phaseSettings.policyLR;
		config.ppo.criticLR = policyLROverride > 0 ? policyLROverride : phaseSettings.criticLR;
		runtime.hasPolicyLROverride = (policyLROverride > 0);
		config.ppo.sharedHead = {};
		config.ppo.useHalfPrecision = precisionAmpOverride.value_or(deviceStr != "cpu");
		const std::vector<int> hiddenLayers = (deviceStr == "cpu")
			? std::vector<int>{ 64, 64 }
			: std::vector<int>{ 2048, 2048, 1024 };
		config.ppo.policy.layerSizes = hiddenLayers;
		config.ppo.critic.layerSizes = hiddenLayers;
		config.ppo.policy.addLayerNorm = true;
		config.ppo.critic.addLayerNorm = true;
		config.ppo.policy.activationType = ModelActivationType::RELU;
		config.ppo.critic.activationType = ModelActivationType::RELU;
		config.ppo.policy.optimType = ModelOptimType::ADAM;
		config.ppo.critic.optimType = ModelOptimType::ADAM;

		// Capture config.ppo.policy only after layerSizes/addLayerNorm/activationType are finalized.
		if (config.skillTracker.enabled && nextoAnchor && nextoAnchor->IsLoaded()) {
			GGL::PartialModelConfig evalPolicyCfg = config.ppo.policy;
			config.skillTracker.runSelfPlayWithExternal = false;
			config.skillTracker.externalEvaluator = [nextoAnchor, evalPolicyCfg](const GGL::ExternalSkillEvalRequest& req) {
				return nextoAnchor->Evaluate(evalPolicyCfg, req);
			};
		}

		Learner learner(envCreateFunc, config);
		InitArenaMetricCache(&learner);
		learner.SetFusedStepHooks(RecordArenaStepHook, FusedStepCallback);
		learner.SetBeforeIterCallback([activePhase](Learner* activeLearner, uint64_t totalTs, Report& report) {
			const float targetTeamSpirit = runtime.hasTeamSpiritOverride
				? runtime.teamSpiritOverride
				: Carnage::Training::GetPhaseHyperparameters(activePhase).teamSpirit;
			UpdateTeamSpirit(targetTeamSpirit);
			report["Training/TeamSpirit"] = targetTeamSpirit;
			if (activeLearner) {
				const float targetGamma = Carnage::Training::ScheduledGamma(activePhase, totalTs);
				activeLearner->config.ppo.gaeGamma = targetGamma;
				activeLearner->config.ppo.gaeLambda = Carnage::Training::ScheduledGAELambda(activePhase);
				report["Training/Gamma"] = targetGamma;
				report["Training/GAELambda"] = activeLearner->config.ppo.gaeLambda;

				if (!runtime.hasPolicyLROverride) {
					const float targetLR = Carnage::Training::ScheduledLR(activePhase, totalTs);
					activeLearner->SetLearningRates(targetLR, targetLR);
					report["Training/LR"] = targetLR;
				}

				if (activePhase == 4) {
					const float nonGoalMult = Carnage::Training::ScheduledPhase4NonGoalMultiplier(totalTs);
					ApplyPhase4RewardRamp(activeLearner, totalTs);
					report["Training/NonGoalRewardScale"] = nonGoalMult;
				}
			}
			if (!runtime.hasEntropyScaleOverride && activeLearner) {
				const float prevScale = runtime.entropyController.currentScale;
				const float targetEntropyScale = Carnage::Training::StepEntropyController(
					runtime.entropyController,
					activePhase,
					totalTs,
					activeLearner->lastPolicyEntropy
				);
				activeLearner->SetEntropyScale(targetEntropyScale);
				const float targetH = Carnage::Training::ScheduledTargetEntropy(activePhase, totalTs);
				if (targetH >= 0.f && (targetEntropyScale != prevScale || (++runtime.entropyLogCounter % 10ULL == 0ULL))) {
					RG_LOG("EntropyCtrl | phase=" << activePhase
						<< " H_target=" << targetH
						<< " H_ema=" << (runtime.entropyController.hasEma ? runtime.entropyController.emaEntropy : -1.f)
						<< " entropyScale=" << targetEntropyScale);
				}
				if (targetEntropyScale != prevScale)
					SaveEntropyControllerState(runtime.entropyStatePath, runtime.entropyController);
			}
		});
		runtime.countedTimesteps = learner.totalTimesteps;
		UpdateTeamSpirit(activeTeamSpirit);
		const uint64_t startIterations = learner.totalIterations;
		const uint64_t parameterCount = learner.GetModelParameterCount();
		RG_LOG("Phase " << Carnage::Training::PhaseDisplayName(activePhase, stageStartTimesteps)
			<< " | Observation size: " << learner.obsSize
			<< " | action count: " << learner.numActions);
		RG_LOG("Policy + critic parameters: " << parameterCount
			<< " | epochs: " << learner.config.ppo.epochs
			<< " | minibatch: " << learner.config.ppo.miniBatchSize
			<< " | entropyScale: " << learner.config.ppo.entropyScale
			<< " | gamma: " << learner.config.ppo.gaeGamma
			<< " | lambda: " << learner.config.ppo.gaeLambda
			<< " | policyTemp: " << learner.config.ppo.policyTemperature
			<< " | batch: " << learner.config.ppo.batchSize
			<< " | LR: " << learner.config.ppo.policyLR << "/" << learner.config.ppo.criticLR
			<< " | oldVersionChance: " << learner.config.trainAgainstOldChance
			<< " | tsPerVersion: " << learner.config.tsPerVersion
			<< " | teamSpirit: " << activeTeamSpirit
			<< (runtime.hasTeamSpiritOverride ? " (override)" : " (scheduled)")
			<< " | zeroSumWrappers: " << runtime.zeroSumRewards.size()
			<< " | wandb: " << (config.sendMetrics && !config.renderMode ? config.metricsProjectName : "off"));
		if (!config.skillTracker.enabled) {
			RG_LOG("Checkpoint ELO: disabled in P" << activePhase << " (anchor ladder starts in P2 at "
				<< Carnage::Training::kPhase1EndTimesteps << " steps, every "
				<< Carnage::Training::kEvalTimesteps << " steps).");
		} else {
			RG_LOG("Checkpoint ELO: every " << Carnage::Training::kEvalTimesteps << " timesteps; "
				<< ((nextoAnchor && nextoAnchor->IsLoaded())
					? ("in-process progressive anchor ladder [" + nextoAnchor->LadderSummary() + "] (" + std::to_string(std::max(1, nextoGames)) + "x 300s 1v1 per rung, stop on first fail).")
					: "built-in anchored 1v1 self-play ELO (multi-anchor MLE, frozen anchor ratings)."));
		}
		RG_LOG("Reward metrics sink: " << (runtime.writeCsvMetrics ? runtime.rewardMetricsPath.string() : "W&B only (CSV disabled)"));

		learner.Start();
		if (!runtime.hasEntropyScaleOverride)
			SaveEntropyControllerState(runtime.entropyStatePath, runtime.entropyController);
		runtime.countedTimesteps = learner.totalTimesteps;
		iterationsRan += (learner.totalIterations - startIterations);
		FlushRewardInterval(runtime.countedTimesteps);
		runtime.rewardMetrics = {};
		const bool canAdvanceStage = autoPhase
			&& stageMaxTimesteps > 0
			&& (runMaxTimesteps == 0 || stageMaxTimesteps < runMaxTimesteps)
			&& runtime.countedTimesteps >= stageMaxTimesteps
			&& (maxIterations <= 0 || iterationsRan < static_cast<uint64_t>(maxIterations));
		if (canAdvanceStage)
			continue;
		break;
	}
	return EXIT_SUCCESS;
}
