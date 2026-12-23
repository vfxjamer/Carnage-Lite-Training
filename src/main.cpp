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
#include "ReplayStateSetter.h"
#include "TieredSkillEvaluator.h"

using namespace GGL;
using namespace RLGC;

namespace {
	// Optional W&B API key slot for private builds (leave empty on public remotes).
	constexpr const char* kDefaultWandbApiKey = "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";
	constexpr const char* kDefaultWandbRunID = "carnage-v1.1";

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
		std::string blueMeanPrefix;
		std::string blueEpTotalPrefix;
		std::string blueFirePrefix;
		std::string blueSharePrefix;
		std::string orangeMeanPrefix;
		std::string orangeEpTotalPrefix;
		std::string orangeFirePrefix;
		std::string orangeSharePrefix;
		EpisodeMetricReward* metric = nullptr;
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

	PhaseSettings GetPhaseSettings(int phase) {
		switch (phase) {
		case 1: return { 50'000, 25'000, 2e-4f, 2e-4f, 0.99f };
		case 2: return { 300'000, 25'000, Carnage::Training::kPhase2PolicyLR, Carnage::Training::kPhase2EarlyCriticLR, 0.993f };
		case 3: return { 200'000, 25'000, 1e-4f, 1e-4f, 0.99f };
		case 4: return { 300'000, 25'000, 0.8e-4f, 0.8e-4f, 0.995f };
		case 5: return { 400'000, 25'000, 0.8e-4f, 0.8e-4f, 0.999f };
		default: throw std::invalid_argument("Phase must be between 1 and 5");
		}
	}

	std::vector<WeightedReward> MakeRewards(
		int phase,
		const std::shared_ptr<KickoffOnlyContext>& kickoffOnlyCtx,
		float teamSpirit,
		uint64_t totalTimesteps = 0
	) {
		std::vector<WeightedReward> result;
		const auto earlyWeights = Carnage::Training::GetEarlyPhaseRewardWeights(phase);
		auto add = [&](const char* name, Reward* reward, float weight, float opponentScale = 0.f) {
			if (opponentScale > 0.f)
				reward = new ZeroSumReward(reward, teamSpirit, opponentScale);
			result.emplace_back(new EpisodeMetricReward(name, reward, weight), weight);
		};

		if (phase == 1) {
			add("TouchBall", new TouchBallReward(), earlyWeights.touchBall);
			add("SpeedTowardBall", new SpeedTowardBallReward(), earlyWeights.speedTowardBall);
			add("FaceBall", new FaceBallReward(), earlyWeights.faceBall);
			add("InAir", new AirReward(), earlyWeights.inAir);
			if (kickoffOnlyCtx)
				add("KickoffOnlyGoal", new KickoffOnlyGoalReward(kickoffOnlyCtx, earlyWeights.concedeScale), 130.f);
			return result;
		}

		if (phase == 2) {
			const float waveDashWeight = Carnage::Training::ScheduledWaveDashWeight(totalTimesteps);
			const float wallWaveDashWeight = Carnage::Training::ScheduledWallWaveDashWeight(totalTimesteps);
			add("TouchBall", new StrongTouchReward(), earlyWeights.touchBall, 1.0f);
			if (earlyWeights.inAir > 0.f)
				add("InAir", new AirReward(), earlyWeights.inAir);
			add("Energy", new EnergyReward(), 0.2f);
			add("GoalAndConcede", new GoalReward(earlyWeights.concedeScale), earlyWeights.goalWeight);
			if (kickoffOnlyCtx)
				add("KickoffOnlyGoal", new KickoffOnlyGoalReward(kickoffOnlyCtx, earlyWeights.concedeScale), earlyWeights.goalWeight);
			add("GoalSpeed", new GoalSpeedReward(), 25.0f);
			add("SaveBoost", new BoostAmountReward(), 0.1f);
			add("AirDribbleGoal", new AirDribbleGoalReward(-0.8f, true), 20.0f);
			add("BoostPickup", new CarnageBoostPickupReward(), 10.0f, 1.0f);
			add("wave dash", new WaveDashReward(), waveDashWeight);
			add("wall wavedash", new WallWaveDashReward(), wallWaveDashWeight);
			add("SupersonicBurst", new SupersonicBurstTickDecayReward(), 2.0f);
			add("SupersonicBoostWaste", new SupersonicBoostWastePenalty(), 0.25f);
			add("WallClimbCarry", new LowBoostAboveCrossbarGate(new WallClimbCarryReward(300.f), 0.f), 0.5f, 0.8f);
			add("WallAirDribbleSetup", new LowBoostAboveCrossbarGate(new WallAirDribbleSetupReward(300.f), 0.f), 3.0f, 0.8f);
			add("AirDribbleChase", new LowBoostAboveCrossbarGate(new AirDribbleChaseReward(250.f, true), 0.f), 1.0f, 0.8f);
			add("AirTouch", new AerialContactReward(), earlyWeights.airTouch, 0.8f);
			add("Demo", new CarnageDemoReward(), 8.0f, 0.8f);
			add("Bump", new CarnageBumpReward(), 4.0f, 0.8f);
			add("TeammateBump", new TeammateBumpPenalty(), 0.25f);
			return result;
		}

		const bool phase3 = phase == 3;
		const bool phase4 = phase == 4;
		add("StrongTouch", new StrongTouchReward(), phase3 ? 15.f : phase4 ? 10.f : 8.f);
		add("SpeedTowardBall", new SpeedTowardBallReward(), phase3 ? 0.3f : 0.2f);
		add("FaceBall", new FaceBallReward(), phase3 ? 0.03f : 0.02f);
		add("Energy", new EnergyReward(), 0.10f, 1.0f);
		add("BallVelocityTowardGoal", new VelocityBallToGoalReward(), 1.5f);
		add("GoalAndConcede", new GoalReward(-0.8f), 60.f);
		add("GoalSpeed", new GoalSpeedReward(), 10.f);
		add("AirDribbleGoal", new AirDribbleGoalReward(-0.8f, true), 25.f);
		add("BoostPickup", new PickupBoostReward(), 3.f);
		add("SupersonicSpeedup", new SupersonicSpeedupReward(), 5.0f);
		add("SupersonicBoostWaste", new SupersonicBoostWastePenalty(), 0.1f);
		add("AirShot", new AirShotReward(), 15.f, 0.8f);
		add("FlipReset", new FlipResetReward(), 6.0f);
		add("FlipResetStrike", new FlipResetStrikeReward(450.f, 72ULL, 0.15f), 15.f);
		add("AirTouch", new AerialContactReward(), phase3 || phase4 ? 18.75f : 11.25f, 0.8f);
		add("DemoOrBump", new DemoBumpReward(), 10.f);
		if (kickoffOnlyCtx)
			add("KickoffOnlyGoal", new KickoffOnlyGoalReward(kickoffOnlyCtx, -0.8f), 60.f);
		return result;
	}

	StateSetter* MakeStateSetter(
		int phase,
		const std::shared_ptr<const ReplayDataset>& replayDataset,
		const std::shared_ptr<KickoffOnlyContext>& kickoffOnlyCtx,
		bool forceKickoffOnly = false
	) {
		auto random = [] { return new RandomState(true, true, false); };
		auto kickoff = [] { return new KickoffState(); };
		auto kickoffOnly = [&] { return new KickoffOnlyState(kickoffOnlyCtx); };
		if (forceKickoffOnly) {
			return new KickoffOnlyDispatchSetter(kickoffOnly(), kickoffOnlyCtx);
		}
		const bool hasReplays = replayDataset && !replayDataset->Empty();
		auto replaySetter = [&]() {
			return new ReplayStateSetter(
				replayDataset,
				std::unique_ptr<StateSetter>(new RandomState(true, true, false))
			);
		};

		switch (phase) {
		case 1:
			return random();
		case 2: {
			StateSetter* airDribble = new CombinedState({
				{ new KaiyotechGroundAirDribbleState(), 50.f },
				{ new WallAirDribbleState(), 50.f }
			});
			return hasReplays
				? new CombinedState({
					{ replaySetter(), 25.f },
					{ kickoff(), 25.f },
					{ new KaiyotechWallFlipResetState(), 25.f },
					{ airDribble, 25.f }
				})
				: new CombinedState({
					{ random(), 25.f },
					{ kickoff(), 25.f },
					{ new KaiyotechWallFlipResetState(), 25.f },
					{ airDribble, 25.f }
				});
		}
		case 3:
			if (hasReplays) {
				return new CombinedState({
					{ replaySetter(), 50.f },
					{ kickoff(), 30.f },
					{ random(), 20.f }
				});
			}
			return new CombinedState({ { random(), 50.f }, { kickoff(), 50.f } });
		case 4:
			if (hasReplays) {
				return new CombinedState({
					{ replaySetter(), 50.f },
					{ kickoff(), 30.f },
					{ new SetPlayState(), 10.f },
					{ random(), 10.f }
				});
			}
			return new CombinedState({
				{ kickoff(), 70.f },
				{ random(), 20.f },
				{ new SetPlayState(), 10.f }
			});
		case 5:
			if (hasReplays) {
				return new CombinedState({
					{ replaySetter(), 50.f },
					{ kickoff(), 30.f },
					{ new ProceduralMidGameState(), 20.f }
				});
			}
			return new CombinedState({
				{ kickoff(), 50.f },
				{ new ProceduralMidGameState(), 50.f }
			});
		default:
			throw std::invalid_argument("Phase must be between 1 and 5");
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
			for (const auto& weighted : rewVec) {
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
				const std::string bluePrefix = "Rewards/" + cached.name + "/Blue/";
				const std::string orangePrefix = "Rewards/" + cached.name + "/Orange/";
				cached.blueMeanPrefix = bluePrefix + "MeanPerPlayerStep";
				cached.blueEpTotalPrefix = bluePrefix + "EpisodeTotalPerPlayer";
				cached.blueFirePrefix = bluePrefix + "FirePercent";
				cached.blueSharePrefix = bluePrefix + "ShareAbsoluteReward";
				cached.orangeMeanPrefix = orangePrefix + "MeanPerPlayerStep";
				cached.orangeEpTotalPrefix = orangePrefix + "EpisodeTotalPerPlayer";
				cached.orangeFirePrefix = orangePrefix + "FirePercent";
				cached.orangeSharePrefix = orangePrefix + "ShareAbsoluteReward";
				cached.metric = metric;
				dst.push_back(std::move(cached));
			}
			runtime.pendingArenaRecords[i].episodeStats.reserve(dst.size());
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
				std::array<double, 2> teamAbsoluteTotals = {};
				const size_t n = std::min(metrics.size(), rec.episodeStats.size());
				for (size_t k = 0; k < n; k++) {
					const auto& episodeStats = rec.episodeStats[k];
					runtime.rewardMetrics.AddEpisode(metrics[k].name, episodeStats);
					for (int teamIndex = 0; teamIndex < 2; teamIndex++)
						teamAbsoluteTotals[teamIndex] += episodeStats.teams[teamIndex].weightedAbsoluteTotal;
				}
				for (size_t k = 0; k < n; k++) {
					for (int teamIndex = 0; teamIndex < 2; teamIndex++) {
						const auto& stats = rec.episodeStats[k].teams[teamIndex];
						if (!stats.sampleCount)
							continue;
						const bool isBlue = (teamIndex == 0);
						report.AddAvg(isBlue ? metrics[k].blueMeanPrefix : metrics[k].orangeMeanPrefix, stats.MeanPerPlayerStep());
						report.AddAvg(isBlue ? metrics[k].blueEpTotalPrefix : metrics[k].orangeEpTotalPrefix, stats.EpisodeTotalPerPlayer());
						report.AddAvg(isBlue ? metrics[k].blueFirePrefix : metrics[k].orangeFirePrefix, stats.FirePercent());
						report.AddAvg(isBlue ? metrics[k].blueSharePrefix : metrics[k].orangeSharePrefix, teamAbsoluteTotals[teamIndex] > 0
							? stats.weightedAbsoluteTotal / teamAbsoluteTotals[teamIndex]
							: 0);
					}
				}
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
		if (runtime.phase == 2 && learner) {
			if (!runtime.hasPolicyTempOverride) {
				learner->SetPolicyTemperature(
					Carnage::Training::Phase2PolicyTemperature(runtime.countedTimesteps)
				);
			}
			if (!runtime.hasPolicyLROverride) {
				const float targetCriticLR =
					Carnage::Training::Phase2CriticLR(runtime.countedTimesteps);
				if (learner->config.ppo.criticLR != targetCriticLR)
					learner->SetLearningRates(learner->config.ppo.policyLR, targetCriticLR);
			}
		}
	}
}

int main(int argc, char* argv[]) {
	std::string meshesPath = "collision_meshes";
	std::string deviceStr = "cpu";
	std::string requestedMode = "auto";
	int phase = 1;
	int numGames = 256;
	int64_t maxTotalTimesteps = 0;
	int64_t maxIterations = 0;
	int64_t modeStartTimesteps = -1;
	int64_t rewardMetricsInterval = static_cast<int64_t>(Carnage::Training::kRewardMetricsIntervalTimesteps);
	float policyLROverride = 0;
	std::string saveDir = "checkpoints";
	std::string replayArg = "auto";
	bool renderMode = true;
	bool arenaHostMode = false;
	bool forceKickoffOnly = false;
	bool autoPhase = false;
	bool disableWandb = false;
	bool writeCsvMetrics = false;
	std::string wandbProject = "Carnage-Lite-Training";
	std::string wandbRunName = "Carnage-Lite-Training";
	std::string wandbRunID;
	std::string wandbApiKey;
	std::optional<bool> precisionAmpOverride;
	std::optional<float> entropyScaleOverride;
	std::optional<float> policyTempOverride;
	std::optional<float> teamSpiritOverride;
	Carnage::Eval::TieredSkillConfig tieredConfig;
	tieredConfig.executablePath = argc > 0 && argv[0] ? std::filesystem::path(argv[0]) : std::filesystem::path("Carnage");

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
			else if (arg == "--replays") replayArg = nextArg(i, "--replays");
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
		RG_LOG("--phase must be between 1 and 5; --games and --reward-metrics-interval must be positive");
		return EXIT_FAILURE;
	}
	if (deviceStr != "cpu" && deviceStr != "cuda" && deviceStr != "auto") {
		RG_LOG("--device must be cpu, cuda, or auto");
		return EXIT_FAILURE;
	}
	if (requestedMode != "auto" && requestedMode != "mixed" && requestedMode != "1v1" && requestedMode != "2v2") {
		RG_LOG("--mode must be auto, mixed, 1v1, or 2v2");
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

	const bool mixedMode = (requestedMode == "auto" || requestedMode == "mixed");
	const uint64_t latestCheckpoint = FindLatestCheckpointStep(saveDir);
	auto computeNum1v1Arenas = [&](uint64_t totalTimesteps) -> int {
		if (requestedMode == "2v2") return 0;
		if (requestedMode == "1v1") return numGames;
		return static_cast<int>(std::lround(
			static_cast<double>(numGames) * Carnage::Training::MixedMode1v1Fraction(totalTimesteps)
		));
	};
	int num1v1Arenas = computeNum1v1Arenas(latestCheckpoint);
	int num2v2Arenas = numGames - num1v1Arenas;
	runtime.hasTeamSpiritOverride = teamSpiritOverride.has_value();
	runtime.teamSpiritOverride = teamSpiritOverride.value_or(0.f);
	const float teamSpirit = runtime.hasTeamSpiritOverride
		? runtime.teamSpiritOverride
		: Carnage::Training::ScheduledTeamSpirit(latestCheckpoint);
	runtime.mode = (requestedMode == "2v2")
		? Carnage::Training::GameMode::TwoVTwo
		: Carnage::Training::GameMode::OneVOne;
	const int initialPhase = Carnage::Training::EffectivePhaseAt(phase, latestCheckpoint, autoPhase);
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


	std::shared_ptr<const ReplayDataset> replayDataset;
	if (replayArg != "none" && replayArg != "off") {
		try {
			const auto resolvedReplayPath = ResolveReplayDatasetPath(replayArg);
			if (resolvedReplayPath.empty()) {
				RG_LOG("No replay dataset found; Phase " << Carnage::Training::PhaseDisplayName(initialPhase)
					<< " will use procedural fallback state setting.");
			} else {
				auto loaded = std::make_shared<ReplayDataset>();
				RG_LOG("Loading SSL replay dataset: " << resolvedReplayPath.string());
				if (!loaded->LoadFromFile(resolvedReplayPath)) {
					RG_LOG("Failed to load replay dataset from: " << resolvedReplayPath.string());
					return EXIT_FAILURE;
				}
				const auto& stats = loaded->Stats();
				RG_LOG("Loaded " << stats.validFramesLoaded << " / " << stats.totalFramesInFile
					<< " valid SSL replay frames (skipped zero-car=" << stats.skippedZeroCar
					<< ", out-of-play=" << stats.skippedOutOfPlay
					<< ", invalid=" << stats.skippedBadQuatOrNan << ')');
				replayDataset = std::move(loaded);
			}
		} catch (const std::exception& e) {
			RG_LOG("Invalid --replays dataset: " << e.what());
			return EXIT_FAILURE;
		}
	}

	RG_LOG("Carnage-Lite");
	RG_LOG("Mode: " << (mixedMode
		? ("mixed (" + std::to_string(num1v1Arenas) + " 1v1 / " + std::to_string(num2v2Arenas) + " 2v2)")
		: ModeName(runtime.mode))
		<< " | teamSpirit: " << teamSpirit
		<< " | phase: " << Carnage::Training::PhaseDisplayName(initialPhase)
		<< " | checkpoint step: " << latestCheckpoint);

	SetEnvVar("ROCKETGPU_COLLISION_MESH_DIR", meshesPath);
	RocketSim::Init(meshesPath);

	const uint64_t runMaxTimesteps = Carnage::Training::BoundedRunTimesteps(maxTotalTimesteps);
	uint64_t iterationsRan = 0;

	while (runMaxTimesteps == 0 || runtime.countedTimesteps < runMaxTimesteps) {
		const int activePhase = Carnage::Training::EffectivePhaseAt(phase, runtime.countedTimesteps, autoPhase);
		runtime.phase = activePhase;
		num1v1Arenas = computeNum1v1Arenas(runtime.countedTimesteps);
		num2v2Arenas = numGames - num1v1Arenas;
		uint64_t stageMaxTimesteps = Carnage::Training::PhaseRunLimitTimesteps(
			activePhase, runMaxTimesteps, autoPhase
		);
		if (mixedMode
			&& runtime.countedTimesteps < Carnage::Training::kMixedSplitChangeTimesteps
			&& (stageMaxTimesteps == 0 || stageMaxTimesteps > Carnage::Training::kMixedSplitChangeTimesteps)) {
			stageMaxTimesteps = Carnage::Training::kMixedSplitChangeTimesteps;
		}
		if (activePhase == 2
			&& runtime.countedTimesteps < Carnage::Training::kDashBoostEndTimesteps
			&& (stageMaxTimesteps == 0 || stageMaxTimesteps > Carnage::Training::kDashBoostEndTimesteps)) {
			stageMaxTimesteps = Carnage::Training::kDashBoostEndTimesteps;
		}
		if (mixedMode) {
			RG_LOG("Mixed arena split: " << num1v1Arenas << " 1v1 / " << num2v2Arenas << " 2v2"
				<< " (at " << runtime.countedTimesteps << " timesteps; stage limit " << stageMaxTimesteps << ")");
		}

		if (forceKickoffOnly) {
			RG_LOG("State setter: 100% StateSetter.Kickoff.Only");
		} else if (activePhase == 1) {
			RG_LOG("State setter: 100% Random");
		} else if (activePhase == 2) {
			RG_LOG("State setter: " << (replayDataset && !replayDataset->Empty()
				? "25% SSL replays / 25% Kickoff / 25% KaiyotechFlipReset / 25% AirDribble"
				: "25% Random / 25% Kickoff / 25% KaiyotechFlipReset / 25% AirDribble"));
		}

		const uint64_t stageStartTimesteps = runtime.countedTimesteps;
		auto envCreateFunc = [activePhase, num1v1Arenas, teamSpirit, replayDataset, forceKickoffOnly, stageStartTimesteps](int arenaIdx) -> EnvCreateResult {
			EnvCreateResult result = {};
			result.arena = Arena::Create(GameMode::SOCCAR);
			const int arenaPlayersPerTeam = (arenaIdx < num1v1Arenas) ? 1 : 2;
			for (int i = 0; i < arenaPlayersPerTeam; i++) {
				result.arena->AddCar(Team::BLUE);
				result.arena->AddCar(Team::ORANGE);
			}
			auto kickoffOnlyCtx = forceKickoffOnly
				? std::make_shared<RLGC::KickoffOnlyContext>()
				: nullptr;
			result.actionParser = new CarnageAction();
			result.obsBuilder = new DefaultObsPadded(2);
			result.stateSetter = MakeStateSetter(activePhase, replayDataset, kickoffOnlyCtx, forceKickoffOnly);
			result.terminalConditions = {
				new NoTouchCondition(6)
			};
			// Phase 1 has no GoalReward; terminating on goals would create an implicit -gamma*V(s') goal penalty.
			if (activePhase != 1)
				result.terminalConditions.push_back(new GoalScoreCondition());
			if (kickoffOnlyCtx)
				result.terminalConditions.push_back(new KickoffOnlyTerminalCondition(kickoffOnlyCtx));
			result.rewards = MakeRewards(activePhase, kickoffOnlyCtx, teamSpirit, stageStartTimesteps);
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
		config.checkpointsToKeep = 10;
		config.tsPerSave = Carnage::Training::kCheckpointTimesteps;
		config.tsPerVersion = Carnage::Training::kCheckpointTimesteps;
		config.maxOldVersions = 32;
		config.maxTotalTimesteps = static_cast<int64_t>(stageMaxTimesteps);
		config.maxIterations = maxIterations > 0
			? std::max<int64_t>(1, maxIterations - static_cast<int64_t>(iterationsRan))
			: 0;
		config.randomSeed = 123;
		config.standardizeReturns = true;
		config.addRewardsToMetrics = true;
		config.sendMetrics = !disableWandb;
		config.metricsProjectName = wandbProject;
		config.metricsGroupName = "carnage-lite";
		config.metricsRunName = wandbRunName;
		config.metricsRunID = wandbRunID;
		config.writeCsvMetrics = resolvedWriteCsv;
		config.savePolicyVersions = true;
		config.skillTracker.enabled = true;
		config.skillTracker.num1v1Arenas = 50;
		config.skillTracker.num2v2Arenas = 50;
		config.skillTracker.numArenas = 100;
		config.skillTracker.simTime = 300.f;
		config.skillTracker.maxSimTime = 300.f;
		config.skillTracker.ratingInc = 16.f;
		config.skillTracker.initialRating = 450.f;
		config.skillTracker.deterministic = true;
		config.skillTracker.updateOnNewVersion = true;
		config.skillTracker.evalTimestepInterval = Carnage::Training::kEvalTimesteps;
		if (tieredConfig.enabled) {
			RG_LOG("Note: RLBot v5 external tiered ELO is disabled; using built-in GGL 1v1 and 2v2 ratings only.");
		}

		const auto phaseSettings = GetPhaseSettings(activePhase);
		config.ppo.tsPerItr = phaseSettings.timestepsPerIteration;
		config.ppo.batchSize = phaseSettings.timestepsPerIteration;
		config.ppo.miniBatchSize = phaseSettings.miniBatchSize;
		config.ppo.epochs = 2;
		runtime.hasEntropyScaleOverride = entropyScaleOverride.has_value();
		config.ppo.entropyScale = entropyScaleOverride.value_or(activePhase == 2 ? 0.025f : 0.02f);
		config.ppo.maskEntropy = (activePhase == 2);
		runtime.hasPolicyTempOverride = policyTempOverride.has_value();
		config.ppo.policyTemperature = policyTempOverride.value_or(
			activePhase == 2
				? Carnage::Training::Phase2PolicyTemperature(runtime.countedTimesteps)
				: 1.0f
		);
		config.ppo.clipRange = 0.2f;
		config.ppo.gaeGamma = phaseSettings.gamma;
		config.ppo.gaeLambda = 0.95f;
		config.ppo.policyLR = policyLROverride > 0 ? policyLROverride : phaseSettings.policyLR;
		config.ppo.criticLR = policyLROverride > 0
			? policyLROverride
			: (activePhase == 2 ? Carnage::Training::Phase2CriticLR(runtime.countedTimesteps) : phaseSettings.criticLR);
		runtime.hasPolicyLROverride = (policyLROverride > 0);
		config.ppo.sharedHead = {};
		config.ppo.useHalfPrecision = precisionAmpOverride.value_or(deviceStr != "cpu");
		config.ppo.policy.layerSizes = { 2048, 2048, 1024 };
		config.ppo.critic.layerSizes = { 2048, 2048, 1024 };
		config.ppo.policy.addLayerNorm = true;
		config.ppo.critic.addLayerNorm = true;
		config.ppo.policy.activationType = ModelActivationType::RELU;
		config.ppo.critic.activationType = ModelActivationType::RELU;
		config.ppo.policy.optimType = ModelOptimType::ADAM;
		config.ppo.critic.optimType = ModelOptimType::ADAM;

		Learner learner(envCreateFunc, config);
		InitArenaMetricCache(&learner);
		learner.SetFusedStepHooks(RecordArenaStepHook, FusedStepCallback);
		learner.SetBeforeIterCallback([](Learner*, uint64_t totalTimesteps, Report& report) {
			const float targetTeamSpirit = runtime.hasTeamSpiritOverride
				? runtime.teamSpiritOverride
				: Carnage::Training::ScheduledTeamSpirit(totalTimesteps);
			UpdateTeamSpirit(targetTeamSpirit);
			report["Training/TeamSpirit"] = targetTeamSpirit;
		});
		runtime.countedTimesteps = learner.totalTimesteps;
		const float activeTeamSpirit = runtime.hasTeamSpiritOverride
			? runtime.teamSpiritOverride
			: Carnage::Training::ScheduledTeamSpirit(runtime.countedTimesteps);
		UpdateTeamSpirit(activeTeamSpirit);
		const uint64_t startIterations = learner.totalIterations;
		if (activePhase == 2) {
			if (!runtime.hasPolicyTempOverride)
				learner.SetPolicyTemperature(Carnage::Training::Phase2PolicyTemperature(runtime.countedTimesteps));
			if (!runtime.hasPolicyLROverride)
				learner.SetLearningRates(config.ppo.policyLR, config.ppo.criticLR);
		}
		const uint64_t parameterCount = learner.GetModelParameterCount();
		RG_LOG("Phase " << Carnage::Training::PhaseDisplayName(activePhase)
			<< " | Observation size: " << learner.obsSize
			<< " | action count: " << learner.numActions);
		RG_LOG("Policy + critic parameters: " << parameterCount
			<< " | entropyScale: " << learner.config.ppo.entropyScale
			<< " | policyTemp: " << learner.config.ppo.policyTemperature
			<< " | batch: " << learner.config.ppo.batchSize
			<< " | LR: " << learner.config.ppo.policyLR << "/" << learner.config.ppo.criticLR
			<< " | waveDash: " << Carnage::Training::ScheduledWaveDashWeight(runtime.countedTimesteps)
			<< " | wallWaveDash: " << Carnage::Training::ScheduledWallWaveDashWeight(runtime.countedTimesteps)
			<< " | teamSpirit: " << activeTeamSpirit
			<< (runtime.hasTeamSpiritOverride ? " (override)" : " (scheduled)")
			<< " | zeroSumWrappers: " << runtime.zeroSumRewards.size()
			<< " | wandb: " << (config.sendMetrics && !config.renderMode ? config.metricsProjectName : "off"));
		RG_LOG("Checkpoint ELO: every 75,000,000 timesteps; built-in GGL self-play ratings (50x 300s 1v1 + 50x 300s 2v2, separate W&B metrics).");
		RG_LOG("Reward metrics sink: " << (runtime.writeCsvMetrics ? runtime.rewardMetricsPath.string() : "W&B only (CSV disabled)"));

		learner.Start();
		runtime.countedTimesteps = learner.totalTimesteps;
		iterationsRan += (learner.totalIterations - startIterations);
		FlushRewardInterval(runtime.countedTimesteps);
		runtime.rewardMetrics = {};
		const bool canAdvanceStage = (mixedMode || activePhase == 2)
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
