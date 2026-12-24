#include "PolicyVersionManager.h"
#include <nlohmann/json.hpp>

#include <GigaLearnCPP/Util/Timer.h>
#include <GigaLearnCPP/Util/Utils.h>
#include "TrainingSchedule.h"

#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>

#include <private/GigaLearnCPP/PPO/PPOLearner.h>
#include <private/GigaLearnCPP/Util/WelfordStat.h>
#include <private/GigaLearnCPP/Util/CPUKernels.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>

#ifdef RG_CUDA_SUPPORT
namespace {
	struct SkillEvalCudaState {
		std::unique_ptr<GGL::Model> oldPolicyClone;
		std::unique_ptr<GGL::Model> oldSharedClone;
		std::unique_ptr<c10::cuda::CUDAStream> evalStream;
		std::unique_ptr<at::cuda::CUDAGraph> evalGraph;
		at::cuda::MempoolId_t evalMempool{ 0, 0 };
		bool graphCaptured = false;

		const void* newPolicyDataPtr = nullptr;
		const void* newSharedDataPtr = nullptr;
		c10::DeviceIndex deviceIdx = -1;
		int obsSize = 0;
		int numActions = 0;
		int numPlayers = 0;
		int numNew = 0;
		int numOld = 0;
		bool useHalfPrec = false;
		bool standardizeObs = false;
		bool deterministic = false;

		float appliedInvTemp = 0.0f;
		torch::Tensor gpuInvTemp;
		torch::Tensor gpuMean;
		torch::Tensor gpuInvStd;
		torch::Tensor gpuOldMean;
		torch::Tensor gpuOldInvStd;

		torch::Tensor staticObs;
		torch::Tensor staticMasks;
		torch::Tensor staticNewIdx;
		torch::Tensor staticOldIdx;
		torch::Tensor staticUniformNew;
		torch::Tensor staticUniformOld;
		torch::Tensor staticCombinedActions;

		torch::Tensor cpuPinnedObs;
		torch::Tensor cpuPinnedMasks;
		torch::Tensor cpuPinnedActions;

		void ResetGraph() {
			if (evalGraph) {
				evalGraph->reset();
				evalGraph.reset();
			}
			graphCaptured = false;
		}
	};

	std::mutex& GetSkillEvalCudaMutex() {
		static std::mutex mtx;
		return mtx;
	}

	std::unordered_map<const GGL::PolicyVersionManager*, std::unique_ptr<SkillEvalCudaState>>& GetSkillEvalCudaMap() {
		static std::unordered_map<const GGL::PolicyVersionManager*, std::unique_ptr<SkillEvalCudaState>> map;
		return map;
	}

	SkillEvalCudaState& GetOrCreateSkillEvalCudaState(const GGL::PolicyVersionManager* mgr) {
		std::lock_guard<std::mutex> lock(GetSkillEvalCudaMutex());
		auto& ptr = GetSkillEvalCudaMap()[mgr];
		if (!ptr)
			ptr = std::make_unique<SkillEvalCudaState>();
		return *ptr;
	}

	void DestroySkillEvalCudaState(const GGL::PolicyVersionManager* mgr) {
		std::lock_guard<std::mutex> lock(GetSkillEvalCudaMutex());
		GetSkillEvalCudaMap().erase(mgr);
	}
}
#endif

using namespace nlohmann;

namespace {
	std::string RankFrom1v1Elo(float elo) {
		struct RankThreshold {
			float ceiling;
			const char* name;
		};
		static constexpr RankThreshold kThresholds[] = {
			{ 115.f, "Bronze 1" },
			{ 175.f, "Bronze 2" },
			{ 235.f, "Bronze 3" },
			{ 295.f, "Silver 1" },
			{ 355.f, "Silver 2" },
			{ 415.f, "Silver 3" },
			{ 475.f, "Gold 1" },
			{ 555.f, "Gold 2" },
			{ 635.f, "Gold 3" },
			{ 695.f, "Platinum 1" },
			{ 755.f, "Platinum 2" },
			{ 815.f, "Platinum 3" },
			{ 875.f, "Diamond 1" },
			{ 935.f, "Diamond 2" },
			{ 995.f, "Diamond 3" },
			{ 1055.f, "Champion 1" },
			{ 1095.f, "Champion 2" },
			{ 1175.f, "Champion 3" },
			{ 1230.f, "Grand Champion 1" },
			{ 1290.f, "Grand Champion 2" },
			{ 1340.f, "Grand Champion 3" },
		};
		for (const auto& entry : kThresholds) {
			if (elo < entry.ceiling)
				return entry.name;
		}
		return "Supersonic Legend";
	}

	constexpr float kCombinedEloMin = 0.0f;
	constexpr float kCombinedEloMax = 3000.0f;
	constexpr float kCombinedEloK = 32.0f;
	constexpr float k1v1SslMmrScale = 1400.0f;

	float ClampCombinedElo(float elo) {
		return std::clamp(elo, kCombinedEloMin, kCombinedEloMax);
	}

	float GetOrInitCombinedElo(GGL::SkillRating& ratings, const std::string& eloKey = "ELO", const std::string& modeKey = "1v1") {
		auto it = ratings.data.find(eloKey);
		if (it != ratings.data.end()) {
			it->second = ClampCombinedElo(it->second);
			return it->second;
		}
		float initial = kCombinedEloMin;
		if (auto it1v1 = ratings.data.find(modeKey); it1v1 != ratings.data.end())
			initial = ClampCombinedElo(it1v1->second * (kCombinedEloMax / k1v1SslMmrScale));
		ratings.data[eloKey] = initial;
		return initial;
	}
}

GGL::PolicyVersionManager::PolicyVersionManager(
	std::filesystem::path saveFolder, int maxVersions, uint64_t tsPerVersion, 
	const SkillTrackerConfig& skillTrackerConfig, const RLGC::EnvSetConfig& envSetConfig, RenderSender* renderSender, bool keepModelsOnDevice) : 
	saveFolder(saveFolder), maxVersions(maxVersions), tsPerVersion(tsPerVersion), keepModelsOnDevice(keepModelsOnDevice),
	renderSender(renderSender) {

	skill.config = skillTrackerConfig;

	if (!std::filesystem::exists(saveFolder))
		std::filesystem::create_directories(saveFolder);

	if (skill.config.enabled && (!skill.config.externalEvaluator || skill.config.runSelfPlayWithExternal)) {
		RLGC::EnvSetConfig skillEnvSetConfig = envSetConfig;
		const int n1v1 = std::max(0, skill.config.num1v1Arenas);
		const int n2v2 = std::max(0, skill.config.num2v2Arenas);
		if (n1v1 > 0 || n2v2 > 0) {
			skillEnvSetConfig.numArenas = n1v1 + n2v2;
			skillEnvSetConfig.envCreateFn = [baseFn = envSetConfig.envCreateFn, n1v1](int idx) -> RLGC::EnvCreateResult {
				RLGC::EnvCreateResult res = baseFn(idx);
				const int targetPerTeam = (idx < n1v1) ? 1 : 2;
				int blueCount = 0, orangeCount = 0;
				if (res.arena) {
					for (auto* car : res.arena->_carsVec) {
						if (car->team == Team::BLUE) blueCount++;
						else if (car->team == Team::ORANGE) orangeCount++;
					}
				}
				if (!res.arena || blueCount != targetPerTeam || orangeCount != targetPerTeam) {
					const GameMode gm = res.arena ? res.arena->gameMode : GameMode::SOCCAR;
					delete res.arena;
					res.arena = Arena::Create(gm);
					for (int p = 0; p < targetPerTeam; p++) {
						res.arena->AddCar(Team::BLUE);
						res.arena->AddCar(Team::ORANGE);
					}
				}
				return res;
			};
		} else {
			skillEnvSetConfig.numArenas = skill.config.numArenas;
		}
		skill.envSet = new RLGC::EnvSet(skillEnvSetConfig);
		// Free original setters/terminal conditions/rewards (deduplicated) before replacing with skill tracker objects
		{
			std::set<RLGC::StateSetter*> oldSetters;
			std::set<RLGC::TerminalCondition*> oldConds;
			std::set<RLGC::Reward*> oldRewards;
			for (int i = 0; i < (int)skill.envSet->arenas.size(); i++) {
				if (skill.envSet->stateSetters[i]) oldSetters.insert(skill.envSet->stateSetters[i]);
				for (auto* c : skill.envSet->terminalConditions[i]) if (c) oldConds.insert(c);
				for (auto& wr : skill.envSet->rewards[i]) if (wr.reward) oldRewards.insert(wr.reward);
			}
			for (auto* s : oldSetters) delete s;
			for (auto* c : oldConds) delete c;
			for (auto* r : oldRewards) delete r;
		}
		for (int i = 0; i < (int)skill.envSet->arenas.size(); i++) {
			skill.envSet->rewards[i].clear();
			skill.envSet->stateSetters[i] = new RLGC::FuzzedKickoffState();
			skill.envSet->terminalConditions[i] = { new RLGC::GoalScoreCondition() };
			skill.envSet->state.terminals[i] = RLGC::TerminalType::TRUNCATED;
		}
		skill.envSet->Reset();
	} else {
		skill.envSet = NULL;
	}
}

GGL::PolicyVersionManager::~PolicyVersionManager() {
#ifdef RG_CUDA_SUPPORT
	DestroySkillEvalCudaState(this);
#endif
	for (auto& version : versions)
		version.models.Free();
	versions.clear();
	delete skill.envSet;
	skill.envSet = NULL;
}

GGL::PolicyVersion& GGL::PolicyVersionManager::AddVersion(
	ModelSet modelsToClone,
	uint64_t timesteps,
	const BatchedWelfordStat* obsStat,
	double maxObsMeanRange,
	double minObsSTD
) {
	RG_NO_GRAD;

	auto models = keepModelsOnDevice ? modelsToClone.CloneAll() : modelsToClone.CloneAll(torch::kCPU);

	auto newVersion = PolicyVersion{
		timesteps,
		models
	};

	newVersion.ratings = skill.curRatings;
	if (obsStat && obsStat->width > 0) {
		newVersion.obsMean.resize(obsStat->width);
		newVersion.obsInvStd.resize(obsStat->width);
		obsStat->GetClampedMeanAndInvStd(maxObsMeanRange, minObsSTD, newVersion.obsMean.data(), newVersion.obsInvStd.data());
		newVersion.hasObsStats = true;
	}

	versions.push_back(std::move(newVersion));

	SortVersions();

	// Remove old versions
	const size_t maxCap = (size_t)RS_MAX(1, maxVersions);
	while (versions.size() > maxCap) {
		auto& toRemove = versions[0];
		toRemove.models.Free();
		versions.erase(versions.begin());
	}

	return versions.back();
}

void GGL::PolicyVersionManager::SaveVersions() {
	RG_NO_GRAD;

	// Remove old saved versions
	std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(saveFolder);
	std::set<int64_t> keptSavedTimesteps = {};

	for (int64_t savedTimesteps : allSavedTimesteps) {
		bool matchesVersion = false;
		for (auto& version : versions)
			matchesVersion |= (savedTimesteps == (int64_t)version.timesteps);

		if (matchesVersion) {
			keptSavedTimesteps.insert(savedTimesteps);
		} else {
			std::filesystem::remove_all(saveFolder / std::to_string(savedTimesteps));
		}
	}

	for (auto& version : versions) {
		auto versionSaveFolder = saveFolder / std::to_string(version.timesteps);
		if (!keptSavedTimesteps.contains((int64_t)version.timesteps)) {
			std::filesystem::create_directories(versionSaveFolder);
			version.models.Save(versionSaveFolder, false);
		}

		{ // Save/update JSON atomically (preserves frozen anchor Elo ratings and obs normalizer stats)
			auto jsonPath = versionSaveFolder / "STATS.json";
			auto tmpJsonPath = jsonPath;
			tmpJsonPath += ".tmp";

			{
				std::ofstream fOut(tmpJsonPath, std::ios::trunc);
				RG_ASSERT(fOut.good());

				json j = {};
				j["skill_ratings"] = version.ratings.ToJSON();
				if (version.hasObsStats && !version.obsMean.empty() && version.obsMean.size() == version.obsInvStd.size()) {
					j["obs_mean"] = version.obsMean;
					j["obs_inv_std"] = version.obsInvStd;
				}
				std::string jStr = j.dump(4);
				fOut << jStr;
				fOut.flush();
				RG_ASSERT(fOut.good());
			}
			std::filesystem::rename(tmpJsonPath, jsonPath);
		}
	}
}

void GGL::PolicyVersionManager::LoadVersions(ModelSet modelsTemplate, uint64_t curTimesteps) {

	RG_NO_GRAD;

	RG_LOG("PolicyVersionManager::LoadVersions():");

	for (auto& version : versions)
		version.models.Free();
	versions.clear();

	std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(saveFolder);

	for (int64_t savedTimesteps : allSavedTimesteps) {

		if (savedTimesteps > (int64_t)curTimesteps) {
			RG_ERR_CLOSE(
				"Tried to load saved policy version that is newer than our current model (" << savedTimesteps << " > " << curTimesteps << ")!\n" <<
				"If you deleted some checkpoints, make sure to delete that far back in the saved policy versions as well");
		}
		auto path = saveFolder / std::to_string(savedTimesteps);
		auto models = keepModelsOnDevice ? modelsTemplate.EmptyCloneAll() : modelsTemplate.EmptyCloneAll(torch::kCPU);
		models.Load(path, false, false);
		versions.push_back(PolicyVersion{ static_cast<uint64_t>(savedTimesteps), models, skill.curRatings });
		PolicyVersion& version = versions.back();

		{ // Load JSON
			// TODO: Repetitive
			auto jsonPath = path / "STATS.json";
			std::ifstream fIn(jsonPath);
			RG_ASSERT(fIn.good());

			json j = json::parse(fIn);
			if (j.contains("skill_ratings"))
				version.ratings.ReadFromJSON(j["skill_ratings"]);
			if (j.contains("obs_mean") && j.contains("obs_inv_std")
				&& j["obs_mean"].is_array() && j["obs_inv_std"].is_array()
				&& j["obs_mean"].size() == j["obs_inv_std"].size()
				&& !j["obs_mean"].empty()) {
				version.obsMean = j["obs_mean"].get<std::vector<float>>();
				version.obsInvStd = j["obs_inv_std"].get<std::vector<float>>();
				version.hasObsStats = true;
			}
		}
	}

	SortVersions();
	const size_t maxCap = (size_t)RS_MAX(1, maxVersions);
	while (versions.size() > maxCap) {
		auto& toRemove = versions[0];
		toRemove.models.Free();
		versions.erase(versions.begin());
	}

	RG_LOG(" > Loaded " << versions.size() << " versions(s)");
}

void GGL::PolicyVersionManager::SortVersions() {
	auto fnCompareVersions = [](const PolicyVersion& a, const PolicyVersion& b) {
		return a.timesteps < b.timesteps;
	};

	std::sort(versions.begin(), versions.end(), fnCompareVersions);
}

/////////////////////////////////////////////////////////////////////

void GGL::PolicyVersionManager::RunSkillMatches(PPOLearner* ppo, Report& report, const BatchedWelfordStat* obsStat, double maxObsMeanRange, double minObsSTD, uint64_t totalTimesteps) {
	RG_NO_GRAD;

	const bool hasExternal = static_cast<bool>(skill.config.externalEvaluator);
	const bool canRunSelfPlay = (!hasExternal || skill.config.runSelfPlayWithExternal) && skill.envSet && !versions.empty() && !skill.envSet->arenas.empty();

	std::future<ExternalSkillEvalResult> externalFuture;
	bool externalLaunched = false;
	float prevExternalRating = 0.0f;

	if (hasExternal) {
		const std::filesystem::path evalFolder = saveFolder / "skill_eval_current";
		bool exportedOk = false;
		try {
			std::filesystem::create_directories(evalFolder);
			auto models = ppo->GetPolicyModels();
			models.Save(evalFolder, false);
			if (obsStat) {
				nlohmann::json statsJson = {
					{ "obs_stat", obsStat->ToJSON() },
					{ "max_obs_mean_range", maxObsMeanRange },
					{ "min_obs_std", minObsSTD }
				};
				std::ofstream statsOut(evalFolder / "RUNNING_STATS.json", std::ios::trunc);
				if (statsOut.good()) {
					statsOut << statsJson.dump(2);
					statsOut.flush();
				}
			}
			exportedOk = true;
		} catch (const std::exception& e) {
			RG_LOG("Warning: Failed exporting current policy for external skill eval: " << e.what());
		}

		if (exportedOk) {
			prevExternalRating = skill.curRatings.GetRating("1v1", skill.config.initialRating);
			ExternalSkillEvalRequest req;
			req.saveFolder = saveFolder.parent_path();
			req.currentPolicyFolder = evalFolder;
			req.totalTimesteps = totalTimesteps;
			req.currentRating = prevExternalRating;

			auto evalFn = skill.config.externalEvaluator;
			externalFuture = std::async(std::launch::async, [evalFn, req]() -> ExternalSkillEvalResult {
				try {
					return evalFn(req);
				} catch (const std::exception& e) {
					RG_LOG("Warning: External skill evaluator failed: " << e.what());
					return ExternalSkillEvalResult{};
				}
			});
			externalLaunched = true;
		}
	}

	auto fnFinalizeExternal = [&]() {
		if (!externalLaunched)
			return;
		externalLaunched = false;
		ExternalSkillEvalResult res;
		try {
			res = externalFuture.get();
		} catch (const std::exception& e) {
			RG_LOG("Warning: External skill evaluator future failed: " << e.what());
			return;
		}

		if (!res.handled) {
			RG_LOG("Warning: External skill evaluator did not handle evaluation; skipping rating update.");
			return;
		}

		const float clampedRating = std::max(0.0f, res.newRating);
		skill.curRatings.data["1v1"] = clampedRating;
		const std::string rankLabel = !res.rankName.empty()
			? res.rankName
			: RankFrom1v1Elo(clampedRating);
		skill.lastRankName = rankLabel;
		const float delta = clampedRating - prevExternalRating;
		if (!res.summaryLine.empty())
			RG_LOG(" > [TieredELO] " << res.summaryLine);
		RG_LOG(" >  > 1v1 = " << clampedRating << " [" << rankLabel << "] (" << (delta >= 0.f ? "+" : "-") << std::abs(delta) << ")");
		report["Rating/1v1"] = clampedRating;
		report["Rating/1v1_Delta"] = delta;
		for (const auto& metricPair : res.extraMetrics)
			report[metricPair.first] = metricPair.second;
	};

	if (!canRunSelfPlay) {
		fnFinalizeExternal();
		return;
	}

	const size_t numArenas = skill.envSet->arenas.size();
	const std::vector<int> anchorIndices = SelectStratifiedAnchorIndices(versions.size(), 4);
	if (anchorIndices.empty()) {
		fnFinalizeExternal();
		return;
	}

	const int obsSize = skill.envSet->obsSize;
	const int numActions = skill.envSet->numActions;
	const int numPlayers = skill.envSet->state.numPlayers;
	const bool standardizeObs = (obsStat && obsStat->width == obsSize);

	std::vector<float> meanF32, invStdF32;
	if (standardizeObs) {
		meanF32.resize(obsSize);
		invStdF32.resize(obsSize);
		obsStat->GetClampedMeanAndInvStd(maxObsMeanRange, minObsSTD, meanF32.data(), invStdF32.data());
	}

	const float stepTime = skill.envSet->config.tickSkip * RLGC::CommonValues::TICK_TIME;
	const float evalSimTime = RS_MIN(skill.config.simTime, skill.config.maxSimTime);
	const int totalStepsAll = std::max(1, (int)std::lround(evalSimTime / stepTime));
	const int stepsPerAnchor = std::max(1, totalStepsAll / static_cast<int>(anchorIndices.size()));

	Timer evalTimer;
	std::map<std::string, std::vector<AnchorMatchSample>> modeAnchorSamples;
	struct ModeEvalBucket {
		int arenas = 0;
		int wins = 0;
		int draws = 0;
		int losses = 0;
		int goalsFor = 0;
		int goalsAgainst = 0;
		float prevRating = 0.f;
		float newRating = 0.f;
	};
	std::map<std::string, ModeEvalBucket> modeBuckets;

	for (size_t aIdx = 0; aIdx < anchorIndices.size(); aIdx++) {
		auto& oldVersion = versions[anchorIndices[aIdx]];
		const bool useOldObsStats = standardizeObs
			&& oldVersion.hasObsStats
			&& static_cast<int>(oldVersion.obsMean.size()) == obsSize
			&& static_cast<int>(oldVersion.obsInvStd.size()) == obsSize;
		const std::vector<float>& oldMeanF32 = useOldObsStats ? oldVersion.obsMean : meanF32;
		const std::vector<float>& oldInvStdF32 = useOldObsStats ? oldVersion.obsInvStd : invStdF32;

		skill.doContinuation = false;
		skill.curGoals = 0;
		std::fill(skill.envSet->state.terminals.begin(), skill.envSet->state.terminals.end(), RLGC::TerminalType::TRUNCATED);
		skill.envSet->Reset();

		std::vector<Team> arenaNewTeam(numArenas);
		for (size_t i = 0; i < numArenas; i++)
			arenaNewTeam[i] = (Team)((i + (size_t)skill.evalParity + aIdx) & 1);

		std::vector<int64_t> newPlayers, oldPlayers;
		newPlayers.reserve(numPlayers);
		oldPlayers.reserve(numPlayers);
		for (size_t i = 0; i < numArenas; i++) {
			auto& state = skill.envSet->state.gameStates[i];
			for (size_t j = 0; j < state.players.size(); j++) {
				int64_t playerIdx = skill.envSet->state.arenaPlayerStartIdx[i] + (int64_t)j;
				bool isNew = (state.players[j].team == arenaNewTeam[i]);
				(isNew ? newPlayers : oldPlayers).push_back(playerIdx);
			}
		}

		const int numNew = (int)newPlayers.size();
		const int numOld = (int)oldPlayers.size();

		RG_LOG("Running anchored eval (" << (aIdx + 1) << "/" << anchorIndices.size()
			<< ": " << numArenas << "x " << (int)std::lround(stepsPerAnchor * stepTime)
			<< "s vs v" << oldVersion.timesteps
			<< ", oldObs=" << (useOldObsStats ? "frozen" : "fallback") << ")...");

		std::vector<int> combinedActions(numPlayers, 0);
		std::vector<int> matchNewGoals(numArenas, 0);
		std::vector<int> matchOldGoals(numArenas, 0);
		bool anyTerminal = false;

		auto fnTallyStepGoals = [&]() {
			anyTerminal = false;
			for (size_t i = 0; i < numArenas; i++) {
				auto& gs = skill.envSet->state.gameStates[i];
				if (gs.goalScored) {
					if (RS_TEAM_FROM_Y(gs.ball.pos.y) != arenaNewTeam[i])
						matchNewGoals[i]++;
					else
						matchOldGoals[i]++;
				}
				if (skill.envSet->state.terminals[i] != 0)
					anyTerminal = true;
			}
			if (renderSender)
				renderSender->Send(skill.envSet->state.gameStates[0]);
		};

#ifdef RG_CUDA_SUPPORT
		if (ppo->device.is_cuda()) {
			c10::cuda::CUDAGuard devGuard(ppo->device);

			Model* newShared = ppo->models["shared_head"];
			Model* newPolicy = ppo->models["policy"];
			Model* oldSharedSrc = oldVersion.models["shared_head"];
			Model* oldPolicySrc = oldVersion.models["policy"];
			RG_ASSERT(newPolicy && oldPolicySrc);

			const auto newPolParams = newPolicy->parameters();
			const void* newPolPtr = newPolParams.empty() ? (const void*)newPolicy : newPolParams[0].data_ptr();
			const void* newSharedPtr = nullptr;
			if (newShared) {
				const auto sParams = newShared->parameters();
				newSharedPtr = sParams.empty() ? (const void*)newShared : sParams[0].data_ptr();
			}

			auto& cs = GetOrCreateSkillEvalCudaState(this);
			const bool needRebuild = !cs.graphCaptured
				|| cs.deviceIdx != ppo->device.index()
				|| cs.obsSize != obsSize
				|| cs.numActions != numActions
				|| cs.numPlayers != numPlayers
				|| cs.numNew != numNew
				|| cs.numOld != numOld
				|| cs.useHalfPrec != ppo->config.useHalfPrecision
				|| cs.standardizeObs != standardizeObs
				|| cs.deterministic != skill.config.deterministic
				|| cs.newPolicyDataPtr != newPolPtr
				|| cs.newSharedDataPtr != newSharedPtr;

			const float invTemp = 1.0f / std::max(1e-4f, ppo->config.policyTemperature);

			if (needRebuild) {
				cs.ResetGraph();
				cs.oldPolicyClone.reset(newPolicy->MakeClone(ppo->device));
				cs.oldSharedClone.reset(newShared ? newShared->MakeClone(ppo->device) : nullptr);

				if (!cs.evalStream)
					cs.evalStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, ppo->device.index()));
				cs.evalMempool = at::cuda::graph_pool_handle();

				auto f32Gpu = torch::TensorOptions().dtype(torch::kFloat32).device(ppo->device);
				auto u8Gpu  = torch::TensorOptions().dtype(torch::kUInt8).device(ppo->device);
				auto i64Gpu = torch::TensorOptions().dtype(torch::kInt64).device(ppo->device);
				auto i32Gpu = torch::TensorOptions().dtype(torch::kInt32).device(ppo->device);

				cs.staticObs = torch::zeros({ numPlayers, obsSize }, f32Gpu);
				cs.staticMasks = torch::ones({ numPlayers, numActions }, u8Gpu);
				cs.staticNewIdx = torch::zeros({ std::max(1, numNew) }, i64Gpu);
				cs.staticOldIdx = torch::zeros({ std::max(1, numOld) }, i64Gpu);
				cs.staticUniformNew = torch::empty({ std::max(1, numNew), numActions }, f32Gpu);
				cs.staticUniformOld = torch::empty({ std::max(1, numOld), numActions }, f32Gpu);
				cs.staticCombinedActions = torch::zeros({ numPlayers }, i32Gpu);

				cs.gpuInvTemp = torch::full({ 1 }, invTemp, f32Gpu);
				cs.appliedInvTemp = invTemp;
				cs.gpuMean = torch::zeros({ 1, obsSize }, f32Gpu);
				cs.gpuInvStd = torch::ones({ 1, obsSize }, f32Gpu);
				cs.gpuOldMean = torch::zeros({ 1, obsSize }, f32Gpu);
				cs.gpuOldInvStd = torch::ones({ 1, obsSize }, f32Gpu);

				cs.cpuPinnedObs = torch::empty({ numPlayers, obsSize }, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true));
				cs.cpuPinnedMasks = torch::empty({ numPlayers, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true));
				cs.cpuPinnedActions = torch::empty({ numPlayers }, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));

				cs.newPolicyDataPtr = newPolPtr;
				cs.newSharedDataPtr = newSharedPtr;
				cs.deviceIdx = ppo->device.index();
				cs.obsSize = obsSize;
				cs.numActions = numActions;
				cs.numPlayers = numPlayers;
				cs.numNew = numNew;
				cs.numOld = numOld;
				cs.useHalfPrec = ppo->config.useHalfPrecision;
				cs.standardizeObs = standardizeObs;
				cs.deterministic = skill.config.deterministic;
			}

			// Copy anchor opponent weights into persistent GPU clone (addresses stay fixed for CUDA Graph replay)
			{
				auto copyParamsInto = [](Model* src, Model* dst) {
					auto srcP = src->parameters();
					auto dstP = dst->parameters();
					RG_ASSERT(srcP.size() == dstP.size());
					for (size_t k = 0; k < srcP.size(); k++)
						dstP[k].copy_(srcP[k], false);
				};
				copyParamsInto(oldPolicySrc, cs.oldPolicyClone.get());
				if (oldSharedSrc && cs.oldSharedClone)
					copyParamsInto(oldSharedSrc, cs.oldSharedClone.get());
			}

			if (numNew > 0)
				cs.staticNewIdx.copy_(torch::tensor(at::ArrayRef<int64_t>(newPlayers), torch::kInt64).to(ppo->device));
			if (numOld > 0)
				cs.staticOldIdx.copy_(torch::tensor(at::ArrayRef<int64_t>(oldPlayers), torch::kInt64).to(ppo->device));

			if (standardizeObs) {
				cs.gpuMean.copy_(torch::from_blob(meanF32.data(), { 1, obsSize }, torch::kFloat32).to(ppo->device));
				cs.gpuInvStd.copy_(torch::from_blob(invStdF32.data(), { 1, obsSize }, torch::kFloat32).to(ppo->device));
				cs.gpuOldMean.copy_(torch::from_blob(const_cast<float*>(oldMeanF32.data()), { 1, obsSize }, torch::kFloat32).to(ppo->device));
				cs.gpuOldInvStd.copy_(torch::from_blob(const_cast<float*>(oldInvStdF32.data()), { 1, obsSize }, torch::kFloat32).to(ppo->device));
			}

			if (cs.appliedInvTemp != invTemp) {
				cs.gpuInvTemp.fill_(invTemp);
				cs.appliedInvTemp = invTemp;
			}

			cudaDeviceSynchronize();

			if (!cs.graphCaptured) {
				c10::cuda::CUDAStreamGuard evalGuard(*cs.evalStream);
				c10::InferenceMode inferGuard(true);

				if (!cs.deterministic) {
					cs.staticUniformNew.uniform_(1e-6f, 1.0f - 1e-6f);
					cs.staticUniformOld.uniform_(1e-6f, 1.0f - 1e-6f);
				}

				auto fnRunEvalGraph = [&]() {
					torch::Tensor newObsInput = cs.standardizeObs
						? ((cs.staticObs - cs.gpuMean) * cs.gpuInvStd)
						: cs.staticObs;
					torch::Tensor oldObsInput = cs.standardizeObs
						? ((cs.staticObs - cs.gpuOldMean) * cs.gpuOldInvStd)
						: cs.staticObs;

					auto fnInferSide = [&](Model* shared, Model* pol, const torch::Tensor& obsIn, const torch::Tensor& idx, const torch::Tensor& uniformNoise) {
						torch::Tensor sideObs = obsIn.index_select(0, idx);
						torch::Tensor sideMasks = cs.staticMasks.index_select(0, idx);
						if (shared)
							sideObs = shared->Forward(sideObs, cs.useHalfPrec);
						torch::Tensor logits = pol->Forward(sideObs, cs.useHalfPrec).to(torch::kFloat32);
						torch::Tensor maskedLogits = (logits * cs.gpuInvTemp).masked_fill(sideMasks == 0, -1e9f);
						if (cs.deterministic)
							return maskedLogits.argmax(-1).to(torch::kInt32);
						torch::Tensor gumbel = -torch::log(-torch::log(uniformNoise));
						return (maskedLogits + gumbel).argmax(-1).to(torch::kInt32);
					};

					if (cs.numNew > 0) {
						torch::Tensor newActI32 = fnInferSide(newShared, newPolicy, newObsInput, cs.staticNewIdx, cs.staticUniformNew);
						cs.staticCombinedActions.index_copy_(0, cs.staticNewIdx, newActI32);
					}
					if (cs.numOld > 0) {
						torch::Tensor oldActI32 = fnInferSide(cs.oldSharedClone.get(), cs.oldPolicyClone.get(), oldObsInput, cs.staticOldIdx, cs.staticUniformOld);
						cs.staticCombinedActions.index_copy_(0, cs.staticOldIdx, oldActI32);
					}
				};

				fnRunEvalGraph();
				cs.evalStream->synchronize();

				cs.evalGraph = std::make_unique<at::cuda::CUDAGraph>();
				cs.evalGraph->capture_begin(cs.evalMempool, cudaStreamCaptureModeThreadLocal);
				fnRunEvalGraph();
				cs.evalGraph->capture_end();
				cs.evalStream->synchronize();
				cs.graphCaptured = true;
			}

			for (int stepIdx = 0; stepIdx < stepsPerAnchor; stepIdx++) {
				if (anyTerminal) {
					skill.envSet->Reset();
					anyTerminal = false;
				}

				std::memcpy(
					cs.cpuPinnedObs.data_ptr<float>(),
					skill.envSet->state.obs.data.data(),
					(size_t)numPlayers * obsSize * sizeof(float)
				);
				std::memcpy(
					cs.cpuPinnedMasks.data_ptr<uint8_t>(),
					skill.envSet->state.actionMasks.data.data(),
					(size_t)numPlayers * numActions
				);

				skill.envSet->StepFirstHalf(true);

				{
					c10::cuda::CUDAStreamGuard evalGuard(*cs.evalStream);
					c10::InferenceMode inferGuard(true);

					cs.staticObs.copy_(cs.cpuPinnedObs, true);
					cs.staticMasks.copy_(cs.cpuPinnedMasks, true);
					if (!cs.deterministic) {
						if (numNew > 0)
							cs.staticUniformNew.uniform_(1e-6f, 1.0f - 1e-6f);
						if (numOld > 0)
							cs.staticUniformOld.uniform_(1e-6f, 1.0f - 1e-6f);
					}
					cs.evalGraph->replay();
					cs.cpuPinnedActions.copy_(cs.staticCombinedActions, true);
					cs.evalStream->synchronize();
				}

				std::memcpy(
					combinedActions.data(),
					cs.cpuPinnedActions.const_data_ptr<int32_t>(),
					(size_t)numPlayers * sizeof(int32_t)
				);

				skill.envSet->Sync();
				skill.envSet->StepSecondHalf(combinedActions, false);
				fnTallyStepGoals();
			}
		} else
#endif
		{
			Model* newShared = ppo->models["shared_head"];
			Model* newPolicy = ppo->models["policy"];
			Model* oldShared = oldVersion.models["shared_head"];
			Model* oldPolicy = oldVersion.models["policy"];
			RG_ASSERT(newPolicy && oldPolicy);

			const float invTemp = 1.0f / std::max(1e-4f, ppo->config.policyTemperature);
			std::mt19937_64 cpuRng(std::random_device{}());

			const CPUKernels::PackedMLP* newSharedMlp = newShared ? &newShared->GetOrBuildPackedMLP() : nullptr;
			const CPUKernels::PackedMLP& newPolicyMlp = newPolicy->GetOrBuildPackedMLP();
			const CPUKernels::PackedMLP* oldSharedMlp = oldShared ? &oldShared->GetOrBuildPackedMLP() : nullptr;
			const CPUKernels::PackedMLP& oldPolicyMlp = oldPolicy->GetOrBuildPackedMLP();

			const bool usePackedCpu = (!newSharedMlp || newSharedMlp->valid)
				&& newPolicyMlp.valid
				&& (!oldSharedMlp || oldSharedMlp->valid)
				&& oldPolicyMlp.valid;

			std::vector<float> normObsNew((size_t)numPlayers * obsSize);
			std::vector<float> normObsOld((size_t)numPlayers * obsSize);
			std::vector<float> sideObs, sharedBuf, scratchA, scratchB, softmaxRow((size_t)numActions);
			std::vector<uint8_t> sideMasks;
			torch::Tensor tNewPlayers = torch::tensor(at::ArrayRef<int64_t>(newPlayers), torch::kInt64);
			torch::Tensor tOldPlayers = torch::tensor(at::ArrayRef<int64_t>(oldPlayers), torch::kInt64);

			auto fnInferSideCpu = [&](
				const CPUKernels::PackedMLP* sharedMlp,
				const CPUKernels::PackedMLP& policyMlp,
				const std::vector<int64_t>& players,
				const float* allObsPtr,
				const uint8_t* allMasksPtr
			) {
				const int count = (int)players.size();
				if (count <= 0)
					return;
				sideObs.resize((size_t)count * obsSize);
				sideMasks.resize((size_t)count * numActions);
				for (int r = 0; r < count; r++) {
					int64_t srcIdx = players[r];
					std::memcpy(sideObs.data() + (size_t)r * obsSize, allObsPtr + (size_t)srcIdx * obsSize, (size_t)obsSize * sizeof(float));
					std::memcpy(sideMasks.data() + (size_t)r * numActions, allMasksPtr + (size_t)srcIdx * numActions, (size_t)numActions);
				}

				const float* headIn = sideObs.data();
				int headDim = obsSize;
				if (sharedMlp) {
					int outD = 0;
					const float* sOut = CPUKernels::EvalPackedMLP(*sharedMlp, headIn, count, headDim, scratchA, scratchB, outD);
					sharedBuf.assign(sOut, sOut + (size_t)count * outD);
					headIn = sharedBuf.data();
					headDim = outD;
				}

				int outD = 0;
				const float* logits = CPUKernels::EvalPackedMLP(policyMlp, headIn, count, headDim, scratchA, scratchB, outD);
				for (int r = 0; r < count; r++) {
					int64_t chosen = 0;
					float lp = 0.0f;
					CPUKernels::MaskedSoftmaxSampleRow(
						logits + (size_t)r * numActions,
						sideMasks.data() + (size_t)r * numActions,
						numActions, invTemp, skill.config.deterministic,
						softmaxRow.data(), chosen, lp,
						skill.config.deterministic ? 0ULL : cpuRng()
					);
					combinedActions[players[r]] = (int)chosen;
				}
			};

			for (int stepIdx = 0; stepIdx < stepsPerAnchor; stepIdx++) {
				if (anyTerminal) {
					skill.envSet->Reset();
					anyTerminal = false;
				}

				const float* obsSrcPtr = skill.envSet->state.obs.data.data();
				const float* readyObsNew = obsSrcPtr;
				const float* readyObsOld = obsSrcPtr;
				if (standardizeObs) {
					CPUKernels::StandardizeObsAVX2(
						normObsNew.data(), obsSrcPtr, meanF32.data(), invStdF32.data(),
						numPlayers, obsSize
					);
					readyObsNew = normObsNew.data();
					if (useOldObsStats) {
						CPUKernels::StandardizeObsAVX2(
							normObsOld.data(), obsSrcPtr, oldMeanF32.data(), oldInvStdF32.data(),
							numPlayers, obsSize
						);
						readyObsOld = normObsOld.data();
					} else {
						readyObsOld = readyObsNew;
					}
				} else if (!usePackedCpu) {
					std::memcpy(normObsNew.data(), obsSrcPtr, (size_t)numPlayers * obsSize * sizeof(float));
					readyObsNew = normObsNew.data();
					readyObsOld = readyObsNew;
				}
				const uint8_t* maskSrcPtr = skill.envSet->state.actionMasks.data.data();

				skill.envSet->StepFirstHalf(true);

				if (usePackedCpu) {
					fnInferSideCpu(newSharedMlp, newPolicyMlp, newPlayers, readyObsNew, maskSrcPtr);
					fnInferSideCpu(oldSharedMlp, oldPolicyMlp, oldPlayers, readyObsOld, maskSrcPtr);
				} else {
					torch::Tensor tStatesNew = torch::from_blob((void*)readyObsNew, { numPlayers, obsSize }, torch::kFloat32);
					torch::Tensor tStatesOld = torch::from_blob((void*)readyObsOld, { numPlayers, obsSize }, torch::kFloat32);
					torch::Tensor tActionMasks = torch::from_blob((void*)maskSrcPtr, { numPlayers, numActions }, torch::kUInt8);
					torch::Tensor tNewActions, tOldActions, _tLogProbs;
					PPOLearner::InferActionsFromModels(
						ppo->models, tStatesNew.index_select(0, tNewPlayers).to(ppo->device, true), tActionMasks.index_select(0, tNewPlayers).to(ppo->device, true),
						skill.config.deterministic, ppo->config.policyTemperature, ppo->config.useHalfPrecision,
						&tNewActions, &_tLogProbs
					);
					PPOLearner::InferActionsFromModels(
						oldVersion.models, tStatesOld.index_select(0, tOldPlayers).to(ppo->device, true), tActionMasks.index_select(0, tOldPlayers).to(ppo->device, true),
						skill.config.deterministic, ppo->config.policyTemperature, ppo->config.useHalfPrecision,
						&tOldActions, &_tLogProbs
					);
					auto newActionsVec = TENSOR_TO_VEC<int>(tNewActions);
					auto oldActionsVec = TENSOR_TO_VEC<int>(tOldActions);
					for (int i = 0; i < (int)newActionsVec.size(); i++)
						combinedActions[newPlayers[i]] = newActionsVec[i];
					for (int i = 0; i < (int)oldActionsVec.size(); i++)
						combinedActions[oldPlayers[i]] = oldActionsVec[i];
				}

				skill.envSet->Sync();
				skill.envSet->StepSecondHalf(combinedActions, false);
				fnTallyStepGoals();
			}
		}

		// Record frozen-anchor match outcomes (anchor ratings are NEVER mutated).
		for (size_t i = 0; i < numArenas; i++) {
			const std::string arenaMode = SkillRating::GetModeName(skill.envSet->state.gameStates[i]);
			const std::string ratingKey = hasExternal ? ("SelfPlay_" + arenaMode) : arenaMode;
			auto [it, inserted] = modeBuckets.emplace(ratingKey, ModeEvalBucket{});
			auto& b = it->second;
			if (inserted)
				b.prevRating = skill.curRatings.GetRating(ratingKey, skill.config.initialRating);

			b.arenas++;
			b.goalsFor += matchNewGoals[i];
			b.goalsAgainst += matchOldGoals[i];

			float matchScore = 0.5f;
			if (matchNewGoals[i] > matchOldGoals[i]) {
				b.wins++;
				matchScore = 1.0f;
			} else if (matchNewGoals[i] < matchOldGoals[i]) {
				b.losses++;
				matchScore = 0.0f;
			} else {
				b.draws++;
			}

			const float frozenAnchorR = oldVersion.ratings.GetRating(ratingKey, skill.config.initialRating);
			modeAnchorSamples[ratingKey].push_back(AnchorMatchSample{ frozenAnchorR, matchScore });
		}
	}

	const double evalSeconds = evalTimer.Elapsed();

	for (auto& [ratingKey, b] : modeBuckets) {
		const float solvedRating = SolveAnchoredMleElo(modeAnchorSamples[ratingKey], b.prevRating);
		skill.curRatings.data[ratingKey] = solvedRating;
		b.newRating = solvedRating;
		const float delta = b.newRating - b.prevRating;
		if (!hasExternal && ratingKey == "1v1")
			skill.lastRankName = "anchored";

		std::stringstream ratingLine;
		ratingLine << ratingKey << " = " << std::fixed << std::setprecision(1) << b.newRating
			<< " [anchored-" << anchorIndices.size() << "]";
		if (delta != 0.0f)
			ratingLine << " (" << (delta >= 0.0f ? "+" : "") << std::setprecision(2) << delta << ")";
		ratingLine << " | " << b.arenas << " matches: "
			<< b.wins << "W-" << b.draws << "D-" << b.losses << "L"
			<< " (GF " << b.goalsFor << " - GA " << b.goalsAgainst << ")"
			<< " in " << std::setprecision(2) << evalSeconds << "s";
		RG_LOG(" >  > " << ratingLine.str());

		report["Rating/" + ratingKey] = b.newRating;
	}

	skill.evalParity ^= 1;

	fnFinalizeExternal();
}

void GGL::PolicyVersionManager::AppendEloHistoryCsv(uint64_t totalTimesteps, const SkillRating& prevRatings) const {
	if (skill.curRatings.data.empty() || saveFolder.empty())
		return;

	const std::filesystem::path csvPath = saveFolder.parent_path() / "elo_history.csv";
	try {
		const auto parent = csvPath.parent_path();
		if (!parent.empty())
			std::filesystem::create_directories(parent);

		const bool writeHeader = !std::filesystem::exists(csvPath) || std::filesystem::file_size(csvPath) == 0;
		std::ofstream output(csvPath, std::ios::app);
		if (!output.good()) {
			RG_LOG("Warning: Could not open " << csvPath << " for writing");
			return;
		}
		if (writeHeader)
			output << "total_timesteps,mode,rating,delta,rank\n";
		output << std::fixed << std::setprecision(6);
		for (const auto& [modeName, rating] : skill.curRatings.data) {
			float prevRating = (modeName == "ELO" || modeName == "SelfPlay_ELO") ? kCombinedEloMin : skill.config.initialRating;
			if (const auto it = prevRatings.data.find(modeName); it != prevRatings.data.end())
				prevRating = it->second;
			const float delta = rating - prevRating;
			const std::string rankLabel = (modeName == "1v1")
				? (!skill.lastRankName.empty() ? skill.lastRankName : RankFrom1v1Elo(rating))
				: std::string{};
			output << totalTimesteps << ',' << modeName << ',' << rating << ',' << delta << ',' << rankLabel << '\n';
		}
		output.flush();
	} catch (const std::exception& e) {
		RG_LOG("Warning: Failed writing " << csvPath << ": " << e.what());
	}
}

void GGL::PolicyVersionManager::OnIteration(struct PPOLearner* ppo, Report& report, int64_t totalTimesteps, int64_t prevTotalTimesteps, const BatchedWelfordStat* obsStat, double maxObsMeanRange, double minObsSTD) {
	const bool savedNewVersion = Carnage::Training::CrossedCheckpoint(
		static_cast<uint64_t>(prevTotalTimesteps),
		static_cast<uint64_t>(totalTimesteps),
		static_cast<uint64_t>(tsPerVersion)
	);
	if (savedNewVersion) {
		// Save version together with its frozen obs normalizer stats.
		AddVersion(ppo->GetPolicyModels(), totalTimesteps, obsStat, maxObsMeanRange, minObsSTD);
	}

	if (skill.config.enabled) {
		const bool hasExternal = static_cast<bool>(skill.config.externalEvaluator);
		bool shouldRunSkillMatches = false;
		if (skill.config.evalTimestepInterval > 0) {
			const bool crossedEval = Carnage::Training::CrossedCheckpoint(
				static_cast<uint64_t>(prevTotalTimesteps),
				static_cast<uint64_t>(totalTimesteps),
				skill.config.evalTimestepInterval
			);
			shouldRunSkillMatches = crossedEval && (hasExternal || versions.size() > 1);
		} else if (skill.config.updateOnNewVersion) {
			shouldRunSkillMatches = savedNewVersion && (hasExternal || versions.size() > 1);
		} else {
			skill.iterationsSinceRan++;
			if (skill.iterationsSinceRan >= skill.config.updateInterval && (hasExternal || !versions.empty())) {
				skill.iterationsSinceRan = 0;
				shouldRunSkillMatches = true;
			}
		}
		if (shouldRunSkillMatches) {
			const SkillRating prevRatings = skill.curRatings;
			RunSkillMatches(ppo, report, obsStat, maxObsMeanRange, minObsSTD, static_cast<uint64_t>(totalTimesteps));
			if (writeEloCsv)
				AppendEloHistoryCsv(static_cast<uint64_t>(totalTimesteps), prevRatings);
		}
	}
}

void GGL::PolicyVersionManager::AddRunningStatsToJSON(nlohmann::json& json) {
	if (skill.config.enabled)
		json["skill_ratings"] = skill.curRatings.ToJSON();
}

void GGL::PolicyVersionManager::LoadRunningStatsFromJSON(const nlohmann::json& json) {
	if (skill.config.enabled)
		if (json.contains("skill_ratings"))
			skill.curRatings.ReadFromJSON(json["skill_ratings"]);
}