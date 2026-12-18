#include "PolicyVersionManager.h"
#include <nlohmann/json.hpp>

#include <GigaLearnCPP/Util/Utils.h>
#include "TrainingSchedule.h"

#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>

#include <private/GigaLearnCPP/PPO/PPOLearner.h>
#include <private/GigaLearnCPP/Util/WelfordStat.h>
#include <private/GigaLearnCPP/Util/CPUKernels.h>

#include <fstream>
#include <iomanip>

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
			{ 1342.f, "Grand Champion 3" },
		};
		for (const auto& entry : kThresholds) {
			if (elo < entry.ceiling)
				return entry.name;
		}
		return "Supersonic Legend";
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

	if (skill.config.enabled && !skill.config.externalEvaluator) {
		RLGC::EnvSetConfig skillEnvSetConfig = envSetConfig;
		skillEnvSetConfig.numArenas = skill.config.numArenas;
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
	for (auto& version : versions)
		version.models.Free();
	versions.clear();
	delete skill.envSet;
	skill.envSet = NULL;
}

GGL::PolicyVersion& GGL::PolicyVersionManager::AddVersion(ModelSet modelsToClone, uint64_t timesteps) {
	RG_NO_GRAD;

	auto models = keepModelsOnDevice ? modelsToClone.CloneAll() : modelsToClone.CloneAll(torch::kCPU);

	auto newVersion = PolicyVersion{
		timesteps,
		models
	};

	newVersion.ratings = skill.curRatings;

	versions.push_back(newVersion);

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

		{ // Save/update JSON atomically (preserves updated Elo ratings on existing checkpoints)
			auto jsonPath = versionSaveFolder / "STATS.json";
			auto tmpJsonPath = jsonPath;
			tmpJsonPath += ".tmp";

			{
				std::ofstream fOut(tmpJsonPath, std::ios::trunc);
				RG_ASSERT(fOut.good());

				json j = {};
				j["skill_ratings"] = version.ratings.ToJSON();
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

	if (skill.config.externalEvaluator) {
		const std::filesystem::path evalFolder = saveFolder / "skill_eval_current";
		try {
			std::filesystem::create_directories(evalFolder);
			auto models = ppo->GetPolicyModels();
			models.Save(evalFolder, false);
		} catch (const std::exception& e) {
			RG_LOG("Warning: Failed exporting current policy for external skill eval: " << e.what());
			return;
		}

		const float prevRating = skill.curRatings.GetRating("1v1", skill.config.initialRating);
		ExternalSkillEvalRequest req;
		req.saveFolder = saveFolder.parent_path();
		req.currentPolicyFolder = evalFolder;
		req.totalTimesteps = totalTimesteps;
		req.currentRating = prevRating;

		ExternalSkillEvalResult res;
		try {
			res = skill.config.externalEvaluator(req);
		} catch (const std::exception& e) {
			RG_LOG("Warning: External skill evaluator failed: " << e.what());
			return;
		}

		if (!res.handled) {
			RG_LOG("Warning: External skill evaluator did not handle evaluation; skipping rating update.");
			return;
		}

		skill.curRatings.data["1v1"] = res.newRating;
		const std::string rankLabel = !res.rankName.empty()
			? res.rankName
			: RankFrom1v1Elo(res.newRating);
		skill.lastRankName = rankLabel;
		const float delta = res.newRating - prevRating;
		if (!res.summaryLine.empty())
			RG_LOG(" > [TieredELO] " << res.summaryLine);
		RG_LOG(" >  > 1v1 = " << res.newRating << " [" << rankLabel << "] (" << (delta >= 0.f ? "+" : "-") << std::abs(delta) << ")");
		report["Rating/1v1"] = res.newRating;
		report["Rating/1v1_Delta"] = delta;
		for (const auto& metricPair : res.extraMetrics)
			report[metricPair.first] = metricPair.second;
		return;
	}

	if (!skill.envSet || versions.empty())
		return;
	
	auto fnUpdateRatings = [this](SkillRating& winner, SkillRating& loser, RLGC::GameState& state) {
		float& winnerRating = winner.GetRating(state, skill.config.initialRating);
		float& loserRating = loser.GetRating(state, skill.config.initialRating);
		
		// Update according to ELO math
		float expDelta = (loserRating - winnerRating) / 400;
		float expected = 1 / (powf(10, expDelta) + 1);

		winnerRating += skill.config.ratingInc * (1 - expected);
		loserRating += skill.config.ratingInc * (expected - 1);
	};

	
	Team newTeam;
	int oldVersionIndex;
	float totalSimTime;
	if (skill.doContinuation) {
		RG_ASSERT(skill.prevOldVersionIndex < versions.size());
		oldVersionIndex = skill.prevOldVersionIndex;
		newTeam = skill.prevNewTeam;
		totalSimTime = skill.prevSimTime;
	} else {
		oldVersionIndex = Math::RandInt(0, versions.size());
		newTeam = (Team)Math::RandInt(0, 2);
		totalSimTime = 0;

		std::fill(skill.envSet->state.terminals.begin(), skill.envSet->state.terminals.end(), RLGC::TerminalType::TRUNCATED);
		skill.envSet->Reset();
	}
	skill.doContinuation = false;

	auto& oldVersion = versions[oldVersionIndex];

	// Find which players are on which teams
	std::vector<int>
		newPlayers = {}, 
		oldPlayers = {};
	for (int i = 0; i < skill.envSet->arenas.size(); i++) {
		auto& state = skill.envSet->state.gameStates[i];
		for (int j = 0; j < state.players.size(); j++) {
			int playerIdx = skill.envSet->state.arenaPlayerStartIdx[i] + j;
			bool isNew = (state.players[j].team == newTeam);
			(isNew ? newPlayers : oldPlayers).push_back(playerIdx);
		}
	}

	torch::Tensor
		tNewPlayers = torch::tensor(newPlayers),
		tOldPlayers = torch::tensor(oldPlayers);

	int newGoals = 0, oldGoals = 0;

	RG_LOG("Running skill matches (simTime=" << skill.config.simTime << ")...");

	SkillRating prevCurRatings = skill.curRatings;

	std::vector<float> meanF32, invStdF32;
	if (obsStat && obsStat->width > 0) {
		meanF32.resize(obsStat->width);
		invStdF32.resize(obsStat->width);
		obsStat->GetClampedMeanAndInvStd(maxObsMeanRange, minObsSTD, meanF32.data(), invStdF32.data());
	}
	std::vector<int> combinedActions(skill.envSet->state.numPlayers, -1);

	float stepTime = skill.envSet->config.tickSkip * RLGC::CommonValues::TICK_TIME;
	for (float t = 0; 
		t < skill.config.simTime && totalSimTime < skill.config.maxSimTime && skill.curGoals < skill.envSet->arenas.size();
		t += stepTime, totalSimTime += stepTime) {

		skill.envSet->Reset();

		torch::Tensor tStates = DIMLIST2_TO_TENSOR<float>(skill.envSet->state.obs);
		if (obsStat && obsStat->width == tStates.size(1)) {
			CPUKernels::StandardizeObsAVX2(
				tStates.data_ptr<float>(), tStates.const_data_ptr<float>(),
				meanF32.data(), invStdF32.data(), (int)tStates.size(0), obsStat->width
			);
		}
		torch::Tensor tActionMasks = DIMLIST2_TO_TENSOR<uint8_t>(skill.envSet->state.actionMasks);

		torch::Tensor tNewStates = tStates.index_select(0, tNewPlayers);
		torch::Tensor tOldStates = tStates.index_select(0, tOldPlayers);

		torch::Tensor tNewActionMasks = tActionMasks.index_select(0, tNewPlayers);
		torch::Tensor tOldActionMasks = tActionMasks.index_select(0, tOldPlayers);

		skill.envSet->StepFirstHalf(true);

		torch::Tensor tNewActions, tOldActions;
		torch::Tensor _tLogProbs;

		PPOLearner::InferActionsFromModels(
			ppo->models, tNewStates.to(ppo->device, true), tNewActionMasks.to(ppo->device, true), 
			skill.config.deterministic, ppo->config.policyTemperature, ppo->config.useHalfPrecision, 
			&tNewActions, &_tLogProbs);
		PPOLearner::InferActionsFromModels(
			oldVersion.models, tOldStates.to(ppo->device, true), tOldActionMasks.to(ppo->device, true), 
			skill.config.deterministic, ppo->config.policyTemperature, ppo->config.useHalfPrecision,
			&tOldActions, &_tLogProbs);

		auto newActions = TENSOR_TO_VEC<int>(tNewActions);
		auto oldActions = TENSOR_TO_VEC<int>(tOldActions);

		for (int i = 0; i < newActions.size(); i++)
			combinedActions[newPlayers[i]] = newActions[i];
		for (int i = 0; i < oldActions.size(); i++)
			combinedActions[oldPlayers[i]] = oldActions[i];

		skill.envSet->Sync();
		skill.envSet->StepSecondHalf(combinedActions, false);

		for (int i = 0; i < skill.envSet->arenas.size(); i++) {
			auto& gs = skill.envSet->state.gameStates[i];
			if (gs.goalScored) {
				std::string modeName = SkillRating::GetModeName(gs);

				if (RS_TEAM_FROM_Y(gs.ball.pos.y) != newTeam) {
					fnUpdateRatings(skill.curRatings, oldVersion.ratings, gs);
				} else {
					fnUpdateRatings(oldVersion.ratings, skill.curRatings, gs);
				}

				skill.curGoals++;
			}
		}

		if (renderSender)
			renderSender->Send(skill.envSet->state.gameStates[0]);
	}

	for (auto& pair : skill.curRatings.data) {
		float prevRating = prevCurRatings.GetRating(pair.first, skill.config.initialRating);
		float delta = pair.second - prevRating;

		std::stringstream ratingLine;
		ratingLine << " > " << pair.first << " = " << pair.second;
		if (pair.first == "1v1")
			ratingLine << " [" << RankFrom1v1Elo(pair.second) << "]";
		if (delta != 0)
			ratingLine << " (" << (delta >= 0 ? '+' : '-') << abs(delta) << ")";

		RG_LOG(" > " << ratingLine.str());

		report["Rating/" + pair.first] = pair.second;
		report["Rating/" + pair.first + "_Delta"] = delta;
	}

	if (skill.curGoals < skill.envSet->arenas.size() && totalSimTime < skill.config.maxSimTime) {
		// Not enough goals were scored, we will force a continuation where the same models keep playing from the end position
		// This COULD switch versions, but it wouldn't be a big deal as it would just be the immediate next version
		RG_LOG(" > Forcing continuation (" << skill.curGoals <<  "/" << skill.envSet->arenas.size() << ")");
		skill.doContinuation = true;
		skill.prevOldVersionIndex = oldVersionIndex;
		skill.prevNewTeam = newTeam;
		skill.prevSimTime = totalSimTime;
	} else {
		skill.curGoals = 0;
	}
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
			float prevRating = skill.config.initialRating;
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
		// Save version
		AddVersion(ppo->GetPolicyModels(), totalTimesteps);
	}

	if (skill.config.enabled) {
		const bool hasExternal = static_cast<bool>(skill.config.externalEvaluator);
		bool shouldRunSkillMatches = false;
		if (skill.config.updateOnNewVersion) {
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