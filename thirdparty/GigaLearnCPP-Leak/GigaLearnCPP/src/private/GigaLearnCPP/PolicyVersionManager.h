#pragma once

#include "Util/Models.h"
#include <GigaLearnCPP/SkillTrackerConfig.h>
#include <GigaLearnCPP/Util/Report.h>
#include <GigaLearnCPP/Util/RenderSender.h>

#include <nlohmann/json.hpp>

namespace GGL {

	struct SkillRating {
		std::map<std::string, float> data;

		static std::string GetModeName(const RLGC::GameState& state) {
			int playersOnTeams[2] = { 0, 0 };
			for (auto& player : state.players)
				playersOnTeams[(int)player.team]++;

			int minPlayersOnTeam = RS_MIN(playersOnTeams[0], playersOnTeams[1]);
			int maxPlayersOnTeam = RS_MAX(playersOnTeams[0], playersOnTeams[1]);

			std::string name = RS_STR(minPlayersOnTeam << "v" << maxPlayersOnTeam);
			return name;
		}

		float& GetRating(std::string name, float defaultRating) {
			if (data.contains(name)) {
				return data[name];
			} else {
				data[name] = defaultRating;
				return data[name];
			}
		}

		float& GetRating(const RLGC::GameState& state, float defaultRating) {
			return GetRating(GetModeName(state), defaultRating);
		}

		nlohmann::json ToJSON() {
			nlohmann::json j = {};
			for (auto pair : data)
				j[pair.first] = pair.second;
			return j;
		}

		void ReadFromJSON(const nlohmann::json& j) {
			data = {};
			for (auto& pair : j.items())
				data[pair.key()] = pair.value();
		}
	};

	struct PolicyVersion {
		uint64_t timesteps;
		ModelSet models;
		SkillRating ratings;
		std::vector<float> obsMean;
		std::vector<float> obsInvStd;
		bool hasObsStats = false;
	};

	struct AnchorMatchSample {
		float anchorRating = 0.f;
		float outcome = 0.5f;
	};

	/// Picks up to maxAnchors stratified indices spanning [0, versionCount - 1], deduplicated.
	inline std::vector<int> SelectStratifiedAnchorIndices(size_t versionCount, size_t maxAnchors = 4) {
		std::vector<int> indices;
		if (versionCount == 0 || maxAnchors == 0)
			return indices;
		const size_t count = std::min(versionCount, maxAnchors);
		if (count == 1) {
			indices.push_back(0);
			return indices;
		}
		for (size_t k = 0; k < count; k++) {
			const int idx = static_cast<int>((k * (versionCount - 1)) / (count - 1));
			if (indices.empty() || indices.back() != idx)
				indices.push_back(idx);
		}
		return indices;
	}

	/// Order-independent MAP-MLE Elo solver against frozen anchor ratings.
	/// Prior weight lambda keeps all-win/all-loss sweeps smooth and finite.
	inline float SolveAnchoredMleElo(
		const std::vector<AnchorMatchSample>& matches,
		float prevRating,
		float priorWeight = 0.5f,
		int maxIter = 60
	) {
		if (matches.empty())
			return prevRating;

		float maxAnchor = matches[0].anchorRating;
		float minAnchor = matches[0].anchorRating;
		for (const auto& m : matches) {
			if (m.anchorRating > maxAnchor) maxAnchor = m.anchorRating;
			if (m.anchorRating < minAnchor) minAnchor = m.anchorRating;
		}

		float low = std::max(0.0f, std::min(minAnchor - 600.0f, prevRating - 600.0f));
		float high = std::min(3000.0f, std::max(maxAnchor + 600.0f, prevRating + 600.0f));
		if (high <= low)
			return std::clamp(prevRating, 0.0f, 3000.0f);

		auto gradAt = [&](float r) -> double {
			// Prior term normalized to 400-Elo logit units so lambda=0.5 acts as ~0.5 pseudo-draws at 400 Elo separation.
			double g = static_cast<double>(priorWeight) * static_cast<double>(prevRating - r) / 400.0;
			for (const auto& m : matches) {
				const double diff = std::clamp(static_cast<double>(m.anchorRating - r) / 400.0, -10.0, 10.0);
				const double expected = 1.0 / (std::pow(10.0, diff) + 1.0);
				g += static_cast<double>(m.outcome) - expected;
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

	struct PolicyVersionManager {
		std::vector<PolicyVersion> versions;
		std::filesystem::path saveFolder;
		int maxVersions;
		uint64_t tsPerVersion;
		bool keepModelsOnDevice = true;
		bool writeEloCsv = false;

		//////////////////

		struct {
			SkillTrackerConfig config;

			RLGC::EnvSet* envSet;
			int curGoals = 0;

			bool doContinuation = false;
			int prevOldVersionIndex;
			Team prevNewTeam;
			float prevSimTime;

			int iterationsSinceRan = 0;
			int evalParity = 0;

			SkillRating curRatings = {};
			std::string lastRankName;
		} skill;

		RenderSender* renderSender;

		PolicyVersionManager(
			std::filesystem::path saveFolder, int maxVersions, uint64_t tsPerVersion,
			const SkillTrackerConfig& skillTrackerConfig, const RLGC::EnvSetConfig& envSetConfig,
			RenderSender* renderSender = NULL, bool keepModelsOnDevice = true);

		// NOTE: Passed models should not be already cloned
		PolicyVersion& AddVersion(
			ModelSet modelsToClone,
			uint64_t timesteps,
			const struct BatchedWelfordStat* obsStat = NULL,
			double maxObsMeanRange = 3.0,
			double minObsSTD = 1e-3
		);

		void SaveVersions();
		void LoadVersions(ModelSet modelsTemplate, uint64_t curTimesteps);

		void SortVersions();

		void RunSkillMatches(struct PPOLearner* ppo, Report& report, const struct BatchedWelfordStat* obsStat = NULL, double maxObsMeanRange = 3.0, double minObsSTD = 1e-3, uint64_t totalTimesteps = 0);
		void AppendEloHistoryCsv(uint64_t totalTimesteps, const SkillRating& prevRatings) const;

		void OnIteration(struct PPOLearner* ppo, Report& report, int64_t totalTimesteps, int64_t prevTotalTimesteps, const struct BatchedWelfordStat* obsStat = NULL, double maxObsMeanRange = 3.0, double minObsSTD = 1e-3);

		~PolicyVersionManager();

		void AddRunningStatsToJSON(nlohmann::json& json);
		void LoadRunningStatsFromJSON(const nlohmann::json& json);

		// TODO: Add deconstructor
	};
}