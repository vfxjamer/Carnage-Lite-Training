#pragma once

#include "Framework.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace GGL {
	struct ExternalSkillEvalRequest {
		std::filesystem::path saveFolder;
		std::filesystem::path currentPolicyFolder;
		uint64_t totalTimesteps = 0;
		float currentRating = 0.f;
		int tickSkip = 8;
		int actionDelay = 7;
	};

	struct ExternalSkillEvalResult {
		bool handled = false;
		float newRating = 0.f;
		std::string rankName;
		std::string highestTierCleared;
		std::string frontierTier;
		std::string summaryLine;
		std::vector<std::pair<std::string, float>> extraMetrics;
	};

	struct SkillTrackerConfig {
		bool enabled = false;

		// Optional external 1v1 evaluator replacing self-play skill matches when set.
		std::function<ExternalSkillEvalResult(const ExternalSkillEvalRequest&)> externalEvaluator = {};

		// Number of arenas for evaluation
		// Don't put this much higher than your CPU thread count
		int numArenas = 16;

		// Optional split for evaluating both 1v1 and 2v2 with separate GGL ratings.
		// When either is > 0, numArenas is overridden to num1v1Arenas + num2v2Arenas.
		int num1v1Arenas = 0;
		int num2v2Arenas = 0;

		// Time (in seconds) to simulate each skill rating run, per arena
		float simTime = 45;

		// Maximum time (in seconds) to simulate games for (games are reset after the maximum time is exceeded)
		// If this max time is too low, the rating quality may be poor because the bots wont have enough time to score goals
		float maxSimTime = 240; 

		// Number of iterations between running skill rating games
		int updateInterval = 16;

		// If true, run skill matches whenever a new policy version is saved.
		bool updateOnNewVersion = false;

		// Optional timestep interval for running skill evaluation independently of checkpoint/version saves.
		uint64_t evalTimestepInterval = 0;

		// If true and externalEvaluator is set, run built-in GigaLearnCPP self-play ELO in parallel with externalEvaluator.
		bool runSelfPlayWithExternal = false;

		// Rating increment scale per-goal
		float ratingInc = 5; 

		// Initial rating of the first version
		float initialRating = 0; 

		// Policies will be inferred deterministically
		// Off by default since the learning algorithm is trying to optimize the stochastic policy
		bool deterministic = false;
	};
}