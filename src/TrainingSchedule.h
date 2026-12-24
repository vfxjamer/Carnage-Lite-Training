#pragma once

#include <cstdint>
#include <string_view>

namespace Carnage::Training {
	enum class GameMode {
		OneVOne,
		TwoVTwo
	};

	inline constexpr int kMinPhase = 0;
	inline constexpr int kMaxPhase = 9;

	inline constexpr std::uint64_t kPhase0EndTimesteps = 100'000'000ULL;
	inline constexpr std::uint64_t kPhase1EndTimesteps = 2'000'000'000ULL;
	inline constexpr std::uint64_t kPhase2EndTimesteps = 10'000'000'000ULL;
	inline constexpr std::uint64_t kPhase3EndTimesteps = 40'000'000'000ULL;
	inline constexpr std::uint64_t kPhase4EndTimesteps = 100'000'000'000ULL;
	inline constexpr std::uint64_t kPhase5EndTimesteps = 200'000'000'000ULL;
	inline constexpr std::uint64_t kPhase6EndTimesteps = 300'000'000'000ULL;
	inline constexpr std::uint64_t kPhase7EndTimesteps = 320'000'000'000ULL;
	inline constexpr std::uint64_t kPhase8EndTimesteps = 400'000'000'000ULL;
	inline constexpr std::uint64_t kPhase9EndTimesteps = 500'000'000'000ULL;

	inline constexpr std::uint64_t kOneVOneTimesteps = kPhase6EndTimesteps;
	inline constexpr std::uint64_t kTwoVTwoTimesteps = kPhase9EndTimesteps - kPhase6EndTimesteps;
	inline constexpr std::uint64_t kCurrentRunTimesteps = kPhase9EndTimesteps;
	inline constexpr std::uint64_t kCheckpointTimesteps = 100'000'000ULL;
	inline constexpr int kCheckpointsToKeep = 20;
	inline constexpr int kMaxOldVersions = 32;
	inline constexpr std::uint64_t kEvalTimesteps = 75'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	inline constexpr int kPPOEpochs = 1;
	inline constexpr std::int64_t kPPOMiniBatchSize = 50'000;
	inline constexpr float kPPOClipRange = 0.2f;
	inline constexpr float kGAELambda = 0.95f;
	inline constexpr float kConcedeScale = -0.8f;

	struct PhaseHyperparameters {
		std::uint64_t startTimesteps;
		std::uint64_t endTimesteps;
		std::int64_t timestepsPerIteration;
		std::int64_t miniBatchSize;
		int epochs;
		float lr;
		float gamma;
		float entropyScale;
		float oldVersionChance;
		float teamSpirit;
		double twoVTwoShare;
		std::uint64_t tsPerVersion;
	};

	struct PhaseRewardWeights {
		float inAir = 0.f;
		float faceBall = 0.f;
		float speedTowardBall = 0.f;
		float anyTouch = 0.f;
		float strongTouch = 0.f;       // ZS (1.0)
		float ballToGoal = 0.f;        // ZS (1.0)
		float airTouch = 0.f;          // ZS (1.0)
		float aerialChase = 0.f;       // non-ZS
		float airDribble = 0.f;        // ZS (1.0)
		float flipReset = 0.f;         // non-ZS in P4, ZS from P5
		float flipResetShot = 0.f;     // non-ZS in P4, ZS from P5
		float flipResetOpponentScale = 0.f;
		float kickoffSpeed = 0.f;      // ZS (1.0)
		float boostPickup = 0.f;       // ZS (1.0)
		float saveBoost = 0.f;         // non-ZS
		float bump = 0.f;              // half ZS (0.5)
		float demo = 0.f;              // half ZS (0.5)
		float goalWeight = 0.f;        // GoalReward(concedeScale)
		float concedeScale = kConcedeScale;
	};

	constexpr bool IsEnabledPhase(int phase) {
		return phase >= kMinPhase && phase <= kMaxPhase;
	}

	constexpr int ParsePhaseArg(std::string_view arg) {
		if (arg.size() == 1 && arg[0] >= '0' && arg[0] <= '9')
			return static_cast<int>(arg[0] - '0');
		return -1;
	}

	constexpr const char* PhaseDisplayName(int phase) {
		switch (phase) {
		case 0: return "0 (Touch)";
		case 1: return "1 (Score)";
		case 2: return "2 (Basics)";
		case 3: return "3 (Aerials)";
		case 4: return "4 (Mechanics)";
		case 5: return "5 (Winning)";
		case 6: return "6 (1v1 polish)";
		case 7: return "7 (2v2 adapt)";
		case 8: return "8 (Teamplay)";
		case 9: return "9 (2v2 polish)";
		default: return "unknown";
		}
	}

	constexpr PhaseHyperparameters GetPhaseHyperparameters(int phase) {
		switch (phase) {
		case 0: return { 0ULL, kPhase0EndTimesteps, 50'000, kPPOMiniBatchSize, kPPOEpochs, 2e-4f, 0.99f, 0.035f, 0.00f, 0.0f, 0.00, 100'000'000ULL };
		case 1: return { kPhase0EndTimesteps, kPhase1EndTimesteps, 100'000, kPPOMiniBatchSize, kPPOEpochs, 1.5e-4f, 0.99f, 0.035f, 0.00f, 0.0f, 0.00, 100'000'000ULL };
		case 2: return { kPhase1EndTimesteps, kPhase2EndTimesteps, 200'000, kPPOMiniBatchSize, kPPOEpochs, 1e-4f, 0.993f, 0.035f, 0.15f, 0.0f, 0.10, 250'000'000ULL };
		case 3: return { kPhase2EndTimesteps, kPhase3EndTimesteps, 300'000, kPPOMiniBatchSize, kPPOEpochs, 8e-5f, 0.995f, 0.035f, 0.15f, 0.0f, 0.10, 500'000'000ULL };
		case 4: return { kPhase3EndTimesteps, kPhase4EndTimesteps, 300'000, kPPOMiniBatchSize, kPPOEpochs, 6e-5f, 0.996f, 0.035f, 0.15f, 0.0f, 0.10, 1'000'000'000ULL };
		case 5: return { kPhase4EndTimesteps, kPhase5EndTimesteps, 400'000, kPPOMiniBatchSize, kPPOEpochs, 4e-5f, 0.997f, 0.030f, 0.20f, 0.0f, 0.10, 2'000'000'000ULL };
		case 6: return { kPhase5EndTimesteps, kPhase6EndTimesteps, 600'000, kPPOMiniBatchSize, kPPOEpochs, 2e-5f, 0.9975f, 0.025f, 0.20f, 0.0f, 0.10, 3'000'000'000ULL };
		case 7: return { kPhase6EndTimesteps, kPhase7EndTimesteps, 400'000, kPPOMiniBatchSize, kPPOEpochs, 6e-5f, 0.996f, 0.032f, 0.10f, 0.3f, 0.80, 500'000'000ULL };
		case 8: return { kPhase7EndTimesteps, kPhase8EndTimesteps, 400'000, kPPOMiniBatchSize, kPPOEpochs, 4e-5f, 0.997f, 0.030f, 0.20f, 0.6f, 0.80, 2'000'000'000ULL };
		case 9: return { kPhase8EndTimesteps, kPhase9EndTimesteps, 600'000, kPPOMiniBatchSize, kPPOEpochs, 2e-5f, 0.9975f, 0.025f, 0.20f, 0.9f, 0.80, 3'000'000'000ULL };
		default: return {};
		}
	}

	constexpr PhaseRewardWeights GetPhaseRewardWeights(int phase) {
		PhaseRewardWeights w = {};
		w.concedeScale = kConcedeScale;
		switch (phase) {
		case 0: // Touch
			w.inAir = 0.15f;
			w.faceBall = 1.0f;
			w.speedTowardBall = 5.0f;
			w.anyTouch = 50.0f;
			break;
		case 1: // Score
			w.inAir = 0.15f;
			w.faceBall = 0.25f;
			w.speedTowardBall = 4.0f;
			w.strongTouch = 60.0f;
			w.ballToGoal = 2.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 10.0f;
			w.saveBoost = 0.2f;
			w.goalWeight = 100.0f;
			break;
		case 2: // Basics
			w.inAir = 0.10f;
			w.faceBall = 0.25f;
			w.speedTowardBall = 2.0f;
			w.strongTouch = 50.0f;
			w.ballToGoal = 2.0f;
			w.airTouch = 20.0f;
			w.aerialChase = 1.5f;
			w.kickoffSpeed = 3.0f;
			w.boostPickup = 10.0f;
			w.saveBoost = 0.3f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 150.0f;
			break;
		case 3: // Aerials
			w.inAir = 0.05f;
			w.faceBall = 0.10f;
			w.speedTowardBall = 1.5f;
			w.strongTouch = 40.0f;
			w.ballToGoal = 2.0f;
			w.airTouch = 40.0f;
			w.aerialChase = 1.0f;
			w.airDribble = 10.0f;
			w.kickoffSpeed = 3.0f;
			w.boostPickup = 10.0f;
			w.saveBoost = 0.4f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 150.0f;
			break;
		case 4: // Mechanics
			w.inAir = 0.02f;
			w.faceBall = 0.05f;
			w.speedTowardBall = 0.75f;
			w.strongTouch = 35.0f;
			w.ballToGoal = 2.0f;
			w.airTouch = 30.0f;
			w.aerialChase = 0.3f;
			w.airDribble = 20.0f;
			w.flipReset = 15.0f;
			w.flipResetShot = 40.0f;
			w.flipResetOpponentScale = 0.0f;
			w.kickoffSpeed = 3.0f;
			w.boostPickup = 10.0f;
			w.saveBoost = 0.4f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 150.0f;
			break;
		case 5: // Winning
			w.speedTowardBall = 0.25f;
			w.strongTouch = 30.0f;
			w.ballToGoal = 1.5f;
			w.airTouch = 20.0f;
			w.airDribble = 10.0f;
			w.flipReset = 8.0f;
			w.flipResetShot = 30.0f;
			w.flipResetOpponentScale = 1.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 8.0f;
			w.saveBoost = 0.4f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 200.0f;
			break;
		case 6: // 1v1 polish
			w.strongTouch = 20.0f;
			w.ballToGoal = 1.0f;
			w.airTouch = 10.0f;
			w.airDribble = 5.0f;
			w.flipReset = 4.0f;
			w.flipResetShot = 20.0f;
			w.flipResetOpponentScale = 1.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 6.0f;
			w.saveBoost = 0.4f;
			w.bump = 8.0f;
			w.demo = 25.0f;
			w.goalWeight = 250.0f;
			break;
		case 7: // 2v2 adapt
			w.strongTouch = 30.0f;
			w.ballToGoal = 1.5f;
			w.airTouch = 20.0f;
			w.airDribble = 10.0f;
			w.flipReset = 8.0f;
			w.flipResetShot = 25.0f;
			w.flipResetOpponentScale = 1.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 10.0f;
			w.saveBoost = 0.5f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 150.0f;
			break;
		case 8: // Teamplay
			w.strongTouch = 25.0f;
			w.ballToGoal = 1.5f;
			w.airTouch = 15.0f;
			w.airDribble = 8.0f;
			w.flipReset = 6.0f;
			w.flipResetShot = 25.0f;
			w.flipResetOpponentScale = 1.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 8.0f;
			w.saveBoost = 0.5f;
			w.bump = 10.0f;
			w.demo = 30.0f;
			w.goalWeight = 200.0f;
			break;
		case 9: // 2v2 polish
			w.strongTouch = 20.0f;
			w.ballToGoal = 1.0f;
			w.airTouch = 10.0f;
			w.airDribble = 5.0f;
			w.flipReset = 4.0f;
			w.flipResetShot = 20.0f;
			w.flipResetOpponentScale = 1.0f;
			w.kickoffSpeed = 2.0f;
			w.boostPickup = 6.0f;
			w.saveBoost = 0.4f;
			w.bump = 8.0f;
			w.demo = 25.0f;
			w.goalWeight = 250.0f;
			break;
		default:
			break;
		}
		return w;
	}

	/// Clamps requestedTimesteps to (0, kCurrentRunTimesteps], defaulting to kCurrentRunTimesteps (500B).
	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0
			|| static_cast<std::uint64_t>(requestedTimesteps) > kCurrentRunTimesteps)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
	}

	/// Maps totalTimesteps to the corresponding phase index in [0, 9].
	constexpr int PhaseAtTimesteps(std::uint64_t totalTimesteps) {
		if (totalTimesteps < kPhase0EndTimesteps) return 0;
		if (totalTimesteps < kPhase1EndTimesteps) return 1;
		if (totalTimesteps < kPhase2EndTimesteps) return 2;
		if (totalTimesteps < kPhase3EndTimesteps) return 3;
		if (totalTimesteps < kPhase4EndTimesteps) return 4;
		if (totalTimesteps < kPhase5EndTimesteps) return 5;
		if (totalTimesteps < kPhase6EndTimesteps) return 6;
		if (totalTimesteps < kPhase7EndTimesteps) return 7;
		if (totalTimesteps < kPhase8EndTimesteps) return 8;
		return 9;
	}

	/// Returns the active training phase for totalTimesteps when autoPhase is enabled (only advances forward).
	constexpr int EffectivePhaseAt(int requestedPhase, std::uint64_t totalTimesteps, bool autoPhase) {
		if (!autoPhase)
			return requestedPhase;
		const int scheduledPhase = PhaseAtTimesteps(totalTimesteps);
		return scheduledPhase > requestedPhase ? scheduledPhase : requestedPhase;
	}

	/// Caps the active phase at its scheduled end boundary when autoPhase will advance afterward.
	constexpr std::uint64_t PhaseRunLimitTimesteps(
		int activePhase,
		std::uint64_t runMaxTimesteps,
		bool autoPhase
	) {
		if (!autoPhase || !IsEnabledPhase(activePhase))
			return runMaxTimesteps;
		const std::uint64_t phaseEnd = GetPhaseHyperparameters(activePhase).endTimesteps;
		if (activePhase < kMaxPhase && (runMaxTimesteps == 0 || runMaxTimesteps > phaseEnd))
			return phaseEnd;
		return runMaxTimesteps;
	}

	constexpr bool IsNumericCheckpointName(std::string_view name) {
		if (name.empty())
			return false;
		for (char character : name)
			if (character < '0' || character > '9')
				return false;
		return true;
	}

	constexpr GameMode ModeAt(std::uint64_t totalTimesteps) {
		return totalTimesteps < kOneVOneTimesteps ? GameMode::OneVOne : GameMode::TwoVTwo;
	}

	constexpr bool CrossedCheckpoint(
		std::uint64_t previousTimesteps,
		std::uint64_t totalTimesteps,
		std::uint64_t checkpointInterval
	) {
		return checkpointInterval > 0 && totalTimesteps > previousTimesteps
			&& totalTimesteps / checkpointInterval > previousTimesteps / checkpointInterval;
	}

	constexpr float ScheduledTeamSpirit(std::uint64_t totalTimesteps) {
		return GetPhaseHyperparameters(PhaseAtTimesteps(totalTimesteps)).teamSpirit;
	}

	constexpr double MixedMode1v1Fraction(std::uint64_t totalTimesteps) {
		return 1.0 - GetPhaseHyperparameters(PhaseAtTimesteps(totalTimesteps)).twoVTwoShare;
	}
}
