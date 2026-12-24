#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace Carnage::Training {
	enum class GameMode {
		OneVOne,
		TwoVTwo
	};

	inline constexpr int kMinPhase = 1;
	inline constexpr int kMaxPhase = 3;

	// P1-P3 cumulative step boundaries (P4-P7 deferred until P1-P3 rewards are locked in).
	inline constexpr std::uint64_t kPhase1EndTimesteps = 100'000'000ULL;     // 100M
	inline constexpr std::uint64_t kPhase2EndTimesteps = 1'000'000'000ULL;   // 1B
	inline constexpr std::uint64_t kPhase3EndTimesteps = 11'000'000'000ULL;  // 11B

	inline constexpr std::uint64_t kOneVOneTimesteps = kPhase3EndTimesteps;
	inline constexpr std::uint64_t kTwoVTwoTimesteps = 0ULL;
	inline constexpr std::uint64_t kCurrentRunTimesteps = kPhase3EndTimesteps;
	inline constexpr std::uint64_t kCheckpointTimesteps = 100'000'000ULL;
	inline constexpr int kCheckpointsToKeep = 20;
	inline constexpr int kMaxOldVersions = 32;
	inline constexpr std::uint64_t kEvalTimesteps = 25'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	inline constexpr int kPPOEpochs = 2;
	inline constexpr std::int64_t kPPOMiniBatchSize = 25'000;
	inline constexpr float kPPOClipRange = 0.2f;
	inline constexpr float kGAELambda = 0.95f;
	inline constexpr float kZeroSumOpponentScale = 0.8f;
	inline constexpr float kConcedeScale = -0.8f;
	inline constexpr float kAerialGoalBonusFraction = 0.40f;

	// P1 runs fixed low entropyScale = 0.010; P2 & P3 run the closed-loop entropy target controller.
	inline constexpr float kPhase1EntropyScale = 0.010f;
	inline constexpr float kEntropyTargetMax = 0.60f;
	inline constexpr float kEntropyTargetMin = 0.45f; // Midpoint of [0.42, 0.49].
	inline constexpr float kEntropyScaleMin = 0.001f;
	inline constexpr float kEntropyScaleMax = 0.15f;
	inline constexpr float kEntropyScaleSeedOnClimb = 0.035f;
	inline constexpr float kEntropyControllerDeadband = 0.005f;
	inline constexpr float kEntropyControllerGain = 0.20f;
	inline constexpr float kEntropyControllerOverCapGain = 0.40f;
	inline constexpr float kEntropyControllerMaxDelta = 0.004f;
	inline constexpr float kEntropyControllerEmaDecay = 0.70f;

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
		float touchCooldown = 0.f;         // P2: 64-tick cooldown (1.0 / 0.01)
		float touchCooldownStrength = 0.f; // P3: 64-tick cooldown scaled by |dv_ball| / 130 kph
		float touchAccel = 0.f;            // TouchAccelReward
		float strongTouch = 0.f;           // StrongTouchReward (P2)
		float ballToGoal = 0.f;            // VelocityBallToGoalReward (P2 only)
		float airTouch = 0.f;              // AirTouchReward
		float aerialChase = 0.f;           // AirApproachReward
		float waveDash = 0.f;              // WaveDashReward
		float wallWaveDash = 0.f;          // WallWaveDashReward
		float speedFlip = 0.f;             // SpeedFlipReward
		float boostPickup = 0.f;           // CarnageBoostPickupReward
		float saveBoost = 0.f;             // BoostAmountReward (P3)
		float demoBump = 0.f;              // DemoBumpReward (single combined reward)
		float goalSpeed = 0.f;             // GoalSpeedReward
		float aerialGoalBonus = 0.f;       // AerialGoalBonusReward (native concedeScale, height-scaled)
		float goalWeight = 0.f;            // GoalReward (native concedeScale)
		float concedeScale = kConcedeScale;
	};

	struct EntropyControllerState {
		float currentScale = kPhase1EntropyScale;
		float emaEntropy = 0.f;
		bool hasEma = false;
		int lastPhase = 0;
	};

	constexpr bool IsEnabledPhase(int phase) {
		return phase >= kMinPhase && phase <= kMaxPhase;
	}

	constexpr int ParsePhaseArg(std::string_view arg) {
		if (arg.size() == 1 && arg[0] >= '1' && arg[0] <= '3')
			return static_cast<int>(arg[0] - '0');
		return -1;
	}

	constexpr const char* PhaseDisplayName(int phase) {
		switch (phase) {
		case 1: return "1 (Touch)";
		case 2: return "2 (Score & Defend)";
		case 3: return "3 (Plat-Diamond Mechs)";
		default: return "unknown";
		}
	}

	constexpr PhaseHyperparameters GetPhaseHyperparameters(int phase) {
		switch (phase) {
		case 1: return { 0ULL, kPhase1EndTimesteps, 50'000, kPPOMiniBatchSize, kPPOEpochs, 2e-4f, 0.990f, kPhase1EntropyScale, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 2: return { kPhase1EndTimesteps, kPhase2EndTimesteps, 75'000, kPPOMiniBatchSize, kPPOEpochs, 1.5e-4f, 0.990f, kEntropyScaleSeedOnClimb, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 3: return { kPhase2EndTimesteps, kPhase3EndTimesteps, 100'000, kPPOMiniBatchSize, kPPOEpochs, 1e-4f, 0.993f, kEntropyScaleSeedOnClimb, 0.15f, 0.0f, 0.0, 500'000'000ULL };
		default: return {};
		}
	}

	constexpr PhaseRewardWeights GetPhaseRewardWeights(int phase) {
		PhaseRewardWeights w = {};
		w.concedeScale = kConcedeScale;
		switch (phase) {
		case 1: // Touch (ZealanL starting weights; no scoring rewards)
			w.anyTouch = 50.0f;
			w.speedTowardBall = 5.0f;
			w.faceBall = 1.0f;
			w.inAir = 0.15f;
			break;
		case 2: // Score & Defend (zero-sum defense via BallToGoal + GoalReward)
			w.touchCooldown = 2.0f;
			w.touchAccel = 6.0f;
			w.strongTouch = 4.0f;
			w.speedTowardBall = 1.0f;
			w.faceBall = 0.25f;
			w.inAir = 0.15f;
			w.ballToGoal = 3.0f;
			w.boostPickup = 2.5f;
			w.airTouch = 5.0f;
			w.goalWeight = 30.0f;
			break;
		case 3: // Plat-Diamond Mechs
			w.touchCooldownStrength = 12.0f;
			w.touchAccel = 4.0f;
			w.inAir = 0.05f;
			w.boostPickup = 2.5f;
			w.saveBoost = 0.12f;
			w.airTouch = 12.0f;
			w.aerialChase = 0.35f;
			w.waveDash = 5.0f;
			w.wallWaveDash = 5.0f;
			w.speedFlip = 2.0f;
			w.goalSpeed = 10.0f;
			w.demoBump = 5.0f;
			w.goalWeight = 40.0f;
			w.aerialGoalBonus = kAerialGoalBonusFraction * w.goalWeight; // 16.0f max at ceiling
			break;
		default:
			break;
		}
		return w;
	}

	/// Clamps requestedTimesteps to (0, kCurrentRunTimesteps], defaulting to kCurrentRunTimesteps.
	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0
			|| static_cast<std::uint64_t>(requestedTimesteps) > kCurrentRunTimesteps)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
	}

	/// Maps totalTimesteps to the corresponding 1v1 phase index in [1, 3].
	constexpr int PhaseAtTimesteps(std::uint64_t totalTimesteps) {
		if (totalTimesteps < kPhase1EndTimesteps) return 1;
		if (totalTimesteps < kPhase2EndTimesteps) return 2;
		return 3;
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

	constexpr GameMode ModeAt(std::uint64_t) {
		return GameMode::OneVOne;
	}

	constexpr bool CrossedCheckpoint(
		std::uint64_t previousTimesteps,
		std::uint64_t totalTimesteps,
		std::uint64_t checkpointInterval
	) {
		return checkpointInterval > 0 && totalTimesteps > previousTimesteps
			&& totalTimesteps / checkpointInterval > previousTimesteps / checkpointInterval;
	}

	constexpr float ScheduledTeamSpirit(std::uint64_t) {
		return 0.0f;
	}

	constexpr float ScheduledEntropyScale(int activePhase, std::uint64_t) {
		if (activePhase == 1)
			return kPhase1EntropyScale;
		return GetPhaseHyperparameters(activePhase).entropyScale;
	}

	/// Returns target normalized policy entropy in [0.45, 0.60] for P2 and P3, or -1.0f when disabled (P1).
	constexpr float ScheduledTargetEntropy(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase != 2 && activePhase != 3)
			return -1.f;
		const auto h = GetPhaseHyperparameters(activePhase);
		if (totalTimesteps <= h.startTimesteps)
			return kEntropyTargetMax;
		if (totalTimesteps >= h.endTimesteps)
			return kEntropyTargetMin;
		const double span = static_cast<double>(h.endTimesteps - h.startTimesteps);
		const double progress = static_cast<double>(totalTimesteps - h.startTimesteps) / span;
		const float target = static_cast<float>(kEntropyTargetMax + progress * (kEntropyTargetMin - kEntropyTargetMax));
		return std::clamp(target, kEntropyTargetMin, kEntropyTargetMax);
	}

	/// Updates entropyScale using EMA-smoothed normalized Policy Entropy with a 2x downward brake above 0.60.
	constexpr float StepEntropyController(
		EntropyControllerState& state,
		int activePhase,
		std::uint64_t totalTimesteps,
		float measuredEntropy
	) {
		const float targetH = ScheduledTargetEntropy(activePhase, totalTimesteps);
		if (targetH < 0.f) {
			state.currentScale = kPhase1EntropyScale;
			state.lastPhase = activePhase;
			return state.currentScale;
		}

		if (state.lastPhase != activePhase) {
			if (state.currentScale < kEntropyScaleSeedOnClimb)
				state.currentScale = kEntropyScaleSeedOnClimb;
			state.lastPhase = activePhase;
		}

		if (measuredEntropy >= 0.f && measuredEntropy <= 1.0001f) {
			state.emaEntropy = state.hasEma
				? (kEntropyControllerEmaDecay * state.emaEntropy + (1.f - kEntropyControllerEmaDecay) * measuredEntropy)
				: measuredEntropy;
			state.hasEma = true;
		}

		if (!state.hasEma)
			return state.currentScale;

		const float error = targetH - state.emaEntropy;
		const float absError = error < 0.f ? -error : error;
		if (absError > kEntropyControllerDeadband) {
			const float gain = (state.emaEntropy > kEntropyTargetMax)
				? kEntropyControllerOverCapGain
				: kEntropyControllerGain;
			const float delta = std::clamp(error * gain, -kEntropyControllerMaxDelta, kEntropyControllerMaxDelta);
			state.currentScale = std::clamp(state.currentScale + delta, kEntropyScaleMin, kEntropyScaleMax);
		}
		return state.currentScale;
	}

	constexpr double MixedMode1v1Fraction(std::uint64_t) {
		return 1.0;
	}
}
