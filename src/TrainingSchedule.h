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
	inline constexpr int kMaxPhase = 4;

	// P1-P4 cumulative step boundaries.
	// P1 (0->100M): Touch | P2 (100M->1B): Score & Defend | P3 (1B->11B): Plat-Diamond Mechs
	// P4 Transition (11B->12B): 1B ramp stripping non-goal/speed rewards 1->0, gamma 0.993->0.999, 50/50 Random/Kickoff
	// P4a (12B->22B): GCO + GoalSpeed (8.0), 400k batch, 100% Kickoff
	// P4b (22B->50B): GCO + GoalSpeed (8.0), 800k batch, LR 0.8e-4
	// P4c (50B->65B): GCO + GoalSpeed (8.0), 1.5M batch, LR 0.5e-4
	// P4d (65B+): open-ended GCO + GoalSpeed (8.0), 2.0M batch, LR 0.5e-4
	inline constexpr std::uint64_t kPhase1EndTimesteps = 100'000'000ULL;            // 100M
	inline constexpr std::uint64_t kPhase2EndTimesteps = 1'000'000'000ULL;          // 1B
	inline constexpr std::uint64_t kPhase3EndTimesteps = 11'000'000'000ULL;         // 11B
	inline constexpr std::uint64_t kPhase4TransitionEndTimesteps = 12'000'000'000ULL;// 12B (1B transition)
	inline constexpr std::uint64_t kPhase4BatchBumpTimesteps = 22'000'000'000ULL;   // 22B (10B into pure P4)
	inline constexpr std::uint64_t kPhase4LRDropTimesteps = 50'000'000'000ULL;      // 50B (LR 0.8e-4 -> 0.5e-4, batch -> 1.5M)
	inline constexpr std::uint64_t kPhase4BatchBump65BTimesteps = 65'000'000'000ULL;// 65B (batch -> 2.0M)

	inline constexpr std::uint64_t kOneVOneTimesteps = kPhase3EndTimesteps;
	inline constexpr std::uint64_t kTwoVTwoTimesteps = 0ULL;
	inline constexpr std::uint64_t kCurrentRunTimesteps = 0ULL; // Open-ended (no hard step cap).
	inline constexpr std::uint64_t kCheckpointTimesteps = 100'000'000ULL;
	inline constexpr int kCheckpointsToKeep = 20;
	inline constexpr int kMaxOldVersions = 32;
	inline constexpr std::uint64_t kEvalTimesteps = 25'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	inline constexpr int kPPOEpochs = 2;
	inline constexpr std::int64_t kPPOMiniBatchSize = 25'000;
	inline constexpr float kPPOClipRange = 0.2f;
	inline constexpr float kGAELambda = 0.95f;
	inline constexpr float kPhase4GAELambda = 0.97f;
	inline constexpr float kZeroSumOpponentScale = 0.8f;
	inline constexpr float kConcedeScale = -0.8f;
	inline constexpr float kAerialGoalBonusFraction = 0.40f;

	// Phase 4 hyperparameters.
	inline constexpr std::int64_t kPhase4BatchStart = 400'000;
	inline constexpr std::int64_t kPhase4BatchLate = 800'000;
	inline constexpr std::int64_t kPhase4Batch50B = 1'500'000;
	inline constexpr std::int64_t kPhase4Batch65B = 2'000'000;
	inline constexpr float kPhase4LR = 0.8e-4f;
	inline constexpr float kPhase4LRLate = 0.5e-4f;
	inline constexpr float kPhase4GammaStart = 0.993f;
	inline constexpr float kPhase4GammaEnd = 0.999f;
	inline constexpr float kPhase4GoalWeight = 40.0f;
	inline constexpr float kPhase4GoalSpeedFraction = 0.20f;
	inline constexpr float kPhase4GoalSpeedWeight = kPhase4GoalWeight * kPhase4GoalSpeedFraction; // 8.0f (0-216 km/h)

	// P1 runs fixed low entropyScale = 0.010; P2-P4 run the closed-loop entropy target controller.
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
		float boostPickup = 0.f;           // CarnageBoostPickupReward (big pad weight)
		float smallPadPickup = 0.f;        // Optional small-pad payout (0 = legacy 0.35 floor)
		float saveBoost = 0.f;             // BoostAmountReward (P3)
		float demoBump = 0.f;              // DemoBumpReward (single combined reward)
		float goalSpeed = 0.f;             // GoalSpeedReward (0-216 km/h)
		float aerialGoalBonus = 0.f;       // AerialGoalBonusReward (stripped to 0 in P4)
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
		if (arg.size() == 1 && arg[0] >= '1' && arg[0] <= '4')
			return static_cast<int>(arg[0] - '0');
		return -1;
	}

	/// Sub-stage inside Phase 4:
	/// 0 = Transition (11B->12B, 400k), 1 = P4a (12B->22B, 400k), 2 = P4b (22B->50B, 800k),
	/// 3 = P4c (50B->65B, 1.5M), 4 = P4d (65B+, 2.0M).
	constexpr int Phase4SubStage(std::uint64_t totalTimesteps) {
		if (totalTimesteps < kPhase4TransitionEndTimesteps) return 0;
		if (totalTimesteps < kPhase4BatchBumpTimesteps) return 1;
		if (totalTimesteps < kPhase4LRDropTimesteps) return 2;
		if (totalTimesteps < kPhase4BatchBump65BTimesteps) return 3;
		return 4;
	}

	constexpr const char* PhaseDisplayName(int phase, std::uint64_t totalTimesteps = 0) {
		switch (phase) {
		case 1: return "1 (Touch)";
		case 2: return "2 (Score & Defend)";
		case 3: return "3 (Plat-Diamond Mechs)";
		case 4:
			switch (Phase4SubStage(totalTimesteps)) {
			case 0: return "4 Transition (Ramp -> GCO+GoalSpeed)";
			case 1: return "4a (GCO+GoalSpeed, 400k, 100% Kickoff)";
			case 2: return "4b (GCO+GoalSpeed, 800k, 100% Kickoff)";
			case 3: return "4c (GCO+GoalSpeed, 1.5M, 100% Kickoff)";
			default: return "4d (GCO+GoalSpeed, 2.0M, 100% Kickoff)";
			}
		default: return "unknown";
		}
	}

	constexpr PhaseHyperparameters GetPhaseHyperparameters(int phase) {
		switch (phase) {
		case 1: return { 0ULL, kPhase1EndTimesteps, 50'000, kPPOMiniBatchSize, kPPOEpochs, 2e-4f, 0.990f, kPhase1EntropyScale, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 2: return { kPhase1EndTimesteps, kPhase2EndTimesteps, 75'000, kPPOMiniBatchSize, kPPOEpochs, 1.5e-4f, 0.990f, kEntropyScaleSeedOnClimb, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 3: return { kPhase2EndTimesteps, kPhase3EndTimesteps, 100'000, kPPOMiniBatchSize, kPPOEpochs, 1e-4f, 0.993f, kEntropyScaleSeedOnClimb, 0.15f, 0.0f, 0.0, 500'000'000ULL };
		case 4: return { kPhase3EndTimesteps, kPhase4TransitionEndTimesteps, kPhase4BatchStart, kPPOMiniBatchSize, kPPOEpochs, kPhase4LR, kPhase4GammaStart, kEntropyScaleSeedOnClimb, 0.15f, 0.0f, 0.0, 500'000'000ULL };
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
			w.touchAccel = 8.0f;
			w.boostPickup = 5.0f;
			w.smallPadPickup = 8.0f;
			w.saveBoost = 0.12f;
			w.airTouch = 8.0f;
			w.waveDash = 2.5f;
			w.wallWaveDash = 5.0f;
			w.speedFlip = 2.0f;
			w.goalSpeed = 10.0f;
			w.demoBump = 8.0f;
			w.goalWeight = 40.0f;
			w.aerialGoalBonus = kAerialGoalBonusFraction * w.goalWeight; // 16.0f max at ceiling
			break;
		case 4: // Pure GCO + GoalSpeed (20% of GoalAndConcede, 0-216 km/h); AerialGoalBonus stripped to 0.
			w.goalWeight = kPhase4GoalWeight;
			w.goalSpeed = kPhase4GoalSpeedWeight;
			break;
		default:
			break;
		}
		return w;
	}

	/// Linear multiplier in [0, 1] for non-Goal/non-GoalSpeed rewards during Phase 4 transition (1.0 at 11B -> 0.0 at 12B+).
	constexpr float ScheduledPhase4NonGoalMultiplier(std::uint64_t totalTimesteps) {
		if (totalTimesteps <= kPhase3EndTimesteps)
			return 1.0f;
		if (totalTimesteps >= kPhase4TransitionEndTimesteps)
			return 0.0f;
		const double span = static_cast<double>(kPhase4TransitionEndTimesteps - kPhase3EndTimesteps);
		const double progress = static_cast<double>(totalTimesteps - kPhase3EndTimesteps) / span;
		return std::clamp(static_cast<float>(1.0 - progress), 0.0f, 1.0f);
	}

	/// Effective batch size per phase/sub-stage (400k -> 800k @ 22B -> 1.5M @ 50B -> 2.0M @ 65B+).
	constexpr std::int64_t ScheduledBatchSize(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase == 4) {
			switch (Phase4SubStage(totalTimesteps)) {
			case 0:
			case 1: return kPhase4BatchStart;
			case 2: return kPhase4BatchLate;
			case 3: return kPhase4Batch50B;
			default: return kPhase4Batch65B;
			}
		}
		return GetPhaseHyperparameters(activePhase).timestepsPerIteration;
	}

	/// Effective policy/critic LR: P4 uses 0.8e-4 from 11B->50B and 0.5e-4 at 50B+.
	constexpr float ScheduledLR(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase == 4 && totalTimesteps >= kPhase4LRDropTimesteps)
			return kPhase4LRLate;
		return GetPhaseHyperparameters(activePhase).lr;
	}

	/// Effective GAE lambda (0.95 in P1-P2, 0.97 in P3-P4).
	constexpr float ScheduledGAELambda(int activePhase) {
		return activePhase >= 3 ? kPhase4GAELambda : kGAELambda;
	}

	/// Effective GAE gamma: P1=0.990, P2=0.990, P3=0.993, P4 ramps linearly 0.993->0.999 over 11B->12B then holds 0.999.
	constexpr float ScheduledGamma(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase != 4)
			return GetPhaseHyperparameters(activePhase).gamma;
		if (totalTimesteps <= kPhase3EndTimesteps)
			return kPhase4GammaStart;
		if (totalTimesteps >= kPhase4TransitionEndTimesteps)
			return kPhase4GammaEnd;
		const double span = static_cast<double>(kPhase4TransitionEndTimesteps - kPhase3EndTimesteps);
		const double progress = static_cast<double>(totalTimesteps - kPhase3EndTimesteps) / span;
		return std::clamp(static_cast<float>(kPhase4GammaStart + progress * (kPhase4GammaEnd - kPhase4GammaStart)),
			kPhase4GammaStart, kPhase4GammaEnd);
	}

	/// Returns requestedTimesteps when positive, or 0 for open-ended training (no hard step cap).
	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
	}

	/// Maps totalTimesteps to the corresponding 1v1 phase index in [1, 4].
	constexpr int PhaseAtTimesteps(std::uint64_t totalTimesteps) {
		if (totalTimesteps < kPhase1EndTimesteps) return 1;
		if (totalTimesteps < kPhase2EndTimesteps) return 2;
		if (totalTimesteps < kPhase3EndTimesteps) return 3;
		return 4;
	}

	/// Returns the active training phase for totalTimesteps when autoPhase is enabled (only advances forward).
	constexpr int EffectivePhaseAt(int requestedPhase, std::uint64_t totalTimesteps, bool autoPhase) {
		if (!autoPhase)
			return requestedPhase;
		const int scheduledPhase = PhaseAtTimesteps(totalTimesteps);
		return scheduledPhase > requestedPhase ? scheduledPhase : requestedPhase;
	}

	/// Caps the active stage at the next boundary (100M, 1B, 11B, 12B, 22B) so Learner rebuilds for setter/batch swaps.
	constexpr std::uint64_t PhaseRunLimitTimesteps(
		int activePhase,
		std::uint64_t runMaxTimesteps,
		bool autoPhase,
		std::uint64_t currentTimesteps = 0ULL
	) {
		if (!autoPhase || !IsEnabledPhase(activePhase))
			return runMaxTimesteps;
		std::uint64_t stageEnd = 0ULL;
		if (activePhase < 4) {
			stageEnd = GetPhaseHyperparameters(activePhase).endTimesteps;
		} else {
			const int sub = Phase4SubStage(currentTimesteps);
			if (sub == 0) stageEnd = kPhase4TransitionEndTimesteps;
			else if (sub == 1) stageEnd = kPhase4BatchBumpTimesteps;
			else if (sub == 2) stageEnd = kPhase4LRDropTimesteps;
			else if (sub == 3) stageEnd = kPhase4BatchBump65BTimesteps;
			else stageEnd = 0ULL; // Open-ended P4d.
		}
		if (stageEnd > 0ULL && (runMaxTimesteps == 0ULL || runMaxTimesteps > stageEnd))
			return stageEnd;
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

	/// Target normalized policy entropy in [0.45, 0.60] for P2-P3, 0.50 in P4 Transition, and 0.45 in P4a/P4b.
	constexpr float ScheduledTargetEntropy(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase == 1)
			return -1.f;
		if (activePhase == 4)
			return Phase4SubStage(totalTimesteps) == 0 ? 0.50f : kEntropyTargetMin;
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
