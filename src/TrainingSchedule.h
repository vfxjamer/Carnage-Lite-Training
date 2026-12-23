#pragma once

#include <cstdint>
#include <string_view>

namespace Carnage::Training {
	enum class GameMode {
		OneVOne,
		TwoVTwo
	};

	inline constexpr std::uint64_t kOneVOneTimesteps = 100'000'000'000ULL;
	inline constexpr std::uint64_t kTwoVTwoTimesteps = 20'000'000'000ULL;
	inline constexpr int kPhase1_5Id = 15;
	inline constexpr std::uint64_t kPhase1Timesteps = 100'000'000ULL;
	inline constexpr std::uint64_t kPhase1_5Timesteps = 10'000'000'000ULL;
	inline constexpr std::uint64_t kCurrentRunTimesteps = 60'000'000'000ULL;
	inline constexpr std::uint64_t kCheckpointTimesteps = 5'000'000ULL;
	inline constexpr std::uint64_t kEvalTimesteps = 75'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	constexpr bool IsEnabledPhase(int phase) {
		return phase >= 1 && phase <= 5;
	}

	constexpr int ParsePhaseArg(std::string_view arg) {
		if (arg == "1") return 1;
		if (arg == "2") return 2;
		if (arg == "3") return 3;
		if (arg == "4") return 4;
		if (arg == "5") return 5;
		return 0;
	}

	constexpr const char* PhaseDisplayName(int phase) {
		switch (phase) {
		case 1: return "1";
		case 2: return "2";
		case 3: return "3";
		case 4: return "4";
		case 5: return "5";
		default: return "unknown";
		}
	}

	/// Clamps requestedTimesteps to (0, kCurrentRunTimesteps], defaulting to kCurrentRunTimesteps (60B).
	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0
			|| static_cast<std::uint64_t>(requestedTimesteps) > kCurrentRunTimesteps)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
	}

	/// Returns the active training phase for totalTimesteps when autoPhase is enabled (1 -> 1.5 at 100M -> 2 at 10B).
	constexpr int EffectivePhaseAt(int requestedPhase, std::uint64_t totalTimesteps, bool autoPhase) {
		if (!autoPhase)
			return requestedPhase;
		if (requestedPhase == 1) {
			if (totalTimesteps < kPhase1Timesteps)
				return 1;
			if (totalTimesteps < kPhase1_5Timesteps)
				return kPhase1_5Id;
			return 2;
		}
		if (requestedPhase == kPhase1_5Id) {
			return totalTimesteps < kPhase1_5Timesteps ? kPhase1_5Id : 2;
		}
		return requestedPhase;
	}

	/// Caps Phase 1 at 100M and Phase 1.5 at 10B when autoPhase will advance afterward.
	constexpr std::uint64_t PhaseRunLimitTimesteps(
		int activePhase,
		std::uint64_t runMaxTimesteps,
		bool autoPhase
	) {
		if (!autoPhase)
			return runMaxTimesteps;
		if (activePhase == 1 && (runMaxTimesteps == 0 || runMaxTimesteps > kPhase1Timesteps))
			return kPhase1Timesteps;
		if (activePhase == kPhase1_5Id && (runMaxTimesteps == 0 || runMaxTimesteps > kPhase1_5Timesteps))
			return kPhase1_5Timesteps;
		return runMaxTimesteps;
	}

	struct EarlyPhaseRewardWeights {
		float touchBall;
		float speedTowardBall;
		float faceBall;
		float inAir;
		float ballVelocityTowardGoal;
		float goalWeight;
		float concedeScale;
		float airTouch = 0.f;
	};

	constexpr EarlyPhaseRewardWeights GetEarlyPhaseRewardWeights(int phase) {
		if (phase == 1)
			return { 50.f, 5.f, 1.f, 0.15f, 0.f, 0.f, -0.8f, 0.f };
		if (phase == 2)
			return { 3.f, 0.f, 0.f, 0.f, 0.f, 80.f, -0.8f, 5.0f };
		return {};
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

	inline constexpr std::uint64_t kPhase2TempRampStartTimesteps = 10'580'000'000ULL;
	inline constexpr std::uint64_t kPhase2TempRampEndTimesteps = 11'080'000'000ULL;
	inline constexpr float kPhase2TempStart = 1.05f;
	inline constexpr float kPhase2TempEnd = 1.10f;

	inline constexpr std::uint64_t kEntropyDecayStartTimesteps = 10'000'000'000ULL;
	inline constexpr std::uint64_t kEntropyDecayEndTimesteps = 30'000'000'000ULL;
	inline constexpr float kEntropyScaleStart = 0.050f;
	inline constexpr float kEntropyScaleEnd = 0.020f;

	/// Holds high exploration (0.050) through Phase 1.5, then linearly decays to 0.020 across [10B, 30B].
	constexpr float ScheduledEntropyScale(std::uint64_t totalTimesteps) {
		if (totalTimesteps <= kEntropyDecayStartTimesteps)
			return kEntropyScaleStart;
		if (totalTimesteps >= kEntropyDecayEndTimesteps)
			return kEntropyScaleEnd;
		const double progress = static_cast<double>(totalTimesteps - kEntropyDecayStartTimesteps)
			/ static_cast<double>(kEntropyDecayEndTimesteps - kEntropyDecayStartTimesteps);
		return static_cast<float>(kEntropyScaleStart + (kEntropyScaleEnd - kEntropyScaleStart) * progress);
	}

	inline constexpr std::uint64_t kPhase2CriticDropTimesteps = 8'000'000'000ULL;
	inline constexpr float kPhase2PolicyLR = 0.8e-4f;
	inline constexpr float kPhase2EarlyCriticLR = 2.0e-4f;

	inline constexpr std::uint64_t kDashBoostStartTimesteps = 30'940'000'000ULL;
	inline constexpr std::uint64_t kDashBoostLengthTimesteps = 10'000'000'000ULL;
	inline constexpr std::uint64_t kDashBoostEndTimesteps =
		kDashBoostStartTimesteps + kDashBoostLengthTimesteps;
	inline constexpr float kWaveDashWeightBoost = 20.0f;
	inline constexpr float kWaveDashWeightNormal = 6.0f;
	inline constexpr float kWallWaveDashWeightBoost = 10.0f;
	inline constexpr float kWallWaveDashWeightNormal = 3.0f;

	/// Boosts wave dash to 20.0 for [30.94B, 40.94B], then holds at 6.0.
	constexpr float ScheduledWaveDashWeight(std::uint64_t totalTimesteps) {
		return (totalTimesteps >= kDashBoostStartTimesteps && totalTimesteps < kDashBoostEndTimesteps)
			? kWaveDashWeightBoost
			: kWaveDashWeightNormal;
	}

	/// Boosts wall wavedash to 10.0 for [30.94B, 40.94B], then holds at 3.0.
	constexpr float ScheduledWallWaveDashWeight(std::uint64_t totalTimesteps) {
		return (totalTimesteps >= kDashBoostStartTimesteps && totalTimesteps < kDashBoostEndTimesteps)
			? kWallWaveDashWeightBoost
			: kWallWaveDashWeightNormal;
	}

	inline constexpr std::uint64_t kTeamSpiritRampStartTimesteps = 20'080'000'000ULL;
	inline constexpr std::uint64_t kTeamSpiritRampLengthTimesteps = 7'500'000'000ULL;
	inline constexpr std::uint64_t kTeamSpiritRampEndTimesteps =
		kTeamSpiritRampStartTimesteps + kTeamSpiritRampLengthTimesteps;
	inline constexpr float kTeamSpiritStart = 0.2f;
	inline constexpr float kTeamSpiritEnd = 0.6f;

	/// Linearly ramps team spirit from 0.2 to 0.6 over [20.08B, 27.58B] total timesteps, holding outside.
	constexpr float ScheduledTeamSpirit(std::uint64_t totalTimesteps) {
		if (totalTimesteps <= kTeamSpiritRampStartTimesteps)
			return kTeamSpiritStart;
		if (totalTimesteps >= kTeamSpiritRampEndTimesteps)
			return kTeamSpiritEnd;
		const double progress = static_cast<double>(totalTimesteps - kTeamSpiritRampStartTimesteps)
			/ static_cast<double>(kTeamSpiritRampLengthTimesteps);
		return static_cast<float>(
			static_cast<double>(kTeamSpiritStart)
			+ (static_cast<double>(kTeamSpiritEnd) - static_cast<double>(kTeamSpiritStart)) * progress
		);
	}

	inline constexpr std::uint64_t kMixedSplitChangeTimesteps = 27'580'000'000ULL;
	inline constexpr double kMixed1v1FractionEarly = 0.4;
	inline constexpr double kMixed1v1FractionLate = 0.5;

	/// Returns the mixed-mode 1v1 arena fraction (40% before 27.58B, 50% at/after 27.58B).
	constexpr double MixedMode1v1Fraction(std::uint64_t totalTimesteps) {
		return totalTimesteps >= kMixedSplitChangeTimesteps
			? kMixed1v1FractionLate
			: kMixed1v1FractionEarly;
	}

	/// Computes the Phase 2 policy temperature linearly ramped over [kPhase2TempRampStartTimesteps, kPhase2TempRampEndTimesteps].
	constexpr float Phase2PolicyTemperature(std::uint64_t totalTimesteps) {
		if (totalTimesteps <= kPhase2TempRampStartTimesteps)
			return kPhase2TempStart;
		if (totalTimesteps >= kPhase2TempRampEndTimesteps)
			return kPhase2TempEnd;
		const double progress = static_cast<double>(totalTimesteps - kPhase2TempRampStartTimesteps)
			/ static_cast<double>(kPhase2TempRampEndTimesteps - kPhase2TempRampStartTimesteps);
		return static_cast<float>(kPhase2TempStart + (kPhase2TempEnd - kPhase2TempStart) * progress);
	}

	/// Steps Phase 2 critic LR instantaneously from 2.0e-4 to policyLR (1.5e-4) at 8B timesteps.
	constexpr float Phase2CriticLR(std::uint64_t totalTimesteps) {
		return totalTimesteps >= kPhase2CriticDropTimesteps
			? kPhase2PolicyLR
			: kPhase2EarlyCriticLR;
	}
}
