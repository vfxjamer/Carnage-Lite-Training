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
	inline constexpr std::uint64_t kCurrentRunTimesteps = 30'000'000'000ULL;
	inline constexpr std::uint64_t kCheckpointTimesteps = 25'000'000ULL;
	inline constexpr std::uint64_t kEvalTimesteps = 75'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	constexpr bool IsEnabledPhase(int phase) {
		return phase == 1 || phase == kPhase1_5Id || phase == 2;
	}

	constexpr int ParsePhaseArg(std::string_view arg) {
		if (arg == "1.5" || arg == "15")
			return kPhase1_5Id;
		if (arg == "1") return 1;
		if (arg == "2") return 2;
		return 0;
	}

	constexpr const char* PhaseDisplayName(int phase) {
		switch (phase) {
		case 1: return "1";
		case kPhase1_5Id: return "1.5";
		case 2: return "2";
		default: return "unknown";
		}
	}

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
		if (activePhase == 1 && runMaxTimesteps > kPhase1Timesteps)
			return kPhase1Timesteps;
		if (activePhase == kPhase1_5Id && runMaxTimesteps > kPhase1_5Timesteps)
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
		if (phase == kPhase1_5Id)
			return { 2.f, 0.25f, 0.f, 0.f, 3.f, 130.f, -0.8f, 10.0f };
		if (phase == 2)
			return { 2.f, 0.f, 0.f, 0.f, 0.f, 130.f, -0.8f, 10.0f };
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

	inline constexpr std::uint64_t kPhase2CriticDropTimesteps = 10'000'000'000ULL;
	inline constexpr float kPhase2PolicyLR = 1.0e-4f;
	inline constexpr float kPhase2EarlyCriticLR = 1.0e-4f;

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
