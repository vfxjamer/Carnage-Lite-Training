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
	inline constexpr std::uint64_t kCurrentRunTimesteps = 30'000'000'000ULL;
	inline constexpr std::uint64_t kCheckpointTimesteps = 5'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	constexpr bool IsEnabledPhase(int phase) {
		return phase >= 1 && phase <= 5;
	}

	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0
			|| static_cast<std::uint64_t>(requestedTimesteps) > kCurrentRunTimesteps)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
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
			return { 2.f, 0.f, 0.f, 0.f, 0.f, 65.f, -0.8f, 20.0f };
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

	inline constexpr std::uint64_t kPhase2TempRampStartTimesteps = 4'000'000'000ULL;
	inline constexpr std::uint64_t kPhase2TempRampEndTimesteps = 4'500'000'000ULL;
	inline constexpr float kPhase2TempStart = 1.25f;
	inline constexpr float kPhase2TempEnd = 1.05f;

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
}
