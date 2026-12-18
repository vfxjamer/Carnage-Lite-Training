#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "TrainingSchedule.h"

namespace Carnage::Metrics {
	struct TeamEpisodeRewardStats {
		double weightedTotal = 0;
		double weightedAbsoluteTotal = 0;
		std::uint64_t sampleCount = 0;
		std::uint64_t firedCount = 0;
		std::uint64_t playerCount = 0;

		double MeanPerPlayerStep() const {
			return sampleCount ? weightedTotal / sampleCount : 0;
		}

		double EpisodeTotalPerPlayer() const {
			return playerCount ? weightedTotal / playerCount : 0;
		}

		double FirePercent() const {
			return sampleCount ? 100.0 * firedCount / sampleCount : 0;
		}
	};

	struct EpisodeRewardStats {
		std::array<TeamEpisodeRewardStats, 2> teams = {};
	};

	inline void RecordPlayerReward(EpisodeRewardStats& episode, int teamIndex, double weightedValue, bool fired) {
		if (teamIndex < 0 || teamIndex >= static_cast<int>(episode.teams.size()))
			throw std::out_of_range("Team index must be 0 or 1");

		auto& stats = episode.teams[teamIndex];
		stats.weightedTotal += weightedValue;
		stats.weightedAbsoluteTotal += std::abs(weightedValue);
		stats.sampleCount++;
		if (fired)
			stats.firedCount++;
	}

	inline void SetEpisodeTeamPlayerCounts(
		EpisodeRewardStats& episode,
		const std::array<std::uint64_t, 2>& playerCounts
	) {
		for (std::size_t teamIndex = 0; teamIndex < episode.teams.size(); teamIndex++)
			episode.teams[teamIndex].playerCount = playerCounts[teamIndex];
	}

	inline constexpr const char* kRewardMetricsCsvHeader =
		"total_timesteps,mode,phase,team,reward,mean_per_player_step,episode_total_per_player,fire_percent,share_percent\n";

	struct RewardIntervalEntry {
		std::string rewardName;
		int teamIndex = 0;
		double weightedTotal = 0;
		double weightedAbsoluteTotal = 0;
		std::uint64_t sampleCount = 0;
		std::uint64_t firedCount = 0;
		std::uint64_t playerCount = 0;
		std::uint64_t episodeCount = 0;

		double MeanPerPlayerStep() const {
			return sampleCount ? weightedTotal / sampleCount : 0;
		}

		double EpisodeTotalPerPlayer() const {
			return playerCount ? weightedTotal / playerCount : 0;
		}

		double FirePercent() const {
			return sampleCount ? 100.0 * firedCount / sampleCount : 0;
		}
	};

	class RewardIntervalAccumulator {
		std::vector<RewardIntervalEntry> entries;

	public:
		void AddEpisode(const std::string& rewardName, const EpisodeRewardStats& episode) {
			for (std::size_t teamIndex = 0; teamIndex < episode.teams.size(); teamIndex++) {
				const auto& stats = episode.teams[teamIndex];
				if (!stats.sampleCount)
					continue;

				auto found = entries.end();
				for (auto entry = entries.begin(); entry != entries.end(); ++entry)
					if (entry->rewardName == rewardName && entry->teamIndex == static_cast<int>(teamIndex)) {
						found = entry;
						break;
					}
				if (found == entries.end()) {
					entries.push_back({});
					found = std::prev(entries.end());
					found->rewardName = rewardName;
					found->teamIndex = static_cast<int>(teamIndex);
				}

				found->weightedTotal += stats.weightedTotal;
				found->weightedAbsoluteTotal += stats.weightedAbsoluteTotal;
				found->sampleCount += stats.sampleCount;
				found->firedCount += stats.firedCount;
				found->playerCount += stats.playerCount;
				found->episodeCount++;
			}
		}

		const std::vector<RewardIntervalEntry>& Entries() const {
			return entries;
		}

		const RewardIntervalEntry* Find(const std::string& rewardName, int teamIndex) const {
			for (const auto& entry : entries)
				if (entry.rewardName == rewardName && entry.teamIndex == teamIndex)
					return &entry;
			return nullptr;
		}

		double TotalAbsoluteReward(int teamIndex) const {
			double total = 0;
			for (const auto& entry : entries)
				if (entry.teamIndex == teamIndex)
					total += entry.weightedAbsoluteTotal;
			return total;
		}

		double SharePercent(const RewardIntervalEntry& entry) const {
			const double total = TotalAbsoluteReward(entry.teamIndex);
			return total > 0 ? 100.0 * entry.weightedAbsoluteTotal / total : 0;
		}

		void Reset() {
			entries.clear();
		}
	};

	/** Calls callback for each interval boundary crossed in (previousTimesteps, currentTimesteps]. */
	template <typename Callback>
	inline void ForEachCrossedIntervalBoundary(
		std::uint64_t previousTimesteps,
		std::uint64_t currentTimesteps,
		std::uint64_t intervalTimesteps,
		Callback&& callback
	) {
		if (!Carnage::Training::CrossedCheckpoint(previousTimesteps, currentTimesteps, intervalTimesteps))
			return;

		std::uint64_t boundary = (previousTimesteps / intervalTimesteps + 1) * intervalTimesteps;
		while (boundary <= currentTimesteps) {
			callback(boundary);
			if (boundary > std::numeric_limits<std::uint64_t>::max() - intervalTimesteps)
				break;
			boundary += intervalTimesteps;
		}
	}

	/** Writes one summary row per reward and team to CSV and resets the accumulator. */
	inline bool WriteRewardIntervalSummaryCsv(
		const std::filesystem::path& path,
		std::uint64_t timesteps,
		std::string_view modeName,
		int phase,
		RewardIntervalAccumulator& accumulator
	) {
		const auto& entries = accumulator.Entries();
		if (entries.empty())
			return false;

		const auto parent = path.parent_path();
		if (!parent.empty())
			std::filesystem::create_directories(parent);
		const bool writeHeader = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
		std::ofstream output(path, std::ios::app);
		if (!output)
			throw std::runtime_error("Could not open reward metrics file: " + path.string());
		if (writeHeader)
			output << kRewardMetricsCsvHeader;
		output << std::fixed << std::setprecision(6);
		for (const auto& entry : entries) {
			const char* teamName = entry.teamIndex == 0 ? "Blue" : "Orange";
			output << timesteps << ','
				<< modeName << ','
				<< phase << ','
				<< teamName << ','
				<< entry.rewardName << ','
				<< entry.MeanPerPlayerStep() << ','
				<< entry.EpisodeTotalPerPlayer() << ','
				<< entry.FirePercent() << ','
				<< accumulator.SharePercent(entry) << '\n';
		}
		output.flush();
		if (!output)
			throw std::runtime_error("Could not write reward metrics file: " + path.string());
		accumulator.Reset();
		return true;
	}

	/** Flushes summary rows for each interval boundary crossed between previousTimesteps and currentTimesteps. */
	inline std::vector<std::uint64_t> FlushCrossedRewardIntervals(
		const std::filesystem::path& path,
		std::uint64_t previousTimesteps,
		std::uint64_t currentTimesteps,
		std::uint64_t intervalTimesteps,
		std::string_view modeName,
		int phase,
		RewardIntervalAccumulator& accumulator
	) {
		std::vector<std::uint64_t> flushedBoundaries;
		ForEachCrossedIntervalBoundary(
			previousTimesteps,
			currentTimesteps,
			intervalTimesteps,
			[&](std::uint64_t boundary) {
				if (WriteRewardIntervalSummaryCsv(path, boundary, modeName, phase, accumulator))
					flushedBoundaries.push_back(boundary);
			}
		);
		return flushedBoundaries;
	}
}
