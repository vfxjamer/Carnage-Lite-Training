#pragma once
#include "RewardWrapper.h"
#include <atomic>

namespace RLGC {
	// This is a wrapper class that makes another reward function zero-sum and team-distributed
	// Per-player reward is calculated using: ownReward*(1-teamSpirit) + avgTeamReward*teamSpirit - avgOpponentReward
	class ZeroSumReward : public RewardWrapper {
	public:

		std::atomic<float> teamSpirit;
		float opponentScale;

		// For reward logging
		std::vector<float> _lastRewards = {};

		// Team spirit is the fraction of reward shared between teammates
		// Opponent scale is the scale of punishment for opponent rewards (normally 1, non-1 is no longer zero-sum)
		ZeroSumReward(Reward* child, float teamSpirit, float opponentScale = 1, bool ownsFunc = true)
			: RewardWrapper(child, ownsFunc), teamSpirit(teamSpirit), opponentScale(opponentScale) {

		}

		void SetTeamSpirit(float value) {
			teamSpirit.store(value, std::memory_order_release);
		}

		float GetTeamSpirit() const {
			return teamSpirit.load(std::memory_order_acquire);
		}

	protected: 

		// Get all rewards for all players
		virtual std::vector<float> GetAllRewards(const GameState& state, bool final) override;
		virtual void GetAllRewardsInto(const GameState& state, bool final, float* outRewards, int numPlayers) override;
	};
}