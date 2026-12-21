#include "ZeroSumReward.h"

std::vector<float> RLGC::ZeroSumReward::GetAllRewards(const GameState& state, bool final) {
	std::vector<float> rewards(state.players.size());
	GetAllRewardsInto(state, final, rewards.data(), (int)state.players.size());
	return rewards;
}

void RLGC::ZeroSumReward::GetAllRewardsInto(const GameState& state, bool final, float* outRewards, int numPlayers) {
	static thread_local std::vector<float> tlLastRewards;
	tlLastRewards.resize(numPlayers);
	child->GetAllRewardsInto(state, final, tlLastRewards.data(), numPlayers);

	int teamCounts[2] = {};
	float avgTeamRewards[2] = {};

	for (int i = 0; i < numPlayers; i++) {
		int teamIdx = (int)state.players[i].team;
		if (teamIdx < 0 || teamIdx > 1)
			continue;
		teamCounts[teamIdx]++;
		avgTeamRewards[teamIdx] += tlLastRewards[i];
	}

	for (int i = 0; i < 2; i++)
		avgTeamRewards[i] /= RS_MAX(teamCounts[i], 1);

	const float curTeamSpirit = teamSpirit.load(std::memory_order_acquire);

	for (int i = 0; i < numPlayers; i++) {
		int teamIdx = (int)state.players[i].team;
		if (teamIdx < 0 || teamIdx > 1) {
			outRewards[i] = tlLastRewards[i];
			continue;
		}
		outRewards[i] =
			tlLastRewards[i] * (1.f - curTeamSpirit)
			+ (avgTeamRewards[teamIdx] * curTeamSpirit)
			- (avgTeamRewards[1 - teamIdx] * opponentScale);
	}
}
