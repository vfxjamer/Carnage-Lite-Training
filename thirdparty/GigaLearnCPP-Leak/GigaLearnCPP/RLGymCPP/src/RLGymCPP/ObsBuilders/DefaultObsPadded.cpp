#include "DefaultObsPadded.h"
#include "../Gamestates/StateUtil.h"

RLGC::FList RLGC::DefaultObsPadded::BuildObs(const Player& player, const GameState& state) {
	FList result = {};

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);

	result += ball.pos * posCoef;
	result += ball.vel * velCoef;
	result += ball.angVel * angVelCoef;

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		result += player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		result += (float)pads[i];

	FList selfObs = {};
	AddPlayerToObs(selfObs, player, inv);
	result += selfObs;
	int playerObsSize = selfObs.size();

	std::vector<FList> teammates = {}, opponents = {};

	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		FList playerObs = {};
		AddPlayerToObs(
			playerObs,
			otherPlayer,
			inv
		);
		((otherPlayer.team == player.team) ? teammates : opponents).push_back(playerObs);
	}

	if (teammates.size() > maxPlayers - 1)
		RG_ERR_CLOSE("DefaultObsPadded: Too many teammates for Obs, maximum is " << (maxPlayers - 1));
	
	if (opponents.size() > maxPlayers)
		RG_ERR_CLOSE("DefaultObsPadded: Too many opponents for Obs, maximum is " << maxPlayers);

	for (int i = 0; i < 2; i++) {
		auto& playerList = i ? teammates : opponents;
		int targetCount = i ? maxPlayers - 1 : maxPlayers;

		while (playerList.size() < targetCount) {
			FList pad = FList(playerObsSize);
			playerList.push_back(pad);
		}
	}

	// Shuffle both lists
	std::shuffle(teammates.begin(), teammates.end(), ::Math::GetRandEngine());
	std::shuffle(opponents.begin(), opponents.end(), ::Math::GetRandEngine());

	for (auto& teammate : teammates)
		result += teammate;
	for (auto& opponent : opponents)
		result += opponent;

	return result;
}

static inline float* WriteVecPadded(float* dst, const Vec& v) {
	dst[0] = v.x;
	dst[1] = v.y;
	dst[2] = v.z;
	return dst + 3;
}

static inline void WritePlayerPadded(float* dst, const RLGC::Player& player, bool inv, const Vec& posCoef, float velCoef, float angVelCoef) {
	auto phys = RLGC::InvertPhys(player, inv);
	dst = WriteVecPadded(dst, phys.pos * posCoef);
	dst = WriteVecPadded(dst, phys.rotMat.forward);
	dst = WriteVecPadded(dst, phys.rotMat.up);
	dst = WriteVecPadded(dst, phys.vel * velCoef);
	dst = WriteVecPadded(dst, phys.angVel * angVelCoef);
	dst[0] = player.boost / 100;
	dst[1] = (float)player.isOnGround;
	dst[2] = (float)player.HasFlipOrJump();
	dst[3] = (float)player.isDemoed;
}

void RLGC::DefaultObsPadded::BuildObsInto(const Player& player, const GameState& state, float* outObs, int obsSize) {
	constexpr int DEF_PLAYER_FLOATS = 19;
	RG_ASSERT(maxPlayers > 0);

	const int numSlotsTotal = (maxPlayers - 1) + maxPlayers;
	const int expectedSize = 9 + player.prevAction.ELEM_AMOUNT + CommonValues::BOOST_LOCATIONS_AMOUNT + (1 + numSlotsTotal) * DEF_PLAYER_FLOATS;
	RG_ASSERT(obsSize == expectedSize);

	bool inv = player.team == Team::ORANGE;
	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);

	float* dst = outObs;
	dst = WriteVecPadded(dst, ball.pos * posCoef);
	dst = WriteVecPadded(dst, ball.vel * velCoef);
	dst = WriteVecPadded(dst, ball.angVel * angVelCoef);

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		*dst++ = player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		*dst++ = (float)pads[i];

	WritePlayerPadded(dst, player, inv, posCoef, velCoef, angVelCoef);
	dst += DEF_PLAYER_FLOATS;

	float* tmBase = dst;
	float* oppBase = dst + (size_t)(maxPlayers - 1) * DEF_PLAYER_FLOATS;
	std::memset(dst, 0, (size_t)numSlotsTotal * DEF_PLAYER_FLOATS * sizeof(float));

	static thread_local std::vector<int> tlTmOrder, tlOppOrder;
	tlTmOrder.resize(maxPlayers - 1);
	for (int i = 0; i < maxPlayers - 1; i++)
		tlTmOrder[i] = i;
	tlOppOrder.resize(maxPlayers);
	for (int i = 0; i < maxPlayers; i++)
		tlOppOrder[i] = i;

	auto& rng = ::Math::GetRandEngine();
	std::shuffle(tlTmOrder.begin(), tlTmOrder.end(), rng);
	std::shuffle(tlOppOrder.begin(), tlOppOrder.end(), rng);

	int tmCount = 0, oppCount = 0;
	for (const auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		if (otherPlayer.team == player.team) {
			if (tmCount >= maxPlayers - 1)
				RG_ERR_CLOSE("DefaultObsPadded: Too many teammates for Obs, maximum is " << (maxPlayers - 1));
			WritePlayerPadded(tmBase + (size_t)tlTmOrder[tmCount++] * DEF_PLAYER_FLOATS, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		} else {
			if (oppCount >= maxPlayers)
				RG_ERR_CLOSE("DefaultObsPadded: Too many opponents for Obs, maximum is " << maxPlayers);
			WritePlayerPadded(oppBase + (size_t)tlOppOrder[oppCount++] * DEF_PLAYER_FLOATS, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		}
	}
}