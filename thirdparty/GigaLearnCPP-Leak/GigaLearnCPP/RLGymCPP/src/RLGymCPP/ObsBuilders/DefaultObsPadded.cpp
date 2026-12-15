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

static inline float* WriteVecScaled(float* dst, const Vec& v, const Vec& scale, bool inv) {
	dst[0] = (inv ? -v.x : v.x) * scale.x;
	dst[1] = (inv ? -v.y : v.y) * scale.y;
	dst[2] = v.z * scale.z;
	return dst + 3;
}

static inline float* WriteVecScaledScalar(float* dst, const Vec& v, float scale, bool inv) {
	dst[0] = (inv ? -v.x : v.x) * scale;
	dst[1] = (inv ? -v.y : v.y) * scale;
	dst[2] = v.z * scale;
	return dst + 3;
}

static inline float* WriteUnitVec(float* dst, const Vec& v, bool inv) {
	dst[0] = inv ? -v.x : v.x;
	dst[1] = inv ? -v.y : v.y;
	dst[2] = v.z;
	return dst + 3;
}

static inline void WritePlayerPadded(float* dst, const RLGC::Player& player, bool inv, const Vec& posCoef, float velCoef, float angVelCoef) {
	dst = WriteVecScaled(dst, player.pos, posCoef, inv);
	dst = WriteUnitVec(dst, player.rotMat.forward, inv);
	dst = WriteUnitVec(dst, player.rotMat.up, inv);
	dst = WriteVecScaledScalar(dst, player.vel, velCoef, inv);
	dst = WriteVecScaledScalar(dst, player.angVel, angVelCoef, inv);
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
	auto& pads = state.GetBoostPads(inv);

	float* dst = outObs;
	dst = WriteVecScaled(dst, state.ball.pos, posCoef, inv);
	dst = WriteVecScaledScalar(dst, state.ball.vel, velCoef, inv);
	dst = WriteVecScaledScalar(dst, state.ball.angVel, angVelCoef, inv);

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		*dst++ = player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		*dst++ = (float)pads[i];

	WritePlayerPadded(dst, player, inv, posCoef, velCoef, angVelCoef);
	dst += DEF_PLAYER_FLOATS;

	float* tmBase = dst;
	float* oppBase = dst + (size_t)(maxPlayers - 1) * DEF_PLAYER_FLOATS;
	std::memset(dst, 0, (size_t)numSlotsTotal * DEF_PLAYER_FLOATS * sizeof(float));

	int tmOrder[16];
	int oppOrder[16];
	const int numTmSlots = maxPlayers - 1;
	const int numOppSlots = maxPlayers;
	if (numTmSlots > 16 || numOppSlots > 16)
		RG_ERR_CLOSE("DefaultObsPadded: maxPlayers exceeds stack shuffle capacity");

	for (int i = 0; i < numTmSlots; i++)
		tmOrder[i] = i;
	for (int i = 0; i < numOppSlots; i++)
		oppOrder[i] = i;

	if (numTmSlots == 2) {
		auto& rng = ::Math::GetRandEngine();
		if (rng() & 1ULL) {
			tmOrder[0] = 1;
			tmOrder[1] = 0;
		}
	} else if (numTmSlots > 2) {
		auto& rng = ::Math::GetRandEngine();
		std::shuffle(tmOrder, tmOrder + numTmSlots, rng);
	}

	if (numOppSlots == 2) {
		auto& rng = ::Math::GetRandEngine();
		if (rng() & 1ULL) {
			oppOrder[0] = 1;
			oppOrder[1] = 0;
		}
	} else if (numOppSlots > 2) {
		auto& rng = ::Math::GetRandEngine();
		std::shuffle(oppOrder, oppOrder + numOppSlots, rng);
	}

	int tmCount = 0, oppCount = 0;
	for (const auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		if (otherPlayer.team == player.team) {
			if (tmCount >= maxPlayers - 1)
				RG_ERR_CLOSE("DefaultObsPadded: Too many teammates for Obs, maximum is " << (maxPlayers - 1));
			WritePlayerPadded(tmBase + (size_t)tmOrder[tmCount++] * DEF_PLAYER_FLOATS, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		} else {
			if (oppCount >= maxPlayers)
				RG_ERR_CLOSE("DefaultObsPadded: Too many opponents for Obs, maximum is " << maxPlayers);
			WritePlayerPadded(oppBase + (size_t)oppOrder[oppCount++] * DEF_PLAYER_FLOATS, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		}
	}
}