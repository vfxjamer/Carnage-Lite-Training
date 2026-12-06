#include "DefaultObs.h"
#include "../Gamestates/StateUtil.h"
#include <cstring>

void RLGC::DefaultObs::AddPlayerToObs(FList& obs, const Player& player, bool inv) {
	auto phys = InvertPhys(player, inv);

	obs += phys.pos * posCoef;
	obs += phys.rotMat.forward;
	obs += phys.rotMat.up;
	obs += phys.vel * velCoef;
	obs += phys.angVel * angVelCoef;

	obs += player.boost / 100;
	obs += player.isOnGround;
	obs += player.HasFlipOrJump();
	obs += player.isDemoed;
}

RLGC::FList RLGC::DefaultObs::BuildObs(const Player& player, const GameState& state) {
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

	AddPlayerToObs(result, player, inv);
	FList teammates = {}, opponents = {};

	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		AddPlayerToObs(
			(otherPlayer.team == player.team) ? teammates : opponents,
			otherPlayer,
			inv
		);
	}

	result += teammates;
	result += opponents;
	return result;
}

static inline float* WriteVecDefaultObs(float* dst, const Vec& v) {
	dst[0] = v.x;
	dst[1] = v.y;
	dst[2] = v.z;
	return dst + 3;
}

static inline float* WritePlayerDefaultObs(float* dst, const RLGC::Player& player, bool inv, const Vec& posCoef, float velCoef, float angVelCoef) {
	auto phys = RLGC::InvertPhys(player, inv);
	dst = WriteVecDefaultObs(dst, phys.pos * posCoef);
	dst = WriteVecDefaultObs(dst, phys.rotMat.forward);
	dst = WriteVecDefaultObs(dst, phys.rotMat.up);
	dst = WriteVecDefaultObs(dst, phys.vel * velCoef);
	dst = WriteVecDefaultObs(dst, phys.angVel * angVelCoef);
	dst[0] = player.boost / 100;
	dst[1] = (float)player.isOnGround;
	dst[2] = (float)player.HasFlipOrJump();
	dst[3] = (float)player.isDemoed;
	return dst + 4;
}

void RLGC::DefaultObs::BuildObsInto(const Player& player, const GameState& state, float* outObs, int obsSize) {
	bool inv = player.team == Team::ORANGE;
	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);

	float* dst = outObs;
	dst = WriteVecDefaultObs(dst, ball.pos * posCoef);
	dst = WriteVecDefaultObs(dst, ball.vel * velCoef);
	dst = WriteVecDefaultObs(dst, ball.angVel * angVelCoef);

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		*dst++ = player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
		*dst++ = (float)pads[i];

	dst = WritePlayerDefaultObs(dst, player, inv, posCoef, velCoef, angVelCoef);

	if (state.players.size() == 2) {
		const Player& other = (state.players[0].carId == player.carId) ? state.players[1] : state.players[0];
		dst = WritePlayerDefaultObs(dst, other, inv, posCoef, velCoef, angVelCoef);
	} else {
		for (const auto& otherPlayer : state.players) {
			if (otherPlayer.carId != player.carId && otherPlayer.team == player.team)
				dst = WritePlayerDefaultObs(dst, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		}
		for (const auto& otherPlayer : state.players) {
			if (otherPlayer.carId != player.carId && otherPlayer.team != player.team)
				dst = WritePlayerDefaultObs(dst, otherPlayer, inv, posCoef, velCoef, angVelCoef);
		}
	}

	RG_ASSERT((int)(dst - outObs) == obsSize);
}