#include "AdvancedObs.h"
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <cstring>

void RLGC::AdvancedObs::AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball) {
	auto phys = InvertPhys(player, inv);

	obs += phys.pos * POS_COEF;
	obs += phys.rotMat.forward;
	obs += phys.rotMat.up;
	obs += phys.vel * VEL_COEF;
	obs += phys.angVel * ANG_VEL_COEF;
	obs += phys.rotMat.Dot(phys.angVel) * ANG_VEL_COEF; // Local ang vel

	// Local ball pos and vel
	obs += phys.rotMat.Dot(ball.pos - phys.pos) * POS_COEF;
	obs += phys.rotMat.Dot(ball.vel - phys.vel) * VEL_COEF;

	obs += player.boost / 100;
	obs += player.isOnGround;
	obs += player.HasFlipOrJump();
	obs += player.isDemoed;
	obs += player.hasJumped; // Allows detecting flip resets
}

RLGC::FList RLGC::AdvancedObs::BuildObs(const Player& player, const GameState& state) {
	static thread_local FList tlScratchObs, tlScratchTeammates, tlScratchOpponents;
	tlScratchObs.clear();
	tlScratchTeammates.clear();
	tlScratchOpponents.clear();

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);
	auto& pads = state.GetBoostPads(inv);
	auto& padTimers = state.GetBoostPadTimers(inv);

	tlScratchObs += ball.pos * POS_COEF;
	tlScratchObs += ball.vel * VEL_COEF;
	tlScratchObs += ball.angVel * ANG_VEL_COEF;

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		tlScratchObs += player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
		if (pads[i]) {
			tlScratchObs += 1.f;
		} else {
			float t = (padTimers[i] >= 0.f) ? padTimers[i] : 0.f;
			tlScratchObs += 1.f / (1.f + t);
		}
	}

	AddPlayerToObs(tlScratchObs, player, inv, ball);

	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		AddPlayerToObs(
			(otherPlayer.team == player.team) ? tlScratchTeammates : tlScratchOpponents,
			otherPlayer, inv, ball
		);
	}

	tlScratchObs += tlScratchTeammates;
	tlScratchObs += tlScratchOpponents;
	return tlScratchObs;
}

static inline float* WriteVecToPtr(float* dst, const Vec& v) {
	dst[0] = v.x;
	dst[1] = v.y;
	dst[2] = v.z;
	return dst + 3;
}

static inline float* WritePlayerToPtr(float* dst, const RLGC::Player& player, bool inv, const PhysState& ball) {
	auto phys = RLGC::InvertPhys(player, inv);

	dst = WriteVecToPtr(dst, phys.pos * RLGC::AdvancedObs::POS_COEF);
	dst = WriteVecToPtr(dst, phys.rotMat.forward);
	dst = WriteVecToPtr(dst, phys.rotMat.up);
	dst = WriteVecToPtr(dst, phys.vel * RLGC::AdvancedObs::VEL_COEF);
	dst = WriteVecToPtr(dst, phys.angVel * RLGC::AdvancedObs::ANG_VEL_COEF);
	dst = WriteVecToPtr(dst, phys.rotMat.Dot(phys.angVel) * RLGC::AdvancedObs::ANG_VEL_COEF);
	dst = WriteVecToPtr(dst, phys.rotMat.Dot(ball.pos - phys.pos) * RLGC::AdvancedObs::POS_COEF);
	dst = WriteVecToPtr(dst, phys.rotMat.Dot(ball.vel - phys.vel) * RLGC::AdvancedObs::VEL_COEF);

	dst[0] = player.boost / 100;
	dst[1] = (float)player.isOnGround;
	dst[2] = (float)player.HasFlipOrJump();
	dst[3] = (float)player.isDemoed;
	dst[4] = (float)player.hasJumped;
	return dst + 5;
}

void RLGC::AdvancedObs::BuildObsInto(const Player& player, const GameState& state, float* outObs, int obsSize) {
	const bool inv = player.team == Team::ORANGE;
	const auto ball = InvertPhys(state.ball, inv);
	const auto& pads = state.GetBoostPads(inv);
	const auto& padTimers = state.GetBoostPadTimers(inv);

	float* dst = outObs;
	dst = WriteVecToPtr(dst, ball.pos * POS_COEF);
	dst = WriteVecToPtr(dst, ball.vel * VEL_COEF);
	dst = WriteVecToPtr(dst, ball.angVel * ANG_VEL_COEF);

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		*dst++ = player.prevAction[i];

	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
		if (pads[i]) {
			*dst++ = 1.f;
		} else {
			float t = (padTimers[i] >= 0.f) ? padTimers[i] : 0.f;
			*dst++ = 1.f / (1.f + t);
		}
	}

	dst = WritePlayerToPtr(dst, player, inv, ball);

	if (state.players.size() == 2) {
		const Player& other = (state.players[0].carId == player.carId) ? state.players[1] : state.players[0];
		dst = WritePlayerToPtr(dst, other, inv, ball);
	} else {
		constexpr int PLAYER_OBS_FLOATS = 29;
		static thread_local FList tlScratchOpponents;
		tlScratchOpponents.resize(state.players.size() * PLAYER_OBS_FLOATS);
		float* oppPtr = tlScratchOpponents.data();
		for (const auto& otherPlayer : state.players) {
			if (otherPlayer.carId == player.carId)
				continue;
			if (otherPlayer.team == player.team) {
				dst = WritePlayerToPtr(dst, otherPlayer, inv, ball);
			} else {
				oppPtr = WritePlayerToPtr(oppPtr, otherPlayer, inv, ball);
			}
		}
		const size_t oppFloats = (size_t)(oppPtr - tlScratchOpponents.data());
		if (oppFloats > 0) {
			std::memcpy(dst, tlScratchOpponents.data(), oppFloats * sizeof(float));
			dst += oppFloats;
		}
	}

	RG_ASSERT((int)(dst - outObs) == obsSize);
}