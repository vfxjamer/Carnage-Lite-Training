#include "Player.h"

namespace RLGC {
	void Player::ResetBeforeStep() {
		this->eventState = {};
	}

	void Player::UpdateFromCar(Car* car, uint64_t tickCount, int tickSkip, const Action& prevAction, Player* prev) {

		this->prev = prev;
		if (prev)
			prev->prev = NULL;

		carId = car->id;
		team = car->team;
		*(CarState*)this = car->GetState();

		if (ballHitInfo.isValid) {
			uint64_t minStepTick = (tickCount >= (uint64_t)tickSkip) ? (tickCount - (uint64_t)tickSkip) : 0;
			ballTouchedStep = ballHitInfo.tickCountWhenHit >= minStepTick;
			ballTouchedTick = (tickCount > 0) && (ballHitInfo.tickCountWhenHit == (tickCount - 1));
		} else {
			ballTouchedStep = ballTouchedTick = false;
		}

		this->prevAction = prevAction;
	}
}