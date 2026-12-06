#include "GameState.h"

#include "../Math.h"
#include <atomic>

using namespace RLGC;

static int boostPadIndexMap[CommonValues::BOOST_LOCATIONS_AMOUNT] = {};
static std::atomic<bool> boostPadIndexMapBuilt{ false };
static std::mutex boostPadIndexMapMutex = {};
void _BuildBoostPadIndexMap(Arena* arena) {
	constexpr const char* ERROR_PREFIX = "_BuildBoostPadIndexMap(): ";
#ifdef RG_VERBOSE
	RG_LOG("Building boost pad index map...");
#endif

	if (arena->_boostPads.size() != CommonValues::BOOST_LOCATIONS_AMOUNT) {
		RG_ERR_CLOSE(
			ERROR_PREFIX << "Arena boost pad count does not match CommonValues::BOOST_LOCATIONS_AMOUNT " <<
			"(" << arena->_boostPads.size() << "/" << CommonValues::BOOST_LOCATIONS_AMOUNT << ")"
		);
	}
	
	bool found[CommonValues::BOOST_LOCATIONS_AMOUNT] = {};
	for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
		Vec targetPos = CommonValues::BOOST_LOCATIONS[i];
		for (int j = 0; j < arena->_boostPads.size(); j++) {
			Vec padPos = arena->_boostPads[j]->config.pos;

			if (padPos.DistSq2D(targetPos) < 10) {
				if (!found[i]) {
					found[i] = true;
					boostPadIndexMap[i] = j;
				} else {
					RG_ERR_CLOSE(
						ERROR_PREFIX << "Matched duplicate boost pad at " << targetPos << "=" << padPos
					);
				}
				break;
			}
		}

		if (!found[i])
			RS_ERR_CLOSE(ERROR_PREFIX << "Failed to find matching pad at " << targetPos);
	}

#ifdef RG_VERBOSE
	RG_LOG(" > Done");
#endif
	boostPadIndexMapBuilt.store(true, std::memory_order_release);
}

void RLGC::GameState::ResetBeforeStep() {
	for (auto& player : players)
		player.ResetBeforeStep();
}

void RLGC::GameState::UpdateFromArena(Arena* arena, const std::vector<Action>& actions, GameState* prev) {
	UpdateFromArena(arena, actions.data(), (int)actions.size(), prev);
}

void RLGC::GameState::UpdateFromArena(Arena* arena, const Action* actionsPtr, int numActionsCount, GameState* prev) {
	this->prev = prev;
	if (prev)
		prev->prev = NULL;

	lastArena = arena;
	if (!prev)
		lastTouchCarID = -1;
	int tickSkip = (arena->tickCount >= lastTickCount) ? (int)(arena->tickCount - lastTickCount) : 0;
	deltaTime = tickSkip * (1 / 120.f);

	ball = arena->ball->GetState();

	const auto& carsVec = arena->_carsVec;
	const int numCars = (int)carsVec.size();
	players.resize(numCars);

	static const Action ZERO_ACTION = {};
	uint64_t bestTouchTick = 0;
	for (int i = 0; i < numCars; i++) {
		auto& player = players[i];
		player.index = i;
		const Action& act = (actionsPtr && i < numActionsCount) ? actionsPtr[i] : ZERO_ACTION;
		Player* prevPlayer = (prev && i < (int)prev->players.size()) ? &prev->players[i] : NULL;
		player.UpdateFromCar(carsVec[i], arena->tickCount, tickSkip, act, prevPlayer);
		if (player.ballTouchedStep && (lastTouchCarID == -1 || player.ballHitInfo.tickCountWhenHit >= bestTouchTick)) {
			bestTouchTick = player.ballHitInfo.tickCountWhenHit;
			lastTouchCarID = player.carId;
		}
	}

	constexpr int NUM_PADS = CommonValues::BOOST_LOCATIONS_AMOUNT;
	if (!arena->GetArenaConfig().useCustomBoostPads && (int)arena->_boostPads.size() == NUM_PADS) {
		if (!boostPadIndexMapBuilt.load(std::memory_order_acquire)) {
			std::lock_guard<std::mutex> lock(boostPadIndexMapMutex);
			if (!boostPadIndexMapBuilt.load(std::memory_order_acquire))
				_BuildBoostPadIndexMap(arena);
		}

		for (int i = 0; i < NUM_PADS; i++) {
			int idx = boostPadIndexMap[i];
			auto state = arena->_boostPads[idx]->GetState();

			boostPads[i] = state.isActive;
			boostPadsInv[NUM_PADS - 1 - i] = state.isActive;

			boostPadTimers[i] = state.cooldown;
			boostPadTimersInv[NUM_PADS - 1 - i] = state.cooldown;
		}
	} else {
		boostPads.fill(false);
		boostPadsInv.fill(false);
		boostPadTimers.fill(0.0f);
		boostPadTimersInv.fill(0.0f);
		const int copyPads = RS_MIN((int)arena->_boostPads.size(), NUM_PADS);
		for (int i = 0; i < copyPads; i++) {
			auto state = arena->_boostPads[i]->GetState();
			boostPads[i] = state.isActive;
			boostPadsInv[copyPads - 1 - i] = state.isActive;
			boostPadTimers[i] = state.cooldown;
			boostPadTimersInv[copyPads - 1 - i] = state.cooldown;
		}
	}

	// Update goal scoring
	// If you don't have a GoalScoreCondition then that's not my problem lmao
	goalScored = arena->IsBallScored();

	lastTickCount = arena->tickCount;
}
