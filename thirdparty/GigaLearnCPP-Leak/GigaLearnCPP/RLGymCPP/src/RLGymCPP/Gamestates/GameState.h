#pragma once
#include "Player.h"
#include "../CommonValues.h"
#include "../BasicTypes/Action.h"
#include <array>

namespace RLGC {
	struct ScoreLine {
		int teamGoals[2] = { 0,0 };

		int operator[](size_t index) const {
			return teamGoals[index];
		}

		int& operator[](size_t index) {
			return teamGoals[index];
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/gamestates/game_state.py
	struct GameState {
		
		GameState* prev = NULL;

		float deltaTime = 0; // Time that has passed since last update

		bool goalScored = false; // If the ball is in the goal
		int lastTouchCarID = -1;
		std::vector<Player> players;

		BallState ball;

		std::array<bool, CommonValues::BOOST_LOCATIONS_AMOUNT> boostPads{}, boostPadsInv{};
		std::array<float, CommonValues::BOOST_LOCATIONS_AMOUNT> boostPadTimers{}, boostPadTimersInv{};

		// Last arena we updated with
		// Can be used to determine current arena from within reward function, for example
		// NOTE: Could be null
		Arena* lastArena = NULL;

		// Last tick count when updated
		uint64_t lastTickCount = 0;

		void* userInfo = NULL;

		GameState() {
			boostPads.fill(true);
			boostPadsInv.fill(true);
			boostPadTimers.fill(0.0f);
			boostPadTimersInv.fill(0.0f);
		}
		explicit GameState(Arena* arena) {
			UpdateFromArena(arena, nullptr, 0, NULL);
		}

		const auto& GetBoostPads(bool inverted) const {
			return inverted ? boostPadsInv : boostPads;
		}

		const auto& GetBoostPadTimers(bool inverted) const {
			return inverted ? boostPadTimersInv : boostPadTimers;
		}

		// Called before updating to reset the per-step state
		void ResetBeforeStep();

		void UpdateFromArena(Arena* arena, const std::vector<Action>& actions, GameState* prev);
		void UpdateFromArena(Arena* arena, const Action* actionsPtr, int numActionsCount, GameState* prev);

		bool IsEmpty() const {
			return players.empty();
		}

		void MakeEmpty() {
			players.clear();
		}
	};
}