#pragma once
#include "../Gamestates/GameState.h"
#include "../BasicTypes/Action.h"
#include "../BasicTypes/Lists.h"
#include <cstring>

// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/obs_builders/obs_builder.py
namespace RLGC {
	// TODO: Only designed for discrete actions currently 
	class ActionParser {
	public:
		virtual ~ActionParser() = default;
		virtual Action ParseAction(int actionIdx, const Player& player, const GameState& state) = 0;
		virtual int GetActionAmount() = 0;

		// Returns true or false for each action, depending on if it is available in the current situation
		// Not using std::vector<bool> because it has major issues (see https://isocpp.org/blog/2012/11/on-vectorbool)
		virtual std::vector<uint8_t> GetActionMask(const Player& player, const GameState& state) {
			return std::vector<uint8_t>(GetActionAmount(), true);
		}

		virtual void GetActionMaskInto(const Player& player, const GameState& state, uint8_t* outMask, int numActions) {
			auto mask = GetActionMask(player, state);
			std::memcpy(outMask, mask.data(), (size_t)numActions * sizeof(uint8_t));
		}
	};
}
