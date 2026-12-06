#pragma once
#include "ActionParser.h"

namespace RLGC {

	// Actions match DiscreteAction in RLGymPPO_CPP and lookup_act.py in Python RLGym, but also has action masking
	class DefaultAction : public ActionParser {
	public:

		std::vector<Action> actions;
		std::vector<uint8_t> groundMask, airMask, jumpMask, boostMask;
		std::vector<uint8_t> flatMaskLUT;
		int maskStride = 0;

		DefaultAction();
		void RebuildMaskLUT();

		virtual Action ParseAction(int index, const Player& player, const GameState& state) override {
			if (index < 0 || index >= (int)actions.size())
				RG_ERR_CLOSE("DefaultAction::ParseAction(): Action index out of range: " << index << " (numActions=" << actions.size() << ")");
			return actions[index];
		}

		virtual int GetActionAmount() override {
			return actions.size();
		}

		virtual std::vector<uint8_t> GetActionMask(const Player& player, const GameState& state) override;
		virtual void GetActionMaskInto(const Player& player, const GameState& state, uint8_t* outMask, int numActions) override;
	};
}