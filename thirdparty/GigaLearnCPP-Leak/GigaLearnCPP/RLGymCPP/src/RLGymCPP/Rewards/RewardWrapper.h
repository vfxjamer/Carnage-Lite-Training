#pragma once
#include "Reward.h"

namespace RLGC {
	// This is a base wrapper class that wraps around an existing reward
	class RewardWrapper : public Reward {
	public:

		Reward* child;
		bool ownsChild;

		// Assumes ownership by default
		RewardWrapper(Reward* child, bool ownsChild = true)
			: child(child), ownsChild(ownsChild) {}

		virtual ~RewardWrapper() {
			if (ownsChild)
				delete child;
		}

	protected:
		virtual void Reset(const GameState& initialState) override {
			child->Reset(initialState);
		}

		virtual void PreStep(const GameState& state) override {
			child->PreStep(state);
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			return child->GetReward(player, state, isFinal);
		}

		virtual std::string GetName() override {
			return child->GetName();
		}
	};
}