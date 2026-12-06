#include "DefaultAction.h"

RLGC::DefaultAction::DefaultAction() {
	constexpr float
		// Boolean input
		R_B[] = { 0, 1 },

		R_F[] = { -1, 0, 1 };

	// TODO: Use std permutations here or whatever			

	// Ground
	for (float throttle : R_F) {
		for (float steer : R_F) {
			for (float boost : R_B) {
				for (float handbrake : R_B) {
					// Prevent useless throttle when boosting
					if (boost == 1 && throttle != 1)
						continue;

					actions.push_back(
						{
							throttle, steer, 0, steer, 0, 0, boost, handbrake
						}
					);
				}
			}
		}
	}

	int numGroundActions = actions.size();

	// Aerial
	for (float pitch : R_F) {
		for (float yaw : R_F) {
			for (float roll : R_F) {
				for (float jump : R_B) {
					for (float boost : R_B) {
						// Only need roll for sideflip
						if (jump == 1 && yaw != 0)
							continue;

						// Duplicate with ground
						if (pitch == roll && roll == jump && jump == 0)
							continue;

						// Enable handbrake for potential wavedashes
						float handbrake = (jump == 1) && (pitch != 0 || yaw != 0 || roll != 0);

						actions.push_back(
							{
								boost, yaw, pitch, yaw, roll, jump, boost, handbrake
							}
						);
					}
				}
			}
		}
	}

	groundMask.resize(actions.size());
	airMask.resize(actions.size());
	jumpMask.resize(actions.size());
	boostMask.resize(actions.size());

	for (int i = 0; i < actions.size(); i++) {
		Action& action = actions[i];

		if (action.jump)
			jumpMask[i] = true;

		if (action.boost)
			boostMask[i] = true;

		if (i < numGroundActions)
			groundMask[i] = true;

		if (i >= numGroundActions && !action.jump)
			airMask[i] = true;

		// Add additional yaw-only actions to air mask
		// These actions were skipped during air action generation to prevent duplicates
		if (i < numGroundActions) {
			if (action.throttle == (float)action.boost && (action.yaw != 0) == (action.handbrake != 0)) {
				airMask[i] = true;
			}
		}
	}

	RebuildMaskLUT();
}

void RLGC::DefaultAction::RebuildMaskLUT() {
	maskStride = (int)actions.size();
	flatMaskLUT.resize((size_t)8 * maskStride, 0);
	for (int combo = 0; combo < 8; combo++) {
		bool isOnGround = (combo & 4) != 0;
		bool noBoost    = (combo & 2) != 0;
		bool canJump    = (combo & 1) != 0;
		uint8_t* dst = flatMaskLUT.data() + (size_t)combo * maskStride;
		std::memcpy(dst, isOnGround ? groundMask.data() : airMask.data(), (size_t)maskStride);
		if (canJump) {
			for (int i = 0; i < maskStride; i++)
				dst[i] |= jumpMask[i];
		}
		if (noBoost) {
			for (int i = 0; i < maskStride; i++)
				dst[i] &= ~boostMask[i];
		}
	}
}

std::vector<uint8_t> RLGC::DefaultAction::GetActionMask(const Player& player, const GameState& state) {
	std::vector<uint8_t> result(actions.size());
	GetActionMaskInto(player, state, result.data(), (int)actions.size());
	return result;
}

void RLGC::DefaultAction::GetActionMaskInto(const Player& player, const GameState& state, uint8_t* outMask, int numActions) {
	if (!outMask || numActions != maskStride)
		RG_ERR_CLOSE("DefaultAction::GetActionMaskInto(): Invalid output buffer or numActions mismatch (" << numActions << " vs " << maskStride << ")");
	const bool isTurtled = player.worldContact.hasContact && player.worldContact.contactNormal.z > 0.9f;
	const int combo =
		(player.isOnGround ? 4 : 0) |
		(player.boost == 0 ? 2 : 0) |
		((player.HasFlipOrJump() || isTurtled) ? 1 : 0);
	std::memcpy(outMask, flatMaskLUT.data() + (size_t)combo * maskStride, (size_t)numActions);
}
