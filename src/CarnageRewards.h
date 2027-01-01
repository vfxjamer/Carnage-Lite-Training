#pragma once

#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/Reward.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include "RewardEpisodeMetrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace RLGC {
	namespace detail {
		template <typename StateT, std::size_t InlineCap = 8>
		struct InlineCarMap {
			struct Slot {
				std::uint32_t carId = 0;
				bool occupied = false;
				StateT value{};
			};
			std::array<Slot, InlineCap> slots{};
			std::vector<Slot> overflow;

			void clear() {
				for (auto& s : slots) {
					if (s.occupied) {
						s.occupied = false;
						s.value = StateT{};
					}
				}
				overflow.clear();
			}

			StateT& get_or_create(const Player& player) {
				const int idx = player.index;
				if (idx >= 0 && static_cast<std::size_t>(idx) < InlineCap) {
					auto& s = slots[idx];
					if (s.occupied && s.carId == player.carId)
						return s.value;
					if (!s.occupied) {
						s.occupied = true;
						s.carId = player.carId;
						s.value = StateT{};
						return s.value;
					}
				}
				int firstFree = -1;
				for (std::size_t i = 0; i < InlineCap; i++) {
					if (slots[i].occupied) {
						if (slots[i].carId == player.carId)
							return slots[i].value;
					} else if (firstFree < 0) {
						firstFree = static_cast<int>(i);
					}
				}
				if (firstFree >= 0) {
					auto& s = slots[firstFree];
					s.occupied = true;
					s.carId = player.carId;
					s.value = StateT{};
					return s.value;
				}
				for (auto& s : overflow) {
					if (s.carId == player.carId)
						return s.value;
				}
				overflow.push_back(Slot{ player.carId, true, StateT{} });
				return overflow.back().value;
			}

			StateT* find(std::uint32_t carId) {
				for (std::size_t i = 0; i < InlineCap; i++) {
					if (slots[i].occupied && slots[i].carId == carId)
						return &slots[i].value;
				}
				for (auto& s : overflow) {
					if (s.carId == carId)
						return &s.value;
				}
				return nullptr;
			}
		};
	}

	class SpeedTowardBallReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			const Vec diff = state.ball.pos - player.pos;
			const float distSq = diff.LengthSq();
			if (distSq <= 1e-4f)
				return 0.f;
			const Vec dirToBall = diff / std::sqrt(distSq);
			return RS_MAX(0, dirToBall.Dot(player.vel)) / CommonValues::CAR_MAX_SPEED;
		}
	};

	class TouchBallTickDecayReward : public Reward {
		struct TouchState {
			std::uint64_t tick = 0;
			bool valid = false;
		};
		detail::InlineCarMap<TouchState> previousTouchTicks;

	public:
		void Reset(const GameState&) override {
			previousTouchTicks.clear();
		}

		float GetReward(const Player& player, const GameState&, bool) override {
			if (!player.ballTouchedStep)
				return 0.f;

			const std::uint64_t touchTick = player.ballHitInfo.tickCountWhenHit;
			auto& previousTouch = previousTouchTicks.get_or_create(player);
			if (!previousTouch.valid) {
				previousTouch.tick = touchTick;
				previousTouch.valid = true;
				return 1.f;
			}

			if (touchTick < previousTouch.tick) {
				previousTouch.tick = touchTick;
				return 1.f;
			}
			const auto ticksSincePreviousTouch = touchTick - previousTouch.tick;
			previousTouch.tick = touchTick;
			return RS_CLAMP(static_cast<float>(ticksSincePreviousTouch) / 120.f, 0.f, 1.f);
		}
	};

	/**
	 * Ball touch reward with a rolling cooldown window:
	 * - First touch in an episode (or after > cooldownTicks physics ticks) pays 1.0f,
	 *   or clamp(|ball.vel - prevBallVel| / maxVelDelta, 0, 1) when scaleByBallVelDelta is enabled.
	 * - Any touch inside <= cooldownTicks (default 64 ticks = 8 decision steps at tickSkip=8)
	 *   pays cooldownReward (0.01f) and refreshes the cooldown window.
	 */
	class TouchCooldownReward : public Reward {
		struct TouchState {
			std::uint64_t tick = 0;
			bool valid = false;
		};

		std::uint64_t cooldownTicks;
		float cooldownReward;
		bool scaleByBallVelDelta;
		float maxVelDelta;

		detail::InlineCarMap<TouchState> previousTouchTicks;
		Vec prevBallVel = Vec(0.f, 0.f, 0.f);
		Vec prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
		std::uint64_t lastSyncTick = 0;
		bool hasSyncSample = false;
		bool hasPrevBallVel = false;

		void SyncStep(const GameState& state) {
			if (!hasSyncSample || state.lastTickCount < lastSyncTick) {
				prevBallVel = state.ball.vel;
				prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
				lastSyncTick = state.lastTickCount;
				hasSyncSample = true;
				hasPrevBallVel = false;
				return;
			}

			if (state.lastTickCount > lastSyncTick) {
				prevBallVelBeforeStep = prevBallVel;
				prevBallVel = state.ball.vel;
				lastSyncTick = state.lastTickCount;
				hasPrevBallVel = true;
			}
		}

		float FullTouchValue(const GameState& state) const {
			if (!scaleByBallVelDelta)
				return 1.f;
			if (!hasPrevBallVel || maxVelDelta <= 1e-4f)
				return 0.f;
			const float deltaSpeed = (state.ball.vel - prevBallVelBeforeStep).Length();
			return RS_CLAMP(deltaSpeed / maxVelDelta, 0.f, 1.f);
		}

	public:
		explicit TouchCooldownReward(
			std::uint64_t cooldownTicks = 64ULL,
			float cooldownReward = 0.01f,
			bool scaleByBallVelDelta = false,
			float maxVelDeltaKPH = 130.f
		) : cooldownTicks(cooldownTicks),
			cooldownReward(cooldownReward),
			scaleByBallVelDelta(scaleByBallVelDelta),
			maxVelDelta(RLGC::Math::KPHToVel(maxVelDeltaKPH)) {}

		void Reset(const GameState& initialState) override {
			previousTouchTicks.clear();
			prevBallVel = initialState.ball.vel;
			prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
			lastSyncTick = initialState.lastTickCount;
			hasSyncSample = true;
			hasPrevBallVel = false;
		}

		void PreStep(const GameState& state) override {
			SyncStep(state);
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			SyncStep(state);

			if (!player.ballTouchedStep || player.isDemoed)
				return 0.f;

			const std::uint64_t touchTick = player.ballHitInfo.tickCountWhenHit > 0
				? player.ballHitInfo.tickCountWhenHit
				: state.lastTickCount;
			auto& previousTouch = previousTouchTicks.get_or_create(player);

			if (!previousTouch.valid || touchTick < previousTouch.tick) {
				previousTouch.tick = touchTick;
				previousTouch.valid = true;
				return FullTouchValue(state);
			}

			const std::uint64_t elapsed = touchTick - previousTouch.tick;
			previousTouch.tick = touchTick;
			if (elapsed <= cooldownTicks)
				return cooldownReward;

			return FullTouchValue(state);
		}
	};

	/**
	 * Completion bonus for scoring within graceTicks (default 6.0s at 120Hz) after a player on the
	 * scoring team touched the ball strictly above crossbar height (GOAL_HEIGHT = 642.775 uu).
	 * Scales linearly with the highest valid touch height from 0.0 at GOAL_HEIGHT up to 1.0 at ceiling
	 * (CEILING_Z - BALL_RADIUS). Pays +scale to the scoring team and concedeScale * scale to the conceding team.
	 * Clears arming on opponent ball touch, demo, or dead floor roll (z < 180, |vz| < 80 for > 1.0s).
	 */
	class AerialGoalBonusReward : public Reward {
		static constexpr float kMinAerialZ = CommonValues::GOAL_HEIGHT;
		static constexpr float kMaxAerialZ = CommonValues::CEILING_Z - CommonValues::BALL_RADIUS;
		static constexpr float kMinDeadFloorZ = 180.f;
		static constexpr float kMaxDeadFloorVelZ = 80.f;
		static constexpr std::uint64_t kMaxDeadFloorTicks = 120ULL; // 1.0s at 120Hz

		struct HitTrack {
			std::uint64_t armedUntilTick = 0;
			std::uint64_t lastTick = 0;
			std::uint64_t deadFloorTicks = 0;
			float heightScale = 0.f;
			bool armed = false;
		};

		float concedeScale;
		std::uint64_t graceTicks;
		detail::InlineCarMap<HitTrack> tracks;

		static float HeightToScale(float ballZ) {
			constexpr float span = kMaxAerialZ - kMinAerialZ;
			if (span <= 1e-4f || ballZ <= kMinAerialZ)
				return 0.f;
			return RS_CLAMP((ballZ - kMinAerialZ) / span, 0.f, 1.f);
		}

	public:
		explicit AerialGoalBonusReward(
			float concedeScale = -0.8f,
			std::uint64_t graceTicks = 720ULL
		) : concedeScale(concedeScale), graceTicks(graceTicks) {}

		void Reset(const GameState&) override {
			tracks.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = tracks.get_or_create(player);

			if (state.lastTickCount < entry.lastTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (!state.goalScored) {
				if (player.isDemoed) {
					entry.armed = false;
					entry.armedUntilTick = 0;
					entry.heightScale = 0.f;
					entry.deadFloorTicks = 0;
					return 0.f;
				}

				// Opponent touch cancels any prior arming on this player.
				for (const auto& other : state.players) {
					if (other.carId != player.carId && other.team != player.team && other.ballTouchedStep) {
						entry.armed = false;
						entry.armedUntilTick = 0;
						entry.heightScale = 0.f;
						entry.deadFloorTicks = 0;
						break;
					}
				}

				if (player.ballTouchedStep && state.ball.pos.z > kMinAerialZ) {
					const float newScale = HeightToScale(state.ball.pos.z);
					const bool stillValid = entry.armed && (entry.armedUntilTick >= state.lastTickCount);
					entry.heightScale = stillValid ? RS_MAX(entry.heightScale, newScale) : newScale;
					entry.armed = true;
					entry.armedUntilTick = state.lastTickCount + graceTicks;
					entry.deadFloorTicks = 0;
				} else if (entry.armed) {
					if (state.ball.pos.z < kMinDeadFloorZ && std::abs(state.ball.vel.z) < kMaxDeadFloorVelZ) {
						const std::uint64_t stepTicks = (player.prev && player.updateCounter > player.prev->updateCounter)
							? (player.updateCounter - player.prev->updateCounter)
							: 8ULL;
						entry.deadFloorTicks += stepTicks;
						if (entry.deadFloorTicks > kMaxDeadFloorTicks) {
							entry.armed = false;
							entry.armedUntilTick = 0;
							entry.heightScale = 0.f;
						}
					} else {
						entry.deadFloorTicks = 0;
					}
				}
				return 0.f;
			}

			const Team concededTeam = RS_TEAM_FROM_Y(state.ball.pos.y);
			float bestScale = 0.f;
			if (state.players.empty()) {
				if (player.team != concededTeam && entry.armed && entry.armedUntilTick >= state.lastTickCount)
					bestScale = entry.heightScale;
			} else {
				for (const auto& candidate : state.players) {
					if (candidate.team == concededTeam)
						continue;
					const auto* track = tracks.find(candidate.carId);
					if (track && track->armed && track->armedUntilTick >= state.lastTickCount)
						bestScale = RS_MAX(bestScale, track->heightScale);
				}
			}

			if (bestScale <= 0.f)
				return 0.f;

			return (player.team != concededTeam) ? bestScale : (concedeScale * bestScale);
		}
	};

	/**
	 * Graded exact-execution speed-flip reward in [0, 1]:
	 * - Hard gates: forward diagonal dodge (20..45 deg ideal, 0 at 0/70 deg),
	 *   pitch cancel (opposite pitch >= 0.5 within 42 ticks / 0.35s), and meaningful speed gain.
	 * - Quality factors: boost continuity across the flip window and upright/straight landing alignment.
	 * - Textbook execution pays 1.0f; slight deviations pay a small partial score; plain flips /
	 *   boost-only supersonic pay 0.0f. Enforces a 1.5s (180-tick) cooldown.
	 */
	class SpeedFlipReward : public Reward {
		static constexpr float kDegToRad = 3.14159265f / 180.f;
		static constexpr float kRadToDeg = 180.f / 3.14159265f;
		static constexpr float kIdealDiagMinDeg = 20.f;
		static constexpr float kIdealDiagMaxDeg = 45.f;
		static constexpr float kMaxDiagDeg = 70.f;
		static constexpr float kMaxPreFlipSpeed = 1550.f;
		static constexpr float kMinSpeedGain = 450.f;
		static constexpr float kPartialMinSpeed = 1800.f;
		static constexpr std::uint64_t kMaxGroundGapTicks = 18ULL;    // 0.15s
		static constexpr std::uint64_t kCancelIdealTicks = 16ULL;     // 0.13s
		static constexpr std::uint64_t kCancelMaxTicks = 42ULL;       // 0.35s
		static constexpr std::uint64_t kSupersonicIdealTicks = 114ULL;// 0.95s
		static constexpr std::uint64_t kMaxWindowTicks = 156ULL;      // 1.30s
		static constexpr std::uint64_t kCooldownTicks = 180ULL;       // 1.50s

		struct AttemptState {
			bool active = false;
			bool hasGroundSample = false;
			bool hasRewarded = false;
			std::uint64_t lastGroundTick = 0;
			std::uint64_t startTick = 0;
			std::uint64_t lastTick = 0;
			std::uint64_t lastRewardTick = 0;
			float preFlipSpeed = 0.f;
			Vec preFlipForward = Vec(1.f, 0.f, 0.f);
			float angleScore = 0.f;
			float cancelScore = 0.f;
			int totalSteps = 0;
			int boostSteps = 0;
		};

		detail::InlineCarMap<AttemptState> attempts;

		static float ScoreDiagonalAngle(float pitch, float yaw, float roll) {
			if (pitch >= -0.1f)
				return 0.f; // Must have forward pitch component.
			const float lat = RS_MAX(std::abs(yaw), std::abs(roll));
			if (lat < 0.05f)
				return 0.f; // Pure front-flip.
			const float angleDeg = std::atan2(lat, -pitch) * kRadToDeg;
			if (angleDeg >= kIdealDiagMinDeg && angleDeg <= kIdealDiagMaxDeg)
				return 1.f;
			if (angleDeg < kIdealDiagMinDeg)
				return RS_CLAMP(angleDeg / kIdealDiagMinDeg, 0.f, 1.f);
			if (angleDeg <= kMaxDiagDeg)
				return RS_CLAMP((kMaxDiagDeg - angleDeg) / (kMaxDiagDeg - kIdealDiagMaxDeg), 0.f, 1.f);
			return 0.f;
		}

		template <typename ControlsT>
		static float ControlsAngleScore(const ControlsT& c) {
			if (c.jump <= 0)
				return 0.f;
			return ScoreDiagonalAngle(c.pitch, c.yaw, c.roll);
		}

		static float BestTakeoffAngleScore(const Player& player) {
			float best = ControlsAngleScore(player.lastControls);
			best = RS_MAX(best, ControlsAngleScore(player.prevAction));
			if (player.prev) {
				best = RS_MAX(best, ControlsAngleScore(player.prev->lastControls));
				best = RS_MAX(best, ControlsAngleScore(player.prev->prevAction));
			}
			return best;
		}

		static bool HasCancelPitch(const Player& player) {
			return player.lastControls.pitch >= 0.5f || player.prevAction.pitch >= 0.5f;
		}

		static bool UsedBoostStep(const Player& player) {
			if (player.prev && player.prev->boost > player.boost + 1e-4f)
				return true;
			return player.boost > 0.f && (player.timeSpentBoosting > 0.f || player.lastControls.boost);
		}

		static float ScoreCancelTiming(std::uint64_t elapsedTicks) {
			if (elapsedTicks <= kCancelIdealTicks)
				return 1.f;
			if (elapsedTicks > kCancelMaxTicks)
				return 0.f;
			const float t = static_cast<float>(elapsedTicks - kCancelIdealTicks)
				/ static_cast<float>(kCancelMaxTicks - kCancelIdealTicks);
			return 1.f - 0.85f * RS_CLAMP(t, 0.f, 1.f);
		}

	public:
		void Reset(const GameState&) override {
			attempts.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& st = attempts.get_or_create(player);

			if (!player.prev || player.isDemoed || player.prev->isDemoed
				|| player.eventState.bumped || player.prev->eventState.bumped
				|| player.updateCounter <= player.prev->updateCounter
				|| state.lastTickCount < st.lastTick) {
				const bool keepCooldown = st.hasRewarded && state.lastTickCount >= st.lastRewardTick;
				const std::uint64_t prevRewardTick = st.lastRewardTick;
				st = {};
				if (keepCooldown) {
					st.hasRewarded = true;
					st.lastRewardTick = prevRewardTick;
				}
				st.lastTick = state.lastTickCount;
				return 0.f;
			}
			st.lastTick = state.lastTickCount;

			if (player.prev->isOnGround) {
				st.hasGroundSample = true;
				st.lastGroundTick = state.lastTickCount;
			}

			const bool inCooldown = st.hasRewarded
				&& (state.lastTickCount - st.lastRewardTick) < kCooldownTicks;

			if (!st.active) {
				const bool startedFlip = (!player.prev->hasFlipped && player.hasFlipped)
					|| (!player.prev->isFlipping && player.isFlipping);
				const bool eligibleFromGround = st.hasGroundSample
					&& (state.lastTickCount - st.lastGroundTick) <= kMaxGroundGapTicks;
				const float preSpeed = player.prev->vel.Length();

				if (startedFlip && !inCooldown && eligibleFromGround && preSpeed < kMaxPreFlipSpeed) {
					const float angleScore = BestTakeoffAngleScore(player);
					const Vec fwdXY(player.prev->rotMat.forward.x, player.prev->rotMat.forward.y, 0.f);
					if (angleScore > 0.f && fwdXY.LengthSq() > 1e-4f) {
						st.active = true;
						st.startTick = state.lastTickCount;
						st.preFlipSpeed = preSpeed;
						st.preFlipForward = fwdXY.Normalized();
						st.angleScore = angleScore;
						st.cancelScore = HasCancelPitch(player) ? 1.f : 0.f;
						st.totalSteps = 1;
						st.boostSteps = UsedBoostStep(player) ? 1 : 0;
					}
				}
				return 0.f;
			}

			const std::uint64_t elapsedTicks = state.lastTickCount - st.startTick;
			if (elapsedTicks > kMaxWindowTicks) {
				st.active = false;
				return 0.f;
			}

			st.totalSteps++;
			if (UsedBoostStep(player))
				st.boostSteps++;
			if (st.cancelScore <= 0.f && elapsedTicks <= kCancelMaxTicks && HasCancelPitch(player))
				st.cancelScore = ScoreCancelTiming(elapsedTicks);

			const bool landed = player.isOnGround && !player.prev->isOnGround;
			if (!landed)
				return 0.f;

			st.active = false;

			if (st.angleScore <= 0.f || st.cancelScore <= 0.f)
				return 0.f;

			const float landingSpeed = player.vel.Length();
			if (landingSpeed - st.preFlipSpeed < kMinSpeedGain || landingSpeed < kPartialMinSpeed)
				return 0.f;

			float speedScore = 0.f;
			const bool isSupersonic = player.isSupersonic || landingSpeed >= CommonValues::SUPERSONIC_THRESHOLD;
			if (isSupersonic) {
				if (elapsedTicks <= kSupersonicIdealTicks) {
					speedScore = 1.f;
				} else {
					const float t = static_cast<float>(elapsedTicks - kSupersonicIdealTicks)
						/ static_cast<float>(kMaxWindowTicks - kSupersonicIdealTicks);
					speedScore = 1.f - 0.75f * RS_CLAMP(t, 0.f, 1.f);
				}
			} else {
				const float span = CommonValues::SUPERSONIC_THRESHOLD - kPartialMinSpeed;
				speedScore = RS_CLAMP((landingSpeed - kPartialMinSpeed) / span, 0.f, 1.f) * 0.5f;
			}

			if (speedScore <= 0.f)
				return 0.f;

			const float upright = RS_CLAMP((player.rotMat.up.z - 0.70f) / 0.20f, 0.f, 1.f);
			const Vec velXY(player.vel.x, player.vel.y, 0.f);
			float align = 0.f;
			if (velXY.LengthSq() > 1e-4f) {
				const float dot = velXY.Normalized().Dot(st.preFlipForward);
				align = RS_CLAMP((dot - 0.75f) / 0.21f, 0.f, 1.f);
			}
			const float recoveryScore = upright * align;
			if (recoveryScore <= 0.f)
				return 0.f;

			const float boostRatio = st.totalSteps > 0
				? static_cast<float>(st.boostSteps) / static_cast<float>(st.totalSteps)
				: 0.f;
			const float boostScore = RS_CLAMP(boostRatio / 0.70f, 0.f, 1.f);
			const float reward = RS_CLAMP(
				st.angleScore * st.cancelScore * recoveryScore * (0.35f + 0.65f * boostScore) * speedScore,
				0.f,
				1.f
			);

			if (reward > 0.f) {
				st.hasRewarded = true;
				st.lastRewardTick = state.lastTickCount;
			}
			return reward;
		}
	};

	/**
	 * Rewards acceleration transitions into supersonic (2200 uu/s = 79.2 kph) in any direction.
	 * Grants full 1.0 for 0 -> supersonic within peakTimeSeconds (0.5s), decays linearly
	 * down to minTimeFactor (0.2) at maxWindowSeconds (1.3s), and stops once already supersonic.
	 */
	class SupersonicBurstTickDecayReward : public Reward {
		struct SpeedSample {
			std::uint64_t tick = 0;
			float speed = 0.f;
		};

		struct CarSpeedState {
			std::vector<SpeedSample> samples;
			std::size_t head = 0;
			bool hasPrevSupersonic = false;
			bool wasSupersonic = false;

			void ClearSamples() {
				samples.clear();
				head = 0;
			}

			void ClearAll() {
				ClearSamples();
				hasPrevSupersonic = false;
				wasSupersonic = false;
			}

			void PruneExpired(std::uint64_t tick, std::uint64_t maxWindowTicks) {
				while (head < samples.size() && tick - samples[head].tick > maxWindowTicks)
					head++;
				if (head >= samples.size()) {
					head = 0;
					samples.clear();
				}
			}

			void Append(SpeedSample s) {
				if (head >= 32 && head * 2 >= samples.size()) {
					samples.erase(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(head));
					head = 0;
				}
				samples.push_back(s);
			}
		};

		static constexpr float kTicksPerSecond = 120.f;

		float peakTimeSeconds = 0.5f;
		float maxWindowSeconds = 1.3f;
		float minTimeFactor = 0.2f;
		std::uint64_t maxWindowTicks = 156ULL;

		std::array<CarSpeedState, 8> inlineStates{};
		std::array<std::uint32_t, 8> inlineCarIds{};
		std::array<bool, 8> inlineOccupied{};
		struct OverflowSpeedEntry {
			std::uint32_t carId = 0;
			CarSpeedState state;
		};
		std::vector<OverflowSpeedEntry> overflowStates;

		CarSpeedState& GetCarState(const Player& player) {
			const int idx = player.index;
			if (idx >= 0 && idx < 8) {
				if (inlineOccupied[idx] && inlineCarIds[idx] == player.carId)
					return inlineStates[idx];
				if (!inlineOccupied[idx]) {
					inlineOccupied[idx] = true;
					inlineCarIds[idx] = player.carId;
					inlineStates[idx].ClearAll();
					return inlineStates[idx];
				}
			}
			int firstFree = -1;
			for (int i = 0; i < 8; i++) {
				if (inlineOccupied[i]) {
					if (inlineCarIds[i] == player.carId)
						return inlineStates[i];
				} else if (firstFree < 0) {
					firstFree = i;
				}
			}
			if (firstFree >= 0) {
				inlineOccupied[firstFree] = true;
				inlineCarIds[firstFree] = player.carId;
				inlineStates[firstFree].ClearAll();
				return inlineStates[firstFree];
			}
			for (auto& ov : overflowStates) {
				if (ov.carId == player.carId)
					return ov.state;
			}
			overflowStates.emplace_back();
			overflowStates.back().carId = player.carId;
			return overflowStates.back().state;
		}

	public:
		explicit SupersonicBurstTickDecayReward(
			float peakTimeSeconds = 0.5f,
			float maxWindowSeconds = 1.3f,
			float minTimeFactor = 0.2f
		) : peakTimeSeconds(peakTimeSeconds),
			maxWindowSeconds(maxWindowSeconds),
			minTimeFactor(minTimeFactor),
			maxWindowTicks(static_cast<std::uint64_t>(std::lround(maxWindowSeconds * kTicksPerSecond))) {}

		void Reset(const GameState&) override {
			for (int i = 0; i < 8; i++) {
				if (inlineOccupied[i]) {
					inlineOccupied[i] = false;
					inlineStates[i].ClearAll();
				}
			}
			overflowStates.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			const std::uint64_t tick = state.lastTickCount;
			const float curSpeed = player.vel.Length();
			auto& carState = GetCarState(player);

			if (carState.head < carState.samples.size() && tick < carState.samples.back().tick)
				carState.ClearAll();

			const bool nowSupersonic =
				player.isSupersonic || curSpeed >= CommonValues::SUPERSONIC_THRESHOLD;
			bool prevSupersonic = false;
			if (carState.hasPrevSupersonic) {
				prevSupersonic = carState.wasSupersonic;
			} else if (player.prev) {
				prevSupersonic = player.prev->isSupersonic
					|| player.prev->vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
			}
			carState.hasPrevSupersonic = true;
			carState.wasSupersonic = nowSupersonic;

			carState.PruneExpired(tick, maxWindowTicks);

			float reward = 0.f;
			if (nowSupersonic && !prevSupersonic) {
				const float decaySpan = RS_MAX(maxWindowSeconds - peakTimeSeconds, 1e-4f);
				for (std::size_t i = carState.head; i < carState.samples.size(); i++) {
					const auto& sample = carState.samples[i];
					const float elapsedSec = static_cast<float>(tick - sample.tick) / kTicksPerSecond;
					const float gain = RS_CLAMP(
						(CommonValues::SUPERSONIC_THRESHOLD - sample.speed) / CommonValues::SUPERSONIC_THRESHOLD,
						0.f,
						1.f
					);
					float timeFactor = 0.f;
					if (elapsedSec <= peakTimeSeconds) {
						timeFactor = 1.f;
					} else if (elapsedSec <= maxWindowSeconds) {
						timeFactor = RS_CLAMP(
							1.f - (1.f - minTimeFactor) * ((elapsedSec - peakTimeSeconds) / decaySpan),
							0.f,
							1.f
						);
					}
					reward = RS_MAX(reward, gain * timeFactor);
				}
			}

			carState.Append({ tick, curSpeed });
			return reward;
		}
	};

	/**
	 * Linear 0 -> 2200 uu/s speedup reward: 1.0 (5.0 at weight 5.0) at <= 0.5s,
	 * linearly decaying down to 0.0 over 30.0s.
	 */
	class SupersonicSpeedupReward : public SupersonicBurstTickDecayReward {
	public:
		explicit SupersonicSpeedupReward(
			float peakTimeSeconds = 0.5f,
			float maxWindowSeconds = 30.0f
		) : SupersonicBurstTickDecayReward(peakTimeSeconds, maxWindowSeconds, 0.f) {}
	};

	/** Awards a wavedash landing only while the player is below supersonic. */
	class NonSupersonicWavedashReward : public WavedashReward {
	public:
		float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!player.prev || player.isSupersonic || player.prev->isSupersonic
				|| player.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD)
				return 0.f;
			return WavedashReward::GetReward(player, state, isFinal);
		}
	};

	/**
	 * Ground-only penalty (-1.0 raw -> -0.1 at weight 0.1) for spending boost while
	 * already supersonic (>= 2200 uu/s = 79.2 kph) on both the previous and current step.
	 */
	class SupersonicBoostWastePenalty : public Reward {
		static constexpr float kMaxSingleStepBoostDrain = 5.f;

		static bool IsAtSupersonic(const Player& player) {
			return player.isSupersonic || player.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
		}

	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			if (!player.prev || player.isDemoed || player.prev->isDemoed || !player.isOnGround)
				return 0.f;

			if (!IsAtSupersonic(*player.prev) || !IsAtSupersonic(player))
				return 0.f;

			const float boostSpent = player.prev->boost - player.boost;
			if (boostSpent <= 0.f || boostSpent > kMaxSingleStepBoostDrain)
				return 0.f;

			return -1.f;
		}
	};

	/**
	 * Boost pickup reward with configurable small-pad payout:
	 * - Default (smallPadWeight <= 0): preserves PickupBoostReward's sqrt(boost / 100)
	 *   delta while lifting 12-boost small pads to at least kMinSmallPadReward (0.35).
	 * - Override (bigPadWeight > 0 && smallPadWeight > 0): pays sqrt(boost / 100) delta
	 *   for big pads (weighted to bigPadWeight on 0 -> 100) and
	 *   (smallPadWeight / bigPadWeight) * clamp(gain / 12, 0, 1) for small pads.
	 */
	class CarnageBoostPickupReward : public Reward {
		static constexpr float kSmallPadAmount = 12.f;
		static constexpr float kMinSmallPadReward = 0.35f;
		static constexpr float kBigPadMinZ = 72.f;

		float smallPadScale = kMinSmallPadReward;
		bool useExplicitSmallPad = false;

	public:
		CarnageBoostPickupReward() = default;
		CarnageBoostPickupReward(float bigPadWeight, float smallPadWeight) {
			if (bigPadWeight > 0.f && smallPadWeight > 0.f) {
				smallPadScale = smallPadWeight / bigPadWeight;
				useExplicitSmallPad = true;
			}
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			if (!player.prev || player.isDemoed || player.prev->isDemoed)
				return 0.f;

			const float prevBoost = RS_CLAMP(player.prev->boost, 0.f, 100.f);
			const float curBoost = RS_CLAMP(player.boost, 0.f, 100.f);
			const float gain = curBoost - prevBoost;
			if (gain <= 0.f)
				return 0.f;

			const float sqrtGain = std::sqrt(curBoost / 100.f) - std::sqrt(prevBoost / 100.f);
			const float padScaled = smallPadScale * RS_CLAMP(gain / kSmallPadAmount, 0.f, 1.f);
			if (!useExplicitSmallPad)
				return RS_MAX(sqrtGain, padScaled);

			bool isSmallPad = (gain <= kSmallPadAmount + 1e-3f);
			if (isSmallPad && state.prev) {
				float bestSmallDistSq = 1e30f;
				float bestBigDistSq = 1e30f;
				bool foundDeactivated = false;
				for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
					if (state.prev->boostPads[i] && !state.boostPads[i]) {
						foundDeactivated = true;
						const float dSq = player.pos.DistSq2D(CommonValues::BOOST_LOCATIONS[i]);
						if (CommonValues::BOOST_LOCATIONS[i].z >= kBigPadMinZ)
							bestBigDistSq = RS_MIN(bestBigDistSq, dSq);
						else
							bestSmallDistSq = RS_MIN(bestSmallDistSq, dSq);
					}
				}
				if (foundDeactivated && bestBigDistSq < bestSmallDistSq)
					isSmallPad = false;
			}
			return isSmallPad ? padScaled : sqrtGain;
		}
	};
	/** Dense reward: sqrt of current boost, normalized to [0, 1]. */
	class BoostAmountReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			if (player.isDemoed)
				return 0.f;
			return std::sqrt(RS_CLAMP(player.boost, 0.f, 100.f) / 100.f);
		}
	};
	/**
	 * Rewards the scoring team linearly interpolated by ball speed at goal time
	 * between 0 km/h (0.0) and 216 km/h (1.0; yields 8.0 at weight 8.0).
	 */
	class GoalSpeedReward : public Reward {
		static constexpr float kMinSpeedKph = 0.f;
		static constexpr float kMaxSpeedKph = 216.f;

	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			if (!state.goalScored)
				return 0.f;

			const bool scored = (player.team != RS_TEAM_FROM_Y(state.ball.pos.y));
			if (!scored)
				return 0.f;

			const float speedKph = RLGC::Math::VelToKPH(state.ball.vel.Length());
			return RS_CLAMP((speedKph - kMinSpeedKph) / (kMaxSpeedKph - kMinSpeedKph), 0.f, 1.f);
		}
	};

	/**
	 * Shared combo base for "wave dash" (flat floor) and "wall wavedash" (curves & walls).
	 * Multiplies reward from 1x (dash 1) up to 4x (dashes 5-6) scaled by net speed gain
	 * over pre-dash takeoff, pays dashes that cross supersonic on landing before clearing
	 * the combo, detects same-step low wavedashes at tickSkip = 8, drops to 0.05x for
	 * stationary dashes, and drops to 0.002x after dash 6.
	 */
	class ComboDashRewardBase : public Reward {
	protected:
		struct ComboState {
			int count = 0;
			std::uint64_t lastDashTick = 0;
			float groundTimeSinceDash = 0.f;
			bool hasPreDashSample = false;
			float preDashSpeed = 0.f;
			Vec preDashPos = {};
		};

		static constexpr int kPeakCombo = 10;
		static constexpr int kMaxRewardedCombo = 11;
		static constexpr float kMinMultiplier = 1.0f;
		static constexpr float kMaxMultiplier = 10.0f;
		static constexpr float kPostCapMultiplier = 0.002f;
		static constexpr float kStationaryScale = 0.05f;
		static constexpr float kMinMeaningfulSpeedGain = 150.f;
		static constexpr float kSameStepMinFlipGain = 250.f;
		static constexpr float kPeakSpeedGain = 450.f;
		static constexpr float kMinSpeedGainScale = 0.35f;
		static constexpr float kMinTravelDistance = 200.f;
		static constexpr std::uint64_t kMaxComboGapTicks = 108ULL; // 0.9s at 120Hz
		static constexpr float kMaxGroundPauseSec = 0.40f;
		static constexpr float kMaxFlipAgeSec = 0.30f;
		static constexpr float kMinChainSpeed = 300.f;
		static constexpr float kFlatFloorNormalZMin = 0.96f;
		static constexpr float kFlatFloorMaxZ = 45.f;
		static constexpr float kWallMinZ = 25.f;
		static constexpr float kWallOrCurveNormalZMin = -0.65f;

		detail::InlineCarMap<ComboState> combos;

		virtual bool AcceptsDash(const Player& player) const = 0;
		virtual float DashScale(const Player&) const { return 1.0f; }

		static bool IsStateSupersonic(const Player& player) {
			return player.isSupersonic || player.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
		}

		template <typename ControlsT>
		static bool HasDodgeControls(const ControlsT& controls) {
			return (controls.jump > 0)
				&& (std::abs(controls.yaw) + std::abs(controls.pitch) + std::abs(controls.roll) >= 0.5f);
		}

		static float ComboMultiplier(int comboCount) {
			if (comboCount <= 0)
				return 0.f;
			if (comboCount > kMaxRewardedCombo)
				return kPostCapMultiplier;

			const float step = (kMaxMultiplier - kMinMultiplier) / static_cast<float>(kPeakCombo - 1);
			return RS_MIN(kMaxMultiplier, kMinMultiplier + step * static_cast<float>(comboCount - 1));
		}

		static void ClearComboChain(ComboState& combo) {
			combo.count = 0;
			combo.lastDashTick = 0;
			combo.groundTimeSinceDash = 0.f;
		}

		static void RecordPreDashSample(ComboState& combo, const Player& player) {
			if (!player.isOnGround || player.isDemoed)
				return;
			combo.preDashSpeed = player.vel.Length();
			combo.preDashPos = player.pos;
			combo.hasPreDashSample = true;
		}

	public:
		void Reset(const GameState&) override {
			combos.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& combo = combos.get_or_create(player);

			if (!player.prev) {
				RecordPreDashSample(combo, player);
				return 0.f;
			}

			if (player.isDemoed || player.prev->isDemoed
				|| player.updateCounter <= player.prev->updateCounter
				|| state.lastTickCount < combo.lastDashTick) {
				combo = {};
				RecordPreDashSample(combo, player);
				return 0.f;
			}

			if (IsStateSupersonic(*player.prev)) {
				combo = {};
				return 0.f;
			}

			if (combo.count > 0) {
				const bool expiredGap = (state.lastTickCount - combo.lastDashTick) > kMaxComboGapTicks;
				const bool expiredGround = combo.groundTimeSinceDash > kMaxGroundPauseSec;
				const bool tooSlow = player.vel.Length() < kMinChainSpeed;
				if (expiredGap || expiredGround || tooSlow)
					ClearComboChain(combo);
			}

			const bool landedFromAir = player.isOnGround && !player.prev->isOnGround;
			const bool crossStepFlip = player.prev->isFlipping && player.prev->flipTime <= kMaxFlipAgeSec;
			const bool sameStepFlip = !player.prev->isFlipping
				&& player.prev->HasFlipOrJump()
				&& !player.eventState.bumped
				&& !player.prev->eventState.bumped
				&& (HasDodgeControls(player.lastControls)
					|| HasDodgeControls(player.prevAction)
					|| HasDodgeControls(player.prev->prevAction))
				&& (player.vel.Length() - player.prev->vel.Length()) >= kSameStepMinFlipGain;
			const bool isDashLanding = landedFromAir && (crossStepFlip || sameStepFlip);

			if (isDashLanding) {
				const float landingSpeed = player.vel.Length();
				const float refSpeed = combo.hasPreDashSample ? combo.preDashSpeed : player.prev->vel.Length();
				const float speedGain = landingSpeed - refSpeed;
				const float travelDist = combo.hasPreDashSample
					? (player.pos - combo.preDashPos).Length()
					: kMinTravelDistance;

				RecordPreDashSample(combo, player);

				if (!AcceptsDash(player)) {
					ClearComboChain(combo);
					return 0.f;
				}

				if (speedGain < kMinMeaningfulSpeedGain || travelDist < kMinTravelDistance) {
					ClearComboChain(combo);
					return kStationaryScale;
				}

				combo.count++;
				combo.lastDashTick = state.lastTickCount;
				combo.groundTimeSinceDash = 0.f;
				const float speedScale = RS_CLAMP(speedGain / kPeakSpeedGain, kMinSpeedGainScale, 1.f);
				const float reward = ComboMultiplier(combo.count) * speedScale * DashScale(player);
				if (IsStateSupersonic(player))
					ClearComboChain(combo);
				return reward;
			}

			if (IsStateSupersonic(player)) {
				combo = {};
				return 0.f;
			}

			RecordPreDashSample(combo, player);
			if (combo.count > 0 && player.isOnGround)
				combo.groundTimeSinceDash += state.deltaTime;

			return 0.f;
		}
	};

	/** "wave dash": flat-floor wavedash combo only (1x -> 10x, max rewarded combo 11, then 0.002x). */
	class WaveDashReward : public ComboDashRewardBase {
	protected:
		bool AcceptsDash(const Player& player) const override {
			return player.rotMat.up.z >= kFlatFloorNormalZMin && player.pos.z <= kFlatFloorMaxZ;
		}
	};

	/** "wall wavedash": curve & wall wavedash combo (1x -> 10x, max rewarded combo 11, then 0.002x); 1/16x while boosting. */
	class WallWaveDashReward : public ComboDashRewardBase {
	protected:
		static constexpr float kBoostedDashScale = 1.0f / 16.0f;

		bool AcceptsDash(const Player& player) const override {
			return player.rotMat.up.z < kFlatFloorNormalZMin
				&& player.rotMat.up.z >= kWallOrCurveNormalZMin
				&& player.pos.z > kWallMinZ
				&& player.pos.z < CommonValues::CEILING_Z - 150.f;
		}

		float DashScale(const Player& player) const override {
			const bool usedBoost =
				(player.boost > 0.f && (player.timeSpentBoosting > 0.f || player.lastControls.boost))
				|| (player.prev && player.prev->boost > 0.f && (player.prev->timeSpentBoosting > 0.f || player.prev->lastControls.boost));
			return usedBoost ? kBoostedDashScale : 1.0f;
		}
	};

	/**
	 * Rewards mid-air ball touches scaled by airtime and ball height, paying
	 * full value on the first qualifying air touch of an episode and 25% thereafter.
	 * Low hops below kMinBaseReward pay 0 and do not consume the first-touch bonus.
	 */
	class AirTouchReward : public Reward {
		static constexpr float kSubsequentTouchScale = 0.25f;
		static constexpr float kFullAirTime = 1.0f;
		static constexpr float kFullBallHeight = 1000.f;
		static constexpr float kMinBaseReward = 0.2f;
		detail::InlineCarMap<bool> hadFirstAirTouch;

	public:
		void Reset(const GameState&) override {
			hadFirstAirTouch.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			if (!player.ballTouchedStep || player.isOnGround)
				return 0.f;

			const float airTimeFraction = RS_CLAMP(player.airTime / kFullAirTime, 0.f, 1.f);
			const float heightFraction = RS_CLAMP(state.ball.pos.z / kFullBallHeight, 0.f, 1.f);
			const float baseReward = RS_MIN(airTimeFraction, heightFraction);
			if (baseReward < kMinBaseReward)
				return 0.f;

			auto& touchedThisEpisode = hadFirstAirTouch.get_or_create(player);
			const float scale = touchedThisEpisode ? kSubsequentTouchScale : 1.f;
			touchedThisEpisode = true;
			return baseReward * scale;
		}
	};

	/**
	 * Nexto + Opti hybrid aerial contact reward:
	 * - Pays strictly on airborne ball touches above kMinBallZ (120 uu), eliminating free InAir step farming.
	 * - Combines Opti's low jump-touch ramp (catching crisp single-jump hits > 120 uu immediately)
	 *   with Nexto's squared cube-root avgHeight scaling and open-field wall-distance multiplier.
	 * - Scales consecutive airborne touches upward (Opti cons_air_touches streak) up to 2.0x.
	 */
	class AerialContactReward : public Reward {
		static constexpr float kMinBallZ = 120.f;
		static constexpr float kMaxBallZ = CommonValues::CEILING_Z - CommonValues::BALL_RADIUS;
		static constexpr float kDribbleHeightZ = 150.f;

		struct StreakState {
			int consTouches = 0;
			std::uint64_t lastTick = 0;
		};

		detail::InlineCarMap<StreakState> streaks;

		static float DistToClosestWall(float x, float y) {
			const float absX = std::fabs(x);
			const float absY = std::fabs(y);
			const float distSideWall = std::fabs(CommonValues::SIDE_WALL_X - absX);
			const float distBackWall = std::fabs(CommonValues::BACK_WALL_Y - absY);

			constexpr float x1 = CommonValues::SIDE_WALL_X - 1152.f;
			constexpr float y1 = CommonValues::BACK_WALL_Y;
			constexpr float x2 = CommonValues::SIDE_WALL_X;
			constexpr float y2 = CommonValues::BACK_WALL_Y - 1152.f;
			constexpr float segX = x2 - x1;
			constexpr float segY = y2 - y1;
			constexpr float lenSq = segX * segX + segY * segY;

			const float param = RS_CLAMP(((absX - x1) * segX + (absY - y1) * segY) / lenSq, 0.f, 1.f);
			const float dx = absX - (x1 + param * segX);
			const float dy = absY - (y1 + param * segY);
			const float distCornerWall = std::sqrt(dx * dx + dy * dy);
			return RS_MIN(distSideWall, RS_MIN(distBackWall, distCornerWall));
		}

	public:
		void Reset(const GameState&) override {
			streaks.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = streaks.get_or_create(player);
			if (state.lastTickCount < entry.lastTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (player.isDemoed || player.isOnGround || (player.ballTouchedStep && state.ball.pos.z <= kMinBallZ)) {
				entry.consTouches = 0;
				return 0.f;
			}

			if (!player.ballTouchedStep)
				return 0.f;

			entry.consTouches++;

			const float lowJumpFrac = RS_CLAMP((state.ball.pos.z - kMinBallZ) / (kMaxBallZ - kMinBallZ), 0.f, 1.f);
			const float avgHeight = 0.5f * (player.pos.z + state.ball.pos.z);
			const float hx = std::cbrt(RS_CLAMP(
				(avgHeight - kDribbleHeightZ) / (CommonValues::CEILING_Z - kDribbleHeightZ),
				0.f,
				1.f
			));
			const float highAirFrac = hx * hx;
			const float baseHeight = RS_CLAMP(0.25f * lowJumpFrac + 0.75f * highAirFrac, 0.f, 1.f);

			const float wallDistFrac = 1.f - std::exp(
				-DistToClosestWall(player.pos.x, player.pos.y) / CommonValues::CAR_MAX_SPEED
			);
			const float wallScale = 0.7f + 0.3f * wallDistFrac;

			const float comboScale = entry.consTouches > 1
				? (1.f + RS_MIN(std::pow(1.4f, static_cast<float>(entry.consTouches)), 5.f) / 5.f)
				: 1.f;

			return baseHeight * wallScale * comboScale;
		}
	};

	/**
	 * Dense aerial bridge: rewards velocity toward the ball while airborne
	 * and the ball sits strictly above full goal height (GOAL_HEIGHT = 642.775 uu),
	 * scaling linearly from 0 at GOAL_HEIGHT to 1.0 at ceiling.
	 */
	class AirApproachReward : public Reward {
		static constexpr float kMinBallHeight = CommonValues::GOAL_HEIGHT;
		static constexpr float kMaxBallHeight = CommonValues::CEILING_Z - CommonValues::BALL_RADIUS;

	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			if (player.isDemoed || player.isOnGround || state.ball.pos.z <= kMinBallHeight)
				return 0.f;

			const Vec toBall = state.ball.pos - player.pos;
			if (toBall.LengthSq() <= 1e-6f)
				return 0.f;

			const float approachFrac = RS_CLAMP(
				toBall.Normalized().Dot(player.vel) / CommonValues::CAR_MAX_SPEED,
				0.f,
				1.f
			);
			const float heightScale = RS_CLAMP(
				(state.ball.pos.z - kMinBallHeight) / (kMaxBallHeight - kMinBallHeight),
				0.f,
				1.f
			);
			return approachFrac * heightScale;
		}
	};

	namespace detail {
		struct WallPopCandidate {
			Vec inwardNormal = Vec(0.f, 0.f, 0.f);
			bool hasInwardNormal = false;
		};

		inline Vec EnemyGoalCenter(Team team) {
			return (team == Team::BLUE)
				? CommonValues::ORANGE_GOAL_CENTER
				: CommonValues::BLUE_GOAL_CENTER;
		}

		inline bool OpponentTouchedBall(const Player& player, const GameState& state) {
			for (const auto& other : state.players) {
				if (other.carId != player.carId && other.team != player.team && other.ballTouchedStep)
					return true;
			}
			return false;
		}

		inline bool IsOnWallPopSurface(const Player& player, float minZ, float maxZ) {
			return player.isOnGround
				&& player.rotMat.up.z < 0.65f
				&& player.rotMat.up.z >= -0.65f
				&& player.pos.z >= minZ
				&& player.pos.z <= maxZ;
		}

		inline float EvaluateWallPopSetup(
			const Player& player,
			const GameState& state,
			const Vec& inwardNormal,
			float minZ,
			float maxZ,
			float minInwardSpeed,
			float peakInwardSpeed
		) {
			if (state.ball.pos.z <= minZ || state.ball.pos.z > maxZ || state.ball.vel.z < -100.f)
				return 0.f;

			const float inwardSpeed = state.ball.vel.Dot(inwardNormal);
			if (inwardSpeed < minInwardSpeed)
				return 0.f;

			const Vec toOppGoal = EnemyGoalCenter(player.team) - state.ball.pos;
			float goalVelDot = 0.f;
			if (toOppGoal.LengthSq() > 1e-4f) {
				const Vec toOppGoalDir = toOppGoal.Normalized();
				if (state.ball.vel.Dot(toOppGoalDir) < 0.f)
					return 0.f;
				if (state.ball.vel.LengthSq() > 1e-4f)
					goalVelDot = RS_CLAMP(state.ball.vel.Normalized().Dot(toOppGoalDir), 0.f, 1.f);
			}

			const float inwardFrac = RS_CLAMP(
				(inwardSpeed - minInwardSpeed) / (peakInwardSpeed - minInwardSpeed),
				0.f,
				1.f
			);
			const float upwardScale = RS_CLAMP((state.ball.vel.z + 100.f) / 600.f, 0.25f, 1.f);
			const float ballSpeed = state.ball.vel.Length();
			const float controlScale = ballSpeed <= 1400.f
				? 1.f
				: RS_CLAMP(1.f - ((ballSpeed - 1400.f) / 1400.f) * 0.65f, 0.35f, 1.f);
			const float goalAlignScale = 0.35f + 0.65f * goalVelDot;

			return inwardFrac * upwardScale * controlScale * goalAlignScale;
		}

		inline bool IsFreshAirborneBallReset(const Player& player, const GameState& state, float minBallZ) {
			if (!player.prev
				|| player.isDemoed
				|| player.prev->isDemoed
				|| player.updateCounter <= player.prev->updateCounter)
				return false;

			if (player.prev->isOnGround || player.isOnGround)
				return false;

			if (!player.ballTouchedStep || state.ball.pos.z <= minBallZ)
				return false;

			return !player.prev->HasFlipReset() && player.HasFlipReset();
		}
	}

	/**
	 * Dense offensive wall-climb shaping: fires strictly when the ball is above minBallZ
	 * (default: goal crossbar height) near a side wall, climbing upward toward the opponent's half
	 * with the car close and supporting behind it.
	 */
	class WallClimbCarryReward : public Reward {
		static constexpr float kMaxBallZ = 1400.f;
		static constexpr float kMinSideWallX = 3100.f;
		static constexpr float kMinClimbVelZ = 150.f;
		static constexpr float kPeakClimbVelZ = 750.f;
		static constexpr float kMaxCarBallDist = 350.f;

		float minBallZ;

	public:
		explicit WallClimbCarryReward(float minBallZ = CommonValues::GOAL_HEIGHT)
			: minBallZ(minBallZ) {}

		float GetReward(const Player& player, const GameState& state, bool) override {
			if (player.isDemoed || !player.isOnGround)
				return 0.f;

			if (state.ball.pos.z <= minBallZ || state.ball.pos.z > kMaxBallZ)
				return 0.f;

			if (std::abs(state.ball.pos.x) < kMinSideWallX && std::abs(player.rotMat.up.z) >= 0.7f)
				return 0.f;

			if (state.ball.vel.z < kMinClimbVelZ)
				return 0.f;

			const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
			if (toOppGoal.LengthSq() <= 1e-4f)
				return 0.f;
			const Vec toOppGoalDir = toOppGoal.Normalized();
			if (state.ball.vel.Dot(toOppGoalDir) <= 0.f)
				return 0.f;

			const Vec carToBall = state.ball.pos - player.pos;
			const float dist = carToBall.Length();
			if (dist > kMaxCarBallDist || carToBall.Dot(toOppGoalDir) < -60.f)
				return 0.f;

			const float closeness = 1.f - RS_CLAMP(dist / kMaxCarBallDist, 0.f, 1.f);
			const float climbScale = RS_CLAMP(
				(state.ball.vel.z - kMinClimbVelZ) / (kPeakClimbVelZ - kMinClimbVelZ),
				0.f,
				1.f
			);
			const float forwardScale = state.ball.vel.LengthSq() > 1e-4f
				? RS_CLAMP(0.35f + 0.65f * RS_CLAMP(state.ball.vel.Normalized().Dot(toOppGoalDir), 0.f, 1.f), 0.f, 1.f)
				: 0.35f;

			return closeness * climbScale * forwardScale;
		}
	};

	/**
	 * Rewards wall-to-air-dribble setups above minWallZ (default: crossbar height): triggers when a car on
	 * (or within 0.75s of) a wall pops the ball inward above minWallZ toward the opponent's goal.
	 * Uses a 3.0s per-car cooldown to prevent wall-tap farming.
	 */
	class WallAirDribbleSetupReward : public Reward {
		static constexpr float kMaxWallZ = CommonValues::CEILING_Z - 150.f;
		static constexpr std::uint64_t kMaxWallGapTicks = 90ULL;
		static constexpr std::uint64_t kCooldownTicks = 360ULL;
		static constexpr float kMinInwardSpeed = 200.f;
		static constexpr float kPeakInwardSpeed = 900.f;

		struct WallTrack {
			Vec inwardNormal = Vec(0.f, 0.f, 0.f);
			std::uint64_t lastWallTick = 0;
			std::uint64_t lastRewardTick = 0;
			bool hasWallSample = false;
			bool hasRewarded = false;
		};

		float minWallZ;
		detail::InlineCarMap<WallTrack> tracks;

	public:
		explicit WallAirDribbleSetupReward(float minWallZ = CommonValues::GOAL_HEIGHT)
			: minWallZ(minWallZ) {}

		void Reset(const GameState&) override {
			tracks.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& track = tracks.get_or_create(player);

			if (state.lastTickCount < track.lastWallTick
				|| (track.hasRewarded && state.lastTickCount < track.lastRewardTick)) {
				track = {};
			}

			if (player.isDemoed) {
				track.hasWallSample = false;
				return 0.f;
			}

			if (detail::IsOnWallPopSurface(player, minWallZ, kMaxWallZ)) {
				const Vec horizNormal(player.rotMat.up.x, player.rotMat.up.y, 0.f);
				if (horizNormal.LengthSq() > 1e-4f) {
					track.inwardNormal = horizNormal.Normalized();
					track.lastWallTick = state.lastTickCount;
					track.hasWallSample = true;
				}
			}

			if (!player.ballTouchedStep || !track.hasWallSample)
				return 0.f;

			if ((state.lastTickCount - track.lastWallTick) > kMaxWallGapTicks)
				return 0.f;

			if (track.hasRewarded && (state.lastTickCount - track.lastRewardTick) < kCooldownTicks)
				return 0.f;

			const float reward = detail::EvaluateWallPopSetup(
				player,
				state,
				track.inwardNormal,
				minWallZ,
				kMaxWallZ,
				kMinInwardSpeed,
				kPeakInwardSpeed
			);
			if (reward <= 0.f)
				return 0.f;

			track.hasRewarded = true;
			track.lastRewardTick = state.lastTickCount;
			return reward;
		}
	};

	/**
	 * Dense airborne follow-up above minBallFloorZ (default: crossbar height) after a wall pop
	 * (or optional airborne goalward pop): rewards staying close to the ball while closing distance
	 * to the opponent's goal, extending on airborne touches (up to 5.0s total) and cancelling when
	 * dropping <= minBallFloorZ, landing, or opponent touch.
	 */
	class AirDribbleChaseReward : public Reward {
		static constexpr float kMinWallZ = CommonValues::GOAL_HEIGHT;
		static constexpr float kMaxWallZ = CommonValues::CEILING_Z - 150.f;
		static constexpr std::uint64_t kMaxWallGapTicks = 90ULL;
		static constexpr std::uint64_t kChaseWindowTicks = 300ULL;
		static constexpr std::uint64_t kTouchExtendTicks = 120ULL;
		static constexpr std::uint64_t kMaxChaseWindowTicks = 600ULL;
		static constexpr float kMinInwardSpeed = 200.f;
		static constexpr float kPeakInwardSpeed = 900.f;
		static constexpr float kCloseCarryDist = 220.f;
		static constexpr float kClosenessFalloffDist = 1500.f;

		struct ChaseState {
			Vec inwardNormal = Vec(0.f, 0.f, 0.f);
			std::uint64_t lastWallTick = 0;
			std::uint64_t popTick = 0;
			std::uint64_t carryDeadlineTick = 0;
			std::uint64_t lastTick = 0;
			float prevDist = 0.f;
			float prevBallGoalDist = 0.f;
			bool hasWallSample = false;
			bool chaseActive = false;
			bool armedByWallPop = false;
			bool hasPrevDist = false;
			bool leftSurface = false;
		};

		float minBallFloorZ;
		bool allowAirPopTrigger;
		detail::InlineCarMap<ChaseState> chases;

		static void ArmChase(
			ChaseState& entry,
			std::uint64_t tick,
			float distNow,
			float ballGoalDistNow,
			bool leftSurface,
			bool armedByWallPop
		) {
			entry.chaseActive = true;
			entry.armedByWallPop = armedByWallPop;
			entry.popTick = tick;
			entry.carryDeadlineTick = tick + kChaseWindowTicks;
			entry.prevDist = distNow;
			entry.prevBallGoalDist = ballGoalDistNow;
			entry.hasPrevDist = true;
			entry.leftSurface = leftSurface;
		}

	public:
		explicit AirDribbleChaseReward(float minFloorZ = CommonValues::GOAL_HEIGHT, bool allowAirPopTrigger = false)
			: minBallFloorZ(minFloorZ), allowAirPopTrigger(allowAirPopTrigger) {}

		void Reset(const GameState&) override {
			chases.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = chases.get_or_create(player);

			if (state.lastTickCount < entry.lastTick || state.lastTickCount < entry.lastWallTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (player.isDemoed) {
				entry.hasWallSample = false;
				entry.chaseActive = false;
				entry.hasPrevDist = false;
				return 0.f;
			}

			if (detail::IsOnWallPopSurface(player, minBallFloorZ, kMaxWallZ)) {
				const Vec horizNormal(player.rotMat.up.x, player.rotMat.up.y, 0.f);
				if (horizNormal.LengthSq() > 1e-4f) {
					entry.inwardNormal = horizNormal.Normalized();
					entry.lastWallTick = state.lastTickCount;
					entry.hasWallSample = true;
				}
			}

			const float distNow = (state.ball.pos - player.pos).Length();
			const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
			const float ballGoalDistNow = toOppGoal.Length();

			if (player.ballTouchedStep
				&& entry.hasWallSample
				&& (state.lastTickCount - entry.lastWallTick) <= kMaxWallGapTicks) {
				const float setupScore = detail::EvaluateWallPopSetup(
					player,
					state,
					entry.inwardNormal,
					minBallFloorZ,
					kMaxWallZ,
					kMinInwardSpeed,
					kPeakInwardSpeed
				);
				if (setupScore > 0.f) {
					ArmChase(entry, state.lastTickCount, distNow, ballGoalDistNow, !player.isOnGround, true);
					return 0.f;
				}
			}

			if (allowAirPopTrigger
				&& !entry.chaseActive
				&& !player.isOnGround
				&& player.ballTouchedStep
				&& state.ball.pos.z > minBallFloorZ
				&& toOppGoal.LengthSq() > 1e-4f) {
				const Vec toOppGoalDir = toOppGoal.Normalized();
				if (toOppGoalDir.Dot(state.ball.vel) > 0.f) {
					ArmChase(entry, state.lastTickCount, distNow, ballGoalDistNow, true, false);
					return 0.f;
				}
			}

			if (!entry.chaseActive)
				return 0.f;

			if (state.lastTickCount > entry.carryDeadlineTick
				|| state.ball.pos.z <= minBallFloorZ
				|| detail::OpponentTouchedBall(player, state)) {
				entry.chaseActive = false;
				entry.hasPrevDist = false;
				return 0.f;
			}

			if (!player.isOnGround) {
				entry.leftSurface = true;
				if (player.ballTouchedStep) {
					entry.carryDeadlineTick = RS_MIN(
						entry.popTick + kMaxChaseWindowTicks,
						RS_MAX(entry.carryDeadlineTick, state.lastTickCount + kTouchExtendTicks)
					);
				}
			} else if (entry.leftSurface && player.rotMat.up.z >= 0.85f) {
				entry.chaseActive = false;
				entry.hasPrevDist = false;
				return 0.f;
			}

			if (player.isOnGround) {
				entry.prevDist = distNow;
				entry.prevBallGoalDist = ballGoalDistNow;
				entry.hasPrevDist = true;
				return 0.f;
			}

			if (!entry.hasPrevDist) {
				entry.prevDist = distNow;
				entry.prevBallGoalDist = ballGoalDistNow;
				entry.hasPrevDist = true;
				return 0.f;
			}

			const float deltaDist = entry.prevDist - distNow;
			const float ballGoalDistDelta = entry.prevBallGoalDist - ballGoalDistNow;
			entry.prevDist = distNow;
			entry.prevBallGoalDist = ballGoalDistNow;

			const float dt = state.deltaTime > 1e-4f ? state.deltaTime : (CommonValues::TICK_TIME * 8.f);
			const float maxStepMove = CommonValues::CAR_MAX_SPEED * dt;
			constexpr float kCarryGoalSpeed = 1100.f;
			const float ballGoalProgress = RS_CLAMP(ballGoalDistDelta / (kCarryGoalSpeed * dt), -1.f, 1.f);
			const float goalDirSpeed = toOppGoal.LengthSq() > 1e-4f
				? RS_CLAMP(state.ball.vel.Dot(toOppGoal.Normalized()) / kCarryGoalSpeed, -1.f, 1.f)
				: 0.f;
			const float goalProgressScore = RS_MAX(ballGoalProgress, goalDirSpeed * 0.95f);

			if (goalProgressScore < -0.05f)
				return entry.armedByWallPop ? RS_MIN(0.f, goalProgressScore) : 0.f;

			if (distNow <= kCloseCarryDist)
				return RS_CLAMP(0.15f + 0.85f * RS_CLAMP(goalProgressScore, 0.f, 1.f), 0.f, 1.f);

			const float rate = RS_CLAMP(deltaDist / maxStepMove, -1.f, 1.f);
			if (deltaDist < 0.f)
				return entry.armedByWallPop ? rate : 0.f;

			const float closeness = 1.f - RS_CLAMP(
				(distNow - kCloseCarryDist) / kClosenessFalloffDist,
				0.f,
				1.f
			);
			const float goalScale = RS_CLAMP(0.25f + 0.75f * RS_CLAMP(goalProgressScore, 0.f, 1.f), 0.f, 1.f);
			return RS_CLAMP((0.65f * rate + 0.35f * closeness) * goalScale, 0.f, 1.f);
		}
	};

	/**
	 * Opti-style airborne shot reward combining ball acceleration and goalward speed,
	 * weighted by alignment toward the opponent's goal center. Tracks pre-step ball
	 * velocity once per tick so all players on a tick compare against the same prior state.
	 */
	class AirShotReward : public Reward {
		static constexpr float kMinBallZ = CommonValues::GOAL_HEIGHT * 0.75f;

		Vec prevBallVel = Vec(0.f, 0.f, 0.f);
		Vec prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
		std::uint64_t lastTick = 0;
		bool hasSample = false;
		bool hasPrevBallVel = false;

		void SyncStep(const GameState& state) {
			if (!hasSample || state.lastTickCount < lastTick) {
				prevBallVel = state.ball.vel;
				prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
				lastTick = state.lastTickCount;
				hasSample = true;
				hasPrevBallVel = false;
				return;
			}

			if (state.lastTickCount > lastTick) {
				prevBallVelBeforeStep = prevBallVel;
				prevBallVel = state.ball.vel;
				lastTick = state.lastTickCount;
				hasPrevBallVel = true;
			}
		}

	public:
		void Reset(const GameState&) override {
			prevBallVel = Vec(0.f, 0.f, 0.f);
			prevBallVelBeforeStep = Vec(0.f, 0.f, 0.f);
			lastTick = 0;
			hasSample = false;
			hasPrevBallVel = false;
		}

		void PreStep(const GameState& state) override {
			SyncStep(state);
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			SyncStep(state);

			if (player.isDemoed || player.isOnGround || !player.ballTouchedStep || state.ball.pos.z <= kMinBallZ)
				return 0.f;

			const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
			if (toOppGoal.LengthSq() <= 1e-4f || state.ball.vel.LengthSq() <= 1e-4f)
				return 0.f;

			const Vec toOppGoalDir = toOppGoal.Normalized();
			const float goalAlign = RS_CLAMP(state.ball.vel.Normalized().Dot(toOppGoalDir), 0.f, 1.f);
			if (goalAlign <= 0.f)
				return 0.f;

			const float accelFrac = hasPrevBallVel
				? RS_CLAMP((state.ball.vel - prevBallVelBeforeStep).Length() / 4600.f, 0.f, 1.f)
				: 0.f;
			const float goalSpeedFrac = RS_CLAMP(state.ball.vel.Dot(toOppGoalDir) / 2500.f, 0.f, 1.f);

			return RS_CLAMP((0.6f * accelFrac + 0.4f * goalSpeedFrac) * goalAlign, 0.f, 1.f);
		}
	};

	/**
	 * Opti-inspired upside-down alignment shaping underneath an elevated ball
	 * to guide cars into acquiring a flip reset.
	 */
	class FlipResetHelpReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			if (player.isDemoed || player.isOnGround || player.HasFlipReset() || state.ball.pos.z <= 300.f)
				return 0.f;

			const Vec toBall = state.ball.pos - player.pos;
			if (toBall.LengthSq() <= 1e-4f)
				return 0.f;

			const Vec carBottom = -player.rotMat.up;
			const float upness = RS_CLAMP(Vec(0.f, 0.f, 1.f).Dot(carBottom), 0.f, 1.f);
			const float bottomBallRatio = RS_CLAMP(toBall.Normalized().Dot(carBottom), 0.f, 1.f);
			const float heightRatio = RS_CLAMP((state.ball.pos.z - 300.f) / 1100.f, 0.f, 1.f);

			const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - player.pos;
			const float alignRatio = toOppGoal.LengthSq() > 1e-4f
				? RS_CLAMP(toOppGoal.Normalized().Dot(player.rotMat.forward), 0.f, 1.f)
				: 0.f;

			const Vec posDiff(toBall.x, toBall.y, toBall.z * 2.f);
			const float closeness = RS_CLAMP(150.f / (posDiff.Length() + 150.f), 0.f, 1.f);

			return RS_CLAMP(
				upness * bottomBallRatio * heightRatio * (0.25f + 0.75f * alignRatio) * closeness,
				0.f,
				1.f
			);
		}
	};

	/**
	 * Rewards speed toward the ball strictly while the ball sits stationary at kickoff center.
	 * In multi-car teams, only the closest non-demoed teammate to the ball qualifies.
	 */
	class KickoffSpeedReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			if (player.isDemoed)
				return 0.f;
			if (std::fabs(state.ball.pos.x) > 10.f
				|| std::fabs(state.ball.pos.y) > 10.f
				|| state.ball.vel.LengthSq() > 1.f) {
				return 0.f;
			}

			const Vec toBall = state.ball.pos - player.pos;
			const float myDistSq = toBall.LengthSq();
			if (myDistSq <= 1e-4f)
				return 0.f;

			for (const auto& other : state.players) {
				if (other.carId == player.carId || other.team != player.team || other.isDemoed)
					continue;
				if ((state.ball.pos - other.pos).LengthSq() + 1e-2f < myDistSq)
					return 0.f;
			}

			return RS_CLAMP(
				(toBall / std::sqrt(myDistSq)).Dot(player.vel) / CommonValues::CAR_MAX_SPEED,
				0.f,
				1.f
			);
		}
	};

	/**
	 * Air dribble reward: pays from the second touch of one airborne flight,
	 * only if the ball heads toward the opponent's goal.
	 */
	class AirDribbleReward : public Reward {
		struct FlightState {
			int airTouches = 0;
			std::uint64_t lastTick = 0;
		};
		detail::InlineCarMap<FlightState> flights;

	public:
		void Reset(const GameState&) override {
			flights.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = flights.get_or_create(player);
			if (state.lastTickCount < entry.lastTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (player.isDemoed || player.isOnGround) {
				entry.airTouches = 0;
				return 0.f;
			}

			if (!player.ballTouchedStep)
				return 0.f;

			entry.airTouches++;
			if (entry.airTouches < 2)
				return 0.f;

			const Vec targetGoal = (player.team == Team::BLUE)
				? CommonValues::ORANGE_GOAL_CENTER
				: CommonValues::BLUE_GOAL_CENTER;
			const Vec toOppGoal = targetGoal - state.ball.pos;
			if (toOppGoal.LengthSq() <= 1e-4f)
				return 0.f;

			const float goalVel = toOppGoal.Normalized().Dot(state.ball.vel);
			if (goalVel <= 0.f)
				return 0.f;

			return RS_CLAMP(goalVel / CommonValues::CAR_MAX_SPEED, 0.f, 1.f);
		}
	};

	/**
	 * Standalone flip-reset reward: fires from any airborne state (without needing air dribbling)
	 * whenever the car gains a fresh flip reset from touching the ball strictly above half goal-post height
	 * (GOAL_HEIGHT * 0.5) and away from walls and ceiling. Uncapped for chained resets after spending a flip.
	 */
	class FlipResetReward : public Reward {
		static constexpr float kMinBallZ = CommonValues::GOAL_HEIGHT * 0.5f;
		static constexpr float kWallClearance = 250.f;
		static constexpr float kCeilingClearance = 250.f;

	public:
		float GetReward(const Player& player, const GameState& state, bool) override {
			if (!detail::IsFreshAirborneBallReset(player, state, kMinBallZ))
				return 0.f;

			if (std::fabs(state.ball.pos.x) >= CommonValues::SIDE_WALL_X - kWallClearance
				|| std::fabs(state.ball.pos.y) >= CommonValues::BACK_WALL_Y - kWallClearance
				|| state.ball.pos.z >= CommonValues::CEILING_Z - kCeilingClearance) {
				return 0.f;
			}

			const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
			float goalAlign = 0.f;
			if (toOppGoal.LengthSq() > 1e-4f && state.ball.vel.LengthSq() > 1e-4f)
				goalAlign = RS_CLAMP(state.ball.vel.Normalized().Dot(toOppGoal.Normalized()), 0.f, 1.f);

			return 0.5f + 0.5f * goalAlign;
		}
	};

	/**
	 * Standalone reward for converting a ball-acquired flip reset into an attacking flip touch
	 * toward the opponent's goal above half goal-post height (GOAL_HEIGHT * 0.5).
	 */
	class FlipResetStrikeReward : public Reward {
		static constexpr float kMinBallZ = CommonValues::GOAL_HEIGHT * 0.5f;
		static constexpr float kPeakStrikeGoalSpeed = 1400.f;

		struct StrikeState {
			bool armedReset = false;
			bool flipWindow = false;
			std::uint64_t flipTick = 0;
			std::uint64_t lastTick = 0;
		};

		float maxFlipStartDist;
		std::uint64_t strikeWindowTicks;
		float flipUseBonus;
		detail::InlineCarMap<StrikeState> states;

	public:
		explicit FlipResetStrikeReward(
			float maxFlipStartDist = 320.f,
			std::uint64_t strikeWindowTicks = 42ULL,
			float flipUseBonus = 0.f
		)
			: maxFlipStartDist(maxFlipStartDist),
			  strikeWindowTicks(strikeWindowTicks),
			  flipUseBonus(flipUseBonus) {}

		void Reset(const GameState&) override {
			states.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = states.get_or_create(player);

			if (state.lastTickCount < entry.lastTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (player.isDemoed || player.isOnGround) {
				entry.armedReset = false;
				entry.flipWindow = false;
				return 0.f;
			}

			if (detail::IsFreshAirborneBallReset(player, state, kMinBallZ)) {
				entry.armedReset = true;
				entry.flipWindow = false;
			}

			float stepReward = 0.f;
			if (entry.armedReset && player.prev) {
				const bool startedFlip = (!player.prev->hasFlipped && player.hasFlipped)
					|| (!player.prev->isFlipping && player.isFlipping);
				if (startedFlip) {
					entry.armedReset = false;
					if ((state.ball.pos - player.pos).Length() <= maxFlipStartDist) {
						entry.flipWindow = true;
						entry.flipTick = state.lastTickCount;
						if (flipUseBonus > 0.f)
							stepReward += flipUseBonus;
					}
				}
			}

			if (!entry.flipWindow)
				return stepReward;

			if ((state.lastTickCount - entry.flipTick) > strikeWindowTicks
				|| detail::OpponentTouchedBall(player, state)) {
				entry.flipWindow = false;
				return stepReward;
			}

			if (player.ballTouchedStep && state.ball.pos.z > kMinBallZ) {
				entry.flipWindow = false;
				const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
				if (toOppGoal.LengthSq() <= 1e-4f)
					return stepReward;
				return stepReward + RS_CLAMP(state.ball.vel.Dot(toOppGoal.Normalized()) / kPeakStrikeGoalSpeed, 0.f, 1.f);
			}

			return stepReward;
		}
	};

	/**
	 * Completion reward for scoring out of an above-crossbar air dribble or above-half-goal
	 * flip-reset strike. Pays +1.0 to the scoring team and concedeScale (-0.8) to the conceding team.
	 */
	class AirDribbleGoalReward : public Reward {
		static constexpr float kCrossbarZ = CommonValues::GOAL_HEIGHT;
		static constexpr float kHalfGoalZ = CommonValues::GOAL_HEIGHT * 0.5f;
		static constexpr float kCloseCarryDist = 350.f;
		static constexpr float kMinDeadFloorZ = 180.f;
		static constexpr float kMaxDeadFloorVelZ = 80.f;
		static constexpr std::uint64_t kMaxDeadFloorTicks = 60ULL;
		static constexpr std::uint64_t kFinishGraceTicks = 180ULL;

		struct CarryTrack {
			std::uint64_t armedUntilTick = 0;
			std::uint64_t lastTick = 0;
			std::uint64_t deadFloorTicks = 0;
			bool hasWallPop = false;
			bool armedBallReset = false;
			bool flipWindow = false;
			std::uint64_t flipTick = 0;
			std::uint64_t lastWallTick = 0;
			Vec inwardNormal = Vec(0.f, 0.f, 0.f);
		};

		float concedeScale;
		bool armOpenAerials;
		detail::InlineCarMap<CarryTrack> tracks;

	public:
		explicit AirDribbleGoalReward(float concedeScale = -0.8f, bool armOpenAerials = false)
			: concedeScale(concedeScale), armOpenAerials(armOpenAerials) {}

		void Reset(const GameState&) override {
			tracks.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = tracks.get_or_create(player);

			if (state.lastTickCount < entry.lastTick)
				entry = {};
			entry.lastTick = state.lastTickCount;

			if (!state.goalScored) {
				if (player.isDemoed) {
					entry = { 0, state.lastTickCount };
					return 0.f;
				}

				if (detail::OpponentTouchedBall(player, state)) {
					entry.armedUntilTick = 0;
					entry.hasWallPop = false;
					entry.armedBallReset = false;
					entry.flipWindow = false;
				}

				if (detail::IsOnWallPopSurface(player, kCrossbarZ, CommonValues::CEILING_Z - 150.f)) {
					const Vec horizNormal(player.rotMat.up.x, player.rotMat.up.y, 0.f);
					if (horizNormal.LengthSq() > 1e-4f) {
						entry.inwardNormal = horizNormal.Normalized();
						entry.lastWallTick = state.lastTickCount;
						entry.hasWallPop = true;
					}
				}

				const Vec toOppGoal = detail::EnemyGoalCenter(player.team) - state.ball.pos;
				const Vec toOppGoalDir = toOppGoal.LengthSq() > 1e-4f ? toOppGoal.Normalized() : Vec(0.f, 0.f, 0.f);
				const float distNow = (state.ball.pos - player.pos).Length();

				if (player.ballTouchedStep && entry.hasWallPop && (state.lastTickCount - entry.lastWallTick) <= 90ULL) {
					if (detail::EvaluateWallPopSetup(
						player, state, entry.inwardNormal, kCrossbarZ, CommonValues::CEILING_Z - 150.f, 200.f, 900.f
					) > 0.f) {
						entry.armedUntilTick = state.lastTickCount + kFinishGraceTicks;
						entry.deadFloorTicks = 0;
					}
				}

				if (detail::IsFreshAirborneBallReset(player, state, kHalfGoalZ)) {
					entry.armedBallReset = true;
					entry.flipWindow = false;
					entry.armedUntilTick = state.lastTickCount + kFinishGraceTicks;
					entry.deadFloorTicks = 0;
				}

				if (entry.armedBallReset && player.prev) {
					const bool startedFlip = (!player.prev->hasFlipped && player.hasFlipped)
						|| (!player.prev->isFlipping && player.isFlipping);
					if (startedFlip) {
						entry.armedBallReset = false;
						entry.flipWindow = (distNow <= 320.f);
						entry.flipTick = state.lastTickCount;
					}
				}

				if (entry.flipWindow) {
					if ((state.lastTickCount - entry.flipTick) > 42ULL) {
						entry.flipWindow = false;
					} else if (player.ballTouchedStep && state.ball.pos.z > kHalfGoalZ && state.ball.vel.Dot(toOppGoalDir) > 0.f) {
						entry.flipWindow = false;
						entry.armedUntilTick = state.lastTickCount + kFinishGraceTicks;
						entry.deadFloorTicks = 0;
					}
				}

				if (!player.isOnGround && state.ball.pos.z > kCrossbarZ) {
					const bool forwardAirTouch = player.ballTouchedStep && state.ball.vel.Dot(toOppGoalDir) >= 0.f;
					const bool activeCloseCarry = distNow <= kCloseCarryDist && state.ball.vel.Dot(toOppGoalDir) > 0.f
						&& entry.armedUntilTick >= state.lastTickCount;
					if (forwardAirTouch || activeCloseCarry) {
						entry.armedUntilTick = state.lastTickCount + kFinishGraceTicks;
						entry.deadFloorTicks = 0;
					}
				}

				if (armOpenAerials && !player.isOnGround && player.ballTouchedStep && state.ball.pos.z > 200.f) {
					const bool towardGoal = toOppGoalDir.Dot(state.ball.vel) > 0.f;
					const bool backboardShot = std::fabs(state.ball.pos.y) > CommonValues::BACK_WALL_Y - 800.f
						&& state.ball.pos.z > kCrossbarZ;
					if (towardGoal || backboardShot) {
						entry.armedUntilTick = state.lastTickCount + kFinishGraceTicks;
						entry.deadFloorTicks = 0;
					}
				}

				if (player.isOnGround) {
					entry.armedBallReset = false;
					entry.flipWindow = false;
				}

				if (state.ball.pos.z < kMinDeadFloorZ && std::abs(state.ball.vel.z) < kMaxDeadFloorVelZ) {
					const std::uint64_t stepTicks = (player.prev && player.updateCounter > player.prev->updateCounter)
						? (player.updateCounter - player.prev->updateCounter)
						: 8ULL;
					entry.deadFloorTicks += stepTicks;
					if (entry.deadFloorTicks > kMaxDeadFloorTicks)
						entry.armedUntilTick = 0;
				} else {
					entry.deadFloorTicks = 0;
				}
				return 0.f;
			}

			const Team concededTeam = RS_TEAM_FROM_Y(state.ball.pos.y);
			bool scoringTeamHadCarry = false;
			if (state.players.empty()) {
				scoringTeamHadCarry = (player.team != concededTeam) && (entry.armedUntilTick >= state.lastTickCount);
			} else {
				for (const auto& candidate : state.players) {
					if (candidate.team == concededTeam)
						continue;
					const auto* track = tracks.find(candidate.carId);
					if (track && track->armedUntilTick >= state.lastTickCount) {
						scoringTeamHadCarry = true;
						break;
					}
				}
			}

			if (!scoringTeamHadCarry)
				return 0.f;

			return (player.team != concededTeam) ? 1.f : concedeScale;
		}
	};

	class DemoBumpReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			return player.eventState.demo || player.eventState.bump ? 1.f : 0.f;
		}
	};

	class CarnageDemoReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			return player.eventState.demo ? 1.f : 0.f;
		}
	};

	class CarnageBumpReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			return (player.eventState.bump && !player.eventState.demo) ? 1.f : 0.f;
		}
	};

	class TeammateBumpPenalty : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			return player.eventState.teammateBump ? -1.f : 0.f;
		}
	};

	/**
	 * Scales an inner reward by lowBoostScale whenever the player is above minZ
	 * (default: crossbar height GOAL_HEIGHT = 642.775 uu) with boost strictly below minBoost (25).
	 */
	class LowBoostAboveCrossbarGate : public Reward {
		std::unique_ptr<Reward> inner;
		float lowBoostScale;
		float minZ;
		float minBoost;
		bool airborneOnly;

		bool IsGated(const Player& player) const {
			const bool heightTriggered = (player.pos.z > minZ) && (!airborneOnly || !player.isOnGround);
			return heightTriggered && player.boost < minBoost;
		}

	public:
		LowBoostAboveCrossbarGate(
			Reward* inner,
			float lowBoostScale,
			float minZ = CommonValues::GOAL_HEIGHT,
			float minBoost = 25.f,
			bool airborneOnly = false
		) : inner(inner),
			lowBoostScale(lowBoostScale),
			minZ(minZ),
			minBoost(minBoost),
			airborneOnly(airborneOnly) {}

		void Reset(const GameState& initialState) override {
			inner->Reset(initialState);
		}

		void PreStep(const GameState& state) override {
			inner->PreStep(state);
		}

		float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			const float raw = inner->GetReward(player, state, isFinal);
			return IsGated(player) ? raw * lowBoostScale : raw;
		}

		void GetAllRewardsInto(const GameState& state, bool isFinal, float* outRewards, int numPlayers) override {
			inner->GetAllRewardsInto(state, isFinal, outRewards, numPlayers);
			for (int i = 0; i < numPlayers; i++) {
				if (IsGated(state.players[i]))
					outRewards[i] *= lowBoostScale;
			}
		}
	};

	/**
	 * Penalizes true stationary parking on the ground/wall (< 100 uu/s) after
	 * holding steady for at least 2 consecutive steps, ignoring reversing and demos.
	 */
	class GroundedIdlePenalty : public Reward {
		static constexpr float kMaxIdleSpeed = 100.f;
		static constexpr float kReverseThrottleThreshold = -0.1f;
		static constexpr float kReverseForwardSpeedThreshold = -10.f;
		static constexpr int kMinIdleSteps = 2;

		struct IdleState {
			int streak = 0;
			std::uint64_t lastTick = 0;
		};

		detail::InlineCarMap<IdleState> idleStates;

		static bool IsReversing(const Player& player) {
			const bool reverseThrottle = player.lastControls.throttle < kReverseThrottleThreshold
				|| player.prevAction.throttle < kReverseThrottleThreshold;
			const float forwardSpeed = player.rotMat.forward.Dot(player.vel);
			return reverseThrottle || forwardSpeed < kReverseForwardSpeedThreshold;
		}

	public:
		void Reset(const GameState&) override {
			idleStates.clear();
		}

		float GetReward(const Player& player, const GameState& state, bool) override {
			auto& entry = idleStates.get_or_create(player);

			if (!player.prev
				|| player.isDemoed
				|| player.prev->isDemoed
				|| player.updateCounter <= player.prev->updateCounter
				|| state.lastTickCount < entry.lastTick) {
				entry = { 0, state.lastTickCount };
				return 0.f;
			}
			entry.lastTick = state.lastTickCount;

			if (!player.isOnGround || IsReversing(player) || player.vel.Length() >= kMaxIdleSpeed) {
				entry.streak = 0;
				return 0.f;
			}

			entry.streak++;
			return entry.streak >= kMinIdleSteps ? -1.f : 0.f;
		}
	};

	/**
	 * Opti-inspired normalized total car energy (height, speed, boost, jump/flip).
	 * Fixes Python->C++ boost scaling ([0, 100]), bounds max energy strictly to [0, 1],
	 * dampens wall-driving height inflation while grounded, and returns 0 when demoed.
	 * Wrap in ZeroSumReward(..., 0.f, 1.f) to prevent mutual passive energy farming.
	 */
	class EnergyReward : public Reward {
		static constexpr float kCarMass = 180.f;
		static constexpr float kGravity = 650.f;
		static constexpr float kJumpSpeed = 292.f;
		static constexpr float kBoostEnergyPerUnit = 7.87e5f;
		static constexpr float kWallHeightDampening = 0.25f;

		static constexpr float kMaxHeightEnergy =
			1.1f * kCarMass * kGravity * (CommonValues::CEILING_Z - 17.f);
		static constexpr float kMaxKineticEnergy =
			0.5f * kCarMass * (CommonValues::CAR_MAX_SPEED * CommonValues::CAR_MAX_SPEED);
		static constexpr float kMaxBoostEnergy = kBoostEnergyPerUnit * 100.f;
		static constexpr float kJumpEnergy = 0.8f * 0.5f * kCarMass * (kJumpSpeed * kJumpSpeed);
		static constexpr float kMaxFlipImpulse = 575.f;
		static constexpr float kMaxFlipEnergy =
			0.9f * 0.5f * kCarMass * (kMaxFlipImpulse * kMaxFlipImpulse);
		static constexpr float kMaxTotalEnergy =
			kMaxHeightEnergy + kMaxKineticEnergy + kMaxBoostEnergy + kJumpEnergy + kMaxFlipEnergy;

	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			if (player.isDemoed)
				return 0.f;

			const float speed = player.vel.Length();
			const float heightZ = RS_CLAMP(player.pos.z, 0.f, CommonValues::CEILING_Z);
			const float heightScale = player.isOnGround ? kWallHeightDampening : 1.f;
			const float boost = RS_CLAMP(player.boost, 0.f, 100.f);

			float energy = 0.f;
			energy += 1.1f * kCarMass * kGravity * heightZ * heightScale;
			energy += 0.5f * kCarMass * (speed * speed);
			energy += kBoostEnergyPerUnit * boost;

			if (!player.hasJumped)
				energy += kJumpEnergy;

			if (player.HasFlipOrJump()) {
				float dodgeImpulse = speed <= 1700.f
					? 500.f + (speed / 17.f)
					: 600.f - (speed - 1700.f);
				dodgeImpulse = RS_MAX(dodgeImpulse - 25.f, 0.f);
				energy += 0.9f * 0.5f * kCarMass * (dodgeImpulse * dodgeImpulse);
			}

			return RS_CLAMP(energy / kMaxTotalEnergy, 0.f, 1.f);
		}
	};

	class EpisodeMetricReward : public Reward {
		Reward* child;
		float weight;
		std::string name;
		Carnage::Metrics::EpisodeRewardStats episodeStats;

	public:
		EpisodeMetricReward(std::string name, Reward* child, float weight)
			: child(child), weight(weight), name(std::move(name)) {}

		~EpisodeMetricReward() override {
			delete child;
		}

		void Reset(const GameState& initialState) override {
			child->Reset(initialState);
			episodeStats = {};
		}

		void PreStep(const GameState& state) override {
			child->PreStep(state);
		}

		float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			return child->GetReward(player, state, isFinal);
		}

		void GetAllRewardsInto(const GameState& state, bool isFinal, float* outRewards, int numPlayers) override {
			child->GetAllRewardsInto(state, isFinal, outRewards, numPlayers);
			std::array<std::uint64_t, 2> playerCounts = {};
			const int count = std::min(numPlayers, static_cast<int>(state.players.size()));
			for (int playerIndex = 0; playerIndex < count; playerIndex++) {
				const int teamIndex = static_cast<int>(state.players[playerIndex].team);
				const float value = outRewards[playerIndex];
				const double weightedValue = value * weight;
				Carnage::Metrics::RecordPlayerReward(episodeStats, teamIndex, weightedValue, value != 0);
				playerCounts.at(static_cast<std::size_t>(teamIndex))++;
			}
			Carnage::Metrics::SetEpisodeTeamPlayerCounts(episodeStats, playerCounts);
		}

		std::vector<float> GetAllRewards(const GameState& state, bool isFinal) override {
			std::vector<float> values(state.players.size());
			GetAllRewardsInto(state, isFinal, values.data(), static_cast<int>(values.size()));
			return values;
		}

		std::string GetName() override {
			return name;
		}

		Reward* Child() const {
			return child;
		}

		void SetWeight(float newWeight) {
			weight = newWeight;
		}

		Carnage::Metrics::EpisodeRewardStats TakeEpisodeStats() {
			Carnage::Metrics::EpisodeRewardStats result = episodeStats;
			episodeStats = {};
			return result;
		}
	};

	struct KickoffOnlyContext {
		bool active = false;
		bool started = false;
		bool handled = false;
		bool triggered = false;
		std::uint64_t startTick = 0;
		Team winner = Team::BLUE;

		void Reset() {
			active = false;
			started = false;
			handled = false;
			triggered = false;
			startTick = 0;
			winner = Team::BLUE;
		}
	};

	/**
	 * Ports RLBotPack KickoffOnly logic: after kickoff starts (first touch/movement),
	 * waits 0.5s (60 ticks at 120Hz) AND until |ball.y| >= BALL_RADIUS + 1.0f, then
	 * terminates the episode as a normal goal for the kickoff winner.
	 */
	class KickoffOnlyTerminalCondition : public TerminalCondition {
		static constexpr std::uint64_t kResetDelayTicks = 60ULL; // 0.5s at 120Hz
		static constexpr float kBallOffset = 1.0f;
		std::shared_ptr<KickoffOnlyContext> ctx;

	public:
		explicit KickoffOnlyTerminalCondition(std::shared_ptr<KickoffOnlyContext> ctx)
			: ctx(std::move(ctx)) {}

		bool IsTerminal(const GameState& state) override {
			if (!ctx || !ctx->active || ctx->handled)
				return false;

			// If a real goal happened before 0.5s, let GoalScoreCondition + GoalReward handle it.
			if (state.goalScored) {
				ctx->triggered = false;
				ctx->handled = true;
				return false;
			}

			if (!ctx->started) {
				bool ballMoved = state.ball.vel.LengthSq() > 1.f;
				if (!ballMoved) {
					for (const auto& player : state.players) {
						if (player.ballTouchedStep) {
							ballMoved = true;
							break;
						}
					}
				}
				if (!ballMoved)
					return false;

				ctx->started = true;
				ctx->startTick = state.lastTickCount;
			}

			if (state.lastTickCount < ctx->startTick)
				ctx->startTick = state.lastTickCount;

			const float minBallY = CommonValues::BALL_RADIUS + kBallOffset;
			if ((state.lastTickCount - ctx->startTick) < kResetDelayTicks
				|| std::fabs(state.ball.pos.y) < minBallY) {
				ctx->handled = false;
				return false;
			}

			ctx->winner = (state.ball.pos.y > 0.f) ? Team::BLUE : Team::ORANGE;
			ctx->handled = true;
			ctx->triggered = true;
			return true;
		}

		bool IsTruncation() override {
			return false; // Normal goal-equivalent termination, no value bootstrap.
		}
	};

	class KickoffOnlyGoalReward : public Reward {
		std::shared_ptr<KickoffOnlyContext> ctx;
		float concedeScale;

	public:
		explicit KickoffOnlyGoalReward(
			std::shared_ptr<KickoffOnlyContext> ctx,
			float concedeScale = -0.8f
		) : ctx(std::move(ctx)), concedeScale(concedeScale) {}

		float GetReward(const Player& player, const GameState& state, bool) override {
			if (!ctx || !ctx->triggered || state.goalScored)
				return 0.f;
			return (player.team == ctx->winner) ? 1.f : concedeScale;
		}
	};

	/// Edge-triggered reward that fires once when a car initiates a jump (prevents air-time farming).
	class JumpReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			if (!player.prev || player.isDemoed || player.prev->isDemoed)
				return 0.f;
			const bool jumped = (player.hasJumped && !player.prev->hasJumped)
				|| (player.isJumping && !player.prev->isJumping);
			return jumped ? 1.f : 0.f;
		}
	};

	/// Edge-triggered reward that fires once when a car initiates a flip/dodge (prevents spin farming).
	class FlipReward : public Reward {
	public:
		float GetReward(const Player& player, const GameState&, bool) override {
			if (!player.prev || player.isDemoed || player.prev->isDemoed)
				return 0.f;
			const bool flipped = (player.hasFlipped && !player.prev->hasFlipped)
				|| (player.isFlipping && !player.prev->isFlipping);
			return flipped ? 1.f : 0.f;
		}
	};
}
