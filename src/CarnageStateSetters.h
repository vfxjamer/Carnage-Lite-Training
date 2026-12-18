#pragma once

#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Math.h>
#include <RLGymCPP/StateSetters/StateSetter.h>

#include "CarnageRewards.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

namespace RLGC {
	namespace StateSetterDetail {
		/**
		 * Builds a normalized right-handed RotMat facing forwardDir with up aligned toward upHint.
		 * Falls back safely if forwardDir or upHint are degenerate or nearly collinear.
		 */
		inline RotMat LookAtSafe(const Vec& forwardDir, const Vec& upHint) {
			const float forwardLen = forwardDir.Length();
			const Vec f = forwardLen > 1e-4f ? (forwardDir / forwardLen) : Vec(1.f, 0.f, 0.f);

			const float upLen = upHint.Length();
			Vec up = upLen > 1e-4f ? (upHint / upLen) : Vec(0.f, 0.f, 1.f);
			if (std::abs(f.Dot(up)) > 0.99f)
				up = std::abs(f.z) < 0.9f ? Vec(0.f, 0.f, 1.f) : Vec(1.f, 0.f, 0.f);

			const Vec tr = up.Cross(f);
			const float trLen = tr.Length();
			if (trLen <= 1e-4f)
				return RotMat::GetIdentity();

			const Vec u = f.Cross(tr / trLen).Normalized();
			const Vec r = u.Cross(f).Normalized();
			return RotMat(f, r, u);
		}

		/**
		 * Builds a grounded CarState at pos facing targetPos in XY with forward speed and boost.
		 */
		inline CarState MakeGroundCarToward(
			const Vec& pos,
			const Vec& targetPos,
			float speed,
			float boost
		) {
			const float dx = targetPos.x - pos.x;
			const float dy = targetPos.y - pos.y;
			const float yaw = (std::abs(dx) > 1e-4f || std::abs(dy) > 1e-4f)
				? std::atan2(dy, dx)
				: 0.f;

			CarState state = {};
			state.pos = Vec(pos.x, pos.y, 17.f);
			state.vel = Vec(std::cos(yaw) * speed, std::sin(yaw) * speed, 0.f);
			state.rotMat = Angle(yaw, 0.f, 0.f).ToRotMat();
			state.boost = boost;
			state.isOnGround = true;
			for (bool& contact : state.wheelsWithContact)
				contact = true;
			state.isSupersonic = speed >= CommonValues::SUPERSONIC_THRESHOLD;
			return state;
		}
	}

	class ProceduralMidGameState : public StateSetter {
	public:
		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const Vec ballPos(
				RocketSim::Math::RandFloat(-2200, 2200),
				RocketSim::Math::RandFloat(-2800, 2800),
				RocketSim::Math::RandFloat(CommonValues::BALL_RADIUS, 650)
			);
			BallState ball = {};
			ball.pos = ballPos;
			ball.vel = Vec(
				RocketSim::Math::RandFloat(-900, 900),
				(RocketSim::Math::RandFloat() < 0.5f ? -1.f : 1.f) * RocketSim::Math::RandFloat(500, 2200),
				RocketSim::Math::RandFloat(-150, 250)
			);
			ball.angVel = Vec(
				RocketSim::Math::RandFloat(-3, 3),
				RocketSim::Math::RandFloat(-3, 3),
				RocketSim::Math::RandFloat(-3, 3)
			);
			arena->ball->SetState(ball);

			for (Car* car : arena->_cars) {
				const float teamDirection = car->team == Team::BLUE ? -1.f : 1.f;
				const float y = std::clamp(
					ballPos.y + teamDirection * RocketSim::Math::RandFloat(500, 1900),
					-3900.f,
					3900.f
				);
				CarState state = {};
				state.pos = Vec(
					std::clamp(ballPos.x + RocketSim::Math::RandFloat(-1400, 1400), -3200.f, 3200.f),
					y,
					17.f
				);
				state.vel = Vec(
					RocketSim::Math::RandFloat(-1100, 1100),
					RocketSim::Math::RandFloat(-1100, 1100),
					0.f
				);
				state.rotMat = Angle(RocketSim::Math::RandFloat(-3.14159265f, 3.14159265f), 0, 0).ToRotMat();
				state.boost = RocketSim::Math::RandFloat(15, 100);
				state.isOnGround = true;
				car->SetState(state);
			}
		}
	};

	class SetPlayState : public StateSetter {
	public:
		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const float side = RocketSim::Math::RandFloat() < 0.5f ? -1.f : 1.f;
			BallState ball = {};
			ball.pos = Vec(side * RocketSim::Math::RandFloat(700, 1500),
				RocketSim::Math::RandFloat(-450, 450), CommonValues::BALL_RADIUS);
			arena->ball->SetState(ball);

			int teamSlots[2] = { 0, 0 };
			for (Car* car : arena->_cars) {
				const int team = static_cast<int>(car->team);
				const int slot = teamSlots[team]++;
				const float teamDirection = car->team == Team::BLUE ? -1.f : 1.f;
				CarState state = {};
				state.pos = Vec((slot == 0 ? -650.f : 650.f) + side * 400.f,
					teamDirection * (slot == 0 ? 1450.f : 2200.f), 17.f);
				state.boost = RocketSim::Math::RandFloat(40, 100);
				state.isOnGround = true;
				car->SetState(state);
			}
		}
	};

	/**
	 * Spawns a playable mid-air shot / ground-to-air pop scenario suitable for 1v1 and 2v2.
	 * Randomizes attacking team, places the ball in an ascending midfield/attacking arc,
	 * launches or positions the slot-0 attacker behind/under the ball, and positions
	 * extra attackers and defenders in valid field bounds.
	 */
	class AerialShotState : public StateSetter {
	public:
		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const Team attackTeam = RocketSim::Math::RandFloat() < 0.5f ? Team::BLUE : Team::ORANGE;
			const float dir = attackTeam == Team::BLUE ? 1.f : -1.f;
			const float maxPlayableY = CommonValues::BACK_WALL_Y - 500.f;

			BallState ball = {};
			ball.pos = Vec(
				RocketSim::Math::RandFloat(-1800.f, 1800.f),
				std::clamp(RocketSim::Math::RandFloat(-1200.f, 2200.f) * dir, -maxPlayableY, maxPlayableY),
				RocketSim::Math::RandFloat(320.f, 950.f)
			);
			ball.vel = Vec(
				RocketSim::Math::RandFloat(-350.f, 350.f),
				RocketSim::Math::RandFloat(350.f, 950.f) * dir,
				RocketSim::Math::RandFloat(220.f, 580.f)
			);
			ball.angVel = Vec(
				RocketSim::Math::RandFloat(-2.f, 2.f),
				RocketSim::Math::RandFloat(-2.f, 2.f),
				RocketSim::Math::RandFloat(-2.f, 2.f)
			);
			arena->ball->SetState(ball);

			int teamSlots[2] = { 0, 0 };
			for (Car* car : arena->_cars) {
				const int teamIdx = car->team == Team::BLUE ? 0 : 1;
				const int slot = teamSlots[teamIdx]++;

				if (car->team == attackTeam && slot == 0) {
					const float carX = std::clamp(
						ball.pos.x + RocketSim::Math::RandFloat(-350.f, 350.f),
						-3500.f,
						3500.f
					);
					const float carY = std::clamp(
						ball.pos.y - dir * RocketSim::Math::RandFloat(450.f, 1050.f),
						-4600.f,
						4600.f
					);
					const bool launched = RocketSim::Math::RandFloat() < 0.30f;
					const float carZ = launched ? RocketSim::Math::RandFloat(150.f, 450.f) : 17.f;
					const bool onGround = carZ <= 20.f;

					const float dx = ball.pos.x - carX;
					const float dy = ball.pos.y - carY;
					const float yaw = (std::abs(dx) > 1e-4f || std::abs(dy) > 1e-4f)
						? std::atan2(dy, dx)
						: (dir > 0.f ? 1.57079633f : -1.57079633f);
					const float speed = RocketSim::Math::RandFloat(550.f, 1200.f);

					CarState state = {};
					state.pos = Vec(carX, carY, carZ);
					state.isOnGround = onGround;
					state.hasJumped = !onGround;
					state.boost = RocketSim::Math::RandFloat(65.f, 100.f);

					if (onGround) {
						state.rotMat = Angle(yaw, 0.f, 0.f).ToRotMat();
						state.vel = Vec(std::cos(yaw) * speed, std::sin(yaw) * speed, 0.f);
						for (bool& contact : state.wheelsWithContact)
							contact = true;
					} else {
						const float horizDist = std::max(1.f, std::hypot(dx, dy));
						const float pitch = std::clamp(std::atan2(ball.pos.z - carZ, horizDist), 0.05f, 0.55f);
						state.rotMat = Angle(yaw, pitch, 0.f).ToRotMat();
						state.vel = Vec(
							std::cos(yaw) * speed,
							std::sin(yaw) * speed,
							RocketSim::Math::RandFloat(150.f, 320.f)
						);
					}
					state.isSupersonic = state.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
					car->SetState(state);
				} else if (car->team == attackTeam) {
					const float sideSign = (slot % 2 == 1)
						? (ball.pos.x >= 0.f ? -1.f : 1.f)
						: (ball.pos.x >= 0.f ? 1.f : -1.f);
					const float carX = std::clamp(
						ball.pos.x + sideSign * RocketSim::Math::RandFloat(700.f, 1600.f),
						-3500.f,
						3500.f
					);
					const float carY = std::clamp(
						ball.pos.y - dir * RocketSim::Math::RandFloat(1200.f, 2200.f),
						-4600.f,
						4600.f
					);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(carX, carY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(350.f, 800.f),
						RocketSim::Math::RandFloat(40.f, 100.f)
					));
				} else {
					const float defX = (slot == 0)
						? std::clamp(ball.pos.x * 0.4f + RocketSim::Math::RandFloat(-650.f, 650.f), -3500.f, 3500.f)
						: std::clamp(
							-ball.pos.x * 0.3f + (slot % 2 == 1 ? -1.f : 1.f) * RocketSim::Math::RandFloat(400.f, 1100.f),
							-3500.f,
							3500.f
						);
					const float defYOffset = (slot == 0)
						? RocketSim::Math::RandFloat(1400.f, 2400.f)
						: RocketSim::Math::RandFloat(2000.f, 3200.f);
					const float defY = std::clamp(ball.pos.y + dir * defYOffset, -4600.f, 4600.f);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(defX, defY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(0.f, 500.f),
						RocketSim::Math::RandFloat(40.f, 100.f)
					));
				}
			}
		}
	};

	/**
	 * Spawns a side-wall air-dribble setup suitable for 1v1 and 2v2.
	 * Randomizes attacking team and side wall, pops the ball upward/inward along the wall,
	 * places the slot-0 attacker on or approaching the wall below/behind the ball with a
	 * normalized wall-aligned RotMat, and places remaining cars safely in midfield/defense.
	 */
	class WallAirDribbleState : public StateSetter {
	public:
		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const Team attackTeam = RocketSim::Math::RandFloat() < 0.5f ? Team::BLUE : Team::ORANGE;
			const float dir = attackTeam == Team::BLUE ? 1.f : -1.f;
			const float side = RocketSim::Math::RandFloat() < 0.5f ? -1.f : 1.f;

			BallState ball = {};
			ball.pos = Vec(
				side * RocketSim::Math::RandFloat(3500.f, 3950.f),
				RocketSim::Math::RandFloat(-1200.f, 1800.f) * dir,
				RocketSim::Math::RandFloat(280.f, 750.f)
			);
			ball.vel = Vec(
				-side * RocketSim::Math::RandFloat(120.f, 420.f),
				dir * RocketSim::Math::RandFloat(500.f, 1050.f),
				RocketSim::Math::RandFloat(320.f, 680.f)
			);
			ball.angVel = Vec(
				RocketSim::Math::RandFloat(-2.f, 2.f),
				RocketSim::Math::RandFloat(-2.f, 2.f),
				RocketSim::Math::RandFloat(-2.f, 2.f)
			);
			arena->ball->SetState(ball);

			int teamSlots[2] = { 0, 0 };
			for (Car* car : arena->_cars) {
				const int teamIdx = car->team == Team::BLUE ? 0 : 1;
				const int slot = teamSlots[teamIdx]++;

				if (car->team == attackTeam && slot == 0) {
					const bool onWall = RocketSim::Math::RandFloat() < 0.65f;
					const float carX = onWall
						? side * (CommonValues::SIDE_WALL_X - 46.f)
						: side * RocketSim::Math::RandFloat(3200.f, 3650.f);
					const float carY = ball.pos.y - dir * RocketSim::Math::RandFloat(250.f, 550.f);
					const float carZ = onWall
						? std::clamp(ball.pos.z - RocketSim::Math::RandFloat(80.f, 220.f), 180.f, 700.f)
						: 17.f;

					CarState state = {};
					state.pos = Vec(carX, carY, carZ);

					Vec forwardDir;
					Vec upHint;
					if (onWall) {
						forwardDir = Vec(0.f, ball.pos.y - carY, ball.pos.z - carZ);
						upHint = Vec(-side, 0.f, 0.f);
					} else {
						forwardDir = Vec(ball.pos.x - carX, ball.pos.y - carY, 0.f);
						upHint = Vec(0.f, 0.f, 1.f);
					}
					state.rotMat = StateSetterDetail::LookAtSafe(forwardDir, upHint);

					const float speed = RocketSim::Math::RandFloat(700.f, 1350.f);
					state.vel = state.rotMat.forward * speed;
					state.boost = RocketSim::Math::RandFloat(75.f, 100.f);
					state.isOnGround = true;
					for (bool& contact : state.wheelsWithContact)
						contact = true;
					state.isSupersonic = speed >= CommonValues::SUPERSONIC_THRESHOLD;
					car->SetState(state);
				} else if (car->team == attackTeam) {
					const float carX = std::clamp(
						-side * RocketSim::Math::RandFloat(300.f, 1500.f),
						-3500.f,
						3500.f
					);
					const float carY = std::clamp(
						ball.pos.y - dir * RocketSim::Math::RandFloat(900.f, 1900.f),
						-4600.f,
						4600.f
					);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(carX, carY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(300.f, 750.f),
						RocketSim::Math::RandFloat(40.f, 100.f)
					));
				} else {
					const float carX = (slot == 0)
						? std::clamp(side * RocketSim::Math::RandFloat(300.f, 1600.f), -3500.f, 3500.f)
						: std::clamp(-side * RocketSim::Math::RandFloat(200.f, 1100.f), -3500.f, 3500.f);
					const float carYOffset = (slot == 0)
						? RocketSim::Math::RandFloat(1400.f, 2600.f)
						: RocketSim::Math::RandFloat(2000.f, 3200.f);
					const float carY = std::clamp(ball.pos.y + dir * carYOffset, -4600.f, 4600.f);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(carX, carY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(0.f, 500.f),
						RocketSim::Math::RandFloat(40.f, 100.f)
					));
				}
			}
		}
	};

	/**
	 * Ports Kaiyotech's Opti flip-reset wall-dribble setups (WallDribble speed variants
	 * 1375..1900 uu/s): spawns attacker on the side wall climbing behind/under the ball
	 * with a defender in net and remaining 2s/3s/asymmetric cars positioned safely.
	 */
	class KaiyotechWallFlipResetState : public StateSetter {
		float maxRandZ;
		float speedMin;
		float speedMax;

	public:
		explicit KaiyotechWallFlipResetState(
			float maxRandZ = 380.f,
			float speedMin = 1375.f,
			float speedMax = 1900.f
		) : maxRandZ(maxRandZ), speedMin(speedMin), speedMax(speedMax) {}

		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const Team attackTeam = RocketSim::Math::RandFloat() < 0.5f ? Team::BLUE : Team::ORANGE;
			const float dir = attackTeam == Team::BLUE ? 1.f : -1.f;
			const float xChoice = RocketSim::Math::RandFloat() < 0.5f ? -1.f : 1.f;

			const float carX = xChoice * (CommonValues::SIDE_WALL_X - 17.f);
			const float carY = RocketSim::Math::RandFloat(-CommonValues::BACK_WALL_Y + 1300.f, CommonValues::BACK_WALL_Y - 1300.f);
			const float carZ = RocketSim::Math::RandFloat(100.f, maxRandZ);
			const float speed = RocketSim::Math::RandFloat(speedMin, speedMax);

			BallState ball = {};
			ball.pos = Vec(
				(carX < 0.f) ? (carX - 17.f + CommonValues::BALL_RADIUS) : (carX + 17.f - CommonValues::BALL_RADIUS),
				carY + dir * RocketSim::Math::RandFloat(20.f, 60.f),
				carZ + RocketSim::Math::RandFloat(150.f, 200.f)
			);
			ball.vel = Vec(
				0.f,
				dir * 200.f,
				RocketSim::Math::RandFloat(speedMin - 175.f, speedMax - 125.f)
			);
			ball.angVel = Vec(0.f, 0.f, 0.f);
			arena->ball->SetState(ball);

			int teamSlots[2] = { 0, 0 };
			for (Car* car : arena->_cars) {
				const int teamIdx = car->team == Team::BLUE ? 0 : 1;
				const int slot = teamSlots[teamIdx]++;

				if (car->team == attackTeam && slot == 0) {
					CarState state = {};
					state.pos = Vec(carX, carY, carZ);
					const Vec forwardDir = Vec(0.f, dir * 200.f * xChoice, speed);
					const Vec upHint = Vec(-xChoice, 0.f, 0.f);
					state.rotMat = StateSetterDetail::LookAtSafe(forwardDir, upHint);
					state.vel = Vec(0.f, dir * 200.f * xChoice, speed);
					state.boost = RocketSim::Math::RandFloat(30.f, 100.f);
					state.isOnGround = true;
					for (bool& contact : state.wheelsWithContact)
						contact = true;
					state.isSupersonic = state.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
					car->SetState(state);
				} else if (car->team != attackTeam && slot == 0) {
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(RocketSim::Math::RandFloat(-1600.f, 1600.f), dir * RocketSim::Math::RandFloat(3800.f, 4900.f), 17.f),
						ball.pos,
						0.f,
						33.f
					));
				} else {
					const float spreadX = std::clamp(
						(slot % 2 == 1 ? -1.f : 1.f) * RocketSim::Math::RandFloat(250.f, 1500.f),
						-3500.f,
						3500.f
					);
					const float spreadY = RocketSim::Math::RandFloat(-1984.f, 1984.f);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(spreadX, spreadY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(0.f, 450.f),
						33.f
					));
				}
			}
		}
	};

	/**
	 * Ports Kaiyotech's Opti GroundAirDribble setup: spawns attacker rolling toward an
	 * oncoming ball for a ground-to-air pop with a defender guarding net.
	 */
	class KaiyotechGroundAirDribbleState : public StateSetter {
	public:
		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();

			const Team attackTeam = RocketSim::Math::RandFloat() < 0.5f ? Team::BLUE : Team::ORANGE;
			const float dir = attackTeam == Team::BLUE ? 1.f : -1.f;
			const float xChoice = RocketSim::Math::RandFloat() < 0.5f ? -1.f : 1.f;

			const float carX = xChoice * RocketSim::Math::RandFloat(0.f, 3000.f);
			const float carY = RocketSim::Math::RandFloat(-2000.f, 2000.f);

			BallState ball = {};
			ball.pos = Vec(carX, carY + dir * RocketSim::Math::RandFloat(300.f, 700.f), CommonValues::BALL_RADIUS);
			ball.vel = Vec(-80.f * xChoice, -800.f * dir, 0.f);
			ball.angVel = Vec(0.f, 0.f, 0.f);
			arena->ball->SetState(ball);

			int teamSlots[2] = { 0, 0 };
			for (Car* car : arena->_cars) {
				const int teamIdx = car->team == Team::BLUE ? 0 : 1;
				const int slot = teamSlots[teamIdx]++;

				if (car->team == attackTeam && slot == 0) {
					const float yawDeg = dir * 90.f + xChoice * dir * RocketSim::Math::RandFloat(5.f, 15.f);
					const float yawRad = yawDeg * (3.14159265f / 180.f);
					CarState state = {};
					state.pos = Vec(carX, carY, 17.f);
					state.rotMat = Angle(yawRad, 0.f, 0.f).ToRotMat();
					state.vel = Vec(250.f * xChoice, 900.f * dir, 0.f);
					state.boost = 100.f;
					state.isOnGround = true;
					for (bool& contact : state.wheelsWithContact)
						contact = true;
					car->SetState(state);
				} else if (car->team != attackTeam && slot == 0) {
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(carX, dir * RocketSim::Math::RandFloat(3800.f, 4900.f), 17.f),
						ball.pos,
						0.f,
						33.f
					));
				} else {
					const float spreadX = std::clamp(
						(slot % 2 == 1 ? -1.f : 1.f) * RocketSim::Math::RandFloat(250.f, 1500.f),
						-3500.f,
						3500.f
					);
					const float spreadY = RocketSim::Math::RandFloat(-1984.f, 1984.f);
					car->SetState(StateSetterDetail::MakeGroundCarToward(
						Vec(spreadX, spreadY, 17.f),
						ball.pos,
						RocketSim::Math::RandFloat(0.f, 450.f),
						33.f
					));
				}
			}
		}
	};

	/**
	 * StateSetter.Kickoff.Only: spawns standard kickoff and arms KickoffOnlyContext.
	 */
	class KickoffOnlyState : public StateSetter {
		std::shared_ptr<KickoffOnlyContext> ctx;

	public:
		explicit KickoffOnlyState(std::shared_ptr<KickoffOnlyContext> ctx)
			: ctx(std::move(ctx)) {}

		void ResetArena(Arena* arena) override {
			arena->ResetToRandomKickoff();
			if (ctx)
				ctx->active = true;
		}
	};

	/**
	 * Resets KickoffOnlyContext cleanly before delegating to the inner StateSetter.
	 */
	class KickoffOnlyDispatchSetter : public StateSetter {
		std::unique_ptr<StateSetter> inner;
		std::shared_ptr<KickoffOnlyContext> ctx;

	public:
		KickoffOnlyDispatchSetter(StateSetter* inner, std::shared_ptr<KickoffOnlyContext> ctx)
			: inner(inner), ctx(std::move(ctx)) {}

		void ResetArena(Arena* arena) override {
			if (ctx)
				ctx->Reset();
			inner->ResetArena(arena);
		}
	};
}
