#pragma once

#include <GigaLearnCPP/Learner.h>
#include <GigaLearnCPP/Util/InferUnit.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>

#include "CarnageAction.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Carnage::Eval {
	namespace detail {
		inline RocketSim::CarControls ToCarControls(const RLGC::Action& act) {
			RocketSim::CarControls c = {};
			c.throttle = act.throttle;
			c.steer = act.steer;
			c.pitch = act.pitch;
			c.yaw = act.yaw;
			c.roll = act.roll;
			c.boost = act.boost;
			c.jump = act.jump;
			c.handbrake = act.handbrake;
			return c;
		}

		inline int ComputeAirState(const RocketSim::CarState& s) {
			if (s.isOnGround)
				return 0; // AirState::OnGround
			if (s.isJumping)
				return 1; // AirState::Jumping
			if (s.hasDoubleJumped)
				return 2; // AirState::DoubleJumping
			if (s.isFlipping)
				return 3; // AirState::Dodging
			return 4;     // AirState::InAir
		}

		inline void WriteCarFields(std::ostringstream& out, const RLGC::Player& p) {
			const RocketSim::Angle ypr = RocketSim::Angle::FromRotMat(p.rotMat);
			const int airState = ComputeAirState(p);
			const float dodgeTimeout = (!p.isOnGround && p.hasJumped && !p.hasDoubleJumped && !p.hasFlipped)
				? std::max(0.f, 1.25f - p.airTimeSinceJump)
				: -1.f;
			const float demoTimeout = p.isDemoed ? std::max(0.f, p.demoRespawnTimer) : -1.f;
			out << ' ' << p.pos.x << ' ' << p.pos.y << ' ' << p.pos.z
				<< ' ' << ypr.yaw << ' ' << ypr.pitch << ' ' << ypr.roll
				<< ' ' << p.vel.x << ' ' << p.vel.y << ' ' << p.vel.z
				<< ' ' << p.angVel.x << ' ' << p.angVel.y << ' ' << p.angVel.z
				<< ' ' << p.boost
				<< ' ' << airState
				<< ' ' << dodgeTimeout
				<< ' ' << demoTimeout
				<< ' ' << (p.hasJumped ? 1 : 0)
				<< ' ' << (p.hasDoubleJumped ? 1 : 0)
				<< ' ' << (p.hasFlipped ? 1 : 0)
				<< ' ' << (p.isSupersonic ? 1 : 0);
		}
	}

	/**
	 * Headless RocketSim 1v1 match runner controlled via line-buffered stdin/stdout.
	 * Steps Carnage in-process with GGL::InferUnit while accepting opponent controls per tick.
	 */
	inline int RunArenaHostLoop(const std::string& meshesPath, const GGL::PartialModelConfig& policyConfig) {
#ifdef _WIN32
		_putenv_s("ROCKETGPU_COLLISION_MESH_DIR", meshesPath.c_str());
#else
		setenv("ROCKETGPU_COLLISION_MESH_DIR", meshesPath.c_str(), 1);
#endif
		RocketSim::Init(meshesPath);

		auto obsBuilder = std::make_unique<RLGC::DefaultObsPadded>(2);
		auto actionParser = std::make_unique<RLGC::CarnageAction>();
		std::unique_ptr<GGL::InferUnit> inferUnit;
		std::string loadedPolicyDir;

		std::cout << std::fixed << std::setprecision(5);
		std::cout << "READY\n" << std::flush;

		std::string line;
		while (std::getline(std::cin, line)) {
			if (line.empty())
				continue;
			std::istringstream iss(line);
			std::string cmd;
			iss >> cmd;
			if (cmd == "QUIT")
				break;
			if (cmd != "START") {
				std::cout << "ERR unknown_command " << cmd << '\n' << std::flush;
				continue;
			}

			int blueIsCarnageInt = 1;
			float maxSimSeconds = 120.f;
			int tickSkip = 8;
			int actionDelay = 7;
			std::string policyDir;
			iss >> blueIsCarnageInt >> maxSimSeconds >> tickSkip >> actionDelay;
			std::getline(iss >> std::ws, policyDir);
			if (policyDir.empty() || !std::filesystem::exists(policyDir)) {
				std::cout << "ERR invalid_policy_dir\n" << std::flush;
				continue;
			}

			if (!inferUnit || loadedPolicyDir != policyDir) {
				inferUnit = std::make_unique<GGL::InferUnit>(
					obsBuilder.get(),
					127,
					actionParser.get(),
					GGL::PartialModelConfig{},
					policyConfig,
					std::filesystem::path(policyDir),
					false
				);
				loadedPolicyDir = policyDir;
			}

			RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
			RocketSim::Car* blueCar = arena->AddCar(RocketSim::Team::BLUE);
			RocketSim::Car* orangeCar = arena->AddCar(RocketSim::Team::ORANGE);
			arena->ResetToRandomKickoff();

			const int carnageIdx = blueIsCarnageInt ? 0 : 1;
			const int oppIdx = 1 - carnageIdx;
			int blueGoals = 0;
			int orangeGoals = 0;
			float simSeconds = 0.f;
			uint64_t frameNum = 0;

			RLGC::GameState gs, prevGs;
			bool hasPrevGs = false;
			std::vector<RLGC::Action> stepActions(2);

			RLGC::Action queuedCarnage = {}, activeCarnage = {}, oppAction = {};
			int ticksSinceDecision = -1;
			bool updateCarnageAction = true;
			bool aborted = false;

			const float dt = RLGC::CommonValues::TICK_TIME;
			while (simSeconds < maxSimSeconds) {
				gs.UpdateFromArena(arena, stepActions, hasPrevGs ? &prevGs : nullptr);
				if (gs.goalScored) {
					const auto concededTeam = RS_TEAM_FROM_Y(gs.ball.pos.y);
					if (concededTeam == RocketSim::Team::BLUE)
						orangeGoals++;
					else
						blueGoals++;

					arena->ResetToRandomKickoff();
					hasPrevGs = false;
					ticksSinceDecision = -1;
					updateCarnageAction = true;
					std::fill(stepActions.begin(), stepActions.end(), RLGC::Action{});
					gs.UpdateFromArena(arena, stepActions, nullptr);
				}

				// Emit state for RLBot v5 FlatBuffers bridge.
				std::ostringstream pkt;
				pkt << std::fixed << std::setprecision(5);
				pkt << "S " << frameNum << ' ' << simSeconds << ' ' << blueGoals << ' ' << orangeGoals
					<< ' ' << gs.ball.pos.x << ' ' << gs.ball.pos.y << ' ' << gs.ball.pos.z
					<< ' ' << gs.ball.vel.x << ' ' << gs.ball.vel.y << ' ' << gs.ball.vel.z
					<< ' ' << gs.ball.angVel.x << ' ' << gs.ball.angVel.y << ' ' << gs.ball.angVel.z
					<< '|';
				for (int i = 0; i < RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
					if (i > 0) pkt << ' ';
					pkt << (gs.boostPads[i] ? 1 : 0) << ' ' << gs.boostPadTimers[i];
				}
				pkt << '|';
				detail::WriteCarFields(pkt, gs.players[0]);
				pkt << '|';
				detail::WriteCarFields(pkt, gs.players[1]);
				pkt << '\n';
				std::cout << pkt.str() << std::flush;

				std::string ctrlLine;
				if (!std::getline(std::cin, ctrlLine)) {
					aborted = true;
					break;
				}
				std::istringstream ciss(ctrlLine);
				std::string ccmd;
				ciss >> ccmd;
				if (ccmd == "STOP" || ccmd == "QUIT") {
					aborted = (ccmd == "QUIT");
					break;
				}
				if (ccmd == "C") {
					int j = 0, b = 0, h = 0;
					ciss >> oppAction.throttle >> oppAction.steer >> oppAction.pitch >> oppAction.yaw >> oppAction.roll >> j >> b >> h;
					oppAction.jump = (j != 0);
					oppAction.boost = (b != 0);
					oppAction.handbrake = (h != 0);
				}

				if (updateCarnageAction) {
					updateCarnageAction = false;
					queuedCarnage = inferUnit->InferAction(gs.players[carnageIdx], gs, true);
				}
				if (ticksSinceDecision == -1 || ticksSinceDecision >= (actionDelay - 1))
					activeCarnage = queuedCarnage;
				if (ticksSinceDecision == -1 || ticksSinceDecision >= tickSkip) {
					ticksSinceDecision = 0;
					updateCarnageAction = true;
				}

				stepActions[carnageIdx] = activeCarnage;
				stepActions[oppIdx] = oppAction;
				blueCar->controls = detail::ToCarControls(stepActions[0]);
				orangeCar->controls = detail::ToCarControls(stepActions[1]);

				prevGs = gs;
				hasPrevGs = true;

				arena->Step(1);
				ticksSinceDecision++;
				frameNum++;
				simSeconds += dt;
			}

			delete arena;
			std::cout << "DONE " << blueGoals << ' ' << orangeGoals << ' ' << simSeconds << '\n' << std::flush;
			if (aborted)
				break;
		}
		return EXIT_SUCCESS;
	}
}
