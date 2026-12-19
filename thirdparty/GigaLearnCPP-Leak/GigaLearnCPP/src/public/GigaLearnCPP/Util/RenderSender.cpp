#include "RenderSender.h"

#include <chrono>
#include <thread>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace nlohmann;
using namespace RLGC;

GGL::RenderSender::RenderSender(float timeScale) : timeScale(timeScale) {
	RG_LOG("Initializing RenderSender...");

	try {
		RG_LOG("Current dir: " << std::filesystem::current_path());
		pyMod = pybind11::module::import("python_scripts.render_receiver");
	} catch (std::exception& e) {
		RG_ERR_CLOSE("RenderSender: Failed to import render receiver, exception: " << e.what());
	}

	RG_LOG(" > RenderSender initalized.");
}

FList VecToList(const Vec& vec) {
	return FList({ vec.x, vec.y, vec.z });
}

json PhysToJSON(const PhysState& obj) {
	json j = {};

	j["pos"] = VecToList(obj.pos);

	j["forward"] = VecToList(obj.rotMat.forward);
	j["right"] = VecToList(obj.rotMat.right);
	j["up"] = VecToList(obj.rotMat.up);

	j["vel"] = VecToList(obj.vel);
	j["ang_vel"] = VecToList(obj.angVel);

	return j;
}

json PlayerToJSON(const Player& player) {
	json j = {};

	j["car_id"] = player.carId;
	j["team_num"] = (int)player.team;
	j["phys"] = PhysToJSON(player);
	j["is_demoed"] = player.isDemoed;
	j["on_ground"] = player.isOnGround;
	j["ball_touched"] = player.ballTouchedStep;
	j["has_flip"] = player.HasFlipOrJump();
	j["is_flipping"] = player.isFlipping;
	j["wavedashed"] = player.isOnGround && player.prev && player.prev->isFlipping && !player.prev->isOnGround;
	j["boost_amount"] = player.boost / 100;
	j["events"] = {
		{"goal", player.eventState.goal},
		{"assist", player.eventState.assist},
		{"shot", player.eventState.shot},
		{"shot_pass", player.eventState.shotPass},
		{"save", player.eventState.save},
		{"bump", player.eventState.bump},
		{"bumped", player.eventState.bumped},
		{"demo", player.eventState.demo},
		{"demoed", player.eventState.demoed},
		{"boost_pickup", player.prev ? (player.boost > player.prev->boost + 0.5f) : false}
	};

	return j;
}

json GameStateToJSON(
	const GameState& state,
	const std::vector<RLGC::EnvState::RenderRewardItem>* rewardBreakdown,
	const std::vector<float>* totalRewards
) {
	json j = {};
	
	j["ball"] = PhysToJSON(state.ball);
	j["goal_scored"] = state.goalScored;
	if (state.goalScored) {
		j["scoring_team"] = state.ball.pos.y < 0 ? static_cast<int>(Team::ORANGE) : static_cast<int>(Team::BLUE);
	}

	std::vector<json> players;
	for (size_t i = 0; i < state.players.size(); i++) {
		json pJson = PlayerToJSON(state.players[i]);
		if (rewardBreakdown) {
			json rewMap = json::object();
			std::vector<std::string> rewardOrder;
			rewardOrder.reserve(rewardBreakdown->size());
			for (const auto& item : *rewardBreakdown) {
				if (i < item.playerValues.size()) {
					rewMap[item.name] = item.playerValues[i];
					rewardOrder.push_back(item.name);
				}
			}
			pJson["rewards"] = rewMap;
			pJson["reward_order"] = rewardOrder;
		}
		if (totalRewards && i < totalRewards->size()) {
			pJson["total_reward"] = (*totalRewards)[i];
		}
		players.push_back(std::move(pJson));
	}

	j["players"] = players;
	j["boost_pads"] = state.boostPads;

	return j;
}

std::vector<json> ActionSetToJSON(const std::vector<Action>& actions) {
	std::vector<json> js = {};
	for (auto& action : actions) {
		FList vals  = FList(action.begin(), action.end());
		js.push_back(json(vals));
	}

	return js;
}

namespace {
	double SendStatePacket(
		pybind11::module& pyMod,
		const GameState& state,
		const std::vector<RLGC::EnvState::RenderRewardItem>* rewardBreakdown = nullptr,
		const std::vector<float>* totalRewards = nullptr
	) {
		json j = {};
		j["gamemode"] = (state.lastArena && (size_t)state.lastArena->gameMode < (sizeof(GAMEMODE_STRS) / sizeof(GAMEMODE_STRS[0])))
			? GAMEMODE_STRS[(int)state.lastArena->gameMode]
			: "soccar";
		j["state"] = GameStateToJSON(state, rewardBreakdown, totalRewards);

		std::vector<Action> actions = {};
		for (auto& player : state.players)
			actions.push_back(player.prevAction);

		j["actions"] = ActionSetToJSON(actions);

		std::string jStr = j.dump();

		try {
			pyMod.attr("render_state")(jStr);
			auto ctrl = pyMod.attr("poll_control")().cast<std::pair<bool, double>>();
			return RS_MAX(0.05, ctrl.second);
		} catch (std::exception& e) {
			RG_ERR_CLOSE("RenderSender: Failed to send gamestate, exception: " << e.what());
		}
	}

	void SleepPreciseMicroseconds(int64_t sleepMics) {
		if (sleepMics <= 0)
			return;
#ifdef _WIN32
		struct HighResTimerHandle {
			HANDLE handle = NULL;
			HighResTimerHandle() {
				handle = CreateWaitableTimerExW(
					NULL,
					NULL,
					CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
					TIMER_ALL_ACCESS
				);
			}
			~HighResTimerHandle() {
				if (handle)
					CloseHandle(handle);
			}
		};
		static thread_local HighResTimerHandle highResTimer;
		if (highResTimer.handle) {
			LARGE_INTEGER dueTime = {};
			dueTime.QuadPart = -(sleepMics * 10LL);
			if (SetWaitableTimerEx(highResTimer.handle, &dueTime, 0, NULL, NULL, NULL, 0)) {
				WaitForSingleObject(highResTimer.handle, INFINITE);
				return;
			}
		}
#endif
		std::this_thread::sleep_for(std::chrono::microseconds(sleepMics));
	}
}

void GGL::RenderSender::SendReset(const GameState& state) {
	// Send twice back-to-back so RocketSimVis updates both prev_pos and next_pos
	// to the reset spawn even when the ball jumped less than TELEPORT_DIST_THRESH.
	SendStatePacket(pyMod, state);
	controlSpeedScale = SendStatePacket(pyMod, state);
	renderTimer.Reset();
	adaptiveRenderDelay = -1;
}

void GGL::RenderSender::Send(
	const GameState& state,
	const std::vector<RLGC::EnvState::RenderRewardItem>* rewardBreakdown,
	const std::vector<float>* totalRewards
) {
	controlSpeedScale = SendStatePacket(pyMod, state, rewardBreakdown, totalRewards);

	// Delay
	{
		// Determine the desired delay and the actual delay (in seconds)
		double clampedDt = RS_CLAMP((double)state.deltaTime, 0.0, 0.25);
		double effectiveScale = RS_MAX(0.05, static_cast<double>(timeScale) * controlSpeedScale);
		double targetDelay = (timeScale > 0.f) ? (clampedDt / effectiveScale) : 0.0;
		double realDelay = renderTimer.Elapsed();
		renderTimer.Reset();

		constexpr double CORRECTION_SCALE = 0.5; // Portion of the error we will compensate for each step
		double error = targetDelay - realDelay;

		if (adaptiveRenderDelay < 0) {
			// Just initialize render delay as target delay
			adaptiveRenderDelay = targetDelay;
		} else {
			adaptiveRenderDelay += error * CORRECTION_SCALE;
		}
		adaptiveRenderDelay = RS_CLAMP(adaptiveRenderDelay, 0.0, targetDelay);

		int64_t sleepMics = (int64_t)(adaptiveRenderDelay * 1'000'000);
		SleepPreciseMicroseconds(sleepMics);
	}
}

bool GGL::RenderSender::WaitIfPaused() {
	try {
		auto ctrl = pyMod.attr("poll_control")().cast<std::pair<bool, double>>();
		controlSpeedScale = RS_MAX(0.05, ctrl.second);
		if (ctrl.first) {
			wasPaused = true;
			return true;
		}
		if (wasPaused) {
			wasPaused = false;
			renderTimer.Reset();
			adaptiveRenderDelay = 0;
		}
		return false;
	} catch (...) {
		return false;
	}
}

GGL::RenderSender::~RenderSender() {
	try {
		if (pyMod)
			pyMod.attr("close_control")();
	} catch (...) {
	}
}