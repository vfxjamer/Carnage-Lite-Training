#pragma once
#include "Report.h"
#include <pybind11/pybind11.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/BasicTypes/Action.h>
#include <GigaLearnCPP/Util/Timer.h>

namespace GGL {
	struct RG_IMEXPORT RenderSender {
		pybind11::module pyMod;

		float timeScale;
		double controlSpeedScale = 1.0;
		bool wasPaused = false;
		double adaptiveRenderDelay = -1;
		Timer renderTimer = {};

		RenderSender(float timeScale);

		RG_NO_COPY(RenderSender);

		void Send(
			const RLGC::GameState& state,
			const std::vector<RLGC::EnvState::RenderRewardItem>* rewardBreakdown = nullptr,
			const std::vector<float>* totalRewards = nullptr
		);
		void SendReset(const RLGC::GameState& state);
		bool WaitIfPaused();

		~RenderSender();
	};
}