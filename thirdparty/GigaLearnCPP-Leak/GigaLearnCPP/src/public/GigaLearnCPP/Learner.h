#pragma once

#include <RLGymCPP/EnvSet/EnvSet.h>
#include "Util/MetricSender.h"
#include "Util/RenderSender.h"
#include "LearnerConfig.h"
#include "PPO/TransferLearnConfig.h"

namespace GGL {

	typedef std::function<void(class Learner*, const std::vector<RLGC::GameState>& states, Report& report)> StepCallbackFn;
	typedef std::function<void(class Learner*, int64_t stepTimesteps, Report& report)> FusedStepCallbackFn;
	typedef std::function<void(class Learner*, uint64_t totalTimesteps, Report& report)> BeforeIterCallbackFn;

	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/learner.py
	class RG_IMEXPORT Learner {
	public:
		LearnerConfig config;

		RLGC::EnvSet* envSet;

		class PPOLearner* ppo;
		class PolicyVersionManager* versionMgr;

		RLGC::EnvCreateFn envCreateFn;
		MetricSender* metricSender;
		RenderSender* renderSender;

		int obsSize;
		int numActions;

		struct WelfordStat* returnStat;
		struct BatchedWelfordStat* obsStat;

		std::string runID = {};

		uint64_t
			totalTimesteps = 0,
			totalIterations = 0;
		float lastPolicyEntropy = -1.f;

		StepCallbackFn stepCallback = NULL;
		FusedStepCallbackFn fusedStepCallback = NULL;
		BeforeIterCallbackFn beforeIterCallback = NULL;

		Learner(RLGC::EnvCreateFn envCreateFunc, LearnerConfig config, StepCallbackFn stepCallback = NULL);
		void SetFusedStepHooks(RLGC::PostStepArenaHookFn arenaHook, FusedStepCallbackFn postStepFn);
		void SetBeforeIterCallback(BeforeIterCallbackFn cb);
		void Start();
		uint64_t GetModelParameterCount() const;
		void SetPolicyTemperature(float temp);
		void SetEntropyScale(float scale);
		void SetLearningRates(float policyLR, float criticLR);

		void StartTransferLearn(const TransferLearnConfig& transferLearnConfig);

		void StartQuitKeyThread(bool& quitPressed, std::thread& outThread);
		void StartQuitKeyThread(const std::shared_ptr<std::atomic<bool>>& quitPressed, std::thread& outThread);

		void Save();
		void Load();
		void SaveStats(std::filesystem::path path);
		void LoadStats(std::filesystem::path path);

		RG_NO_COPY(Learner);

		~Learner();

	private:
		void StartRender();
		void StartCPU();
	};
}