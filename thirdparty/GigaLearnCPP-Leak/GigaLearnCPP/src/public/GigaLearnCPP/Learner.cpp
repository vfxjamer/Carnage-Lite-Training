#include "Learner.h"

#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <GigaLearnCPP/PPO/ExperienceBuffer.h>

#include <torch/cuda.h>
#include <nlohmann/json.hpp>
#include <pybind11/embed.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <random>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdlib>

static void ConfigureWindowsProcessPerformance() {
	_putenv_s("KMP_BLOCKTIME", "0");
	_putenv_s("OMP_WAIT_POLICY", "PASSIVE");
	PROCESS_POWER_THROTTLING_STATE powerThrottling{};
	powerThrottling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
	powerThrottling.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
	powerThrottling.StateMask = 0; // Disable EcoQoS speed throttling
	SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &powerThrottling, sizeof(powerThrottling));
	SetProcessPriorityBoost(GetCurrentProcess(), TRUE);
}
#endif

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#include <private/GigaLearnCPP/PPO/ExperienceBuffer.h>
#include <private/GigaLearnCPP/PPO/GAE.h>
#include <private/GigaLearnCPP/PolicyVersionManager.h>

#include "Util/KeyPressDetector.h"
#include <private/GigaLearnCPP/Util/CPUKernels.h>
#include <private/GigaLearnCPP/Util/WelfordStat.h>
#include "Util/AvgTracker.h"

using namespace RLGC;

namespace {
	volatile std::sig_atomic_t g_signalStopRequested = 0;

	void HandleStopSignal(int) {
		g_signalStopRequested = 1;
	}

	void InstallStopSignalHandlers() {
		g_signalStopRequested = 0;
		std::signal(SIGTERM, HandleStopSignal);
		std::signal(SIGINT, HandleStopSignal);
	}
}

GGL::Learner::Learner(EnvCreateFn envCreateFn, LearnerConfig config, StepCallbackFn stepCallback) :
	envCreateFn(envCreateFn), config(config), stepCallback(stepCallback)
{
#ifdef _WIN32
	ConfigureWindowsProcessPerformance();
#endif
	if (!Py_IsInitialized())
		pybind11::initialize_interpreter();

#ifndef NDEBUG
	RG_LOG("===========================");
	RG_LOG("WARNING: GigaLearn runs extremely slowly in debug, and there are often bizzare issues with debug-mode torch.");
	RG_LOG("It is recommended that you compile in release mode without optimization for debugging.");
	RG_SLEEP(1000);
#endif

	if (config.tsPerSave == 0)
		config.tsPerSave = config.ppo.tsPerItr;

	RG_LOG("Learner::Learner():");

	if (config.randomSeed == -1)
		config.randomSeed = RS_CUR_MS();

	RG_LOG("\tCheckpoint Save/Load Dir: " << config.checkpointFolder);

	torch::manual_seed(config.randomSeed);

	EnforceStrictFP32();

	at::Device device = at::Device(at::kCPU);
	if (
		config.deviceType == LearnerDeviceType::GPU_CUDA || 
		(config.deviceType == LearnerDeviceType::AUTO && torch::cuda::is_available())
		) {
		RG_LOG("\tUsing CUDA GPU device " << config.cudaDeviceIndex << (config.ppo.useHalfPrecision
			? " (Safe FP16 AMP for Linear GEMMs, FP32 master/norms/heads, TF32 disabled)..."
			: " (strict FP32, TF32 disabled)..."));

		torch::Tensor t;
		bool deviceTestFailed = false;
		try {
			device = at::Device(at::kCUDA, config.cudaDeviceIndex);
#ifdef RG_CUDA_SUPPORT
			c10::cuda::CUDAGuard devGuard(device);
#endif
			EnforceStrictFP32();
			t = torch::zeros({ 1 }, torch::kFloat32);
			t = t.to(device);
			t = t.cpu();
		} catch (...) {
			deviceTestFailed = true;
		}

		if (!torch::cuda::is_available() || deviceTestFailed)
			RG_ERR_CLOSE(
				"Learner::Learner(): Can't use CUDA GPU because " <<
				(torch::cuda::is_available() ? "libtorch cannot access the GPU" : "CUDA is not available to libtorch") << ".\n" <<
				"Make sure your libtorch comes with CUDA support, and that CUDA is installed properly."
			)
	} else {
		RG_LOG("\tUsing CPU device (strict FP32)...");
		device = at::Device(at::kCPU);
	}

	if (RocketSim::GetStage() != RocketSimStage::INITIALIZED) {
		RG_LOG("\tInitializing RocketSim...");
		RocketSim::Init("collision_meshes", true);
	}

	{
		RG_LOG("\tCreating envs...");
		EnvSetConfig envSetConfig = {};
		envSetConfig.envCreateFn = envCreateFn;
		envSetConfig.numArenas = config.renderMode ? 1 : config.numGames;
		envSetConfig.tickSkip = config.tickSkip;
		envSetConfig.actionDelay = config.actionDelay;
		envSetConfig.saveRewards = config.addRewardsToMetrics;
		envSetConfig.saveAllPlayerRewards = config.renderMode;
		envSet = new RLGC::EnvSet(envSetConfig);
		obsSize = envSet->state.obs.size[1];
		numActions = envSet->actionParsers[0]->GetActionAmount();
	}

	{
		if (config.standardizeReturns) {
			this->returnStat = new WelfordStat();
		} else {
			this->returnStat = NULL;
		}

		if (config.standardizeObs) {
			this->obsStat = new BatchedWelfordStat(obsSize);
		} else {
			this->obsStat = NULL;
		}
	}

	try {
		RG_LOG("\tMaking PPO learner...");
		ppo = new PPOLearner(obsSize, numActions, config.ppo, device);
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Failed to create PPO learner: " << e.what());
	}

	if (config.renderMode) {
		renderSender = new RenderSender(config.renderTimeScale);
	} else {
		renderSender = NULL;
	}

	if (config.skillTracker.enabled || config.trainAgainstOldVersions)
		config.savePolicyVersions = true;

	if (config.savePolicyVersions && !config.renderMode) {
		if (config.checkpointFolder.empty())
			RG_ERR_CLOSE("Cannot save/load old policy versions with no checkpoint save folder");
		const bool keepModelsOnDevice =
			config.trainAgainstOldVersions ||
			(config.skillTracker.enabled && !config.skillTracker.externalEvaluator);
		versionMgr = new PolicyVersionManager(
			config.checkpointFolder / "policy_versions", config.maxOldVersions, config.tsPerVersion,
			config.skillTracker, envSet->config, NULL, keepModelsOnDevice
		);
		versionMgr->writeEloCsv = config.writeCsvMetrics || !config.sendMetrics || config.renderMode;
	} else {
		versionMgr = NULL;
	}

	if (!config.checkpointFolder.empty())
		Load();

	if (config.savePolicyVersions && !config.renderMode) {
		if (config.checkpointFolder.empty())
			RG_ERR_CLOSE("Cannot save/load old policy versions with no checkpoint save folder");
		auto models = ppo->GetPolicyModels();
		versionMgr->LoadVersions(models, totalTimesteps);
	}

	if (config.sendMetrics && !config.renderMode) {
		if (!config.metricsRunID.empty()) {
			runID = config.metricsRunID;
		} else if (runID.empty() && !config.checkpointFolder.empty()) {
			const auto runIdPath = config.checkpointFolder / "wandb_run_id.txt";
			std::ifstream runIdIn(runIdPath);
			std::string persistedRunId;
			if (runIdIn.good() && std::getline(runIdIn, persistedRunId)) {
				while (!persistedRunId.empty() && (persistedRunId.back() == '\r' || persistedRunId.back() == '\n' || persistedRunId.back() == ' ' || persistedRunId.back() == '\t'))
					persistedRunId.pop_back();
				if (!persistedRunId.empty())
					runID = persistedRunId;
			}
		}
		if (!runID.empty())
			RG_LOG("\tRun ID: " << runID);
		metricSender = new MetricSender(config.metricsProjectName, config.metricsGroupName, config.metricsRunName, runID);
		if (!metricSender->curRunID.empty()) {
			runID = metricSender->curRunID;
			if (!config.checkpointFolder.empty()) {
				std::error_code ec;
				std::filesystem::create_directories(config.checkpointFolder, ec);
				std::ofstream runIdOut(config.checkpointFolder / "wandb_run_id.txt", std::ios::trunc);
				if (runIdOut.good())
					runIdOut << runID << '\n';
			}
		}
	} else {
		metricSender = NULL;
	}

	RG_LOG(RG_DIVIDER);
}

void GGL::Learner::SaveStats(std::filesystem::path path) {
	using namespace nlohmann;

	constexpr const char* ERROR_PREFIX = "Learner::SaveStats(): ";

	json j = {};
	j["total_timesteps"] = totalTimesteps;
	j["total_iterations"] = totalIterations;

	if (config.sendMetrics && metricSender)
		j["run_id"] = metricSender->curRunID;

	if (returnStat)
		j["return_stat"] = returnStat->ToJSON();
	if (obsStat)
		j["obs_stat"] = obsStat->ToJSON();
	j["min_obs_std"] = config.minObsSTD;
	j["max_obs_mean_range"] = config.maxObsMeanRange;

	if (versionMgr)
		versionMgr->AddRunningStatsToJSON(j);

	std::string jStr = j.dump(4);

	std::filesystem::path tmpPath = path;
	tmpPath += ".tmp";
	{
		std::ofstream fOut(tmpPath, std::ios::trunc);
		if (!fOut.good())
			RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << tmpPath);
		fOut << jStr;
		fOut.flush();
		if (!fOut.good())
			RG_ERR_CLOSE(ERROR_PREFIX << "Failed writing file at " << tmpPath);
	}
	std::filesystem::rename(tmpPath, path);
}

void GGL::Learner::LoadStats(std::filesystem::path path) {
	// TODO: Repetitive code, merge repeated code into one function called from both SaveStats() and LoadStats()

	using namespace nlohmann;
	constexpr const char* ERROR_PREFIX = "Learner::LoadStats(): ";

	std::ifstream fIn(path);
	if (!fIn.good())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << path);

	json j = json::parse(fIn);
	totalTimesteps = j["total_timesteps"];
	totalIterations = j["total_iterations"];

	if (j.contains("run_id"))
		runID = j["run_id"];

	if (returnStat && j.contains("return_stat"))
		returnStat->ReadFromJSON(j["return_stat"]);
	if (obsStat && j.contains("obs_stat"))
		obsStat->ReadFromJSON(j["obs_stat"]);

	if (versionMgr)
		versionMgr->LoadRunningStatsFromJSON(j);
}

// Different than RLGym-PPO to show that they are not compatible
constexpr const char* STATS_FILE_NAME = "RUNNING_STATS.json";

void GGL::Learner::Save() {
	if (config.checkpointFolder.empty())
		RG_ERR_CLOSE("Learner::Save(): Cannot save because config.checkpointSaveFolder is not set");

	std::filesystem::path saveFolder = config.checkpointFolder / std::to_string(totalTimesteps);
	std::filesystem::create_directories(saveFolder);

	RG_LOG("Saving to folder " << saveFolder << "...");
	SaveStats(saveFolder / STATS_FILE_NAME);
	ppo->SaveTo(saveFolder);

	// Remove old checkpoints
	if (config.checkpointsToKeep != -1) {
		std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(config.checkpointFolder);
		while (allSavedTimesteps.size() > config.checkpointsToKeep) {
			int64_t lowestCheckpointTS = INT64_MAX;
			for (int64_t savedTimesteps : allSavedTimesteps)
				lowestCheckpointTS = RS_MIN(lowestCheckpointTS, savedTimesteps);

			std::filesystem::path removePath = config.checkpointFolder / std::to_string(lowestCheckpointTS);
			try {
				std::filesystem::remove_all(removePath);
			} catch (std::exception& e) {
				RG_ERR_CLOSE("Failed to remove old checkpoint from " << removePath << ", exception: " << e.what());
			}
			allSavedTimesteps.erase(lowestCheckpointTS);
		}
	}

	if (versionMgr)
		versionMgr->SaveVersions();

	RG_LOG(" > Done.");
}

void GGL::Learner::Load() {
	if (config.checkpointFolder.empty())
		RG_ERR_CLOSE("Learner::Load(): Cannot load because config.checkpointLoadFolder is not set");

	RG_LOG("Loading most recent checkpoint in " << config.checkpointFolder << "...");

	int64_t highest = -1;
	std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(config.checkpointFolder);
	for (int64_t timesteps : allSavedTimesteps)
		highest = RS_MAX(timesteps, highest);

	if (highest != -1) {
		std::filesystem::path loadFolder = config.checkpointFolder / std::to_string(highest);
		RG_LOG(" > Loading checkpoint " << loadFolder << "...");
		LoadStats(loadFolder / STATS_FILE_NAME);
		ppo->LoadFrom(loadFolder);
		RG_LOG(" > Done.");
	} else {
		RG_LOG(" > No checkpoints found, starting new model.")
	}
}

void GGL::Learner::StartQuitKeyThread(bool& quitPressed, std::thread& outThread) {
	quitPressed = false;

	RG_LOG("Press 'Q' to save and quit!");
	outThread = std::thread(
		[&quitPressed] {
			while (!quitPressed) {
				unsigned char raw = (unsigned char)KeyPressDetector::GetPressedChar();
				if (raw == 0 || raw == (unsigned char)EOF) {
					std::this_thread::sleep_for(std::chrono::milliseconds(50));
					continue;
				}
				if (std::toupper(raw) == 'Q') {
					RG_LOG("Save queued, will save and exit next iteration.");
					quitPressed = true;
					return;
				}
			}
		}
	);

	outThread.detach();
}

void GGL::Learner::StartQuitKeyThread(const std::shared_ptr<std::atomic<bool>>& quitPressed, std::thread& outThread) {
	quitPressed->store(false, std::memory_order_release);

	RG_LOG("Press 'Q' to save and quit!");
	outThread = std::thread(
		[quitPressed] {
			while (!quitPressed->load(std::memory_order_acquire)) {
				unsigned char raw = (unsigned char)KeyPressDetector::GetPressedChar();
				if (raw == 0 || raw == (unsigned char)EOF) {
					std::this_thread::sleep_for(std::chrono::milliseconds(50));
					continue;
				}
				if (std::toupper(raw) == 'Q') {
					RG_LOG("Save queued, will save and exit next iteration.");
					quitPressed->store(true, std::memory_order_release);
					return;
				}
			}
		}
	);

	outThread.detach();
}
void GGL::Learner::StartTransferLearn(const TransferLearnConfig& tlConfig) {

	RG_LOG("Starting transfer learning...");

	// TODO: Lots of manual obs builder stuff going on which is quite volatile
	//	Although I can't really think another way to do this

	std::vector<ObsBuilder*> oldObsBuilders = {};
	for (int i = 0; i < envSet->arenas.size(); i++)
		oldObsBuilders.push_back(tlConfig.makeOldObsFn());

	// Reset all obs builders initially
	for (size_t i = 0; i < envSet->arenas.size(); i++)
		oldObsBuilders[i]->Reset(envSet->state.gameStates[i]);

	std::vector<ActionParser*> oldActionParsers = {};
	for (int i = 0; i < envSet->arenas.size(); i++)
		oldActionParsers.push_back(tlConfig.makeOldActFn());

	int oldNumActions = oldActionParsers[0]->GetActionAmount();

	if (oldNumActions != numActions) {
		if (!tlConfig.mapActsFn) {
			for (auto* b : oldObsBuilders) delete b;
			for (auto* a : oldActionParsers) delete a;
			RG_ERR_CLOSE(
				"StartTransferLearn: Old and new action parsers have a different number of actions, but tlConfig.mapActsFn is NULL.\n" <<
				"You must implement this function to translate the action indices."
			);
		};
	}

	// Determine old obs size
	int oldObsSize;
	{
		GameState testState = envSet->state.gameStates[0];
		oldObsSize = oldObsBuilders[0]->BuildObs(testState.players[0], testState).size();
	}

	ModelSet oldModels = {};
	{
		RG_NO_GRAD;
		PPOLearner::MakeModels(false, oldObsSize, oldNumActions, tlConfig.oldSharedHeadConfig, tlConfig.oldPolicyConfig, {}, ppo->device, oldModels);

		oldModels.Load(tlConfig.oldModelsPath, false, false);
	}

	struct TLCleanup {
		std::vector<ObsBuilder*>& builders;
		std::vector<ActionParser*>& parsers;
		ModelSet& models;
		~TLCleanup() {
			models.Free();
			for (auto* b : builders) delete b;
			for (auto* p : parsers) delete p;
		}
	} tlCleanup{ oldObsBuilders, oldActionParsers, oldModels };

	try {
		InstallStopSignalHandlers();
		auto saveQueued = std::make_shared<std::atomic<bool>>(false);
		std::thread keyPressThread;
		StartQuitKeyThread(saveQueued, keyPressThread);
		int64_t iterationsThisRun = 0;

		while (true) {
			Report report = {};

			// Collect obs
			std::vector<float> allNewObs = {};
			std::vector<float> allOldObs = {};
			std::vector<uint8_t> allNewActionMasks = {};
			std::vector<uint8_t> allOldActionMasks = {};
			std::vector<int64_t> allActionMaps = {};
			int stepsCollected;
			{
				RG_NO_GRAD;
				for (stepsCollected = 0; stepsCollected < tlConfig.batchSize; stepsCollected += envSet->state.numPlayers) {
					
					auto terminals = envSet->state.terminals; // Backup
					envSet->Reset();
					for (int i = 0; i < envSet->arenas.size(); i++) // Manually reset old obs builders
						if (terminals[i])
							oldObsBuilders[i]->Reset(envSet->state.gameStates[i]);

					torch::Tensor tActions, tLogProbs;
					torch::Tensor tStates = DIMLIST2_TO_TENSOR<float>(envSet->state.obs);
					torch::Tensor tActionMasks = DIMLIST2_TO_TENSOR<uint8_t>(envSet->state.actionMasks);

					envSet->StepFirstHalf(true);

					allNewObs += envSet->state.obs.data;
					allNewActionMasks += envSet->state.actionMasks.data;

					// Run all old obs and old action parser on each player
					// TODO: Could be multithreaded
					for (int arenaIdx = 0; arenaIdx < envSet->arenas.size(); arenaIdx++) {
						auto& gs = envSet->state.gameStates[arenaIdx];
						for (auto& player : gs.players) {
							allOldObs += oldObsBuilders[arenaIdx]->BuildObs(player, gs);
							allOldActionMasks += oldActionParsers[arenaIdx]->GetActionMask(player, gs);

							if (tlConfig.mapActsFn) {
								auto curMap = tlConfig.mapActsFn(player, gs);
								if (curMap.size() != numActions)
									RG_ERR_CLOSE("StartTransferLearn: Your action map must have the same size as the new action parser's actions");
								for (int v : curMap)
									allActionMaps.push_back((int64_t)v);
							}
						}
					}

					torch::Tensor tInferStates = tStates;
					if (obsStat) {
						std::vector<float> meanF32(obsSize), invStdF32(obsSize);
						obsStat->GetClampedMeanAndInvStd(config.maxObsMeanRange, config.minObsSTD, meanF32.data(), invStdF32.data());
						tInferStates = torch::empty_like(tStates);
						CPUKernels::StandardizeObsAVX2(
							tInferStates.data_ptr<float>(), tStates.const_data_ptr<float>(),
							meanF32.data(), invStdF32.data(), (int64_t)tStates.size(0), obsSize
						);
					}

					ppo->InferActions(
						tInferStates.to(ppo->device, true), tActionMasks.to(ppo->device, true), 
						&tActions, &tLogProbs
					);

					auto curActions = TENSOR_TO_VEC<int>(tActions);

					envSet->Sync();
					envSet->StepSecondHalf(curActions, false);

					if (stepCallback)
						stepCallback(this, envSet->state.gameStates, report);
				}
			}

			uint64_t prevTimesteps = totalTimesteps;
			totalTimesteps += stepsCollected;
			report["Total Timesteps"] = totalTimesteps;
			report["Collected Timesteps"] = stepsCollected;
			totalIterations++;
			report["Total Iterations"] = totalIterations;

			// Make tensors
			if (obsStat) {
				int64_t totalNewRows = (int64_t)allNewObs.size() / obsSize;
				int numSamples = (config.maxObsSamples > 0) ? RS_MIN((int)totalNewRows, config.maxObsSamples) : (int)totalNewRows;
				for (int i = 0; i < numSamples; i++) {
					int row = Math::RandInt(0, (int)totalNewRows);
					obsStat->IncrementRow(allNewObs.data() + (size_t)row * obsSize);
				}
				std::vector<float> meanF32(obsSize), invStdF32(obsSize);
				obsStat->GetClampedMeanAndInvStd(config.maxObsMeanRange, config.minObsSTD, meanF32.data(), invStdF32.data());
				CPUKernels::StandardizeObsAVX2(allNewObs.data(), allNewObs.data(), meanF32.data(), invStdF32.data(), totalNewRows, obsSize);
			}
			torch::Tensor tNewObs = torch::tensor(allNewObs).reshape({ -1, obsSize }).to(ppo->device);
			torch::Tensor tOldObs = torch::tensor(allOldObs).reshape({ -1, oldObsSize }).to(ppo->device);
			torch::Tensor tNewActionMasks = torch::tensor(allNewActionMasks).reshape({ -1, numActions }).to(ppo->device);
			torch::Tensor tOldActionMasks = torch::tensor(allOldActionMasks).reshape({ -1, oldNumActions }).to(ppo->device);

			torch::Tensor tActionMaps = {};
			if (!allActionMaps.empty())
				tActionMaps = torch::tensor(allActionMaps).reshape({ -1, numActions }).to(ppo->device);

			// Transfer learn
			ppo->TransferLearn(oldModels, tNewObs, tOldObs, tNewActionMasks, tOldActionMasks, tActionMaps, report, tlConfig);

			const bool stopRequestedEarly = saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
			if (versionMgr && !stopRequestedEarly)
				versionMgr->OnIteration(ppo, report, totalTimesteps, prevTimesteps, obsStat, config.maxObsMeanRange, config.minObsSTD);

			const bool stopRequested = stopRequestedEarly || saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
			if (stopRequested) {
				if (!config.checkpointFolder.empty())
					Save();
				saveQueued->store(true, std::memory_order_release);
				return;
			}

			if (!config.checkpointFolder.empty()) {
				if (totalTimesteps / config.tsPerSave > prevTimesteps / config.tsPerSave) {
					// Auto-save
					Save();
				}
			}

			report.Finish();

			if (metricSender)
				metricSender->Send(report);

			report.Display(
				{
					"Transfer Learn Accuracy",
					"Transfer Learn Loss",
					"",
					"Policy Entropy",
					"Old Policy Entropy",
					"Policy Update Magnitude",
					"",
					"Collected Timesteps",
					"Total Timesteps",
					"Total Iterations"
				}
			);
		}

	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during transfer learn loop: " << e.what());
	}
}

void GGL::Learner::SetFusedStepHooks(RLGC::PostStepArenaHookFn arenaHook, FusedStepCallbackFn postStepFn) {
	if (envSet)
		envSet->postStepArenaHook = std::move(arenaHook);
	fusedStepCallback = std::move(postStepFn);
}

void GGL::Learner::SetBeforeIterCallback(BeforeIterCallbackFn cb) {
	beforeIterCallback = std::move(cb);
}

uint64_t GGL::Learner::GetModelParameterCount() const {
	uint64_t parameterCount = 0;
	for (Model* model : ppo->models)
		parameterCount += model->GetParamCount();
	return parameterCount;
}

void GGL::Learner::Start() {
	if (config.maxTotalTimesteps > 0 && (int64_t)totalTimesteps >= config.maxTotalTimesteps) {
		RG_LOG("Training target already reached at " << totalTimesteps << " timesteps.");
		return;
	}
	bool render = config.renderMode;

	RG_LOG("Learner::Start():");
	RG_LOG("\tObs size: " << obsSize);
	RG_LOG("\tAction amount: " << numActions);

	if (render) {
		RG_LOG("\t(Render mode enabled)");
		StartRender();
		return;
	}

#ifdef RG_CUDA_SUPPORT
	if (ppo->device.is_cuda()) {
		try {
			c10::cuda::CUDAGuard devGuard(ppo->device);
			EnforceStrictFP32();
			InstallStopSignalHandlers();

			auto saveQueued = std::make_shared<std::atomic<bool>>(false);
			std::thread keyPressThread;
			StartQuitKeyThread(saveQueued, keyPressThread);
			int64_t iterationsThisRun = 0;

			const int numPlayers = envSet->state.numPlayers;
			const int numArenas = (int)envSet->arenas.size();
			const int groupPlayers[2] = { envSet->groups[0].NumPlayers(), envSet->groups[1].NumPlayers() };
			const bool hasGroup1 = (groupPlayers[1] > 0);
			const int maxEpisodeLength = (int)(config.ppo.maxEpisodeDuration * (120.f / config.tickSkip));

			struct PinnedGroupStage {
				torch::Tensor obs, actionMasks, rewards, terminals, actions, lastObs;
				RLGC::GroupStepBuffers ptrs{};
			};
			PinnedGroupStage pinned[2];

			const int64_t minRolloutSteps = std::max<int64_t>(config.ppo.tsPerItr, config.ppo.batchSize);
			const int64_t stepsPerItr = (minRolloutSteps + numPlayers - 1) / numPlayers;
			const int64_t totalBufferSlots = stepsPerItr * numPlayers;
			const int64_t maxTruncSlots = std::max<int64_t>({ (int64_t)2048, totalBufferSlots / 4, (int64_t)numArenas * 4 });

			auto pinF32 = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true);
			auto pinU8  = torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true);
			auto pinI32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
			auto pinI64 = torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true);

			for (int g = 0; g < 2; g++) {
				int gp = groupPlayers[g];
				if (gp <= 0)
					continue;
				pinned[g].obs         = torch::empty({ gp, obsSize }, pinF32);
				pinned[g].actionMasks = torch::empty({ gp, numActions }, pinU8);
				pinned[g].rewards     = torch::empty({ gp }, pinF32);
				pinned[g].terminals   = torch::empty({ gp }, pinU8);
				pinned[g].actions     = torch::empty({ gp }, pinI32);
				pinned[g].lastObs     = torch::empty({ gp, obsSize }, pinF32);

				pinned[g].ptrs.obsPtr        = pinned[g].obs.data_ptr<float>();
				pinned[g].ptrs.actionMaskPtr = pinned[g].actionMasks.data_ptr<uint8_t>();
				pinned[g].ptrs.rewardPtr     = pinned[g].rewards.data_ptr<float>();
				pinned[g].ptrs.terminalPtr   = pinned[g].terminals.data_ptr<uint8_t>();
				pinned[g].ptrs.actionPtr     = pinned[g].actions.const_data_ptr<int32_t>();
			}

			torch::Tensor pinnedTruncObs         = torch::empty({ maxTruncSlots, obsSize }, pinF32);
			torch::Tensor pinnedTruncFlatIndices = torch::empty({ maxTruncSlots }, pinI64);
			float* truncObsPtr = pinnedTruncObs.data_ptr<float>();
			int64_t* truncIdxPtr = pinnedTruncFlatIndices.data_ptr<int64_t>();

			torch::Tensor pinnedObsMeanStd[2][2];
			int obsNormBufIdx[2] = { 0, 0 };
			std::vector<double> obsStdScratch;
			if (obsStat) {
				for (int g = 0; g < 2; g++) {
					if (groupPlayers[g] <= 0)
						continue;
					for (int b = 0; b < 2; b++) {
						pinnedObsMeanStd[g][b] = torch::empty({ 2, obsSize }, pinF32);
						pinnedObsMeanStd[g][b][0].zero_();
						pinnedObsMeanStd[g][b][1].fill_(1.0f);
					}
				}
			}

			ExperienceBuffer experience(config.randomSeed, ppo->device);
			experience.Allocate(totalBufferSlots, numPlayers, obsSize, numActions, maxTruncSlots);
			ppo->InitRolloutPipeline(groupPlayers[0], groupPlayers[1], obsStat != nullptr);

			std::vector<int32_t> episodeStepCounts(numPlayers, 0);
			std::vector<RLGC::GameState> callbackStates, callbackPrevStates;
			if (stepCallback) {
				callbackStates.resize(numArenas);
				callbackPrevStates.resize(numArenas);
			}

			std::vector<int> playerToRealSlot(numPlayers, 0);
			torch::Tensor groupOldMask[2];
			torch::Tensor groupNewLocalIdx[2];

			std::vector<std::string> cachedRewardReportNames;
			std::vector<AvgTracker> cachedRewardTrackers;
			if (!envSet->rewards.empty() && !envSet->rewards[0].empty()) {
				cachedRewardReportNames.reserve(envSet->rewards[0].size());
				for (const auto& wr : envSet->rewards[0])
					cachedRewardReportNames.push_back("Rewards/" + wr.reward->GetName());
				cachedRewardTrackers.resize(cachedRewardReportNames.size());
			}

			envSet->WriteGroupInitialObs(0, pinned[0].ptrs);
			envSet->StepGroupFirstHalf(0, true);
			if (hasGroup1) {
				envSet->WriteGroupInitialObs(1, pinned[1].ptrs);
				envSet->StepGroupFirstHalf(1, true);
			}

			auto updateObsNormForGroup = [&](int g) {
				if (!obsStat || groupPlayers[g] <= 0)
					return;
				int gp = groupPlayers[g];
				int numSamples = (config.maxObsSamples > 0) ? RS_MIN(gp, RS_MAX(1, config.maxObsSamples / 2)) : gp;
				float* obsBase = pinned[g].ptrs.obsPtr;
				for (int s = 0; s < numSamples; s++) {
					int row = Math::RandInt(0, gp);
					obsStat->IncrementRow(obsBase + (size_t)row * obsSize);
				}
				const auto& mean = obsStat->GetMean();
				obsStat->GetSTDInto(obsStdScratch);
				const int b = obsNormBufIdx[g];
				obsNormBufIdx[g] ^= 1;
				float* mPtr = pinnedObsMeanStd[g][b].data_ptr<float>();
				float* sPtr = mPtr + obsSize;
				for (int j = 0; j < obsSize; j++) {
					mPtr[j] = (float)RS_CLAMP(mean[j], -config.maxObsMeanRange, config.maxObsMeanRange);
					sPtr[j] = (float)RS_MAX(obsStdScratch[j], config.minObsSTD);
				}
				ppo->UpdateObsNormStatsAsync(g, pinnedObsMeanStd[g][b]);
			};

			std::atomic<bool> warnTruncOverflow{ false };
			while (true) {
				// Overlap previous iter's final StepGroupFirstHalf with GAE + Learn; wait right before step 0 infer
				envSet->Sync();

				Report report = {};
				if (beforeIterCallback)
					beforeIterCallback(this, totalTimesteps, report);
				bool isFirstIteration = (totalTimesteps == 0);
				const float iterPolicyTemp = config.ppo.policyTemperature;
				const float iterEntropyScale = config.ppo.entropyScale;
				const float iterPolicyLR = config.ppo.policyLR;
				const float iterCriticLR = config.ppo.criticLR;

				GGL::PolicyVersion* oldVersion = nullptr;
				int64_t activeSteps = stepsPerItr;
				int64_t activePlayers = numPlayers;

				if (config.trainAgainstOldVersions && versionMgr && !versionMgr->versions.empty()) {
					RG_ASSERT(config.trainAgainstOldChance >= 0 && config.trainAgainstOldChance <= 1);
					if (RocketSim::Math::RandFloat() < config.trainAgainstOldChance) {
						int oldVersionIdx = RocketSim::Math::RandInt(0, (int)versionMgr->versions.size());
						oldVersion = &versionMgr->versions[oldVersionIdx];
						Team oldTeam = Team(RocketSim::Math::RandInt(0, 2));

						int newCount = 0;
						std::vector<int64_t> localNew[2];
						std::vector<uint8_t> localOldMask[2];
						{
							c10::cuda::CUDAStreamGuard h2dGuard(ppo->GetH2DStream());
							for (int g = 0; g < 2; g++) {
								localOldMask[g].resize(groupPlayers[g], 0);
								for (int a = envSet->groups[g].arenaStart; a < envSet->groups[g].arenaEnd; a++) {
									int startP = envSet->state.arenaPlayerStartIdx[a];
									auto& players = envSet->state.gameStates[a].players;
									for (int p = 0; p < (int)players.size(); p++) {
										int globalP = startP + p;
										int localP = globalP - envSet->groups[g].playerStart;
										if (players[p].team == oldTeam) {
											localOldMask[g][localP] = 1;
											playerToRealSlot[globalP] = -1;
										} else {
											localNew[g].push_back(localP);
											playerToRealSlot[globalP] = newCount++;
										}
									}
								}
								groupOldMask[g] = torch::tensor(localOldMask[g], torch::kUInt8).to(torch::kBool).to(ppo->device, true);
								groupNewLocalIdx[g] = torch::tensor(localNew[g], torch::kInt64).to(ppo->device, true);
							}
						}

						if (newCount > 0 && (totalBufferSlots % newCount == 0)) {
							activePlayers = newCount;
							activeSteps = totalBufferSlots / newCount;
						} else {
							oldVersion = nullptr;
						}
					}
				}

				if (!oldVersion) {
					for (int p = 0; p < numPlayers; p++)
						playerToRealSlot[p] = p;
					groupOldMask[0] = torch::Tensor();
					groupOldMask[1] = torch::Tensor();
					groupNewLocalIdx[0] = torch::Tensor();
					groupNewLocalIdx[1] = torch::Tensor();
				}

				const int64_t g0Active = oldVersion ? (int64_t)groupNewLocalIdx[0].numel() : (int64_t)groupPlayers[0];
				const int64_t g1Active = oldVersion ? (int64_t)groupNewLocalIdx[1].numel() : (int64_t)groupPlayers[1];
				experience.BindRolloutShape(activeSteps, activePlayers, g0Active, g1Active);

				std::atomic<int64_t> atomicTruncCount{ 0 };
				Timer collectionTimer = {};
				float inferWaitTime = 0.0f;
				float cpuStepTime = 0.0f;

				auto advanceGroupCPU = [&](int g, int64_t stepIdx, bool isLastStep) {
					Timer waitTimer = {};
					ppo->WaitForGroupActions(g);
					if (stepIdx > 0)
						ppo->WaitForGroupRewTermH2D(g);
					inferWaitTime += waitTimer.Elapsed();

					Timer stepTimer = {};
					const int64_t dstOffset = (g == 0) ? 0 : g0Active;

					if (!isLastStep && !stepCallback) {
						envSet->AdvanceGroupFused(
							g, pinned[g].ptrs, stepIdx, activePlayers, maxEpisodeLength,
							playerToRealSlot.data(), episodeStepCounts.data(),
							truncObsPtr, truncIdxPtr, atomicTruncCount, maxTruncSlots,
							/*stepFirstHalfAfter=*/true, /*async=*/(envSet->rgpuBackend != nullptr)
						);
					} else {
						envSet->AdvanceRangeFused(
							envSet->groups[g].arenaStart,
							envSet->groups[g].NumArenas(),
							envSet->groups[g].playerStart,
							pinned[g].ptrs, stepIdx, activePlayers, maxEpisodeLength,
							playerToRealSlot.data(), episodeStepCounts.data(),
							isLastStep ? nullptr : truncObsPtr,
							isLastStep ? nullptr : truncIdxPtr,
							atomicTruncCount, maxTruncSlots,
							/*writePostObsOnTerminal=*/isLastStep,
							/*resetTerminals=*/false,
							/*stepFirstHalfAfter=*/false,
							/*async=*/false
						);

						if (stepCallback) {
							for (int a = envSet->groups[g].arenaStart; a < envSet->groups[g].arenaEnd; a++) {
								callbackStates[a] = envSet->state.gameStates[a];
								if (envSet->state.prevGameStates[a].IsEmpty()) {
									callbackPrevStates[a].MakeEmpty();
									callbackStates[a].prev = nullptr;
									for (auto& pl : callbackStates[a].players)
										pl.prev = nullptr;
								} else {
									callbackPrevStates[a] = envSet->state.prevGameStates[a];
									callbackStates[a].prev = &callbackPrevStates[a];
									const size_t nP = std::min(callbackStates[a].players.size(), callbackPrevStates[a].players.size());
									for (size_t pi = 0; pi < nP; pi++)
										callbackStates[a].players[pi].prev = &callbackPrevStates[a].players[pi];
								}
							}
						}
						if (isLastStep)
							std::memcpy(pinned[g].lastObs.data_ptr<float>(), pinned[g].ptrs.obsPtr, (size_t)groupPlayers[g] * obsSize * sizeof(float));

						if (!stepCallback) {
							envSet->ResetGroup(g, pinned[g].ptrs, /*async=*/true);
							envSet->StepGroupFirstHalf(g, isLastStep);
						}
					}

					if (config.addRewardsToMetrics && (Math::RandInt(0, config.rewardSampleRandInterval) == 0)) {
						const auto& grp = envSet->groups[g];
						int numSamples = RS_MIN(grp.NumArenas(), config.maxRewardSamples / 2 + 1);
						if (!cachedRewardTrackers.empty()) {
							for (auto& tr : cachedRewardTrackers)
								tr.Reset();
							bool uniformCount = true;
							for (int s = 0; s < numSamples; s++) {
								int arenaIdx = Math::RandInt(grp.arenaStart, grp.arenaEnd);
								auto& prevRewards = envSet->state.lastRewards[arenaIdx];
								if (prevRewards.size() != cachedRewardTrackers.size()) {
									uniformCount = false;
									break;
								}
								for (size_t j = 0; j < prevRewards.size(); j++)
									cachedRewardTrackers[j] += prevRewards[j];
							}
							if (uniformCount) {
								for (size_t j = 0; j < cachedRewardTrackers.size(); j++)
									if (cachedRewardTrackers[j].count > 0)
										report.AddAvg(cachedRewardReportNames[j], cachedRewardTrackers[j].Get());
							} else {
								std::unordered_map<std::string, AvgTracker> avgRewards;
								for (int s = 0; s < numSamples; s++) {
									int arenaIdx = Math::RandInt(grp.arenaStart, grp.arenaEnd);
									auto& prevRewards = envSet->state.lastRewards[arenaIdx];
									for (int j = 0; j < (int)envSet->rewards[arenaIdx].size(); j++)
										avgRewards[envSet->rewards[arenaIdx][j].reward->GetName()] += prevRewards[j];
								}
								for (auto& pair : avgRewards)
									report.AddAvg("Rewards/" + pair.first, pair.second.Get());
							}
						}
					}

					ppo->UploadGroupRewardsTerminalsAsync(
						g, stepIdx,
						pinned[g].rewards, pinned[g].terminals,
						experience,
						groupNewLocalIdx[g], dstOffset
					);

					cpuStepTime += stepTimer.Elapsed();
				};

				updateObsNormForGroup(0);
				ppo->LaunchGroupInferAsync(
					0, 0,
					pinned[0].obs, pinned[0].actionMasks, pinned[0].actions,
					experience,
					oldVersion ? &oldVersion->models : nullptr,
					groupOldMask[0], groupNewLocalIdx[0], 0
				);

				for (int64_t t = 0; t < activeSteps; t++) {
					const bool isLastStep = (t == activeSteps - 1);

					if (hasGroup1) {
						updateObsNormForGroup(1);
						ppo->LaunchGroupInferAsync(
							1, t,
							pinned[1].obs, pinned[1].actionMasks, pinned[1].actions,
							experience,
							oldVersion ? &oldVersion->models : nullptr,
							groupOldMask[1], groupNewLocalIdx[1], g0Active
						);
					}

					auto launchGroup0NextInfer = [&](int64_t stepIdx) {
						updateObsNormForGroup(0);
						ppo->LaunchGroupInferAsync(
							0, stepIdx + 1,
							pinned[0].obs, pinned[0].actionMasks, pinned[0].actions,
							experience,
							oldVersion ? &oldVersion->models : nullptr,
							groupOldMask[0], groupNewLocalIdx[0], 0
						);
					};

					advanceGroupCPU(0, t, isLastStep);

					if (!stepCallback && !isLastStep)
						launchGroup0NextInfer(t);

					if (hasGroup1)
						advanceGroupCPU(1, t, isLastStep);

					if (stepCallback) {
						stepCallback(this, callbackStates, report);

						Timer resetTimer = {};
						envSet->ResetGroup(0, pinned[0].ptrs, /*async=*/true);
						envSet->StepGroupFirstHalf(0, isLastStep);
						cpuStepTime += resetTimer.Elapsed();

						if (!isLastStep)
							launchGroup0NextInfer(t);

						if (hasGroup1) {
							Timer resetTimer1 = {};
							envSet->ResetGroup(1, pinned[1].ptrs, /*async=*/true);
							envSet->StepGroupFirstHalf(1, isLastStep);
							cpuStepTime += resetTimer1.Elapsed();
						}
					} else if (fusedStepCallback) {
						fusedStepCallback(this, (int64_t)numPlayers, report);
					}
				}

				// Defer envSet->Sync() to top of next iteration so StepGroupFirstHalf overlaps GAE & Learn
				const float postRolloutTemp = config.ppo.policyTemperature;
				const float postRolloutEnt = config.ppo.entropyScale;
				const float postRolloutPolLR = config.ppo.policyLR;
				const float postRolloutCritLR = config.ppo.criticLR;
				const bool deferredTemp = (postRolloutTemp != iterPolicyTemp);
				const bool deferredEnt = (postRolloutEnt != iterEntropyScale);
				const bool deferredLR = (postRolloutPolLR != iterPolicyLR || postRolloutCritLR != iterCriticLR);
				if (deferredTemp) ppo->SetPolicyTemperature(iterPolicyTemp);
				if (deferredEnt) ppo->SetEntropyScale(iterEntropyScale);

				const int64_t rawTruncCount = atomicTruncCount.load(std::memory_order_relaxed);
				if (rawTruncCount > maxTruncSlots && !warnTruncOverflow.exchange(true, std::memory_order_relaxed)) {
					RG_LOG("WARNING: Truncation buffer overflow (" << rawTruncCount << " > " << maxTruncSlots << "); extra truncations dropped.");
				}
				const int64_t truncCount = std::min<int64_t>(rawTruncCount, maxTruncSlots);
				const int64_t stepsCollected = activeSteps * activePlayers;
				float collectionTime = collectionTimer.Elapsed();
				report["Infer Wait Time"] = inferWaitTime;
				report["Env Step Time"] = cpuStepTime;

				Timer consumptionTimer = {};
				GAE::SummaryStats gaeStats;
				const float minReturnStd = config.ppo.minReturnSTD;
				const float preUpdateReturnStd = returnStat ? (float)returnStat->GetSTD(minReturnStd) : 0.0f;
				const int64_t preUpdateReturnCount = returnStat ? returnStat->count : 0;
				{
					RG_NO_GRAD;
					c10::cuda::CUDAStreamGuard trainGuard(ppo->GetTrainStream());
					ppo->GetInferCopyDoneEvent(0).block(ppo->GetTrainStream());
					ppo->GetRewTermH2DEvent(0).block(ppo->GetTrainStream());
					if (hasGroup1) {
						ppo->GetInferCopyDoneEvent(1).block(ppo->GetTrainStream());
						ppo->GetRewTermH2DEvent(1).block(ppo->GetTrainStream());
					}

					if (!oldVersion) {
						if (g0Active > 0)
							experience.data.lastObs.slice(0, 0, g0Active).copy_(pinned[0].lastObs, true);
						if (hasGroup1 && g1Active > 0)
							experience.data.lastObs.slice(0, g0Active, numPlayers).copy_(pinned[1].lastObs, true);
					} else {
						if (g0Active > 0) {
							torch::Tensor g0Last = pinned[0].lastObs.to(ppo->device, true).index_select(0, groupNewLocalIdx[0]);
							experience.data.lastObs.slice(0, 0, g0Active).copy_(g0Last);
						}
						if (hasGroup1 && g1Active > 0) {
							torch::Tensor g1Last = pinned[1].lastObs.to(ppo->device, true).index_select(0, groupNewLocalIdx[1]);
							experience.data.lastObs.slice(0, g0Active, activePlayers).copy_(g1Last);
						}
					}

					torch::Tensor lastMeanGPU, lastStdGPU;
					if (obsStat)
						ppo->SyncTrainToLastObsNorm(lastMeanGPU, lastStdGPU);

					torch::Tensor activeLastObs = experience.data.lastObs.slice(0, 0, activePlayers);
					torch::Tensor activeLastVals = experience.data.lastValues.slice(0, 0, activePlayers);
					if (obsStat)
						activeLastObs = (activeLastObs - lastMeanGPU) / lastStdGPU;

					ppo->InferCriticBatchedGPU(activeLastObs, activeLastVals);

					torch::Tensor activeTruncIdx, activeTruncVals;
					if (truncCount > 0) {
						torch::Tensor gpuTruncObs = experience.data.truncObs.slice(0, 0, truncCount);
						activeTruncIdx = experience.data.truncFlatIndices.slice(0, 0, truncCount);
						activeTruncVals = experience.data.truncValues.slice(0, 0, truncCount);

						gpuTruncObs.copy_(pinnedTruncObs.slice(0, 0, truncCount), true);
						activeTruncIdx.copy_(pinnedTruncFlatIndices.slice(0, 0, truncCount), true);

						if (obsStat)
							gpuTruncObs = (gpuTruncObs - lastMeanGPU) / lastStdGPU;
						ppo->InferCriticBatchedGPU(gpuTruncObs, activeTruncVals);
					}

					Timer gaeTimer = {};
					float rewClipPortion = 0.0f;
					float rawAdvAbsMean = 0.0f;
					GAE::ComputeVectorized(
						experience.active.rewards,
						experience.active.terminals,
						experience.active.values,
						activeLastVals,
						activeTruncIdx,
						activeTruncVals,
						experience.active.advantages,
						experience.active.targetValues,
						experience.active.returns,
						rewClipPortion,
						rawAdvAbsMean,
						config.ppo.gaeGamma,
						config.ppo.gaeLambda,
						preUpdateReturnStd,
						config.ppo.rewardClipRange,
						config.ppo.normalizeAdvantages,
						&ppo->GetGAEGraphState(),
						&gaeStats
					);
					report["GAE Time"] = gaeTimer.Elapsed();
					report["Clipped Reward Portion"] = rewClipPortion;

					if (returnStat)
						report["GAE/Returns STD"] = preUpdateReturnStd;

					if (gaeStats.valid) {
						report["Average Step Reward"] = gaeStats.avgStepReward;
						report["Collected Timesteps"] = stepsCollected;
						report["Episode Length"] = (gaeStats.normalTermFrac > 0.f) ? (1.f / gaeStats.normalTermFrac) : 0.f;
						report["All Episode Length"] = (gaeStats.anyTermFrac > 0.f) ? (1.f / gaeStats.anyTermFrac) : 0.f;
						report["GAE/Avg Return"] = gaeStats.avgAbsReturn;
						report["GAE/Avg Advantage"] = rawAdvAbsMean;
						report["GAE/Avg Val Target"] = gaeStats.avgAbsTargetVal;
						report["GAE/Explained Variance"] = gaeStats.explainedVariance;
					} else {
						// Batched scalar readback
						torch::Tensor summaryGPU = torch::stack({
							experience.active.rewards.mean(),
							(experience.active.terminals == (uint8_t)RLGC::TerminalType::NORMAL).to(torch::kFloat32).mean(),
							experience.active.returns.abs().mean(),
							experience.active.targetValues.abs().mean()
						}).cpu();
						const float* sumPtr = summaryGPU.const_data_ptr<float>();
						report["Average Step Reward"] = sumPtr[0];
						report["Collected Timesteps"] = stepsCollected;
						report["Episode Length"] = (sumPtr[1] > 0.f) ? (1.f / sumPtr[1]) : 0.f;
						report["GAE/Avg Return"] = sumPtr[2];
						report["GAE/Avg Advantage"] = rawAdvAbsMean;
						report["GAE/Avg Val Target"] = sumPtr[3];
					}
				}

				Timer learnTimer = {};
				ppo->Learn(experience, report, isFirstIteration);
				if (report.Has("Policy Entropy"))
					lastPolicyEntropy = static_cast<float>(report["Policy Entropy"]);
				report["PPO Learn Time"] = learnTimer.Elapsed();

				// Update returnStat after Learn() and apply PopArt-lite critic rescaling so critic matches next iter's returnStd.
				if (returnStat && gaeStats.valid && gaeStats.returnCount > 0) {
					returnStat->IncrementBatchStats(gaeStats.returnCount, gaeStats.returnMean, gaeStats.returnM2);
					if (config.ppo.popArtCriticRescale && preUpdateReturnCount > 0) {
						const float newStd = (float)returnStat->GetSTD(minReturnStd);
						if (newStd > minReturnStd && preUpdateReturnStd > minReturnStd) {
							const float alpha = RS_CLAMP(preUpdateReturnStd / newStd, 0.5f, 2.0f);
							if (std::abs(alpha - 1.0f) > 1e-3f)
								ppo->RescaleCriticOutput(alpha);
						}
					}
				} else if (returnStat) {
					int numToIncrement = RS_MIN(config.maxReturnSamples, (int)experience.active.totalSteps);
					if (numToIncrement > 0) {
						auto flatReturns = experience.active.returns.view({ -1 });
						auto selIdx = torch::randint(flatReturns.size(0), { (int64_t)numToIncrement }, flatReturns.options().dtype(torch::kInt64));
						auto selCPU = flatReturns.index_select(0, selIdx).cpu();
						returnStat->Increment(selCPU.const_data_ptr<float>(), selCPU.numel());
					}
				}

				if (deferredTemp) ppo->SetPolicyTemperature(postRolloutTemp);
				if (deferredEnt) ppo->SetEntropyScale(postRolloutEnt);
				if (deferredLR) ppo->SetLearningRates(postRolloutPolLR, postRolloutCritLR);

				float consumptionTime = consumptionTimer.Elapsed();
				report["Collection Time"] = collectionTime;
				report["Consumption Time"] = consumptionTime;
				report["Collection Steps/Second"] = stepsCollected / collectionTime;
				report["Consumption Steps/Second"] = stepsCollected / consumptionTime;
				report["Overall Steps/Second"] = stepsCollected / (collectionTime + consumptionTime);

				uint64_t prevTimesteps = totalTimesteps;
				totalTimesteps += stepsCollected;
				report["Total Timesteps"] = totalTimesteps;
				totalIterations++;
				iterationsThisRun++;
				report["Total Iterations"] = totalIterations;

				const bool stopRequestedEarly = saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
				if (versionMgr && !stopRequestedEarly)
					versionMgr->OnIteration(ppo, report, totalTimesteps, prevTimesteps, obsStat, config.maxObsMeanRange, config.minObsSTD);

				const bool reachedTimestepLimit = config.maxTotalTimesteps > 0 && (int64_t)totalTimesteps >= config.maxTotalTimesteps;
				const bool reachedIterationLimit = config.maxIterations > 0 && iterationsThisRun >= config.maxIterations;
				const bool stopRequested = stopRequestedEarly || saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
				const bool shouldStop = reachedTimestepLimit || reachedIterationLimit || stopRequested;

				if (!config.checkpointFolder.empty()) {
					if ((totalTimesteps / config.tsPerSave > prevTimesteps / config.tsPerSave) || shouldStop)
						Save();
				}

				report.Finish();
				if (metricSender)
					metricSender->Send(report);

				report.Display(
					{
						"Average Step Reward",
						"Policy Entropy",
						"Mean KL Divergence",
						"",
						"Policy Update Magnitude",
						"Critic Update Magnitude",
						"",
						"Collection Steps/Second",
						"Consumption Steps/Second",
						"Overall Steps/Second",
						"",
						"Collection Time",
						"-Infer Wait Time",
						"-Env Step Time",
						"Consumption Time",
						"-GAE Time",
						"-PPO Learn Time",
						"",
						"Collected Timesteps",
						"Total Timesteps",
						"Total Iterations"
					}
				);

				if (shouldStop) {
					envSet->Sync();
					saveQueued->store(true, std::memory_order_release);
					return;
				}
			}
		} catch (std::exception& e) {
			RG_ERR_CLOSE("Exception thrown during main learner loop: " << e.what());
		}
		return;
	}
#endif

	StartCPU();
}

void GGL::Learner::StartCPU() {
	try {
		EnforceStrictFP32();
		InstallStopSignalHandlers();

		auto saveQueued = std::make_shared<std::atomic<bool>>(false);
		std::thread keyPressThread;
		StartQuitKeyThread(saveQueued, keyPressThread);
		int64_t iterationsThisRun = 0;

		const int numPlayers = envSet->state.numPlayers;
		const int numArenas = (int)envSet->arenas.size();
		const int maxEpisodeLength = (int)(config.ppo.maxEpisodeDuration * (120.f / config.tickSkip));

		const int64_t minRolloutSteps = std::max<int64_t>(config.ppo.tsPerItr, config.ppo.batchSize);
		const int64_t stepsPerItr = (minRolloutSteps + numPlayers - 1) / numPlayers;
		const int64_t totalBufferSlots = stepsPerItr * numPlayers;
		const int64_t maxTruncSlots = std::max<int64_t>({ (int64_t)2048, totalBufferSlots / 4, (int64_t)numArenas * 4 });

		ExperienceBuffer experience(config.randomSeed, torch::kCPU);
		experience.Allocate(totalBufferSlots, numPlayers, obsSize, numActions, maxTruncSlots);
		experience.BindRolloutShape(stepsPerItr, numPlayers);

		torch::Tensor actionsI32Buf = torch::empty({ numPlayers }, torch::kInt32);
		int32_t* actionsI32Ptr = actionsI32Buf.data_ptr<int32_t>();

		torch::Tensor nextObsMasksBuf = torch::empty({ numPlayers, numActions }, torch::kUInt8);
		torch::Tensor truncObsBuf = torch::empty({ maxTruncSlots, obsSize }, torch::kFloat32);
		torch::Tensor truncIdxBuf = torch::empty({ maxTruncSlots }, torch::kInt64);
		float* truncObsPtr = truncObsBuf.data_ptr<float>();
		int64_t* truncIdxPtr = truncIdxBuf.data_ptr<int64_t>();

		std::vector<int32_t> episodeStepCounts(numPlayers, 0);
		std::vector<int> playerToRealSlot(numPlayers, 0);
		for (int p = 0; p < numPlayers; p++)
			playerToRealSlot[p] = p;

		std::mt19937_64 cpuRng((uint64_t)config.randomSeed);
		std::vector<float> obsMeanF32(obsSize), obsInvStdF32(obsSize);
		std::vector<float> returnSampleScratch;
		torch::Tensor normLastObsBuf = obsStat ? torch::empty({ numPlayers, obsSize }, torch::kFloat32) : torch::Tensor();
		const int learnTorchThreads = std::max(1, (int)std::thread::hardware_concurrency());

		std::vector<std::string> cpuCachedRewardNames;
		std::vector<AvgTracker> cpuCachedRewardTrackers;
		if (!envSet->rewards.empty() && !envSet->rewards[0].empty()) {
			cpuCachedRewardNames.reserve(envSet->rewards[0].size());
			for (const auto& wr : envSet->rewards[0])
				cpuCachedRewardNames.push_back("Rewards/" + wr.reward->GetName());
			cpuCachedRewardTrackers.resize(cpuCachedRewardNames.size());
		}

		// Write initial post-reset obs and masks directly into step 0
		RLGC::GroupStepBuffers initBufs{};
		initBufs.obsPtr = experience.active.states.data_ptr<float>();
		initBufs.actionMaskPtr = experience.active.actionMasks.data_ptr<uint8_t>();
		envSet->WriteGroupInitialObs(0, initBufs);
		if (envSet->groups[1].NumArenas() > 0) {
			RLGC::GroupStepBuffers initBufs1{};
			initBufs1.obsPtr = initBufs.obsPtr + (size_t)envSet->groups[1].playerStart * obsSize;
			initBufs1.actionMaskPtr = initBufs.actionMaskPtr + (size_t)envSet->groups[1].playerStart * numActions;
			envSet->WriteGroupInitialObs(1, initBufs1);
		}
		bool carryFromPrevIter = false;
		bool warnedTruncOverflow = false;

		while (true) {
			Report report = {};
			if (beforeIterCallback)
				beforeIterCallback(this, totalTimesteps, report);
			bool isFirstIteration = (totalTimesteps == 0);
			const float iterPolicyTemp = config.ppo.policyTemperature;
			const float iterEntropyScale = config.ppo.entropyScale;
			const float iterPolicyLR = config.ppo.policyLR;
			const float iterCriticLR = config.ppo.criticLR;

			// Prevent LibTorch OpenMP thread oversubscription against RLGymCPP's ThreadPool during CPU rollouts
			at::set_num_threads(1);

			float* const baseStatesPtr = experience.active.states.data_ptr<float>();
			uint8_t* const baseMaskPtr = experience.active.actionMasks.data_ptr<uint8_t>();
			int64_t* const baseActPtr  = experience.active.actions.data_ptr<int64_t>();
			float* const baseLpPtr     = experience.active.logProbs.data_ptr<float>();
			float* const baseValPtr    = experience.active.values.data_ptr<float>();
			float* const baseRewPtr    = experience.active.rewards.data_ptr<float>();
			uint8_t* const baseTermPtr = experience.active.terminals.data_ptr<uint8_t>();
			const int64_t stepObsStride  = (int64_t)numPlayers * obsSize;
			const int64_t stepMaskStride = (int64_t)numPlayers * numActions;

			std::atomic<int64_t> atomicTruncCount{ 0 };
			float inferTime = 0.0f;
			float envStepTime = 0.0f;
			Timer collectionTimer = {};

			if (carryFromPrevIter) {
				std::memcpy(baseStatesPtr, experience.data.lastObs.const_data_ptr<float>(), (size_t)stepObsStride * sizeof(float));
				std::memcpy(baseMaskPtr, nextObsMasksBuf.const_data_ptr<uint8_t>(), (size_t)stepMaskStride);
				RLGC::GroupStepBuffers resetBufs{};
				resetBufs.obsPtr = baseStatesPtr;
				resetBufs.actionMaskPtr = baseMaskPtr;
				Timer resetStepTimer = {};
				envSet->ResetAndStepFirstHalf(resetBufs, false);
				envStepTime += resetStepTimer.Elapsed();
			} else {
				Timer firstStepTimer = {};
				envSet->StepFirstHalf(false);
				envStepTime += firstStepTimer.Elapsed();
			}

			for (int64_t t = 0; t < stepsPerItr; t++) {
				const bool isLastStep = (t == stepsPerItr - 1);
				float* curObsPtr       = baseStatesPtr + t * stepObsStride;
				const uint8_t* curMask = baseMaskPtr + t * stepMaskStride;
				int64_t* curActI64     = baseActPtr + t * numPlayers;
				float* curLp           = baseLpPtr + t * numPlayers;
				float* curVal          = baseValPtr + t * numPlayers;

				if (obsStat) {
					int numSamples = (config.maxObsSamples > 0) ? RS_MIN(numPlayers, config.maxObsSamples) : numPlayers;
					for (int i = 0; i < numSamples; i++) {
						int idx = Math::RandInt(0, numPlayers);
						obsStat->IncrementRow(curObsPtr + (size_t)idx * obsSize);
					}
					obsStat->GetClampedMeanAndInvStd(config.maxObsMeanRange, config.minObsSTD, obsMeanF32.data(), obsInvStdF32.data());
					CPUKernels::StandardizeObsAVX2(curObsPtr, curObsPtr, obsMeanF32.data(), obsInvStdF32.data(), numPlayers, obsSize);
				}

				Timer inferTimer = {};
				ppo->InferRolloutStepCPURaw(
					curObsPtr, curMask,
					curActI64, actionsI32Ptr, curLp, curVal,
					numPlayers, cpuRng
				);
				inferTime += inferTimer.Elapsed();

				RLGC::GroupStepBuffers stepBufs{};
				stepBufs.actionPtr = actionsI32Ptr;
				stepBufs.rewardPtr = baseRewPtr + t * numPlayers;
				stepBufs.terminalPtr = baseTermPtr + t * numPlayers;
				stepBufs.obsPtr = isLastStep ? experience.data.lastObs.data_ptr<float>() : (baseStatesPtr + (t + 1) * stepObsStride);
				stepBufs.actionMaskPtr = isLastStep ? nextObsMasksBuf.data_ptr<uint8_t>() : (baseMaskPtr + (t + 1) * stepMaskStride);

				const bool fuseNextFirstHalf = (!isLastStep && !stepCallback);
				Timer stepTimer = {};
				envSet->AdvanceRangeFused(
					0, numArenas, 0,
					stepBufs, t, numPlayers, maxEpisodeLength,
					playerToRealSlot.data(), episodeStepCounts.data(),
					isLastStep ? nullptr : truncObsPtr,
					isLastStep ? nullptr : truncIdxPtr,
					atomicTruncCount, maxTruncSlots,
					/*writePostObsOnTerminal=*/isLastStep,
					/*resetTerminals=*/(!isLastStep && !stepCallback),
					/*stepFirstHalfAfter=*/fuseNextFirstHalf,
					/*async=*/false
				);
				envStepTime += stepTimer.Elapsed();

				if (stepCallback) {
					stepCallback(this, envSet->state.gameStates, report);
					if (!isLastStep) {
						Timer postStepTimer = {};
						envSet->ResetAndStepFirstHalf(stepBufs, false);
						envStepTime += postStepTimer.Elapsed();
					}
				} else if (fusedStepCallback) {
					fusedStepCallback(this, (int64_t)numPlayers, report);
				}

				if (config.addRewardsToMetrics && (Math::RandInt(0, config.rewardSampleRandInterval) == 0)) {
					int numSamples = RS_MIN(numArenas, config.maxRewardSamples);
					if (!cpuCachedRewardTrackers.empty()) {
						for (auto& tr : cpuCachedRewardTrackers)
							tr.Reset();
						bool uniformCount = true;
						for (int i = 0; i < numSamples; i++) {
							int arenaIdx = Math::RandInt(0, numArenas);
							auto& prevRewards = envSet->state.lastRewards[arenaIdx];
							if (prevRewards.size() != cpuCachedRewardTrackers.size()) {
								uniformCount = false;
								break;
							}
							for (size_t j = 0; j < prevRewards.size(); j++)
								cpuCachedRewardTrackers[j] += prevRewards[j];
						}
						if (uniformCount) {
							for (size_t j = 0; j < cpuCachedRewardTrackers.size(); j++)
								if (cpuCachedRewardTrackers[j].count > 0)
									report.AddAvg(cpuCachedRewardNames[j], cpuCachedRewardTrackers[j].Get());
						} else {
							std::unordered_map<std::string, AvgTracker> avgRewards;
							for (int i = 0; i < numSamples; i++) {
								int arenaIdx = Math::RandInt(0, numArenas);
								auto& prevRewards = envSet->state.lastRewards[arenaIdx];
								for (int j = 0; j < (int)envSet->rewards[arenaIdx].size(); j++)
									avgRewards[envSet->rewards[arenaIdx][j].reward->GetName()] += prevRewards[j];
							}
							for (auto& pair : avgRewards)
								report.AddAvg("Rewards/" + pair.first, pair.second.Get());
						}
					}
				}
			}

			carryFromPrevIter = true;
			const float postRolloutTemp = config.ppo.policyTemperature;
			const float postRolloutEnt = config.ppo.entropyScale;
			const float postRolloutPolLR = config.ppo.policyLR;
			const float postRolloutCritLR = config.ppo.criticLR;
			const bool deferredTemp = (postRolloutTemp != iterPolicyTemp);
			const bool deferredEnt = (postRolloutEnt != iterEntropyScale);
			const bool deferredLR = (postRolloutPolLR != iterPolicyLR || postRolloutCritLR != iterCriticLR);
			if (deferredTemp) ppo->SetPolicyTemperature(iterPolicyTemp);
			if (deferredEnt) ppo->SetEntropyScale(iterEntropyScale);

			const int64_t rawTruncCount = atomicTruncCount.load(std::memory_order_relaxed);
			if (rawTruncCount > maxTruncSlots && !warnedTruncOverflow) {
				warnedTruncOverflow = true;
				RG_LOG("WARNING: Truncation buffer overflow (" << rawTruncCount << " > " << maxTruncSlots << "); extra truncations dropped.");
			}
			const int64_t truncCount = std::min<int64_t>(rawTruncCount, maxTruncSlots);
			const int64_t stepsCollected = totalBufferSlots;
			float collectionTime = collectionTimer.Elapsed();
			report["Inference Time"] = inferTime;
			report["Env Step Time"] = envStepTime;

			Timer consumptionTimer = {};
			GAE::SummaryStats gaeStats;
			const float minReturnStd = config.ppo.minReturnSTD;
			const float preUpdateReturnStd = returnStat ? (float)returnStat->GetSTD(minReturnStd) : 0.0f;
			const int64_t preUpdateReturnCount = returnStat ? returnStat->count : 0;
			{
				c10::InferenceMode inferGuard(true);
				torch::Tensor lastObsIn = experience.data.lastObs;
				if (obsStat) {
					obsStat->GetClampedMeanAndInvStd(config.maxObsMeanRange, config.minObsSTD, obsMeanF32.data(), obsInvStdF32.data());
					CPUKernels::StandardizeObsAVX2(
						normLastObsBuf.data_ptr<float>(),
						lastObsIn.const_data_ptr<float>(),
						obsMeanF32.data(),
						obsInvStdF32.data(),
						numPlayers,
						obsSize
					);
					lastObsIn = normLastObsBuf;
				}
				experience.data.lastValues.copy_(ppo->InferCritic(lastObsIn));

				torch::Tensor activeTruncIdx, activeTruncVals;
				if (truncCount > 0) {
					torch::Tensor truncObsSlice = truncObsBuf.slice(0, 0, truncCount);
					if (obsStat) {
						CPUKernels::StandardizeObsAVX2(
							truncObsSlice.data_ptr<float>(),
							truncObsSlice.const_data_ptr<float>(),
							obsMeanF32.data(),
							obsInvStdF32.data(),
							truncCount,
							obsSize
						);
					}
					activeTruncIdx = truncIdxBuf.slice(0, 0, truncCount);
					activeTruncVals = ppo->InferCritic(truncObsSlice);
				}

				Timer gaeTimer = {};
				float rewClipPortion = 0.0f;
				float rawAdvAbsMean = 0.0f;
				GAE::ComputeVectorized(
					experience.active.rewards,
					experience.active.terminals,
					experience.active.values,
					experience.data.lastValues,
					activeTruncIdx,
					activeTruncVals,
					experience.active.advantages,
					experience.active.targetValues,
					experience.active.returns,
					rewClipPortion,
					rawAdvAbsMean,
					config.ppo.gaeGamma,
					config.ppo.gaeLambda,
					preUpdateReturnStd,
					config.ppo.rewardClipRange,
					config.ppo.normalizeAdvantages,
					nullptr,
					&gaeStats
				);
				report["GAE Time"] = gaeTimer.Elapsed();
				report["Clipped Reward Portion"] = rewClipPortion;

				if (returnStat)
					report["GAE/Returns STD"] = preUpdateReturnStd;

				report["Average Step Reward"] = gaeStats.avgStepReward;
				report["Collected Timesteps"] = stepsCollected;
				report["Episode Length"] = (gaeStats.normalTermFrac > 0.f) ? (1.f / gaeStats.normalTermFrac) : 0.f;
				report["All Episode Length"] = (gaeStats.anyTermFrac > 0.f) ? (1.f / gaeStats.anyTermFrac) : 0.f;
				report["GAE/Avg Return"] = gaeStats.avgAbsReturn;
				report["GAE/Avg Advantage"] = rawAdvAbsMean;
				report["GAE/Avg Val Target"] = gaeStats.avgAbsTargetVal;
				report["GAE/Explained Variance"] = gaeStats.explainedVariance;
			}

			at::set_num_threads(learnTorchThreads);
			Timer learnTimer = {};
			ppo->Learn(experience, report, isFirstIteration);
			if (report.Has("Policy Entropy"))
				lastPolicyEntropy = static_cast<float>(report["Policy Entropy"]);
			report["PPO Learn Time"] = learnTimer.Elapsed();
			at::set_num_threads(1);

			if (returnStat && gaeStats.valid && gaeStats.returnCount > 0) {
				returnStat->IncrementBatchStats(gaeStats.returnCount, gaeStats.returnMean, gaeStats.returnM2);
				if (config.ppo.popArtCriticRescale && preUpdateReturnCount > 0) {
					const float newStd = (float)returnStat->GetSTD(minReturnStd);
					if (newStd > minReturnStd && preUpdateReturnStd > minReturnStd) {
						const float alpha = RS_CLAMP(preUpdateReturnStd / newStd, 0.5f, 2.0f);
						if (std::abs(alpha - 1.0f) > 1e-3f)
							ppo->RescaleCriticOutput(alpha);
					}
				}
			}

			if (deferredTemp) ppo->SetPolicyTemperature(postRolloutTemp);
			if (deferredEnt) ppo->SetEntropyScale(postRolloutEnt);
			if (deferredLR) ppo->SetLearningRates(postRolloutPolLR, postRolloutCritLR);

			float consumptionTime = consumptionTimer.Elapsed();
			report["Collection Time"] = collectionTime;
			report["Consumption Time"] = consumptionTime;
			report["Collection Steps/Second"] = stepsCollected / collectionTime;
			report["Consumption Steps/Second"] = stepsCollected / consumptionTime;
			report["Overall Steps/Second"] = stepsCollected / (collectionTime + consumptionTime);

			uint64_t prevTimesteps = totalTimesteps;
			totalTimesteps += stepsCollected;
			report["Total Timesteps"] = totalTimesteps;
			totalIterations++;
			iterationsThisRun++;
			report["Total Iterations"] = totalIterations;

			const bool stopRequestedEarly = saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
			if (versionMgr && !stopRequestedEarly)
				versionMgr->OnIteration(ppo, report, totalTimesteps, prevTimesteps, obsStat, config.maxObsMeanRange, config.minObsSTD);

			const bool reachedTimestepLimit = config.maxTotalTimesteps > 0 && (int64_t)totalTimesteps >= config.maxTotalTimesteps;
			const bool reachedIterationLimit = config.maxIterations > 0 && iterationsThisRun >= config.maxIterations;
			const bool stopRequested = stopRequestedEarly || saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0);
			const bool shouldStop = reachedTimestepLimit || reachedIterationLimit || stopRequested;

			if (!config.checkpointFolder.empty()) {
				if ((totalTimesteps / config.tsPerSave > prevTimesteps / config.tsPerSave) || shouldStop)
					Save();
			}

			report.Finish();
			if (metricSender)
				metricSender->Send(report);

			report.Display(
				{
					"Average Step Reward",
					"Policy Entropy",
					"Mean KL Divergence",
					"",
					"Policy Update Magnitude",
					"Critic Update Magnitude",
					"",
					"Collection Steps/Second",
					"Consumption Steps/Second",
					"Overall Steps/Second",
					"",
					"Collection Time",
					"-Inference Time",
					"-Env Step Time",
					"Consumption Time",
					"-GAE Time",
					"-PPO Learn Time",
					"",
					"Collected Timesteps",
					"Total Timesteps",
					"Total Iterations"
				}
			);

			if (shouldStop) {
				saveQueued->store(true, std::memory_order_release);
				return;
			}
		}
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during CPU learner loop: " << e.what());
	}
}

void GGL::Learner::StartRender() {
	try {
		InstallStopSignalHandlers();
		auto saveQueued = std::make_shared<std::atomic<bool>>(false);
		std::thread keyPressThread;
		StartQuitKeyThread(saveQueued, keyPressThread);
		int64_t iterationsThisRun = 0;

		bool sendResetFrame = true;
		RLGC::GameState renderState = {};

		while (true) {
			Report report = {};
			RG_NO_GRAD;

			const bool wasTerminal = !envSet->state.terminals.empty()
				&& (envSet->state.terminals[0] != RLGC::TerminalType::NOT_TERMINAL);
			envSet->Reset();
			if (sendResetFrame || wasTerminal) {
				renderSender->SendReset(envSet->state.gameStates[0]);
				renderState = envSet->state.gameStates[0];
				renderState.prev = nullptr;
				sendResetFrame = false;
			}

			torch::Tensor tStates = DIMLIST2_TO_TENSOR<float>(envSet->state.obs);
			if (obsStat) {
				std::vector<float> meanF32(obsSize), invStdF32(obsSize);
				obsStat->GetClampedMeanAndInvStd(config.maxObsMeanRange, config.minObsSTD, meanF32.data(), invStdF32.data());
				CPUKernels::StandardizeObsAVX2(
					tStates.data_ptr<float>(), tStates.const_data_ptr<float>(),
					meanF32.data(), invStdF32.data(), (int)tStates.size(0), obsSize
				);
			}
			torch::Tensor tActionMasks = DIMLIST2_TO_TENSOR<uint8_t>(envSet->state.actionMasks);

			if (envSet->rgpuBackend == nullptr && !envSet->arenas.empty()) {
				// Overlap CPU/GPU policy inference with the 7 held-action ticks (58.3ms window at 120Hz)
				// so render mode runs at a smooth 1.0x real-time instead of stalling every 8th tick.
				torch::Tensor obsSnap = tStates.clone().to(ppo->device, true);
				torch::Tensor maskSnap = tActionMasks.clone().to(ppo->device, true);
				std::vector<int> curActions;
				std::exception_ptr inferErr;
				std::thread inferThread([&]() {
					try {
						RG_NO_GRAD;
						torch::Tensor tActions, tLogProbs;
						ppo->InferActions(obsSnap, maskSnap, &tActions, &tLogProbs);
						curActions = TENSOR_TO_VEC<int>(tActions.cpu());
					} catch (...) {
						inferErr = std::current_exception();
					}
				});

				auto sendTick = [&](const RLGC::GameState& tickState) {
					renderSender->Send(tickState);
				};
				envSet->StepFirstHalfForRender(0, renderState, sendTick);
				inferThread.join();
				if (inferErr)
					std::rethrow_exception(inferErr);
				envSet->StepSecondHalfForRender(0, curActions, renderState, sendTick);

				if (stepCallback)
					stepCallback(this, envSet->state.gameStates, report);

				// Ticks 1..7 were already paced at 1/120s each during StepFirstHalfForRender,
				// so tick 8 must pace for a single physics tick (1/120s), not tickSkip/120s (66.7ms).
				auto& finalGs = envSet->state.gameStates[0];
				const float savedDt = finalGs.deltaTime;
				finalGs.deltaTime = 1.0f / 120.0f;
				renderSender->Send(
					finalGs,
					&envSet->state.renderRewardBreakdown,
					&envSet->state.rewards
				);
				finalGs.deltaTime = savedDt;
			} else {
				envSet->StepFirstHalf(true);
				torch::Tensor tActions, tLogProbs;
				ppo->InferActions(tStates.to(ppo->device, true), tActionMasks.to(ppo->device, true), &tActions, &tLogProbs);
				auto curActions = TENSOR_TO_VEC<int>(tActions.cpu());

				envSet->Sync();
				envSet->StepSecondHalf(curActions, false);

				if (stepCallback)
					stepCallback(this, envSet->state.gameStates, report);

				renderSender->Send(
					envSet->state.gameStates[0],
					&envSet->state.renderRewardBreakdown,
					&envSet->state.rewards
				);
			}

			while (g_signalStopRequested == 0 && renderSender->WaitIfPaused()) {
				std::this_thread::sleep_for(std::chrono::milliseconds(20));
			}

			if (saveQueued->load(std::memory_order_acquire) || (g_signalStopRequested != 0)) {
				if (!config.checkpointFolder.empty())
					Save();
				saveQueued->store(true, std::memory_order_release);
				return;
			}
		}
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during render loop: " << e.what());
	}
}

void GGL::Learner::SetPolicyTemperature(float temp) {
	if (temp <= 0.0f)
		return;
	config.ppo.policyTemperature = temp;
	if (ppo)
		ppo->SetPolicyTemperature(temp);
}

void GGL::Learner::SetEntropyScale(float scale) {
	if (scale < 0.0f || scale == config.ppo.entropyScale)
		return;
	config.ppo.entropyScale = scale;
	if (ppo)
		ppo->SetEntropyScale(scale);
}

void GGL::Learner::SetLearningRates(float policyLR, float criticLR) {
	if (policyLR <= 0.0f || criticLR <= 0.0f)
		return;
	const bool configMatches = config.ppo.policyLR == policyLR && config.ppo.criticLR == criticLR;
	const bool ppoMatches = !ppo || (ppo->config.policyLR == policyLR && ppo->config.criticLR == criticLR);
	if (configMatches && ppoMatches)
		return;
	config.ppo.policyLR = policyLR;
	config.ppo.criticLR = criticLR;
	if (ppo)
		ppo->SetLearningRates(policyLR, criticLR);
}

GGL::Learner::~Learner() {
	delete ppo;
	delete envSet;
	delete versionMgr;
	delete metricSender;
	delete renderSender;
	delete returnStat;
	delete obsStat;
}