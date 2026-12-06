#include "InferUnit.h"

#include <GigaLearnCPP/Util/Models.h>
#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <private/GigaLearnCPP/Util/CPUKernels.h>
#include <private/GigaLearnCPP/Util/WelfordStat.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <random>

GGL::InferUnit::InferUnit(
	RLGC::ObsBuilder* obsBuilder, int obsSize, RLGC::ActionParser* actionParser,
	PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, 
	std::filesystem::path modelsFolder, bool useGPU) : 
	obsBuilder(obsBuilder), obsSize(obsSize), actionParser(actionParser), useGPU(useGPU) {

	this->models = new ModelSet();

	try {
		PPOLearner::MakeModels(
			false, obsSize, actionParser->GetActionAmount(),
			sharedHeadConfig, policyConfig, {},
			useGPU ? torch::kCUDA : torch::kCPU,
			*this->models
		);
	} catch (std::exception& e) {
		delete this->models;
		this->models = NULL;
		RG_ERR_CLOSE("InferUnit: Exception when trying to construct models: " << e.what());
	}

	try {
		this->models->Load(modelsFolder, false, false);
	} catch (std::exception& e) {
		this->models->Free();
		delete this->models;
		this->models = NULL;
		RG_ERR_CLOSE("InferUnit: Exception when trying to load models: " << e.what());
	}

	try {
		auto statsPath = modelsFolder / "RUNNING_STATS.json";
		if (std::filesystem::exists(statsPath)) {
			std::ifstream fIn(statsPath);
			if (fIn.good()) {
				nlohmann::json j = nlohmann::json::parse(fIn);
				if (j.contains("obs_stat")) {
					BatchedWelfordStat stat(obsSize);
					stat.ReadFromJSON(j["obs_stat"]);
					double maxMeanRange = j.value("max_obs_mean_range", 3.0);
					double minObsStd = j.value("min_obs_std", 0.1);
					obsMean.resize(obsSize);
					obsInvStd.resize(obsSize);
					stat.GetClampedMeanAndInvStd(maxMeanRange, minObsStd, obsMean.data(), obsInvStd.data());
					hasObsNorm = true;
				}
			}
		}
	} catch (std::exception& e) {
		RG_LOG("InferUnit: Warning - failed to load RUNNING_STATS.json (" << e.what() << "), proceeding without obs norm.");
		hasObsNorm = false;
	}
}

GGL::InferUnit::~InferUnit() {
	if (models) {
		models->Free();
		delete models;
		models = NULL;
	}
}

RLGC::Action GGL::InferUnit::InferAction(const RLGC::Player& player, const RLGC::GameState& state, bool deterministic, float temperature) {
	return BatchInferActions({ player }, { state }, deterministic, temperature)[0];
}

std::vector<RLGC::Action> GGL::InferUnit::BatchInferActions(const std::vector<RLGC::Player>& players, const std::vector<RLGC::GameState>& states, bool deterministic, float temperature) {
	RG_ASSERT(players.size() > 0 && states.size() > 0);
	RG_ASSERT(players.size() == states.size());
	RG_ASSERT(models != NULL);

	const int batchSize = (int)players.size();
	const int numActions = actionParser->GetActionAmount();

	static thread_local std::vector<float> tlObs, tlScratchA, tlScratchB, tlLogits;
	static thread_local std::vector<uint8_t> tlMasks;
	static thread_local std::mt19937_64 tlRng(0x9E3779B97F4A7C15ULL);

	tlObs.resize((size_t)batchSize * obsSize);
	tlMasks.resize((size_t)batchSize * numActions);

	for (int i = 0; i < batchSize; i++) {
		FList curObs = obsBuilder->BuildObs(players[i], states[i]);
		if ((int)curObs.size() != obsSize) {
			RG_ERR_CLOSE(
				"InferUnit: Obs builder produced an obs that differs from the provided size (expected: " << obsSize << ", got: " << curObs.size() << ")\n" <<
				"Make sure you provided the correct obs size to the InferUnit constructor.\n" <<
				"Also, make sure there aren't an incorrect number of players (there are " << states[i].players.size() << " in this state)"
			);
		}
		std::memcpy(tlObs.data() + (size_t)i * obsSize, curObs.data(), (size_t)obsSize * sizeof(float));
		actionParser->GetActionMaskInto(players[i], states[i], tlMasks.data() + (size_t)i * numActions, numActions);
	}

	if (hasObsNorm) {
		CPUKernels::StandardizeObsAVX2(
			tlObs.data(), tlObs.data(), obsMean.data(), obsInvStd.data(),
			batchSize, obsSize
		);
	}

	std::vector<RLGC::Action> results;
	results.reserve(batchSize);

	// Fast AVX2/scalar packed MLP path on CPU (no Tensor/LibTorch overhead)
	if (!useGPU) {
		Model* sharedMod = (*models)["shared_head"];
		Model* polMod = (*models)["policy"];
		if (polMod && (!sharedMod || sharedMod->GetOrBuildPackedMLP().valid)) {
			const auto& polMLP = polMod->GetOrBuildPackedMLP();
			if (polMLP.valid) {
				const float* featPtr = tlObs.data();
				int featDim = obsSize;
				if (sharedMod) {
					const auto& sharedMLP = sharedMod->GetOrBuildPackedMLP();
					int outD = 0;
					const float* sOut = CPUKernels::EvalPackedMLP(sharedMLP, tlObs.data(), batchSize, featDim, tlScratchA, tlScratchB, outD);
					tlLogits.assign(sOut, sOut + (size_t)batchSize * outD);
					featPtr = tlLogits.data();
					featDim = outD;
				}
				int pOutD = 0;
				const float* pOut = CPUKernels::EvalPackedMLP(polMLP, featPtr, batchSize, featDim, tlScratchA, tlScratchB, pOutD);

				std::vector<int> actIndices(batchSize);
				std::vector<float> dummyLp(batchSize);
				CPUKernels::MaskedSoftmaxSample(
					pOut, tlMasks.data(), actIndices.data(), dummyLp.data(),
					batchSize, numActions, temperature, deterministic, tlRng
				);
				for (int i = 0; i < batchSize; i++)
					results.push_back(actionParser->ParseAction(actIndices[i], players[i], states[i]));
				return results;
			}
		}
	}

	try {
		RG_NO_GRAD;

		auto device = useGPU ? torch::kCUDA : torch::kCPU;

		auto tObs = torch::from_blob(tlObs.data(), { (int64_t)batchSize, obsSize }, torch::kFloat32).clone();
		auto tActionMasks = torch::from_blob(tlMasks.data(), { (int64_t)batchSize, numActions }, torch::kUInt8).clone();

		if (useGPU) {
			tObs = tObs.to(device);
			tActionMasks = tActionMasks.to(device);
		}
		torch::Tensor tActions, tLogProbs;

		PPOLearner::InferActionsFromModels(*models, tObs, tActionMasks, deterministic, temperature, false, &tActions, &tLogProbs);

		auto actionIndices = TENSOR_TO_VEC<int>(tActions.cpu());
		
		for (int i = 0; i < batchSize; i++) 
			results.push_back(actionParser->ParseAction(actionIndices[i], players[i], states[i]));

	} catch (std::exception& e) {
		RG_ERR_CLOSE("InferUnit: Exception when inferring model: " << e.what());
	}

	return results;
}