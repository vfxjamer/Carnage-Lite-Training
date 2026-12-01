#include "PPOLearner.h"

#include <torch/nn/utils/convert_parameters.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/cuda.h>
#include <public/GigaLearnCPP/Util/AvgTracker.h>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include <algorithm>
#include <exception>
#include <thread>

using namespace torch;

namespace {
	void CopyModelSetParams(GGL::ModelSet& src, GGL::ModelSet& dst, torch::Device dstDevice, bool clearDstGrads) {
		RG_NO_GRAD;
		for (auto& kv : src.map) {
			GGL::Model* srcModel = kv.second;
			GGL::Model* dstModel = dst[kv.first];
			if (!srcModel || !dstModel)
				continue;

			auto srcParams = srcModel->parameters();
			auto dstParams = dstModel->parameters();
			for (size_t i = 0; i < srcParams.size(); i++) {
				dstParams[i].copy_(srcParams[i].to(dstDevice));
				if (clearDstGrads && dstParams[i].grad().defined())
					dstParams[i].mutable_grad().zero_();
			}
			dstModel->_seqHalfOutdated = true;
		}
	}
}

GGL::PPOLearner::PPOLearner(int obsSize, int numActions, PPOLearnerConfig _config, Device _device) : config(_config), device(_device) {

	if (config.miniBatchSize == 0)
		config.miniBatchSize = config.batchSize;

	if (config.batchSize % config.miniBatchSize != 0)
		RG_ERR_CLOSE("PPOLearner: config.batchSize (" << config.batchSize << ") must be a multiple of config.miniBatchSize (" << config.miniBatchSize << ")");

	MakeModels(true, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, models);

	SetLearningRates(config.policyLR, config.criticLR);

	// Print param counts
	RG_LOG("Model parameter counts:");
	uint64_t total = 0;
	for (auto model : this->models) {
		uint64_t count = model->GetParamCount();
		RG_LOG("\t\"" << model->modelName << "\": " << Utils::NumToStr(count));
		total += count;
	}
	RG_LOG("\t[Total]: " << Utils::NumToStr(total));

	if (config.useGuidingPolicy) {
		RG_LOG("Guiding policy enabled, loading from " << config.guidingPolicyPath << "...");
		MakeModels(false, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, guidingPolicyModels);
		guidingPolicyModels.Load(config.guidingPolicyPath, false, false);
	}

#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda() && torch::cuda::device_count() > 1) {
		const int numDevices = static_cast<int>(torch::cuda::device_count());
		const int primaryIdx = device.has_index() ? static_cast<int>(device.index()) : 0;
		for (int devIdx = 0; devIdx < numDevices; devIdx++) {
			if (devIdx == primaryIdx)
				continue;

			torch::Device peerDevice(torch::kCUDA, static_cast<torch::DeviceIndex>(devIdx));
			ModelSet peerSet = {};
			MakeModels(true, obsSize, numActions, config.sharedHead, config.policy, config.critic, peerDevice, peerSet);
			peerModels.push_back(std::move(peerSet));

			if (config.useGuidingPolicy) {
				ModelSet peerGuide = {};
				MakeModels(false, obsSize, numActions, config.sharedHead, config.policy, config.critic, peerDevice, peerGuide);
				CopyModelSetParams(guidingPolicyModels, peerGuide, peerDevice, false);
				peerGuidingModels.push_back(std::move(peerGuide));
			}
		}

		if (!peerModels.empty()) {
			RG_LOG("PPOLearner: Multi-GPU minibatch parallelism enabled across "
				<< (1 + peerModels.size()) << " CUDA devices");
		}
	}
#endif
}

GGL::PPOLearner::~PPOLearner() {
	for (auto& peerSet : peerModels)
		peerSet.Free();
	for (auto& peerGuide : peerGuidingModels)
		peerGuide.Free();
}

void GGL::PPOLearner::MakeModels(
	bool makeCritic,
	int obsSize, int numActions, 
	PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
	torch::Device device, 
	ModelSet& outModels) {

	ModelConfig fullPolicyConfig = policyConfig;
	fullPolicyConfig.numInputs = obsSize;
	fullPolicyConfig.numOutputs = numActions;

	ModelConfig fullCriticConfig = criticConfig;
	fullCriticConfig.numInputs = obsSize;
	fullCriticConfig.numOutputs = 1;

	if (sharedHeadConfig.IsValid()) {

		ModelConfig fullSharedHeadConfig = sharedHeadConfig;
		fullSharedHeadConfig.numInputs = obsSize;
		fullSharedHeadConfig.numOutputs = 0;

		RG_ASSERT(!sharedHeadConfig.addOutputLayer);

		fullPolicyConfig.numInputs = fullSharedHeadConfig.layerSizes.back();
		fullCriticConfig.numInputs = fullSharedHeadConfig.layerSizes.back();

		outModels.Add(new Model("shared_head", fullSharedHeadConfig, device));
	}

	outModels.Add(new Model("policy", fullPolicyConfig, device));

	if (makeCritic)
		outModels.Add(new Model("critic", fullCriticConfig, device));
}

torch::Tensor GGL::PPOLearner::InferPolicyProbsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks,
	float temperature, bool halfPrec) {

	actionMasks = actionMasks.to(torch::kBool);

	constexpr float ACTION_MIN_PROB = 1e-11f;
	constexpr float ACTION_DISABLED_LOGIT = -1e10f;

	if (models["shared_head"])
		obs = models["shared_head"]->Forward(obs, halfPrec);

	auto logits = models["policy"]->Forward(obs, halfPrec) / temperature;

	auto result = torch::softmax(logits + ACTION_DISABLED_LOGIT * actionMasks.logical_not(), -1);
	return result.view({ -1, models["policy"]->config.numOutputs }).clamp(ACTION_MIN_PROB, 1);
}

void GGL::PPOLearner::InferActionsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks, 
	bool deterministic, float temperature, bool halfPrec,
	torch::Tensor* outActions, torch::Tensor* outLogProbs) {

	auto probs = InferPolicyProbsFromModels(models, obs, actionMasks, temperature, halfPrec);

	if (deterministic) {
		auto action = probs.argmax(1);
		if (outActions)
			*outActions = action.flatten();
	} else {
		auto action = torch::multinomial(probs, 1, true);
		auto logProb = torch::log(probs).gather(-1, action);
		if (outActions)
			*outActions = action.flatten();

		if (outLogProbs)
			*outLogProbs = logProb.flatten();
	}
}

void GGL::PPOLearner::InferActions(torch::Tensor obs, torch::Tensor actionMasks, torch::Tensor* outActions, torch::Tensor* outLogProbs, ModelSet* models) {
	InferActionsFromModels(models ? *models : this->models, obs, actionMasks, config.deterministic, config.policyTemperature, config.useHalfPrecision, outActions, outLogProbs);
}

torch::Tensor GGL::PPOLearner::InferCriticFromModels(ModelSet& targetModels, torch::Tensor obs, bool halfPrec) {
	if (targetModels["shared_head"])
		obs = targetModels["shared_head"]->Forward(obs, halfPrec);

	return targetModels["critic"]->Forward(obs, halfPrec).flatten();
}

torch::Tensor GGL::PPOLearner::InferCritic(torch::Tensor obs) {
	return InferCriticFromModels(models, obs, config.useHalfPrecision);
}

void GGL::PPOLearner::SyncPeerModels(size_t activePeerCount) {
	for (size_t i = 0; i < activePeerCount && i < peerModels.size(); i++) {
		auto* peerPolicy = peerModels[i]["policy"];
		if (!peerPolicy)
			continue;
		CopyModelSetParams(models, peerModels[i], peerPolicy->device, true);
	}
}

void GGL::PPOLearner::ReducePeerGradients(size_t activePeerCount) {
	RG_NO_GRAD;
	for (size_t p = 0; p < activePeerCount && p < peerModels.size(); p++) {
		for (auto& kv : models.map) {
			Model* mainModel = kv.second;
			Model* peerModel = peerModels[p][kv.first];
			if (!mainModel || !peerModel)
				continue;

			auto mainParams = mainModel->parameters();
			auto peerParams = peerModel->parameters();
			for (size_t i = 0; i < mainParams.size(); i++) {
				if (!peerParams[i].grad().defined())
					continue;
				auto gradOnMain = peerParams[i].grad().to(device);
				if (mainParams[i].grad().defined())
					mainParams[i].mutable_grad().add_(gradOnMain);
				else
					mainParams[i].mutable_grad() = gradOnMain.clone();
				peerParams[i].mutable_grad().zero_();
			}
		}
	}
}

torch::Tensor ComputeEntropy(torch::Tensor probs, torch::Tensor actionMasks, bool maskEntropy) {
	// Compute log probs and entropy
	auto entropy = -(probs.log() * probs).sum(-1);

	if (maskEntropy) {
		// Account for action masking in entropy
		// We will effectively narrow the entropy to the scope of the valid actions
		// This way states with more masked actions don't just have inherently lower entropy
		entropy /= actionMasks.to(torch::kFloat32).sum(-1).log();
	} else {
		entropy /= logf(actionMasks.size(-1));
	}

	return entropy.mean();
}

void GGL::PPOLearner::Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	MutAvgTracker
		avgEntropy,
		avgDivergence,
		avgPolicyLoss,
		avgRelEntropyLoss,
		avgCriticLoss,
		avgGuidingLoss,
		avgRatio,
		avgClip;

	// Save parameters first
	auto policyBefore = models["policy"]->CopyParams();
	auto criticBefore = models["critic"]->CopyParams();

	bool trainPolicy = config.policyLR != 0;
	bool trainCritic = config.criticLR != 0;
	bool trainSharedHead = models["shared_head"] && (trainPolicy || trainCritic);

	for (int epoch = 0; epoch < config.epochs; epoch++) {

		// Get randomly-ordered timesteps for PPO
		auto batches = experience.GetAllBatchesShuffled(config.batchSize, config.overbatching);

		for (auto& batch : batches) {
			auto batchActs = batch.actions;
			auto batchOldProbs = batch.logProbs;
			auto batchObs = batch.states;
			auto batchActionMasks = batch.actionMasks;
			auto batchTargetValues = batch.targetValues;
			auto batchAdvantages = batch.advantages;

			auto fnRunMinibatchOn = [&](ModelSet& targetModels, ModelSet* targetGuidingModels, torch::Device targetDevice, int start, int stop) {
				auto mseLoss = torch::nn::MSELoss();
				float batchSizeRatio = (stop - start) / (float)config.batchSize;

				// Send everything to the target device and enforce correct shapes
				auto acts = batchActs.slice(0, start, stop).to(targetDevice, true, true);
				auto obs = batchObs.slice(0, start, stop).to(targetDevice, true, true);
				auto actionMasks = batchActionMasks.slice(0, start, stop).to(targetDevice, true, true);
				
				auto advantages = batchAdvantages.slice(0, start, stop).to(targetDevice, true, true);
				auto oldProbs = batchOldProbs.slice(0, start, stop).to(targetDevice, true, true);
				auto targetValues = batchTargetValues.slice(0, start, stop).to(targetDevice, true, true);

				torch::Tensor probs, logProbs, entropy, ratio, clipped, policyLoss, ppoLoss;
				if (trainPolicy) {

					// Get policy log probs and entropy
					float curEntropy;
					{
						probs = InferPolicyProbsFromModels(targetModels, obs, actionMasks, config.policyTemperature, false);
						logProbs = probs.log().gather(-1, acts.unsqueeze(-1));
						entropy = ComputeEntropy(probs, actionMasks, config.maskEntropy);
						curEntropy = entropy.detach().cpu().item<float>();
						avgEntropy += curEntropy;
					}

					logProbs = logProbs.view_as(oldProbs);

					// Compute PPO loss
					ratio = exp(logProbs - oldProbs);
					avgRatio += ratio.mean().detach().cpu().item<float>();
					clipped = clamp(
						ratio, 1 - config.clipRange, 1 + config.clipRange
					);

					// Compute policy loss
					policyLoss = -min(
						ratio * advantages, clipped * advantages
					).mean();
					float curPolicyLoss = policyLoss.detach().cpu().item<float>();
					avgPolicyLoss += curPolicyLoss;

					avgRelEntropyLoss += (curEntropy * config.entropyScale) / curPolicyLoss;

					ppoLoss = (policyLoss - entropy * config.entropyScale) * batchSizeRatio;

					if (config.useGuidingPolicy && targetGuidingModels) {
						torch::Tensor guidingProbs;
						{
							RG_NO_GRAD;
							guidingProbs = InferPolicyProbsFromModels(*targetGuidingModels, obs, actionMasks, config.policyTemperature, config.useHalfPrecision);
						}

						auto guidingLoss = (guidingProbs - probs).abs().mean();
						avgGuidingLoss.Add(guidingLoss.detach().cpu().item<float>());
						guidingLoss = guidingLoss * config.guidingStrength;
						ppoLoss = ppoLoss + guidingLoss;
					}
				}

				torch::Tensor criticLoss;
				if (trainCritic) {
					auto vals = InferCriticFromModels(targetModels, obs, config.useHalfPrecision);

					// Compute value loss
					vals = vals.view_as(targetValues);
					criticLoss = mseLoss(vals, targetValues) * batchSizeRatio;
					avgCriticLoss += criticLoss.detach().cpu().item<float>();
				}

				if (trainPolicy) {
					// Compute KL divergence & clip fraction using SB3 method for reporting;
					{
						RG_NO_GRAD;

						auto logRatio = logProbs - oldProbs;
						auto klTensor = (exp(logRatio) - 1) - logRatio;
						avgDivergence += klTensor.mean().detach().cpu().item<float>();

						auto clipFraction = mean((abs(ratio - 1) > config.clipRange).to(kFloat));
						avgClip += clipFraction.cpu().item<float>();
					}
				}

				if (trainPolicy && trainCritic) {
					auto combinedLoss = ppoLoss + criticLoss;
					combinedLoss.backward();
				} else {
					if (trainPolicy)
						ppoLoss.backward();
					if (trainCritic)
						criticLoss.backward();
				}
			};

			if (device.is_cpu()) {
				// Just run one minibatch
				fnRunMinibatchOn(models, config.useGuidingPolicy ? &guidingPolicyModels : nullptr, device, 0, config.batchSize);
			} else if (peerModels.empty() || config.batchSize <= config.miniBatchSize) {
				for (int mbs = 0; mbs < config.batchSize; mbs += config.miniBatchSize) {
					int start = mbs;
					int stop = start + config.miniBatchSize;
					fnRunMinibatchOn(models, config.useGuidingPolicy ? &guidingPolicyModels : nullptr, device, start, stop);
				}
			} else {
				const size_t numMinibatches = static_cast<size_t>(config.batchSize / config.miniBatchSize);
				const size_t totalWorkers = std::min<size_t>(1 + peerModels.size(), numMinibatches);
				const size_t activePeers = totalWorkers - 1;

				SyncPeerModels(activePeers);

				std::vector<std::thread> workers;
				std::vector<std::exception_ptr> workerErrors(activePeers);
				workers.reserve(activePeers);

				auto runWorkerSlices = [&](size_t workerIdx, ModelSet& wModels, ModelSet* wGuide, torch::Device wDevice) {
					for (size_t mb = workerIdx; mb < numMinibatches; mb += totalWorkers) {
						const int start = static_cast<int>(mb * config.miniBatchSize);
						const int stop = start + config.miniBatchSize;
						fnRunMinibatchOn(wModels, wGuide, wDevice, start, stop);
					}
				};

				for (size_t p = 0; p < activePeers; p++) {
					ModelSet* peerGuidePtr = (config.useGuidingPolicy && p < peerGuidingModels.size())
						? &peerGuidingModels[p]
						: nullptr;
					torch::Device peerDevice = peerModels[p]["policy"]->device;
					workers.emplace_back([&, p, peerGuidePtr, peerDevice]() {
						try {
#ifdef RG_CUDA_SUPPORT
							c10::cuda::CUDAGuard deviceGuard(peerDevice);
							auto workerStream = c10::cuda::getStreamFromPool(false, peerDevice.index());
							c10::cuda::CUDAStreamGuard streamGuard(workerStream);
#endif
							runWorkerSlices(p + 1, peerModels[p], peerGuidePtr, peerDevice);
#ifdef RG_CUDA_SUPPORT
							workerStream.synchronize();
#endif
						} catch (...) {
							workerErrors[p] = std::current_exception();
						}
					});
				}

				runWorkerSlices(0, models, config.useGuidingPolicy ? &guidingPolicyModels : nullptr, device);

				for (auto& w : workers)
					w.join();
				for (const auto& err : workerErrors) {
					if (err)
						std::rethrow_exception(err);
				}

				ReducePeerGradients(activePeers);
			}

			if (trainPolicy)
				nn::utils::clip_grad_norm_(models["policy"]->parameters(), 0.5f);
			if (trainCritic)
				nn::utils::clip_grad_norm_(models["critic"]->parameters(), 0.5f);

			if (trainSharedHead)
				nn::utils::clip_grad_norm_(models["shared_head"]->parameters(), 0.5f);

			models.StepOptims();
		}
	}

	// Compute magnitude of updates made to the policy and value estimator
	auto policyAfter = models["policy"]->CopyParams();
	auto criticAfter = models["critic"]->CopyParams();

	float policyUpdateMagnitude = (policyBefore - policyAfter).norm().item<float>();
	float criticUpdateMagnitude = (criticBefore - criticAfter).norm().item<float>();

	// Assemble and return report
	report["Policy Entropy"] = avgEntropy.Get();
	report["Mean KL Divergence"] = avgDivergence.Get();
	if (!isFirstIteration) {
		// These metrics give bad data on the first iteration, which will mess up graph scaling
		// So we'll just skip them for the first iteration
		report["Policy Loss"] = avgPolicyLoss.Get();
		report["Policy Relative Entropy Loss"] = avgRelEntropyLoss.Get();
		report["Critic Loss"] = avgCriticLoss.Get();

		if (config.useGuidingPolicy)
			report["Guiding Loss"] = avgGuidingLoss.Get();

		report["SB3 Clip Fraction"] = avgClip.Get();
		report["Policy Update Magnitude"] = policyUpdateMagnitude;
		report["Critic Update Magnitude"] = criticUpdateMagnitude;
	}
}

void GGL::PPOLearner::TransferLearn(
	ModelSet& oldModels,
	torch::Tensor newObs, torch::Tensor oldObs,
	torch::Tensor newActionMasks, torch::Tensor oldActionMasks,
	torch::Tensor actionMaps,
	Report& report,
	const TransferLearnConfig& tlConfig
) {

	torch::Tensor oldProbs;
	{ // No grad for old model inference
		RG_NO_GRAD;
		oldProbs = InferPolicyProbsFromModels(oldModels, oldObs, oldActionMasks, config.policyTemperature, config.useHalfPrecision);
		report["Old Policy Entropy"] = ComputeEntropy(oldProbs, oldActionMasks, config.maskEntropy).detach().cpu().item<float>();

		if (actionMaps.defined())
			oldProbs = oldProbs.gather(1, actionMaps);
	}

	for (auto& model : GetPolicyModels())
		model->SetOptimLR(tlConfig.lr);

	auto policyBefore = models["policy"]->CopyParams();
	
	for (int i = 0; i < tlConfig.epochs; i++) {
		torch::Tensor newProbs = InferPolicyProbsFromModels(models, newObs, newActionMasks, config.policyTemperature, false);

		// Non-summative KL div	loss
		torch::Tensor transferLearnLoss;
		if (tlConfig.useKLDiv) {
			transferLearnLoss = (oldProbs * torch::log(oldProbs / newProbs)).abs();
		} else {
			transferLearnLoss = (oldProbs - newProbs).abs();
		}
		transferLearnLoss = transferLearnLoss.pow(tlConfig.lossExponent);
		transferLearnLoss = transferLearnLoss.mean();
		transferLearnLoss *= tlConfig.lossScale;

		if (i == 0) {
			RG_NO_GRAD;
			torch::Tensor matchingActionsMask = (newProbs.detach().argmax(-1) == oldProbs.detach().argmax(-1));
			report["Transfer Learn Accuracy"] = matchingActionsMask.to(torch::kFloat).mean().cpu().item<float>();
			report["Transfer Learn Loss"] = transferLearnLoss.detach().cpu().item<float>();

			report["Policy Entropy"] = ComputeEntropy(newProbs, newActionMasks, config.maskEntropy).detach().cpu().item<float>();
		}

		transferLearnLoss.backward();

		models.StepOptims();
	}

	auto policyAfter = models["policy"]->CopyParams();
	report["Policy Update Magnitude"] = (policyBefore - policyAfter).norm().item<float>();
}

void GGL::PPOLearner::SaveTo(std::filesystem::path folderPath) {
	models.Save(folderPath);
}

void GGL::PPOLearner::LoadFrom(std::filesystem::path folderPath)  {
	if (!std::filesystem::is_directory(folderPath))
		RG_ERR_CLOSE("PPOLearner:LoadFrom(): Path " << folderPath << " is not a valid directory");

	models.Load(folderPath, true, true);

	SetLearningRates(config.policyLR, config.criticLR);
}

void GGL::PPOLearner::SetLearningRates(float policyLR, float criticLR) {
	config.policyLR = policyLR;
	config.criticLR = criticLR;

	models["policy"]->SetOptimLR(policyLR);
	models["critic"]->SetOptimLR(criticLR);

	if (models["shared_head"])
		models["shared_head"]->SetOptimLR(RS_MIN(policyLR, criticLR));

	RG_LOG("PPOLearner: " << RS_STR(std::scientific << "Set learning rate to [" << policyLR << ", " << criticLR << "]"));
}

GGL::ModelSet GGL::PPOLearner::GetPolicyModels() {
	ModelSet result = {};
	for (Model* model : models) {
		if (model->modelName == "critic")
			continue;
		
		result.Add(model);
	}
	return result;
}