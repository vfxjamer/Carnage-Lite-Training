#include "PPOLearner.h"
#include "../Util/CPUKernels.h"
#ifdef RG_CUDA_KERNELS
#include "../Util/GigaLearnKernels.h"
#endif
#include <RLGymCPP/ThreadPool.h>

#include <torch/nn/utils/convert_parameters.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/api/include/torch/serialize.h>
#include <public/GigaLearnCPP/Util/AvgTracker.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <optional>
#include <random>
#include <thread>
#ifdef RG_CUDA_SUPPORT
#include <cuda_runtime_api.h>
#include <torch/cuda.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <ATen/ops/_amp_update_scale.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_sub.h>
#endif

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
				dstParams[i].copy_(srcParams[i], /*non_blocking=*/true);
				if (clearDstGrads && dstParams[i].grad().defined())
					dstParams[i].mutable_grad().zero_();
			}
		}
	}

	torch::Tensor ComputeEntropyFromLogProbs(const torch::Tensor& probs, const torch::Tensor& logProbsAll, const torch::Tensor& boolActionMasks, bool maskEntropy) {
		auto entropy = -(logProbsAll * probs).sum(-1);
		if (maskEntropy) {
			auto validCounts = boolActionMasks.to(torch::kFloat32).sum(-1);
			auto safeDenom = validCounts.clamp_min(2.0f).log();
			entropy = (entropy / safeDenom) * (validCounts > 1.0f).to(torch::kFloat32);
		} else {
			entropy /= logf((float)std::max<int64_t>(2, boolActionMasks.size(-1)));
		}
		return entropy.mean();
	}

	struct FusedCPUPPOPolicyHead : public torch::autograd::Function<FusedCPUPPOPolicyHead> {
		static torch::Tensor forward(
			torch::autograd::AutogradContext* ctx,
			torch::Tensor logits,
			torch::Tensor actionMasks,
			torch::Tensor acts,
			torch::Tensor oldProbs,
			torch::Tensor advantages,
			torch::Tensor statsOut,
			double policyTemp,
			double entropyScale,
			double clipRange,
			double batchSizeRatio,
			bool maskEntropy
		) {
			torch::Tensor logitsC = logits.contiguous();
			const int64_t M = logitsC.size(0);
			const int64_t A = logitsC.size(1);
			torch::Tensor dLogits = torch::empty_like(logitsC);

			const float* logitsPtr = logitsC.const_data_ptr<float>();
			const uint8_t* maskPtr = actionMasks.const_data_ptr<uint8_t>();
			const int64_t* actPtr  = acts.const_data_ptr<int64_t>();
			const float* oldLpPtr  = oldProbs.const_data_ptr<float>();
			const float* advPtr    = advantages.const_data_ptr<float>();
			float* dLogitsPtr      = dLogits.data_ptr<float>();

			const float invTemp = 1.0f / (float)policyTemp;
			const float invM = 1.0f / (float)M;
			const float wOverM = (float)batchSizeRatio * invM;
			const float entScale = (float)entropyScale;
			const float clipR = (float)clipRange;
			const float clipLow = 1.0f - clipR;
			const float clipHigh = 1.0f + clipR;
			const float fullLogA = std::log((float)std::max<int64_t>(2, A));
			constexpr float ACTION_MIN_PROB = 1e-11f;
			constexpr float ACTION_DISABLED_LOGIT = -1e10f;
			const float minProbLog = std::log(ACTION_MIN_PROB);
			const float minProbEnt = -ACTION_MIN_PROB * minProbLog;

			constexpr int64_t CHUNK_ROWS = 256;
			const int numChunks = (int)((M + CHUNK_ROWS - 1) / CHUNK_ROWS);
			std::vector<std::array<double, 4>> chunkStats((size_t)numChunks, { 0.0, 0.0, 0.0, 0.0 });

			auto processChunk = [&](int chunkIdx) {
				const int64_t rowStart = (int64_t)chunkIdx * CHUNK_ROWS;
				const int64_t rowEnd = std::min<int64_t>(M, rowStart + CHUNK_ROWS);

				thread_local std::vector<float> tlS, tlP, tlLp, tlGp;
				tlS.resize((size_t)A);
				tlP.resize((size_t)A);
				tlLp.resize((size_t)A);
				tlGp.resize((size_t)A);
				float* sBuf = tlS.data();
				float* pBuf = tlP.data();
				float* lpBuf = tlLp.data();
				float* gpBuf = tlGp.data();

				double locEnt = 0.0, locPol = 0.0, locKL = 0.0, locClip = 0.0;

				for (int64_t i = rowStart; i < rowEnd; i++) {
					const float* rLogits = logitsPtr + i * A;
					const uint8_t* rMask = maskPtr + i * A;
					float* rDLogits = dLogitsPtr + i * A;
					const int64_t actIdx = actPtr[i];

					float maxLogit = -1e30f;
					int64_t enabledCount = 0;
					for (int64_t a = 0; a < A; a++) {
						float s = rLogits[a] * invTemp;
						if (rMask[a]) {
							sBuf[a] = s;
							if (s > maxLogit)
								maxLogit = s;
							enabledCount++;
						} else {
							sBuf[a] = ACTION_DISABLED_LOGIT;
						}
					}

					if (enabledCount == 0) {
						for (int64_t a = 0; a < A; a++) {
							if (sBuf[a] > maxLogit)
								maxLogit = sBuf[a];
						}
					}

					float sumExp = 0.0f;
					if (enabledCount > 0) {
#if defined(__AVX2__)
						alignas(32) float tmpIn[8], tmpOut[8];
						int64_t a = 0;
						for (; a + 8 <= A; a += 8) {
							uint64_t m8;
							std::memcpy(&m8, rMask + a, sizeof(m8));
							if (m8 == 0) {
								std::memset(sBuf + a, 0, 8 * sizeof(float));
								continue;
							}
							for (int k = 0; k < 8; k++)
								tmpIn[k] = rMask[a + k] ? (sBuf[a + k] - maxLogit) : -88.0f;
							__m256 e = GGL::CPUKernels::FastExpAVX2(_mm256_load_ps(tmpIn));
							_mm256_store_ps(tmpOut, e);
							for (int k = 0; k < 8; k++) {
								if (rMask[a + k]) {
									sBuf[a + k] = tmpOut[k];
									sumExp += tmpOut[k];
								} else {
									sBuf[a + k] = 0.0f;
								}
							}
						}
						for (; a < A; a++) {
							if (rMask[a]) {
								float ev = std::exp(sBuf[a] - maxLogit);
								sBuf[a] = ev;
								sumExp += ev;
							} else {
								sBuf[a] = 0.0f;
							}
						}
#else
						for (int64_t a = 0; a < A; a++) {
							if (rMask[a]) {
								float ev = std::exp(sBuf[a] - maxLogit);
								sBuf[a] = ev;
								sumExp += ev;
							} else {
								sBuf[a] = 0.0f;
							}
						}
#endif
					} else {
						for (int64_t a = 0; a < A; a++) {
							float ev = std::exp(sBuf[a] - maxLogit);
							sBuf[a] = ev;
							sumExp += ev;
						}
					}

					const float invSum = 1.0f / sumExp;
					float rawEntropy = (enabledCount > 0) ? ((float)(A - enabledCount) * minProbEnt) : 0.0f;

					for (int64_t a = 0; a < A; a++) {
						if (enabledCount > 0 && !rMask[a]) {
							pBuf[a] = ACTION_MIN_PROB;
							lpBuf[a] = minProbLog;
							gpBuf[a] = 0.0f;
						} else {
							float rawS = sBuf[a] * invSum;
							sBuf[a] = rawS;
							if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
								float lp = std::log(rawS);
								pBuf[a] = rawS;
								lpBuf[a] = lp;
								rawEntropy -= rawS * lp;
								gpBuf[a] = 1.0f;
							} else if (rawS < ACTION_MIN_PROB) {
								pBuf[a] = ACTION_MIN_PROB;
								lpBuf[a] = minProbLog;
								rawEntropy += minProbEnt;
								gpBuf[a] = 0.0f;
							} else {
								pBuf[a] = 1.0f;
								lpBuf[a] = 0.0f;
								gpBuf[a] = 0.0f;
							}
						}
					}

					const bool zeroMaskedEnt = (maskEntropy && enabledCount <= 1);
					const float denom = maskEntropy ? (zeroMaskedEnt ? 1.0f : std::log((float)enabledCount)) : fullLogA;
					const float ent_i = zeroMaskedEnt ? 0.0f : (rawEntropy / denom);

					const float lpAct = lpBuf[actIdx];
					constexpr float kLogRatioClip = 20.0f;
					const float rawLogRatio = lpAct - oldLpPtr[i];
					const float logRatio = std::clamp(rawLogRatio, -kLogRatioClip, kLogRatioClip);
					const bool notLogClamped = (rawLogRatio > -kLogRatioClip && rawLogRatio < kLogRatioClip);
					const float ratio = std::exp(logRatio);
					const float adv = advPtr[i];
					const float clippedRatio = (ratio < clipLow) ? clipLow : ((ratio > clipHigh) ? clipHigh : ratio);
					const float surr1 = ratio * adv;
					const float surr2 = clippedRatio * adv;
					const float polObj = (surr1 < surr2) ? surr1 : surr2;

					locEnt += (double)ent_i;
					locPol += (double)(-polObj);
					locKL += (double)((ratio - 1.0f) - logRatio);
					locClip += (std::abs(ratio - 1.0f) > clipR) ? 1.0 : 0.0;

					if (enabledCount == 0) {
						std::memset(rDLogits, 0, (size_t)A * sizeof(float));
					} else {
						const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
						const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
						const float gradLpAct = (useSurr1 && notLogClamped) ? (-wOverM * adv * ratio) : 0.0f;

						float dot = 0.0f;
						for (int64_t a = 0; a < A; a++) {
							if (!rMask[a]) {
								gpBuf[a] = 0.0f;
								continue;
							}
							const float cm = gpBuf[a];
							const float sA = sBuf[a];
							float wg = sA * (cm * entCoeff * (lpBuf[a] + 1.0f));
							if (a == actIdx)
								wg += cm * gradLpAct;
							gpBuf[a] = wg;
							dot += wg;
						}

						int64_t a = 0;
#if defined(__AVX2__)
						const __m256 vDot = _mm256_set1_ps(dot);
						const __m256 vInvT = _mm256_set1_ps(invTemp);
						for (; a + 8 <= A; a += 8) {
							__m256 vs = _mm256_loadu_ps(sBuf + a);
							__m256 vwg = _mm256_loadu_ps(gpBuf + a);
							_mm256_storeu_ps(rDLogits + a, _mm256_mul_ps(vInvT, _mm256_fnmadd_ps(vs, vDot, vwg)));
						}
#endif
						for (; a < A; a++)
							rDLogits[a] = invTemp * (gpBuf[a] - sBuf[a] * dot);
					}
				}

				chunkStats[chunkIdx][0] = locEnt;
				chunkStats[chunkIdx][1] = locPol;
				chunkStats[chunkIdx][2] = locKL;
				chunkStats[chunkIdx][3] = locClip;
			};

			if (numChunks > 1)
				RLGC::g_ThreadPool.StartBatchedJobsRange(0, numChunks, processChunk, false);
			else
				processChunk(0);

			double totalEnt = 0.0, totalPol = 0.0, totalKL = 0.0, totalClip = 0.0;
			for (int c = 0; c < numChunks; c++) {
				totalEnt += chunkStats[c][0];
				totalPol += chunkStats[c][1];
				totalKL += chunkStats[c][2];
				totalClip += chunkStats[c][3];
			}

			float* stPtr = statsOut.data_ptr<float>();
			stPtr[0] = (float)(totalEnt * invM);
			stPtr[1] = (float)(totalPol * invM);
			stPtr[2] = (float)(totalKL * invM);
			stPtr[3] = (float)(totalClip * invM);

			ctx->save_for_backward({ dLogits });
			const float ppoLossVal = (stPtr[1] - stPtr[0] * entScale) * (float)batchSizeRatio;
			return torch::scalar_tensor(ppoLossVal, logits.options());
		}

		static torch::autograd::variable_list backward(
			torch::autograd::AutogradContext* ctx,
			torch::autograd::variable_list grad_outputs
		) {
			torch::Tensor dLogits = ctx->get_saved_variables()[0];
			float go = grad_outputs[0].item<float>();
			if (go != 1.0f)
				dLogits = dLogits * go;
			return { dLogits, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} };
		}
	};

#ifdef RG_CUDA_KERNELS
	struct FusedCUDAPPOPolicyHead : public torch::autograd::Function<FusedCUDAPPOPolicyHead> {
		static torch::Tensor forward(
			torch::autograd::AutogradContext* ctx,
			torch::Tensor logits,
			torch::Tensor actionMasks,
			torch::Tensor acts,
			torch::Tensor oldProbs,
			torch::Tensor advantages,
			torch::Tensor mbStatsOut,
			torch::Tensor invTempTensor,
			torch::Tensor entScaleTensor,
			torch::Tensor gradScaleTensor,
			double clipRange,
			double batchSizeRatio,
			bool maskEntropy
		) {
			torch::Tensor logitsC = logits.contiguous();
			const int64_t M = logitsC.size(0);
			const int64_t A = logitsC.size(1);
			torch::Tensor dLogits = torch::empty_like(logitsC);
			torch::Tensor ppoLossOut = torch::empty({}, logitsC.options());
			const float* gradScalePtr = (gradScaleTensor.defined() && gradScaleTensor.numel() > 0)
				? gradScaleTensor.const_data_ptr<float>()
				: nullptr;

			auto stream = c10::cuda::getCurrentCUDAStream(logitsC.device().index());
			GGL::CUDAKernels::LaunchFusedPPOPolicyHead(
				logitsC.const_data_ptr<float>(),
				actionMasks.const_data_ptr<uint8_t>(),
				acts.const_data_ptr<int64_t>(),
				oldProbs.const_data_ptr<float>(),
				advantages.const_data_ptr<float>(),
				dLogits.data_ptr<float>(),
				ppoLossOut.data_ptr<float>(),
				mbStatsOut.data_ptr<float>(),
				M, A,
				invTempTensor.const_data_ptr<float>(),
				entScaleTensor.const_data_ptr<float>(),
				static_cast<float>(clipRange),
				static_cast<float>(batchSizeRatio),
				maskEntropy,
				stream.stream(),
				gradScalePtr
			);

			ctx->save_for_backward({ dLogits });
			ctx->saved_data["preScaled"] = (gradScalePtr != nullptr);
			return ppoLossOut;
		}

		static torch::autograd::variable_list backward(
			torch::autograd::AutogradContext* ctx,
			torch::autograd::variable_list grad_outputs
		) {
			torch::Tensor dLogits = ctx->get_saved_variables()[0];
			const bool preScaled = ctx->saved_data["preScaled"].toBool();
			if (!preScaled) {
				torch::Tensor go = grad_outputs[0];
				if (go.defined()) {
					if (!go.is_contiguous())
						go = go.contiguous();
					auto stream = c10::cuda::getCurrentCUDAStream(dLogits.device().index());
					GGL::CUDAKernels::LaunchScaleByScalarPtr(
						dLogits.data_ptr<float>(),
						go.const_data_ptr<float>(),
						dLogits.numel(),
						stream.stream()
					);
				}
			}
			return { dLogits, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} };
		}
	};
#endif
}

GGL::PPOLearner::PPOLearner(int obsSize, int numActions, PPOLearnerConfig _config, Device _device) :
	config(_config), device(_device), obsSize(obsSize), numActions(numActions) {

	RG_ASSERT(obsSize > 0 && numActions > 0);
	RG_ASSERT(config.epochs > 0 && config.batchSize > 0);
	RG_ASSERT(config.policyTemperature > 0.0f && config.clipRange >= 0.0f);

	EnforceStrictFP32();

	if (config.useHalfPrecision) {
		if (!device.is_cuda()) {
			RG_LOG("PPOLearner: useHalfPrecision requested on CPU; keeping strict FP32.");
			config.useHalfPrecision = false;
		} else {
			RG_LOG("PPOLearner: Safe FP16 Mixed Precision (AMP) enabled (Linear GEMMs FP16 Tensor Cores; LayerNorm/Heads/GAE/MasterWeights/Adam FP32, GradScaler active).");
		}
	}

	if (config.miniBatchSize == 0)
		config.miniBatchSize = config.batchSize;

	if (config.batchSize % config.miniBatchSize != 0)
		RG_ERR_CLOSE("PPOLearner: config.batchSize (" << config.batchSize << ") must be a multiple of config.miniBatchSize (" << config.miniBatchSize << ")");

#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda())
		InitCUDAState();
#endif

	MakeModels(true, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, models, /*allocateOptim=*/true, config.useOrthogonalInit);
	policyModel_ = models["policy"];
	criticModel_ = models["critic"];
	sharedModel_ = models["shared_head"];
	SetLearningRates(config.policyLR, config.criticLR);

	policyParams_ = policyModel_->parameters();
	criticParams_ = criticModel_->parameters();
	if (sharedModel_)
		sharedParams_ = sharedModel_->parameters();
	policyGradsScratch_.reserve(policyParams_.size());
	criticGradsScratch_.reserve(criticParams_.size());
	sharedGradsScratch_.reserve(sharedParams_.size());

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
		MakeModels(false, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, guidingPolicyModels, /*allocateOptim=*/false, /*useOrthogonalInit=*/false);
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
			// Peer GPUs only run forward/backward; skipping Adam saves ~107 MB VRAM per peer.
			MakeModels(true, obsSize, numActions, config.sharedHead, config.policy, config.critic, peerDevice, peerSet, /*allocateOptim=*/false, /*useOrthogonalInit=*/false);
			{
				c10::cuda::CUDAGuard pGuard(peerDevice);
				peerSet["policy"]->SetOptimLR(config.policyLR);
				peerSet["critic"]->SetOptimLR(config.criticLR);
				if (peerSet["shared_head"])
					peerSet["shared_head"]->SetOptimLR(RS_MIN(config.policyLR, config.criticLR));
			}
			peerModels.push_back(std::move(peerSet));

			if (config.useGuidingPolicy) {
				ModelSet peerGuide = {};
				MakeModels(false, obsSize, numActions, config.sharedHead, config.policy, config.critic, peerDevice, peerGuide, /*allocateOptim=*/false, /*useOrthogonalInit=*/false);
				CopyModelSetParams(guidingPolicyModels, peerGuide, peerDevice, false);
				peerGuidingModels.push_back(std::move(peerGuide));
			}
		}

		if (!peerModels.empty()) {
			for (size_t p = 0; p < peerModels.size(); p++) {
				const int peerIdx = peerModels[p]["policy"]->device.index();
				int canAccess = 0;
				cudaError_t canErr1 = cudaDeviceCanAccessPeer(&canAccess, peerIdx, primaryIdx);
				if (canErr1 != cudaSuccess) {
					cudaGetLastError();
				} else if (canAccess) {
					c10::cuda::CUDAGuard pGuard(peerModels[p]["policy"]->device);
					cudaError_t err = cudaDeviceEnablePeerAccess(primaryIdx, 0);
					if (err != cudaSuccess) {
						cudaGetLastError();
						if (err != cudaErrorPeerAccessAlreadyEnabled)
							RG_LOG("PPOLearner: Peer access cuda:" << peerIdx << " -> cuda:" << primaryIdx << " unavailable (" << cudaGetErrorString(err) << ")");
					}
				}
				canAccess = 0;
				cudaError_t canErr2 = cudaDeviceCanAccessPeer(&canAccess, primaryIdx, peerIdx);
				if (canErr2 != cudaSuccess) {
					cudaGetLastError();
				} else if (canAccess) {
					c10::cuda::CUDAGuard mGuard(device);
					cudaError_t err = cudaDeviceEnablePeerAccess(peerIdx, 0);
					if (err != cudaSuccess) {
						cudaGetLastError();
						if (err != cudaErrorPeerAccessAlreadyEnabled)
							RG_LOG("PPOLearner: Peer access cuda:" << primaryIdx << " -> cuda:" << peerIdx << " unavailable (" << cudaGetErrorString(err) << ")");
					}
				}
			}
			RG_LOG("PPOLearner: Multi-GPU CUDA-Graph minibatch parallelism enabled across "
				<< (1 + peerModels.size()) << " CUDA devices");
		}
	}
#endif
}

GGL::PPOLearner::~PPOLearner() {
#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda()) {
		for (auto& pts : peerTrainStates) {
			if (pts.peerDevice.is_cuda()) {
				c10::cuda::CUDAGuard pGuard(pts.peerDevice);
				if (pts.copyStream) pts.copyStream->synchronize();
				if (pts.trainStream) pts.trainStream->synchronize();
				for (auto& slot : pts.slots) {
					if (slot.trainGraph) slot.trainGraph->reset();
					slot.trainGraph.reset();
				}
			}
		}
		peerTrainStates.clear();
		c10::cuda::CUDAGuard devGuard(device);
		cudaDeviceSynchronize();
		gaeGraphState.Reset();
		inferGraphs[0].reset();
		inferGraphs[1].reset();
		trainGraph.reset();
		optStepGraph.reset();
	}
#endif
	for (auto& peerSet : peerModels)
		peerSet.Free();
	for (auto& peerGuide : peerGuidingModels)
		peerGuide.Free();
	models.Free();
	guidingPolicyModels.Free();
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

void GGL::PPOLearner::RawClipGradNormCPU(const std::vector<torch::Tensor>& params, float maxNorm) {
	if (params.empty())
		return;
	double sumSq = 0.0;
	for (const auto& p : params) {
		const auto& g = p.grad();
		if (g.defined())
			sumSq += CPUKernels::ComputeGradNormSqAVX2(g.const_data_ptr<float>(), g.numel());
	}
	const float totalNorm = (float)std::sqrt(sumSq);
	if (totalNorm > maxNorm) {
		const float clipCoef = maxNorm / (totalNorm + 1e-6f);
		for (const auto& p : params) {
			const auto& g = p.grad();
			if (g.defined())
				CPUKernels::ScaleTensorAVX2(g.data_ptr<float>(), g.numel(), clipCoef);
		}
	}
}

void GGL::PPOLearner::GraphSafeClipGradNorm(const std::vector<torch::Tensor>& params, std::vector<torch::Tensor>& gradScratch, float maxNorm) {
	if (params.empty())
		return;
	RG_NO_GRAD;
	gradScratch.clear();
	for (const auto& p : params) {
		if (p.grad().defined())
			gradScratch.push_back(p.grad());
	}
	if (gradScratch.empty())
		return;

	const std::vector<torch::Tensor> norms = torch::_foreach_norm(gradScratch, 2);
	torch::Tensor totalNorm = torch::linalg_vector_norm(torch::stack(norms), 2);
	torch::Tensor clipCoef = torch::clamp_max(maxNorm / (totalNorm + 1e-6f), 1.0f);
	torch::_foreach_mul_(gradScratch, clipCoef);
}

void GGL::PPOLearner::MakeModels(
	bool makeCritic,
	int obsSize, int numActions,
	PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
	torch::Device device,
	ModelSet& outModels,
	bool allocateOptim,
	bool useOrthogonalInit) {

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

		outModels.Add(new Model("shared_head", fullSharedHeadConfig, device, allocateOptim, useOrthogonalInit, std::sqrt(2.0f)));
	}

	outModels.Add(new Model("policy", fullPolicyConfig, device, allocateOptim, useOrthogonalInit, 0.01f));

	if (makeCritic)
		outModels.Add(new Model("critic", fullCriticConfig, device, allocateOptim, useOrthogonalInit, 1.0f));
}

torch::Tensor GGL::PPOLearner::InferPolicyProbsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks,
	float temperature, bool halfPrec) {

	torch::Tensor boolMasks = actionMasks.to(torch::kBool);

	constexpr float ACTION_MIN_PROB = 1e-11f;
	constexpr float ACTION_DISABLED_LOGIT = -1e10f;

	if (models["shared_head"])
		obs = models["shared_head"]->Forward(obs, halfPrec);

	auto logits = models["policy"]->Forward(obs, halfPrec) / temperature;
	auto result = torch::softmax(logits.masked_fill(boolMasks.logical_not(), ACTION_DISABLED_LOGIT), -1);
	return result.view({ -1, models["policy"]->config.numOutputs }).clamp(ACTION_MIN_PROB, 1.0f);
}

void GGL::PPOLearner::InferActionsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks,
	bool deterministic, float temperature, bool halfPrec,
	torch::Tensor* outActions, torch::Tensor* outLogProbs) {

	// Fast zero-ATen-dispatch AVX2 PackedMLP path on CPU (used by render mode & CPU evals).
	if (obs.is_cpu() && actionMasks.is_cpu() && obs.dim() == 2 && actionMasks.dim() == 2
		&& obs.scalar_type() == torch::kFloat32 && actionMasks.scalar_type() == torch::kUInt8) {
		Model* sMod = models["shared_head"];
		Model* pMod = models["policy"];
		if (pMod) {
			const CPUKernels::PackedMLP* sMlp = sMod ? &sMod->GetOrBuildPackedMLP() : nullptr;
			const CPUKernels::PackedMLP& pMlp = pMod->GetOrBuildPackedMLP();
			if ((!sMlp || sMlp->valid) && pMlp.valid) {
				torch::Tensor obsC = obs.contiguous();
				torch::Tensor maskC = actionMasks.contiguous();
				const int N = (int)obsC.size(0);
				const int obsDim = (int)obsC.size(1);
				const int64_t A = maskC.size(1);
				const float invTemp = 1.0f / std::max(1e-4f, temperature);

				static thread_local std::vector<float> tlA, tlB, tlShared, tlRow;
				static thread_local std::mt19937_64 tlRng(std::random_device{}());
				tlRow.resize((size_t)A);

				const float* headIn = obsC.const_data_ptr<float>();
				int headDim = obsDim;
				if (sMlp) {
					int sOutD = 0;
					const float* sOut = CPUKernels::EvalPackedMLP(*sMlp, headIn, N, headDim, tlA, tlB, sOutD);
					tlShared.assign(sOut, sOut + (size_t)N * sOutD);
					headIn = tlShared.data();
					headDim = sOutD;
				}

				int pOutD = 0;
				const float* logitsPtr = CPUKernels::EvalPackedMLP(pMlp, headIn, N, headDim, tlA, tlB, pOutD);
				if (pOutD == (int)A) {
					torch::Tensor actOut = torch::empty({ N }, torch::kInt64);
					torch::Tensor lpOut = outLogProbs ? torch::empty({ N }, torch::kFloat32) : torch::Tensor();
					int64_t* aPtr = actOut.data_ptr<int64_t>();
					float* lPtr = outLogProbs ? lpOut.data_ptr<float>() : nullptr;
					const uint8_t* mPtr = maskC.const_data_ptr<uint8_t>();

					for (int i = 0; i < N; i++) {
						int64_t chosen = 0;
						float lp = 0.0f;
						CPUKernels::MaskedSoftmaxSampleRow(
							logitsPtr + (size_t)i * A, mPtr + (size_t)i * A, A,
							invTemp, deterministic, tlRow.data(), chosen, lp,
							deterministic ? 0ULL : tlRng()
						);
						aPtr[i] = chosen;
						if (lPtr) lPtr[i] = lp;
					}
					if (outActions) *outActions = actOut;
					if (outLogProbs) *outLogProbs = lpOut;
					return;
				}
			}
		}
	}

	auto probs = InferPolicyProbsFromModels(models, obs, actionMasks, temperature, halfPrec);
	auto validMasks = actionMasks.to(torch::kBool);
	auto hasAnyValid = validMasks.any(-1, /*keepdim=*/true);
	auto maskedProbs = torch::where(hasAnyValid, probs * validMasks.to(torch::kFloat32), probs);

	torch::Tensor action;
	if (deterministic) {
		action = maskedProbs.argmax(1);
	} else {
		// Graph-safe Exponential Race categorical sampling (avoids torch::multinomial GPU->CPU sync)
		auto expNoise = torch::empty_like(maskedProbs).exponential_(1.0f).clamp_min_(1e-12f);
		action = (maskedProbs / expNoise).argmax(-1);
	}
	if (outActions)
		*outActions = action.flatten();
	if (outLogProbs) {
		auto logProb = torch::log(probs).gather(-1, action.unsqueeze(-1));
		*outLogProbs = logProb.flatten();
	}
}

void GGL::PPOLearner::InferActions(torch::Tensor obs, torch::Tensor actionMasks, torch::Tensor* outActions, torch::Tensor* outLogProbs, ModelSet* models) {
	InferActionsFromModels(models ? *models : this->models, obs, actionMasks, config.deterministic, config.policyTemperature, false, outActions, outLogProbs);
}

torch::Tensor GGL::PPOLearner::InferCritic(torch::Tensor obs) {
	if (obs.is_cpu() && obs.dim() == 2 && obs.scalar_type() == torch::kFloat32) {
		torch::Tensor obsC = obs.contiguous();
		const int N = (int)obsC.size(0);
		const CPUKernels::PackedMLP* sMlp = sharedModel_ ? &sharedModel_->GetOrBuildPackedMLP() : nullptr;
		const CPUKernels::PackedMLP& cMlp = criticModel_->GetOrBuildPackedMLP();
		if ((!sMlp || sMlp->valid) && cMlp.valid) {
			torch::Tensor outVals = torch::empty({ N }, torch::kFloat32);
			const float* curIn = obsC.const_data_ptr<float>();
			int curDim = obsSize;
			if (sMlp) {
				int outD = 0;
				const float* sOut = CPUKernels::EvalPackedMLP(*sMlp, curIn, N, curDim, cpuScratchA_, cpuScratchB_, outD);
				cpuSharedOut_.assign(sOut, sOut + (size_t)N * outD);
				curIn = cpuSharedOut_.data();
				curDim = outD;
			}
			int cOutD = 0;
			const float* cOut = CPUKernels::EvalPackedMLP(cMlp, curIn, N, curDim, cpuScratchA_, cpuScratchB_, cOutD);
			std::memcpy(outVals.data_ptr<float>(), cOut, (size_t)N * sizeof(float));
			return outVals;
		}
	}
	const bool halfPrec = config.useHalfPrecision && obs.is_cuda();
	if (sharedModel_)
		obs = sharedModel_->Forward(obs, halfPrec);
	return criticModel_->Forward(obs, halfPrec).flatten();
}

void GGL::PPOLearner::InferRolloutStepCPU(
	const torch::Tensor& obs,
	const torch::Tensor& actionMasks,
	torch::Tensor& outActionsI64,
	int32_t* outActionsI32Ptr,
	torch::Tensor& outLogProbs,
	torch::Tensor& outValues,
	std::mt19937_64& rng
) {
	InferRolloutStepCPURaw(
		obs.const_data_ptr<float>(),
		actionMasks.const_data_ptr<uint8_t>(),
		outActionsI64.data_ptr<int64_t>(),
		outActionsI32Ptr,
		outLogProbs.data_ptr<float>(),
		outValues.data_ptr<float>(),
		obs.size(0),
		rng
	);
}

void GGL::PPOLearner::InferRolloutStepCPURaw(
	const float* obsPtr,
	const uint8_t* maskPtr,
	int64_t* actI64Ptr,
	int32_t* outActionsI32Ptr,
	float* logProbPtr,
	float* outValuesPtr,
	int64_t N,
	std::mt19937_64& rng
) {
	if (N <= 0)
		return;
	const int NInt = (int)N;
	const int64_t A = numActions;
	const float invTemp = 1.0f / config.policyTemperature;

	const CPUKernels::PackedMLP* sMlp = sharedModel_ ? &sharedModel_->GetOrBuildPackedMLP() : nullptr;
	const CPUKernels::PackedMLP& pMlp = policyModel_->GetOrBuildPackedMLP();
	const CPUKernels::PackedMLP& cMlp = criticModel_->GetOrBuildPackedMLP();

	if ((!sMlp || sMlp->valid) && pMlp.valid && cMlp.valid) {
		// Pre-draw random words sequentially so RNG stream is invariant across thread counts
		static thread_local std::vector<uint64_t> tlRandWords;
		tlRandWords.resize((size_t)N);
		if (!config.deterministic) {
			for (int64_t i = 0; i < N; i++)
				tlRandWords[i] = rng();
		}
		const uint64_t* randPtr = tlRandWords.data();

		const int numThreads = RLGC::g_ThreadPool.GetNumThreads();
		constexpr int64_t CHUNK_SIZE = 32;
		const int numChunks = (int)((N + CHUNK_SIZE - 1) / CHUNK_SIZE);
		if (numChunks >= 2 && numThreads > 1) {
			RLGC::g_ThreadPool.StartBatchedJobsRange(0, numChunks, [=](int cIdx) {
				const int64_t rowStart = (int64_t)cIdx * CHUNK_SIZE;
				const int64_t rowEnd = std::min<int64_t>(N, rowStart + CHUNK_SIZE);
				const int cN = (int)(rowEnd - rowStart);

				thread_local std::vector<float> tlA, tlB, tlShared, tlRow;
				tlRow.resize((size_t)A);
				float* rp = tlRow.data();

				const float* headIn = obsPtr + (size_t)rowStart * obsSize;
				int headDim = obsSize;
				if (sMlp) {
					int outD = 0;
					const float* sOut = CPUKernels::EvalPackedMLP(*sMlp, headIn, cN, headDim, tlA, tlB, outD);
					tlShared.assign(sOut, sOut + (size_t)cN * outD);
					headIn = tlShared.data();
					headDim = outD;
				}
				int pOutD = 0;
				const float* pOut = CPUKernels::EvalPackedMLP(pMlp, headIn, cN, headDim, tlA, tlB, pOutD);
				for (int r = 0; r < cN; r++) {
					const int64_t gIdx = rowStart + r;
					int64_t chosen = 0;
					float lp = 0.0f;
					CPUKernels::MaskedSoftmaxSampleRow(
						pOut + (size_t)r * A,
						maskPtr + (size_t)gIdx * A,
						A, invTemp, config.deterministic,
						rp, chosen, lp,
						config.deterministic ? 0ULL : randPtr[gIdx]
					);
					actI64Ptr[gIdx] = chosen;
					outActionsI32Ptr[gIdx] = (int32_t)chosen;
					logProbPtr[gIdx] = lp;
				}

				int cOutD = 0;
				const float* cOut = CPUKernels::EvalPackedMLP(cMlp, headIn, cN, headDim, tlA, tlB, cOutD);
				std::memcpy(outValuesPtr + rowStart, cOut, (size_t)cN * sizeof(float));
			}, false);
			return;
		}

		const float* headIn = obsPtr;
		int headDim = obsSize;
		if (sMlp) {
			int outD = 0;
			const float* sOut = CPUKernels::EvalPackedMLP(*sMlp, headIn, NInt, headDim, cpuScratchA_, cpuScratchB_, outD);
			cpuSharedOut_.assign(sOut, sOut + (size_t)NInt * outD);
			headIn = cpuSharedOut_.data();
			headDim = outD;
		}
		int pOutD = 0;
		const float* pOut = CPUKernels::EvalPackedMLP(pMlp, headIn, NInt, headDim, cpuScratchA_, cpuScratchB_, pOutD);
		cpuSoftmaxRow_.resize((size_t)A);
		float* rp = cpuSoftmaxRow_.data();
		for (int64_t i = 0; i < N; i++) {
			int64_t chosen = 0;
			float lp = 0.0f;
			CPUKernels::MaskedSoftmaxSampleRow(
				pOut + i * A, maskPtr + i * A, A,
				invTemp, config.deterministic, rp, chosen, lp,
				config.deterministic ? 0ULL : randPtr[i]
			);
			actI64Ptr[i] = chosen;
			outActionsI32Ptr[i] = (int32_t)chosen;
			logProbPtr[i] = lp;
		}

		int cOutD = 0;
		const float* cOut = CPUKernels::EvalPackedMLP(cMlp, headIn, NInt, headDim, cpuScratchA_, cpuScratchB_, cOutD);
		std::memcpy(outValuesPtr, cOut, (size_t)NInt * sizeof(float));
		return;
	}

	c10::InferenceMode inferGuard(true);
	torch::Tensor obsT = torch::from_blob(const_cast<float*>(obsPtr), { N, obsSize }, torch::kFloat32);
	torch::Tensor sharedOut;
	if (sharedModel_)
		sharedOut = sharedModel_->Forward(obsT, false);

	torch::Tensor policyIn = sharedOut.defined() ? sharedOut : obsT;
	torch::Tensor criticIn = sharedOut.defined() ? sharedOut : obsT;

	torch::Tensor logits = policyModel_->Forward(policyIn, false).contiguous();
	torch::Tensor values = criticModel_->Forward(criticIn, false).flatten().contiguous();
	std::memcpy(outValuesPtr, values.const_data_ptr<float>(), (size_t)N * sizeof(float));
	const float* lPtr = logits.const_data_ptr<float>();
	cpuLogits_.assign(lPtr, lPtr + (size_t)N * A);

	cpuSoftmaxRow_.resize((size_t)A);
	float* rp = cpuSoftmaxRow_.data();
	for (int64_t i = 0; i < N; i++) {
		int64_t chosen = 0;
		float lp = 0.0f;
		CPUKernels::MaskedSoftmaxSampleRow(
			cpuLogits_.data() + i * A, maskPtr + i * A, A,
			invTemp, config.deterministic, rp, chosen, lp,
			config.deterministic ? 0ULL : rng()
		);
		actI64Ptr[i] = chosen;
		outActionsI32Ptr[i] = (int32_t)chosen;
		logProbPtr[i] = lp;
	}
}

void GGL::PPOLearner::EnsureCPUMinibatchBuffers(int64_t miniBatchSize) {
	if (staticTrainObs.defined() && staticTrainObs.size(0) == miniBatchSize && staticTrainObs.device() == device)
		return;
	RG_NO_GRAD;
	auto f32Opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	auto i64Opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
	auto u8Opts  = torch::TensorOptions().dtype(torch::kUInt8).device(device);

	staticTrainObs         = torch::empty({ miniBatchSize, obsSize }, f32Opts);
	staticTrainActs        = torch::empty({ miniBatchSize }, i64Opts);
	staticTrainMasks       = torch::empty({ miniBatchSize, numActions }, u8Opts);
	staticTrainOldLogProbs = torch::empty({ miniBatchSize }, f32Opts);
	staticTrainAdvantages  = torch::empty({ miniBatchSize }, f32Opts);
	staticTrainTargetVals  = torch::empty({ miniBatchSize }, f32Opts);
}

#ifdef RG_CUDA_SUPPORT

void GGL::PPOLearner::InitCUDAState() {
	c10::cuda::CUDAGuard devGuard(device);
	h2dStream   = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, device.index()));
	inferStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(true, device.index()));
	d2hStream   = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, device.index()));
	trainStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, device.index()));

	inferMempool = at::cuda::graph_pool_handle();
	trainMempool = at::cuda::graph_pool_handle();
}

void GGL::PPOLearner::InvalidateGraphs() {
	if (!device.is_cuda())
		return;
	for (auto& pts : peerTrainStates) {
		if (pts.peerDevice.is_cuda()) {
			c10::cuda::CUDAGuard pGuard(pts.peerDevice);
			if (pts.copyStream) pts.copyStream->synchronize();
			if (pts.trainStream) pts.trainStream->synchronize();
			for (auto& slot : pts.slots) {
				if (slot.trainGraph) slot.trainGraph->reset();
				slot.captured = false;
				slot.copyLaunched = false;
				slot.computeLaunched = false;
			}
		}
		pts.capturedTrainPolicy = false;
		pts.capturedTrainCritic = false;
		pts.capturedTrainShared = false;
		pts.paramSyncBuilt = false;
		pts.paramStagePrimaryViews.clear();
		pts.paramStagePeerViews.clear();
		pts.syncSrcParams.clear();
		pts.syncDstParams.clear();
		pts.gradReduceBuilt = false;
		pts.gradStagePrimaryViews.clear();
		pts.gradStagePeerViews.clear();
		pts.primaryGradTargets.clear();
		pts.peerGradSources.clear();
	}
	c10::cuda::CUDAGuard devGuard(device);
	h2dStream->synchronize();
	inferStream->synchronize();
	d2hStream->synchronize();
	if (trainStream)
		trainStream->synchronize();
	gaeGraphState.Reset();
	if (inferGraphs[0]) inferGraphs[0]->reset();
	if (inferGraphs[1]) inferGraphs[1]->reset();
	if (trainGraph) trainGraph->reset();
	if (optStepGraph) optStepGraph->reset();
	inferGraphsCaptured[0] = false;
	inferGraphsCaptured[1] = false;
	trainGraphCaptured = false;
	optStepGraphCaptured = false;
	capturedTrainPolicy = false;
	capturedTrainCritic = false;
	capturedTrainShared = false;
	capturedExpBuf = nullptr;
}

void GGL::PPOLearner::InitRolloutPipeline(int group0Players, int group1Players, bool standardizeObs) {
	RG_NO_GRAD;
	c10::cuda::CUDAGuard devGuard(device);
	InvalidateGraphs();

	this->rolloutStandardizeObs = standardizeObs;
	auto f32Opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	auto u8Opts  = torch::TensorOptions().dtype(torch::kUInt8).device(device);
	auto i64Opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
	auto i32Opts = torch::TensorOptions().dtype(torch::kInt32).device(device);

	int groupSizes[2] = { group0Players, group1Players };
	int playerStarts[2] = { 0, group0Players };

	for (int g = 0; g < 2; g++) {
		int gp = groupSizes[g];
		auto& b = inferBufs[g];
		b.groupPlayers = gp;
		b.playerStart = playerStarts[g];

		if (gp <= 0)
			continue;

		if (standardizeObs) {
			gpuObsMeanStd[g] = torch::zeros({ 2, obsSize }, f32Opts);
			gpuObsMeanStd[g][1].fill_(1.0f);
			gpuObsMean[g] = gpuObsMeanStd[g][0].unsqueeze(0);
			gpuObsStd[g]  = gpuObsMeanStd[g][1].unsqueeze(0);
		}

		b.staticObs          = torch::zeros({ gp, obsSize }, f32Opts);
		b.staticNormObs      = standardizeObs ? torch::zeros({ gp, obsSize }, f32Opts) : torch::Tensor();
		b.staticActionMasks  = torch::ones({ gp, numActions }, u8Opts);
		b.staticUniformNoise = torch::empty({ gp, numActions }, f32Opts);
		b.staticActionsI64   = torch::zeros({ gp }, i64Opts);
		b.staticActionsI32   = torch::zeros({ gp }, i32Opts);
		b.staticLogProbs     = torch::zeros({ gp }, f32Opts);
		b.staticValues       = torch::zeros({ gp }, f32Opts);
		b.appliedInvTemp     = 1.0f / config.policyTemperature;
		b.gpuInvTemp         = torch::full({ 1 }, b.appliedInvTemp, f32Opts);
		b.gpuRngCounter      = torch::full({ 1 }, static_cast<int64_t>((g + 1) * 0x517cc1b7LL), i64Opts);
		b.oldStagingRew      = torch::empty({ gp }, f32Opts);
		b.oldStagingTerm     = torch::empty({ gp }, u8Opts);

		inferGraphs[g] = std::make_unique<at::cuda::CUDAGraph>();
		CaptureInferGraph(g);
	}
}

void GGL::PPOLearner::RunInferGraphBody(int groupIdx) {
	auto& b = inferBufs[groupIdx];
	torch::Tensor obsIn;
	if (rolloutStandardizeObs) {
		torch::sub_out(b.staticNormObs, b.staticObs, gpuObsMean[groupIdx]);
		b.staticNormObs.div_(gpuObsStd[groupIdx]);
		obsIn = b.staticNormObs;
	} else {
		obsIn = b.staticObs;
	}

	torch::Tensor sharedOut;
	if (sharedModel_)
		sharedOut = sharedModel_->Forward(obsIn, config.useHalfPrecision);

	torch::Tensor policyIn = sharedOut.defined() ? sharedOut : obsIn;
	torch::Tensor criticIn = sharedOut.defined() ? sharedOut : obsIn;

#ifdef RG_CUDA_KERNELS
	if (!config.deterministic && numActions <= 256) {
		torch::Tensor logits = policyModel_->Forward(policyIn, config.useHalfPrecision).contiguous();
		auto stream = c10::cuda::getCurrentCUDAStream(device.index());
		CUDAKernels::LaunchFusedRolloutSample(
			logits.const_data_ptr<float>(),
			b.staticActionMasks.const_data_ptr<uint8_t>(),
			b.staticActionsI64.data_ptr<int64_t>(),
			b.staticActionsI32.data_ptr<int32_t>(),
			b.staticLogProbs.data_ptr<float>(),
			reinterpret_cast<uint64_t*>(b.gpuRngCounter.data_ptr<int64_t>()),
			b.groupPlayers,
			numActions,
			b.gpuInvTemp.const_data_ptr<float>(),
			stream.stream()
		);
		auto values = criticModel_->Forward(criticIn, config.useHalfPrecision).flatten();
		b.staticValues.copy_(values);
		return;
	}
#endif

	torch::Tensor logits = policyModel_->Forward(policyIn, config.useHalfPrecision) * b.gpuInvTemp;
	auto validMasks = b.staticActionMasks.ne(0);
	auto hasAnyValid = validMasks.any(-1, /*keepdim=*/true);

	constexpr float ACTION_MIN_PROB = 1e-11f;
	constexpr float ACTION_DISABLED_LOGIT = -1e10f;
	auto maskedLogits = logits.masked_fill(validMasks.logical_not(), ACTION_DISABLED_LOGIT);
	auto probs = torch::softmax(maskedLogits, -1).clamp(ACTION_MIN_PROB, 1.0f);
	auto validProbs = torch::where(hasAnyValid, probs * validMasks.to(torch::kFloat32), probs);
	auto logProbsAll = probs.log();

	torch::Tensor actionsI64;
	if (config.deterministic) {
		actionsI64 = validProbs.argmax(-1);
	} else {
		// Exponential Race inside graph (3 fewer full-[gp, A] elementwise ops than Gumbel-Max)
		b.staticUniformNoise.exponential_(1.0f).clamp_min_(1e-12f);
		actionsI64 = validProbs.div(b.staticUniformNoise).argmax(-1);
	}

	auto logProbs = logProbsAll.gather(-1, actionsI64.unsqueeze(-1)).flatten();
	auto values = criticModel_->Forward(criticIn, config.useHalfPrecision).flatten();

	b.staticActionsI64.copy_(actionsI64);
	b.staticActionsI32.copy_(actionsI64.to(torch::kInt32));
	b.staticLogProbs.copy_(logProbs);
	b.staticValues.copy_(values);
}

void GGL::PPOLearner::CaptureInferGraph(int groupIdx) {
	c10::cuda::CUDAGuard devGuard(device);
	auto& b = inferBufs[groupIdx];
	if (b.groupPlayers <= 0)
		return;

	c10::cuda::CUDAEvent readyEv;
	readyEv.record(c10::cuda::getCurrentCUDAStream(device.index()));
	readyEv.block(*inferStream);

	c10::cuda::CUDAStreamGuard streamGuard(*inferStream);
	c10::InferenceMode inferGuard(true);

	b.staticObs.zero_();
	b.staticActionMasks.fill_(1);

	for (int w = 0; w < 3; w++)
		RunInferGraphBody(groupIdx);
	inferStream->synchronize();

#ifdef RG_CUDA_KERNELS
	const bool usesFusedSampler = (!config.deterministic && numActions <= 256);
#else
	const bool usesFusedSampler = false;
#endif
	if (!config.deterministic && !usesFusedSampler)
		inferGraphs[groupIdx]->register_generator_state(at::cuda::detail::getDefaultCUDAGenerator(device.index()));

	inferGraphs[groupIdx]->capture_begin(inferMempool, cudaStreamCaptureModeThreadLocal);
	RunInferGraphBody(groupIdx);
	inferGraphs[groupIdx]->capture_end();
	inferStream->synchronize();
	inferGraphsCaptured[groupIdx] = true;
}

void GGL::PPOLearner::UpdateObsNormStatsAsync(int groupIdx, const torch::Tensor& cpuMeanStd) {
	if (!rolloutStandardizeObs || inferBufs[groupIdx].groupPlayers <= 0)
		return;
	c10::cuda::CUDAGuard devGuard(device);
	c10::cuda::CUDAStreamGuard h2dGuard(*h2dStream);
	c10::InferenceMode inferGuard(true);
	inferCopyDoneEvents[groupIdx].block(*h2dStream);
	gpuObsMeanStd[groupIdx].copy_(cpuMeanStd, /*non_blocking=*/true);
	lastObsNormGroup_ = groupIdx;
}

void GGL::PPOLearner::SyncTrainToLastObsNorm(torch::Tensor& outMeanGPU, torch::Tensor& outStdGPU) const {
	outMeanGPU = gpuObsMean[lastObsNormGroup_];
	outStdGPU  = gpuObsStd[lastObsNormGroup_];
}

void GGL::PPOLearner::LaunchGroupInferAsync(
	int groupIdx,
	int64_t stepIdx,
	const torch::Tensor& cpuObs,
	const torch::Tensor& cpuMasks,
	torch::Tensor& cpuActionsOut,
	ExperienceBuffer& expBuf,
	ModelSet* oldVersionModels,
	const torch::Tensor& groupOldMask,
	const torch::Tensor& groupNewLocalIdx,
	int64_t dstPlayerOffset
) {
	auto& b = inferBufs[groupIdx];
	if (b.groupPlayers <= 0)
		return;

	c10::cuda::CUDAGuard devGuard(device);
	if (!inferGraphsCaptured[groupIdx])
		CaptureInferGraph(groupIdx);

	{
		c10::cuda::CUDAStreamGuard h2dGuard(*h2dStream);
		c10::InferenceMode inferGuard(true);
		inferCopyDoneEvents[groupIdx].block(*h2dStream);
		const float desiredInvTemp = 1.0f / config.policyTemperature;
		if (b.appliedInvTemp != desiredInvTemp) {
			b.gpuInvTemp.fill_(desiredInvTemp);
			b.appliedInvTemp = desiredInvTemp;
		}
		b.staticObs.copy_(cpuObs, /*non_blocking=*/true);
		b.staticActionMasks.copy_(cpuMasks, /*non_blocking=*/true);
		h2dDoneEvents[groupIdx].record(*h2dStream);
	}

	{
		c10::cuda::CUDAStreamGuard inferStreamGuard(*inferStream);
		c10::InferenceMode inferGuard(true);
		h2dDoneEvents[groupIdx].block(*inferStream);

		inferGraphs[groupIdx]->replay();

		torch::Tensor obsSrc = rolloutStandardizeObs ? b.staticNormObs : b.staticObs;

		if (!oldVersionModels) {
			inferComputeDoneEvents[groupIdx].record(*inferStream);

			expBuf.active.groupStates[stepIdx][groupIdx].copy_(obsSrc);
			expBuf.active.groupMasks[stepIdx][groupIdx].copy_(b.staticActionMasks);
			expBuf.active.groupActions[stepIdx][groupIdx].copy_(b.staticActionsI64);
			expBuf.active.groupLogProbs[stepIdx][groupIdx].copy_(b.staticLogProbs);
			expBuf.active.groupValues[stepIdx][groupIdx].copy_(b.staticValues);
		} else {
			torch::Tensor tOldActions;
			InferActionsFromModels(
				*oldVersionModels, obsSrc, b.staticActionMasks,
				config.deterministic, config.policyTemperature, config.useHalfPrecision, &tOldActions, nullptr
			);
			torch::Tensor mergedI32 = torch::where(groupOldMask, tOldActions.to(torch::kInt32), b.staticActionsI32);
			b.staticActionsI32.copy_(mergedI32);
			inferComputeDoneEvents[groupIdx].record(*inferStream);

			const int64_t nKeep = groupNewLocalIdx.numel();
			if (nKeep > 0) {
				const int64_t pEnd = dstPlayerOffset + nKeep;
				expBuf.active.states[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(obsSrc.index_select(0, groupNewLocalIdx));
				expBuf.active.actionMasks[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.staticActionMasks.index_select(0, groupNewLocalIdx));
				expBuf.active.actions[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.staticActionsI64.index_select(0, groupNewLocalIdx));
				expBuf.active.logProbs[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.staticLogProbs.index_select(0, groupNewLocalIdx));
				expBuf.active.values[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.staticValues.index_select(0, groupNewLocalIdx));
			}
		}

		inferCopyDoneEvents[groupIdx].record(*inferStream);
	}

	{
		c10::cuda::CUDAStreamGuard d2hGuard(*d2hStream);
		c10::InferenceMode inferGuard(true);
		inferComputeDoneEvents[groupIdx].block(*d2hStream);
		cpuActionsOut.copy_(b.staticActionsI32, /*non_blocking=*/true);
		d2hDoneEvents[groupIdx].record(*d2hStream);
	}
}

void GGL::PPOLearner::UploadGroupRewardsTerminalsAsync(
	int groupIdx,
	int64_t stepIdx,
	const torch::Tensor& cpuRewards,
	const torch::Tensor& cpuTerminals,
	ExperienceBuffer& expBuf,
	const torch::Tensor& groupNewLocalIdx,
	int64_t dstPlayerOffset
) {
	auto& b = inferBufs[groupIdx];
	if (b.groupPlayers <= 0)
		return;

	c10::cuda::CUDAGuard devGuard(device);
	c10::cuda::CUDAStreamGuard h2dGuard(*h2dStream);
	c10::InferenceMode inferGuard(true);

	if (!groupNewLocalIdx.defined()) {
		expBuf.active.groupRewards[stepIdx][groupIdx].copy_(cpuRewards, /*non_blocking=*/true);
		expBuf.active.groupTerminals[stepIdx][groupIdx].copy_(cpuTerminals, /*non_blocking=*/true);
	} else {
		const int64_t nKeep = groupNewLocalIdx.numel();
		if (nKeep > 0) {
			const int64_t pEnd = dstPlayerOffset + nKeep;
			b.oldStagingRew.copy_(cpuRewards, /*non_blocking=*/true);
			b.oldStagingTerm.copy_(cpuTerminals, /*non_blocking=*/true);
			expBuf.active.rewards[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.oldStagingRew.index_select(0, groupNewLocalIdx));
			expBuf.active.terminals[stepIdx].slice(0, dstPlayerOffset, pEnd).copy_(b.oldStagingTerm.index_select(0, groupNewLocalIdx));
		}
	}
	rewTermH2DEvents[groupIdx].record(*h2dStream);
}

void GGL::PPOLearner::WaitForGroupActions(int groupIdx) {
	if (inferBufs[groupIdx].groupPlayers <= 0)
		return;
	d2hDoneEvents[groupIdx].synchronize();
}

void GGL::PPOLearner::WaitForGroupRewTermH2D(int groupIdx) {
	if (inferBufs[groupIdx].groupPlayers <= 0)
		return;
	rewTermH2DEvents[groupIdx].synchronize();
}

void GGL::PPOLearner::SyncRolloutStreams() {
	c10::cuda::CUDAGuard devGuard(device);
	h2dStream->synchronize();
	inferStream->synchronize();
	d2hStream->synchronize();
}

void GGL::PPOLearner::InferCriticBatchedGPU(const torch::Tensor& obs, torch::Tensor& outVals) {
	c10::cuda::CUDAGuard devGuard(device);
	c10::InferenceMode inferGuard(true);
	const int64_t total = obs.size(0);
	if (total <= config.miniBatchSize) {
		outVals.copy_(InferCritic(obs));
		return;
	}
	for (int64_t i = 0; i < total; i += config.miniBatchSize) {
		int64_t end = RS_MIN(i + config.miniBatchSize, total);
		torch::Tensor part = obs.slice(0, i, end);
		outVals.slice(0, i, end).copy_(InferCritic(part));
	}
}

void GGL::PPOLearner::InitTrainGraphBuffers() {
	if (trainBuffersAllocated)
		return;

	RG_NO_GRAD;
	c10::cuda::CUDAGuard devGuard(device);
	const int64_t M = config.miniBatchSize;

	auto f32Opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	auto i64Opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
	auto u8Opts  = torch::TensorOptions().dtype(torch::kUInt8).device(device);

	staticTrainMbIndices   = torch::empty({ M }, i64Opts);
	staticTrainObs         = torch::empty({ M, obsSize }, f32Opts);
	staticTrainActs        = torch::empty({ M }, i64Opts);
	staticTrainMasks       = torch::empty({ M, numActions }, u8Opts);
	staticTrainOldLogProbs = torch::empty({ M }, f32Opts);
	staticTrainAdvantages  = torch::empty({ M }, f32Opts);
	staticTrainTargetVals  = torch::empty({ M }, f32Opts);

	statsAccVec    = torch::zeros({ 8 }, f32Opts);
	accEntropy     = statsAccVec.narrow(0, 0, 1);
	accKL          = statsAccVec.narrow(0, 1, 1);
	accPolicyLoss  = statsAccVec.narrow(0, 2, 1);
	accCriticLoss  = statsAccVec.narrow(0, 3, 1);
	accGuidingLoss = statsAccVec.narrow(0, 4, 1);
	accClipFrac    = statsAccVec.narrow(0, 5, 1);
	mbPolicyStatsOut = torch::zeros({ 4 }, f32Opts);
	appliedTrainInvTemp_ = 1.0f / config.policyTemperature;
	trainGpuInvTemp_ = torch::full({ 1 }, appliedTrainInvTemp_, f32Opts);
	appliedTrainEntropyScale_ = config.entropyScale;
	trainGpuEntropyScale_ = torch::full({ 1 }, appliedTrainEntropyScale_, f32Opts);

	constexpr float INIT_AMP_SCALE = 4096.0f;
	ampGradScale_ = torch::full({}, INIT_AMP_SCALE, f32Opts);
	ampInvScale_ = torch::full({}, 1.0f / INIT_AMP_SCALE, f32Opts);
	ampFoundInf_ = torch::zeros({}, f32Opts);
	ampGrowthTracker_ = torch::zeros({}, torch::TensorOptions().dtype(torch::kInt32).device(device));

	trainGraph = std::make_unique<at::cuda::CUDAGraph>();
	trainBuffersAllocated = true;
}

void GGL::PPOLearner::RunPolicyCriticForwardBackwardOnBuffers(
	ModelSet& wModels,
	ModelSet* wGuide,
	const torch::Tensor& obs,
	const torch::Tensor& acts,
	const torch::Tensor& masks,
	const torch::Tensor& oldLp,
	const torch::Tensor& adv,
	const torch::Tensor& tgt,
	const torch::Tensor& invTempTensor,
	const torch::Tensor& entScaleTensor,
	const torch::Tensor& gradScaleTensor,
	torch::Tensor& mbPolicyStats,
	torch::Tensor& outAccEntropy,
	torch::Tensor& outAccPolicyLoss,
	torch::Tensor& outAccCriticLoss,
	torch::Tensor& outAccGuidingLoss,
	torch::Tensor& outAccKL,
	torch::Tensor& outAccClipFrac,
	bool trainPolicy,
	bool trainCritic,
	float batchSizeRatio
) {
	Model* wShared = wModels["shared_head"];
	Model* wPolicy = wModels["policy"];
	Model* wCritic = wModels["critic"];

	const bool halfPrec = config.useHalfPrecision;
	const bool trainSharedHead = wShared && (wShared->currentLR != 0) && (trainPolicy || trainCritic);
	torch::Tensor sharedOut;
	if (wShared && (trainPolicy || trainCritic)) {
		if (trainSharedHead) {
			sharedOut = wShared->Forward(obs, halfPrec);
		} else {
			RG_NO_GRAD;
			sharedOut = wShared->Forward(obs, halfPrec);
		}
	}

	torch::Tensor policyIn = sharedOut.defined() ? sharedOut : obs;
	torch::Tensor criticIn = sharedOut.defined() ? sharedOut : obs;

	torch::Tensor ppoLoss;
	bool policyPreScaled = false;
	if (trainPolicy) {
#ifdef RG_CUDA_KERNELS
		if (!config.useGuidingPolicy) {
			auto logits = wPolicy->Forward(policyIn, halfPrec);
			torch::Tensor fusedScale = (halfPrec && gradScaleTensor.defined()) ? gradScaleTensor : torch::Tensor();
			policyPreScaled = fusedScale.defined();
			ppoLoss = FusedCUDAPPOPolicyHead::apply(
				logits, masks, acts, oldLp, adv, mbPolicyStats,
				invTempTensor,
				entScaleTensor,
				fusedScale,
				static_cast<double>(config.clipRange),
				static_cast<double>(batchSizeRatio),
				config.maskEntropy
			);
			{
				RG_NO_GRAD;
				outAccEntropy.add_(mbPolicyStats.narrow(0, 0, 1));
				outAccPolicyLoss.add_(mbPolicyStats.narrow(0, 1, 1));
				outAccKL.add_(mbPolicyStats.narrow(0, 2, 1));
				outAccClipFrac.add_(mbPolicyStats.narrow(0, 3, 1));
			}
		} else
#endif
		{
			auto validMasks = masks.ne(0);
			constexpr float ACTION_MIN_PROB = 1e-11f;
			constexpr float ACTION_DISABLED_LOGIT = -1e10f;

			auto logits = wPolicy->Forward(policyIn, halfPrec) * invTempTensor;
			auto probs = torch::softmax(logits.masked_fill(validMasks.logical_not(), ACTION_DISABLED_LOGIT), -1)
				.clamp(ACTION_MIN_PROB, 1.0f);
			auto logProbsAll = probs.log();

			auto logProbs = logProbsAll.gather(-1, acts.unsqueeze(-1)).view_as(oldLp);
			auto entropy = ComputeEntropyFromLogProbs(probs, logProbsAll, validMasks, config.maskEntropy);

			auto logRatio = torch::clamp(logProbs - oldLp, -20.0f, 20.0f);
			auto ratio = torch::exp(logRatio);
			auto clipped = torch::clamp(ratio, 1.0f - config.clipRange, 1.0f + config.clipRange);
			auto policyLoss = -torch::min(ratio * adv, clipped * adv).mean();

			ppoLoss = (policyLoss - entropy * entScaleTensor.squeeze()) * batchSizeRatio;

			{
				RG_NO_GRAD;
				outAccEntropy.add_(entropy.detach());
				outAccPolicyLoss.add_(policyLoss.detach());
				auto detRatio = ratio.detach();
				auto klTensor = (detRatio - 1.0f) - logRatio.detach();
				outAccKL.add_(klTensor.mean());

				auto clipFraction = ((detRatio - 1.0f).abs() > config.clipRange).to(torch::kFloat32).mean();
				outAccClipFrac.add_(clipFraction);
			}

			if (config.useGuidingPolicy && wGuide && (*wGuide)["policy"]) {
				torch::Tensor guidingProbs, guidingLogProbs;
				{
					RG_NO_GRAD;
					torch::Tensor gIn = (*wGuide)["shared_head"] ? (*wGuide)["shared_head"]->Forward(obs, halfPrec) : obs;
					auto gLogits = (*wGuide)["policy"]->Forward(gIn, halfPrec) * invTempTensor;
					guidingProbs = torch::softmax(gLogits.masked_fill(validMasks.logical_not(), ACTION_DISABLED_LOGIT), -1)
						.clamp(ACTION_MIN_PROB, 1.0f);
					guidingLogProbs = guidingProbs.log();
				}
				// Forward KL: KL(guide || policy) = sum P_g * (log P_g - log P)
				auto guidingLoss = (guidingProbs * (guidingLogProbs - logProbsAll)).sum(-1).mean();
				{
					RG_NO_GRAD;
					outAccGuidingLoss.add_(guidingLoss.detach());
				}
				ppoLoss = ppoLoss + guidingLoss * (config.guidingStrength * batchSizeRatio);
			}
		}
	}

	torch::Tensor criticLoss;
	if (trainCritic) {
		auto vals = wCritic->Forward(criticIn, halfPrec).flatten().view_as(tgt);
		auto criticLossScalar = (config.criticHuberDelta > 0.0f)
			? torch::huber_loss(vals, tgt, torch::Reduction::Mean, static_cast<double>(config.criticHuberDelta))
			: torch::mse_loss(vals, tgt);
		criticLoss = criticLossScalar * (config.vfCoef * batchSizeRatio);
		{
			RG_NO_GRAD;
			outAccCriticLoss.add_(criticLossScalar.detach());
		}
	}

	torch::Tensor totalLoss;
	if (policyPreScaled) {
		if (trainCritic && halfPrec && gradScaleTensor.defined())
			criticLoss = criticLoss * gradScaleTensor;
		totalLoss = (trainPolicy && trainCritic) ? (ppoLoss + criticLoss) : (trainPolicy ? ppoLoss : criticLoss);
	} else {
		if (trainPolicy && trainCritic) {
			totalLoss = ppoLoss + criticLoss;
		} else if (trainPolicy) {
			totalLoss = ppoLoss;
		} else if (trainCritic) {
			totalLoss = criticLoss;
		}
		if (totalLoss.defined() && halfPrec && gradScaleTensor.defined())
			totalLoss = totalLoss * gradScaleTensor;
	}

	if (totalLoss.defined())
		totalLoss.backward();
}

void GGL::PPOLearner::RunMinibatchForwardBackwardBody(const ExperienceBuffer& expBuf, bool trainPolicy, bool trainCritic, float batchSizeRatio) {
	{
		RG_NO_GRAD;
#ifdef RG_CUDA_KERNELS
		auto stream = c10::cuda::getCurrentCUDAStream(device.index());
		CUDAKernels::LaunchFusedGatherMinibatch(
			staticTrainMbIndices.const_data_ptr<int64_t>(),
			expBuf.active.flatStates.const_data_ptr<float>(),
			expBuf.active.flatActions.const_data_ptr<int64_t>(),
			expBuf.active.flatActionMasks.const_data_ptr<uint8_t>(),
			expBuf.active.flatLogProbs.const_data_ptr<float>(),
			expBuf.active.flatAdvantages.const_data_ptr<float>(),
			expBuf.active.flatTargetValues.const_data_ptr<float>(),
			staticTrainObs.data_ptr<float>(),
			staticTrainActs.data_ptr<int64_t>(),
			staticTrainMasks.data_ptr<uint8_t>(),
			staticTrainOldLogProbs.data_ptr<float>(),
			staticTrainAdvantages.data_ptr<float>(),
			staticTrainTargetVals.data_ptr<float>(),
			config.miniBatchSize,
			obsSize,
			numActions,
			stream.stream()
		);
#else
		torch::index_select_out(staticTrainObs,         expBuf.active.flatStates,       0, staticTrainMbIndices);
		torch::index_select_out(staticTrainActs,        expBuf.active.flatActions,      0, staticTrainMbIndices);
		torch::index_select_out(staticTrainMasks,       expBuf.active.flatActionMasks,  0, staticTrainMbIndices);
		torch::index_select_out(staticTrainOldLogProbs, expBuf.active.flatLogProbs,     0, staticTrainMbIndices);
		torch::index_select_out(staticTrainAdvantages,  expBuf.active.flatAdvantages,   0, staticTrainMbIndices);
		torch::index_select_out(staticTrainTargetVals,  expBuf.active.flatTargetValues, 0, staticTrainMbIndices);
#endif
	}

	RunPolicyCriticForwardBackwardOnBuffers(
		models,
		config.useGuidingPolicy ? &guidingPolicyModels : nullptr,
		staticTrainObs, staticTrainActs, staticTrainMasks,
		staticTrainOldLogProbs, staticTrainAdvantages, staticTrainTargetVals,
		trainGpuInvTemp_,
		trainGpuEntropyScale_,
		ampGradScale_,
		mbPolicyStatsOut,
		accEntropy, accPolicyLoss, accCriticLoss, accGuidingLoss, accKL, accClipFrac,
		trainPolicy, trainCritic, batchSizeRatio
	);
}

void GGL::PPOLearner::RunOptStepBody(bool trainPolicy, bool trainCritic, bool trainSharedHead) {
	RG_NO_GRAD;
	std::optional<torch::Tensor> foundInfOpt = std::nullopt;
	if (config.useHalfPrecision) {
		ampFoundInf_.zero_();
		torch::reciprocal_out(ampInvScale_, ampGradScale_);
		ampAllGradsScratch_.clear();
		auto appendGrads = [&](const std::vector<torch::Tensor>& params) {
			for (const auto& p : params) {
				if (p.grad().defined())
					ampAllGradsScratch_.push_back(p.grad());
			}
		};
		if (trainPolicy)
			appendGrads(policyParams_);
		if (trainCritic)
			appendGrads(criticParams_);
		if (trainSharedHead)
			appendGrads(sharedParams_);
		if (!ampAllGradsScratch_.empty())
			at::_amp_foreach_non_finite_check_and_unscale_(ampAllGradsScratch_, ampFoundInf_, ampInvScale_);
		foundInfOpt = ampFoundInf_;
	}
	if (config.maxGradNorm > 0.0f) {
		if (trainPolicy)
			GraphSafeClipGradNorm(policyParams_, policyGradsScratch_, config.maxGradNorm);
		if (trainCritic)
			GraphSafeClipGradNorm(criticParams_, criticGradsScratch_, config.maxGradNorm);
		if (trainSharedHead)
			GraphSafeClipGradNorm(sharedParams_, sharedGradsScratch_, config.maxGradNorm);
	}
	models.StepOptimsFor(trainPolicy, trainCritic, trainSharedHead, foundInfOpt);
	if (config.useHalfPrecision)
		at::_amp_update_scale_(ampGradScale_, ampGrowthTracker_, ampFoundInf_, 2.0, 0.5, 2000);
}

void GGL::PPOLearner::CaptureOptStepGraph(bool trainPolicy, bool trainCritic, bool trainSharedHead) {
	RG_NO_GRAD;
	c10::cuda::CUDAGuard devGuard(device);
	c10::cuda::CUDAStreamGuard streamGuard(*trainStream);

	// Ensure fast fused Adam caches & grads are populated before graph capture
	if (trainPolicy) policyModel_->EnsureFastAdamCache();
	if (trainCritic) criticModel_->EnsureFastAdamCache();
	if (trainSharedHead && sharedModel_) sharedModel_->EnsureFastAdamCache();

	bool allFused =
		(!trainPolicy || policyModel_->fastAdamBuilt) &&
		(!trainCritic || criticModel_->fastAdamBuilt) &&
		(!trainSharedHead || !sharedModel_ || sharedModel_->fastAdamBuilt);
	if (!allFused) {
		optStepGraphCaptured = false;
		return;
	}

	if (optStepGraphCaptured && optStepGraph)
		optStepGraph->reset();
	if (!optStepGraph)
		optStepGraph = std::make_unique<at::cuda::CUDAGraph>();

	// Warm up GraphSafeClipGradNorm and fused Adam kernels on *trainStream using tiny dummy FP32 tensors
	// so CUDA 12 lazy module loading and PyTorch dispatcher/allocator caches initialize without
	// mutating real model weights, moments, or step counts.
	{
		RG_NO_GRAD;
		auto f32Opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
		torch::Tensor dParam = torch::zeros({ 1 }, f32Opts);
		dParam.mutable_grad() = torch::zeros({ 1 }, f32Opts);
		std::vector<torch::Tensor> dParams = { dParam };
		torch::Tensor dFoundInf = torch::zeros({}, f32Opts);
		torch::Tensor dInvScale = torch::ones({}, f32Opts);
		torch::Tensor dScale = torch::full({}, 4096.0f, f32Opts);
		torch::Tensor dTracker = torch::zeros({}, torch::TensorOptions().dtype(torch::kInt32).device(device));
		std::vector<torch::Tensor> dGrads = { dParam.grad() };
		std::vector<torch::Tensor> dGradScratch;
		std::vector<torch::Tensor> dFoundInfVec = { dFoundInf };

		if (config.useHalfPrecision) {
			at::_amp_foreach_non_finite_check_and_unscale_(dGrads, dFoundInf, dInvScale);
		}
		if (config.maxGradNorm > 0.0f)
			GraphSafeClipGradNorm(dParams, dGradScratch, config.maxGradNorm);

		torch::Tensor dExpAvg = torch::zeros({ 1 }, f32Opts);
		torch::Tensor dExpAvgSq = torch::zeros({ 1 }, f32Opts);
		torch::Tensor dStateStep = torch::zeros({}, f32Opts);
		torch::Tensor dLr = torch::zeros({}, f32Opts);
		std::vector<torch::Tensor> dExpAvgs = { dExpAvg };
		std::vector<torch::Tensor> dExpAvgSqs = { dExpAvgSq };
		std::vector<torch::Tensor> dStateSteps = { dStateStep };

		at::_foreach_add_(dStateSteps, 1);
		std::optional<at::Tensor> dFoundInfOpt = config.useHalfPrecision ? std::optional<at::Tensor>(dFoundInf) : std::nullopt;
		const bool anyAdamW =
			(trainPolicy && policyModel_->fastAdamIsAdamW) ||
			(trainCritic && criticModel_->fastAdamIsAdamW) ||
			(trainSharedHead && sharedModel_ && sharedModel_->fastAdamIsAdamW);
		const bool anyAdam =
			(trainPolicy && !policyModel_->fastAdamIsAdamW) ||
			(trainCritic && !criticModel_->fastAdamIsAdamW) ||
			(trainSharedHead && sharedModel_ && !sharedModel_->fastAdamIsAdamW);
		Model* refModel = trainPolicy ? policyModel_ : (trainCritic ? criticModel_ : sharedModel_);
		const double wB1 = refModel ? (double)refModel->fastBeta1 : 0.9;
		const double wB2 = refModel ? (double)refModel->fastBeta2 : 0.999;
		const double wWd = refModel ? (double)refModel->fastWeightDecay : 0.0;
		const double wEps = refModel ? (double)refModel->fastEps : 1e-5;
		if (anyAdam || !anyAdamW) {
			at::_fused_adam_(dParams, dGrads, dExpAvgs, dExpAvgSqs, {}, dStateSteps, dLr,
				wB1, wB2, wWd, wEps, false, false, std::nullopt, dFoundInfOpt);
		}
		if (anyAdamW) {
			at::_fused_adamw_(dParams, dGrads, dExpAvgs, dExpAvgSqs, {}, dStateSteps, dLr,
				wB1, wB2, wWd, wEps, false, false, std::nullopt, dFoundInfOpt);
		}
		if (config.useHalfPrecision) {
			at::_foreach_sub_(dStateSteps, dFoundInfVec);
			at::_amp_update_scale_(dScale, dTracker, dFoundInf, 2.0, 0.5, 2000);
		}
	}

	trainStream->synchronize();
	optStepGraph->capture_begin(trainMempool, cudaStreamCaptureModeThreadLocal);
	RunOptStepBody(trainPolicy, trainCritic, trainSharedHead);
	optStepGraph->capture_end();
	trainStream->synchronize();

	optStepGraphCaptured = true;
	capturedOptPolicy = trainPolicy;
	capturedOptCritic = trainCritic;
	capturedOptShared = trainSharedHead;
}

void GGL::PPOLearner::CaptureTrainGraph(const ExperienceBuffer& expBuf, bool trainPolicy, bool trainCritic) {
	c10::cuda::CUDAGuard devGuard(device);
	InitTrainGraphBuffers();

	const float batchSizeRatio = (float)config.miniBatchSize / (float)config.batchSize;

	c10::cuda::CUDAEvent syncEv;
	syncEv.record(c10::cuda::getCurrentCUDAStream(device.index()));
	syncEv.block(*trainStream);

	c10::cuda::CUDAStreamGuard streamGuard(*trainStream);

	{
		RG_NO_GRAD;
		torch::arange_out(staticTrainMbIndices, config.miniBatchSize);
	}

	for (int w = 0; w < 3; w++) {
		models.ZeroGrads(/*setToNone=*/false);
		RunMinibatchForwardBackwardBody(expBuf, trainPolicy, trainCritic, batchSizeRatio);
	}
	models.ZeroGrads(/*setToNone=*/false);
	{
		RG_NO_GRAD;
		statsAccVec.zero_();
	}
	trainStream->synchronize();

	if (trainGraphCaptured)
		trainGraph->reset();

	trainGraph->capture_begin(trainMempool, cudaStreamCaptureModeThreadLocal);
	RunMinibatchForwardBackwardBody(expBuf, trainPolicy, trainCritic, batchSizeRatio);
	trainGraph->capture_end();
	trainStream->synchronize();

	trainGraphCaptured = true;
	capturedTrainPolicy = trainPolicy;
	capturedTrainCritic = trainCritic;
	capturedTrainShared = models["shared_head"] && (models["shared_head"]->currentLR != 0) && (trainPolicy || trainCritic);
	capturedExpBuf = &expBuf;
	capturedTotalSteps = expBuf.active.totalSteps;
}

void GGL::PPOLearner::InitPeerTrainStates(int64_t miniBatchSize, bool /*trainPolicy*/, bool /*trainCritic*/, bool /*trainSharedHead*/) {
	RG_NO_GRAD;
	const float batchSizeRatio = static_cast<float>(miniBatchSize) / static_cast<float>(config.batchSize);
	if (peerTrainStates.size() != peerModels.size()) {
		peerTrainStates.clear();
		peerTrainStates.resize(peerModels.size());
	}

	for (size_t p = 0; p < peerModels.size(); p++) {
		auto& pts = peerTrainStates[p];
		torch::Device pDev = peerModels[p]["policy"]->device;
		if (pts.allocated && pts.allocatedMiniBatch == miniBatchSize && pts.peerDevice == pDev)
			continue;

		if (pts.allocated && pts.peerDevice.is_cuda()) {
			c10::cuda::CUDAGuard pGuard(pts.peerDevice);
			if (pts.copyStream) pts.copyStream->synchronize();
			if (pts.trainStream) pts.trainStream->synchronize();
			for (auto& sl : pts.slots) {
				if (sl.trainGraph) sl.trainGraph->reset();
				sl.trainGraph.reset();
				sl.captured = false;
			}
		}

		pts.peerDevice = pDev;
		pts.paramSyncBuilt = false;
		pts.paramStagePrimaryViews.clear();
		pts.paramStagePeerViews.clear();
		pts.syncSrcParams.clear();
		pts.syncDstParams.clear();
		pts.gradReduceBuilt = false;
		pts.gradStagePrimaryViews.clear();
		pts.gradStagePeerViews.clear();
		pts.primaryGradTargets.clear();
		pts.peerGradSources.clear();

		{
			c10::cuda::CUDAGuard mGuard(device);
			if (!pts.primaryGatherStream)
				pts.primaryGatherStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, device.index()));
			auto f32M = torch::TensorOptions().dtype(torch::kFloat32).device(device);
			auto i64M = torch::TensorOptions().dtype(torch::kInt64).device(device);
			auto u8M  = torch::TensorOptions().dtype(torch::kUInt8).device(device);
			for (int s = 0; s < 2; s++) {
				pts.slots[s].gatherObs   = torch::empty({ miniBatchSize, obsSize }, f32M);
				pts.slots[s].gatherActs  = torch::empty({ miniBatchSize }, i64M);
				pts.slots[s].gatherMasks = torch::empty({ miniBatchSize, numActions }, u8M);
				pts.slots[s].gatherOldLp = torch::empty({ miniBatchSize }, f32M);
				pts.slots[s].gatherAdv   = torch::empty({ miniBatchSize }, f32M);
				pts.slots[s].gatherTgt   = torch::empty({ miniBatchSize }, f32M);
				pts.slots[s].copyLaunched = false;
				pts.slots[s].computeLaunched = false;
			}
			pts.statsReduceTmp = torch::zeros({ 6 }, f32M);
		}

		{
			c10::cuda::CUDAGuard pGuard(pDev);
			if (!pts.copyStream)
				pts.copyStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, pDev.index()));
			if (!pts.trainStream)
				pts.trainStream = std::make_unique<c10::cuda::CUDAStream>(c10::cuda::getStreamFromPool(false, pDev.index()));
			pts.trainMempool = at::cuda::graph_pool_handle();

			auto f32P = torch::TensorOptions().dtype(torch::kFloat32).device(pDev);
			auto i64P = torch::TensorOptions().dtype(torch::kInt64).device(pDev);
			auto u8P  = torch::TensorOptions().dtype(torch::kUInt8).device(pDev);
			for (int s = 0; s < 2; s++) {
				pts.slots[s].obs        = torch::empty({ miniBatchSize, obsSize }, f32P);
				pts.slots[s].acts       = torch::empty({ miniBatchSize }, i64P);
				pts.slots[s].masks      = torch::empty({ miniBatchSize, numActions }, u8P);
				pts.slots[s].oldLp      = torch::empty({ miniBatchSize }, f32P);
				pts.slots[s].adv        = torch::empty({ miniBatchSize }, f32P);
				pts.slots[s].tgt        = torch::empty({ miniBatchSize }, f32P);
				pts.slots[s].trainGraph = std::make_unique<at::cuda::CUDAGraph>();
				pts.slots[s].captured   = false;
				pts.slots[s].copyLaunched = false;
				pts.slots[s].computeLaunched = false;
			}

			pts.statsAccVec      = torch::zeros({ 6 }, f32P);
			pts.accEntropy       = pts.statsAccVec.narrow(0, 0, 1);
			pts.accKL            = pts.statsAccVec.narrow(0, 1, 1);
			pts.accPolicyLoss    = pts.statsAccVec.narrow(0, 2, 1);
			pts.accCriticLoss    = pts.statsAccVec.narrow(0, 3, 1);
			pts.accGuidingLoss   = pts.statsAccVec.narrow(0, 4, 1);
			pts.accClipFrac      = pts.statsAccVec.narrow(0, 5, 1);
			pts.mbPolicyStatsOut = torch::zeros({ 4 }, f32P);
			pts.appliedInvTemp      = 1.0f / config.policyTemperature;
			pts.gpuInvTemp          = torch::full({ 1 }, pts.appliedInvTemp, f32P);
			pts.appliedEntropyScale = config.entropyScale;
			pts.gpuEntropyScale     = torch::full({ 1 }, pts.appliedEntropyScale, f32P);
			pts.ampGradScale     = torch::full({}, 4096.0f, f32P);
		}

		CopyModelSetParams(models, peerModels[p], pDev, true);

		pts.allocated = true;
		pts.allocatedMiniBatch = miniBatchSize;
		pts.capturedTrainPolicy = false;
		pts.capturedTrainCritic = false;
		pts.capturedTrainShared = false;
		(void)batchSizeRatio;
	}
}

void GGL::PPOLearner::CapturePeerTrainGraph(size_t peerIdx, int slotIdx, bool trainPolicy, bool trainCritic, float batchSizeRatio) {
	auto& pts = peerTrainStates[peerIdx];
	auto& slot = pts.slots[slotIdx];
	c10::cuda::CUDAGuard pGuard(pts.peerDevice);
	c10::cuda::CUDAStreamGuard streamGuard(*pts.trainStream);

	ModelSet* peerGuidePtr = (config.useGuidingPolicy && peerIdx < peerGuidingModels.size())
		? &peerGuidingModels[peerIdx]
		: nullptr;

	{
		RG_NO_GRAD;
		slot.obs.zero_();
		slot.acts.zero_();
		slot.masks.fill_(1);
		slot.oldLp.zero_();
		slot.adv.zero_();
		slot.tgt.zero_();
	}

	for (int w = 0; w < 3; w++) {
		peerModels[peerIdx].ZeroGrads(/*setToNone=*/false);
		RunPolicyCriticForwardBackwardOnBuffers(
			peerModels[peerIdx], peerGuidePtr,
			slot.obs, slot.acts, slot.masks, slot.oldLp, slot.adv, slot.tgt,
			pts.gpuInvTemp,
			pts.gpuEntropyScale,
			pts.ampGradScale,
			pts.mbPolicyStatsOut,
			pts.accEntropy, pts.accPolicyLoss, pts.accCriticLoss, pts.accGuidingLoss, pts.accKL, pts.accClipFrac,
			trainPolicy, trainCritic, batchSizeRatio
		);
	}
	peerModels[peerIdx].ZeroGrads(/*setToNone=*/false);
	{
		RG_NO_GRAD;
		pts.statsAccVec.zero_();
	}
	pts.trainStream->synchronize();

	if (slot.captured && slot.trainGraph)
		slot.trainGraph->reset();
	if (!slot.trainGraph)
		slot.trainGraph = std::make_unique<at::cuda::CUDAGraph>();

	slot.trainGraph->capture_begin(pts.trainMempool, cudaStreamCaptureModeThreadLocal);
	RunPolicyCriticForwardBackwardOnBuffers(
		peerModels[peerIdx], peerGuidePtr,
		slot.obs, slot.acts, slot.masks, slot.oldLp, slot.adv, slot.tgt,
		pts.gpuInvTemp,
		pts.gpuEntropyScale,
		pts.ampGradScale,
		pts.mbPolicyStatsOut,
		pts.accEntropy, pts.accPolicyLoss, pts.accCriticLoss, pts.accGuidingLoss, pts.accKL, pts.accClipFrac,
		trainPolicy, trainCritic, batchSizeRatio
	);
	slot.trainGraph->capture_end();
	pts.trainStream->synchronize();
	slot.captured = true;
}

void GGL::PPOLearner::EnsurePeerParamSyncBuffers(size_t peerIdx, bool trainPolicy, bool trainCritic, bool trainSharedHead) {
	auto& pts = peerTrainStates[peerIdx];
	if (pts.paramSyncBuilt &&
		pts.paramSyncPolicy == trainPolicy &&
		pts.paramSyncCritic == trainCritic &&
		pts.paramSyncShared == trainSharedHead) {
		return;
	}

	RG_NO_GRAD;
	pts.syncSrcParams.clear();
	pts.syncDstParams.clear();
	pts.paramStagePrimaryViews.clear();
	pts.paramStagePeerViews.clear();

	int64_t totalElems = 0;
	auto collectModelParams = [&](const char* name, bool active) {
		Model* srcM = models[name];
		Model* dstM = peerModels[peerIdx][name];
		if (!srcM || !dstM)
			return;
		auto sp = srcM->parameters();
		auto dp = dstM->parameters();
		if (!active) {
			c10::cuda::CUDAGuard pGuard(pts.peerDevice);
			for (size_t i = 0; i < sp.size(); i++)
				dp[i].copy_(sp[i], /*non_blocking=*/false);
			return;
		}
		for (size_t i = 0; i < sp.size(); i++) {
			pts.syncSrcParams.push_back(sp[i]);
			pts.syncDstParams.push_back(dp[i]);
			totalElems += sp[i].numel();
		}
	};

	collectModelParams("policy", trainPolicy);
	collectModelParams("critic", trainCritic);
	collectModelParams("shared_head", trainSharedHead);

	if (totalElems > 0) {
		{
			c10::cuda::CUDAGuard mGuard(device);
			pts.paramStagePrimary = torch::empty({ totalElems }, torch::TensorOptions().dtype(torch::kFloat32).device(device));
			int64_t off = 0;
			for (const auto& p : pts.syncSrcParams) {
				const int64_t n = p.numel();
				pts.paramStagePrimaryViews.push_back(pts.paramStagePrimary.slice(0, off, off + n).view(p.sizes()));
				off += n;
			}
		}
		{
			c10::cuda::CUDAGuard pGuard(pts.peerDevice);
			pts.paramStagePeer = torch::empty({ totalElems }, torch::TensorOptions().dtype(torch::kFloat32).device(pts.peerDevice));
			int64_t off = 0;
			for (const auto& p : pts.syncDstParams) {
				const int64_t n = p.numel();
				pts.paramStagePeerViews.push_back(pts.paramStagePeer.slice(0, off, off + n).view(p.sizes()));
				off += n;
			}
		}
	} else {
		pts.paramStagePrimary = torch::Tensor();
		pts.paramStagePeer = torch::Tensor();
	}

	pts.paramSyncPolicy = trainPolicy;
	pts.paramSyncCritic = trainCritic;
	pts.paramSyncShared = trainSharedHead;
	pts.paramSyncBuilt = true;
}

void GGL::PPOLearner::EnsurePeerGradReduceBuffers(size_t peerIdx, bool trainPolicy, bool trainCritic, bool trainSharedHead) {
	auto& pts = peerTrainStates[peerIdx];
	if (pts.gradReduceBuilt &&
		pts.gradReducePolicy == trainPolicy &&
		pts.gradReduceCritic == trainCritic &&
		pts.gradReduceShared == trainSharedHead) {
		return;
	}

	RG_NO_GRAD;
	pts.primaryGradTargets.clear();
	pts.peerGradSources.clear();
	pts.gradStagePrimaryViews.clear();
	pts.gradStagePeerViews.clear();

	int64_t totalElems = 0;
	auto addModelGrads = [&](const char* name, bool active) {
		if (!active)
			return;
		Model* mM = models[name];
		Model* pM = peerModels[peerIdx][name];
		if (!mM || !pM)
			return;
		auto mp = mM->parameters();
		auto pp = pM->parameters();
		for (size_t i = 0; i < mp.size(); i++) {
			if (!mp[i].requires_grad() || !mp[i].grad().defined() || !pp[i].grad().defined())
				continue;
			pts.primaryGradTargets.push_back(mp[i].grad());
			pts.peerGradSources.push_back(pp[i].grad());
			totalElems += mp[i].grad().numel();
		}
	};

	addModelGrads("policy", trainPolicy);
	addModelGrads("critic", trainCritic);
	addModelGrads("shared_head", trainSharedHead);

	if (totalElems > 0) {
		{
			c10::cuda::CUDAGuard mGuard(device);
			pts.gradStagePrimary = torch::empty({ totalElems }, torch::TensorOptions().dtype(torch::kFloat32).device(device));
			int64_t off = 0;
			for (const auto& g : pts.primaryGradTargets) {
				const int64_t n = g.numel();
				pts.gradStagePrimaryViews.push_back(pts.gradStagePrimary.slice(0, off, off + n).view(g.sizes()));
				off += n;
			}
		}
		{
			c10::cuda::CUDAGuard pGuard(pts.peerDevice);
			pts.gradStagePeer = torch::empty({ totalElems }, torch::TensorOptions().dtype(torch::kFloat32).device(pts.peerDevice));
			int64_t off = 0;
			for (const auto& g : pts.peerGradSources) {
				const int64_t n = g.numel();
				pts.gradStagePeerViews.push_back(pts.gradStagePeer.slice(0, off, off + n).view(g.sizes()));
				off += n;
			}
		}
	} else {
		pts.gradStagePrimary = torch::Tensor();
		pts.gradStagePeer = torch::Tensor();
	}

	pts.gradReducePolicy = trainPolicy;
	pts.gradReduceCritic = trainCritic;
	pts.gradReduceShared = trainSharedHead;
	pts.gradReduceBuilt = true;
}

#endif // RG_CUDA_SUPPORT

void GGL::PPOLearner::Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda()) {
		c10::cuda::CUDAGuard devGuard(device);

		RG_ASSERT(experience.active.flatStates.scalar_type() == torch::kFloat32);
		RG_ASSERT(experience.active.flatLogProbs.scalar_type() == torch::kFloat32);
		RG_ASSERT(experience.active.flatAdvantages.scalar_type() == torch::kFloat32);
		RG_ASSERT(experience.active.flatTargetValues.scalar_type() == torch::kFloat32);
		RG_ASSERT(!at::autocast::is_autocast_enabled(at::kCUDA));
		RG_ASSERT(!at::globalContext().allowTF32CuBLAS());
		RG_ASSERT(!at::globalContext().allowTF32CuDNN());

		const bool trainPolicy = config.policyLR != 0;
		const bool trainCritic = config.criticLR != 0;
		const bool trainSharedHead = models["shared_head"] && (models["shared_head"]->currentLR != 0) && (trainPolicy || trainCritic);

		if (!trainGraphCaptured ||
			capturedTrainPolicy != trainPolicy ||
			capturedTrainCritic != trainCritic ||
			capturedTrainShared != trainSharedHead ||
			capturedExpBuf != &experience ||
			capturedTotalSteps != experience.active.totalSteps) {
			CaptureTrainGraph(experience, trainPolicy, trainCritic);
		}

		const int64_t totalSteps = experience.active.totalSteps;
		const int64_t numFullBatches = totalSteps / config.batchSize;
		RG_ASSERT(numFullBatches > 0);
		const int64_t usableSteps = numFullBatches * config.batchSize;
		const int64_t numMinibatches = config.batchSize / config.miniBatchSize;
		const int64_t totalMinibatches = (int64_t)config.epochs * numFullBatches * numMinibatches;
		const float batchSizeRatio = (float)config.miniBatchSize / (float)config.batchSize;

		const size_t totalWorkers = (!peerModels.empty() && numMinibatches > 1)
			? std::min<size_t>(1 + peerModels.size(), static_cast<size_t>(numMinibatches))
			: 1;
		const size_t activePeers = totalWorkers - 1;

		if (activePeers > 0) {
			InitPeerTrainStates(config.miniBatchSize, trainPolicy, trainCritic, trainSharedHead);
			for (size_t p = 0; p < activePeers; p++) {
				auto& pts = peerTrainStates[p];
				if (!pts.slots[0].captured || !pts.slots[1].captured ||
					pts.capturedTrainPolicy != trainPolicy ||
					pts.capturedTrainCritic != trainCritic ||
					pts.capturedTrainShared != trainSharedHead) {
					CapturePeerTrainGraph(p, 0, trainPolicy, trainCritic, batchSizeRatio);
					CapturePeerTrainGraph(p, 1, trainPolicy, trainCritic, batchSizeRatio);
					pts.capturedTrainPolicy = trainPolicy;
					pts.capturedTrainCritic = trainCritic;
					pts.capturedTrainShared = trainSharedHead;
				}
				EnsurePeerParamSyncBuffers(p, trainPolicy, trainCritic, trainSharedHead);
				EnsurePeerGradReduceBuffers(p, trainPolicy, trainCritic, trainSharedHead);
				c10::cuda::CUDAGuard pGuard(pts.peerDevice);
				c10::cuda::CUDAStreamGuard pStreamGuard(*pts.trainStream);
				{
					RG_NO_GRAD;
					pts.statsAccVec.zero_();
				}
			}
		}

		c10::cuda::CUDAStreamGuard streamGuard(*trainStream);

		torch::Tensor statsCPU;
		float postUpdateKLSum = 0.0f;
		float postUpdateClipSum = 0.0f;
		int64_t postUpdateBatches = 0;
		int64_t batchesExecuted = 0;
		int epochsRun = 0;
		{
			RG_NO_GRAD;

			const float desiredTrainInvTemp = 1.0f / config.policyTemperature;
			if (appliedTrainInvTemp_ != desiredTrainInvTemp) {
				trainGpuInvTemp_.fill_(desiredTrainInvTemp);
				appliedTrainInvTemp_ = desiredTrainInvTemp;
			}
			const float desiredEntropyScale = config.entropyScale;
			if (appliedTrainEntropyScale_ != desiredEntropyScale) {
				trainGpuEntropyScale_.fill_(desiredEntropyScale);
				appliedTrainEntropyScale_ = desiredEntropyScale;
			}

			if (!isFirstIteration && !hasPrevParamsSnapshot_) {
				policyModel_->CopyParamsInto(policyBeforeBuf_);
				criticModel_->CopyParamsInto(criticBeforeBuf_);
				hasPrevParamsSnapshot_ = true;
			}

			statsAccVec.zero_();

			const bool skipShuffle = (numFullBatches == 1);
			if (skipShuffle && identityPermTotalSteps_ != totalSteps) {
				torch::arange_out(experience.permIndices.slice(0, 0, totalSteps), totalSteps);
				identityPermTotalSteps_ = totalSteps;
			}

			const bool trackPostUpdate = (config.epochs > 1 || numFullBatches > 1);
			bool klStopped = false;
			float prevKLSnapshot = 0.0f;
			float prevClipSnapshot = 0.0f;
			const bool needPerBatchSync = (config.targetKL > 0.0f);

			bool firstBatch = true;
			for (int epoch = 0; epoch < config.epochs && !klStopped; epoch++) {
				if (!skipShuffle) {
					experience.ShuffleIndices();
					identityPermTotalSteps_ = -1;
				}
				if (activePeers > 0)
					shuffleDoneEvent.record(*trainStream);

				bool ranAnyBatch = false;
				for (int64_t batchStart = 0; batchStart < usableSteps; batchStart += config.batchSize) {
					ranAnyBatch = true;
					if (activePeers > 0) {
						for (size_t p = 0; p < activePeers; p++) {
							auto& pts = peerTrainStates[p];
							{
								c10::cuda::CUDAGuard mGuard(device);
								c10::cuda::CUDAStreamGuard gGuard(*pts.primaryGatherStream);
								if (!firstBatch)
									primaryOptDoneEvent.block(*pts.primaryGatherStream);
								if (!pts.paramStagePrimaryViews.empty())
									at::_foreach_copy_(pts.paramStagePrimaryViews, pts.syncSrcParams, /*non_blocking=*/true);
								pts.paramPackDoneEvent.record(*pts.primaryGatherStream);
								shuffleDoneEvent.block(*pts.primaryGatherStream);
							}
							c10::cuda::CUDAGuard pGuard(pts.peerDevice);
							{
								c10::cuda::CUDAStreamGuard copyGuard(*pts.copyStream);
								pts.paramPackDoneEvent.block(*pts.copyStream);
								if (pts.paramStagePeer.defined() && pts.paramStagePrimary.defined()) {
									pts.paramStagePeer.copy_(pts.paramStagePrimary, /*non_blocking=*/true);
									at::_foreach_copy_(pts.syncDstParams, pts.paramStagePeerViews, /*non_blocking=*/true);
								}
								if (pts.appliedInvTemp != desiredTrainInvTemp) {
									pts.gpuInvTemp.fill_(desiredTrainInvTemp);
									pts.appliedInvTemp = desiredTrainInvTemp;
								}
								if (pts.appliedEntropyScale != desiredEntropyScale) {
									pts.gpuEntropyScale.fill_(desiredEntropyScale);
									pts.appliedEntropyScale = desiredEntropyScale;
								}
								if (config.useHalfPrecision && pts.ampGradScale.defined() && ampGradScale_.defined())
									pts.ampGradScale.copy_(ampGradScale_, /*non_blocking=*/true);
								pts.syncDoneEvent.record(*pts.copyStream);
							}
							{
								c10::cuda::CUDAStreamGuard pTrainGuard(*pts.trainStream);
								if (!firstBatch)
									pts.gradCopyDoneEvent.block(*pts.trainStream);
								pts.syncDoneEvent.block(*pts.trainStream);
								peerModels[p].ZeroGradsFor(trainPolicy, trainCritic, trainSharedHead, /*setToNone=*/false);
							}
						}
					}

					models.ZeroGradsFor(trainPolicy, trainCritic, trainSharedHead, /*setToNone=*/false);

					if (activePeers == 0) {
						for (int64_t mbs = 0; mbs < config.batchSize; mbs += config.miniBatchSize) {
							staticTrainMbIndices.copy_(experience.permIndices.slice(0, batchStart + mbs, batchStart + mbs + config.miniBatchSize), /*non_blocking=*/true);
							trainGraph->replay();
						}
					} else {
						for (size_t wave = 0; wave * totalWorkers < static_cast<size_t>(numMinibatches); wave++) {
							for (size_t p = 0; p < activePeers; p++) {
								const size_t mb = (p + 1) + wave * totalWorkers;
								if (mb >= static_cast<size_t>(numMinibatches))
									continue;

								auto& pts = peerTrainStates[p];
								const int s = static_cast<int>(wave & 1);
								auto& slot = pts.slots[s];
								const int64_t start = batchStart + static_cast<int64_t>(mb) * config.miniBatchSize;
								auto mbIdx = experience.permIndices.slice(0, start, start + config.miniBatchSize);

								{
									c10::cuda::CUDAGuard mGuard(device);
									c10::cuda::CUDAStreamGuard gGuard(*pts.primaryGatherStream);
									if (slot.copyLaunched)
										slot.copyDoneEvent.block(*pts.primaryGatherStream);
#ifdef RG_CUDA_KERNELS
									CUDAKernels::LaunchFusedGatherMinibatch(
										mbIdx.const_data_ptr<int64_t>(),
										experience.active.flatStates.const_data_ptr<float>(),
										experience.active.flatActions.const_data_ptr<int64_t>(),
										experience.active.flatActionMasks.const_data_ptr<uint8_t>(),
										experience.active.flatLogProbs.const_data_ptr<float>(),
										experience.active.flatAdvantages.const_data_ptr<float>(),
										experience.active.flatTargetValues.const_data_ptr<float>(),
										slot.gatherObs.data_ptr<float>(),
										slot.gatherActs.data_ptr<int64_t>(),
										slot.gatherMasks.data_ptr<uint8_t>(),
										slot.gatherOldLp.data_ptr<float>(),
										slot.gatherAdv.data_ptr<float>(),
										slot.gatherTgt.data_ptr<float>(),
										config.miniBatchSize,
										obsSize,
										numActions,
										pts.primaryGatherStream->stream()
									);
#else
									torch::index_select_out(slot.gatherObs,   experience.active.flatStates,       0, mbIdx);
									torch::index_select_out(slot.gatherActs,  experience.active.flatActions,      0, mbIdx);
									torch::index_select_out(slot.gatherMasks, experience.active.flatActionMasks,  0, mbIdx);
									torch::index_select_out(slot.gatherOldLp, experience.active.flatLogProbs,     0, mbIdx);
									torch::index_select_out(slot.gatherAdv,   experience.active.flatAdvantages,   0, mbIdx);
									torch::index_select_out(slot.gatherTgt,   experience.active.flatTargetValues, 0, mbIdx);
#endif
									slot.gatherDoneEvent.record(*pts.primaryGatherStream);
								}

								{
									c10::cuda::CUDAGuard pGuard(pts.peerDevice);
									{
										c10::cuda::CUDAStreamGuard cGuard(*pts.copyStream);
										slot.gatherDoneEvent.block(*pts.copyStream);
										if (slot.computeLaunched)
											slot.computeDoneEvent.block(*pts.copyStream);
										slot.obs.copy_(slot.gatherObs, /*non_blocking=*/true);
										slot.acts.copy_(slot.gatherActs, /*non_blocking=*/true);
										slot.masks.copy_(slot.gatherMasks, /*non_blocking=*/true);
										slot.oldLp.copy_(slot.gatherOldLp, /*non_blocking=*/true);
										slot.adv.copy_(slot.gatherAdv, /*non_blocking=*/true);
										slot.tgt.copy_(slot.gatherTgt, /*non_blocking=*/true);
										slot.copyDoneEvent.record(*pts.copyStream);
										slot.copyLaunched = true;
									}
									{
										c10::cuda::CUDAStreamGuard pTrainGuard(*pts.trainStream);
										slot.copyDoneEvent.block(*pts.trainStream);
										slot.trainGraph->replay();
										slot.computeDoneEvent.record(*pts.trainStream);
										slot.computeLaunched = true;
									}
								}
							}

							const size_t primaryMb = wave * totalWorkers;
							if (primaryMb < static_cast<size_t>(numMinibatches)) {
								const int64_t start = batchStart + static_cast<int64_t>(primaryMb) * config.miniBatchSize;
								staticTrainMbIndices.copy_(experience.permIndices.slice(0, start, start + config.miniBatchSize), /*non_blocking=*/true);
								trainGraph->replay();
							}
						}

						for (size_t p = 0; p < activePeers; p++) {
							auto& pts = peerTrainStates[p];
							{
								c10::cuda::CUDAGuard pGuard(pts.peerDevice);
								c10::cuda::CUDAStreamGuard pTrainGuard(*pts.trainStream);
								if (!pts.gradStagePeerViews.empty())
									at::_foreach_copy_(pts.gradStagePeerViews, pts.peerGradSources, /*non_blocking=*/true);
								pts.batchTrainDoneEvent.record(*pts.trainStream);
							}
							pts.batchTrainDoneEvent.block(*trainStream);
							if (pts.gradStagePrimary.defined() && pts.gradStagePeer.defined())
								pts.gradStagePrimary.copy_(pts.gradStagePeer, /*non_blocking=*/true);
							pts.gradCopyDoneEvent.record(*trainStream);
							if (!pts.primaryGradTargets.empty())
								torch::_foreach_add_(pts.primaryGradTargets, pts.gradStagePrimaryViews);
						}
					}

					if (!optStepGraphCaptured ||
						capturedOptPolicy != trainPolicy ||
						capturedOptCritic != trainCritic ||
						capturedOptShared != trainSharedHead) {
						CaptureOptStepGraph(trainPolicy, trainCritic, trainSharedHead);
					}

					if (optStepGraphCaptured)
						optStepGraph->replay();
					else
						RunOptStepBody(trainPolicy, trainCritic, trainSharedHead);

					if (activePeers > 0)
						primaryOptDoneEvent.record(*trainStream);
					firstBatch = false;
					batchesExecuted++;

					if (needPerBatchSync && (epoch > 0 || numFullBatches > 1)) {
						float curKLTotal = statsAccVec.select(0, 1).item<float>();
						float curClipTotal = statsAccVec.select(0, 5).item<float>();
						if (activePeers > 0) {
							for (size_t p = 0; p < activePeers; p++) {
								auto& pts = peerTrainStates[p];
								pts.statsReduceTmp.copy_(pts.statsAccVec, /*non_blocking=*/true);
								curKLTotal += pts.statsReduceTmp.select(0, 1).item<float>();
								curClipTotal += pts.statsReduceTmp.select(0, 5).item<float>();
							}
						}
						const float batchKL = (curKLTotal - prevKLSnapshot) / (float)numMinibatches;
						const float batchClip = (curClipTotal - prevClipSnapshot) / (float)numMinibatches;
						prevKLSnapshot = curKLTotal;
						prevClipSnapshot = curClipTotal;
						if (trackPostUpdate) {
							postUpdateKLSum += batchKL;
							postUpdateClipSum += batchClip;
							postUpdateBatches++;
						}
						if (batchKL > 1.5f * config.targetKL) {
							klStopped = true;
							break;
						}
					}
				}
				if (ranAnyBatch)
					epochsRun++;
			}

			if (activePeers > 0) {
				for (size_t p = 0; p < activePeers; p++) {
					auto& pts = peerTrainStates[p];
					pts.statsReduceTmp.copy_(pts.statsAccVec, /*non_blocking=*/true);
					statsAccVec.narrow(0, 0, 6).add_(pts.statsReduceTmp);
				}
			}

			if (!isFirstIteration) {
				policyModel_->CopyParamsInto(policyAfterBuf_);
				criticModel_->CopyParamsInto(criticAfterBuf_);
				torch::Tensor pDiff = policyAfterBuf_ - policyBeforeBuf_;
				torch::Tensor cDiff = criticAfterBuf_ - criticBeforeBuf_;
				statsAccVec.select(0, 6).copy_(pDiff.norm());
				statsAccVec.select(0, 7).copy_(cDiff.norm());
				std::swap(policyBeforeBuf_, policyAfterBuf_);
				std::swap(criticBeforeBuf_, criticAfterBuf_);
				statsCPU = statsAccVec.cpu();
			} else {
				statsCPU = statsAccVec.narrow(0, 0, 2).cpu();
			}
		}
		const float* s = statsCPU.const_data_ptr<float>();
		const int64_t actualMinibatches = std::max<int64_t>(1, batchesExecuted * numMinibatches);
		const float invMB = 1.0f / (float)actualMinibatches;

		const float meanEntropy = s[0] * invMB;
		const float meanKL = s[1] * invMB;
		report["Policy Entropy"] = meanEntropy;
		report["Mean KL Divergence"] = meanKL;
		if (config.targetKL > 0.0f)
			report["Epochs Run"] = (float)epochsRun;
		if (postUpdateBatches > 0) {
			report["Post-Update KL"] = postUpdateKLSum / (float)postUpdateBatches;
			report["Post-Update Clip Fraction"] = postUpdateClipSum / (float)postUpdateBatches;
		}
		if (!isFirstIteration) {
			const float meanPolicyLoss = s[2] * invMB;
			report["Policy Loss"] = meanPolicyLoss;
			report["Policy Relative Entropy Loss"] = (meanPolicyLoss != 0.0f) ? ((meanEntropy * config.entropyScale) / meanPolicyLoss) : 0.0f;
			report["Critic Loss"] = s[3] * invMB;
			if (config.useGuidingPolicy)
				report["Guiding Loss"] = s[4] * invMB;
			report["SB3 Clip Fraction"] = s[5] * invMB;
			report["Policy Update Magnitude"] = s[6];
			report["Critic Update Magnitude"] = s[7];
		}
		return;
	}
#endif
	LearnCPU(experience, report, isFirstIteration);
}

void GGL::PPOLearner::LearnCPU(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	double sumEntropy = 0, sumKL = 0, sumPolicyLoss = 0, sumCriticLoss = 0, sumGuidingLoss = 0, sumClip = 0;

	torch::Tensor policyBefore, criticBefore;
	if (!isFirstIteration) {
		policyBefore = policyModel_->CopyParams();
		criticBefore = criticModel_->CopyParams();
	}

	const bool trainPolicy = config.policyLR != 0;
	const bool trainCritic = config.criticLR != 0;
	const bool trainSharedHead = sharedModel_ && (sharedModel_->currentLR != 0) && (trainPolicy || trainCritic);

	const int64_t totalSteps = experience.active.totalSteps;
	const int64_t numFullBatches = totalSteps / config.batchSize;
	RG_ASSERT(numFullBatches > 0);
	const int64_t usableSteps = numFullBatches * config.batchSize;
	const int64_t totalMinibatches = (int64_t)config.epochs * numFullBatches * (config.batchSize / config.miniBatchSize);
	const float batchSizeRatio = (float)config.miniBatchSize / (float)config.batchSize;
	const bool directFullView = (numFullBatches == 1 && config.miniBatchSize == totalSteps);

	const float maxGradNorm = config.maxGradNorm;
	const float vfCoef = config.vfCoef;
	const float huberDelta = config.criticHuberDelta;
	const bool trackPostUpdate = (config.epochs > 1 || numFullBatches > 1);
	double postUpdateKLSum = 0.0;
	double postUpdateClipSum = 0.0;
	int64_t postUpdateRows = 0;
	int64_t rowsProcessed = 0;
	int epochsRun = 0;
	bool klStopped = false;

	auto computeClipCoefCPU = [](const std::vector<torch::Tensor>& params, float maxNorm) -> float {
		if (maxNorm <= 0.0f || params.empty())
			return 1.0f;
		double sumSq = 0.0;
		for (const auto& p : params) {
			const auto& g = p.grad();
			if (g.defined())
				sumSq += CPUKernels::ComputeGradNormSqAVX2(g.const_data_ptr<float>(), g.numel());
		}
		const float totalNorm = (float)std::sqrt(sumSq);
		return (totalNorm > maxNorm) ? (maxNorm / (totalNorm + 1e-6f)) : 1.0f;
	};

	// Wave 4A: L2-tiled (B=64) Fused AVX2+FMA Forward + Loss + Backward + Gather-on-the-fly CPU training
	if (!config.useGuidingPolicy && experience.active.flatStates.is_cpu() && experience.active.flatStates.scalar_type() == torch::kFloat32) {
		CPUKernels::TrainMLPView* sharedView = sharedModel_ ? &sharedModel_->GetOrBuildTrainView() : nullptr;
		CPUKernels::TrainMLPView* policyView = trainPolicy ? &policyModel_->GetOrBuildTrainView() : nullptr;
		CPUKernels::TrainMLPView* criticView = trainCritic ? &criticModel_->GetOrBuildTrainView() : nullptr;

		if ((!sharedView || sharedView->valid) && (!policyView || policyView->valid) && (!criticView || criticView->valid)) {
			const float* flatObs      = experience.active.flatStates.const_data_ptr<float>();
			const int64_t* flatActs   = experience.active.flatActions.const_data_ptr<int64_t>();
			const uint8_t* flatMasks  = experience.active.flatActionMasks.const_data_ptr<uint8_t>();
			const float* flatOldLp    = experience.active.flatLogProbs.const_data_ptr<float>();
			const float* flatAdv      = experience.active.flatAdvantages.const_data_ptr<float>();
			const float* flatTgt      = experience.active.flatTargetValues.const_data_ptr<float>();

			const int64_t A = numActions;
			const float invTemp = 1.0f / config.policyTemperature;
			const float wOverBatch = 1.0f / (float)config.batchSize;
			const float twoOverBatch = 2.0f / (float)config.batchSize;
			const float entScale = config.entropyScale;
			const float clipR = config.clipRange;
			const float clipLow = 1.0f - clipR;
			const float clipHigh = 1.0f + clipR;
			const bool maskEnt = config.maskEntropy;
			const int sharedOutDim = sharedView ? sharedView->layers.back().outDim : obsSize;

			constexpr int TILE_B = 64;
			const int totalTiles = (int)((config.batchSize + TILE_B - 1) / TILE_B);
			const int numWorkers = std::min<int>(RLGC::g_ThreadPool.GetNumThreads(), totalTiles);

			if ((int)cpuWorkerPool_.size() < numWorkers)
				cpuWorkerPool_.resize((size_t)numWorkers);

			for (int w = 0; w < numWorkers; w++) {
				auto& ws = cpuWorkerPool_[w];
				ws.ent = ws.pol = ws.kl = ws.clip = ws.critSq = 0.0;
				auto ensureGradVec = [](std::vector<CPUKernels::LayerGradAccum>& gs, const CPUKernels::TrainMLPView& view) {
					bool mismatch = (gs.size() != view.layers.size());
					if (!mismatch) {
						for (size_t l = 0; l < view.layers.size(); l++) {
							const auto& lv = view.layers[l];
							if (gs[l].dWeight.size() != (size_t)lv.outDim * lv.inDim) {
								mismatch = true;
								break;
							}
						}
					}
					if (mismatch) {
						gs.resize(view.layers.size());
						for (size_t l = 0; l < view.layers.size(); l++)
							gs[l].ResizeZero(view.layers[l]);
					}
				};
				if (sharedView) {
					ws.sharedState.Ensure(*sharedView, TILE_B);
					if (trainSharedHead)
						ensureGradVec(ws.sharedGrads, *sharedView);
					ws.dShared.resize((size_t)TILE_B * sharedOutDim);
				}
				if (policyView) {
					ws.policyState.Ensure(*policyView, TILE_B);
					ensureGradVec(ws.policyGrads, *policyView);
					ws.dLogits.resize((size_t)TILE_B * A);
				}
				if (criticView) {
					ws.criticState.Ensure(*criticView, TILE_B);
					ensureGradVec(ws.criticGrads, *criticView);
					ws.dVals.resize((size_t)TILE_B);
				}
				if (!directFullView) {
					ws.tileObs.resize((size_t)TILE_B * obsSize);
					ws.tileMasks.resize((size_t)TILE_B * A);
					ws.tileActs.resize((size_t)TILE_B);
					ws.tileOldLp.resize((size_t)TILE_B);
					ws.tileAdv.resize((size_t)TILE_B);
					ws.tileTgt.resize((size_t)TILE_B);
				}
			}

			for (int epoch = 0; epoch < config.epochs && !klStopped; epoch++) {
				if (!directFullView)
					experience.ShuffleIndices();
				const int64_t* permPtr = directFullView ? nullptr : experience.permIndices.const_data_ptr<int64_t>();

				bool ranAnyBatch = false;
				for (int64_t batchStart = 0; batchStart < usableSteps; batchStart += config.batchSize) {
					ranAnyBatch = true;
					// Overwrite grads on worker 0 to skip ZeroGrads memset pass.
					if (sharedView && sharedModel_->cpuTrainVersion != sharedModel_->cpuWeightVersion) {
						sharedView->RefreshWeights();
						sharedModel_->cpuTrainVersion = sharedModel_->cpuWeightVersion;
					}
					if (policyView && policyModel_->cpuTrainVersion != policyModel_->cpuWeightVersion) {
						policyView->RefreshWeights();
						policyModel_->cpuTrainVersion = policyModel_->cpuWeightVersion;
					}
					if (criticView && criticModel_->cpuTrainVersion != criticModel_->cpuWeightVersion) {
						criticView->RefreshWeights();
						criticModel_->cpuTrainVersion = criticModel_->cpuWeightVersion;
					}

					double prevKLTotal = 0.0, prevClipTotal = 0.0;
					for (int w = 0; w < numWorkers; w++) {
						prevKLTotal += cpuWorkerPool_[w].kl;
						prevClipTotal += cpuWorkerPool_[w].clip;
					}

					auto runWorkerRange = [&](int wIdx) {
						auto& ws = cpuWorkerPool_[wIdx];
						if (trainSharedHead)
							for (auto& lg : ws.sharedGrads) lg.Zero();
						if (policyView)
							for (auto& lg : ws.policyGrads) lg.Zero();
						if (criticView)
							for (auto& lg : ws.criticGrads) lg.Zero();

						const int tBegin = (wIdx * totalTiles) / numWorkers;
						const int tEnd = ((wIdx + 1) * totalTiles) / numWorkers;

						for (int t = tBegin; t < tEnd; t++) {
							const int64_t rStart = (int64_t)t * TILE_B;
							const int B = (int)std::min<int64_t>(TILE_B, config.batchSize - rStart);

							const float* xObs;
							const uint8_t* xMasks;
							const int64_t* xActs;
							const float* xOldLp;
							const float* xAdv;
							const float* xTgt;

							if (directFullView) {
								const int64_t baseRow = batchStart + rStart;
								xObs   = flatObs   + baseRow * obsSize;
								xMasks = flatMasks + baseRow * A;
								xActs  = flatActs  + baseRow;
								xOldLp = flatOldLp + baseRow;
								xAdv   = flatAdv   + baseRow;
								xTgt   = flatTgt   + baseRow;
							} else {
								const int64_t* idxSlice = permPtr + batchStart + rStart;
								float* dstO = ws.tileObs.data();
								uint8_t* dstM = ws.tileMasks.data();
								for (int r = 0; r < B; r++) {
									const int64_t row = idxSlice[r];
									std::memcpy(dstO + (size_t)r * obsSize, flatObs + (size_t)row * obsSize, (size_t)obsSize * sizeof(float));
									std::memcpy(dstM + (size_t)r * A, flatMasks + (size_t)row * A, (size_t)A);
									ws.tileActs[r]  = flatActs[row];
									ws.tileOldLp[r] = flatOldLp[row];
									ws.tileAdv[r]   = flatAdv[row];
									ws.tileTgt[r]   = flatTgt[row];
								}
								xObs   = dstO;
								xMasks = dstM;
								xActs  = ws.tileActs.data();
								xOldLp = ws.tileOldLp.data();
								xAdv   = ws.tileAdv.data();
								xTgt   = ws.tileTgt.data();
							}

							const float* featIn = sharedView
								? CPUKernels::ForwardMLPTrainTile(*sharedView, xObs, B, ws.sharedState)
								: xObs;

							float* dPolIn = nullptr;
							if (policyView) {
								const float* logits = CPUKernels::ForwardMLPTrainTile(*policyView, featIn, B, ws.policyState);
								CPUKernels::ComputePolicyTileLossAndGrad(
									logits, xMasks, xActs, xOldLp, xAdv,
									B, A, invTemp, wOverBatch, entScale, clipLow, clipHigh, clipR, maskEnt,
									ws.dLogits.data(), ws.ent, ws.pol, ws.kl, ws.clip
								);
								dPolIn = CPUKernels::BackwardMLPTrainTile(
									*policyView, featIn, B, ws.policyState, ws.dLogits.data(), ws.policyGrads, trainSharedHead
								);
							}

							float* dCritIn = nullptr;
							if (criticView) {
								const float* vals = CPUKernels::ForwardMLPTrainTile(*criticView, featIn, B, ws.criticState);
								float* dv = ws.dVals.data();
								double critErr = 0.0;
								const float critScale = vfCoef * wOverBatch;
								for (int r = 0; r < B; r++) {
									const float diff = vals[r] - xTgt[r];
									const float absDiff = std::abs(diff);
									if (huberDelta > 0.0f) {
										if (absDiff <= huberDelta) {
											critErr += 0.5 * (double)diff * (double)diff;
											dv[r] = critScale * diff;
										} else {
											critErr += (double)huberDelta * ((double)absDiff - 0.5 * (double)huberDelta);
											dv[r] = critScale * ((diff >= 0.0f) ? huberDelta : -huberDelta);
										}
									} else {
										critErr += (double)diff * (double)diff;
										dv[r] = vfCoef * twoOverBatch * diff;
									}
								}
								ws.critSq += critErr;
								dCritIn = CPUKernels::BackwardMLPTrainTile(
									*criticView, featIn, B, ws.criticState, dv, ws.criticGrads, trainSharedHead
								);
							}

							if (trainSharedHead) {
								float* dSharedPtr = nullptr;
								if (dPolIn && dCritIn) {
									const size_t nEl = (size_t)B * sharedOutDim;
									float* ds = ws.dShared.data();
#if defined(__AVX2__)
									size_t k = 0;
									for (; k + 8 <= nEl; k += 8)
										_mm256_storeu_ps(ds + k, _mm256_add_ps(_mm256_loadu_ps(dPolIn + k), _mm256_loadu_ps(dCritIn + k)));
									for (; k < nEl; k++) ds[k] = dPolIn[k] + dCritIn[k];
#else
									for (size_t k = 0; k < nEl; k++) ds[k] = dPolIn[k] + dCritIn[k];
#endif
									dSharedPtr = ds;
								} else {
									dSharedPtr = dPolIn ? dPolIn : dCritIn;
								}
								if (dSharedPtr) {
									CPUKernels::BackwardMLPTrainTile(
										*sharedView, xObs, B, ws.sharedState, dSharedPtr, ws.sharedGrads, false
									);
								}
							}
						}
					};

					if (numWorkers > 1)
						RLGC::g_ThreadPool.StartBatchedJobsRange(0, numWorkers, runWorkerRange, false);
					else
						runWorkerRange(0);

					for (int w = 0; w < numWorkers; w++) {
						const auto& ws = cpuWorkerPool_[w];
						const bool overwrite = (w == 0);
						if (policyView)
							CPUKernels::CommitWorkerGradsToTorch(*policyView, ws.policyGrads, overwrite);
						if (criticView)
							CPUKernels::CommitWorkerGradsToTorch(*criticView, ws.criticGrads, overwrite);
						if (trainSharedHead && sharedView)
							CPUKernels::CommitWorkerGradsToTorch(*sharedView, ws.sharedGrads, overwrite);
					}

					// Fold grad-norm clip scale directly into FusedAdamStepCPU (skips ScaleTensorAVX2 DRAM pass).
					if (trainPolicy)
						policyModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(policyParams_, maxGradNorm));
					if (trainCritic)
						criticModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(criticParams_, maxGradNorm));
					if (trainSharedHead)
						sharedModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(sharedParams_, maxGradNorm));

					rowsProcessed += config.batchSize;
					double curKLTotal = 0.0, curClipTotal = 0.0;
					for (int w = 0; w < numWorkers; w++) {
						curKLTotal += cpuWorkerPool_[w].kl;
						curClipTotal += cpuWorkerPool_[w].clip;
					}
					const double batchKL = (curKLTotal - prevKLTotal) / (double)config.batchSize;
					if (trackPostUpdate && (epoch > 0 || numFullBatches > 1)) {
						postUpdateKLSum += (curKLTotal - prevKLTotal);
						postUpdateClipSum += (curClipTotal - prevClipTotal);
						postUpdateRows += config.batchSize;
					}
					if (config.targetKL > 0.0f && (epoch > 0 || numFullBatches > 1) && batchKL > 1.5 * (double)config.targetKL) {
						klStopped = true;
						break;
					}
				}
				if (ranAnyBatch)
					epochsRun++;
			}

			double totalEnt = 0.0, totalPol = 0.0, totalKL = 0.0, totalClip = 0.0, totalCritSq = 0.0;
			for (int w = 0; w < numWorkers; w++) {
				totalEnt    += cpuWorkerPool_[w].ent;
				totalPol    += cpuWorkerPool_[w].pol;
				totalKL     += cpuWorkerPool_[w].kl;
				totalClip   += cpuWorkerPool_[w].clip;
				totalCritSq += cpuWorkerPool_[w].critSq;
			}
			const double invRows = 1.0 / (double)std::max<int64_t>(1, rowsProcessed);
			const double meanEntropy = totalEnt * invRows;
			const double meanPolicyLoss = totalPol * invRows;

			report["Policy Entropy"] = meanEntropy;
			report["Mean KL Divergence"] = totalKL * invRows;
			if (config.targetKL > 0.0f)
				report["Epochs Run"] = (float)epochsRun;
			if (postUpdateRows > 0) {
				report["Post-Update KL"] = postUpdateKLSum / (double)postUpdateRows;
				report["Post-Update Clip Fraction"] = postUpdateClipSum / (double)postUpdateRows;
			}
			if (!isFirstIteration) {
				auto policyAfter = policyModel_->CopyParams();
				auto criticAfter = criticModel_->CopyParams();
				report["Policy Loss"] = meanPolicyLoss;
				report["Policy Relative Entropy Loss"] = (meanPolicyLoss != 0.0) ? ((meanEntropy * config.entropyScale) / meanPolicyLoss) : 0.0;
				report["Critic Loss"] = totalCritSq * invRows;
				report["SB3 Clip Fraction"] = totalClip * invRows;
				report["Policy Update Magnitude"] = (policyBefore - policyAfter).norm().item<float>();
				report["Critic Update Magnitude"] = (criticBefore - criticAfter).norm().item<float>();
			}
			return;
		}
	}

	if (!directFullView)
		EnsureCPUMinibatchBuffers(config.miniBatchSize);

	torch::Tensor policyStatsOut = torch::empty({ 4 }, torch::kFloat32);

	const int64_t numMinibatches = config.batchSize / config.miniBatchSize;
	int64_t minibatchesExecuted = 0;
	for (int epoch = 0; epoch < config.epochs && !klStopped; epoch++) {
		if (!directFullView)
			experience.ShuffleIndices();

		bool ranAnyBatch = false;
		for (int64_t batchStart = 0; batchStart < usableSteps; batchStart += config.batchSize) {
			ranAnyBatch = true;
			models.ZeroGradsFor(trainPolicy, trainCritic, trainSharedHead, /*setToNone=*/false);
			const double prevBatchKL = sumKL;
			const double prevBatchClip = sumClip;

			for (int64_t mbs = 0; mbs < config.batchSize; mbs += config.miniBatchSize) {
				torch::Tensor obs, acts, actionMasks, oldProbs, advantages, targetValues;
				if (directFullView) {
					obs          = experience.active.flatStates;
					acts         = experience.active.flatActions;
					actionMasks  = experience.active.flatActionMasks;
					oldProbs     = experience.active.flatLogProbs;
					advantages   = experience.active.flatAdvantages;
					targetValues = experience.active.flatTargetValues;
				} else {
					experience.FillMinibatch(
						batchStart + mbs, config.miniBatchSize,
						staticTrainObs, staticTrainActs, staticTrainMasks,
						staticTrainOldLogProbs, staticTrainAdvantages, staticTrainTargetVals
					);
					obs          = staticTrainObs;
					acts         = staticTrainActs;
					actionMasks  = staticTrainMasks;
					oldProbs     = staticTrainOldLogProbs;
					advantages   = staticTrainAdvantages;
					targetValues = staticTrainTargetVals;
				}

				torch::Tensor sharedOut;
				if (sharedModel_ && (trainPolicy || trainCritic))
					sharedOut = sharedModel_->Forward(obs, false);

				torch::Tensor policyIn = sharedOut.defined() ? sharedOut : obs;
				torch::Tensor criticIn = sharedOut.defined() ? sharedOut : obs;

				torch::Tensor ppoLoss;
				if (trainPolicy) {
					if (!config.useGuidingPolicy) {
						auto logits = policyModel_->Forward(policyIn, false);
						ppoLoss = FusedCPUPPOPolicyHead::apply(
							logits, actionMasks, acts, oldProbs, advantages, policyStatsOut,
							(double)config.policyTemperature,
							(double)config.entropyScale,
							(double)config.clipRange,
							(double)batchSizeRatio,
							config.maskEntropy
						);
						const float* sp = policyStatsOut.const_data_ptr<float>();
						sumEntropy    += sp[0];
						sumPolicyLoss += sp[1];
						sumKL         += sp[2];
						sumClip       += sp[3];
					} else {
						auto validMasks = actionMasks.ne(0);
						constexpr float ACTION_MIN_PROB = 1e-11f;
						constexpr float ACTION_DISABLED_LOGIT = -1e10f;

						auto logits = policyModel_->Forward(policyIn, false);
						if (config.policyTemperature != 1.0f)
							logits = logits / config.policyTemperature;
						auto probs = torch::softmax(logits.masked_fill(validMasks.logical_not(), ACTION_DISABLED_LOGIT), -1)
							.clamp(ACTION_MIN_PROB, 1.0f);
						auto logProbsAll = probs.log();
						auto logProbs = logProbsAll.gather(-1, acts.unsqueeze(-1)).view_as(oldProbs);
						auto entropy = ComputeEntropyFromLogProbs(probs, logProbsAll, validMasks, config.maskEntropy);
						sumEntropy += entropy.detach().item<float>();

						auto logRatio = torch::clamp(logProbs - oldProbs, -20.0f, 20.0f);
						auto ratio = torch::exp(logRatio);
						auto clipped = torch::clamp(ratio, 1.0f - config.clipRange, 1.0f + config.clipRange);
						auto policyLoss = -torch::min(ratio * advantages, clipped * advantages).mean();
						sumPolicyLoss += policyLoss.detach().item<float>();

						ppoLoss = (policyLoss - entropy * config.entropyScale) * batchSizeRatio;

						torch::Tensor guidingProbs, guidingLogProbs;
						{
							RG_NO_GRAD;
							guidingProbs = InferPolicyProbsFromModels(guidingPolicyModels, obs, actionMasks, config.policyTemperature, false);
							guidingLogProbs = guidingProbs.log();
						}
						// Forward KL: KL(guide || policy)
						auto guidingLoss = (guidingProbs * (guidingLogProbs - logProbsAll)).sum(-1).mean();
						sumGuidingLoss += guidingLoss.detach().item<float>();
						ppoLoss = ppoLoss + guidingLoss * (config.guidingStrength * batchSizeRatio);

						{
							RG_NO_GRAD;
							auto detRatio = ratio.detach();
							sumKL += ((detRatio - 1.0f) - logRatio.detach()).mean().item<float>();
							sumClip += ((detRatio - 1.0f).abs() > config.clipRange).to(torch::kFloat32).mean().item<float>();
						}
					}
				}

				torch::Tensor criticLoss;
				if (trainCritic) {
					auto vals = criticModel_->Forward(criticIn, false).flatten().view_as(targetValues);
					auto criticLossScalar = (huberDelta > 0.0f)
						? torch::huber_loss(vals, targetValues, torch::Reduction::Mean, static_cast<double>(huberDelta))
						: torch::mse_loss(vals, targetValues);
					criticLoss = criticLossScalar * (vfCoef * batchSizeRatio);
					sumCriticLoss += criticLossScalar.detach().item<float>();
				}

				if (trainPolicy && trainCritic) {
					(ppoLoss + criticLoss).backward();
				} else {
					if (trainPolicy) ppoLoss.backward();
					if (trainCritic) criticLoss.backward();
				}
				minibatchesExecuted++;
			}

			if (trainPolicy)
				policyModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(policyParams_, maxGradNorm));
			if (trainCritic)
				criticModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(criticParams_, maxGradNorm));
			if (trainSharedHead)
				sharedModel_->StepOptimCPUWithGradScale(computeClipCoefCPU(sharedParams_, maxGradNorm));

			const double batchKL = (sumKL - prevBatchKL) / (double)std::max<int64_t>(1, numMinibatches);
			const double batchClip = (sumClip - prevBatchClip) / (double)std::max<int64_t>(1, numMinibatches);
			if (trackPostUpdate && (epoch > 0 || numFullBatches > 1)) {
				postUpdateKLSum += batchKL;
				postUpdateClipSum += batchClip;
				postUpdateRows++;
			}
			if (config.targetKL > 0.0f && (epoch > 0 || numFullBatches > 1) && batchKL > 1.5 * (double)config.targetKL) {
				klStopped = true;
				break;
			}
		}
		if (ranAnyBatch)
			epochsRun++;
	}

	const double invMB = 1.0 / (double)std::max<int64_t>(1, minibatchesExecuted);
	const double meanEntropy = sumEntropy * invMB;
	const double meanPolicyLoss = sumPolicyLoss * invMB;

	report["Policy Entropy"] = meanEntropy;
	report["Mean KL Divergence"] = sumKL * invMB;
	if (config.targetKL > 0.0f)
		report["Epochs Run"] = (float)epochsRun;
	if (postUpdateRows > 0) {
		report["Post-Update KL"] = postUpdateKLSum / (double)postUpdateRows;
		report["Post-Update Clip Fraction"] = postUpdateClipSum / (double)postUpdateRows;
	}
	if (!isFirstIteration) {
		auto policyAfter = policyModel_->CopyParams();
		auto criticAfter = criticModel_->CopyParams();
		report["Policy Loss"] = meanPolicyLoss;
		report["Policy Relative Entropy Loss"] = (meanPolicyLoss != 0.0) ? ((meanEntropy * config.entropyScale) / meanPolicyLoss) : 0.0;
		report["Critic Loss"] = sumCriticLoss * invMB;
		if (config.useGuidingPolicy)
			report["Guiding Loss"] = sumGuidingLoss * invMB;
		report["SB3 Clip Fraction"] = sumClip * invMB;
		report["Policy Update Magnitude"] = (policyBefore - policyAfter).norm().item<float>();
		report["Critic Update Magnitude"] = (criticBefore - criticAfter).norm().item<float>();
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
	torch::Tensor oldProbs, oldLogProbs;
	{
		RG_NO_GRAD;
		oldProbs = InferPolicyProbsFromModels(oldModels, oldObs, oldActionMasks, config.policyTemperature, false);
		oldLogProbs = oldProbs.log();
		report["Old Policy Entropy"] = ComputeEntropyFromLogProbs(oldProbs, oldLogProbs, oldActionMasks.to(torch::kBool), config.maskEntropy).detach().cpu().item<float>();
		if (actionMaps.defined()) {
			oldProbs = oldProbs.gather(1, actionMaps);
			oldLogProbs = oldProbs.log();
		}
	}

	ModelSet policyModels = GetPolicyModels();
	std::vector<std::pair<Model*, float>> savedLRs;
	for (auto& model : policyModels) {
		savedLRs.emplace_back(model, model->currentLR);
		model->SetOptimLR(tlConfig.lr);
	}

	auto policyBefore = models["policy"]->CopyParams();

	for (int i = 0; i < tlConfig.epochs; i++) {
		policyModels.ZeroGrads(/*setToNone=*/false);
		torch::Tensor newProbs = InferPolicyProbsFromModels(models, newObs, newActionMasks, config.policyTemperature, false);
		torch::Tensor transferLearnLoss;
		if (tlConfig.useKLDiv) {
			// True forward KL: sum P_old * (log P_old - log P_new) over actions
			transferLearnLoss = (oldProbs * (oldLogProbs - newProbs.log())).sum(-1).mean() * tlConfig.lossScale;
		} else {
			transferLearnLoss = (oldProbs - newProbs).abs().pow(tlConfig.lossExponent).mean() * tlConfig.lossScale;
		}

		if (i == 0) {
			RG_NO_GRAD;
			torch::Tensor matchingActionsMask = (newProbs.detach().argmax(-1) == oldProbs.detach().argmax(-1));
			report["Transfer Learn Accuracy"] = matchingActionsMask.to(torch::kFloat).mean().cpu().item<float>();
			report["Transfer Learn Loss"] = transferLearnLoss.detach().cpu().item<float>();
			report["Policy Entropy"] = ComputeEntropyFromLogProbs(newProbs, newProbs.log(), newActionMasks.to(torch::kBool), config.maskEntropy).detach().cpu().item<float>();
		}

		transferLearnLoss.backward();
		if (config.maxGradNorm > 0.0f) {
			for (auto& model : policyModels) {
				auto params = model->parameters();
				if (device.is_cpu()) {
					RawClipGradNormCPU(params, config.maxGradNorm);
				}
#ifdef RG_CUDA_SUPPORT
				else {
					std::vector<torch::Tensor> gs;
					GraphSafeClipGradNorm(params, gs, config.maxGradNorm);
				}
#endif
			}
		}
		policyModels.StepOptims();
	}

	for (auto& entry : savedLRs)
		entry.first->SetOptimLR(entry.second);

	auto policyAfter = models["policy"]->CopyParams();
	report["Policy Update Magnitude"] = (policyBefore - policyAfter).norm().item<float>();
}

void GGL::PPOLearner::SaveTo(std::filesystem::path folderPath) {
	models.Save(folderPath);
}

void GGL::PPOLearner::LoadFrom(std::filesystem::path folderPath) {
	if (!std::filesystem::is_directory(folderPath))
		RG_ERR_CLOSE("PPOLearner:LoadFrom(): Path " << folderPath << " is not a valid directory");

	models.Load(folderPath, true, true);
	SetLearningRates(config.policyLR, config.criticLR);
	hasPrevParamsSnapshot_ = false;
	identityPermTotalSteps_ = -1;
#ifdef RG_CUDA_SUPPORT
	InvalidateGraphs();
#endif
}

void GGL::PPOLearner::SetPolicyTemperature(float temp) {
	if (temp <= 0.0f || temp == config.policyTemperature)
		return;
	config.policyTemperature = temp;
}

void GGL::PPOLearner::SetEntropyScale(float scale) {
	if (scale < 0.0f || scale == config.entropyScale)
		return;
	config.entropyScale = scale;
}

bool GGL::PPOLearner::RescaleCriticOutput(float alpha) {
	if (!criticModel_ || !std::isfinite(alpha) || alpha <= 0.0f || std::abs(alpha - 1.0f) < 1e-4f)
		return false;
	bool changed = false;
#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda() && trainStream) {
		c10::cuda::CUDAGuard devGuard(device);
		c10::cuda::CUDAStreamGuard streamGuard(*trainStream);
		changed = criticModel_->RescaleOutputLayer(alpha, true);
	} else
#endif
	{
		changed = criticModel_->RescaleOutputLayer(alpha, true);
	}
	if (changed)
		hasPrevParamsSnapshot_ = false;
	return changed;
}

void GGL::PPOLearner::SetLearningRates(float policyLR, float criticLR) {
	config.policyLR = policyLR;
	config.criticLR = criticLR;

#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda() && trainStream) {
		c10::cuda::CUDAGuard devGuard(device);
		c10::cuda::CUDAStreamGuard streamGuard(*trainStream);
		models["policy"]->SetOptimLR(policyLR);
		models["critic"]->SetOptimLR(criticLR);
		if (models["shared_head"])
			models["shared_head"]->SetOptimLR(RS_MIN(policyLR, criticLR));
	} else
#endif
	{
		models["policy"]->SetOptimLR(policyLR);
		models["critic"]->SetOptimLR(criticLR);
		if (models["shared_head"])
			models["shared_head"]->SetOptimLR(RS_MIN(policyLR, criticLR));
	}

#ifdef RG_CUDA_SUPPORT
	for (size_t p = 0; p < peerModels.size(); p++) {
		auto& pm = peerModels[p];
		Model* pPolicy = pm["policy"];
		Model* pCritic = pm["critic"];
		Model* pShared = pm["shared_head"];
		if (!pPolicy && !pCritic && !pShared)
			continue;
		torch::Device peerDev = pPolicy ? pPolicy->device : (pCritic ? pCritic->device : pShared->device);
		if (peerDev.is_cuda()) {
			c10::cuda::CUDAGuard pGuard(peerDev);
			std::optional<c10::cuda::CUDAStreamGuard> pStreamGuard;
			if (p < peerTrainStates.size() && peerTrainStates[p].trainStream)
				pStreamGuard.emplace(*peerTrainStates[p].trainStream);
			if (pPolicy) pPolicy->SetOptimLR(policyLR);
			if (pCritic) pCritic->SetOptimLR(criticLR);
			if (pShared) pShared->SetOptimLR(RS_MIN(policyLR, criticLR));
		} else {
			if (pPolicy) pPolicy->SetOptimLR(policyLR);
			if (pCritic) pCritic->SetOptimLR(criticLR);
			if (pShared) pShared->SetOptimLR(RS_MIN(policyLR, criticLR));
		}
	}
#endif

	RG_LOG("PPOLearner: " << RS_STR(std::scientific << "Set learning rate to [" << policyLR << ", " << criticLR << "]"));
}

GGL::ModelSet GGL::PPOLearner::GetPolicyModels() {
	ModelSet result = {};
	for (Model* model : models) {
		if (std::strcmp(model->modelName, "critic") == 0)
			continue;
		result.Add(model);
	}
	return result;
}
