#pragma once
#include "ExperienceBuffer.h"
#include "GAE.h"
#include <GigaLearnCPP/Util/Report.h>
#include <GigaLearnCPP/Util/Timer.h>
#include <GigaLearnCPP/PPO/PPOLearnerConfig.h>
#include <GigaLearnCPP/PPO/TransferLearnConfig.h>

#include "../Util/Models.h"

#include <torch/optim/adam.h>
#include <torch/nn/modules/loss.h>
#include <torch/nn/modules/container/sequential.h>

#include <array>
#include <memory>

namespace GGL {

	class PPOLearner {
	public:
		ModelSet models = {};
		ModelSet guidingPolicyModels = {};
		std::vector<ModelSet> peerModels = {};
		std::vector<ModelSet> peerGuidingModels = {};

		PPOLearnerConfig config;
		torch::Device device;
		int obsSize;
		int numActions;

		PPOLearner(
			int obsSize, int numActions,
			PPOLearnerConfig config, torch::Device device
		);
		~PPOLearner();
		void SyncPeerModels(size_t activePeerCount);
		void ReducePeerGradients(size_t activePeerCount);

		static void MakeModels(
			bool makeCritic,
			int obsSize, int numActions,
			PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
			torch::Device device,
			ModelSet& outModels,
			bool allocateOptim = true,
			bool useOrthogonalInit = false
		);

		void InferActions(torch::Tensor obs, torch::Tensor actionMasks, torch::Tensor* outActions, torch::Tensor* outLogProbs, ModelSet* models = NULL);
		torch::Tensor InferCritic(torch::Tensor obs);

		static torch::Tensor InferPolicyProbsFromModels(
			ModelSet& models,
			torch::Tensor obs, torch::Tensor actionMasks,
			float temperature,
			bool halfPrec
		);
		static void InferActionsFromModels(
			ModelSet& models,
			torch::Tensor obs, torch::Tensor actionMasks,
			bool deterministic, float temperature, bool halfPrec,
			torch::Tensor* outActions, torch::Tensor* outLogProbs
		);

		void InferRolloutStepCPU(
			const torch::Tensor& obs,
			const torch::Tensor& actionMasks,
			torch::Tensor& outActionsI64,
			int32_t* outActionsI32Ptr,
			torch::Tensor& outLogProbs,
			torch::Tensor& outValues,
			std::mt19937_64& rng
		);

		void InferRolloutStepCPURaw(
			const float* obsPtr,
			const uint8_t* maskPtr,
			int64_t* outActionsI64Ptr,
			int32_t* outActionsI32Ptr,
			float* outLogProbsPtr,
			float* outValuesPtr,
			int64_t numPlayers,
			std::mt19937_64& rng
		);

		void Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration);

		void TransferLearn(
			ModelSet& oldModels,
			torch::Tensor newObs, torch::Tensor oldObs,
			torch::Tensor newActionMasks, torch::Tensor oldActionMasks,
			torch::Tensor actionMaps,
			Report& report,
			const TransferLearnConfig& transferLearnConfig
		);

		void SaveTo(std::filesystem::path folderPath);
		void LoadFrom(std::filesystem::path folderPath);
		void SetPolicyTemperature(float temp);
		void SetEntropyScale(float scale);
		void SetLearningRates(float policyLR, float criticLR);
		bool RescaleCriticOutput(float alpha);
		ModelSet GetPolicyModels();

#ifdef RG_CUDA_SUPPORT
		struct InferGroupBuffers {
			int64_t groupPlayers = 0;
			int64_t playerStart = 0;
			torch::Tensor staticObs;
			torch::Tensor staticNormObs;
			torch::Tensor staticActionMasks;
			torch::Tensor staticUniformNoise;
			torch::Tensor staticActionsI64;
			torch::Tensor staticActionsI32;
			torch::Tensor staticLogProbs;
			torch::Tensor staticValues;
			torch::Tensor gpuInvTemp;
			torch::Tensor gpuRngCounter;
			float appliedInvTemp = 0.0f;
			// Reusable per-group staging for oldVersion path
			torch::Tensor oldStagingRew;
			torch::Tensor oldStagingTerm;
		};

		void InitRolloutPipeline(int group0Players, int group1Players, bool standardizeObs);
		void UpdateObsNormStatsAsync(int groupIdx, const torch::Tensor& cpuMeanStd);
		void SyncTrainToLastObsNorm(torch::Tensor& outMeanGPU, torch::Tensor& outStdGPU) const;
		c10::cuda::CUDAEvent& GetInferCopyDoneEvent(int groupIdx) { return inferCopyDoneEvents[groupIdx]; }
		c10::cuda::CUDAEvent& GetRewTermH2DEvent(int groupIdx) { return rewTermH2DEvents[groupIdx]; }
		void LaunchGroupInferAsync(
			int groupIdx,
			int64_t stepIdx,
			const torch::Tensor& cpuObs,
			const torch::Tensor& cpuMasks,
			torch::Tensor& cpuActionsOut,
			ExperienceBuffer& expBuf,
			ModelSet* oldVersionModels = nullptr,
			const torch::Tensor& groupOldMask = {},
			const torch::Tensor& groupNewLocalIdx = {},
			int64_t dstPlayerOffset = -1
		);
		void UploadGroupRewardsTerminalsAsync(
			int groupIdx,
			int64_t stepIdx,
			const torch::Tensor& cpuRewards,
			const torch::Tensor& cpuTerminals,
			ExperienceBuffer& expBuf,
			const torch::Tensor& groupNewLocalIdx = {},
			int64_t dstPlayerOffset = -1
		);
		void WaitForGroupActions(int groupIdx);
		void WaitForGroupRewTermH2D(int groupIdx);
		void SyncRolloutStreams();
		void InferCriticBatchedGPU(const torch::Tensor& obs, torch::Tensor& outVals);
		void InvalidateGraphs();

		c10::cuda::CUDAStream& GetH2DStream() { return *h2dStream; }
		c10::cuda::CUDAStream& GetTrainStream() { return *trainStream; }
		GAE::CudaGraphState& GetGAEGraphState() { return gaeGraphState; }
#endif

	private:
		void LearnCPU(ExperienceBuffer& experience, Report& report, bool isFirstIteration);

		torch::Tensor
			staticTrainObs,
			staticTrainActs,
			staticTrainMasks,
			staticTrainOldLogProbs,
			staticTrainAdvantages,
			staticTrainTargetVals;

		std::vector<torch::Tensor> policyParams_, criticParams_, sharedParams_;
		std::vector<torch::Tensor> policyGradsScratch_, criticGradsScratch_, sharedGradsScratch_;
		Model* sharedModel_ = nullptr;
		Model* policyModel_ = nullptr;
		Model* criticModel_ = nullptr;
		bool hasPrevParamsSnapshot_ = false;
		int64_t identityPermTotalSteps_ = -1;
		std::vector<float> cpuScratchA_, cpuScratchB_, cpuSharedOut_, cpuLogits_, cpuSoftmaxRow_;

		void EnsureCPUMinibatchBuffers(int64_t miniBatchSize);
		static void GraphSafeClipGradNorm(const std::vector<torch::Tensor>& params, std::vector<torch::Tensor>& gradScratch, float maxNorm);
		static void RawClipGradNormCPU(const std::vector<torch::Tensor>& params, float maxNorm);

#ifdef RG_CUDA_SUPPORT
		void InitCUDAState();
		void CaptureInferGraph(int groupIdx);
		void RunInferGraphBody(int groupIdx);
		void InitTrainGraphBuffers();
		void CaptureTrainGraph(const ExperienceBuffer& expBuf, bool trainPolicy, bool trainCritic);
		void CaptureOptStepGraph(bool trainPolicy, bool trainCritic, bool trainSharedHead);
		void RunOptStepBody(bool trainPolicy, bool trainCritic, bool trainSharedHead);
		void RunMinibatchForwardBackwardBody(const ExperienceBuffer& expBuf, bool trainPolicy, bool trainCritic, float batchSizeRatio);
		void RunPolicyCriticForwardBackwardOnBuffers(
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
		);
		void InitPeerTrainStates(int64_t miniBatchSize, bool trainPolicy, bool trainCritic, bool trainSharedHead);
		void CapturePeerTrainGraph(size_t peerIdx, int slotIdx, bool trainPolicy, bool trainCritic, float batchSizeRatio);
		void EnsurePeerParamSyncBuffers(size_t peerIdx, bool trainPolicy, bool trainCritic, bool trainSharedHead);
		void EnsurePeerGradReduceBuffers(size_t peerIdx, bool trainPolicy, bool trainCritic, bool trainSharedHead);

		std::unique_ptr<c10::cuda::CUDAStream> h2dStream, inferStream, d2hStream, trainStream;
		c10::cuda::CUDAEvent h2dDoneEvents[2];
		c10::cuda::CUDAEvent inferComputeDoneEvents[2];
		c10::cuda::CUDAEvent inferCopyDoneEvents[2];
		c10::cuda::CUDAEvent d2hDoneEvents[2];
		c10::cuda::CUDAEvent rewTermH2DEvents[2];

		std::array<InferGroupBuffers, 2> inferBufs;
		std::unique_ptr<at::cuda::CUDAGraph> inferGraphs[2];
		at::cuda::MempoolId_t inferMempool{ 0, 0 };
		bool inferGraphsCaptured[2] = { false, false };
		bool rolloutStandardizeObs = false;
		int lastObsNormGroup_ = 0;
		torch::Tensor gpuObsMeanStd[2], gpuObsMean[2], gpuObsStd[2];

		torch::Tensor staticTrainMbIndices;
		torch::Tensor
			accEntropy,
			accPolicyLoss,
			accCriticLoss,
			accGuidingLoss,
			accKL,
			accClipFrac,
			mbPolicyStatsOut,
			statsAccVec,
			trainGpuInvTemp_,
			trainGpuEntropyScale_,
			ampGradScale_,
			ampInvScale_,
			ampFoundInf_,
			ampGrowthTracker_;
		std::vector<torch::Tensor> ampAllGradsScratch_;
		float appliedTrainInvTemp_ = 0.0f;
		float appliedTrainEntropyScale_ = 0.0f;
		torch::Tensor policyBeforeBuf_, policyAfterBuf_, criticBeforeBuf_, criticAfterBuf_;

		struct PeerTrainSlot {
			torch::Tensor obs, acts, masks, oldLp, adv, tgt;
			torch::Tensor gatherObs, gatherActs, gatherMasks, gatherOldLp, gatherAdv, gatherTgt;
			std::unique_ptr<at::cuda::CUDAGraph> trainGraph;
			bool captured = false;
			bool copyLaunched = false;
			bool computeLaunched = false;
			c10::cuda::CUDAEvent gatherDoneEvent;
			c10::cuda::CUDAEvent copyDoneEvent;
			c10::cuda::CUDAEvent computeDoneEvent;
		};

		struct PeerTrainState {
			torch::Device peerDevice = torch::kCPU;
			std::unique_ptr<c10::cuda::CUDAStream> primaryGatherStream;
			std::unique_ptr<c10::cuda::CUDAStream> copyStream;
			std::unique_ptr<c10::cuda::CUDAStream> trainStream;
			at::cuda::MempoolId_t trainMempool{ 0, 0 };
			std::array<PeerTrainSlot, 2> slots;

			torch::Tensor accEntropy, accPolicyLoss, accCriticLoss, accGuidingLoss, accKL, accClipFrac;
			torch::Tensor mbPolicyStatsOut, statsAccVec, statsReduceTmp, gpuInvTemp, gpuEntropyScale, ampGradScale;
			float appliedInvTemp = 0.0f;
			float appliedEntropyScale = 0.0f;
			c10::cuda::CUDAEvent paramPackDoneEvent;
			c10::cuda::CUDAEvent syncDoneEvent;
			c10::cuda::CUDAEvent batchTrainDoneEvent;
			c10::cuda::CUDAEvent gradCopyDoneEvent;

			torch::Tensor paramStagePrimary, paramStagePeer;
			std::vector<torch::Tensor> paramStagePrimaryViews, paramStagePeerViews;
			std::vector<torch::Tensor> syncSrcParams, syncDstParams;
			bool paramSyncBuilt = false;
			bool paramSyncPolicy = false, paramSyncCritic = false, paramSyncShared = false;

			torch::Tensor gradStagePrimary, gradStagePeer;
			std::vector<torch::Tensor> gradStagePrimaryViews, gradStagePeerViews;
			std::vector<torch::Tensor> primaryGradTargets, peerGradSources;
			bool gradReduceBuilt = false;
			bool gradReducePolicy = false, gradReduceCritic = false, gradReduceShared = false;

			bool allocated = false;
			int64_t allocatedMiniBatch = 0;
			bool capturedTrainPolicy = false;
			bool capturedTrainCritic = false;
			bool capturedTrainShared = false;
		};

		std::vector<PeerTrainState> peerTrainStates;
		c10::cuda::CUDAEvent shuffleDoneEvent, primaryOptDoneEvent;

		std::unique_ptr<at::cuda::CUDAGraph> trainGraph;
		std::unique_ptr<at::cuda::CUDAGraph> optStepGraph;
		at::cuda::MempoolId_t trainMempool{ 0, 0 };
		bool trainBuffersAllocated = false;
		bool trainGraphCaptured = false;
		bool optStepGraphCaptured = false;
		bool capturedTrainPolicy = false;
		bool capturedTrainCritic = false;
		bool capturedTrainShared = false;
		bool capturedOptPolicy = false;
		bool capturedOptCritic = false;
		bool capturedOptShared = false;
		const ExperienceBuffer* capturedExpBuf = nullptr;
		int64_t capturedTotalSteps = 0;

		GAE::CudaGraphState gaeGraphState;
#endif
		std::vector<CPUKernels::TrainWorkerState> cpuWorkerPool_;
	};
}
