#pragma once
#ifdef RG_CUDA_SUPPORT

#include <cuda_runtime.h>
#include <cstdint>

namespace GGL {
namespace CUDAKernels {

	void LaunchFusedGatherMinibatch(
		const int64_t* idx,
		const float* srcObs,
		const int64_t* srcActs,
		const uint8_t* srcMasks,
		const float* srcOldLp,
		const float* srcAdv,
		const float* srcTgt,
		float* dstObs,
		int64_t* dstActs,
		uint8_t* dstMasks,
		float* dstOldLp,
		float* dstAdv,
		float* dstTgt,
		int64_t M,
		int64_t obsSize,
		int64_t numActions,
		cudaStream_t stream
	);

	void LaunchFusedPPOPolicyHead(
		const float* logits,
		const uint8_t* masks,
		const int64_t* acts,
		const float* oldLp,
		const float* adv,
		float* dLogits,
		float* ppoLossOut,
		float* mbStatsOut,
		int64_t M,
		int64_t A,
		const float* invTempPtr,
		const float* entScalePtr,
		float clipR,
		float batchSizeRatio,
		bool maskEntropy,
		cudaStream_t stream,
		const float* gradScalePtr = nullptr
	);

	// Single-warp-per-row fused rollout categorical sampling (Exponential-Race SplitMix64 RNG).
	// Computes masked softmax + sampling + logProb for ONLY the chosen action, replacing ~18 PyTorch kernels.
	void LaunchFusedRolloutSample(
		const float* logits,
		const uint8_t* masks,
		int64_t* outActionsI64,
		int32_t* outActionsI32,
		float* outLogProbs,
		uint64_t* rngCounter,
		int64_t M,
		int64_t A,
		const float* invTempPtr,
		cudaStream_t stream
	);

	void LaunchScaleByScalarPtr(
		float* data,
		const float* scalarPtr,
		int64_t n,
		cudaStream_t stream
	);

	// statsOut15 layout:
	//   [0] rawRewSum, [1] normalTermCount, [2] totalAbsRew, [3] totalClippedAbsRew,
	//   [4] rawAdvAbsSum, [5] retAbsSum, [6] tgtAbsSum,
	//   [7] advMean (Chan), [8] advM2 (Chan),
	//   [9] retMean (Chan), [10] retM2 (Chan),
	//   [11] tgtMean (Chan), [12] tgtM2 (Chan), [13] errSqSum (tgt - val)^2,
	//   [14] anyTermCount
	void LaunchFusedGAE(
		const float* rewards,
		const uint8_t* terminals,
		const float* values,
		const float* lastValues,
		bool hasTruncs,
		float* outAdvantages,
		float* outTargetValues,
		float* outReturns,
		double* statsOut15,
		int64_t T,
		int64_t N,
		float gamma,
		float lambda,
		float returnStd,
		float clipRange,
		bool normalizeAdvantages,
		uint8_t termNotTerminal,
		uint8_t termNormal,
		cudaStream_t stream
	);

} // namespace CUDAKernels
} // namespace GGL

#endif
