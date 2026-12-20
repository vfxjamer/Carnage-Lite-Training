#ifdef RG_CUDA_SUPPORT

#include "GigaLearnKernels.h"
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

	inline void CheckKernelCuda(cudaError_t err, const char* what) {
		if (err != cudaSuccess)
			throw std::runtime_error(std::string("GigaLearnKernels CUDA error (") + what + "): " + cudaGetErrorString(err));
	}

	__device__ __forceinline__ float WarpReduceSum(float val) {
		for (int offset = 16; offset > 0; offset >>= 1)
			val += __shfl_xor_sync(0xffffffffu, val, offset);
		return val;
	}

	__device__ __forceinline__ int WarpReduceSumInt(int val) {
		for (int offset = 16; offset > 0; offset >>= 1)
			val += __shfl_xor_sync(0xffffffffu, val, offset);
		return val;
	}

	__device__ __forceinline__ float WarpReduceMax(float val) {
		for (int offset = 16; offset > 0; offset >>= 1)
			val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
		return val;
	}

	__device__ __forceinline__ double WarpReduceSumDouble(double val) {
		for (int offset = 16; offset > 0; offset >>= 1)
			val += __shfl_xor_sync(0xffffffffu, val, offset);
		return val;
	}

	__device__ __forceinline__ void ChanMergeDouble(
		double& cA, double& mA, double& m2A,
		double cB, double mB, double m2B
	) {
		if (cB <= 0.0)
			return;
		if (cA <= 0.0) {
			cA = cB;
			mA = mB;
			m2A = m2B;
			return;
		}
		const double cTot = cA + cB;
		const double delta = mB - mA;
		mA += delta * (cB / cTot);
		m2A += m2B + delta * delta * (cA * cB / cTot);
		cA = cTot;
	}

	__device__ __forceinline__ uint64_t SplitMix64(uint64_t x) {
		x += 0x9e3779b97f4a7c15ULL;
		x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
		x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
		return x ^ (x >> 31);
	}

	// 1 warp (32 threads) per row; 8 warps (256 threads) per block.
	// Uses __ldg() and vectorized uint32_t / float4 copies when aligned.
	__global__ void FusedGatherMinibatchKernel(
		const int64_t* __restrict__ idx,
		const float* __restrict__ srcObs,
		const int64_t* __restrict__ srcActs,
		const uint8_t* __restrict__ srcMasks,
		const float* __restrict__ srcOldLp,
		const float* __restrict__ srcAdv,
		const float* __restrict__ srcTgt,
		float* __restrict__ dstObs,
		int64_t* __restrict__ dstActs,
		uint8_t* __restrict__ dstMasks,
		float* __restrict__ dstOldLp,
		float* __restrict__ dstAdv,
		float* __restrict__ dstTgt,
		int64_t M,
		int obsSize,
		int numActions,
		bool vecObs4,
		bool vecMask4
	) {
		const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
		if (r >= M)
			return;

		const int lane = threadIdx.x & 31;
		const int64_t srcRow = __ldg(&idx[r]);

		const float* __restrict__ sObs = srcObs + srcRow * obsSize;
		float* __restrict__ dObs = dstObs + r * obsSize;
		if (vecObs4) {
			const int obs4 = obsSize >> 2;
			const float4* sObs4 = reinterpret_cast<const float4*>(sObs);
			float4* dObs4 = reinterpret_cast<float4*>(dObs);
			for (int j = lane; j < obs4; j += 32)
				dObs4[j] = __ldg(&sObs4[j]);
		} else {
			for (int j = lane; j < obsSize; j += 32)
				dObs[j] = __ldg(&sObs[j]);
		}

		const uint8_t* __restrict__ sMask = srcMasks + srcRow * numActions;
		uint8_t* __restrict__ dMask = dstMasks + r * numActions;
		if (vecMask4) {
			const int m4 = numActions >> 2;
			const uint32_t* sMask4 = reinterpret_cast<const uint32_t*>(sMask);
			uint32_t* dMask4 = reinterpret_cast<uint32_t*>(dMask);
			for (int j = lane; j < m4; j += 32)
				dMask4[j] = __ldg(&sMask4[j]);
		} else {
			for (int j = lane; j < numActions; j += 32)
				dMask[j] = __ldg(&sMask[j]);
		}

		if (lane == 0) {
			dstActs[r] = __ldg(&srcActs[srcRow]);
			dstOldLp[r] = __ldg(&srcOldLp[srcRow]);
			dstAdv[r] = __ldg(&srcAdv[srcRow]);
			dstTgt[r] = __ldg(&srcTgt[srcRow]);
		}
	}

	// Register-cached warp-per-row fused PPO policy head (A <= 256, covers Carnage A=108).
	// Optimizations:
	//  - Single logf(sumExp) per row instead of A logf(p) calls.
	//  - Exact logRatio clamp gradient zeroing (prevents exp(20) grad explosion & FP16 AMP overflow).
	//  - No gradLpAct / p division (exact cancellation rawS * (gradLpAct / rawS) == gradLpAct).
	//  - Fused optional AMP gradScale multiplication directly in registers (skips ScaleByScalarPtrKernel).
	//  - 2 float arrays + uint32 validMask (cuts array registers ~2.6x vs 5 float + 1 byte arrays).
	template <int MAX_CHUNKS>
	__global__ void FusedPPOPolicyHeadWarpKernel(
		const float* __restrict__ logits,
		const uint8_t* __restrict__ masks,
		const int64_t* __restrict__ acts,
		const float* __restrict__ oldLp,
		const float* __restrict__ adv,
		float* __restrict__ dLogits,
		float* __restrict__ ppoLossOut,
		float* __restrict__ mbStatsOut,
		int64_t M,
		int A,
		float fullLogA,
		const float* __restrict__ invTempPtr,
		const float* __restrict__ entScalePtr,
		const float* __restrict__ gradScalePtr,
		float clipR,
		float batchSizeRatio,
		bool maskEntropy
	) {
		constexpr int WARPS_PER_BLOCK = 8;
		__shared__ float smemStats[WARPS_PER_BLOCK][4];

		const int warpId = threadIdx.x >> 5;
		const int lane = threadIdx.x & 31;
		const int64_t i = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warpId;

		float warpEnt = 0.0f;
		float warpPol = 0.0f;
		float warpKL = 0.0f;
		float warpClip = 0.0f;
		const float entScale = __ldg(entScalePtr);

		if (i < M) {
			constexpr float ACTION_MIN_PROB = 1e-11f;
			constexpr float kMinProbLog = -25.328436f; // logf(1e-11f)
			constexpr float kMinProbEnt = 2.786128e-10f; // -1e-11f * logf(1e-11f)
			constexpr float ACTION_DISABLED_LOGIT = -1e10f;
			constexpr float kLogRatioClip = 20.0f;

			const float invTemp = __ldg(invTempPtr);
			const float gradScale = gradScalePtr ? __ldg(gradScalePtr) : 1.0f;
			const float invM = 1.0f / static_cast<float>(M);
			const float wOverM = batchSizeRatio * invM;
			const float clipLow = 1.0f - clipR;
			const float clipHigh = 1.0f + clipR;

			const float* __restrict__ rLogits = logits + i * A;
			const uint8_t* __restrict__ rMask = masks + i * A;
			float* __restrict__ rDLogits = dLogits + i * A;
			const int actIdx = static_cast<int>(__ldg(&acts[i]));

			float regShift[MAX_CHUNKS];
			float regRs[MAX_CHUNKS];
			uint32_t validBits = 0u;

			float localMax = -1e30f;
			float localAllMax = -1e30f;
			int localValidCount = 0;

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a < A) {
					const bool valid = (__ldg(&rMask[a]) != 0);
					const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
					regShift[c] = s;
					if (valid) {
						validBits |= (1u << c);
						localMax = fmaxf(localMax, s);
						localValidCount++;
					}
					localAllMax = fmaxf(localAllMax, s);
				} else {
					regShift[c] = -1e30f;
				}
			}

			const int enabledCount = WarpReduceSumInt(localValidCount);
			const float maxLogit = (enabledCount > 0) ? WarpReduceMax(localMax) : WarpReduceMax(localAllMax);

			float localSumExp = 0.0f;
			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a < A) {
					const float sh = regShift[c] - maxLogit;
					regShift[c] = sh;
					float ev = 0.0f;
					if (enabledCount == 0 || ((validBits >> c) & 1u)) {
						ev = expf(sh);
						localSumExp += ev;
					}
					regRs[c] = ev;
				}
			}

			const float sumExp = WarpReduceSum(localSumExp);
			const float safeSumExp = (sumExp > 0.0f) ? sumExp : 1.0f;
			const float invSum = 1.0f / safeSumExp;
			const float logSumExp = logf(safeSumExp);

			float localRawEnt = 0.0f;
			float localLpAct = 0.0f;

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a < A) {
					const float rawS = regRs[c] * invSum;
					regRs[c] = rawS;
					float lp;
					if (rawS < ACTION_MIN_PROB) {
						lp = kMinProbLog;
						localRawEnt += kMinProbEnt;
					} else if (rawS > 1.0f) {
						lp = 0.0f;
					} else {
						lp = regShift[c] - logSumExp;
						localRawEnt -= rawS * lp;
					}
					if (a == actIdx)
						localLpAct = lp;
				}
			}

			const float rawEntropy = WarpReduceSum(localRawEnt);
			const float lpAct = WarpReduceSum(localLpAct);

			const bool zeroMaskedEnt = maskEntropy && (enabledCount <= 1);
			float denom = fullLogA;
			if (maskEntropy) {
				if (zeroMaskedEnt) {
					denom = 1.0f;
				} else {
					float d0 = 1.0f;
					if (lane == 0)
						d0 = logf(static_cast<float>(enabledCount > 2 ? enabledCount : 2));
					denom = __shfl_sync(0xffffffffu, d0, 0);
				}
			}
			const float ent_i = zeroMaskedEnt ? 0.0f : (rawEntropy / denom);

			const float rawLogRatio = lpAct - __ldg(&oldLp[i]);
			const float logRatio = fminf(fmaxf(rawLogRatio, -kLogRatioClip), kLogRatioClip);
			const bool notLogClamped = (rawLogRatio > -kLogRatioClip && rawLogRatio < kLogRatioClip);
			const float ratio = expf(logRatio);
			const float aVal = __ldg(&adv[i]);
			const float clippedRatio = fminf(fmaxf(ratio, clipLow), clipHigh);
			const float surr1 = ratio * aVal;
			const float surr2 = clippedRatio * aVal;
			const float polObj = fminf(surr1, surr2);

			const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
			const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
			const float gradLpAct = (useSurr1 && notLogClamped) ? (-wOverM * aVal * ratio) : 0.0f;

			float localDot = 0.0f;
			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a < A) {
					const float rawS = regRs[c];
					const bool unClamped = (rawS >= ACTION_MIN_PROB && rawS <= 1.0f);
					if (unClamped) {
						const float lp = regShift[c] - logSumExp;
						localDot += rawS * (entCoeff * (lp + 1.0f));
						if (a == actIdx)
							localDot += gradLpAct;
					}
				}
			}

			const float dot = WarpReduceSum(localDot);
			const float scaleOut = (enabledCount > 0) ? (gradScale * invTemp) : 0.0f;

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a < A) {
					const float rawS = regRs[c];
					float wg = 0.0f;
					if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
						const float lp = regShift[c] - logSumExp;
						wg = rawS * (entCoeff * (lp + 1.0f));
						if (a == actIdx)
							wg += gradLpAct;
					}
					rDLogits[a] = scaleOut * (wg - rawS * dot);
				}
			}

			if (lane == 0) {
				warpEnt = ent_i;
				warpPol = -polObj;
				warpKL = (ratio - 1.0f) - logRatio;
				warpClip = (fabsf(ratio - 1.0f) > clipR) ? 1.0f : 0.0f;
			}
		}

		if (lane == 0) {
			smemStats[warpId][0] = warpEnt;
			smemStats[warpId][1] = warpPol;
			smemStats[warpId][2] = warpKL;
			smemStats[warpId][3] = warpClip;
		}
		__syncthreads();

		if (threadIdx.x == 0) {
			float bEnt = 0.0f, bPol = 0.0f, bKL = 0.0f, bClip = 0.0f;
			#pragma unroll
			for (int w = 0; w < WARPS_PER_BLOCK; w++) {
				bEnt += smemStats[w][0];
				bPol += smemStats[w][1];
				bKL += smemStats[w][2];
				bClip += smemStats[w][3];
			}
			const float invM = 1.0f / static_cast<float>(M);
			const float meanEntPart = bEnt * invM;
			const float meanPolPart = bPol * invM;
			atomicAdd(&mbStatsOut[0], meanEntPart);
			atomicAdd(&mbStatsOut[1], meanPolPart);
			atomicAdd(&mbStatsOut[2], bKL * invM);
			atomicAdd(&mbStatsOut[3], bClip * invM);
			atomicAdd(ppoLossOut, (meanPolPart - meanEntPart * entScale) * batchSizeRatio);
		}
	}

	// Fallback kernel for arbitrary large action counts (A > 256): 1 block per row, 256 threads.
	__global__ void FusedPPOPolicyHeadBlockFallbackKernel(
		const float* __restrict__ logits,
		const uint8_t* __restrict__ masks,
		const int64_t* __restrict__ acts,
		const float* __restrict__ oldLp,
		const float* __restrict__ adv,
		float* __restrict__ dLogits,
		float* __restrict__ ppoLossOut,
		float* __restrict__ mbStatsOut,
		int64_t M,
		int A,
		float fullLogA,
		const float* __restrict__ invTempPtr,
		const float* __restrict__ entScalePtr,
		const float* __restrict__ gradScalePtr,
		float clipR,
		float batchSizeRatio,
		bool maskEntropy
	) {
		const int64_t i = static_cast<int64_t>(blockIdx.x);
		if (i >= M)
			return;

		constexpr float ACTION_MIN_PROB = 1e-11f;
		constexpr float kMinProbLog = -25.328436f;
		constexpr float kMinProbEnt = 2.786128e-10f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;
		constexpr float kLogRatioClip = 20.0f;

		const float invTemp = __ldg(invTempPtr);
		const float entScale = __ldg(entScalePtr);
		const float gradScale = gradScalePtr ? __ldg(gradScalePtr) : 1.0f;
		const float invM = 1.0f / static_cast<float>(M);
		const float wOverM = batchSizeRatio * invM;
		const float clipLow = 1.0f - clipR;
		const float clipHigh = 1.0f + clipR;

		const float* __restrict__ rLogits = logits + i * A;
		const uint8_t* __restrict__ rMask = masks + i * A;
		float* __restrict__ rDLogits = dLogits + i * A;
		const int actIdx = static_cast<int>(__ldg(&acts[i]));

		__shared__ float smemVal[8];
		__shared__ float smemAllMax[8];
		__shared__ int smemCnt[8];

		const int tid = threadIdx.x;
		const int warpId = tid >> 5;
		const int lane = tid & 31;

		float localMax = -1e30f;
		float localAllMax = -1e30f;
		int localValid = 0;
		for (int a = tid; a < A; a += blockDim.x) {
			const bool valid = (__ldg(&rMask[a]) != 0);
			const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
			if (valid) {
				localMax = fmaxf(localMax, s);
				localValid++;
			}
			localAllMax = fmaxf(localAllMax, s);
		}
		localMax = WarpReduceMax(localMax);
		localAllMax = WarpReduceMax(localAllMax);
		localValid = WarpReduceSumInt(localValid);
		if (lane == 0) {
			smemVal[warpId] = localMax;
			smemAllMax[warpId] = localAllMax;
			smemCnt[warpId] = localValid;
		}
		__syncthreads();

		if (tid == 0) {
			float m = -1e30f, am = -1e30f;
			int cnt = 0;
			for (int w = 0; w < 8; w++) {
				m = fmaxf(m, smemVal[w]);
				am = fmaxf(am, smemAllMax[w]);
				cnt += smemCnt[w];
			}
			smemVal[0] = (cnt > 0) ? m : am;
			smemCnt[0] = cnt;
		}
		__syncthreads();

		const float maxLogit = smemVal[0];
		const int enabledCount = smemCnt[0];

		float localSumExp = 0.0f;
		for (int a = tid; a < A; a += blockDim.x) {
			const bool valid = (__ldg(&rMask[a]) != 0);
			float ev = 0.0f;
			if (enabledCount == 0 || valid) {
				const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
				ev = expf(s - maxLogit);
				localSumExp += ev;
			}
			rDLogits[a] = ev;
		}
		localSumExp = WarpReduceSum(localSumExp);
		if (lane == 0)
			smemVal[warpId] = localSumExp;
		__syncthreads();
		if (tid == 0) {
			float se = 0.0f;
			for (int w = 0; w < 8; w++)
				se += smemVal[w];
			const float safeSe = (se > 0.0f) ? se : 1.0f;
			smemVal[0] = 1.0f / safeSe;
			smemAllMax[0] = logf(safeSe);
		}
		__syncthreads();
		const float invSum = smemVal[0];
		const float logSumExp = smemAllMax[0];

		float localRawEnt = 0.0f;
		float localLpAct = 0.0f;
		for (int a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			float lp;
			if (rawS < ACTION_MIN_PROB) {
				lp = kMinProbLog;
				localRawEnt += kMinProbEnt;
			} else if (rawS > 1.0f) {
				lp = 0.0f;
			} else {
				const bool valid = (__ldg(&rMask[a]) != 0);
				const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
				lp = (s - maxLogit) - logSumExp;
				localRawEnt -= rawS * lp;
			}
			if (a == actIdx)
				localLpAct = lp;
		}
		localRawEnt = WarpReduceSum(localRawEnt);
		localLpAct = WarpReduceSum(localLpAct);
		if (lane == 0) {
			smemVal[warpId] = localRawEnt;
			smemAllMax[warpId] = localLpAct;
		}
		__syncthreads();
		if (tid == 0) {
			float re = 0.0f, lpa = 0.0f;
			for (int w = 0; w < 8; w++) {
				re += smemVal[w];
				lpa += smemAllMax[w];
			}
			smemVal[0] = re;
			smemAllMax[0] = lpa;
		}
		__syncthreads();

		const float rawEntropy = smemVal[0];
		const float lpAct = smemAllMax[0];
		const bool zeroMaskedEnt = maskEntropy && (enabledCount <= 1);
		const float denom = maskEntropy
			? (zeroMaskedEnt ? 1.0f : logf(static_cast<float>(enabledCount > 2 ? enabledCount : 2)))
			: fullLogA;
		const float ent_i = zeroMaskedEnt ? 0.0f : (rawEntropy / denom);

		const float rawLogRatio = lpAct - __ldg(&oldLp[i]);
		const float logRatio = fminf(fmaxf(rawLogRatio, -kLogRatioClip), kLogRatioClip);
		const bool notLogClamped = (rawLogRatio > -kLogRatioClip && rawLogRatio < kLogRatioClip);
		const float ratio = expf(logRatio);
		const float aVal = __ldg(&adv[i]);
		const float clippedRatio = fminf(fmaxf(ratio, clipLow), clipHigh);
		const float surr1 = ratio * aVal;
		const float surr2 = clippedRatio * aVal;
		const float polObj = fminf(surr1, surr2);

		const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
		const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
		const float gradLpAct = (useSurr1 && notLogClamped) ? (-wOverM * aVal * ratio) : 0.0f;

		float localDot = 0.0f;
		for (int a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
				const bool valid = (__ldg(&rMask[a]) != 0);
				const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
				const float lp = (s - maxLogit) - logSumExp;
				localDot += rawS * (entCoeff * (lp + 1.0f));
				if (a == actIdx)
					localDot += gradLpAct;
			}
		}
		localDot = WarpReduceSum(localDot);
		if (lane == 0)
			smemVal[warpId] = localDot;
		__syncthreads();
		if (tid == 0) {
			float dt = 0.0f;
			for (int w = 0; w < 8; w++)
				dt += smemVal[w];
			smemVal[0] = dt;
		}
		__syncthreads();
		const float dot = smemVal[0];
		const float scaleOut = (enabledCount > 0) ? (gradScale * invTemp) : 0.0f;

		for (int a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			float wg = 0.0f;
			if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
				const bool valid = (__ldg(&rMask[a]) != 0);
				const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
				const float lp = (s - maxLogit) - logSumExp;
				wg = rawS * (entCoeff * (lp + 1.0f));
				if (a == actIdx)
					wg += gradLpAct;
			}
			rDLogits[a] = scaleOut * (wg - rawS * dot);
		}

		if (tid == 0) {
			const float entPart = ent_i * invM;
			const float polPart = (-polObj) * invM;
			atomicAdd(&mbStatsOut[0], entPart);
			atomicAdd(&mbStatsOut[1], polPart);
			atomicAdd(&mbStatsOut[2], ((ratio - 1.0f) - logRatio) * invM);
			atomicAdd(&mbStatsOut[3], ((fabsf(ratio - 1.0f) > clipR) ? 1.0f : 0.0f) * invM);
			atomicAdd(ppoLossOut, (polPart - entPart * entScale) * batchSizeRatio);
		}
	}

	// Single-warp-per-row fused rollout Gumbel-Max categorical sampler (CUDA-graph safe).
	template <int MAX_CHUNKS>
	__global__ void FusedRolloutSampleWarpKernel(
		const float* __restrict__ logits,
		const uint8_t* __restrict__ masks,
		int64_t* __restrict__ outActionsI64,
		int32_t* __restrict__ outActionsI32,
		float* __restrict__ outLogProbs,
		uint64_t* __restrict__ rngCounter,
		int64_t M,
		int A,
		const float* __restrict__ invTempPtr
	) {
		constexpr int WARPS_PER_BLOCK = 8;
		const int warpId = threadIdx.x >> 5;
		const int lane = threadIdx.x & 31;
		const int64_t i = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warpId;
		if (i >= M)
			return;

		constexpr float ACTION_MIN_PROB = 1e-11f;
		constexpr float kMinProbLog = -25.328436f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;

		const float invTemp = __ldg(invTempPtr);
		const uint64_t stepSeed = __ldg(rngCounter);
		const float* __restrict__ rLogits = logits + i * A;
		const uint8_t* __restrict__ rMask = masks + i * A;

		float regShift[MAX_CHUNKS];
		uint32_t validBits = 0u;
		float localMax = -1e30f;
		float localAllMax = -1e30f;
		int localValid = 0;

		#pragma unroll
		for (int c = 0; c < MAX_CHUNKS; c++) {
			const int a = lane + c * 32;
			if (a < A) {
				const bool valid = (__ldg(&rMask[a]) != 0);
				const float s = valid ? (__ldg(&rLogits[a]) * invTemp) : ACTION_DISABLED_LOGIT;
				regShift[c] = s;
				if (valid) {
					validBits |= (1u << c);
					localMax = fmaxf(localMax, s);
					localValid++;
				}
				localAllMax = fmaxf(localAllMax, s);
			} else {
				regShift[c] = -1e30f;
			}
		}

		const int enabledCount = WarpReduceSumInt(localValid);
		const float maxLogit = (enabledCount > 0) ? WarpReduceMax(localMax) : WarpReduceMax(localAllMax);

		float localSumExp = 0.0f;
		float bestScore = -1e30f;
		int bestAct = 0;
		const uint64_t rowSeed = SplitMix64(stepSeed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL));

		#pragma unroll
		for (int c = 0; c < MAX_CHUNKS; c++) {
			const int a = lane + c * 32;
			if (a < A) {
				const float sh = regShift[c] - maxLogit;
				regShift[c] = sh;
				const bool active = (enabledCount == 0 || ((validBits >> c) & 1u));
				if (active) {
					const float ev = expf(sh);
					localSumExp += ev;
					// Uniform (0, 1) via SplitMix64 -> Gumbel-Max noise = -log(-log(u))
					const uint64_t rnd = SplitMix64(rowSeed + static_cast<uint64_t>(a) * 0xbf58476d1ce4e5b9ULL);
					const float u = fmaxf(static_cast<float>(rnd >> 40) * (1.0f / 16777216.0f), 1e-7f);
					const float gumbel = -logf(-logf(u));
					const float score = sh + gumbel;
					if (score > bestScore) {
						bestScore = score;
						bestAct = a;
					}
				}
			}
		}

		const float sumExp = WarpReduceSum(localSumExp);
		const float logSumExp = logf((sumExp > 0.0f) ? sumExp : 1.0f);

		// Warp argmax
		for (int offset = 16; offset > 0; offset >>= 1) {
			const float oScore = __shfl_xor_sync(0xffffffffu, bestScore, offset);
			const int oAct = __shfl_xor_sync(0xffffffffu, bestAct, offset);
			if (oScore > bestScore || (oScore == bestScore && oAct < bestAct)) {
				bestScore = oScore;
				bestAct = oAct;
			}
		}

		if (outLogProbs) {
			float myLogP = 0.0f;
			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int a = lane + c * 32;
				if (a == bestAct) {
					const float rawLp = regShift[c] - logSumExp;
					myLogP = fmaxf(fminf(rawLp, 0.0f), kMinProbLog);
				}
			}
			const float chosenLp = WarpReduceSum(myLogP);
			if (lane == 0)
				outLogProbs[i] = chosenLp;
		}

		if (lane == 0) {
			outActionsI64[i] = static_cast<int64_t>(bestAct);
			if (outActionsI32)
				outActionsI32[i] = static_cast<int32_t>(bestAct);
		}
	}

	__global__ void BumpRngCounterKernel(uint64_t* rngCounter) {
		if (threadIdx.x == 0 && blockIdx.x == 0)
			(*rngCounter) += 1ULL;
	}

	__global__ void ScaleByScalarPtrKernel(
		float* __restrict__ data,
		const float* __restrict__ scalarPtr,
		int64_t n
	) {
		const float s = __ldg(scalarPtr);
		if (s == 1.0f)
			return;
		const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
		const int64_t n4 = n >> 2;
		if (idx4 < n4) {
			float4 v = reinterpret_cast<float4*>(data)[idx4];
			v.x *= s; v.y *= s; v.z *= s; v.w *= s;
			reinterpret_cast<float4*>(data)[idx4] = v;
		}
		if (idx4 == n4) {
			for (int64_t j = n4 << 2; j < n; j++)
				data[j] *= s;
		}
	}

	// Higher-occupancy GAE scan kernel (kBlock=32 when N<=1024 -> 16 blocks on T4 instead of 2!).
	// Computes exact Chan (count, mean, M2) triples per block into blockStats[blockIdx.x * 14].
	template <int BLOCK_SIZE>
	__global__ void FusedGAEScanKernel(
		const float* __restrict__ rewards,
		const uint8_t* __restrict__ terminals,
		const float* __restrict__ values,
		const float* __restrict__ lastValues,
		bool hasTruncs,
		float* __restrict__ outAdvantages,
		float* __restrict__ outTargetValues,
		float* __restrict__ outReturns,
		double* __restrict__ blockStats,
		int64_t T,
		int64_t N,
		float gamma,
		float lambda,
		float returnStd,
		float clipRange,
		uint8_t termNotTerminal,
		uint8_t termNormal
	) {
		const int64_t p = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;

		double tRawRew = 0.0;
		double tNormTerm = 0.0;
		double tAnyTerm = 0.0;
		double tAbsScaled = 0.0;
		double tAbsClipped = 0.0;
		double tRawAdvAbs = 0.0;
		double tRetAbs = 0.0;
		double tTgtAbs = 0.0;
		double tErrSq = 0.0;

		double tCount = 0.0;
		double tAdvMean = 0.0, tAdvM2 = 0.0;
		double tRetMean = 0.0, tRetM2 = 0.0;
		double tTgtMean = 0.0, tTgtM2 = 0.0;

		if (p < N) {
			const float gammaLambda = gamma * lambda;
			const float invStd = (returnStd != 0.0f) ? (1.0f / returnStd) : 1.0f;
			const float retScale = (returnStd != 0.0f) ? returnStd : 1.0f;
			const bool doScale = (returnStd != 0.0f);
			const bool doClip = (returnStd != 0.0f && clipRange > 0.0f);
			const float negClip = -clipRange;

			float prevGae = 0.0f;
			float prevRet = 0.0f;
			float prevV = lastValues ? __ldg(&lastValues[p]) : 0.0f;

			for (int64_t t = T - 1; t >= 0; --t) {
				const int64_t idx = t * N + p;
				const uint8_t term = __ldg(&terminals[idx]);
				const float notDone = (term != termNormal) ? 1.0f : 0.0f;
				const bool isNotTerm = (term == termNotTerminal);
				const float notEpEnd = isNotTerm ? 1.0f : 0.0f;
				if (term == termNormal)
					tNormTerm += 1.0;
				if (!isNotTerm)
					tAnyTerm += 1.0;

				const float rawR = __ldg(&rewards[idx]);
				tRawRew += static_cast<double>(rawR);

				float curR = rawR;
				if (doScale) {
					curR = rawR * invStd;
					if (doClip) {
						tAbsScaled += fabs(static_cast<double>(curR));
						if (curR < negClip) curR = negClip;
						else if (curR > clipRange) curR = clipRange;
						tAbsClipped += fabs(static_cast<double>(curR));
					}
				}

				const float v = __ldg(&values[idx]);
				const float nv = hasTruncs ? outTargetValues[idx] : prevV;
				const float delta = curR + gamma * nv * notDone - v;
				const float gae = delta + gammaLambda * notEpEnd * prevGae;
				// Bootstrap discounted raw return across TRUNCATED and rollout boundary (t == T - 1) using V(s') * retScale.
				const float nextRet = (isNotTerm && t < T - 1) ? prevRet : (nv * retScale);
				const float ret = rawR + gamma * notDone * nextRet;

				prevGae = gae;
				prevRet = ret;
				prevV = v;

				const float tgt = v + gae;
				outAdvantages[idx] = gae;
				outTargetValues[idx] = tgt;
				outReturns[idx] = ret;

				const double dGae = static_cast<double>(gae);
				const double dRet = static_cast<double>(ret);
				const double dTgt = static_cast<double>(tgt);
				const double dErr = dTgt - static_cast<double>(v);

				tRawAdvAbs += fabs(dGae);
				tRetAbs += fabs(dRet);
				tTgtAbs += fabs(dTgt);
				tErrSq += dErr * dErr;

				tCount += 1.0;
				const double invC = 1.0 / tCount;
				const double da = dGae - tAdvMean; tAdvMean += da * invC; tAdvM2 += da * (dGae - tAdvMean);
				const double dr = dRet - tRetMean; tRetMean += dr * invC; tRetM2 += dr * (dRet - tRetMean);
				const double dt = dTgt - tTgtMean; tTgtMean += dt * invC; tTgtM2 += dt * (dTgt - tTgtMean);
			}
		}

		// Block-level reduction: warp shuffle first (no bank conflicts), then single shared merge on lane 0.
		tRawRew = WarpReduceSumDouble(tRawRew);
		tNormTerm = WarpReduceSumDouble(tNormTerm);
		tAnyTerm = WarpReduceSumDouble(tAnyTerm);
		tAbsScaled = WarpReduceSumDouble(tAbsScaled);
		tAbsClipped = WarpReduceSumDouble(tAbsClipped);
		tRawAdvAbs = WarpReduceSumDouble(tRawAdvAbs);
		tRetAbs = WarpReduceSumDouble(tRetAbs);
		tTgtAbs = WarpReduceSumDouble(tTgtAbs);
		tErrSq = WarpReduceSumDouble(tErrSq);

		for (int offset = 16; offset > 0; offset >>= 1) {
			const double oCount = __shfl_xor_sync(0xffffffffu, tCount, offset);
			const double oAdvM = __shfl_xor_sync(0xffffffffu, tAdvMean, offset);
			const double oAdvM2 = __shfl_xor_sync(0xffffffffu, tAdvM2, offset);
			const double oRetM = __shfl_xor_sync(0xffffffffu, tRetMean, offset);
			const double oRetM2 = __shfl_xor_sync(0xffffffffu, tRetM2, offset);
			const double oTgtM = __shfl_xor_sync(0xffffffffu, tTgtMean, offset);
			const double oTgtM2 = __shfl_xor_sync(0xffffffffu, tTgtM2, offset);
			if ((threadIdx.x & 31) < offset) {
				double c1 = tCount, c2 = tCount, c3 = tCount;
				ChanMergeDouble(c1, tAdvMean, tAdvM2, oCount, oAdvM, oAdvM2);
				ChanMergeDouble(c2, tRetMean, tRetM2, oCount, oRetM, oRetM2);
				ChanMergeDouble(c3, tTgtMean, tTgtM2, oCount, oTgtM, oTgtM2);
				tCount = c1;
			}
		}

		constexpr int NUM_WARPS = BLOCK_SIZE / 32;
		__shared__ double smem[NUM_WARPS][16];
		const int warpId = threadIdx.x >> 5;
		const int lane = threadIdx.x & 31;
		if (lane == 0) {
			smem[warpId][0] = tRawRew;
			smem[warpId][1] = tNormTerm;
			smem[warpId][2] = tAbsScaled;
			smem[warpId][3] = tAbsClipped;
			smem[warpId][4] = tRawAdvAbs;
			smem[warpId][5] = tRetAbs;
			smem[warpId][6] = tTgtAbs;
			smem[warpId][7] = tCount;
			smem[warpId][8] = tAdvMean;
			smem[warpId][9] = tAdvM2;
			smem[warpId][10] = tRetMean;
			smem[warpId][11] = tRetM2;
			smem[warpId][12] = tTgtMean;
			smem[warpId][13] = tTgtM2;
			smem[warpId][14] = tErrSq;
			smem[warpId][15] = tAnyTerm;
		}
		__syncthreads();

		if (threadIdx.x == 0) {
			double* dst = blockStats + static_cast<size_t>(blockIdx.x) * 16;
			for (int k = 0; k < 16; k++)
				dst[k] = smem[0][k];
			for (int w = 1; w < NUM_WARPS; w++) {
				for (int k = 0; k < 7; k++) dst[k] += smem[w][k];
				double c1 = dst[7], c2 = dst[7], c3 = dst[7];
				ChanMergeDouble(c1, dst[8], dst[9], smem[w][7], smem[w][8], smem[w][9]);
				ChanMergeDouble(c2, dst[10], dst[11], smem[w][7], smem[w][10], smem[w][11]);
				ChanMergeDouble(c3, dst[12], dst[13], smem[w][7], smem[w][12], smem[w][13]);
				dst[7] = c1;
				dst[14] += smem[w][14];
				dst[15] += smem[w][15];
			}
		}
	}

	// Single-thread exact Chan merge across numBlocks (typically 16 blocks -> < 2 us).
	__global__ void FinalizeGAEStatsKernel(
		const double* __restrict__ blockStats,
		int numBlocks,
		double* __restrict__ statsOut15
	) {
		if (threadIdx.x != 0 || blockIdx.x != 0)
			return;
		double s[7] = { 0,0,0,0,0,0,0 };
		double cnt = 0.0;
		double advM = 0.0, advM2 = 0.0;
		double retM = 0.0, retM2 = 0.0;
		double tgtM = 0.0, tgtM2 = 0.0;
		double errSq = 0.0;
		double anyTerm = 0.0;

		for (int b = 0; b < numBlocks; b++) {
			const double* src = blockStats + static_cast<size_t>(b) * 16;
			for (int k = 0; k < 7; k++) s[k] += src[k];
			double c1 = cnt, c2 = cnt, c3 = cnt;
			ChanMergeDouble(c1, advM, advM2, src[7], src[8], src[9]);
			ChanMergeDouble(c2, retM, retM2, src[7], src[10], src[11]);
			ChanMergeDouble(c3, tgtM, tgtM2, src[7], src[12], src[13]);
			cnt = c1;
			errSq += src[14];
			anyTerm += src[15];
		}

		for (int k = 0; k < 7; k++) statsOut15[k] = s[k];
		statsOut15[7] = advM;
		statsOut15[8] = advM2;
		statsOut15[9] = retM;
		statsOut15[10] = retM2;
		statsOut15[11] = tgtM;
		statsOut15[12] = tgtM2;
		statsOut15[13] = errSq;
		statsOut15[14] = anyTerm;
	}

	__global__ void NormalizeAdvantagesFromStatsKernel(
		float* __restrict__ adv,
		const double* __restrict__ statsOut14,
		int64_t total
	) {
		__shared__ float sMean;
		__shared__ float sInvStd;
		if (threadIdx.x == 0) {
			const double invTotal = 1.0 / static_cast<double>(total);
			const double meanD = __ldg(&statsOut14[7]);
			const double varD = fmax(0.0, __ldg(&statsOut14[8]) * invTotal);
			const float stdF = sqrtf(static_cast<float>(varD));
			sMean = static_cast<float>(meanD);
			// Guard near-constant rollouts: center only instead of amplifying float32 noise to +-100.
			sInvStd = (stdF < 1e-6f) ? 0.0f : (1.0f / stdF);
		}
		__syncthreads();

		const float meanF = sMean;
		const float invStd = sInvStd;
		const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		const int64_t total4 = total >> 2;
		if (idx4 < total4) {
			float4 v = reinterpret_cast<float4*>(adv)[idx4];
			v.x = (v.x - meanF) * invStd;
			v.y = (v.y - meanF) * invStd;
			v.z = (v.z - meanF) * invStd;
			v.w = (v.w - meanF) * invStd;
			reinterpret_cast<float4*>(adv)[idx4] = v;
		}
		if (idx4 == total4) {
			for (int64_t j = total4 << 2; j < total; j++)
				adv[j] = (adv[j] - meanF) * invStd;
		}
	}

} // namespace

void GGL::CUDAKernels::LaunchFusedGatherMinibatch(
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
) {
	if (M <= 0)
		return;
	constexpr int kBlock = 256;
	const int blocks = static_cast<int>((M + 7) / 8);
	const bool vecObs4 = ((obsSize & 3) == 0)
		&& ((reinterpret_cast<uintptr_t>(srcObs) & 15) == 0)
		&& ((reinterpret_cast<uintptr_t>(dstObs) & 15) == 0);
	const bool vecMask4 = ((numActions & 3) == 0)
		&& ((reinterpret_cast<uintptr_t>(srcMasks) & 3) == 0)
		&& ((reinterpret_cast<uintptr_t>(dstMasks) & 3) == 0);
	FusedGatherMinibatchKernel<<<blocks, kBlock, 0, stream>>>(
		idx, srcObs, srcActs, srcMasks, srcOldLp, srcAdv, srcTgt,
		dstObs, dstActs, dstMasks, dstOldLp, dstAdv, dstTgt,
		M, static_cast<int>(obsSize), static_cast<int>(numActions),
		vecObs4, vecMask4
	);
	CheckKernelCuda(cudaGetLastError(), "FusedGatherMinibatchKernel");
}

void GGL::CUDAKernels::LaunchFusedPPOPolicyHead(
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
	const float* gradScalePtr
) {
	if (M <= 0 || A <= 0)
		return;
	CheckKernelCuda(cudaMemsetAsync(ppoLossOut, 0, sizeof(float), stream), "LaunchFusedPPOPolicyHead memset ppoLossOut");
	CheckKernelCuda(cudaMemsetAsync(mbStatsOut, 0, 4 * sizeof(float), stream), "LaunchFusedPPOPolicyHead memset mbStatsOut");

	const float fullLogA = std::log(static_cast<float>(A > 2 ? A : 2));
	const int Ai = static_cast<int>(A);

	if (A <= 256) {
		constexpr int kBlock = 256; // 8 warps/block
		const int blocks = static_cast<int>((M + 7) / 8);
		if (A <= 128) {
			FusedPPOPolicyHeadWarpKernel<4><<<blocks, kBlock, 0, stream>>>(
				logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
				M, Ai, fullLogA, invTempPtr, entScalePtr, gradScalePtr, clipR, batchSizeRatio, maskEntropy
			);
		} else {
			FusedPPOPolicyHeadWarpKernel<8><<<blocks, kBlock, 0, stream>>>(
				logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
				M, Ai, fullLogA, invTempPtr, entScalePtr, gradScalePtr, clipR, batchSizeRatio, maskEntropy
			);
		}
	} else {
		constexpr int kBlock = 256;
		const int blocks = static_cast<int>(M);
		FusedPPOPolicyHeadBlockFallbackKernel<<<blocks, kBlock, 0, stream>>>(
			logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
			M, Ai, fullLogA, invTempPtr, entScalePtr, gradScalePtr, clipR, batchSizeRatio, maskEntropy
		);
	}
	CheckKernelCuda(cudaGetLastError(), "FusedPPOPolicyHeadKernel");
}

void GGL::CUDAKernels::LaunchFusedRolloutSample(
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
) {
	if (M <= 0 || A <= 0)
		return;
	BumpRngCounterKernel<<<1, 1, 0, stream>>>(rngCounter);
	constexpr int kBlock = 256; // 8 warps/block
	const int blocks = static_cast<int>((M + 7) / 8);
	const int Ai = static_cast<int>(A);
	if (A <= 128) {
		FusedRolloutSampleWarpKernel<4><<<blocks, kBlock, 0, stream>>>(
			logits, masks, outActionsI64, outActionsI32, outLogProbs, rngCounter, M, Ai, invTempPtr
		);
	} else {
		FusedRolloutSampleWarpKernel<8><<<blocks, kBlock, 0, stream>>>(
			logits, masks, outActionsI64, outActionsI32, outLogProbs, rngCounter, M, Ai, invTempPtr
		);
	}
	CheckKernelCuda(cudaGetLastError(), "FusedRolloutSampleWarpKernel");
}

void GGL::CUDAKernels::LaunchScaleByScalarPtr(
	float* data,
	const float* scalarPtr,
	int64_t n,
	cudaStream_t stream
) {
	if (n <= 0)
		return;
	constexpr int kBlock = 256;
	const int64_t n4 = (n + 3) >> 2;
	const int blocks = static_cast<int>((n4 + kBlock - 1) / kBlock);
	ScaleByScalarPtrKernel<<<blocks, kBlock, 0, stream>>>(data, scalarPtr, n);
	CheckKernelCuda(cudaGetLastError(), "ScaleByScalarPtrKernel");
}

void GGL::CUDAKernels::LaunchFusedGAE(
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
) {
	if (T <= 0 || N <= 0)
		return;

	// Use thread-local device scratch for per-block Chan stats (reused without alloc churn).
	constexpr int kMaxCachedBlocks = 1024;
	static thread_local int s_cachedDev = -1;
	static thread_local double* s_blockStats = nullptr;
	int curDev = 0;
	cudaGetDevice(&curDev);
	if (!s_blockStats || s_cachedDev != curDev) {
		if (s_blockStats)
			cudaFree(s_blockStats);
		CheckKernelCuda(cudaMalloc(&s_blockStats, kMaxCachedBlocks * 16 * sizeof(double)), "LaunchFusedGAE malloc blockStats");
		s_cachedDev = curDev;
	}

	int scanBlocks = 0;
	if (N <= 1024) {
		constexpr int kScanBlock = 32; // 1 warp/block -> 16 blocks for N=512 across T4 SMs
		scanBlocks = static_cast<int>((N + kScanBlock - 1) / kScanBlock);
		if (scanBlocks > kMaxCachedBlocks)
			throw std::runtime_error("LaunchFusedGAE exceeded kMaxCachedBlocks");
		FusedGAEScanKernel<kScanBlock><<<scanBlocks, kScanBlock, 0, stream>>>(
			rewards, terminals, values, lastValues, hasTruncs,
			outAdvantages, outTargetValues, outReturns, s_blockStats,
			T, N, gamma, lambda, returnStd, clipRange, termNotTerminal, termNormal
		);
	} else {
		constexpr int kScanBlock = 256;
		scanBlocks = static_cast<int>((N + kScanBlock - 1) / kScanBlock);
		if (scanBlocks > kMaxCachedBlocks)
			throw std::runtime_error("LaunchFusedGAE exceeded kMaxCachedBlocks");
		FusedGAEScanKernel<kScanBlock><<<scanBlocks, kScanBlock, 0, stream>>>(
			rewards, terminals, values, lastValues, hasTruncs,
			outAdvantages, outTargetValues, outReturns, s_blockStats,
			T, N, gamma, lambda, returnStd, clipRange, termNotTerminal, termNormal
		);
	}
	CheckKernelCuda(cudaGetLastError(), "FusedGAEScanKernel");

	FinalizeGAEStatsKernel<<<1, 1, 0, stream>>>(s_blockStats, scanBlocks, statsOut15);
	CheckKernelCuda(cudaGetLastError(), "FinalizeGAEStatsKernel");

	if (normalizeAdvantages) {
		constexpr int kNormBlock = 256;
		const int64_t total = T * N;
		const int64_t total4 = (total + 3) >> 2;
		const int normBlocks = static_cast<int>((total4 + kNormBlock - 1) / kNormBlock);
		NormalizeAdvantagesFromStatsKernel<<<normBlocks, kNormBlock, 0, stream>>>(
			outAdvantages, statsOut15, total
		);
		CheckKernelCuda(cudaGetLastError(), "NormalizeAdvantagesFromStatsKernel");
	}
}

#endif
