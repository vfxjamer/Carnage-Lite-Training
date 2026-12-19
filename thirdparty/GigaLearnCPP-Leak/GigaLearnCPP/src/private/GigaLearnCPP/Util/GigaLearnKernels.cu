#ifdef RG_CUDA_SUPPORT

#include "GigaLearnKernels.h"
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

	inline void CheckKernelCuda(cudaError_t err, const char* what) {
		if (err != cudaSuccess)
			throw std::runtime_error(std::string("GigaLearnKernels CUDA error (") + what + "): " + cudaGetErrorString(err));
	}

	__device__ __forceinline__ double AtomicAddDouble(double* address, double val) {
#if __CUDA_ARCH__ >= 600
		return atomicAdd(address, val);
#else
		unsigned long long int* address_as_ull = (unsigned long long int*)address;
		unsigned long long int old = *address_as_ull, assumed;
		do {
			assumed = old;
			old = atomicCAS(
				address_as_ull,
				assumed,
				__double_as_longlong(val + __longlong_as_double(assumed))
			);
		} while (assumed != old);
		return __longlong_as_double(old);
#endif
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

	// 1 warp (32 threads) per row; 8 warps (256 threads) per block.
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
		int64_t obsSize,
		int64_t numActions
	) {
		const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
		if (r >= M)
			return;

		const int lane = threadIdx.x & 31;
		const int64_t srcRow = idx[r];

		const float* __restrict__ sObs = srcObs + srcRow * obsSize;
		float* __restrict__ dObs = dstObs + r * obsSize;
		for (int64_t j = lane; j < obsSize; j += 32)
			dObs[j] = sObs[j];

		const uint8_t* __restrict__ sMask = srcMasks + srcRow * numActions;
		uint8_t* __restrict__ dMask = dstMasks + r * numActions;
		for (int64_t j = lane; j < numActions; j += 32)
			dMask[j] = sMask[j];

		if (lane == 0) {
			dstActs[r] = srcActs[srcRow];
			dstOldLp[r] = srcOldLp[srcRow];
			dstAdv[r] = srcAdv[srcRow];
			dstTgt[r] = srcTgt[srcRow];
		}
	}

	// Register-cached warp-per-row fused PPO policy head (A <= 256, covers Carnage A=108).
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
		int64_t A,
		const float* __restrict__ invTempPtr,
		const float* __restrict__ entScalePtr,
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
		const float entScale = *entScalePtr;

		if (i < M) {
			constexpr float ACTION_MIN_PROB = 1e-11f;
			constexpr float ACTION_DISABLED_LOGIT = -1e10f;
			const float invTemp = *invTempPtr;
			const float invM = 1.0f / static_cast<float>(M);
			const float wOverM = batchSizeRatio * invM;
			const float clipLow = 1.0f - clipR;
			const float clipHigh = 1.0f + clipR;
			const float fullLogA = logf(static_cast<float>(A > 2 ? A : 2));

			const float* __restrict__ rLogits = logits + i * A;
			const uint8_t* __restrict__ rMask = masks + i * A;
			float* __restrict__ rDLogits = dLogits + i * A;
			const int64_t actIdx = acts[i];

			float regS[MAX_CHUNKS];
			float regRs[MAX_CHUNKS];
			float regP[MAX_CHUNKS];
			float regLp[MAX_CHUNKS];
			float regGp[MAX_CHUNKS];
			uint8_t regValid[MAX_CHUNKS];

			float localMax = -1e30f;
			float localAllMax = -1e30f;
			int localValidCount = 0;

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int64_t a = static_cast<int64_t>(lane) + static_cast<int64_t>(c) * 32;
				if (a < A) {
					const uint8_t valid = rMask[a] != 0 ? 1 : 0;
					regValid[c] = valid;
					const float s = valid ? (rLogits[a] * invTemp) : ACTION_DISABLED_LOGIT;
					regS[c] = s;
					if (valid) {
						localMax = fmaxf(localMax, s);
						localValidCount++;
					}
					localAllMax = fmaxf(localAllMax, s);
				} else {
					regValid[c] = 0;
					regS[c] = -1e30f;
				}
			}

			const int enabledCount = WarpReduceSumInt(localValidCount);
			const float maxLogit = (enabledCount > 0) ? WarpReduceMax(localMax) : WarpReduceMax(localAllMax);

			float localSumExp = 0.0f;
			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int64_t a = static_cast<int64_t>(lane) + static_cast<int64_t>(c) * 32;
				if (a < A) {
					float ev = 0.0f;
					if (enabledCount == 0 || regValid[c]) {
						ev = expf(regS[c] - maxLogit);
						localSumExp += ev;
					}
					regS[c] = ev;
				}
			}

			const float sumExp = WarpReduceSum(localSumExp);
			const float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 1.0f;

			float localRawEnt = 0.0f;
			float localLpAct = 0.0f;

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int64_t a = static_cast<int64_t>(lane) + static_cast<int64_t>(c) * 32;
				if (a < A) {
					const float rawS = regS[c] * invSum;
					regRs[c] = rawS;
					float p = rawS;
					float gm = 1.0f;
					if (p < ACTION_MIN_PROB) {
						p = ACTION_MIN_PROB;
						gm = 0.0f;
					} else if (p > 1.0f) {
						p = 1.0f;
						gm = 0.0f;
					}
					const float lp = logf(p);
					regP[c] = p;
					regLp[c] = lp;
					regGp[c] = gm;
					localRawEnt -= p * lp;
					if (a == actIdx)
						localLpAct = lp;
				}
			}

			const float rawEntropy = WarpReduceSum(localRawEnt);
			const float lpAct = WarpReduceSum(localLpAct);

			const bool zeroMaskedEnt = maskEntropy && (enabledCount <= 1);
			const float denom = maskEntropy
				? (zeroMaskedEnt ? 1.0f : logf(static_cast<float>(enabledCount > 2 ? enabledCount : 2)))
				: fullLogA;
			const float ent_i = zeroMaskedEnt ? 0.0f : (rawEntropy / denom);

			const float logRatio = fminf(fmaxf(lpAct - oldLp[i], -20.0f), 20.0f);
			const float ratio = expf(logRatio);
			const float aVal = adv[i];
			const float clippedRatio = fminf(fmaxf(ratio, clipLow), clipHigh);
			const float surr1 = ratio * aVal;
			const float surr2 = clippedRatio * aVal;
			const float polObj = fminf(surr1, surr2);

			const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
			const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
			const float gradLpAct = useSurr1 ? (-wOverM * aVal * ratio) : 0.0f;

			float localDot = 0.0f;
			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int64_t a = static_cast<int64_t>(lane) + static_cast<int64_t>(c) * 32;
				if (a < A) {
					const float cm = regGp[c];
					float g = cm * entCoeff * (regLp[c] + 1.0f);
					if (a == actIdx)
						g += cm * (gradLpAct / regP[c]);
					regGp[c] = g;
					localDot += regRs[c] * g;
				}
			}

			const float dot = WarpReduceSum(localDot);

			#pragma unroll
			for (int c = 0; c < MAX_CHUNKS; c++) {
				const int64_t a = static_cast<int64_t>(lane) + static_cast<int64_t>(c) * 32;
				if (a < A) {
					rDLogits[a] = (enabledCount > 0) ? (invTemp * regRs[c] * (regGp[c] - dot)) : 0.0f;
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
		int64_t A,
		const float* __restrict__ invTempPtr,
		const float* __restrict__ entScalePtr,
		float clipR,
		float batchSizeRatio,
		bool maskEntropy
	) {
		const int64_t i = static_cast<int64_t>(blockIdx.x);
		if (i >= M)
			return;

		constexpr float ACTION_MIN_PROB = 1e-11f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;
		const float invTemp = *invTempPtr;
		const float entScale = *entScalePtr;
		const float invM = 1.0f / static_cast<float>(M);
		const float wOverM = batchSizeRatio * invM;
		const float clipLow = 1.0f - clipR;
		const float clipHigh = 1.0f + clipR;
		const float fullLogA = logf(static_cast<float>(A > 2 ? A : 2));

		const float* __restrict__ rLogits = logits + i * A;
		const uint8_t* __restrict__ rMask = masks + i * A;
		float* __restrict__ rDLogits = dLogits + i * A;
		const int64_t actIdx = acts[i];

		__shared__ float smemVal[8];
		__shared__ float smemAllMax[8];
		__shared__ int smemCnt[8];

		const int tid = threadIdx.x;
		const int warpId = tid >> 5;
		const int lane = tid & 31;

		float localMax = -1e30f;
		float localAllMax = -1e30f;
		int localValid = 0;
		for (int64_t a = tid; a < A; a += blockDim.x) {
			const uint8_t valid = rMask[a] != 0 ? 1 : 0;
			const float s = valid ? (rLogits[a] * invTemp) : ACTION_DISABLED_LOGIT;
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
		for (int64_t a = tid; a < A; a += blockDim.x) {
			const uint8_t valid = rMask[a] != 0 ? 1 : 0;
			float ev = 0.0f;
			if (enabledCount == 0 || valid) {
				const float s = valid ? (rLogits[a] * invTemp) : ACTION_DISABLED_LOGIT;
				ev = expf(s - maxLogit);
				localSumExp += ev;
			}
			rDLogits[a] = ev; // scratch pass 1
		}
		localSumExp = WarpReduceSum(localSumExp);
		if (lane == 0)
			smemVal[warpId] = localSumExp;
		__syncthreads();
		if (tid == 0) {
			float se = 0.0f;
			for (int w = 0; w < 8; w++)
				se += smemVal[w];
			smemVal[0] = (se > 0.0f) ? (1.0f / se) : 1.0f;
		}
		__syncthreads();
		const float invSum = smemVal[0];

		float localRawEnt = 0.0f;
		float localLpAct = 0.0f;
		for (int64_t a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			float p = rawS;
			if (p < ACTION_MIN_PROB) p = ACTION_MIN_PROB;
			else if (p > 1.0f) p = 1.0f;
			const float lp = logf(p);
			localRawEnt -= p * lp;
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

		const float logRatio = fminf(fmaxf(lpAct - oldLp[i], -20.0f), 20.0f);
		const float ratio = expf(logRatio);
		const float aVal = adv[i];
		const float clippedRatio = fminf(fmaxf(ratio, clipLow), clipHigh);
		const float surr1 = ratio * aVal;
		const float surr2 = clippedRatio * aVal;
		const float polObj = fminf(surr1, surr2);

		const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
		const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
		const float gradLpAct = useSurr1 ? (-wOverM * aVal * ratio) : 0.0f;

		float localDot = 0.0f;
		for (int64_t a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			float p = rawS;
			float cm = 1.0f;
			if (p < ACTION_MIN_PROB) { p = ACTION_MIN_PROB; cm = 0.0f; }
			else if (p > 1.0f) { p = 1.0f; cm = 0.0f; }
			const float lp = logf(p);
			float g = cm * entCoeff * (lp + 1.0f);
			if (a == actIdx)
				g += cm * (gradLpAct / p);
			localDot += rawS * g;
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

		for (int64_t a = tid; a < A; a += blockDim.x) {
			const float rawS = rDLogits[a] * invSum;
			float p = rawS;
			float cm = 1.0f;
			if (p < ACTION_MIN_PROB) { p = ACTION_MIN_PROB; cm = 0.0f; }
			else if (p > 1.0f) { p = 1.0f; cm = 0.0f; }
			const float lp = logf(p);
			float g = cm * entCoeff * (lp + 1.0f);
			if (a == actIdx)
				g += cm * (gradLpAct / p);
			rDLogits[a] = (enabledCount > 0) ? (invTemp * rawS * (g - dot)) : 0.0f;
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

	__global__ void ScaleByScalarPtrKernel(
		float* __restrict__ data,
		const float* __restrict__ scalarPtr,
		int64_t n
	) {
		const float s = *scalarPtr;
		if (s == 1.0f)
			return;
		const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		if (idx < n)
			data[idx] *= s;
	}

	__global__ void FusedGAEScanKernel(
		const float* __restrict__ rewards,
		const uint8_t* __restrict__ terminals,
		const float* __restrict__ values,
		float* __restrict__ outAdvantages,
		float* __restrict__ outTargetValues,
		float* __restrict__ outReturns,
		double* __restrict__ statsOut9,
		int64_t T,
		int64_t N,
		float gamma,
		float lambda,
		float returnStd,
		float clipRange,
		uint8_t termNotTerminal,
		uint8_t termNormal
	) {
		const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

		double tRawRew = 0.0;
		double tNormTerm = 0.0;
		double tAbsScaled = 0.0;
		double tAbsClipped = 0.0;
		double tRawAdvAbs = 0.0;
		double tRetAbs = 0.0;
		double tTgtAbs = 0.0;
		double tAdvSum = 0.0;
		double tAdvSqSum = 0.0;

		if (p < N) {
			const float gammaLambda = gamma * lambda;
			const float invStd = (returnStd != 0.0f) ? (1.0f / returnStd) : 1.0f;
			const bool doScale = (returnStd != 0.0f);
			const bool doClip = (returnStd != 0.0f && clipRange > 0.0f);
			const float negClip = -clipRange;

			float prevGae = 0.0f;
			float prevRet = 0.0f;

			for (int64_t t = T - 1; t >= 0; --t) {
				const int64_t idx = t * N + p;
				const uint8_t term = terminals[idx];
				const float notDone = (term != termNormal) ? 1.0f : 0.0f;
				const float notEpEnd = (term == termNotTerminal) ? 1.0f : 0.0f;
				if (term == termNormal)
					tNormTerm += 1.0;

				const float rawR = rewards[idx];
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

				const float v = values[idx];
				const float nv = outTargetValues[idx]; // Pre-populated with nextValues (incl. truncValues)
				const float delta = curR + gamma * nv * notDone - v;
				const float gae = delta + gammaLambda * notEpEnd * prevGae;
				const float ret = rawR + gamma * notEpEnd * prevRet;

				prevGae = gae;
				prevRet = ret;

				const float tgt = v + gae;
				outAdvantages[idx] = gae;
				outTargetValues[idx] = tgt;
				outReturns[idx] = ret;

				const double dGae = static_cast<double>(gae);
				tRawAdvAbs += fabs(dGae);
				tAdvSum += dGae;
				tAdvSqSum += dGae * dGae;
				tRetAbs += fabs(static_cast<double>(ret));
				tTgtAbs += fabs(static_cast<double>(tgt));
			}
		}

		__shared__ double smem[9][256];
		const int tid = threadIdx.x;
		smem[0][tid] = tRawRew;
		smem[1][tid] = tNormTerm;
		smem[2][tid] = tAbsScaled;
		smem[3][tid] = tAbsClipped;
		smem[4][tid] = tRawAdvAbs;
		smem[5][tid] = tRetAbs;
		smem[6][tid] = tTgtAbs;
		smem[7][tid] = tAdvSum;
		smem[8][tid] = tAdvSqSum;
		__syncthreads();

		for (int stride = 128; stride > 0; stride >>= 1) {
			if (tid < stride) {
				#pragma unroll
				for (int k = 0; k < 9; k++)
					smem[k][tid] += smem[k][tid + stride];
			}
			__syncthreads();
		}

		if (tid < 9 && smem[tid][0] != 0.0)
			AtomicAddDouble(&statsOut9[tid], smem[tid][0]);
	}

	__global__ void NormalizeAdvantagesFromStatsKernel(
		float* __restrict__ adv,
		const double* __restrict__ statsOut9,
		int64_t total
	) {
		const double invTotal = 1.0 / static_cast<double>(total);
		const double meanD = statsOut9[7] * invTotal;
		const double varD = fmax(0.0, statsOut9[8] * invTotal - meanD * meanD);
		const float meanF = static_cast<float>(meanD);
		const float invStd = 1.0f / (sqrtf(static_cast<float>(varD)) + 1e-8f);

		const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		if (idx < total)
			adv[idx] = (adv[idx] - meanF) * invStd;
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
	constexpr int kBlock = 256; // 8 warps/block, 1 row/warp
	const int blocks = static_cast<int>((M + 7) / 8);
	FusedGatherMinibatchKernel<<<blocks, kBlock, 0, stream>>>(
		idx, srcObs, srcActs, srcMasks, srcOldLp, srcAdv, srcTgt,
		dstObs, dstActs, dstMasks, dstOldLp, dstAdv, dstTgt,
		M, obsSize, numActions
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
	cudaStream_t stream
) {
	if (M <= 0 || A <= 0)
		return;
	CheckKernelCuda(cudaMemsetAsync(ppoLossOut, 0, sizeof(float), stream), "LaunchFusedPPOPolicyHead memset ppoLossOut");
	CheckKernelCuda(cudaMemsetAsync(mbStatsOut, 0, 4 * sizeof(float), stream), "LaunchFusedPPOPolicyHead memset mbStatsOut");

	if (A <= 256) {
		constexpr int kBlock = 256; // 8 warps/block
		const int blocks = static_cast<int>((M + 7) / 8);
		if (A <= 128) {
			FusedPPOPolicyHeadWarpKernel<4><<<blocks, kBlock, 0, stream>>>(
				logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
				M, A, invTempPtr, entScalePtr, clipR, batchSizeRatio, maskEntropy
			);
		} else {
			FusedPPOPolicyHeadWarpKernel<8><<<blocks, kBlock, 0, stream>>>(
				logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
				M, A, invTempPtr, entScalePtr, clipR, batchSizeRatio, maskEntropy
			);
		}
	} else {
		constexpr int kBlock = 256;
		const int blocks = static_cast<int>(M);
		FusedPPOPolicyHeadBlockFallbackKernel<<<blocks, kBlock, 0, stream>>>(
			logits, masks, acts, oldLp, adv, dLogits, ppoLossOut, mbStatsOut,
			M, A, invTempPtr, entScalePtr, clipR, batchSizeRatio, maskEntropy
		);
	}
	CheckKernelCuda(cudaGetLastError(), "FusedPPOPolicyHeadKernel");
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
	const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
	ScaleByScalarPtrKernel<<<blocks, kBlock, 0, stream>>>(data, scalarPtr, n);
	CheckKernelCuda(cudaGetLastError(), "ScaleByScalarPtrKernel");
}

void GGL::CUDAKernels::LaunchFusedGAE(
	const float* rewards,
	const uint8_t* terminals,
	const float* values,
	float* outAdvantages,
	float* outTargetValues,
	float* outReturns,
	double* statsOut9,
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
	CheckKernelCuda(cudaMemsetAsync(statsOut9, 0, 9 * sizeof(double), stream), "LaunchFusedGAE memset statsOut9");

	constexpr int kBlock = 256;
	const int scanBlocks = static_cast<int>((N + kBlock - 1) / kBlock);
	FusedGAEScanKernel<<<scanBlocks, kBlock, 0, stream>>>(
		rewards, terminals, values,
		outAdvantages, outTargetValues, outReturns, statsOut9,
		T, N, gamma, lambda, returnStd, clipRange, termNotTerminal, termNormal
	);
	CheckKernelCuda(cudaGetLastError(), "FusedGAEScanKernel");

	if (normalizeAdvantages) {
		const int64_t total = T * N;
		const int normBlocks = static_cast<int>((total + kBlock - 1) / kBlock);
		NormalizeAdvantagesFromStatsKernel<<<normBlocks, kBlock, 0, stream>>>(
			outAdvantages, statsOut9, total
		);
		CheckKernelCuda(cudaGetLastError(), "NormalizeAdvantagesFromStatsKernel");
	}
}

#endif
