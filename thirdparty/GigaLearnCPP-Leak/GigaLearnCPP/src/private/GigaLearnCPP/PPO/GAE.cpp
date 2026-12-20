#include "GAE.h"
#include "../Util/CPUKernels.h"
#ifdef RG_CUDA_KERNELS
#include "../Util/GigaLearnKernels.h"
#endif
#include <cstring>
#include <vector>
#include <cmath>

#ifdef RG_CUDA_SUPPORT
namespace {
	void RunGAEScanLoopCUDA(
		int64_t T,
		const torch::Tensor& deltas,
		const torch::Tensor& gaeDiscount,
		const torch::Tensor& retDiscount,
		const torch::Tensor& rewards,
		torch::Tensor& gaeCarry,
		torch::Tensor& retCarry,
		torch::Tensor& outAdvantages,
		torch::Tensor& outReturns
	) {
		gaeCarry.zero_();
		retCarry.zero_();

		auto deltaSlices   = deltas.unbind(0);
		auto gaeDiscSlices = gaeDiscount.unbind(0);
		auto retDiscSlices = retDiscount.unbind(0);
		auto rewSlices     = rewards.unbind(0);
		auto advOutSlices  = outAdvantages.unbind(0);
		auto retOutSlices  = outReturns.unbind(0);

		for (int64_t t = T - 1; t >= 0; --t) {
			gaeCarry.mul_(gaeDiscSlices[t]).add_(deltaSlices[t]);
			advOutSlices[t].copy_(gaeCarry);

			retCarry.mul_(retDiscSlices[t]).add_(rewSlices[t]);
			retOutSlices[t].copy_(retCarry);
		}
	}
}
#endif

void GGL::GAE::ComputeVectorized(
	const torch::Tensor& rewards,
	const torch::Tensor& terminals,
	const torch::Tensor& values,
	const torch::Tensor& lastValues,
	const torch::Tensor& truncFlatIndices,
	const torch::Tensor& truncValues,
	torch::Tensor& outAdvantages,
	torch::Tensor& outTargetValues,
	torch::Tensor& outReturns,
	float& outRewClipPortion,
	float& outRawAdvAbsMean,
	float gamma,
	float lambda,
	float returnStd,
	float clipRange,
	bool normalizeAdvantages,
	CudaGraphState* graphState,
	SummaryStats* outSummaryStats
) {
	RG_NO_GRAD;

	const int64_t T = rewards.size(0);
	const int64_t N = rewards.size(1);
	RG_ASSERT(T > 0 && N > 0);
	auto f32Opts = values.options();

	if (rewards.is_cpu()) {
		const float* rewPtr     = rewards.const_data_ptr<float>();
		const uint8_t* termPtr  = terminals.const_data_ptr<uint8_t>();
		const float* valPtr     = values.const_data_ptr<float>();
		const float* lastValPtr = lastValues.const_data_ptr<float>();
		float* advPtr = outAdvantages.data_ptr<float>();
		float* tgtPtr = outTargetValues.data_ptr<float>();
		float* retPtr = outReturns.data_ptr<float>();

		thread_local std::vector<std::vector<std::pair<int64_t, float>>> truncByRow;
		bool hasTruncs = truncFlatIndices.defined() && truncFlatIndices.numel() > 0;
		if (hasTruncs) {
			truncByRow.resize((size_t)T);
			for (int64_t t = 0; t < T; t++)
				truncByRow[t].clear();
			const int64_t* tIdxPtr = truncFlatIndices.const_data_ptr<int64_t>();
			const float* tValPtr   = truncValues.const_data_ptr<float>();
			const int64_t K = truncFlatIndices.numel();
			for (int64_t k = 0; k < K; k++) {
				int64_t flat = tIdxPtr[k];
				if (flat < 0 || flat >= T * N)
					continue;
				int64_t tr = flat / N;
				int64_t tp = flat % N;
				truncByRow[tr].emplace_back(tp, tValPtr[k]);
			}
		}

		thread_local std::vector<float> prevGae, prevRet, rowScratch;
		prevGae.assign((size_t)N, 0.0f);
		prevRet.assign((size_t)N, 0.0f);
		if (hasTruncs)
			rowScratch.resize((size_t)N);

		double totalRew = 0.0;
		double totalClippedRew = 0.0;
		double rawAdvAbsSum = 0.0;
		double rawRewSum = 0.0;
		double retAbsSum = 0.0;
		double tgtAbsSum = 0.0;
		double errSqSum = 0.0;
		double retWCount = 0.0, retWMean = 0.0, retWM2 = 0.0;
		double tgtWCount = 0.0, tgtWMean = 0.0, tgtWM2 = 0.0;
		int64_t normalTermCount = 0;
		int64_t anyTermCount = 0;

		const float gammaLambda = gamma * lambda;
		const float invStd = (returnStd != 0.0f) ? (1.0f / returnStd) : 1.0f;
		const float retScale = (returnStd != 0.0f) ? returnStd : 1.0f;
		const bool doClip = (returnStd != 0.0f && clipRange > 0.0f);
		const float negClip = -clipRange;

		for (int64_t t = T - 1; t >= 0; --t) {
			const int64_t row = t * N;
			const float* nextValRow = (t == T - 1) ? lastValPtr : (valPtr + row + N);
			if (hasTruncs && !truncByRow[t].empty()) {
				std::memcpy(rowScratch.data(), nextValRow, (size_t)N * sizeof(float));
				for (const auto& kv : truncByRow[t])
					rowScratch[kv.first] = kv.second;
				nextValRow = rowScratch.data();
			}

			for (int64_t p = 0; p < N; ++p) {
				const int64_t idx = row + p;
				const uint8_t term = termPtr[idx];
				const float notDone  = (term != (uint8_t)RLGC::TerminalType::NORMAL) ? 1.0f : 0.0f;
				const bool isNotTerm = (term == (uint8_t)RLGC::TerminalType::NOT_TERMINAL);
				const float notEpEnd = isNotTerm ? 1.0f : 0.0f;
				normalTermCount += (term == (uint8_t)RLGC::TerminalType::NORMAL) ? 1 : 0;
				anyTermCount += (!isNotTerm) ? 1 : 0;

				const float rawR = rewPtr[idx];
				rawRewSum += (double)rawR;
				float curR = rawR * invStd;
				if (doClip) {
					totalRew += std::abs((double)curR);
					if (curR < negClip) curR = negClip;
					else if (curR > clipRange) curR = clipRange;
					totalClippedRew += std::abs((double)curR);
				}

				const float v = valPtr[idx];
				const float nv = nextValRow[p];
				const float delta = curR + gamma * nv * notDone - v;
				const float gae = delta + gammaLambda * notEpEnd * prevGae[p];
				// Bootstrap discounted raw return across TRUNCATED and rollout boundary (t == T - 1).
				const float nextRet = (isNotTerm && t < T - 1) ? prevRet[p] : (nv * retScale);
				const float ret = rawR + gamma * notDone * nextRet;

				prevGae[p] = gae;
				prevRet[p] = ret;

				const float tgt = v + gae;
				advPtr[idx] = gae;
				tgtPtr[idx] = tgt;
				retPtr[idx] = ret;

				rawAdvAbsSum += std::abs((double)gae);
				retAbsSum += std::abs((double)ret);
				tgtAbsSum += std::abs((double)tgt);
				const double dErr = (double)tgt - (double)v;
				errSqSum += dErr * dErr;

				retWCount += 1.0;
				const double invRC = 1.0 / retWCount;
				const double dr = (double)ret - retWMean;
				retWMean += dr * invRC;
				retWM2 += dr * ((double)ret - retWMean);

				tgtWCount += 1.0;
				const double dt = (double)tgt - tgtWMean;
				tgtWMean += dt * invRC;
				tgtWM2 += dt * ((double)tgt - tgtWMean);
			}
		}

		const double invTotal = 1.0 / (double)(T * N);
		outRewClipPortion = doClip
			? (float)((totalRew - totalClippedRew) / RS_MAX(totalRew, 1e-7))
			: 0.0f;
		outRawAdvAbsMean = (float)(rawAdvAbsSum * invTotal);

		if (outSummaryStats) {
			outSummaryStats->avgStepReward = (float)(rawRewSum * invTotal);
			outSummaryStats->normalTermFrac = (float)((double)normalTermCount * invTotal);
			outSummaryStats->anyTermFrac = (float)((double)anyTermCount * invTotal);
			outSummaryStats->avgAbsReturn = (float)(retAbsSum * invTotal);
			outSummaryStats->avgAbsTargetVal = (float)(tgtAbsSum * invTotal);
			outSummaryStats->explainedVariance = (tgtWM2 > 1e-12)
				? (float)(1.0 - errSqSum / tgtWM2)
				: 0.0f;
			outSummaryStats->returnCount = T * N;
			outSummaryStats->returnMean = retWMean;
			outSummaryStats->returnM2 = retWM2;
			outSummaryStats->valid = true;
		}

		if (normalizeAdvantages) {
			const int64_t total = T * N;
			double meanD = 0.0;
#if defined(__AVX2__)
			__m256 vSum = _mm256_setzero_ps();
			int64_t i = 0;
			for (; i + 8 <= total; i += 8)
				vSum = _mm256_add_ps(vSum, _mm256_loadu_ps(advPtr + i));
			alignas(32) float tmpS[8];
			_mm256_store_ps(tmpS, vSum);
			for (int k = 0; k < 8; k++) meanD += (double)tmpS[k];
			for (; i < total; i++) meanD += (double)advPtr[i];
#else
			for (int64_t i = 0; i < total; i++)
				meanD += (double)advPtr[i];
#endif
			const float meanF = (float)(meanD * invTotal);

			double varD = 0.0;
#if defined(__AVX2__)
			const __m256 vMean = _mm256_set1_ps(meanF);
			__m256 vVar = _mm256_setzero_ps();
			i = 0;
			for (; i + 8 <= total; i += 8) {
				__m256 d = _mm256_sub_ps(_mm256_loadu_ps(advPtr + i), vMean);
				vVar = _mm256_fmadd_ps(d, d, vVar);
			}
			_mm256_store_ps(tmpS, vVar);
			for (int k = 0; k < 8; k++) varD += (double)tmpS[k];
			for (; i < total; i++) {
				double d = (double)advPtr[i] - (double)meanF;
				varD += d * d;
			}
#else
			for (int64_t i = 0; i < total; i++) {
				double d = (double)advPtr[i] - (double)meanF;
				varD += d * d;
			}
#endif
			const float stdF = (float)std::sqrt(varD * invTotal);
			const float invAdvStd = (stdF < 1e-6f) ? 0.0f : (1.0f / stdF);
#if defined(__AVX2__)
			i = 0;
			const __m256 vInv = _mm256_set1_ps(invAdvStd);
			for (; i + 8 <= total; i += 8)
				_mm256_storeu_ps(advPtr + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(advPtr + i), vMean), vInv));
			for (; i < total; i++)
				advPtr[i] = (advPtr[i] - meanF) * invAdvStd;
#else
			for (int64_t i = 0; i < total; i++)
				advPtr[i] = (advPtr[i] - meanF) * invAdvStd;
#endif
		}
		return;
	}

#ifdef RG_CUDA_SUPPORT
	c10::cuda::CUDAGuard devGuard(values.device());
#endif

#ifdef RG_CUDA_KERNELS
	if (values.is_cuda() && rewards.is_contiguous() && terminals.is_contiguous() && values.is_contiguous()
		&& outAdvantages.is_contiguous() && outTargetValues.is_contiguous() && outReturns.is_contiguous()) {
		const bool hasTruncs = truncFlatIndices.defined() && truncFlatIndices.numel() > 0;
		if (hasTruncs) {
			if (T > 1)
				outTargetValues.slice(0, 0, T - 1).copy_(values.slice(0, 1, T));
			outTargetValues[T - 1].copy_(lastValues);
			outTargetValues.view({ -1 }).index_copy_(0, truncFlatIndices, truncValues);
		}

		const int devIdx = values.device().index();
		auto stream = c10::cuda::getCurrentCUDAStream(devIdx);

		torch::Tensor statsGPU, statsCPU;
		if (graphState) {
			if (!graphState->fusedStatsGPU.defined() || graphState->fusedStatsDev != devIdx || graphState->fusedStatsGPU.numel() < 15) {
				graphState->fusedStatsGPU = torch::empty({ 15 }, values.options().dtype(torch::kFloat64));
				graphState->fusedStatsCPU = torch::empty({ 15 }, torch::TensorOptions().dtype(torch::kFloat64).pinned_memory(true));
				graphState->fusedStatsDev = devIdx;
			}
			statsGPU = graphState->fusedStatsGPU;
			statsCPU = graphState->fusedStatsCPU;
		} else {
			statsGPU = torch::empty({ 15 }, values.options().dtype(torch::kFloat64));
			statsCPU = torch::empty({ 15 }, torch::TensorOptions().dtype(torch::kFloat64));
		}

		CUDAKernels::LaunchFusedGAE(
			rewards.const_data_ptr<float>(),
			terminals.const_data_ptr<uint8_t>(),
			values.const_data_ptr<float>(),
			lastValues.const_data_ptr<float>(),
			hasTruncs,
			outAdvantages.data_ptr<float>(),
			outTargetValues.data_ptr<float>(),
			outReturns.data_ptr<float>(),
			statsGPU.data_ptr<double>(),
			T, N, gamma, lambda, returnStd, clipRange, normalizeAdvantages,
			static_cast<uint8_t>(RLGC::TerminalType::NOT_TERMINAL),
			static_cast<uint8_t>(RLGC::TerminalType::NORMAL),
			stream.stream()
		);

		statsCPU.copy_(statsGPU, /*non_blocking=*/true);
		stream.synchronize();

		const double* st = statsCPU.const_data_ptr<double>();
		const double invTotal = 1.0 / static_cast<double>(T * N);
		const bool doClip = (returnStd != 0.0f && clipRange > 0.0f);
		outRewClipPortion = doClip
			? static_cast<float>((st[2] - st[3]) / RS_MAX(st[2], 1e-7))
			: 0.0f;
		outRawAdvAbsMean = static_cast<float>(st[4] * invTotal);

		if (outSummaryStats) {
			outSummaryStats->avgStepReward = static_cast<float>(st[0] * invTotal);
			outSummaryStats->normalTermFrac = static_cast<float>(st[1] * invTotal);
			outSummaryStats->anyTermFrac = static_cast<float>(st[14] * invTotal);
			outSummaryStats->avgAbsReturn = static_cast<float>(st[5] * invTotal);
			outSummaryStats->avgAbsTargetVal = static_cast<float>(st[6] * invTotal);
			outSummaryStats->explainedVariance = (st[12] > 1e-12)
				? static_cast<float>(1.0 - st[13] / st[12])
				: 0.0f;
			outSummaryStats->returnCount = T * N;
			outSummaryStats->returnMean = st[9];
			outSummaryStats->returnM2 = st[10];
			outSummaryStats->valid = true;
		}
		return;
	}
#endif

	torch::Tensor nextValues = torch::empty_like(values);
	if (T > 1)
		nextValues.slice(0, 0, T - 1).copy_(values.slice(0, 1, T));
	nextValues[T - 1].copy_(lastValues);

	if (truncFlatIndices.defined() && truncFlatIndices.numel() > 0)
		nextValues.view({ -1 }).index_copy_(0, truncFlatIndices, truncValues);

	torch::Tensor notDone  = (terminals != (uint8_t)RLGC::TerminalType::NORMAL).to(torch::kFloat32);
	torch::Tensor notEpEnd = (terminals == (uint8_t)RLGC::TerminalType::NOT_TERMINAL).to(torch::kFloat32);

	torch::Tensor normRewards;
	outRewClipPortion = 0.0f;
	torch::Tensor absScaledSum, absClippedSum;
	bool hasClipStats = false;

	if (returnStd != 0.0f) {
		torch::Tensor scaledRews = rewards / returnStd;
		if (clipRange > 0.0f) {
			normRewards = scaledRews.clamp(-clipRange, clipRange);
			absScaledSum = scaledRews.abs().sum();
			absClippedSum = normRewards.abs().sum();
			hasClipStats = true;
		} else {
			normRewards = scaledRews;
		}
	} else {
		normRewards = rewards;
	}

	torch::Tensor deltas      = normRewards + (gamma * nextValues * notDone) - values;
	torch::Tensor gaeDiscount = (gamma * lambda) * notEpEnd;
	torch::Tensor retDiscount = gamma * notEpEnd;

#ifdef RG_CUDA_SUPPORT
	auto stream = c10::cuda::getCurrentCUDAStream(values.device().index());
	if (graphState) {
		const int devIdx = values.device().index();
		cudaStream_t curStreamPtr = stream.stream();
		CudaGraphState::Slot* matched = nullptr;
		for (int s = 0; s < 2; s++) {
			auto& sl = graphState->slots[s];
			if (sl.captured &&
				sl.T == T && sl.N == N &&
				sl.deviceIndex == devIdx &&
				sl.streamPtr == curStreamPtr &&
				sl.gamma == gamma &&
				sl.lambda == lambda) {
				matched = &sl;
				break;
			}
		}

		if (!matched) {
			int victim = (!graphState->slots[0].captured) ? 0
				: ((!graphState->slots[1].captured) ? 1
				: ((graphState->slots[0].lastUseSeq <= graphState->slots[1].lastUseSeq) ? 0 : 1));
			auto& sl = graphState->slots[victim];
			sl.Reset();
			sl.T = T;
			sl.N = N;
			sl.deviceIndex = devIdx;
			sl.streamPtr = curStreamPtr;
			sl.gamma = gamma;
			sl.lambda = lambda;
			sl.staticDeltas  = torch::empty({ T, N }, f32Opts);
			sl.staticGaeDisc = torch::empty({ T, N }, f32Opts);
			sl.staticRetDisc = torch::empty({ T, N }, f32Opts);
			sl.staticRewards = torch::empty({ T, N }, f32Opts);
			sl.staticAdvOut  = torch::empty({ T, N }, f32Opts);
			sl.staticRetOut  = torch::empty({ T, N }, f32Opts);
			sl.gaeCarry      = torch::zeros({ N }, f32Opts);
			sl.retCarry      = torch::zeros({ N }, f32Opts);
			sl.pool          = at::cuda::graph_pool_handle();
			sl.graph         = std::make_unique<at::cuda::CUDAGraph>();

			sl.staticDeltas.copy_(deltas);
			sl.staticGaeDisc.copy_(gaeDiscount);
			sl.staticRetDisc.copy_(retDiscount);
			sl.staticRewards.copy_(rewards);

			RunGAEScanLoopCUDA(T, sl.staticDeltas, sl.staticGaeDisc, sl.staticRetDisc, sl.staticRewards,
				sl.gaeCarry, sl.retCarry, sl.staticAdvOut, sl.staticRetOut);
			stream.synchronize();

			sl.graph->capture_begin(sl.pool, cudaStreamCaptureModeThreadLocal);
			RunGAEScanLoopCUDA(T, sl.staticDeltas, sl.staticGaeDisc, sl.staticRetDisc, sl.staticRewards,
				sl.gaeCarry, sl.retCarry, sl.staticAdvOut, sl.staticRetOut);
			sl.graph->capture_end();
			stream.synchronize();
			sl.captured = true;
			matched = &sl;
		} else {
			matched->staticDeltas.copy_(deltas);
			matched->staticGaeDisc.copy_(gaeDiscount);
			matched->staticRetDisc.copy_(retDiscount);
			matched->staticRewards.copy_(rewards);
			matched->graph->replay();
		}
		matched->lastUseSeq = ++graphState->useSeq;
		outAdvantages.copy_(matched->staticAdvOut);
		outReturns.copy_(matched->staticRetOut);
	} else
#endif
	{
		torch::Tensor gae = torch::zeros({ N }, f32Opts);
		torch::Tensor ret = torch::zeros({ N }, f32Opts);
		auto deltaSlices   = deltas.unbind(0);
		auto gaeDiscSlices = gaeDiscount.unbind(0);
		auto retDiscSlices = retDiscount.unbind(0);
		auto rewSlices     = rewards.unbind(0);
		auto advOutSlices  = outAdvantages.unbind(0);
		auto retOutSlices  = outReturns.unbind(0);
		for (int64_t t = T - 1; t >= 0; --t) {
			gae.mul_(gaeDiscSlices[t]).add_(deltaSlices[t]);
			advOutSlices[t].copy_(gae);
			ret.mul_(retDiscSlices[t]).add_(rewSlices[t]);
			retOutSlices[t].copy_(ret);
		}
	}

	torch::add_out(outTargetValues, values, outAdvantages);

	torch::Tensor scalarStats = hasClipStats
		? torch::stack({ outAdvantages.abs().mean(), absScaledSum, absClippedSum }).cpu()
		: outAdvantages.abs().mean().unsqueeze(0).cpu();
	const float* sPtr = scalarStats.const_data_ptr<float>();
	outRawAdvAbsMean = sPtr[0];
	if (hasClipStats) {
		float totalRew = sPtr[1];
		float totalClipped = sPtr[2];
		outRewClipPortion = (totalRew - totalClipped) / RS_MAX(totalRew, 1e-7f);
	}

	if (normalizeAdvantages) {
		torch::Tensor flatAdv = outAdvantages.view({ -1 });
		torch::Tensor mean = flatAdv.mean();
		torch::Tensor std = flatAdv.std(/*unbiased=*/false);
		outAdvantages.sub_(mean).div_(std + 1e-8f);
	}
}

void GGL::GAE::Compute(
	torch::Tensor rews, torch::Tensor terminals, torch::Tensor valPreds, torch::Tensor truncValPreds,
	torch::Tensor& outAdvantages, torch::Tensor& outTargetValues, torch::Tensor& outReturns, float& outRewClipPortion,
	float gamma, float lambda, float returnStd, float clipRange
) {
	bool hasTruncValPreds = truncValPreds.defined();

	float prevLambda = 0;
	int numReturns = (int)rews.size(0);
	RG_ASSERT(numReturns > 0);
	RG_ASSERT(valPreds.size(0) >= numReturns);
	RG_ASSERT(terminals.size(0) == numReturns);
	outAdvantages = torch::zeros(numReturns);
	outReturns = torch::zeros(numReturns);
	float prevRet = 0;
	int truncCount = 0;

	float totalRew = 0, totalClippedRew = 0;

	rews = rews.contiguous();
	terminals = terminals.contiguous();
	valPreds = valPreds.contiguous();
	if (hasTruncValPreds)
		truncValPreds = truncValPreds.contiguous();

	const bool isU8 = (terminals.scalar_type() == torch::kUInt8);
	auto _terminalsU8 = isU8 ? terminals.const_data_ptr<uint8_t>() : nullptr;
	auto _terminalsI8 = isU8 ? nullptr : terminals.const_data_ptr<int8_t>();
	auto _rews = rews.const_data_ptr<float>();
	auto _valPreds = valPreds.const_data_ptr<float>();

	const float* _truncValPreds = hasTruncValPreds ? truncValPreds.const_data_ptr<float>() : NULL;
	int numTruncs = hasTruncValPreds ? (int)truncValPreds.size(0) : 0;

	auto _outReturns = std::vector<float>(numReturns, 0);
	auto _outAdvantages = std::vector<float>(numReturns, 0);

	for (int step = numReturns - 1; step >= 0; step--) {
		uint8_t terminal = isU8 ? _terminalsU8[step] : (uint8_t)_terminalsI8[step];
		float done = terminal == RLGC::TerminalType::NORMAL;
		float trunc = terminal == RLGC::TerminalType::TRUNCATED;

		float curReward;
		if (returnStd != 0) {
			curReward = _rews[step] / returnStd;
			totalRew += abs(curReward);
			if (clipRange > 0)
				curReward = RS_CLAMP(curReward, -clipRange, clipRange);
			totalClippedRew += abs(curReward);
		} else {
			curReward = _rews[step];
			totalRew += abs(curReward);
		}

		float nextValPred;
		if (terminal == RLGC::TerminalType::TRUNCATED) {
			if (!hasTruncValPreds)
				RG_ERR_CLOSE("GAE encountered a truncated terminal, but has no truncated val pred");
			if (truncCount >= numTruncs)
				RG_ERR_CLOSE("GAE encountered too many truncated terminals, not enough val preds (max: " << numTruncs << ")");
			nextValPred = _truncValPreds[truncCount++];
		} else if (terminal == RLGC::TerminalType::NORMAL) {
			nextValPred = 0.0f;
		} else {
			RG_ASSERT(step + 1 < valPreds.size(0));
			nextValPred = _valPreds[step + 1];
		}

		float predReturn = curReward + gamma * nextValPred * (1 - done);
		float delta = predReturn - _valPreds[step];
		float curReturn = _rews[step] + prevRet * gamma * (1 - done) * (1 - trunc);
		_outReturns[step] = curReturn;

		prevLambda = delta + gamma * lambda * (1 - done) * (1 - trunc) * prevLambda;
		_outAdvantages[step] = prevLambda;

		prevRet = curReturn;
	}

	if (hasTruncValPreds && truncCount != truncValPreds.size(0))
		RG_ERR_CLOSE("GAE didn't receive expected truncation count (only " << truncCount << "/" << truncValPreds.size(0) << ")");

	outReturns = torch::tensor(_outReturns);
	outAdvantages = torch::tensor(_outAdvantages);
	outTargetValues = valPreds.slice(0, 0, numReturns) + outAdvantages;
	outRewClipPortion = (totalRew - totalClippedRew) / RS_MAX(totalRew, 1e-7f);
}
