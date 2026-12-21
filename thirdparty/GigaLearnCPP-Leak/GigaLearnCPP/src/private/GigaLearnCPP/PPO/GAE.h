#pragma once
#include <RLGymCPP/BasicTypes/Lists.h>
#include "../FrameworkTorch.h"
#include <memory>

namespace GGL {
	namespace GAE {
		struct SummaryStats {
			float avgStepReward = 0.0f;
			float normalTermFrac = 0.0f;
			float anyTermFrac = 0.0f;
			float avgAbsReturn = 0.0f;
			float avgAbsTargetVal = 0.0f;
			float explainedVariance = 0.0f;
			int64_t returnCount = 0;
			double returnMean = 0.0;
			double returnM2 = 0.0;
			bool valid = false;
		};

#ifdef RG_CUDA_SUPPORT
		struct CudaGraphState {
			struct Slot {
				bool captured = false;
				int64_t T = 0, N = 0;
				int deviceIndex = -1;
				cudaStream_t streamPtr = nullptr;
				float gamma = 0.0f, lambda = 0.0f;
				uint64_t lastUseSeq = 0;

				torch::Tensor staticDeltas, staticGaeDisc, staticRetDisc, staticRewards;
				torch::Tensor staticAdvOut, staticRetOut, gaeCarry, retCarry;
				std::unique_ptr<at::cuda::CUDAGraph> graph;
				at::cuda::MempoolId_t pool{ 0, 0 };

				void Reset() {
					if (graph)
						graph->reset();
					graph.reset();
					staticDeltas = torch::Tensor();
					staticGaeDisc = torch::Tensor();
					staticRetDisc = torch::Tensor();
					staticRewards = torch::Tensor();
					staticAdvOut = torch::Tensor();
					staticRetOut = torch::Tensor();
					gaeCarry = torch::Tensor();
					retCarry = torch::Tensor();
					captured = false;
				}
			};
			Slot slots[2];
			torch::Tensor fusedStatsGPU;
			torch::Tensor fusedStatsCPU;
			int fusedStatsDev = -1;
			uint64_t useSeq = 0;

			void Reset() {
				slots[0].Reset();
				slots[1].Reset();
				fusedStatsGPU = torch::Tensor();
				fusedStatsCPU = torch::Tensor();
				fusedStatsDev = -1;
			}

			~CudaGraphState() {
				Reset();
			}
		};
#else
		struct CudaGraphState {};
#endif

		void Compute(
			torch::Tensor rews, torch::Tensor terminals, torch::Tensor valPreds, torch::Tensor tTruncValPreds,
			torch::Tensor& outAdvantages, torch::Tensor& outValues, torch::Tensor& outReturns, float& outRewClipPortion,
			float gamma = 0.99f, float lambda = 0.95f, float returnStd = 0, float clipRange = 10
		);

		void ComputeVectorized(
			const torch::Tensor& rewards,           // [T, N] float32 (CPU or CUDA)
			const torch::Tensor& terminals,         // [T, N] uint8 (CPU or CUDA)
			const torch::Tensor& values,            // [T, N] float32 (CPU or CUDA)
			const torch::Tensor& lastValues,        // [N] float32 (CPU or CUDA)
			const torch::Tensor& truncFlatIndices,  // [numTruncs] int64 (may be empty)
			const torch::Tensor& truncValues,       // [numTruncs] float32 (may be empty)
			torch::Tensor& outAdvantages,           // [T, N] float32
			torch::Tensor& outTargetValues,         // [T, N] float32
			torch::Tensor& outReturns,              // [T, N] float32
			float& outRewClipPortion,
			float& outRawAdvAbsMean,
			float gamma = 0.99f,
			float lambda = 0.95f,
			float returnStd = 0.0f,
			float clipRange = 10.0f,
			bool normalizeAdvantages = true,
			CudaGraphState* graphState = nullptr,
			SummaryStats* outSummaryStats = nullptr
		);
	}
}
