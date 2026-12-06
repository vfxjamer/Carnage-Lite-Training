#pragma once
#include "../FrameworkTorch.h"
#include <array>
#include <random>

namespace GGL {

	struct ExperienceTensors {
		torch::Tensor
			states,
			actions,
			logProbs,
			values,
			rewards,
			terminals,
			actionMasks,
			advantages,
			targetValues,
			returns;

		torch::Tensor
			lastObs,
			lastValues,
			truncObs,
			truncValues,
			truncFlatIndices;

		auto begin() { return &states; }
		auto end() { return &returns + 1; }
		auto begin() const { return &states; }
		auto end() const { return &returns + 1; }
	};

	struct RolloutViews {
		int64_t numSteps = 0;
		int64_t numPlayers = 0;
		int64_t totalSteps = 0;

		torch::Tensor
			states,
			actions,
			logProbs,
			values,
			rewards,
			terminals,
			actionMasks,
			advantages,
			targetValues,
			returns;

		torch::Tensor
			flatStates,
			flatActions,
			flatLogProbs,
			flatTargetValues,
			flatActionMasks,
			flatAdvantages;

		std::vector<std::array<torch::Tensor, 2>>
			groupStates,
			groupMasks,
			groupActions,
			groupLogProbs,
			groupValues,
			groupRewards,
			groupTerminals;
	};

	class ExperienceBuffer {
	public:
		torch::Device device;
		int seed;
		int64_t allocatedTotalSteps = 0;
		int64_t maxTruncSlots = 0;
		int64_t obsSize = 0;
		int64_t numActions = 0;
		int64_t boundSteps = -1;
		int64_t boundPlayers = -1;
		int64_t boundG0 = -1;
		int64_t boundG1 = -1;

		ExperienceTensors data;
		RolloutViews active;
		torch::Tensor permIndices;

		std::default_random_engine rng;

		ExperienceBuffer(int seed, torch::Device device);

		void Allocate(
			int64_t totalSteps,
			int64_t numMaxPlayers,
			int64_t obsSize,
			int64_t numActions,
			int64_t maxTruncSlots
		);

		void BindRolloutShape(int64_t numSteps, int64_t numPlayers, int64_t g0Players = 0, int64_t g1Players = 0);

		void ShuffleIndices();

		void FillMinibatch(
			int64_t startIdx,
			int64_t miniBatchSize,
			torch::Tensor& outObs,
			torch::Tensor& outActs,
			torch::Tensor& outMasks,
			torch::Tensor& outOldLogProbs,
			torch::Tensor& outAdvantages,
			torch::Tensor& outTargetVals
		) const;

		ExperienceTensors _GetSamples(const int64_t* indices, size_t size) const;
		std::vector<ExperienceTensors> GetAllBatchesShuffled(int64_t batchSize, bool overbatching);
	};
}
