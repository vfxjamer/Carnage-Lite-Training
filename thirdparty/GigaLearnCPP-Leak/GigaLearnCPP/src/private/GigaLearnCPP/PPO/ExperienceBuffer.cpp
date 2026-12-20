#include "ExperienceBuffer.h"
#include <algorithm>
#include <numeric>

using namespace torch;

GGL::ExperienceBuffer::ExperienceBuffer(int seed, torch::Device device) :
	seed(seed), device(device), rng(seed) {
}

void GGL::ExperienceBuffer::Allocate(
	int64_t totalSteps,
	int64_t numMaxPlayers,
	int64_t obsSize,
	int64_t numActions,
	int64_t maxTruncSlots
) {
	RG_NO_GRAD;

	this->allocatedTotalSteps = totalSteps;
	this->obsSize = obsSize;
	this->numActions = numActions;
	this->maxTruncSlots = maxTruncSlots;

	auto f32Opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	auto i64Opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
	auto u8Opts  = torch::TensorOptions().dtype(torch::kUInt8).device(device);

	data.states       = torch::empty({ totalSteps, obsSize }, f32Opts);
	data.actions      = torch::empty({ totalSteps }, i64Opts);
	data.logProbs     = torch::empty({ totalSteps }, f32Opts);
	data.values       = torch::empty({ totalSteps }, f32Opts);
	data.rewards      = torch::empty({ totalSteps }, f32Opts);
	data.terminals    = torch::empty({ totalSteps }, u8Opts);
	data.actionMasks  = torch::empty({ totalSteps, numActions }, u8Opts);
	data.advantages   = torch::empty({ totalSteps }, f32Opts);
	data.targetValues = torch::empty({ totalSteps }, f32Opts);
	data.returns      = torch::empty({ totalSteps }, f32Opts);

	data.lastObs      = torch::empty({ numMaxPlayers, obsSize }, f32Opts);
	data.lastValues   = torch::empty({ numMaxPlayers }, f32Opts);

	data.truncObs         = torch::empty({ maxTruncSlots, obsSize }, f32Opts);
	data.truncValues      = torch::empty({ maxTruncSlots }, f32Opts);
	data.truncFlatIndices = torch::empty({ maxTruncSlots }, i64Opts);

	permIndices = torch::empty({ totalSteps }, i64Opts);
}

void GGL::ExperienceBuffer::BindRolloutShape(int64_t numSteps, int64_t numPlayers, int64_t g0Players, int64_t g1Players) {
	if (boundSteps == numSteps && boundPlayers == numPlayers && boundG0 == g0Players && boundG1 == g1Players)
		return;
	RG_NO_GRAD;

	const int64_t total = numSteps * numPlayers;
	RG_ASSERT(total <= allocatedTotalSteps);

	boundSteps = numSteps;
	boundPlayers = numPlayers;
	boundG0 = g0Players;
	boundG1 = g1Players;

	active.numSteps = numSteps;
	active.numPlayers = numPlayers;
	active.totalSteps = total;

	active.flatStates       = data.states.slice(0, 0, total);
	active.flatActions      = data.actions.slice(0, 0, total);
	active.flatLogProbs     = data.logProbs.slice(0, 0, total);
	active.flatTargetValues = data.targetValues.slice(0, 0, total);
	active.flatActionMasks  = data.actionMasks.slice(0, 0, total);
	active.flatAdvantages   = data.advantages.slice(0, 0, total);

	active.states       = active.flatStates.view({ numSteps, numPlayers, obsSize });
	active.actions      = active.flatActions.view({ numSteps, numPlayers });
	active.logProbs     = active.flatLogProbs.view({ numSteps, numPlayers });
	active.values       = data.values.slice(0, 0, total).view({ numSteps, numPlayers });
	active.rewards      = data.rewards.slice(0, 0, total).view({ numSteps, numPlayers });
	active.terminals    = data.terminals.slice(0, 0, total).view({ numSteps, numPlayers });
	active.actionMasks  = active.flatActionMasks.view({ numSteps, numPlayers, numActions });
	active.advantages   = active.flatAdvantages.view({ numSteps, numPlayers });
	active.targetValues = active.flatTargetValues.view({ numSteps, numPlayers });
	active.returns      = data.returns.slice(0, 0, total).view({ numSteps, numPlayers });

	if (g0Players > 0 || g1Players > 0) {
		auto bindGroupSlices = [&](const torch::Tensor& src, std::vector<std::array<torch::Tensor, 2>>& dst) {
			dst.resize(numSteps);
			for (int64_t t = 0; t < numSteps; t++) {
				torch::Tensor row = src[t];
				if (g0Players > 0) dst[t][0] = row.slice(0, 0, g0Players);
				if (g1Players > 0) dst[t][1] = row.slice(0, g0Players, g0Players + g1Players);
			}
		};
		bindGroupSlices(active.states,      active.groupStates);
		bindGroupSlices(active.actionMasks, active.groupMasks);
		bindGroupSlices(active.actions,     active.groupActions);
		bindGroupSlices(active.logProbs,    active.groupLogProbs);
		bindGroupSlices(active.values,      active.groupValues);
		bindGroupSlices(active.rewards,     active.groupRewards);
		bindGroupSlices(active.terminals,   active.groupTerminals);
	}
}

void GGL::ExperienceBuffer::ShuffleIndices() {
	RG_NO_GRAD;
	auto activePerm = permIndices.slice(0, 0, active.totalSteps);
	if (device.is_cuda()) {
		torch::randperm_out(activePerm, active.totalSteps);
	} else {
		int64_t* ptr = activePerm.data_ptr<int64_t>();
		std::iota(ptr, ptr + active.totalSteps, int64_t{ 0 });
		std::shuffle(ptr, ptr + active.totalSteps, rng);
	}
}

void GGL::ExperienceBuffer::FillMinibatch(
	int64_t startIdx,
	int64_t miniBatchSize,
	torch::Tensor& outObs,
	torch::Tensor& outActs,
	torch::Tensor& outMasks,
	torch::Tensor& outOldLogProbs,
	torch::Tensor& outAdvantages,
	torch::Tensor& outTargetVals
) const {
	RG_NO_GRAD;
	if (device.is_cpu()) {
		const int64_t* idxPtr = permIndices.const_data_ptr<int64_t>() + startIdx;
		const float* srcStates = active.flatStates.const_data_ptr<float>();
		const int64_t* srcActs = active.flatActions.const_data_ptr<int64_t>();
		const uint8_t* srcMasks = active.flatActionMasks.const_data_ptr<uint8_t>();
		const float* srcLogProbs = active.flatLogProbs.const_data_ptr<float>();
		const float* srcAdv = active.flatAdvantages.const_data_ptr<float>();
		const float* srcTgt = active.flatTargetValues.const_data_ptr<float>();

		float* dstStates = outObs.data_ptr<float>();
		int64_t* dstActs = outActs.data_ptr<int64_t>();
		uint8_t* dstMasks = outMasks.data_ptr<uint8_t>();
		float* dstLogProbs = outOldLogProbs.data_ptr<float>();
		float* dstAdv = outAdvantages.data_ptr<float>();
		float* dstTgt = outTargetVals.data_ptr<float>();

		const size_t obsBytes = (size_t)obsSize * sizeof(float);
		const size_t maskBytes = (size_t)numActions;

		for (int64_t i = 0; i < miniBatchSize; i++) {
			const int64_t row = idxPtr[i];
			std::memcpy(dstStates + (size_t)i * obsSize, srcStates + (size_t)row * obsSize, obsBytes);
			std::memcpy(dstMasks + (size_t)i * numActions, srcMasks + (size_t)row * numActions, maskBytes);
			dstActs[i] = srcActs[row];
			dstLogProbs[i] = srcLogProbs[row];
			dstAdv[i] = srcAdv[row];
			dstTgt[i] = srcTgt[row];
		}
		return;
	}
	auto mbIdx = permIndices.slice(0, startIdx, startIdx + miniBatchSize);
	torch::index_select_out(outObs,         active.flatStates,       0, mbIdx);
	torch::index_select_out(outActs,        active.flatActions,      0, mbIdx);
	torch::index_select_out(outMasks,       active.flatActionMasks,  0, mbIdx);
	torch::index_select_out(outOldLogProbs, active.flatLogProbs,     0, mbIdx);
	torch::index_select_out(outAdvantages,  active.flatAdvantages,   0, mbIdx);
	torch::index_select_out(outTargetVals,  active.flatTargetValues, 0, mbIdx);
}

GGL::ExperienceTensors GGL::ExperienceBuffer::_GetSamples(const int64_t* indices, size_t size) const {
	Tensor tIndices = torch::tensor(IList(indices, indices + size), torch::TensorOptions().dtype(torch::kInt64));
	if (device.is_cuda())
		tIndices = tIndices.to(device);
	ExperienceTensors result;
	result.states       = torch::index_select(active.flatStates, 0, tIndices);
	result.actions      = torch::index_select(active.flatActions, 0, tIndices);
	result.logProbs     = torch::index_select(active.flatLogProbs, 0, tIndices);
	result.targetValues = torch::index_select(active.flatTargetValues, 0, tIndices);
	result.actionMasks  = torch::index_select(active.flatActionMasks, 0, tIndices);
	result.advantages   = torch::index_select(active.flatAdvantages, 0, tIndices);
	if (data.values.defined() && active.totalSteps > 0)
		result.values = torch::index_select(data.values.slice(0, 0, active.totalSteps), 0, tIndices);
	return result;
}

std::vector<GGL::ExperienceTensors> GGL::ExperienceBuffer::GetAllBatchesShuffled(int64_t batchSize, bool overbatching) {
	RG_NO_GRAD;
	const int64_t expSize = active.totalSteps > 0 ? active.totalSteps : data.states.size(0);
	std::vector<int64_t> indices((size_t)expSize);
	std::iota(indices.begin(), indices.end(), 0);
	std::shuffle(indices.begin(), indices.end(), rng);

	std::vector<ExperienceTensors> result;
	for (int64_t startIdx = 0; startIdx + batchSize <= expSize; startIdx += batchSize) {
		int64_t curBatchSize = batchSize;
		if (startIdx + batchSize * 2 > expSize && overbatching)
			curBatchSize = expSize - startIdx;
		result.push_back(_GetSamples(indices.data() + startIdx, (size_t)curBatchSize));
	}

	return result;
}
