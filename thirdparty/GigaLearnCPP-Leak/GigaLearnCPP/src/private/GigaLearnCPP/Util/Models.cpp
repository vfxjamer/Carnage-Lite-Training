#include "Models.h"

#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/csrc/api/include/torch/nn/utils/convert_parameters.h>
#include <torch/nn/modules/normalization.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/init.h>
#include <cmath>
#include <cstring>
#include <optional>
#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDAGuard.h>
#endif

GGL::Model::Model(
	const char* modelName,
	ModelConfig config,
	torch::Device device,
	bool allocateOptim,
	bool useOrthogonalInit,
	float outputInitGain) :
	modelName(modelName), device(device), seq({}), config(config) {

	if (!config.IsValid())
		RG_ERR_CLOSE("Failed to create model \"" << modelName << "\" with invalid config");

	int lastSize = config.numInputs;
	for (int i = 0; i < (int)config.layerSizes.size(); i++) {
		seq->push_back(torch::nn::Linear(lastSize, config.layerSizes[i]));
		if (config.addLayerNorm)
			seq->push_back(torch::nn::LayerNorm(torch::nn::LayerNormOptions({ (int64_t)config.layerSizes[i] })));
		lastSize = config.layerSizes[i];
		AddActivationFunc(seq, config.activationType);
	}

	if (config.addOutputLayer) {
		seq->push_back(torch::nn::Linear(lastSize, config.numOutputs));
	} else {
		config.numOutputs = config.layerSizes.back();
	}

	if (useOrthogonalInit) {
		RG_NO_GRAD;
		double hiddenGain = 1.0;
		switch (config.activationType) {
		case ModelActivationType::RELU:
		case ModelActivationType::LEAKY_RELU:
			hiddenGain = std::sqrt(2.0);
			break;
		case ModelActivationType::TANH:
			hiddenGain = 5.0 / 3.0;
			break;
		case ModelActivationType::SIGMOID:
			hiddenGain = 1.0;
			break;
		}
		int lastLinearIdx = -1;
		for (int i = 0; i < (int)seq->size(); i++) {
			if (dynamic_cast<torch::nn::LinearImpl*>(seq->ptr(i).get()))
				lastLinearIdx = i;
		}
		for (int i = 0; i < (int)seq->size(); i++) {
			if (auto* lin = dynamic_cast<torch::nn::LinearImpl*>(seq->ptr(i).get())) {
				const double gain = (config.addOutputLayer && i == lastLinearIdx)
					? static_cast<double>(outputInitGain)
					: hiddenGain;
				torch::nn::init::orthogonal_(lin->weight, gain);
				if (lin->bias.defined())
					torch::nn::init::zeros_(lin->bias);
			} else if (auto* ln = dynamic_cast<torch::nn::LayerNormImpl*>(seq->ptr(i).get())) {
				if (ln->options.elementwise_affine()) {
					if (ln->weight.defined())
						torch::nn::init::ones_(ln->weight);
					if (ln->bias.defined())
						torch::nn::init::zeros_(ln->bias);
				}
			}
		}
	}

	register_module("seq", seq);
	seq->to(device, torch::kFloat32);
	if (allocateOptim) {
		optim = MakeOptimizer(config, this->parameters(), 0);
		fastAdamSupported = (config.optimType == ModelOptimType::ADAM || config.optimType == ModelOptimType::ADAMW);
		fastAdamIsAdamW = (config.optimType == ModelOptimType::ADAMW);
	} else {
		optim = nullptr;
		fastAdamSupported = false;
		fastAdamIsAdamW = false;
	}
	fastBeta1 = config.adamBeta1;
	fastBeta2 = config.adamBeta2;
	fastEps = config.adamEps;
	fastWeightDecay = config.weightDecay;
}

const GGL::CPUKernels::PackedMLP& GGL::Model::GetOrBuildPackedMLP() {
	if (cpuPackedVersion == cpuWeightVersion && cpuPackedMLP.valid)
		return cpuPackedMLP;

	cpuPackedMLP.layers.clear();
	cpuPackedMLP.maxDim = 0;
	cpuPackedMLP.valid = false;

	const int numMods = (int)seq->size();
	for (int i = 0; i < numMods; i++) {
		auto mod = seq->ptr(i);
		if (auto* lin = dynamic_cast<torch::nn::LinearImpl*>(mod.get())) {
			CPUKernels::PackedLayer layer;
			torch::Tensor w = lin->weight.detach().contiguous();
			if (w.device().is_cuda() || w.scalar_type() != torch::kFloat32) {
				cpuPackedMLP.valid = false;
				return cpuPackedMLP;
			}
			layer.outDim = (int)w.size(0);
			layer.inDim = (int)w.size(1);
			layer.outPadded = (layer.outDim + 15) & ~15;
			layer.hasBias = lin->bias.defined();

			// Transpose [out, in] -> [in, outPadded]
			layer.weightT.assign((size_t)layer.inDim * layer.outPadded, 0.0f);
			const float* srcW = w.const_data_ptr<float>();
			for (int o = 0; o < layer.outDim; o++) {
				for (int k = 0; k < layer.inDim; k++)
					layer.weightT[(size_t)k * layer.outPadded + o] = srcW[(size_t)o * layer.inDim + k];
			}

			layer.bias.assign((size_t)layer.outPadded, 0.0f);
			if (layer.hasBias) {
				torch::Tensor b = lin->bias.detach().contiguous();
				std::memcpy(layer.bias.data(), b.const_data_ptr<float>(), (size_t)layer.outDim * sizeof(float));
			}

			// Fuse optional subsequent LayerNorm and Activation into this layer
			if (i + 1 < numMods) {
				if (auto* ln = dynamic_cast<torch::nn::LayerNormImpl*>(seq->ptr(i + 1).get())) {
					if (ln->options.normalized_shape().size() != 1 || ln->options.normalized_shape()[0] != layer.outDim) {
						cpuPackedMLP.valid = false;
						return cpuPackedMLP;
					}
					layer.hasLayerNorm = true;
					layer.lnEps = (float)ln->options.eps();
					layer.lnAffine = ln->options.elementwise_affine();
					if (layer.lnAffine) {
						torch::Tensor g = ln->weight.detach().contiguous();
						torch::Tensor beta = ln->bias.detach().contiguous();
						layer.lnGamma.assign(g.const_data_ptr<float>(), g.const_data_ptr<float>() + layer.outDim);
						layer.lnBeta.assign(beta.const_data_ptr<float>(), beta.const_data_ptr<float>() + layer.outDim);
					}
					i++;
				}
			}

			if (i + 1 < numMods) {
				auto nextMod = seq->ptr(i + 1);
				if (dynamic_cast<torch::nn::ReLUImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::RELU;
					i++;
				} else if (auto* lrelu = dynamic_cast<torch::nn::LeakyReLUImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::LEAKY_RELU;
					layer.leakySlope = (float)lrelu->options.negative_slope();
					i++;
				} else if (dynamic_cast<torch::nn::SigmoidImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::SIGMOID;
					i++;
				} else if (dynamic_cast<torch::nn::TanhImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::TANH;
					i++;
				}
			}

			cpuPackedMLP.maxDim = std::max(cpuPackedMLP.maxDim, layer.outDim);
			cpuPackedMLP.layers.push_back(std::move(layer));
		} else {
			// Unknown module layout -> fallback cleanly to LibTorch Forward
			cpuPackedMLP.valid = false;
			return cpuPackedMLP;
		}
	}

	cpuPackedMLP.valid = !cpuPackedMLP.layers.empty();
	cpuPackedVersion = cpuWeightVersion;
	return cpuPackedMLP;
}

GGL::CPUKernels::TrainMLPView& GGL::Model::GetOrBuildTrainView() {
	if (!cpuTrainMLP.layers.empty() && cpuTrainMLP.valid) {
		if (cpuTrainVersion != cpuWeightVersion) {
			cpuTrainMLP.RefreshWeights();
			cpuTrainVersion = cpuWeightVersion;
		}
		return cpuTrainMLP;
	}

	cpuTrainMLP.layers.clear();
	cpuTrainMLP.maxDim = 0;
	cpuTrainMLP.valid = false;

	auto ensureGradPtr = [](torch::Tensor& p) -> float* {
		if (!p.defined() || !p.requires_grad())
			return nullptr;
		if (!p.grad().defined())
			p.mutable_grad() = torch::zeros_like(p);
		if (!p.grad().is_contiguous())
			p.mutable_grad() = p.grad().contiguous();
		return p.grad().data_ptr<float>();
	};

	const int numMods = (int)seq->size();
	for (int i = 0; i < numMods; i++) {
		auto mod = seq->ptr(i);
		if (auto* lin = dynamic_cast<torch::nn::LinearImpl*>(mod.get())) {
			if (!lin->weight.is_cpu() || lin->weight.scalar_type() != torch::kFloat32 || !lin->weight.is_contiguous()) {
				cpuTrainMLP.valid = false;
				return cpuTrainMLP;
			}
			CPUKernels::TrainLayerView layer;
			layer.outDim = (int)lin->weight.size(0);
			layer.inDim = (int)lin->weight.size(1);
			layer.weightOrig = lin->weight.const_data_ptr<float>();
			layer.gradWeight = ensureGradPtr(lin->weight);
			layer.hasBias = lin->bias.defined();
			if (layer.hasBias) {
				if (!lin->bias.is_contiguous()) {
					cpuTrainMLP.valid = false;
					return cpuTrainMLP;
				}
				layer.bias = lin->bias.const_data_ptr<float>();
				layer.gradBias = ensureGradPtr(lin->bias);
			}

			if (i + 1 < numMods) {
				if (auto* ln = dynamic_cast<torch::nn::LayerNormImpl*>(seq->ptr(i + 1).get())) {
					if (ln->options.normalized_shape().size() != 1 || ln->options.normalized_shape()[0] != layer.outDim) {
						cpuTrainMLP.valid = false;
						return cpuTrainMLP;
					}
					layer.hasLayerNorm = true;
					layer.lnEps = (float)ln->options.eps();
					layer.lnAffine = ln->options.elementwise_affine();
					if (layer.lnAffine) {
						if (!ln->weight.is_contiguous() || !ln->bias.is_contiguous()) {
							cpuTrainMLP.valid = false;
							return cpuTrainMLP;
						}
						layer.lnGamma = ln->weight.const_data_ptr<float>();
						layer.lnBeta = ln->bias.const_data_ptr<float>();
						layer.gradGamma = ensureGradPtr(ln->weight);
						layer.gradBeta = ensureGradPtr(ln->bias);
					}
					i++;
				}
			}

			if (i + 1 < numMods) {
				auto nextMod = seq->ptr(i + 1);
				if (dynamic_cast<torch::nn::ReLUImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::RELU;
					i++;
				} else if (auto* lrelu = dynamic_cast<torch::nn::LeakyReLUImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::LEAKY_RELU;
					layer.leakySlope = (float)lrelu->options.negative_slope();
					i++;
				} else if (dynamic_cast<torch::nn::SigmoidImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::SIGMOID;
					i++;
				} else if (dynamic_cast<torch::nn::TanhImpl*>(nextMod.get())) {
					layer.act = CPUKernels::ActKind::TANH;
					i++;
				}
			}

			layer.SyncWeightsFromTorch();
			cpuTrainMLP.maxDim = std::max(cpuTrainMLP.maxDim, layer.outDim);
			cpuTrainMLP.layers.push_back(std::move(layer));
		} else {
			cpuTrainMLP.valid = false;
			return cpuTrainMLP;
		}
	}

	cpuTrainMLP.valid = !cpuTrainMLP.layers.empty();
	cpuTrainVersion = cpuWeightVersion;
	return cpuTrainMLP;
}

void GGL::Model::EnsureFastAdamCache() {
	if (fastAdamBuilt || !fastAdamSupported || !optim)
		return;

	auto& groups = optim->param_groups();
	if (groups.size() != 1) {
		fastAdamSupported = false;
		return;
	}

	auto& group = groups[0];
	if (fastAdamIsAdamW) {
		const auto& opt = static_cast<const torch::optim::AdamWOptions&>(group.options());
		if (opt.amsgrad()) { fastAdamSupported = false; return; }
		fastBeta1 = (float)std::get<0>(opt.betas());
		fastBeta2 = (float)std::get<1>(opt.betas());
		fastEps = (float)opt.eps();
		fastWeightDecay = (float)opt.weight_decay();
	} else {
		const auto& opt = static_cast<const torch::optim::AdamOptions&>(group.options());
		if (opt.amsgrad()) { fastAdamSupported = false; return; }
		fastBeta1 = (float)std::get<0>(opt.betas());
		fastBeta2 = (float)std::get<1>(opt.betas());
		fastEps = (float)opt.eps();
		fastWeightDecay = (float)opt.weight_decay();
	}

	fastAdamEntries.clear();
	fastParams.clear();
	fastGrads.clear();
	fastExpAvgs.clear();
	fastExpAvgSqs.clear();
	fastStateSteps.clear();

	auto& stateMap = optim->state();
	for (const auto& p : group.params()) {
		if (!p.requires_grad())
			continue;
		if (!p.grad().defined())
			return;
	}

	for (const auto& p : group.params()) {
		if (!p.requires_grad())
			continue;
		void* key = p.unsafeGetTensorImpl();
		auto it = stateMap.find(key);
		torch::Tensor expAvg, expAvgSq;
		int64_t stepVal = 0;

		if (it == stateMap.end()) {
			if (fastAdamIsAdamW) {
				auto st = std::make_unique<torch::optim::AdamWParamState>();
				st->step(0);
				st->exp_avg(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				st->exp_avg_sq(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				expAvg = st->exp_avg();
				expAvgSq = st->exp_avg_sq();
				it = stateMap.emplace(key, std::move(st)).first;
			} else {
				auto st = std::make_unique<torch::optim::AdamParamState>();
				st->step(0);
				st->exp_avg(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				st->exp_avg_sq(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				expAvg = st->exp_avg();
				expAvgSq = st->exp_avg_sq();
				it = stateMap.emplace(key, std::move(st)).first;
			}
		} else {
			if (fastAdamIsAdamW) {
				auto* st = dynamic_cast<torch::optim::AdamWParamState*>(it->second.get());
				if (!st) { fastAdamSupported = false; return; }
				stepVal = st->step();
				if (!st->exp_avg().defined()) st->exp_avg(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				if (!st->exp_avg_sq().defined()) st->exp_avg_sq(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				expAvg = st->exp_avg();
				expAvgSq = st->exp_avg_sq();
			} else {
				auto* st = dynamic_cast<torch::optim::AdamParamState*>(it->second.get());
				if (!st) { fastAdamSupported = false; return; }
				stepVal = st->step();
				if (!st->exp_avg().defined()) st->exp_avg(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				if (!st->exp_avg_sq().defined()) st->exp_avg_sq(torch::zeros_like(p, torch::MemoryFormat::Preserve));
				expAvg = st->exp_avg();
				expAvgSq = st->exp_avg_sq();
			}
		}

		FastAdamEntry entry;
		entry.param = p;
		entry.statePtr = it->second.get();
		entry.numel = p.numel();
		if (p.is_cpu()) {
			entry.mPtr = expAvg.data_ptr<float>();
			entry.vPtr = expAvgSq.data_ptr<float>();
		}
		fastAdamEntries.push_back(entry);

		fastParams.push_back(p);
		fastGrads.push_back(p.grad());
		fastExpAvgs.push_back(expAvg);
		fastExpAvgSqs.push_back(expAvgSq);
		if (p.is_cuda())
			fastStateSteps.push_back(torch::full({}, (float)stepVal, p.options().dtype(torch::kFloat32)));
	}

	if (!fastParams.empty() && fastParams[0].is_cuda())
		fastLrTensor = torch::full({}, currentLR, fastParams[0].options().dtype(torch::kFloat32));

	fastAdamBuilt = true;
}

void GGL::Model::SyncCudaStepCountsToOptim() {
	if (!cudaOptimDirty || !fastAdamBuilt)
		return;
#ifdef RG_CUDA_SUPPORT
	std::optional<c10::cuda::CUDAGuard> devGuard;
	if (device.is_cuda())
		devGuard.emplace(device);
#endif
	for (size_t i = 0; i < fastAdamEntries.size() && i < fastStateSteps.size(); i++) {
		int64_t stepVal = (int64_t)std::llround(fastStateSteps[i].item<float>());
		if (fastAdamIsAdamW)
			static_cast<torch::optim::AdamWParamState*>(fastAdamEntries[i].statePtr)->step(stepVal);
		else
			static_cast<torch::optim::AdamParamState*>(fastAdamEntries[i].statePtr)->step(stepVal);
	}
	cudaOptimDirty = false;
}

torch::Tensor GGL::Model::Forward(torch::Tensor input, bool halfPrec) {
	if (input.scalar_type() != torch::kFloat32)
		input = input.to(torch::kFloat32);
#ifdef RG_CUDA_SUPPORT
	const bool useAmp = halfPrec && device.is_cuda();
	if (useAmp && config.addOutputLayer && seq->size() > 1) {
		const int numMods = (int)seq->size();
		if (auto* outLin = dynamic_cast<torch::nn::LinearImpl*>(seq->ptr(numMods - 1).get())) {
			torch::Tensor h = input;
			{
				CudaAmpScope ampGuard(true);
				for (int i = 0; i < numMods - 1; i++) {
					auto mod = seq->ptr(i);
					if (auto* lin = dynamic_cast<torch::nn::LinearImpl*>(mod.get()))
						h = lin->forward(h);
					else if (auto* ln = dynamic_cast<torch::nn::LayerNormImpl*>(mod.get()))
						h = ln->forward(h);
					else if (auto* relu = dynamic_cast<torch::nn::ReLUImpl*>(mod.get()))
						h = relu->forward(h);
					else if (auto* lrelu = dynamic_cast<torch::nn::LeakyReLUImpl*>(mod.get()))
						h = lrelu->forward(h);
					else if (auto* sig = dynamic_cast<torch::nn::SigmoidImpl*>(mod.get()))
						h = sig->forward(h);
					else if (auto* th = dynamic_cast<torch::nn::TanhImpl*>(mod.get()))
						h = th->forward(h);
					else
						RG_ERR_CLOSE("Model::Forward: Unsupported module inside AMP Sequential");
				}
			}
			if (h.scalar_type() != torch::kFloat32)
				h = h.to(torch::kFloat32);
			return outLin->forward(h);
		}
	}
	CudaAmpScope ampGuard(useAmp);
#else
	(void)halfPrec;
#endif
	torch::Tensor out = seq->forward(input);
	if (out.scalar_type() != torch::kFloat32)
		out = out.to(torch::kFloat32);
	return out;
}

std::vector<std::vector<int64_t>> GetSeqShapes(torch::nn::Sequential& seq) {
	std::vector<std::vector<int64_t>> result = {};
	for (int i = 0; i < (int)seq->size(); i++)
		for (auto param : seq[i]->parameters())
			result.push_back(param.sizes().vec());
	return result;
}

void GGL::Model::SetOptimLR(float newLR) {
	RG_NO_GRAD;
	currentLR = newLR;
	if (!optim)
		return;
	SetOptimizerLR(optim, config.optimType, newLR);
	if (fastLrTensor.defined())
		fastLrTensor.fill_(newLR);
}

void GGL::Model::ZeroGrads(bool setToNone) {
	RG_NO_GRAD;
	if (!setToNone && fastAdamBuilt && !fastGrads.empty()) {
		if (device.is_cpu()) {
			for (const auto& g : fastGrads) {
				if (!g.defined()) {
					if (optim)
						optim->zero_grad(false);
					return;
				}
				std::memset(g.data_ptr<float>(), 0, (size_t)g.numel() * sizeof(float));
			}
			return;
		}
#ifdef RG_CUDA_SUPPORT
		at::_foreach_zero_(fastGrads);
		return;
#endif
	}
	if (optim) {
		optim->zero_grad(setToNone);
	} else {
		for (auto& p : this->parameters()) {
			if (!p.grad().defined())
				continue;
			if (setToNone)
				p.mutable_grad() = torch::Tensor();
			else
				p.mutable_grad().zero_();
		}
	}
}

void GGL::Model::StepOptimCPUWithGradScale(float gradScale) {
	if (!optim || !device.is_cpu())
		return;
	if (fastAdamSupported) {
		EnsureFastAdamCache();
		if (fastAdamBuilt) {
			for (size_t i = 0; i < fastAdamEntries.size(); i++) {
				FastAdamEntry& e = fastAdamEntries[i];
				const torch::Tensor& g = e.param.grad();
				if (!g.defined())
					continue;
				int64_t stepVal = 0;
				if (fastAdamIsAdamW) {
					auto* st = static_cast<torch::optim::AdamWParamState*>(e.statePtr);
					stepVal = st->step() + 1;
					st->step(stepVal);
				} else {
					auto* st = static_cast<torch::optim::AdamParamState*>(e.statePtr);
					stepVal = st->step() + 1;
					st->step(stepVal);
				}
				CPUKernels::FusedAdamStepCPU(
					e.param.data_ptr<float>(),
					g.const_data_ptr<float>(),
					e.mPtr,
					e.vPtr,
					e.numel,
					currentLR,
					fastBeta1,
					fastBeta2,
					fastEps,
					fastWeightDecay,
					fastAdamIsAdamW,
					(double)stepVal,
					gradScale
				);
			}
			cpuWeightVersion++;
			return;
		}
	}
	if (gradScale != 1.0f) {
		for (auto& p : this->parameters()) {
			const auto& g = p.grad();
			if (g.defined())
				CPUKernels::ScaleTensorAVX2(g.data_ptr<float>(), g.numel(), gradScale);
		}
	}
	optim->step();
	cpuWeightVersion++;
}

bool GGL::Model::RescaleOutputLayer(float alpha, bool rescaleAdam) {
	if (!config.addOutputLayer || !std::isfinite(alpha) || alpha <= 0.0f || alpha == 1.0f)
		return false;
	torch::nn::LinearImpl* outLin = nullptr;
	for (int i = (int)seq->size() - 1; i >= 0; i--) {
		if (auto* lin = dynamic_cast<torch::nn::LinearImpl*>(seq->ptr(i).get())) {
			outLin = lin;
			break;
		}
	}
	if (!outLin)
		return false;

	RG_NO_GRAD;
	outLin->weight.mul_(alpha);
	if (outLin->bias.defined())
		outLin->bias.mul_(alpha);

	if (rescaleAdam && optim) {
		const float alphaSq = alpha * alpha;
		auto& stateMap = optim->state();
		auto rescaleParamState = [&](const torch::Tensor& p) {
			if (!p.defined())
				return;
			auto it = stateMap.find(p.unsafeGetTensorImpl());
			if (it == stateMap.end())
				return;
			if (auto* st = dynamic_cast<torch::optim::AdamParamState*>(it->second.get())) {
				if (st->exp_avg().defined())
					st->exp_avg().mul_(alpha);
				if (st->exp_avg_sq().defined())
					st->exp_avg_sq().mul_(alphaSq);
			} else if (auto* stw = dynamic_cast<torch::optim::AdamWParamState*>(it->second.get())) {
				if (stw->exp_avg().defined())
					stw->exp_avg().mul_(alpha);
				if (stw->exp_avg_sq().defined())
					stw->exp_avg_sq().mul_(alphaSq);
			}
		};
		rescaleParamState(outLin->weight);
		if (outLin->bias.defined())
			rescaleParamState(outLin->bias);
	}
	cpuWeightVersion++;
	return true;
}

void GGL::Model::StepOptim(std::optional<torch::Tensor> foundInf) {
	if (!optim)
		return;
	if (fastAdamSupported) {
		EnsureFastAdamCache();
		if (fastAdamBuilt) {
			if (device.is_cpu()) {
				if (foundInf.has_value() && foundInf->item<float>() != 0.0f)
					return;
				for (size_t i = 0; i < fastAdamEntries.size(); i++) {
					FastAdamEntry& e = fastAdamEntries[i];
					const torch::Tensor& g = e.param.grad();
					if (!g.defined())
						continue;
					int64_t stepVal = 0;
					if (fastAdamIsAdamW) {
						auto* st = static_cast<torch::optim::AdamWParamState*>(e.statePtr);
						stepVal = st->step() + 1;
						st->step(stepVal);
					} else {
						auto* st = static_cast<torch::optim::AdamParamState*>(e.statePtr);
						stepVal = st->step() + 1;
						st->step(stepVal);
					}
					CPUKernels::FusedAdamStepCPU(
						e.param.data_ptr<float>(),
						g.const_data_ptr<float>(),
						e.mPtr,
						e.vPtr,
						e.numel,
						currentLR,
						fastBeta1,
						fastBeta2,
						fastEps,
						fastWeightDecay,
						fastAdamIsAdamW,
						(double)stepVal
					);
				}
				cpuWeightVersion++;
				return;
			}
#ifdef RG_CUDA_SUPPORT
			if (!fastParams.empty()) {
				RG_NO_GRAD;
				bool gradsValid = (fastGrads.size() == fastParams.size());
				if (gradsValid) {
					for (size_t i = 0; i < fastParams.size(); i++) {
						if (!fastParams[i].grad().defined() || fastGrads[i].data_ptr<float>() != fastParams[i].grad().data_ptr<float>()) {
							gradsValid = false;
							break;
						}
					}
				}
				if (!gradsValid) {
					fastGrads.clear();
					for (const auto& p : fastParams)
						fastGrads.push_back(p.grad());
				}
				at::_foreach_add_(fastStateSteps, 1);
				std::optional<at::Tensor> foundInfArg = foundInf;
				if (fastAdamIsAdamW) {
					at::_fused_adamw_(fastParams, fastGrads, fastExpAvgs, fastExpAvgSqs, {}, fastStateSteps, fastLrTensor,
						fastBeta1, fastBeta2, fastWeightDecay, fastEps, false, false, std::nullopt, foundInfArg);
				} else {
					at::_fused_adam_(fastParams, fastGrads, fastExpAvgs, fastExpAvgSqs, {}, fastStateSteps, fastLrTensor,
						fastBeta1, fastBeta2, fastWeightDecay, fastEps, false, false, std::nullopt, foundInfArg);
				}
				if (foundInf.has_value()) {
					if (fastFoundInfVec.size() != fastStateSteps.size() || fastFoundInfVec.empty() || !fastFoundInfVec[0].is_same(*foundInf))
						fastFoundInfVec.assign(fastStateSteps.size(), *foundInf);
					at::_foreach_sub_(fastStateSteps, fastFoundInfVec);
				}
				cudaOptimDirty = true;
				return;
			}
#endif
		}
	}
	if (foundInf.has_value() && foundInf->item<float>() != 0.0f)
		return;
	optim->step();
	cpuWeightVersion++;
}

void GGL::Model::Save(std::filesystem::path folder, bool saveOptim) {
	std::filesystem::path path = GetSavePath(folder);
	std::filesystem::path tmpPath = path;
	tmpPath += ".tmp";
	{
		auto streamOut = std::ofstream(tmpPath, std::ios::binary | std::ios::trunc);
		if (!streamOut.good())
			RG_ERR_CLOSE("Failed to open temporary save file: " << tmpPath);
		torch::save(seq, streamOut);
		streamOut.flush();
		if (!streamOut.good())
			RG_ERR_CLOSE("Failed to write model checkpoint: " << tmpPath);
	}
	std::filesystem::rename(tmpPath, path);

	if (saveOptim && optim) {
		SyncCudaStepCountsToOptim();
		std::filesystem::path optimPath = GetOptimSavePath(folder);
		std::filesystem::path tmpOptimPath = optimPath;
		tmpOptimPath += ".tmp";
		torch::serialize::OutputArchive optimArchive;
		optim->save(optimArchive);
		optimArchive.save_to(tmpOptimPath.string());
		std::filesystem::rename(tmpOptimPath, optimPath);
	}
}

void GGL::Model::Load(std::filesystem::path folder, bool allowNotExist, bool loadOptim) {
	std::filesystem::path path = GetSavePath(folder);

	if (!std::filesystem::exists(path)) {
		if (allowNotExist) {
			RG_LOG("Warning: Model \"" << modelName << "\" does not exist in " << folder << " and will be reset");
			return;
		} else {
			RG_ERR_CLOSE("Model \"" << modelName << "\" does not exist in " << folder);
		}
	}

	auto streamIn = std::ifstream(path, std::ios::binary);
	streamIn >> std::noskipws;

	if (!streamIn.good())
		RG_ERR_CLOSE("Failed to load from " << path << ", file does not exist or can't be accessed");

	auto shapesBefore = GetSeqShapes(seq);

	try {
		torch::load(this->seq, streamIn, device);
		this->seq->to(device, torch::kFloat32);
	} catch (std::exception& e) {
		RG_ERR_CLOSE(
			"Failed to load model \"" << modelName << "\", checkpoint may be corrupt or of different model arch.\n" <<
			"Exception: " << e.what()
		);
	}

	for (const auto& param : this->parameters())
		RG_ASSERT(param.scalar_type() == torch::kFloat32);

	fastAdamBuilt = false;
	cudaOptimDirty = false;
	cpuTrainMLP.layers.clear();
	cpuTrainMLP.valid = false;
	cpuWeightVersion++;

	auto shapesAfter = GetSeqShapes(seq);
	if (shapesBefore != shapesAfter) {
		std::stringstream stream;
		stream << "Saved model has different shape than current model, cannot load model from " << path << ":\n";
		for (int i = 0; i < 2; i++) {
			stream << " > " << (i ? "Saved model:   [ " : "Current model: [ ");
			for (const auto& dims : (i ? shapesAfter : shapesBefore)) {
				stream << "(";
				for (size_t d = 0; d < dims.size(); d++)
					stream << (d ? "," : "") << dims[d];
				stream << ") ";
			}
			stream << "]";
			if (i == 0)
				stream << ",\n";
		}
		RG_ERR_CLOSE(stream.str());
	}

	if (loadOptim && optim) {
		std::filesystem::path optimPath = GetOptimSavePath(folder);
		if (std::filesystem::exists(optimPath)) {
			std::ifstream testStream = std::ifstream(optimPath, std::istream::ate | std::ios::binary);
			if (testStream.tellg() > 0) {
				torch::serialize::InputArchive optimArchive;
				optimArchive.load_from(optimPath.string(), device);
				optim->load(optimArchive);
				SetOptimizerHyperparams(optim, config);

				for (auto& kv : optim->state()) {
					if (auto* adamState = dynamic_cast<torch::optim::AdamParamState*>(kv.second.get())) {
						if (adamState->exp_avg().defined())
							adamState->exp_avg(adamState->exp_avg().to(device, torch::kFloat32));
						if (adamState->exp_avg_sq().defined())
							adamState->exp_avg_sq(adamState->exp_avg_sq().to(device, torch::kFloat32));
						if (adamState->max_exp_avg_sq().defined())
							adamState->max_exp_avg_sq(adamState->max_exp_avg_sq().to(device, torch::kFloat32));
					} else if (auto* adamwState = dynamic_cast<torch::optim::AdamWParamState*>(kv.second.get())) {
						if (adamwState->exp_avg().defined())
							adamwState->exp_avg(adamwState->exp_avg().to(device, torch::kFloat32));
						if (adamwState->exp_avg_sq().defined())
							adamwState->exp_avg_sq(adamwState->exp_avg_sq().to(device, torch::kFloat32));
						if (adamwState->max_exp_avg_sq().defined())
							adamwState->max_exp_avg_sq(adamwState->max_exp_avg_sq().to(device, torch::kFloat32));
					} else if (auto* adagradState = dynamic_cast<torch::optim::AdagradParamState*>(kv.second.get())) {
						if (adagradState->sum().defined())
							adagradState->sum(adagradState->sum().to(device, torch::kFloat32));
					} else if (auto* rmsState = dynamic_cast<torch::optim::RMSpropParamState*>(kv.second.get())) {
						if (rmsState->square_avg().defined())
							rmsState->square_avg(rmsState->square_avg().to(device, torch::kFloat32));
						if (rmsState->momentum_buffer().defined())
							rmsState->momentum_buffer(rmsState->momentum_buffer().to(device, torch::kFloat32));
						if (rmsState->grad_avg().defined())
							rmsState->grad_avg(rmsState->grad_avg().to(device, torch::kFloat32));
					} else if (auto* sgdState = dynamic_cast<torch::optim::SGDParamState*>(kv.second.get())) {
						if (sgdState->momentum_buffer().defined())
							sgdState->momentum_buffer(sgdState->momentum_buffer().to(device, torch::kFloat32));
					}
				}
			} else {
				RG_LOG("WARNING: Saved optimizer at " << optimPath << " is empty, optimizer will be reset");
			}
		} else {
			RG_LOG("WARNING: No optimizer found at " << optimPath << ", optimizer will be reset");
		}
	}
}

torch::Tensor GGL::Model::CopyParams() const {
	return torch::nn::utils::parameters_to_vector(parameters()).cpu();
}

torch::Tensor GGL::Model::CopyParamsDevice() const {
	RG_NO_GRAD;
	return torch::nn::utils::parameters_to_vector(parameters()).detach();
}

void GGL::Model::CopyParamsInto(torch::Tensor& dst) const {
	RG_NO_GRAD;
	auto params = parameters();
	int64_t total = 0;
	for (const auto& p : params)
		total += p.numel();
	if (!dst.defined() || dst.numel() != total || dst.device() != device || dst.scalar_type() != torch::kFloat32)
		dst = torch::empty({ total }, torch::TensorOptions().dtype(torch::kFloat32).device(device));
#ifdef RG_CUDA_SUPPORT
	if (device.is_cuda() && !params.empty()) {
		std::vector<torch::Tensor> dstViews;
		dstViews.reserve(params.size());
		int64_t offset = 0;
		for (const auto& p : params) {
			const int64_t n = p.numel();
			dstViews.push_back(dst.narrow(0, offset, n).view(p.sizes()));
			offset += n;
		}
		at::_foreach_copy_(dstViews, params, /*non_blocking=*/true);
		return;
	}
#endif
	float* dstPtr = dst.is_cpu() ? dst.data_ptr<float>() : nullptr;
	int64_t offset = 0;
	for (const auto& p : params) {
		const int64_t n = p.numel();
		if (dstPtr && p.is_cpu() && p.is_contiguous()) {
			std::memcpy(dstPtr + offset, p.const_data_ptr<float>(), (size_t)n * sizeof(float));
		} else {
			dst.narrow(0, offset, n).copy_(p.reshape({ n }));
		}
		offset += n;
	}
}
