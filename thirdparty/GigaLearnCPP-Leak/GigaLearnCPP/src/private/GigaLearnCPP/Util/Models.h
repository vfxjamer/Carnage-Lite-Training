#pragma once
#include <RLGymCPP/Framework.h>
#include "../FrameworkTorch.h"
#include "CPUKernels.h"

#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/container/sequential.h>

#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/optim/adagrad.h>
#include <torch/optim/rmsprop.h>
#include <torch/optim/sgd.h>

#ifdef RG_CUDA_SUPPORT
#include <ATen/ops/_fused_adam.h>
#include <ATen/ops/_fused_adamw.h>
#include <ATen/ops/_foreach_zero.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_sub.h>
#include <ATen/ops/_foreach_copy.h>
#endif

#include "MagSGD.h"

#include <optional>
#include <GigaLearnCPP/PPO/PPOLearnerConfig.h>
#include <GigaLearnCPP/Util/ModelConfig.h>

namespace GGL {

	inline void AddActivationFunc(torch::nn::Sequential& seq, ModelActivationType type) {
		switch (type) {
		case ModelActivationType::RELU:
			seq->push_back(torch::nn::ReLU());
			return;
		case ModelActivationType::LEAKY_RELU:
			seq->push_back(torch::nn::LeakyReLU());
			return;
		case ModelActivationType::SIGMOID:
			seq->push_back(torch::nn::Sigmoid());
			return;
		case ModelActivationType::TANH:
			seq->push_back(torch::nn::Tanh());
			return;
		}

		RG_ERR_CLOSE("Unknown activation function type: " << (int)type);
	}

	inline torch::optim::Optimizer* MakeOptimizer(const ModelConfig& config, const std::vector<torch::Tensor>& parameters, float lr) {
		switch (config.optimType) {
		case ModelOptimType::ADAM: {
			torch::optim::AdamOptions opts(lr);
			opts.betas(std::make_tuple((double)config.adamBeta1, (double)config.adamBeta2));
			opts.eps((double)config.adamEps);
			opts.weight_decay((double)config.weightDecay);
			return new torch::optim::Adam(parameters, opts);
		}
		case ModelOptimType::ADAMW: {
			torch::optim::AdamWOptions opts(lr);
			opts.betas(std::make_tuple((double)config.adamBeta1, (double)config.adamBeta2));
			opts.eps((double)config.adamEps);
			opts.weight_decay((double)config.weightDecay);
			return new torch::optim::AdamW(parameters, opts);
		}
		case ModelOptimType::ADAGRAD:
			return new torch::optim::Adagrad(parameters, lr);
		case ModelOptimType::RMSPROP:
			return new torch::optim::RMSprop(parameters, lr);
		case ModelOptimType::MAGSGD:
			return new MagSGD(parameters, lr);
		}

		RG_ERR_CLOSE("Unknown optimizer type: " << (int)config.optimType);
		return NULL;
	}

	inline torch::optim::Optimizer* MakeOptimizer(ModelOptimType type, const std::vector<torch::Tensor>& parameters, float lr) {
		ModelConfig cfg(PartialModelConfig{});
		cfg.optimType = type;
		return MakeOptimizer(cfg, parameters, lr);
	}

	inline void SetOptimizerHyperparams(torch::optim::Optimizer* optimizer, const ModelConfig& config) {
		if (!optimizer)
			return;
		for (auto& group : optimizer->param_groups()) {
			switch (config.optimType) {
			case ModelOptimType::ADAM: {
				auto& opts = static_cast<torch::optim::AdamOptions&>(group.options());
				opts.betas(std::make_tuple((double)config.adamBeta1, (double)config.adamBeta2));
				opts.eps((double)config.adamEps);
				opts.weight_decay((double)config.weightDecay);
				break;
			}
			case ModelOptimType::ADAMW: {
				auto& opts = static_cast<torch::optim::AdamWOptions&>(group.options());
				opts.betas(std::make_tuple((double)config.adamBeta1, (double)config.adamBeta2));
				opts.eps((double)config.adamEps);
				opts.weight_decay((double)config.weightDecay);
				break;
			}
			default:
				break;
			}
		}
	}

	inline void SetOptimizerLR(torch::optim::Optimizer* optimizer, ModelOptimType type, float lr) {
		if (!optimizer)
			return;
		for (auto& group : optimizer->param_groups()) {
			switch (type) {
			case ModelOptimType::ADAM:
				static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
				break;
			case ModelOptimType::ADAMW:
				static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
				break;
			case ModelOptimType::ADAGRAD:
				static_cast<torch::optim::AdagradOptions&>(group.options()).lr(lr);
				break;
			case ModelOptimType::RMSPROP:
				static_cast<torch::optim::RMSpropOptions&>(group.options()).lr(lr);
				break;
			case ModelOptimType::MAGSGD:
				static_cast<MagSGDOptions&>(group.options()).lr(lr);
				break;
			default:
				RG_ERR_CLOSE("Unknown optimizer type: " << (int)type);
			}
		}
	}

	class Model : public torch::nn::Module {
	public:
		const char* modelName;
		torch::Device device;
		torch::nn::Sequential seq;
		ModelConfig config;

		torch::optim::Optimizer* optim;
		float currentLR = 0.0f;

		struct FastAdamEntry {
			torch::Tensor param;
			void* statePtr = nullptr;
			float* mPtr = nullptr;
			float* vPtr = nullptr;
			int64_t numel = 0;
		};
		bool fastAdamSupported = false;
		bool fastAdamBuilt = false;
		bool fastAdamIsAdamW = false;
		bool cudaOptimDirty = false;
		float fastBeta1 = 0.9f, fastBeta2 = 0.999f, fastEps = 1e-8f, fastWeightDecay = 0.0f;
		std::vector<FastAdamEntry> fastAdamEntries;
		std::vector<torch::Tensor> fastParams, fastGrads, fastExpAvgs, fastExpAvgSqs, fastStateSteps, fastFoundInfVec;
		torch::Tensor fastLrTensor;

		CPUKernels::PackedMLP cpuPackedMLP;
		CPUKernels::TrainMLPView cpuTrainMLP;
		uint64_t cpuWeightVersion = 1;
		uint64_t cpuPackedVersion = 0;
		uint64_t cpuTrainVersion = 0;

		const CPUKernels::PackedMLP& GetOrBuildPackedMLP();
		CPUKernels::TrainMLPView& GetOrBuildTrainView();
		void InvalidateWeightCaches() { cpuWeightVersion++; }
		void EnsureFastAdamCache();
		void SyncCudaStepCountsToOptim();

		Model() : config(PartialModelConfig{}), device(torch::kCPU), modelName(NULL), optim(NULL) {}

		Model(
			const char* modelName,
			ModelConfig config,
			torch::Device device,
			bool allocateOptim = true,
			bool useOrthogonalInit = false,
			float outputInitGain = 1.0f
		);

		virtual torch::Tensor Forward(torch::Tensor input, bool halfPrec = false);

		void SetOptimLR(float newLR);
		void ZeroGrads(bool setToNone = false);
		void StepOptim(std::optional<torch::Tensor> foundInf = std::nullopt);
		void StepOptimCPUWithGradScale(float gradScale);
		bool RescaleOutputLayer(float alpha, bool rescaleAdam = true);

		std::filesystem::path GetSuffixedSavePath(std::filesystem::path folder, std::string suffix) const {
			std::string filename = modelName + suffix;
			for (char& c : filename)
				c = toupper(c);
			filename += ".lt";
			return folder / filename;
		}

		std::filesystem::path GetSavePath(std::filesystem::path folder) const {
			return GetSuffixedSavePath(folder, "");
		}

		std::filesystem::path GetOptimSavePath(std::filesystem::path folder) const {
			return GetSuffixedSavePath(folder, "_optim");
		}

		virtual void Save(std::filesystem::path folder, bool saveOptim = true);
		virtual void Load(std::filesystem::path folder, bool allowNotExist, bool loadOptim = true);

		virtual torch::Tensor CopyParams() const;
		torch::Tensor CopyParamsDevice() const;
		void CopyParamsInto(torch::Tensor& dst) const;

		Model* MakeEmptyClone(std::optional<torch::Device> targetDevice = std::nullopt) {
			return new Model(modelName, config, targetDevice.value_or(device), optim != nullptr, false, 1.0f);
		}

		Model* MakeClone(std::optional<torch::Device> targetDevice = std::nullopt) {
			RG_NO_GRAD;

			Model* clone = MakeEmptyClone(targetDevice);
			auto fromParams = this->parameters();
			auto toParams = clone->parameters();
			for (int i = 0; i < (int)fromParams.size(); i++)
				toParams[i].copy_(fromParams[i], true);
			return clone;
		}

		uint64_t GetParamCount() {
			uint64_t total = 0;
			for (auto& param : this->parameters()) {
				if (!param.requires_grad())
					continue;
				total += param.numel();
			}
			return total;
		}

		virtual ~Model() {
			delete optim;
			optim = NULL;
		}
	};

	class ModelSet {
	public:
		std::map<std::string, Model*> map = {};

		Model* operator[](const std::string& name) {
			auto itr = map.find(name);
			return (itr == map.end()) ? NULL : itr->second;
		}

		void Add(Model* model) {
			map[model->modelName] = model;
		}

		void ZeroGrads(bool setToNone = false) {
			for (Model* model : *this)
				model->ZeroGrads(setToNone);
		}

		void ZeroGradsFor(bool policy, bool critic, bool sharedHead, bool setToNone = false) {
			for (Model* model : *this) {
				bool active = (strcmp(model->modelName, "policy") == 0) ? policy
					: ((strcmp(model->modelName, "critic") == 0) ? critic : sharedHead);
				if (active)
					model->ZeroGrads(setToNone);
			}
		}

		void StepOptims() {
			for (Model* model : *this)
				model->StepOptim();
		}

		void StepOptimsFor(bool policy, bool critic, bool sharedHead, std::optional<torch::Tensor> foundInf = std::nullopt) {
			for (Model* model : *this) {
				bool active = (strcmp(model->modelName, "policy") == 0) ? policy
					: ((strcmp(model->modelName, "critic") == 0) ? critic : sharedHead);
				if (active)
					model->StepOptim(foundInf);
			}
		}

		void Save(std::filesystem::path folder, bool saveOptims = true) {
			for (Model* model : *this)
				model->Save(folder, saveOptims);
		}

		void Load(std::filesystem::path folder, bool allowNotExist, bool loadOptims) {
			for (Model* model : *this)
				model->Load(folder, allowNotExist, loadOptims);
		}

		class ModelIterator {
		public:
			using iterator_category = std::forward_iterator_tag;
			using value_type = Model*;
			using difference_type = std::ptrdiff_t;
			using pointer = Model**;
			using reference = Model*&;
			using MapItr = std::map<std::string, Model*>::iterator;
			MapItr _mapItr;

			ModelIterator(MapItr mapItr) : _mapItr(mapItr) {}

			ModelIterator& operator++() { ++_mapItr; return *this; }

			bool operator==(const ModelIterator& other) const { return _mapItr == other._mapItr; }
			bool operator!=(const ModelIterator& other) const { return _mapItr != other._mapItr; }

			Model*& operator*() const { return _mapItr->second; }
		};

		ModelIterator begin() { return map.begin(); }
		ModelIterator end() { return map.end(); }

		ModelSet CloneAll(std::optional<torch::Device> targetDevice = std::nullopt) {
			ModelSet clone = *this;
			for (Model*& model : clone)
				model = model->MakeClone(targetDevice);
			return clone;
		}

		ModelSet EmptyCloneAll(std::optional<torch::Device> targetDevice = std::nullopt) {
			ModelSet clone = *this;
			for (Model*& model : clone)
				model = model->MakeEmptyClone(targetDevice);
			return clone;
		}

		void Free() {
			for (Model* model : *this)
				delete model;
			map.clear();
		}
	};
}
