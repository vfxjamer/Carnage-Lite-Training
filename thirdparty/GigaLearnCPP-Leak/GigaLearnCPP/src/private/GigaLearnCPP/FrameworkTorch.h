#pragma once
#include <GigaLearnCPP/Framework.h>
#include <RLGymCPP/BasicTypes/Lists.h>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <c10/core/InferenceMode.h>
#include <torch/utils.h>

#ifdef RG_CUDA_SUPPORT
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#define RG_NO_GRAD torch::NoGradGuard _noGradGuard

#define RG_AUTOCAST_ON() do {} while (0)
#define RG_AUTOCAST_OFF() do {} while (0)

namespace GGL {
	inline void EnforceStrictFP32() {
		at::autocast::set_autocast_enabled(at::kCUDA, false);
		at::autocast::set_autocast_enabled(at::kCPU, false);
		at::globalContext().setAllowTF32CuBLAS(false);
		at::globalContext().setAllowTF32CuDNN(false);
		at::globalContext().setAllowTF32OneDNN(false);
		at::globalContext().setFloat32MatmulPrecision("highest");
#ifdef RG_CUDA_SUPPORT
		at::globalContext().setUserEnabledCuDNN(true);
		at::globalContext().setBenchmarkCuDNN(true);
#endif
	}

#ifdef RG_CUDA_SUPPORT
	// Scopes CUDA FP16 autocast tightly around MLP forward passes with cache disabled
	// so CUDA Graph capture emits fresh FP32->FP16 casts on every replay while
	// keeping LayerNorm, heads, loss, and optimizer master weights in FP32.
	struct CudaAmpScope {
		bool active = false;
		bool prevEnabled = false;
		at::ScalarType prevDtype = at::kFloat;
		bool prevCacheEnabled = true;

		explicit CudaAmpScope(bool enable) {
			if (!enable)
				return;
			active = true;
			prevEnabled = at::autocast::is_autocast_enabled(at::kCUDA);
			prevDtype = at::autocast::get_autocast_dtype(at::kCUDA);
			prevCacheEnabled = at::autocast::is_autocast_cache_enabled();
			at::autocast::set_autocast_dtype(at::kCUDA, at::kHalf);
			at::autocast::set_autocast_cache_enabled(false);
			at::autocast::set_autocast_enabled(at::kCUDA, true);
		}

		~CudaAmpScope() {
			if (!active)
				return;
			at::autocast::set_autocast_enabled(at::kCUDA, prevEnabled);
			at::autocast::set_autocast_dtype(at::kCUDA, prevDtype);
			at::autocast::set_autocast_cache_enabled(prevCacheEnabled);
		}

		CudaAmpScope(const CudaAmpScope&) = delete;
		CudaAmpScope& operator=(const CudaAmpScope&) = delete;
	};
#endif

	template <typename T>
	inline torch::Tensor DIMLIST2_TO_TENSOR(const RLGC::DimList2<T>& list) {
		return torch::tensor(list.data).reshape({ (int64_t)list.size[0], (int64_t)list.size[1] });
	}

	template <typename T>
	inline std::vector<T> TENSOR_TO_VEC(torch::Tensor tensor) {
		assert(tensor.dim() == 1);
		tensor = tensor.contiguous().cpu().detach().to(torch::CppTypeToScalarType<T>());
		T* data = tensor.data_ptr<T>();
		return std::vector<T>(data, data + tensor.size(0));
	}
}
