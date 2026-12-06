#pragma once

#ifdef RLGC_ROCKETGPU_SUPPORT

#include <rocketgpu/rocketgpu.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace RLGC {
	struct DirtyResetBatchCUDA {
		int32_t* dEnvIdx = nullptr;
		rocketgpu::BallState* dBalls = nullptr;
		rocketgpu::EnvState* dEnvs = nullptr;
		rocketgpu::BoostPadState* dPads = nullptr;
		int32_t* dCarSlots = nullptr;
		rocketgpu::CarState* dCars = nullptr;
		rocketgpu::CarControls* dControls = nullptr;
		size_t envCap = 0;
		size_t padCap = 0;
		size_t carCap = 0;

		void Reserve(size_t numEnvs, size_t padsPerEnv, size_t numCars);
		void Free();
	};

	void LaunchScatterDirtyCars(
		const rocketgpu::DeviceView& view,
		const int32_t* dCarSlots,
		const rocketgpu::CarState* dSrcCars,
		const rocketgpu::CarControls* dSrcControls,
		int32_t count,
		cudaStream_t stream
	);

	void LaunchScatterDirtyEnvs(
		const rocketgpu::DeviceView& view,
		const rocketgpu::SimConfig& cfg,
		const int32_t* dEnvIdx,
		const rocketgpu::BallState* dSrcBalls,
		const rocketgpu::EnvState* dSrcEnvs,
		const rocketgpu::BoostPadState* dSrcPads,
		int32_t numEnvs,
		int32_t padCount,
		int32_t padStride,
		cudaStream_t stream
	);
}

#endif
