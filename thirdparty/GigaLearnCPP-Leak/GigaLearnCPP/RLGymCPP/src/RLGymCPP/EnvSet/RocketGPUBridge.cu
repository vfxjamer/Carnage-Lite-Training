#ifdef RLGC_ROCKETGPU_SUPPORT

#include "RocketGPUBridge.h"
#include <rocketgpu/detail/car_buffer.hpp>
#include <rocketgpu/detail/math.hpp>
#include <rocketgpu/detail/step/arena_ball.hpp>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace {
	inline void CheckBridgeCuda(cudaError_t err, const char* what) {
		if (err != cudaSuccess) {
			throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
		}
	}

	__global__ void ScatterDirtyCarsKernel(
		rocketgpu::detail::CarSpanT dstCars,
		rocketgpu::CarControls* dstControls,
		const int32_t* slots,
		const rocketgpu::CarState* srcCars,
		const rocketgpu::CarControls* srcControls,
		int32_t count
	) {
		const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
		if (idx >= count)
			return;

		const int32_t slot = slots[idx];
		dstCars[slot] = srcCars[idx];
		dstControls[slot] = srcControls[idx];

		dstCars[slot].pad_frame_pos_valid = 0;
		constexpr float kCarBTToUU = 50.0f;
		const uint8_t kept = dstCars[slot].tick_count_since_update != 0 ? dstCars[slot].RestoreWorkingFields() : 0;
		dstCars[slot].ResetTrainingHistory();
		dstCars[slot].pos_bt = rocketgpu::detail::ImportedCarLinearVec3Bt(dstCars[slot].pos);
		dstCars[slot].vel_bt = rocketgpu::detail::ImportedCarLinearVec3Bt(dstCars[slot].vel);
		dstCars[slot].pos = dstCars[slot].pos_bt * kCarBTToUU;
		dstCars[slot].vel = dstCars[slot].vel_bt * kCarBTToUU;
		rocketgpu::detail::CanonicalizeImportedCarOrientation(dstCars[slot]);
		dstCars[slot].ReReportFields(kept);
	}

	__global__ void ScatterDirtyEnvsKernel(
		rocketgpu::BallState* dstBalls,
		rocketgpu::EnvState* dstEnvs,
		rocketgpu::BoostPadState* dstPads,
		rocketgpu::detail::WorldSolverScratch* solverScratch,
		rocketgpu::MutatorConfig mutator,
		float dt,
		const int32_t* envIdxList,
		const rocketgpu::BallState* srcBalls,
		const rocketgpu::EnvState* srcEnvs,
		const rocketgpu::BoostPadState* srcPads,
		int32_t numEnvs,
		int32_t padCount,
		int32_t padStride
	) {
		const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
		if (idx >= numEnvs)
			return;

		const int32_t envIdx = envIdxList[idx];
		rocketgpu::BallState b = srcBalls[idx];
		constexpr float kBTToUU = 50.0f;
		b.pos_bt = rocketgpu::detail::ImportedBallLinearVec3Bt(b.pos);
		b.vel_bt = rocketgpu::detail::ImportedBallLinearVec3Bt(b.vel);
		b.pos = b.pos_bt * kBTToUU;
		b.vel = b.vel_bt * kBTToUU;
		b.sleeping = 2;
		b.deactivation_time = 0.0f;
		dstBalls[envIdx] = b;
		rocketgpu::detail::PrimeImportedBallWorldPlanes(dstBalls[envIdx], mutator, dt, solverScratch[envIdx]);

		dstEnvs[envIdx] = srcEnvs[idx];
		for (int32_t p = 0; p < padCount; p++) {
			dstPads[static_cast<size_t>(envIdx) * padStride + p] = srcPads[static_cast<size_t>(idx) * padCount + p];
		}
	}
}

void RLGC::DirtyResetBatchCUDA::Reserve(size_t numEnvs, size_t padsPerEnv, size_t numCars) {
	if (numEnvs > envCap || padsPerEnv * numEnvs > padCap) {
		if (dEnvIdx) cudaFree(dEnvIdx);
		if (dBalls) cudaFree(dBalls);
		if (dEnvs) cudaFree(dEnvs);
		if (dPads) cudaFree(dPads);
		envCap = std::max(numEnvs, envCap);
		padCap = std::max(numEnvs * padsPerEnv, padCap);
		if (envCap > 0) {
			CheckBridgeCuda(cudaMalloc(&dEnvIdx, envCap * sizeof(int32_t)), "cudaMalloc dEnvIdx");
			CheckBridgeCuda(cudaMalloc(&dBalls, envCap * sizeof(rocketgpu::BallState)), "cudaMalloc dBalls");
			CheckBridgeCuda(cudaMalloc(&dEnvs, envCap * sizeof(rocketgpu::EnvState)), "cudaMalloc dEnvs");
		}
		if (padCap > 0) {
			CheckBridgeCuda(cudaMalloc(&dPads, padCap * sizeof(rocketgpu::BoostPadState)), "cudaMalloc dPads");
		}
	}
	if (numCars > carCap) {
		if (dCarSlots) cudaFree(dCarSlots);
		if (dCars) cudaFree(dCars);
		if (dControls) cudaFree(dControls);
		carCap = numCars;
		if (carCap > 0) {
			CheckBridgeCuda(cudaMalloc(&dCarSlots, carCap * sizeof(int32_t)), "cudaMalloc dCarSlots");
			CheckBridgeCuda(cudaMalloc(&dCars, carCap * sizeof(rocketgpu::CarState)), "cudaMalloc dCars");
			CheckBridgeCuda(cudaMalloc(&dControls, carCap * sizeof(rocketgpu::CarControls)), "cudaMalloc dControls");
		}
	}
}

void RLGC::DirtyResetBatchCUDA::Free() {
	if (dEnvIdx) cudaFree(dEnvIdx);
	if (dBalls) cudaFree(dBalls);
	if (dEnvs) cudaFree(dEnvs);
	if (dPads) cudaFree(dPads);
	if (dCarSlots) cudaFree(dCarSlots);
	if (dCars) cudaFree(dCars);
	if (dControls) cudaFree(dControls);
	dEnvIdx = nullptr;
	dBalls = nullptr;
	dEnvs = nullptr;
	dPads = nullptr;
	dCarSlots = nullptr;
	dCars = nullptr;
	dControls = nullptr;
	envCap = padCap = carCap = 0;
}

void RLGC::LaunchScatterDirtyCars(
	const rocketgpu::DeviceView& view,
	const int32_t* dCarSlots,
	const rocketgpu::CarState* dSrcCars,
	const rocketgpu::CarControls* dSrcControls,
	int32_t count,
	cudaStream_t stream
) {
	if (count <= 0)
		return;
	constexpr int kBlock = 128;
	const int blocks = (count + kBlock - 1) / kBlock;
	ScatterDirtyCarsKernel<<<blocks, kBlock, 0, stream>>>(
		rocketgpu::detail::CarSpanFromBytes(view.car_states),
		view.controls,
		dCarSlots,
		dSrcCars,
		dSrcControls,
		count
	);
	CheckBridgeCuda(cudaGetLastError(), "ScatterDirtyCarsKernel");
}

void RLGC::LaunchScatterDirtyEnvs(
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
) {
	if (numEnvs <= 0)
		return;
	constexpr int kBlock = 128;
	const int blocks = (numEnvs + kBlock - 1) / kBlock;
	ScatterDirtyEnvsKernel<<<blocks, kBlock, 0, stream>>>(
		view.ball_states,
		view.env_states,
		view.boost_pad_states,
		const_cast<rocketgpu::detail::WorldSolverScratch*>(view.solver_scratch),
		cfg.mutator,
		cfg.tick_dt,
		dEnvIdx,
		dSrcBalls,
		dSrcEnvs,
		dSrcPads,
		numEnvs,
		padCount,
		padStride
	);
	CheckBridgeCuda(cudaGetLastError(), "ScatterDirtyEnvsKernel");
}

#endif
