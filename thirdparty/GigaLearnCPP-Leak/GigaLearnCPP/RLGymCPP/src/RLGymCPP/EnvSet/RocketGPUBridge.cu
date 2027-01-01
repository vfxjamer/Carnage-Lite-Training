#ifdef RLGC_ROCKETGPU_SUPPORT

#define ROCKETGPU_CUDA_SPLIT_TU 1
#include "RocketGPUBridge.h"
#include <rocketgpu/detail/step.hpp>
#include <rocketgpu/detail/car_buffer.hpp>
#include <rocketgpu/detail/math.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {
	inline void CheckBridgeCuda(cudaError_t err, const char* what) {
		if (err != cudaSuccess) {
			throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
		}
	}

	__device__ inline float BridgeImportedLinearScalarBt(float value) {
		constexpr float kUUToBT = 1.0f / 50.0f;
		constexpr float kBTToUU = 50.0f;
		const float bt = value * kUUToBT;
		if (bt * kBTToUU == value) {
			return bt;
		}
		const float up = nextafterf(bt, INFINITY);
		const float down = nextafterf(bt, -INFINITY);
		if (up * kBTToUU == value) {
			return up;
		}
		if (down * kBTToUU == value) {
			return down;
		}
		return bt;
	}

	__device__ inline rocketgpu::Vec3 BridgeImportedLinearVec3Bt(const rocketgpu::Vec3& value) {
		return rocketgpu::Vec3(
			BridgeImportedLinearScalarBt(value.x),
			BridgeImportedLinearScalarBt(value.y),
			BridgeImportedLinearScalarBt(value.z)
		);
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
		rocketgpu::detail::CarRefT dstCar = dstCars[slot];
		dstCar = srcCars[idx];
		dstControls[slot] = srcControls[idx];

		dstCar.pad_frame_pos_valid = 0;
		constexpr float kCarBTToUU = 50.0f;
		const uint8_t kept = dstCar.tick_count_since_update != 0 ? dstCar.RestoreWorkingFields() : 0;
		dstCar.ResetTrainingHistory();
		const rocketgpu::Vec3 posBt = BridgeImportedLinearVec3Bt(srcCars[idx].pos);
		const rocketgpu::Vec3 velBt = BridgeImportedLinearVec3Bt(srcCars[idx].vel);
		dstCar.pos_bt = posBt;
		dstCar.vel_bt = velBt;
		dstCar.pos = rocketgpu::Vec3(posBt.x * kCarBTToUU, posBt.y * kCarBTToUU, posBt.z * kCarBTToUU);
		dstCar.vel = rocketgpu::Vec3(velBt.x * kCarBTToUU, velBt.y * kCarBTToUU, velBt.z * kCarBTToUU);
		rocketgpu::detail::CanonicalizeImportedCarOrientation(dstCar);
		dstCar.ReReportFields(kept);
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
		b.pos_bt = BridgeImportedLinearVec3Bt(b.pos);
		b.vel_bt = BridgeImportedLinearVec3Bt(b.vel);
		b.pos = rocketgpu::Vec3(b.pos_bt.x * kBTToUU, b.pos_bt.y * kBTToUU, b.pos_bt.z * kBTToUU);
		b.vel = rocketgpu::Vec3(b.vel_bt.x * kBTToUU, b.vel_bt.y * kBTToUU, b.vel_bt.z * kBTToUU);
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
