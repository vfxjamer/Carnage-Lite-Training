#pragma once

#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Framework.h>
#include <RLGymCPP/Math.h>
#include <RLGymCPP/StateSetters/StateSetter.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace RLGC {
	struct ReplayVec3 {
		float x = 0.f;
		float y = 0.f;
		float z = 0.f;

		Vec ToVec() const {
			return Vec(x, y, z);
		}
	};

	struct ReplayCarState {
		ReplayVec3 pos;
		// Binary replay format stores quaternion vector components as (qy, qx, qz).
		ReplayVec3 quatRaw;
		ReplayVec3 vel;
		ReplayVec3 angVel;
		float boost = 0.f;
		bool isOnGround = false;
	};

	struct ReplayFrame {
		ReplayVec3 ballPos;
		ReplayVec3 ballVel;
		ReplayVec3 ballAngVel;
		ReplayCarState cars[2]; // 0 = Blue, 1 = Orange
	};

	struct ReplayLoadStats {
		std::uint64_t totalFramesInFile = 0;
		std::uint64_t validFramesLoaded = 0;
		std::uint64_t skippedZeroCar = 0;
		std::uint64_t skippedOutOfPlay = 0;
		std::uint64_t skippedBadQuatOrNan = 0;
	};

	namespace ReplayDetail {
		inline constexpr std::size_t kRecordBytes = 150;
		inline constexpr std::size_t kHeaderBytes = 8;
		inline constexpr std::size_t kCarStrideBytes = 53;
		inline constexpr std::size_t kChunkFrames = 32768;

		inline bool IsFiniteVec3(const ReplayVec3& v) {
			return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
		}

		inline float ReadFloatLE(const std::uint8_t* ptr) {
			float value = 0.f;
			std::memcpy(&value, ptr, sizeof(value));
			return value;
		}

		inline ReplayVec3 ReadVec3LE(const std::uint8_t* ptr) {
			return {
				ReadFloatLE(ptr),
				ReadFloatLE(ptr + 4),
				ReadFloatLE(ptr + 8)
			};
		}

		inline ReplayFrame ParseRecord(const std::uint8_t* data) {
			ReplayFrame frame;
			frame.ballPos = ReadVec3LE(data);
			frame.ballVel = ReadVec3LE(data + 12);
			frame.ballAngVel = ReadVec3LE(data + 24);

			for (std::size_t carIndex = 0; carIndex < 2; carIndex++) {
				const std::uint8_t* carPtr = data + 36 + carIndex * kCarStrideBytes;
				ReplayCarState& car = frame.cars[carIndex];
				car.pos = ReadVec3LE(carPtr);
				car.quatRaw = ReadVec3LE(carPtr + 12);
				car.vel = ReadVec3LE(carPtr + 24);
				car.angVel = ReadVec3LE(carPtr + 36);
				car.boost = ReadFloatLE(carPtr + 48);
				car.isOnGround = carPtr[52] != 0;
			}
			return frame;
		}

		inline bool IsValidCar(const ReplayCarState& car, ReplayLoadStats& stats) {
			if (!IsFiniteVec3(car.pos) || !IsFiniteVec3(car.quatRaw)
				|| !IsFiniteVec3(car.vel) || !IsFiniteVec3(car.angVel)
				|| !std::isfinite(car.boost)) {
				stats.skippedBadQuatOrNan++;
				return false;
			}

			if (car.pos.x == 0.f && car.pos.y == 0.f && car.pos.z == 0.f) {
				stats.skippedZeroCar++;
				return false;
			}

			const float qNormSq = car.quatRaw.x * car.quatRaw.x
				+ car.quatRaw.y * car.quatRaw.y
				+ car.quatRaw.z * car.quatRaw.z;
			if (qNormSq > 1.02f) {
				stats.skippedBadQuatOrNan++;
				return false;
			}

			if (std::abs(car.pos.x) > CommonValues::SIDE_WALL_X + 20.f
				|| std::abs(car.pos.y) > CommonValues::BACK_NET_Y
				|| car.pos.z < 0.f
				|| car.pos.z > CommonValues::CEILING_Z + 20.f) {
				stats.skippedOutOfPlay++;
				return false;
			}
			return true;
		}

		inline bool IsValidFrame(const ReplayFrame& frame, ReplayLoadStats& stats) {
			if (!IsFiniteVec3(frame.ballPos) || !IsFiniteVec3(frame.ballVel)
				|| !IsFiniteVec3(frame.ballAngVel)) {
				stats.skippedBadQuatOrNan++;
				return false;
			}

			// Exclude frames where the ball is already inside a goal net, which would
			// terminate episodes immediately on the reset step.
			const float maxPlayableY = CommonValues::BACK_WALL_Y - CommonValues::BALL_RADIUS;
			if (std::abs(frame.ballPos.x) > CommonValues::SIDE_WALL_X
				|| std::abs(frame.ballPos.y) >= maxPlayableY
				|| frame.ballPos.z < 0.f
				|| frame.ballPos.z > CommonValues::CEILING_Z + 10.f) {
				stats.skippedOutOfPlay++;
				return false;
			}

			if (!IsValidCar(frame.cars[0], stats) || !IsValidCar(frame.cars[1], stats))
				return false;

			const float dx = frame.cars[0].pos.x - frame.cars[1].pos.x;
			const float dy = frame.cars[0].pos.y - frame.cars[1].pos.y;
			const float dz = frame.cars[0].pos.z - frame.cars[1].pos.z;
			if (dx * dx + dy * dy + dz * dz < 100.f * 100.f) {
				stats.skippedOutOfPlay++;
				return false;
			}
			return true;
		}
	}

	inline RotMat ReplayQuatToRotMat(const ReplayVec3& quatRaw) {
		float qx = quatRaw.y;
		float qy = quatRaw.x;
		float qz = quatRaw.z;
		const float xyzSq = qx * qx + qy * qy + qz * qz;
		float qw = xyzSq < 1.f ? std::sqrt(1.f - xyzSq) : 0.f;
		const float invNorm = 1.f / std::sqrt(std::max(1e-8f, xyzSq + qw * qw));
		qx *= invNorm;
		qy *= invNorm;
		qz *= invNorm;
		qw *= invNorm;

		const Vec forward(
			1.f - 2.f * (qy * qy + qz * qz),
			2.f * (qx * qy + qz * qw),
			2.f * (qx * qz - qy * qw)
		);
		const Vec right(
			2.f * (qx * qy - qz * qw),
			1.f - 2.f * (qx * qx + qz * qz),
			2.f * (qy * qz + qx * qw)
		);
		const Vec up(
			2.f * (qx * qz + qy * qw),
			2.f * (qy * qz - qx * qw),
			1.f - 2.f * (qx * qx + qy * qy)
		);
		return RotMat(forward, right, up);
	}

	inline std::filesystem::path ResolveReplayDatasetPath(const std::string& requestedPath) {
		if (requestedPath == "none" || requestedPath == "off")
			return {};

		if (!requestedPath.empty() && requestedPath != "auto") {
			const std::filesystem::path explicitPath(requestedPath);
			if (!std::filesystem::is_regular_file(explicitPath))
				throw std::runtime_error("Replay dataset file not found: " + explicitPath.string());
			return explicitPath;
		}

		const std::array<std::filesystem::path, 6> candidates = {
			std::filesystem::path("replays/serialized_replays.bin"),
			std::filesystem::path("serialized_replays.bin"),
			std::filesystem::path("../replays/serialized_replays.bin"),
			std::filesystem::path("../../replays/serialized_replays.bin"),
			std::filesystem::path("../../../replays/serialized_replays.bin"),
			std::filesystem::path("D:/PyCharm 2024.1/Rl Bot/replays/serialized_replays.bin")
		};
		for (const auto& candidate : candidates) {
			std::error_code ec;
			if (std::filesystem::is_regular_file(candidate, ec))
				return candidate;
		}
		return {};
	}

	class ReplayDataset {
		std::vector<ReplayFrame> frames;
		std::vector<double> cumulativeWeights;
		double totalWeight = 0.0;
		ReplayLoadStats loadStats;
		std::filesystem::path sourcePath;

	public:
		bool LoadFromFile(const std::filesystem::path& path) {
			frames.clear();
			cumulativeWeights.clear();
			totalWeight = 0.0;
			loadStats = {};
			sourcePath = path;

			std::ifstream file(path, std::ios::binary | std::ios::ate);
			if (!file.is_open())
				return false;

			const std::streamoff fileBytes = file.tellg();
			if (fileBytes < static_cast<std::streamoff>(ReplayDetail::kHeaderBytes))
				return false;
			file.seekg(0, std::ios::beg);

			std::int64_t frameCount = 0;
			file.read(reinterpret_cast<char*>(&frameCount), sizeof(frameCount));
			if (!file.good() || frameCount <= 0)
				return false;

			const std::uint64_t expectedBytes = ReplayDetail::kHeaderBytes
				+ static_cast<std::uint64_t>(frameCount) * ReplayDetail::kRecordBytes;
			if (static_cast<std::uint64_t>(fileBytes) < expectedBytes)
				return false;

			loadStats.totalFramesInFile = static_cast<std::uint64_t>(frameCount);
			const std::size_t reserveCount = static_cast<std::size_t>(
				(static_cast<std::uint64_t>(frameCount) * 9ULL) / 10ULL + 1ULL);
			frames.reserve(reserveCount);
			cumulativeWeights.reserve(reserveCount);

			std::vector<std::uint8_t> chunk(ReplayDetail::kChunkFrames * ReplayDetail::kRecordBytes);
			std::uint64_t remaining = static_cast<std::uint64_t>(frameCount);

			while (remaining > 0) {
				const std::size_t batchFrames = static_cast<std::size_t>(
					std::min<std::uint64_t>(remaining, ReplayDetail::kChunkFrames));
				const std::streamsize batchBytes = static_cast<std::streamsize>(
					batchFrames * ReplayDetail::kRecordBytes);
				file.read(reinterpret_cast<char*>(chunk.data()), batchBytes);
				if (!file.good())
					return false;

				for (std::size_t i = 0; i < batchFrames; i++) {
					const ReplayFrame frame = ReplayDetail::ParseRecord(
						chunk.data() + i * ReplayDetail::kRecordBytes);
					if (!ReplayDetail::IsValidFrame(frame, loadStats))
						continue;

					const double heightBoost = std::clamp(
						static_cast<double>(frame.ballPos.z) / 2000.0, 0.0, 1.0);
					totalWeight += 1.0 + heightBoost;
					frames.push_back(frame);
					cumulativeWeights.push_back(totalWeight);
				}

				remaining -= batchFrames;
			}

			loadStats.validFramesLoaded = frames.size();
			return !frames.empty() && totalWeight > 0.0;
		}

		bool Empty() const {
			return frames.empty();
		}

		std::size_t Size() const {
			return frames.size();
		}

		const ReplayLoadStats& Stats() const {
			return loadStats;
		}

		const std::filesystem::path& SourcePath() const {
			return sourcePath;
		}

		const ReplayFrame& FrameAt(std::size_t index) const {
			return frames.at(index);
		}

		std::size_t SampleFrameIndex(std::mt19937_64& rng) const {
			std::uniform_real_distribution<double> dist(0.0, totalWeight);
			const double target = dist(rng);
			const auto it = std::upper_bound(
				cumulativeWeights.begin(), cumulativeWeights.end(), target);
			if (it == cumulativeWeights.end())
				return frames.size() - 1;
			return static_cast<std::size_t>(it - cumulativeWeights.begin());
		}

		std::size_t SampleFrameIndex() const {
			static thread_local std::mt19937_64 rng{ std::random_device{}() };
			return SampleFrameIndex(rng);
		}
	};

	class ReplayStateSetter : public StateSetter {
		std::shared_ptr<const ReplayDataset> dataset;
		std::unique_ptr<StateSetter> fallbackSetter;

	public:
		explicit ReplayStateSetter(
			std::shared_ptr<const ReplayDataset> dataset,
			std::unique_ptr<StateSetter> fallbackSetter = nullptr
		) : dataset(std::move(dataset)), fallbackSetter(std::move(fallbackSetter)) {}

		static void BuildStatesFromFrame(
			const ReplayFrame& frame,
			BallState& outBall,
			CarState (&outCars)[2]
		) {
			outBall = {};
			outBall.pos = frame.ballPos.ToVec();
			outBall.vel = frame.ballVel.ToVec();
			outBall.angVel = frame.ballAngVel.ToVec();

			for (std::size_t idx = 0; idx < 2; idx++) {
				const ReplayCarState& src = frame.cars[idx];
				CarState& dst = outCars[idx];
				dst = {};
				dst.pos = src.pos.ToVec();
				dst.vel = src.vel.ToVec();
				dst.angVel = src.angVel.ToVec();
				dst.rotMat = ReplayQuatToRotMat(src.quatRaw);
				dst.boost = std::clamp(src.boost, 0.f, 100.f);
				dst.isOnGround = src.isOnGround;
				if (src.isOnGround) {
					for (bool& contact : dst.wheelsWithContact)
						contact = true;
				}
				dst.isSupersonic = dst.vel.Length() >= CommonValues::SUPERSONIC_THRESHOLD;
			}
		}

		void ResetArena(Arena* arena) override {
			if (!dataset || dataset->Empty() || arena->_cars.size() != 2) {
				if (fallbackSetter) {
					fallbackSetter->ResetArena(arena);
				} else {
					arena->ResetToRandomKickoff();
				}
				return;
			}

			Car* blueCar = nullptr;
			Car* orangeCar = nullptr;
			for (Car* car : arena->_cars) {
				if (car->team == Team::BLUE && !blueCar)
					blueCar = car;
				else if (car->team == Team::ORANGE && !orangeCar)
					orangeCar = car;
			}
			if (!blueCar || !orangeCar) {
				if (fallbackSetter) {
					fallbackSetter->ResetArena(arena);
				} else {
					arena->ResetToRandomKickoff();
				}
				return;
			}

			arena->ResetToRandomKickoff();

			const ReplayFrame& frame = dataset->FrameAt(dataset->SampleFrameIndex());
			BallState ballState;
			CarState carStates[2];
			BuildStatesFromFrame(frame, ballState, carStates);

			arena->ball->SetState(ballState);
			blueCar->SetState(carStates[0]);
			orangeCar->SetState(carStates[1]);
		}
	};
}
