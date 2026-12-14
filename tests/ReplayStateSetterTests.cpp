#include "CarnageStateSetters.h"
#include "ReplayStateSetter.h"

#include <RLGymCPP/StateSetters/CombinedState.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#define CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

namespace {
	void WriteFloat(std::uint8_t* dst, float value) {
		std::memcpy(dst, &value, sizeof(value));
	}

	void WriteVec3(std::uint8_t* dst, float x, float y, float z) {
		WriteFloat(dst, x);
		WriteFloat(dst + 4, y);
		WriteFloat(dst + 8, z);
	}

	std::vector<std::uint8_t> BuildReplayRecord(
		const RLGC::ReplayFrame& frame,
		std::int32_t blueScore = 0,
		std::int32_t orangeScore = 0
	) {
		std::vector<std::uint8_t> buf(RLGC::ReplayDetail::kRecordBytes, 0);
		WriteVec3(buf.data(), frame.ballPos.x, frame.ballPos.y, frame.ballPos.z);
		WriteVec3(buf.data() + 12, frame.ballVel.x, frame.ballVel.y, frame.ballVel.z);
		WriteVec3(buf.data() + 24, frame.ballAngVel.x, frame.ballAngVel.y, frame.ballAngVel.z);

		for (std::size_t i = 0; i < 2; i++) {
			std::uint8_t* carPtr = buf.data() + 36 + i * RLGC::ReplayDetail::kCarStrideBytes;
			const auto& c = frame.cars[i];
			WriteVec3(carPtr, c.pos.x, c.pos.y, c.pos.z);
			WriteVec3(carPtr + 12, c.quatRaw.x, c.quatRaw.y, c.quatRaw.z);
			WriteVec3(carPtr + 24, c.vel.x, c.vel.y, c.vel.z);
			WriteVec3(carPtr + 36, c.angVel.x, c.angVel.y, c.angVel.z);
			WriteFloat(carPtr + 48, c.boost);
			carPtr[52] = c.isOnGround ? 1 : 0;
		}

		std::memcpy(buf.data() + 142, &blueScore, sizeof(blueScore));
		std::memcpy(buf.data() + 146, &orangeScore, sizeof(orangeScore));
		return buf;
	}

	RLGC::ReplayFrame MakeValidBaseFrame(float ballZ) {
		RLGC::ReplayFrame frame;
		frame.ballPos = { 100.f, -200.f, ballZ };
		frame.ballVel = { 300.f, 400.f, 50.f };
		frame.ballAngVel = { 0.1f, -0.2f, 0.3f };
		frame.cars[0] = {
			{ -1000.f, -1500.f, 17.f },
			{ 0.017f, 0.007f, 0.481f },
			{ 530.f, 850.f, 0.f },
			{ 0.f, 0.f, 0.f },
			45.f,
			true
		};
		frame.cars[1] = {
			{ 1000.f, 1500.f, 17.f },
			{ 0.f, 0.f, 0.f },
			{ -400.f, -200.f, 0.f },
			{ 0.f, 0.f, 0.f },
			80.f,
			true
		};
		return frame;
	}

	bool IsFiniteVec(const Vec& v) {
		return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
	}

	bool IsOrthonormalRotMat(const RotMat& m) {
		if (!IsFiniteVec(m.forward) || !IsFiniteVec(m.right) || !IsFiniteVec(m.up))
			return false;
		if (std::abs(m.forward.Length() - 1.f) > 1e-3f)
			return false;
		if (std::abs(m.right.Length() - 1.f) > 1e-3f)
			return false;
		if (std::abs(m.up.Length() - 1.f) > 1e-3f)
			return false;
		if (std::abs(m.forward.Dot(m.right)) > 1e-3f)
			return false;
		if (std::abs(m.forward.Dot(m.up)) > 1e-3f)
			return false;
		if (std::abs(m.right.Dot(m.up)) > 1e-3f)
			return false;
		return true;
	}

	bool AreArenaEntitiesValid(const Arena* arena) {
		const BallState ball = arena->ball->GetState();
		if (!IsFiniteVec(ball.pos) || !IsFiniteVec(ball.vel) || !IsFiniteVec(ball.angVel))
			return false;
		if (std::abs(ball.pos.x) > RLGC::CommonValues::SIDE_WALL_X
			|| std::abs(ball.pos.y) >= RLGC::CommonValues::BACK_WALL_Y - RLGC::CommonValues::BALL_RADIUS
			|| ball.pos.z < RLGC::CommonValues::BALL_RADIUS
			|| ball.pos.z > RLGC::CommonValues::CEILING_Z)
			return false;

		for (Car* car : arena->_cars) {
			const CarState cs = car->GetState();
			if (!IsFiniteVec(cs.pos) || !IsFiniteVec(cs.vel) || !IsFiniteVec(cs.angVel))
				return false;
			if (!IsOrthonormalRotMat(cs.rotMat))
				return false;
			if (std::abs(cs.pos.x) > RLGC::CommonValues::SIDE_WALL_X
				|| std::abs(cs.pos.y) > RLGC::CommonValues::BACK_WALL_Y
				|| cs.pos.z < 10.f
				|| cs.pos.z > RLGC::CommonValues::CEILING_Z)
				return false;
			if (cs.vel.Length() > RLGC::CommonValues::CAR_MAX_SPEED)
				return false;
			if (cs.boost <= 0.f || cs.boost > 100.f)
				return false;
		}
		return true;
	}
}

int main() {
	using namespace RLGC;

	const std::filesystem::path tempFile =
		std::filesystem::temp_directory_path() / "carnage_replay_state_test.bin";
	std::filesystem::remove(tempFile);

	{
		std::vector<ReplayFrame> inputs;

		// 0: Zero car position (must be rejected).
		ReplayFrame zeroCar = MakeValidBaseFrame(200.f);
		zeroCar.cars[0].pos = { 0.f, 0.f, 0.f };
		inputs.push_back(zeroCar);

		// 1: Ball inside goal net (must be rejected to prevent instant step-0 goals).
		ReplayFrame goalBall = MakeValidBaseFrame(100.f);
		goalBall.ballPos.y = CommonValues::BACK_WALL_Y - 10.f;
		inputs.push_back(goalBall);

		// 2: Invalid quaternion norm (must be rejected).
		ReplayFrame badQuat = MakeValidBaseFrame(150.f);
		badQuat.cars[1].quatRaw = { 1.0f, 1.0f, 0.0f };
		inputs.push_back(badQuat);

		// 3: Overlapping cars (must be rejected).
		ReplayFrame overlapCars = MakeValidBaseFrame(150.f);
		overlapCars.cars[1].pos = { -1010.f, -1500.f, 17.f };
		inputs.push_back(overlapCars);

		// 4: Valid low ground frame (#91 ground car heading +0.53,+0.85).
		ReplayFrame lowValid = MakeValidBaseFrame(93.f);
		inputs.push_back(lowValid);

		// 5: Valid high aerial supersonic left-wall frame (#140 wall normal (+1,0,0)).
		ReplayFrame highValid = MakeValidBaseFrame(1800.f);
		highValid.cars[0].pos = { -4074.f, 2449.f, 543.f };
		highValid.cars[0].quatRaw = { 0.155f, 0.687f, 0.693f };
		highValid.cars[0].vel = { 1500.f, 1500.f, 800.f };
		highValid.cars[0].boost = 135.f;
		highValid.cars[0].isOnGround = false;
		inputs.push_back(highValid);

		std::ofstream out(tempFile, std::ios::binary | std::ios::trunc);
		CHECK(out.good());
		const std::int64_t totalCount = static_cast<std::int64_t>(inputs.size());
		out.write(reinterpret_cast<const char*>(&totalCount), sizeof(totalCount));
		for (const auto& f : inputs) {
			const auto rec = BuildReplayRecord(f);
			out.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
		}
		out.flush();
		CHECK(out.good());
	}

	ReplayDataset dataset;
	CHECK(dataset.LoadFromFile(tempFile));
	std::filesystem::remove(tempFile);

	CHECK(dataset.Size() == 2);
	CHECK(dataset.Stats().totalFramesInFile == 6);
	CHECK(dataset.Stats().validFramesLoaded == 2);
	CHECK(dataset.Stats().skippedZeroCar == 1);
	CHECK(dataset.Stats().skippedBadQuatOrNan == 1);
	CHECK(dataset.Stats().skippedOutOfPlay == 2);

	// Verify orientation reconstruction on ground frame (#0 in filtered set).
	BallState lowBall;
	CarState lowCars[2];
	ReplayStateSetter::BuildStatesFromFrame(dataset.FrameAt(0), lowBall, lowCars);
	CHECK(std::abs(lowBall.pos.z - 93.f) < 1e-4f);
	CHECK(lowCars[0].rotMat.up.z > 0.99f);
	CHECK(lowCars[0].rotMat.forward.x > 0.50f && lowCars[0].rotMat.forward.y > 0.80f);
	CHECK(lowCars[0].isOnGround);
	CHECK(lowCars[0].wheelsWithContact[0] && lowCars[0].wheelsWithContact[3]);
	CHECK(!lowCars[0].isSupersonic);

	// Verify wall orientation (#1 in filtered set), boost clamping, and supersonic flag.
	BallState highBall;
	CarState highCars[2];
	ReplayStateSetter::BuildStatesFromFrame(dataset.FrameAt(1), highBall, highCars);
	CHECK(std::abs(highBall.pos.z - 1800.f) < 1e-4f);
	CHECK(highCars[0].rotMat.up.x > 0.99f);
	CHECK(std::abs(highCars[0].boost - 100.f) < 1e-4f);
	CHECK(!highCars[0].isOnGround);
	CHECK(!highCars[0].wheelsWithContact[0]);
	CHECK(highCars[0].isSupersonic);

	// Verify height-weighted sampling selects high aerial frame more often than low ground frame.
	std::mt19937_64 rng(42);
	std::size_t highCount = 0;
	for (int i = 0; i < 2000; i++) {
		if (dataset.SampleFrameIndex(rng) == 1)
			highCount++;
	}
	// Expected probability = 1.9 / (1.0465 + 1.9) ~= 64.5%.
	CHECK(highCount > 1150 && highCount < 1450);

	// Verify path resolver controls.
	CHECK(ResolveReplayDatasetPath("none").empty());
	CHECK(ResolveReplayDatasetPath("off").empty());
	bool threwOnMissing = false;
	try {
		(void)ResolveReplayDatasetPath("definitely_missing_replay_file_12345.bin");
	} catch (const std::runtime_error&) {
		threwOnMissing = true;
	}
	CHECK(threwOnMissing);

	// Verify AerialShotState and WallAirDribbleState using mesh-free THE_VOID Arena.
	RocketSim::InitFromMem({}, true);

	AerialShotState aerialSetter;
	WallAirDribbleState wallSetter;
	for (int playersPerTeam = 1; playersPerTeam <= 2; playersPerTeam++) {
		std::unique_ptr<Arena> arena(Arena::Create(GameMode::THE_VOID));
		for (int i = 0; i < playersPerTeam; i++) {
			arena->AddCar(Team::BLUE);
			arena->AddCar(Team::ORANGE);
		}

		for (int iter = 0; iter < 16; iter++) {
			aerialSetter.ResetArena(arena.get());
			CHECK(AreArenaEntitiesValid(arena.get()));
			const BallState aerialBall = arena->ball->GetState();
			CHECK(std::abs(aerialBall.pos.x) <= 1800.f);
			CHECK(aerialBall.pos.z >= 320.f && aerialBall.pos.z <= 950.f);

			wallSetter.ResetArena(arena.get());
			CHECK(AreArenaEntitiesValid(arena.get()));
			const BallState wallBall = arena->ball->GetState();
			CHECK(std::abs(wallBall.pos.x) >= 3500.f && std::abs(wallBall.pos.x) <= 3950.f);
			CHECK(wallBall.pos.z >= 280.f && wallBall.pos.z <= 750.f);
		}
	}

	// Verify KickoffOnlyState + KickoffOnlyDispatchSetter lifecycle.
	{
		auto ctx = std::make_shared<KickoffOnlyContext>();
		std::unique_ptr<Arena> arena(Arena::Create(GameMode::THE_VOID));
		arena->AddCar(Team::BLUE);
		arena->AddCar(Team::ORANGE);

		auto* combined = new RLGC::CombinedState({
			{ new AerialShotState(), 50.f },
			{ new KickoffOnlyState(ctx), 50.f }
		});
		KickoffOnlyDispatchSetter dispatcher(combined, ctx);

		int activeCount = 0;
		int inactiveCount = 0;
		for (int i = 0; i < 64; i++) {
			ctx->handled = true;
			ctx->triggered = true;
			dispatcher.ResetArena(arena.get());
			CHECK(!ctx->handled);
			CHECK(!ctx->triggered);
			if (ctx->active) {
				activeCount++;
				const BallState koBall = arena->ball->GetState();
				CHECK(std::abs(koBall.pos.x) < 1e-3f && std::abs(koBall.pos.y) < 1e-3f);
			} else {
				inactiveCount++;
			}
		}
		CHECK(activeCount > 10 && inactiveCount > 10);
	}

	return 0;
}
