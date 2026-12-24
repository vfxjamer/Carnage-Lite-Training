#include "CarnageAction.h"
#include "TrainingSchedule.h"

#include <GigaLearnCPP/Learner.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>

#include <ATen/autocast_mode.h>
#include <torch/torch.h>
#include <private/GigaLearnCPP/PolicyVersionManager.h>
#include <private/GigaLearnCPP/Util/CPUKernels.h>
#include <private/GigaLearnCPP/Util/WelfordStat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <utility>
#include <vector>

#define TEST_CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

namespace {
	struct TempDirGuard {
		std::filesystem::path path;
		explicit TempDirGuard(std::filesystem::path dir) : path(std::move(dir)) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
			std::filesystem::create_directories(path, ec);
		}
		~TempDirGuard() {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	};

	int TestObsAndActionParity() {
		RLGC::CarnageAction actionParser;
		TEST_CHECK(actionParser.GetActionAmount() == 108);

		RLGC::DefaultObsPadded obsBuilder(3);
		RLGC::GameState state;
		state.ball.pos = Vec(310.f, -1420.f, 240.f);
		state.ball.vel = Vec(-500.f, 700.f, 120.f);
		state.ball.angVel = Vec(1.2f, -0.7f, 2.3f);
		state.ball.rotMat = RotMat(Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1));
		for (int i = 0; i < RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
			state.boostPads[i] = (i % 3 == 0);
			state.boostPadsInv[i] = ((RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT - 1 - i) % 3 == 0);
		}

		auto makePlayer = [](int idx, uint32_t id, Team team, Vec pos, Vec vel) {
			RLGC::Player p;
			p.index = idx;
			p.carId = id;
			p.team = team;
			p.pos = pos;
			p.vel = vel;
			p.angVel = Vec(0.3f, -0.4f, 0.5f);
			p.rotMat = RotMat(Vec(0.f, 1.f, 0.f), Vec(-1.f, 0.f, 0.f), Vec(0.f, 0.f, 1.f));
			p.boost = 64.f;
			p.isOnGround = true;
			p.hasJumped = false;
			p.hasFlipped = false;
			p.isDemoed = false;
			return p;
		};

		state.players.push_back(makePlayer(0, 1, Team::BLUE, Vec(-800.f, -2000.f, 17.f), Vec(400.f, 900.f, 0.f)));
		state.players.push_back(makePlayer(1, 2, Team::ORANGE, Vec(900.f, 2100.f, 17.f), Vec(-350.f, -800.f, 0.f)));

		const auto& blue = state.players[0];
		const auto& orange = state.players[1];

		const auto legacyBlue = obsBuilder.BuildObs(blue, state);
		TEST_CHECK(legacyBlue.size() == 165);

		// Verify exact bit-equality of non-shuffled prefix [0..107] (self + 2 zero teammate slots)
		// and exact permutation match across the 3 shuffled opponent slots [108..164].
		auto checkObsParity = [](const RLGC::FList& expected, const std::vector<float>& fast) -> bool {
			for (int i = 0; i < 108; i++) {
				if (std::memcmp(&expected[i], &fast[i], sizeof(float)) != 0) {
					std::cerr << "Prefix mismatch at i=" << i << " expected=" << expected[i] << " fast=" << fast[i] << '\n';
					return false;
				}
			}
			auto slotMatches = [&](int expIdx, int fastIdx) -> bool {
				for (int j = 0; j < 19; j++) {
					if (std::memcmp(&expected[108 + expIdx * 19 + j], &fast[108 + fastIdx * 19 + j], sizeof(float)) != 0)
						return false;
				}
				return true;
			};
			bool used[3] = { false, false, false };
			for (int e = 0; e < 3; e++) {
				bool matched = false;
				for (int f = 0; f < 3; f++) {
					if (!used[f] && slotMatches(e, f)) {
						used[f] = true;
						matched = true;
						break;
					}
				}
				if (!matched) {
					std::cerr << "Opponent slot mismatch for expected slot " << e << '\n';
					return false;
				}
			}
			return true;
		};

		::Math::GetRandEngine().seed(424242);
		const RLGC::FList expectedBlue = obsBuilder.BuildObs(blue, state);
		std::vector<float> fastBlue(165, 0.f);
		::Math::GetRandEngine().seed(424242);
		obsBuilder.BuildObsInto(blue, state, fastBlue.data(), 165);
		TEST_CHECK(checkObsParity(expectedBlue, fastBlue));

		::Math::GetRandEngine().seed(999999);
		const RLGC::FList expectedOrange = obsBuilder.BuildObs(orange, state);
		std::vector<float> fastOrange(165, 0.f);
		::Math::GetRandEngine().seed(999999);
		obsBuilder.BuildObsInto(orange, state, fastOrange.data(), 165);
		TEST_CHECK(checkObsParity(expectedOrange, fastOrange));

		return 0;
	}

	int TestCPUKernelsZeroMaskUniformity() {
		constexpr int64_t A = 108;
		constexpr int B = 2;
		std::vector<float> logits(B * A);
		for (int i = 0; i < B * A; i++)
			logits[i] = static_cast<float>((i % 17) - 8) * 0.35f;

		std::vector<uint8_t> zeroMask(B * A, 0);
		std::vector<float> probsBuf(A, 0.f);
		int64_t act = -1;
		float lp = 0.f;

		GGL::CPUKernels::MaskedSoftmaxSampleRow(
			logits.data(), zeroMask.data(), A,
			1.0f / 1.05f, /*deterministic=*/false,
			probsBuf.data(), act, lp, 0x123456789abcdef0ULL
		);

		const float expectedUniform = 1.0f / static_cast<float>(A);
		TEST_CHECK(act >= 0 && act < A);
		TEST_CHECK(std::abs(lp - std::log(expectedUniform)) < 1e-5f);
		for (int64_t a = 0; a < A; a++)
			TEST_CHECK(std::abs(probsBuf[a] - expectedUniform) < 1e-5f);

		std::vector<int64_t> acts = { 0, 5 };
		std::vector<float> oldLp = { std::log(expectedUniform), std::log(expectedUniform) };
		std::vector<float> adv = { 0.5f, -0.5f };
		std::vector<float> dLogits(B * A, 1.f);
		double ent = 0.0, pol = 0.0, kl = 0.0, clip = 0.0;

		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), zeroMask.data(), acts.data(), oldLp.data(), adv.data(),
			B, A, 1.0f / 1.05f, 1.0f / B, 0.029f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/true,
			dLogits.data(), ent, pol, kl, clip
		);
		TEST_CHECK(ent == 0.0); // maskEntropy=true & enabledCount <= 1 -> 0 entropy
		TEST_CHECK(std::abs(kl) < 1e-5);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);

		std::fill(dLogits.begin(), dLogits.end(), 1.f);
		ent = pol = kl = clip = 0.0;
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), zeroMask.data(), acts.data(), oldLp.data(), adv.data(),
			B, A, 1.0f / 1.05f, 1.0f / B, 0.029f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/false,
			dLogits.data(), ent, pol, kl, clip
		);
		TEST_CHECK(std::abs(kl) < 1e-5);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);

		// Single-enabled-action mask (enabledCount == 1) with maskEntropy = true vs false
		std::vector<uint8_t> oneMask(B * A, 0);
		oneMask[0 * A + 0] = 1;
		oneMask[1 * A + 5] = 1;

		act = -1;
		lp = 0.f;
		std::fill(probsBuf.begin(), probsBuf.end(), 0.f);
		GGL::CPUKernels::MaskedSoftmaxSampleRow(
			logits.data(), oneMask.data(), A,
			1.0f / 1.05f, /*deterministic=*/false,
			probsBuf.data(), act, lp, 0x123456789abcdef0ULL
		);
		TEST_CHECK(act == 0);
		TEST_CHECK(std::abs(lp) < 1e-5f);
		TEST_CHECK(std::abs(probsBuf[0] - 1.0f) < 1e-5f);

		std::vector<float> oneOldLp = { 0.0f, 0.0f };
		std::fill(dLogits.begin(), dLogits.end(), 1.f);
		double entMaskTrue = 0.0, polMaskTrue = 0.0, klMaskTrue = 0.0, clipMaskTrue = 0.0;
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), oneMask.data(), acts.data(), oneOldLp.data(), adv.data(),
			B, A, 1.0f / 1.05f, 1.0f / B, 0.029f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/true,
			dLogits.data(), entMaskTrue, polMaskTrue, klMaskTrue, clipMaskTrue
		);
		TEST_CHECK(entMaskTrue == 0.0);
		TEST_CHECK(std::abs(klMaskTrue) < 1e-5);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);

		std::fill(dLogits.begin(), dLogits.end(), 1.f);
		double entMaskFalse = 0.0, polMaskFalse = 0.0, klMaskFalse = 0.0, clipMaskFalse = 0.0;
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), oneMask.data(), acts.data(), oneOldLp.data(), adv.data(),
			B, A, 1.0f / 1.05f, 1.0f / B, 0.029f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/false,
			dLogits.data(), entMaskFalse, polMaskFalse, klMaskFalse, clipMaskFalse
		);
		TEST_CHECK(entMaskFalse >= 0.0 && entMaskFalse < 1e-5);
		TEST_CHECK(std::abs(polMaskFalse - polMaskTrue) < 1e-7);
		TEST_CHECK(std::abs(klMaskFalse - klMaskTrue) < 1e-7);
		TEST_CHECK(clipMaskFalse == clipMaskTrue);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);

		return 0;
	}

	int TestWelfordAndLogRatioGuards() {
		// 1. WelfordStat ignores NaN/Inf samples and never returns 1e-6 on negative/NaN variance
		GGL::WelfordStat ws;
		const float samples[] = { 1.0f, 3.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() };
		ws.Increment(samples, 4);
		TEST_CHECK(ws.count == 2);
		TEST_CHECK(std::isfinite(ws.GetMean()));
		TEST_CHECK(std::isfinite(ws.GetSTD()));
		ws.runningVariance = -1.0;
		TEST_CHECK(ws.GetSTD() == 1.0);
		ws.runningVariance = std::numeric_limits<double>::quiet_NaN();
		TEST_CHECK(ws.GetSTD() == 1.0);

		nlohmann::json badJson = { { "mean", 0.0 }, { "var", -5.0 }, { "count", 10 } };
		ws.ReadFromJSON(badJson);
		TEST_CHECK(ws.count == 0);

		// 2. ComputePolicyTileLossAndGrad clamps extreme logRatio (<= 20.0) so ratio never explodes to 1e11+
		const int64_t B = 1, A = 4;
		std::vector<float> logits(B * A, 0.0f);
		std::vector<uint8_t> masks(B * A, 1);
		std::vector<int64_t> acts = { 0 };
		std::vector<float> oldLp = { -25.0f };
		std::vector<float> adv = { -1.0f };
		std::vector<float> dLogits(B * A, 0.0f);
		double ent = 0.0, pol = 0.0, kl = 0.0, clip = 0.0;
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), masks.data(), acts.data(), oldLp.data(), adv.data(),
			B, A, 1.0f, 1.0f, 0.05f, 0.8f, 1.2f, 0.2f, true,
			dLogits.data(), ent, pol, kl, clip
		);
		TEST_CHECK(std::isfinite(pol) && std::isfinite(kl));
		TEST_CHECK(pol <= std::exp(20.0) + 1.0);
		for (float g : dLogits)
			TEST_CHECK(std::isfinite(g));
		return 0;
	}

	int TestLearnerLifecycleAndCheckpointRoundTrip() {
		if (RocketSim::GetStage() != RocketSimStage::INITIALIZED)
			RocketSim::Init("collision_meshes", true);

		TempDirGuard tempGuard(std::filesystem::temp_directory_path() / "carnage_ggl_cpu_test");
		const auto& tempDir = tempGuard.path;

		auto envCreateFunc = [](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult res = {};
			res.arena = Arena::Create(GameMode::SOCCAR);
			res.arena->AddCar(Team::BLUE);
			res.arena->AddCar(Team::ORANGE);
			res.actionParser = new RLGC::CarnageAction();
			res.obsBuilder = new RLGC::DefaultObsPadded(3);
			res.stateSetter = new RLGC::KickoffState();
			res.terminalConditions = { new RLGC::NoTouchCondition(10), new RLGC::GoalScoreCondition() };
			res.rewards = { { new RLGC::TouchBallReward(), 1.0f } };
			return res;
		};

		auto makeConfig = [&tempDir](int64_t maxIters) {
			GGL::LearnerConfig cfg = {};
			cfg.deviceType = GGL::LearnerDeviceType::CPU;
			cfg.renderMode = false;
			cfg.tickSkip = 8;
			cfg.actionDelay = 7;
			cfg.numGames = 2;
			cfg.checkpointFolder = tempDir;
			cfg.checkpointsToKeep = 3;
			cfg.tsPerSave = 1;
			cfg.tsPerVersion = 1;
			cfg.maxOldVersions = 4;
			cfg.maxIterations = maxIters;
			cfg.randomSeed = 123;
			cfg.standardizeReturns = true;
			cfg.addRewardsToMetrics = false;
			cfg.sendMetrics = false;
			cfg.savePolicyVersions = true;
			cfg.skillTracker.enabled = true;
			cfg.skillTracker.externalEvaluator = [](const GGL::ExternalSkillEvalRequest&) {
				return GGL::ExternalSkillEvalResult{};
			};
			cfg.ppo.tsPerItr = 64;
			cfg.ppo.batchSize = 64;
			cfg.ppo.miniBatchSize = 64;
			cfg.ppo.epochs = 1;
			cfg.ppo.policyTemperature = 1.05f;
			cfg.ppo.policyLR = 1.5e-4f;
			cfg.ppo.criticLR = 2.0e-4f;
			cfg.ppo.sharedHead = {};
			cfg.ppo.policy.layerSizes = { 2048, 2048, 1024 };
			cfg.ppo.critic.layerSizes = { 2048, 2048, 1024 };
			cfg.ppo.policy.addLayerNorm = true;
			cfg.ppo.critic.addLayerNorm = true;
			cfg.ppo.policy.activationType = GGL::ModelActivationType::RELU;
			cfg.ppo.critic.activationType = GGL::ModelActivationType::RELU;
			cfg.ppo.policy.optimType = GGL::ModelOptimType::ADAM;
			cfg.ppo.critic.optimType = GGL::ModelOptimType::ADAM;
			return cfg;
		};

		uint64_t savedSteps = 0;
		{
			GGL::Learner learner(envCreateFunc, makeConfig(1));
			TEST_CHECK(learner.obsSize == 165);
			TEST_CHECK(learner.numActions == 108);
			TEST_CHECK(learner.GetModelParameterCount() == 13'401'197ULL);
			TEST_CHECK(!at::autocast::is_autocast_enabled(at::kCUDA));
			TEST_CHECK(!at::globalContext().allowTF32CuBLAS());
			TEST_CHECK(!at::globalContext().allowTF32CuDNN());

			learner.SetPolicyTemperature(1.15f);
			TEST_CHECK(std::abs(learner.config.ppo.policyTemperature - 1.15f) < 1e-6f);
			learner.SetLearningRates(1.2e-4f, 1.5e-4f);
			TEST_CHECK(std::abs(learner.config.ppo.policyLR - 1.2e-4f) < 1e-7f);

			learner.Start();
			savedSteps = learner.totalTimesteps;
			TEST_CHECK(savedSteps >= 64);
			const auto ckptDir = tempDir / std::to_string(savedSteps);
			TEST_CHECK(std::filesystem::exists(ckptDir / "RUNNING_STATS.json"));
			TEST_CHECK(std::filesystem::exists(ckptDir / "POLICY.lt"));
			TEST_CHECK(std::filesystem::exists(ckptDir / "CRITIC.lt"));
			TEST_CHECK(std::filesystem::exists(ckptDir / "POLICY_OPTIM.lt"));
			TEST_CHECK(std::filesystem::exists(ckptDir / "CRITIC_OPTIM.lt"));
			TEST_CHECK(std::filesystem::exists(tempDir / "policy_versions" / std::to_string(savedSteps) / "POLICY.lt"));
		}

		{
			// Reload checkpoint & resume training for 1 more iteration
			GGL::Learner resumed(envCreateFunc, makeConfig(1));
			TEST_CHECK(resumed.totalTimesteps == savedSteps);
			TEST_CHECK(resumed.totalIterations == 1);
			resumed.Start();
			TEST_CHECK(resumed.totalTimesteps > savedSteps);
			TEST_CHECK(resumed.totalIterations == 2);
		}

		return 0;
	}

	int TestSignalStopAndSequentialLearners() {
		if (RocketSim::GetStage() != RocketSimStage::INITIALIZED)
			RocketSim::Init("collision_meshes", true);

		TempDirGuard tempGuard(std::filesystem::temp_directory_path() / "carnage_ggl_cpu_signal_test");
		const auto& tempDir = tempGuard.path;

		auto envCreateFunc = [](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult res = {};
			res.arena = Arena::Create(GameMode::SOCCAR);
			res.arena->AddCar(Team::BLUE);
			res.arena->AddCar(Team::ORANGE);
			res.actionParser = new RLGC::CarnageAction();
			res.obsBuilder = new RLGC::DefaultObsPadded(3);
			res.stateSetter = new RLGC::KickoffState();
			res.terminalConditions = { new RLGC::NoTouchCondition(10), new RLGC::GoalScoreCondition() };
			res.rewards = { { new RLGC::TouchBallReward(), 1.0f } };
			return res;
		};

		std::atomic<int> evalCalls{ 0 };
		auto makeConfig = [&tempDir, &evalCalls](int64_t maxIters) {
			GGL::LearnerConfig cfg = {};
			cfg.deviceType = GGL::LearnerDeviceType::CPU;
			cfg.renderMode = false;
			cfg.tickSkip = 8;
			cfg.actionDelay = 7;
			cfg.numGames = 2;
			cfg.checkpointFolder = tempDir;
			cfg.checkpointsToKeep = 3;
			cfg.tsPerSave = 1;
			cfg.tsPerVersion = 1;
			cfg.maxOldVersions = 4;
			cfg.maxIterations = maxIters;
			cfg.randomSeed = 321;
			cfg.standardizeReturns = true;
			cfg.addRewardsToMetrics = false;
			cfg.sendMetrics = false;
			cfg.savePolicyVersions = true;
			cfg.skillTracker.enabled = true;
			cfg.skillTracker.updateOnNewVersion = true;
			cfg.skillTracker.externalEvaluator = [&evalCalls](const GGL::ExternalSkillEvalRequest&) {
				evalCalls.fetch_add(1, std::memory_order_relaxed);
				return GGL::ExternalSkillEvalResult{};
			};
			cfg.ppo.tsPerItr = 64;
			cfg.ppo.batchSize = 64;
			cfg.ppo.miniBatchSize = 64;
			cfg.ppo.epochs = 1;
			cfg.ppo.policyTemperature = 1.05f;
			cfg.ppo.policyLR = 1.5e-4f;
			cfg.ppo.criticLR = 2.0e-4f;
			cfg.ppo.sharedHead = {};
			cfg.ppo.policy.layerSizes = { 128, 128 };
			cfg.ppo.critic.layerSizes = { 128, 128 };
			cfg.ppo.policy.addLayerNorm = true;
			cfg.ppo.critic.addLayerNorm = true;
			cfg.ppo.policy.activationType = GGL::ModelActivationType::RELU;
			cfg.ppo.critic.activationType = GGL::ModelActivationType::RELU;
			cfg.ppo.policy.optimType = GGL::ModelOptimType::ADAM;
			cfg.ppo.critic.optimType = GGL::ModelOptimType::ADAM;
			return cfg;
		};

		std::atomic<bool> signalRaised{ false };
		uint64_t savedSteps = 0;
		{
			GGL::StepCallbackFn sigStepCb = [&signalRaised](GGL::Learner*, const std::vector<RLGC::GameState>&, GGL::Report&) {
				if (!signalRaised.exchange(true, std::memory_order_acq_rel))
					std::raise(SIGTERM);
			};
			GGL::Learner learner1(envCreateFunc, makeConfig(0), sigStepCb);
			learner1.Start();

			TEST_CHECK(signalRaised.load(std::memory_order_acquire));
			TEST_CHECK(learner1.totalIterations == 1);
			savedSteps = learner1.totalTimesteps;
			TEST_CHECK(savedSteps >= 64);
			TEST_CHECK(evalCalls.load(std::memory_order_relaxed) == 0);

			const auto ckptDir = tempDir / std::to_string(savedSteps);
			TEST_CHECK(std::filesystem::exists(ckptDir / "RUNNING_STATS.json"));
			TEST_CHECK(std::filesystem::exists(ckptDir / "POLICY.lt"));
		}

		{
			// Sequential Learner in the same process must reset g_signalStopRequested and run full maxIterations=2
			GGL::Learner learner2(envCreateFunc, makeConfig(2));
			TEST_CHECK(learner2.totalTimesteps == savedSteps);
			TEST_CHECK(learner2.totalIterations == 1);
			learner2.Start();
			TEST_CHECK(learner2.totalIterations == 3);
			TEST_CHECK(learner2.totalTimesteps > savedSteps);
			TEST_CHECK(evalCalls.load(std::memory_order_relaxed) == 2);
		}

		return 0;
	}

	int TestHalfPrecisionCpuFallbackSafety() {
		if (RocketSim::GetStage() != RocketSimStage::INITIALIZED)
			RocketSim::Init("collision_meshes", true);

		TempDirGuard guard(std::filesystem::temp_directory_path() / "carnage_gigalearn_amp_cpu_fallback_test");
		const auto& tempDir = guard.path;

		auto envCreateFunc = [](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult result = {};
			result.arena = Arena::Create(GameMode::SOCCAR);
			result.arena->AddCar(Team::BLUE);
			result.arena->AddCar(Team::ORANGE);
			result.actionParser = new RLGC::CarnageAction();
			result.obsBuilder = new RLGC::DefaultObsPadded(3);
			result.stateSetter = new RLGC::KickoffState();
			result.terminalConditions = {
				new RLGC::NoTouchCondition(10),
				new RLGC::GoalScoreCondition()
			};
			result.rewards = {
				{ new RLGC::TouchBallReward(), 1.0f }
			};
			return result;
		};

		GGL::LearnerConfig cfg = {};
		cfg.deviceType = GGL::LearnerDeviceType::CPU;
		cfg.renderMode = false;
		cfg.tickSkip = 8;
		cfg.actionDelay = 7;
		cfg.numGames = 2;
		cfg.checkpointFolder = tempDir;
		cfg.checkpointsToKeep = 2;
		cfg.tsPerSave = 100000;
		cfg.tsPerVersion = 100000;
		cfg.maxIterations = 1;
		cfg.randomSeed = 77;
		cfg.standardizeReturns = true;
		cfg.addRewardsToMetrics = false;
		cfg.sendMetrics = false;
		cfg.savePolicyVersions = false;
		cfg.skillTracker.enabled = false;
		cfg.ppo.useHalfPrecision = true;
		cfg.ppo.tsPerItr = 64;
		cfg.ppo.batchSize = 64;
		cfg.ppo.miniBatchSize = 64;
		cfg.ppo.epochs = 1;
		cfg.ppo.policyLR = 1.5e-4f;
		cfg.ppo.criticLR = 2.0e-4f;
		cfg.ppo.sharedHead = {};
		cfg.ppo.policy.layerSizes = { 64, 64 };
		cfg.ppo.critic.layerSizes = { 64, 64 };
		cfg.ppo.policy.addLayerNorm = true;
		cfg.ppo.critic.addLayerNorm = true;
		cfg.ppo.policy.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.critic.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.policy.optimType = GGL::ModelOptimType::ADAM;
		cfg.ppo.critic.optimType = GGL::ModelOptimType::ADAM;

		GGL::Learner learner(envCreateFunc, cfg);
		learner.Start();
		TEST_CHECK(learner.totalIterations == 1);
		TEST_CHECK(learner.totalTimesteps >= 64);
		TEST_CHECK(!at::autocast::is_autocast_enabled(at::kCUDA));
		TEST_CHECK(!at::autocast::is_autocast_enabled(at::kCPU));
		return 0;
	}

	int TestSelfPlay1v1SkillEval() {
		if (RocketSim::GetStage() != RocketSimStage::INITIALIZED)
			RocketSim::Init("collision_meshes", true);

		TempDirGuard tempGuard(std::filesystem::temp_directory_path() / "carnage_selfplay_elo_test");
		const auto& tempDir = tempGuard.path;

		auto envCreateFunc = [](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult result = {};
			result.arena = Arena::Create(GameMode::SOCCAR);
			result.arena->AddCar(Team::BLUE);
			result.arena->AddCar(Team::ORANGE);
			result.actionParser = new RLGC::CarnageAction();
			result.obsBuilder = new RLGC::DefaultObsPadded(3);
			result.stateSetter = new RLGC::KickoffState();
			result.terminalConditions = {
				new RLGC::NoTouchCondition(10),
				new RLGC::GoalScoreCondition()
			};
			result.rewards = {
				{ new RLGC::TouchBallReward(), 1.0f }
			};
			return result;
		};

		GGL::LearnerConfig cfg = {};
		cfg.deviceType = GGL::LearnerDeviceType::CPU;
		cfg.renderMode = false;
		cfg.tickSkip = 8;
		cfg.actionDelay = 7;
		cfg.numGames = 2;
		cfg.checkpointFolder = tempDir;
		cfg.checkpointsToKeep = 2;
		cfg.tsPerSave = 100000;
		cfg.tsPerVersion = 1;
		cfg.maxOldVersions = 4;
		cfg.maxIterations = 2;
		cfg.randomSeed = 99;
		cfg.standardizeReturns = true;
		cfg.addRewardsToMetrics = false;
		cfg.sendMetrics = false;
		cfg.savePolicyVersions = true;
		cfg.skillTracker.enabled = true;
		cfg.skillTracker.num1v1Arenas = 2;
		cfg.skillTracker.num2v2Arenas = 2;
		cfg.skillTracker.numArenas = 4;
		cfg.skillTracker.simTime = 1.0f;
		cfg.skillTracker.maxSimTime = 1.0f;
		cfg.skillTracker.updateInterval = 1;
		cfg.skillTracker.initialRating = 450.f;
		cfg.skillTracker.ratingInc = 16.f;
		cfg.ppo.tsPerItr = 64;
		cfg.ppo.batchSize = 64;
		cfg.ppo.miniBatchSize = 64;
		cfg.ppo.epochs = 1;
		cfg.ppo.policyLR = 1.5e-4f;
		cfg.ppo.criticLR = 2.0e-4f;
		cfg.ppo.sharedHead = {};
		cfg.ppo.policy.layerSizes = { 64, 64 };
		cfg.ppo.critic.layerSizes = { 64, 64 };
		cfg.ppo.policy.addLayerNorm = true;
		cfg.ppo.critic.addLayerNorm = true;
		cfg.ppo.policy.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.critic.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.policy.optimType = GGL::ModelOptimType::ADAM;
		cfg.ppo.critic.optimType = GGL::ModelOptimType::ADAM;

		{
			GGL::Learner learner(envCreateFunc, cfg);
			learner.Start();
			TEST_CHECK(learner.totalIterations == 2);
		}

		const auto eloCsv = tempDir / "elo_history.csv";
		TEST_CHECK(std::filesystem::exists(eloCsv));
		std::ifstream fin(eloCsv);
		TEST_CHECK(fin.good());
		int lineCount = 0;
		bool saw1v1 = false;
		bool saw2v2 = false;
		bool sawLegacyElo = false;
		std::string line;
		while (std::getline(fin, line)) {
			if (!line.empty()) {
				lineCount++;
				if (line.find(",1v1,") != std::string::npos)
					saw1v1 = true;
				if (line.find(",2v2,") != std::string::npos)
					saw2v2 = true;
				if (line.find(",ELO,") != std::string::npos || line.find(",SelfPlay_") != std::string::npos)
					sawLegacyElo = true;
			}
		}
		TEST_CHECK(lineCount >= 3);
		TEST_CHECK(saw1v1);
		TEST_CHECK(saw2v2);
		TEST_CHECK(!sawLegacyElo);
		return 0;
	}

	int TestLogRatioClampExactZeroGrad() {
		constexpr int64_t A = 16;
		std::vector<float> logits(A, 0.0f);
		std::vector<uint8_t> mask(A, 1);
		std::vector<int64_t> act = { 3 };
		std::vector<float> adv = { 1.0f };
		std::vector<float> dLogits(A, 1.0f);

		// rawLogRatio = log(1/16) - (-30) = +27.2 > 20 -> clamped, grad MUST be exact 0.
		std::vector<float> oldLpHigh = { -30.0f };
		double ent = 0.0, pol = 0.0, kl = 0.0, clip = 0.0;
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), mask.data(), act.data(), oldLpHigh.data(), adv.data(),
			1, A, 1.0f, 1.0f, /*entScale=*/0.0f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/false,
			dLogits.data(), ent, pol, kl, clip
		);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);

		// rawLogRatio = log(1/16) - (+25) = -27.7 < -20 -> clamped, grad MUST be exact 0.
		std::vector<float> oldLpLow = { 25.0f };
		std::vector<float> advNeg = { -1.0f };
		std::fill(dLogits.begin(), dLogits.end(), 1.0f);
		GGL::CPUKernels::ComputePolicyTileLossAndGrad(
			logits.data(), mask.data(), act.data(), oldLpLow.data(), advNeg.data(),
			1, A, 1.0f, 1.0f, /*entScale=*/0.0f, 0.8f, 1.2f, 0.2f, /*maskEntropy=*/false,
			dLogits.data(), ent, pol, kl, clip
		);
		for (float g : dLogits)
			TEST_CHECK(g == 0.0f);
		return 0;
	}

	int TestWelfordIncrementBatchStatsParity() {
		GGL::WelfordStat seqStat;
		GGL::WelfordStat batchStat;
		std::vector<float> a = { -3.5f, 0.2f, 1.7f, 4.4f, 8.9f, -1.1f };
		std::vector<float> b = { 10.0f, -2.5f, 0.0f, 3.3f, 5.5f };

		seqStat.Increment(a.data(), a.size());
		seqStat.Increment(b.data(), b.size());

		// Merge batch a, then batch b via Chan stats
		auto computeStats = [](const std::vector<float>& vals, double& mean, double& m2) {
			mean = 0.0;
			m2 = 0.0;
			double c = 0.0;
			for (float x : vals) {
				c += 1.0;
				const double d = (double)x - mean;
				mean += d / c;
				m2 += d * ((double)x - mean);
			}
		};
		double mA = 0.0, m2A = 0.0, mB = 0.0, m2B = 0.0;
		computeStats(a, mA, m2A);
		computeStats(b, mB, m2B);
		batchStat.IncrementBatchStats((int64_t)a.size(), mA, m2A);
		batchStat.IncrementBatchStats((int64_t)b.size(), mB, m2B);

		TEST_CHECK(batchStat.count == seqStat.count);
		TEST_CHECK(std::abs(batchStat.GetMean() - seqStat.GetMean()) < 1e-10);
		TEST_CHECK(std::abs(batchStat.GetSTD() - seqStat.GetSTD()) < 1e-10);

		GGL::WelfordStat coldStat;
		TEST_CHECK(coldStat.GetSTD(1e-2) >= 1e-2);
		return 0;
	}

	int TestCPUKernelsGemmLoopSwapAndFusedAdamScale() {
		constexpr int B = 9, K = 35, M = 37;
		std::vector<float> W((size_t)M * K), bias(M), x((size_t)B * K), dOut((size_t)B * M);
		for (size_t i = 0; i < W.size(); i++) W[i] = std::sin((float)i * 0.13f) * 0.25f;
		for (size_t i = 0; i < bias.size(); i++) bias[i] = std::cos((float)i * 0.29f) * 0.1f;
		for (size_t i = 0; i < x.size(); i++) x[i] = std::sin((float)i * 0.07f);
		for (size_t i = 0; i < dOut.size(); i++) dOut[i] = std::cos((float)i * 0.11f);

		GGL::CPUKernels::TrainLayerView lv;
		lv.inDim = K;
		lv.outDim = M;
		lv.hasBias = true;
		lv.weightOrig = W.data();
		lv.bias = bias.data();
		lv.SyncWeightsFromTorch();

		std::vector<float> y((size_t)B * M, 0.0f);
		GGL::CPUKernels::ForwardLinearRawAVX2(x.data(), B, lv, y.data());
		for (int b = 0; b < B; b++) {
			for (int m = 0; m < M; m++) {
				float ref = bias[m];
				for (int k = 0; k < K; k++)
					ref += x[(size_t)b * K + k] * W[(size_t)m * K + k];
				TEST_CHECK(std::abs(y[(size_t)b * M + m] - ref) < 1e-4f);
			}
		}

		std::vector<float> dx((size_t)B * K, 0.0f);
		GGL::CPUKernels::BackwardInputLinearAVX2(dOut.data(), W.data(), B, K, M, dx.data());
		for (int b = 0; b < B; b++) {
			for (int k = 0; k < K; k++) {
				float ref = 0.0f;
				for (int m = 0; m < M; m++)
					ref += dOut[(size_t)b * M + m] * W[(size_t)m * K + k];
				TEST_CHECK(std::abs(dx[(size_t)b * K + k] - ref) < 1e-4f);
			}
		}

		constexpr int64_t N = 25;
		std::vector<float> p1(N, 0.5f), p2(N, 0.5f), g1(N), g2(N), m1(N, 0.0f), m2(N, 0.0f), v1(N, 0.0f), v2(N, 0.0f);
		for (int64_t i = 0; i < N; i++) {
			g1[i] = std::sin((float)i * 0.3f) * 2.0f;
			g2[i] = g1[i] * 0.25f;
		}
		GGL::CPUKernels::FusedAdamStepCPU(p1.data(), g1.data(), m1.data(), v1.data(), N, 1e-3f, 0.9f, 0.999f, 1e-5f, 0.0f, false, 1.0, 0.25f);
		GGL::CPUKernels::FusedAdamStepCPU(p2.data(), g2.data(), m2.data(), v2.data(), N, 1e-3f, 0.9f, 0.999f, 1e-5f, 0.0f, false, 1.0, 1.0f);
		for (int64_t i = 0; i < N; i++) {
			TEST_CHECK(std::abs(p1[i] - p2[i]) < 1e-6f);
			TEST_CHECK(std::abs(m1[i] - m2[i]) < 1e-6f);
			TEST_CHECK(std::abs(v1[i] - v2[i]) < 1e-6f);
		}
		return 0;
	}

	int TestAnchoredMleEloAndStratifiedSelection() {
		// Stratified anchor selection: 0, 1, 2, 4, 10 versions (maxAnchors=4).
		TEST_CHECK(GGL::SelectStratifiedAnchorIndices(0, 4).empty());
		auto i1 = GGL::SelectStratifiedAnchorIndices(1, 4);
		TEST_CHECK(i1.size() == 1 && i1[0] == 0);
		auto i2 = GGL::SelectStratifiedAnchorIndices(2, 4);
		TEST_CHECK(i2.size() == 2 && i2[0] == 0 && i2[1] == 1);
		auto i4 = GGL::SelectStratifiedAnchorIndices(4, 4);
		TEST_CHECK(i4.size() == 4 && i4[0] == 0 && i4[1] == 1 && i4[2] == 2 && i4[3] == 3);
		auto i10 = GGL::SelectStratifiedAnchorIndices(10, 4);
		TEST_CHECK(i10.size() == 4 && i10[0] == 0 && i10[1] == 3 && i10[2] == 6 && i10[3] == 9);

		// Empty matches -> keeps prevRating.
		TEST_CHECK(std::abs(GGL::SolveAnchoredMleElo({}, 450.f) - 450.f) < 1e-4f);

		// Order independence & exact 50/50 vs 500 anchor -> ~500.
		std::vector<GGL::AnchorMatchSample> orderA = {
			{ 500.f, 1.f }, { 500.f, 1.f }, { 500.f, 0.f }, { 500.f, 0.f }
		};
		std::vector<GGL::AnchorMatchSample> orderB = {
			{ 500.f, 0.f }, { 500.f, 1.f }, { 500.f, 0.f }, { 500.f, 1.f }
		};
		const float rA = GGL::SolveAnchoredMleElo(orderA, 500.f);
		const float rB = GGL::SolveAnchoredMleElo(orderB, 500.f);
		TEST_CHECK(std::abs(rA - 500.f) < 1e-2f);
		TEST_CHECK(std::abs(rA - rB) < 1e-4f);

		// 75% win rate vs 600 -> rating well above 600 (~+190 Elo minus tiny prior).
		std::vector<GGL::AnchorMatchSample> win75;
		for (int i = 0; i < 30; i++) win75.push_back({ 600.f, 1.f });
		for (int i = 0; i < 10; i++) win75.push_back({ 600.f, 0.f });
		const float r75 = GGL::SolveAnchoredMleElo(win75, 600.f);
		TEST_CHECK(r75 > 730.f && r75 < 820.f);

		// All wins vs 450 -> finite, clamped <= 1050 (450 + 600).
		std::vector<GGL::AnchorMatchSample> sweep;
		for (int i = 0; i < 20; i++) sweep.push_back({ 450.f, 1.f });
		const float rSweep = GGL::SolveAnchoredMleElo(sweep, 450.f);
		TEST_CHECK(std::isfinite(rSweep) && rSweep > 600.f && rSweep <= 1050.f);
		return 0;
	}

	int TestLearnerUpgradedConfigAndEntropyStep() {
		if (RocketSim::GetStage() != RocketSimStage::INITIALIZED)
			RocketSim::Init("collision_meshes", true);

		TempDirGuard tempGuard(std::filesystem::temp_directory_path() / "carnage_ggl_upgrades_test");
		const auto& tempDir = tempGuard.path;

		auto envCreateFunc = [](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult result = {};
			result.arena = Arena::Create(GameMode::SOCCAR);
			result.arena->AddCar(Team::BLUE);
			result.arena->AddCar(Team::ORANGE);
			result.actionParser = new RLGC::CarnageAction();
			result.obsBuilder = new RLGC::DefaultObsPadded(3);
			result.stateSetter = new RLGC::KickoffState();
			result.terminalConditions = {
				new RLGC::NoTouchCondition(10)
			};
			result.rewards = {
				{ new RLGC::TouchBallReward(), 1.0f }
			};
			return result;
		};

		GGL::LearnerConfig cfg = {};
		cfg.deviceType = GGL::LearnerDeviceType::CPU;
		cfg.renderMode = false;
		cfg.tickSkip = 8;
		cfg.actionDelay = 7;
		cfg.numGames = 2;
		cfg.checkpointFolder = tempDir;
		cfg.checkpointsToKeep = 2;
		cfg.tsPerSave = 100000;
		cfg.tsPerVersion = 100000;
		cfg.maxIterations = 2;
		cfg.randomSeed = 314;
		cfg.standardizeReturns = true;
		cfg.addRewardsToMetrics = false;
		cfg.sendMetrics = false;
		cfg.savePolicyVersions = false;
		cfg.skillTracker.enabled = false;
		cfg.ppo.tsPerItr = 64;
		cfg.ppo.batchSize = 64;
		cfg.ppo.miniBatchSize = 64;
		cfg.ppo.epochs = 2;
		cfg.ppo.policyLR = 1.5e-4f;
		cfg.ppo.criticLR = 2.0e-4f;
		cfg.ppo.entropyScale = 0.025f;
		cfg.ppo.minReturnSTD = 1e-2f;
		cfg.ppo.popArtCriticRescale = true;
		cfg.ppo.useOrthogonalInit = true;
		cfg.ppo.maxGradNorm = 0.5f;
		cfg.ppo.targetKL = 0.02f;
		cfg.ppo.vfCoef = 0.5f;
		cfg.ppo.criticHuberDelta = 1.0f;
		cfg.ppo.sharedHead = {};
		cfg.ppo.policy.layerSizes = { 64, 64 };
		cfg.ppo.critic.layerSizes = { 64, 64 };
		cfg.ppo.policy.adamEps = 1e-5f;
		cfg.ppo.critic.adamEps = 1e-5f;
		cfg.ppo.policy.addLayerNorm = true;
		cfg.ppo.critic.addLayerNorm = true;
		cfg.ppo.policy.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.critic.activationType = GGL::ModelActivationType::RELU;
		cfg.ppo.policy.optimType = GGL::ModelOptimType::ADAM;
		cfg.ppo.critic.optimType = GGL::ModelOptimType::ADAM;

		GGL::Learner learner(envCreateFunc, cfg);
		// Fine-grained SetEntropyScale must NOT drop steps < 5e-4
		learner.SetEntropyScale(0.0249f);
		TEST_CHECK(std::abs(learner.config.ppo.entropyScale - 0.0249f) < 1e-7f);

		// End-to-end 2-iteration training run exercising OrthogonalInit, PopArt-lite, Chan returnStat,
		// Huber critic loss, vfCoef, targetKL early stopping, overwrite grad commit, and fused Adam clipCoef.
		learner.Start();
		TEST_CHECK(learner.totalIterations == 2);
		TEST_CHECK(learner.totalTimesteps >= 128);
		TEST_CHECK(learner.returnStat != nullptr);
		TEST_CHECK(learner.returnStat->count >= 128);
		TEST_CHECK(std::isfinite(learner.returnStat->GetSTD(cfg.ppo.minReturnSTD)));
		return 0;
	}
}

int main() {
	if (TestObsAndActionParity() != 0)
		return 1;
	if (TestCPUKernelsZeroMaskUniformity() != 0)
		return 1;
	if (TestWelfordAndLogRatioGuards() != 0)
		return 1;
	if (TestLearnerLifecycleAndCheckpointRoundTrip() != 0)
		return 1;
	if (TestSignalStopAndSequentialLearners() != 0)
		return 1;
	if (TestHalfPrecisionCpuFallbackSafety() != 0)
		return 1;
	if (TestSelfPlay1v1SkillEval() != 0)
		return 1;
	if (TestLogRatioClampExactZeroGrad() != 0)
		return 1;
	if (TestWelfordIncrementBatchStatsParity() != 0)
		return 1;
	if (TestCPUKernelsGemmLoopSwapAndFusedAdamScale() != 0)
		return 1;
	if (TestAnchoredMleEloAndStratifiedSelection() != 0)
		return 1;
	if (TestLearnerUpgradedConfigAndEntropyStep() != 0)
		return 1;
	std::cout << "CarnageGigaLearnCpuTests: ALL PASSED\n";
	return 0;
}
