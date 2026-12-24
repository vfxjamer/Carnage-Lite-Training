#include "CarnageRewards.h"
#include "CarnageStateSetters.h"
#include "RewardEpisodeMetrics.h"

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/StateSetters/CombinedState.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>

#define CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

int main() {
	auto ctx = std::make_shared<RLGC::KickoffOnlyContext>();
	RLGC::KickoffOnlyTerminalCondition cond(ctx);
	RLGC::KickoffOnlyGoalReward reward(ctx, -0.8f);

	RLGC::GameState state;
	RLGC::Player blue{}, orange{};
	blue.carId = 1;
	blue.team = Team::BLUE;
	blue.ballTouchedStep = false;
	orange.carId = 2;
	orange.team = Team::ORANGE;
	orange.ballTouchedStep = false;
	state.players = { blue, orange };

	// Inactive episodes (SSL replays, AerialShotState, RandomState) must never trigger.
	state.ball.pos = Vec(0.f, 500.f, RLGC::CommonValues::BALL_RADIUS);
	state.ball.vel = Vec(0.f, 1000.f, 0.f);
	state.lastTickCount = 200;
	CHECK(!cond.IsTerminal(state));
	CHECK(!cond.IsTruncation());
	CHECK(std::abs(reward.GetReward(blue, state, false)) < 1e-6f);
	CHECK(std::abs(reward.GetReward(orange, state, false)) < 1e-6f);

	// Active kickoff waiting during kickoff pause (velSq <= 1, no touch).
	ctx->Reset();
	ctx->active = true;
	state.ball.pos = Vec(0.f, 0.f, RLGC::CommonValues::BALL_RADIUS);
	state.ball.vel = Vec(0.f, 0.f, 0.f);
	state.lastTickCount = 8;
	CHECK(!cond.IsTerminal(state));
	CHECK(!ctx->started);

	// First ball touch starts the 60-tick timer.
	state.players[0].ballTouchedStep = true;
	state.lastTickCount = 16;
	CHECK(!cond.IsTerminal(state));
	CHECK(ctx->started);
	CHECK(ctx->startTick == 16);

	// Before 60 ticks elapsed (dt = 56 < 60), even far into opponent half stays non-terminal.
	state.players[0].ballTouchedStep = false;
	state.ball.pos.y = RLGC::CommonValues::BALL_RADIUS + 200.f;
	state.ball.vel = Vec(0.f, 500.f, 0.f);
	state.lastTickCount = 72;
	CHECK(!cond.IsTerminal(state));
	CHECK(std::abs(reward.GetReward(blue, state, false)) < 1e-6f);

	// Past 60 ticks, but |ball.y| < BALL_RADIUS + 1.0f stays non-terminal.
	state.ball.pos.y = RLGC::CommonValues::BALL_RADIUS + 0.5f;
	state.lastTickCount = 80;
	CHECK(!cond.IsTerminal(state));
	CHECK(std::abs(reward.GetReward(blue, state, false)) < 1e-6f);

	// Past 60 ticks AND ball.y >= BALL_RADIUS + 1.0f -> Blue wins (+1.0 / -0.8), NORMAL termination.
	state.ball.pos.y = RLGC::CommonValues::BALL_RADIUS + 1.0f;
	CHECK(cond.IsTerminal(state));
	CHECK(!cond.IsTruncation());
	CHECK(ctx->triggered);
	CHECK(ctx->handled);
	CHECK(ctx->winner == Team::BLUE);
	CHECK(std::abs(reward.GetReward(blue, state, true) - 1.f) < 1e-6f);
	CHECK(std::abs(reward.GetReward(orange, state, true) - (-0.8f)) < 1e-6f);

	// Orange half win (ball.y <= -(BALL_RADIUS + 1.0f)) awards +1.0 to Orange, -0.8 to Blue.
	ctx->Reset();
	ctx->active = true;
	state.ball.vel = Vec(0.f, -500.f, 0.f);
	state.lastTickCount = 100;
	CHECK(!cond.IsTerminal(state));
	state.ball.pos.y = -(RLGC::CommonValues::BALL_RADIUS + 10.f);
	state.lastTickCount = 160;
	CHECK(cond.IsTerminal(state));
	CHECK(ctx->winner == Team::ORANGE);
	CHECK(std::abs(reward.GetReward(orange, state, true) - 1.f) < 1e-6f);
	CHECK(std::abs(reward.GetReward(blue, state, true) - (-0.8f)) < 1e-6f);

	// Real goal before kickoff window ends yields cleanly to GoalScoreCondition + GoalReward.
	ctx->Reset();
	ctx->active = true;
	state.goalScored = true;
	CHECK(!cond.IsTerminal(state));
	CHECK(ctx->handled);
	CHECK(!ctx->triggered);
	CHECK(std::abs(reward.GetReward(blue, state, true)) < 1e-6f);

	// Arena state-setter dispatch check (KickoffOnlyState + KickoffOnlyDispatchSetter).
	const auto meshesPath = std::filesystem::path(__FILE__).parent_path().parent_path() / "collision_meshes";
	RocketSim::Init(meshesPath, true);
	Arena* arena = Arena::Create(GameMode::SOCCAR);
	arena->AddCar(Team::BLUE);
	arena->AddCar(Team::ORANGE);

	RLGC::KickoffOnlyDispatchSetter dispatch(
		new RLGC::CombinedState({
			{ new RLGC::KickoffOnlyState(ctx), 50.f },
			{ new RLGC::AerialShotState(), 50.f }
		}),
		ctx
	);

	int kickoffCount = 0;
	int otherCount = 0;
	for (int i = 0; i < 64; ++i) {
		ctx->started = true;
		ctx->triggered = true;
		ctx->handled = true;
		dispatch.ResetArena(arena);
		CHECK(!ctx->started);
		CHECK(!ctx->triggered);
		CHECK(!ctx->handled);
		if (ctx->active) {
			kickoffCount++;
			CHECK(arena->ball->GetState().pos.Length2D() < 1e-2f);
		} else {
			otherCount++;
		}
	}
	CHECK(kickoffCount > 0 && otherCount > 0);
	delete arena;

	// Weighted goal reward + EpisodeRewardStats check (130.f goalWeight -> +130 / -104).
	const float goalWeight = 130.f;
	ctx->Reset();
	ctx->active = true;
	state.goalScored = false;
	state.ball.vel = Vec(0.f, 500.f, 0.f);
	state.lastTickCount = 200;
	CHECK(!cond.IsTerminal(state));
	state.ball.pos.y = RLGC::CommonValues::BALL_RADIUS + 5.f;
	state.lastTickCount = 260;
	CHECK(cond.IsTerminal(state));
	auto stepRewards = reward.GetAllRewards(state, true);
	CHECK(stepRewards.size() == 2);
	const float blueWeighted = stepRewards[0] * goalWeight;
	const float orangeWeighted = stepRewards[1] * goalWeight;
	CHECK(std::abs(blueWeighted - 130.f) < 1e-4f);
	CHECK(std::abs(orangeWeighted - (-104.f)) < 1e-4f);

	Carnage::Metrics::EpisodeRewardStats episodeStats;
	Carnage::Metrics::SetEpisodeTeamPlayerCounts(episodeStats, { 1, 1 });
	Carnage::Metrics::RecordPlayerReward(episodeStats, 0, blueWeighted, blueWeighted != 0.f);
	Carnage::Metrics::RecordPlayerReward(episodeStats, 1, orangeWeighted, orangeWeighted != 0.f);
	CHECK(std::abs(episodeStats.teams[0].EpisodeTotalPerPlayer() - 130.0) < 1e-4);
	CHECK(std::abs(episodeStats.teams[1].EpisodeTotalPerPlayer() - (-104.0)) < 1e-4);

	// 120Hz render stepping parity test: StepFirstHalfForRender + StepSecondHalfForRender must
	// match StepFirstHalf + StepSecondHalf physics, terminals, and rewards while emitting 8 1/120s ticks per step.
	struct SeededKickoffSetter : public RLGC::StateSetter {
		std::shared_ptr<RLGC::KickoffOnlyContext> ctx;
		int seed;
		SeededKickoffSetter(std::shared_ptr<RLGC::KickoffOnlyContext> ctx, int seed)
			: ctx(std::move(ctx)), seed(seed) {}
		void ResetArena(Arena* arena) override {
			if (ctx)
				ctx->Reset();
			arena->ResetToRandomKickoff(seed);
			// Ensure deterministic head-on kickoff so full-throttle forward hits the ball reliably.
			for (Car* car : arena->_carsVec) {
				CarState cs = car->GetState();
				const float yPos = (car->team == Team::BLUE) ? -1500.f : 2100.f;
				cs.pos = Vec(0.f, yPos, RLConst::CAR_SPAWN_REST_Z);
				cs.vel = Vec(0.f, 0.f, 0.f);
				cs.rotMat = Angle((car->team == Team::BLUE) ? (M_PI * 0.5f) : (-M_PI * 0.5f), 0.f, 0.f).ToRotMat();
				car->SetState(cs);
			}
			if (ctx)
				ctx->active = true;
		}
	};

	auto makeTestEnv = [&](std::shared_ptr<RLGC::KickoffOnlyContext>& outCtx) {
		outCtx = std::make_shared<RLGC::KickoffOnlyContext>();
		RLGC::EnvSetConfig cfg = {};
		cfg.numArenas = 1;
		cfg.tickSkip = 8;
		cfg.actionDelay = 7;
		cfg.saveRewards = false;
		cfg.envCreateFn = [outCtx](int) -> RLGC::EnvCreateResult {
			RLGC::EnvCreateResult res = {};
			res.arena = Arena::Create(GameMode::SOCCAR);
			res.arena->AddCar(Team::BLUE);
			res.arena->AddCar(Team::ORANGE);
			res.actionParser = new RLGC::DefaultAction();
			res.obsBuilder = new RLGC::DefaultObs();
			res.stateSetter = new SeededKickoffSetter(outCtx, 42);
			res.terminalConditions = { new RLGC::KickoffOnlyTerminalCondition(outCtx) };
			res.rewards = { { new RLGC::KickoffOnlyGoalReward(outCtx, -0.8f), 130.f } };
			return res;
		};
		return std::make_unique<RLGC::EnvSet>(cfg);
	};

	std::shared_ptr<RLGC::KickoffOnlyContext> ctxStd, ctxRender;
	auto envStd = makeTestEnv(ctxStd);
	auto envRender = makeTestEnv(ctxRender);
	RLGC::GameState renderState = envRender->state.gameStates[0];
	renderState.prev = nullptr;

	// Action index 0 vs full-throttle forward+boost: pick action driving straight forward in DefaultAction.
	int forwardActionIdx = 0;
	auto* ap = envStd->actionParsers[0];
	for (int idx = 0; idx < ap->GetActionAmount(); idx++) {
		RLGC::Action act = ap->ParseAction(idx, envStd->state.gameStates[0].players[0], envStd->state.gameStates[0]);
		if (act.throttle > 0.5f && act.boost > 0.5f && act.jump == 0.f && std::abs(act.steer) < 1e-4f) {
			forwardActionIdx = idx;
			break;
		}
	}
	const std::vector<int> actions = { forwardActionIdx, forwardActionIdx };

	bool sawRenderTerminal = false;
	for (int step = 0; step < 30; step++) {
		if (envStd->state.terminals[0] != RLGC::TerminalType::NOT_TERMINAL) {
			envStd->Reset();
			envRender->Reset();
			renderState = envRender->state.gameStates[0];
			renderState.prev = nullptr;
		}

		envStd->StepFirstHalf(false);
		envStd->StepSecondHalf(actions, false);

		int tickFrames = 0;
		bool tickDtValid = true;
		auto onTick = [&](const RLGC::GameState& tickState) {
			tickFrames++;
			if (std::abs(tickState.deltaTime - (1.f / 120.f)) >= 1e-5f)
				tickDtValid = false;
		};
		envRender->StepFirstHalfForRender(0, renderState, onTick);
		envRender->StepSecondHalfForRender(0, actions, renderState, onTick);
		CHECK(tickDtValid);
		// StepFirstHalfForRender + StepSecondHalfForRender emit ticks 1..7; Learner::StartRender emits tick 8 with rewards.
		CHECK(tickFrames == 7);

		const auto& gsStd = envStd->state.gameStates[0];
		const auto& gsRnd = envRender->state.gameStates[0];
		CHECK((gsStd.ball.pos - gsRnd.ball.pos).Length() < 1e-4f);
		CHECK((gsStd.ball.vel - gsRnd.ball.vel).Length() < 1e-4f);
		CHECK(envStd->state.terminals[0] == envRender->state.terminals[0]);
		CHECK(std::abs(envStd->state.rewards[0] - envRender->state.rewards[0]) < 1e-4f);
		CHECK(std::abs(envStd->state.rewards[1] - envRender->state.rewards[1]) < 1e-4f);
		if (envRender->state.terminals[0] != RLGC::TerminalType::NOT_TERMINAL)
			sawRenderTerminal = true;
	}
	CHECK(Carnage::Training::GetPhaseRewardWeights(2).airTouch == 20.0f);
	CHECK(sawRenderTerminal);

	// Verify AirDribbleReward: 1st air touch pays 0, 2nd goalward air touch pays > 0, landing resets.
	{
		RLGC::AirDribbleReward airDribble;
		RLGC::GameState adState;
		RLGC::Player p{};
		p.carId = 1;
		p.index = 0;
		p.team = Team::BLUE;
		p.isOnGround = false;
		p.ballTouchedStep = true;
		adState.ball.pos = Vec(0.f, 0.f, 600.f);
		adState.ball.vel = Vec(0.f, 1150.f, 100.f);
		adState.lastTickCount = 10;
		CHECK(std::abs(airDribble.GetReward(p, adState, false)) < 1e-6f);
		adState.lastTickCount = 18;
		CHECK(airDribble.GetReward(p, adState, false) > 0.f);
		// Away from opponent goal pays 0.
		adState.ball.vel = Vec(0.f, -1150.f, 100.f);
		adState.lastTickCount = 26;
		CHECK(std::abs(airDribble.GetReward(p, adState, false)) < 1e-6f);
		// Landing resets touch count.
		p.isOnGround = true;
		p.ballTouchedStep = false;
		adState.lastTickCount = 34;
		airDribble.GetReward(p, adState, false);
		p.isOnGround = false;
		p.ballTouchedStep = true;
		adState.ball.vel = Vec(0.f, 1150.f, 100.f);
		adState.lastTickCount = 42;
		CHECK(std::abs(airDribble.GetReward(p, adState, false)) < 1e-6f);
	}

	// Verify KickoffSpeedReward: fires only at stationary center ball and only for closest teammate.
	{
		RLGC::KickoffSpeedReward koSpeed;
		RLGC::GameState koState;
		koState.ball.pos = Vec(0.f, 0.f, RLGC::CommonValues::BALL_RADIUS);
		koState.ball.vel = Vec(0.f, 0.f, 0.f);
		RLGC::Player closeBlue{}, farBlue{};
		closeBlue.carId = 1;
		closeBlue.team = Team::BLUE;
		closeBlue.pos = Vec(0.f, -2000.f, 17.f);
		closeBlue.vel = Vec(0.f, 1150.f, 0.f);
		farBlue.carId = 2;
		farBlue.team = Team::BLUE;
		farBlue.pos = Vec(0.f, -3500.f, 17.f);
		farBlue.vel = Vec(0.f, 1150.f, 0.f);
		koState.players = { closeBlue, farBlue };
		CHECK(koSpeed.GetReward(closeBlue, koState, false) > 0.f);
		CHECK(std::abs(koSpeed.GetReward(farBlue, koState, false)) < 1e-6f);
		koState.ball.vel = Vec(0.f, 100.f, 0.f);
		CHECK(std::abs(koSpeed.GetReward(closeBlue, koState, false)) < 1e-6f);
	}

	// Verify FlipResetReward rejects wall/ceiling-adjacent resets.
	{
		RLGC::FlipResetReward fr;
		RLGC::GameState frState;
		RLGC::Player prevP{}, curP{};
		prevP.carId = 1;
		prevP.isOnGround = false;
		prevP.hasJumped = true;
		prevP.hasDoubleJumped = true;
		curP = prevP;
		curP.prev = &prevP;
		curP.updateCounter = 1;
		curP.ballTouchedStep = true;
		curP.hasJumped = false;
		curP.hasDoubleJumped = false;
		frState.ball.pos = Vec(0.f, 0.f, 900.f);
		frState.ball.vel = Vec(0.f, 500.f, 0.f);
		CHECK(fr.GetReward(curP, frState, false) > 0.f);
		frState.ball.pos = Vec(RLGC::CommonValues::SIDE_WALL_X - 100.f, 0.f, 900.f);
		CHECK(std::abs(fr.GetReward(curP, frState, false)) < 1e-6f);
		frState.ball.pos = Vec(0.f, 0.f, RLGC::CommonValues::CEILING_Z - 100.f);
		CHECK(std::abs(fr.GetReward(curP, frState, false)) < 1e-6f);
	}

	// Verify JumpReward and FlipReward are strictly edge-triggered.
	{
		RLGC::JumpReward jumpRew;
		RLGC::FlipReward flipRew;
		RLGC::GameState gs;
		RLGC::Player prevP{}, curP{};

		// No prev -> 0
		CHECK(jumpRew.GetReward(curP, gs, false) == 0.f);
		CHECK(flipRew.GetReward(curP, gs, false) == 0.f);

		// Jump transition -> 1 once, then 0 while sustained
		curP = prevP;
		curP.prev = &prevP;
		curP.hasJumped = true;
		curP.isJumping = true;
		CHECK(jumpRew.GetReward(curP, gs, false) == 1.f);
		CHECK(flipRew.GetReward(curP, gs, false) == 0.f);

		prevP = curP;
		curP.prev = &prevP;
		CHECK(jumpRew.GetReward(curP, gs, false) == 0.f);

		// Flip transition -> 1 once, then 0 while sustained
		curP.hasFlipped = true;
		curP.isFlipping = true;
		CHECK(flipRew.GetReward(curP, gs, false) == 1.f);
		CHECK(jumpRew.GetReward(curP, gs, false) == 0.f);

		prevP = curP;
		curP.prev = &prevP;
		CHECK(flipRew.GetReward(curP, gs, false) == 0.f);

		// Demoed guard -> 0
		prevP.hasJumped = false;
		prevP.hasFlipped = false;
		curP.isDemoed = true;
		CHECK(jumpRew.GetReward(curP, gs, false) == 0.f);
		CHECK(flipRew.GetReward(curP, gs, false) == 0.f);
	}

	return 0;
}
