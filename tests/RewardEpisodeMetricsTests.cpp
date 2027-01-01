#include "CarnageRewards.h"
#include "RewardEpisodeMetrics.h"
#include "TrainingSchedule.h"

#include <RLGymCPP/Rewards/ZeroSumReward.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

namespace {
	struct CsvRow {
		std::uint64_t totalTimesteps = 0;
		std::string mode;
		int phase = 0;
		std::string team;
		std::string reward;
		double meanPerPlayerStep = 0;
		double episodeTotalPerPlayer = 0;
		double firePercent = 0;
		double sharePercent = 0;
	};

	std::vector<std::string> ReadLines(const std::filesystem::path& path) {
		std::ifstream input(path);
		std::vector<std::string> lines;
		std::string line;
		while (std::getline(input, line)) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			lines.push_back(line);
		}
		return lines;
	}

	CsvRow ParseCsvRow(const std::string& line) {
		std::stringstream stream(line);
		std::string field;
		std::vector<std::string> fields;
		while (std::getline(stream, field, ','))
			fields.push_back(field);

		CsvRow row;
		if (fields.size() != 9)
			return row;
		row.totalTimesteps = std::stoull(fields[0]);
		row.mode = fields[1];
		row.phase = std::stoi(fields[2]);
		row.team = fields[3];
		row.reward = fields[4];
		row.meanPerPlayerStep = std::stod(fields[5]);
		row.episodeTotalPerPlayer = std::stod(fields[6]);
		row.firePercent = std::stod(fields[7]);
		row.sharePercent = std::stod(fields[8]);
		return row;
	}

	const CsvRow* FindCsvRow(
		const std::vector<CsvRow>& rows,
		std::uint64_t timesteps,
		const std::string& reward,
		const std::string& team
	) {
		for (const auto& row : rows) {
			if (row.totalTimesteps == timesteps && row.reward == reward && row.team == team)
				return &row;
		}
		return nullptr;
	}
}

int main() {
	using namespace Carnage::Metrics;

	EpisodeRewardStats episode;
	RecordPlayerReward(episode, 0, 2.5, true);
	RecordPlayerReward(episode, 0, 1.5, true);
	RecordPlayerReward(episode, 1, -2.5, true);
	RecordPlayerReward(episode, 1, -1.5, true);
	SetEpisodeTeamPlayerCounts(episode, { 2, 2 });

	const auto& blue = episode.teams[0];
	const auto& orange = episode.teams[1];
	CHECK(std::abs(blue.MeanPerPlayerStep() - 2.0) < 1e-9);
	CHECK(std::abs(orange.MeanPerPlayerStep() + 2.0) < 1e-9);
	CHECK(std::abs(blue.EpisodeTotalPerPlayer() - 2.0) < 1e-9);
	CHECK(std::abs(orange.EpisodeTotalPerPlayer() + 2.0) < 1e-9);
	CHECK(std::abs(blue.weightedAbsoluteTotal - orange.weightedAbsoluteTotal) < 1e-9);

	RewardIntervalAccumulator interval;
	EpisodeRewardStats firstEpisode;
	RecordPlayerReward(firstEpisode, 0, 2.0, true);
	RecordPlayerReward(firstEpisode, 0, 0.0, false);
	RecordPlayerReward(firstEpisode, 1, -1.0, true);
	SetEpisodeTeamPlayerCounts(firstEpisode, { 2, 1 });
	EpisodeRewardStats secondEpisode;
	RecordPlayerReward(secondEpisode, 0, 0.0, false);
	RecordPlayerReward(secondEpisode, 0, 2.0, true);
	RecordPlayerReward(secondEpisode, 1, -3.0, true);
	SetEpisodeTeamPlayerCounts(secondEpisode, { 2, 1 });
	interval.AddEpisode("TouchBall", firstEpisode);
	interval.AddEpisode("SpeedTowardBall", firstEpisode);
	interval.AddEpisode("TouchBall", secondEpisode);
	interval.AddEpisode("SpeedTowardBall", secondEpisode);

	const auto* touchBlue = interval.Find("TouchBall", 0);
	CHECK(touchBlue != nullptr);
	CHECK(touchBlue->episodeCount == 2);
	CHECK(touchBlue->sampleCount == 4);
	CHECK(touchBlue->firedCount == 2);
	CHECK(std::abs(touchBlue->MeanPerPlayerStep() - 1.0) < 1e-9);
	CHECK(std::abs(touchBlue->EpisodeTotalPerPlayer() - 1.0) < 1e-9);
	CHECK(std::abs(touchBlue->FirePercent() - 50.0) < 1e-9);
	CHECK(std::abs(touchBlue->weightedTotal - 4.0) < 1e-9);
	CHECK(touchBlue->playerCount == 4);

	for (int teamIndex = 0; teamIndex < 2; teamIndex++) {
		double shareTotal = 0;
		for (const auto& entry : interval.Entries())
			if (entry.teamIndex == teamIndex)
				shareTotal += interval.SharePercent(entry);
		CHECK(std::abs(shareTotal - 100.0) < 1e-9);
	}

	interval.Reset();
	CHECK(interval.Entries().empty());

	CHECK(Carnage::Training::CrossedCheckpoint(4'999'999, 5'000'000, 5'000'000));
	CHECK(!Carnage::Training::CrossedCheckpoint(5'000'000, 5'000'001, 5'000'000));
	CHECK(Carnage::Training::CrossedCheckpoint(5'000'001, 10'000'000, 5'000'000));

	// Verify CSV summary rows are written at each 5M step boundary and BoostPickup > 0 on boost pickups.
	const std::filesystem::path testDir = std::filesystem::temp_directory_path() / "carnage_reward_metrics_test";
	std::filesystem::remove_all(testDir);
	const std::filesystem::path csvPath = testDir / "reward_episode_metrics.csv";

	{
		RewardIntervalAccumulator summaryAcc;
		RLGC::EpisodeMetricReward boostMetric("BoostPickup", new RLGC::PickupBoostReward(), 1.0f);

		auto runBoostEpisode = [&](bool bluePicksBoost, bool orangePicksBoost) {
			RLGC::GameState initial;
			boostMetric.Reset(initial);

			RLGC::Player prevBlue;
			prevBlue.team = Team::BLUE;
			prevBlue.boost = 33.f;
			RLGC::Player prevOrange;
			prevOrange.team = Team::ORANGE;
			prevOrange.boost = 33.f;

			RLGC::GameState step1;
			step1.players.push_back(prevBlue);
			step1.players.push_back(prevOrange);
			boostMetric.PreStep(step1);
			boostMetric.GetAllRewards(step1, false);

			RLGC::Player curBlue = prevBlue;
			curBlue.prev = &prevBlue;
			curBlue.boost = bluePicksBoost ? 100.f : 33.f;

			RLGC::Player curOrange = prevOrange;
			curOrange.prev = &prevOrange;
			curOrange.boost = orangePicksBoost ? 45.f : 33.f;

			RLGC::GameState step2;
			step2.players.push_back(curBlue);
			step2.players.push_back(curOrange);
			boostMetric.PreStep(step2);
			boostMetric.GetAllRewards(step2, true);

			return boostMetric.TakeEpisodeStats();
		};

		// Add two episodes before 5M steps; nothing should be written yet.
		summaryAcc.AddEpisode("BoostPickup", runBoostEpisode(true, false));
		summaryAcc.AddEpisode("BoostPickup", runBoostEpisode(true, false));
		EpisodeRewardStats speedEp1;
		RecordPlayerReward(speedEp1, 0, 1.5, true);
		RecordPlayerReward(speedEp1, 0, 0.5, true);
		RecordPlayerReward(speedEp1, 1, 1.0, true);
		RecordPlayerReward(speedEp1, 1, 1.0, true);
		SetEpisodeTeamPlayerCounts(speedEp1, { 1, 1 });
		summaryAcc.AddEpisode("SpeedTowardBall", speedEp1);

		const auto beforeBoundary = FlushCrossedRewardIntervals(
			csvPath,
			0,
			4'999'998,
			Carnage::Training::kRewardMetricsIntervalTimesteps,
			"1v1",
			2,
			summaryAcc
		);
		CHECK(beforeBoundary.empty());
		CHECK(!std::filesystem::exists(csvPath));

		// Cross first 5M boundary (5,000,000): should write 1 summary row per reward and team.
		const auto atFiveMillion = FlushCrossedRewardIntervals(
			csvPath,
			4'999'998,
			5'000'000,
			Carnage::Training::kRewardMetricsIntervalTimesteps,
			"1v1",
			2,
			summaryAcc
		);
		CHECK(atFiveMillion.size() == 1 && atFiveMillion[0] == 5'000'000ULL);
		CHECK(summaryAcc.Entries().empty());

		// Intermediate step after 5M boundary should not write anything.
		summaryAcc.AddEpisode("BoostPickup", runBoostEpisode(false, true));
		summaryAcc.AddEpisode("SpeedTowardBall", speedEp1);
		const auto betweenBoundaries = FlushCrossedRewardIntervals(
			csvPath,
			5'000'000,
			9'999'998,
			Carnage::Training::kRewardMetricsIntervalTimesteps,
			"1v1",
			2,
			summaryAcc
		);
		CHECK(betweenBoundaries.empty());

		// Cross second 5M boundary (10,000,000).
		const auto atTenMillion = FlushCrossedRewardIntervals(
			csvPath,
			9'999'998,
			10'000'000,
			Carnage::Training::kRewardMetricsIntervalTimesteps,
			"1v1",
			2,
			summaryAcc
		);
		CHECK(atTenMillion.size() == 1 && atTenMillion[0] == 10'000'000ULL);
	}

	const auto lines = ReadLines(csvPath);
	// 1 header + 4 rows at 5M (BoostPickup/Blue, BoostPickup/Orange, SpeedTowardBall/Blue, SpeedTowardBall/Orange)
	// + 4 rows at 10M = 9 lines total.
	CHECK(lines.size() == 9);
	CHECK((lines[0] + "\n") == std::string(kRewardMetricsCsvHeader));

	std::vector<CsvRow> rows;
	for (std::size_t i = 1; i < lines.size(); i++)
		rows.push_back(ParseCsvRow(lines[i]));

	const CsvRow* boostBlue5M = FindCsvRow(rows, 5'000'000ULL, "BoostPickup", "Blue");
	const CsvRow* boostOrange5M = FindCsvRow(rows, 5'000'000ULL, "BoostPickup", "Orange");
	const CsvRow* speedBlue5M = FindCsvRow(rows, 5'000'000ULL, "SpeedTowardBall", "Blue");
	CHECK(boostBlue5M != nullptr);
	CHECK(boostOrange5M != nullptr);
	CHECK(speedBlue5M != nullptr);
	CHECK(boostBlue5M->meanPerPlayerStep > 0.0);
	CHECK(boostBlue5M->episodeTotalPerPlayer > 0.0);
	CHECK(std::abs(boostBlue5M->firePercent - 50.0) < 1e-4);
	CHECK(std::abs(boostOrange5M->meanPerPlayerStep) < 1e-9);
	CHECK(std::abs(boostOrange5M->firePercent) < 1e-9);
	CHECK(std::abs(boostBlue5M->sharePercent + speedBlue5M->sharePercent - 100.0) < 1e-4);

	const CsvRow* boostOrange10M = FindCsvRow(rows, 10'000'000ULL, "BoostPickup", "Orange");
	const CsvRow* boostBlue10M = FindCsvRow(rows, 10'000'000ULL, "BoostPickup", "Blue");
	CHECK(boostOrange10M != nullptr);
	CHECK(boostBlue10M != nullptr);
	CHECK(boostOrange10M->meanPerPlayerStep > 0.0);
	CHECK(std::abs(boostBlue10M->meanPerPlayerStep) < 1e-9);

	std::filesystem::remove_all(testDir);

	// Verify SupersonicBurstTickDecayReward scaling and NonSupersonicWavedashReward metrics.
	{
		RLGC::SupersonicBurstTickDecayReward burstReward;
		auto evalStep = [&](
			std::uint64_t tick,
			Vec vel,
			RLGC::Player* prevPlayer,
			RLGC::Player& outPlayer,
			bool touchedBall = false
		) {
			RLGC::GameState gs;
			gs.lastTickCount = tick;
			gs.ball.pos = Vec(3000.f, 0.f, 93.f);
			outPlayer.carId = 1;
			outPlayer.team = Team::BLUE;
			outPlayer.pos = Vec(0.f, 0.f, 17.f);
			outPlayer.vel = vel;
			outPlayer.ballTouchedStep = touchedBall;
			outPlayer.isSupersonic = vel.Length() >= RLGC::CommonValues::SUPERSONIC_THRESHOLD;
			outPlayer.prev = prevPlayer;
			gs.players.push_back(outPlayer);
			return burstReward.GetReward(outPlayer, gs, false);
		};

		// 1. Standstill (0) -> supersonic (2200) in 0.5s (60 ticks): full 1.0 payout.
		RLGC::GameState initState;
		burstReward.Reset(initState);
		RLGC::Player p0, p1, p2, p3;
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float burstHalfSec = evalStep(60, Vec(2200.f, 0.f, 0.f), &p0, p1);
		CHECK(std::abs(burstHalfSec - 1.0f) < 1e-5);
		// Continuing supersonic should pay 0.
		CHECK(std::abs(evalStep(68, Vec(2250.f, 0.f, 0.f), &p1, p2)) < 1e-6);

		// 2. Bursting while rotating/defending away from the ball also pays full burst reward.
		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float burstDefend = evalStep(60, Vec(-2200.f, 0.f, 0.f), &p0, p1);
		CHECK(std::abs(burstDefend - 1.0f) < 1e-5);

		// 3. Standstill (0) -> supersonic in 1.0s (120 ticks): 0.5 payout inside 1.3s decay window.
		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float burstOneSec = evalStep(120, Vec(2200.f, 0.f, 0.f), &p0, p1);
		CHECK(burstOneSec > 0.45f && burstOneSec < burstHalfSec);

		// At 1.3s max window boundary (156 ticks) pays minTimeFactor (0.2); past 1.3s (240 ticks) returns 0.
		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float burstBoundarySec = evalStep(156, Vec(2200.f, 0.f, 0.f), &p0, p1);
		CHECK(std::abs(burstBoundarySec - 0.2f) < 1e-5);

		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float burstTwoSec = evalStep(240, Vec(2200.f, 0.f, 0.f), &p0, p1);
		CHECK(std::abs(burstTwoSec) < 1e-6);

		// 4. Starting from 50 KPH (~1388.89 uu/s) -> supersonic in 1.0s: strictly lower than 0 -> supersonic in 1.0s.
		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(RLGC::Math::KPHToVel(50.f), 0.f, 0.f), nullptr, p0)) < 1e-6);
		const float midSpeedOneSec = evalStep(120, Vec(2200.f, 0.f, 0.f), &p0, p1);
		CHECK(midSpeedOneSec > 0.1f && midSpeedOneSec < burstOneSec);

		// 5. Repeat burst after dropping speed is not blocked by cooldown or lack of ball touch.
		burstReward.Reset(initState);
		CHECK(std::abs(evalStep(0, Vec(0.f, 0.f, 0.f), nullptr, p0)) < 1e-6);
		CHECK(std::abs(evalStep(60, Vec(2200.f, 0.f, 0.f), &p0, p1) - 1.0f) < 1e-5);
		CHECK(std::abs(evalStep(120, Vec(0.f, 0.f, 0.f), &p1, p2)) < 1e-6);
		const float repeatNoCooldown = evalStep(180, Vec(2200.f, 0.f, 0.f), &p2, p3);
		CHECK(std::abs(repeatNoCooldown - 1.0f) < 1e-5);

		// 5. NonSupersonicWavedashReward wrapped in EpisodeMetricReward fires below supersonic and stops at supersonic.
		RLGC::EpisodeMetricReward wavedashMetric("Wavedash", new RLGC::NonSupersonicWavedashReward(), 1.0f);
		wavedashMetric.Reset(initState);
		RLGC::Player airFlipper;
		airFlipper.carId = 1;
		airFlipper.team = Team::BLUE;
		airFlipper.isOnGround = false;
		airFlipper.isFlipping = true;
		airFlipper.vel = Vec(1500.f, 0.f, 0.f);
		airFlipper.isSupersonic = false;
		RLGC::Player opponent;
		opponent.carId = 2;
		opponent.team = Team::ORANGE;
		opponent.isOnGround = true;

		RLGC::GameState s1;
		s1.players = { airFlipper, opponent };
		wavedashMetric.GetAllRewards(s1, false);

		RLGC::Player landed = airFlipper;
		landed.prev = &airFlipper;
		landed.isOnGround = true;
		landed.isFlipping = false;
		landed.vel = Vec(1900.f, 0.f, 0.f);
		landed.isSupersonic = false;
		RLGC::Player opp2 = opponent;
		opp2.prev = &opponent;
		RLGC::GameState s2;
		s2.players = { landed, opp2 };
		const auto wdVals = wavedashMetric.GetAllRewards(s2, true);
		CHECK(std::abs(wdVals[0] - 1.0f) < 1e-6);
		CHECK(std::abs(wdVals[1]) < 1e-6);

		// Wavedashing while supersonic must return 0.
		RLGC::Player superFlip = airFlipper;
		superFlip.vel = Vec(2250.f, 0.f, 0.f);
		superFlip.isSupersonic = true;
		RLGC::Player superLand = landed;
		superLand.prev = &superFlip;
		superLand.vel = Vec(2250.f, 0.f, 0.f);
		superLand.isSupersonic = true;
		RLGC::GameState s3;
		s3.players = { superLand, opp2 };
		CHECK(std::abs(wavedashMetric.GetReward(superLand, s3, false)) < 1e-6);

		const auto wdStats = wavedashMetric.TakeEpisodeStats();
		CHECK(wdStats.teams[0].MeanPerPlayerStep() > 0.0);
		CHECK(std::abs(wdStats.teams[0].EpisodeTotalPerPlayer() - 1.0) < 1e-6);
	}

	{
		RLGC::AirTouchReward airTouch;
		RLGC::GameState groundState;
		groundState.ball.pos = Vec(0.f, 0.f, 1000.f);
		airTouch.Reset(groundState);

		RLGC::Player groundToucher;
		groundToucher.carId = 1;
		groundToucher.ballTouchedStep = true;
		groundToucher.isOnGround = true;
		groundToucher.airTime = 1.75f;
		// Ground touches must return 0 and must not consume the episode's first air touch.
		CHECK(std::abs(airTouch.GetReward(groundToucher, groundState, false)) < 1e-6);

		RLGC::GameState midState;
		midState.ball.pos = Vec(0.f, 0.f, RLGC::CommonValues::CEILING_Z * 0.5f);
		RLGC::Player airToucher;
		airToucher.carId = 1;
		airToucher.ballTouchedStep = true;
		airToucher.isOnGround = false;
		// Low hops below kMinBaseReward (0.2) return 0 and do not consume the first-touch bonus.
		airToucher.airTime = 0.15f;
		CHECK(std::abs(airTouch.GetReward(airToucher, midState, false)) < 1e-6);

		airToucher.airTime = 0.25f;
		CHECK(std::abs(airTouch.GetReward(airToucher, midState, false) - 0.25f) < 1e-5);

		// Subsequent mid-air touches by the same car in the same episode pay 25%.
		airToucher.airTime = 2.0f;
		midState.ball.pos = Vec(0.f, 0.f, RLGC::CommonValues::CEILING_Z + 200.f);
		CHECK(std::abs(airTouch.GetReward(airToucher, midState, false) - 0.25f) < 1e-5);

		// Another car still gets full payout on its own first mid-air touch.
		RLGC::Player secondCar = airToucher;
		secondCar.carId = 2;
		CHECK(std::abs(airTouch.GetReward(secondCar, midState, false) - 1.0f) < 1e-5);
		CHECK(std::abs(airTouch.GetReward(secondCar, midState, false) - 0.25f) < 1e-5);

		// Episode reset restores full first-touch payout.
		airTouch.Reset(midState);
		CHECK(std::abs(airTouch.GetReward(airToucher, midState, false) - 1.0f) < 1e-5);
	}

	{
		RLGC::EnergyReward energy;
		RLGC::GameState state;

		// Demoed car always gets 0 energy.
		RLGC::Player demoed;
		demoed.isDemoed = true;
		demoed.boost = 100.f;
		demoed.vel = Vec(2300.f, 0.f, 0.f);
		CHECK(std::abs(energy.GetReward(demoed, state, false)) < 1e-6);

		// Airborne car at equal height/speed scores higher than wall-grounded car (prevents wall camping).
		RLGC::Player wallCar;
		wallCar.team = Team::BLUE;
		wallCar.pos = Vec(4000.f, 0.f, 1500.f);
		wallCar.vel = Vec(0.f, 1200.f, 0.f);
		wallCar.boost = 50.f;
		wallCar.isOnGround = true;

		RLGC::Player airCar = wallCar;
		airCar.isOnGround = false;
		const float wallVal = energy.GetReward(wallCar, state, false);
		const float airVal = energy.GetReward(airCar, state, false);
		CHECK(wallVal > 0.f && wallVal < 1.f);
		CHECK(airVal > wallVal && airVal <= 1.f);

		// ZeroSumReward cancels mutual energy farming between identical players (also tests EpisodeMetricReward integration).
		RLGC::EpisodeMetricReward zeroSumMetric(
			"Energy",
			new RLGC::ZeroSumReward(new RLGC::EnergyReward(), 0.f, 1.f),
			1.f
		);
		RLGC::Player opp = airCar;
		opp.team = Team::ORANGE;
		state.players = { airCar, opp };
		const auto zsEqual = zeroSumMetric.GetAllRewards(state, false);
		CHECK(zsEqual.size() == 2);
		CHECK(std::abs(zsEqual[0]) < 1e-6 && std::abs(zsEqual[1]) < 1e-6);

		// Faster/higher-boost car gains positive net energy while slower opponent loses equally.
		state.players[0].vel = Vec(0.f, 2200.f, 0.f);
		state.players[0].boost = 100.f;
		state.players[1].vel = Vec(0.f, 300.f, 0.f);
		state.players[1].boost = 0.f;
		const auto zsDiff = zeroSumMetric.GetAllRewards(state, false);
		CHECK(zsDiff[0] > 0.f && std::abs(zsDiff[0] + zsDiff[1]) < 1e-6);
	}

	{
		RLGC::SupersonicBoostWastePenalty wastePenalty;
		RLGC::GameState state;

		// Boosting while reaching supersonic (prev sub-supersonic -> now supersonic) is NOT penalized.
		RLGC::Player prevSub;
		prevSub.isOnGround = true;
		prevSub.vel = Vec(1800.f, 0.f, 0.f);
		prevSub.isSupersonic = false;
		prevSub.boost = 50.f;

		RLGC::Player curReached = prevSub;
		curReached.prev = &prevSub;
		curReached.vel = Vec(2220.f, 0.f, 0.f);
		curReached.isSupersonic = true;
		curReached.boost = 48.f;
		CHECK(std::abs(wastePenalty.GetReward(curReached, state, false)) < 1e-6);

		// Burning boost on the ground while already supersonic returns -1.f.
		RLGC::Player curWaste = curReached;
		curWaste.prev = &curReached;
		curWaste.boost = 46.f;
		CHECK(std::abs(wastePenalty.GetReward(curWaste, state, false) + 1.f) < 1e-6);

		// Burning boost while airborne at supersonic returns 0 (ground-only).
		RLGC::Player curAir = curWaste;
		curAir.isOnGround = false;
		CHECK(std::abs(wastePenalty.GetReward(curAir, state, false)) < 1e-6);

		// Coasting at supersonic without burning boost returns 0.
		RLGC::Player curCoast = curReached;
		curCoast.prev = &curReached;
		curCoast.boost = 48.f;
		CHECK(std::abs(wastePenalty.GetReward(curCoast, state, false)) < 1e-6);

		// Demoed or discontinuous boost jumps (> 5 in one step) return 0.
		RLGC::Player curDemo = curWaste;
		curDemo.isDemoed = true;
		CHECK(std::abs(wastePenalty.GetReward(curDemo, state, false)) < 1e-6);

		RLGC::Player curJump = curReached;
		curJump.prev = &curReached;
		curJump.boost = 0.f;
		CHECK(std::abs(wastePenalty.GetReward(curJump, state, false)) < 1e-6);
	}

	{
		RLGC::GoalSpeedReward goalSpeed;
		RLGC::EpisodeMetricReward goalSpeedWeighted(
			"GoalSpeed",
			new RLGC::GoalSpeedReward(),
			10.0f
		);

		RLGC::Player blueScorer;
		blueScorer.team = Team::BLUE;
		RLGC::Player orangeDefender;
		orangeDefender.team = Team::ORANGE;

		// Non-goal steps return 0 regardless of ball speed.
		RLGC::GameState noGoal;
		noGoal.goalScored = false;
		noGoal.ball.pos = Vec(0.f, 5200.f, 100.f);
		noGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(216.f), 0.f);
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, noGoal, false)) < 1e-6);

		// Goal at <= 1 km/h gives 0 reward.
		RLGC::GameState slowGoal = noGoal;
		slowGoal.goalScored = true;
		slowGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(1.f), 0.f);
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, slowGoal, false)) < 1e-6);
		slowGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(0.5f), 0.f);
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, slowGoal, false)) < 1e-6);

		// Midpoint 108.5 km/h gives 0.5 raw (5.0 at weight 10.0) to scorer and 0 to defender.
		RLGC::GameState midGoal = noGoal;
		midGoal.goalScored = true;
		midGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(108.5f), 0.f);
		midGoal.players = { blueScorer, orangeDefender };
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, midGoal, false) - 0.5f) < 1e-5);
		CHECK(std::abs(goalSpeed.GetReward(orangeDefender, midGoal, false)) < 1e-6);
		const auto midWeighted = goalSpeedWeighted.GetAllRewards(midGoal, false);
		CHECK(midWeighted.size() == 2);
		CHECK(std::abs(midWeighted[0] * 10.0f - 5.0f) < 1e-4);
		CHECK(std::abs(midWeighted[1] * 10.0f) < 1e-6);

		// Goal at 216 km/h (and clamped above 216) gives 1.0 raw (10.0 at weight 10.0).
		RLGC::GameState fastGoal = noGoal;
		fastGoal.goalScored = true;
		fastGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(216.f), 0.f);
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, fastGoal, false) - 1.0f) < 1e-5);
		fastGoal.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(250.f), 0.f);
		CHECK(std::abs(goalSpeed.GetReward(blueScorer, fastGoal, false) - 1.0f) < 1e-5);
	}

	{
		RLGC::WaveDashReward floorDash;
		RLGC::GameState state;
		state.deltaTime = 1.f / 15.f;

		// Stationary/in-place wavedash pays tiny 0.05 fallback and does not advance combo.
		RLGC::Player step0;
		step0.carId = 7;
		step0.isOnGround = true;
		step0.pos = Vec(0.f, 0.f, 17.f);
		step0.vel = Vec(0.f, 500.f, 0.f);
		step0.rotMat.up = Vec(0.f, 0.f, 1.f);
		step0.updateCounter = 1;
		CHECK(std::abs(floorDash.GetReward(step0, state, false)) < 1e-6);

		RLGC::Player airHop = step0;
		airHop.prev = &step0;
		airHop.isOnGround = false;
		airHop.isFlipping = true;
		airHop.flipTime = 0.08f;
		airHop.pos = Vec(0.f, 20.f, 40.f);
		airHop.updateCounter = 2;
		state.lastTickCount = 8;
		CHECK(std::abs(floorDash.GetReward(airHop, state, false)) < 1e-6);

		RLGC::Player inPlaceLand = airHop;
		inPlaceLand.prev = &airHop;
		inPlaceLand.isOnGround = true;
		inPlaceLand.isFlipping = false;
		inPlaceLand.pos = Vec(0.f, 50.f, 17.f); // < 200 uu travel
		inPlaceLand.vel = Vec(0.f, 520.f, 0.f); // < 150 uu/s gain
		inPlaceLand.updateCounter = 3;
		state.lastTickCount = 16;
		CHECK(std::abs(floorDash.GetReward(inPlaceLand, state, false) - 0.05f) < 1e-6);

		// Moderate speed gain (+225 uu/s) while traveling (>= 200 uu) starts combo at 0.50 (1.0x * 0.5).
		RLGC::Player airDash1 = inPlaceLand;
		airDash1.prev = &inPlaceLand;
		airDash1.isOnGround = false;
		airDash1.isFlipping = true;
		airDash1.flipTime = 0.08f;
		airDash1.updateCounter = 4;
		state.lastTickCount = 24;
		CHECK(std::abs(floorDash.GetReward(airDash1, state, false)) < 1e-6);

		RLGC::Player modLand = airDash1;
		modLand.prev = &airDash1;
		modLand.isOnGround = true;
		modLand.isFlipping = false;
		modLand.pos = Vec(0.f, 320.f, 17.f); // 270 uu travel from 50
		modLand.vel = Vec(0.f, 745.f, 0.f); // +225 uu/s gain over 520 -> 225/450 = 0.5
		modLand.updateCounter = 5;
		state.lastTickCount = 32;
		CHECK(std::abs(floorDash.GetReward(modLand, state, false) - 0.5f) < 1e-5);

		// Chained full speed gain (+480 uu/s) pays 2nd combo step (1.75x * 1.0 = 1.75).
		RLGC::Player airDash2 = modLand;
		airDash2.prev = &modLand;
		airDash2.isOnGround = false;
		airDash2.isFlipping = true;
		airDash2.flipTime = 0.08f;
		airDash2.updateCounter = 6;
		state.lastTickCount = 40;
		CHECK(std::abs(floorDash.GetReward(airDash2, state, false)) < 1e-6);

		RLGC::Player fullChainLand = airDash2;
		fullChainLand.prev = &airDash2;
		fullChainLand.isOnGround = true;
		fullChainLand.isFlipping = false;
		fullChainLand.pos = Vec(0.f, 620.f, 17.f);
		fullChainLand.vel = Vec(0.f, 1225.f, 0.f); // +480 uu/s over 745
		fullChainLand.updateCounter = 7;
		state.lastTickCount = 48;
		CHECK(std::abs(floorDash.GetReward(fullChainLand, state, false) - 1.75f) < 1e-5);

		// Wall wavedash behaves identically: stationary wall hop gets 0.05, speed-gaining wall dash gets 1.0.
		RLGC::WallWaveDashReward wallDash;
		RLGC::Player wallStart;
		wallStart.carId = 8;
		wallStart.isOnGround = true;
		wallStart.pos = Vec(4096.f, 0.f, 500.f);
		wallStart.vel = Vec(0.f, 600.f, 0.f);
		wallStart.rotMat.up = Vec(-1.f, 0.f, 0.f);
		wallStart.boost = 50.f;
		wallStart.updateCounter = 1;
		CHECK(std::abs(wallDash.GetReward(wallStart, state, false)) < 1e-6);

		RLGC::Player wallAir = wallStart;
		wallAir.prev = &wallStart;
		wallAir.isOnGround = false;
		wallAir.isFlipping = true;
		wallAir.flipTime = 0.08f;
		wallAir.updateCounter = 2;
		state.lastTickCount = 56;
		CHECK(std::abs(wallDash.GetReward(wallAir, state, false)) < 1e-6);

		RLGC::Player wallStationary = wallAir;
		wallStationary.prev = &wallAir;
		wallStationary.isOnGround = true;
		wallStationary.isFlipping = false;
		wallStationary.pos = Vec(4096.f, 50.f, 500.f);
		wallStationary.vel = Vec(0.f, 610.f, 0.f);
		wallStationary.updateCounter = 3;
		state.lastTickCount = 64;
		CHECK(std::abs(wallDash.GetReward(wallStationary, state, false) - 0.05f) < 1e-6);

		RLGC::Player wallAir2 = wallStationary;
		wallAir2.prev = &wallStationary;
		wallAir2.isOnGround = false;
		wallAir2.isFlipping = true;
		wallAir2.flipTime = 0.08f;
		wallAir2.updateCounter = 4;
		state.lastTickCount = 72;
		CHECK(std::abs(wallDash.GetReward(wallAir2, state, false)) < 1e-6);

		RLGC::Player wallFast = wallAir2;
		wallFast.prev = &wallAir2;
		wallFast.isOnGround = true;
		wallFast.isFlipping = false;
		wallFast.pos = Vec(4096.f, 350.f, 500.f);
		wallFast.vel = Vec(0.f, 1080.f, 0.f);
		wallFast.updateCounter = 5;
		state.lastTickCount = 80;
		CHECK(std::abs(wallDash.GetReward(wallFast, state, false) - 1.0f) < 1e-5);
	}

	{
		RLGC::SupersonicSpeedupReward speedup;
		RLGC::EpisodeMetricReward speedupWeighted(
			"SupersonicSpeedup",
			new RLGC::SupersonicSpeedupReward(),
			5.0f
		);
		RLGC::GameState state;

		// 0 -> 2200 uu/s in 0.5s (60 ticks) pays full 1.0 (5.0 at weight 5.0).
		RLGC::Player zeroStart;
		zeroStart.carId = 11;
		zeroStart.vel = Vec(0.f, 0.f, 0.f);
		state.lastTickCount = 0;
		state.players = { zeroStart };
		CHECK(std::abs(speedup.GetReward(zeroStart, state, false)) < 1e-6);
		speedupWeighted.GetAllRewards(state, false);

		RLGC::Player fastReach = zeroStart;
		fastReach.vel = Vec(2200.f, 0.f, 0.f);
		fastReach.isSupersonic = true;
		state.lastTickCount = 60;
		state.players = { fastReach };
		CHECK(std::abs(speedup.GetReward(fastReach, state, false) - 1.0f) < 1e-5);
		const auto fastOut = speedupWeighted.GetAllRewards(state, false);
		CHECK(std::abs(fastOut[0] * 5.0f - 5.0f) < 1e-4);

		// 0 -> 2200 uu/s at midpoint 15.25s (1830 ticks) linearly decays to 0.5 (2.5 at weight 5.0).
		speedup.Reset(state);
		speedupWeighted.Reset(state);
		state.lastTickCount = 0;
		state.players = { zeroStart };
		CHECK(std::abs(speedup.GetReward(zeroStart, state, false)) < 1e-6);
		speedupWeighted.GetAllRewards(state, false);

		state.lastTickCount = 1830; // 15.25s
		state.players = { fastReach };
		CHECK(std::abs(speedup.GetReward(fastReach, state, false) - 0.5f) < 1e-5);
		const auto midOut = speedupWeighted.GetAllRewards(state, false);
		CHECK(std::abs(midOut[0] * 5.0f - 2.5f) < 1e-4);

		// 0 -> 2200 uu/s at 20.0s (2400 ticks) gives ~0.3390 (1.695 at weight 5.0).
		speedup.Reset(state);
		state.lastTickCount = 0;
		CHECK(std::abs(speedup.GetReward(zeroStart, state, false)) < 1e-6);
		state.lastTickCount = 2400; // 20.0s
		const float twentySecExpected = 1.f - ((20.f - 0.5f) / (30.f - 0.5f));
		CHECK(std::abs(speedup.GetReward(fastReach, state, false) - twentySecExpected) < 1e-5);

		// Beyond 30.0s window (31.0s = 3720 ticks) drops to 0.0.
		speedup.Reset(state);
		state.lastTickCount = 0;
		CHECK(std::abs(speedup.GetReward(zeroStart, state, false)) < 1e-6);
		state.lastTickCount = 3720;
		CHECK(std::abs(speedup.GetReward(fastReach, state, false)) < 1e-6);
	}

	{
		RLGC::AirApproachReward airApproach;
		RLGC::GameState state;
		state.ball.pos = Vec(0.f, 1000.f, RLGC::CommonValues::GOAL_HEIGHT + 50.f);

		RLGC::Player p;
		p.pos = Vec(0.f, 0.f, 200.f);
		p.vel = Vec(0.f, RLGC::CommonValues::CAR_MAX_SPEED * 0.5f, 0.f);

		// Grounded player receives 0.
		p.isOnGround = true;
		CHECK(std::abs(airApproach.GetReward(p, state, false)) < 1e-6);

		// Airborne player approaching ball strictly above GOAL_HEIGHT receives approachFrac * heightScale.
		p.isOnGround = false;
		const float dz = state.ball.pos.z - p.pos.z;
		const float expectedApproach = (1000.f / std::sqrt(1000.f * 1000.f + dz * dz)) * 0.5f;
		const float expectedHeightScale = 50.f
			/ (RLGC::CommonValues::CEILING_Z - RLGC::CommonValues::BALL_RADIUS - RLGC::CommonValues::GOAL_HEIGHT);
		CHECK(std::abs(airApproach.GetReward(p, state, false) - expectedApproach * expectedHeightScale) < 1e-5);

		// Ball at or below full goal height (<= GOAL_HEIGHT) returns 0.
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT;
		CHECK(std::abs(airApproach.GetReward(p, state, false)) < 1e-6);

		// Airborne player moving away from a high ball receives 0.
		state.ball.pos.z = 800.f;
		p.vel = Vec(0.f, -1000.f, 0.f);
		CHECK(std::abs(airApproach.GetReward(p, state, false)) < 1e-6);

		// Demoed player returns 0.
		p.vel = Vec(0.f, 1000.f, 0.f);
		p.isDemoed = true;
		CHECK(std::abs(airApproach.GetReward(p, state, false)) < 1e-6);
	}

	{
		RLGC::GroundedIdlePenalty idlePenalty;
		RLGC::GameState state;
		RLGC::Player prev;
		prev.updateCounter = 1;
		RLGC::Player cur;
		cur.carId = 21;
		cur.prev = &prev;
		cur.isOnGround = true;
		cur.rotMat.forward = Vec(1.f, 0.f, 0.f);
		cur.vel = Vec(50.f, 0.f, 0.f); // < 100 uu/s parked

		// Kickoff/spawn step without prev returns 0.
		cur.prev = nullptr;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);

		// Steady for 1 step does not trigger yet; firing begins on 2nd consecutive idle step.
		cur.prev = &prev;
		cur.updateCounter = 2;
		state.lastTickCount = 8;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);

		cur.updateCounter = 3;
		state.lastTickCount = 16;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false) + 1.f) < 1e-6);

		// Reversing (negative throttle or negative forward velocity) returns 0 and resets streak.
		cur.lastControls.throttle = -1.f;
		cur.vel = Vec(0.f, 0.f, 0.f);
		cur.updateCounter = 4;
		state.lastTickCount = 24;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);

		cur.lastControls.throttle = 0.f;
		cur.vel = Vec(-50.f, 0.f, 0.f);
		cur.updateCounter = 5;
		state.lastTickCount = 32;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);

		// After reversing reset, another 2 consecutive steady steps are required before firing.
		cur.vel = Vec(20.f, 0.f, 0.f);
		cur.updateCounter = 6;
		state.lastTickCount = 40;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);
		cur.updateCounter = 7;
		state.lastTickCount = 48;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false) + 1.f) < 1e-6);

		// Moving at >= 100 uu/s, airborne, or demoed returns 0.
		cur.vel = Vec(120.f, 0.f, 0.f);
		cur.updateCounter = 8;
		state.lastTickCount = 56;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);
		cur.vel = Vec(0.f, 0.f, 0.f);
		cur.isOnGround = false;
		cur.updateCounter = 9;
		state.lastTickCount = 64;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);
		cur.isOnGround = true;
		cur.isDemoed = true;
		cur.updateCounter = 10;
		state.lastTickCount = 72;
		CHECK(std::abs(idlePenalty.GetReward(cur, state, false)) < 1e-6);
	}

	{
		RLGC::WallClimbCarryReward wallClimb;
		RLGC::GameState state;
		state.deltaTime = 8.f / 120.f;

		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = true;
		p.rotMat.up = Vec(-1.f, 0.f, 0.f);
		p.pos = Vec(3950.f, 0.f, 700.f);
		state.ball.pos = Vec(3950.f, 150.f, 800.f);
		state.ball.vel = Vec(0.f, 500.f, 450.f);
		CHECK(wallClimb.GetReward(p, state, false) > 0.f);

		// Below crossbar height returns 0.
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT - 20.f;
		CHECK(std::abs(wallClimb.GetReward(p, state, false)) < 1e-6);

		// Moving away from enemy goal returns 0.
		state.ball.pos.z = 800.f;
		state.ball.vel = Vec(0.f, -500.f, 450.f);
		CHECK(std::abs(wallClimb.GetReward(p, state, false)) < 1e-6);
	}

	{
		RLGC::WallAirDribbleSetupReward wallSetup;
		RLGC::AirDribbleChaseReward airChase;
		RLGC::GameState state;
		state.deltaTime = 8.f / 120.f;

		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = true;
		p.pos = Vec(4050.f, 0.f, 700.f);
		p.rotMat.up = Vec(-1.f, 0.f, 0.f);
		state.ball.pos = Vec(3950.f, 0.f, 750.f);
		state.ball.vel = Vec(-700.f, 700.f, 550.f);
		state.lastTickCount = 8;
		wallSetup.Reset(state);
		airChase.Reset(state);

		// Below crossbar setup returns 0.
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT - 10.f;
		p.ballTouchedStep = true;
		CHECK(std::abs(wallSetup.GetReward(p, state, false)) < 1e-6);

		// Popping off wall inward above crossbar toward enemy goal pays setup bonus and arms chase.
		state.ball.pos.z = 750.f;
		const float setupReward = wallSetup.GetReward(p, state, false);
		CHECK(setupReward > 0.5f);
		CHECK(std::abs(airChase.GetReward(p, state, false)) < 1e-6);

		// Immediate second tap within 3.0s cooldown returns 0 on setup reward.
		state.lastTickCount = 16;
		CHECK(std::abs(wallSetup.GetReward(p, state, false)) < 1e-6);

		// Widening distance right after pop gives negative penalty.
		p.ballTouchedStep = false;
		p.isOnGround = false;
		p.pos = Vec(3950.f, 0.f, 750.f);
		state.ball.pos = Vec(3450.f, 100.f, 800.f);
		state.ball.vel = Vec(-500.f, 900.f, 100.f);
		state.lastTickCount = 24;
		CHECK(airChase.GetReward(p, state, false) < 0.f);

		// Airborne chase reducing car-ball distance while moving toward enemy goal gives positive reward.
		p.pos = Vec(3650.f, 50.f, 800.f);
		state.ball.pos = Vec(3400.f, 250.f, 820.f);
		state.ball.vel = Vec(-200.f, 1200.f, 50.f);
		state.lastTickCount = 32;
		CHECK(airChase.GetReward(p, state, false) > 0.3f);

		// Close air-dribble carry (<= 220 uu) closing toward enemy goal gives full +1.0.
		p.pos = Vec(3310.f, 340.f, 830.f);
		state.ball.pos = Vec(3310.f, 400.f, 830.f);
		state.ball.vel = Vec(-700.f, 1000.f, 0.f);
		state.lastTickCount = 40;
		CHECK(std::abs(airChase.GetReward(p, state, false) - 1.f) < 1e-5);

		// Touching in air extends chase window past 300 ticks (2.5s).
		p.ballTouchedStep = true;
		state.ball.pos = Vec(3300.f, 600.f, 850.f);
		p.pos = Vec(3300.f, 540.f, 850.f);
		state.lastTickCount = 260;
		CHECK(airChase.GetReward(p, state, false) > 0.5f);

		p.ballTouchedStep = false;
		state.ball.pos = Vec(3250.f, 800.f, 860.f);
		p.pos = Vec(3250.f, 740.f, 860.f);
		state.lastTickCount = 350;
		CHECK(airChase.GetReward(p, state, false) > 0.5f);

		// Opponent touch cancels active chase window.
		RLGC::Player opp;
		opp.carId = 2;
		opp.team = Team::ORANGE;
		opp.ballTouchedStep = true;
		state.players = { p, opp };
		state.lastTickCount = 358;
		CHECK(std::abs(airChase.GetReward(p, state, false)) < 1e-6);

		// Dropping at or below crossbar cancels chase.
		state.players.clear();
		state.ball.pos = Vec(3950.f, 0.f, 750.f);
		state.ball.vel = Vec(-700.f, 700.f, 550.f);
		p.isOnGround = true;
		p.ballTouchedStep = true;
		p.pos = Vec(4050.f, 0.f, 700.f);
		state.lastTickCount = 500;
		CHECK(std::abs(airChase.GetReward(p, state, false)) < 1e-6);

		p.isOnGround = false;
		p.ballTouchedStep = false;
		state.ball.pos = Vec(3850.f, 100.f, RLGC::CommonValues::GOAL_HEIGHT);
		state.lastTickCount = 508;
		CHECK(std::abs(airChase.GetReward(p, state, false)) < 1e-6);
	}

	{
		RLGC::FlipResetReward flipReset;
		RLGC::FlipResetStrikeReward resetStrike;
		RLGC::AirDribbleGoalReward airGoal(-0.8f);
		RLGC::GameState state;
		state.deltaTime = 8.f / 120.f;
		resetStrike.Reset(state);
		airGoal.Reset(state);

		RLGC::Player prevP;
		prevP.carId = 1;
		prevP.team = Team::BLUE;
		prevP.isOnGround = false;
		prevP.hasJumped = false; // Simulates driving off ceiling with no jump
		prevP.updateCounter = 10;

		RLGC::Player p = prevP;
		p.prev = &prevP;
		p.updateCounter = 18;
		p.ballTouchedStep = true;
		p.pos = Vec(0.f, 500.f, 500.f);
		state.ball.pos = Vec(0.f, 520.f, 450.f);
		state.ball.vel = Vec(0.f, 1000.f, 0.f);
		state.lastTickCount = 16;

		// Ceiling fall does NOT trigger FlipResetReward.
		CHECK(std::abs(flipReset.GetReward(p, state, false)) < 1e-6);

		// Below half goal-post height does NOT trigger FlipResetReward even after jumping.
		prevP.hasJumped = true;
		prevP.airTimeSinceJump = 0.5f;
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT * 0.5f - 10.f;
		CHECK(std::abs(flipReset.GetReward(p, state, false)) < 1e-6);

		// Standalone airborne ball reset above half goal-post height pays without any air-dribble setup.
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT * 0.5f + 50.f;
		CHECK(flipReset.GetReward(p, state, false) > 0.9f);
		CHECK(std::abs(resetStrike.GetReward(p, state, false)) < 1e-6);
		CHECK(std::abs(airGoal.GetReward(p, state, false)) < 1e-6);

		// Flipping near ball and hitting it toward enemy goal fires FlipResetStrikeReward.
		prevP = p;
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.ballTouchedStep = false;
		p.hasFlipped = true;
		p.isFlipping = true;
		p.updateCounter = 26;
		state.lastTickCount = 24;
		CHECK(std::abs(resetStrike.GetReward(p, state, false)) < 1e-6);

		prevP = p;
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.ballTouchedStep = true;
		p.isFlipping = false;
		p.updateCounter = 34;
		state.ball.vel = Vec(0.f, 1400.f, 100.f);
		state.lastTickCount = 32;
		CHECK(resetStrike.GetReward(p, state, false) > 0.9f);
		CHECK(std::abs(airGoal.GetReward(p, state, false)) < 1e-6);

		// Chained second flip reset in same flight is uncapped!
		prevP = p; // hasFlipped == true -> !prevP.HasFlipReset()
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.hasFlipped = false;
		p.hasJumped = false;
		p.hasDoubleJumped = false;
		p.airTimeSinceJump = 0.f;
		p.ballTouchedStep = true;
		p.updateCounter = 42;
		state.ball.pos.z = 500.f;
		state.lastTickCount = 40;
		CHECK(flipReset.GetReward(p, state, false) > 0.9f);

		// Scoring into Orange goal (ball.pos.y > 0) within 1.5s grace window pays +1.0 to Blue and -0.8 to Orange.
		RLGC::Player orange;
		orange.carId = 2;
		orange.team = Team::ORANGE;
		state.players = { p, orange };
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 300.f); // Dips under crossbar into net
		state.lastTickCount = 80;
		CHECK(std::abs(airGoal.GetReward(p, state, true) - 1.f) < 1e-6);
		CHECK(std::abs(airGoal.GetReward(orange, state, true) - (-0.8f)) < 1e-6);
	}

	{
		// Verify EnvSet's GetAllRewardsInto() path records EpisodeMetricReward stats and preserves ZeroSumReward.
		RLGC::EpisodeMetricReward intoMetric(
			"AirTouchInto",
			new RLGC::ZeroSumReward(new RLGC::AirTouchReward(), 0.f, 0.8f),
			20.f
		);
		RLGC::GameState state;
		RLGC::Player blue, orange;
		blue.carId = 1;
		blue.team = Team::BLUE;
		blue.isOnGround = false;
		blue.airTime = 1.0f;
		blue.ballTouchedStep = true;
		blue.pos = Vec(0.f, 0.f, 500.f);
		state.ball.pos = Vec(0.f, 0.f, 500.f);
		orange.carId = 2;
		orange.team = Team::ORANGE;
		orange.ballTouchedStep = false;
		state.players = { blue, orange };

		float out[2] = {};
		intoMetric.Reset(state);
		intoMetric.GetAllRewardsInto(state, false, out, 2);
		CHECK(out[0] > 0.f);
		CHECK(std::abs(out[1] + 0.8f * out[0]) < 1e-5f);
		const auto stats = intoMetric.TakeEpisodeStats();
		CHECK(stats.teams[0].sampleCount == 1);
		CHECK(stats.teams[1].sampleCount == 1);
		CHECK(stats.teams[0].firedCount == 1);
		CHECK(stats.teams[1].firedCount == 1);
		CHECK(stats.teams[0].weightedTotal > 0.0);
		CHECK(stats.teams[1].weightedTotal < 0.0);
	}

	{
		// Verify small-pad boost floor pays >= 0.35 on +12 pickups across mid/high boost levels.
		RLGC::CarnageBoostPickupReward boostPickup;
		RLGC::GameState state;
		RLGC::Player prevP, curP;
		prevP.carId = 1;
		curP.carId = 1;
		curP.prev = &prevP;

		// Big pad 0 -> 100 keeps full 1.0 sqrt delta.
		prevP.boost = 0.f;
		curP.boost = 100.f;
		CHECK(std::abs(boostPickup.GetReward(curP, state, false) - 1.0f) < 1e-5f);

		// Small pad at 50 -> 62 pays 0.35 floor instead of 0.080 sqrt delta.
		prevP.boost = 50.f;
		curP.boost = 62.f;
		CHECK(std::abs(boostPickup.GetReward(curP, state, false) - 0.35f) < 1e-5f);

		// Small pad at 80 -> 92 pays 0.35 floor instead of 0.065 sqrt delta.
		prevP.boost = 80.f;
		curP.boost = 92.f;
		CHECK(std::abs(boostPickup.GetReward(curP, state, false) - 0.35f) < 1e-5f);

		// Partial top-off 96 -> 100 (+4) scales floor proportionally (4/12 * 0.35).
		prevP.boost = 96.f;
		curP.boost = 100.f;
		CHECK(std::abs(boostPickup.GetReward(curP, state, false) - (0.35f / 3.f)) < 1e-5f);

		// Demo respawn does not trigger boost pickup reward.
		prevP.isDemoed = true;
		prevP.boost = 0.f;
		curP.boost = 33.f;
		CHECK(std::abs(boostPickup.GetReward(curP, state, false)) < 1e-6f);

		// Explicit P3 override: big pad weight = 5.0, small pad payout = 8.0 (ratio 1.6).
		RLGC::CarnageBoostPickupReward p3Boost(5.0f, 8.0f);
		prevP.isDemoed = false;
		RLGC::GameState prevState, curState;
		curState.prev = &prevState;

		// Big pad 0 -> 100 pays 1.0 (5.0 at weight 5.0), NOT 1.6.
		prevP.boost = 0.f;
		curP.boost = 100.f;
		curP.pos = RLGC::CommonValues::BOOST_LOCATIONS[3]; // big pad
		prevState.boostPads[3] = true;
		curState.boostPads[3] = false;
		CHECK(std::abs(p3Boost.GetReward(curP, curState, false) - 1.0f) < 1e-5f);

		// Small pad +12 pays 1.6 (8.0 at weight 5.0).
		prevState.boostPads[3] = true;
		curState.boostPads[3] = true;
		prevState.boostPads[0] = true;
		curState.boostPads[0] = false;
		curP.pos = RLGC::CommonValues::BOOST_LOCATIONS[0]; // small pad
		prevP.boost = 50.f;
		curP.boost = 62.f;
		CHECK(std::abs(p3Boost.GetReward(curP, curState, false) - 1.6f) < 1e-5f);

		// Partial small pad top-off 96 -> 100 (+4) scales linearly (1.6 / 3).
		prevP.boost = 96.f;
		curP.boost = 100.f;
		CHECK(std::abs(p3Boost.GetReward(curP, curState, false) - (1.6f / 3.f)) < 1e-5f);

		// Small top-off (90 -> 100) on a deactivated BIG pad uses big-pad sqrt delta, not small-pad 1.6.
		prevState.boostPads[0] = true;
		curState.boostPads[0] = true;
		prevState.boostPads[3] = true;
		curState.boostPads[3] = false;
		curP.pos = RLGC::CommonValues::BOOST_LOCATIONS[3];
		prevP.boost = 90.f;
		curP.boost = 100.f;
		const float expectedBigTopOff = std::sqrt(1.0f) - std::sqrt(0.9f);
		CHECK(std::abs(p3Boost.GetReward(curP, curState, false) - expectedBigTopOff) < 1e-5f);
	}

	{
		// Verify AerialContactReward (Nexto + Opti hybrid): no free air points without ball contact,
		// catches quick single-jump hits > 120 uu, scales with open-field wall distance and consecutive touches.
		RLGC::AerialContactReward aerialContact;
		RLGC::GameState state;
		state.lastTickCount = 100;
		aerialContact.Reset(state);

		RLGC::Player p;
		p.carId = 1;
		p.pos = Vec(0.f, 0.f, 70.f);
		p.isOnGround = false;
		p.ballTouchedStep = false;
		state.ball.pos = Vec(0.f, 0.f, 1000.f);
		// Empty airborne step must pay strictly 0.
		CHECK(std::abs(aerialContact.GetReward(p, state, false)) < 1e-6f);

		// Ground touch and low ball <= 120 uu must pay 0.
		p.ballTouchedStep = true;
		p.isOnGround = true;
		CHECK(std::abs(aerialContact.GetReward(p, state, false)) < 1e-6f);
		p.isOnGround = false;
		state.ball.pos = Vec(0.f, 0.f, 120.f);
		CHECK(std::abs(aerialContact.GetReward(p, state, false)) < 1e-6f);

		// Quick single-jump touch at ball.z = 180 (even low airTime) pays positive immediately.
		state.lastTickCount = 108;
		p.airTime = 0.05f;
		p.pos = Vec(0.f, 0.f, 90.f);
		state.ball.pos = Vec(0.f, 0.f, 180.f);
		const float lowJumpVal = aerialContact.GetReward(p, state, false);
		CHECK(lowJumpVal > 0.f);

		// Mid-air non-touch step must NOT reset consecutive aerial touch streak.
		state.lastTickCount = 116;
		p.ballTouchedStep = false;
		p.pos = Vec(0.f, 0.f, 950.f);
		state.ball.pos = Vec(0.f, 0.f, 1000.f);
		CHECK(std::abs(aerialContact.GetReward(p, state, false)) < 1e-6f);

		// Compare 1st open-field touch on car 2 vs wall-adjacent touch on car 3 at equal height.
		RLGC::Player openCar = p;
		openCar.carId = 2;
		openCar.ballTouchedStep = true;
		openCar.pos = Vec(0.f, 0.f, 950.f);
		RLGC::Player wallCar = openCar;
		wallCar.carId = 3;
		wallCar.pos = Vec(4050.f, 0.f, 950.f);
		const float openFirst = aerialContact.GetReward(openCar, state, false);
		const float wallFirst = aerialContact.GetReward(wallCar, state, false);
		CHECK(openFirst > wallFirst && wallFirst > 0.f);

		// 2nd consecutive airborne touch without landing increases reward via Opti combo scaling (~1.392x).
		state.lastTickCount = 124;
		const float openSecond = aerialContact.GetReward(openCar, state, false);
		CHECK(openSecond > openFirst * 1.35f);

		// Landing resets streak back to 1.0x on the next airborne touch.
		state.lastTickCount = 132;
		openCar.ballTouchedStep = false;
		openCar.isOnGround = true;
		CHECK(std::abs(aerialContact.GetReward(openCar, state, false)) < 1e-6f);
		state.lastTickCount = 140;
		openCar.isOnGround = false;
		openCar.ballTouchedStep = true;
		const float afterLandFirst = aerialContact.GetReward(openCar, state, false);
		CHECK(std::abs(afterLandFirst - openFirst) < 1e-5f);
	}

	{
		// Parameterized WallClimbCarryReward(300.f): fires above 300 uu and returns 0 at <= 300 uu.
		RLGC::WallClimbCarryReward wallClimbLow(300.f);
		RLGC::GameState state;
		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = true;
		p.rotMat.up = Vec(-1.f, 0.f, 0.f);
		p.pos = Vec(3950.f, 0.f, 300.f);
		state.ball.pos = Vec(3950.f, 150.f, 360.f);
		state.ball.vel = Vec(0.f, 500.f, 450.f);
		CHECK(wallClimbLow.GetReward(p, state, false) > 0.f);

		state.ball.pos.z = 300.f;
		CHECK(std::abs(wallClimbLow.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// Parameterized WallAirDribbleSetupReward(300.f): allows wall-pop setups above 300 uu.
		RLGC::WallAirDribbleSetupReward wallSetupLow(300.f);
		RLGC::GameState state;
		wallSetupLow.Reset(state);

		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = true;
		p.pos = Vec(4050.f, 0.f, 360.f);
		p.rotMat.up = Vec(-1.f, 0.f, 0.f);
		p.ballTouchedStep = true;
		state.ball.pos = Vec(3950.f, 0.f, 380.f);
		state.ball.vel = Vec(-700.f, 700.f, 550.f);
		state.lastTickCount = 8;
		CHECK(wallSetupLow.GetReward(p, state, false) > 0.5f);

		RLGC::WallAirDribbleSetupReward wallSetupLowBoundary(300.f);
		state.ball.pos.z = 300.f;
		CHECK(std::abs(wallSetupLowBoundary.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// Parameterized AirDribbleChaseReward(250.f, true):
		// 1) Wall pop continues chasing down to > 250 uu and cancels at <= 250 uu.
		RLGC::AirDribbleChaseReward chaseLow(250.f, true);
		RLGC::GameState state;
		state.deltaTime = 8.f / 120.f;
		chaseLow.Reset(state);

		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = true;
		p.ballTouchedStep = true;
		p.pos = Vec(4050.f, 0.f, 700.f);
		p.rotMat.up = Vec(-1.f, 0.f, 0.f);
		state.ball.pos = Vec(3950.f, 0.f, 750.f);
		state.ball.vel = Vec(-700.f, 700.f, 550.f);
		state.lastTickCount = 8;
		CHECK(std::abs(chaseLow.GetReward(p, state, false)) < 1e-6f);

		p.isOnGround = false;
		p.ballTouchedStep = false;
		p.pos = Vec(3650.f, 100.f, 320.f);
		state.ball.pos = Vec(3550.f, 220.f, 340.f);
		state.ball.vel = Vec(-200.f, 1200.f, 0.f);
		state.lastTickCount = 16;
		CHECK(chaseLow.GetReward(p, state, false) > 0.3f);

		state.ball.pos.z = 250.f;
		state.lastTickCount = 24;
		CHECK(std::abs(chaseLow.GetReward(p, state, false)) < 1e-6f);

		// 2) Ground-to-air airborne pop trigger arms chase when allowAirPopTrigger == true.
		chaseLow.Reset(state);
		p.pos = Vec(0.f, 0.f, 300.f);
		p.isOnGround = false;
		p.ballTouchedStep = true;
		state.ball.pos = Vec(0.f, 120.f, 360.f);
		state.ball.vel = Vec(0.f, -500.f, 300.f); // Moving away from enemy goal does NOT arm
		state.lastTickCount = 40;
		CHECK(std::abs(chaseLow.GetReward(p, state, false)) < 1e-6f);

		state.ball.vel = Vec(0.f, 900.f, 300.f); // Moving toward enemy goal arms chase (returns 0 on arming step)
		state.lastTickCount = 48;
		CHECK(std::abs(chaseLow.GetReward(p, state, false)) < 1e-6f);

		p.ballTouchedStep = false;
		p.pos = Vec(0.f, 200.f, 360.f);
		state.ball.pos = Vec(0.f, 260.f, 370.f);
		state.ball.vel = Vec(0.f, 900.f, 100.f);
		state.lastTickCount = 56;
		CHECK(chaseLow.GetReward(p, state, false) > 0.5f);

		// Widening distance after an open-field air hit must NOT penalize (returns 0, not negative).
		p.pos = Vec(0.f, 200.f, 360.f);
		state.ball.pos = Vec(0.f, 700.f, 520.f);
		state.ball.vel = Vec(0.f, 1800.f, 150.f);
		state.lastTickCount = 64;
		CHECK(std::abs(chaseLow.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// AirShotReward: rewards airborne goalward ball acceleration + speed, ignores grounded/away,
		// and preserves pre-step prevBallVel across multiple players on the same tick.
		RLGC::AirShotReward airShot;
		RLGC::GameState state;
		airShot.Reset(state);

		RLGC::Player p1, p2;
		p1.carId = 1;
		p1.team = Team::BLUE;
		p1.isOnGround = false;
		p1.ballTouchedStep = false;
		p1.pos = Vec(0.f, 0.f, 450.f);
		p2 = p1;
		p2.carId = 2;

		// Step 1 (tick 8): initial ball velocity baseline.
		state.lastTickCount = 8;
		state.ball.pos = Vec(0.f, 50.f, 500.f);
		state.ball.vel = Vec(0.f, 200.f, 0.f);
		CHECK(std::abs(airShot.GetReward(p1, state, false)) < 1e-6f);

		// Step 2 (tick 16): airborne touch toward Orange goal pays positive and matches for p1 & p2 on same tick.
		state.lastTickCount = 16;
		p1.ballTouchedStep = true;
		p2.ballTouchedStep = true;
		state.ball.vel = Vec(0.f, 1800.f, 100.f);
		const float r1 = airShot.GetReward(p1, state, false);
		const float r2 = airShot.GetReward(p2, state, false);
		CHECK(r1 > 0.3f && r1 <= 1.f);
		CHECK(std::abs(r1 - r2) < 1e-6f);

		// Below 3/4 crossbar height (~482.08 uu) pays 0.
		state.lastTickCount = 20;
		state.ball.pos.z = RLGC::CommonValues::GOAL_HEIGHT * 0.75f - 2.f;
		CHECK(std::abs(airShot.GetReward(p1, state, false)) < 1e-6f);
		state.ball.pos.z = 500.f;

		// Grounded touch pays 0.
		state.lastTickCount = 24;
		p1.isOnGround = true;
		CHECK(std::abs(airShot.GetReward(p1, state, false)) < 1e-6f);

		// Touch away from enemy goal pays 0.
		state.lastTickCount = 32;
		p1.isOnGround = false;
		state.ball.vel = Vec(0.f, -1500.f, 200.f);
		CHECK(std::abs(airShot.GetReward(p1, state, false)) < 1e-6f);

		// Tick rewind clears prevBallVel so accelFrac is 0 on first post-rewind step.
		state.lastTickCount = 8;
		state.ball.vel = Vec(0.f, 1800.f, 100.f);
		const float rewindReward = airShot.GetReward(p1, state, false);
		CHECK(rewindReward > 0.f && rewindReward < r1);
	}

	{
		// FlipResetHelpReward: upside-down alignment under an elevated ball without a flip reset.
		RLGC::FlipResetHelpReward resetHelp;
		RLGC::GameState state;
		state.ball.pos = Vec(0.f, 200.f, 900.f);

		RLGC::Player p;
		p.carId = 1;
		p.team = Team::BLUE;
		p.isOnGround = false;
		p.hasJumped = true;
		p.hasDoubleJumped = true;
		p.hasFlipped = true; // !HasFlipReset()
		p.pos = Vec(0.f, 200.f, 820.f);
		p.rotMat.forward = Vec(0.f, 1.f, 0.f);
		p.rotMat.up = Vec(0.f, 0.f, -1.f); // Upside down
		const float alignedHelp = resetHelp.GetReward(p, state, false);
		CHECK(alignedHelp > 0.15f && alignedHelp <= 1.f);

		// Upright car pays 0.
		p.rotMat.up = Vec(0.f, 0.f, 1.f);
		CHECK(std::abs(resetHelp.GetReward(p, state, false)) < 1e-6f);

		// Already having flip reset pays 0.
		p.rotMat.up = Vec(0.f, 0.f, -1.f);
		p.hasJumped = false;
		p.hasDoubleJumped = false;
		p.hasFlipped = false;
		CHECK(std::abs(resetHelp.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// Parameterized FlipResetStrikeReward(450.f, 72ULL, 0.20f):
		// pays 0.20f on flip start within 450 uu and keeps strike window open for 72 ticks.
		RLGC::FlipResetStrikeReward resetStrikeWide(450.f, 72ULL, 0.20f);
		RLGC::GameState state;
		resetStrikeWide.Reset(state);

		RLGC::Player prevP;
		prevP.carId = 1;
		prevP.team = Team::BLUE;
		prevP.isOnGround = false;
		prevP.hasJumped = true;
		prevP.airTimeSinceJump = 0.5f;
		prevP.updateCounter = 10;

		RLGC::Player p = prevP;
		p.prev = &prevP;
		p.hasJumped = false;
		p.hasDoubleJumped = false;
		p.hasFlipped = false;
		p.airTimeSinceJump = 0.f;
		p.updateCounter = 18;
		p.ballTouchedStep = true;
		p.pos = Vec(0.f, 100.f, 500.f);
		state.ball.pos = Vec(0.f, 500.f, 500.f); // 400 uu away (> 320 default, <= 450)
		state.ball.vel = Vec(0.f, 1000.f, 0.f);
		state.lastTickCount = 16;
		CHECK(std::abs(resetStrikeWide.GetReward(p, state, false)) < 1e-6f);

		// Start flip at 400 uu distance -> pays 0.20f partial credit.
		prevP = p;
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.ballTouchedStep = false;
		p.hasFlipped = true;
		p.isFlipping = true;
		p.updateCounter = 26;
		state.lastTickCount = 24;
		CHECK(std::abs(resetStrikeWide.GetReward(p, state, false) - 0.20f) < 1e-5f);

		// Touch ball 66 ticks later (within 72-tick window, beyond 42-tick default) -> pays strike reward.
		prevP = p;
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.ballTouchedStep = true;
		p.isFlipping = false;
		p.updateCounter = 92;
		state.ball.vel = Vec(0.f, 1400.f, 100.f);
		state.lastTickCount = 90;
		CHECK(resetStrikeWide.GetReward(p, state, false) > 0.9f);

		// Same-step flip + touch pays both flipUseBonus and strike reward.
		resetStrikeWide.Reset(state);
		prevP.hasJumped = true;
		prevP.hasFlipped = false;
		prevP.isFlipping = false;
		prevP.airTimeSinceJump = 0.5f;
		prevP.updateCounter = 100;
		p = prevP;
		p.prev = &prevP;
		p.hasJumped = false;
		p.hasDoubleJumped = false;
		p.hasFlipped = false;
		p.airTimeSinceJump = 0.f;
		p.ballTouchedStep = true;
		p.updateCounter = 108;
		state.lastTickCount = 108;
		CHECK(std::abs(resetStrikeWide.GetReward(p, state, false)) < 1e-6f);

		prevP = p;
		prevP.prev = nullptr;
		p.prev = &prevP;
		p.hasFlipped = true;
		p.isFlipping = true;
		p.ballTouchedStep = true;
		p.updateCounter = 116;
		state.lastTickCount = 116;
		CHECK(resetStrikeWide.GetReward(p, state, false) > 1.1f);
	}

	{
		// Parameterized AirDribbleGoalReward(-0.8f, true):
		// 1) Open-field aerial touch above 200 uu (below GOAL_HEIGHT) arms goal credit.
		RLGC::AirDribbleGoalReward openAirGoal(-0.8f, true);
		RLGC::GameState state;
		openAirGoal.Reset(state);

		RLGC::Player blue, orange;
		blue.carId = 1;
		blue.team = Team::BLUE;
		blue.isOnGround = false;
		blue.ballTouchedStep = true;
		blue.pos = Vec(0.f, 1950.f, 350.f);
		orange.carId = 2;
		orange.team = Team::ORANGE;
		state.players = { blue, orange };
		state.ball.pos = Vec(0.f, 2000.f, 380.f);
		state.ball.vel = Vec(0.f, 1500.f, 200.f);
		state.lastTickCount = 16;
		CHECK(std::abs(openAirGoal.GetReward(blue, state, false)) < 1e-6f);
		CHECK(std::abs(openAirGoal.GetReward(orange, state, false)) < 1e-6f);

		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 300.f);
		state.lastTickCount = 80;
		CHECK(std::abs(openAirGoal.GetReward(blue, state, true) - 1.f) < 1e-6f);
		CHECK(std::abs(openAirGoal.GetReward(orange, state, true) - (-0.8f)) < 1e-6f);

		// 2) Backboard shot near opponent end above crossbar arms goal credit even before rebounding goalward.
		openAirGoal.Reset(state);
		state.goalScored = false;
		state.ball.pos = Vec(0.f, RLGC::CommonValues::BACK_WALL_Y - 400.f, RLGC::CommonValues::GOAL_HEIGHT + 100.f);
		state.ball.vel = Vec(0.f, -200.f, 150.f);
		state.lastTickCount = 100;
		CHECK(std::abs(openAirGoal.GetReward(blue, state, false)) < 1e-6f);

		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 300.f);
		state.lastTickCount = 160;
		CHECK(std::abs(openAirGoal.GetReward(blue, state, true) - 1.f) < 1e-6f);
		CHECK(std::abs(openAirGoal.GetReward(orange, state, true) - (-0.8f)) < 1e-6f);
	}

	{
		// Demo/Bump split: demo must not double-pay as bump.
		RLGC::CarnageDemoReward demoReward;
		RLGC::CarnageBumpReward bumpReward;
		RLGC::GameState state{};
		RLGC::Player p{};
		p.carId = 1;
		p.eventState.demo = false;
		p.eventState.bump = false;
		CHECK(demoReward.GetReward(p, state, false) == 0.f);
		CHECK(bumpReward.GetReward(p, state, false) == 0.f);

		p.eventState.bump = true;
		CHECK(demoReward.GetReward(p, state, false) == 0.f);
		CHECK(bumpReward.GetReward(p, state, false) == 1.f);

		p.eventState.demo = true;
		CHECK(demoReward.GetReward(p, state, false) == 1.f);
		CHECK(bumpReward.GetReward(p, state, false) == 0.f);

		// LowBoostAboveCrossbarGate: z > GOAL_HEIGHT && boost < 25 scales TouchBall 2.0 -> 0.025, aerial shaping -> 0.
		RLGC::LowBoostAboveCrossbarGate touchGate(new RLGC::TouchBallTickDecayReward(), 0.0125f);
		RLGC::LowBoostAboveCrossbarGate zeroGate(new RLGC::FlipResetHelpReward(), 0.f);
		state.players.clear();
		p.eventState = {};
		p.ballTouchedStep = true;
		p.ballHitInfo.tickCountWhenHit = 100;
		p.pos = Vec(0.f, 0.f, RLGC::CommonValues::GOAL_HEIGHT + 10.f);
		p.boost = 24.f;
		touchGate.Reset(state);
		CHECK(std::abs(touchGate.GetReward(p, state, false) * 2.0f - 0.025f) < 1e-6f);

		// boost >= 25 above crossbar -> full reward.
		p.boost = 25.f;
		touchGate.Reset(state);
		CHECK(std::abs(touchGate.GetReward(p, state, false) - 1.f) < 1e-6f);

		// below crossbar with low boost -> full reward.
		p.pos.z = RLGC::CommonValues::GOAL_HEIGHT - 1.f;
		p.boost = 0.f;
		touchGate.Reset(state);
		CHECK(std::abs(touchGate.GetReward(p, state, false) - 1.f) < 1e-6f);

		// GetAllRewardsInto also gates correctly.
		p.pos.z = RLGC::CommonValues::GOAL_HEIGHT + 50.f;
		p.boost = 10.f;
		state.players.push_back(p);
		touchGate.Reset(state);
		float out[1] = { -1.f };
		touchGate.GetAllRewardsInto(state, false, out, 1);
		CHECK(std::abs(out[0] - 0.0125f) < 1e-6f);

		// Zero gate suppresses inner reward above crossbar with < 25 boost.
		CHECK(std::abs(zeroGate.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// TeammateBumpPenalty fires -1.f only on same-team bump events; opponent bump reward stays 0.
		RLGC::TeammateBumpPenalty tmPenalty;
		RLGC::CarnageBumpReward oppBump;
		RLGC::GameState state;
		RLGC::Player p;
		p.team = Team::BLUE;
		p.eventState = {};
		CHECK(std::abs(tmPenalty.GetReward(p, state, false)) < 1e-6f);
		p.eventState.teammateBump = true;
		CHECK(std::abs(tmPenalty.GetReward(p, state, false) + 1.f) < 1e-6f);
		CHECK(std::abs(oppBump.GetReward(p, state, false)) < 1e-6f);
		p.ResetBeforeStep();
		CHECK(std::abs(tmPenalty.GetReward(p, state, false)) < 1e-6f);
	}

	{
		// TouchCooldownReward (P2 flat): first touch 1.0, <= 64 physics ticks -> 0.01 (rolling), > 64 -> 1.0.
		RLGC::TouchCooldownReward p2Touch(64ULL, 0.01f, false);
		RLGC::GameState state;
		RLGC::Player p{};
		p.carId = 1;
		p.index = 0;
		p.team = Team::BLUE;
		p.ballTouchedStep = true;
		p.ballHitInfo.tickCountWhenHit = 100;
		state.lastTickCount = 100;
		p2Touch.Reset(state);
		CHECK(std::abs(p2Touch.GetReward(p, state, false) - 1.0f) < 1e-6f);

		// Touch 64 ticks later (exact boundary) -> 0.01, refreshes window to tick 164.
		p.ballHitInfo.tickCountWhenHit = 164;
		state.lastTickCount = 164;
		CHECK(std::abs(p2Touch.GetReward(p, state, false) - 0.01f) < 1e-6f);

		// Touch 64 ticks after refreshed tick (228) -> still 0.01.
		p.ballHitInfo.tickCountWhenHit = 228;
		state.lastTickCount = 228;
		CHECK(std::abs(p2Touch.GetReward(p, state, false) - 0.01f) < 1e-6f);

		// Touch 65 ticks later (293) -> resets back to 1.0.
		p.ballHitInfo.tickCountWhenHit = 293;
		state.lastTickCount = 293;
		CHECK(std::abs(p2Touch.GetReward(p, state, false) - 1.0f) < 1e-6f);

		// TouchCooldownReward (P3 velocity-delta scaled): scales full hit by |dv_ball| / 130 kph.
		RLGC::TouchCooldownReward p3Touch(64ULL, 0.01f, true, 130.f);
		RLGC::Player q{};
		q.carId = 2;
		q.index = 1;
		q.team = Team::ORANGE;
		state.lastTickCount = 10;
		state.ball.vel = Vec(0.f, 0.f, 0.f);
		p3Touch.Reset(state);
		p3Touch.PreStep(state);

		// Half of 130 kph = 65 kph -> 0.50f on BOTH players seeing the same pre-step ball vel.
		const float halfMax = RLGC::Math::KPHToVel(65.f);
		state.lastTickCount = 18;
		state.ball.vel = Vec(0.f, halfMax, 0.f);
		p.ballHitInfo.tickCountWhenHit = 18;
		q.ballTouchedStep = true;
		q.ballHitInfo.tickCountWhenHit = 18;
		p3Touch.PreStep(state);
		CHECK(std::abs(p3Touch.GetReward(p, state, false) - 0.5f) < 1e-4f);
		CHECK(std::abs(p3Touch.GetReward(q, state, false) - 0.5f) < 1e-4f);

		// Within 64-tick cooldown -> 0.01f regardless of velocity delta.
		state.lastTickCount = 40;
		state.ball.vel = Vec(0.f, RLGC::Math::KPHToVel(130.f), 0.f);
		p.ballHitInfo.tickCountWhenHit = 40;
		p3Touch.PreStep(state);
		CHECK(std::abs(p3Touch.GetReward(p, state, false) - 0.01f) < 1e-6f);
	}

	{
		// AerialGoalBonusReward: scales linearly from 0.0 at GOAL_HEIGHT to 1.0 at CEILING_Z - BALL_RADIUS.
		constexpr float kMinZ = RLGC::CommonValues::GOAL_HEIGHT;
		constexpr float kMaxZ = RLGC::CommonValues::CEILING_Z - RLGC::CommonValues::BALL_RADIUS;
		RLGC::AerialGoalBonusReward aerialGoal(-0.8f, 720ULL);
		RLGC::GameState state;
		RLGC::Player blue{}, orange{};
		blue.carId = 1;
		blue.index = 0;
		blue.team = Team::BLUE;
		orange.carId = 2;
		orange.index = 1;
		orange.team = Team::ORANGE;
		state.players = { blue, orange };
		aerialGoal.Reset(state);

		// Ceiling touch -> full +1.0 / -0.8.
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMaxZ);
		state.ball.vel = Vec(0.f, 1000.f, 0.f);
		state.players[0].ballTouchedStep = true;
		CHECK(aerialGoal.GetReward(state.players[0], state, false) == 0.f);
		CHECK(aerialGoal.GetReward(state.players[1], state, false) == 0.f);
		state.players[0].ballTouchedStep = false;
		state.lastTickCount = 300;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(std::abs(aerialGoal.GetReward(state.players[0], state, true) - 1.0f) < 1e-6f);
		CHECK(std::abs(aerialGoal.GetReward(state.players[1], state, true) - (-0.8f)) < 1e-6f);

		// Midpoint height between crossbar and ceiling -> +0.5 / -0.4.
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, 0.5f * (kMinZ + kMaxZ));
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.lastTickCount = 160;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(std::abs(aerialGoal.GetReward(state.players[0], state, true) - 0.5f) < 1e-5f);
		CHECK(std::abs(aerialGoal.GetReward(state.players[1], state, true) - (-0.4f)) < 1e-5f);

		// Lower follow-up touch keeps prior higher armed scale (ceiling 1.0 preserved over mid 0.5).
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMaxZ);
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.lastTickCount = 120;
		state.ball.pos = Vec(0.f, 0.f, 0.5f * (kMinZ + kMaxZ));
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.lastTickCount = 160;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(std::abs(aerialGoal.GetReward(state.players[0], state, true) - 1.0f) < 1e-5f);

		// Crossbar height or below -> goal pays 0.
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMinZ);
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.lastTickCount = 150;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(aerialGoal.GetReward(state.players[0], state, true) == 0.f);

		// Opponent touch clears arming -> goal pays 0.
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMaxZ);
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.players[1].ballTouchedStep = true;
		state.lastTickCount = 120;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[1].ballTouchedStep = false;
		state.lastTickCount = 160;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(aerialGoal.GetReward(state.players[0], state, true) == 0.f);

		// Dead floor roll (> 120 ticks) clears arming -> goal pays 0.
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMaxZ);
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.ball.pos = Vec(0.f, 0.f, 95.f);
		state.ball.vel = Vec(0.f, 500.f, 0.f);
		for (int i = 0; i < 18; i++) {
			state.lastTickCount += 8;
			aerialGoal.GetReward(state.players[0], state, false);
		}
		state.goalScored = true;
		state.ball.pos = Vec(0.f, 5200.f, 200.f);
		CHECK(aerialGoal.GetReward(state.players[0], state, true) == 0.f);

		// Own goal after Blue aerial hit -> 0.
		aerialGoal.Reset(state);
		state.goalScored = false;
		state.lastTickCount = 100;
		state.ball.pos = Vec(0.f, 0.f, kMaxZ);
		state.players[0].ballTouchedStep = true;
		aerialGoal.GetReward(state.players[0], state, false);
		state.players[0].ballTouchedStep = false;
		state.lastTickCount = 140;
		state.goalScored = true;
		state.ball.pos = Vec(0.f, -5200.f, 200.f);
		CHECK(aerialGoal.GetReward(state.players[0], state, true) == 0.f);
		CHECK(aerialGoal.GetReward(state.players[1], state, true) == 0.f);
	}

	{
		// SpeedFlipReward: exact boosted diagonal cancel -> supersonic = 1.0f; slight miss -> partial;
		// pure front-flip / uncancelled diagonal / boost-only -> 0.0f; cooldown blocks immediate repeat.
		RLGC::SpeedFlipReward sf;
		RLGC::GameState state;
		auto makeBase = []() {
			RLGC::Player p{};
			p.carId = 1;
			p.index = 0;
			p.team = Team::BLUE;
			p.rotMat = RotMat(Vec(0.f, 1.f, 0.f), Vec(-1.f, 0.f, 0.f), Vec(0.f, 0.f, 1.f));
			p.vel = Vec(0.f, 1000.f, 0.f);
			p.boost = 100.f;
			p.isOnGround = true;
			return p;
		};

		// 1. Exact speed-flip (pitch=-1, yaw=0.6 -> ~31 deg diagonal, immediate cancel, boosted, supersonic).
		RLGC::Player prev = makeBase();
		RLGC::Player cur = prev;
		sf.Reset(state);
		// Takeoff
		state.lastTickCount = 100;
		cur.prev = &prev;
		cur.updateCounter = 1;
		cur.isOnGround = false;
		cur.hasFlipped = true;
		cur.isFlipping = true;
		cur.lastControls.jump = 1.f;
		cur.lastControls.pitch = -1.f;
		cur.lastControls.yaw = 0.6f;
		cur.lastControls.boost = 1.f;
		cur.boost = 95.f;
		CHECK(sf.GetReward(cur, state, false) == 0.f);

		// Cancel step while airborne
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 9;
		state.lastTickCount = 108;
		cur.lastControls.jump = 0.f;
		cur.lastControls.pitch = 1.f;
		cur.lastControls.yaw = 0.f;
		cur.lastControls.boost = 1.f;
		cur.boost = 90.f;
		CHECK(sf.GetReward(cur, state, false) == 0.f);

		// Clean upright straight supersonic landing
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 17;
		state.lastTickCount = 180; // 80 ticks = 0.67s
		cur.isOnGround = true;
		cur.isSupersonic = true;
		cur.vel = Vec(0.f, 2250.f, 0.f);
		cur.boost = 80.f;
		CHECK(std::abs(sf.GetReward(cur, state, false) - 1.0f) < 1e-4f);

		// Repeat inside 180-tick cooldown -> 0.0f.
		prev = makeBase();
		prev.boost = 80.f;
		cur = prev;
		cur.prev = &prev;
		cur.updateCounter = 25;
		state.lastTickCount = 200;
		cur.isOnGround = false;
		cur.hasFlipped = true;
		cur.isFlipping = true;
		cur.lastControls.jump = 1.f;
		cur.lastControls.pitch = -1.f;
		cur.lastControls.yaw = 0.6f;
		cur.lastControls.boost = 1.f;
		cur.boost = 75.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 33;
		state.lastTickCount = 208;
		cur.lastControls.pitch = 1.f;
		cur.boost = 70.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 41;
		state.lastTickCount = 260;
		cur.isOnGround = true;
		cur.isSupersonic = true;
		cur.vel = Vec(0.f, 2250.f, 0.f);
		CHECK(sf.GetReward(cur, state, false) == 0.f);

		// 2. Slightly imperfect speed-flip (off-angle 55 deg, late cancel, near-supersonic 2050 uu/s) -> small partial > 0, < 0.5.
		sf.Reset(state);
		prev = makeBase();
		cur = prev;
		state.lastTickCount = 100;
		cur.prev = &prev;
		cur.updateCounter = 1;
		cur.isOnGround = false;
		cur.hasFlipped = true;
		cur.isFlipping = true;
		cur.lastControls.jump = 1.f;
		cur.lastControls.pitch = -0.7f;
		cur.lastControls.yaw = 1.0f; // ~55 deg
		cur.lastControls.boost = 1.f;
		cur.boost = 95.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 9;
		state.lastTickCount = 132; // 32 ticks late cancel
		cur.lastControls.jump = 0.f;
		cur.lastControls.pitch = 1.f;
		cur.lastControls.yaw = 0.f;
		cur.boost = 85.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 17;
		state.lastTickCount = 180;
		cur.isOnGround = true;
		cur.isSupersonic = false;
		cur.vel = Vec(0.f, 2050.f, 0.f);
		cur.boost = 75.f;
		const float partial = sf.GetReward(cur, state, false);
		CHECK(partial > 0.f && partial < 0.5f);

		// 3. Pure front-flip (yaw=0, roll=0) -> 0.0f.
		sf.Reset(state);
		prev = makeBase();
		cur = prev;
		state.lastTickCount = 100;
		cur.prev = &prev;
		cur.updateCounter = 1;
		cur.isOnGround = false;
		cur.hasFlipped = true;
		cur.lastControls.jump = 1.f;
		cur.lastControls.pitch = -1.f;
		cur.lastControls.boost = 1.f;
		cur.boost = 95.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 9;
		state.lastTickCount = 108;
		cur.lastControls.pitch = 1.f;
		cur.boost = 90.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 17;
		state.lastTickCount = 180;
		cur.isOnGround = true;
		cur.isSupersonic = true;
		cur.vel = Vec(0.f, 2250.f, 0.f);
		CHECK(sf.GetReward(cur, state, false) == 0.f);

		// 4. Uncancelled diagonal flip -> 0.0f.
		sf.Reset(state);
		prev = makeBase();
		cur = prev;
		state.lastTickCount = 100;
		cur.prev = &prev;
		cur.updateCounter = 1;
		cur.isOnGround = false;
		cur.hasFlipped = true;
		cur.lastControls.jump = 1.f;
		cur.lastControls.pitch = -1.f;
		cur.lastControls.yaw = 0.6f;
		cur.lastControls.boost = 1.f;
		cur.boost = 95.f;
		sf.GetReward(cur, state, false);
		prev = cur;
		cur.prev = &prev;
		cur.updateCounter = 9;
		state.lastTickCount = 180;
		cur.isOnGround = true;
		cur.isSupersonic = true;
		cur.vel = Vec(0.f, 2250.f, 0.f);
		cur.lastControls.pitch = -1.f;
		CHECK(sf.GetReward(cur, state, false) == 0.f);

		// 5. Boost-only supersonic (no dodge) -> 0.0f.
		sf.Reset(state);
		prev = makeBase();
		cur = prev;
		state.lastTickCount = 100;
		cur.prev = &prev;
		cur.updateCounter = 1;
		cur.lastControls.boost = 1.f;
		cur.isSupersonic = true;
		cur.vel = Vec(0.f, 2250.f, 0.f);
		CHECK(sf.GetReward(cur, state, false) == 0.f);
	}

	return 0;
}
