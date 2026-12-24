#include "TrainingSchedule.h"

#include <cmath>
#include <iostream>

#define CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

int main() {
	using namespace Carnage::Training;

	for (int p = 0; p <= 9; p++) {
		CHECK(IsEnabledPhase(p));
	}
	CHECK(!IsEnabledPhase(-1));
	CHECK(!IsEnabledPhase(10));

	CHECK(ParsePhaseArg("0") == 0);
	CHECK(ParsePhaseArg("1") == 1);
	CHECK(ParsePhaseArg("2") == 2);
	CHECK(ParsePhaseArg("5") == 5);
	CHECK(ParsePhaseArg("9") == 9);
	CHECK(ParsePhaseArg("10") == -1);
	CHECK(ParsePhaseArg("abc") == -1);

	CHECK(kCurrentRunTimesteps == 500'000'000'000ULL);
	CHECK(kCheckpointTimesteps == 100'000'000ULL);
	CHECK(kCheckpointsToKeep == 20);
	CHECK(kMaxOldVersions == 32);
	CHECK(kPPOEpochs == 1);
	CHECK(kPPOMiniBatchSize == 50'000);
	CHECK(std::abs(kPPOClipRange - 0.2f) < 1e-6f);
	CHECK(std::abs(kGAELambda - 0.95f) < 1e-6f);
	CHECK(std::abs(kConcedeScale - (-0.8f)) < 1e-6f);

	CHECK(BoundedRunTimesteps(0) == kCurrentRunTimesteps);
	CHECK(BoundedRunTimesteps(-5) == kCurrentRunTimesteps);
	CHECK(BoundedRunTimesteps(500'000'000) == 500'000'000ULL);
	CHECK(BoundedRunTimesteps(600'000'000'000ULL) == kCurrentRunTimesteps);

	// Verify P0-P9 hyperparameters against the 500B training plan table.
	const auto p0 = GetPhaseHyperparameters(0);
	CHECK(p0.lr == 2e-4f && p0.gamma == 0.99f && p0.entropyScale == 0.035f);
	CHECK(p0.timestepsPerIteration == 50'000 && p0.oldVersionChance == 0.f && p0.teamSpirit == 0.f && p0.twoVTwoShare == 0.0);
	CHECK(p0.tsPerVersion == 100'000'000ULL);

	const auto p1 = GetPhaseHyperparameters(1);
	CHECK(p1.lr == 1.5e-4f && p1.gamma == 0.99f && p1.entropyScale == 0.035f);
	CHECK(p1.timestepsPerIteration == 100'000 && p1.oldVersionChance == 0.f && p1.teamSpirit == 0.f && p1.twoVTwoShare == 0.0);
	CHECK(p1.tsPerVersion == 100'000'000ULL);

	const auto p2 = GetPhaseHyperparameters(2);
	CHECK(p2.lr == 1e-4f && p2.gamma == 0.993f && p2.entropyScale == 0.035f);
	CHECK(p2.timestepsPerIteration == 200'000 && p2.oldVersionChance == 0.15f && p2.teamSpirit == 0.f && p2.twoVTwoShare == 0.10);
	CHECK(p2.tsPerVersion == 250'000'000ULL);

	const auto p3 = GetPhaseHyperparameters(3);
	CHECK(p3.lr == 8e-5f && p3.gamma == 0.995f && p3.entropyScale == 0.035f);
	CHECK(p3.timestepsPerIteration == 300'000 && p3.oldVersionChance == 0.15f && p3.teamSpirit == 0.f && p3.twoVTwoShare == 0.10);
	CHECK(p3.tsPerVersion == 500'000'000ULL);

	const auto p4 = GetPhaseHyperparameters(4);
	CHECK(p4.lr == 6e-5f && p4.gamma == 0.996f && p4.entropyScale == 0.035f);
	CHECK(p4.timestepsPerIteration == 300'000 && p4.oldVersionChance == 0.15f && p4.teamSpirit == 0.f && p4.twoVTwoShare == 0.10);
	CHECK(p4.tsPerVersion == 1'000'000'000ULL);

	const auto p5 = GetPhaseHyperparameters(5);
	CHECK(p5.lr == 4e-5f && p5.gamma == 0.997f && p5.entropyScale == 0.030f);
	CHECK(p5.timestepsPerIteration == 400'000 && p5.oldVersionChance == 0.20f && p5.teamSpirit == 0.f && p5.twoVTwoShare == 0.10);
	CHECK(p5.tsPerVersion == 2'000'000'000ULL);

	const auto p6 = GetPhaseHyperparameters(6);
	CHECK(p6.lr == 2e-5f && p6.gamma == 0.9975f && p6.entropyScale == 0.025f);
	CHECK(p6.timestepsPerIteration == 600'000 && p6.oldVersionChance == 0.20f && p6.teamSpirit == 0.f && p6.twoVTwoShare == 0.10);
	CHECK(p6.tsPerVersion == 3'000'000'000ULL);

	const auto p7 = GetPhaseHyperparameters(7);
	CHECK(p7.lr == 6e-5f && p7.gamma == 0.996f && p7.entropyScale == 0.032f);
	CHECK(p7.timestepsPerIteration == 400'000 && p7.oldVersionChance == 0.10f && p7.teamSpirit == 0.3f && p7.twoVTwoShare == 0.80);
	CHECK(p7.tsPerVersion == 500'000'000ULL);

	const auto p8 = GetPhaseHyperparameters(8);
	CHECK(p8.lr == 4e-5f && p8.gamma == 0.997f && p8.entropyScale == 0.030f);
	CHECK(p8.timestepsPerIteration == 400'000 && p8.oldVersionChance == 0.20f && p8.teamSpirit == 0.6f && p8.twoVTwoShare == 0.80);
	CHECK(p8.tsPerVersion == 2'000'000'000ULL);

	const auto p9 = GetPhaseHyperparameters(9);
	CHECK(p9.lr == 2e-5f && p9.gamma == 0.9975f && p9.entropyScale == 0.025f);
	CHECK(p9.timestepsPerIteration == 600'000 && p9.oldVersionChance == 0.20f && p9.teamSpirit == 0.9f && p9.twoVTwoShare == 0.80);
	CHECK(p9.tsPerVersion == 3'000'000'000ULL);

	// Verify 1v1 and 2v2 reward weights against the 500B training plan tables.
	const auto r0 = GetPhaseRewardWeights(0);
	CHECK(r0.inAir == 0.15f && r0.faceBall == 1.0f && r0.speedTowardBall == 5.0f && r0.anyTouch == 50.0f && r0.goalWeight == 0.f);

	const auto r1 = GetPhaseRewardWeights(1);
	CHECK(r1.inAir == 0.15f && r1.faceBall == 0.25f && r1.speedTowardBall == 4.0f && r1.anyTouch == 0.f);
	CHECK(r1.strongTouch == 60.0f && r1.ballToGoal == 2.0f && r1.kickoffSpeed == 2.0f && r1.boostPickup == 10.0f && r1.saveBoost == 0.2f && r1.goalWeight == 100.0f);

	const auto r2 = GetPhaseRewardWeights(2);
	CHECK(r2.inAir == 0.10f && r2.faceBall == 0.25f && r2.speedTowardBall == 2.0f);
	CHECK(r2.strongTouch == 50.0f && r2.airTouch == 20.0f && r2.aerialChase == 1.5f);
	CHECK(r2.bump == 10.0f && r2.demo == 30.0f && r2.goalWeight == 150.0f);

	const auto r3 = GetPhaseRewardWeights(3);
	CHECK(r3.airTouch == 40.0f && r3.aerialChase == 1.0f && r3.airDribble == 10.0f && r3.saveBoost == 0.4f);

	const auto r4 = GetPhaseRewardWeights(4);
	CHECK(r4.airDribble == 20.0f && r4.flipReset == 15.0f && r4.flipResetShot == 40.0f && r4.flipResetOpponentScale == 0.0f);

	const auto r5 = GetPhaseRewardWeights(5);
	CHECK(r5.inAir == 0.f && r5.faceBall == 0.f && r5.speedTowardBall == 0.25f && r5.aerialChase == 0.f);
	CHECK(r5.flipReset == 8.0f && r5.flipResetShot == 30.0f && r5.flipResetOpponentScale == 1.0f && r5.goalWeight == 200.0f);

	const auto r6 = GetPhaseRewardWeights(6);
	CHECK(r6.speedTowardBall == 0.f && r6.strongTouch == 20.0f && r6.goalWeight == 250.0f && r6.bump == 8.0f && r6.demo == 25.0f);

	// 2v2 phases: shaping rewards off.
	for (int p = 7; p <= 9; p++) {
		const auto rw = GetPhaseRewardWeights(p);
		CHECK(rw.inAir == 0.f && rw.faceBall == 0.f && rw.speedTowardBall == 0.f && rw.anyTouch == 0.f && rw.aerialChase == 0.f);
		CHECK(rw.flipResetOpponentScale == 1.0f);
	}
	const auto r7 = GetPhaseRewardWeights(7);
	CHECK(r7.saveBoost == 0.5f && r7.flipResetShot == 25.0f && r7.goalWeight == 150.0f);
	const auto r8 = GetPhaseRewardWeights(8);
	CHECK(r8.saveBoost == 0.5f && r8.airTouch == 15.0f && r8.airDribble == 8.0f && r8.goalWeight == 200.0f);
	const auto r9 = GetPhaseRewardWeights(9);
	CHECK(r9.saveBoost == 0.4f && r9.flipResetShot == 20.0f && r9.goalWeight == 250.0f);

	// Phase boundaries and auto-phase advancement.
	CHECK(PhaseAtTimesteps(0) == 0);
	CHECK(PhaseAtTimesteps(kPhase0EndTimesteps - 1) == 0);
	CHECK(PhaseAtTimesteps(kPhase0EndTimesteps) == 1);
	CHECK(PhaseAtTimesteps(kPhase1EndTimesteps) == 2);
	CHECK(PhaseAtTimesteps(kPhase2EndTimesteps) == 3);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps) == 4);
	CHECK(PhaseAtTimesteps(kPhase4EndTimesteps) == 5);
	CHECK(PhaseAtTimesteps(kPhase5EndTimesteps) == 6);
	CHECK(PhaseAtTimesteps(kPhase6EndTimesteps) == 7);
	CHECK(PhaseAtTimesteps(kPhase7EndTimesteps) == 8);
	CHECK(PhaseAtTimesteps(kPhase8EndTimesteps) == 9);
	CHECK(PhaseAtTimesteps(kPhase9EndTimesteps) == 9);

	CHECK(EffectivePhaseAt(0, kPhase1EndTimesteps, true) == 2);
	CHECK(EffectivePhaseAt(5, kPhase1EndTimesteps, true) == 5);
	CHECK(EffectivePhaseAt(0, kPhase1EndTimesteps, false) == 0);
	CHECK(PhaseRunLimitTimesteps(0, kCurrentRunTimesteps, true) == kPhase0EndTimesteps);
	CHECK(PhaseRunLimitTimesteps(1, 500'000'000ULL, true) == 500'000'000ULL);
	CHECK(PhaseRunLimitTimesteps(0, kCurrentRunTimesteps, false) == kCurrentRunTimesteps);
	CHECK(PhaseRunLimitTimesteps(9, kCurrentRunTimesteps, true) == kCurrentRunTimesteps);

	CHECK(ModeAt(0) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps - 1) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps) == GameMode::TwoVTwo);

	CHECK(ScheduledTeamSpirit(0) == 0.0f);
	CHECK(ScheduledTeamSpirit(kPhase6EndTimesteps) == 0.3f);
	CHECK(ScheduledTeamSpirit(kPhase7EndTimesteps) == 0.6f);
	CHECK(ScheduledTeamSpirit(kPhase8EndTimesteps) == 0.9f);

	CHECK(std::abs(MixedMode1v1Fraction(0) - 1.0) < 1e-9);
	CHECK(std::abs(MixedMode1v1Fraction(kPhase1EndTimesteps) - 0.9) < 1e-9);
	CHECK(std::abs(MixedMode1v1Fraction(kPhase6EndTimesteps) - 0.2) < 1e-9);

	CHECK(IsNumericCheckpointName("100000000"));
	CHECK(!IsNumericCheckpointName("100000000.tmp"));
	CHECK(!IsNumericCheckpointName(""));

	CHECK(!CrossedCheckpoint(0, kCheckpointTimesteps - 1, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 1, kCheckpointTimesteps, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 100, kCheckpointTimesteps + 100, kCheckpointTimesteps));
	CHECK(!CrossedCheckpoint(kCheckpointTimesteps + 1, kCheckpointTimesteps * 2 - 1, kCheckpointTimesteps));
	return 0;
}
