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

	CHECK(IsEnabledPhase(1));
	CHECK(IsEnabledPhase(2));
	CHECK(IsEnabledPhase(3));
	CHECK(IsEnabledPhase(4));
	CHECK(IsEnabledPhase(5));
	CHECK(!IsEnabledPhase(0));
	CHECK(!IsEnabledPhase(6));
	CHECK(ParsePhaseArg("1") == 1);
	CHECK(ParsePhaseArg("2") == 2);
	CHECK(ParsePhaseArg("3") == 3);
	CHECK(ParsePhaseArg("4") == 4);
	CHECK(ParsePhaseArg("5") == 5);
	CHECK(ParsePhaseArg("9") == 0);
	CHECK(BoundedRunTimesteps(0) == kCurrentRunTimesteps);
	CHECK(BoundedRunTimesteps(-5) == kCurrentRunTimesteps);
	CHECK(BoundedRunTimesteps(500'000'000) == 500'000'000ULL);
	CHECK(BoundedRunTimesteps(2'000'000'000) == 2'000'000'000ULL);
	CHECK(BoundedRunTimesteps(70'000'000'000ULL) == kCurrentRunTimesteps);
	const auto phaseOneRewards = GetEarlyPhaseRewardWeights(1);
	CHECK(phaseOneRewards.touchBall == 50.f);
	CHECK(phaseOneRewards.goalWeight == 0.f);
	CHECK(phaseOneRewards.airTouch == 0.f);
	const auto phaseTwoRewards = GetEarlyPhaseRewardWeights(2);
	CHECK(phaseTwoRewards.touchBall == 3.f);
	CHECK(phaseTwoRewards.speedTowardBall == 0.f);
	CHECK(phaseTwoRewards.faceBall == 0.f);
	CHECK(phaseTwoRewards.inAir == 0.f);
	CHECK(phaseTwoRewards.ballVelocityTowardGoal == 0.f);
	CHECK(phaseTwoRewards.goalWeight == 80.f);
	CHECK(phaseTwoRewards.concedeScale == -0.8f);
	CHECK(phaseTwoRewards.airTouch == 5.f);

	CHECK(kPhase1Timesteps == 100'000'000ULL);
	CHECK(kPhase1_5Timesteps == 10'000'000'000ULL);
	CHECK(EffectivePhaseAt(1, 0, true) == 1);
	CHECK(EffectivePhaseAt(1, kPhase1Timesteps - 1, true) == 1);
	CHECK(EffectivePhaseAt(1, kPhase1Timesteps, true) == kPhase1_5Id);
	CHECK(EffectivePhaseAt(1, kPhase1_5Timesteps - 1, true) == kPhase1_5Id);
	CHECK(EffectivePhaseAt(1, kPhase1_5Timesteps, true) == 2);
	CHECK(EffectivePhaseAt(kPhase1_5Id, kPhase1_5Timesteps - 1, true) == kPhase1_5Id);
	CHECK(EffectivePhaseAt(kPhase1_5Id, kPhase1_5Timesteps, true) == 2);
	CHECK(EffectivePhaseAt(1, kPhase1Timesteps, false) == 1);
	CHECK(EffectivePhaseAt(2, 0, true) == 2);
	CHECK(kCurrentRunTimesteps == 60'000'000'000ULL);
	CHECK(PhaseRunLimitTimesteps(1, kCurrentRunTimesteps, true) == kPhase1Timesteps);
	CHECK(PhaseRunLimitTimesteps(kPhase1_5Id, kCurrentRunTimesteps, true) == kPhase1_5Timesteps);
	CHECK(PhaseRunLimitTimesteps(1, 50'000'000ULL, true) == 50'000'000ULL);
	CHECK(PhaseRunLimitTimesteps(1, kCurrentRunTimesteps, false) == kCurrentRunTimesteps);
	CHECK(PhaseRunLimitTimesteps(2, kCurrentRunTimesteps, true) == kCurrentRunTimesteps);

	CHECK(ModeAt(0) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps - 1) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps) == GameMode::TwoVTwo);
	CHECK(kCheckpointTimesteps == 5'000'000ULL);
	CHECK(kEvalTimesteps == 75'000'000ULL);
	CHECK(kPhase2CriticDropTimesteps == 8'000'000'000ULL);
	CHECK(kPhase2PolicyLR == 0.8e-4f);
	CHECK(kPhase2EarlyCriticLR == 2.0e-4f);
	CHECK(ScheduledWaveDashWeight(30'000'000'000ULL) == 6.0f);
	CHECK(ScheduledWaveDashWeight(kDashBoostStartTimesteps) == 20.0f);
	CHECK(ScheduledWaveDashWeight(kDashBoostEndTimesteps - 1) == 20.0f);
	CHECK(ScheduledWaveDashWeight(kDashBoostEndTimesteps) == 6.0f);
	CHECK(ScheduledWallWaveDashWeight(30'000'000'000ULL) == 3.0f);
	CHECK(ScheduledWallWaveDashWeight(kDashBoostStartTimesteps) == 10.0f);
	CHECK(ScheduledWallWaveDashWeight(kDashBoostEndTimesteps - 1) == 10.0f);
	CHECK(ScheduledWallWaveDashWeight(kDashBoostEndTimesteps) == 3.0f);
	CHECK(IsNumericCheckpointName("5000000"));
	CHECK(!IsNumericCheckpointName("5000000.tmp"));
	CHECK(!IsNumericCheckpointName(""));

	CHECK(!CrossedCheckpoint(0, kCheckpointTimesteps - 1, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 1,
		kCheckpointTimesteps, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 100,
		kCheckpointTimesteps + 100, kCheckpointTimesteps));
	CHECK(!CrossedCheckpoint(kCheckpointTimesteps + 1,
		kCheckpointTimesteps * 2 - 1, kCheckpointTimesteps));

	CHECK(Phase2CriticLR(0) == kPhase2EarlyCriticLR);
	CHECK(Phase2CriticLR(kPhase2CriticDropTimesteps - 1) == kPhase2EarlyCriticLR);
	CHECK(Phase2CriticLR(kPhase2CriticDropTimesteps) == kPhase2PolicyLR);
	CHECK(Phase2CriticLR(30'000'000'000ULL) == kPhase2PolicyLR);

	CHECK(ScheduledEntropyScale(0) == kEntropyScaleStart);
	CHECK(ScheduledEntropyScale(kEntropyDecayStartTimesteps) == kEntropyScaleStart);
	CHECK(ScheduledEntropyScale(20'000'000'000ULL) > kEntropyScaleEnd);
	CHECK(ScheduledEntropyScale(20'000'000'000ULL) < kEntropyScaleStart);
	CHECK(ScheduledEntropyScale(kEntropyDecayEndTimesteps) == kEntropyScaleEnd);
	CHECK(ScheduledEntropyScale(40'000'000'000ULL) == kEntropyScaleEnd);

	CHECK(kTeamSpiritRampStartTimesteps == 20'080'000'000ULL);
	CHECK(kTeamSpiritRampLengthTimesteps == 7'500'000'000ULL);
	CHECK(kTeamSpiritRampEndTimesteps == 27'580'000'000ULL);
	CHECK(kTeamSpiritStart == 0.2f);
	CHECK(kTeamSpiritEnd == 0.6f);
	CHECK(ScheduledTeamSpirit(18'000'000'000ULL) == 0.2f);
	CHECK(ScheduledTeamSpirit(20'080'000'000ULL) == 0.2f);
	CHECK(std::abs(ScheduledTeamSpirit(23'830'000'000ULL) - 0.4f) < 1e-6f);
	CHECK(ScheduledTeamSpirit(27'580'000'000ULL) == 0.6f);
	CHECK(ScheduledTeamSpirit(50'000'000'000ULL) == 0.6f);

	CHECK(kMixedSplitChangeTimesteps == 27'580'000'000ULL);
	CHECK(MixedMode1v1Fraction(0) == 0.4);
	CHECK(MixedMode1v1Fraction(kMixedSplitChangeTimesteps - 1) == 0.4);
	CHECK(MixedMode1v1Fraction(kMixedSplitChangeTimesteps) == 0.5);
	CHECK(MixedMode1v1Fraction(50'000'000'000ULL) == 0.5);
	return 0;
}
