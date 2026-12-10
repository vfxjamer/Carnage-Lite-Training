#include "TrainingSchedule.h"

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
	CHECK(IsEnabledPhase(5));
	CHECK(!IsEnabledPhase(0));
	CHECK(!IsEnabledPhase(6));
	CHECK(BoundedRunTimesteps(0) == kCurrentRunTimesteps);
	CHECK(BoundedRunTimesteps(500'000'000) == 500'000'000ULL);
	CHECK(BoundedRunTimesteps(2'000'000'000) == 2'000'000'000ULL);
	CHECK(BoundedRunTimesteps(40'000'000'000ULL) == kCurrentRunTimesteps);
	const auto phaseOneRewards = GetEarlyPhaseRewardWeights(1);
	CHECK(phaseOneRewards.touchBall == 50.f);
	CHECK(phaseOneRewards.goalWeight == 0.f);
	CHECK(phaseOneRewards.airTouch == 0.f);
	const auto phaseTwoRewards = GetEarlyPhaseRewardWeights(2);
	CHECK(phaseTwoRewards.touchBall == 1.f);
	CHECK(phaseTwoRewards.speedTowardBall == 0.f);
	CHECK(phaseTwoRewards.faceBall == 0.f);
	CHECK(phaseTwoRewards.inAir == 0.001f);
	CHECK(phaseTwoRewards.ballVelocityTowardGoal == 0.f);
	CHECK(phaseTwoRewards.goalWeight == 40.f);
	CHECK(phaseTwoRewards.concedeScale == -0.8f);
	CHECK(phaseTwoRewards.goalWeight * phaseTwoRewards.concedeScale == -32.f);
	CHECK(phaseTwoRewards.airTouch == 20.f);

	CHECK(ModeAt(0) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps - 1) == GameMode::OneVOne);
	CHECK(ModeAt(kOneVOneTimesteps) == GameMode::TwoVTwo);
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
	return 0;
}
