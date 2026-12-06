#include "EnvSet.h"
#include "../Rewards/ZeroSumReward.h"
#include <cmath>
#include <cstring>

template<bool RLGC::PlayerEventState::* DATA_VAR>
void IncPlayerCounter(Car* car, void* userInfoPtr) {
	if (!car)
		return;

	auto userInfo = (RLGC::EnvSet::CallbackUserInfo*)userInfoPtr;

	auto& gs = userInfo->envSet->state.gameStates[userInfo->arenaIdx];
	for (auto& player : gs.players)
		if (player.carId == car->id)
			(player.eventState.*DATA_VAR) = true;
}

void _ShotEventCallback(Arena* arena, Car* shooter, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::shot>(shooter, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::shotPass>(passer, userInfo);
}

void _GoalEventCallback(Arena* arena, Car* scorer, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::goal>(scorer, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::assist>(passer, userInfo);
}

void _SaveEventCallback(Arena* arena, Car* saver, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::save>(saver, userInfo);
}

void _BumpCallback(Arena* arena, Car* bumper, Car* victim, bool isDemo, void* userInfo) {
	if (bumper->team == victim->team)
		return;

	IncPlayerCounter<&RLGC::PlayerEventState::bump>(bumper, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::bumped>(victim, userInfo);

	if (isDemo) {
		IncPlayerCounter<&RLGC::PlayerEventState::demo>(bumper, userInfo);
		IncPlayerCounter<&RLGC::PlayerEventState::demoed>(victim, userInfo);
	}
}

RLGC::EnvSet::EnvSet(const EnvSetConfig& config) : config(config) {

	RG_ASSERT(config.tickSkip > 0);
	RG_ASSERT(config.actionDelay >= 0 && config.actionDelay <= config.tickSkip);
	RG_ASSERT(config.numArenas > 0);

	arenas.resize(config.numArenas, nullptr);
	eventTrackers.resize(config.numArenas, nullptr);
	eventCallbackInfos.resize(config.numArenas, nullptr);
	userInfos.resize(config.numArenas, nullptr);
	rewards.resize(config.numArenas);
	terminalConditions.resize(config.numArenas);
	obsBuilders.resize(config.numArenas, nullptr);
	actionParsers.resize(config.numArenas, nullptr);
	stateSetters.resize(config.numArenas, nullptr);

	auto fnCreateArenas = [&](int idx) {
		auto createResult = config.envCreateFn(idx);
		auto arena = createResult.arena;

		arenas[idx] = arena;

		auto userInfo = new CallbackUserInfo();
		userInfo->arena = arena;
		userInfo->arenaIdx = idx;
		userInfo->envSet = this;
		eventCallbackInfos[idx] = userInfo;
		arena->SetCarBumpCallback(_BumpCallback, userInfo);

		if (arena->gameMode != GameMode::HEATSEEKER) {
			GameEventTracker* tracker = new GameEventTracker({});
			eventTrackers[idx] = tracker;

			tracker->SetShotCallback(_ShotEventCallback, userInfo);
			tracker->SetGoalCallback(_GoalEventCallback, userInfo);
			tracker->SetSaveCallback(_SaveEventCallback, userInfo);
		}

		userInfos[idx] = createResult.userInfo;
		rewards[idx] = std::move(createResult.rewards);
		terminalConditions[idx] = std::move(createResult.terminalConditions);
		obsBuilders[idx] = createResult.obsBuilder;
		actionParsers[idx] = createResult.actionParser;
		stateSetters[idx] = createResult.stateSetter;
	};
	g_ThreadPool.StartBatchedJobs(fnCreateArenas, config.numArenas, false);

	state.Resize(arenas);

	_arenaActionScratch.resize(config.numArenas);
	_arenaRewardScratch.resize(config.numArenas);
	_arenaSubRewardScratch.resize(config.numArenas);
	_rewardZeroSumCache.resize(config.numArenas);
	for (int i = 0; i < config.numArenas; i++) {
		size_t numCars = arenas[i]->_carsVec.size();
		_arenaActionScratch[i].resize(numCars);
		_arenaRewardScratch[i].resize(numCars, 0.0f);
		_arenaSubRewardScratch[i].resize(numCars, 0.0f);
		_rewardZeroSumCache[i].resize(rewards[i].size(), nullptr);
		for (size_t j = 0; j < rewards[i].size(); j++)
			_rewardZeroSumCache[i][j] = dynamic_cast<ZeroSumReward*>(rewards[i][j].reward);
		if (config.saveRewards)
			state.lastRewards[i].resize(rewards[i].size(), 0.0f);
	}

	if (config.numArenas >= 2) {
		const int halfPlayers = state.numPlayers / 2;
		int splitArena = config.numArenas / 2;
		int bestDiff = abs(state.arenaPlayerStartIdx[splitArena] - halfPlayers);
		for (int a = 1; a < config.numArenas; a++) {
			int diff = abs(state.arenaPlayerStartIdx[a] - halfPlayers);
			if (diff < bestDiff) {
				bestDiff = diff;
				splitArena = a;
			}
		}
		int splitPlayer = state.arenaPlayerStartIdx[splitArena];
		groups[0] = { 0, splitArena, 0, splitPlayer };
		groups[1] = { splitArena, config.numArenas, splitPlayer, state.numPlayers };
	} else {
		groups[0] = { 0, config.numArenas, 0, state.numPlayers };
		groups[1] = { config.numArenas, config.numArenas, state.numPlayers, state.numPlayers };
	}

	{
		stateSetters[0]->ResetArena(arenas[0]);
		GameState testState = GameState(arenas[0]);
		testState.userInfo = userInfos[0];
		obsBuilders[0]->Reset(testState);
		obsSize = (int)obsBuilders[0]->BuildObs(testState.players[0], testState).size();
		numActions = actionParsers[0]->GetActionAmount();

		state.obs = DimList2<float>(state.numPlayers, obsSize);
		state.actionMasks = DimList2<uint8_t>(state.numPlayers, numActions);
	}

	g_ThreadPool.StartBatchedJobs(
		[this](int idx) { ResetArenaInternal(idx, 0, nullptr); },
		config.numArenas, false
	);
}

void RLGC::EnvSet::StepArenaFirstHalf(int arenaIdx) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];

	state.prevGameStates[arenaIdx] = gs;
	gs.ResetBeforeStep();

	arena->Step(config.actionDelay);
}

void RLGC::EnvSet::StepArenaSecondHalf(
	int arenaIdx,
	int groupPlayerOffset,
	const GroupStepBuffers* bufs,
	const int* legacyActions,
	bool writePostObsOnTerminal
) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];
	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	const int localPlayerStart = playerStartIdx - groupPlayerOffset;
	const int numArenaPlayers = (int)gs.players.size();

	auto& actions = _arenaActionScratch[arenaIdx];
	actions.resize(numArenaPlayers);
	const auto& carsVec = arena->_carsVec;
	for (int i = 0; i < numArenaPlayers; i++) {
		auto& player = gs.players[i];
		Car* car = carsVec[i];
		int actionIdx = bufs ? (int)bufs->actionPtr[localPlayerStart + i] : legacyActions[playerStartIdx + i];
		Action action = actionParsers[arenaIdx]->ParseAction(actionIdx, player, gs);
		car->controls = (CarControls)action;
		actions[i] = action;
	}

	{
		arena->Step(config.tickSkip - config.actionDelay);

		if (eventTrackers[arenaIdx])
			eventTrackers[arenaIdx]->Update(arena);

		GameState* gsPrev = &state.prevGameStates[arenaIdx];
		if (gsPrev->IsEmpty())
			gsPrev = NULL;

		gs.UpdateFromArena(arena, actions, gsPrev);
	}

	uint8_t terminalType = TerminalType::NOT_TERMINAL;
	{
		for (auto cond : terminalConditions[arenaIdx]) {
			if (cond->IsTerminal(gs)) {
				bool isTrunc = cond->IsTruncation();
				uint8_t curTerminalType = isTrunc ? TerminalType::TRUNCATED : TerminalType::NORMAL;
				if (terminalType == TerminalType::NOT_TERMINAL || curTerminalType == TerminalType::NORMAL)
					terminalType = curTerminalType;
			}
		}
		state.terminals[arenaIdx] = terminalType;
		if (bufs && bufs->terminalPtr) {
			for (int i = 0; i < numArenaPlayers; i++)
				bufs->terminalPtr[localPlayerStart + i] = terminalType;
		}
	}

	for (auto& weighted : rewards[arenaIdx])
		weighted.reward->PreStep(gs);

	{
		auto& allRewards = _arenaRewardScratch[arenaIdx];
		auto& output = _arenaSubRewardScratch[arenaIdx];
		allRewards.resize(numArenaPlayers);
		output.resize(numArenaPlayers);
		const int numRewards = (int)rewards[arenaIdx].size();
		int sampledPlayerIndex = 0;
		if (config.saveRewards && numArenaPlayers > 0) {
			if (config.shuffleRewardSampling) {
				thread_local uint32_t tlRngState = 0x9E3779B9u ^ (uint32_t)std::hash<std::thread::id>{}(std::this_thread::get_id());
				tlRngState ^= tlRngState << 13;
				tlRngState ^= tlRngState >> 17;
				tlRngState ^= tlRngState << 5;
				sampledPlayerIndex = (int)(tlRngState % (uint32_t)numArenaPlayers);
			} else {
				uint32_t lowestID = gs.players[0].carId;
				for (int i = 1; i < numArenaPlayers; i++) {
					if (gs.players[i].carId < lowestID) {
						lowestID = gs.players[i].carId;
						sampledPlayerIndex = i;
					}
				}
			}
		}

		for (int rewardIdx = 0; rewardIdx < numRewards; rewardIdx++) {
			auto& weightedReward = rewards[arenaIdx][rewardIdx];
			weightedReward.reward->GetAllRewardsInto(gs, terminalType, output.data(), numArenaPlayers);
			if (rewardIdx == 0) {
				for (int i = 0; i < numArenaPlayers; i++)
					allRewards[i] = output[i] * weightedReward.weight;
			} else {
				for (int i = 0; i < numArenaPlayers; i++)
					allRewards[i] += output[i] * weightedReward.weight;
			}

			if (config.saveRewards && numArenaPlayers > 0) {
				ZeroSumReward* zeroSum = _rewardZeroSumCache[arenaIdx][rewardIdx];
				state.lastRewards[arenaIdx][rewardIdx] = zeroSum
					? zeroSum->_lastRewards[sampledPlayerIndex]
					: output[sampledPlayerIndex];
			}
		}

		if (numRewards == 0)
			std::fill(allRewards.begin(), allRewards.end(), 0.0f);

		if (bufs && bufs->rewardPtr) {
			for (int i = 0; i < numArenaPlayers; i++)
				bufs->rewardPtr[localPlayerStart + i] = allRewards[i];
		} else {
			for (int i = 0; i < numArenaPlayers; i++)
				state.rewards[playerStartIdx + i] = allRewards[i];
		}
	}

	const bool needPostObs = (terminalType != TerminalType::NORMAL) || writePostObsOnTerminal;
	if (needPostObs) {
		for (int i = 0; i < numArenaPlayers; i++) {
			float* dstObs = (bufs && bufs->obsPtr)
				? (bufs->obsPtr + (size_t)(localPlayerStart + i) * obsSize)
				: (state.obs.data.data() + (size_t)(playerStartIdx + i) * obsSize);
			obsBuilders[arenaIdx]->BuildObsInto(gs.players[i], gs, dstObs, obsSize);
		}

		if (terminalType == TerminalType::NOT_TERMINAL) {
			for (int i = 0; i < numArenaPlayers; i++) {
				uint8_t* dstMask = (bufs && bufs->actionMaskPtr)
					? (bufs->actionMaskPtr + (size_t)(localPlayerStart + i) * numActions)
					: (state.actionMasks.data.data() + (size_t)(playerStartIdx + i) * numActions);
				actionParsers[arenaIdx]->GetActionMaskInto(gs.players[i], gs, dstMask, numActions);
			}
		}
	}
}

void RLGC::EnvSet::ResetArenaInternal(int index, int groupPlayerOffset, const GroupStepBuffers* bufs) {
	stateSetters[index]->ResetArena(arenas[index]);
	auto& curState = state.gameStates[index];
	curState.ResetBeforeStep();
	curState.UpdateFromArena(arenas[index], nullptr, 0, nullptr);
	curState.userInfo = userInfos[index];

	if (eventTrackers[index])
		eventTrackers[index]->ResetPersistentInfo();

	obsBuilders[index]->Reset(curState);
	for (auto& cond : terminalConditions[index])
		cond->Reset(curState);
	for (auto& weightedReward : rewards[index])
		weightedReward.reward->Reset(curState);

	const int playerStartIdx = state.arenaPlayerStartIdx[index];
	const int localPlayerStart = playerStartIdx - groupPlayerOffset;
	const int numArenaPlayers = (int)curState.players.size();

	for (int i = 0; i < numArenaPlayers; i++) {
		float* dstObs = (bufs && bufs->obsPtr)
			? (bufs->obsPtr + (size_t)(localPlayerStart + i) * obsSize)
			: (state.obs.data.data() + (size_t)(playerStartIdx + i) * obsSize);
		obsBuilders[index]->BuildObsInto(curState.players[i], curState, dstObs, obsSize);

		uint8_t* dstMask = (bufs && bufs->actionMaskPtr)
			? (bufs->actionMaskPtr + (size_t)(localPlayerStart + i) * numActions)
			: (state.actionMasks.data.data() + (size_t)(playerStartIdx + i) * numActions);
		actionParsers[index]->GetActionMaskInto(curState.players[i], curState, dstMask, numActions);
	}

	state.prevGameStates[index].MakeEmpty();
	state.terminals[index] = TerminalType::NOT_TERMINAL;
}

void RLGC::EnvSet::WriteGroupInitialObs(int groupIdx, const GroupStepBuffers& bufs) {
	const auto& g = groups[groupIdx];
	if (g.NumArenas() <= 0)
		return;

	g_ThreadPool.StartBatchedJobsRange(g.arenaStart, g.NumArenas(), [&](int arenaIdx) {
		auto& gs = state.gameStates[arenaIdx];
		const int localPlayerStart = state.arenaPlayerStartIdx[arenaIdx] - g.playerStart;
		for (int i = 0; i < (int)gs.players.size(); i++) {
			obsBuilders[arenaIdx]->BuildObsInto(gs.players[i], gs, bufs.obsPtr + (size_t)(localPlayerStart + i) * obsSize, obsSize);
			actionParsers[arenaIdx]->GetActionMaskInto(gs.players[i], gs, bufs.actionMaskPtr + (size_t)(localPlayerStart + i) * numActions, numActions);
		}
	}, false);
}

void RLGC::EnvSet::StepGroupFirstHalf(int groupIdx, bool async) {
	const auto& g = groups[groupIdx];
	g_ThreadPool.StartBatchedJobsRange(g.arenaStart, g.NumArenas(), [this](int arenaIdx) {
		StepArenaFirstHalf(arenaIdx);
	}, async);
}

void RLGC::EnvSet::StepGroupSecondHalf(int groupIdx, const GroupStepBuffers& bufs, bool writePostObsOnTerminal, bool async) {
	const auto& g = groups[groupIdx];
	g_ThreadPool.StartBatchedJobsRange(
		g.arenaStart,
		g.NumArenas(),
		[this, g, bufs, writePostObsOnTerminal](int arenaIdx) {
			StepArenaSecondHalf(arenaIdx, g.playerStart, &bufs, nullptr, writePostObsOnTerminal);
		},
		async
	);
}

void RLGC::EnvSet::ResetGroup(int groupIdx, const GroupStepBuffers& bufs, bool async) {
	const auto& g = groups[groupIdx];
	bool anyTerminal = false;
	for (int i = g.arenaStart; i < g.arenaEnd; i++) {
		if (state.terminals[i]) {
			anyTerminal = true;
			break;
		}
	}
	if (!anyTerminal)
		return;

	g_ThreadPool.StartBatchedJobsRange(
		g.arenaStart,
		g.NumArenas(),
		[this, g, bufs](int arenaIdx) {
			if (state.terminals[arenaIdx])
				ResetArenaInternal(arenaIdx, g.playerStart, &bufs);
		},
		async
	);
}

void RLGC::EnvSet::ResetAndStepFirstHalf(const GroupStepBuffers& bufs, bool async) {
	g_ThreadPool.StartBatchedJobsRange(
		0,
		(int)arenas.size(),
		[this, bufs](int arenaIdx) {
			if (state.terminals[arenaIdx])
				ResetArenaInternal(arenaIdx, 0, &bufs);
			StepArenaFirstHalf(arenaIdx);
		},
		async
	);
}

void RLGC::EnvSet::AdvanceRangeFused(
	int arenaStart,
	int arenaCount,
	int playerOffset,
	const GroupStepBuffers& bufs,
	int64_t stepIdx,
	int64_t activePlayers,
	int maxEpisodeLength,
	const int* playerToRealSlot,
	int32_t* episodeStepCounts,
	float* truncObsPtr,
	int64_t* truncIdxPtr,
	std::atomic<int64_t>& truncCount,
	int64_t maxTruncSlots,
	bool writePostObsOnTerminal,
	bool resetTerminals,
	bool stepFirstHalfAfter,
	bool async
) {
	g_ThreadPool.StartBatchedJobsRange(
		arenaStart,
		arenaCount,
		[=, &truncCount](int arenaIdx) {
			StepArenaSecondHalf(arenaIdx, playerOffset, &bufs, nullptr, writePostObsOnTerminal);

			const uint8_t envTerm = state.terminals[arenaIdx];
			const int startP = state.arenaPlayerStartIdx[arenaIdx];
			const int numArenaPlayers = (int)state.gameStates[arenaIdx].players.size();

			bool arenaTimedOut = false;
			for (int p = 0; p < numArenaPlayers; p++) {
				const int globalP = startP + p;
				const int localP = globalP - playerOffset;
				const int realSlot = playerToRealSlot[globalP];

				episodeStepCounts[globalP]++;
				uint8_t finalTerm = envTerm;

				if (finalTerm == TerminalType::NOT_TERMINAL && maxEpisodeLength > 0 && episodeStepCounts[globalP] >= maxEpisodeLength) {
					finalTerm = TerminalType::TRUNCATED;
					arenaTimedOut = true;
					if (realSlot >= 0 && bufs.terminalPtr)
						bufs.terminalPtr[localP] = finalTerm;
				}

				if (finalTerm == TerminalType::TRUNCATED && truncObsPtr && realSlot >= 0) {
					int64_t slot = truncCount.fetch_add(1, std::memory_order_relaxed);
					if (slot < maxTruncSlots) {
						std::memcpy(
							truncObsPtr + (size_t)slot * obsSize,
							bufs.obsPtr + (size_t)localP * obsSize,
							(size_t)obsSize * sizeof(float)
						);
						truncIdxPtr[slot] = stepIdx * activePlayers + realSlot;
					}
				}
			}

			if (arenaTimedOut && envTerm == TerminalType::NOT_TERMINAL)
				state.terminals[arenaIdx] = TerminalType::TRUNCATED;

			const bool arenaShouldReset = (envTerm != TerminalType::NOT_TERMINAL) || arenaTimedOut;
			if (arenaShouldReset) {
				for (int p = 0; p < numArenaPlayers; p++)
					episodeStepCounts[startP + p] = 0;

				if (resetTerminals)
					ResetArenaInternal(arenaIdx, playerOffset, &bufs);
			}

			if (stepFirstHalfAfter)
				StepArenaFirstHalf(arenaIdx);
		},
		async
	);
}

void RLGC::EnvSet::AdvanceGroupFused(
	int groupIdx,
	const GroupStepBuffers& bufs,
	int64_t stepIdx,
	int64_t activePlayers,
	int maxEpisodeLength,
	const int* playerToRealSlot,
	int32_t* episodeStepCounts,
	float* truncObsPtr,
	int64_t* truncIdxPtr,
	std::atomic<int64_t>& truncCount,
	int64_t maxTruncSlots,
	bool stepFirstHalfAfter,
	bool async
) {
	const auto& g = groups[groupIdx];
	AdvanceRangeFused(
		g.arenaStart, g.NumArenas(), g.playerStart,
		bufs, stepIdx, activePlayers, maxEpisodeLength,
		playerToRealSlot, episodeStepCounts,
		truncObsPtr, truncIdxPtr, truncCount, maxTruncSlots,
		/*writePostObsOnTerminal=*/false, /*resetTerminals=*/true,
		stepFirstHalfAfter, async
	);
}

void RLGC::EnvSet::StepFirstHalf(bool async) {
	g_ThreadPool.StartBatchedJobsRange(0, (int)arenas.size(), [this](int arenaIdx) {
		StepArenaFirstHalf(arenaIdx);
	}, async);
}

void RLGC::EnvSet::StepSecondHalf(const IList& actionIndices, bool async) {
	const int* actPtr = actionIndices.data();
	g_ThreadPool.StartBatchedJobsRange(0, (int)arenas.size(), [this, actPtr](int arenaIdx) {
		StepArenaSecondHalf(arenaIdx, 0, nullptr, actPtr, true);
	}, async);
}

void RLGC::EnvSet::ResetArena(int index) {
	ResetArenaInternal(index, 0, nullptr);
}

void RLGC::EnvSet::Reset() {
	for (int i = 0; i < (int)arenas.size(); i++)
		if (state.terminals[i])
			g_ThreadPool.StartJobAsync([this, i]() { ResetArenaInternal(i, 0, nullptr); });
	g_ThreadPool.WaitUntilDone();
}
