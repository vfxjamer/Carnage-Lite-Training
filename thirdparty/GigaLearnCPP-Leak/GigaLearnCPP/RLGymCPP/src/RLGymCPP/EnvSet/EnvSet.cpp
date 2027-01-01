#include "EnvSet.h"
#include "../Rewards/ZeroSumReward.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

#ifdef RLGC_ROCKETGPU_SUPPORT
#include "RocketGPUBridge.h"
#include <rocketgpu/rocketgpu.h>
#include <rocketgpu/rocketsim_compat.h>
#include <rocketgpu/rlbotv5.h>
#endif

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
	if (bumper->team == victim->team) {
		IncPlayerCounter<&RLGC::PlayerEventState::teammateBump>(bumper, userInfo);
		IncPlayerCounter<&RLGC::PlayerEventState::teammateBump>(victim, userInfo);
		return;
	}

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

	bool useHostOnlyArenas = false;
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (config.numArenas >= 64 && std::getenv("ROCKETGPU_COLLISION_MESH_DIR")) {
		int devCount = 0;
		if (cudaGetDeviceCount(&devCount) == cudaSuccess && devCount > 0)
			useHostOnlyArenas = true;
	}
#endif

	auto fnCreateArenas = [&](int idx) {
		RocketSim::ScopedHostOnlyArenaCreation hostGuard(useHostOnlyArenas);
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

	InitRocketGPUBackend();
}

void RLGC::EnvSet::StepArenaFirstHalf(int arenaIdx) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];

	state.prevGameStates[arenaIdx] = gs;
	gs.ResetBeforeStep();

	arena->Step(config.actionDelay);
}

void RLGC::EnvSet::EvaluatePostStepArena(
	int arenaIdx,
	int groupPlayerOffset,
	const GroupStepBuffers* bufs,
	bool writePostObsOnTerminal
) {
	auto& gs = state.gameStates[arenaIdx];
	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	const int localPlayerStart = playerStartIdx - groupPlayerOffset;
	const int numArenaPlayers = (int)gs.players.size();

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
		if (config.saveAllPlayerRewards && arenaIdx == 0) {
			state.renderRewardBreakdown.resize(numRewards);
		}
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

			if (config.saveAllPlayerRewards && arenaIdx == 0) {
				auto& item = state.renderRewardBreakdown[rewardIdx];
				item.name = weightedReward.reward->GetName();
				item.playerValues.resize(numArenaPlayers);
				for (int i = 0; i < numArenaPlayers; i++)
					item.playerValues[i] = output[i] * weightedReward.weight;
			}

			if (config.saveRewards && numArenaPlayers > 0) {
				state.lastRewards[arenaIdx][rewardIdx] = output[sampledPlayerIndex];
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

	EvaluatePostStepArena(arenaIdx, groupPlayerOffset, bufs, writePostObsOnTerminal);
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

#ifdef RLGC_ROCKETGPU_SUPPORT
namespace {
	inline void CheckEnvCuda(cudaError_t err, const char* what) {
		if (err != cudaSuccess)
			RG_ERR_CLOSE("EnvSet CUDA error (" << what << "): " << cudaGetErrorString(err));
	}

	struct CudaDeviceScope {
		int prevDevice = 0;
		bool switched = false;

		explicit CudaDeviceScope(int targetDevice) {
			if (cudaGetDevice(&prevDevice) == cudaSuccess && prevDevice != targetDevice) {
				if (cudaSetDevice(targetDevice) == cudaSuccess)
					switched = true;
				else
					cudaGetLastError();
			}
		}

		~CudaDeviceScope() {
			if (switched)
				cudaSetDevice(prevDevice);
		}
	};

	inline rocketgpu::Vec3 ToRGVec(const Vec& v) {
		return rocketgpu::Vec3(v.x, v.y, v.z);
	}

	inline Vec FromRGVec(const rocketgpu::Vec3& v) {
		return Vec(v.x, v.y, v.z);
	}

	inline RotMat FromRGRotMat(const rocketgpu::compat::RotMat& m) {
		return RotMat(FromRGVec(m.forward), FromRGVec(m.right), FromRGVec(m.up));
	}

	inline rocketgpu::compat::RotMat ToRGRotMat(const RotMat& m) {
		rocketgpu::compat::RotMat out;
		out.forward = ToRGVec(m.forward);
		out.right = ToRGVec(m.right);
		out.up = ToRGVec(m.up);
		return out;
	}

	template <typename T>
	struct PinnedHostBuffer {
		T* ptr = nullptr;
		size_t count = 0;
		size_t capacity = 0;
		bool pinned = false;

		PinnedHostBuffer() = default;
		~PinnedHostBuffer() { Free(); }
		PinnedHostBuffer(const PinnedHostBuffer&) = delete;
		PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

		void Reserve(size_t newCap) {
			if (newCap <= capacity)
				return;
			T* newPtr = nullptr;
			bool newPinned = false;
			size_t bytes = newCap * sizeof(T);
			if (cudaHostAlloc(reinterpret_cast<void**>(&newPtr), bytes, cudaHostAllocDefault) == cudaSuccess) {
				newPinned = true;
			} else {
				cudaGetLastError();
				newPtr = static_cast<T*>(std::malloc(bytes));
				if (!newPtr)
					throw std::bad_alloc();
				newPinned = false;
			}
			if (count > 0 && ptr)
				std::memcpy(newPtr, ptr, count * sizeof(T));
			FreeImpl();
			ptr = newPtr;
			pinned = newPinned;
			capacity = newCap;
		}

		void Resize(size_t newCount) {
			if (newCount > capacity) {
				Free();
				if (newCount > 0) {
					T* newPtr = nullptr;
					bool newPinned = false;
					size_t bytes = newCount * sizeof(T);
					if (cudaHostAlloc(reinterpret_cast<void**>(&newPtr), bytes, cudaHostAllocDefault) == cudaSuccess) {
						newPinned = true;
					} else {
						cudaGetLastError();
						newPtr = static_cast<T*>(std::malloc(bytes));
						if (!newPtr)
							throw std::bad_alloc();
						newPinned = false;
					}
					ptr = newPtr;
					pinned = newPinned;
					capacity = newCount;
				}
			}
			count = newCount;
		}

		void ResizeZero(size_t newCount) {
			Resize(newCount);
			if (count > 0 && ptr)
				std::memset(ptr, 0, count * sizeof(T));
		}

		void Clear() { count = 0; }

		void PushBack(const T& val) {
			if (count >= capacity)
				Reserve(std::max<size_t>(64, capacity * 2));
			ptr[count++] = val;
		}

		void Free() {
			FreeImpl();
			count = 0;
			capacity = 0;
		}

		T* data() { return ptr; }
		const T* data() const { return ptr; }
		size_t size() const { return count; }
		bool empty() const { return count == 0; }
		T& operator[](size_t idx) { return ptr[idx]; }
		const T& operator[](size_t idx) const { return ptr[idx]; }

	private:
		void FreeImpl() {
			if (ptr) {
				if (pinned)
					cudaFreeHost(ptr);
				else
					std::free(ptr);
				ptr = nullptr;
			}
			pinned = false;
		}
	};

	struct RocketGPUGroupState {
		int cudaDevice = 0;
		int arenaStart = 0;
		int arenaEnd = 0;
		int numArenas = 0;
		int maxCarsPerEnv = 0;
		int padCount = 0;
		cudaStream_t stream = nullptr;
		std::unique_ptr<rocketgpu::BatchSim> sim;
		rocketgpu::SimConfig simCfg = {};

		int padMap[RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT] = {};
		std::vector<int> rsPadToRgPad;
		std::vector<uint64_t> envTickCounts;
		std::vector<uint64_t> stepStartTicks;

		PinnedHostBuffer<rocketgpu::CarControls> hostControls;
		PinnedHostBuffer<rocketgpu::CarState> hostCars;
		PinnedHostBuffer<rocketgpu::BallState> hostBalls;
		PinnedHostBuffer<rocketgpu::EnvState> hostEnvs;
		PinnedHostBuffer<rocketgpu::BoostPadState> hostPads;

		std::vector<uint8_t> prevBumps;
		std::vector<uint8_t> prevDemos;

		PinnedHostBuffer<int32_t> dirtyEnvIdx;
		PinnedHostBuffer<rocketgpu::BallState> dirtyBalls;
		PinnedHostBuffer<rocketgpu::EnvState> dirtyEnvs;
		PinnedHostBuffer<rocketgpu::BoostPadState> dirtyPads;
		PinnedHostBuffer<int32_t> dirtyCarSlots;
		PinnedHostBuffer<rocketgpu::CarState> dirtyCars;
		PinnedHostBuffer<rocketgpu::CarControls> dirtyControls;
		RLGC::DirtyResetBatchCUDA dirtyCUDA = {};
		std::vector<int> flushArenaIndicesScratch;
		std::vector<int32_t> dirtyCarOffsetsScratch;
		std::vector<uint8_t> dirtyResetMask;

		void FreeHostBuffers() {
			hostControls.Free();
			hostCars.Free();
			hostBalls.Free();
			hostEnvs.Free();
			hostPads.Free();
			dirtyEnvIdx.Free();
			dirtyBalls.Free();
			dirtyEnvs.Free();
			dirtyPads.Free();
			dirtyCarSlots.Free();
			dirtyCars.Free();
			dirtyControls.Free();
		}
	};
}

struct RLGC::RocketGPUEnvBackend {
	int simDevice = 0;
	RocketGPUGroupState groups[2];
	int numGroups = 0;

	void InitGroup(RocketGPUGroupState& gs, RLGC::EnvSet& envSet, int gIdx, int targetDevice) {
		const auto& eg = envSet.groups[gIdx];
		gs.cudaDevice = targetDevice;
		gs.arenaStart = eg.arenaStart;
		gs.arenaEnd = eg.arenaEnd;
		gs.numArenas = eg.NumArenas();
		if (gs.numArenas <= 0)
			return;

		int maxCars = 1;
		for (int a = gs.arenaStart; a < gs.arenaEnd; a++)
			maxCars = std::max(maxCars, (int)envSet.arenas[a]->_carsVec.size());
		gs.maxCarsPerEnv = maxCars;

		CudaDeviceScope devScope(targetDevice);
		if (cudaStreamCreateWithFlags(&gs.stream, cudaStreamNonBlocking) != cudaSuccess)
			RG_ERR_CLOSE("EnvSet: Failed to create CUDA stream for RocketGPU BatchSim");

		rocketgpu::SimConfig cfg = {};
		cfg.mode = rocketgpu::Mode::Soccar;
		cfg.env_count = gs.numArenas;
		cfg.max_cars_per_env = maxCars;
		cfg.tick_dt = 1.0f / 120.0f;
		cfg.enable_boost_pads = 1;
		cfg.enable_car_car_collisions = 1;
		cfg.enable_demos = 1;
		cfg.enable_scoring = 1;
		cfg.no_ball_rot = 1;

		gs.sim = std::make_unique<rocketgpu::BatchSim>(cfg);
		gs.simCfg = gs.sim->config();
		gs.padCount = static_cast<int>(gs.sim->boost_pad_capacity() / static_cast<size_t>(gs.numArenas));

		std::vector<int32_t> counts(gs.numArenas, 0);
		std::vector<rocketgpu::Team> teams(gs.sim->car_capacity(), rocketgpu::Team::Blue);
		for (int localEnv = 0; localEnv < gs.numArenas; localEnv++) {
			const auto& carsVec = envSet.arenas[gs.arenaStart + localEnv]->_carsVec;
			counts[localEnv] = (int32_t)carsVec.size();
			for (size_t c = 0; c < carsVec.size(); c++) {
				teams[(size_t)localEnv * gs.maxCarsPerEnv + c] =
					(carsVec[c]->team == Team::BLUE) ? rocketgpu::Team::Blue : rocketgpu::Team::Orange;
			}
		}
		gs.sim->set_env_car_count(counts.data(), counts.size(), gs.stream);
		gs.sim->set_teams(teams.data(), teams.size(), gs.stream);
		CheckEnvCuda(cudaStreamSynchronize(gs.stream), "InitGroup set_teams sync");

		// Map RocketGPU's pad indices <-> RLGymCPP CommonValues::BOOST_LOCATIONS & RocketSim Arena::_boostPads
		const int numCommonPads = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
		if (gs.simCfg.boost_pad_count != numCommonPads)
			RG_ERR_CLOSE("EnvSet: RocketGPU boost pad count mismatch");

		for (int i = 0; i < numCommonPads; i++) {
			Vec targetPos = RLGC::CommonValues::BOOST_LOCATIONS[i];
			bool found = false;
			for (int j = 0; j < gs.simCfg.boost_pad_count; j++) {
				Vec p = FromRGVec(gs.simCfg.boost_pads[j].pos);
				if (p.DistSq2D(targetPos) < 10.0f) {
					gs.padMap[i] = j;
					found = true;
					break;
				}
			}
			if (!found)
				RG_ERR_CLOSE("EnvSet: Failed to map RocketGPU boost pad " << i);
		}

		const auto& rsPads = envSet.arenas[gs.arenaStart]->_boostPads;
		gs.rsPadToRgPad.resize(rsPads.size(), 0);
		for (size_t i = 0; i < rsPads.size(); i++) {
			Vec rsPos = rsPads[i]->config.pos;
			for (int j = 0; j < gs.simCfg.boost_pad_count; j++) {
				Vec rgPos = FromRGVec(gs.simCfg.boost_pads[j].pos);
				if (rgPos.DistSq2D(rsPos) < 10.0f) {
					gs.rsPadToRgPad[i] = j;
					break;
				}
			}
		}

		gs.envTickCounts.assign(gs.numArenas, 0);
		gs.stepStartTicks.assign(gs.numArenas, 0);
		gs.hostControls.Resize(gs.sim->car_capacity());
		gs.hostCars.Resize(gs.sim->car_capacity());
		gs.hostBalls.Resize(gs.numArenas);
		gs.hostEnvs.Resize(gs.numArenas);
		gs.hostPads.Resize((size_t)gs.numArenas * gs.padCount);
		gs.prevBumps.assign(gs.sim->car_capacity() * 7, 0);
		gs.prevDemos.assign(gs.sim->car_capacity() * 7, 0);
		gs.dirtyResetMask.assign(gs.numArenas, 0);
		gs.flushArenaIndicesScratch.reserve(gs.numArenas);

		// Flush initial arena states to GPU
		gs.flushArenaIndicesScratch.resize(gs.numArenas);
		for (int i = 0; i < gs.numArenas; i++)
			gs.flushArenaIndicesScratch[i] = gs.arenaStart + i;
		FlushResets(gs, envSet, gs.flushArenaIndicesScratch);
		CheckEnvCuda(cudaStreamSynchronize(gs.stream), "InitGroup FlushResets sync");
	}

	void FlushResets(RocketGPUGroupState& gs, RLGC::EnvSet& envSet, const std::vector<int>& dirtyArenas) {
		if (dirtyArenas.empty())
			return;

		CudaDeviceScope devScope(gs.cudaDevice);

		const size_t numDirty = dirtyArenas.size();
		gs.dirtyCarOffsetsScratch.resize(numDirty);
		size_t totalDirtyCars = 0;
		for (size_t di = 0; di < numDirty; di++) {
			gs.dirtyCarOffsetsScratch[di] = (int32_t)totalDirtyCars;
			totalDirtyCars += envSet.arenas[dirtyArenas[di]]->_carsVec.size();
		}

		gs.dirtyEnvIdx.Resize(numDirty);
		gs.dirtyBalls.Resize(numDirty);
		gs.dirtyEnvs.Resize(numDirty);
		gs.dirtyPads.ResizeZero(numDirty * (size_t)gs.padCount);
		gs.dirtyCarSlots.Resize(totalDirtyCars);
		gs.dirtyCars.Resize(totalDirtyCars);
		gs.dirtyControls.Resize(totalDirtyCars);

		auto packDirtyArena = [&](int diInt) {
			const size_t di = (size_t)diInt;
			const int arenaIdx = dirtyArenas[di];
			const int localEnv = arenaIdx - gs.arenaStart;
			Arena* arena = envSet.arenas[arenaIdx];

			gs.dirtyEnvIdx[di] = localEnv;
			gs.envTickCounts[localEnv] = 0;
			gs.stepStartTicks[localEnv] = 0;

			BallState rsBall = arena->ball->GetState();
			rocketgpu::BallState rgBall = {};
			rgBall.pos = ToRGVec(rsBall.pos);
			rgBall.vel = ToRGVec(rsBall.vel);
			rgBall.ang_vel = ToRGVec(rsBall.angVel);
			rgBall.rot = rocketgpu::compat::QuatFromRotMat(ToRGRotMat(rsBall.rotMat));
			rgBall.tick_count_since_update = 0;
			gs.dirtyBalls[di] = rgBall;

			rocketgpu::EnvState rgEnv = {};
			rgEnv.tick = 0;
			rgEnv.car_visit_order_mode = 3;
			rgEnv.car_visit_present_mask = (uint8_t)((1u << arena->_carsVec.size()) - 1u);
			rgEnv.car_visit_order_packed = 0x76543210u;
			rgEnv.last_scored_team = -1;
			gs.dirtyEnvs[di] = rgEnv;

			rocketgpu::BoostPadState* padBase = gs.dirtyPads.data() + di * (size_t)gs.padCount;
			const int bigLimit = std::min(gs.padCount, gs.simCfg.boost_pad_count);
			for (int p = 0; p < bigLimit; p++)
				padBase[p].is_big = gs.simCfg.boost_pads[p].is_big;

			const auto& rsPads = arena->_boostPads;
			const size_t nRsPads = std::min(rsPads.size(), gs.rsPadToRgPad.size());
			for (size_t p = 0; p < nRsPads; p++) {
				int rgIdx = gs.rsPadToRgPad[p];
				auto ps = rsPads[p]->GetState();
				auto& dst = padBase[rgIdx];
				dst.is_active = ps.isActive ? 1 : 0;
				dst.cooldown = ps.cooldown;
			}

			const size_t carBase = (size_t)gs.dirtyCarOffsetsScratch[di];
			for (size_t c = 0; c < arena->_carsVec.size(); c++) {
				const int32_t slot = localEnv * gs.maxCarsPerEnv + (int32_t)c;
				CarState rsCar = arena->_carsVec[c]->GetState();
				rocketgpu::CarState rgCar = {};
				rgCar.pos = ToRGVec(rsCar.pos);
				rocketgpu::compat::SeedCarBasisFromRotMat(rgCar, ToRGRotMat(rsCar.rotMat));
				rgCar.vel = ToRGVec(rsCar.vel);
				rgCar.ang_vel = ToRGVec(rsCar.angVel);
				rgCar.is_on_ground = rsCar.isOnGround ? 1 : 0;
				for (int w = 0; w < 4; w++)
					rgCar.wheels_with_contact[w] = rsCar.wheelsWithContact[w] ? 1 : 0;
				rgCar.has_jumped = rsCar.hasJumped ? 1 : 0;
				rgCar.has_double_jumped = rsCar.hasDoubleJumped ? 1 : 0;
				rgCar.has_flipped = rsCar.hasFlipped ? 1 : 0;
				rgCar.flip_rel_torque = ToRGVec(rsCar.flipRelTorque);
				rgCar.jump_time = rsCar.jumpTime;
				rgCar.flip_time = rsCar.flipTime;
				rgCar.is_flipping = rsCar.isFlipping ? 1 : 0;
				rgCar.is_jumping = rsCar.isJumping ? 1 : 0;
				rgCar.air_time = rsCar.airTime;
				rgCar.air_time_since_jump = rsCar.airTimeSinceJump;
				rgCar.boost = rsCar.boost;
				rgCar.boost_amount = rsCar.boost * 0.01f;
				rgCar.boosting_time = rsCar.timeSpentBoosting;
				rgCar.is_supersonic = rsCar.isSupersonic ? 1 : 0;
				rgCar.supersonic_time = rsCar.supersonicTime;
				rgCar.handbrake_val = rsCar.handbrakeVal;
				rgCar.is_auto_flipping = rsCar.isAutoFlipping ? 1 : 0;
				rgCar.auto_flip_timer = rsCar.autoFlipTimer;
				rgCar.auto_flip_torque_scale = rsCar.autoFlipTorqueScale;
				rgCar.world_contact.has_contact = rsCar.worldContact.hasContact ? 1 : 0;
				rgCar.world_contact.contact_normal = ToRGVec(rsCar.worldContact.contactNormal);
				rgCar.is_demoed = rsCar.isDemoed ? 1 : 0;
				rgCar.demo_respawn_timer = rsCar.demoRespawnTimer;
				rgCar.tick_count_since_update = 0;

				std::memset(&gs.prevBumps[(size_t)slot * 7], 0, 7);
				std::memset(&gs.prevDemos[(size_t)slot * 7], 0, 7);

				gs.dirtyCarSlots[carBase + c] = slot;
				gs.dirtyCars[carBase + c] = rgCar;
				gs.dirtyControls[carBase + c] = rocketgpu::CarControls{};
			}
		};

		if (numDirty >= 32) {
			RLGC::g_ThreadPool.StartBatchedJobsRange(0, (int)numDirty, packDirtyArena, false);
		} else {
			for (int di = 0; di < (int)numDirty; di++)
				packDirtyArena(di);
		}

		gs.dirtyCUDA.Reserve(gs.dirtyEnvIdx.size(), (size_t)gs.padCount, gs.dirtyCarSlots.size());

		CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dEnvIdx, gs.dirtyEnvIdx.data(), gs.dirtyEnvIdx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs.stream), "FlushResets dEnvIdx");
		CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dBalls, gs.dirtyBalls.data(), gs.dirtyBalls.size() * sizeof(rocketgpu::BallState), cudaMemcpyHostToDevice, gs.stream), "FlushResets dBalls");
		CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dEnvs, gs.dirtyEnvs.data(), gs.dirtyEnvs.size() * sizeof(rocketgpu::EnvState), cudaMemcpyHostToDevice, gs.stream), "FlushResets dEnvs");
		if (!gs.dirtyPads.empty()) {
			CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dPads, gs.dirtyPads.data(), gs.dirtyPads.size() * sizeof(rocketgpu::BoostPadState), cudaMemcpyHostToDevice, gs.stream), "FlushResets dPads");
		}
		if (!gs.dirtyCarSlots.empty()) {
			CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dCarSlots, gs.dirtyCarSlots.data(), gs.dirtyCarSlots.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs.stream), "FlushResets dCarSlots");
			CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dCars, gs.dirtyCars.data(), gs.dirtyCars.size() * sizeof(rocketgpu::CarState), cudaMemcpyHostToDevice, gs.stream), "FlushResets dCars");
			CheckEnvCuda(cudaMemcpyAsync(gs.dirtyCUDA.dControls, gs.dirtyControls.data(), gs.dirtyControls.size() * sizeof(rocketgpu::CarControls), cudaMemcpyHostToDevice, gs.stream), "FlushResets dControls");
		}

		auto view = gs.sim->device_view();
		RLGC::LaunchScatterDirtyCars(
			view, gs.dirtyCUDA.dCarSlots, gs.dirtyCUDA.dCars, gs.dirtyCUDA.dControls,
			(int32_t)gs.dirtyCarSlots.size(), gs.stream
		);
		CheckEnvCuda(cudaGetLastError(), "LaunchScatterDirtyCars");
		RLGC::LaunchScatterDirtyEnvs(
			view, gs.simCfg, gs.dirtyCUDA.dEnvIdx, gs.dirtyCUDA.dBalls, gs.dirtyCUDA.dEnvs, gs.dirtyCUDA.dPads,
			(int32_t)gs.dirtyEnvIdx.size(), gs.padCount, gs.padCount, gs.stream
		);
		CheckEnvCuda(cudaGetLastError(), "LaunchScatterDirtyEnvs");
	}

	void SyncStream(RocketGPUGroupState& gs) {
		if (!gs.sim)
			return;
		CudaDeviceScope devScope(gs.cudaDevice);
		CheckEnvCuda(cudaStreamSynchronize(gs.stream), "SyncStream");
	}

	void StepFirstHalfGroup(RocketGPUGroupState& gs, RLGC::EnvSet& envSet, bool async) {
		if (!gs.sim)
			return;
		{
			CudaDeviceScope devScope(gs.cudaDevice);
			gs.sim->step(envSet.config.actionDelay, gs.stream);
		}
		RLGC::g_ThreadPool.StartBatchedJobsRange(gs.arenaStart, gs.numArenas, [&](int arenaIdx) {
			const int localEnv = arenaIdx - gs.arenaStart;
			auto& gameSt = envSet.state.gameStates[arenaIdx];
			envSet.state.prevGameStates[arenaIdx] = gameSt;
			gameSt.ResetBeforeStep();
			gs.stepStartTicks[localEnv] = gs.envTickCounts[localEnv];
			gs.envTickCounts[localEnv] += (uint64_t)envSet.config.actionDelay;
		}, false);
		if (!async) {
			CudaDeviceScope devScope(gs.cudaDevice);
			CheckEnvCuda(cudaStreamSynchronize(gs.stream), "StepFirstHalfGroup sync");
		}
	}

	void StepSecondHalfGroupSimOnly(
		RocketGPUGroupState& gs,
		RLGC::EnvSet& envSet,
		int playerOffset,
		const RLGC::GroupStepBuffers* bufs,
		const int* legacyActions
	) {
		if (!gs.sim)
			return;

		// Parse controls across arenas in parallel into pinned gs.hostControls
		RLGC::g_ThreadPool.StartBatchedJobsRange(gs.arenaStart, gs.numArenas, [&](int arenaIdx) {
			const int localEnv = arenaIdx - gs.arenaStart;
			auto& gameSt = envSet.state.gameStates[arenaIdx];
			const int playerStartIdx = envSet.state.arenaPlayerStartIdx[arenaIdx];
			const int localPlayerStart = playerStartIdx - playerOffset;
			const int numArenaPlayers = (int)gameSt.players.size();

			auto& actions = envSet._arenaActionScratch[arenaIdx];
			actions.resize(numArenaPlayers);
			for (int i = 0; i < numArenaPlayers; i++) {
				int actionIdx = bufs ? (int)bufs->actionPtr[localPlayerStart + i] : legacyActions[playerStartIdx + i];
				Action act = envSet.actionParsers[arenaIdx]->ParseAction(actionIdx, gameSt.players[i], gameSt);
				actions[i] = act;
				rocketgpu::CarControls& ctrl = gs.hostControls[(size_t)localEnv * gs.maxCarsPerEnv + i];
				ctrl.throttle = act.throttle;
				ctrl.steer = act.steer;
				ctrl.pitch = act.pitch;
				ctrl.yaw = act.yaw;
				ctrl.roll = act.roll;
				ctrl.jump = (act.jump != 0.f) ? 1 : 0;
				ctrl.boost = (act.boost != 0.f) ? 1 : 0;
				ctrl.handbrake = (act.handbrake != 0.f) ? 1 : 0;
			}
		}, false);

		{
			CudaDeviceScope devScope(gs.cudaDevice);
			// Stream ordering guarantees StepFirstHalfGroup's step(actionDelay) finishes before upload_controls reads hostControls
			gs.sim->upload_controls(gs.hostControls.data(), gs.hostControls.size(), gs.stream);
			const int remainingTicks = envSet.config.tickSkip - envSet.config.actionDelay;
			if (remainingTicks > 0)
				gs.sim->step(remainingTicks, gs.stream);
			gs.sim->download_car_states_async(gs.hostCars.data(), gs.hostCars.size(), gs.stream);
			gs.sim->download_ball_states_async(gs.hostBalls.data(), gs.hostBalls.size(), gs.stream);
			gs.sim->download_boost_pad_states_async(gs.hostPads.data(), gs.hostPads.size(), gs.stream);
			gs.sim->download_env_states_async(gs.hostEnvs.data(), gs.hostEnvs.size(), gs.stream);
			CheckEnvCuda(cudaStreamSynchronize(gs.stream), "StepSecondHalfGroupSimOnly sync");
		}
	}

	inline void UnpackArenaFromHost(
		RocketGPUGroupState& gs,
		RLGC::EnvSet& envSet,
		int arenaIdx,
		float ssThreshSq
	) {
			const int localEnv = arenaIdx - gs.arenaStart;
			const int remainingTicks = envSet.config.tickSkip - envSet.config.actionDelay;
			gs.envTickCounts[localEnv] += (uint64_t)remainingTicks;
			const uint64_t curTick = gs.envTickCounts[localEnv];
			const uint64_t minStepTick = gs.stepStartTicks[localEnv];

			Arena* tmplArena = envSet.arenas[arenaIdx];
			auto& gameSt = envSet.state.gameStates[arenaIdx];
			RLGC::GameState* gsPrev = &envSet.state.prevGameStates[arenaIdx];
			if (gsPrev->IsEmpty())
				gsPrev = nullptr;

			gameSt.prev = gsPrev;
			if (gsPrev)
				gsPrev->prev = nullptr;
			gameSt.lastArena = tmplArena;
			if (!gsPrev)
				gameSt.lastTouchCarID = -1;
			gameSt.deltaTime = envSet.config.tickSkip * (1.0f / 120.0f);
			gameSt.lastTickCount = curTick;

			const auto& hb = gs.hostBalls[localEnv];
			gameSt.ball.pos = FromRGVec(hb.pos);
			gameSt.ball.vel = FromRGVec(hb.vel);
			gameSt.ball.angVel = FromRGVec(hb.ang_vel);
			gameSt.ball.rotMat = FromRGRotMat(rocketgpu::compat::RotMatFromQuat(hb.rot));
			gameSt.ball.updateCounter = curTick;

			const auto& he = gs.hostEnvs[localEnv];
			const auto& carsVec = tmplArena->_carsVec;
			const int numCars = (int)carsVec.size();
			gameSt.players.resize(numCars);
			const auto& actions = envSet._arenaActionScratch[arenaIdx];
			uint64_t bestTouchTick = 0;

			for (int i = 0; i < numCars; i++) {
				const size_t slot = (size_t)localEnv * gs.maxCarsPerEnv + i;
				const auto& hc = gs.hostCars[slot];
				auto& pl = gameSt.players[i];
				pl.index = i;
				pl.carId = carsVec[i]->id;
				pl.team = carsVec[i]->team;
				pl.prev = (gsPrev && i < (int)gsPrev->players.size()) ? &gsPrev->players[i] : nullptr;
				if (pl.prev)
					pl.prev->prev = nullptr;

				pl.pos = FromRGVec(hc.pos);
				pl.rotMat = FromRGRotMat(rocketgpu::compat::PublicRotMatFromCarState(hc));

				rocketgpu::Vec3 rVel = hc.vel;
				rocketgpu::Vec3 rAngVel = hc.ang_vel;
				bool supersonic = hc.is_supersonic != 0;
				if (hc.reported_flags & rocketgpu::CarState::kReportedValid) {
					rocketgpu::detail::CarVelAfterCaps(hc, gs.simCfg.mutator, rVel, rAngVel);
					supersonic = FromRGVec(rVel).LengthSq() >= ssThreshSq;
				}
				pl.vel = FromRGVec(rVel);
				pl.angVel = FromRGVec(rAngVel);
				pl.isSupersonic = supersonic;

				pl.isOnGround = hc.is_on_ground != 0;
				for (int w = 0; w < 4; w++)
					pl.wheelsWithContact[w] = hc.wheels_with_contact[w] != 0;
				pl.hasJumped = rocketgpu::RlbotV5HasJumped(hc);
				pl.hasDoubleJumped = rocketgpu::RlbotV5HasDoubleJumped(hc);
				pl.hasFlipped = rocketgpu::RlbotV5HasDodged(hc);
				pl.flipRelTorque = FromRGVec(hc.flip_rel_torque);
				pl.jumpTime = hc.jump_time;
				pl.flipTime = hc.flip_time;
				pl.isFlipping = hc.is_flipping != 0;
				pl.isJumping = hc.is_jumping != 0;
				pl.airTime = hc.air_time;
				pl.airTimeSinceJump = hc.air_time_since_jump;
				pl.boost = hc.boost;
				pl.timeSpentBoosting = hc.boosting_time;
				pl.supersonicTime = hc.supersonic_time;
				pl.handbrakeVal = hc.handbrake_val;
				pl.isAutoFlipping = hc.is_auto_flipping != 0;
				pl.autoFlipTimer = hc.auto_flip_timer;
				pl.autoFlipTorqueScale = hc.auto_flip_torque_scale;
				pl.worldContact.hasContact = hc.world_contact.has_contact != 0;
				pl.worldContact.contactNormal = FromRGVec(hc.world_contact.contact_normal);
				pl.isDemoed = hc.is_demoed != 0;
				pl.demoRespawnTimer = hc.demo_respawn_timer;
				pl.updateCounter = curTick;

				pl.ballHitInfo.isValid = hc.ball_hit_info.is_valid != 0;
				pl.ballHitInfo.tickCountWhenHit = hc.ball_hit_info.tick_count_when_hit;
				pl.ballHitInfo.tickCountWhenExtraImpulseApplied = hc.ball_hit_info.tick_count_when_extra_impulse_applied;
				pl.ballHitInfo.relativePosOnBall = FromRGVec(hc.ball_hit_info.relative_pos_on_ball);
				pl.ballHitInfo.ballPos = FromRGVec(hc.ball_hit_info.ball_pos);
				pl.ballHitInfo.extraHitVel = FromRGVec(hc.ball_hit_info.extra_hit_vel);

				if (pl.ballHitInfo.isValid) {
					pl.ballTouchedStep = pl.ballHitInfo.tickCountWhenHit >= minStepTick;
					pl.ballTouchedTick = (curTick > 0) && (pl.ballHitInfo.tickCountWhenHit == (curTick - 1));
				} else {
					pl.ballTouchedStep = false;
					pl.ballTouchedTick = false;
				}
				if (pl.ballTouchedStep && (gameSt.lastTouchCarID == -1 || pl.ballHitInfo.tickCountWhenHit >= bestTouchTick)) {
					bestTouchTick = pl.ballHitInfo.tickCountWhenHit;
					gameSt.lastTouchCarID = pl.carId;
				}

				if (i < (int)actions.size())
					pl.prevAction = actions[i];
			}

			// Diff mod-256 bump & demo counters across all car pairs in the arena
			for (int i = 0; i < numCars; i++) {
				const size_t slot = (size_t)localEnv * gs.maxCarsPerEnv + i;
				const auto& hc = gs.hostCars[slot];
				for (int k = 0; k < 7; k++) {
					const uint8_t curBump = hc.bump_event_bumps[k];
					const uint8_t curDemo = hc.bump_event_demos[k];
					const uint8_t prevB = gs.prevBumps[slot * 7 + k];
					const uint8_t prevD = gs.prevDemos[slot * 7 + k];
					gs.prevBumps[slot * 7 + k] = curBump;
					gs.prevDemos[slot * 7 + k] = curDemo;

					const int otherIdx = (i + k + 1) & 7;
					if (otherIdx >= numCars)
						continue;
					if (gameSt.players[otherIdx].team == gameSt.players[i].team) {
						if (curBump != prevB) {
							gameSt.players[i].eventState.teammateBump = true;
							gameSt.players[otherIdx].eventState.teammateBump = true;
						}
						continue;
					}
					if (curBump != prevB) {
						gameSt.players[i].eventState.bump = true;
						gameSt.players[otherIdx].eventState.bumped = true;
					}
					if (curDemo != prevD) {
						gameSt.players[i].eventState.demo = true;
						gameSt.players[otherIdx].eventState.demoed = true;
					}
				}
			}

			constexpr int NUM_PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
			const size_t padBase = (size_t)localEnv * gs.padCount;
			for (int i = 0; i < NUM_PADS; i++) {
				const auto& ps = gs.hostPads[padBase + gs.padMap[i]];
				const bool active = ps.is_active != 0;
				gameSt.boostPads[i] = active;
				gameSt.boostPadsInv[NUM_PADS - 1 - i] = active;
				gameSt.boostPadTimers[i] = ps.cooldown;
				gameSt.boostPadTimersInv[NUM_PADS - 1 - i] = ps.cooldown;
			}

			gameSt.goalScored = (he.goal_scored_this_tick != 0)
				|| (he.goal_latched != 0)
				|| (std::abs(hb.pos.y) > (RLGC::CommonValues::BACK_WALL_Y + RLGC::CommonValues::BALL_RADIUS));
			if (gameSt.goalScored && gameSt.lastTouchCarID >= 0) {
				Team conceded = RS_TEAM_FROM_Y(gameSt.ball.pos.y);
				for (auto& pl : gameSt.players) {
					if ((int)pl.carId == gameSt.lastTouchCarID && pl.team != conceded)
						pl.eventState.goal = true;
				}
			}
	}

	inline float ComputeSupersonicThreshSq(const RocketGPUGroupState& gs) {
		return gs.simCfg.mutator.supersonic_start_speed * gs.simCfg.mutator.supersonic_start_speed;
	}

	int MatchGroupIndex(int arenaStart, int arenaCount) const {
		for (int g = 0; g < numGroups; g++) {
			if (groups[g].arenaStart == arenaStart && groups[g].numArenas == arenaCount)
				return g;
		}
		return -1;
	}

	void SyncAll() {
		for (int g = 0; g < numGroups; g++)
			SyncStream(groups[g]);
	}

	void Destroy() {
		for (int g = 0; g < numGroups; g++) {
			auto& gs = groups[g];
			if (!gs.sim)
				continue;
			CudaDeviceScope devScope(gs.cudaDevice);
			if (gs.stream) {
				cudaStreamSynchronize(gs.stream);
				cudaStreamDestroy(gs.stream);
				gs.stream = nullptr;
			}
			gs.dirtyCUDA.Free();
			gs.FreeHostBuffers();
			gs.sim.reset();
		}
		numGroups = 0;
	}
};
#endif

void RLGC::EnvSet::InitRocketGPUBackend() {
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (config.numArenas < 64)
		return;
	if (!std::getenv("ROCKETGPU_COLLISION_MESH_DIR"))
		return;
	if (arenas.empty() || arenas[0]->gameMode != GameMode::SOCCAR)
		return;

	int devCount = 0;
	if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0)
		return;

	auto* backend = new RocketGPUEnvBackend();
	backend->simDevice = (devCount > 1) ? 1 : 0;
	backend->numGroups = (groups[1].NumArenas() > 0) ? 2 : 1;
	for (int g = 0; g < backend->numGroups; g++)
		backend->InitGroup(backend->groups[g], *this, g, backend->simDevice);

	rgpuBackend = backend;
	RG_LOG("EnvSet: RocketGPU BatchSim enabled on CUDA device " << backend->simDevice
		<< " across " << config.numArenas << " arenas (" << backend->numGroups << " groups)");
#endif
}

void RLGC::EnvSet::DestroyRocketGPUBackend() {
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		rgpuBackend->Destroy();
		delete rgpuBackend;
		rgpuBackend = nullptr;
	}
#endif
}

void RLGC::EnvSet::Sync() {
	g_ThreadPool.WaitUntilDone();
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend)
		rgpuBackend->SyncAll();
#endif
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
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		if (groupIdx >= 0 && groupIdx < rgpuBackend->numGroups)
			rgpuBackend->StepFirstHalfGroup(rgpuBackend->groups[groupIdx], *this, async);
		return;
	}
#endif
	const auto& g = groups[groupIdx];
	g_ThreadPool.StartBatchedJobsRange(g.arenaStart, g.NumArenas(), [this](int arenaIdx) {
		StepArenaFirstHalf(arenaIdx);
	}, async);
}

void RLGC::EnvSet::StepGroupSecondHalf(int groupIdx, const GroupStepBuffers& bufs, bool writePostObsOnTerminal, bool async) {
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		if (groupIdx >= 0 && groupIdx < rgpuBackend->numGroups) {
			auto& gs = rgpuBackend->groups[groupIdx];
			const auto& eg = groups[groupIdx];
			rgpuBackend->StepSecondHalfGroupSimOnly(gs, *this, eg.playerStart, &bufs, nullptr);
			const float ssThreshSq = rgpuBackend->ComputeSupersonicThreshSq(gs);
			g_ThreadPool.StartBatchedJobsRange(eg.arenaStart, eg.NumArenas(), [this, &gs, eg, bufs, writePostObsOnTerminal, ssThreshSq](int arenaIdx) {
				rgpuBackend->UnpackArenaFromHost(gs, *this, arenaIdx, ssThreshSq);
				EvaluatePostStepArena(arenaIdx, eg.playerStart, &bufs, writePostObsOnTerminal);
			}, false);
		}
		return;
	}
#endif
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

#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend && groupIdx >= 0 && groupIdx < rgpuBackend->numGroups) {
		auto& rg = rgpuBackend->groups[groupIdx];
		rg.flushArenaIndicesScratch.clear();
		for (int i = g.arenaStart; i < g.arenaEnd; i++) {
			if (state.terminals[i])
				rg.flushArenaIndicesScratch.push_back(i);
		}
		g_ThreadPool.StartBatchedJobsRange(
			g.arenaStart,
			g.NumArenas(),
			[this, g, bufs](int arenaIdx) {
				if (state.terminals[arenaIdx])
					ResetArenaInternal(arenaIdx, g.playerStart, &bufs);
			},
			false
		);
		rgpuBackend->FlushResets(rg, *this, rg.flushArenaIndicesScratch);
		if (!async)
			rgpuBackend->SyncStream(rg);
		return;
	}
#endif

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
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		for (int g = 0; g < rgpuBackend->numGroups; g++) {
			auto& rg = rgpuBackend->groups[g];
			rg.flushArenaIndicesScratch.clear();
			for (int i = rg.arenaStart; i < rg.arenaEnd; i++) {
				if (state.terminals[i])
					rg.flushArenaIndicesScratch.push_back(i);
			}
			if (!rg.flushArenaIndicesScratch.empty()) {
				g_ThreadPool.StartBatchedJobsRange(rg.arenaStart, rg.numArenas, [this, bufs](int arenaIdx) {
					if (state.terminals[arenaIdx])
						ResetArenaInternal(arenaIdx, 0, &bufs);
				}, false);
				rgpuBackend->FlushResets(rg, *this, rg.flushArenaIndicesScratch);
			}
			rgpuBackend->StepFirstHalfGroup(rg, *this, async);
		}
		return;
	}
#endif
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
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		const int gIdx = rgpuBackend->MatchGroupIndex(arenaStart, arenaCount);
		if (gIdx >= 0) {
			auto& rg = rgpuBackend->groups[gIdx];
			rgpuBackend->StepSecondHalfGroupSimOnly(rg, *this, playerOffset, &bufs, nullptr);
			const float ssThreshSq = rgpuBackend->ComputeSupersonicThreshSq(rg);

			std::fill(rg.dirtyResetMask.begin(), rg.dirtyResetMask.end(), 0);
			g_ThreadPool.StartBatchedJobsRange(
				arenaStart,
				arenaCount,
				[=, this, &truncCount, &rg](int arenaIdx) {
					rgpuBackend->UnpackArenaFromHost(rg, *this, arenaIdx, ssThreshSq);
					EvaluatePostStepArena(arenaIdx, playerOffset, &bufs, writePostObsOnTerminal);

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

					const uint8_t finalArenaTerm = state.terminals[arenaIdx];
					if (postStepArenaHook)
						postStepArenaHook(arenaIdx, finalArenaTerm, state.gameStates[arenaIdx]);

					const bool arenaShouldReset = (envTerm != TerminalType::NOT_TERMINAL) || arenaTimedOut;
					if (arenaShouldReset) {
						for (int p = 0; p < numArenaPlayers; p++)
							episodeStepCounts[startP + p] = 0;

						if (resetTerminals) {
							ResetArenaInternal(arenaIdx, playerOffset, &bufs);
							rg.dirtyResetMask[arenaIdx - rg.arenaStart] = 1;
						}
					}
				},
				false
			);

			if (resetTerminals) {
				rg.flushArenaIndicesScratch.clear();
				for (int localEnv = 0; localEnv < rg.numArenas; localEnv++) {
					if (rg.dirtyResetMask[localEnv])
						rg.flushArenaIndicesScratch.push_back(rg.arenaStart + localEnv);
				}
				if (!rg.flushArenaIndicesScratch.empty())
					rgpuBackend->FlushResets(rg, *this, rg.flushArenaIndicesScratch);
			}

			if (stepFirstHalfAfter)
				rgpuBackend->StepFirstHalfGroup(rg, *this, async);
			return;
		}
	}
#endif

	g_ThreadPool.StartBatchedJobsRange(
		arenaStart,
		arenaCount,
		[=, this, &truncCount](int arenaIdx) {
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

			const uint8_t finalArenaTerm = state.terminals[arenaIdx];
			if (postStepArenaHook)
				postStepArenaHook(arenaIdx, finalArenaTerm, state.gameStates[arenaIdx]);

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
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		for (int g = 0; g < rgpuBackend->numGroups; g++)
			rgpuBackend->StepFirstHalfGroup(rgpuBackend->groups[g], *this, async);
		return;
	}
#endif
	g_ThreadPool.StartBatchedJobsRange(0, (int)arenas.size(), [this](int arenaIdx) {
		StepArenaFirstHalf(arenaIdx);
	}, async);
}

void RLGC::EnvSet::StepSecondHalf(const IList& actionIndices, bool async) {
	const int* actPtr = actionIndices.data();
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		for (int g = 0; g < rgpuBackend->numGroups; g++) {
			auto& rg = rgpuBackend->groups[g];
			rgpuBackend->StepSecondHalfGroupSimOnly(rg, *this, 0, nullptr, actPtr);
			const float ssThreshSq = rgpuBackend->ComputeSupersonicThreshSq(rg);
			g_ThreadPool.StartBatchedJobsRange(rg.arenaStart, rg.numArenas, [this, &rg, ssThreshSq](int arenaIdx) {
				rgpuBackend->UnpackArenaFromHost(rg, *this, arenaIdx, ssThreshSq);
				EvaluatePostStepArena(arenaIdx, 0, nullptr, true);
			}, false);
		}
		return;
	}
#endif
	g_ThreadPool.StartBatchedJobsRange(0, (int)arenas.size(), [this, actPtr](int arenaIdx) {
		StepArenaSecondHalf(arenaIdx, 0, nullptr, actPtr, true);
	}, async);
}

void RLGC::EnvSet::StepFirstHalfForRender(
	int arenaIdx,
	GameState& renderState,
	const std::function<void(const GameState&)>& onTick
) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];

	state.prevGameStates[arenaIdx] = gs;
	gs.ResetBeforeStep();

	if (renderState.IsEmpty() || renderState.lastTickCount != arena->tickCount) {
		renderState = gs;
		renderState.prev = NULL;
	}

	std::vector<Action> heldActions;
	heldActions.reserve(gs.players.size());
	for (const auto& player : gs.players)
		heldActions.push_back(player.prevAction);

	for (int tick = 0; tick < config.actionDelay; tick++) {
		arena->Step(1);
		if (onTick) {
			renderState.UpdateFromArena(arena, heldActions, NULL);
			onTick(renderState);
		}
	}
}

void RLGC::EnvSet::StepSecondHalfForRender(
	int arenaIdx,
	const IList& actionIndices,
	GameState& renderState,
	const std::function<void(const GameState&)>& onTick
) {
	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];
	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	const int numArenaPlayers = (int)gs.players.size();

	auto& actions = _arenaActionScratch[arenaIdx];
	actions.resize(numArenaPlayers);
	const auto& carsVec = arena->_carsVec;
	for (int i = 0; i < numArenaPlayers; i++) {
		auto& player = gs.players[i];
		Car* car = carsVec[i];
		int actionIdx = (int)actionIndices[playerStartIdx + i];
		Action action = actionParsers[arenaIdx]->ParseAction(actionIdx, player, gs);
		car->controls = (CarControls)action;
		actions[i] = action;
	}

	if (renderState.IsEmpty() || renderState.lastTickCount != arena->tickCount) {
		renderState = gs;
		renderState.prev = NULL;
	}

	const int remainingTicks = RS_MAX(0, config.tickSkip - config.actionDelay);
	for (int tick = 0; tick < remainingTicks; tick++) {
		arena->Step(1);
		if (onTick && (tick + 1 < remainingTicks)) {
			renderState.UpdateFromArena(arena, actions, NULL);
			onTick(renderState);
		}
	}

	if (eventTrackers[arenaIdx])
		eventTrackers[arenaIdx]->Update(arena);

	GameState* gsPrev = &state.prevGameStates[arenaIdx];
	if (gsPrev->IsEmpty())
		gsPrev = NULL;

	gs.UpdateFromArena(arena, actions, gsPrev);
	EvaluatePostStepArena(arenaIdx, 0, nullptr, true);
}

void RLGC::EnvSet::ResetArena(int index) {
	ResetArenaInternal(index, 0, nullptr);
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		for (int g = 0; g < rgpuBackend->numGroups; g++) {
			auto& rg = rgpuBackend->groups[g];
			if (index >= rg.arenaStart && index < rg.arenaEnd) {
				std::vector<int> single = { index };
				rgpuBackend->FlushResets(rg, *this, single);
				rgpuBackend->SyncStream(rg);
				break;
			}
		}
	}
#endif
}

void RLGC::EnvSet::Reset() {
#ifdef RLGC_ROCKETGPU_SUPPORT
	if (rgpuBackend) {
		for (int g = 0; g < rgpuBackend->numGroups; g++) {
			auto& rg = rgpuBackend->groups[g];
			rg.flushArenaIndicesScratch.clear();
			for (int i = rg.arenaStart; i < rg.arenaEnd; i++) {
				if (state.terminals[i])
					rg.flushArenaIndicesScratch.push_back(i);
			}
			if (!rg.flushArenaIndicesScratch.empty()) {
				g_ThreadPool.StartBatchedJobsRange(rg.arenaStart, rg.numArenas, [this](int arenaIdx) {
					if (state.terminals[arenaIdx])
						ResetArenaInternal(arenaIdx, 0, nullptr);
				}, false);
				rgpuBackend->FlushResets(rg, *this, rg.flushArenaIndicesScratch);
				rgpuBackend->SyncStream(rg);
			}
		}
		return;
	}
#endif
	for (int i = 0; i < (int)arenas.size(); i++)
		if (state.terminals[i])
			g_ThreadPool.StartJobAsync([this, i]() { ResetArenaInternal(i, 0, nullptr); });
	g_ThreadPool.WaitUntilDone();
}
