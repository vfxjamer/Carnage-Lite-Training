#pragma once
#include "../Gamestates/GameState.h"
#include "../BasicTypes/Action.h"
#include "../TerminalConditions/TerminalCondition.h"
#include "../Rewards/Reward.h"
#include "../ObsBuilders/ObsBuilder.h"
#include "../ActionParsers/ActionParser.h"
#include "../StateSetters/StateSetter.h"
#include "../ThreadPool.h"
#include <atomic>
#include <string>
#include <unordered_set>
#include <vector>

namespace RLGC {

	struct EnvCreateResult {
		Arena* arena;
		std::vector<WeightedReward> rewards;
		std::vector<TerminalCondition*> terminalConditions;
		ObsBuilder* obsBuilder;
		ActionParser* actionParser;
		StateSetter* stateSetter;

		void* userInfo;
	};
	typedef std::function<EnvCreateResult(int index)> EnvCreateFn;

	struct EnvSetConfig {
		EnvCreateFn envCreateFn;
		int numArenas;
		int tickSkip;
		int actionDelay;
		bool saveRewards;
		bool saveAllPlayerRewards = false;
		bool shuffleRewardSampling = true;
	};

	struct EnvState {
		struct RenderRewardItem {
			std::string name;
			std::vector<float> playerValues;
		};

		int numPlayers = 0;
		std::vector<GameState> gameStates;
		std::vector<GameState> prevGameStates;
		DimList2<float> obs;
		DimList2<uint8_t> actionMasks;
		std::vector<float> rewards;
		std::vector<std::vector<float>> lastRewards;
		std::vector<RenderRewardItem> renderRewardBreakdown;
		std::vector<uint8_t> terminals;

		std::vector<int> arenaPlayerStartIdx = {};

		void Resize(std::vector<Arena*>& arenas) {
			numPlayers = 0;
			arenaPlayerStartIdx.clear();
			arenaPlayerStartIdx.reserve(arenas.size());
			for (int i = 0; i < (int)arenas.size(); i++) {
				arenaPlayerStartIdx.push_back(numPlayers);
				numPlayers += (int)arenas[i]->_cars.size();
			}

			gameStates.resize(arenas.size());
			prevGameStates.resize(arenas.size());
			rewards.resize(numPlayers);
			lastRewards.resize(arenas.size());
			terminals.resize(arenas.size(), 0);
		}
	};

	struct EnvGroup {
		int arenaStart = 0;
		int arenaEnd = 0;
		int playerStart = 0;
		int playerEnd = 0;

		int NumArenas() const { return arenaEnd - arenaStart; }
		int NumPlayers() const { return playerEnd - playerStart; }
	};

	struct GroupStepBuffers {
		float* obsPtr = nullptr;             // [groupPlayers, obsSize]
		uint8_t* actionMaskPtr = nullptr;    // [groupPlayers, numActions]
		float* rewardPtr = nullptr;          // [groupPlayers]
		uint8_t* terminalPtr = nullptr;      // [groupPlayers]
		const int32_t* actionPtr = nullptr;  // [groupPlayers]
	};

	typedef std::function<void(int arenaIdx, uint8_t finalTerm, const GameState& state)> PostStepArenaHookFn;

	struct RocketGPUEnvBackend;

	struct EnvSet {

		struct CallbackUserInfo {
			RLGC::EnvSet* envSet;
			Arena* arena;
			int arenaIdx;
		};

		std::vector<Arena*> arenas;
		std::vector<GameEventTracker*> eventTrackers;

		std::vector<CallbackUserInfo*> eventCallbackInfos;
		std::vector<void*> userInfos;

		EnvSetConfig config;

		int obsSize = 0;
		int numActions = 0;
		EnvGroup groups[2];

		std::vector<std::vector<WeightedReward>> rewards;
		std::vector<std::vector<TerminalCondition*>> terminalConditions;
		std::vector<ObsBuilder*> obsBuilders;
		std::vector<ActionParser*> actionParsers;
		std::vector<StateSetter*> stateSetters;

		EnvState state = {};
		RocketGPUEnvBackend* rgpuBackend = nullptr;
		PostStepArenaHookFn postStepArenaHook = nullptr;

		std::vector<std::vector<Action>> _arenaActionScratch;
		std::vector<FList> _arenaRewardScratch;
		std::vector<FList> _arenaSubRewardScratch;
		std::vector<std::vector<class ZeroSumReward*>> _rewardZeroSumCache;

		EnvSet(const EnvSetConfig& config);

		RG_NO_COPY(EnvSet);

		~EnvSet() {
			DestroyRocketGPUBackend();
			for (Arena* arena : arenas)
				delete arena;

			for (auto& eventTracker : eventTrackers)
				delete eventTracker;
			for (auto& eventCallbackInfo : eventCallbackInfos)
				delete eventCallbackInfo;

			std::unordered_set<void*> freed;
			for (ObsBuilder* b : obsBuilders) {
				if (b && freed.insert(b).second)
					delete b;
			}
			for (ActionParser* p : actionParsers) {
				if (p && freed.insert(p).second)
					delete p;
			}
			for (StateSetter* s : stateSetters) {
				if (s && freed.insert(s).second)
					delete s;
			}
			for (auto& condVec : terminalConditions) {
				for (TerminalCondition* tc : condVec) {
					if (tc && freed.insert(tc).second)
						delete tc;
				}
			}
			for (auto& rewVec : rewards) {
				for (WeightedReward& wr : rewVec) {
					if (wr.reward && freed.insert(wr.reward).second)
						delete wr.reward;
				}
			}
		}

		// Legacy API (used by SkillTracker / StartTransferLearn / RenderMode)
		void StepFirstHalf(bool async);
		void StepSecondHalf(const IList& actionIndices, bool async);
		void StepFirstHalfForRender(int arenaIdx, GameState& renderState, const std::function<void(const GameState&)>& onTick);
		void StepSecondHalfForRender(int arenaIdx, const IList& actionIndices, GameState& renderState, const std::function<void(const GameState&)>& onTick);
		void Sync();
		void ResetArena(int index);
		void Reset();

		// Zero-allocation, 2-group pipelined & fused-barrier API
		void WriteGroupInitialObs(int groupIdx, const GroupStepBuffers& bufs);
		void StepGroupFirstHalf(int groupIdx, bool async);
		void StepGroupSecondHalf(int groupIdx, const GroupStepBuffers& bufs, bool writePostObsOnTerminal, bool async);
		void ResetGroup(int groupIdx, const GroupStepBuffers& bufs, bool async);
		void ResetAndStepFirstHalf(const GroupStepBuffers& bufs, bool async);

		void AdvanceGroupFused(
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
		);

		void AdvanceRangeFused(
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
		);

	private:
		void StepArenaFirstHalf(int arenaIdx);
		void StepArenaSecondHalf(int arenaIdx, int groupPlayerOffset, const GroupStepBuffers* bufs, const int* legacyActions, bool writePostObsOnTerminal);
		void EvaluatePostStepArena(int arenaIdx, int groupPlayerOffset, const GroupStepBuffers* bufs, bool writePostObsOnTerminal);
		void ResetArenaInternal(int arenaIdx, int groupPlayerOffset, const GroupStepBuffers* bufs);
		void InitRocketGPUBackend();
		void DestroyRocketGPUBackend();
	};
}
