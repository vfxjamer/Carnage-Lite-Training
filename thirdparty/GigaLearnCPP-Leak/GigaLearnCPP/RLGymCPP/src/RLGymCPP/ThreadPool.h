#pragma once
#include "Framework.h"

#include <thread_pool.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define RLGC_CPU_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define RLGC_CPU_PAUSE() _mm_pause()
#else
#define RLGC_CPU_PAUSE() std::this_thread::yield()
#endif

namespace RLGC {
	// Cache-line isolated, chunked atomic work-stealing batch pool + lazy dp::thread_pool fallback
	struct ThreadPool {

		std::atomic<dp::thread_pool<>*> _tp{ nullptr };
		std::mutex _tpInitMut;
		std::mutex _dispatchMut;
		std::mutex _excMut;
		std::exception_ptr _batchException = nullptr;

		std::vector<std::thread> _rangeWorkers;

		alignas(64) std::atomic<int> _nextIdx{ 0 };
		alignas(64) std::atomic<int> _pendingWorkers{ 0 };
		alignas(64) std::atomic<uint64_t> _batchId{ 0 };
		std::atomic<bool> _terminate{ false };
		int _batchEnd = 0;
		int _grain = 1;
		void (*_invoker)(const void* ctx, int idx) = nullptr;
		const void* _taskCtx = nullptr;

		// Inline storage avoids std::function heap allocations on async dispatches
		alignas(16) uint8_t _asyncStorage[128] = {};
		void* _asyncHeapPtr = nullptr;
		void (*_asyncDestroy)(void*) = nullptr;

		std::mutex _startMut, _doneMut;
		std::condition_variable _cvStart, _cvDone;

		ThreadPool() {
			const unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
			const unsigned int numWorkers = (hw >= 2) ? (hw - 1) : 1u;
			_rangeWorkers.reserve(numWorkers);
			for (unsigned int i = 0; i < numWorkers; i++)
				_rangeWorkers.emplace_back(&ThreadPool::RangeWorkerLoop, this);
		}

		RG_NO_COPY(ThreadPool);

		~ThreadPool() {
			WaitUntilDone();
			ClearAsyncStorage();
			{
				std::lock_guard<std::mutex> lock(_startMut);
				_terminate.store(true, std::memory_order_release);
			}
			_cvStart.notify_all();
			for (auto& w : _rangeWorkers) {
				if (w.joinable())
					w.join();
			}
			delete _tp.load(std::memory_order_relaxed);
		}

		void ExecuteChunks(void (*invoker)(const void*, int), const void* ctx, int endIdx, int grain) {
			try {
				while (true) {
					int start = _nextIdx.fetch_add(grain, std::memory_order_relaxed);
					if (start >= endIdx)
						break;
					int stop = (start + grain < endIdx) ? (start + grain) : endIdx;
					for (int idx = start; idx < stop; idx++)
						invoker(ctx, idx);
				}
			} catch (...) {
				std::lock_guard<std::mutex> lock(_excMut);
				if (!_batchException)
					_batchException = std::current_exception();
			}
		}

		void RangeWorkerLoop() {
			uint64_t localBatch = 0;
			while (!_terminate.load(std::memory_order_acquire)) {
				bool gotWork = false;
				for (int spin = 0; spin < 1024; spin++) {
					if (_batchId.load(std::memory_order_acquire) > localBatch || _terminate.load(std::memory_order_relaxed)) {
						gotWork = true;
						break;
					}
					RLGC_CPU_PAUSE();
				}
				if (!gotWork) {
					std::unique_lock<std::mutex> lock(_startMut);
					_cvStart.wait(lock, [this, &localBatch]() {
						return (_batchId.load(std::memory_order_relaxed) > localBatch) || _terminate.load(std::memory_order_relaxed);
					});
				}
				if (_terminate.load(std::memory_order_relaxed))
					break;
				localBatch = _batchId.load(std::memory_order_acquire);

				ExecuteChunks(_invoker, _taskCtx, _batchEnd, _grain);

				if (_pendingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
					std::lock_guard<std::mutex> lock(_doneMut);
					_cvDone.notify_all();
				}
			}
		}

		dp::thread_pool<>* EnsureAsyncPool() {
			dp::thread_pool<>* pool = _tp.load(std::memory_order_acquire);
			if (!pool) {
				std::lock_guard<std::mutex> lock(_tpInitMut);
				pool = _tp.load(std::memory_order_relaxed);
				if (!pool) {
					pool = new dp::thread_pool(std::max(1u, std::min(4u, std::thread::hardware_concurrency())));
					_tp.store(pool, std::memory_order_release);
				}
			}
			return pool;
		}

		template <typename Function, typename... Args> requires std::invocable<Function, Args...>
		void StartJobAsync(Function&& func, Args &&...args) {
			EnsureAsyncPool()->enqueue_detach(std::forward<Function>(func), std::forward<Args>(args)...);
		}

		template <typename Func>
		void StartBatchedJobsRange(int startIdx, int count, Func&& func, bool async) {
			if (count <= 0) {
				if (!async)
					WaitUntilDone();
				return;
			}

			std::lock_guard<std::mutex> dispatchLock(_dispatchMut);
			WaitRangeDone();

			const int numThreads = (int)_rangeWorkers.size() + (async ? 0 : 1);
			int grain = count / (numThreads * 8);
			grain = std::clamp(grain, 1, 4);

			if (!async) {
				ClearAsyncStorage();
				using DecayedFunc = std::decay_t<Func>;
				_taskCtx = static_cast<const void*>(&func);
				_invoker = [](const void* ctx, int idx) {
					(*static_cast<const DecayedFunc*>(ctx))(idx);
				};
				DispatchRange(startIdx, startIdx + count, grain);
				// Calling thread participates immediately instead of blocking idly while workers wake
				ExecuteChunks(_invoker, _taskCtx, startIdx + count, grain);
				WaitRangeDone();
				_invoker = nullptr;
				_taskCtx = nullptr;
			} else {
				ClearAsyncStorage();
				using DecayedFunc = std::decay_t<Func>;
				if constexpr (sizeof(DecayedFunc) <= sizeof(_asyncStorage) && alignof(DecayedFunc) <= 16) {
					::new (static_cast<void*>(_asyncStorage)) DecayedFunc(std::forward<Func>(func));
					_taskCtx = static_cast<const void*>(_asyncStorage);
					_asyncDestroy = [](void* p) {
						static_cast<DecayedFunc*>(p)->~DecayedFunc();
					};
				} else {
					_asyncHeapPtr = new DecayedFunc(std::forward<Func>(func));
					_taskCtx = _asyncHeapPtr;
					_asyncDestroy = [](void* p) {
						delete static_cast<DecayedFunc*>(p);
					};
				}
				_invoker = [](const void* ctx, int idx) {
					(*static_cast<const DecayedFunc*>(ctx))(idx);
				};
				DispatchRange(startIdx, startIdx + count, grain);
			}
		}

		void StartBatchedJobs(std::function<void(int)> func, int num, bool async) {
			StartBatchedJobsRange(0, num, std::move(func), async);
		}

		void WaitRangeDone() {
			if (_pendingWorkers.load(std::memory_order_acquire) != 0) {
				bool done = false;
				for (int spin = 0; spin < 1024; spin++) {
					if (_pendingWorkers.load(std::memory_order_acquire) == 0) {
						done = true;
						break;
					}
					RLGC_CPU_PAUSE();
				}
				if (!done) {
					std::unique_lock<std::mutex> lock(_doneMut);
					_cvDone.wait(lock, [this]() { return _pendingWorkers.load(std::memory_order_acquire) == 0; });
				}
			}

			if (_batchException) {
				std::exception_ptr ex;
				{
					std::lock_guard<std::mutex> lock(_excMut);
					ex = _batchException;
					_batchException = nullptr;
				}
				if (ex)
					std::rethrow_exception(ex);
			}
		}

		void WaitUntilDone() {
			WaitRangeDone();
			dp::thread_pool<>* pool = _tp.load(std::memory_order_acquire);
			if (pool)
				pool->wait_for_tasks();
		}

		int GetNumThreads() const {
			return (int)_rangeWorkers.size() + 1;
		}

	private:
		void ClearAsyncStorage() {
			if (_asyncDestroy) {
				void* p = _asyncHeapPtr ? _asyncHeapPtr : static_cast<void*>(_asyncStorage);
				_asyncDestroy(p);
				_asyncDestroy = nullptr;
				_asyncHeapPtr = nullptr;
			}
		}

		void DispatchRange(int beginIdx, int endIdx, int grain) {
			{
				std::lock_guard<std::mutex> lock(_startMut);
				_nextIdx.store(beginIdx, std::memory_order_relaxed);
				_batchEnd = endIdx;
				_grain = grain;
				_pendingWorkers.store((int)_rangeWorkers.size(), std::memory_order_release);
				_batchId.fetch_add(1, std::memory_order_release);
			}
			_cvStart.notify_all();
		}
	};

	extern ThreadPool g_ThreadPool;
}
