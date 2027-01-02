#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "common/threads.h"
#include "common/threadSafety.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/trackerTrace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")
#undef min
#undef max
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

enum class SpinLockClass : uint8_t { Other, Tracker, Pages, Textures };

struct SpinLockCounters {
	std::atomic<uint64_t> waits {0};
	std::atomic<uint64_t> ns {0};
};

class KYTY_CAPABILITY("spin lock") TrackingSpinLock final {
public:
	static constexpr size_t CLASSES = 4;

	struct Contention {
		uint64_t waits = 0;
		uint64_t ns    = 0;
	};

	TrackingSpinLock() noexcept = default;
	explicit TrackingSpinLock(SpinLockClass kind) noexcept: m_class(kind) {}
	TrackingSpinLock(const TrackingSpinLock&)            = delete;
	TrackingSpinLock& operator=(const TrackingSpinLock&) = delete;

	[[nodiscard]] static Contention TakeContention(SpinLockClass kind) noexcept {
		auto& counters = s_contention[static_cast<size_t>(kind)];
		return {.waits = counters.waits.exchange(0, std::memory_order_relaxed),
		        .ns    = counters.ns.exchange(0, std::memory_order_relaxed)};
	}

	static void RecordContention(SpinLockClass kind, uint64_t waited_ns) noexcept {
		auto& counters = s_contention[static_cast<size_t>(kind)];
		counters.waits.fetch_add(1, std::memory_order_relaxed);
		counters.ns.fetch_add(waited_ns, std::memory_order_relaxed);
	}

	[[nodiscard]] static uint32_t CurrentThreadId() noexcept { return CurrentThread(); }

	void lock() noexcept KYTY_ACQUIRE() KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto thread = CurrentThread();
		if (m_state.exchange(1, std::memory_order_acquire) != 0) [[unlikely]] {
			LockSlow(thread);
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	void unlock() noexcept KYTY_RELEASE() KYTY_NO_THREAD_SAFETY_ANALYSIS {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		m_state.store(0, std::memory_order_seq_cst);
		if (m_sleepers.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
			WakeSleeper();
		}
#else
		m_state.store(0, std::memory_order_release);
#endif
	}
	[[nodiscard]] bool TryLockSpinning() noexcept KYTY_TRY_ACQUIRE(true) KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto thread = CurrentThread();
		for (uint32_t round = 0;; round++) {
			if (m_state.load(std::memory_order_relaxed) == 0 &&
			    m_state.exchange(1, std::memory_order_acquire) == 0) {
				m_owner.store(thread, std::memory_order_relaxed);
				return true;
			}
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			if (round == SpinRounds) {
				return false;
			}
			Relax();
		}
	}
	[[nodiscard]] bool OwnedByCurrentThread() const noexcept {
		return m_owner.load(std::memory_order_relaxed) == CurrentThread();
	}

private:
	static constexpr uint32_t SpinRounds = 4096;

	static void Relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		_mm_pause();
#elif defined(_M_ARM64)
		__yield();
#elif defined(__aarch64__)
		asm volatile("yield");
#endif
	}

#if defined(_MSC_VER) && !defined(__clang__)
	__declspec(noinline)
#else
	[[gnu::noinline]]
#endif
	void LockSlow(uint32_t thread) noexcept {
		const bool own_core = Common::Thread::HasReservedCore();
		const auto started  = std::chrono::steady_clock::now();
		for (uint32_t round = 0;; round++) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			if (round < SpinRounds || own_core) {
				Relax();
			} else {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
				m_sleepers.fetch_add(1, std::memory_order_seq_cst);
				SleepWhileHeld();
				m_sleepers.fetch_sub(1, std::memory_order_relaxed);
#else
				SleepWhileHeld();
#endif
			}
			if (m_state.load(std::memory_order_relaxed) == 0 &&
			    m_state.exchange(1, std::memory_order_acquire) == 0) {
				const auto waited = std::chrono::steady_clock::now() - started;
				auto&      counters = s_contention[static_cast<size_t>(m_class)];
				counters.waits.fetch_add(1, std::memory_order_relaxed);
				counters.ns.fetch_add(
				    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
				    std::memory_order_relaxed);
				return;
			}
		}
	}

	void SleepWhileHeld() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		uint32_t held = 1;
		(void)::WaitOnAddress(&m_state, &held, sizeof(held), 1);
#else
		std::this_thread::yield();
#endif
	}

	void WakeSleeper() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		::WakeByAddressSingle(&m_state);
#endif
	}

	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		static thread_local const uint32_t tid = GetCurrentThreadId();
		return tid;
#elif defined(__APPLE__)
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	inline static std::array<SpinLockCounters, CLASSES> s_contention {};

	std::atomic_uint32_t m_state {0};
	std::atomic_uint32_t m_owner {0};
	std::atomic_uint32_t m_sleepers {0};
	SpinLockClass        m_class = SpinLockClass::Other;
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	using DeferredRanges = std::vector<PageManager::DeferredRange>;

	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
		for (auto& written: m_cpu_written) {
			written.Fill();
		}
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
	}

	[[nodiscard]] static uint64_t CpuDirtyEpoch() {
		TrackerTrace::Call trace(TrackerTrace::Op::CpuDirtyEpoch);
		const auto result = s_cpu_dirty_epoch.load(std::memory_order_acquire);
		trace.Result(result);
		return result;
	}

	[[nodiscard]] static uint64_t GlobalCpuModificationEpoch() noexcept {
		return s_cpu_dirty_epoch.load(std::memory_order_acquire) +
		       s_gpu_clean_epoch.load(std::memory_order_acquire) +
		       s_host_write_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t CpuAddress() const noexcept { return m_cpu_addr; }

	[[nodiscard]] uint64_t RegionCpuDirtyEpoch() const {
		return m_cpu_dirty_epoch.load(std::memory_order_acquire);
	}

	static constexpr size_t   CPU_DIRTY_CHUNK_PAGES = 16;
	static constexpr uint64_t CPU_DIRTY_CHUNK_BYTES = TRACKER_PAGE_SIZE * CPU_DIRTY_CHUNK_PAGES;
	static constexpr size_t   CPU_DIRTY_CHUNKS      = TRACKER_REGION_PAGES / CPU_DIRTY_CHUNK_PAGES;
	static constexpr size_t   GPU_READY_WORDS       = TRACKER_REGION_PAGES / 64;
	static_assert(TRACKER_REGION_PAGES % CPU_DIRTY_CHUNK_PAGES == 0);
	static_assert(TRACKER_REGION_PAGES % 64 == 0);

	[[nodiscard]] bool IsGpuReadyLockFree(uint64_t offset, uint64_t size) const noexcept {
		if (size == 0) {
			return true;
		}
		const auto [start, end] = GetPageRange(offset, size);
		if (start >= end || start >= TRACKER_REGION_PAGES) {
			return true;
		}
		const size_t clamped_end = std::min(end, TRACKER_REGION_PAGES);
		const size_t first_word  = start / 64;
		const size_t last_word   = (clamped_end - 1) / 64;
		if (first_word == last_word) {
			const uint64_t first_mask = ~uint64_t {0} << (start % 64);
			const uint64_t last_mask =
			    (clamped_end % 64) == 0 ? ~uint64_t {0} : ((uint64_t {1} << (clamped_end % 64)) - 1);
			const uint64_t mask = first_mask & last_mask;
			return (m_gpu_ready_words[first_word].load(std::memory_order_acquire) & mask) == mask;
		}
		const uint64_t epoch = m_gpu_ready_clear_epoch.load(std::memory_order_acquire);
		if ((epoch & 1u) != 0) {
			return false;
		}
		const bool all = !ForEachReadyWord(start, clamped_end, [this](size_t word, uint64_t mask) {
			return (m_gpu_ready_words[word].load(std::memory_order_acquire) & mask) != mask;
		});
		std::atomic_thread_fence(std::memory_order_acquire);
		return all && m_gpu_ready_clear_epoch.load(std::memory_order_relaxed) == epoch;
	}

	[[nodiscard]] uint64_t SumPageCpuDirtyEpoch(size_t start, size_t end, std::memory_order order) const noexcept {
		if (start >= end) return 0;
		if (end - start > 1 && m_cpu_dirty_epoch.load(std::memory_order_acquire) == 1) return 0;
		uint64_t sum = 0;
		if (end - start <= 4) {
			for (auto page = start; page < end; ++page) {
				sum += m_page_cpu_dirty_epoch[page].load(order);
			}
			return sum;
		}
		const auto first_chunk = start / CPU_DIRTY_CHUNK_PAGES;
		const auto last_chunk  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
		for (auto chunk = first_chunk; chunk <= last_chunk; ++chunk) {
			if (m_chunk_cpu_dirty_epoch[chunk].load(std::memory_order_acquire) == 0) continue;
			const auto p0 = std::max(start, chunk * CPU_DIRTY_CHUNK_PAGES);
			const auto p1 = std::min(end, (chunk + 1) * CPU_DIRTY_CHUNK_PAGES);
			for (auto page = p0; page < p1; ++page) {
				sum += m_page_cpu_dirty_epoch[page].load(order);
			}
		}
		return sum;
	}

	[[nodiscard]] uint64_t RangeCpuDirtyEpoch(uint64_t offset, uint64_t size) const noexcept {
		const auto [start, end] = GetPageRange(offset, size);
		return 1 + SumPageCpuDirtyEpoch(start, end, std::memory_order_relaxed);
	}

	[[nodiscard]] uint64_t RangeChunkCpuDirtyEpoch(uint64_t offset, uint64_t size) const noexcept {
		const auto [start, end] = GetPageRange(offset, size);
		if (start >= end) return 0;
		if (start == 0 && end == TRACKER_REGION_PAGES) {
			return m_cpu_dirty_epoch.load(std::memory_order_acquire);
		}
		const auto first_chunk = start / CPU_DIRTY_CHUNK_PAGES;
		const auto last_chunk  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
		uint64_t   sum         = 1;
		for (auto chunk = first_chunk; chunk <= last_chunk; ++chunk) {
			sum += m_chunk_cpu_dirty_epoch[chunk].load(std::memory_order_relaxed);
		}
		return sum;
	}

	[[nodiscard]] uint64_t CpuModificationEpoch() const {
		if (m_deferred_protects.load(std::memory_order_acquire) != 0) return 0;
		return m_cpu_dirty_epoch.load(std::memory_order_acquire) + m_gpu_clean_epoch.load(std::memory_order_acquire) +
		       m_host_write_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t RangeCpuModificationEpoch(uint64_t offset, uint64_t size) const {
		if (m_deferred_protects.load(std::memory_order_acquire) != 0) return 0;
		const auto [start, end] = GetPageRange(offset, size);
		const uint64_t sum = m_host_write_epoch.load(std::memory_order_acquire) + 1;
		return sum + SumPageCpuDirtyEpoch(start, end, std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t RangeWrittenModificationEpoch(uint64_t offset, uint64_t size) const {
		if (m_deferred_protects.load(std::memory_order_acquire) != 0) return 0;
		const auto [start, end] = GetPageRange(offset, size);
		if (start >= end) return 0;
		uint64_t sum = m_gpu_clean_epoch.load(std::memory_order_acquire) +
		               m_host_write_epoch.load(std::memory_order_acquire) + 1;
		if (end - start <= 64) {
			return sum + SumPageCpuDirtyEpoch(start, end, std::memory_order_acquire);
		}
		if (m_cpu_dirty_epoch.load(std::memory_order_acquire) == 1) return sum;
		const auto first_chunk = start / CPU_DIRTY_CHUNK_PAGES;
		const auto last_chunk  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
		for (auto chunk = first_chunk; chunk <= last_chunk; ++chunk) {
			sum += m_chunk_cpu_dirty_epoch[chunk].load(std::memory_order_acquire);
		}
		return sum;
	}
	void BeginDeferredProtection() noexcept {
		s_host_write_epoch.fetch_add(1, std::memory_order_acq_rel);
		m_deferred_protects.fetch_add(1, std::memory_order_acq_rel);
	}
	[[nodiscard]] bool DeferredProtectionPending() const noexcept {
		return m_deferred_protects.load(std::memory_order_acquire) != 0;
	}
	void BeginPendingUnprotect(std::span<const PageManager::DeferredRange> ranges) noexcept {
		for (const auto& range: ranges) {
			if (range.size == 0) continue;
			const auto first_page = static_cast<size_t>((range.address - m_cpu_addr) / TRACKER_PAGE_SIZE);
			const auto last_page  = static_cast<size_t>((range.address + range.size - 1 - m_cpu_addr) / TRACKER_PAGE_SIZE);
			for (size_t page = first_page; page <= last_page; ++page) {
				m_page_pending_unprotects[page].fetch_add(1, std::memory_order_acq_rel);
			}
			const auto first_band = first_page / CPU_DIRTY_CHUNK_PAGES;
			const auto last_band  = last_page / CPU_DIRTY_CHUNK_PAGES;
			for (size_t band = first_band; band <= last_band; ++band) {
				m_pending_unprotects[band].fetch_add(1, std::memory_order_acq_rel);
			}
		}
	}
	void EndPendingUnprotect(std::span<const PageManager::DeferredRange> ranges) noexcept {
		for (const auto& range: ranges) {
			if (range.size == 0) continue;
			const auto first_page = static_cast<size_t>((range.address - m_cpu_addr) / TRACKER_PAGE_SIZE);
			const auto last_page  = static_cast<size_t>((range.address + range.size - 1 - m_cpu_addr) / TRACKER_PAGE_SIZE);
			for (size_t page = first_page; page <= last_page; ++page) {
				m_page_pending_unprotects[page].fetch_sub(1, std::memory_order_acq_rel);
			}
			const auto first_band = first_page / CPU_DIRTY_CHUNK_PAGES;
			const auto last_band  = last_page / CPU_DIRTY_CHUNK_PAGES;
			for (size_t band = first_band; band <= last_band; ++band) {
				m_pending_unprotects[band].fetch_sub(1, std::memory_order_acq_rel);
			}
		}
	}
	[[nodiscard]] bool PendingUnprotectPage(size_t page) const noexcept {
		return m_pending_unprotects[page / CPU_DIRTY_CHUNK_PAGES].load(std::memory_order_acquire) != 0 &&
		       m_page_pending_unprotects[page].load(std::memory_order_acquire) != 0;
	}
	[[nodiscard]] bool PendingUnprotect(uint64_t offset) const noexcept {
		return PendingUnprotectPage(static_cast<size_t>(offset / TRACKER_PAGE_SIZE));
	}
	void ApplyDeferredProtection(uint64_t vaddr, uint64_t size) {
		TrackerTrace::Call trace(TrackerTrace::Op::ApplyDeferredProtection, m_cpu_addr / TRACKER_REGION_SIZE, vaddr, size);
		m_page_manager.ReapplyProtection(vaddr, size);
		s_host_write_epoch.fetch_add(1, std::memory_order_acq_rel);
		m_host_write_epoch.fetch_add(1, std::memory_order_acq_rel);
		m_deferred_protects.fetch_sub(1, std::memory_order_acq_rel);
	}
	void CancelDeferredProtection() noexcept {
		s_host_write_epoch.fetch_add(1, std::memory_order_acq_rel);
		m_deferred_protects.fetch_sub(1, std::memory_order_acq_rel);
	}
	void NoteHostWrite() noexcept {
		s_host_write_epoch.fetch_add(1, std::memory_order_release);
		m_host_write_epoch.fetch_add(1, std::memory_order_release);
	}

	[[nodiscard]] static uint64_t GpuCleanEpoch() {
		TrackerTrace::Call trace(TrackerTrace::Op::GpuCleanEpoch);
		const auto result = s_gpu_clean_epoch.load(std::memory_order_acquire);
		trace.Result(result);
		return result;
	}

	[[nodiscard]] uint64_t RegionGpuCleanEpoch() const {
		return m_gpu_clean_epoch.load(std::memory_order_acquire);
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	[[nodiscard]] bool EverGpuWritten(uint64_t offset, uint64_t size) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto [start, end] = GetPageRange(offset, size);
		return m_gpu_written.Any(start, end);
	}

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	template <DirtySource source>
	[[nodiscard]] bool IsModifiedUnlocked(uint64_t offset, uint64_t size) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const bool any = source == DirtySource::Cpu ? m_has_cpu_dirty.load(std::memory_order_acquire)
		                                            : m_has_gpu_dirty.load(std::memory_order_acquire);
		return any && IsModified<source>(offset, size);
	}

	[[nodiscard]] uint64_t CleanGpuPrefix(uint64_t offset, uint64_t size) const KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		if (start >= end) {
			return 0;
		}
		const auto dirty_first = m_gpu_dirty.FirstRangeFrom(start).first;
		const auto clean_end   = std::min(end, dirty_first);
		if (clean_end <= start) {
			return 0;
		}
		return std::min(size, clean_end * TRACKER_PAGE_SIZE - offset);
	}

	[[nodiscard]] uint64_t CleanGpuPrefixUnlocked(uint64_t offset, uint64_t size) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		if (!m_has_gpu_dirty.load(std::memory_order_acquire)) {
			return size;
		}
		return CleanGpuPrefix(offset, size);
	}

	struct WriteBlockProbe {
		uint32_t opened  = 0;
		bool     gpu     = false;
		bool     tracked = false;
	};

	[[nodiscard]] WriteBlockProbe OpenWriteBlock(uint64_t offset, uint64_t block_size, bool open_block,
	                                             DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		const auto page  = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last  = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		WriteBlockProbe probe {.gpu = m_gpu_written.Any(first, last), .tracked = !m_cpu_dirty.Get(page)};
		NoteGuestWriteFault(offset);
		if (!open_block || m_gpu_dirty.Get(page)) {
			return probe;
		}
		probe.opened = OpenBlockPages(page, first, last, deferred);
		return probe;
	}

	struct WriteFaultProbe {
		uint32_t opened  = 0;
		bool     gpu     = false;
		bool     tracked = false;
		bool     done    = false;
	};

	[[nodiscard]] WriteFaultProbe FaultWrite(uint64_t offset, uint64_t block_size, bool open_block, uint64_t mark_size,
	                                         DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		const auto page  = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last  = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		return FaultWritePages(offset, page, first, last, first, last, open_block, mark_size, deferred);
	}

	[[nodiscard]] WriteFaultProbe FaultWriteSpan(uint64_t offset, uint64_t block_size, uint64_t span_offset,
	                                             uint64_t span_size, bool open_block, uint64_t mark_size,
	                                             DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		const auto page                   = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first                  = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last                   = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		const auto [span_first, span_last] = ClampSpanPages(page, first, last, span_offset, span_size);
		return FaultWritePages(offset, page, first, last, span_first, span_last, open_block, mark_size, deferred);
	}

	[[nodiscard]] bool WriteFaultFindsOpen(uint64_t offset, uint64_t block_size, bool open_block, uint64_t mark_size,
	                                       bool* gpu) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto page  = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last  = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		return WriteFaultFindsOpenPages(offset, page, first, last, first, last, open_block, mark_size, gpu);
	}

	[[nodiscard]] bool WriteFaultFindsOpenSpan(uint64_t offset, uint64_t block_size, uint64_t span_offset,
	                                           uint64_t span_size, bool open_block, uint64_t mark_size,
	                                           bool* gpu) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto page                   = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first                  = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last                   = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		const auto [span_first, span_last] = ClampSpanPages(page, first, last, span_offset, span_size);
		return WriteFaultFindsOpenPages(offset, page, first, last, span_first, span_last, open_block, mark_size, gpu);
	}

	void NoteCpuWriteOnOpenPage(uint64_t offset, uint64_t block_size, bool open_block, uint64_t mark_size) noexcept
	    KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto first = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last  = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		NoteCpuWriteOnOpenPagePages(offset, first, last, open_block, mark_size);
	}

	void NoteCpuWriteOnOpenPageSpan(uint64_t offset, uint64_t block_size, uint64_t span_offset, uint64_t span_size,
	                                bool open_block, uint64_t mark_size) noexcept KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto page                   = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first                  = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last                   = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		const auto [span_first, span_last] = ClampSpanPages(page, first, last, span_offset, span_size);
		NoteCpuWriteOnOpenPagePages(offset, span_first, span_last, open_block, mark_size);
	}

private:
	[[nodiscard]] static std::pair<size_t, size_t> ClampSpanPages(size_t page, size_t first, size_t last,
	                                                              uint64_t span_offset, uint64_t span_size) noexcept {
		if (span_offset >= TRACKER_REGION_SIZE || span_size == 0) {
			return {page, page + 1};
		}
		const uint64_t clamped_end =
		    span_size > TRACKER_REGION_SIZE - span_offset ? TRACKER_REGION_SIZE : span_offset + span_size;
		const auto raw_first = std::max(first, static_cast<size_t>(span_offset / TRACKER_PAGE_SIZE));
		const auto raw_last  = std::min(last, static_cast<size_t>(clamped_end / TRACKER_PAGE_SIZE));
		if (raw_first >= raw_last || page < raw_first || page >= raw_last) {
			return {page, page + 1};
		}
		return {raw_first, raw_last};
	}
	[[nodiscard]] WriteFaultProbe FaultWritePages(uint64_t offset, size_t page, size_t block_first, size_t block_last,
	                                              size_t span_first, size_t span_last, bool open_block,
	                                              uint64_t mark_size, DeferredRanges* deferred) KYTY_REQUIRES(lock) {
		WriteFaultProbe probe {.gpu = m_gpu_written.Any(block_first, block_last), .tracked = !m_cpu_dirty.Get(page)};
		NoteGuestWriteFault(offset);
		if (open_block) {
			if (!m_gpu_dirty.Get(page)) {
				probe.opened = OpenBlockPages(page, span_first, span_last, deferred);
				probe.done   = true;
			}
			return probe;
		}
		if (!m_gpu_dirty.Get(page)) {
			const auto prefix = CleanGpuPrefix(offset, mark_size);
			ChangeState<DirtySource::Cpu, true>(offset, prefix, deferred);
			probe.done = true;
		}
		return probe;
	}

	[[nodiscard]] bool WriteFaultFindsOpenPages(uint64_t offset, size_t page, size_t block_first, size_t block_last,
	                                            size_t span_first, size_t span_last, bool open_block,
	                                            uint64_t mark_size, bool* gpu) const KYTY_NO_THREAD_SAFETY_ANALYSIS {
		if (!m_cpu_dirty.Get(page) || m_gpu_dirty.Get(page)) {
			return false;
		}
		*gpu = m_gpu_written.Any(block_first, block_last);
		if (!open_block) {
			const auto [start, end] = GetPageRange(offset, mark_size);
			RegionBits closed(~m_cpu_dirty, start, end);
			return closed.None() && !m_gpu_dirty.Any(start, end);
		}
		RegionBits closed(~m_cpu_dirty, span_first, span_last);
		closed &= RegionBits(~m_gpu_dirty, span_first, span_last);
		closed &= RegionBits(~m_gpu_noted, span_first, span_last);
		return closed.None();
	}

	void NoteCpuWriteOnOpenPagePages(uint64_t offset, size_t span_first, size_t span_last, bool open_block,
	                                 uint64_t mark_size) noexcept KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto page         = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto [start, end] = open_block ? std::pair {span_first, span_last} : GetPageRange(offset, mark_size);
		RegionBits written(m_cpu_dirty, start, end);
		if (open_block) {
			RegionBits noted(m_gpu_noted, span_first, span_last);
			noted.Unset(page);
			written &= ~noted;
		}
		for (auto& consumer: m_cpu_written) {
			consumer.SetAtomic(written);
		}
		MarkAllCpuWritten();
		for (const auto [begin, finish]: written) {
			AdvancePageCpuDirtyEpoch(begin, finish);
		}
		NoteGuestWriteFault(offset);
		m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
	}

public:

	[[nodiscard]] static uint64_t TakeOpenedUploadBytes() noexcept {
		TrackerTrace::Call trace(TrackerTrace::Op::TakeOpenedUploadBytes);
		const auto result = s_opened_upload_bytes.exchange(0, std::memory_order_relaxed);
		trace.Result(result);
		return result;
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size, DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits    = GetBits<source>();
		if constexpr (source == DirtySource::Gpu && enable) {
			if (bits.All(start, end) && m_gpu_written.All(start, end)) {
				if (!m_cpu_dirty.Any(start, end)) {
					SetGpuReadyRange(start, end);
				} else {
					for (const auto [first, last]: RegionBits(~m_cpu_dirty, start, end)) {
						SetGpuReadyRange(first, last);
					}
				}
				return;
			}
		}
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (source == DirtySource::Cpu && enable) {
			ClearGpuReadyRange(start, end);
			const size_t deferred_before = deferred != nullptr ? deferred->size() : 0;
			if (deferred != nullptr) {
				UpdateProtection<false, false>(changed, deferred);
				if (deferred->size() > deferred_before) {
					BeginPendingUnprotect(std::span<const PageManager::DeferredRange>(*deferred).subspan(deferred_before));
				}
			}
			bits.SetRange(start, end);
			m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
			for (auto& written: m_cpu_written) {
				written.SetRangeAtomic(start, end);
			}
			MarkAllCpuWritten();
			AdvancePageCpuDirtyEpoch(start, end);
			m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			if (deferred == nullptr) {
				UpdateProtection<false, false>(changed, nullptr);
			}
			return;
		}
		if constexpr (source == DirtySource::Gpu && !enable) {
			ClearGpuReadyRange(start, end);
		}
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			NoteOpenedUpload(nullptr, changed);
			m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
			UpdateProtection<true, false>(changed, deferred);
		} else {
			if constexpr (!enable) {
				m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
			} else {
				m_gpu_written.SetRange(start, end);
			}
			UpdateProtection<enable, true>(changed);
			if constexpr (enable) {
				if (!m_cpu_dirty.Any(start, end)) {
					SetGpuReadyRange(start, end);
				} else {
					for (const auto [first, last]: RegionBits(~m_cpu_dirty, start, end)) {
						SetGpuReadyRange(first, last);
					}
				}
			}
		}
	}

	void HandOverGpuToCpu(uint64_t gpu_offset, uint64_t gpu_size, uint64_t cpu_offset, uint64_t cpu_size)
	    KYTY_REQUIRES(lock) {
		const auto [g_start, g_end] = GetPageRange(gpu_offset, gpu_size);
		const auto [c_start, c_end] = GetPageRange(cpu_offset, cpu_size);
		ClearGpuReadyRange(g_start, g_end);
		ClearGpuReadyRange(c_start, c_end);
		RegionBits gpu_changed(m_gpu_dirty, g_start, g_end);
		m_gpu_dirty.UnsetRange(g_start, g_end);
		m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
		s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
		if (!gpu_changed.None()) {
			m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
		}
		if (m_gpu_dirty.Any(c_start, c_end)) {
			EXIT("CPU dirty state conflicts with GPU dirty state\n");
		}
		RegionBits cpu_changed(~m_cpu_dirty, c_start, c_end);
		m_cpu_dirty.SetRange(c_start, c_end);
		m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		for (auto& written: m_cpu_written) {
			written.SetRangeAtomic(c_start, c_end);
		}
		MarkAllCpuWritten();
		AdvancePageCpuDirtyEpoch(c_start, c_end);
		m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
		if (!gpu_changed.None() && !cpu_changed.None()) {
			m_page_manager.UntrackReadAndWriteForRegion(m_cpu_addr, gpu_changed, cpu_changed);
		} else if (!gpu_changed.None()) {
			UpdateProtection<false, true>(gpu_changed);
		} else if (!cpu_changed.None()) {
			UpdateProtection<false, false>(cpu_changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func, DeferredRanges* deferred = nullptr)
	    KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			if constexpr (source == DirtySource::Cpu) {
				bool any_unprotecting = false;
				if (deferred != nullptr) {
					const auto first_band = start / CPU_DIRTY_CHUNK_PAGES;
					const auto last_band  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
					for (auto band = first_band; band <= last_band; ++band) {
						if (m_pending_unprotects[band].load(std::memory_order_acquire) != 0) {
							any_unprotecting = true;
							break;
						}
					}
				}
				if (!any_unprotecting) {
					bits.UnsetRange(start, end);
					NoteOpenedUpload(&mask, mask);
					m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
					UpdateProtection<true, false>(mask, deferred);
				} else {
					RegionBits clean(mask);
					const auto first_band = start / CPU_DIRTY_CHUNK_PAGES;
					const auto last_band  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
					for (auto band = first_band; band <= last_band; ++band) {
						if (m_pending_unprotects[band].load(std::memory_order_acquire) != 0) {
							const auto band_first = band * CPU_DIRTY_CHUNK_PAGES;
							const auto band_last  = band_first + CPU_DIRTY_CHUNK_PAGES;
							for (auto page = band_first; page < band_last; ++page) {
								if (m_page_pending_unprotects[page].load(std::memory_order_acquire) != 0) {
									clean.Unset(page);
								}
							}
						}
					}
					bits &= ~clean;
					NoteOpenedUpload(&mask, clean);
					m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
					UpdateProtection<true, false>(clean, deferred);
				}
			} else {
				ClearGpuReadyRange(start, end);
				bits.UnsetRange(start, end);
				m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	template <typename Func>
	void ConsumeCpuDirtyRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges, Func&& func,
	                           DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		RegionBits mask;
		for (const auto& [offset, size]: ranges) {
			const auto [start, end] = GetPageRange(offset, size);
			if (m_cpu_dirty.FirstRangeFrom(start).first < end) {
				mask |= RegionBits(m_cpu_dirty, start, end);
			}
		}
		if (mask.None()) {
			return;
		}
		bool any_unprotecting = false;
		if (deferred != nullptr) {
			const auto first_band = mask.FirstRange().first / CPU_DIRTY_CHUNK_PAGES;
			const auto last_band  = (mask.LastRange().second - 1) / CPU_DIRTY_CHUNK_PAGES;
			for (auto band = first_band; band <= last_band; ++band) {
				if (m_pending_unprotects[band].load(std::memory_order_acquire) != 0) {
					any_unprotecting = true;
					break;
				}
			}
		}
		if (!any_unprotecting) {
			for (const auto [first, last]: mask) {
				m_cpu_dirty.UnsetRange(first, last);
			}
			NoteOpenedUpload(&mask, mask);
			m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
			UpdateProtection<true, false>(mask, deferred);
		} else {
			RegionBits clean(mask);
			const auto first_band = mask.FirstRange().first / CPU_DIRTY_CHUNK_PAGES;
			const auto last_band  = (mask.LastRange().second - 1) / CPU_DIRTY_CHUNK_PAGES;
			for (auto band = first_band; band <= last_band; ++band) {
				if (m_pending_unprotects[band].load(std::memory_order_acquire) != 0) {
					const auto band_first = band * CPU_DIRTY_CHUNK_PAGES;
					const auto band_last  = band_first + CPU_DIRTY_CHUNK_PAGES;
					for (auto page = band_first; page < band_last; ++page) {
						if (m_page_pending_unprotects[page].load(std::memory_order_acquire) != 0) {
							clean.Unset(page);
						}
					}
				}
			}
			m_cpu_dirty &= ~clean;
			NoteOpenedUpload(&mask, clean);
			m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
			UpdateProtection<true, false>(clean, deferred);
		}
		for (size_t index = 0; index < ranges.size(); index++) {
			const auto [start, end] = GetPageRange(ranges[index].first, ranges[index].second);
			for (const auto [first, last]: RegionBits(mask, start, end)) {
				func(index, m_cpu_addr + first * TRACKER_PAGE_SIZE,
				     (last - first) * TRACKER_PAGE_SIZE);
			}
		}
	}

	template <typename Func>
	bool ConsumeCpuDirtyRangesKeepingBusy(std::span<const std::pair<uint64_t, uint64_t>> ranges, uint32_t sync,
	                                      Func&& func, DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		constexpr uint32_t MaxGap           = 3;
		constexpr uint8_t  MinWrites        = 3;
		constexpr uint32_t RevalidatePeriod = 12;
		RegionBits mask;
		for (const auto& [offset, size]: ranges) {
			const auto [start, end] = GetPageRange(offset, size);
			if (m_cpu_dirty.FirstRangeFrom(start).first < end) {
				mask |= RegionBits(m_cpu_dirty, start, end);
			}
		}
		if (mask.None()) {
			return false;
		}
		if (m_busy == nullptr) {
			m_busy = std::make_unique<BusyPages>();
			m_busy_published.store(m_busy.get(), std::memory_order_release);
		}
		auto&      busy = *m_busy;
		RegionBits clean;
		bool       kept = false;
		for (const auto [first, last]: mask) {
			for (auto page = first; page < last; page++) {
				if (busy.faulted.Get(page)) {
					busy.faulted.UnsetAtomic(page);
					const bool soon   = busy.seen[page] != 0 && sync - busy.seen[page] <= MaxGap;
					busy.writes[page] = soon ? static_cast<uint8_t>(std::min(busy.writes[page] + 1, 255)) : 1;
				}
				busy.seen[page] = sync;
				const bool unprotecting = deferred != nullptr && PendingUnprotectPage(page);
				if (unprotecting || (busy.writes[page] >= MinWrites && sync - busy.cleaned[page] < RevalidatePeriod &&
				                     !m_gpu_written.Get(page))) {
					kept = true;
				} else {
					busy.writes[page]  = std::min(busy.writes[page], static_cast<uint8_t>(MinWrites - 1));
					busy.cleaned[page] = sync;
					clean.Set(page);
					m_cpu_dirty.Unset(page);
				}
			}
		}
		NoteOpenedUpload(&mask, clean);
		m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		UpdateProtection<true, false>(clean, deferred);
		if (kept) {
			m_kept_sync.store(sync, std::memory_order_relaxed);
		}
		for (size_t index = 0; index < ranges.size(); index++) {
			const auto [start, end] = GetPageRange(ranges[index].first, ranges[index].second);
			for (const auto [first, last]: RegionBits(mask, start, end)) {
				func(index, m_cpu_addr + first * TRACKER_PAGE_SIZE,
				     (last - first) * TRACKER_PAGE_SIZE);
			}
		}
		return kept;
	}

	void NoteGuestWriteFault(uint64_t offset) noexcept {
		if (auto* busy = m_busy_published.load(std::memory_order_acquire); busy != nullptr) {
			busy->faulted.SetAtomic(static_cast<size_t>(offset / TRACKER_PAGE_SIZE));
		}
	}

	[[nodiscard]] uint32_t KeptSync() const { return m_kept_sync.load(std::memory_order_relaxed); }

	template <typename Func>
	void ConsumeCpuWritten(CpuWriteConsumer consumer, uint64_t offset, uint64_t size, Func&& func) KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		const auto idx          = static_cast<size_t>(consumer);
		const auto epoch_before = m_cpu_written_epoch.load(std::memory_order_acquire);
		RegionBits mask         = m_cpu_written[idx].TakeRange(start, end);
		if (m_cpu_written[idx].None()) {
			m_cpu_written_consumed[idx].store(epoch_before, std::memory_order_release);
		}
		mask |= RegionBits(m_cpu_dirty, start, end);
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	template <typename Func>
	void MarkGpuDirtyUnlessCpuDirty(uint64_t offset, uint64_t size, Func&& func) KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		RegionBits tracked;
		tracked.SetRange(start, end);
		m_gpu_written |= tracked;
		m_gpu_noted |= tracked;
		RegionBits mask(~m_cpu_dirty, start, end);
		if (mask.None()) {
			return;
		}
		auto either = m_cpu_dirty;
		either |= m_gpu_dirty;
		RegionBits changed(~either, start, end);
		for (const auto [first, last]: mask) {
			m_gpu_dirty.SetRange(first, last);
		}
		UpdateProtection<true, true>(changed);
		for (const auto [first, last]: mask) {
			SetGpuReadyRange(first, last);
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	void MarkCpuDirtyUnlessGpuDirty(uint64_t offset, uint64_t size) KYTY_REQUIRES(lock) {
		MarkCpuDirtyUnlessGpuDirty(offset, size, [](uint64_t, uint64_t) {});
	}

	template <typename Func>
	void MarkCpuDirtyUnlessGpuDirty(uint64_t offset, uint64_t size, Func&& gpu_dirty,
	                                DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		const auto [start, end] = GetPageRange(offset, size);
		for (const auto [first, last]: RegionBits(m_gpu_dirty, start, end)) {
			gpu_dirty(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
		for (const auto [first, last]: RegionBits(~m_gpu_dirty, start, end)) {
			ChangeState<DirtySource::Cpu, true>(first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE, deferred);
		}
	}

	bool CopyCpuDirty(RegionBits& pages) const KYTY_REQUIRES(lock) {
		pages.Clear();
		pages |= m_cpu_dirty;
		return !pages.None();
	}

	[[nodiscard]] bool HasCpuDirty() const {
		return m_has_cpu_dirty.load(std::memory_order_acquire);
	}

	[[nodiscard]] bool HasCpuWrittenOrDirty(CpuWriteConsumer consumer) const noexcept {
		const auto idx = static_cast<size_t>(consumer);
		return m_has_cpu_dirty.load(std::memory_order_acquire) ||
		       m_cpu_written_consumed[idx].load(std::memory_order_acquire) !=
		           m_cpu_written_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] bool HasGpuDirty() const {
		return m_has_gpu_dirty.load(std::memory_order_acquire);
	}

#if defined(ANYPS5_KYTY_TRACKER_TRACE)
	[[nodiscard]] uint64_t TraceDigest() const KYTY_REQUIRES(lock) {
		uint64_t digest = 0x6A09E667F3BCC908ull;
		const auto mix = [&](uint64_t value) { digest = (digest ^ value) * 0x100000001B3ull; };
		const auto mix_bits = [&](const RegionBits& bits) {
			for (size_t first = 0; first < TRACKER_REGION_PAGES; first += 64) {
				uint64_t word = 0;
				for (size_t bit = 0; bit < 64; ++bit) word |= uint64_t {bits.Get(first + bit)} << bit;
				mix(word);
			}
		};
		mix(m_cpu_addr);
		mix_bits(m_cpu_dirty);
		for (const auto& written: m_cpu_written) mix_bits(written);
		mix_bits(m_gpu_dirty);
		mix_bits(m_gpu_written);
		mix_bits(m_gpu_noted);
		mix_bits(m_block_opened);
		mix(m_has_cpu_dirty.load(std::memory_order_acquire));
		mix(m_has_gpu_dirty.load(std::memory_order_acquire));
		mix(m_cpu_dirty_epoch.load(std::memory_order_acquire));
		mix(m_gpu_clean_epoch.load(std::memory_order_acquire));
		mix(m_kept_sync.load(std::memory_order_acquire));
		mix(m_host_write_epoch.load(std::memory_order_acquire));
		mix(m_deferred_protects.load(std::memory_order_acquire));
		mix(m_any_block_opened);
		mix(m_busy != nullptr);
		mix(m_busy_published.load(std::memory_order_acquire) != nullptr);
		if (m_busy != nullptr) {
			for (const auto value: m_busy->seen) mix(value);
			for (const auto value: m_busy->cleaned) mix(value);
			for (const auto value: m_busy->writes) mix(value);
			mix_bits(m_busy->faulted);
		}
		return digest;
	}
#endif

	TrackingSpinLock lock {SpinLockClass::Tracker};

private:
	friend struct BufferCacheTestAccess;

	template <typename Func>
	static bool ForEachReadyWord(size_t start, size_t end, Func&& func) noexcept {
		if (start >= end || start >= TRACKER_REGION_PAGES) {
			return false;
		}
		end = std::min(end, TRACKER_REGION_PAGES);
		const size_t   first_word = start / 64;
		const size_t   last_word  = (end - 1) / 64;
		const uint64_t first_mask = ~uint64_t {0} << (start % 64);
		const uint64_t last_mask  = (end % 64) == 0 ? ~uint64_t {0} : ((uint64_t {1} << (end % 64)) - 1);
		if (first_word == last_word) {
			return func(first_word, first_mask & last_mask);
		}
		if (func(first_word, first_mask)) {
			return true;
		}
		for (size_t word = first_word + 1; word < last_word; ++word) {
			if (func(word, ~uint64_t {0})) {
				return true;
			}
		}
		return func(last_word, last_mask);
	}

	void SetGpuReadyRange(size_t start, size_t end) noexcept KYTY_REQUIRES(lock) {
		ForEachReadyWord(start, end, [this](size_t word, uint64_t mask) {
			const uint64_t cur = m_gpu_ready_words[word].load(std::memory_order_relaxed);
			if ((cur & mask) != mask) {
				m_gpu_ready_words[word].store(cur | mask, std::memory_order_release);
			}
			return false;
		});
	}

	void ClearGpuReadyRange(size_t start, size_t end) noexcept KYTY_REQUIRES(lock) {
		bool cleared = false;
		ForEachReadyWord(start, end, [this, &cleared](size_t word, uint64_t mask) {
			const uint64_t cur = m_gpu_ready_words[word].load(std::memory_order_relaxed);
			if ((cur & mask) != 0) {
				if (!cleared) {
					m_gpu_ready_clear_epoch.fetch_add(1, std::memory_order_acq_rel);
					cleared = true;
				}
				m_gpu_ready_words[word].store(cur & ~mask, std::memory_order_release);
			}
			return false;
		});
		if (cleared) {
			m_gpu_ready_clear_epoch.fetch_add(1, std::memory_order_release);
		}
	}

	void AdvancePageCpuDirtyEpoch(size_t start, size_t end) noexcept {
		if (start >= end) return;
		for (auto page = start; page < end; ++page) {
			m_page_cpu_dirty_epoch[page].fetch_add(1, std::memory_order_acq_rel);
		}
		const auto first_chunk = start / CPU_DIRTY_CHUNK_PAGES;
		const auto last_chunk  = (end - 1) / CPU_DIRTY_CHUNK_PAGES;
		for (auto chunk = first_chunk; chunk <= last_chunk; ++chunk) {
			m_chunk_cpu_dirty_epoch[chunk].fetch_add(1, std::memory_order_acq_rel);
		}
	}

	uint32_t OpenBlockPages(size_t page, size_t first, size_t last, DeferredRanges* deferred = nullptr)
	    KYTY_REQUIRES(lock) {
		RegionBits open(~m_gpu_dirty, first, last);
		RegionBits noted(m_gpu_noted, first, last);
		noted.Unset(page);
		open &= ~noted;
		RegionBits clean(~m_cpu_dirty, first, last);
		clean &= open;
		uint32_t opened = 0;
		for (const auto [begin, end]: clean) {
			opened += static_cast<uint32_t>(end - begin);
		}
		for (const auto [begin, end]: open) {
			ChangeState<DirtySource::Cpu, true>(begin * TRACKER_PAGE_SIZE, (end - begin) * TRACKER_PAGE_SIZE, deferred);
		}
		clean.Unset(page);
		if (!clean.None()) {
			m_block_opened |= clean;
			m_any_block_opened = true;
		}
		return opened;
	}

	void NoteOpenedUpload(const RegionBits* uploaded, const RegionBits& cleaned) KYTY_REQUIRES(lock) {
		if (!m_any_block_opened) {
			return;
		}
		if (uploaded != nullptr) {
			RegionBits hit(*uploaded);
			hit &= m_block_opened;
			uint64_t pages = 0;
			for (const auto [first, last]: hit) {
				pages += last - first;
			}
			if (pages != 0) {
				s_opened_upload_bytes.fetch_add(pages * TRACKER_PAGE_SIZE, std::memory_order_relaxed);
			}
		}
		m_block_opened &= ~cleaned;
		m_any_block_opened = !m_block_opened.None();
	}

	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed, DeferredRanges* deferred = nullptr) KYTY_REQUIRES(lock) {
		if (changed.None()) {
			return;
		}
		if constexpr (is_read) {
			m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
		}
		m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed, deferred);
	}

	template <DirtySource source>
	RegionBits& GetBits() KYTY_REQUIRES(lock) {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const KYTY_REQUIRES(lock) {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	void MarkAllCpuWritten() noexcept {
		m_cpu_written_epoch.fetch_add(1, std::memory_order_acq_rel);
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty KYTY_GUARDED_BY(lock);
	std::array<RegionBits, CPU_WRITE_CONSUMERS> m_cpu_written KYTY_GUARDED_BY(lock);
	RegionBits   m_gpu_dirty KYTY_GUARDED_BY(lock);
	std::atomic_bool                                       m_has_cpu_dirty {true};
	std::atomic<uint64_t>                                  m_cpu_written_epoch {1};
	std::array<std::atomic<uint64_t>, CPU_WRITE_CONSUMERS> m_cpu_written_consumed {};
	std::atomic_bool      m_has_gpu_dirty {false};
	std::array<std::atomic<uint64_t>, GPU_READY_WORDS> m_gpu_ready_words {};
	std::atomic<uint64_t> m_gpu_ready_clear_epoch {0};
	std::atomic<uint64_t> m_cpu_dirty_epoch {1};
	std::atomic<uint64_t> m_gpu_clean_epoch {1};
	struct BusyPages {
		std::array<uint32_t, TRACKER_REGION_PAGES> seen {};
		std::array<uint32_t, TRACKER_REGION_PAGES> cleaned {};
		std::array<uint8_t, TRACKER_REGION_PAGES>  writes {};
		RegionBits                                 faulted;
	};
	RegionBits                 m_gpu_written KYTY_GUARDED_BY(lock);
	RegionBits                 m_gpu_noted KYTY_GUARDED_BY(lock);
	RegionBits                 m_block_opened KYTY_GUARDED_BY(lock);
	bool                       m_any_block_opened KYTY_GUARDED_BY(lock) = false;
	std::unique_ptr<BusyPages> m_busy KYTY_GUARDED_BY(lock);
	std::atomic<BusyPages*>    m_busy_published {nullptr};
	std::atomic<uint32_t>      m_kept_sync {0};
	std::atomic<uint64_t> m_host_write_epoch {0};
	std::array<std::atomic<uint64_t>, TRACKER_REGION_PAGES> m_page_cpu_dirty_epoch {};
	std::array<std::atomic<uint64_t>, CPU_DIRTY_CHUNKS>     m_chunk_cpu_dirty_epoch {};
	std::atomic<uint32_t> m_deferred_protects {0};
	std::array<std::atomic<uint32_t>, CPU_DIRTY_CHUNKS>     m_pending_unprotects {};
	std::array<std::atomic<uint32_t>, TRACKER_REGION_PAGES> m_page_pending_unprotects {};

	alignas(64) inline static std::atomic<uint64_t> s_cpu_dirty_epoch {0};
	alignas(64) inline static std::atomic<uint64_t> s_gpu_clean_epoch {0};
	alignas(64) inline static std::atomic<uint64_t> s_host_write_epoch {0};
	alignas(64) inline static std::atomic<uint64_t> s_opened_upload_bytes {0};
};

}

#endif
