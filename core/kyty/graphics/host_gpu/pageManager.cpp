#include "graphics/host_gpu/pageManager.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/hotWriteWatch.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/sparseArray.h"
#include "graphics/host_gpu/trackerTrace.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cinttypes>
#include <cstring>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#if defined(ANYPS5_KYTY_TRACKER_REPLAY)
namespace Replay {
bool Active();
bool HotAvailable();
uint64_t Now();
}
#endif

namespace Libs::Graphics {
namespace {

constexpr uint64_t PAGE_SIZE    = TRACKER_PAGE_SIZE;
constexpr uint64_t REGION_SIZE  = TRACKER_REGION_SIZE;
constexpr uint64_t ADDRESS_SIZE = TRACKER_ADDRESS_SIZE;
constexpr uint64_t REGION_COUNT = ADDRESS_SIZE / REGION_SIZE;

constexpr uint64_t REGION_PAGES = REGION_SIZE / PAGE_SIZE;
constexpr uint64_t READ_GRANULE_SIZE  = 64 * 1024;
constexpr uint64_t READ_GRANULE_PAGES = READ_GRANULE_SIZE / PAGE_SIZE;
constexpr size_t   LOCK_BANDS            = REGION_PAGES / READ_GRANULE_PAGES;
constexpr size_t   BAND_PAGES            = READ_GRANULE_PAGES;
constexpr size_t   PENDING_PROTECT_BATCH = 32;
static_assert(REGION_PAGES % READ_GRANULE_PAGES == 0u);
static_assert(REGION_PAGES / READ_GRANULE_PAGES == 64u);
static_assert(LOCK_BANDS == 64u);
static_assert(BAND_PAGES == 16u);

constexpr uint8_t  HOT_COLD           = 0;
constexpr uint8_t  HOT_ON             = 1;
constexpr uint8_t  HOT_REFUSED        = 2;
constexpr uint8_t  HOT_PROMOTING      = 3;
constexpr uint8_t  HOT_DEMOTING       = 4;
constexpr uint8_t  HOT_CANCELLED      = 5;
constexpr uint8_t  HOT_FAULTS         = 2;
constexpr uint64_t HOT_WINDOW_NS      = 1'000'000'000;
constexpr uint32_t HOT_IDLE_SECONDS   = 4;
constexpr uint32_t HOT_PAGE_CAP       = 16384;
constexpr size_t   HOT_IDLE_PER_SWEEP = 1024;
constexpr uint64_t HOT_GRANULE_SIZE   = 2 * 1024 * 1024;
constexpr uint64_t HOT_CLUSTER_GAP    = 64 * 1024;

[[noreturn]] void Fatal(const char* format, ...) {
	char    text[1024];
	va_list args;
	va_start(args, format);
	std::vsnprintf(text, sizeof(text), format, args);
	va_end(args);
	std::fprintf(stderr, "PageManager fatal: %s\n", text);
	std::fflush(stderr);
	Log::WriteToSessionLog(std::string("PageManager fatal: ") + text + "\n");
	Log::Flush();
	Common::TerminateWithoutTeardown(322);
}

#if defined(__linux__)
class KYTY_CAPABILITY("protect lock") ProtectLock final {
public:
	explicit ProtectLock(SpinLockClass kind = SpinLockClass::Pages) noexcept : m_class(kind) {}
	ProtectLock(const ProtectLock&)            = delete;
	ProtectLock& operator=(const ProtectLock&) = delete;

	void lock() noexcept KYTY_ACQUIRE() KYTY_NO_THREAD_SAFETY_ANALYSIS {
		const auto thread   = TrackingSpinLock::CurrentThreadId();
		uint32_t   expected = 0;
		if (!m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) [[unlikely]] {
			LockSlow(thread);
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}

	void unlock() noexcept KYTY_RELEASE() KYTY_NO_THREAD_SAFETY_ANALYSIS {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != TrackingSpinLock::CurrentThreadId());
		m_owner.store(0, std::memory_order_relaxed);
		if (m_state.exchange(0, std::memory_order_release) == 2) [[unlikely]] {
			const int saved_errno = errno;
			::syscall(SYS_futex, &m_state, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
			errno = saved_errno;
		}
	}

private:
	[[gnu::noinline]] void LockSlow(uint32_t thread) noexcept {
		const auto started = std::chrono::steady_clock::now();
		for (uint32_t round = 0; round < 64u; ++round) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
#if defined(__x86_64__) || defined(_M_X64)
			_mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
			asm volatile("yield");
#endif
			uint32_t expected = 0;
			if (m_state.load(std::memory_order_relaxed) == 0 &&
			    m_state.compare_exchange_weak(expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
				const auto waited = std::chrono::steady_clock::now() - started;
				TrackingSpinLock::RecordContention(
				    m_class, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()));
				return;
			}
		}
		const int saved_errno = errno;
		for (;;) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			if (m_state.exchange(2, std::memory_order_acquire) == 0) {
				break;
			}
			::syscall(SYS_futex, &m_state, FUTEX_WAIT_PRIVATE, 2, nullptr, nullptr, 0);
		}
		errno = saved_errno;
		const auto waited = std::chrono::steady_clock::now() - started;
		TrackingSpinLock::RecordContention(
		    m_class, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()));
	}

	std::atomic_uint32_t m_state {0};
	std::atomic_uint32_t m_owner {0};
	SpinLockClass        m_class = SpinLockClass::Pages;
};
static_assert(sizeof(std::atomic_uint32_t) == sizeof(uint32_t));
#else
using ProtectLock = TrackingSpinLock;
#endif

using SpinGuard    = Common::ScopedLock<TrackingSpinLock>;
using ProtectGuard = Common::ScopedLock<ProtectLock>;

uint64_t TracedNow() noexcept {
#if defined(ANYPS5_KYTY_TRACKER_REPLAY)
	if (Replay::Active()) return Replay::Now();
#endif
	const auto now = Common::SteadyNs();
	TrackerTrace::Event(TrackerTrace::Ev::Time, now);
	return now;
}

void ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		Fatal("invalid range vaddr=0x%016" PRIx64 ", size=0x%016" PRIx64, vaddr, size);
	}
}

}

struct PageManager::Impl {
	struct PageState {
		uint8_t write_watchers  = 0;
		uint8_t access_watchers = 0;
		uint8_t hot             = HOT_COLD;
		uint8_t write_faults    = 0;
		uint8_t fault_window    = 0;

		[[nodiscard]] bool WriteProtected() const noexcept { return write_watchers != 0 && hot != HOT_ON; }

		[[nodiscard]] Common::VirtualMemory::Mode Perms() const noexcept {
			if (access_watchers != 0) {
				return Common::VirtualMemory::Mode::NoAccess;
			}
			if (WriteProtected()) {
				return Common::VirtualMemory::Mode::Read;
			}
			return Common::VirtualMemory::Mode::ReadWrite;
		}

		template <int delta, bool is_read>
		uint32_t AddDelta(uint64_t address) {
			static_assert(delta >= -1 && delta <= 1);
			if constexpr (is_read) {
				if constexpr (delta == 1) {
					if (access_watchers == UINT8_MAX) {
						Fatal("read-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++access_watchers;
				} else if constexpr (delta == -1) {
					if (access_watchers == 0) {
						Fatal("read-watcher underflow at 0x%016" PRIx64, address);
					}
					return --access_watchers;
				} else {
					return access_watchers;
				}
			} else {
				if constexpr (delta == 1) {
					if (write_watchers == UINT8_MAX) {
						Fatal("write-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++write_watchers;
				} else if constexpr (delta == -1) {
					if (write_watchers == 0) {
						Fatal("write-watcher underflow at 0x%016" PRIx64, address);
					}
					return --write_watchers;
				} else {
					return write_watchers;
				}
			}
		}
	};
	static_assert(sizeof(PageState) == 5);

	struct alignas(64) AlignedLock {
		TrackingSpinLock lock {SpinLockClass::Pages};
	};

	struct alignas(64) AlignedProtectLock {
		ProtectLock lock {SpinLockClass::Pages};
	};

	struct PendingProtect {
		uint16_t                    begin = 0;
		uint16_t                    count = 0;
		Common::VirtualMemory::Mode perms = Common::VirtualMemory::Mode::ReadWrite;
	};

	struct Region {
		static_assert(REGION_PAGES % 64u == 0u);
		std::array<AlignedLock, LOCK_BANDS>            state_locks;
		std::array<AlignedProtectLock, LOCK_BANDS>     protect_locks;
		std::array<PageState, REGION_PAGES>            pages;
		std::array<std::atomic<uint8_t>, REGION_PAGES> read_hint {};
		std::array<std::atomic<uint64_t>, REGION_PAGES / 64> hot_bitmap {};
#if defined(ANYPS5_KYTY_TRACKER_TRACE)
		uint64_t trace_index = 0;
#endif

		TrackingSpinLock& StateLockForPage(size_t page_index) noexcept {
			return state_locks[page_index / BAND_PAGES].lock;
		}
		ProtectLock& ProtectLockForPage(size_t page_index) noexcept {
			return protect_locks[page_index / BAND_PAGES].lock;
		}
	};

	template <bool is_protect>
	class BandRangeGuard {
	public:
		BandRangeGuard(Region& region, size_t first_page, size_t last_page) noexcept
		    : m_region(region),
		      m_first(first_page / BAND_PAGES),
		      m_last((last_page - 1) / BAND_PAGES) {
			for (size_t band = m_first; band <= m_last; ++band) {
				Lock(m_region, band).lock();
			}
		}

		~BandRangeGuard() {
			for (size_t band = m_last + 1; band > m_first; --band) {
				Lock(m_region, band - 1).unlock();
			}
		}

		BandRangeGuard(const BandRangeGuard&)            = delete;
		BandRangeGuard& operator=(const BandRangeGuard&) = delete;

	private:
		static std::conditional_t<is_protect, ProtectLock, TrackingSpinLock>& Lock(Region& region, size_t band) noexcept {
			if constexpr (is_protect) {
				return region.protect_locks[band].lock;
			} else {
				return region.state_locks[band].lock;
			}
		}

		Region& m_region;
		size_t  m_first;
		size_t  m_last;
	};

	using BandStateGuard   = BandRangeGuard<false>;
	using BandProtectGuard = BandRangeGuard<true>;

	Impl() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		SYSTEM_INFO info {};
		GetSystemInfo(&info);
		if (info.dwPageSize != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32,
			      static_cast<uint32_t>(info.dwPageSize));
		}
#elif defined(__APPLE__)
		if (static_cast<uint64_t>(getpagesize()) != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32, static_cast<uint32_t>(getpagesize()));
		}
#else
		const auto host_page_size = ::sysconf(_SC_PAGESIZE);
		if (host_page_size < 0 || static_cast<uint64_t>(host_page_size) != PAGE_SIZE) {
			Fatal("unsupported host page size %ld", static_cast<long>(host_page_size));
		}
#endif
	}

	~Impl() {
		for (const auto& region: region_storage) {
			BandStateGuard lock(*region, 0, REGION_PAGES);
			for (auto& page: region->pages) {
				if (page.write_watchers != 0 || page.access_watchers != 0) {
					Fatal("destroyed with live page state");
				}
			}
		}
	}

#if defined(ANYPS5_KYTY_TRACKER_TRACE)
	[[nodiscard]] uint64_t TraceDigest() {
		uint64_t digest = 0x6A09E667F3BCC908ull;
		const auto mix = [&](uint64_t value) { digest = (digest ^ value) * 0x100000001B3ull; };
		mix(region_storage.size());
		for (const auto& region: region_storage) {
			BandStateGuard lock(*region, 0, REGION_PAGES);
			mix(region->trace_index);
			for (size_t index = 0; index < REGION_PAGES; ++index) {
				const auto& page = region->pages[index];
				const uint64_t state = uint64_t {page.write_watchers} |
				                       (uint64_t {page.access_watchers} << 8) |
				                       (uint64_t {page.hot} << 16) |
				                       (uint64_t {page.write_faults} << 24) |
				                       (uint64_t {page.fault_window} << 32) |
				                       (uint64_t {region->read_hint[index].load(std::memory_order_acquire)} << 40);
				mix(state);
			}
		}
		for (size_t index = 0; index < ADDRESS_SIZE / READ_GRANULE_SIZE / 64; ++index)
			mix(read_granules[index].load(std::memory_order_acquire));
		for (size_t index = 0; index < ADDRESS_SIZE / HOT_GRANULE_SIZE / 64; ++index)
			mix(hot_granules[index].load(std::memory_order_acquire));
		{
			std::lock_guard lock(hot_mutex);
			mix(hot_pages.size());
			for (const auto& [page, last]: hot_pages) {
				mix(page);
				mix(last);
			}
			for (const auto& [begin, end]: hot_runs) {
				mix(begin);
				mix(end);
			}
			for (const auto& [begin, end]: hot_clusters) {
				mix(begin);
				mix(end);
			}
			mix(hot_runs_dirty);
			mix(hot_last_sweep);
		}
		{
			std::lock_guard lock(hot_pending_mutex);
			mix(hot_pending.size());
			for (const auto page: hot_pending) mix(page);
		}
		mix(hot_count.load(std::memory_order_acquire));
		mix(hot_any.load(std::memory_order_acquire));
		return digest;
	}
#endif

	Region* FindRegion(uint64_t vaddr) const noexcept {
		return regions[vaddr / REGION_SIZE].load(std::memory_order_acquire);
	}

	Region* GetOrCreateRegion(uint64_t vaddr) {
		const auto index = vaddr / REGION_SIZE;
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		std::lock_guard lock(region_mutex);
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		auto  region = std::make_unique<Region>();
#if defined(ANYPS5_KYTY_TRACKER_TRACE)
		region->trace_index = index;
#endif
		auto* ptr    = region.get();
		region_storage.push_back(std::move(region));
		regions.Store(index, ptr, std::memory_order_release);
		return ptr;
	}

	void Protect(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) noexcept {
		const auto kind = mode == Common::VirtualMemory::Mode::Read        ? 0
		                  : mode == Common::VirtualMemory::Mode::ReadWrite ? 1
		                  : mode == Common::VirtualMemory::Mode::NoAccess  ? 2
		                                                                   : 3;
		protects[kind].fetch_add(1, std::memory_order_relaxed);
		TrackerTrace::Event(TrackerTrace::Ev::Protect, vaddr, size, static_cast<uint32_t>(mode));
		if (!Libs::LibKernel::Memory::ProtectGuestHostMemory(vaddr, size, mode)) {
			Fatal("address-space protection failed at 0x%016" PRIx64 ", mode=0x%08" PRIx32, vaddr,
			      static_cast<uint32_t>(mode));
		}
	}

	template <bool track, bool is_read, bool masked>
	void UpdateRegionWatchers(Region& region, uint64_t base_addr, size_t first, size_t last, const RegionBits* mask,
	                          std::vector<PageManager::DeferredRange>* deferred) {
		if (first >= last) {
			return;
		}
		if (!is_read && deferred != nullptr) {
			BandStateGuard state_lock(region, first, last);
			auto           perms                 = region.pages[first].Perms();
			uint64_t       range_begin           = 0;
			uint64_t       range_bytes           = 0;
			uint64_t       potential_range_bytes = 0;

			const auto release_pending = [&] {
				if (range_bytes != 0) {
					if constexpr (track) {
						TrackerTrace::Event(TrackerTrace::Ev::DeferProtect, base_addr + range_begin * PAGE_SIZE, range_bytes);
					}
					deferred->push_back({base_addr + range_begin * PAGE_SIZE, range_bytes});
					range_bytes           = 0;
					potential_range_bytes = 0;
				}
			};

			constexpr int delta = track ? 1 : -1;
			for (size_t page_index = first; page_index < last; page_index++) {
				auto&      page      = region.pages[page_index];
				const auto address   = base_addr + page_index * PAGE_SIZE;
				const bool update    = !masked || mask->Get(page_index);
				const auto old_perms = page.Perms();
				const auto new_count = update ? page.AddDelta<delta, false>(address)
				                              : page.AddDelta<0, false>(address);
				const auto new_perms = page.Perms();

				if (new_perms != perms) [[unlikely]] {
					release_pending();
					perms = new_perms;
				} else if (range_bytes != 0) {
					potential_range_bytes += PAGE_SIZE;
				}

				if (!update) {
					continue;
				}

				const bool watcher_edge = (track && new_count == 1) || (!track && new_count == 0);
				if (watcher_edge && old_perms != new_perms) {
					if (range_bytes == 0) {
						range_begin           = page_index;
						potential_range_bytes = PAGE_SIZE;
					}
					range_bytes = potential_range_bytes;
				}
			}

			release_pending();
			return;
		}

		BandProtectGuard                                      protect_lock(region, first, last);
		std::array<PendingProtect, PENDING_PROTECT_BATCH + 1> pending;
		size_t                                                cursor = first;
		while (cursor < last) {
			size_t pending_count = 0;
			{
				BandStateGuard state_lock(region, cursor, last);
				auto           perms                 = region.pages[cursor].Perms();
				uint64_t       range_begin           = 0;
				uint64_t       range_bytes           = 0;
				uint64_t       potential_range_bytes = 0;

				const auto release_pending = [&] {
					if (range_bytes != 0) {
						pending[pending_count++] = {static_cast<uint16_t>(range_begin),
						                            static_cast<uint16_t>(range_bytes / PAGE_SIZE), perms};
						range_bytes              = 0;
						potential_range_bytes    = 0;
					}
				};

				constexpr int delta                 = track ? 1 : -1;
				uint64_t      read_cleared_granules = 0;
				for (; cursor < last && pending_count < PENDING_PROTECT_BATCH; cursor++) {
					auto&      page      = region.pages[cursor];
					const auto address   = base_addr + cursor * PAGE_SIZE;
					const bool update    = !masked || mask->Get(cursor);
					const auto old_perms = page.Perms();
					const auto new_count = update ? page.AddDelta<delta, is_read>(address)
					                              : page.AddDelta<0, is_read>(address);
					const auto new_perms = page.Perms();
					if constexpr (is_read) {
						if (update) {
							if constexpr (track) {
								if (new_count == 1) {
									MarkReadGranule(address);
									region.read_hint[cursor].store(1, std::memory_order_release);
								}
							} else {
								if (new_count == 0) {
									region.read_hint[cursor].store(0, std::memory_order_release);
									read_cleared_granules |= uint64_t {1} << (cursor / READ_GRANULE_PAGES);
								}
							}
						}
					}

					if (new_perms != perms) [[unlikely]] {
						release_pending();
						perms = new_perms;
					} else if (range_bytes != 0) {
						potential_range_bytes += PAGE_SIZE;
					}

					if (!update) {
						continue;
					}

					const bool watcher_edge = (track && new_count == 1) || (!track && new_count == 0);
					if (watcher_edge && old_perms != new_perms) {
						if (range_bytes == 0) {
							range_begin           = cursor;
							potential_range_bytes = PAGE_SIZE;
						}
						range_bytes = potential_range_bytes;
					}
				}

				release_pending();
				if constexpr (is_read && !track) {
					if (read_cleared_granules != 0) SyncClearedReadGranules(region, base_addr, read_cleared_granules);
				}
			}
			for (size_t i = 0; i < pending_count; ++i) {
				Protect(base_addr + pending[i].begin * PAGE_SIZE, pending[i].count * PAGE_SIZE, pending[i].perms);
			}
		}
	}

	void UntrackReadAndWriteRegion(Region& region, uint64_t base_addr, size_t first, size_t last,
	                               [[maybe_unused]] size_t read_first, [[maybe_unused]] size_t read_last,
	                               const RegionBits& read_mask, const RegionBits& write_mask) {
		if (first >= last) {
			return;
		}
		BandProtectGuard                                      protect_lock(region, first, last);
		std::array<PendingProtect, PENDING_PROTECT_BATCH + 1> pending;
		size_t                                                cursor = first;
		while (cursor < last) {
			size_t pending_count = 0;
			{
				BandStateGuard state_lock(region, cursor, last);
				auto           perms                 = region.pages[cursor].Perms();
				uint64_t       range_begin           = 0;
				uint64_t       range_bytes           = 0;
				uint64_t       potential_range_bytes = 0;

				const auto release_pending = [&] {
					if (range_bytes != 0) {
						pending[pending_count++] = {static_cast<uint16_t>(range_begin),
						                            static_cast<uint16_t>(range_bytes / PAGE_SIZE), perms};
						range_bytes              = 0;
						potential_range_bytes    = 0;
					}
				};

				uint64_t read_cleared_granules = 0;
				for (; cursor < last && pending_count < PENDING_PROTECT_BATCH; cursor++) {
					auto&      page          = region.pages[cursor];
					const auto address       = base_addr + cursor * PAGE_SIZE;
					const bool untrack_read  = read_mask.Get(cursor);
					const bool untrack_write = write_mask.Get(cursor);

					const auto old_perms = page.Perms();
					uint32_t   new_read  = page.access_watchers;
					uint32_t   new_write = page.write_watchers;
					if (untrack_read) {
						new_read = page.AddDelta<-1, true>(address);
						if (new_read == 0) {
							region.read_hint[cursor].store(0, std::memory_order_release);
							read_cleared_granules |= uint64_t {1} << (cursor / READ_GRANULE_PAGES);
						}
					}
					if (untrack_write) {
						new_write = page.AddDelta<-1, false>(address);
					}
					const auto new_perms = page.Perms();

					if (new_perms != perms) [[unlikely]] {
						release_pending();
						perms = new_perms;
					} else if (range_bytes != 0) {
						potential_range_bytes += PAGE_SIZE;
					}

					if (!untrack_read && !untrack_write) {
						continue;
					}

					const bool watcher_edge = (untrack_read && new_read == 0) || (untrack_write && new_write == 0);
					if (watcher_edge && old_perms != new_perms) {
						if (range_bytes == 0) {
							range_begin           = cursor;
							potential_range_bytes = PAGE_SIZE;
						}
						range_bytes = potential_range_bytes;
					}
				}

				release_pending();
				if (read_cleared_granules != 0) SyncClearedReadGranules(region, base_addr, read_cleared_granules);
			}
			for (size_t i = 0; i < pending_count; ++i) {
				Protect(base_addr + pending[i].begin * PAGE_SIZE, pending[i].count * PAGE_SIZE, pending[i].perms);
			}
		}
	}

	DemandZeroPtr<std::atomic<uint64_t>> read_granules =
	    MakeDemandZero<std::atomic<uint64_t>>(ADDRESS_SIZE / READ_GRANULE_SIZE / 64);

	[[nodiscard]] static bool AnyBitSet(const std::atomic<uint64_t>* bits, uint64_t first_g, uint64_t last_g) noexcept {
		if (first_g > last_g) return false;
		const auto first_word = first_g / 64;
		const auto last_word  = last_g / 64;
		const auto first_mask = ~uint64_t {0} << (first_g % 64);
		const auto last_mask  = ~uint64_t {0} >> (63 - (last_g % 64));
		if (first_word == last_word) {
			return (bits[first_word].load(std::memory_order_acquire) & (first_mask & last_mask)) != 0;
		}
		if ((bits[first_word].load(std::memory_order_acquire) & first_mask) != 0) return true;
		for (auto w = first_word + 1; w < last_word; ++w) {
			if (bits[w].load(std::memory_order_acquire) != 0) return true;
		}
		return (bits[last_word].load(std::memory_order_acquire) & last_mask) != 0;
	}

	void MarkReadGranule(uint64_t address) noexcept {
		const auto granule = address / READ_GRANULE_SIZE;
		const auto bit     = uint64_t {1} << (granule % 64);
		auto&      word    = read_granules[granule / 64];
		if ((word.load(std::memory_order_relaxed) & bit) == 0) {
			word.fetch_or(bit, std::memory_order_release);
		}
	}

	void SyncClearedReadGranules(const Region& region, uint64_t base_addr, uint64_t cleared_mask) noexcept {
		uint64_t clear_local = 0;
		for (uint64_t remaining = cleared_mask; remaining != 0; remaining &= remaining - 1u) {
			const auto g = static_cast<size_t>(std::countr_zero(remaining));
			bool any = false;
			for (size_t p = g * READ_GRANULE_PAGES; p < (g + 1) * READ_GRANULE_PAGES; ++p) {
				if (region.read_hint[p].load(std::memory_order_relaxed) != 0) {
					any = true;
					break;
				}
			}
			if (!any) {
				clear_local |= uint64_t {1} << g;
			}
		}
		if (clear_local == 0) return;
		const auto word_idx = (base_addr / READ_GRANULE_SIZE) / 64;
		if ((read_granules[word_idx].load(std::memory_order_relaxed) & clear_local) != 0) {
			read_granules[word_idx].fetch_and(~clear_local, std::memory_order_release);
		}
	}

	[[nodiscard]] bool MayHaveReadWatchers(uint64_t vaddr, uint64_t last_byte) const noexcept {
		if (last_byte >= ADDRESS_SIZE) return true;
		return AnyBitSet(read_granules.get(), vaddr / READ_GRANULE_SIZE, last_byte / READ_GRANULE_SIZE);
	}

	void ReapplyProtection(uint64_t vaddr, uint64_t size) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end   = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			if (auto* region = FindRegion(chunk_begin); region != nullptr) {
				const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
				const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
				if (first < last) {
					BandProtectGuard                                      protect_lock(*region, first, last);
					std::array<PendingProtect, PENDING_PROTECT_BATCH + 1> pending;
					size_t                                                cursor = first;
					while (cursor < last) {
						size_t pending_count = 0;
						{
							BandStateGuard state_lock(*region, cursor, last);
							size_t         run_begin = cursor;
							auto           run_perms = Common::VirtualMemory::Mode::ReadWrite;
							bool           in_run    = false;
							for (; cursor < last; ++cursor) {
								const bool watched = region->pages[cursor].WriteProtected() ||
								                     region->pages[cursor].access_watchers != 0;
								const auto perms   = watched ? region->pages[cursor].Perms() : run_perms;
								if (in_run && (!watched || perms != run_perms)) {
									pending[pending_count++] = {static_cast<uint16_t>(run_begin),
									                            static_cast<uint16_t>(cursor - run_begin), run_perms};
									in_run                   = false;
									if (pending_count >= PENDING_PROTECT_BATCH) {
										break;
									}
								}
								if (watched && !in_run) {
									run_begin = cursor;
									run_perms = perms;
									in_run    = true;
								}
							}
							if (in_run) {
								pending[pending_count++] = {static_cast<uint16_t>(run_begin),
								                            static_cast<uint16_t>(cursor - run_begin), run_perms};
							}
						}
						for (size_t i = 0; i < pending_count; ++i) {
							Protect(region_base + pending[i].begin * PAGE_SIZE, pending[i].count * PAGE_SIZE, pending[i].perms);
						}
					}
				}
			}
			chunk_begin = chunk_end;
		}
	}

	void ReapplyWritable(uint64_t vaddr, uint64_t size) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end   = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			if (auto* region = FindRegion(chunk_begin); region != nullptr) {
				const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
				const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
				if (first < last) {
					BandProtectGuard                                      protect_lock(*region, first, last);
					std::array<PendingProtect, PENDING_PROTECT_BATCH + 1> pending;
					size_t                                                cursor = first;
					while (cursor < last) {
						size_t pending_count = 0;
						{
							BandStateGuard state_lock(*region, cursor, last);
							size_t         run_begin = cursor;
							bool           in_run    = false;
							for (; cursor < last; ++cursor) {
								const bool writable =
								    region->pages[cursor].Perms() == Common::VirtualMemory::Mode::ReadWrite;
								if (in_run && !writable) {
									pending[pending_count++] = {static_cast<uint16_t>(run_begin),
									                            static_cast<uint16_t>(cursor - run_begin),
									                            Common::VirtualMemory::Mode::ReadWrite};
									in_run                   = false;
									if (pending_count >= PENDING_PROTECT_BATCH) {
										break;
									}
								}
								if (writable && !in_run) {
									run_begin = cursor;
									in_run    = true;
								}
							}
							if (in_run) {
								pending[pending_count++] = {static_cast<uint16_t>(run_begin),
								                            static_cast<uint16_t>(cursor - run_begin),
								                            Common::VirtualMemory::Mode::ReadWrite};
							}
						}
						for (size_t i = 0; i < pending_count; ++i) {
							Protect(region_base + pending[i].begin * PAGE_SIZE, pending[i].count * PAGE_SIZE,
							        Common::VirtualMemory::Mode::ReadWrite);
						}
					}
				}
			}
			chunk_begin = chunk_end;
		}
	}

	template <bool track, bool is_read>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size, std::vector<PageManager::DeferredRange>* deferred) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			auto*      region = track ? GetOrCreateRegion(chunk_begin) : FindRegion(chunk_begin);
			if (region == nullptr) {
				Fatal("untracking unknown page 0x%016" PRIx64, chunk_begin);
			}
			const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
			const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
			UpdateRegionWatchers<track, is_read, false>(*region, region_base, first, last, nullptr, deferred);
			chunk_begin = chunk_end;
		}
	}

	void MarkHotGranule(uint64_t page) noexcept {
		const auto granule = page / HOT_GRANULE_SIZE;
		hot_granules[granule / 64].fetch_or(uint64_t {1} << (granule % 64), std::memory_order_release);
	}

	void SetHotBit(Region& region, size_t page_idx) noexcept {
		region.hot_bitmap[page_idx / 64u].fetch_or(uint64_t {1} << (page_idx % 64u), std::memory_order_release);
	}

	void ClearHotBit(Region& region, size_t page_idx) noexcept {
		region.hot_bitmap[page_idx / 64u].fetch_and(~(uint64_t {1} << (page_idx % 64u)), std::memory_order_release);
	}

	[[nodiscard]] bool MayHaveHotPages(uint64_t vaddr, uint64_t size) const noexcept {
		if (size == 0 || vaddr >= ADDRESS_SIZE) return false;
		const auto last = std::min(vaddr + size - 1, ADDRESS_SIZE - 1);
		return AnyBitSet(hot_granules.get(), vaddr / HOT_GRANULE_SIZE, last / HOT_GRANULE_SIZE);
	}

	[[nodiscard]] bool HasHotPagesInRange(uint64_t vaddr, uint64_t size) const noexcept {
		if (size == 0 || vaddr >= ADDRESS_SIZE) return false;
		const uint64_t limit = vaddr > UINT64_MAX - size ? ADDRESS_SIZE : std::min(vaddr + size, ADDRESS_SIZE);
		if (!MayHaveHotPages(vaddr, limit - vaddr)) return false;
		const uint64_t begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const uint64_t end   = std::min(Common::AlignUp(limit, PAGE_SIZE), ADDRESS_SIZE);
		if (begin >= end) return false;
		for (uint64_t chunk = begin; chunk < end;) {
			const uint64_t region_base = Common::AlignDown(chunk, REGION_SIZE);
			const uint64_t chunk_end   = std::min(end, region_base + REGION_SIZE);
			if (const auto* region = FindRegion(chunk); region != nullptr) {
				const size_t first_page = static_cast<size_t>((chunk - region_base) / PAGE_SIZE);
				const size_t last_page  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
				const size_t first_word = first_page / 64u;
				const size_t last_word  = (last_page - 1u) / 64u;
				for (size_t w = first_word; w <= last_word; ++w) {
					uint64_t mask = ~uint64_t {0};
					if (w == first_word) mask &= ~uint64_t {0} << (first_page % 64u);
					if (w == last_word && (last_page % 64u) != 0u) mask &= (uint64_t {1} << (last_page % 64u)) - 1u;
					if ((region->hot_bitmap[w].load(std::memory_order_acquire) & mask) != 0u) return true;
				}
			}
			chunk = chunk_end;
		}
		return false;
	}

	PageState* FindPage(uint64_t page, Region** region) const noexcept KYTY_NO_THREAD_SAFETY_ANALYSIS {
		*region = FindRegion(page);
		return *region == nullptr ? nullptr : &(*region)->pages[(page % REGION_SIZE) / PAGE_SIZE];
	}

	void MergePendingHotPages(uint32_t now) {
		if (!hot_pending_any.load(std::memory_order_acquire)) return;
		std::vector<uint64_t> pending;
		{
			std::lock_guard lock(hot_pending_mutex);
			pending.swap(hot_pending);
			hot_pending_any.store(false, std::memory_order_release);
		}
		for (const auto page: pending) {
			Region* region = nullptr;
			bool    on     = false;
			if (auto* state = FindPage(page, &region); state != nullptr) {
				SpinGuard lock(region->StateLockForPage(static_cast<size_t>((page % REGION_SIZE) / PAGE_SIZE)));
				on = state->hot == HOT_ON || state->hot == HOT_PROMOTING;
			}
			if (on && hot_pages.emplace(page, now).second) {
				hot_runs_dirty = true;
			} else {
				hot_count.fetch_sub(1, std::memory_order_relaxed);
			}
		}
	}

	void RebuildHotRuns() {
		hot_runs.clear();
		hot_clusters.clear();
		for (const auto& [page, last]: hot_pages) {
			if (!hot_runs.empty() && hot_runs.back().second == page) {
				hot_runs.back().second = page + PAGE_SIZE;
			} else {
				hot_runs.emplace_back(page, page + PAGE_SIZE);
			}
		}
		for (const auto& run: hot_runs) {
			if (!hot_clusters.empty() && run.first - hot_clusters.back().second <= HOT_CLUSTER_GAP) {
				hot_clusters.back().second = run.second;
			} else {
				hot_clusters.push_back(run);
			}
		}
		hot_runs_dirty = false;
	}

	bool BeginDemote(uint64_t page, bool keep_protection) {
		Region* region = nullptr;
		auto*   state  = FindPage(page, &region);
		if (state == nullptr) return false;
		const auto page_idx = static_cast<size_t>((page % REGION_SIZE) / PAGE_SIZE);
		ProtectGuard  protect_lock(region->ProtectLockForPage(page_idx));
		bool       need_protect = false;
		{
			SpinGuard state_lock(region->StateLockForPage(page_idx));
			if (state->hot != HOT_ON) return false;
			state->hot          = HOT_DEMOTING;
			state->write_faults = 0;
			need_protect        = keep_protection && state->WriteProtected() && state->access_watchers == 0;
		}
		if (need_protect) {
			Protect(page, PAGE_SIZE, Common::VirtualMemory::Mode::Read);
		}
		return true;
	}

	void FinishDemote(uint64_t page) {
		Region* region = nullptr;
		auto*   state  = FindPage(page, &region);
		if (state == nullptr) return;
		const auto page_idx = static_cast<size_t>((page % REGION_SIZE) / PAGE_SIZE);
		SpinGuard lock(region->StateLockForPage(page_idx));
		if (state->hot == HOT_DEMOTING) {
			ClearHotBit(*region, page_idx);
			state->hot = HOT_COLD;
		}
	}

	void LogHotSummary(uint64_t now_ns) {
		auto last = hot_last_line.load(std::memory_order_relaxed);
		if (last == 0) {
			hot_last_line.compare_exchange_strong(last, now_ns, std::memory_order_relaxed);
			return;
		}
		if (now_ns - last < 10'000'000'000 ||
		    !hot_last_line.compare_exchange_strong(last, now_ns, std::memory_order_relaxed)) {
			return;
		}
		const auto take = [](std::atomic<uint64_t>& value) { return value.exchange(0, std::memory_order_relaxed); };
		const auto faults    = take(guest_write_faults);
		const auto read_only = take(protects[0]);
		const auto writable  = take(protects[1]);
		const auto no_access = take(protects[2]);
		const auto other     = take(protects[3]);
		const auto scans     = take(hot_scans);
		const auto scoped    = take(hot_scoped_scans);
		const auto scan_ns   = take(hot_scan_ns);
		const auto collected = take(hot_collected);
		const auto promoted  = take(hot_promoted);
		const auto idle      = take(hot_idle);
		const auto lost      = take(hot_lost);
		const auto refused   = take(hot_refused);
		char       line[896];
		std::snprintf(line, sizeof(line),
		              "[kyty-hot-pages] summary of the last %.0f s: %" PRIu64 " guest write faults, %" PRIu64
		              " page protections (%" PRIu64 " read only, %" PRIu64 " writable, %" PRIu64 " no access, %" PRIu64
		              " other); %" PRIu64 " pages watched without a fault in %" PRIu64 " clusters, %" PRIu64
		              " collections and %" PRIu64 " before GPU writes in %.3f s, %" PRIu64 " page writes collected, %" PRIu64 " pages promoted, %" PRIu64
		              " demoted when idle, %" PRIu64 " that lost their watch, %" PRIu64 " refused\n",
		              static_cast<double>(now_ns - last) / 1e9, faults, read_only + writable + no_access + other, read_only,
		              writable, no_access, other, hot_page_total.load(std::memory_order_relaxed),
		              hot_run_total.load(std::memory_order_relaxed), scans, scoped, static_cast<double>(scan_ns) / 1e9, collected,
		              promoted, idle, lost, refused);
		if (TrackerTrace::Enabled()) {
			const uint64_t values[] = {now_ns - last, faults, read_only, writable, no_access, other,
			                           hot_page_total.load(std::memory_order_relaxed), hot_run_total.load(std::memory_order_relaxed),
			                           scans, scoped, scan_ns, collected, promoted, idle, lost, refused};
			TrackerTrace::Event(TrackerTrace::Ev::HotLog, values, std::size(values));
		}
		Log::WriteToConsoleAndLog(line);
	}

	SparseAtomicArray<Region*, REGION_COUNT> regions;
	std::vector<std::unique_ptr<Region>>     region_storage;
	std::mutex                              region_mutex;

	std::mutex                                  hot_mutex;
	std::map<uint64_t, uint32_t>                hot_pages;
	std::vector<std::pair<uint64_t, uint64_t>>  hot_runs;
	std::vector<std::pair<uint64_t, uint64_t>>  hot_clusters;
	bool                                        hot_runs_dirty = false;
	uint32_t                                    hot_last_sweep = 0;
	std::atomic<uint64_t>                       hot_last_line {0};
	std::atomic<uint64_t>                       hot_scans {0};
	std::atomic<uint64_t>                       hot_scan_ns {0};
	std::atomic<uint64_t>                       hot_collected {0};
	std::atomic<uint64_t>                       hot_idle {0};
	std::atomic<uint64_t>                       hot_lost {0};
	std::atomic<uint64_t>                       hot_page_total {0};
	std::atomic<uint64_t>                       hot_run_total {0};
	std::atomic<uint64_t>                       guest_write_faults {0};
	std::array<std::atomic<uint64_t>, 4>        protects {};
	std::mutex                                  hot_pending_mutex;
	std::vector<uint64_t>                       hot_pending;
	std::atomic<bool>                           hot_pending_any {false};
	std::atomic<bool>                           hot_any {false};
	DemandZeroPtr<std::atomic<uint64_t>> hot_granules =
	    MakeDemandZero<std::atomic<uint64_t>>(ADDRESS_SIZE / HOT_GRANULE_SIZE / 64);
	std::atomic<uint64_t>                       hot_scoped_scans {0};
	std::atomic<uint32_t>                       hot_count {0};
	std::atomic<uint32_t>                       hot_promoting {0};
	std::atomic<uint64_t>                       hot_promoted {0};
	std::atomic<uint64_t>                       hot_refused {0};
};

static_assert(std::atomic<void*>::is_always_lock_free);

PageManager::PageManager(): m_impl(std::make_unique<Impl>()) {
#if defined(ANYPS5_KYTY_TRACKER_TRACE)
	TrackerTrace::Call trace(TrackerTrace::Op::PageManagerCreate, reinterpret_cast<uintptr_t>(this));
	trace.Result(HotPagesEnabled());
#else
	(void)HotPagesEnabled();
#endif
}

#if defined(ANYPS5_KYTY_TRACKER_TRACE)
PageManager::~PageManager() {
	TrackerTrace::Call trace(TrackerTrace::Op::PageManagerDestroy, reinterpret_cast<uintptr_t>(this));
	if (trace.Active()) trace.Result(m_impl->TraceDigest());
	m_impl.reset();
}
#else
PageManager::~PageManager() = default;
#endif

const std::atomic<uint64_t>* PageManager::ReadGranules() const noexcept {
	TrackerTrace::Call trace(TrackerTrace::Op::ReadGranules);
	static_assert(READ_GRANULE_SIZE == uint64_t {1} << READ_GRANULE_BITS);
	return m_impl->read_granules.get();
}

bool PageManager::HasReadWatchers(uint64_t vaddr, uint64_t size) const noexcept {
	TrackerTrace::Call trace(TrackerTrace::Op::HasReadWatchers, vaddr, size);
	const bool result = [&] {
		if (!GuestRange {vaddr, size}.Valid()) return false;
		if (!m_impl->MayHaveReadWatchers(vaddr, vaddr + size - 1)) return false;
		const auto end = Common::AlignDown(vaddr + size - 1, PAGE_SIZE);
		for (auto page = Common::AlignDown(vaddr, PAGE_SIZE);; page += PAGE_SIZE) {
			if (const auto* region = m_impl->FindRegion(page);
			    region != nullptr &&
			    region->read_hint[(page % REGION_SIZE) / PAGE_SIZE].load(std::memory_order_acquire))
				return true;
			if (page == end) return false;
		}
	}();
	trace.Result(result);
	return result;
}

bool PageManager::IsWatched(uint64_t vaddr) const {
	TrackerTrace::Call trace(TrackerTrace::Op::IsWatched, vaddr);
	auto* region = m_impl->FindRegion(vaddr);
	if (region == nullptr) {
		trace.Result(false);
		return false;
	}
	const auto page = static_cast<size_t>((vaddr % REGION_SIZE) / PAGE_SIZE);
	SpinGuard  lock(region->StateLockForPage(page));
	const bool result = region->pages[page].write_watchers != 0 || region->pages[page].access_watchers != 0;
	trace.Result(result);
	return result;
}

bool PageManager::WatchedSpan(uint64_t vaddr, uint64_t size, uint64_t* first, uint64_t* end) const noexcept {
	TrackerTrace::Call trace(TrackerTrace::Op::WatchedSpan, vaddr, size);
	const bool result = [&] {
		bool           any  = false;
		const uint64_t stop = UINT64_MAX - vaddr < size ? UINT64_MAX : vaddr + size;
		for (uint64_t at = Common::AlignDown(vaddr, PAGE_SIZE); at < stop && at < ADDRESS_SIZE;) {
			const uint64_t until = std::min(stop, (at / REGION_SIZE + 1) * REGION_SIZE);
			if (auto* region = m_impl->FindRegion(at); region != nullptr && at < until) {
				const auto region_base  = (at / REGION_SIZE) * REGION_SIZE;
				const auto first_page   = static_cast<size_t>((at - region_base) / PAGE_SIZE);
				const auto last_page    = static_cast<size_t>(((until - 1) - region_base) / PAGE_SIZE) + 1;
				Impl::BandStateGuard lock(*region, first_page, last_page);
				for (uint64_t page = at; page < until; page += PAGE_SIZE) {
					const auto& state = region->pages[(page % REGION_SIZE) / PAGE_SIZE];
					if (state.write_watchers == 0 && state.access_watchers == 0) continue;
					if (!any) *first = page;
					any  = true;
					*end = page + PAGE_SIZE;
				}
			}
			at = until;
		}
		return any;
	}();
	trace.Result(result, result ? *first : 0, result ? *end : 0);
	return result;
}

bool PageManager::AllowExecute(uint64_t vaddr) {
	using Mode = Common::VirtualMemory::Mode;
	TrackerTrace::Call trace(TrackerTrace::Op::AllowExecute, vaddr);
	auto* region = m_impl->FindRegion(vaddr);
	if (region == nullptr) {
		trace.Result(false);
		return false;
	}
	const auto page = static_cast<size_t>((vaddr % REGION_SIZE) / PAGE_SIZE);
	ProtectGuard  protect_lock(region->ProtectLockForPage(page));
	Mode       perms;
	{
		SpinGuard state_lock(region->StateLockForPage(page));
		perms = region->pages[page].Perms();
	}
	if (perms == Mode::NoAccess) {
		trace.Result(false);
		return false;
	}
	const auto mode = static_cast<Mode>(static_cast<uint32_t>(perms) | static_cast<uint32_t>(Mode::Execute));
	TrackerTrace::Event(TrackerTrace::Ev::Protect, Common::AlignDown(vaddr, PAGE_SIZE), PAGE_SIZE, static_cast<uint32_t>(mode));
	const bool result = Libs::LibKernel::Memory::ProtectGuestHostMemory(Common::AlignDown(vaddr, PAGE_SIZE), PAGE_SIZE, mode);
	TrackerTrace::Event(TrackerTrace::Ev::ProtectResult, result);
	trace.Result(result);
	return result;
}

void PageManager::ReapplyProtection(uint64_t vaddr, uint64_t size) {
	TrackerTrace::Call trace(TrackerTrace::Op::ReapplyProtection, vaddr, size);
	m_impl->ReapplyProtection(vaddr, size);
}

void PageManager::ReapplyWritable(uint64_t vaddr, uint64_t size) {
	m_impl->ReapplyWritable(vaddr, size);
}

template <bool track, bool is_read>
void PageManager::UpdatePageWatchers(uint64_t vaddr, uint64_t size) {
	TrackerTrace::Call trace(TrackerTrace::Op::UpdatePageWatchers, vaddr, size, track, is_read);
	m_impl->UpdatePageWatchers<track, is_read>(vaddr, size, nullptr);
}

template void PageManager::UpdatePageWatchers<true, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<true, false>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, false>(uint64_t, uint64_t);

template <bool track, bool is_read>
void PageManager::UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask, std::vector<DeferredRange>* deferred) {
	TrackerTrace::Call trace(TrackerTrace::Op::UpdatePageWatchersForRegion, base_addr, track, is_read, deferred != nullptr);
	const auto record_mask = [&] {
		if (!trace.Active()) return;
		std::array<uint64_t, TRACKER_REGION_PAGES / 64> words{};
		std::memcpy(words.data(), &mask, sizeof(mask));
		TrackerTrace::Event(TrackerTrace::Ev::Bits, words.data(), words.size());
	};
	record_mask();
	const auto start_range = mask.FirstRange();
	const auto end_range   = mask.LastRange();
	if (start_range.first >= start_range.second) {
		record_mask();
		return;
	}
	const auto first = start_range.first;
	const auto last  = end_range.second;
	if (start_range.second == end_range.second) {
		m_impl->UpdatePageWatchers<track, is_read>(base_addr + first * PAGE_SIZE, (last - first) * PAGE_SIZE, deferred);
		record_mask();
		return;
	}

	auto* region = track ? m_impl->GetOrCreateRegion(base_addr) : m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		Fatal("untracking unknown region 0x%016" PRIx64, base_addr);
	}
	for (auto it = mask.begin(), end = mask.end(); it != end;) {
		const auto cluster_first = it->first;
		auto       cluster_last  = it->second;
		size_t     cluster_runs  = 1;
		++it;
		while (it != end && it->first / BAND_PAGES <= (cluster_last - 1) / BAND_PAGES + 1) {
			cluster_last = it->second;
			++cluster_runs;
			++it;
		}
		if (cluster_runs == 1) {
			m_impl->UpdateRegionWatchers<track, is_read, false>(*region, base_addr, cluster_first, cluster_last, nullptr,
			                                                    deferred);
		} else {
			m_impl->UpdateRegionWatchers<track, is_read, true>(*region, base_addr, cluster_first, cluster_last, &mask,
			                                                   deferred);
		}
	}
	record_mask();
}

template void PageManager::UpdatePageWatchersForRegion<true, true>(uint64_t, RegionBits&, std::vector<DeferredRange>*);
template void PageManager::UpdatePageWatchersForRegion<true, false>(uint64_t, RegionBits&, std::vector<DeferredRange>*);
template void PageManager::UpdatePageWatchersForRegion<false, true>(uint64_t, RegionBits&, std::vector<DeferredRange>*);
template void PageManager::UpdatePageWatchersForRegion<false, false>(uint64_t, RegionBits&, std::vector<DeferredRange>*);

void PageManager::UntrackReadAndWriteForRegion(uint64_t base_addr, const RegionBits& read_mask, const RegionBits& write_mask) {
	const bool has_read  = !read_mask.None();
	const bool has_write = !write_mask.None();
	if (!has_read && !has_write) {
		return;
	}
	if (!has_read) {
		UpdatePageWatchersForRegion<false, false>(base_addr, const_cast<RegionBits&>(write_mask), nullptr);
		return;
	}
	if (!has_write) {
		UpdatePageWatchersForRegion<false, true>(base_addr, const_cast<RegionBits&>(read_mask), nullptr);
		return;
	}
	RegionBits combined(read_mask);
	combined |= write_mask;
	auto* region = m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		Fatal("untracking unknown region 0x%016" PRIx64, base_addr);
	}
	for (auto it = combined.begin(), end = combined.end(); it != end;) {
		const auto cluster_first = it->first;
		auto       cluster_last  = it->second;
		++it;
		while (it != end && it->first / BAND_PAGES <= (cluster_last - 1) / BAND_PAGES + 1) {
			cluster_last = it->second;
			++it;
		}
		const bool has_r = read_mask.Any(cluster_first, cluster_last);
		const bool has_w = write_mask.Any(cluster_first, cluster_last);
		if (has_r && has_w) {
			m_impl->UntrackReadAndWriteRegion(*region, base_addr, cluster_first, cluster_last, cluster_first,
			                                  cluster_last, read_mask, write_mask);
		} else if (has_r) {
			m_impl->UpdateRegionWatchers<false, true, true>(*region, base_addr, cluster_first, cluster_last, &read_mask,
			                                                nullptr);
		} else {
			m_impl->UpdateRegionWatchers<false, false, true>(*region, base_addr, cluster_first, cluster_last,
			                                                 &write_mask, nullptr);
		}
	}
}

bool PageManager::HotPagesEnabled() noexcept {
	TrackerTrace::Call trace(TrackerTrace::Op::HotPagesEnabled);
#if defined(ANYPS5_KYTY_TRACKER_REPLAY)
	if (Replay::Active()) {
		const bool result = Replay::HotAvailable();
		trace.Result(result);
		return result;
	}
#endif
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_HOT_PAGE_WRITE_WATCH");
		if (value == nullptr || value[0] != '1') return false;
		return HotWriteWatch::Get().Available();
	}();
	trace.Result(enabled);
	return enabled;
}

void PageManager::NoteWriteFault(uint64_t vaddr) {
	TrackerTrace::Call trace(TrackerTrace::Op::NoteWriteFault, vaddr);
	auto& impl = *m_impl;
	impl.guest_write_faults.fetch_add(1, std::memory_order_relaxed);
	if (!HotPagesEnabled() || !GuestRange {vaddr, 1}.Valid()) return;
	const auto page   = Common::AlignDown(vaddr, PAGE_SIZE);
	const auto window = static_cast<uint8_t>(TracedNow() / HOT_WINDOW_NS);
	Impl::Region* region = nullptr;
	auto*         state  = impl.FindPage(page, &region);
	if (state == nullptr) return;
	const auto page_idx = static_cast<size_t>((page % REGION_SIZE) / PAGE_SIZE);
	{
		SpinGuard lock(region->StateLockForPage(page_idx));
		if (state->hot != HOT_COLD || state->access_watchers != 0) return;
		if (state->fault_window != window) {
			state->fault_window = window;
			state->write_faults = 0;
		}
		if (++state->write_faults < HOT_FAULTS) return;
		state->write_faults = 0;
		if (impl.hot_count.load(std::memory_order_relaxed) >= HOT_PAGE_CAP) return;
		impl.hot_promoting.fetch_add(1, std::memory_order_acq_rel);
		state->hot = HOT_PROMOTING;
	}
	struct PromotingGuard {
		std::atomic<uint32_t>& count;
		~PromotingGuard() { count.fetch_sub(1, std::memory_order_acq_rel); }
	} promoting_guard {impl.hot_promoting};
	const bool watched = HotWriteWatch::Get().Watch(page, page + PAGE_SIZE);
	TrackerTrace::Event(TrackerTrace::Ev::HotWatch, page, page + PAGE_SIZE, watched);
	if (!watched) {
		SpinGuard lock(region->StateLockForPage(page_idx));
		if (state->hot == HOT_PROMOTING) state->hot = HOT_REFUSED;
		else if (state->hot == HOT_CANCELLED) state->hot = HOT_COLD;
		impl.hot_refused.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	bool cancelled = false;
	{
		ProtectGuard protect_lock(region->ProtectLockForPage(page_idx));
		bool      need_protect = false;
		{
			SpinGuard state_lock(region->StateLockForPage(page_idx));
			if (state->hot != HOT_PROMOTING) {
				cancelled = true;
			} else {
				impl.hot_count.fetch_add(1, std::memory_order_acq_rel);
				impl.MarkHotGranule(page);
				impl.SetHotBit(*region, page_idx);
				{
					std::lock_guard pending_lock(impl.hot_pending_mutex);
					impl.hot_pending.push_back(page);
					impl.hot_pending_any.store(true, std::memory_order_release);
					impl.hot_any.store(true, std::memory_order_release);
				}
				impl.hot_promoted.fetch_add(1, std::memory_order_relaxed);
				state->hot   = HOT_ON;
				need_protect = state->write_watchers != 0 && state->access_watchers == 0;
			}
		}
		if (need_protect) {
			impl.Protect(page, PAGE_SIZE, Common::VirtualMemory::Mode::ReadWrite);
		}
	}
	if (cancelled) {
		HotWriteWatch::Get().Unwatch(page, page + PAGE_SIZE);
		SpinGuard lock(region->StateLockForPage(page_idx));
		if (state->hot == HOT_CANCELLED) state->hot = HOT_COLD;
	}
}

void PageManager::CollectHotPageWrites(HotPageWritten written, void* context, uint64_t vaddr, uint64_t size) {
	TrackerTrace::Call trace(TrackerTrace::Op::CollectHotPageWrites, vaddr, size);
	auto&      impl   = *m_impl;
	const bool scoped = size != 0;
	if (!scoped) impl.LogHotSummary(TracedNow());
	if (!impl.hot_any.load(std::memory_order_acquire)) return;
	if (scoped && (vaddr > UINT64_MAX - size || !impl.HasHotPagesInRange(vaddr, size))) return;
	std::vector<uint64_t> reported;
	std::vector<uint64_t> lost;
	std::vector<uint64_t> idle;
	const auto  started = TracedNow();
	const auto  now     = static_cast<uint32_t>(started / 1'000'000'000);
	const auto& watch   = HotWriteWatch::Get();
	const auto  push    = [](void* pages, uint64_t begin, uint64_t end) {
		for (auto page = begin; page < end; page += PAGE_SIZE) static_cast<std::vector<uint64_t>*>(pages)->push_back(page);
	};
	const auto traced_collect = [&](uint64_t begin, uint64_t end, bool strict, std::vector<uint64_t>& pages) {
		const auto before = pages.size();
		const bool success = watch.Collect(begin, end, push, &pages, strict);
		if (trace.Active()) {
			const uint64_t values[] = {begin, end, strict, success, pages.size() - before};
			TrackerTrace::Event(TrackerTrace::Ev::HotCollect, values, std::size(values));
			for (size_t index = before; index < pages.size(); ++index) {
				TrackerTrace::Event(TrackerTrace::Ev::HotPage, pages[index]);
			}
		}
		return success;
	};
	const auto collect = [&](uint64_t begin, uint64_t end, bool strict) {
		const auto before = reported.size();
		if (traced_collect(begin, end, strict, reported)) return true;
		reported.resize(before);
		return false;
	};
	const auto lose = [&](uint64_t begin, uint64_t end) {
		for (auto it = impl.hot_pages.lower_bound(begin); it != impl.hot_pages.end() && it->first < end; ++it) {
			lost.push_back(it->first);
		}
	};
	{
		std::lock_guard lock(impl.hot_mutex);
		impl.MergePendingHotPages(now);
		if (scoped) {
			const auto end           = vaddr + size;
			auto       it            = impl.hot_pages.lower_bound(Common::AlignDown(vaddr, PAGE_SIZE));
			uint64_t   cluster_begin = 0;
			uint64_t   cluster_end   = 0;
			for (; it != impl.hot_pages.end() && it->first < end; ++it) {
				if (cluster_end == 0) {
					cluster_begin = it->first;
					cluster_end   = it->first + PAGE_SIZE;
				} else if (it->first - cluster_end <= HOT_CLUSTER_GAP) {
					cluster_end = it->first + PAGE_SIZE;
				} else {
					if (!collect(cluster_begin, cluster_end, false)) lose(cluster_begin, cluster_end);
					cluster_begin = it->first;
					cluster_end   = it->first + PAGE_SIZE;
				}
			}
			if (cluster_end != 0 && !collect(cluster_begin, cluster_end, false)) lose(cluster_begin, cluster_end);
		} else {
			if (impl.hot_runs_dirty) impl.RebuildHotRuns();
			if (now != impl.hot_last_sweep) {
				for (const auto& [begin, end]: impl.hot_runs) {
					if (!collect(begin, end, true)) push(&lost, begin, end);
				}
			} else {
				for (const auto& [begin, end]: impl.hot_clusters) {
					if (!collect(begin, end, false)) lose(begin, end);
				}
			}
		}
		for (const auto page: reported) {
			if (auto it = impl.hot_pages.find(page); it != impl.hot_pages.end()) it->second = now;
		}
		if (!scoped && now != impl.hot_last_sweep) {
			impl.hot_last_sweep = now;
			for (const auto& [page, last]: impl.hot_pages) {
				if (now - last >= HOT_IDLE_SECONDS && idle.size() < HOT_IDLE_PER_SWEEP) idle.push_back(page);
			}
		}
		for (const auto* pages: {&lost, &idle}) {
			size_t removed = 0;
			for (const auto page: *pages) removed += impl.hot_pages.erase(page);
			impl.hot_runs_dirty |= removed != 0;
			impl.hot_count.fetch_sub(static_cast<uint32_t>(removed), std::memory_order_acq_rel);
		}
		{
			std::lock_guard pending_lock(impl.hot_pending_mutex);
			impl.hot_any.store(!impl.hot_pages.empty() || !impl.hot_pending.empty() ||
			                       impl.hot_count.load(std::memory_order_acquire) != 0,
			                   std::memory_order_release);
		}
		impl.hot_page_total.store(impl.hot_pages.size(), std::memory_order_relaxed);
		if (!scoped) impl.hot_run_total.store(impl.hot_clusters.size(), std::memory_order_relaxed);
		impl.hot_lost.fetch_add(lost.size(), std::memory_order_relaxed);
		impl.hot_idle.fetch_add(idle.size(), std::memory_order_relaxed);
		impl.hot_collected.fetch_add(reported.size() + lost.size(), std::memory_order_relaxed);
		(scoped ? impl.hot_scoped_scans : impl.hot_scans).fetch_add(1, std::memory_order_relaxed);
		impl.hot_scan_ns.fetch_add(TracedNow() - started, std::memory_order_relaxed);
	}
	for (const auto page: lost) {
		if (impl.BeginDemote(page, true)) {
			watch.Unwatch(page, page + PAGE_SIZE);
			impl.FinishDemote(page);
		}
		reported.push_back(page);
	}
	for (const auto page: idle) {
		if (impl.BeginDemote(page, true)) {
			if (!traced_collect(page, page + PAGE_SIZE, true, reported)) reported.push_back(page);
			watch.Unwatch(page, page + PAGE_SIZE);
			impl.FinishDemote(page);
		}
	}
	if (reported.empty()) return;
	std::sort(reported.begin(), reported.end());
	reported.erase(std::unique(reported.begin(), reported.end()), reported.end());
	auto       begin = reported.front();
	auto       end = begin + PAGE_SIZE;
	const auto deliver = [&](uint64_t from, uint64_t to) {
		trace.Add(TrackerTrace::Ev::Range, from, to - from);
		const TrackerTrace::Call::Window window(trace, TrackerTrace::Callback::Hot);
		written(context, from, to);
	};
	for (size_t i = 1; i < reported.size(); i++) {
		if (reported[i] != end) {
			deliver(begin, end);
			begin = reported[i];
		}
		end = reported[i] + PAGE_SIZE;
	}
	deliver(begin, end);
}

bool PageManager::HasHotPages() const noexcept {
	TrackerTrace::Call trace(TrackerTrace::Op::HasHotPages);
	const bool result = m_impl->hot_any.load(std::memory_order_acquire);
	trace.Result(result);
	return result;
}

bool PageManager::HasHotPagesIn(uint64_t vaddr, uint64_t size) const noexcept {
	return m_impl->hot_any.load(std::memory_order_acquire) && m_impl->HasHotPagesInRange(vaddr, size);
}

uint64_t PageManager::HotPromotionCount() const noexcept {
	return m_impl->hot_promoted.load(std::memory_order_acquire);
}

void PageManager::ForgetHotPages(uint64_t vaddr, uint64_t size) {
	TrackerTrace::Call trace(TrackerTrace::Op::ForgetHotPages, vaddr, size);
	auto& impl = *m_impl;
	if (size == 0 || vaddr > UINT64_MAX - size) return;
	if (impl.hot_promoting.load(std::memory_order_acquire) != 0) {
		const uint64_t begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const uint64_t end   = std::min<uint64_t>(Common::AlignUp(vaddr + size, PAGE_SIZE), ADDRESS_SIZE);
		for (uint64_t cur = begin; cur < end;) {
			const uint64_t region_end = std::min<uint64_t>(Common::AlignDown(cur, REGION_SIZE) + REGION_SIZE, end);
			if (auto* region = impl.FindRegion(cur); region != nullptr) {
				const size_t first_idx = (cur % REGION_SIZE) / PAGE_SIZE;
				const size_t last_idx  = first_idx + (region_end - cur) / PAGE_SIZE;
				if (first_idx < last_idx) {
					Impl::BandStateGuard lock(*region, first_idx, last_idx);
					for (size_t idx = first_idx; idx < last_idx; ++idx) {
						if (region->pages[idx].hot == HOT_PROMOTING) {
							region->pages[idx].hot = HOT_CANCELLED;
						}
					}
				}
			}
			cur = region_end;
		}
	}
	if (!impl.hot_any.load(std::memory_order_acquire) || !impl.HasHotPagesInRange(vaddr, size)) return;
	std::vector<uint64_t> pages;
	{
		std::lock_guard lock(impl.hot_mutex);
		impl.MergePendingHotPages(static_cast<uint32_t>(TracedNow() / 1'000'000'000));
		for (auto it = impl.hot_pages.lower_bound(Common::AlignDown(vaddr, PAGE_SIZE));
		     it != impl.hot_pages.end() && it->first < vaddr + size;) {
			pages.push_back(it->first);
			it = impl.hot_pages.erase(it);
		}
		if (pages.empty()) return;
		impl.hot_runs_dirty = true;
		impl.hot_count.fetch_sub(static_cast<uint32_t>(pages.size()), std::memory_order_acq_rel);
		{
			std::lock_guard pending_lock(impl.hot_pending_mutex);
			impl.hot_any.store(!impl.hot_pages.empty() || !impl.hot_pending.empty() ||
			                       impl.hot_count.load(std::memory_order_acquire) != 0,
			                   std::memory_order_release);
		}
	}
	const auto& watch = HotWriteWatch::Get();
	for (const auto page: pages) {
		if (impl.BeginDemote(page, false)) {
			watch.Unwatch(page, page + PAGE_SIZE);
			impl.FinishDemote(page);
		}
	}
}

}
