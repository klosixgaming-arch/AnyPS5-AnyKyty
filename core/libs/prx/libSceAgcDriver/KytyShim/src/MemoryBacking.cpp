#include "kernel/memory.h"

#include "common/assert.h"
#include "common/hackNotice.h"

#include "MemoryShim.hpp"
#include "PopulatedRuns.hpp"
#include "prx/libc/include/GuestArena.hpp"
#ifdef _WIN32
#include "prx/libc/include/RedZoneGate.hpp"
#endif
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/Pthread/include/Pthread.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#endif

namespace Libs::LibKernel::Memory {

namespace {

#ifdef _WIN32
constexpr int PROT_NONE = 0;
constexpr int PROT_READ = 1;
constexpr int PROT_WRITE = 2;
constexpr int PROT_EXEC = 4;
#endif

constexpr uint64_t PageBits = 14;
constexpr uint64_t PageSize = uint64_t {1} << PageBits;
constexpr uint64_t PageMask = PageSize - 1u;
constexpr uint64_t BucketPages = uint64_t {1} << 16u;
constexpr uint64_t BucketCount = ((GuestArena::GuestAddressOffset + kExtendedMemoryBase + kExtendedMemorySize) >> PageBits) / BucketPages;
constexpr uint32_t PrivateEntry = ~uint32_t {0};
constexpr uint32_t ZeroEntry = ~uint32_t {0} - 1u;
constexpr uint64_t HostPageSize = 0x1000;
constexpr uint64_t HostPageMask = HostPageSize - 1u;
constexpr size_t ProbeBatch = 512;
constexpr uint64_t DirectCopyMaxBytes = 4096;
#ifndef _WIN32
constexpr uint64_t SeekMinBytes = uint64_t {64} << 10u;
constexpr uint64_t SeekFirstChunk = uint64_t {64} << 10u;
constexpr uint64_t SeekLastChunk = uint64_t {1} << 20u;
#endif

#if defined(__linux__)
template <class Mutex>
class GuestDeliveryLock {
public:
	explicit GuestDeliveryLock(Mutex& mutex) : m_lock(mutex) {}
	GuestDeliveryLock(const GuestDeliveryLock&) = delete;
	GuestDeliveryLock& operator=(const GuestDeliveryLock&) = delete;

private:
	struct Hold {
		Hold() { GuestDeliveryHold_nid_no_patch(); }
		~Hold() { GuestDeliveryRelease_nid_no_patch(); }
		Hold(const Hold&) = delete;
		Hold& operator=(const Hold&) = delete;
	};

	Hold m_hold;
	std::lock_guard<Mutex> m_lock;
};

template <class Mutex>
class GuestDeliverySharedLock {
public:
	explicit GuestDeliverySharedLock(Mutex& mutex) : m_lock(mutex) {}
	GuestDeliverySharedLock(const GuestDeliverySharedLock&) = delete;
	GuestDeliverySharedLock& operator=(const GuestDeliverySharedLock&) = delete;

private:
	struct Hold {
		Hold() { GuestDeliveryHold_nid_no_patch(); }
		~Hold() { GuestDeliveryRelease_nid_no_patch(); }
		Hold(const Hold&) = delete;
		Hold& operator=(const Hold&) = delete;
	};

	Hold m_hold;
	std::shared_lock<Mutex> m_lock;
};
#else
template <class Mutex>
class GuestDeliveryLock {
public:
	explicit GuestDeliveryLock(Mutex& mutex) : m_lock(mutex) {}
	GuestDeliveryLock(const GuestDeliveryLock&) = delete;
	GuestDeliveryLock& operator=(const GuestDeliveryLock&) = delete;

private:
	std::lock_guard<Mutex> m_lock;
};

template <class Mutex>
class GuestDeliverySharedLock {
public:
	explicit GuestDeliverySharedLock(Mutex& mutex) : m_lock(mutex) {}
	GuestDeliverySharedLock(const GuestDeliverySharedLock&) = delete;
	GuestDeliverySharedLock& operator=(const GuestDeliverySharedLock&) = delete;

private:
	std::shared_lock<Mutex> m_lock;
};
#endif

class PageTable {
public:
	[[nodiscard]] uint32_t Load(uint64_t page) const {
		if (page / BucketPages >= BucketCount) return 0;
		const auto* entries = m_buckets[page / BucketPages].load(std::memory_order_acquire);
		return entries != nullptr ? entries->pages[page % BucketPages].load(std::memory_order_relaxed) : 0;
	}

	[[nodiscard]] uint32_t LoadBacking(uint64_t page) const {
		const auto entry = Load(page);
		return entry == PrivateEntry || entry == ZeroEntry ? 0 : entry;
	}

	[[nodiscard]] uint32_t LoadBacked(uint64_t page) const {
		if (page / BucketPages >= BucketCount) return 0;
		const auto* bucket = m_buckets[page / BucketPages].load(std::memory_order_acquire);
		if (bucket == nullptr) return 0;
		const auto idx = page % BucketPages;
		if (((bucket->backed[idx / 64].load(std::memory_order_acquire) >> (idx % 64)) & 1u) == 0) return 0;
		const auto entry = bucket->pages[idx].load(std::memory_order_relaxed);
		return entry == PrivateEntry || entry == ZeroEntry ? 0 : entry;
	}

	[[nodiscard]] bool AllBacked(uint64_t first, uint64_t end) const {
		if (end > BucketCount * BucketPages) return false;
		if (first < end && first + 1u == end) [[likely]] {
			const auto* bucket = m_buckets[first / BucketPages].load(std::memory_order_acquire);
			if (bucket == nullptr) return false;
			const auto idx = first % BucketPages;
			return ((bucket->backed[idx / 64].load(std::memory_order_acquire) >> (idx & 63u)) & 1u) != 0u;
		}
		for (auto page = first; page < end;) {
			const auto* bucket = m_buckets[page / BucketPages].load(std::memory_order_acquire);
			if (bucket == nullptr) return false;
			const auto stop = std::min(end, (page | uint64_t {63}) + 1);
			const auto mask = PageMaskForWord(page, stop);
			const auto bits = bucket->backed[(page % BucketPages) / 64].load(std::memory_order_acquire);
			if ((bits & mask) != mask) return false;
			page = stop;
		}
		return true;
	}

	void Store(uint64_t vaddr, uint64_t size, uint32_t first, bool step) {
		const auto end = (vaddr + size) >> PageBits;
		auto entry = first;
		for (auto page = vaddr >> PageBits; page < end;) {
			const auto bucket_index = page / BucketPages;
			if (bucket_index >= BucketCount) break;
			auto& slot = m_buckets[bucket_index];
			auto* bucket = slot.load(std::memory_order_acquire);
			if (bucket == nullptr) {
				if (first == 0) {
					page = (page / BucketPages + 1) * BucketPages;
					continue;
				}
				auto* created = new Bucket {};
				if (slot.compare_exchange_strong(bucket, created, std::memory_order_acq_rel)) {
					bucket = created;
				} else {
					delete created;
				}
			}
			const auto stop = std::min(end, (page | uint64_t {63}) + 1);
			const auto mask = PageMaskForWord(page, stop);
			auto& bits = bucket->backed[(page % BucketPages) / 64];
			const bool backed = first != 0 && first != PrivateEntry && first != ZeroEntry;
			if (!backed) bits.fetch_and(~mask, std::memory_order_acq_rel);
			for (; page < stop; ++page) {
				bucket->pages[page % BucketPages].store(entry, std::memory_order_relaxed);
				if (step) ++entry;
			}
			if (backed) bits.fetch_or(mask, std::memory_order_release);
		}
	}

	template <typename Visit>
	void ForEachBacking(uint64_t vaddr, uint64_t size, Visit&& visit) const {
		for (auto page = vaddr >> PageBits; page < (vaddr + size) >> PageBits; ++page) {
			if (page / BucketPages >= BucketCount) return;
			if (m_buckets[page / BucketPages].load(std::memory_order_acquire) == nullptr) {
				page = (page / BucketPages + 1u) * BucketPages - 1u;
				continue;
			}
			if (const auto entry = LoadBacking(page); entry != 0) visit(entry);
		}
	}

	[[nodiscard]] bool AnyMapped(uint64_t vaddr, uint64_t size) const {
		for (auto page = vaddr >> PageBits; page < (vaddr + size + PageMask) >> PageBits; ++page) {
			if (page / BucketPages >= BucketCount) return false;
			if (m_buckets[page / BucketPages].load(std::memory_order_acquire) == nullptr) {
				page = (page / BucketPages + 1u) * BucketPages - 1u;
				continue;
			}
			if (Load(page) != 0) return true;
		}
		return false;
	}

	template <typename Check>
	[[nodiscard]] bool HasUnaliasedPages(uint64_t first, uint64_t end_inclusive, Check&& check_entry) const {
		for (auto page = first; page <= end_inclusive;) {
			const auto bucket_idx = page / BucketPages;
			if (bucket_idx >= BucketCount) break;
			const auto* bucket = m_buckets[bucket_idx].load(std::memory_order_acquire);
			if (bucket == nullptr) {
				const auto next = (bucket_idx + 1u) * BucketPages;
				if (next <= page) break;
				page = next;
				continue;
			}
			const auto stop = std::min(end_inclusive + 1u, (bucket_idx + 1u) * BucketPages);
			for (; page < stop; ++page) {
				const auto entry = bucket->pages[page % BucketPages].load(std::memory_order_relaxed);
				if (entry == 0) continue;
				if (!check_entry(entry)) return false;
			}
		}
		return true;
	}

	void StoreExecutable(uint64_t start, uint64_t end, bool executable) {
		for (auto host = start & ~HostPageMask; host < end; host += HostPageSize) {
			const auto page = host >> PageBits;
			if (page / BucketPages >= BucketCount) return;
			auto& bucket = m_exec[page / BucketPages];
			auto* bits = bucket.load(std::memory_order_acquire);
			if (bits == nullptr) {
				if (!executable) {
					host = (((page / BucketPages + 1u) * BucketPages) << PageBits) - HostPageSize;
					continue;
				}
				auto* created = new std::atomic<uint8_t>[BucketPages] {};
				if (bucket.compare_exchange_strong(bits, created, std::memory_order_acq_rel)) {
					bits = created;
				} else {
					delete[] created;
				}
			}
			const auto bit = static_cast<uint8_t>(1u << ((host >> 12u) & 3u));
			if (executable) {
				bits[page % BucketPages].fetch_or(bit, std::memory_order_relaxed);
			} else {
				bits[page % BucketPages].fetch_and(static_cast<uint8_t>(~bit), std::memory_order_relaxed);
			}
		}
	}

	[[nodiscard]] bool Executable(uint64_t vaddr) const {
		const auto page = vaddr >> PageBits;
		if (page / BucketPages >= BucketCount) return false;
		const auto* bits = m_exec[page / BucketPages].load(std::memory_order_acquire);
		return bits != nullptr && (bits[page % BucketPages].load(std::memory_order_relaxed) & (1u << ((vaddr >> 12u) & 3u))) != 0;
	}

	[[nodiscard]] uint8_t Probed(uint64_t host) const {
		const auto page = host >> PageBits;
		if (page / BucketPages >= BucketCount) return ProbeUnknown;
		const auto* bits = m_probe[page / BucketPages].load(std::memory_order_acquire);
		if (bits == nullptr) return ProbeUnknown;
		return static_cast<uint8_t>((bits[page % BucketPages].load(std::memory_order_acquire) >> ProbeShift(host)) & ProbeMask);
	}

	void StoreProbe(uint64_t host, bool readable) {
		const auto page = host >> PageBits;
		if (page / BucketPages >= BucketCount) return;
		auto& bucket = m_probe[page / BucketPages];
		auto* bits = bucket.load(std::memory_order_acquire);
		if (bits == nullptr) {
			auto* created = new std::atomic<uint8_t>[BucketPages] {};
			if (bucket.compare_exchange_strong(bits, created, std::memory_order_acq_rel)) {
				bits = created;
			} else {
				delete[] created;
			}
		}
		const auto shift = ProbeShift(host);
		const auto value = static_cast<uint8_t>((readable ? ProbeReadable : ProbeUnreadable) << shift);
		auto& slot = bits[page % BucketPages];
		auto current = slot.load(std::memory_order_relaxed);
		while (!slot.compare_exchange_weak(current, static_cast<uint8_t>((current & ~(ProbeMask << shift)) | value), std::memory_order_acq_rel)) {}
	}

	void ClearProbes(uint64_t start, uint64_t end) {
		for (auto host = start & ~HostPageMask; host < end; host += HostPageSize) {
			const auto page = host >> PageBits;
			if (page / BucketPages >= BucketCount) return;
			auto* bits = m_probe[page / BucketPages].load(std::memory_order_acquire);
			if (bits == nullptr) {
				host = (((page / BucketPages + 1u) * BucketPages) << PageBits) - HostPageSize;
				continue;
			}
			if ((host & PageMask) == 0 && end - host >= PageSize) {
				bits[page % BucketPages].store(0, std::memory_order_release);
				host += PageSize - HostPageSize;
				continue;
			}
			bits[page % BucketPages].fetch_and(static_cast<uint8_t>(~(ProbeMask << ProbeShift(host))), std::memory_order_acq_rel);
		}
	}

	static constexpr uint8_t ProbeUnknown = 0;
	static constexpr uint8_t ProbeUnreadable = 1;
	static constexpr uint8_t ProbeReadable = 3;

	template <typename Run>
	void ForEachMappedRun(Run&& run) const {
		uint64_t start = 0;
		bool open = false;
		for (uint64_t bucket = 0; bucket < BucketCount; ++bucket) {
			const auto* entries = m_buckets[bucket].load(std::memory_order_acquire);
			for (uint64_t index = 0; index < BucketPages; ++index) {
				const bool mapped = entries != nullptr && entries->pages[index].load(std::memory_order_relaxed) != 0;
				const auto address = (bucket * BucketPages + index) << PageBits;
				if (mapped && !open) {
					start = address;
					open = true;
				} else if (!mapped && open) {
					run(start, address - start);
					open = false;
				}
				if (entries == nullptr && !open) break;
			}
		}
		if (open) run(start, (BucketCount * BucketPages << PageBits) - start);
	}

private:
	static constexpr uint8_t ProbeMask = 3;

	[[nodiscard]] static unsigned ProbeShift(uint64_t host) {
		return static_cast<unsigned>(((host >> 12u) & 3u) * 2u);
	}

	struct Bucket {
		std::array<std::atomic<uint32_t>, BucketPages> pages {};
		std::array<std::atomic<uint64_t>, BucketPages / 64> backed {};
	};
	static constexpr uint64_t PageMaskForWord(uint64_t first, uint64_t end) {
		return (UINT64_MAX << (first % 64)) & (UINT64_MAX >> (63 - ((end - 1) % 64)));
	}
	std::array<std::atomic<Bucket*>, BucketCount> m_buckets {};
	std::array<std::atomic<std::atomic<uint8_t>*>, BucketCount> m_exec {};
	std::array<std::atomic<std::atomic<uint8_t>*>, BucketCount> m_probe {};
};

struct ViewState {
	uint8_t* base = nullptr;
	uint64_t guest_bytes = 0;
	uint64_t view_bytes = 0;
	uint64_t arena_start = 0;
	uint64_t arena_end = 0;
#ifndef _WIN32
	pid_t pid = 0;
	int guest_file = -1;
	int direct_file = -1;
#endif
	std::atomic<bool> enabled {false};
};

PageTable& Pages() {
	static auto* pages = new PageTable;
	return *pages;
}

constexpr uint64_t ShareBucketCount = (uint64_t {PrivateEntry} + BucketPages - 1u) / BucketPages;

class ShareTable {
public:
	static constexpr uint32_t CountMask = 0xffu;
	static constexpr uint32_t Generation = CountMask + 1u;

	[[nodiscard]] uint32_t Load(uint32_t entry) const {
		const auto page = uint64_t {entry} - 1u;
		if (page / BucketPages >= ShareBucketCount) return CountMask;
		const auto* words = m_buckets[page / BucketPages].load(std::memory_order_acquire);
		return words != nullptr ? words[page % BucketPages].load(std::memory_order_acquire) : 0;
	}

	void Change(uint32_t entry, bool mapped) {
		const auto page = uint64_t {entry} - 1u;
		if (page / BucketPages >= ShareBucketCount) return;
		auto& bucket = m_buckets[page / BucketPages];
		auto* words = bucket.load(std::memory_order_acquire);
		if (words == nullptr) {
			words = new std::atomic<uint32_t>[BucketPages] {};
			bucket.store(words, std::memory_order_release);
		}
		auto& word = words[page % BucketPages];
		const auto current = word.load(std::memory_order_relaxed);
		auto count = current & CountMask;
		if (!mapped && count == 0) {
			Shim::Fail("KytyShim memory: view page 0x%" PRIx64 " was unmapped more often than it was mapped\n", page);
		}
		if (count != CountMask) {
			count = mapped ? count + 1u : count - 1u;
		}
		word.store(((current & ~CountMask) + Generation) | count, std::memory_order_release);
	}

private:
	std::array<std::atomic<std::atomic<uint32_t>*>, ShareBucketCount> m_buckets {};
};

ShareTable& Shares() {
	static auto* shares = new ShareTable;
	return *shares;
}

ViewState& State() {
	static auto* state = new ViewState;
	return *state;
}

struct PendingGuestDiscard {
	uint64_t begin = 0;
	uint64_t end = 0;
	bool     full_populated = false;
};

std::atomic<uint64_t> g_guest_discard_epoch {0};
std::atomic<uint64_t> g_guest_unaccounted_discard_epoch {0};
std::atomic<uint64_t> g_guest_discarded_blocks {0};
std::atomic<uint64_t> g_guest_discard_pending {0};
std::mutex g_guest_discard_mutex;
std::vector<PendingGuestDiscard> g_pending_guest_discards;

bool GuestFileHasData(uint64_t address, uint64_t bytes) noexcept {
#ifdef _WIN32
	static_cast<void>(address);
	static_cast<void>(bytes);
	return true;
#else
	const auto& state = State();
	if (state.guest_file < 0 || bytes == 0 || address >= state.guest_bytes) return false;
	const auto clamped_end = std::min(state.guest_bytes, bytes > state.guest_bytes - address ? state.guest_bytes : address + bytes);
	const off_t found = ::lseek(state.guest_file, static_cast<off_t>(address), SEEK_DATA);
	return found >= 0 && static_cast<uint64_t>(found) < clamped_end;
#endif
}

bool GuestFileFullyPopulated(uint64_t address, uint64_t bytes) noexcept {
#ifdef _WIN32
	static_cast<void>(address);
	static_cast<void>(bytes);
	return false;
#else
	const auto& state = State();
	if (state.guest_file < 0 || bytes == 0 || address >= state.guest_bytes || bytes > state.guest_bytes - address ||
	    ((address | bytes) & PageMask) != 0) {
		return false;
	}
	const off_t hole = ::lseek(state.guest_file, static_cast<off_t>(address), SEEK_HOLE);
	return hole >= 0 && static_cast<uint64_t>(hole) >= address + bytes;
#endif
}

bool ReleaseShares(uint64_t address, uint64_t bytes) {
	const auto max_guest_entry = static_cast<uint32_t>(State().guest_bytes >> PageBits);
	bool       released_guest  = false;
	Pages().ForEachBacking(address, bytes, [&](uint32_t entry) {
		if (entry <= max_guest_entry) released_guest = true;
		Shares().Change(entry, false);
	});
	return released_guest;
}

bool CompletePendingGuestDiscards(uint64_t address, uint64_t bytes, bool& unaccounted_out) {
	unaccounted_out = false;
	if (bytes == 0 || g_guest_discard_pending.load(std::memory_order_acquire) == 0) return false;
	GuestDeliveryLock discard_lock(g_guest_discard_mutex);
	if (g_pending_guest_discards.empty()) return false;
	const auto end = address + bytes;
	bool completed = false;
	uint64_t accounted_blocks = 0;
	std::vector<PendingGuestDiscard> kept;
	kept.reserve(g_pending_guest_discards.size());
	for (const auto& entry: g_pending_guest_discards) {
		if (address >= entry.end || entry.begin >= end) {
			kept.push_back(entry);
			continue;
		}
		completed = true;
		const auto ov_begin = std::max(entry.begin, address);
		const auto ov_end = std::min(entry.end, end);
		if (entry.begin < address) kept.push_back({entry.begin, address, entry.full_populated});
		if (entry.end > end) kept.push_back({end, entry.end, entry.full_populated});
		if (entry.full_populated) {
			if (!GuestFileHasData(ov_begin, ov_end - ov_begin)) {
				accounted_blocks += (ov_end - ov_begin) / 512u;
			} else if (!GuestFileFullyPopulated(ov_begin, ov_end - ov_begin)) {
				unaccounted_out = true;
			}
		} else {
			unaccounted_out = true;
		}
	}
	if (accounted_blocks != 0) {
		g_guest_discarded_blocks.fetch_add(accounted_blocks, std::memory_order_release);
	}
	if (unaccounted_out) {
		g_guest_unaccounted_discard_epoch.fetch_add(1, std::memory_order_release);
	}
	g_pending_guest_discards.swap(kept);
	g_guest_discard_pending.store(g_pending_guest_discards.size(), std::memory_order_release);
	return completed;
}

std::atomic<uint64_t> g_probe_calls {0};
#ifndef _WIN32
std::atomic<uint64_t> g_probe_epoch {0};
std::mutex g_probe_mutex;
bool g_any_probe = false;
#endif

void ForgetProbes([[maybe_unused]] uint64_t start, [[maybe_unused]] uint64_t size) {
#ifndef _WIN32
	GuestDeliveryLock lock(g_probe_mutex);
	g_probe_epoch.fetch_add(1, std::memory_order_seq_cst);
	if (g_any_probe) Pages().ClearProbes(start, start + size);
	g_probe_epoch.fetch_add(1, std::memory_order_seq_cst);
#endif
}

std::atomic<uint64_t> g_backing_epoch {0};
std::atomic<uint64_t> g_protection_epoch {0};
constexpr uint64_t BackingChangeHistory = 4096;
std::mutex g_backing_changes_mutex;
std::array<std::pair<uint64_t, uint64_t>, BackingChangeHistory> g_backing_changes {};

void BumpBackingEpoch(uint64_t start, uint64_t size) noexcept {
	GuestDeliveryLock lock(g_backing_changes_mutex);
	const auto epoch = g_backing_epoch.load(std::memory_order_relaxed) + 1;
	g_backing_changes[epoch % BackingChangeHistory] = {start, size};
	g_backing_epoch.store(epoch, std::memory_order_release);
}

bool FirstClamp(uint64_t vaddr, uint64_t size, uint64_t clamped) {
	static std::mutex mutex;
	static std::set<std::tuple<uint64_t, uint64_t, uint64_t>> reported;
	GuestDeliveryLock lock(mutex);
	return reported.emplace(vaddr, size, clamped).second;
}

constexpr uint64_t HostPage = 0x1000;

struct HostRange {
	uint64_t first = 0;
	uint64_t end = 0;
};

HostRange HostPages(uint64_t address, uint64_t bytes) {
	return {address & ~(HostPage - 1u), (address + bytes + HostPage - 1u) & ~(HostPage - 1u)};
}

struct HostWriteHold {
	HostRange pages;
	std::atomic<bool> overridden {false};

	HostWriteHold() = default;
	explicit HostWriteHold(HostRange p) noexcept : pages(p), overridden(false) {}
	HostWriteHold(const HostWriteHold& other) noexcept
	    : pages(other.pages), overridden(other.overridden.load(std::memory_order_relaxed)) {}
	HostWriteHold& operator=(const HostWriteHold& other) noexcept {
		if (this != &other) {
			pages = other.pages;
			overridden.store(other.overridden.load(std::memory_order_relaxed), std::memory_order_relaxed);
		}
		return *this;
	}
};

constexpr unsigned HostWriteHoldStripeBits = 16;
constexpr std::size_t HostWriteHoldShards = 64;

struct alignas(64) HostWriteHoldShard {
	std::shared_mutex mutex;
	std::vector<HostWriteHold> holds;
};

std::array<HostWriteHoldShard, HostWriteHoldShards> g_host_write_hold_shards;

uint64_t HostWriteHoldMask(uint64_t first, uint64_t end) noexcept {
	if (end <= first) return 0;
	const uint64_t first_stripe = first >> HostWriteHoldStripeBits;
	const uint64_t last_stripe = (end - 1u) >> HostWriteHoldStripeBits;
	const uint64_t span = last_stripe - first_stripe;
	if (span == 0) return uint64_t {1} << (first_stripe & (HostWriteHoldShards - 1u));
	if (span >= HostWriteHoldShards - 1u) return ~uint64_t {0};
	uint64_t mask = 0;
	for (uint64_t stripe = first_stripe; stripe <= last_stripe; ++stripe) {
		mask |= uint64_t {1} << (stripe & (HostWriteHoldShards - 1u));
	}
	return mask;
}

template <bool Shared>
class HostWriteHoldGuard {
public:
	explicit HostWriteHoldGuard(uint64_t mask) noexcept : m_mask(mask) {
		for (uint64_t rem = m_mask; rem != 0; rem &= rem - 1u) {
			auto& shard = g_host_write_hold_shards[static_cast<std::size_t>(std::countr_zero(rem))];
			if constexpr (Shared) {
				shard.mutex.lock_shared();
			} else {
				shard.mutex.lock();
			}
		}
	}
	~HostWriteHoldGuard() noexcept {
		for (uint64_t rem = m_mask; rem != 0; rem &= rem - 1u) {
			auto& shard = g_host_write_hold_shards[static_cast<std::size_t>(std::countr_zero(rem))];
			if constexpr (Shared) {
				shard.mutex.unlock_shared();
			} else {
				shard.mutex.unlock();
			}
		}
	}
	HostWriteHoldGuard(const HostWriteHoldGuard&) = delete;
	HostWriteHoldGuard& operator=(const HostWriteHoldGuard&) = delete;
	HostWriteHoldGuard(HostWriteHoldGuard&&) = delete;
	HostWriteHoldGuard& operator=(HostWriteHoldGuard&&) = delete;

private:
#if defined(__linux__)
	struct Hold {
		Hold() { GuestDeliveryHold_nid_no_patch(); }
		~Hold() { GuestDeliveryRelease_nid_no_patch(); }
		Hold(const Hold&) = delete;
		Hold& operator=(const Hold&) = delete;
	};
	Hold m_hold;
#endif
	uint64_t m_mask = 0;
};

using HostWriteHoldExclusiveGuard = HostWriteHoldGuard<false>;
using HostWriteHoldSharedGuard = HostWriteHoldGuard<true>;

#ifndef _WIN32
enum class PageKeep : uint8_t { Writable, Untouched };

struct KeptRange {
	HostRange pages;
	PageKeep keep = PageKeep::Writable;
};

#if defined(__linux__)
void KeepThreadStack(void* context, std::uintptr_t first, std::uintptr_t end) {
	static_cast<std::vector<KeptRange>*>(context)->push_back({HostPages(first, end - first), PageKeep::Untouched});
}
#endif

bool ProtectHostPages(uint64_t start, uint64_t stop, int protection, const std::vector<KeptRange>& kept) {
	if (kept.empty()) return ::mprotect(reinterpret_cast<void*>(start), stop - start, protection) == 0;
	std::vector<uint64_t> bounds {start, stop};
	for (const auto& range : kept) {
		if (range.pages.first > start && range.pages.first < stop) bounds.push_back(range.pages.first);
		if (range.pages.end > start && range.pages.end < stop) bounds.push_back(range.pages.end);
	}
	std::sort(bounds.begin(), bounds.end());
	bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
	const auto protection_at = [&](uint64_t page) {
		auto applied = protection;
		for (const auto& range : kept) {
			if (page < range.pages.first || page >= range.pages.end) continue;
			if (range.keep == PageKeep::Untouched) return -1;
			applied = protection | PROT_READ | PROT_WRITE;
		}
		return applied;
	};
	for (std::size_t index = 0; index + 1 < bounds.size();) {
		const auto applied = protection_at(bounds[index]);
		auto next = index + 1;
		while (next + 1 < bounds.size() && protection_at(bounds[next]) == applied) ++next;
		if (applied >= 0 && ::mprotect(reinterpret_cast<void*>(bounds[index]), bounds[next] - bounds[index], applied) != 0) return false;
		index = next;
	}
	return true;
}
#endif

std::recursive_mutex& HookMutex() {
	static auto* mutex = new std::recursive_mutex;
	return *mutex;
}

Shim::RangeHook g_map_hook = nullptr;
Shim::RangeHook g_unmap_hook = nullptr;
Shim::BatchRangeHook g_unmap_batch_hook = nullptr;
std::atomic<uint64_t> g_gpu_map_epoch{0};

struct BatchUnmapState {
	std::thread::id id;
	uint64_t map_epoch = 0;
	std::vector<std::pair<uint64_t, uint64_t>> pending;
	std::vector<std::pair<uint64_t, uint64_t>> pre_unmapped;
};

std::vector<BatchUnmapState>& BatchUnmapStates() {
	static auto* states = new std::vector<BatchUnmapState>;
	return *states;
}

BatchUnmapState* FindBatchUnmapState(std::thread::id id, bool create) {
	auto& states = BatchUnmapStates();
	for (auto& state : states) {
		if (state.id == id) return &state;
	}
	if (!create) return nullptr;
	states.push_back(BatchUnmapState{id, 0, {}, {}});
	return &states.back();
}

void EraseBatchUnmapState(std::thread::id id) {
	auto& states = BatchUnmapStates();
	std::erase_if(states, [id](const BatchUnmapState& state) { return state.id == id; });
}

bool RangePreUnmapped(const BatchUnmapState* state, uint64_t address, uint64_t bytes) {
	if (state == nullptr || state->pre_unmapped.empty() ||
	    state->map_epoch != g_gpu_map_epoch.load(std::memory_order_acquire)) {
		return false;
	}
	const uint64_t end = address + bytes;
	for (const auto& [begin, size] : state->pre_unmapped) {
		if (address >= begin && end <= begin + size) return true;
	}
	return false;
}

struct DirectMapping {
	uint64_t vaddr = 0;
	uint64_t bytes = 0;
	uint64_t offset = 0;
};

std::mutex& DirectMappingsMutex() {
	static auto* mutex = new std::mutex;
	return *mutex;
}

std::vector<DirectMapping>& DirectMappings() {
	static auto* mappings = new std::vector<DirectMapping>;
	return *mappings;
}

void CollectPhysicalOverlaps(const std::vector<DirectMapping>& mappings, uint64_t phys_begin, uint64_t phys_end,
                             std::vector<std::pair<uint64_t, uint64_t>>& out) {
	if (phys_end <= phys_begin) return;
	for (const auto& m: mappings) {
		if (m.offset >= phys_end || m.offset + m.bytes <= phys_begin) continue;
		const auto ov_begin = std::max(m.offset, phys_begin);
		const auto ov_end = std::min(m.offset + m.bytes, phys_end);
		out.emplace_back(m.vaddr + (ov_begin - m.offset), ov_end - ov_begin);
	}
}

void EraseDirectMappings(uint64_t address, uint64_t bytes, std::vector<std::pair<uint64_t, uint64_t>>& alias_peers) {
	if (bytes == 0) return;
	auto& mappings = DirectMappings();
	const uint64_t end = address + bytes;
	auto first = std::lower_bound(mappings.begin(), mappings.end(), address,
	                              [](const DirectMapping& m, uint64_t addr) {
		                              return m.vaddr + m.bytes <= addr;
	                              });
	if (first == mappings.end() || first->vaddr >= end) return;
	std::vector<std::pair<uint64_t, uint64_t>> removed_phys;
	std::vector<DirectMapping> replacements;
	auto last = first;
	for (; last != mappings.end() && last->vaddr < end; ++last) {
		const uint64_t m_end = last->vaddr + last->bytes;
		const uint64_t ov_start = std::max(last->vaddr, address);
		const uint64_t ov_end = std::min(m_end, end);
		removed_phys.emplace_back(last->offset + (ov_start - last->vaddr), last->offset + (ov_end - last->vaddr));
		if (last->vaddr < address) {
			replacements.push_back({last->vaddr, address - last->vaddr, last->offset});
		}
		if (m_end > end) {
			replacements.push_back({end, m_end - end, last->offset + (end - last->vaddr)});
		}
	}
	const auto insert_at = mappings.erase(first, last);
	mappings.insert(insert_at, replacements.begin(), replacements.end());
	for (const auto& [phys_begin, phys_end]: removed_phys) {
		CollectPhysicalOverlaps(mappings, phys_begin, phys_end, alias_peers);
	}
}

void InsertDirectMapping(uint64_t address, uint64_t bytes, uint64_t offset,
                         std::vector<std::pair<uint64_t, uint64_t>>& alias_peers) {
	if (bytes == 0) return;
	auto& mappings = DirectMappings();
	CollectPhysicalOverlaps(mappings, offset, offset + bytes, alias_peers);
	auto pos = std::lower_bound(mappings.begin(), mappings.end(), address,
	                            [](const DirectMapping& m, uint64_t addr) { return m.vaddr < addr; });
	if (pos != mappings.begin()) {
		auto prev = std::prev(pos);
		if (prev->vaddr + prev->bytes == address && prev->offset + prev->bytes == offset) {
			prev->bytes += bytes;
			if (pos != mappings.end() && prev->vaddr + prev->bytes == pos->vaddr &&
			    prev->offset + prev->bytes == pos->offset) {
				prev->bytes += pos->bytes;
				mappings.erase(pos);
			}
			return;
		}
	}
	if (pos != mappings.end() && address + bytes == pos->vaddr && offset + bytes == pos->offset) {
		pos->vaddr = address;
		pos->offset = offset;
		pos->bytes += bytes;
		return;
	}
	mappings.insert(pos, DirectMapping {address, bytes, offset});
}

void BumpBackingPeers(std::vector<std::pair<uint64_t, uint64_t>>& peers) noexcept {
	if (peers.empty()) return;
	std::sort(peers.begin(), peers.end());
	std::pair<uint64_t, uint64_t> cur = peers.front();
	for (size_t i = 1; i < peers.size(); ++i) {
		const auto& next = peers[i];
		if (next.first <= cur.first + cur.second) {
			cur.second = std::max(cur.first + cur.second, next.first + next.second) - cur.first;
		} else {
			BumpBackingEpoch(cur.first, cur.second);
			cur = next;
		}
	}
	BumpBackingEpoch(cur.first, cur.second);
}

bool ValidRange(uint64_t vaddr, uint64_t size) {
	return size != 0 && UINT64_MAX - vaddr >= size;
}

#ifndef _WIN32
bool SparseReadsEnabled() {
	const char* value = std::getenv("ANYPS5_KYTY_SPARSE_READS");
	if (value == nullptr || *value == '\0') return true;
	const std::string_view text(value);
	if (text != "0" && text != "1") Shim::Fail("KytyShim memory: ANYPS5_KYTY_SPARSE_READS=%s is neither 0 nor 1\n", value);
	return text == "1";
}
#endif

#ifndef _WIN32
bool PreadExact(int file, uint8_t* destination, uint64_t bytes, uint64_t file_offset) {
	uint64_t done = 0;
	while (done < bytes) {
		const auto chunk = static_cast<size_t>(std::min<uint64_t>(bytes - done, uint64_t {1} << 30u));
		const auto read = ::pread(file, destination + done, chunk, static_cast<off_t>(file_offset + done));
		if (read > 0) {
			done += static_cast<uint64_t>(read);
			continue;
		}
		if (read < 0 && errno == EINTR) continue;
		return false;
	}
	return true;
}

void ReadViewSlice(const ViewState& state, uint8_t* destination, uint64_t offset, uint64_t bytes) {
	for (uint64_t cursor = offset; cursor < offset + bytes;) {
		const bool guest = cursor < state.guest_bytes;
		const int file = guest ? state.guest_file : state.direct_file;
		const uint64_t file_start = guest ? 0 : state.guest_bytes;
		const uint64_t stop = guest ? std::min(offset + bytes, state.guest_bytes) : offset + bytes;
		auto* out = destination + (cursor - offset);
		if (file < 0 || !PreadExact(file, out, stop - cursor, cursor - file_start)) {
			std::memcpy(out, state.base + cursor, stop - cursor);
		}
		cursor = stop;
	}
}
#endif

void CopyFromView(uint8_t* destination, uint64_t offset, uint64_t bytes) {
	const auto& state = State();
#ifdef _WIN32
	std::memcpy(destination, state.base + offset, bytes);
#else
	if (state.guest_file < 0 || bytes <= DirectCopyMaxBytes) {
		std::memcpy(destination, state.base + offset, bytes);
		return;
	}
	if (bytes < SeekMinBytes) {
		ReadViewSlice(state, destination, offset, bytes);
		return;
	}
	const auto end = offset + bytes;
	auto chunk = SeekFirstChunk;
	for (auto cursor = offset; cursor < end;) {
		const bool guest = cursor < state.guest_bytes;
		const auto file = guest ? state.guest_file : state.direct_file;
		const auto file_start = guest ? 0 : state.guest_bytes;
		const auto file_stop = guest ? std::min(end, state.guest_bytes) : end;
		auto* out = destination + (cursor - offset);
		const auto data = ::lseek(file, static_cast<off_t>(cursor - file_start), SEEK_DATA);
		if (data < 0 && errno != ENXIO) {
			if (!PreadExact(file, out, file_stop - cursor, cursor - file_start)) {
				std::memcpy(out, state.base + cursor, file_stop - cursor);
			}
			cursor = file_stop;
			continue;
		}
		const auto hole_end = data < 0 ? file_stop : std::min(file_stop, file_start + static_cast<uint64_t>(data));
		if (hole_end > cursor) {
			std::memset(out, 0, hole_end - cursor);
			cursor = hole_end;
			chunk = SeekFirstChunk;
			continue;
		}
		const auto copy_end = std::min(file_stop, (cursor & ~(chunk - 1u)) + chunk);
		if (!PreadExact(file, out, copy_end - cursor, cursor - file_start)) {
			std::memcpy(out, state.base + cursor, copy_end - cursor);
		}
		cursor = copy_end;
		chunk = std::min(chunk * 2u, SeekLastChunk);
	}
#endif
}

template <typename Region, typename Gap>
void ForEachRun(uint64_t vaddr, uint64_t size, Region&& region, Gap&& gap) {
	const auto& pages = Pages();
	const auto end = vaddr + size;
	for (auto start = vaddr; start < end;) {
		const auto entry = pages.LoadBacking(start >> PageBits);
		const uint32_t step = entry != 0 ? 1 : 0;
		auto expected = entry + step;
		auto stop = (start | PageMask) + 1u;
		while (stop < end && pages.LoadBacking(stop >> PageBits) == expected) {
			stop += PageSize;
			expected += step;
		}
		stop = std::min(stop, end);
		if (entry != 0) {
			region((uint64_t {entry - 1u} << PageBits) + (start & PageMask), start, stop - start);
		} else {
			gap(start, stop - start);
		}
		start = stop;
	}
}

#ifdef _WIN32
bool HostReadable(const MEMORY_BASIC_INFORMATION& memory) {
	constexpr DWORD Readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
	return memory.State == MEM_COMMIT && (memory.Protect & PAGE_GUARD) == 0 && (memory.Protect & Readable) != 0;
}

uint64_t ReadablePrefix(uint64_t start, uint64_t end) {
	for (auto cursor = start; cursor < end;) {
		MEMORY_BASIC_INFORMATION memory {};
		if (VirtualQuery(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cursor)), &memory, sizeof(memory)) != sizeof(memory) || !HostReadable(memory)) {
			return cursor - start;
		}
		cursor = reinterpret_cast<std::uintptr_t>(memory.BaseAddress) + memory.RegionSize;
	}
	return end - start;
}

void CopyReadable(uint64_t start, uint8_t* destination, uint64_t bytes) {
	const auto end = start + bytes;
	const HANDLE process = GetCurrentProcess();
	for (auto cursor = start; cursor < end;) {
		SIZE_T read = 0;
		const bool complete = ReadProcessMemory(process, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cursor)), destination + (cursor - start), end - cursor, &read) != 0;
		if (complete) return;
		cursor += read;
		if (cursor < end) {
			const auto page_end = std::min(end, (cursor | HostPageMask) + 1u);
			SIZE_T page_read = 0;
			if (ReadProcessMemory(process, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cursor)), destination + (cursor - start), page_end - cursor, &page_read) == 0) {
				std::memset(destination + (cursor - start), 0, page_end - cursor);
			}
			cursor = page_end;
		}
	}
}
#else
size_t ReadOwnMemory(const iovec& local, const iovec* remote, size_t count) {
	const auto read = ::process_vm_readv(State().pid, &local, 1, remote, count, 0);
	if (read >= 0) return static_cast<size_t>(read);
	if (errno != EFAULT) Shim::Fail("KytyShim memory: process_vm_readv on guest memory failed: %s\n", std::strerror(errno));
	return 0;
}

uint64_t ReadablePrefix(uint64_t start, uint64_t end) {
	auto& pages = Pages();
	for (auto cursor = start; cursor < end;) {
		const auto known = pages.Probed(cursor);
		if (known == PageTable::ProbeUnreadable) return cursor - start;
		if (known == PageTable::ProbeReadable) {
			cursor = (cursor | HostPageMask) + 1u;
			continue;
		}
		std::array<iovec, ProbeBatch> remote {};
		std::array<char, ProbeBatch> sink {};
		size_t count = 0;
		for (auto page = cursor; page < end && count < ProbeBatch && (count == 0 || pages.Probed(page) == PageTable::ProbeUnknown); page = (page | HostPageMask) + 1u) {
			remote[count++] = {reinterpret_cast<void*>(static_cast<std::uintptr_t>(page)), 1};
		}
		const auto epoch = g_probe_epoch.load(std::memory_order_seq_cst);
		g_probe_calls.fetch_add(1, std::memory_order_relaxed);
		const iovec local {sink.data(), count};
		const auto read = ReadOwnMemory(local, remote.data(), count);
		const auto known_end = std::min(read + 1u, count);
		{
			GuestDeliveryLock lock(g_probe_mutex);
			if ((epoch & 1u) == 0u && g_probe_epoch.load(std::memory_order_seq_cst) == epoch) {
				g_any_probe = true;
				for (size_t i = 0; i < known_end; ++i) {
					pages.StoreProbe(reinterpret_cast<std::uintptr_t>(remote[i].iov_base), i < read);
				}
			}
		}
		const auto probed_end = (reinterpret_cast<std::uintptr_t>(remote[known_end - 1u].iov_base) | HostPageMask) + 1u;
		if (read < count) return reinterpret_cast<std::uintptr_t>(remote[read].iov_base) - start;
		cursor = probed_end;
	}
	return end - start;
}
#endif

uint64_t UnreportedMappedPrefix(uint64_t start, uint64_t end) {
	const auto& state = State();
	if (start < state.arena_start || start >= state.arena_end) return 0;
	return ReadablePrefix(start, std::min(end, state.arena_end));
}

bool AnyUnreportedMapped(uint64_t start, uint64_t end) {
	const auto& state = State();
	end = std::min(end, state.arena_end);
	for (auto cursor = std::max(start, state.arena_start); cursor < end; cursor = (cursor | HostPageMask) + 1u) {
		if (ReadablePrefix(cursor, end) != 0) return true;
	}
	return false;
}

#ifndef _WIN32
void CopyReadable(uint64_t start, uint8_t* destination, uint64_t bytes) {
	const auto end = start + bytes;
	for (auto cursor = start; cursor < end;) {
		std::array<iovec, ProbeBatch> remote {};
		size_t count = 0;
		auto stop = cursor;
		while (stop < end && count < ProbeBatch) {
			const auto next = std::min(end, (stop | HostPageMask) + 1u);
			remote[count++] = {reinterpret_cast<void*>(static_cast<std::uintptr_t>(stop)), next - stop};
			stop = next;
		}
		const iovec local {destination + (cursor - start), stop - cursor};
		cursor += ReadOwnMemory(local, remote.data(), count);
		if (cursor < stop) {
			const auto skipped = std::min(end, (cursor | HostPageMask) + 1u);
			std::memset(destination + (cursor - start), 0, skipped - cursor);
			cursor = skipped;
		}
	}
}
#endif

void CopyUnreported(uint64_t start, uint8_t* destination, uint64_t bytes) {
	const auto& state = State();
	const auto end = start + bytes;
	const auto low = std::max(start, state.arena_start);
	const auto high = std::min(end, state.arena_end);
	if (low >= high) {
		std::memset(destination, 0, bytes);
		return;
	}
	std::memset(destination, 0, low - start);
	CopyReadable(low, destination + (low - start), high - low);
	std::memset(destination + (high - start), 0, end - high);
}

void CopyGuestPages(uint64_t start, uint8_t* destination, uint64_t bytes) {
	const auto& pages = Pages();
	const auto end = start + bytes;
	for (auto cursor = start; cursor < end;) {
		const auto entry = pages.Load(cursor >> PageBits);
		auto stop = std::min(end, (cursor | PageMask) + 1u);
		if (entry == ZeroEntry) {
			while (stop < end && pages.Load(stop >> PageBits) == ZeroEntry) stop = std::min(end, stop + PageSize);
			std::memset(destination + (cursor - start), 0, stop - cursor);
		} else if (entry == PrivateEntry) {
			while (stop < end && pages.Load(stop >> PageBits) == PrivateEntry) stop = std::min(end, stop + PageSize);
			std::memcpy(destination + (cursor - start), reinterpret_cast<const void*>(cursor), stop - cursor);
		} else {
			while (stop < end) {
				const auto next = pages.Load(stop >> PageBits);
				if (next == PrivateEntry || next == ZeroEntry) break;
				stop = std::min(end, stop + PageSize);
			}
			CopyUnreported(cursor, destination + (cursor - start), stop - cursor);
		}
		cursor = stop;
	}
}

uint64_t MappedPrefix(uint64_t vaddr, uint64_t size) {
	const auto& pages = Pages();
	const auto end = vaddr + size;
	auto cursor = vaddr;
	while (cursor < end) {
		if (pages.Load(cursor >> PageBits) != 0) {
			cursor = std::min(end, (cursor | PageMask) + 1u);
			continue;
		}
		auto stop = std::min(end, (cursor | PageMask) + 1u);
		while (stop < end && pages.Load(stop >> PageBits) == 0) stop = std::min(end, stop + PageSize);
		cursor += UnreportedMappedPrefix(cursor, stop);
		if (cursor < stop) break;
	}
	return cursor - vaddr;
}

int HostProtection(Common::VirtualMemory::Mode mode) {
	switch (mode) {
		case Common::VirtualMemory::Mode::Read: return PROT_READ;
		case Common::VirtualMemory::Mode::Write:
		case Common::VirtualMemory::Mode::ReadWrite: return PROT_READ | PROT_WRITE;
		case Common::VirtualMemory::Mode::Execute: return PROT_EXEC;
		case Common::VirtualMemory::Mode::ExecuteRead: return PROT_EXEC | PROT_READ;
		case Common::VirtualMemory::Mode::ExecuteWrite:
		case Common::VirtualMemory::Mode::ExecuteReadWrite: return PROT_EXEC | PROT_READ | PROT_WRITE;
		case Common::VirtualMemory::Mode::NoAccess:
		default: return PROT_NONE;
	}
}

int GuestProtectionBits(Common::VirtualMemory::Mode mode) {
	const auto host = HostProtection(mode);
	return ((host & PROT_READ) != 0 ? 0x01 : 0) | ((host & PROT_WRITE) != 0 ? 0x02 : 0) | ((host & PROT_EXEC) != 0 ? 0x04 : 0);
}

void OnViewChange(std::uintptr_t address, std::size_t bytes, std::uint64_t offset) {
	if (offset == DirectMemoryViewBatchUnmapAdd) {
		if (((address | bytes) & PageMask) != 0) {
			Shim::Fail("KytyShim memory: libkernel reported a batch unmap 0x%016" PRIx64 "+0x%zx that is not 16 KiB aligned\n", static_cast<uint64_t>(address), bytes);
		}
		GuestDeliveryLock lock(HookMutex());
		if (bytes != 0) {
			auto* state = FindBatchUnmapState(std::this_thread::get_id(), true);
			state->pending.emplace_back(static_cast<uint64_t>(address), static_cast<uint64_t>(bytes));
		}
		return;
	}
	if (offset == DirectMemoryViewBatchUnmapFlush) {
		GuestDeliveryLock lock(HookMutex());
		const auto self = std::this_thread::get_id();
		if (address == 0) {
			EraseBatchUnmapState(self);
			return;
		}
		auto* state = FindBatchUnmapState(self, false);
		if (state == nullptr) return;
		auto& pages = Pages();
		std::vector<std::pair<uint64_t, uint64_t>> mapped;
		mapped.reserve(state->pending.size());
		for (const auto& [start, len] : state->pending) {
			if (len != 0 && pages.AnyMapped(start, len)) {
				mapped.emplace_back(start, len);
			}
		}
		state->pending.clear();
		if (!mapped.empty()) {
			if (g_unmap_batch_hook != nullptr) {
				g_unmap_batch_hook(mapped.data(), mapped.size());
			} else if (g_unmap_hook != nullptr) {
				for (const auto& [start, len] : mapped) g_unmap_hook(start, len);
			}
			state->map_epoch = g_gpu_map_epoch.load(std::memory_order_acquire);
			state->pre_unmapped = std::move(mapped);
		} else {
			state->pre_unmapped.clear();
		}
		return;
	}
	if (((address | bytes) & PageMask) != 0) {
		Shim::Fail("KytyShim memory: libkernel reported a view change 0x%016" PRIx64 "+0x%zx that is not 16 KiB aligned\n", static_cast<uint64_t>(address), bytes);
	}
	GuestDeliveryLock lock(HookMutex());
	auto& pages = Pages();
	ForgetProbes(address, bytes);
	if (offset == DirectMemoryViewReplacing) {
		if (pages.AnyMapped(address, bytes)) {
			const auto* batch_state = FindBatchUnmapState(std::this_thread::get_id(), false);
			if (g_unmap_hook != nullptr && !RangePreUnmapped(batch_state, address, bytes)) g_unmap_hook(address, bytes);
			std::vector<std::pair<uint64_t, uint64_t>> peers;
			bool                                       released_guest = false;
			{
				GuestDeliveryLock map_lock(DirectMappingsMutex());
				released_guest = ReleaseShares(address, bytes);
				pages.Store(address, bytes, 0, false);
				EraseDirectMappings(address, bytes, peers);
			}
			if (released_guest && GuestFileHasData(address, bytes)) {
				const bool full = GuestFileFullyPopulated(address, bytes);
				GuestDeliveryLock discard_lock(g_guest_discard_mutex);
				g_guest_discard_epoch.fetch_add(1, std::memory_order_release);
				if (!full) {
					g_guest_unaccounted_discard_epoch.fetch_add(1, std::memory_order_release);
				}
				g_pending_guest_discards.push_back({address, address + bytes, full});
				g_guest_discard_pending.store(g_pending_guest_discards.size(), std::memory_order_release);
			}
			BumpBackingEpoch(address, bytes);
			BumpBackingPeers(peers);
		}
		GuestArena::GuestArenaNoteHostProtection_nid_no_patch(address, bytes, true);
		return;
	}
	if (offset == DirectMemoryViewUnmapped) {
		const bool mapped = pages.AnyMapped(address, bytes);
		const auto* batch_state = FindBatchUnmapState(std::this_thread::get_id(), false);
		if (mapped && g_unmap_hook != nullptr && !RangePreUnmapped(batch_state, address, bytes)) g_unmap_hook(address, bytes);
		std::vector<std::pair<uint64_t, uint64_t>> peers;
		bool                                       released_guest = false;
		{
			GuestDeliveryLock map_lock(DirectMappingsMutex());
			released_guest = ReleaseShares(address, bytes);
			pages.Store(address, bytes, 0, false);
			EraseDirectMappings(address, bytes, peers);
		}
		bool unaccounted = false;
		const bool completed_pending = CompletePendingGuestDiscards(address, bytes, unaccounted);
		if (completed_pending || (released_guest && GuestFileHasData(address, bytes))) {
			g_guest_discard_epoch.fetch_add(1, std::memory_order_release);
		}
		if (!completed_pending && released_guest) {
			g_guest_unaccounted_discard_epoch.fetch_add(1, std::memory_order_release);
		}
		BumpBackingEpoch(address, bytes);
		BumpBackingPeers(peers);
		GuestArena::GuestArenaNoteHostProtection_nid_no_patch(address, bytes, true);
		return;
	}
	uint32_t first = offset == DirectMemoryViewZero ? ZeroEntry : PrivateEntry;
	bool step = false;
	if (offset != DirectMemoryViewPrivate && offset != DirectMemoryViewZero) {
		if ((offset & PageMask) != 0 || (offset >> PageBits) + (bytes >> PageBits) >= ZeroEntry) {
			Shim::Fail("KytyShim memory: libkernel reported view offset 0x%016" PRIx64 " for 0x%016" PRIx64 "+0x%zx\n", offset, static_cast<uint64_t>(address), bytes);
		}
		first = static_cast<uint32_t>(offset >> PageBits) + 1u;
		step = true;
	}
	std::vector<std::pair<uint64_t, uint64_t>> peers;
	bool                                       released_guest = false;
	{
		GuestDeliveryLock map_lock(DirectMappingsMutex());
		released_guest = ReleaseShares(address, bytes);
		pages.Store(address, bytes, first, step);
		if (step) {
			for (uint64_t page = 0; page < bytes >> PageBits; ++page) {
				Shares().Change(first + static_cast<uint32_t>(page), true);
			}
		}
		EraseDirectMappings(address, bytes, peers);
		if (step) {
			InsertDirectMapping(address, bytes, offset, peers);
		}
	}
	bool unaccounted = false;
	const bool completed_pending = CompletePendingGuestDiscards(address, bytes, unaccounted);
	if (completed_pending || (!step && released_guest)) {
		g_guest_discard_epoch.fetch_add(1, std::memory_order_release);
	}
	if (!completed_pending && !step && released_guest) {
		g_guest_unaccounted_discard_epoch.fetch_add(1, std::memory_order_release);
	}
	BumpBackingEpoch(address, bytes);
	BumpBackingPeers(peers);
	g_gpu_map_epoch.fetch_add(1, std::memory_order_release);
	if (g_map_hook != nullptr) g_map_hook(address, bytes);
}

void OnProtectionChange(std::uintptr_t address, std::size_t bytes, int protection) {
	if (UINT64_MAX - address < bytes) {
		Shim::Fail("KytyShim memory: libkernel reported a protection change 0x%016" PRIx64 "+0x%zx past the address space\n", static_cast<uint64_t>(address), bytes);
	}
	Pages().StoreExecutable(address, address + bytes, protection >= 0 && (protection & 0x04) != 0);
	ForgetProbes(address, bytes);
	if (protection >= 0 && bytes != 0) {
		g_protection_epoch.fetch_add(1, std::memory_order_release);
	}
}

void EnableViewOnce() {
	auto& state = State();
	uint8_t* view = nullptr;
	std::size_t guest_bytes = 0;
	std::size_t view_bytes = 0;
	try {
		if (!DirectMemoryEnableView_nid_no_patch(&OnViewChange, &view, &guest_bytes, &view_bytes)) {
			Shim::Fail("KytyShim memory: the guest arena is not available, so guest memory has no second view\n");
		}
	} catch (const std::exception& error) {
		Shim::Fail("KytyShim memory: enabling the second view of guest memory failed: %s\n", error.what());
	}
	std::uintptr_t arena_base = 0;
	std::size_t arena_bytes = 0;
	GuestArena::GuestArenaRange_nid_postfix(&arena_base, &arena_bytes);
	state.arena_start = arena_base;
	state.arena_end = arena_base + arena_bytes;
#ifndef _WIN32
	state.pid = ::getpid();
#endif
	state.base = view;
	state.guest_bytes = guest_bytes;
	state.view_bytes = view_bytes;
	std::fprintf(stderr, "[kyty] second view of guest memory at %p: guest range 0x%zx bytes, direct memory after it, 0x%zx bytes in all\n", static_cast<void*>(view), guest_bytes, view_bytes);
#ifndef _WIN32
	if (SparseReadsEnabled()) {
		int guest_file = -1;
		int direct_file = -1;
		if (!DirectMemoryViewFiles_nid_no_patch(&guest_file, &direct_file) || guest_file < 0 || direct_file < 0) {
			Shim::Fail("KytyShim memory: libkernel did not give the files behind the second view of guest memory\n");
		}
		state.guest_file = guest_file;
		state.direct_file = direct_file;
	}
#endif
	DirectMemoryWatchProtections_nid_no_patch(&OnProtectionChange);
	state.enabled.store(true, std::memory_order_release);
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (WindowsSparseDirectShadowEnabled()) DirectMemoryEnableWindowsSparseShadow_nid_no_patch();
#endif
}

}

namespace Shim {

void Fail(const char* format, ...) {
	va_list args;
	va_start(args, format);
	std::vfprintf(stderr, format, args);
	va_end(args);
	std::fflush(stderr);
	std::abort();
}

bool ViewEnabled() {
	return State().enabled.load(std::memory_order_acquire);
}

void HoldHostWrite(std::uintptr_t address, std::size_t bytes) {
	const auto pages = HostPages(address, bytes);
	const uint64_t mask = HostWriteHoldMask(pages.first, pages.end);
	if (mask == 0) return;
	HostWriteHoldExclusiveGuard lock(mask);
	for (uint64_t rem = mask; rem != 0; rem &= rem - 1u) {
		g_host_write_hold_shards[static_cast<std::size_t>(std::countr_zero(rem))].holds.emplace_back(pages);
	}
}

bool ReleaseHostWrite(std::uintptr_t address, std::size_t bytes) {
	const auto pages = HostPages(address, bytes);
	const uint64_t mask = HostWriteHoldMask(pages.first, pages.end);
	if (mask == 0) return false;
	HostWriteHoldExclusiveGuard lock(mask);
	bool overridden = false;
	for (uint64_t rem = mask; rem != 0; rem &= rem - 1u) {
		auto& holds = g_host_write_hold_shards[static_cast<std::size_t>(std::countr_zero(rem))].holds;
		std::size_t match = holds.size();
		for (std::size_t i = 0; i < holds.size(); ++i) {
			if (holds[i].pages.first == pages.first && holds[i].pages.end == pages.end) {
				if (holds[i].overridden.load(std::memory_order_relaxed)) {
					match = i;
					break;
				}
				if (match == holds.size()) {
					match = i;
				}
			}
		}
		if (match != holds.size()) {
			overridden |= holds[match].overridden.load(std::memory_order_relaxed);
			holds[match] = holds.back();
			holds.pop_back();
		}
	}
	return overridden;
}

bool IsBacked(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) return false;
	return Pages().AllBacked(vaddr >> PageBits, ((vaddr + size - 1u) >> PageBits) + 1);
}

bool IsBackedOrZero(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) return false;
	const auto& pages = Pages();
	const auto first = vaddr >> PageBits;
	const auto end = ((vaddr + size - 1u) >> PageBits) + 1;
	if (pages.AllBacked(first, end)) return true;
	for (auto page = first; page < end; ++page) {
		const auto entry = pages.Load(page);
		if (entry == 0 || entry == PrivateEntry) return false;
	}
	return true;
}

bool InGuestSpace(uint64_t vaddr, uint64_t size) {
	return ValidRange(vaddr, size) && ViewEnabled() && vaddr < State().guest_bytes && size <= State().guest_bytes - vaddr;
}

bool OverlapsPrivate(uint64_t vaddr, uint64_t size) {
	const auto& pages = Pages();
	const auto end = vaddr + size;
	for (auto page = vaddr & ~PageMask; page < end; page += PageSize) {
		const auto entry = pages.Load(page >> PageBits);
		if (entry == PrivateEntry || entry == ZeroEntry) return true;
		if (entry == 0 && AnyUnreportedMapped(std::max(page, vaddr & ~HostPageMask), std::min(page + PageSize, (end + HostPageMask) & ~HostPageMask))) return true;
	}
	return false;
}

bool TryWriteBackedRuns(uint64_t vaddr, const void* data, uint64_t size) {
	if (data == nullptr || !InGuestSpace(vaddr, size) || OverlapsPrivate(vaddr, size)) return false;
	const auto* source = static_cast<const uint8_t*>(data);
	auto* base = State().base;
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t start, uint64_t bytes) { std::memcpy(base + offset, source + (start - vaddr), bytes); },
	    [](uint64_t, uint64_t) {});
	return true;
}

bool TryWriteBackedQwords(uint64_t vaddr, const uint64_t* values, uint32_t count, uint64_t stride) {
	if (count == 0 || values == nullptr) return false;
	if (count > 1u && stride > (UINT64_MAX - sizeof(uint64_t)) / uint64_t {count - 1u}) return false;
	const auto size = uint64_t {count - 1u} * stride + sizeof(uint64_t);
	if (!InGuestSpace(vaddr, size) || OverlapsPrivate(vaddr, size)) return false;
	if (const auto* backing = static_cast<const uint8_t*>(FindBackingPointer(vaddr, size)); backing != nullptr) {
		auto* target = const_cast<uint8_t*>(backing);
		for (uint32_t i = count; i-- > 0;) {
			*reinterpret_cast<volatile uint64_t*>(target + i * stride) = values[i];
		}
		return true;
	}
	for (uint32_t i = count; i-- > 0;) {
		(void)TryWriteBackedRuns(vaddr + i * stride, &values[i], sizeof(uint64_t));
	}
	return true;
}

static MapAdmission g_admit = nullptr;
static RangeHook g_cancel = nullptr;

static void CancelMapping(std::uintptr_t address, std::size_t bytes) {
	GuestDeliveryLock lock(HookMutex());
	if (g_cancel != nullptr) g_cancel(address, bytes);
}

static bool AdmitMapping(std::uintptr_t address, std::size_t bytes) {
	GuestDeliveryLock lock(HookMutex());
	return g_admit == nullptr || g_admit(address, bytes);
}

bool SetGpuRangeHooks(RangeHook map, RangeHook unmap, MapAdmission admit, RangeHook cancel, BatchRangeHook unmap_batch) {
	GuestDeliveryLock lock(HookMutex());
	if (map != nullptr && admit != nullptr) {
		uint64_t refused = UINT64_MAX;
		Pages().ForEachMappedRun([&](uint64_t start, uint64_t size) {
			if (refused == UINT64_MAX && !admit(start, size)) refused = start;
		});
		if (refused != UINT64_MAX) {
			if (cancel != nullptr) Pages().ForEachMappedRun([&](uint64_t start, uint64_t size) {
				if (start < refused) cancel(start, size);
			});
			return false;
		}
	}
	g_admit = admit;
	g_cancel = cancel;
	DirectMemorySetMapCancellation_nid_no_patch(cancel != nullptr ? &CancelMapping : nullptr);
	DirectMemorySetMapAdmission_nid_no_patch(admit != nullptr ? &AdmitMapping : nullptr);
	g_map_hook = map;
	g_unmap_hook = unmap;
	g_unmap_batch_hook = unmap_batch;
	if (map != nullptr) Pages().ForEachMappedRun([&](uint64_t start, uint64_t size) { map(start, size); });
	return true;
}

void RefuseGpuMappings() {
	throw std::runtime_error("existing guest mappings exceed sparse mirror capacity");
}

uint64_t ProbeCalls() {
	return g_probe_calls.load(std::memory_order_relaxed);
}

void EnableView() {
	EnableViewOnce();
}

uint64_t DirectMappedBytes() {
	uint64_t bytes = 0;
	const auto guest_bytes = State().guest_bytes;
	Pages().ForEachMappedRun([&](uint64_t run_start, uint64_t run_size) {
		for (auto page = run_start; page < run_start + run_size; page += PageSize) {
			const auto entry = Pages().LoadBacking(page >> PageBits);
			if (entry != 0 && (uint64_t {entry - 1u} << PageBits) >= guest_bytes) bytes += PageSize;
		}
	});
	return bytes;
}

}

bool TryReadBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (data == nullptr || !ValidRange(vaddr, size)) return false;
	if (size <= DirectCopyMaxBytes && ((vaddr ^ (vaddr + size - 1u)) >> PageBits) == 0u && Shim::ViewEnabled()) {
		const auto entry = Pages().LoadBacked(vaddr >> PageBits);
		if (entry == 0u) return false;
		std::memcpy(data, State().base + ((uint64_t {entry - 1u} << PageBits) + (vaddr & PageMask)), size);
		return true;
	}
	if (!Shim::IsBacked(vaddr, size)) return false;
	auto* destination = static_cast<uint8_t*>(data);
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t start, uint64_t bytes) { CopyFromView(destination + (start - vaddr), offset, bytes); },
	    [&](uint64_t start, uint64_t bytes) { std::memset(destination + (start - vaddr), 0, bytes); });
	return true;
}

bool TryReadBackingOrZero(uint64_t vaddr, void* data, uint64_t size) {
	if (data == nullptr || !Shim::IsBackedOrZero(vaddr, size)) return false;
	auto* destination = static_cast<uint8_t*>(data);
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t start, uint64_t bytes) { CopyFromView(destination + (start - vaddr), offset, bytes); },
	    [&](uint64_t start, uint64_t bytes) { std::memset(destination + (start - vaddr), 0, bytes); });
	return true;
}

const void* FindBackingPointer(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size) || !Shim::ViewEnabled()) return nullptr;
	const auto* base = State().base;
	if (((vaddr ^ (vaddr + size - 1u)) >> PageBits) == 0u) {
		const auto entry = Pages().LoadBacking(vaddr >> PageBits);
		return entry != 0u ? base + ((uint64_t {entry - 1u} << PageBits) + (vaddr & PageMask)) : nullptr;
	}
	const uint8_t* result = nullptr;
	bool split = false;
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t start, uint64_t) {
		    if (start == vaddr) {
			    result = base + offset;
		    } else {
			    split = true;
		    }
	    },
	    [&](uint64_t, uint64_t) { split = true; });
	return split ? nullptr : result;
}

bool GuestViewRange(const uint8_t** base, uint64_t* guest_bytes, uint64_t* view_bytes) {
	if (!Shim::ViewEnabled()) return false;
	const auto& state = State();
	*base = state.base;
	*guest_bytes = state.guest_bytes;
	*view_bytes = state.view_bytes;
	return true;
}

void TrimViewPages() noexcept {
#ifdef __linux__
	if (!Shim::ViewEnabled()) return;
	const auto& state = State();
	if (state.base == nullptr || state.guest_file < 0 || state.view_bytes == 0) return;
	::madvise(state.base, state.view_bytes, MADV_DONTNEED);
#endif
}

#ifdef __linux__
int ExportBackingDmaBuf(int exporter, const uint8_t* host, uint64_t size) {
	if (exporter < 0 || !Shim::ViewEnabled() || host == nullptr || size == 0) return -1;
	const auto& state = State();
	const auto begin = reinterpret_cast<std::uintptr_t>(host);
	const auto base  = reinterpret_cast<std::uintptr_t>(state.base);
	if (begin < base || begin - base >= state.view_bytes) return -1;
	const auto offset = begin - base;
	const bool guest = offset < state.guest_bytes;
	const auto file = guest ? state.guest_file : state.direct_file;
	const auto stop = guest ? state.guest_bytes : state.view_bytes;
	if (file < 0 || size > stop - offset) return -1;
	struct udmabuf_create request {.memfd = static_cast<uint32_t>(file), .flags = UDMABUF_FLAGS_CLOEXEC,
	                               .offset = guest ? offset : offset - state.guest_bytes, .size = size};
	return ::ioctl(exporter, UDMABUF_CREATE, &request);
}
#endif

bool TryGetBackingPieces(uint64_t vaddr, uint64_t size, std::vector<std::pair<const uint8_t*, uint64_t>>& pieces) {
	pieces.clear();
	if (!ValidRange(vaddr, size) || !Shim::ViewEnabled()) return false;
	bool complete = true;
	const auto* base = State().base;
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t, uint64_t bytes) { pieces.emplace_back(base + offset, bytes); },
	    [&](uint64_t, uint64_t) { complete = false; });
	return complete && !pieces.empty();
}

bool TryGetSparseBackingPieces(uint64_t vaddr, uint64_t size, std::vector<std::pair<const uint8_t*, uint64_t>>& pieces) {
	if (TryGetBackingPieces(vaddr, size, pieces)) return true;
	pieces.clear();
	if (!Shim::InGuestSpace(vaddr, size) || Shim::OverlapsPrivate(vaddr, size)) return false;
	const auto* base = State().base;
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t, uint64_t bytes) { pieces.emplace_back(base + offset, bytes); },
	    [&](uint64_t, uint64_t bytes) { pieces.emplace_back(nullptr, bytes); });
	return true;
}

bool TryGetPopulatedRuns(const uint8_t* host, uint64_t size, uint64_t join, std::vector<std::pair<uint64_t, uint64_t>>& runs,
                         PopulatedRunsCursor& cursor_cache) {
	runs.clear();
#ifdef _WIN32
	static_cast<void>(host);
	static_cast<void>(size);
	static_cast<void>(join);
	static_cast<void>(cursor_cache);
	return false;
#else
	const auto& state = State();
	if (!Shim::ViewEnabled() || state.guest_file < 0 || state.direct_file < 0 || host == nullptr || size == 0 || host < state.base) return false;
	const auto offset = static_cast<uint64_t>(host - state.base);
	if (offset > state.view_bytes || size > state.view_bytes - offset) return false;
	const auto end = offset + size;
	for (auto cursor = offset; cursor < end;) {
		const bool guest = cursor < state.guest_bytes;
		const auto file = guest ? state.guest_file : state.direct_file;
		const auto file_start = guest ? 0 : state.guest_bytes;
		const auto file_stop = guest ? std::min(end, state.guest_bytes) : end;
		auto&      empty_begin = guest ? cursor_cache.guest_empty_begin : cursor_cache.direct_empty_begin;
		auto&      empty_end   = guest ? cursor_cache.guest_empty_end : cursor_cache.direct_empty_end;
		const auto seek = [&](uint64_t at, uint64_t& data) {
			if (at >= empty_begin && at < empty_end) {
				data = empty_end == UINT64_MAX ? PopulatedRuns::None : empty_end;
				return true;
			}
			const auto found = ::lseek(file, static_cast<off_t>(at - file_start), SEEK_DATA);
			if (found < 0) {
				data = PopulatedRuns::None;
				if (errno == ENXIO) {
					empty_begin = at;
					empty_end   = UINT64_MAX;
					return true;
				}
				return false;
			}
			data = file_start + static_cast<uint64_t>(found);
			if (data > at) {
				empty_begin = at;
				empty_end   = data;
			}
			return true;
		};
		if (!PopulatedRuns::Append(seek, PageSize, join, offset, end, cursor, file_stop, runs)) return false;
		cursor = file_stop;
	}
	return true;
#endif
}

bool TryGetPopulatedRuns(const uint8_t* host, uint64_t size, uint64_t join, std::vector<std::pair<uint64_t, uint64_t>>& runs) {
	PopulatedRunsCursor cursor_cache;
	return TryGetPopulatedRuns(host, size, join, runs, cursor_cache);
}

bool TryGetPopulatedSpan(const uint8_t* host, uint64_t required_bytes, const uint8_t* window_begin, const uint8_t* window_end,
                         const uint8_t*& span_begin, uint64_t& span_bytes) {
	span_begin = nullptr;
	span_bytes = 0;
#ifdef _WIN32
	static_cast<void>(host);
	static_cast<void>(required_bytes);
	static_cast<void>(window_begin);
	static_cast<void>(window_end);
	return false;
#else
	const auto& state = State();
	if (!Shim::ViewEnabled() || state.guest_file < 0 || state.direct_file < 0 || host == nullptr || required_bytes == 0 ||
	    window_begin == nullptr || window_end == nullptr || window_begin < state.base || window_begin > host ||
	    window_end < host + required_bytes) {
		return false;
	}
	const auto offset = static_cast<uint64_t>(host - state.base);
	auto       win_first = static_cast<uint64_t>(window_begin - state.base);
	auto       win_last  = static_cast<uint64_t>(window_end - state.base);
	if (win_last > state.view_bytes || required_bytes > state.view_bytes - offset) return false;
	const bool     guest      = offset < state.guest_bytes;
	const uint64_t file_start = guest ? 0 : state.guest_bytes;
	const uint64_t file_stop  = guest ? state.guest_bytes : state.view_bytes;
	if (offset + required_bytes > file_stop) return false;
	const int file = guest ? state.guest_file : state.direct_file;
	win_first = std::max(win_first, file_start);
	win_last  = std::min(win_last, file_stop);
	const off_t forward = ::lseek(file, static_cast<off_t>(offset - file_start), SEEK_HOLE);
	if (forward < 0) return false;
	const uint64_t hole_after = file_start + static_cast<uint64_t>(forward);
	if (hole_after < offset + required_bytes) return false;
	uint64_t span_end   = std::min(win_last, hole_after);
	uint64_t span_first = offset;
	if (win_first < offset) {
		for (uint64_t cursor = win_first; cursor <= offset;) {
			const off_t d = ::lseek(file, static_cast<off_t>(cursor - file_start), SEEK_DATA);
			if (d < 0) break;
			const uint64_t data_at = file_start + static_cast<uint64_t>(d);
			if (data_at > offset) break;
			const off_t h = ::lseek(file, static_cast<off_t>(data_at - file_start), SEEK_HOLE);
			if (h < 0) break;
			const uint64_t hole_at = file_start + static_cast<uint64_t>(h);
			if (hole_at >= offset + required_bytes) {
				span_first = std::max(win_first, data_at);
				span_end   = std::min(win_last, hole_at);
				break;
			}
			if (hole_at <= cursor) break;
			cursor = hole_at;
		}
	}
	span_first = (span_first + PageMask) & ~PageMask;
	span_end   = span_end & ~PageMask;
	if (span_first > offset || span_end < offset + required_bytes || span_end <= span_first) return false;
	span_begin = state.base + span_first;
	span_bytes = span_end - span_first;
	return true;
#endif
}

#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
static std::string_view WindowsSparseDirectMode() noexcept {
	static const std::string_view mode = [] {
		const auto* value = std::getenv("ANYPS5_WINDOWS_SPARSE_DIRECT_SHADOW");
		if (value != nullptr && std::string_view(value) == "1") return std::string_view("1");
		if (value != nullptr && std::string_view(value) == "observe") return std::string_view("observe");
		if (value != nullptr && std::string_view(value) == "transient") return std::string_view("transient");
		return std::string_view {};
	}();
	return mode;
}

bool WindowsSparseDirectShadowEnabled() noexcept {
	return !WindowsSparseDirectMode().empty();
}

bool WindowsSparseDirectImportsEnabled() noexcept {
	return WindowsSparseDirectMode() == "1" || WindowsSparseDirectTransientUploadsEnabled();
}

bool WindowsSparseDirectTransientUploadsEnabled() noexcept {
	return WindowsSparseDirectMode() == "transient";
}

void* AcquireWindowsSparseDirectUploadAlias(const void* host, uint64_t bytes) {
	if (host == nullptr || bytes < 64 * 1024 || (bytes & HostPageMask) != 0) return nullptr;
	void* file = nullptr;
	uint64_t offset = 0;
	uint64_t owner = 0;
	const auto* start = static_cast<const uint8_t*>(host);
	if (!ResolveWindowsSparseDirectBacking_nid_no_patch(start, bytes, &offset, &file, &owner)) return nullptr;
	CloseHandle(file);
	void* alias = nullptr;
	if (!AcquireWindowsSparseDirectBackingAlias_nid_no_patch(start, bytes, offset, owner, HostPageSize, &alias)) return nullptr;
	return alias;
}

void ReleaseWindowsSparseDirectUploadAlias(void* alias) noexcept {
	(void)ReleaseWindowsSparseDirectBackingAlias_nid_no_patch(alias);
}

bool QueryWindowsSparseDirectShadow(const uint8_t* host, uint64_t size, uint64_t join, WindowsSparseDirectShadow& shadow,
                                    std::vector<std::pair<uint64_t, uint64_t>>* runs) {
	shadow = {};
	if (runs != nullptr) runs->clear();
	if (!WindowsSparseDirectShadowEnabled() || size == 0 || (size & PageMask) != 0) return false;
	const auto epoch = BackingEpoch();
	void* file = nullptr;
	uint64_t offset = 0;
	uint64_t owner = 0;
	if (!ResolveWindowsSparseDirectBacking_nid_no_patch(host, size, &offset, &file, &owner)) return false;
	constexpr auto max_offset = static_cast<uint64_t>(INT64_MAX);
	if ((offset & PageMask) != 0 || offset > max_offset || size > max_offset - offset) {
		CloseHandle(file);
		return false;
	}
	shadow.owner = owner;
	shadow.offset = offset;
	FILE_ALLOCATED_RANGE_BUFFER request {};
	request.FileOffset.QuadPart = static_cast<LONGLONG>(offset);
	request.Length.QuadPart = static_cast<LONGLONG>(size);
	std::array<FILE_ALLOCATED_RANGE_BUFFER, 512> extents;
	DWORD returned = 0;
	const auto queried = DeviceIoControl(file, FSCTL_QUERY_ALLOCATED_RANGES, &request, sizeof(request), extents.data(),
	                                     sizeof(extents), &returned, nullptr);
	CloseHandle(file);
	if (!queried || returned > sizeof(extents) || returned % sizeof(extents[0]) != 0 || BackingEpoch() != epoch) return false;

	WindowsSparseDirectShadow result {owner, offset, 0, 0, 0};
	std::vector<std::pair<uint64_t, uint64_t>> planned;
	uint64_t last_extent = 0;
	uint64_t last_candidate = 0;
	for (size_t index = 0; index < returned / sizeof(extents[0]); ++index) {
		const auto& extent = extents[index];
		if (extent.FileOffset.QuadPart < 0 || extent.Length.QuadPart <= 0) return false;
		const auto first = static_cast<uint64_t>(extent.FileOffset.QuadPart);
		const auto length = static_cast<uint64_t>(extent.Length.QuadPart);
		if (first < last_extent || length > max_offset - first) return false;
		last_extent = first + length;
		const auto clipped_start = std::max(offset, first);
		const auto clipped_end = std::min(offset + size, last_extent);
		if (clipped_start >= clipped_end) return false;
		result.allocated_bytes += clipped_end - clipped_start;

		const auto begin = (clipped_start - offset) & ~PageMask;
		const auto end = ((clipped_end - offset) + PageMask) & ~PageMask;
		if (result.candidate_runs == 0 || (begin > last_candidate && begin - last_candidate > join)) {
			++result.candidate_runs;
			result.candidate_bytes += end - begin;
			if (runs != nullptr) planned.emplace_back(begin, end - begin);
		} else if (end > last_candidate) {
			result.candidate_bytes += end - last_candidate;
			if (runs != nullptr) planned.back().second = end - planned.back().first;
		}
		last_candidate = end;
	}
	shadow = result;
	if (runs != nullptr) *runs = std::move(planned);
	return true;
}
#endif

bool TryGetZeroRuns(uint64_t vaddr, uint64_t size, std::vector<std::pair<uint64_t, uint64_t>>& runs) {
	runs.clear();
	if (!ValidRange(vaddr, size) || !Shim::ViewEnabled()) return false;
	const auto& pages = Pages();
	const auto end = vaddr + size;
	for (auto page = vaddr & ~PageMask; page < end;) {
		if (pages.Load(page >> PageBits) != ZeroEntry) {
			page += PageSize;
			continue;
		}
		const auto start = std::max(page, vaddr);
		auto stop = std::min(end, page + PageSize);
		while (stop < end && pages.Load(stop >> PageBits) == ZeroEntry) {
			stop = std::min(end, stop + PageSize);
		}
		runs.emplace_back(start, stop - start);
		page = (stop + PageMask) & ~PageMask;
	}
	return !runs.empty();
}

uint64_t BackingFileBlocks() {
	uint64_t guest  = 0;
	uint64_t direct = 0;
	return TryGetBackingFileBlocks(guest, direct) ? guest + direct : 0;
}

bool TryGetBackingFileBlocks(uint64_t& guest, uint64_t& direct) {
	guest  = 0;
	direct = 0;
#ifdef _WIN32
	return false;
#else
	const auto& state = State();
	if (!Shim::ViewEnabled() || state.guest_file < 0 || state.direct_file < 0) return false;
	struct stat guest_stat {};
	struct stat direct_stat {};
	if (::fstat(state.guest_file, &guest_stat) != 0 || ::fstat(state.direct_file, &direct_stat) != 0) return false;
	guest  = static_cast<uint64_t>(guest_stat.st_blocks);
	direct = static_cast<uint64_t>(direct_stat.st_blocks);
	return true;
#endif
}

bool IsBackingReadable(uint64_t vaddr, uint64_t size) {
	return Shim::IsBacked(vaddr, size);
}

bool IsBackingOrZeroReadable(uint64_t vaddr, uint64_t size) {
	return Shim::IsBackedOrZero(vaddr, size);
}

uint64_t BackingEpoch() noexcept {
	return g_backing_epoch.load(std::memory_order_acquire);
}

uint64_t ProtectionEpoch() noexcept {
	return g_protection_epoch.load(std::memory_order_acquire);
}

uint64_t GuestDiscardEpoch() noexcept {
	if (g_guest_discard_pending.load(std::memory_order_acquire) != 0) {
		return UINT64_MAX;
	}
	return g_guest_discard_epoch.load(std::memory_order_acquire);
}

uint64_t GuestUnaccountedDiscardEpoch() noexcept {
	if (g_guest_discard_pending.load(std::memory_order_acquire) != 0) {
		return UINT64_MAX;
	}
	return g_guest_unaccounted_discard_epoch.load(std::memory_order_acquire);
}

bool TryGetBackingAllocationCounters(uint64_t& guest_alloc_blocks, uint64_t& direct_blocks,
                                     uint64_t& guest_unaccounted_discard_epoch) {
	guest_alloc_blocks = 0;
	direct_blocks = 0;
	guest_unaccounted_discard_epoch = UINT64_MAX;
#ifdef _WIN32
	return false;
#else
	for (int attempt = 0; attempt < 2; ++attempt) {
		if (g_guest_discard_pending.load(std::memory_order_acquire) != 0) {
			return TryGetBackingFileBlocks(guest_alloc_blocks, direct_blocks);
		}
		const auto e1 = g_guest_unaccounted_discard_epoch.load(std::memory_order_acquire);
		const auto d1 = g_guest_discarded_blocks.load(std::memory_order_acquire);
		uint64_t raw_guest = 0;
		uint64_t raw_direct = 0;
		if (!TryGetBackingFileBlocks(raw_guest, raw_direct)) {
			return false;
		}
		const auto p2 = g_guest_discard_pending.load(std::memory_order_acquire);
		const auto e2 = g_guest_unaccounted_discard_epoch.load(std::memory_order_acquire);
		const auto d2 = g_guest_discarded_blocks.load(std::memory_order_acquire);
		if (p2 == 0 && e1 == e2 && d1 == d2) {
			guest_alloc_blocks = raw_guest + d1;
			direct_blocks = raw_direct;
			guest_unaccounted_discard_epoch = e1;
			return true;
		}
	}
	return TryGetBackingFileBlocks(guest_alloc_blocks, direct_blocks);
#endif
}

namespace {

BackingShare ScanBackingStamp(uint64_t vaddr, uint64_t size, bool stop_on_alias, uint64_t* stamp) {
	if (!ValidRange(vaddr, size) || !Shim::ViewEnabled()) return BackingShare::Unmapped;
	const auto& pages   = Pages();
	const auto& shares  = Shares();
	uint64_t    mixed   = 0xcbf29ce484222325ull;
	bool        aliased = false;
	for (auto page = vaddr >> PageBits; page <= (vaddr + size - 1u) >> PageBits; ++page) {
		const auto entry = pages.Load(page);
		if (entry == 0) return BackingShare::Unmapped;
		if (entry == PrivateEntry || entry == ZeroEntry) return BackingShare::Private;
		const auto word = shares.Load(entry);
		if ((word & ShareTable::CountMask) != 1u) {
			if (stop_on_alias) return BackingShare::Aliased;
			aliased = true;
		}
		mixed = (mixed ^ ((uint64_t {entry} << 32u) | word)) * 0x100000001b3ull;
	}
	if (stamp != nullptr) *stamp = mixed;
	return aliased ? BackingShare::Aliased : BackingShare::Sole;
}

}

BackingShare SoleBackingStamp(uint64_t vaddr, uint64_t size, uint64_t* stamp) {
	return ScanBackingStamp(vaddr, size, true, stamp);
}

bool HasUnaliasedBacking(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) return size == 0;
	if (!Shim::ViewEnabled()) return false;
	const auto& shares = Shares();
	return Pages().HasUnaliasedPages(vaddr >> PageBits, (vaddr + size - 1u) >> PageBits, [&](uint32_t entry) {
		return entry != PrivateEntry && entry != ZeroEntry && (shares.Load(entry) & ShareTable::CountMask) == 1u;
	});
}

BackingShare BackingStamp(uint64_t vaddr, uint64_t size, uint64_t* stamp) {
	return ScanBackingStamp(vaddr, size, false, stamp);
}

BackingShare CollectBackingAliases(uint64_t vaddr, uint64_t size,
                                   std::vector<std::pair<uint64_t, uint64_t>>& aliases,
                                   uint64_t* stamp, size_t max_aliases) {
	aliases.clear();
	if (!ValidRange(vaddr, size) || !Shim::ViewEnabled()) return BackingShare::Unmapped;
	GuestDeliveryLock lock(DirectMappingsMutex());
	const auto share = ScanBackingStamp(vaddr, size, false, stamp);
	if (share != BackingShare::Sole && share != BackingShare::Aliased) return share;
	if (share == BackingShare::Sole) {
		aliases.emplace_back(vaddr, size);
		return share;
	}
	const auto& mappings = DirectMappings();
	const uint64_t end = vaddr + size;
	uint64_t cursor = vaddr;
	std::vector<std::pair<uint64_t, uint64_t>> phys_pieces;
	auto it = std::lower_bound(mappings.begin(), mappings.end(), cursor,
	                           [](const DirectMapping& m, uint64_t addr) {
		                           return m.vaddr + m.bytes <= addr;
	                           });
	while (cursor < end) {
		if (it == mappings.end() || it->vaddr > cursor) {
			return BackingShare::Aliased;
		}
		const uint64_t piece_end = std::min(end, it->vaddr + it->bytes);
		phys_pieces.emplace_back(it->offset + (cursor - it->vaddr), it->offset + (piece_end - it->vaddr));
		cursor = piece_end;
		++it;
	}
	std::vector<std::pair<uint64_t, uint64_t>> raw;
	raw.emplace_back(vaddr, size);
	for (const auto& [phys_begin, phys_end]: phys_pieces) {
		CollectPhysicalOverlaps(mappings, phys_begin, phys_end, raw);
	}
	std::sort(raw.begin(), raw.end());
	std::vector<std::pair<uint64_t, uint64_t>> merged;
	merged.reserve(raw.size());
	for (const auto& [addr, len]: raw) {
		if (len == 0) continue;
		if (!merged.empty() && addr <= merged.back().first + merged.back().second) {
			const uint64_t cur_end = std::max(merged.back().first + merged.back().second, addr + len);
			merged.back().second = cur_end - merged.back().first;
		} else {
			merged.emplace_back(addr, len);
		}
	}
	if (merged.size() > max_aliases) return BackingShare::Aliased;
	aliases = std::move(merged);
	return BackingShare::Aliased;
}

bool BackingChangesSince(uint64_t epoch, std::vector<std::pair<uint64_t, uint64_t>>& changes) {
	GuestDeliveryLock lock(g_backing_changes_mutex);
	const auto current = g_backing_epoch.load(std::memory_order_relaxed);
	if (current - epoch > BackingChangeHistory) return false;
	for (auto change = epoch + 1; change <= current; ++change) {
		changes.push_back(g_backing_changes[change % BackingChangeHistory]);
	}
	return true;
}

bool IsFullyMapped(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) return size == 0;
	return Shim::IsBacked(vaddr, size) || MappedPrefix(vaddr, size) == size;
}

namespace {

#ifndef _WIN32
struct RememberedPrefix {
	uint64_t vaddr = 0;
	uint64_t size = 0;
	uint64_t prefix = 0;
	uint64_t probe_epoch = ~uint64_t {0};
	uint64_t backing_epoch = ~uint64_t {0};
};
#endif

}

uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) {
		Shim::Fail("KytyShim memory: attempted to access invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64 "\n", vaddr, size);
	}
#ifndef _WIN32
	thread_local std::unique_ptr<std::array<RememberedPrefix, 256>> remembered;
	const auto probe_epoch = g_probe_epoch.load(std::memory_order_seq_cst);
	const auto backing_epoch = g_backing_epoch.load(std::memory_order_acquire);
	if (!remembered) remembered = std::make_unique<std::array<RememberedPrefix, 256>>();
	auto& slot = (*remembered)[((vaddr >> PageBits) ^ (size * 0x9e3779b97f4a7c15ull >> 56u)) & 255u];
	const bool stable = (probe_epoch & 1u) == 0u;
	if (stable && slot.vaddr == vaddr && slot.size == size && slot.probe_epoch == probe_epoch &&
	    slot.backing_epoch == backing_epoch) return slot.prefix;
#endif
	if (Shim::IsBacked(vaddr, size)) return size;
	const auto clamped = MappedPrefix(vaddr, size);
#ifndef _WIN32
	if (stable && clamped != 0 && g_probe_epoch.load(std::memory_order_seq_cst) == probe_epoch &&
	    g_backing_epoch.load(std::memory_order_acquire) == backing_epoch) {
		slot = {vaddr, size, clamped, probe_epoch, backing_epoch};
	}
#endif
	if (clamped == size) return size;
	if (clamped == 0) {
		Shim::Fail("KytyShim memory: attempted to access invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64 "\n", vaddr, size);
	}
	if (FirstClamp(vaddr, size, clamped)) std::fprintf(stderr, "KytyShim memory: clamped buffer range addr=0x%016" PRIx64 " size=0x%016" PRIx64 " to 0x%016" PRIx64 "\n", vaddr, size, clamped);
	return clamped;
}

uint64_t ClampRangeSizeOrZero(uint64_t vaddr, uint64_t size) {
	if (!ValidRange(vaddr, size)) return 0;
	if (Shim::IsBacked(vaddr, size)) return size;
#ifndef _WIN32
	thread_local std::unique_ptr<std::array<RememberedPrefix, 256>> remembered;
	const auto probe_epoch = g_probe_epoch.load(std::memory_order_seq_cst);
	const auto backing_epoch = g_backing_epoch.load(std::memory_order_acquire);
	if (!remembered) remembered = std::make_unique<std::array<RememberedPrefix, 256>>();
	auto& slot = (*remembered)[((vaddr >> PageBits) ^ (size * 0x9e3779b97f4a7c15ull >> 56u)) & 255u];
	const bool stable = (probe_epoch & 1u) == 0u;
	if (stable && slot.vaddr == vaddr && slot.size == size && slot.probe_epoch == probe_epoch &&
	    slot.backing_epoch == backing_epoch) return slot.prefix;
#endif
	const auto clamped = MappedPrefix(vaddr, size);
#ifndef _WIN32
	if (stable && clamped != 0 && g_probe_epoch.load(std::memory_order_seq_cst) == probe_epoch &&
	    g_backing_epoch.load(std::memory_order_acquire) == backing_epoch) {
		slot = {vaddr, size, clamped, probe_epoch, backing_epoch};
	}
#endif
	if (clamped == 0) {
		Common::HackNotice::Report("V# outside guest memory bound as a null buffer", "ClampRangeSizeOrZero", 0, 0);
	}
	return clamped;
}

template <bool CopyPrivate>
static bool CopySparse(uint64_t vaddr, void* data, uint64_t size) {
	if (TryReadBacking(vaddr, data, size)) return true;
	if (data == nullptr || !Shim::InGuestSpace(vaddr, size)) return false;
	if constexpr (!CopyPrivate) {
		if (Shim::OverlapsPrivate(vaddr, size)) return false;
	}
	auto* destination = static_cast<uint8_t*>(data);
	ForEachRun(
	    vaddr, size,
	    [&](uint64_t offset, uint64_t start, uint64_t bytes) { CopyFromView(destination + (start - vaddr), offset, bytes); },
	    [&](uint64_t start, uint64_t bytes) {
		    if constexpr (CopyPrivate) {
			    CopyGuestPages(start, destination + (start - vaddr), bytes);
		    } else {
			    std::memset(destination + (start - vaddr), 0, bytes);
		    }
	    });
	return true;
}

bool TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size) {
	return CopySparse<false>(vaddr, data, size);
}

bool CopySparseMemory(uint64_t vaddr, void* data, uint64_t size) {
	return CopySparse<true>(vaddr, data, size);
}

#ifdef _WIN32
namespace {

void RequireFramedGuest() {
	if (RedZoneGate::Open()) return;
	EXIT("KytyShim: Kyty tracks guest writes by page protection and cannot run without it. On Windows a fault on a guest thread overwrites the values a leaf function keeps below RSP, which corrupts guest memory without a trace. Convert the title again with --frame-red-zone, or set APS5_ALLOW_UNFRAMED_FAULTS=1 to take the faults anyway\n");
}

}
#endif

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) {
	if (!ValidRange(vaddr, size)) return false;
	const auto protection = HostProtection(mode);
	const bool writable = (protection & PROT_WRITE) != 0;
#ifdef _WIN32
	const DWORD host_protection = protection == PROT_NONE                               ? PAGE_NOACCESS
	                              : (protection & PROT_EXEC) != 0 && writable             ? PAGE_EXECUTE_READWRITE
	                              : (protection & PROT_EXEC) != 0 && (protection & PROT_READ) != 0 ? PAGE_EXECUTE_READ
	                              : (protection & PROT_EXEC) != 0                         ? PAGE_EXECUTE
	                              : writable                                              ? PAGE_READWRITE
	                                                                                      : PAGE_READONLY;
	const DWORD held_protection = (protection & PROT_EXEC) != 0 ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
	if (!writable) RequireFramedGuest();
	if (!writable) GuestArena::GuestArenaNoteHostProtection_nid_no_patch(vaddr, size, false);
	const auto& mapped_pages = Pages();
	const auto host_first = vaddr & ~uint64_t {0xfff};
	const auto host_end = (vaddr + size + 0xfff) & ~uint64_t {0xfff};
	std::array<HostRange, 8> held_inline {};
	size_t held_count = 0;
	std::vector<HostRange> held_overflow;
	std::optional<HostWriteHoldSharedGuard> holds;
	if (!writable) {
		const uint64_t hold_mask = HostWriteHoldMask(host_first, host_end);
		if (hold_mask != 0) {
			holds.emplace(hold_mask);
			for (uint64_t rem = hold_mask; rem != 0; rem &= rem - 1u) {
				const auto shard_idx = static_cast<std::size_t>(std::countr_zero(rem));
				auto& shard_holds = g_host_write_hold_shards[shard_idx].holds;
				if (shard_holds.empty()) continue;
				for (auto& hold : shard_holds) {
					if (hold.pages.first >= host_end || hold.pages.end <= host_first) continue;
					hold.overridden.store(true, std::memory_order_relaxed);
					const uint64_t overlap_mask = hold_mask & HostWriteHoldMask(hold.pages.first, hold.pages.end);
					if (shard_idx != static_cast<std::size_t>(std::countr_zero(overlap_mask))) continue;
					if (!held_overflow.empty()) {
						held_overflow.push_back(hold.pages);
					} else if (held_count < held_inline.size()) {
						held_inline[held_count++] = hold.pages;
					} else {
						held_overflow.assign(held_inline.begin(), held_inline.end());
						held_overflow.push_back(hold.pages);
					}
				}
			}
			if (!held_overflow.empty()) {
				std::sort(held_overflow.begin(), held_overflow.end(), [](const HostRange& left, const HostRange& right) { return left.first < right.first; });
			} else if (held_count > 1) {
				std::sort(held_inline.begin(), held_inline.begin() + static_cast<std::ptrdiff_t>(held_count), [](const HostRange& left, const HostRange& right) { return left.first < right.first; });
			}
		}
	}
	const std::span<const HostRange> held = held_overflow.empty()
	                                            ? std::span<const HostRange>(held_inline.data(), held_count)
	                                            : std::span<const HostRange>(held_overflow);
	const auto protect_run = [](uint64_t start, uint64_t stop, DWORD run_protection) {
		DWORD previous = 0;
		if (VirtualProtect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(start)), stop - start, run_protection, &previous) != 0) return true;
		for (auto cursor = start; cursor < stop;) {
			MEMORY_BASIC_INFORMATION memory {};
			if (VirtualQuery(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cursor)), &memory, sizeof(memory)) != sizeof(memory)) return false;
			const auto region_end = std::min<uint64_t>(stop, reinterpret_cast<std::uintptr_t>(memory.BaseAddress) + memory.RegionSize);
			const bool read_only_view = memory.Type == MEM_MAPPED && (memory.AllocationProtect == PAGE_READONLY || memory.AllocationProtect == PAGE_EXECUTE_READ);
			const DWORD view_protection = !read_only_view ? run_protection
			                              : run_protection == PAGE_READWRITE ? PAGE_READONLY
			                              : run_protection == PAGE_EXECUTE_READWRITE ? PAGE_EXECUTE_READ
			                                                                        : run_protection;
			if (memory.State == MEM_COMMIT && VirtualProtect(reinterpret_cast<void*>(static_cast<std::uintptr_t>(cursor)), region_end - cursor, view_protection, &previous) == 0) return false;
			cursor = region_end;
		}
		return true;
	};
	if (held.empty() && host_first < host_end && (host_first >> PageBits) == ((host_end - 1u) >> PageBits)) {
		if (mapped_pages.Load(host_first >> PageBits) != 0 && !protect_run(host_first, host_end, host_protection)) return false;
	} else {
		for (auto start = host_first; start < host_end;) {
			const bool mapped = mapped_pages.Load(start >> PageBits) != 0;
			auto stop = std::min(host_end, (start | PageMask) + 1u);
			while (stop < host_end && (mapped_pages.Load(stop >> PageBits) != 0) == mapped) {
				stop = std::min(host_end, stop + PageSize);
			}
			if (mapped) {
				auto cursor = start;
				for (const auto& range : held) {
					if (cursor >= stop) break;
					if (range.end <= cursor || range.first >= stop) continue;
					if (range.first > cursor && !protect_run(cursor, range.first, host_protection)) return false;
					const auto held_end = std::min(stop, range.end);
					if (!protect_run(std::max(cursor, range.first), held_end, held_protection)) return false;
					cursor = held_end;
				}
				if (cursor < stop && !protect_run(cursor, stop, host_protection)) return false;
			}
			start = stop;
		}
	}
	if (writable) GuestArena::GuestArenaNoteHostProtection_nid_no_patch(vaddr, size, true);
	return true;
#else
	if (!writable) GuestArena::GuestArenaNoteHostProtection_nid_no_patch(vaddr, size, false);
	const auto first = vaddr & ~uint64_t {0xfff};
	const auto end = (vaddr + size + 0xfff) & ~uint64_t {0xfff};
	std::vector<KeptRange> kept;
#if defined(__linux__)
	GuestThreadStackMappings_nid_no_patch(first, end, &KeepThreadStack, &kept);
#endif
	std::optional<HostWriteHoldSharedGuard> holds;
	if (!writable) {
		const uint64_t hold_mask = HostWriteHoldMask(first, end);
		if (hold_mask != 0) {
			holds.emplace(hold_mask);
			for (uint64_t rem = hold_mask; rem != 0; rem &= rem - 1u) {
				const auto shard_idx = static_cast<std::size_t>(std::countr_zero(rem));
				auto& shard_holds = g_host_write_hold_shards[shard_idx].holds;
				if (shard_holds.empty()) continue;
				for (auto& hold : shard_holds) {
					if (hold.pages.first >= end || hold.pages.end <= first) continue;
					hold.overridden.store(true, std::memory_order_relaxed);
					const uint64_t overlap_mask = hold_mask & HostWriteHoldMask(hold.pages.first, hold.pages.end);
					if (shard_idx != static_cast<std::size_t>(std::countr_zero(overlap_mask))) continue;
					kept.push_back({hold.pages, PageKeep::Writable});
				}
			}
		}
	}
	const auto& pages = Pages();
	for (auto start = first; start < end;) {
		const bool mapped = pages.Load(start >> PageBits) != 0;
		auto stop = std::min(end, (start | PageMask) + 1u);
		while (stop < end && (pages.Load(stop >> PageBits) != 0) == mapped) {
			stop = std::min(end, stop + PageSize);
		}
		if (mapped && !ProtectHostPages(start, stop, protection, kept)) return false;
		start = stop;
	}
	if (writable) GuestArena::GuestArenaNoteHostProtection_nid_no_patch(vaddr, size, true);
	return true;
#endif
}

bool IsGuestExecutable(uint64_t vaddr) {
	return Pages().Executable(vaddr);
}

uint64_t WaitForTransientUnmap(uint64_t) noexcept {
	return 0;
}

bool RetryTransientUnmapFault(uint64_t, uint64_t) noexcept {
	return false;
}

uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size, Common::VirtualMemory::Mode mode, const char* name, bool fixed) {
	constexpr int GuestMapFixed = 0x10;
	if (size == 0 || size > UINT64_MAX - PageMask || name == nullptr || (fixed && (search_addr == 0 || (search_addr & PageMask) != 0))) return 0;
	void* address = reinterpret_cast<void*>(static_cast<std::uintptr_t>(search_addr));
	try {
		if (DoMapAnon_nid_no_patch(&address, (size + PageMask) & ~PageMask, GuestProtectionBits(mode), fixed ? GuestMapFixed : 0, PageSize, fixed) != 0) return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "KytyShim memory: runtime memory \"%s\" of 0x%" PRIx64 " bytes not mapped: %s\n", name, size, error.what());
		return 0;
	}
	return reinterpret_cast<std::uintptr_t>(address);
}

bool FreeGuestMemory(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - PageMask) return false;
	try {
		return DoMunmap_nid_no_patch(reinterpret_cast<void*>(static_cast<std::uintptr_t>(vaddr)), (size + PageMask) & ~PageMask) == 0;
	} catch (const std::exception& error) {
		Shim::Fail("KytyShim memory: freeing runtime memory 0x%016" PRIx64 "+0x%" PRIx64 " failed: %s\n", vaddr, size, error.what());
	}
}


}
