#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#include "kernel/memory.h"
#include "prx/libSceAgcDriver/KytyShim/src/MemoryShim.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include <windows.h>
#endif

namespace {

using Libs::Graphics::CpuWriteConsumer;
using Libs::Graphics::DirtySource;
using Libs::Graphics::MemoryTracker;
using Libs::Graphics::PageManager;
using Libs::Graphics::RegionBits;
using Libs::Graphics::RegionManager;
using Libs::Graphics::SpinLockClass;
using Libs::Graphics::TRACKER_PAGE_SIZE;
using Libs::Graphics::TRACKER_REGION_SIZE;
using Libs::Graphics::TrackingSpinLock;
using namespace std::chrono_literals;

constexpr uint64_t RegionBase = uint64_t {1} << 32u;
constexpr uint64_t Block      = 64 * 1024;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_write_fault_tracking: FAILED %s\n", what);
	g_failures++;
}

void Check(bool condition, const char* where, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_write_fault_tracking: FAILED %s: %s\n", where, what);
	g_failures++;
}

#ifdef _WIN32
void ClampReadsCurrentHostProtection() {
	namespace Memory = Libs::LibKernel::Memory;
	constexpr auto Half = Block / 2;
	auto* guest = static_cast<uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(Block, Block));
	if (guest == nullptr) {
		Check(false, "clamp", "could not reserve a range in the guest arena");
		return;
	}
	GuestArena::GuestArenaCommit_nid_postfix(guest, Block, PAGE_READWRITE, Block);
	const auto address = reinterpret_cast<uintptr_t>(guest);
	const auto epoch = Memory::BackingEpoch();
	Check(!Memory::IsBackingReadable(address, Block), "clamp", "fixture must have no recorded backing");
	for (int i = 0; i < 4; ++i) {
		Check(Memory::ClampRangeSize(address, Block) == Block, "clamp", "readable range was shortened");
	}
	DWORD previous = 0;
	if (VirtualProtect(guest + Half, Half, PAGE_NOACCESS, &previous) != 0) {
		for (int i = 0; i < 4; ++i) {
			Check(Memory::ClampRangeSize(address, Block) == Half, "clamp", "cached a stale host protection");
		}
		DWORD ignored = 0;
		Check(VirtualProtect(guest + Half, Half, previous, &ignored) != 0, "clamp", "could not restore guest protection");
		Check(Memory::ClampRangeSize(address, Block) == Block, "clamp", "restored range was shortened");
	} else {
		Check(false, "clamp", "could not protect the second half of the range");
	}
	Check(Memory::BackingEpoch() == epoch, "clamp", "host protection unexpectedly changed recorded backing");
	GuestArena::GuestArenaReset_nid_postfix(guest, Block);
	GuestArena::GuestArenaRelease_nid_postfix(guest, Block);
}

void CoalescedHostProtectionSpansMultiplePages() {
	namespace Memory = Libs::LibKernel::Memory;
	using Mode = Common::VirtualMemory::Mode;
	constexpr uint64_t HostPage = 0x4000;
	const auto check_protect = [&](uint64_t addr, uint64_t bytes, DWORD expected_protect, const char* label) {
		for (uint64_t offset = 0; offset < bytes; offset += HostPage) {
			MEMORY_BASIC_INFORMATION mbi {};
			const auto queried = VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(addr + offset)), &mbi,
			                                  sizeof(mbi));
			Check(queried == sizeof(mbi) && mbi.State == MEM_COMMIT && (mbi.Protect & 0xffu) == expected_protect,
			      "coalesce", label);
		}
	};

	const auto single = Memory::AllocateRuntimeMemory(0, Block, Mode::ReadWrite, "coalesce-single");
	Check(single != 0, "coalesce", "could not allocate contiguous test block");
	if (single != 0) {
		Check(Memory::ProtectGuestHostMemory(single, Block, Mode::Read), "coalesce", "single Read protect failed");
		check_protect(single, Block, PAGE_READONLY, "single block did not become PAGE_READONLY");
		Check(Memory::ProtectGuestHostMemory(single, Block, Mode::NoAccess), "coalesce",
		      "single NoAccess protect failed");
		check_protect(single, Block, PAGE_NOACCESS, "single block did not become PAGE_NOACCESS");
		Check(Memory::ProtectGuestHostMemory(single, Block, Mode::ReadWrite), "coalesce",
		      "single ReadWrite protect failed");
		check_protect(single, Block, PAGE_READWRITE, "single block did not restore PAGE_READWRITE");
		Check(Memory::FreeGuestMemory(single, Block), "coalesce", "could not free contiguous block");
	}

	const auto probe = Memory::AllocateRuntimeMemory(0, 4 * Block, Mode::ReadWrite, "coalesce-probe");
	if (probe != 0 && Memory::FreeGuestMemory(probe, 4 * Block)) {
		const auto a = Memory::AllocateRuntimeMemory(probe, Block, Mode::ReadWrite, "coalesce-a", true);
		const auto b = Memory::AllocateRuntimeMemory(probe + Block, Block, Mode::ReadWrite, "coalesce-b", true);
		const auto c = Memory::AllocateRuntimeMemory(probe + 3 * Block, Block, Mode::ReadWrite, "coalesce-c", true);
		if (a == probe && b == probe + Block && c == probe + 3 * Block) {
			MEMORY_BASIC_INFORMATION hole_before {};
			const auto queried_hole =
			    VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(probe + 2 * Block)), &hole_before,
			                 sizeof(hole_before));
			Check(queried_hole == sizeof(hole_before), "coalesce", "could not query unmapped gap");
			Check(Memory::ProtectGuestHostMemory(probe, 4 * Block, Mode::Read), "coalesce",
			      "cross-range Read protect failed");
			check_protect(a, Block, PAGE_READONLY, "first adjacent range did not become PAGE_READONLY");
			check_protect(b, Block, PAGE_READONLY, "second adjacent range did not become PAGE_READONLY");
			check_protect(c, Block, PAGE_READONLY, "trailing range after hole did not become PAGE_READONLY");
			MEMORY_BASIC_INFORMATION hole_after {};
			Check(VirtualQuery(reinterpret_cast<const void*>(static_cast<uintptr_t>(probe + 2 * Block)), &hole_after,
			                   sizeof(hole_after)) == sizeof(hole_after) &&
			          hole_after.State == hole_before.State && hole_after.Protect == hole_before.Protect,
			      "coalesce", "protect modified the unmapped hole");
			Check(Memory::ProtectGuestHostMemory(probe, 4 * Block, Mode::ReadWrite), "coalesce",
			      "cross-range ReadWrite protect failed");
			check_protect(a, Block, PAGE_READWRITE, "first adjacent range did not restore PAGE_READWRITE");
			check_protect(b, Block, PAGE_READWRITE, "second adjacent range did not restore PAGE_READWRITE");
			check_protect(c, Block, PAGE_READWRITE, "trailing range after hole did not restore PAGE_READWRITE");
		}
		if (a != 0) Check(Memory::FreeGuestMemory(a, Block), "coalesce", "could not free range a");
		if (b != 0) Check(Memory::FreeGuestMemory(b, Block), "coalesce", "could not free range b");
		if (c != 0) Check(Memory::FreeGuestMemory(c, Block), "coalesce", "could not free range c");
	} else if (probe != 0) {
		Check(Memory::FreeGuestMemory(probe, 4 * Block), "coalesce", "could not release probe block");
	}
}

int g_holdPreparations = 0;

bool CountHoldPreparation(uintptr_t, size_t) {
	++g_holdPreparations;
	return true;
}

DWORD ReadThroughPipe(void* destination, uint64_t value) {
	HANDLE read_end  = nullptr;
	HANDLE write_end = nullptr;
	if (CreatePipe(&read_end, &write_end, nullptr, 0) == 0) return GetLastError();
	DWORD moved = 0;
	DWORD error = WriteFile(write_end, &value, sizeof(value), &moved, nullptr) != 0 && moved == sizeof(value) ? ERROR_SUCCESS : GetLastError();
	if (error == ERROR_SUCCESS) {
		error = ReadFile(read_end, destination, sizeof(value), &moved, nullptr) != 0 && moved == sizeof(value) ? ERROR_SUCCESS : GetLastError();
	}
	CloseHandle(read_end);
	CloseHandle(write_end);
	return error;
}

void HostWriteHoldKeepsKernelWritesLanding() {
	namespace Memory = Libs::LibKernel::Memory;
	using Mode = Common::VirtualMemory::Mode;
	constexpr uint64_t Page  = 0x4000;
	constexpr uint64_t Value = 0x0123456789abcdefull;
	const auto address = Memory::AllocateRuntimeMemory(0, 2 * Page, Mode::ReadWrite, "host-write-hold");
	if (address == 0) {
		Check(false, "hold", "could not allocate the test range");
		return;
	}
	auto* bytes = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(address));
	Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::Read), "hold", "Read protect failed");
	Check(ReadThroughPipe(bytes + 8, Value) != ERROR_SUCCESS, "hold", "a kernel write landed in a read-only range without a hold");
	Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::ReadWrite), "hold", "ReadWrite protect failed");

	GuestArena::GuestArenaSetHostWriteHold_nid_no_patch(&Memory::Shim::HoldHostWrite, &Memory::Shim::ReleaseHostWrite);
	GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(&CountHoldPreparation);
	{
		const GuestArena::HostWrite untouched(bytes + 8, sizeof(Value));
	}
	Check(g_holdPreparations == 0, "hold", "a hold nothing overrode prepared the range again at close");
	{
		const GuestArena::HostWrite destination(bytes + 8, sizeof(Value));
		Check(destination.Open(), "hold", "the host write did not open");
		Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::Read), "hold", "Read protect under a hold failed");
		Check(ReadThroughPipe(bytes + 8, Value) == ERROR_SUCCESS, "hold", "a kernel write into an open host write failed");
		Check(ReadThroughPipe(bytes + 0x1000, Value) != ERROR_SUCCESS, "hold", "the protection skipped the next host page outside the hold");
		Check(ReadThroughPipe(bytes + Page, Value) != ERROR_SUCCESS, "hold", "the protection skipped pages outside the hold");
	}
	Check(g_holdPreparations == 1, "hold", "an overridden hold did not prepare the range again at close");
	uint64_t back = 0;
	std::memcpy(&back, bytes + 8, sizeof(back));
	Check(back == Value, "hold", "the kernel write did not land");
	Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::Read), "hold", "Read protect after the hold failed");
	Check(ReadThroughPipe(bytes + 8, Value) != ERROR_SUCCESS, "hold", "the protection did not apply after the hold closed");
	Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::ReadWrite), "hold", "ReadWrite protect before the nested holds failed");
	{
		const GuestArena::HostWrite outer(bytes, Page);
		{
			const GuestArena::HostWrite inner(bytes + 8, sizeof(Value));
			Check(outer.Open() && inner.Open(), "hold", "the nested host writes did not open");
		}
		Check(Memory::ProtectGuestHostMemory(address, Page, Mode::Read), "hold", "Read protect under the outer hold failed");
		Check(ReadThroughPipe(bytes + 8, Value) == ERROR_SUCCESS, "hold", "closing the inner hold dropped the outer one");
	}
	Check(Memory::ProtectGuestHostMemory(address, Page, Mode::Read), "hold", "Read protect after the nested holds failed");
	Check(ReadThroughPipe(bytes + 8, Value) != ERROR_SUCCESS, "hold", "the protection did not apply after the nested holds closed");
	GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(nullptr);
	GuestArena::GuestArenaSetHostWriteHold_nid_no_patch(nullptr, nullptr);
	Check(Memory::ProtectGuestHostMemory(address, 2 * Page, Mode::ReadWrite), "hold", "ReadWrite restore failed");
	Check(Memory::FreeGuestMemory(address, 2 * Page), "hold", "could not free the test range");
}

void HostWriteHoldMultiStripeOverrideSurvivesOverlap() {
	namespace Memory = Libs::LibKernel::Memory;
	using Mode = Common::VirtualMemory::Mode;
	constexpr uint64_t Page      = 0x4000;
	constexpr uint64_t LargeSpan = 4 * 1024 * 1024;
	constexpr uint64_t TotalSize = LargeSpan + 2 * Block;
	constexpr uint64_t Value     = 0xfedcba9876543210ull;
	const auto address = Memory::AllocateRuntimeMemory(0, TotalSize, Mode::ReadWrite, "host-write-hold-overlap");
	if (address == 0) {
		Check(false, "hold-overlap", "could not allocate the multi-stripe test range");
		return;
	}
	const uint64_t boundary = (address + Block) & ~(Block - 1u);
	const uint64_t span_start = boundary - Page;
	const uint64_t span_size  = 2 * Page;
	Memory::Shim::HoldHostWrite(static_cast<std::uintptr_t>(span_start), static_cast<std::size_t>(span_size));
	Check(Memory::ProtectGuestHostMemory(span_start, Page, Mode::Read), "hold-overlap",
	      "partial-stripe Read protect failed");
	Memory::Shim::HoldHostWrite(static_cast<std::uintptr_t>(span_start), static_cast<std::size_t>(span_size));
	Check(Memory::Shim::ReleaseHostWrite(static_cast<std::uintptr_t>(span_start), static_cast<std::size_t>(span_size)),
	      "hold-overlap", "first release lost overridden status when an identical later hold existed");
	Check(!Memory::Shim::ReleaseHostWrite(static_cast<std::uintptr_t>(span_start), static_cast<std::size_t>(span_size)),
	      "hold-overlap", "second release unexpectedly reported overridden");
	Check(Memory::ProtectGuestHostMemory(address, TotalSize, Mode::ReadWrite), "hold-overlap",
	      "ReadWrite restore after overlap failed");

	auto* bytes = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(address));
	Memory::Shim::HoldHostWrite(static_cast<std::uintptr_t>(address), static_cast<std::size_t>(LargeSpan));
	Check(Memory::ProtectGuestHostMemory(address, LargeSpan + Page, Mode::Read), "hold-overlap",
	      "Read protect over 4 MiB hold failed");
	Check(ReadThroughPipe(bytes + 8, Value) == ERROR_SUCCESS, "hold-overlap",
	      "kernel write failed at start of 4 MiB hold");
	Check(ReadThroughPipe(bytes + LargeSpan / 2 + 8, Value) == ERROR_SUCCESS, "hold-overlap",
	      "kernel write failed in middle of 4 MiB hold");
	Check(ReadThroughPipe(bytes + LargeSpan - 16, Value) == ERROR_SUCCESS, "hold-overlap",
	      "kernel write failed at end of 4 MiB hold");
	Check(ReadThroughPipe(bytes + LargeSpan + 8, Value) != ERROR_SUCCESS, "hold-overlap",
	      "protection skipped page immediately after 4 MiB hold");
	Check(Memory::Shim::ReleaseHostWrite(static_cast<std::uintptr_t>(address), static_cast<std::size_t>(LargeSpan)),
	      "hold-overlap", "4 MiB hold did not report overridden on release");
	Check(Memory::ProtectGuestHostMemory(address, TotalSize, Mode::ReadWrite), "hold-overlap",
	      "ReadWrite restore after 4 MiB hold failed");
	Check(Memory::FreeGuestMemory(address, TotalSize), "hold-overlap", "could not free the multi-stripe test range");
}
#endif

void UncontendedLockCountsNothing() {
	(void)TrackingSpinLock::TakeContention(SpinLockClass::Tracker);
	TrackingSpinLock lock {SpinLockClass::Tracker};
	for (int i = 0; i < 1000; i++) {
		std::scoped_lock guard(lock);
	}
	Check(TrackingSpinLock::TakeContention(SpinLockClass::Tracker).waits == 0, "uncontended: a wait was counted");
}

void ContentionIsCountedPerFamily() {
	for (const auto kind: {SpinLockClass::Other, SpinLockClass::Tracker, SpinLockClass::Pages, SpinLockClass::Textures}) {
		(void)TrackingSpinLock::TakeContention(kind);
	}
	TrackingSpinLock  lock {SpinLockClass::Pages};
	std::atomic<bool> waiting {false};
	lock.lock();
	std::thread other([&] {
		waiting.store(true, std::memory_order_release);
		std::scoped_lock guard(lock);
	});
	while (!waiting.load(std::memory_order_acquire)) {
		std::this_thread::yield();
	}
	std::this_thread::sleep_for(20ms);
	lock.unlock();
	other.join();
	const auto pages = TrackingSpinLock::TakeContention(SpinLockClass::Pages);
	Check(pages.waits == 1, "contended: the wait was not counted once");
	Check(pages.ns >= 10'000'000, "contended: the waiting time is too short");
	Check(TrackingSpinLock::TakeContention(SpinLockClass::Tracker).waits == 0, "contended: counted on another family");
	Check(TrackingSpinLock::TakeContention(SpinLockClass::Textures).waits == 0, "contended: counted on the texture cache");
	Check(TrackingSpinLock::TakeContention(SpinLockClass::Pages).waits == 0, "contended: not reset when taken");
}

void DirtyPagesNeedNoLockedWork(RegionManager& region) {
	bool gpu = true;
	Check(region.WriteFaultFindsOpen(0, Block, false, TRACKER_PAGE_SIZE, &gpu), "fresh region: a written page is not open");
	Check(!gpu, "fresh region: a block reports a GPU page");
	Check(region.WriteFaultFindsOpen(5 * TRACKER_PAGE_SIZE, Block, true, TRACKER_PAGE_SIZE, &gpu), "fresh region: a written block is not open");
	Check(region.IsModifiedUnlocked<DirtySource::Cpu>(0, Block), "fresh region: the unlocked probe misses CPU writes");
	Check(!region.IsModifiedUnlocked<DirtySource::Gpu>(0, Block), "fresh region: the unlocked probe sees GPU writes");
	std::scoped_lock guard(region.lock);
	const auto       page = region.FaultWrite(0, Block, false, TRACKER_PAGE_SIZE);
	Check(page.done && !page.tracked && page.opened == 0, "fresh region: a page fault did not finish on the page");
	const auto block = region.FaultWrite(Block, Block, true, TRACKER_PAGE_SIZE);
	Check(block.done && block.opened == 0, "fresh region: a block fault opened written pages again");
}

void ConcurrentFaultsOnOpenPagesTakeNoLock(RegionManager& region) {
	constexpr int      Threads = 10;
	constexpr int      Faults  = 20000;
	std::atomic<int>   locked {0};
	std::atomic<bool>  wrong {false};
	std::vector<std::thread> threads;
	(void)TrackingSpinLock::TakeContention(SpinLockClass::Tracker);
	for (int t = 0; t < Threads; t++) {
		threads.emplace_back([&, t] {
			for (int i = 0; i < Faults; i++) {
				const auto offset = (static_cast<uint64_t>(t) * 16 + static_cast<uint64_t>(i % 16)) * TRACKER_PAGE_SIZE;
				bool       gpu    = false;
				if (region.WriteFaultFindsOpen(offset, Block, (i & 1) != 0, TRACKER_PAGE_SIZE, &gpu)) {
					region.NoteCpuWriteOnOpenPage(offset, Block, (i & 1) != 0, TRACKER_PAGE_SIZE);
					continue;
				}
				locked.fetch_add(1, std::memory_order_relaxed);
				std::scoped_lock guard(region.lock);
				if (!region.FaultWrite(offset, Block, (i & 1) != 0, TRACKER_PAGE_SIZE).done) {
					wrong.store(true, std::memory_order_relaxed);
				}
			}
		});
	}
	for (auto& thread: threads) {
		thread.join();
	}
	Check(locked.load() == 0, "concurrent: a fault on an open page took the lock");
	Check(!wrong.load(), "concurrent: a fault did not finish");
	Check(TrackingSpinLock::TakeContention(SpinLockClass::Tracker).waits == 0, "concurrent: the region lock was contended");
}

void OpenPageFaultStillSignalsTheWrite(PageManager& pages) {
	MemoryTracker  tracker(pages);
	const uint64_t vaddr = RegionBase + 64 * TRACKER_REGION_SIZE + 3 * TRACKER_PAGE_SIZE;
	const uint64_t index = vaddr / TRACKER_REGION_SIZE;
	tracker.ConsumeCpuWrites(CpuWriteConsumer::IndirectWriteTables, vaddr, TRACKER_PAGE_SIZE, [](uint64_t, uint64_t) {});
	Check(tracker.IsRegionCpuModified(vaddr, TRACKER_PAGE_SIZE), "signal: a fresh region is not written by the CPU");
	const auto region = tracker.RegionCpuDirtyEpoch(index);
	const auto global = RegionManager::CpuDirtyEpoch();
	bool       gpu    = true;
	Check(tracker.WriteFaultFindsOpen(vaddr, Block, false, TRACKER_PAGE_SIZE, &gpu), "signal: the open page took the lock");
	Check(tracker.RegionCpuDirtyEpoch(index) > region, "signal: the region CPU write epoch did not move");
	Check(RegionManager::CpuDirtyEpoch() > global, "signal: the global CPU write epoch did not move");

	size_t     deferred = 0;
	const auto consumed = [&](CpuWriteConsumer consumer, uint64_t address, uint64_t size) {
		uint64_t bytes = 0;
		tracker.ConsumeCpuWrites(consumer, address, size, [&](uint64_t, uint64_t run) { bytes += run; });
		return bytes;
	};
	const auto upload = [&](uint64_t address, uint64_t size) {
		const MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRange(address, size, false, [](uint64_t, uint64_t) noexcept {},
		                           [&]() noexcept { deferred += MemoryTracker::DeferredProtects().size(); });
	};
	const struct {
		uint64_t    address;
		uint64_t    size;
		bool        open_block;
		const char* what;
	} cases[] = {
	    {vaddr, TRACKER_PAGE_SIZE, false, "signal (page)"},
	    {(vaddr / Block + 1) * Block, Block, true, "signal (block)"},
	};
	for (const auto& test: cases) {
		const auto fault = test.address + (test.open_block ? 5 * TRACKER_PAGE_SIZE : 0);
		for (const auto consumer: {CpuWriteConsumer::BufferTables, CpuWriteConsumer::IndirectWriteTables}) {
			Check(consumed(consumer, test.address, test.size) == test.size, test.what, "a table did not see its open pages");
		}
		Check(tracker.WriteFaultFindsOpen(fault, Block, test.open_block, TRACKER_PAGE_SIZE, &gpu), test.what,
		      "the pages read by the tables took the lock");
		upload(test.address, test.size);
		Check(!tracker.IsRegionCpuModified(test.address, test.size), test.what, "the upload left the pages written");
		Check(deferred != 0, test.what, "the upload did not protect the pages");
		deferred = 0;
		Check(consumed(CpuWriteConsumer::BufferTables, test.address, test.size) == test.size, test.what,
		      "the descriptor tables missed a write served without the lock");
		Check(consumed(CpuWriteConsumer::IndirectWriteTables, test.address, test.size) == test.size, test.what,
		      "the indirect write tables missed a write served without the lock");
		Check(consumed(CpuWriteConsumer::BufferTables, test.address, test.size) == 0, test.what,
		      "the descriptor tables saw one write twice");
		tracker.MarkRegionAsCpuModified(test.address, test.size);
	}
}

void OpenPageFaultCountsForBusyPages(PageManager& pages) {
	MemoryTracker  tracker(pages);
	const uint64_t vaddr = RegionBase + 65 * TRACKER_REGION_SIZE + 7 * TRACKER_PAGE_SIZE;
	const auto sync = [&](uint32_t device_sync) {
		const MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRange(vaddr, TRACKER_PAGE_SIZE, false, [](uint64_t, uint64_t) noexcept {}, []() noexcept {},
		                           device_sync);
	};
	sync(1);
	Check(!tracker.IsRegionCpuModified(vaddr, TRACKER_PAGE_SIZE), "busy: the first upload kept the page");
	for (uint32_t device_sync = 2; device_sync <= 3; device_sync++) {
		Check(tracker.FaultWrite(vaddr, Block, false, TRACKER_PAGE_SIZE).done, "busy: a fault on a protected page did not finish");
		sync(device_sync);
		Check(!tracker.IsRegionCpuModified(vaddr, TRACKER_PAGE_SIZE), "busy: a page written twice was kept");
	}
	tracker.MarkRegionAsCpuModified(vaddr, TRACKER_PAGE_SIZE);
	(void)tracker.TakeKeptPages();
	bool gpu = true;
	Check(tracker.WriteFaultFindsOpen(vaddr, Block, false, TRACKER_PAGE_SIZE, &gpu), "busy: the open page took the lock");
	sync(4);
	Check(tracker.IsRegionCpuModified(vaddr, TRACKER_PAGE_SIZE), "busy: a fault served without the lock was not counted");
	Check(tracker.TakeKeptPages(), "busy: the page kept written was not reported");
	tracker.MarkRegionAsCpuModified(vaddr, TRACKER_PAGE_SIZE);
}

void SpanFaultsRespectSubspanAndSignalOnlySpan(PageManager& pages) {
	MemoryTracker  tracker(pages);
	const uint64_t base  = RegionBase + 66 * TRACKER_REGION_SIZE;
	const uint64_t index = base / TRACKER_REGION_SIZE;
	tracker.ForEachUploadRange(base, Block, false, [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
	tracker.ConsumeCpuWrites(CpuWriteConsumer::BufferTables, base, Block, [](uint64_t, uint64_t) {});
	Check(!tracker.IsRegionCpuModified(base, Block), "span: block did not start CPU-clean");
	const auto span_vaddr = base + 2 * TRACKER_PAGE_SIZE;
	const auto span_size  = 4 * TRACKER_PAGE_SIZE;
	const auto probe = tracker.FaultWriteSpan(base + 3 * TRACKER_PAGE_SIZE, Block, span_vaddr, span_size, true,
	                                          TRACKER_PAGE_SIZE);
	Check(probe.done && probe.tracked && probe.opened == 4, "span: FaultWriteSpan did not open exact subspan");
	Check(tracker.IsRegionCpuModified(span_vaddr, span_size), "span: subspan pages were not marked CPU-dirty");
	Check(!tracker.IsRegionCpuModified(base, 2 * TRACKER_PAGE_SIZE), "span: leading pages outside subspan were opened");
	Check(!tracker.IsRegionCpuModified(base + 6 * TRACKER_PAGE_SIZE, 10 * TRACKER_PAGE_SIZE),
	      "span: trailing pages outside subspan were opened");

	const auto consumed = [&](CpuWriteConsumer consumer, uint64_t address, uint64_t size) {
		uint64_t bytes = 0;
		tracker.ConsumeCpuWrites(consumer, address, size, [&](uint64_t, uint64_t run) { bytes += run; });
		return bytes;
	};
	Check(consumed(CpuWriteConsumer::BufferTables, base, Block) == span_size,
	      "span: initial consume did not match exact subspan");
	const auto before_epoch = tracker.RegionCpuDirtyEpoch(index);
	bool       gpu          = true;
	Check(tracker.WriteFaultFindsOpenSpan(base + 4 * TRACKER_PAGE_SIZE, Block, span_vaddr, span_size, true,
	                                      TRACKER_PAGE_SIZE, &gpu),
	      "span: WriteFaultFindsOpenSpan missed open subspan");
	Check(!gpu && tracker.RegionCpuDirtyEpoch(index) > before_epoch,
	      "span: open subspan fault did not advance region epoch");
	Check(consumed(CpuWriteConsumer::BufferTables, base, Block) == span_size,
	      "span: open subspan fault signaled pages outside subspan");

	const auto clamped_block = base + Block;
	tracker.ForEachUploadRange(clamped_block, Block, false, [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
	const auto clamped_probe = tracker.FaultWriteSpan(clamped_block + 5 * TRACKER_PAGE_SIZE, Block,
	                                                  clamped_block + 9 * TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE,
	                                                  true, TRACKER_PAGE_SIZE);
	Check(clamped_probe.done && clamped_probe.opened == 1, "span: disjoint span did not clamp to faulted page");
	Check(tracker.IsRegionCpuModified(clamped_block + 5 * TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) &&
	          !tracker.IsRegionCpuModified(clamped_block + 9 * TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE),
	      "span: disjoint span touched wrong pages");

	const auto foreign_probe = tracker.FaultWriteSpan(clamped_block + 7 * TRACKER_PAGE_SIZE, Block,
	                                                  clamped_block + TRACKER_REGION_SIZE + 7 * TRACKER_PAGE_SIZE,
	                                                  4 * TRACKER_PAGE_SIZE, true, TRACKER_PAGE_SIZE);
	Check(foreign_probe.done && foreign_probe.opened == 1, "span: foreign-region span did not clamp to faulted page");
	Check(tracker.IsRegionCpuModified(clamped_block + 7 * TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) &&
	          !tracker.IsRegionCpuModified(clamped_block + 8 * TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE),
	      "span: foreign-region span aliased another region offset");

	const auto overflow_probe = tracker.FaultWriteSpan(clamped_block + 10 * TRACKER_PAGE_SIZE, Block,
	                                                   clamped_block + 10 * TRACKER_PAGE_SIZE, UINT64_MAX, true,
	                                                   TRACKER_PAGE_SIZE);
	Check(overflow_probe.done && overflow_probe.opened == 1, "span: overflowing span did not clamp to faulted page");
	tracker.MarkRegionAsCpuModified(base, 2 * Block);
}

void AtomicBitsLoseNoConcurrentWrite() {
	constexpr size_t   Setters = 4;
	constexpr uint32_t Rounds  = 5000;
	RegionBits         bits;
	std::atomic<bool>  stop {false};
	std::atomic<bool>  stuck {false};
	std::array<std::atomic<uint32_t>, Setters> taken {};
	std::thread consumer([&] {
		while (!stop.load(std::memory_order_acquire)) {
			const RegionBits batch = bits.TakeRange(0, 2 * Setters);
			for (size_t setter = 0; setter < Setters; setter++) {
				if (batch.Get(2 * setter)) taken[setter].fetch_add(1, std::memory_order_release);
			}
		}
	});
	std::vector<std::thread> setters;
	for (size_t setter = 0; setter < Setters; setter++) {
		setters.emplace_back([&, setter] {
			for (uint32_t round = 0; round < Rounds && !stuck.load(std::memory_order_relaxed); round++) {
				if ((round & 1) != 0) {
					bits.SetAtomic(2 * setter);
				} else {
					RegionBits own;
					own.Set(2 * setter);
					bits.SetAtomic(own);
				}
				bits.SetRangeAtomic(2 * setter + 1, 2 * setter + 2);
				const auto deadline = std::chrono::steady_clock::now() + 5s;
				while (taken[setter].load(std::memory_order_acquire) <= round) {
					if (std::chrono::steady_clock::now() > deadline) {
						stuck.store(true, std::memory_order_relaxed);
						return;
					}
					std::this_thread::yield();
				}
			}
		});
	}
	for (auto& thread: setters) {
		thread.join();
	}
	stop.store(true, std::memory_order_release);
	consumer.join();
	Check(!stuck.load(), "atomic bits: a write set during a take was lost");
	for (size_t setter = 0; setter < Setters; setter++) {
		Check(taken[setter].load() == Rounds, "atomic bits: a write was taken twice or never");
	}
}

void HandOverGpuToCpuTransitions(PageManager& pages) {
	MemoryTracker  tracker(pages);
	const uint64_t base      = RegionBase + 70 * TRACKER_REGION_SIZE;
	const auto     noop_range = [](uint64_t, uint64_t) noexcept {};
	const auto     noop_upload = []() noexcept {};

	tracker.ForEachUploadRange(base, 2 * TRACKER_PAGE_SIZE, true, noop_range, noop_upload);
	Check(tracker.IsRegionGpuModified(base, 2 * TRACKER_PAGE_SIZE), "handover: full range did not start GPU-dirty");
	Check(pages.HasReadWatchers(base, 2 * TRACKER_PAGE_SIZE), "handover: full range lacked read watchers");
	tracker.HandOverGpuToCpu(base, 2 * TRACKER_PAGE_SIZE, base, 2 * TRACKER_PAGE_SIZE);
	Check(!tracker.IsRegionGpuModified(base, 2 * TRACKER_PAGE_SIZE), "handover: full range remained GPU-dirty");
	Check(tracker.IsRegionCpuModified(base, 2 * TRACKER_PAGE_SIZE), "handover: full range did not become CPU-dirty");
	Check(!pages.HasReadWatchers(base, 2 * TRACKER_PAGE_SIZE), "handover: full range kept read watchers");
	Check(!pages.IsWatched(base) && !pages.IsWatched(base + TRACKER_PAGE_SIZE),
	      "handover: full range kept page watchers");
	uint64_t consumed = 0;
	tracker.ConsumeCpuWrites(CpuWriteConsumer::BufferTables, base, 2 * TRACKER_PAGE_SIZE,
	                         [&](uint64_t, uint64_t bytes) { consumed += bytes; });
	Check(consumed == 2 * TRACKER_PAGE_SIZE, "handover: CPU write consumer missed handed-over pages");

	const uint64_t base2 = base + 8 * TRACKER_PAGE_SIZE;
	tracker.ForEachUploadRange(base2, 3 * TRACKER_PAGE_SIZE, true, noop_range, noop_upload);
	tracker.HandOverGpuToCpu(base2, 3 * TRACKER_PAGE_SIZE, base2, TRACKER_PAGE_SIZE);
	Check(!tracker.IsRegionGpuModified(base2, 3 * TRACKER_PAGE_SIZE), "handover: partial subset left GPU-dirty pages");
	Check(tracker.IsRegionCpuModified(base2, TRACKER_PAGE_SIZE), "handover: partial head did not become CPU-dirty");
	Check(!tracker.IsRegionCpuModified(base2 + TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE),
	      "handover: partial read-ahead tail became CPU-dirty");
	Check(!pages.IsWatched(base2), "handover: partial head kept watchers");
	Check(pages.IsWatched(base2 + TRACKER_PAGE_SIZE) && pages.IsWatched(base2 + 2 * TRACKER_PAGE_SIZE),
	      "handover: partial read-ahead tail lost write watchers");
	Check(!pages.HasReadWatchers(base2 + TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE),
	      "handover: partial read-ahead tail kept read watchers");
	tracker.MarkRegionAsCpuModified(base2 + TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE);

	const uint64_t base3 = base + 16 * TRACKER_PAGE_SIZE;
	tracker.ForEachUploadRange(base3, 2 * TRACKER_PAGE_SIZE, true, noop_range, noop_upload);
	pages.UpdatePageWatchers<true, true>(base3, TRACKER_PAGE_SIZE);
	pages.UpdatePageWatchers<true, false>(base3 + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	tracker.HandOverGpuToCpu(base3, 2 * TRACKER_PAGE_SIZE, base3, 2 * TRACKER_PAGE_SIZE);
	Check(!tracker.IsRegionGpuModified(base3, 2 * TRACKER_PAGE_SIZE), "handover: co-watched range stayed GPU-dirty");
	Check(tracker.IsRegionCpuModified(base3, 2 * TRACKER_PAGE_SIZE), "handover: co-watched range not CPU-dirty");
	Check(pages.HasReadWatchers(base3, TRACKER_PAGE_SIZE), "handover: extra read watcher was dropped");
	Check(pages.IsWatched(base3 + TRACKER_PAGE_SIZE) && !pages.HasReadWatchers(base3 + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE),
	      "handover: extra write watcher was dropped or read watcher stayed");
	pages.UpdatePageWatchers<false, true>(base3, TRACKER_PAGE_SIZE);
	pages.UpdatePageWatchers<false, false>(base3 + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	Check(!pages.IsWatched(base3) && !pages.IsWatched(base3 + TRACKER_PAGE_SIZE),
	      "handover: co-watched cleanup left watchers active");

	const uint64_t base4 = base + 24 * TRACKER_PAGE_SIZE;
	size_t         coalesced_size = 0;
	uint64_t       merged_addr = 0;
	uint64_t       merged_bytes = 0;
	bool           pending_during_merge = false;
	{
		const MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRange(base4 + 2 * TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE, false, noop_range,
		                           [&]() noexcept {
			                           tracker.ForEachUploadRange(
			                               base4 + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE, false, noop_range,
			                               [&]() noexcept {
				                               tracker.ForEachUploadRange(
				                                   base4, TRACKER_PAGE_SIZE, false, noop_range,
				                                   [&]() noexcept {
					                                   MemoryTracker::CoalesceDeferredProtects();
					                                   auto& deferred = MemoryTracker::DeferredProtects();
					                                   coalesced_size = deferred.size();
					                                   if (!deferred.empty()) {
						                                   merged_addr  = deferred.front().address;
						                                   merged_bytes = deferred.front().size;
					                                   }
					                                   pending_during_merge = tracker.DeferredProtectionPending(base4);
				                                   });
			                               });
		                           });
	}
	Check(coalesced_size == 1 && merged_addr == base4 && merged_bytes == 3 * TRACKER_PAGE_SIZE,
	      "handover: adjacent out-of-order deferred protections did not coalesce");
	Check(pending_during_merge, "handover: coalesced deferred protection lost pending state");
	Check(!tracker.DeferredProtectionPending(base4),
	      "handover: coalesced deferred protection leaked pending count");
	tracker.MarkRegionAsCpuModified(base4, 3 * TRACKER_PAGE_SIZE);
}

void PendingUnprotectIsolatesPagesAndChunksBatches(PageManager& pages) {
	const uint64_t base = RegionBase + 71 * TRACKER_REGION_SIZE;
	RegionManager  region(pages, base);
	{
		Libs::Graphics::RegionManager::DeferredRanges deferred;
		Common::ScopedLock                            lock(region.lock);
		region.ChangeState<DirtySource::Cpu, false>(0, 2 * TRACKER_PAGE_SIZE);
		region.ChangeState<DirtySource::Cpu, true>(0, TRACKER_PAGE_SIZE, &deferred);
		region.ChangeState<DirtySource::Cpu, true>(TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
		Check(!deferred.empty(), "pending-unprotect: expected deferred unprotect on page 0");
		Check(region.PendingUnprotect(0), "pending-unprotect: page 0 missing pending flag");
		Check(!region.PendingUnprotect(TRACKER_PAGE_SIZE), "pending-unprotect: sibling page 1 marked pending");
		Libs::Graphics::RegionManager::DeferredRanges protect_sink;
		region.ForEachModifiedRange<DirtySource::Cpu, true>(
		    0, 2 * TRACKER_PAGE_SIZE, [](uint64_t, uint64_t) noexcept {}, &protect_sink);
		Check(region.IsModified<DirtySource::Cpu>(0, TRACKER_PAGE_SIZE),
		      "pending-unprotect: page 0 cleaned while unprotect pending");
		Check(!region.IsModified<DirtySource::Cpu>(TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE),
		      "pending-unprotect: sibling page 1 in same 64 KiB band stayed dirty");
		region.EndPendingUnprotect(deferred);
		Check(!region.PendingUnprotect(0), "pending-unprotect: pending flag leaked after EndPendingUnprotect");
		region.ChangeState<DirtySource::Cpu, true>(TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	}

	const uint64_t batch_base = RegionBase + 72 * TRACKER_REGION_SIZE;
	RegionBits     checker;
	for (size_t page = 0; page < 96; page += 2) {
		checker.Set(page);
	}
	pages.UpdatePageWatchersForRegion<true, false>(batch_base, checker);
	for (size_t page = 0; page < 96; ++page) {
		const bool expected = (page % 2) == 0;
		Check(pages.IsWatched(batch_base + page * TRACKER_PAGE_SIZE) == expected,
		      "pending-batch: checkerboard track mismatch");
	}
	pages.ReapplyProtection(batch_base, 96 * TRACKER_PAGE_SIZE);
	pages.ReapplyWritable(batch_base, 96 * TRACKER_PAGE_SIZE);
	pages.UpdatePageWatchersForRegion<false, false>(batch_base, checker);
	for (size_t page = 0; page < 96; ++page) {
		Check(!pages.IsWatched(batch_base + page * TRACKER_PAGE_SIZE),
		      "pending-batch: checkerboard untrack left watcher");
	}
}

void SparseMultiBandRegionWatchers(PageManager& pages) {
	const uint64_t sparse_base = RegionBase + 73 * TRACKER_REGION_SIZE;
	RegionBits     empty;
	pages.UpdatePageWatchersForRegion<true, false>(sparse_base, empty);
	Check(!pages.IsWatched(sparse_base), "sparse-band: empty mask watched page 0");

	RegionBits write_mask;
	write_mask.SetRange(0, 3);
	write_mask.SetRange(17, 19);
	write_mask.SetRange(980, 983);

	std::vector<PageManager::DeferredRange> deferred;
	pages.UpdatePageWatchersForRegion<true, false>(sparse_base, write_mask, &deferred);
	Check(deferred.size() == 3, "sparse-band: expected 3 deferred write-protect ranges");
	uint64_t first = 0;
	uint64_t end   = 0;
	Check(pages.WatchedSpan(sparse_base, TRACKER_REGION_SIZE, &first, &end) &&
	          first == sparse_base && end == sparse_base + 983 * TRACKER_PAGE_SIZE,
	      "sparse-band: WatchedSpan mismatch after deferred write track");
	for (size_t page = 0; page < 1024; ++page) {
		const bool expected = write_mask.Get(page);
		Check(pages.IsWatched(sparse_base + page * TRACKER_PAGE_SIZE) == expected,
		      "sparse-band: deferred write track page mismatch");
	}

	pages.UpdatePageWatchersForRegion<true, false>(sparse_base, write_mask, nullptr);

	RegionBits read_mask;
	read_mask.SetRange(0, 3);
	read_mask.SetRange(17, 19);
	read_mask.SetRange(980, 983);
	pages.UpdatePageWatchersForRegion<true, true>(sparse_base, read_mask, nullptr);
	Check(pages.HasReadWatchers(sparse_base + 0 * TRACKER_PAGE_SIZE, 3 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 0 missing read watcher");
	Check(pages.HasReadWatchers(sparse_base + 17 * TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 1 missing read watcher");
	Check(pages.HasReadWatchers(sparse_base + 980 * TRACKER_PAGE_SIZE, 3 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 61 missing read watcher");
	Check(!pages.HasReadWatchers(sparse_base + 32 * TRACKER_PAGE_SIZE, 900 * TRACKER_PAGE_SIZE),
	      "sparse-band: empty intermediate bands reported read watcher");

	RegionBits untrack_read;
	untrack_read.SetRange(0, 3);
	untrack_read.SetRange(17, 19);
	RegionBits untrack_write;
	untrack_write.SetRange(0, 3);
	untrack_write.SetRange(980, 983);
	pages.UntrackReadAndWriteForRegion(sparse_base, untrack_read, untrack_write);
	Check(!pages.HasReadWatchers(sparse_base + 0 * TRACKER_PAGE_SIZE, 3 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 0 kept read watcher after mixed untrack");
	Check(!pages.HasReadWatchers(sparse_base + 17 * TRACKER_PAGE_SIZE, 2 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 1 kept read watcher after mixed untrack");
	Check(pages.HasReadWatchers(sparse_base + 980 * TRACKER_PAGE_SIZE, 3 * TRACKER_PAGE_SIZE),
	      "sparse-band: band 61 lost read watcher after mixed untrack");
	for (size_t page : {size_t {0}, size_t {1}, size_t {2}, size_t {17}, size_t {18}, size_t {980}, size_t {981}, size_t {982}}) {
		Check(pages.IsWatched(sparse_base + page * TRACKER_PAGE_SIZE),
		      "sparse-band: page lost remaining watcher after mixed untrack");
	}

	RegionBits final_read;
	final_read.SetRange(980, 983);
	RegionBits extra_write;
	extra_write.SetRange(17, 19);
	pages.UpdatePageWatchersForRegion<false, false>(sparse_base, extra_write, nullptr);
	pages.UntrackReadAndWriteForRegion(sparse_base, final_read, write_mask);
	for (size_t page = 0; page < 1024; ++page) {
		Check(!pages.IsWatched(sparse_base + page * TRACKER_PAGE_SIZE),
		      "sparse-band: final mixed untrack left watcher");
	}
	Check(!pages.HasReadWatchers(sparse_base, TRACKER_REGION_SIZE),
	      "sparse-band: final mixed untrack left read watcher");
}

}

extern "C" int RunKytyWriteFaultTrackingTest() {
#ifdef _WIN32
	ClampReadsCurrentHostProtection();
	CoalescedHostProtectionSpansMultiplePages();
	HostWriteHoldKeepsKernelWritesLanding();
	HostWriteHoldMultiStripeOverrideSurvivesOverlap();
#endif
	UncontendedLockCountsNothing();
	ContentionIsCountedPerFamily();
	PageManager   pages;
	RegionManager region(pages, RegionBase);
	DirtyPagesNeedNoLockedWork(region);
	ConcurrentFaultsOnOpenPagesTakeNoLock(region);
	OpenPageFaultStillSignalsTheWrite(pages);
	OpenPageFaultCountsForBusyPages(pages);
	SpanFaultsRespectSubspanAndSignalOnlySpan(pages);
	HandOverGpuToCpuTransitions(pages);
	PendingUnprotectIsolatesPagesAndChunksBatches(pages);
	SparseMultiBandRegionWatchers(pages);
	AtomicBitsLoseNoConcurrentWrite();
	if (g_failures != 0) {
		std::fprintf(stderr, "kyty_shim_write_fault_tracking: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_write_fault_tracking: ok\n");
	return 0;
}
