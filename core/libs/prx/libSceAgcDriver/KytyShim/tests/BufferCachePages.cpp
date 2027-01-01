#include "../src/Faults.hpp"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/guestHostView.h"
#include "graphics/host_gpu/renderer/indirectWriteTables.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <span>
#include <thread>

namespace Libs::Graphics {

struct BufferCacheTestAccess {
	static vk::BufferCopy Copy(BufferCache& cache, uint64_t address, uint64_t size, uint64_t staging_offset = 0) {
		return {cache.m_storage->Offset(address), staging_offset, size};
	}

	static std::array<uint64_t, 3> Count(BufferCache& cache, uint64_t address, uint64_t size,
	                                     uint64_t decoded_load_bytes, std::span<const vk::BufferCopy> primary,
	                                     std::span<const vk::BufferCopy> followers) {
		BufferCache::ReadbackCopyBytes bytes;
		cache.AccumulateReadbackCopies(bytes, address, size, decoded_load_bytes, primary, false);
		cache.AccumulateReadbackCopies(bytes, address, size, decoded_load_bytes, followers, true);
		return {bytes.requested, bytes.read_ahead, bytes.followers};
	}

	static bool Download(BufferCache& cache, uint64_t address, uint64_t size) {
		if (!cache.DownloadMemory<false>(address, size)) {
			return false;
		}
		cache.UnmarkGpuModified(address, size);
		return true;
	}

	static void ClearGpuRangeAndRelease(BufferCache& cache, uint64_t vaddr, uint64_t size, uint64_t page_begin,
	                                    uint64_t page_end) {
		std::lock_guard readback_lock(cache.m_readback_state_mutex);
		if (cache.m_gpu_modified_ranges.Subtract(vaddr, size)) {
			cache.NoteGpuModifiedChange(vaddr, size, false);
		}
		cache.ReleaseReadback(vaddr, size, page_begin, page_end, 0, false);
	}

	static void NoteLargeGpuRange(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		std::lock_guard readback_lock(cache.m_readback_state_mutex);
		if (cache.m_gpu_modified_ranges.Add(vaddr, size)) {
			cache.NoteGpuModifiedChange(vaddr, size, true);
		}
	}

	static void ClearGpuRangeAndForget(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		std::lock_guard readback_lock(cache.m_readback_state_mutex);
		if (cache.m_gpu_modified_ranges.Subtract(vaddr, size)) {
			cache.NoteGpuModifiedChange(vaddr, size, false);
		}
		cache.ForgetCurrentGpuLines(vaddr, size);
	}

	static void SubtractGpuRangeOnly(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		std::lock_guard readback_lock(cache.m_readback_state_mutex);
		if (cache.m_gpu_modified_ranges.Subtract(vaddr, size)) {
			cache.NoteGpuModifiedChange(vaddr, size, false);
		}
	}

	static void CompleteFollowerPage(BufferCache& cache, uint64_t page) {
		std::lock_guard readback_lock(cache.m_readback_state_mutex);
		const BufferCache::ReadbackQueueRead::Follower follower {.page = page};
		cache.CompleteFollowerPages(std::span(&follower, 1));
	}

	static std::array<uint64_t, 2> ReadAhead(const BufferCache& cache, uint64_t vaddr, uint64_t size) {
		const auto span = cache.ReadAheadRange(vaddr, size);
		return {span.begin, span.size};
	}

	static size_t PendingWritesSize(const BufferCache& cache) {
		return cache.m_pending_writes.size();
	}

	static uint64_t ReadAheadCp(BufferCache& cache, uint64_t vaddr, uint64_t size, uint64_t forward_limit) {
		return cache.ReadAheadCpSize(vaddr, size, forward_limit);
	}

	static size_t WaitLabelEntryCount(const BufferCache& cache) {
		return cache.m_wait_label_count;
	}

	static bool HasWaitLabel(const BufferCache& cache, uint64_t addr) {
		const auto& map = cache.m_wait_labels[addr & 3u];
		auto        it  = map.upper_bound(addr);
		if (it == map.begin()) return false;
		--it;
		return it->first <= addr && addr < it->second.end && ((addr - it->first) & 3u) == 0u;
	}

	static uint64_t WaitLabelMinTick(const BufferCache& cache) {
		return cache.m_wait_label_min_tick;
	}

	static void NoteWrite(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		cache.NoteWrite(vaddr, size);
	}

	static void ExpireWaitLabels(BufferCache& cache, CommandBuffer& command) {
		cache.RecordMirrorCopies(command);
	}

	static void PushInFlightReadback(BufferCache& cache, uint64_t begin, uint64_t end, uint64_t tick, uint64_t batch_id) {
		std::lock_guard lock(cache.m_readback_state_mutex);
		cache.m_inflight_readbacks.push_back({.begin = begin, .end = end, .tick = tick, .batch_id = batch_id});
		cache.PublishInFlightReadbacksLocked();
	}

	static void ClearInFlightReadbacks(BufferCache& cache) {
		std::lock_guard lock(cache.m_readback_state_mutex);
		cache.m_inflight_readbacks.clear();
		cache.PublishInFlightReadbacksLocked();
	}

	static std::unique_lock<std::mutex> LockReadbackState(BufferCache& cache) {
		return std::unique_lock<std::mutex>(cache.m_readback_state_mutex);
	}

	static void AddMirrorLine(BufferCache& cache, uint64_t line) {
		cache.AddMirrorLine(line);
	}

	static void MarkMirrorLineWritten(BufferCache& cache, uint64_t line, uint64_t tick) {
		cache.MarkMirrorLinesWritten(line, BufferCache::MirrorLineSize, tick);
	}

	static void RecordMirrorCopies(BufferCache& cache, CommandBuffer& command) {
		cache.RecordMirrorCopiesImpl(command);
	}

	static bool HasMirrorLine(const BufferCache& cache, uint64_t line) {
		return cache.m_mirror_lines.find(line) != cache.m_mirror_lines.end();
	}

	static uint32_t MaxUnreadMirrorCopies() {
		return BufferCache::MaxUnreadMirrorCopies;
	}

	static void QueueProactivePage(BufferCache& cache, uint64_t page) {
		cache.m_pending_proactive_pages.push_back(page);
	}

	static size_t PendingProactiveCount(const BufferCache& cache) {
		return cache.m_pending_proactive_pages.size();
	}

	static void MarkCpuModified(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		cache.m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	}

	static bool TryGuestReadFromFeedback(BufferCache& cache, uint64_t vaddr, uint64_t size, bool is_write,
	                                     bool allow_wait) {
		return cache.TryGuestReadFromFeedback(vaddr, size, is_write, allow_wait);
	}

	static void NoteEverGpuLines(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		cache.NoteEverGpuLines(vaddr, size);
	}

	static void NoteGpuWriteEpoch(BufferCache& cache, uint64_t vaddr, uint64_t size) {
		cache.m_gpu_write_epochs.NoteWrite(vaddr, size);
	}
};

}

namespace {

using namespace Libs::Graphics;

constexpr uint64_t Page = TRACKER_PAGE_SIZE;
constexpr uint64_t Block = 0x10000;
constexpr uint64_t GuestBytes = 3 * Block;
constexpr int CpuReadWrite = 0x03;
constexpr uint32_t GameValue = 0x600dcafe;

uint64_t BlockAt(uint64_t address, uint32_t index) {
	return (address + Block - 1) / Block * Block + uint64_t {index} * Block;
}

const char* CheckReadbackCopyAttribution(BufferCache& buffers, uint64_t block) {
	const auto fault = block + Page - 4;
	const std::array<vk::BufferCopy, 3> primary {{
	    BufferCacheTestAccess::Copy(buffers, block + Page - 64, 64),
	    BufferCacheTestAccess::Copy(buffers, block + Page, 64),
	    BufferCacheTestAccess::Copy(buffers, block + 2 * Page, 17),
	}};
	const std::array<vk::BufferCopy, 1> followers {{
	    BufferCacheTestAccess::Copy(buffers, block + 3 * Page, 31),
	}};
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 8, primary, followers) !=
	    std::array<uint64_t, 3> {128, 17, 31}) {
		return "a cross-page decoded load did not count both pages as requested";
	}
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 0, primary, followers) !=
	    std::array<uint64_t, 3> {64, 81, 31}) {
		return "a page without a decoded load width did not count adjacent pages as read-ahead";
	}
	const std::array<vk::BufferCopy, 2> unaligned {{
	    BufferCacheTestAccess::Copy(buffers, block + 4 * Page, 7),
	    BufferCacheTestAccess::Copy(buffers, block + 4 * Page + 64, 7, 64),
	}};
	if (BufferCacheTestAccess::Count(buffers, block + 4 * Page, 7, 0, unaligned, {}) !=
	    std::array<uint64_t, 3> {14, 0, 0}) {
		return "unaligned copies counted staging padding instead of payload bytes";
	}
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 8, {}, {}) !=
	    std::array<uint64_t, 3> {0, 0, 0}) {
		return "a request without a new copy counted transferred bytes";
	}
	return nullptr;
}

const char* CheckLockFreeDirtyBytesAndInFlightSnapshot(BufferCache& buffers, uint64_t block) {
	const auto page       = block + 4 * Page;
	const auto other_page = block + 5 * Page;
	(void)buffers.ObtainRange(page, 64u, true);
	if (!buffers.IsRegionGpuModified(page, Page)) {
		return "lock-free dirty-byte test page was not marked GPU-modified";
	}
	BufferCacheTestAccess::PushInFlightReadback(buffers, other_page, other_page + Page, 1u, 99u);
	bool clean_locked_check = true;
	bool subrange_ok        = false;
	{
		auto lock = BufferCacheTestAccess::LockReadbackState(buffers);
		std::thread probe([&] {
			clean_locked_check = buffers.HasGpuDirtyBytes(page + 128u, 4u);
			std::vector<std::pair<uint64_t, uint64_t>> clean_ranges;
			buffers.CollectNonGpuDirtySubranges(page + 128u, 64u, clean_ranges);
			subrange_ok = clean_ranges.size() == 1 && clean_ranges[0] == std::pair<uint64_t, uint64_t> {page + 128u, 64u};
		});
		probe.join();
	}
	if (clean_locked_check) {
		BufferCacheTestAccess::ClearInFlightReadbacks(buffers);
		return "clean line on GPU-modified page falsely reported GPU-dirty or locked";
	}
	if (!subrange_ok) {
		BufferCacheTestAccess::ClearInFlightReadbacks(buffers);
		return "CollectNonGpuDirtySubranges did not take lock-free fast path on clean line";
	}
	if (!buffers.HasGpuDirtyBytes(page, 4u)) {
		BufferCacheTestAccess::ClearInFlightReadbacks(buffers);
		return "GPU-written line falsely reported clean";
	}
	if (!buffers.HasGpuDirtyBytes(other_page + 128u, 4u)) {
		BufferCacheTestAccess::ClearInFlightReadbacks(buffers);
		return "overlapping in-flight readback page falsely reported clean";
	}
	BufferCacheTestAccess::ClearInFlightReadbacks(buffers);
	if (buffers.HasGpuDirtyBytes(other_page + 128u, 4u)) {
		return "cleared in-flight readback page remained dirty";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page, 64u, page, page + Page);
	return nullptr;
}

const char* CheckCopyBufferStreamsCpuSource(GraphicContext& graphics, CommandScheduler& scheduler,
                                            BufferCache& buffers, uint64_t block) {
	constexpr uint64_t SmallBytes = 416u;
	constexpr uint64_t MedBytes   = 8192u;
	const uint64_t     src_small  = block + 8 * Page;
	const uint64_t     dst_small  = block + 9 * Page;
	const uint64_t     src_med    = block + 10 * Page;
	const uint64_t     dst_med    = block + 12 * Page;
	const uint64_t     dst_chain  = block + 14 * Page;

	std::array<uint32_t, SmallBytes / sizeof(uint32_t)> small_v1 {};
	std::array<uint32_t, SmallBytes / sizeof(uint32_t)> small_v2 {};
	for (size_t i = 0; i < small_v1.size(); ++i) {
		small_v1[i] = 0x31000000u ^ static_cast<uint32_t>(i * 0x9e3779b1u);
		small_v2[i] = 0x42000000u ^ static_cast<uint32_t>(i * 0x85ebca6bu);
	}
	std::vector<uint32_t> med_v1(MedBytes / sizeof(uint32_t));
	for (size_t i = 0; i < med_v1.size(); ++i) {
		med_v1[i] = 0x73000000u ^ static_cast<uint32_t>(i * 0x27d4eb2du);
	}

	Libs::LibKernel::Memory::WriteBacking(src_small, small_v1.data(), SmallBytes);
	Libs::LibKernel::Memory::WriteBacking(src_med, med_v1.data(), MedBytes);
	buffers.InvalidateMemory(src_small, Page);
	buffers.InvalidateMemory(src_med, MedBytes);

	buffers.CopyBuffer(dst_small, src_small, SmallBytes, false, false, true);
	buffers.CopyBuffer(dst_med, src_med, MedBytes, false, false, true);

	if (!buffers.IsRegionCpuDirty(src_med, MedBytes)) {
		return "CopyBuffer uploaded CPU-dirty 8 KiB source to mirror instead of streaming directly";
	}

	buffers.CopyBuffer(dst_chain, dst_small, SmallBytes, false, false, true);

	Buffer download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                MedBytes);
	const auto [dst_med_buf, dst_med_off] = buffers.ObtainRange(dst_med, MedBytes, false, false);
	download.CopyFrom(scheduler.Current(), *dst_med_buf, dst_med_off, 0, MedBytes);
	scheduler.Finish();
	download.Invalidate(0, MedBytes);
	const auto* got_med = reinterpret_cast<const uint32_t*>(download.Mapped().data());
	for (size_t i = 0; i < med_v1.size(); ++i) {
		if (got_med[i] != med_v1[i]) {
			return "streamed 8 KiB CopyBuffer produced mismatched GPU bytes";
		}
	}

	const auto [chain_buf, chain_off] = buffers.ObtainRange(dst_chain, SmallBytes, false, false);
	download.CopyFrom(scheduler.Current(), *chain_buf, chain_off, 0, SmallBytes);
	scheduler.Finish();
	download.Invalidate(0, SmallBytes);
	const auto* got_chain = reinterpret_cast<const uint32_t*>(download.Mapped().data());
	for (size_t i = 0; i < small_v1.size(); ++i) {
		if (got_chain[i] != small_v1[i]) {
			return "chained GPU-modified CopyBuffer failed to preserve RAW ordering";
		}
	}

	Libs::LibKernel::Memory::WriteBacking(src_small, small_v2.data(), SmallBytes);
	buffers.CopyBuffer(dst_small, src_small, SmallBytes, false, false, true);
	const auto [dst_sm_buf, dst_sm_off] = buffers.ObtainRange(dst_small, SmallBytes, false, false);
	download.CopyFrom(scheduler.Current(), *dst_sm_buf, dst_sm_off, 0, SmallBytes);
	scheduler.Finish();
	download.Invalidate(0, SmallBytes);
	const auto* got_v2 = reinterpret_cast<const uint32_t*>(download.Mapped().data());
	for (size_t i = 0; i < small_v2.size(); ++i) {
		if (got_v2[i] != small_v2[i]) {
			return "CopyBuffer returned stale bytes after CPU update to source";
		}
	}

	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, dst_small, Page, dst_small, dst_small + Page);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, dst_med, MedBytes, dst_med, dst_med + MedBytes);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, dst_chain, Page, dst_chain, dst_chain + Page);
	return nullptr;
}

const char* CheckUnreadMirrorLineExpiration(CommandScheduler& scheduler, BufferCache& buffers, uint64_t block) {
	const auto cold_line = block + 6 * Page;
	const auto hot_line  = block + 7 * Page;
	(void)buffers.ObtainRange(cold_line, 64u, true);
	(void)buffers.ObtainRange(hot_line, 64u, true);
	BufferCacheTestAccess::AddMirrorLine(buffers, cold_line);
	BufferCacheTestAccess::AddMirrorLine(buffers, hot_line);
	const auto limit = BufferCacheTestAccess::MaxUnreadMirrorCopies();
	uint64_t   tick  = scheduler.CurrentTick();
	for (uint32_t i = 0; i <= limit; ++i) {
		BufferCacheTestAccess::RecordMirrorCopies(buffers, scheduler.Current());
		scheduler.Flush();
		scheduler.Wait(scheduler.CurrentTick() - 1);
		uint32_t hot_val = 0;
		(void)buffers.TryReadAheadMirrored(hot_line, &hot_val, sizeof(hot_val));
		tick = scheduler.CurrentTick();
		BufferCacheTestAccess::MarkMirrorLineWritten(buffers, cold_line, tick);
		BufferCacheTestAccess::MarkMirrorLineWritten(buffers, hot_line, tick);
	}
	BufferCacheTestAccess::RecordMirrorCopies(buffers, scheduler.Current());
	scheduler.Flush();
	scheduler.Wait(scheduler.CurrentTick() - 1);
	if (BufferCacheTestAccess::HasMirrorLine(buffers, cold_line)) {
		return "unread mirror line was not evicted after MaxUnreadMirrorCopies overwrites";
	}
	if (!BufferCacheTestAccess::HasMirrorLine(buffers, hot_line)) {
		return "actively read mirror line was prematurely evicted";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, cold_line, 64u, cold_line, cold_line + Page);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, hot_line, 64u, hot_line, hot_line + Page);
	return nullptr;
}

const char* CheckChunkCpuDirtyEpoch(BufferCache& buffers, uint64_t block) {
	const auto target      = block;
	const auto same_chunk  = block + Page;
	const auto other_chunk = block + Block;
	const auto region_base = target & ~(TRACKER_REGION_SIZE - 1);
	buffers.InvalidateMemory(target, Page);
	const auto target_before = buffers.RangeChunkCpuDirtyEpoch(target, Page);
	const auto full_before   = buffers.RangeChunkCpuDirtyEpoch(region_base, TRACKER_REGION_SIZE);
	if (target_before == 0 || full_before == 0) {
		return "chunk CPU dirty epoch returned zero for a tracked region";
	}
	buffers.InvalidateMemory(other_chunk, Page);
	if (buffers.RangeChunkCpuDirtyEpoch(target, Page) != target_before) {
		return "a write to an unrelated 64 KiB chunk changed the target chunk CPU dirty epoch";
	}
	if (buffers.RangeChunkCpuDirtyEpoch(region_base, TRACKER_REGION_SIZE) == full_before) {
		return "a full-region chunk CPU dirty epoch query missed a chunk write";
	}
	buffers.InvalidateMemory(same_chunk, Page);
	if (buffers.RangeChunkCpuDirtyEpoch(target, Page) == target_before) {
		return "a write to the same 64 KiB chunk did not advance the target chunk CPU dirty epoch";
	}
	const auto tail_span        = other_chunk + Block;
	const auto small_before     = buffers.RangeCpuDirtyEpoch(tail_span, 3 * Page);
	const auto medium_before    = buffers.RangeCpuDirtyEpoch(tail_span, 20 * Page);
	const auto written_before   = buffers.RangeWrittenModificationEpoch(tail_span, 20 * Page);
	const auto large_before     = buffers.RangeWrittenModificationEpoch(region_base, 70 * Page);
	buffers.InvalidateMemory(tail_span + 18 * Page, Page);
	if (buffers.RangeCpuDirtyEpoch(tail_span, 3 * Page) != small_before) {
		return "a write in the second chunk changed a 3-page RangeCpuDirtyEpoch in the first chunk";
	}
	if (buffers.RangeCpuDirtyEpoch(tail_span, 20 * Page) == medium_before) {
		return "a write at page 18 did not advance a 20-page RangeCpuDirtyEpoch";
	}
	if (buffers.RangeWrittenModificationEpoch(tail_span, 20 * Page) == written_before) {
		return "a write at page 18 did not advance a 20-page RangeWrittenModificationEpoch";
	}
	if (buffers.RangeWrittenModificationEpoch(region_base, 70 * Page) == large_before) {
		return "a write inside a region did not advance a >64-page RangeWrittenModificationEpoch";
	}
	return nullptr;
}

const char* CheckGpuPageLeftByWriteAround(BufferCache& buffers, uint64_t block) {
	const auto page = block + 3 * Page;
	(void)buffers.ObtainRange(page, sizeof(GameValue), true);
	if (!buffers.IsRegionGpuModified(page, Page)) {
		return "a written buffer range did not make its page GPU-dirty";
	}
	if (!buffers.WriteAroundGpuWrites(page, &GameValue, sizeof(GameValue))) {
		return "the game write was not served around the GPU write";
	}
	uint32_t memory = 0;
	if (!Libs::LibKernel::Memory::TryReadBacking(page, &memory, sizeof(memory)) || memory != GameValue) {
		return "the game write did not reach the guest memory";
	}
	if (buffers.IsRegionGpuModified(page, Page)) {
		return "a page without GPU bytes stayed GPU-dirty after WriteAroundGpuWrites";
	}
	return nullptr;
}

const char* CheckMarkAheadWaitsForIndirectWrites(RenderContext& renderer, BufferCache& buffers, uint64_t block) {
	(void)buffers.ObtainRange(block, Block, false, false);
	buffers.InvalidateFaultedPage(block + Page);
	auto& tables = renderer.GetIndirectWriteTables();
	tables.NotePendingWrites();
	buffers.InvalidateFaultedPage(block + 2 * Page);
	const bool marked_ahead = buffers.IsRegionCpuDirty(block + 3 * Page, Page);
	buffers.NoteGpuWrites(block + 3 * Page, Page);
	const bool noted = buffers.IsRegionGpuModified(block + 3 * Page, Page);
	if (tables.TakePendingWrites()) {
		buffers.EndIndirectWrites();
	}
	if (marked_ahead) {
		return "a write fault marked pages ahead while indirect GPU writes were pending";
	}
	if (!noted) {
		return "an indirect GPU write noted after a write fault was ignored";
	}
	const std::array<uint8_t, Page> zero {};
	if (!buffers.WriteAroundGpuWrites(block + 3 * Page, zero.data(), zero.size()) ||
	    buffers.IsRegionGpuModified(block + 3 * Page, Page)) {
		return "the indirect GPU write could not be cleared again";
	}
	return nullptr;
}

const char* CheckReplayedStoreReachesGpuCopy(BufferCache& buffers, uint64_t block) {
	namespace Memory = Libs::LibKernel::Memory;
	const auto     gpu_line = block;
	const auto     stored   = block + 256;
	const uint32_t stale    = 0;
	(void)buffers.ObtainRange(block, Block, false, false);
	if (buffers.IsRegionCpuDirty(block, Page)) {
		return "a buffer read did not leave the page of the replayed store clean";
	}
	buffers.NoteGpuWrites(gpu_line, 64);
	if (!buffers.IsRegionGpuModified(block, Page)) {
		return "a GPU write of one line did not leave its page GPU-dirty";
	}
	if (buffers.NoGpuBytesNow(gpu_line, 4)) {
		return "a GPU write of one line was not tracked as GPU bytes";
	}
	if (!buffers.NoGpuBytesNow(stored, 4)) {
		return "a GPU write of one line was tracked beyond that line";
	}
	if (!Memory::TryWriteBacking(stored, &GameValue, sizeof(GameValue))) {
		return "the replayed store could not reach the guest memory";
	}
	buffers.ApplyReplayedWrite(stored, sizeof(GameValue));
	if (!buffers.IsRegionGpuModified(block, Page) || buffers.NoGpuBytesNow(gpu_line, 4)) {
		return "applying a replayed store dropped the GPU bytes of its page";
	}
	if (!Memory::TryWriteBacking(stored, &stale, sizeof(stale))) {
		return "could not overwrite the guest copy of the replayed store";
	}
	buffers.NoteGpuWrites(stored, sizeof(GameValue));
	if (!BufferCacheTestAccess::Download(buffers, stored, sizeof(GameValue))) {
		return "the GPU copy of the replayed store could not be read back";
	}
	uint32_t memory = 0;
	if (!Memory::TryReadBacking(stored, &memory, sizeof(memory)) || memory != GameValue) {
		return "a replayed store did not reach the GPU copy of its page";
	}
	if (buffers.IsRegionGpuModified(block, Page)) {
		return "the page of the replayed store stayed GPU-dirty after its readback";
	}
	return nullptr;
}

const char* CompletionWriteReachesGpuCopy(RenderContext& renderer, BufferCache& buffers, uint64_t gpu_line, uint64_t label,
                                          uint64_t newer) {
	namespace Memory = Libs::LibKernel::Memory;
	std::array<uint32_t, 64> header {};
	for (uint32_t i = 0; i < header.size(); i++) {
		header[i] = GameValue + i;
	}
	const std::array<uint32_t, 64> stale {};
	buffers.NoteGpuWrites(gpu_line, 64);
	buffers.NoteGpuWrites(newer, sizeof(header));
	if (!buffers.IsRegionGpuModified(label, sizeof(header)) || !buffers.NoGpuBytesNow(label, sizeof(header))) {
		return "a GPU write of one line did not leave the page of the completed write GPU-dirty elsewhere";
	}
	renderer.WriteFromCompletion(reinterpret_cast<void*>(newer), header.data(), sizeof(header));
	if (renderer.HasReplayedWrites()) {
		return "a write the CPU completed over bytes the GPU wrote since was queued for the GPU copy";
	}
	renderer.WriteFromCompletion(reinterpret_cast<void*>(label), header.data(), sizeof(header));
	if (!buffers.IsRegionGpuModified(gpu_line, 64) || buffers.NoGpuBytesNow(gpu_line, 4)) {
		return "a write the CPU completed dropped the GPU bytes of its page";
	}
	(void)buffers.ObtainRange(label, sizeof(header), true);
	buffers.NoteGpuWrites(label, sizeof(header));
	if (!Memory::TryWriteBacking(label, stale.data(), sizeof(stale))) {
		return "could not overwrite the guest copy of the completed write";
	}
	if (!BufferCacheTestAccess::Download(buffers, label, sizeof(header))) {
		return "the GPU copy of the completed write could not be read back";
	}
	std::array<uint32_t, 64> memory {};
	if (!Memory::TryReadBacking(label, memory.data(), sizeof(memory)) || memory != header) {
		return "a write the CPU completed on a page the GPU wrote elsewhere did not reach the GPU copy before a command "
		       "that reads it";
	}
	if (renderer.HasReplayedWrites()) {
		return "a command that reads a completed write left it queued";
	}
	return nullptr;
}

const char* CheckCompletionWriteReachesGpuCopy(RenderContext& renderer, BufferCache& buffers, uint64_t block) {
	const auto page  = block + Page;
	const auto newer = block + 2 * Page;
	(void)buffers.ObtainRange(block, Block, false, false);
	const auto* failure = CompletionWriteReachesGpuCopy(renderer, buffers, page, page + 0x460, newer + 0x460);
	renderer.ApplyReplayedWrites();
	for (const auto written: {page, newer}) {
		if (buffers.IsRegionGpuModified(written, Page) && !BufferCacheTestAccess::Download(buffers, written, Page)) {
			return failure != nullptr ? failure : "a page the GPU wrote could not be read back";
		}
	}
	if (failure == nullptr && (buffers.IsRegionGpuModified(page, Page) || buffers.IsRegionGpuModified(newer, Page))) {
		return "the pages of the completed writes stayed GPU-dirty after their readback";
	}
	return failure;
}

enum class LaterGpuNote { BeforeQueued, ThenReadBack, ThenApplied };

const char* ReplayedStoreAcrossGpuNote(RenderContext& renderer, BufferCache& buffers, uint64_t page, LaterGpuNote order) {
	namespace Memory = Libs::LibKernel::Memory;
	const auto     stored = page + 0x460;
	const bool     split  = order == LaterGpuNote::ThenApplied;
	const uint32_t older  = GameValue ^ (split ? 0x00ff00ffu : UINT32_MAX);
	const uint32_t stale  = 0;
	if (!Memory::TryWriteBacking(stored, &older, sizeof(older))) {
		return "could not write the guest copy before the replayed store";
	}
	buffers.InvalidateMemory(page, Page, false);
	(void)buffers.ObtainRange(page, 2 * BufferCache::CACHING_PAGESIZE, false, false);
	if (buffers.IsRegionCpuDirty(page, Page)) {
		return "a buffer read did not leave the page of the replayed store clean";
	}
	buffers.NoteGpuWrites(page, 64);
	if (!buffers.IsRegionGpuModified(stored, sizeof(GameValue)) || !buffers.NoGpuBytesNow(stored, sizeof(GameValue))) {
		return "a GPU write of one line did not leave the page of the replayed store GPU-dirty elsewhere";
	}
	if (order != LaterGpuNote::BeforeQueued) {
		buffers.NoteGpuWrites(page, Page);
	}
	if (split) {
		const auto* bytes = reinterpret_cast<const uint8_t*>(&GameValue);
		if (!Memory::TryWriteBacking(stored, bytes, 1) || !Memory::TryWriteBacking(stored + 2, bytes + 2, 1)) {
			return "two replayed byte stores could not reach guest memory";
		}
		renderer.PublishReplayedWrite(stored, 1);
		renderer.PublishReplayedWrite(stored + 2, 1);
	} else {
		if (!Memory::TryWriteBacking(stored, &GameValue, sizeof(GameValue))) {
			return "the replayed store could not reach the guest memory";
		}
		renderer.PublishReplayedWrite(stored, sizeof(GameValue));
	}
	if (order == LaterGpuNote::BeforeQueued) {
		buffers.NoteGpuWrites(page, Page);
		if (renderer.HasReplayedWrites()) {
			return "a GPU write noted after a replayed store was queued left the store queued instead of copying it first";
		}
	} else if (order == LaterGpuNote::ThenReadBack) {
		if (!BufferCacheTestAccess::Download(buffers, page, Page)) {
			return "the page of the replayed store could not be read back";
		}
	} else {
		renderer.ApplyReplayedWrites();
	}
	uint32_t memory = 0;
	if (!Memory::TryReadBacking(stored, &memory, sizeof(memory)) || memory != GameValue) {
		return order == LaterGpuNote::ThenReadBack
		           ? "a readback of the page put the GPU copy back over a replayed store that a later GPU note covered"
		           : "applying a replayed store that a later GPU note covered read the page back over the store";
	}
	if (!Memory::TryWriteBacking(stored, &stale, sizeof(stale))) {
		return "could not overwrite the guest copy of the replayed store";
	}
	buffers.NoteGpuWrites(stored, sizeof(GameValue));
	if (!BufferCacheTestAccess::Download(buffers, stored, sizeof(GameValue))) {
		return "the GPU copy of the replayed store could not be read back";
	}
	if (!Memory::TryReadBacking(stored, &memory, sizeof(memory)) || memory != GameValue) {
		return "a replayed store that a later GPU note covered did not reach the GPU copy";
	}
	return nullptr;
}

const char* GpuLabelOrderedAfterQueuedReplayedStore(CommandScheduler& scheduler, RenderContext& renderer,
                                                  BufferCache& buffers, uint64_t page) {
	namespace Memory        = Libs::LibKernel::Memory;
	const auto     label    = page + 0x460;
	const uint32_t cleared  = 0;
	const uint32_t signaled = 1;
	if (!Memory::TryWriteBacking(label, &cleared, sizeof(cleared))) {
		return "could not write initial label backing";
	}
	buffers.InvalidateMemory(page, Page, false);
	(void)buffers.ObtainRange(page, 2 * BufferCache::CACHING_PAGESIZE, false, false);
	if (buffers.IsRegionCpuDirty(page, Page)) {
		return "a buffer read did not leave the label page clean";
	}
	buffers.NoteGpuWrites(page, 64);
	if (!buffers.IsRegionGpuModified(label, sizeof(cleared)) || !buffers.NoGpuBytesNow(label, sizeof(cleared))) {
		return "a GPU write of one line did not leave the label dword GPU-dirty elsewhere";
	}
	if (!Memory::TryWriteBacking(label, &cleared, sizeof(cleared))) {
		return "the replayed store could not reach the label backing";
	}
	renderer.PublishReplayedWrite(label, sizeof(cleared));
	BufferCache::GpuLabelToken token {};
	if (!buffers.WriteGpuLabel(label, &signaled, sizeof(signaled), &token)) {
		return "WriteGpuLabel refused the GPU-ordered label after a queued replayed store";
	}
	renderer.ApplyReplayedWrites();
	const auto tick = scheduler.CurrentTick();
	scheduler.Flush();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	buffers.CompleteGpuLabel(token);
	uint32_t memory = 0;
	if (!Memory::TryReadBacking(label, &memory, sizeof(memory)) || memory != signaled) {
		return "a queued replayed store ran after WriteGpuLabel and dropped the newer GPU label from backing";
	}
	if (!Memory::TryWriteBacking(label, &cleared, sizeof(cleared))) {
		return "could not clear backing before reading back GPU copy";
	}
	buffers.NoteGpuWrites(label, sizeof(signaled));
	if (!BufferCacheTestAccess::Download(buffers, label, sizeof(signaled))) {
		return "the GPU copy of the label could not be read back";
	}
	if (!Memory::TryReadBacking(label, &memory, sizeof(memory)) || memory != signaled) {
		return "a queued replayed store overwrote the newer GPU label in the GPU mirror";
	}
	return nullptr;
}

const char* WaitLabelOrderedAfterQueuedReplayedStore(CommandScheduler& scheduler, RenderContext& renderer,
                                                   BufferCache& buffers, uint64_t page) {
	namespace Memory        = Libs::LibKernel::Memory;
	const auto     label    = page + 0x480;
	const uint32_t cleared  = 0;
	const uint32_t signaled = 1;
	if (!Memory::TryWriteBacking(label, &cleared, sizeof(cleared))) {
		return "could not write initial wait-label backing";
	}
	buffers.InvalidateMemory(page, Page, false);
	(void)buffers.ObtainRange(page, 2 * BufferCache::CACHING_PAGESIZE, false, false);
	buffers.NoteGpuWrites(page, 64);
	if (!buffers.IsRegionGpuModified(label, sizeof(cleared)) || !buffers.NoGpuBytesNow(label, sizeof(cleared))) {
		return "wait-label page setup did not leave label GPU-dirty without GPU bytes";
	}
	if (!Memory::TryWriteBacking(label, &cleared, sizeof(cleared))) {
		return "the replayed store could not reach the wait-label backing";
	}
	renderer.PublishReplayedWrite(label, sizeof(cleared));
	const auto tick = scheduler.CurrentTick();
	scheduler.DeferLabelWrite([] {}, label, sizeof(signaled), signaled);
	if (!scheduler.FindPendingLabel(label, sizeof(signaled)).has_value()) {
		return "DeferLabelWrite did not leave a pending label for MaterializeWaitLabels";
	}
	buffers.NoteWaitLabel(label, sizeof(signaled), tick);
	buffers.MaterializeWaitLabels(label, sizeof(signaled));
	if (buffers.NoGpuBytesNow(label, sizeof(signaled))) {
		return "MaterializeWaitLabels did not mark the materialized wait label GPU-written";
	}
	renderer.ApplyReplayedWrites();
	const auto flush_tick = scheduler.CurrentTick();
	scheduler.Flush();
	scheduler.Wait(flush_tick);
	scheduler.WaitPriorityOperations(flush_tick);
	if (!BufferCacheTestAccess::Download(buffers, label, sizeof(signaled))) {
		return "the materialized wait label could not be read back";
	}
	uint32_t memory = 0;
	if (!Memory::TryReadBacking(label, &memory, sizeof(memory)) || memory != signaled) {
		return "MaterializeWaitLabels applied a queued replayed store after materializing the newer label";
	}
	return nullptr;
}

const char* CleanupLabelOrderPage(RenderContext& renderer, BufferCache& buffers, uint64_t page, const char* failure) {
	if (buffers.IsRegionGpuModified(page, Page) && !BufferCacheTestAccess::Download(buffers, page, Page)) {
		return failure != nullptr ? failure : "the label page could not be cleaned after testing label order";
	}
	renderer.ApplyReplayedWrites();
	if (failure == nullptr && buffers.IsRegionGpuModified(page, Page)) {
		return "the label page stayed GPU-dirty after cleanup";
	}
	return failure;
}

const char* CheckGpuLabelOrderedAfterQueuedReplayedStore(CommandScheduler& scheduler, RenderContext& renderer,
                                                       BufferCache& buffers, uint64_t page) {
	return CleanupLabelOrderPage(renderer, buffers, page,
	                             GpuLabelOrderedAfterQueuedReplayedStore(scheduler, renderer, buffers, page));
}

const char* CheckWaitLabelOrderedAfterQueuedReplayedStore(CommandScheduler& scheduler, RenderContext& renderer,
                                                        BufferCache& buffers, uint64_t page) {
	return CleanupLabelOrderPage(renderer, buffers, page,
	                             WaitLabelOrderedAfterQueuedReplayedStore(scheduler, renderer, buffers, page));
}

const char* CheckReplayedStoreAcrossGpuNote(RenderContext& renderer, BufferCache& buffers, uint64_t page, LaterGpuNote order) {
	const auto* failure = ReplayedStoreAcrossGpuNote(renderer, buffers, page, order);
	if (buffers.IsRegionGpuModified(page, Page) && !BufferCacheTestAccess::Download(buffers, page, Page)) {
		return failure != nullptr ? failure : "the page of the replayed store could not be read back";
	}
	renderer.ApplyReplayedWrites();
	if (failure == nullptr && buffers.IsRegionGpuModified(page, Page)) {
		return "the page of the replayed store stayed GPU-dirty after its readback";
	}
	return failure;
}

const char* CheckMarkAheadStillMarks(BufferCache& buffers, uint64_t block) {
	buffers.InvalidateFaultedPage(block + Page);
	buffers.InvalidateFaultedPage(block + 2 * Page);
	if (!buffers.IsRegionCpuDirty(block + 3 * Page, Page) || !buffers.IsRegionCpuDirty(block + Block - Page, Page)) {
		return "a write fault after a CPU-dirty page no longer marked the rest of its block";
	}
	return nullptr;
}

const char* CheckMarkAheadStopsBeforeGpuDirtyPage(BufferCache& buffers, uint64_t block) {
	(void)buffers.ObtainRange(block, Block, false, false);
	if (buffers.IsRegionCpuDirty(block, Block)) {
		return "the third block did not start CPU-clean";
	}
	(void)buffers.ObtainRange(block + 5 * Page, 64, true);
	if (!buffers.IsRegionGpuModified(block + 5 * Page, Page)) {
		return "the fifth page was not marked GPU-dirty before write-fault mark-ahead";
	}
	buffers.InvalidateFaultedPage(block + Page);
	if (!buffers.IsRegionCpuDirty(block + Page, Page) || buffers.IsRegionCpuDirty(block + 2 * Page, Page)) {
		return "the first isolated write fault marked past its page";
	}
	buffers.InvalidateFaultedPage(block + 2 * Page);
	if (!buffers.IsRegionCpuDirty(block + 2 * Page, Page) || !buffers.IsRegionCpuDirty(block + 3 * Page, Page) ||
	    !buffers.IsRegionCpuDirty(block + 4 * Page, Page)) {
		return "a write fault in a GPU-dirty block did not mark the clean prefix ahead";
	}
	if (!buffers.IsRegionGpuModified(block + 5 * Page, Page)) {
		return "marking the clean prefix ahead cleared the GPU-dirty page";
	}
	if (buffers.IsRegionCpuDirty(block + 6 * Page, Block - 6 * Page)) {
		return "marking the clean prefix ahead crossed past the GPU-dirty page";
	}
	buffers.InvalidateFaultedPage(block + 6 * Page);
	if (!buffers.IsRegionCpuDirty(block + 6 * Page, Page) || buffers.IsRegionCpuDirty(block + 7 * Page, Page)) {
		return "a write fault directly after a GPU-dirty page marked ahead";
	}
	buffers.InvalidateFaultedPage(block + 7 * Page);
	if (!buffers.IsRegionCpuDirty(block + 8 * Page, Page) || !buffers.IsRegionCpuDirty(block + Block - Page, Page) ||
	    !buffers.IsRegionGpuModified(block + 5 * Page, Page)) {
		return "a write fault after a clean page trailing a GPU-dirty page did not mark the clean tail";
	}
	const std::array<uint8_t, Page> zero {};
	if (!buffers.WriteAroundGpuWrites(block + 5 * Page, zero.data(), zero.size()) ||
	    buffers.IsRegionGpuModified(block + 5 * Page, Page)) {
		return "the GPU-dirty blocker page could not be cleared";
	}
	return nullptr;
}

const char* CheckPartialReadbackCleansGpuLines(BufferCache& buffers, uint64_t block) {
	const auto page = block;
	(void)buffers.ObtainRange(page, 64, true);
	(void)buffers.ObtainRange(page + 128, 64, true);
	if (buffers.NoGpuBytesNow(page, 64) || buffers.NoGpuBytesNow(page + 128, 64)) {
		return "GPU-written lines on a page did not stay marked dirty";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page, 64, page, page + Page);
	if (!buffers.NoGpuBytesNow(page, 64)) {
		return "a read back line on a partially dirty page kept its GPU line bit";
	}
	if (buffers.NoGpuBytesNow(page + 128, 64) || !buffers.IsRegionGpuModified(page, Page)) {
		return "clearing one GPU line cleared another dirty line on the same page";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page + 128, 64, page, page + Page);
	if (!buffers.NoGpuBytesNow(page + 128, 64) || buffers.IsRegionGpuModified(page, Page)) {
		return "clearing the final GPU line left the page dirty";
	}
	return nullptr;
}

const char* CheckSubLineGpuPrecision(BufferCache& buffers, uint64_t block) {
	const auto page = block;
	(void)buffers.ObtainRange(page, 4, true);
	if (buffers.NoGpuBytesNow(page, 4)) {
		return "a 4-byte GPU write did not mark its own dword dirty";
	}
	if (!buffers.NoGpuBytesNow(page + 4, 4) || !buffers.NoGpuBytesNow(page + 16, 16)) {
		return "a 4-byte GPU write stained neighbouring clean dwords in the same 64-byte line";
	}
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, page + 3, 2);
	if (buffers.NoGpuBytesNow(page, 4) || buffers.NoGpuBytesNow(page + 4, 4) || !buffers.NoGpuBytesNow(page + 8, 4)) {
		return "an unaligned GPU write missed a straddled dword or stained the next dword";
	}
	(void)buffers.ObtainRange(page + 64, 64, true);
	if (buffers.NoGpuBytesNow(page + 64, 32) || buffers.NoGpuBytesNow(page + 96, 32)) {
		return "a full 64-byte GPU write did not mark both halves dirty";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page + 64, 32, page, page + Page);
	if (!buffers.NoGpuBytesNow(page + 64, 32) || buffers.NoGpuBytesNow(page + 96, 32)) {
		return "cleaning half of a full 64-byte dirty line lost exact dword state";
	}
	(void)buffers.ObtainRange(page + 128, 4, true);
	if (!buffers.NoGpuBytesNow(page + 132, 4)) {
		return "a new partial write did not leave the adjacent dword clean";
	}
	(void)buffers.ObtainRange(page + 128, 64, true);
	if (buffers.NoGpuBytesNow(page + 132, 4) || buffers.NoGpuBytesNow(page + 188, 4)) {
		return "upgrading a partial line to a full 64-byte write left dwords clean";
	}
	(void)buffers.ObtainRange(page + 192, 32, true);
	(void)buffers.ObtainRange(page + 256, 32, true);
	BufferCacheTestAccess::SubtractGpuRangeOnly(buffers, page + 192, 32);
	if (buffers.NoGpuBytesNow(page + 192, 32)) {
		return "subtracting modified range cleared current GPU line before follower completion";
	}
	BufferCacheTestAccess::CompleteFollowerPage(buffers, page);
	if (!buffers.NoGpuBytesNow(page + 192, 32) || buffers.NoGpuBytesNow(page + 256, 32)) {
		return "a partial-page follower cleanup failed to clear only the downloaded range";
	}
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page, Page, page, page + Page);
	if (!buffers.NoGpuBytesNow(page, Page) || buffers.IsRegionGpuModified(page, Page)) {
		return "clearing the entire sub-line test page left GPU dirty state behind";
	}
	return nullptr;
}

const char* CheckLargeGpuLineRangeClears(BufferCache& buffers) {
	constexpr uint64_t LargeBase = 0x4000000000ull;
	constexpr uint64_t LargeSize = ((uint64_t {1} << 16u) + 1u) * Page;
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, LargeBase, LargeSize);
	if (buffers.NoGpuBytesNow(LargeBase, 4) || buffers.NoGpuBytesNow(LargeBase + LargeSize - 4, 4)) {
		return "a large GPU write range did not report dirty across its span";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, LargeBase, LargeSize - Page);
	if (!buffers.NoGpuBytesNow(LargeBase, 4)) {
		return "a cleared prefix of a large GPU write range remained marked dirty";
	}
	if (buffers.NoGpuBytesNow(LargeBase + LargeSize - 4, 4)) {
		return "demoting a large GPU write range lost the remaining dirty tail page";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, LargeBase + LargeSize - Page, Page);
	if (!buffers.NoGpuBytesNow(LargeBase + LargeSize - 4, 4)) {
		return "clearing the tail page of a demoted large GPU write range left it dirty";
	}
	return nullptr;
}

const char* CheckGpuDwordSlotReclamation(BufferCache& buffers) {
	constexpr uint64_t StartPage = 0x5000000000ull >> 12u;
	constexpr auto     bucket_of = [](uint64_t page) {
		return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 50u) & ~size_t {7};
	};
	const size_t             target_bucket = bucket_of(StartPage);
	std::array<uint64_t, 17> pages {};
	size_t                   found = 0;
	for (uint64_t page = StartPage; found < pages.size(); ++page) {
		if (bucket_of(page) == target_bucket) {
			pages[found++] = page;
		}
	}
	for (size_t i = 0; i < 16u; ++i) {
		const auto addr = pages[i] << 12u;
		BufferCacheTestAccess::NoteLargeGpuRange(buffers, addr, 4);
		if (buffers.NoGpuBytesNow(addr, 4) || !buffers.NoGpuBytesNow(addr + 4, 4)) {
			return "clearing pages did not reclaim GpuDwordSlot entries for later colliding pages";
		}
		BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, addr, Page);
		if (!buffers.NoGpuBytesNow(addr, Page)) {
			return "clearing a partial-dirty page left GPU dirty state behind";
		}
	}
	for (size_t i = 0; i < 16u; ++i) {
		const auto addr = pages[i] << 12u;
		BufferCacheTestAccess::NoteLargeGpuRange(buffers, addr, 4);
		if (!buffers.NoGpuBytesNow(addr + 4, 4)) {
			return "partial dirty page lost 4-byte precision before full-line upgrade";
		}
		BufferCacheTestAccess::NoteLargeGpuRange(buffers, addr, 64);
		BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, addr + 64, 64);
		if (buffers.NoGpuBytesNow(addr, 64) || !buffers.NoGpuBytesNow(addr + 64, 64)) {
			return "full-line upgrade reclamation corrupted kept full-line state";
		}
	}
	const auto extra = pages[16] << 12u;
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, extra, 4);
	if (buffers.NoGpuBytesNow(extra, 4) || !buffers.NoGpuBytesNow(extra + 4, 4)) {
		return "full-line upgrade did not reclaim GpuDwordSlot entries for another colliding page";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, extra, Page);
	for (size_t i = 0; i < 16u; ++i) {
		BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, pages[i] << 12u, Page);
	}
	return nullptr;
}

const char* CheckGpuLineTableRecoveryAndEverIsolation(BufferCache& buffers) {
	constexpr uint64_t StartPage = 0x7000000000ull >> 12u;
	constexpr size_t   SlotMask  = (size_t {1} << 20u) - 1u;
	constexpr auto     bucket_of = [](uint64_t page) {
		return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u) & SlotMask;
	};
	const size_t             target_bucket = bucket_of(StartPage);
	std::array<uint64_t, 36> pages {};
	size_t                   found = 0;
	for (uint64_t page = StartPage; found < pages.size(); ++page) {
		if (bucket_of(page) == target_bucket) {
			pages[found++] = page;
		}
	}
	const auto live_addr = pages[0] << 12u;
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, live_addr, 4);
	if (buffers.NoGpuBytesNow(live_addr, 4) || !buffers.NoGpuBytesNow(live_addr + 4, 4)) {
		return "live page did not preserve partial-line precision before compaction";
	}
	for (size_t i = 1; i <= 34u; ++i) {
		const auto addr = pages[i] << 12u;
		BufferCacheTestAccess::NoteLargeGpuRange(buffers, addr, 64);
		BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, addr, Page);
	}
	const auto new_addr = pages[35] << 12u;
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, new_addr, 4);
	if (buffers.NoGpuBytesNow(live_addr, 4) || !buffers.NoGpuBytesNow(live_addr + 4, 4)) {
		return "dead-slot compaction lost live page partial-line dword precision";
	}
	if (buffers.NoGpuBytesNow(new_addr, 4) || !buffers.NoGpuBytesNow(new_addr + 4, 4)) {
		return "dead-slot compaction failed to reclaim probe window for a new colliding page";
	}
	if (buffers.NeverGpuWritten(live_addr + 4, 4)) {
		return "dead-slot compaction did not conservatively disable NeverGpuWritten";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, live_addr, Page);
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, new_addr, Page);
	if (!buffers.NoGpuBytesNow(live_addr, Page) || !buffers.NoGpuBytesNow(new_addr, Page)) {
		return "clearing compacted colliding pages left GPU dirty state behind";
	}
	constexpr uint64_t LargeBase  = 0x9000000000ull;
	constexpr uint64_t LargeSize  = ((uint64_t {1} << 10u) + 1u) * Page;
	constexpr uint64_t LargeStep  = LargeSize + Page;
	for (uint64_t i = 0; i < 520u; ++i) {
		const auto base = LargeBase + i * LargeStep;
		BufferCacheTestAccess::NoteLargeGpuRange(buffers, base, LargeSize);
		BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, base, LargeSize);
	}
	const auto probe_clean = 0x8000000000ull;
	const auto probe_dirty = 0x8000010000ull;
	if (!buffers.NoGpuBytesNow(probe_clean, 4)) {
		return "saturating ever-written large ranges poisoned NoGpuBytesNow on clean memory";
	}
	BufferCacheTestAccess::NoteLargeGpuRange(buffers, probe_dirty, 4);
	if (buffers.NoGpuBytesNow(probe_dirty, 4) || !buffers.NoGpuBytesNow(probe_dirty + 4, 4)) {
		return "NoGpuBytesNow lost precision after ever-written large range saturation";
	}
	if (buffers.NeverGpuWritten(probe_clean, 4)) {
		return "NeverGpuWritten did not conservatively return false after ever-written range saturation";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, probe_dirty, Page);
	if (!buffers.NoGpuBytesNow(probe_dirty, Page)) {
		return "clearing probe page after ever-written range saturation left it dirty";
	}
	return nullptr;
}

const char* CheckCallBytesRefuseGpuWrites(RenderContext& renderer, BufferCache& buffers, uint64_t block) {
	const auto written = block + Block - Page;
	const auto clean   = block + Block - 2 * Page;
	std::array<uint32_t, 2> words {};
	GuestReadLog            refused;
	GuestReadLog            read;
	refused.Clear();
	read.Clear();
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	const bool clean_read = read.ReadCallBytes(clean, words);
	(void)buffers.ObtainRange(written, 64, true);
	const bool written_read = refused.ReadCallBytes(written, words);
	Libs::LibKernel::Memory::InstallGpuResources(nullptr);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, written, Page, written, written + Page);
	if (written_read || !refused.Failed() || refused.Refusal() != AheadRefusal::Calls) {
		return "call bytes in a range the GPU may write were read ahead";
	}
	if (!clean_read || read.Failed()) {
		return "call bytes in a region the GPU does not write were refused";
	}
	if (buffers.IsRegionGpuModified(written, Page)) {
		return "the call-byte check left its page GPU-dirty";
	}
	return nullptr;
}

const char* CheckQueryAroundBackingPageMatchesLegacy(RenderContext& renderer, BufferCache& buffers, uint64_t block) {
	const auto written = block + Block - Page;
	const auto clean   = block + Block - 2 * Page;
	if (Libs::LibKernel::Memory::CurrentAroundBackingEpoch().valid) {
		return "CurrentAroundBackingEpoch reported valid before InstallGpuResources";
	}
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	const auto off_thread_epoch = Libs::LibKernel::Memory::CurrentAroundBackingEpoch();
	const auto clean_q          = Libs::LibKernel::Memory::QueryAroundBackingPage(clean + 16);
	const bool clean_fault      = Libs::LibKernel::Memory::MayFaultOnGpuRead(clean, Page);
	const auto* clean_back      = Libs::LibKernel::Memory::FindAroundBackingPage(clean + 16);
	const auto* single_ptr      = static_cast<const uint8_t*>(Libs::LibKernel::Memory::FindBackingPointer(block + 16, 64));
	const auto* span_ptr        = static_cast<const uint8_t*>(Libs::LibKernel::Memory::FindBackingPointer(block + 16, 0x5000));
	(void)buffers.ObtainRange(written, 64, true);
	const auto written_q        = Libs::LibKernel::Memory::QueryAroundBackingPage(written + 16);
	const bool written_fault    = Libs::LibKernel::Memory::MayFaultOnGpuRead(written, Page);
	const auto* written_back    = Libs::LibKernel::Memory::FindAroundBackingPage(written + 16);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, written, Page, written, written + Page);
	const auto cleared_q        = Libs::LibKernel::Memory::QueryAroundBackingPage(written + 16);
	const bool cleared_fault    = Libs::LibKernel::Memory::MayFaultOnGpuRead(written, Page);
	Libs::LibKernel::Memory::InstallGpuResources(nullptr);
	if (off_thread_epoch.valid) {
		return "CurrentAroundBackingEpoch reported valid off the GPU thread";
	}
	if (single_ptr == nullptr || span_ptr == nullptr || single_ptr != span_ptr) {
		return "FindBackingPointer single-page fast path disagreed with multi-page scan";
	}
	if (clean_q.gpu_owned != clean_fault || clean_q.gpu_owned || clean_q.backing != clean_back ||
	    clean_q.backing != nullptr) {
		return "QueryAroundBackingPage disagreed with legacy queries on a clean page";
	}
	if (written_q.gpu_owned != written_fault || !written_q.gpu_owned || written_q.backing != written_back) {
		return "QueryAroundBackingPage disagreed with legacy queries on a GPU-written page";
	}
	if (cleared_q.gpu_owned != cleared_fault || cleared_q.gpu_owned || cleared_q.backing != nullptr) {
		return "QueryAroundBackingPage stayed GPU-owned after clearing the GPU range";
	}
	if (buffers.IsRegionGpuModified(written, Page)) {
		return "the QueryAroundBackingPage check left its page GPU-dirty";
	}
	return nullptr;
}

const char* CheckWrittenMemoLockElisionAndLabelInvalidation(BufferCache& buffers, uint64_t block) {
	const auto     range_a    = block + 11 * Page;
	const auto     range_b    = block + 12 * Page;
	const auto     label_addr = range_a + 16;
	constexpr uint32_t Sentinel = 0x13572468u;
	constexpr uint32_t LabelVal = 0x24681357u;
	Libs::LibKernel::Memory::WriteBacking(label_addr, &Sentinel, sizeof(Sentinel));

	const auto first  = buffers.ObtainRange(range_a, 256, true);
	const auto second = buffers.ObtainRange(range_a, 256, true);
	if (first != second || !buffers.IsRegionGpuModified(range_a, 256) || !buffers.HasGpuDirtyBytes(range_a, 256)) {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
		return "repeated written ObtainRange did not stay GPU-modified on WrittenMemo fast path";
	}

	BufferCache::GpuLabelToken token {};
	if (!buffers.WriteGpuLabel(label_addr, &LabelVal, sizeof(LabelVal), &token) || token.seq == 0) {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
		return "WriteGpuLabel did not arm a pending label on a memoized written range";
	}
	(void)buffers.ObtainRange(range_a, 256, true);
	buffers.CompleteGpuLabel(token);
	uint32_t backing = 0;
	if (!Libs::LibKernel::Memory::TryReadBacking(label_addr, &backing, sizeof(backing)) || backing != Sentinel ||
	    !buffers.HasGpuDirtyBytes(label_addr, sizeof(uint32_t))) {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
		return "ObtainRange on a memoized written range failed to invalidate a pending GPU label";
	}

	(void)buffers.ObtainRange(range_b, 256, true);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_b, Page, range_b, range_b + Page);
	if (!buffers.IsRegionGpuModified(range_a, 256)) {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
		return "an unrelated Subtract cleared GPU-modified tracking on range_a";
	}
	(void)buffers.ObtainRange(range_a, 256, true);
	(void)buffers.ObtainRange(range_a, 256, true);
	if (!buffers.IsRegionGpuModified(range_a, 256) || !buffers.HasGpuDirtyBytes(range_a, 256)) {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
		return "ObtainRange after unrelated Subtract lost GPU-modified state";
	}

	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
	if (buffers.IsRegionGpuModified(range_a, Page)) {
		return "clearing range_a left GPU-modified tracking behind";
	}
	(void)buffers.ObtainRange(range_a, 256, true);
	const bool readded = buffers.IsRegionGpuModified(range_a, 256) && buffers.HasGpuDirtyBytes(range_a, 256);
	BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, range_a, Page, range_a, range_a + Page);
	if (!readded) {
		return "ObtainRange after clearing its own range did not re-add GPU-modified tracking";
	}
	if (buffers.IsRegionGpuModified(range_a, Page) || buffers.IsRegionGpuModified(range_b, Page)) {
		return "the WrittenMemo lock-elision check left GPU-dirty pages behind";
	}
	return nullptr;
}

const char* CheckReadAheadReachesPagesBelow(CommandScheduler& scheduler, BufferCache& buffers, uint64_t block) {
	const auto below = block + 8 * Page;
	const auto fault = block + 10 * Page + 16;
	const auto clear = [&] {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, below, 4 * Page, below, below + 4 * Page);
	};
	(void)buffers.ObtainRange(below, 3 * Page, true);
	buffers.CommitWriteTicks();
	scheduler.Flush();
	const auto descending = BufferCacheTestAccess::ReadAhead(buffers, fault, 1);
	if (descending[0] != below || descending[0] + descending[1] < fault + 1) {
		clear();
		return "a guest fault did not read back the GPU-written pages below it";
	}
	BufferCacheTestAccess::ClearGpuRangeAndForget(buffers, block + 9 * Page, Page);
	const auto gap = BufferCacheTestAccess::ReadAhead(buffers, fault, 1);
	if (gap[0] != fault) {
		clear();
		return "reading back below a guest fault crossed a page the GPU did not write";
	}
	clear();
	const auto untouched = BufferCacheTestAccess::ReadAhead(buffers, fault, 1);
	if (untouched[0] != fault || untouched[1] != 1) {
		return "a guest fault on a clean page did not read only its own bytes";
	}
	if (buffers.IsRegionGpuModified(below, 4 * Page)) {
		return "the read-behind check left its pages GPU-dirty";
	}
	return nullptr;
}

const char* CheckReadAheadSkipsUnsubmittedFault(CommandScheduler& scheduler, BufferCache& buffers, uint64_t block) {
	const auto p0 = block + 8 * Page;
	const auto p2 = p0 + 2 * Page;
	const auto clear = [&] {
		BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, p0, 4 * Page, p0, p0 + 4 * Page);
	};
	(void)buffers.ObtainRange(p0, 2 * Page, true);
	buffers.CommitWriteTicks();
	scheduler.Flush();
	(void)buffers.ObtainRange(p2, 2 * Page, true);
	const auto unsubmitted = BufferCacheTestAccess::ReadAhead(buffers, p2 + 16, 1);
	if (unsubmitted[0] != p2 + 16 || unsubmitted[1] != 1) {
		clear();
		return "ReadAheadRange expanded an unsubmitted current-tick fault beyond its requested range";
	}
	const auto submitted = BufferCacheTestAccess::ReadAhead(buffers, p0 + 16, 1);
	if (submitted[0] != p0 + 16 || submitted[0] + submitted[1] != p2) {
		clear();
		return "ReadAheadRange did not expand submitted pages up to the unsubmitted boundary";
	}
	clear();
	if (buffers.IsRegionGpuModified(p0, 4 * Page)) {
		return "ReadAheadRange unsubmitted check left GPU-dirty pages behind";
	}
	return nullptr;
}

const char* CheckCpReadAheadStopsAtLimitCleanAndUnsubmitted(CommandScheduler& scheduler, BufferCache& buffers,
                                                             uint64_t base) {
	const auto p0 = base;
	const auto p1 = base + Page;
	const auto p2 = base + 2 * Page;
	const auto p3 = base + 3 * Page;
	const auto p4 = base + 4 * Page;
	const auto far_limit = base + 6 * Page;
	const auto submit_and_wait = [&] {
		const auto tick = scheduler.CurrentTick();
		scheduler.Finish();
		while (scheduler.SubmittedTick() < tick) {
			std::this_thread::yield();
		}
	};
	const auto finish = [&](const char* failure) -> const char* {
		for (const auto page: {p0, p1, p2, p4}) {
			BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page, Page, page, page + Page);
		}
		if (failure != nullptr) {
			return failure;
		}
		if (buffers.IsRegionGpuModified(base, 5 * Page)) {
			return "CP read-ahead test left GPU-dirty pages behind";
		}
		return nullptr;
	};
	for (const auto page: {p0, p1, p2, p4}) {
		(void)buffers.ObtainRange(page, 64, true);
	}
	buffers.CommitWriteTicks();
	submit_and_wait();
	if (BufferCacheTestAccess::ReadAheadCp(buffers, p0 + 16, 1, far_limit) != p3 - (p0 + 16)) {
		return finish("CP read-ahead did not coalesce contiguous submitted pages or crossed a clean page");
	}
	if (BufferCacheTestAccess::ReadAheadCp(buffers, p0 + 16, 1, p2) != p2 - (p0 + 16) ||
	    BufferCacheTestAccess::ReadAheadCp(buffers, p0 + 16, 1, p1) != 1u) {
		return finish("CP read-ahead exceeded forward_limit");
	}
	(void)buffers.ObtainRange(p2, 64, true);
	buffers.CommitWriteTicks();
	if (BufferCacheTestAccess::ReadAheadCp(buffers, p0 + 16, 1, far_limit) != p2 - (p0 + 16)) {
		return finish("CP read-ahead crossed into an unsubmitted page");
	}
	if (BufferCacheTestAccess::ReadAheadCp(buffers, p2 + 16, 1, far_limit) != 1u) {
		return finish("CP read-ahead expanded from an unsubmitted faulting page");
	}
	submit_and_wait();
	scheduler.DeferPriorityOperation([] {}, p1, Page);
	const auto capped = BufferCacheTestAccess::ReadAheadCp(buffers, p0 + 16, 1, far_limit);
	const auto priority_tick = scheduler.CurrentTick();
	submit_and_wait();
	scheduler.WaitPriorityOperations(priority_tick);
	if (capped != 1u) {
		return finish("CP read-ahead crossed into a page with a pending guest operation");
	}
	return finish(nullptr);
}

int Report(const char* failure) {
	if (failure == nullptr) {
		return 0;
	}
	std::fprintf(stderr, "kyty_shim_buffer_cache_pages: FAILED: %s\n", failure);
	return 1;
}

const char* CheckSplitBufferBounds(GraphicContext& graphics, CommandScheduler& scheduler) {
	constexpr auto bank = GuestMirror::WindowSize;
	const std::array sizes {2 * bank};
	GuestMirror mirror(graphics, sizes, 0, sizes.front(), bank);
	if (mirror.Size() != sizes.front() || !mirror.MapWindows(0, sizes.front(), true)) {
		return "could not map two windows of a split mirror";
	}
	const auto left = mirror.Storage(0);
	const auto right = mirror.Storage(bank);
	if (!left.buffer || !right.buffer || left.buffer == right.buffer) return "the mirror did not split";
	const Buffer first(graphics, scheduler, 0, bank, MirrorWindow {left.buffer, left.address, 0, &mirror});
	const Buffer second(graphics, scheduler, bank, bank, MirrorWindow {right.buffer, right.address, bank, &mirror});
	if (!first.IsInBounds(bank - Page, Page) || !second.IsInBounds(bank, Page)) return "a buffer rejected its own page";
	if (first.IsInBounds(bank, Page) || second.IsInBounds(bank - Page, Page)) return "a buffer accepted another buffer's page";
	if (first.Offset(bank - Page) != bank - Page || second.Offset(bank) != 0 || second.Offset(2 * bank - Page) != bank - Page)
		return "a buffer offset includes the preceding storage";
	if (first.GuestAddress(bank - Page) != bank - Page || second.GuestAddress(0) != bank || second.GuestAddress(bank - Page) != 2 * bank - Page)
		return "a local offset resolved to the wrong guest page";
	if (first.Offset(bank) != UINT64_MAX || second.Offset(bank - Page) != UINT64_MAX ||
	    first.GuestAddress(bank) != UINT64_MAX || second.GuestAddress(UINT64_MAX) != UINT64_MAX)
		return "a buffer translated an offset outside its storage";
	return nullptr;
}

const char* CheckReadViewKeepsMirrorInUse(RenderContext& renderer, uint64_t address) {
	namespace IR = ShaderRecompiler::IR;
	auto& executor = renderer.GetRenderExecutor();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& cache = renderer.GetBufferCache();
	auto& mirror = *cache.GetGuestMirror();
	ShaderModule module;
	module.info.stage = ShaderType::Compute;
	module.info.info.buffers.push_back({.descriptor_index = 0, .read = true});
	module.info.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::Buffers)] = 1;
	IR::ResourceSnapshot snapshot;
	ShaderStageRuntime runtime {.module = &module, .resources = &snapshot};
	PreparedBindings prepared;
	prepared.runtime = &runtime;
	prepared.buffer_sources.push_back({address, Block});
	prepared.shader_data.resize(module.info.bindings.ShaderDataDwords());
	const auto tick = scheduler.CurrentTick();
	executor.RebindBuffers(prepared);
	const auto view = prepared.buffers.front();
	scheduler.Wait(tick);
	mirror.WaitIdle();
	mirror.Age(1);
	GuestMirror::Runs candidates;
	const auto covers_buffer = [&](uint64_t block) { return block <= address && address - block < mirror.BlockSize(); };
	mirror.PickCold(mirror.BlockSize(), 2, candidates, covers_buffer);
	if (candidates.empty()) return "the mirror eviction control could not find the unused block";
	module.info.stage = ShaderType::Pixel;
	executor.RebindBuffers(prepared);
	if (prepared.buffers.front() != view) return "graphics and compute returned different read-only mirror views";
	mirror.PickCold(mirror.BlockSize(), 2, candidates, covers_buffer);
	if (!candidates.empty()) return "a cross-tick reuse left an active mirror block eligible for eviction";
	return nullptr;
}

const char* CheckGuestHostViewSharedSlabCoalescing(CommandScheduler& scheduler, BufferCache& buffers) {
	const auto* view = buffers.GetGuestHostView();
	if (view == nullptr || !view->Enabled()) return nullptr;
	constexpr uint64_t Slice = Block;
	constexpr uint64_t Count = 64;
	constexpr uint64_t Total = Count * 2 * Slice;
	int64_t            phys  = -1;
	if (sceKernelAllocateDirectMemory(0, static_cast<int64_t>(sceKernelGetDirectMemorySize()), Total, Slice, 0, &phys) != 0) {
		return "could not allocate direct memory for the shared slab coalescing check";
	}
	void* mapped = nullptr;
	if (sceKernelMapDirectMemory(&mapped, Total, CpuReadWrite, 0, phys, 0) != 0 || mapped == nullptr) {
		sceKernelReleaseDirectMemory(phys, Total);
		return "could not map direct memory for the shared slab coalescing check";
	}
	const auto base = reinterpret_cast<uint64_t>(mapped);
	struct Guard {
		BufferCache& buffers;
		CommandScheduler& scheduler;
		uint64_t base;
		int64_t phys;
		uint64_t bytes;
		~Guard() {
			buffers.ForgetGuestMemory(base, bytes);
			const auto tick = scheduler.CurrentTick();
			scheduler.Wait(tick);
			scheduler.WaitPriorityOperations(tick);
			(void)buffers.ImportGeneration();
			(void)sceKernelMunmap(base, bytes);
			(void)sceKernelReleaseDirectMemory(phys, bytes);
		}
	} guard {buffers, scheduler, base, phys, Total};
	auto* const host = static_cast<uint8_t*>(mapped);
	for (uint64_t off = 0; off < Total; off += 4096) {
		const uint32_t value = 0x5a000000u + static_cast<uint32_t>(off);
		std::memcpy(host + off, &value, sizeof(value));
	}
	for (uint64_t i = 0; i < Count; ++i) {
		buffers.ImportGuestMemory(base + (i * 2) * Slice, Slice);
	}
	if (!view->Overlaps(base + 2 * Slice, Slice)) {
		return "queued guest imports did not register overlap before publish";
	}
	(void)buffers.ImportGeneration();
	for (uint64_t i = 0; i < Count; ++i) {
		const auto slice_addr = base + (i * 2) * Slice;
		const auto gpu_addr   = view->Lookup(slice_addr);
		if (gpu_addr == 0) {
			return "published shared slab slice did not populate page table entry";
		}
		if (view->Lookup(slice_addr + Page) != gpu_addr + Page) {
			return "published shared slab slice page table entry was not contiguous";
		}
	}
	std::set<VkBuffer> unique_buffers;
	view->ForEachSource(base, Total, [&](uint64_t, uint64_t, vk::Buffer buffer, uint64_t) {
		unique_buffers.insert(static_cast<VkBuffer>(buffer));
	});
#ifndef _WIN32
	if (unique_buffers.empty() || unique_buffers.size() > 2) {
		return "strided populated slices did not coalesce into shared host-view slabs";
	}
#endif
	buffers.ForgetGuestMemory(base, Total);
	(void)buffers.ImportGeneration();
	if (view->Lookup(base) != 0) {
		return "forgotten shared slab slice left a non-zero page table entry";
	}
	return nullptr;
}

const char* CheckFormattedReadBufferUsesCacheWhenNoImageStarts(RenderContext& renderer, uint64_t address) {
	namespace IR = ShaderRecompiler::IR;
	auto& executor = renderer.GetRenderExecutor();
	auto& cache    = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	if (!cache.NoImageStartsAt(address)) return "clean address unexpectedly reported a registered image";
	ShaderModule module;
	module.info.stage = ShaderType::Pixel;
	module.info.info.buffers.push_back({.descriptor_index = 0, .read = true, .formatted = true});
	module.info.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::Buffers)] = 1;
	IR::ResourceSnapshot snapshot;
	ShaderStageRuntime runtime {.module = &module, .resources = &snapshot};
	PreparedBindings prepared;
	prepared.runtime = &runtime;
	prepared.buffer_sources.push_back({address, Page});
	prepared.shader_data.resize(module.info.bindings.ShaderDataDwords());
	const auto hits0 = executor.ReadOnlyBufferCacheHits();
	executor.RebindBuffers(prepared);
	const auto first_view = prepared.buffers.front();
	executor.RebindBuffers(prepared);
	const auto hits1 = executor.ReadOnlyBufferCacheHits();
	if (prepared.buffers.front() != first_view) return "formatted read-only buffer returned inconsistent cached view";
	if (hits1 <= hits0) return "formatted read-only buffer without image missed read-only cache";
	TextureCache::ImageDesc desc {};
	desc.info.data            = {address, Page};
	desc.info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
	desc.info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = vk::Extent3D {16u, 16u, 1u};
	desc.info.resources       = {.levels = 1u, .layers = 1u};
	desc.info.pitch           = 16u;
	desc.info.bytes_per_block = 4u;
	desc.info.tile_mode       = Prospero::TileMode::kLinear;
	desc.info.UpdateSize();
	desc.view_info.format     = vk::Format::eR8G8B8A8Unorm;
	desc.view_info.type       = vk::ImageViewType::e2D;
	desc.type                 = TextureCache::BindingType::Texture;
	const auto image_id = textures.FindImage(desc);
	if (!image_id) return "failed to register overlapping image for formatted buffer test";
	if (cache.NoImageStartsAt(address)) return "NoImageStartsAt ignored registered overlapping image";
	const auto hits2 = executor.ReadOnlyBufferCacheHits();
	executor.RebindBuffers(prepared);
	const auto hits3 = executor.ReadOnlyBufferCacheHits();
	if (hits3 != hits2) return "formatted read-only buffer hit cache despite overlapping registered image";
	const uint64_t clean_addr = address + Page;
	if (!cache.NoImageStartsAt(clean_addr)) return "clean adjacent address unexpectedly reported an image";
	prepared.buffer_sources[0] = {clean_addr, 2 * Page};
	const auto hits4 = executor.ReadOnlyBufferCacheHits();
	executor.RebindBuffers(prepared);
	executor.RebindBuffers(prepared);
	const auto hits5 = executor.ReadOnlyBufferCacheHits();
	if (hits5 <= hits4) return "multi-page formatted read-only buffer without image missed cache";
	return nullptr;
}

const char* CheckPriorityNotifyElisionAndCleanGuards(RenderContext& renderer, CommandScheduler& scheduler,
                                                     BufferCache& buffers, TextureCache& textures,
                                                     uint64_t address, uint64_t unrelated) {
	if (textures.OverlapsSurfaceMeta(address, 64)) return "OverlapsSurfaceMeta reported hit on clean address";
	if (textures.WriteBackTick(address, 64) != 0) return "WriteBackTick reported pending writeback on clean address";
	if (buffers.HasGpuDirtyBytes(address, 64)) return "HasGpuDirtyBytes reported dirty bytes on clean page";

	const uint64_t depth_addr = address;
	const uint64_t meta_addr  = address + Page;
	if (!renderer.MapMemory(depth_addr, 4 * Page)) {
		return "could not map depth target memory for HTILE metadata test";
	}
	TextureCache::ImageDesc desc {};
	desc.type                   = TextureCache::BindingType::DepthTarget;
	desc.info.data              = {depth_addr, 0};
	desc.info.pixel_format      = vk::Format::eD32Sfloat;
	desc.info.guest_format      = Prospero::BufferFormat::k32Float;
	desc.info.type              = Prospero::ImageType::kColor2D;
	desc.info.extent            = vk::Extent3D {16u, 16u, 1u};
	desc.info.resources         = {.levels = 1u, .layers = 1u};
	desc.info.pitch             = 16u;
	desc.info.bytes_per_block   = 4u;
	desc.info.samples           = 1u;
	desc.info.tile_mode         = Prospero::TileMode::kLinear;
	desc.info.metadata.range    = {meta_addr, Page};
	desc.info.metadata.kind     = ImageMetadataKind::Htile;
	desc.info.UpdateSize();
	desc.view_info.format       = vk::Format::eD32Sfloat;
	desc.view_info.type         = vk::ImageViewType::e2D;
	desc.view_info.aspect       = vk::ImageAspectFlagBits::eDepth;
	desc.view_info.level_count  = 1u;
	desc.view_info.layer_count  = 1u;
	desc.view_info.usage        = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	ImageId depth_id = textures.FindImage(desc);
	if (!depth_id) {
		renderer.UnmapMemory(depth_addr, 4 * Page);
		return "failed to create depth target for HTILE metadata test";
	}
	(void)textures.FindDepthTarget(depth_id, desc, nullptr, {1.0f, 0});
	if (!textures.OverlapsSurfaceMeta(meta_addr, 64)) {
		scheduler.Finish();
		renderer.UnmapMemory(depth_addr, 4 * Page);
		return "OverlapsSurfaceMeta missed registered HTILE range";
	}
	if (textures.OverlapsSurfaceMeta(unrelated, 64)) {
		scheduler.Finish();
		renderer.UnmapMemory(depth_addr, 4 * Page);
		return "OverlapsSurfaceMeta falsely matched unrelated page";
	}
	desc.info.metadata.range = {meta_addr, 2 * Page};
	(void)textures.FindDepthTarget(depth_id, desc, nullptr, {1.0f, 0});
	if (!textures.OverlapsSurfaceMeta(meta_addr + Page, 64)) {
		scheduler.Finish();
		renderer.UnmapMemory(depth_addr, 4 * Page);
		return "OverlapsSurfaceMeta missed expanded HTILE tail";
	}
	scheduler.Finish();
	renderer.UnmapMemory(depth_addr, 4 * Page);
	if (textures.OverlapsSurfaceMeta(meta_addr, 64)) {
		return "OverlapsSurfaceMeta stayed true after unmap";
	}

	const auto notifies0 = scheduler.PriorityNotifies();
	constexpr size_t Burst = 64;
	std::vector<size_t> order;
	order.reserve(Burst);
	for (size_t i = 0; i < Burst; ++i) {
		scheduler.DeferPriorityOperation([&order, i] { order.push_back(i); }, address, 4);
	}
	const auto tick = scheduler.CurrentTick();
	scheduler.Flush();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	const auto notifies_delta = scheduler.PriorityNotifies() - notifies0;
	if (order.size() != Burst) return "not all burst priority operations ran";
	for (size_t i = 0; i < Burst; ++i) {
		if (order[i] != i) return "burst priority operations ran out of FIFO order";
	}
	if (notifies_delta >= 16) return "QueuePriorityOperation notified sleeping thread too many times during burst";
	return nullptr;
}

const char* CheckMainQueueReadbackRefreshesTickOnDownloadWrap(Libs::Graphics::GraphicContext& graphics) {
	constexpr uint64_t MiB = 1024u * 1024u;
	constexpr uint64_t MapBytes = 10u * MiB;
	void* mapped = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped, MapBytes, CpuReadWrite, 0) != 0 || mapped == nullptr) {
		return "could not map flexible memory for download-wrap readback test";
	}
	const auto base = reinterpret_cast<uint64_t>(mapped);
	struct Cleanup {
		uint64_t base;
		uint64_t size;
		~Cleanup() { (void)sceKernelMunmap(base, size); }
	} cleanup {base, MapBytes};

	const auto target = Common::AlignUp(base, Block);
	constexpr uint64_t ReadBytes = 8u * MiB;
	if (target + ReadBytes > base + MapBytes) {
		return "aligned target exceeded mapped range";
	}
	std::memset(reinterpret_cast<void*>(target), 0, ReadBytes);

	auto renderer = std::make_unique<RenderContext>(graphics);
	auto producer = std::make_unique<CommandProcessor>(*renderer, 0);
	producer->Reset();
	renderer->InitializeGpu(nullptr);
	auto& gpu       = renderer->GetGpu();
	auto& scheduler = renderer->GetCommandScheduler();
	auto& buffers   = renderer->GetBufferCache();
	struct StopGpu {
		RenderContext&    renderer;
		GuestGpu&         gpu;
		CommandScheduler& scheduler;
		~StopGpu() {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				if (scheduler.Active()) scheduler.Finish();
			});
			renderer.ShutdownGpu();
		}
	} stop {*renderer, gpu, scheduler};

	const uint32_t expected_first = 0x51a2b3c4u;
	const uint32_t expected_last  = 0x7e8f9a0bu;
	uint64_t tick_before = 0;
	gpu.SendCommandSync([&] {
		scheduler.Begin(producer->GetCtx(), producer->GetUcfg(), producer->GetShCtx());
		(void)renderer->MapMemory(target, ReadBytes);
		auto& download_ring = buffers.GetUtilityBuffer(Libs::Graphics::MemoryUsage::Download);
		(void)download_ring.MapDownload(12u * MiB, 64);
		const auto [buf, offset] = buffers.ObtainRange(target, ReadBytes, true, false);
		auto& command = scheduler.Current();
		command.EndRendering();
		command.Handle().fillBuffer(buf->Handle(), offset, sizeof(uint32_t), expected_first);
		command.Handle().fillBuffer(buf->Handle(), offset + ReadBytes - sizeof(uint32_t), sizeof(uint32_t),
		                            expected_last);
		buffers.CommitWriteTicks();
		tick_before = scheduler.CurrentTick();
	});

	buffers.ReadMemory(target, ReadBytes, false, true);

	uint64_t tick_after = 0;
	uint64_t submitted = 0;
	bool has_pending_priority = false;
	gpu.SendCommandSync([&] {
		tick_after = scheduler.CurrentTick();
		submitted = scheduler.SubmittedTick();
		has_pending_priority = scheduler.HasPendingPriorityOperations();
		renderer->UnmapMemory(target, ReadBytes);
	});

	if (tick_after <= tick_before + 1) {
		return "download buffer wrap did not advance scheduler tick and flush the wrapped main-queue readback";
	}
	if (submitted < tick_before + 1) {
		return "main-queue readback left wrapped tick unsubmitted";
	}
	if (has_pending_priority) {
		return "main-queue readback left priority publish operation pending";
	}
	uint32_t first_word = 0;
	uint32_t last_word = 0;
	std::memcpy(&first_word, reinterpret_cast<const void*>(target), sizeof(first_word));
	std::memcpy(&last_word, reinterpret_cast<const void*>(target + ReadBytes - sizeof(last_word)), sizeof(last_word));
	if (first_word != expected_first || last_word != expected_last) {
		return "wrapped main-queue readback did not publish GPU bytes to backing";
	}
	return nullptr;
}

const char* CheckPrepareBdaReleasesMappedRangesLockDuringSync(Libs::Graphics::GraphicContext& graphics) {
	constexpr uint64_t MapBytes    = 4u * Block;
	constexpr uint64_t UploadBytes = 2u * Block;
	void* mapped = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped, MapBytes, CpuReadWrite, 0) != 0 || mapped == nullptr) {
		return "could not map flexible memory for PrepareBda lock test";
	}
	const auto base = reinterpret_cast<uint64_t>(mapped);
	struct Cleanup {
		uint64_t base;
		uint64_t size;
		~Cleanup() { (void)sceKernelMunmap(base, size); }
	} cleanup {base, MapBytes};

	const auto target = Common::AlignUp(base, Block);
	const auto extra  = target + UploadBytes;
	if (extra + Block > base + MapBytes) {
		return "aligned ranges exceeded mapped range for PrepareBda lock test";
	}
	std::memset(reinterpret_cast<void*>(target), 0x33, UploadBytes);
	std::memset(reinterpret_cast<void*>(extra), 0x55, Block);

	auto renderer = std::make_unique<RenderContext>(graphics);
	auto producer = std::make_unique<CommandProcessor>(*renderer, 0);
	producer->Reset();
	renderer->InitializeGpu(nullptr);
	auto& gpu       = renderer->GetGpu();
	auto& scheduler = renderer->GetCommandScheduler();
	auto& buffers   = renderer->GetBufferCache();
	struct StopGpu {
		RenderContext&    renderer;
		GuestGpu&         gpu;
		CommandScheduler& scheduler;
		~StopGpu() {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				if (scheduler.Active()) scheduler.Finish();
			});
			renderer.ShutdownGpu();
		}
	} stop {*renderer, gpu, scheduler};

	uint64_t submitted_before = 0;
	gpu.SendCommandSync([&] {
		scheduler.Begin(producer->GetCtx(), producer->GetUcfg(), producer->GetShCtx());
		(void)renderer->MapMemory(target, UploadBytes);
		(void)buffers.ObtainRange(target, Page, true, false);
		(void)buffers.ObtainRange(target + Page, UploadBytes - Page, false, false);
		submitted_before = scheduler.SubmittedTick();
	});

	std::atomic<bool>     stop_worker {false};
	std::atomic<uint64_t> worker_ops {0};
	std::thread worker([&] {
		uint64_t iter = 0;
		while (!stop_worker.load(std::memory_order_acquire)) {
			const auto slot = extra + (iter & 3u) * Page;
			if (renderer->MapMemory(slot, Page)) {
				renderer->UnmapMemory(slot, Page);
				worker_ops.fetch_add(1, std::memory_order_relaxed);
			}
			++iter;
		}
	});

	size_t   proactive_remaining = 0;
	uint64_t submitted_after     = 0;
	for (uint32_t round = 0; round < 12; ++round) {
		gpu.SendCommandSync([&] {
			auto& upload_ring = buffers.GetUtilityBuffer(Libs::Graphics::MemoryUsage::Upload);
			const auto fill = upload_ring.Size() - Page;
			(void)upload_ring.Map(fill, 16);
			upload_ring.Commit();
			BufferCacheTestAccess::QueueProactivePage(buffers, target);
			BufferCacheTestAccess::MarkCpuModified(buffers, target + Page, UploadBytes - Page);
			buffers.ForceSynchronization(target + Page, UploadBytes - Page);
			renderer->PrepareBda(false, true);
			proactive_remaining = BufferCacheTestAccess::PendingProactiveCount(buffers);
			submitted_after     = scheduler.SubmittedTick();
		});
	}

	stop_worker.store(true, std::memory_order_release);
	worker.join();

	gpu.SendCommandSync([&] {
		renderer->UnmapMemory(target, UploadBytes);
	});

	if (submitted_after <= submitted_before) {
		return "PrepareBda upload wrap did not flush and submit";
	}
	if (proactive_remaining != 0) {
		return "PrepareBda flush did not drain proactive feedback pages";
	}
	if (worker_ops.load(std::memory_order_relaxed) == 0) {
		return "concurrent MapMemory/UnmapMemory worker made no progress during PrepareBda";
	}
	return nullptr;
}

const char* CheckCallerReadFromFeedbackBypassesGpuThread(Libs::Graphics::GraphicContext& graphics) {
	constexpr uint64_t MapBytes = 3u * Block;
	void* mapped = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped, MapBytes, CpuReadWrite, 0) != 0 || mapped == nullptr) {
		return "could not map flexible memory for caller-thread feedback test";
	}
	const auto base = reinterpret_cast<uint64_t>(mapped);
	struct Cleanup {
		uint64_t base;
		uint64_t size;
		~Cleanup() { (void)sceKernelMunmap(base, size); }
	} cleanup {base, MapBytes};

	const auto read_page  = Common::AlignUp(base, Block);
	const auto write_page = read_page + Page;
	if (write_page + Page > base + MapBytes) {
		return "aligned feedback test pages exceeded mapped range";
	}
	std::memset(reinterpret_cast<void*>(read_page), 0, 2 * Page);

	auto renderer = std::make_unique<RenderContext>(graphics);
	auto producer = std::make_unique<CommandProcessor>(*renderer, 0);
	producer->Reset();
	renderer->InitializeGpu(nullptr);
	auto& gpu       = renderer->GetGpu();
	auto& scheduler = renderer->GetCommandScheduler();
	auto& buffers   = renderer->GetBufferCache();
	struct StopGpu {
		RenderContext&    renderer;
		GuestGpu&         gpu;
		CommandScheduler& scheduler;
		~StopGpu() {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				if (scheduler.Active()) scheduler.Finish();
			});
			renderer.ShutdownGpu();
		}
	} stop {*renderer, gpu, scheduler};

	constexpr uint32_t ReadExpected  = 0x13579bdfu;
	constexpr uint32_t WriteExpected = 0x2468ace0u;
	gpu.SendCommandSync([&] {
		scheduler.Begin(producer->GetCtx(), producer->GetUcfg(), producer->GetShCtx());
		(void)renderer->MapMemory(read_page, 2 * Page);
		const auto [rbuf, roff] = buffers.ObtainRange(read_page, 64, true, false);
		const auto [wbuf, woff] = buffers.ObtainRange(write_page, 64, true, false);
		auto& command = scheduler.Current();
		command.EndRendering();
		command.Handle().fillBuffer(rbuf->Handle(), roff, sizeof(uint32_t), ReadExpected);
		command.Handle().fillBuffer(wbuf->Handle(), woff, sizeof(uint32_t), WriteExpected);
		buffers.ScheduleCopyFeedback(read_page, 64);
		buffers.ScheduleCopyFeedback(write_page, 64);
		const auto tick = scheduler.CurrentTick();
		scheduler.Finish();
		scheduler.WaitPriorityOperations(tick);
	});

	std::atomic<bool> gpu_parked {false};
	std::atomic<bool> release_gpu {false};
	std::atomic<bool> watchdog_tripped {false};
	gpu.SendCommand([&] {
		gpu_parked.store(true, std::memory_order_release);
		while (!release_gpu.load(std::memory_order_acquire)) {
			std::this_thread::yield();
		}
	});
	while (!gpu_parked.load(std::memory_order_acquire)) {
		std::this_thread::yield();
	}
	std::thread watchdog([&] {
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
		while (!release_gpu.load(std::memory_order_acquire)) {
			if (std::chrono::steady_clock::now() >= deadline) {
				watchdog_tripped.store(true, std::memory_order_release);
				release_gpu.store(true, std::memory_order_release);
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	});

	buffers.ReadMemory(read_page, sizeof(uint32_t), false, true);
	buffers.ReadMemory(write_page, sizeof(uint32_t), true, true);

	const bool read_still_gpu  = buffers.IsRegionGpuModified(read_page, Page);
	const bool write_still_gpu = buffers.IsRegionGpuModified(write_page, Page);
	const bool write_cpu_dirty = buffers.IsRegionCpuDirty(write_page, sizeof(uint32_t));
	release_gpu.store(true, std::memory_order_release);
	watchdog.join();

	uint32_t read_word  = 0;
	uint32_t write_word = 0;
	(void)Libs::LibKernel::Memory::TryReadBacking(read_page, &read_word, sizeof(read_word));
	(void)Libs::LibKernel::Memory::TryReadBacking(write_page, &write_word, sizeof(write_word));

	const auto upload_page = write_page + Page;
	if (upload_page + Page <= base + MapBytes) {
		gpu.SendCommandSync([&] {
			(void)renderer->MapMemory(upload_page, Page);
		});
		for (uint32_t round = 0; round < 16; ++round) {
			const uint32_t expected = ReadExpected + round + 1u;
			gpu.SendCommandSync([&] {
				const auto [rbuf, roff] = buffers.ObtainRange(read_page, 64, true, false);
				auto& command = scheduler.Current();
				command.EndRendering();
				command.Handle().fillBuffer(rbuf->Handle(), roff, sizeof(uint32_t), expected);
				buffers.ScheduleCopyFeedback(read_page, 64);
				const auto tick = scheduler.CurrentTick();
				scheduler.Finish();
				scheduler.WaitPriorityOperations(tick);
				BufferCacheTestAccess::MarkCpuModified(buffers, upload_page, Page);
			});
			std::atomic<bool> start {false};
			std::thread reader([&] {
				while (!start.load(std::memory_order_acquire)) {
					std::this_thread::yield();
				}
				if ((round & 1u) == 0u) {
					(void)BufferCacheTestAccess::TryGuestReadFromFeedback(buffers, read_page, sizeof(uint32_t), false, false);
				} else {
					buffers.ReadMemory(read_page, sizeof(uint32_t), true, true);
				}
			});
			gpu.SendCommand([&] {
				start.store(true, std::memory_order_release);
				(void)buffers.ObtainRange(upload_page, Page, false, false);
				if ((round & 1u) == 0u) {
					(void)buffers.ObtainRange(read_page, 64, true, false);
				}
			});
			reader.join();
			gpu.WaitForIdle();
			if ((round & 1u) == 0u) {
				bool still_gpu_dirty = false;
				gpu.SendCommandSync([&] {
					still_gpu_dirty = buffers.IsRegionGpuModified(read_page, Page) &&
					                  buffers.HasGpuDirtyBytes(read_page, 64);
				});
				if (!still_gpu_dirty) {
					gpu.SendCommandSync([&] {
						renderer->UnmapMemory(upload_page, Page);
						renderer->UnmapMemory(read_page, 2 * Page);
					});
					return "concurrent caller-thread CopyFeedback read raced with WrittenMemo ObtainRange and dropped GPU-modified state";
				}
			}
		}
		gpu.SendCommandSync([&] {
			const auto [rbuf, roff] = buffers.ObtainRange(read_page, 64, true, false);
			auto& command = scheduler.Current();
			command.EndRendering();
			command.Handle().fillBuffer(rbuf->Handle(), roff, sizeof(uint32_t), ReadExpected + 99u);
			buffers.ScheduleCopyFeedback(read_page, 64);
			const auto tick = scheduler.CurrentTick();
			scheduler.Finish();
			scheduler.WaitPriorityOperations(tick);
			buffers.NoteDeviceAddressUse();
		});
		const bool bda_rejected = !BufferCacheTestAccess::TryGuestReadFromFeedback(
		    buffers, read_page, sizeof(uint32_t), false, false);
		gpu.SendCommandSync([&] {
			BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, read_page, Page, read_page, read_page + Page);
			renderer->UnmapMemory(upload_page, Page);
		});
		if (!bda_rejected) {
			gpu.SendCommandSync([&] {
				renderer->UnmapMemory(read_page, 2 * Page);
			});
			return "CopyFeedback served a stale slot after NoteDeviceAddressUse advanced the BDA epoch";
		}
	}

	gpu.SendCommandSync([&] {
		renderer->UnmapMemory(read_page, 2 * Page);
	});

	if (watchdog_tripped.load(std::memory_order_acquire)) {
		return "caller-thread CopyFeedback read stalled waiting for the blocked GPU thread";
	}
	if (read_word != ReadExpected || write_word != WriteExpected) {
		return "caller-thread CopyFeedback read did not publish expected GPU bytes to guest backing";
	}
	if (read_still_gpu || write_still_gpu) {
		return "caller-thread CopyFeedback read left feedback pages marked GPU-modified";
	}
	if (!write_cpu_dirty) {
		return "caller-thread write-fault CopyFeedback read did not hand page over to CPU";
	}
	return nullptr;
}

const char* CheckWriteBlockAndMarkAheadRespectRegisteredImages(RenderContext& renderer, CommandScheduler& scheduler,
                                                               BufferCache& buffers, TextureCache& textures) {
	constexpr uint64_t TestBlocks = 6u;
	constexpr uint64_t MapBytes   = (TestBlocks + 1u) * Block;
	void*              mapped     = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped, MapBytes, CpuReadWrite, 0) != 0 || mapped == nullptr) {
		return "could not map flexible memory for write-block image-overlap test";
	}
	const auto base         = reinterpret_cast<uint64_t>(mapped);
	const auto aligned_base = Common::AlignUp(base, Block);
	if (!renderer.MapMemory(aligned_base, TestBlocks * Block)) {
		(void)sceKernelMunmap(base, MapBytes);
		return "could not register write-block image-overlap range in renderer";
	}

	const auto cleanup = [&] {
		scheduler.Finish();
		renderer.UnmapMemory(aligned_base, TestBlocks * Block);
		(void)buffers.DropFreedRange(aligned_base, TestBlocks * Block);
		(void)sceKernelMunmap(base, MapBytes);
	};
	const auto all_pages_dirty = [&](uint64_t addr, uint32_t page_count) {
		for (uint32_t i = 0; i < page_count; ++i) {
			if (!buffers.IsRegionCpuDirty(addr + uint64_t {i} * Page, Page)) {
				return false;
			}
		}
		return true;
	};
	const auto register_image = [&](uint64_t addr, uint32_t page_count) -> bool {
		TextureCache::ImageDesc desc {};
		desc.type                       = TextureCache::BindingType::Texture;
		desc.info.data                  = {addr, 0};
		desc.info.pixel_format          = vk::Format::eR8G8B8A8Unorm;
		desc.info.guest_format          = Prospero::BufferFormat::k8_8_8_8UNorm;
		desc.info.type                  = Prospero::ImageType::kColor2D;
		desc.info.extent                = vk::Extent3D {64u, page_count * 16u, 1u};
		desc.info.resources             = {.levels = 1u, .layers = 1u};
		desc.info.pitch                 = 64u;
		desc.info.bytes_per_block       = 4u;
		desc.info.samples               = 1u;
		desc.info.tile_mode             = Prospero::TileMode::kLinear;
		desc.info.UpdateSize();
		desc.view_info.format      = desc.info.pixel_format;
		desc.view_info.type        = vk::ImageViewType::e2D;
		desc.view_info.aspect      = vk::ImageAspectFlagBits::eColor;
		desc.view_info.level_count = 1u;
		desc.view_info.layer_count = 1u;
		desc.view_info.usage       = vk::ImageUsageFlagBits::eSampled;
		const auto id              = textures.FindImage(desc);
		if (!id || !textures.FindTexture(id, desc)) {
			return false;
		}
		const auto& data = textures.GetImage(id).info.data;
		return data.address == addr && data.size == uint64_t {page_count} * Page &&
		       textures.MayHoldRegisteredPages(addr, data.size);
	};

	const uint64_t b0 = aligned_base;
	const uint64_t b1 = aligned_base + Block;
	const uint64_t b2 = aligned_base + 2u * Block;
	const uint64_t b3 = aligned_base + 3u * Block;
	const uint64_t b4 = aligned_base + 4u * Block;
	const uint64_t b5 = aligned_base + 5u * Block;

	(void)buffers.ObtainRange(b0, TestBlocks * Block, false, false);
	if (buffers.IsRegionCpuDirty(b0, TestBlocks * Block)) {
		cleanup();
		return "write-block overlap fixture did not start CPU-clean";
	}

	buffers.NoteCommandBuffer(b0, Block);
	if (!register_image(b0 + 12u * Page, 4u) || textures.RegisteredBlockPageMask(b0) != 0xF000u) {
		cleanup();
		return "failed to register 4-page tail image in b0";
	}
	if (buffers.InvalidateFaultedPage(b0 + 12u * Page) != BufferCache::WriteFaultOwner::CommandBuffer) {
		cleanup();
		return "image page fault inside command block misattributed owner";
	}
	if (!buffers.IsRegionCpuDirty(b0 + 12u * Page, Page) || buffers.IsRegionCpuDirty(b0, 12u * Page) ||
	    buffers.IsRegionCpuDirty(b0 + 13u * Page, 3u * Page)) {
		cleanup();
		return "faulting on registered image page opened neighboring command or image pages";
	}
	if (buffers.InvalidateFaultedPage(b0 + 8u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    !all_pages_dirty(b0, 12u) || buffers.IsRegionCpuDirty(b0 + 13u * Page, 3u * Page)) {
		cleanup();
		return "command fault sharing 64 KiB block with tail image did not open non-image span or touched image";
	}
	if (buffers.InvalidateFaultedPage(b0 + 2u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    buffers.IsRegionCpuDirty(b0 + 13u * Page, 3u * Page)) {
		cleanup();
		return "follow-up fault in non-image command span touched trailing image pages";
	}

	buffers.NoteCommandSegment(b1, Block);
	if (!register_image(b1 + 4u * Page, 4u) || textures.RegisteredBlockPageMask(b1) != 0x00F0u) {
		cleanup();
		return "failed to register 4-page middle image in b1";
	}
	if (buffers.InvalidateFaultedPage(b1 + Page) != BufferCache::WriteFaultOwner::CommandSegment ||
	    !all_pages_dirty(b1, 4u) || buffers.IsRegionCpuDirty(b1 + 4u * Page, 12u * Page)) {
		cleanup();
		return "segment fault before middle image did not open leading non-image subspan or crossed image";
	}
	if (buffers.InvalidateFaultedPage(b1 + 4u * Page) != BufferCache::WriteFaultOwner::CommandSegment ||
	    !buffers.IsRegionCpuDirty(b1 + 4u * Page, Page) || buffers.IsRegionCpuDirty(b1 + 5u * Page, 11u * Page)) {
		cleanup();
		return "middle image fault after open leading command subspan triggered mark-ahead";
	}
	if (buffers.InvalidateFaultedPage(b1 + 11u * Page) != BufferCache::WriteFaultOwner::CommandSegment ||
	    !all_pages_dirty(b1 + 8u * Page, 8u) || buffers.IsRegionCpuDirty(b1 + 5u * Page, 3u * Page)) {
		cleanup();
		return "segment fault after middle image did not open trailing non-image subspan or touched image";
	}

	if (!register_image(b2 + 10u * Page, 6u) || textures.RegisteredBlockPageMask(b2) != 0xFC00u) {
		cleanup();
		return "failed to register 6-page tail image in b2";
	}
	(void)buffers.InvalidateFaultedPage(b2 + Page);
	if (!buffers.IsRegionCpuDirty(b2 + Page, Page) || buffers.IsRegionCpuDirty(b2 + 2u * Page, 14u * Page)) {
		cleanup();
		return "isolated buffer fault in b2 marked past its page";
	}
	(void)buffers.InvalidateFaultedPage(b2 + 2u * Page);
	if (!all_pages_dirty(b2 + 2u * Page, 14u)) {
		cleanup();
		return "sequential mark-ahead did not coalesce remaining clean pages in b2";
	}

	buffers.NoteCommandBuffer(b3, Block);
	if (textures.RegisteredBlockPageMask(b3) != 0u) {
		cleanup();
		return "clean command block unexpectedly reported registered image pages";
	}
	(void)buffers.InvalidateFaultedPage(b3 + 5u * Page);
	if (!all_pages_dirty(b3, 16u)) {
		cleanup();
		return "clean command block did not open all 16 pages";
	}

	buffers.NoteCommandBuffer(b4, Block);
	if (!register_image(b4 + 12u * Page, 4u) || textures.RegisteredBlockPageMask(b4) != 0xF000u) {
		cleanup();
		return "failed to register 4-page tail image in b4";
	}
	if (buffers.InvalidateFaultedPage(b4 + 8u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    !all_pages_dirty(b4, 12u) || buffers.IsRegionCpuDirty(b4 + 12u * Page, 4u * Page)) {
		cleanup();
		return "command fault before tail image in b4 did not isolate image";
	}
	if (buffers.InvalidateFaultedPage(b4 + 12u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    !buffers.IsRegionCpuDirty(b4 + 12u * Page, Page) || buffers.IsRegionCpuDirty(b4 + 13u * Page, 3u * Page)) {
		cleanup();
		return "tail image fault after open command subspan in b4 triggered mark-ahead";
	}

	buffers.NoteCommandBuffer(b5, Block);
	if (!register_image(b5, 11u) || !register_image(b5 + 12u * Page, 4u) ||
	    textures.RegisteredBlockPageMask(b5) != 0xF7FFu) {
		cleanup();
		return "failed to register bracketing images around 1-page gap in b5";
	}
	if (buffers.InvalidateFaultedPage(b5 + 10u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    !buffers.IsRegionCpuDirty(b5 + 10u * Page, Page) || buffers.IsRegionCpuDirty(b5 + 11u * Page, 5u * Page)) {
		cleanup();
		return "image page fault before 1-page gap in b5 opened neighbors";
	}
	if (buffers.InvalidateFaultedPage(b5 + 11u * Page) != BufferCache::WriteFaultOwner::CommandBuffer ||
	    !buffers.IsRegionCpuDirty(b5 + 11u * Page, Page) || buffers.IsRegionCpuDirty(b5 + 12u * Page, 4u * Page)) {
		cleanup();
		return "1-page command gap fault in b5 triggered mark-ahead into trailing image";
	}
	if (textures.RegisteredBlockPageMask(b0 + 1u) != 0xFFFFu || textures.RegisteredBlockPageMask(UINT64_MAX) != 0xFFFFu) {
		cleanup();
		return "unaligned or overflowing RegisteredBlockPageMask did not return conservative mask";
	}

	cleanup();
	if (textures.RegisteredBlockPageMask(b0) != 0u || textures.RegisteredBlockPageMask(b1) != 0u ||
	    textures.RegisteredBlockPageMask(b2) != 0u || textures.RegisteredBlockPageMask(b4) != 0u ||
	    textures.RegisteredBlockPageMask(b5) != 0u) {
		return "registered image block page mask stayed non-zero after unmap";
	}
	return nullptr;
}

int CheckBufferCachePages(Libs::Graphics::GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	const auto first = BlockAt(address, 0);
	(void)buffers.ObtainRange(first, Block, false, false);
	int failures = Report(buffers.IsRegionCpuDirty(first, Block) ? "a buffer read did not leave its pages clean" : nullptr);
	if (failures == 0) {
		failures += Report(CheckSplitBufferBounds(graphics, scheduler));
	}
	if (failures == 0) {
		failures += Report(CheckReadViewKeepsMirrorInUse(renderer, first));
	}
	if (failures == 0) {
		failures += Report(CheckReadbackCopyAttribution(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckGpuPageLeftByWriteAround(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckMarkAheadWaitsForIndirectWrites(renderer, buffers, BlockAt(address, 1)));
		failures += Report(CheckMarkAheadStillMarks(buffers, first));
		failures += Report(CheckMarkAheadStopsBeforeGpuDirtyPage(buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		failures += Report(CheckReplayedStoreReachesGpuCopy(buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		failures += Report(CheckCompletionWriteReachesGpuCopy(renderer, buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		const auto block = BlockAt(address, 2);
		failures += Report(CheckReplayedStoreAcrossGpuNote(renderer, buffers, block + 4 * Page, LaterGpuNote::BeforeQueued));
		failures += Report(CheckReplayedStoreAcrossGpuNote(renderer, buffers, block + 5 * Page, LaterGpuNote::ThenReadBack));
		if (failures == 0) {
			failures += Report(CheckReplayedStoreAcrossGpuNote(renderer, buffers, block + 6 * Page, LaterGpuNote::ThenApplied));
		}
	}
	if (failures == 0) {
		failures += Report(CheckPartialReadbackCleansGpuLines(buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		failures += Report(CheckSubLineGpuPrecision(buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		failures += Report(CheckLargeGpuLineRangeClears(buffers));
	}
	if (failures == 0) {
		failures += Report(CheckGpuDwordSlotReclamation(buffers));
	}
	if (failures == 0) {
		failures += Report(CheckGpuLineTableRecoveryAndEverIsolation(buffers));
	}
	if (failures == 0) {
		failures += Report(CheckCallBytesRefuseGpuWrites(renderer, buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckQueryAroundBackingPageMatchesLegacy(renderer, buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckWrittenMemoLockElisionAndLabelInvalidation(buffers, BlockAt(address, 2)));
	}
	if (failures == 0) {
		failures += Report(CheckReadAheadReachesPagesBelow(scheduler, buffers, BlockAt(address, 1)));
		failures += Report(CheckReadAheadSkipsUnsubmittedFault(scheduler, buffers, BlockAt(address, 1)));
	}
	if (failures == 0) {
		failures += Report(CheckCpReadAheadStopsAtLimitCleanAndUnsubmitted(scheduler, buffers, BlockAt(address, 1) + 8 * Page));
	}
	if (failures == 0) {
		const auto label_pages = BlockAt(address, 2) + 7 * Page;
		if (!renderer.MapMemory(label_pages, 2 * Page)) {
			failures += Report("could not register label-order pages in renderer");
		} else {
			failures += Report(CheckGpuLabelOrderedAfterQueuedReplayedStore(scheduler, renderer, buffers, label_pages));
			failures += Report(CheckWaitLabelOrderedAfterQueuedReplayedStore(scheduler, renderer, buffers, label_pages + Page));
			renderer.UnmapMemory(label_pages, 2 * Page);
		}
	}
	if (failures == 0) {
		const auto fmt_page = BlockAt(address, 2) + 9 * Page;
		if (!renderer.MapMemory(fmt_page, 3 * Page)) {
			failures += Report("could not register formatted-buffer pages in renderer");
		} else {
			failures += Report(CheckFormattedReadBufferUsesCacheWhenNoImageStarts(renderer, fmt_page));
			scheduler.Finish();
			renderer.UnmapMemory(fmt_page, 3 * Page);
		}
	}
	if (failures == 0) {
		failures += Report(CheckPriorityNotifyElisionAndCleanGuards(
		    renderer, scheduler, buffers, renderer.GetTextureCache(),
		    BlockAt(address, 2) + 12 * Page, BlockAt(address, 2) + 20 * Page));
	}
	if (failures == 0) {
		failures += Report(CheckGuestHostViewSharedSlabCoalescing(scheduler, buffers));
	}
	if (failures == 0) {
		failures += Report(CheckChunkCpuDirtyEpoch(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckLockFreeDirtyBytesAndInFlightSnapshot(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckUnreadMirrorLineExpiration(scheduler, buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckWriteBlockAndMarkAheadRespectRegisteredImages(
		    renderer, scheduler, buffers, renderer.GetTextureCache()));
	}
	if (failures == 0) {
		failures += Report(CheckCopyBufferStreamsCpuSource(graphics, scheduler, buffers, first));
	}
	if (failures == 0) {
		auto&      watch  = renderer.GetStrictWatch();
		const auto rangeA = BlockAt(address, 4);
		const auto rangeB = BlockAt(address, 8);
		const auto vA     = watch.Watch(rangeA, StrictWatch::MinSize);
		const auto vB     = watch.Watch(rangeB, StrictWatch::MinSize);
		if (vA == 0 || vB == 0 || !watch.UnchangedSince(vA) || !watch.UnchangedSince(vB)) {
			failures += Report("StrictWatch::UnchangedSince failed immediately after arming ranges");
		} else {
			watch.InvalidateMemory(rangeA + Page, Page);
			std::vector<std::pair<uint64_t, uint64_t>> runsA;
			std::vector<std::pair<uint64_t, uint64_t>> runsB;
			if (watch.UnchangedSince(vA) || watch.UnchangedSince(vB)) {
				failures += Report("StrictWatch::UnchangedSince stayed true after invalidation");
			} else {
				watch.Changed(rangeA, StrictWatch::MinSize, vA, runsA);
				watch.Changed(rangeB, StrictWatch::MinSize, vB, runsB);
				const auto vA2 = watch.Watch(rangeA, StrictWatch::MinSize);
				if (runsA.size() != 1 || runsA[0] != std::pair<uint64_t, uint64_t> {Page, Page} ||
				    !runsB.empty() || vA2 <= vA || !watch.UnchangedSince(vA2)) {
					failures += Report("StrictWatch::Changed or re-armed UnchangedSince mismatch");
				}
			}
		}
		watch.UnmapMemory(rangeA, StrictWatch::MinSize);
		watch.UnmapMemory(rangeB, StrictWatch::MinSize);
	}
	if (failures == 0) {
		auto&          uniform   = renderer.GetUniformBacking();
		const uint64_t fill_size = 64 * 1024;
		const uint64_t total     = 2 * fill_size;
		int64_t        phys      = -1;
		void*          mapped    = nullptr;
		const char*    err       = nullptr;
		if (sceKernelAllocateDirectMemory(0, static_cast<int64_t>(sceKernelGetDirectMemorySize()), total, fill_size, 0,
		                                  &phys) != 0) {
			err = "could not allocate direct memory for UniformBackingCache test";
		} else if (sceKernelMapDirectMemory(&mapped, total, CpuReadWrite, 0, phys, 0) != 0 || mapped == nullptr) {
			sceKernelReleaseDirectMemory(phys, total);
			phys = -1;
			err  = "could not map direct memory for UniformBackingCache test";
		}
		if (err == nullptr) {
			const uint64_t range_img = reinterpret_cast<uint64_t>(mapped);
			const uint64_t range_buf = range_img + fill_size;
			KytyShim::InstallFaultChain();
			Libs::LibKernel::Memory::InstallGpuResources(&renderer);
			if (!renderer.MapMemory(range_img, fill_size) || !renderer.MapMemory(range_buf, fill_size)) {
				err = "could not map ranges for UniformBackingCache test";
			}
			const auto matches = [&](uint64_t address, uint64_t size, uint32_t value) {
				return uniform.Matches(address, size, value, Libs::LibKernel::Memory::BackingEpoch(),
				                       Libs::LibKernel::Memory::ProtectionEpoch(), renderer.MappingEpoch());
			};
			if (err == nullptr) {
				std::memset(reinterpret_cast<void*>(range_img), 0xaa, fill_size);
				buffers.FillClearedImage(range_img, fill_size, 0x00000000u);
				const auto* words = reinterpret_cast<const uint32_t*>(range_img);
				if (words[0] != 0u || words[fill_size / 4 - 1] != 0u) {
					err = "FillClearedImage did not write cleared value to backing";
				} else if (!matches(range_img, fill_size, 0x00000000u)) {
					err = "FillClearedImage did not register range in UniformBackingCache";
				} else if (matches(range_img, fill_size, 0x11223344u)) {
					err = "UniformBackingCache matched a different fill value";
				}
			}
			if (err == nullptr) {
				(void)buffers.ObtainRange(range_img, fill_size, false, false);
				scheduler.Finish();
				if (buffers.IsRegionCpuDirty(range_img, fill_size)) {
					err = "ObtainRange did not clear CPU-dirty pages before FillClearedImage hit check";
				} else {
					buffers.FillClearedImage(range_img, fill_size, 0x00000000u);
					if (!matches(range_img, fill_size, 0x00000000u)) {
						err = "repeated FillClearedImage lost UniformBackingCache residency";
					} else if (buffers.IsRegionCpuDirty(range_img, fill_size)) {
						err = "FillClearedImage UniformBackingCache hit redundantly marked pages CPU-dirty";
					}
				}
			}
			if (err == nullptr) {
				buffers.FillClearedImage(range_img, fill_size, 0x3f800000u);
				const auto* words = reinterpret_cast<const uint32_t*>(range_img);
				if (words[0] != 0x3f800000u || words[fill_size / 4 - 1] != 0x3f800000u ||
				    !matches(range_img, fill_size, 0x3f800000u)) {
					err = "FillClearedImage with new value did not update backing or cache";
				}
			}
			if (err == nullptr) {
				const uint32_t marker = 0xdeadbeefu;
				if (!Libs::LibKernel::Memory::TryWriteBacking(range_img + Page, &marker, sizeof(marker))) {
					err = "TryWriteBacking failed during UniformBackingCache invalidation test";
				} else if (matches(range_img, fill_size, 0x3f800000u)) {
					err = "TryWriteBacking / NoteEmulatorWrite did not invalidate UniformBackingCache";
				} else {
					buffers.FillClearedImage(range_img, fill_size, 0x3f800000u);
					const auto* words = reinterpret_cast<const uint32_t*>(range_img);
					if (words[Page / 4] != 0x3f800000u) {
						err = "FillClearedImage after backing modification did not restore fill value";
					}
				}
			}
			if (err == nullptr) {
				reinterpret_cast<volatile uint32_t*>(range_img)[2 * Page / 4] = 0xcafebabeu;
				renderer.CollectHotPageWrites(range_img, fill_size);
				if (matches(range_img, fill_size, 0x3f800000u)) {
					err = "guest CPU write did not invalidate UniformBackingCache";
				} else {
					buffers.FillClearedImage(range_img, fill_size, 0x3f800000u);
					if (reinterpret_cast<const uint32_t*>(range_img)[2 * Page / 4] != 0x3f800000u) {
						err = "FillClearedImage after guest write did not overwrite modified dword";
					}
				}
			}
			if (err == nullptr) {
				std::memset(reinterpret_cast<void*>(range_buf), 0x55, fill_size);
				buffers.FillBuffer(range_buf, fill_size, 0x00000000u, false);
				if (matches(range_buf, fill_size, 0x00000000u)) {
					err = "FillBuffer admitted range on first fill instead of requiring repeat";
				} else {
					buffers.FillBuffer(range_buf, fill_size, 0x00000000u, false);
					if (!matches(range_buf, fill_size, 0x00000000u)) {
						err = "FillBuffer did not admit repeated fill range";
					} else {
						(void)buffers.ObtainRange(range_buf, fill_size, false, false);
						scheduler.Finish();
						if (buffers.IsRegionCpuDirty(range_buf, fill_size)) {
							err = "ObtainRange did not clear CPU-dirty pages before FillBuffer hit check";
						} else {
							buffers.FillBuffer(range_buf, fill_size, 0x00000000u, false);
							if (buffers.IsRegionCpuDirty(range_buf, fill_size)) {
								err = "FillBuffer UniformBackingCache hit redundantly marked pages CPU-dirty";
							}
						}
						if (err == nullptr) {
							reinterpret_cast<volatile uint32_t*>(range_buf)[0] = 0x12345678u;
							renderer.CollectHotPageWrites(range_buf, fill_size);
							if (matches(range_buf, fill_size, 0x00000000u)) {
								err = "guest CPU write did not invalidate FillBuffer UniformBackingCache entry";
							} else {
								buffers.FillBuffer(range_buf, fill_size, 0x00000000u, false);
								if (reinterpret_cast<const uint32_t*>(range_buf)[0] != 0u ||
								    matches(range_buf, fill_size, 0x00000000u)) {
									err = "CPU-written FillBuffer range was re-admitted instead of staying denied";
								}
							}
						}
					}
				}
			}
			renderer.UnmapMemory(range_img, fill_size);
			renderer.UnmapMemory(range_buf, fill_size);
			if (err == nullptr && (matches(range_img, fill_size, 0x3f800000u) || uniform.ActiveCount() != 0)) {
				err = "UnmapMemory did not clear UniformBackingCache entries";
			}
			Libs::LibKernel::Memory::InstallGpuResources(nullptr);
			KytyShim::RemoveFaultChain();
			(void)sceKernelMunmap(range_img, total);
			(void)sceKernelReleaseDirectMemory(phys, total);
		}
		if (err != nullptr) {
			failures += Report(err);
		}
	}
	if (failures == 0) {
		const auto  page = BlockAt(address, 2) + 9 * Page;
		const char* err  = nullptr;
		if (!renderer.MapMemory(page, 2 * Page)) {
			err = "could not map pages for wait-label range test";
		} else {
			buffers.InvalidateMemory(page, 2 * Page, false);
			(void)buffers.ObtainRange(page, Page, false, false);
			const auto   base_tick      = scheduler.CurrentTick();
			const size_t before_entries = BufferCacheTestAccess::WaitLabelEntryCount(buffers);
			buffers.NoteWaitLabel(page, 256, base_tick);
			buffers.NoteWaitLabel(page + 256, 256, base_tick);
			if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries + 1) {
				err = "adjacent wait-label ranges with the same tick did not coalesce into one entry";
			}
			if (err == nullptr) {
				buffers.NoteWaitLabel(page + 128, 64, base_tick + 1);
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries + 3) {
					err = "overwriting the middle of a wait-label range with a newer tick did not split into three entries";
				}
			}
			if (err == nullptr) {
				buffers.DropWaitLabels(page + 128, 6);
				if (BufferCacheTestAccess::HasWaitLabel(buffers, page + 128) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 132) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 136)) {
					err = "DropWaitLabels(page+128, 6) did not drop only fully contained word +128";
				}
				buffers.DropWaitLabels(page + 137, 3);
				if (err == nullptr &&
				    (!BufferCacheTestAccess::HasWaitLabel(buffers, page + 136) ||
				     !BufferCacheTestAccess::HasWaitLabel(buffers, page + 140))) {
					err = "DropWaitLabels(page+137, 3) dropped non-contained words";
				}
				BufferCacheTestAccess::NoteWrite(buffers, page + 132, 2);
				if (err == nullptr &&
				    (BufferCacheTestAccess::HasWaitLabel(buffers, page + 132) ||
				     !BufferCacheTestAccess::HasWaitLabel(buffers, page + 136))) {
					err = "overlapping NoteWrite(page+132, 2) did not drop word +132";
				}
				BufferCacheTestAccess::NoteWrite(buffers, page + 137, 3);
				if (err == nullptr &&
				    (BufferCacheTestAccess::HasWaitLabel(buffers, page + 136) ||
				     !BufferCacheTestAccess::HasWaitLabel(buffers, page + 140))) {
					err = "overlapping NoteWrite(page+137, 3) did not drop word +136";
				}
			}
			if (err == nullptr) {
				BufferCacheTestAccess::NoteWrite(buffers, page + 64, 4);
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries + 4) {
					err = "partial NoteWrite inside a wait-label range did not split cleanly";
				}
			}
			if (err == nullptr) {
				buffers.DropWaitLabels(page, 512);
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries ||
				    (before_entries == 0 && BufferCacheTestAccess::WaitLabelMinTick(buffers) != UINT64_MAX)) {
					err = "DropWaitLabels did not clear all test wait-label entries";
				}
			}
			if (err == nullptr) {
				buffers.NoteWaitLabel(page, 64, base_tick);
				buffers.NoteWaitLabel(page + 5, 4, base_tick + 1);
				BufferCacheTestAccess::NoteWrite(buffers, page + 32, 4);
				if (BufferCacheTestAccess::HasWaitLabel(buffers, page + 32) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 36) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 5)) {
					err = "mixed-alignment NoteWrite missed encompassing wait-label range";
				}
				buffers.DropWaitLabels(page, 64);
				if (err == nullptr && BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries) {
					err = "mixed-alignment DropWaitLabels did not clear all lanes";
				}
			}
			if (err == nullptr) {
				buffers.NoteWaitLabel(page, 8, base_tick);
				buffers.NoteWaitLabel(page + 12, 8, base_tick);
				buffers.NoteWaitLabel(page + 9, 4, base_tick + 1);
				buffers.NoteWaitLabel(page + 4, 12, base_tick);
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries + 2 ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 16) ||
				    !BufferCacheTestAccess::HasWaitLabel(buffers, page + 9)) {
					err = "mixed-alignment NoteWaitLabel merge left duplicate or overlapping entries";
				}
				buffers.DropWaitLabels(page, 64);
			}
			if (err == nullptr) {
				const uint32_t v_keep = 0x13572468u;
				const uint32_t v_skip = 0x24681357u;
				const uint32_t zero   = 0;
				Libs::LibKernel::Memory::TryWriteBacking(page + 0x100, &zero, sizeof(zero));
				Libs::LibKernel::Memory::TryWriteBacking(page + 0x104, &zero, sizeof(zero));
				buffers.NoteGpuWrites(page, 64);
				const auto t_old = scheduler.CurrentTick();
				scheduler.DeferLabelWrite([] {}, page + 0x100, sizeof(v_keep), v_keep);
				scheduler.DeferLabelWrite([] {}, page + 0x104, sizeof(v_skip), v_skip);
				buffers.NoteWaitLabel(page + 0x100, 8, t_old);
				buffers.MaterializeWaitLabels(page + 0x100, sizeof(uint32_t));
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != before_entries + 1) {
					err = "partial MaterializeWaitLabels did not leave the untouched sibling word tracked";
				}
				scheduler.Flush();
				const auto t_new = scheduler.CurrentTick();
				buffers.NoteWaitLabel(page + 0x200, 64, t_new);
				scheduler.DeferLabelWrite([] {}, page + 0x200, sizeof(v_keep), v_keep);
				scheduler.Wait(t_old);
				scheduler.WaitPriorityOperations(t_old);
				BufferCacheTestAccess::ExpireWaitLabels(buffers, scheduler.Current());
				if (BufferCacheTestAccess::WaitLabelEntryCount(buffers) != 1 ||
				    BufferCacheTestAccess::WaitLabelMinTick(buffers) < t_new) {
					err = "RecordMirrorCopies did not expire old wait-label ranges while retaining newer ones";
				}
				buffers.DropWaitLabels(page + 0x200, 64);
				scheduler.Flush();
				scheduler.Wait(t_new);
				scheduler.WaitPriorityOperations(t_new);
				(void)BufferCacheTestAccess::Download(buffers, page + 0x100, 8);
				uint32_t got_keep = 0;
				if (err == nullptr &&
				    (!Libs::LibKernel::Memory::TryReadBacking(page + 0x100, &got_keep, sizeof(got_keep)) ||
				     got_keep != v_keep)) {
					err = "partial MaterializeWaitLabels wrote the wrong value for the requested word";
				}
			}
			scheduler.Finish();
			renderer.UnmapMemory(page, 2 * Page);
		}
		failures += Report(err);
	}
	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	(void)buffers.DropFreedRange(address, GuestBytes);
	return failures;
}


}

extern "C" int RunKytyBufferCachePagesTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_buffer_cache_pages: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	constexpr uint64_t Mapped = GuestBytes + Block;
	if (sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	int failures = CheckBufferCachePages(gpu.graphics, BlockAt(address, 0));
	if (sceKernelMunmap(address, Mapped) != 0) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failures == 0) {
		failures += Report(CheckMainQueueReadbackRefreshesTickOnDownloadWrap(gpu.graphics));
	}
	if (failures == 0) {
		failures += Report(CheckPrepareBdaReleasesMappedRangesLockDuringSync(gpu.graphics));
	}
	if (failures == 0) {
		failures += Report(CheckCallerReadFromFeedbackBypassesGpuThread(gpu.graphics));
	}
	if (failures == 0) {
		constexpr uint64_t MapBytes = 3u * Block;
		void*              mapped   = nullptr;
		if (sceKernelMapFlexibleMemory(&mapped, MapBytes, CpuReadWrite, 0) != 0 || mapped == nullptr) {
			failures += Report("could not map flexible memory for GPU-thread revalidation test");
		} else {
			const auto base    = reinterpret_cast<uint64_t>(mapped);
			const auto page    = Common::AlignUp(base, Block);
			auto       renderer = std::make_unique<RenderContext>(gpu.graphics);
			auto       producer = std::make_unique<CommandProcessor>(*renderer, 0);
			producer->Reset();
			renderer->InitializeGpu(nullptr);
			auto&      guest_gpu = renderer->GetGpu();
			auto&      scheduler = renderer->GetCommandScheduler();
			auto&      buffers   = renderer->GetBufferCache();
			const char* err      = nullptr;
			guest_gpu.SendCommandSync([&] {
				scheduler.Begin(producer->GetCtx(), producer->GetUcfg(), producer->GetShCtx());
				(void)renderer->MapMemory(page, 4 * Page);
				Libs::LibKernel::Memory::InstallGpuResources(renderer.get());
				const auto epoch_before = Libs::LibKernel::Memory::CurrentAroundBackingEpoch();
				const auto epoch_same   = Libs::LibKernel::Memory::CurrentAroundBackingEpoch();
				const uint32_t initial  = 0x11223344u;
				Libs::LibKernel::Memory::WriteBacking(page + 128, &initial, sizeof(initial));
				GuestReadLog log_a;
				GuestReadLog log_b;
				log_a.Clear();
				log_b.Clear();
				log_a.RecordLoad(page + 128, initial, ShaderRecompiler::IR::NoFlatSlot);
				log_b.RecordLoad(page + 128, initial, ShaderRecompiler::IR::NoFlatSlot);
				const bool valid_clean_a = log_a.StillValid();
				const bool valid_clean_b = log_b.StillValid();
				(void)buffers.ObtainRange(page, 64, true);
				const auto epoch_after_write = Libs::LibKernel::Memory::CurrentAroundBackingEpoch();
				const bool valid_around_a    = log_a.StillValid();
				const bool valid_around_b    = log_b.StillValid();
				const uint32_t mutated       = 0x55667788u;
				Libs::LibKernel::Memory::WriteBacking(page + 128, &mutated, sizeof(mutated));
				const bool stale_after_mutate = !log_b.StillValid();
				BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page, Page, page, page + Page);
				const auto epoch_after_clear = Libs::LibKernel::Memory::CurrentAroundBackingEpoch();
				const uint64_t expected_upload =
				    gpu.graphics.IsLowVramDiscreteGpu() ? uint64_t {8} * 1024 * 1024 : uint64_t {32} * 1024 * 1024;
				auto&          table_upload = buffers.GetTableUploadBuffer();
				const uint64_t page_a       = page + 2u * Page;
				const uint64_t page_b       = page + 3u * Page;
				if (table_upload.Size() != expected_upload) {
					err = "GetTableUploadBuffer size did not match GPU VRAM tier";
				} else if (buffers.TryFastMirrorRead(page_a, 0, false) != nullptr) {
					err = "TryFastMirrorRead accepted zero-size range";
				} else if (buffers.TryFastMirrorRead(page_a, 256, false) != nullptr) {
					err = "TryFastMirrorRead accepted unowned range";
				} else {
					const auto [owner, offset] =
					    buffers.ObtainRange(page_a, Page, false, false, ObtainFrom::Mirror);
					(void)offset;
					if (!buffers.InMirror(owner)) {
						err = "ObtainRange did not place clean read range in mirror";
					} else if (buffers.TryFastMirrorRead(page_a, 256, false) != buffers.MirrorBuffer()) {
						err = "TryFastMirrorRead rejected clean owned mirror range";
					} else if (buffers.TryFastMirrorRead(page_a, 256, true) != buffers.MirrorBuffer()) {
						err = "TryFastMirrorRead rejected clean owned texel range with no image start";
					} else {
						const uint64_t base_gen  = buffers.GpuWriteGeneration();
						const auto     base_tick = scheduler.CurrentTick();
						buffers.NoteWaitLabel(page_a + 128, 4, base_tick);
						if (buffers.TryFastMirrorRead(page_a, 256, false) != nullptr) {
							err = "TryFastMirrorRead accepted range overlapping pending wait label";
						}
						buffers.DropWaitLabels(page_a + 128, 4);
						if (err == nullptr) {
							const auto [wb, woff] = buffers.ObtainRange(page_b, 256, true);
							(void)wb;
							(void)woff;
							if (!buffers.GpuUnwrittenSince(base_gen, page_a, 256)) {
								err = "GpuUnwrittenSince invalidated ring range after unrelated GPU write";
							} else if (buffers.GpuUnwrittenSince(base_gen, page_b, 256)) {
								err = "GpuUnwrittenSince failed to detect GPU write to target range";
							}
						}
						if (err == nullptr) {
							const uint64_t mark = 0xdeadbeefu;
							const auto     off  = table_upload.Copy(&mark, sizeof(mark), 16);
							table_upload.ExtendWatch(table_upload.Lap(), off, sizeof(mark), base_tick + 1);
							const uint32_t cpu_val = 0x12345678u;
							Libs::LibKernel::Memory::TryWriteBacking(page_a, &cpu_val, sizeof(cpu_val));
							buffers.InvalidateMemory(page_a, Page, false);
							if (buffers.TryFastMirrorRead(page_a, 256, false, false) != nullptr) {
								err = "TryFastMirrorRead accepted CPU-modified range";
							}
						}
						if (err == nullptr) {
							const uint64_t ever_small_addr = page_a + 512u;
							const uint64_t ever_gen        = buffers.GpuWriteGeneration();
							if (!buffers.NeverGpuWritten(ever_small_addr, 256u) ||
							    !buffers.NoGpuBytesNow(ever_small_addr, 256u)) {
								err = "clean small range was not initially clean before NoteEverGpuLines";
							} else {
								BufferCacheTestAccess::NoteEverGpuLines(buffers, ever_small_addr, 256u);
								BufferCacheTestAccess::NoteGpuWriteEpoch(buffers, ever_small_addr, 256u);
								if (buffers.NeverGpuWritten(ever_small_addr, 256u)) {
									err = "NoteEverGpuLines failed to mark small range as ever GPU-written";
								} else if (buffers.GpuUnwrittenSince(ever_gen, ever_small_addr, 256u)) {
									err = "GpuUnwrittenSince failed to detect ever-written small range";
								} else if (!buffers.NoGpuBytesNow(ever_small_addr, 256u)) {
									err = "NoteEverGpuLines populated current GPU dirty lines for small range";
								}
							}
						}
						if (err == nullptr) {
							const uint64_t ever_large_addr = page + (uint64_t {64} << 20u);
							const uint64_t ever_large_size = uint64_t {1025} << 12u;
							const uint64_t ever_large_gen  = buffers.GpuWriteGeneration();
							if (!buffers.NeverGpuWritten(ever_large_addr, ever_large_size) ||
							    !buffers.NoGpuBytesNow(ever_large_addr, ever_large_size)) {
								err = "clean large range was not initially clean before NoteEverGpuLines";
							} else {
								BufferCacheTestAccess::NoteEverGpuLines(buffers, ever_large_addr, ever_large_size);
								BufferCacheTestAccess::NoteGpuWriteEpoch(buffers, ever_large_addr, ever_large_size);
								if (buffers.NeverGpuWritten(ever_large_addr, ever_large_size)) {
									err = "NoteEverGpuLines failed to mark large range as ever GPU-written";
								} else if (buffers.GpuUnwrittenSince(ever_large_gen, ever_large_addr, ever_large_size)) {
									err = "GpuUnwrittenSince failed to detect ever-written large range";
								} else if (!buffers.NoGpuBytesNow(ever_large_addr, ever_large_size)) {
									err = "NoteEverGpuLines populated current GPU dirty lines for large range";
								}
							}
						}
						if (err == nullptr) {
							const uint64_t page_c = page_b + 512u;
							buffers.CommitWriteTicks();
							(void)buffers.ObtainRange(page_b, 256, true);
							(void)buffers.ObtainRange(page_c, 256, true);
							const size_t after_first = BufferCacheTestAccess::PendingWritesSize(buffers);
							for (int i = 0; i < 8; ++i) {
								(void)buffers.ObtainRange(page_b, 256, true);
								(void)buffers.ObtainRange(page_c, 256, true);
							}
							const size_t after_repeat = BufferCacheTestAccess::PendingWritesSize(buffers);
							buffers.MarkColorMetadataChecked(page_b, 256, 0x5u);
							const bool checked_before = buffers.IsColorMetadataChecked(page_b, 256, 0x5u);
							(void)buffers.ObtainRange(page_b, 256, true);
							const bool checked_after = buffers.IsColorMetadataChecked(page_b, 256, 0x5u);
							buffers.CommitWriteTicks();
							(void)buffers.ObtainRange(page_b, 256, true);
							const size_t after_commit = BufferCacheTestAccess::PendingWritesSize(buffers);
							if (after_first != 2u || after_repeat != 2u) {
								err = "WrittenMemo failed to deduplicate alternating m_pending_writes within one tick";
							} else if (!checked_before || checked_after) {
								err = "WrittenMemo failed to invalidate newly marked color metadata check";
							} else if (after_commit != 1u) {
								err = "WrittenMemo failed to re-record pending write after CommitWriteTicks";
							}
						}
						if (err == nullptr) {
							const uint64_t known_addr = page_b + 1024u;
							uint32_t       read_word  = 0;
							buffers.FillBuffer(known_addr, 64u, 0x12345678u, false, true);
							buffers.CommitWriteTicks();
							if (!buffers.TryReadMirroredGpuWrites(known_addr, &read_word, sizeof(read_word)) ||
							    read_word != 0x12345678u) {
								err = "TryReadMirroredGpuWrites failed to serve known GPU fill";
							}
							if (err == nullptr) {
								buffers.NoteGpuWrites(known_addr, 64u, HeapWriteSource::Shader);
								buffers.CommitWriteTicks();
								if (buffers.TryReadMirroredGpuWrites(known_addr, &read_word, sizeof(read_word))) {
									err = "NoteGpuWrites failed to invalidate known GPU write shadow entry";
								}
							}
							if (err == nullptr) {
								buffers.FillBuffer(known_addr, 64u, 0x87654321u, false, true);
								buffers.CommitWriteTicks();
								read_word = 0;
								if (!buffers.TryReadMirroredGpuWrites(known_addr, &read_word, sizeof(read_word)) ||
								    read_word != 0x87654321u) {
									err = "TryReadMirroredGpuWrites failed after re-filling known GPU range";
								} else {
									buffers.InvalidateUnlessGpuModified(known_addr, 64u);
									if (buffers.TryReadMirroredGpuWrites(known_addr, &read_word, sizeof(read_word))) {
										err = "InvalidateUnlessGpuModified failed to invalidate known GPU write";
									}
								}
							}
							if (err == nullptr) {
								buffers.FillBuffer(known_addr, 64u, 0xaabbccddu, false, true);
								buffers.CommitWriteTicks();
								buffers.NoteDeviceAddressUse(BdaWriteTracking::ExplicitRanges);
								buffers.CommitWriteTicks();
								if (buffers.TryReadMirroredGpuWrites(known_addr, &read_word, sizeof(read_word))) {
									err = "NoteDeviceAddressUse failed to clear known GPU writes";
								}
							}
						}
						if (err == nullptr) {
							const uint64_t proactive_page = page + 2 * Page;
							std::memset(reinterpret_cast<void*>(proactive_page), 0, Page);
							buffers.FillBuffer(proactive_page, 64u, 0x55aa33ccu, false, true);
							buffers.CommitWriteTicks();
							if (!buffers.IsRegionGpuModified(proactive_page, Page)) {
								err = "proactive test page was not marked GPU-modified before flush";
							} else {
								buffers.NoteHotReplayPage(proactive_page + 128u);
								scheduler.Finish();
								scheduler.DrainPriorityOperations();
								if (buffers.IsRegionGpuModified(proactive_page, Page)) {
									err = "CompleteProactiveFeedback failed to auto-retire hot replay page";
								} else {
									uint32_t retired_word = 0;
									std::memcpy(&retired_word, reinterpret_cast<const void*>(proactive_page),
									            sizeof(retired_word));
									if (retired_word != 0x55aa33ccu) {
										err = "CompleteProactiveFeedback wrote wrong bytes to guest backing";
									}
								}
							}
							if (err == nullptr) {
								buffers.FillBuffer(proactive_page, 64u, 0x11223344u, false, true);
								buffers.CommitWriteTicks();
								scheduler.Flush();
								buffers.FillBuffer(proactive_page, 64u, 0x99887766u, false, true);
								buffers.CommitWriteTicks();
								scheduler.Finish();
								scheduler.DrainPriorityOperations();
								if (buffers.IsRegionGpuModified(proactive_page, Page)) {
									err = "CompleteProactiveFeedback failed to auto-retire subsequent write on hot page";
								} else {
									uint32_t latest_word = 0;
									std::memcpy(&latest_word, reinterpret_cast<const void*>(proactive_page),
									            sizeof(latest_word));
									if (latest_word != 0x99887766u) {
										err = "CompleteProactiveFeedback published stale GPU bytes after overwrite";
									}
								}
							}
						}
						BufferCacheTestAccess::ClearGpuRangeAndRelease(buffers, page_b, Page, page_b, page_b + Page);
					}
				}
				Libs::LibKernel::Memory::InstallGpuResources(nullptr);
				renderer->UnmapMemory(page, 4 * Page);
				scheduler.Finish();
				if (err != nullptr) {
				} else if (!epoch_before.valid || epoch_before != epoch_same) {
					err = "CurrentAroundBackingEpoch was not valid and stable on the GPU thread";
				} else if (!epoch_after_write.valid || epoch_after_write == epoch_before) {
					err = "CurrentAroundBackingEpoch did not advance after a GPU write";
				} else if (!epoch_after_clear.valid || epoch_after_clear == epoch_after_write) {
					err = "CurrentAroundBackingEpoch did not advance after clearing a GPU range";
				} else if (!valid_clean_a || !valid_clean_b || !valid_around_a || !valid_around_b ||
				           !stale_after_mutate) {
					err = "GPU-thread revalidation cache failed to reuse or invalidate across GuestReadLog instances";
				}
			});
			guest_gpu.WaitForIdle();
			renderer->ShutdownGpu();
			(void)sceKernelMunmap(base, MapBytes);
			failures += Report(err);
		}
	}
	if (failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_buffer_cache_pages: ok");
	return 0;
}
