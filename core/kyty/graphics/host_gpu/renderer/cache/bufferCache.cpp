#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/shaders/guest_apertures.inc"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "gpu_tiler_shaders/buffer_scatter_spv.h"
#include "gpu_tiler_shaders/wait_reg_mem_spv.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/spscQueue.h"
#include "common/timer.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/renderer/cache/mirrorEviction.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/submitStats.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <source_location>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;

vk::Result SubmitReadbackQueue(vk::Queue queue, const vk::SubmitInfo& submit, vk::Fence fence, uint64_t needed,
                               std::source_location where = std::source_location::current()) {
	if (!SubmitStats::Enabled()) {
		return queue.submit(1, &submit, fence);
	}
	const auto start  = Common::SteadyNs();
	const auto result = queue.submit(1, &submit, fence);
	const auto end    = Common::SteadyNs();
	SubmitStats::Record({.queue           = SubmitStats::Queue::Readback,
	                     .batches         = 1,
	                     .command_buffers = submit.commandBufferCount,
	                     .waits           = submit.waitSemaphoreCount,
	                     .call_ns         = end - start,
	                     .tick            = needed,
	                     .where           = where});
	return result;
}

template <typename Flush = std::nullptr_t>
std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write,
                                        bool wait = true, Flush flush_batch = nullptr) {
	auto [mapped, offset] = staging.Map(size, alignment, wait);
	bool flushed = false;
	if constexpr (!std::is_same_v<Flush, std::nullptr_t>) {
		if (mapped == nullptr && !wait && size <= staging.Size() && flush_batch()) {
			std::tie(mapped, offset) = staging.Map(size, alignment, true);
			flushed = true;
		}
	}
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		if (flushed) scheduler.PopPendingOperations();
		return {&staging, offset};
	}
	if (flushed) scheduler.PopPendingOperations();

	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferHostOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

constexpr uint64_t ReadAheadLimit = 256 * 1024;

struct ReadbackStats {
	std::atomic<uint64_t> cp_reads {0};
	std::atomic<uint64_t> cp_ns {0};
	std::atomic<uint64_t> cp_ordered {0};
	std::atomic<uint64_t> cp_ordered_ns {0};
	std::atomic<uint64_t> cp_not_waited {0};
	std::atomic<uint64_t> other_reads {0};
	std::atomic<uint64_t> other_ns {0};
	std::atomic<uint64_t> other_gpu_bytes {0};
	std::atomic<uint64_t> other_false_sharing {0};
	std::atomic<uint64_t> cp_staged {0};
	std::atomic<uint64_t> other_replayed {0};
	std::atomic<uint64_t> other_dispatch_ns {0};
	std::atomic<uint64_t> other_wait_ns {0};
	std::atomic<uint64_t> other_release_ns {0};
	std::atomic<uint64_t> released_async {0};
	std::atomic<uint64_t> replayed_after_copy {0};
	std::atomic<uint64_t> waited_after_copy {0};
	std::atomic<bool>     line_overflow {false};
	std::atomic<bool>     ever_line_overflow {false};
	std::atomic<uint64_t> line_compactions {0};
	std::atomic<uint64_t> line_compact_live {0};
	std::atomic<uint32_t> line_overflow_reason {0};
	std::atomic<int64_t>  last_line {0};
};

ReadbackStats g_readback_stats;

struct WriteBlockStats {
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> blocks {0};
	std::atomic<uint64_t> pages {0};
	std::atomic<uint64_t> uploaded {0};
	std::atomic<uint64_t> command {0};
	std::atomic<uint64_t> segment {0};
	std::atomic<uint64_t> gpu {0};
	std::atomic<uint64_t> image {0};
	std::atomic<uint64_t> buffer {0};
	std::atomic<uint64_t> other {0};
	std::atomic<uint64_t> already_open {0};
	std::atomic<uint64_t> command_image {0};
	std::atomic<uint64_t> address_bytes {0};
	std::atomic<uint64_t> address_cpu_dirty_bytes {0};
	std::atomic<uint64_t> replayed {0};
	std::atomic<uint64_t> replayed_copied {0};
	std::atomic<uint64_t> replayed_marked {0};
	std::atomic<uint64_t> replayed_read_back {0};
	std::atomic<uint64_t> replayed_kept {0};
	std::atomic<uint64_t> replayed_completions {0};
	std::atomic<uint64_t> replayed_early {0};
	std::atomic<int64_t>  last_line {0};
};

WriteBlockStats g_write_block_stats;


struct ReadbackReplay {
	bool     allowed   = false;
	bool     published = false;
	bool     copied    = false;
	uint8_t  load_size = 0;
	uint64_t begin     = 0;
	uint64_t end       = 0;
};

thread_local ReadbackReplay g_readback_replay;
alignas(8) thread_local std::array<uint8_t, 16> g_readback_load;
thread_local uint64_t g_replay_trace_id = 0;
thread_local BufferCache::ReadbackBulkStore g_readback_bulk_store {};

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

bool MirrorCheck() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_MIRROR_CHECK");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_MIRROR_CHECK: %s (0 or 1)\n", value);
		}
		return text == "1";
	}();
	return enabled;
}

std::vector<vk::BufferMemoryBarrier2> CopyBarriers(std::span<const vk::BufferCopy> copies, bool source,
                                                   const vk::BufferMemoryBarrier2& model) {
	constexpr size_t   MaxBarriers = 16;
	constexpr uint64_t FirstGap    = 64 * 1024;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.reserve(copies.size());
	for (const auto& copy: copies) {
		const auto offset = source ? copy.srcOffset : copy.dstOffset;
		ranges.emplace_back(offset, offset + copy.size);
	}
	std::sort(ranges.begin(), ranges.end());
	for (uint64_t gap = 0;; gap = gap == 0 ? FirstGap : gap * 4) {
		size_t count = 0;
		for (size_t index = 0; index < ranges.size(); index++) {
			if (count != 0 && ranges[index].first <= ranges[count - 1].second + gap) {
				ranges[count - 1].second = std::max(ranges[count - 1].second, ranges[index].second);
			} else {
				ranges[count++] = ranges[index];
			}
		}
		ranges.resize(count);
		if (count <= MaxBarriers) break;
	}
	std::vector<vk::BufferMemoryBarrier2> barriers(ranges.size(), model);
	for (size_t index = 0; index < ranges.size(); index++) {
		barriers[index].offset = ranges[index].first;
		barriers[index].size   = ranges[index].second - ranges[index].first;
	}
	return barriers;
}

using MirrorCopy = GuestMirror::CopyDirection;

template <typename Recorder>
void CopyMirror(const GuestMirror& mirror, const Recorder& native, vk::Buffer other,
                std::span<const vk::BufferCopy> copies, MirrorCopy direction) {
	const bool download = direction == MirrorCopy::Download;
	mirror.ForEachStorageCopy(copies, direction, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		native.copyBuffer(download ? backing : other, download ? other : backing, static_cast<uint32_t>(batch.size()),
		                  batch.data());
	});
}

void RecordMirrorDownload(const GraphicContext& graphics, const GuestMirror& mirror,
                          const CommandRecorder& native, vk::Buffer target,
                          std::span<const vk::BufferCopy> copies,
                          const vk::BufferMemoryBarrier2* extra_before = nullptr, bool war_after = false) {
	struct Batch {
		vk::Buffer backing;
		size_t     first = 0;
		size_t     count = 0;
	};
	std::vector<Batch>                    batches;
	std::vector<vk::BufferCopy>           flat_copies;
	std::vector<vk::BufferMemoryBarrier2> barriers;
	flat_copies.reserve(copies.size());
	const auto stages       = Buffer::AccessStages(graphics);
	const auto write_access = Buffer::WriteAccess(graphics);
	mirror.ForEachStorageCopy(copies, MirrorCopy::Download, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		const vk::BufferMemoryBarrier2 before {
		    .srcStageMask        = stages,
		    .srcAccessMask       = write_access,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
		    .dstAccessMask       = vk::AccessFlagBits2::eTransferRead,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = backing};
		const auto added = CopyBarriers(batch, true, before);
		barriers.insert(barriers.end(), added.begin(), added.end());
		batches.push_back({backing, flat_copies.size(), batch.size()});
		flat_copies.insert(flat_copies.end(), batch.begin(), batch.end());
	});
	if (batches.empty()) {
		return;
	}
	const size_t source_count = barriers.size();
	if (extra_before != nullptr) {
		barriers.push_back(*extra_before);
	}
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	for (const auto& batch: batches) {
		native.copyBuffer(batch.backing, target, static_cast<uint32_t>(batch.count),
		                  flat_copies.data() + batch.first);
	}
	if (war_after) {
		barriers.resize(source_count);
		for (auto& after: barriers) {
			after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
			after.srcAccessMask = vk::AccessFlagBits2::eNone;
			after.dstStageMask  = stages;
			after.dstAccessMask = vk::AccessFlagBits2::eNone;
		}
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	}
}

void RecordMirrorUpload(const GraphicContext& graphics, const GuestMirror& mirror,
                        const CommandRecorder& native, vk::Buffer source,
                        std::span<const vk::BufferCopy> copies, const vk::MemoryBarrier2* source_barrier = nullptr) {
	const auto stages       = Buffer::AccessStages(graphics);
	const auto write_access = Buffer::WriteAccess(graphics);
	const auto rw_access    = Buffer::ReadWriteAccess(graphics);
	if (source_barrier == nullptr) {
		mirror.ForEachStorageCopy(copies, MirrorCopy::Upload,
		                          [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
			                          if (!batch.empty()) {
				                          native.copyBufferWithBarriers(
				                              source, backing, static_cast<uint32_t>(batch.size()),
				                              batch.data(), stages, write_access, rw_access, false,
				                              false);
			                          }
		                          });
		return;
	}
	struct Batch {
		vk::Buffer backing;
		size_t     first = 0;
		size_t     count = 0;
	};
	std::vector<Batch>                    batches;
	std::vector<vk::BufferCopy>           flat_copies;
	std::vector<vk::BufferMemoryBarrier2> barriers;
	flat_copies.reserve(copies.size());
	mirror.ForEachStorageCopy(copies, MirrorCopy::Upload, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		const vk::BufferMemoryBarrier2 before {
		    .srcStageMask        = stages,
		    .srcAccessMask       = write_access,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
		    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = backing};
		const auto added = CopyBarriers(batch, false, before);
		barriers.insert(barriers.end(), added.begin(), added.end());
		batches.push_back({backing, flat_copies.size(), batch.size()});
		flat_copies.insert(flat_copies.end(), batch.begin(), batch.end());
	});
	if (batches.empty()) {
		return;
	}
	vk::DependencyInfo before_dep {};
	if (source_barrier != nullptr) {
		before_dep.setMemoryBarriers(*source_barrier);
	}
	before_dep.setBufferMemoryBarriers(barriers);
	native.pipelineBarrier2(before_dep);
	for (const auto& batch: batches) {
		native.copyBuffer(source, batch.backing, static_cast<uint32_t>(batch.count),
		                  flat_copies.data() + batch.first);
	}
	for (auto& after: barriers) {
		after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = stages;
		after.dstAccessMask = rw_access;
	}
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
}

}

struct BufferCache::ReadbackTrace {
	inline static std::atomic<uint64_t> next {1};
	uint64_t id = next.fetch_add(1, std::memory_order_relaxed);
	uint64_t address, size;
	const char* thread;
	const char* access;
	const char* path = "clean";
	uint64_t writer_tick = 0, device_tick = 0, submitted = 0, wait_tick = 0;
	uint64_t dirty = 0, shader = 0, immediate = 0;
	uint64_t decoded_load_bytes = 0;
	ReadbackCopyBytes copy_bytes;
	ReadbackBulkStore bulk_store;
	bool request_dirty = false, unknown_tick = false, pending = false, device_pending = false;
	bool imported = false, resident = false, async = false;
	int64_t join = 0, ordered = 0, dispatch_queue = 0, dispatch_work = 0, dispatch_call = 0;
	int64_t timeline = 0, fence = 0, priority = 0, publish = 0;
	int64_t release_queue = 0, release_work = 0, release_call = 0, total = 0;

	ReadbackTrace(uint64_t address, uint64_t size, bool cp, bool fault, bool write)
	    : address(address), size(size), thread(cp ? "cp" : "other"),
	      access(fault ? (write ? "write_fault" : "read_fault") : (write ? "invalidate" : "read")),
	      bulk_store(fault && write ? g_readback_bulk_store : ReadbackBulkStore {}) {}

	~ReadbackTrace() {
		const auto page = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto block = Common::AlignDown(address, CommandBlocks::BlockSize);
		std::fputs(fmt::format(
		    "[kyty-readback-detail] id={} thread={} access={} addr={:#x} size={} page={:#x} block={:#x} path={} "
		    "decoded_load_bytes={} copy_bytes={} requested_page_copy_bytes={} read_ahead_copy_bytes={} "
		    "follower_copy_bytes={} "
		    "request_dirty={} dirty_bytes={} shader_bytes={} immediate_bytes={} writer_tick={} unknown_tick={} "
		    "pending={} device_tick={} device_pending={} submitted={} wait_tick={} imported={} resident={} async={} "
		    "join_ns={} ordered_ns={} dispatch_queue_ns={} dispatch_work_ns={} dispatch_call_ns={} timeline_ns={} "
		    "fence_ns={} priority_ns={} publish_ns={} release_queue_ns={} release_work_ns={} release_call_ns={} total_ns={} "
		    "bulk_store_begin={:#x} bulk_store_bytes={} bulk_store_copy_bytes={}\n",
		    id, thread, access, address, size, page, block, path, decoded_load_bytes,
		    copy_bytes.requested + copy_bytes.read_ahead + copy_bytes.followers, copy_bytes.requested,
		    copy_bytes.read_ahead, copy_bytes.followers, request_dirty, dirty, shader, immediate,
		    writer_tick, unknown_tick, pending, device_tick, device_pending, submitted, wait_tick, imported, resident,
		    async, join, ordered, dispatch_queue, dispatch_work, dispatch_call, timeline, fence, priority, publish,
		    release_queue, release_work, release_call, total, bulk_store.begin, bulk_store.size,
		    copy_bytes.bulk_store).c_str(), stderr);
	}
};

BufferCache::ReadbackBulkStore BufferCache::ExchangeReadbackBulkStore(ReadbackBulkStore store) noexcept {
	if (store.size > UINT64_MAX - store.begin) store = {};
	return std::exchange(g_readback_bulk_store, store);
}

void BufferCache::AccumulateReadbackCopies(ReadbackCopyBytes& bytes, uint64_t address, uint64_t size,
                                           uint64_t decoded_load_bytes, std::span<const vk::BufferCopy> copies,
                                           bool follower, ReadbackBulkStore bulk_store) const {
	const auto requested_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto requested_end = Common::AlignUp(address + std::max(size, decoded_load_bytes), TRACKER_PAGE_SIZE);
	for (const auto& copy: copies) {
		const auto guest = m_storage->GuestAddress(copy.srcOffset);
		const auto copy_end = copy.size > UINT64_MAX - guest ? UINT64_MAX : guest + copy.size;
		if (bulk_store.size != 0) {
			const auto bulk_begin = std::max(guest, bulk_store.begin);
			const auto bulk_end = std::min(copy_end, bulk_store.begin + bulk_store.size);
			if (bulk_begin < bulk_end) bytes.bulk_store += bulk_end - bulk_begin;
		}
		if (follower) {
			bytes.followers += copy.size;
			continue;
		}
		const auto overlap_begin = std::max(guest, requested_begin);
		const auto overlap_end = std::min(copy_end, requested_end);
		const auto requested = overlap_begin < overlap_end ? overlap_end - overlap_begin : 0;
		bytes.requested += requested;
		bytes.read_ahead += copy.size - requested;
	}
}

void BufferCache::RecordReadbackTraceState(ReadbackTrace& trace, uint64_t address, uint64_t size) {
	if (size == 0 || size > UINT64_MAX - address) return;
	const auto first = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	const auto& [shader, immediate] = *m_trace_writers;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		trace.request_dirty = m_gpu_modified_ranges.Intersects(address, size);
		m_gpu_modified_ranges.ForEachInRange(first, end - first, [&](uint64_t begin, uint64_t stop) {
			trace.dirty += stop - begin;
			const auto latest = m_write_ticks.Latest(begin, stop);
			if (latest == UINT64_MAX) trace.unknown_tick = true;
			else trace.writer_tick = std::max(trace.writer_tick, latest);
			shader.ForEachInRange(begin, stop - begin, [&](uint64_t a, uint64_t b) { trace.shader += b - a; });
			immediate.ForEachInRange(begin, stop - begin, [&](uint64_t a, uint64_t b) { trace.immediate += b - a; });
		});
	}
	trace.pending = std::ranges::any_of(m_pending_writes, [&](const auto& write) {
		return write.first < end && first < write.first + write.second;
	});
	trace.device_tick = m_device_address_tick;
	trace.device_pending = m_device_address_pending;
	trace.submitted = m_scheduler.SubmittedTick();
	trace.imported = m_host_view->Lookup(address) != 0;
	trace.resident = IsResident(address);
}

void BufferCache::CollectDownloadCopies(uint64_t vaddr, uint64_t size, std::vector<vk::BufferCopy>& copies,
                                        uint64_t& total_size, const InFlightReadback* reserve_inflight) {
	const auto& buffer = *m_storage;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept { ranges.emplace_back(address, bytes); });
	if (!ranges.empty()) {
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			for (const auto& [address, bytes]: ranges) {
				m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
				                                       "buffer download");
				m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
					while (start < end) {
						const auto chunk = m_guest_mirror->ContiguousSize(start, end - start);
						EXIT_IF(chunk == 0);
						copies.emplace_back(buffer.Offset(start), total_size, chunk);
						total_size += Common::AlignUp(chunk, 64);
						start += chunk;
					}
				});
				if (m_gpu_modified_ranges.Subtract(address, bytes)) {
					NoteGpuModifiedChange(address, bytes, false);
				}
			}
			if (reserve_inflight != nullptr && !copies.empty()) {
				m_inflight_readbacks.push_back(*reserve_inflight);
				PublishInFlightReadbacksLocked();
			}
		}
		for (const auto& [address, bytes]: ranges) {
			ForgetColorMetadataChecks(address, bytes);
		}
	}
	if (!copies.empty()) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	}
}

void BufferCache::ApplyPendingReplayedWrites() {
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(0, UINT64_MAX);
	}
}

uint64_t BufferCache::MeasureDownloadBytes(uint64_t vaddr, uint64_t size) {
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept { ranges.emplace_back(address, bytes); });
	if (ranges.empty()) {
		return 0;
	}
	uint64_t        total_size = 0;
	std::lock_guard readback_lock(m_readback_state_mutex);
	for (const auto& [address, bytes]: ranges) {
		m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			while (start < end) {
				const auto chunk = m_guest_mirror->ContiguousSize(start, end - start);
				EXIT_IF(chunk == 0);
				total_size += Common::AlignUp(chunk, 64);
				start += chunk;
			}
		});
	}
	return total_size;
}

template <bool async>
bool BufferCache::DownloadMemory(uint64_t vaddr, uint64_t size, ReadbackTrace* trace,
                                 InFlightReadback* reserve_inflight) {
	KYTY_FRAME_STAGE(Readback);
	if (m_upload_batching) {
		RecordUploadBatch();
	}
	ApplyPendingReplayedWrites();
	const auto&                 buffer = *m_storage;
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	StreamBuffer::Download      download {};
	if constexpr (!async) {
		CollectDownloadCopies(vaddr, size, copies, total_size, reserve_inflight);
		if (copies.empty()) {
			return false;
		}
		CheckMirrorCopies(copies);
		if (DownloadOnReadbackQueue(copies, total_size)) {
			if (trace) {
				AccumulateReadbackCopies(trace->copy_bytes, trace->address, trace->size,
				                         trace->decoded_load_bytes, copies, false, trace->bulk_store);
				trace->path = "gpu_copy_queue";
			}
			return true;
		}
		download = m_download_buffer.MapDownload(total_size, 64);
	} else {
		const uint64_t estimated_size = MeasureDownloadBytes(vaddr, size);
		if (estimated_size == 0) {
			return false;
		}
		download = m_download_buffer.MapDownload(estimated_size, 64);
		if (reserve_inflight != nullptr) {
			reserve_inflight->tick = m_scheduler.CurrentTick();
		}
		CollectDownloadCopies(vaddr, size, copies, total_size, reserve_inflight);
		if (copies.empty()) {
			return false;
		}
		if (total_size > estimated_size) {
			const auto prev_tick = reserve_inflight != nullptr ? reserve_inflight->tick : 0;
			download             = m_download_buffer.MapDownload(total_size, 64);
			const auto next_tick = m_scheduler.CurrentTick();
			if (reserve_inflight != nullptr && next_tick != prev_tick) {
				std::lock_guard readback_lock(m_readback_state_mutex);
				for (auto& entry: m_inflight_readbacks) {
					if (entry.begin == reserve_inflight->begin && entry.end == reserve_inflight->end &&
					    entry.tick == prev_tick && entry.batch_id == reserve_inflight->batch_id) {
						entry.tick = next_tick;
						break;
					}
				}
				PublishInFlightReadbacksLocked();
				reserve_inflight->tick = next_tick;
			}
		}
		CheckMirrorCopies(copies);
	}
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	RecordMirrorDownload(m_graphics, *m_guest_mirror, native, download.buffer->Handle(), copies, nullptr, true);
	if (trace) {
		AccumulateReadbackCopies(trace->copy_bytes, trace->address, trace->size,
		                         trace->decoded_load_bytes, copies, false, trace->bulk_store);
		if constexpr (!async) trace->path = "gpu_main_queue";
	}

	command.DeferHostReadBarrier(download.buffer->Handle(), vk::PipelineStageFlagBits::eTransfer,
	                             vk::AccessFlagBits::eTransferWrite);
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (auto& copy: copies) {
		copy.srcOffset = buffer.GuestAddress(copy.srcOffset);
		written_begin = std::min<uint64_t>(written_begin, copy.srcOffset);
		written_end   = std::max<uint64_t>(written_end, copy.srcOffset + copy.size);
	}
	auto publish = [total_size, copies = std::move(copies),
	                download = std::move(download), resources = m_resources] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			const auto* data = download.mapped + (copy.dstOffset - download.offset);
			if (async && resources != nullptr) {
				(void)resources->PublishDeferredBufferReadback(copy.srcOffset, data, copy.size);
			} else {
				Libs::LibKernel::Memory::WriteBacking(copy.srcOffset, data, copy.size);
			}
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish), written_begin,
		                                   written_end - written_begin);
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache, RenderContext* resources)
    : m_graphics(graphics), m_scheduler(scheduler), m_resources(resources),
      m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_null_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 16),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 64 * MiB, MemoryTelemetry::Kind::Staging),
      m_stream_buffer(graphics, scheduler,
                      graphics.IsLowVramDiscreteGpu() ? MemoryUsage::Upload : MemoryUsage::Stream, 16 * MiB,
                      graphics.IsLowVramDiscreteGpu() ? MemoryTelemetry::Kind::Stream : MemoryTelemetry::Kind::Buffer),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 16 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 32 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	if (const char* trace = std::getenv("KYTY_READBACK_TRACE"); trace && std::string_view(trace) == "1") {
		m_trace_writers = std::make_unique<TraceWriters>();
	}
	m_scheduler.BeginCommand();
	m_fault_manager.PrepareFaultBuffer();
	SetVulkanObjectNameF(m_graphics.device, m_null_buffer.Handle(), "Kyty.NullBuffer");
	m_null_buffer.Fill(0, 16, 0);
	if (const auto refusal = GuestMirror::Unsupported(m_graphics); !refusal.empty()) {
		EXIT("[kyty-mirror] no mirror: %s; AnyKyty keeps the guest memory the GPU reads in a sparse buffer and needs "
		     "sparseBinding, sparseResidencyBuffer and a queue that binds sparse memory\n",
		     refusal.c_str());
	}
	const std::array<uint64_t, 1> chosen {m_graphics.mirror_size};
	m_guest_mirror = m_graphics.mirror_size != 0
	                     ? std::make_unique<GuestMirror>(m_graphics, chosen, m_graphics.mirror_base, GUEST_END - m_graphics.mirror_base)
	                     : std::make_unique<GuestMirror>(m_graphics, GuestMirror::DefaultSizes, m_graphics.mirror_base, GUEST_END - m_graphics.mirror_base);
	::Log::WriteToConsoleAndLog(fmt::format("[kyty-mirror] {}\n", m_guest_mirror->Description()));
	if (!m_guest_mirror->Available()) {
		EXIT("[kyty-mirror] %s; AnyKyty keeps the guest memory the GPU reads in a sparse buffer of 64 GiB or more and "
		     "cannot run on this GPU\n",
		     m_guest_mirror->Description().c_str());
	}
	EXIT_IF(m_guest_mirror->Base() % GuestMirror::WindowSize != 0);
	SetVulkanObjectNameF(m_graphics.device, m_guest_mirror->Handle(), "Kyty.GuestMirror[size=0x{:x}]",
	                     m_guest_mirror->Size());
	m_storage = std::make_unique<Buffer>(
	    m_graphics, m_scheduler, m_guest_mirror->Base(), m_guest_mirror->Size(),
	    MirrorWindow {m_guest_mirror->Handle(), m_guest_mirror->DeviceAddress(), m_guest_mirror->Base(), m_guest_mirror.get()});
	m_host_view = std::make_unique<GuestHostView>(m_graphics, m_scheduler, m_staging_buffer, m_guest_mirror->Base(),
	                                              m_guest_mirror->GuestSpan());
	static_assert(LOWER_ADDRESS_SIZE == (1ull << GUEST_LOWER_SIZE_BITS));
	static_assert(LibKernel::Memory::kExtendedMemoryBase == (1ull << GUEST_EXTENDED_BASE_BITS));
	static_assert(LibKernel::Memory::kExtendedMemorySize == (1ull << GUEST_EXTENDED_SIZE_BITS));
	const uint64_t metadata[] {m_guest_mirror->DeviceAddress(), m_guest_mirror->Base(),
	                           m_guest_mirror->GuestSpan(), 0,
	                           FAULT_BITMAP_OFFSET / sizeof(uint32_t) | (USE_BITMAP_OFFSET / sizeof(uint32_t)) << 32u,
	                           WRITE_BITMAP_OFFSET / sizeof(uint32_t), LibKernel::Memory::kExtendedMemoryBase,
	                           LOWER_ADDRESS_SIZE, m_host_view->TableAddress()};
	static_assert(sizeof(metadata) == HOST_TABLE_OFFSET + sizeof(uint64_t) && sizeof(metadata) <= RESIDENCY_OFFSET);
	EXIT_IF(m_host_view->TableAddress() == 0);
	const auto source = m_staging_buffer.Copy(metadata, sizeof(metadata), alignof(uint64_t));
	GetFaultBuffer()->CopyFrom(m_scheduler.Current(), m_staging_buffer, source, 0, sizeof(metadata), false);
	m_residency_words.resize(RESIDENCY_SIZE / sizeof(uint32_t));
	m_scheduler.SetSubmitHook(
	    [](void* self, CommandBuffer& command, SubmitInfo& submit) {
		    auto* cache = static_cast<BufferCache*>(self);
		    if (cache->m_upload_batching) {
			    cache->RecordUploadBatch();
		    }
		    cache->RecordMirrorCopies(command);
		    cache->SubmitGuestMirror(submit);
	    },
	    this);
}

BufferCache::DeviceRelease BufferCache::ReleaseDeviceMemory() {
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		m_pending_gpu_labels.clear();
		m_pending_gpu_label_count.store(0, std::memory_order_release);
	}
	m_hot_read_pages.clear();
	m_pending_proactive_pages.clear();
	DeviceRelease release;
	if (m_guest_mirror != nullptr) release.mirror = m_guest_mirror->Teardown();
	if (m_host_view != nullptr) release.imports = m_host_view->Teardown();
	return release;
}

BufferCache::~BufferCache() {
	m_scheduler.SetSubmitHook(nullptr, nullptr);
	WaitReadbackQueueCopies();
	MemoryTelemetry::Destroy(m_graphics.device, m_wait_pipeline);
	m_graphics.device.destroyPipelineLayout(m_wait_layout);
	m_graphics.device.destroyDescriptorSetLayout(m_wait_set_layout);
	m_guest_mirror->ForEachRequested(m_guest_mirror->Base(), m_guest_mirror->GuestSpan(), [this](uint64_t begin, uint64_t end) {
		if (m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
			EXIT("BufferCache: destroyed with GPU-modified memory in the mirror\n");
		}
	});
	m_storage.reset();
	m_host_view.reset();
	m_guest_mirror.reset();
	if (m_scatter_pipeline) {
		MemoryTelemetry::Destroy(m_graphics.device, m_scatter_pipeline);
	}
	if (m_scatter_layout) {
		m_graphics.device.destroyPipelineLayout(m_scatter_layout);
	}
	if (m_readback.pool) {
		m_graphics.device.destroyFence(m_readback.fence);
		MemoryTelemetry::Destroy(m_graphics.device, m_readback.pool);
	}
	for (auto& slot: m_readback_slots) {
		if (slot.queue.pool) {
			(void)m_graphics.device.waitForFences(1, &slot.queue.fence, VK_TRUE, UINT64_MAX);
			m_graphics.device.destroyFence(slot.queue.fence);
			MemoryTelemetry::Destroy(m_graphics.device, slot.queue.pool);
		}
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_gpu_modified_ranges.Empty()) {
			EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool guest_fault) {
	m_texture_cache.NoteMetadataWrite(vaddr, size);
	if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) InvalidateKnownGpuWrites(vaddr, size);
	for (;;) {
		bool gpu_modified = false;
		m_memory_tracker.InvalidateRegion(vaddr, size, [&gpu_modified] { gpu_modified = true; });
		if (!gpu_modified) {
			return;
		}
		ReadMemory(vaddr, size, true, guest_fault);
	}
}

void BufferCache::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid memory-invalidation range\n");
	}
	m_texture_cache.NoteMetadataWrite(vaddr, size);
	if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) InvalidateKnownGpuWrites(vaddr, size);
	bool requested = false;
	m_memory_tracker.InvalidateRegion(vaddr, size, [&] {
		if (std::exchange(requested, true)) return;
		if (GuestGpu::IsGpuThread()) {
			DiscardGpuWrites(vaddr, size);
			return;
		}
		m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size] { DiscardGpuWrites(vaddr, size); });
	});
}

void BufferCache::DiscardGpuWrites(uint64_t vaddr, uint64_t size) {
	KYTY_FRAME_STAGE(Sync);
	const auto end   = vaddr + size;
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	if (!IsRegionRegistered(vaddr, size)) {
		return;
	}
	const auto read_inflight = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return InFlightReadbackTick(first, last);
	};
	if (const auto inflight = read_inflight(); inflight != 0) {
		m_scheduler.Wait(inflight);
		m_scheduler.WaitPriorityOperations(inflight);
		std::lock_guard readback_lock(m_readback_state_mutex);
		std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) { return readback.tick <= inflight; });
		PublishInFlightReadbacksLocked();
	}
	for (const auto& [begin, stop]: {std::pair {first, vaddr}, std::pair {end, last}}) {
		bool intersects = false;
		if (begin < stop) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			intersects = m_gpu_modified_ranges.Intersects(begin, stop - begin);
		}
		if (!intersects) continue;
		(void)DownloadMemory<false>(begin, stop - begin);
	}
	if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
		InvalidateCopyFeedback(first, last - first);
	}
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		InvalidatePendingGpuLabelsLocked(first, last - first);
		if (m_gpu_modified_ranges.Subtract(first, last - first)) {
			NoteGpuModifiedChange(first, last - first, false);
		}
		HandOverGpuToCpu(vaddr, size, first, last);
	}
	ForgetColorMetadataChecks(first, last - first);
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
			InvalidateCopyFeedback(vaddr, size);
		}
		if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
			InvalidateKnownGpuWrites(vaddr, size);
		}
		m_texture_cache.NoteMetadataWrite(vaddr, size);
		m_memory_tracker.MarkRegionAsCpuModifiedUnlessGpuDirty(vaddr, size);
	}
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size,
                                              std::vector<std::pair<uint64_t, uint64_t>>& gpu_pages) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
			InvalidateCopyFeedback(vaddr, size);
		}
		if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
			InvalidateKnownGpuWrites(vaddr, size);
		}
		m_texture_cache.NoteMetadataWrite(vaddr, size);
		m_memory_tracker.MarkRegionAsCpuModifiedUnlessGpuDirty(
		    vaddr, size, [&](uint64_t begin, uint64_t bytes) { gpu_pages.emplace_back(begin, bytes); });
	}
}

namespace {

struct NonImageBlockSpan {
	uint64_t begin      = 0;
	uint64_t end        = 0;
	bool     full_block = false;
	bool     image_page = false;
};

[[nodiscard]] NonImageBlockSpan FindNonImageBlockSpan(const TextureCache& textures, uint64_t block,
                                                      uint64_t page) noexcept {
	static_assert(CommandBlocks::BlockSize == 16 * TRACKER_PAGE_SIZE);
	constexpr uint32_t BlockPages = static_cast<uint32_t>(CommandBlocks::BlockSize / TRACKER_PAGE_SIZE);
	const uint16_t     mask       = textures.RegisteredBlockPageMask(block);
	if (mask == 0u) {
		return {block, block + CommandBlocks::BlockSize, true, false};
	}
	const uint32_t page_index = static_cast<uint32_t>((page - block) / TRACKER_PAGE_SIZE);
	if ((mask & (uint16_t {1} << page_index)) != 0u) {
		return {page, page + TRACKER_PAGE_SIZE, false, true};
	}
	const uint32_t lo    = static_cast<uint32_t>(mask & ((1u << page_index) - 1u));
	const uint32_t first = lo == 0u ? 0u : static_cast<uint32_t>(32 - std::countl_zero(lo));
	const uint32_t hi    = static_cast<uint32_t>(mask) >> (page_index + 1u);
	const uint32_t last  = hi == 0u ? BlockPages : page_index + 1u + static_cast<uint32_t>(std::countr_zero(hi));
	return {block + uint64_t {first} * TRACKER_PAGE_SIZE, block + uint64_t {last} * TRACKER_PAGE_SIZE, false, false};
}

}

BufferCache::WriteFaultOwner BufferCache::InvalidateGuestWriteFault(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	const auto        page       = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto        block      = Common::AlignDown(page, FaultBlockSize);
	const bool        command    = m_memory_tracker.IsCommandBlock(page);
	const bool        segment    = !command && m_memory_tracker.IsSegmentBlock(page);
	NonImageBlockSpan span {block, block + FaultBlockSize, true, false};
	if (command || segment) {
		span = FindNonImageBlockSpan(m_texture_cache, block, page);
	}
	const bool open_block = (command || segment) && !span.image_page && (span.end - span.begin > TRACKER_PAGE_SIZE);
	const auto owner_of   = [&](bool gpu, bool tracked) {
		return command   ? WriteFaultOwner::CommandBuffer
		       : segment ? WriteFaultOwner::CommandSegment
		       : gpu     ? WriteFaultOwner::GpuNeighbor
		       : tracked ? WriteFaultOwner::Buffer
		                 : WriteFaultOwner::Other;
	};
	const auto end  = block + FaultBlockSize;
	uint64_t   mark = TRACKER_PAGE_SIZE;
	if (!command && !segment && page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) && MayMarkAhead()) {
		const auto clean = m_memory_tracker.CleanGpuPrefix(page, end - page);
		if (clean > TRACKER_PAGE_SIZE) {
			mark = clean;
		}
	}
	m_texture_cache.NoteMetadataWrite(page, mark);
	auto&      stats   = g_write_block_stats;
	bool       gpu_any = false;
	const bool already_open =
	    open_block && !span.full_block
	        ? m_memory_tracker.WriteFaultFindsOpenSpan(page, FaultBlockSize, span.begin, span.end - span.begin, true,
	                                                   mark, &gpu_any)
	        : m_memory_tracker.WriteFaultFindsOpen(page, FaultBlockSize, open_block, mark, &gpu_any);
	if (already_open) {
		stats.already_open.fetch_add(1, std::memory_order_relaxed);
		return owner_of(gpu_any, false);
	}
	const auto probe = open_block && !span.full_block
	                       ? m_memory_tracker.FaultWriteSpan(page, FaultBlockSize, span.begin, span.end - span.begin,
	                                                         true, mark)
	                       : m_memory_tracker.FaultWrite(page, FaultBlockSize, open_block, mark);
	const auto owner = owner_of(probe.gpu, probe.tracked);
	if (probe.opened != 0) {
		stats.blocks.fetch_add(1, std::memory_order_relaxed);
		stats.pages.fetch_add(probe.opened, std::memory_order_relaxed);
	}
	if (!probe.done) {
		InvalidateMemory(vaddr, 1, true);
	}
	return owner;
}

BufferCache::WriteFaultOwner BufferCache::InvalidateFaultedPage(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	static_assert(TRACKER_REGION_SIZE % FaultBlockSize == 0);
	const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	if (!GuestGpu::IsGpuThread() && !GuestGpu::IsCommandProcessorThread() &&
	    GuestRange {Common::AlignDown(page, FaultBlockSize), FaultBlockSize}.Valid()) {
		return InvalidateGuestWriteFault(vaddr);
	}
	m_memory_tracker.NoteGuestWriteFault(page);
	const auto end = Common::AlignDown(page, FaultBlockSize) + FaultBlockSize;
	if (page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) && MayMarkAhead()) {
		const auto clean = m_memory_tracker.CleanGpuPrefix(page, end - page);
		if (clean > TRACKER_PAGE_SIZE) {
			InvalidateMemory(page, clean, true);
			return WriteFaultOwner::Other;
		}
	}
	InvalidateMemory(vaddr, 1, true);
	return WriteFaultOwner::Other;
}

bool BufferCache::MayMarkAhead() const noexcept {
	return m_indirect_writes_pending.load(std::memory_order_acquire) == 0;
}

void BufferCache::CountWriteFault(WriteFaultOwner owner, bool image) {
	auto& stats = g_write_block_stats;
	stats.faults.fetch_add(1, std::memory_order_relaxed);
	if (image && (owner == WriteFaultOwner::CommandBuffer || owner == WriteFaultOwner::CommandSegment)) {
		stats.command_image.fetch_add(1, std::memory_order_relaxed);
	}
	auto& counter = owner == WriteFaultOwner::CommandBuffer    ? stats.command
	                : owner == WriteFaultOwner::CommandSegment ? stats.segment
	                : owner == WriteFaultOwner::GpuNeighbor    ? stats.gpu
	                : image                                 ? stats.image
	                : owner == WriteFaultOwner::Buffer      ? stats.buffer
	                                                        : stats.other;
	counter.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	KYTY_FRAME_STAGE(Readback);
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto publication_size = guest_fault && size == 1
	                                  ? std::max<uint64_t>(size, g_readback_replay.load_size) : size;
	if (const auto fence = m_scheduler.PendingGuestWrites(vaddr, publication_size); fence.id != 0) {
		auto& gpu = m_scheduler.Context().GetGpu();
		if (fence.regular_tick != 0 || GuestGpu::IsGpuThread() ||
		    (fence.tick >= m_scheduler.CurrentTick() && !gpu.PostReadbackCommand([this, tick = fence.tick] {
			    if (tick >= m_scheduler.CurrentTick()) m_scheduler.Flush();
		    }))) {
			gpu.SendReadbackCommandSync([this, vaddr, publication_size] {
				m_scheduler.WaitGuestWrites(vaddr, publication_size);
			});
		} else {
			m_scheduler.WaitGuestWritesUpTo(vaddr, publication_size, fence.id);
		}
	}
	if (!GuestGpu::IsGpuThread()) {
		ReadMemoryAsync(vaddr, size, is_write, guest_fault);
		return;
	}
	auto trace = m_trace_writers ? std::make_unique<ReadbackTrace>(vaddr, size, false, guest_fault, is_write) : nullptr;
	if (trace) {
		trace->thread = "gpu";
		trace->path = "gpu_clean";
		trace->decoded_load_bytes = guest_fault && size == 1 && !is_write ? g_readback_replay.load_size : 0;
	}
	const auto request_start = trace ? SteadyNs() : 0;
	m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size, is_write, guest_fault, trace = trace.get()] {
		if (trace) RecordReadbackTraceState(*trace, vaddr, size);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			if (trace) trace->path = "gpu_unregistered";
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			if (trace) trace->path = "gpu_feedback";
			return;
		}
		const auto read        = guest_fault ? ReadAheadRange(vaddr, size) : ReadAheadSpan {vaddr, size};
		const auto pages_begin = Common::AlignDown(read.begin, TRACKER_PAGE_SIZE);
		const auto pages_end   = Common::AlignUp(read.begin + read.size, TRACKER_PAGE_SIZE);
		const auto read_inflight = [&] {
			std::lock_guard readback_lock(m_readback_state_mutex);
			return InFlightReadbackTick(pages_begin, pages_end);
		};
		if (const auto inflight = read_inflight(); inflight != 0) {
			if (trace) trace->path = "gpu_inflight";
			m_scheduler.Wait(inflight);
			m_scheduler.WaitPriorityOperations(inflight);
			std::lock_guard readback_lock(m_readback_state_mutex);
			std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) {
				return readback.tick <= inflight;
			});
			PublishInFlightReadbacksLocked();
		}
		const bool downloaded = DownloadMemory<false>(read.begin, read.size, trace);
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			const bool clear_gpu = downloaded || !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin);
			if (clear_gpu && is_write) {
				HandOverGpuToCpu(vaddr, size, pages_begin, pages_end);
			} else if (clear_gpu) {
				UnmarkGpuModified(read.begin, read.size);
			} else if (is_write) {
				m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			}
		}
	}, false);
	if (trace) trace->total = SteadyNs() - request_start;
}

void BufferCache::ReadMemoryAsync(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	const bool command_processor = GuestGpu::IsCommandProcessorThread();
	const auto started           = SteadyNs();
	ReadMemoryAsyncTimed(vaddr, size, is_write, guest_fault, command_processor);
	auto&      stats   = g_readback_stats;
	const auto elapsed = static_cast<uint64_t>(SteadyNs() - started);
	(command_processor ? stats.cp_reads : stats.other_reads).fetch_add(1, std::memory_order_relaxed);
	(command_processor ? stats.cp_ns : stats.other_ns).fetch_add(elapsed, std::memory_order_relaxed);
}

void BufferCache::AllowReplayAfterReadback(uint8_t load_size) noexcept {
	g_readback_replay = {.allowed = true, .load_size = load_size};
	g_replay_trace_id = 0;
}

bool BufferCache::TakeReplayAfterReadback(uint64_t* begin, uint64_t* end, const uint8_t** copied) noexcept {
	const auto replay = std::exchange(g_readback_replay, {});
	*begin            = replay.begin;
	*end              = replay.end;
	*copied           = replay.copied ? g_readback_load.data() + replay.begin % 8 : nullptr;
	return replay.published;
}

void BufferCache::NoteReplayAfterReadback(bool replayed) noexcept {
	(replayed ? g_readback_stats.replayed_after_copy : g_readback_stats.waited_after_copy)
	    .fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::WaitReadbackRelease() {
	const auto id = std::exchange(g_replay_trace_id, 0);
	const auto start = id ? SteadyNs() : 0;
	m_scheduler.Context().GetGpu().SendReadbackCommandSync([] {});
	if (id) {
		std::fprintf(stderr, "[kyty-readback-replay] id=%" PRIu64 " wait_ns=%" PRId64 "\n", id, SteadyNs() - start);
	}
}

void BufferCache::NoteReplayedRead() {
	g_readback_stats.other_replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteStagedCommandProcessorRead() {
	g_readback_stats.cp_staged.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::LogWriteBlockSummary() {
	auto&      stats = g_write_block_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto faults   = stats.faults.exchange(0, std::memory_order_relaxed);
	const auto blocks   = stats.blocks.exchange(0, std::memory_order_relaxed);
	const auto pages    = stats.pages.exchange(0, std::memory_order_relaxed);
	const auto uploaded = stats.uploaded.exchange(0, std::memory_order_relaxed);
	const auto command  = stats.command.exchange(0, std::memory_order_relaxed);
	const auto segment  = stats.segment.exchange(0, std::memory_order_relaxed);
	const auto gpu      = stats.gpu.exchange(0, std::memory_order_relaxed);
	const auto image    = stats.image.exchange(0, std::memory_order_relaxed);
	const auto buffer   = stats.buffer.exchange(0, std::memory_order_relaxed);
	const auto other    = stats.other.exchange(0, std::memory_order_relaxed);
	const auto open     = stats.already_open.exchange(0, std::memory_order_relaxed);
	const auto cmd_img  = stats.command_image.exchange(0, std::memory_order_relaxed);
	const auto opened   = RegionManager::TakeOpenedUploadBytes();
	const auto written  = MemoryTracker::TakeWrittenUploadStats();
	const auto tracker  = TrackingSpinLock::TakeContention(SpinLockClass::Tracker);
	const auto pagelock = TrackingSpinLock::TakeContention(SpinLockClass::Pages);
	const auto textures = TrackingSpinLock::TakeContention(SpinLockClass::Textures);
	const auto others   = TrackingSpinLock::TakeContention(SpinLockClass::Other);
	const auto seconds  = static_cast<double>(now - last) / 1e9;
	const auto address  = stats.address_bytes.exchange(0, std::memory_order_relaxed);
	const auto dirty    = stats.address_cpu_dirty_bytes.exchange(0, std::memory_order_relaxed);
	const auto replayed = stats.replayed.exchange(0, std::memory_order_relaxed);
	const auto copied   = stats.replayed_copied.exchange(0, std::memory_order_relaxed);
	const auto marked   = stats.replayed_marked.exchange(0, std::memory_order_relaxed);
	const auto read_back = stats.replayed_read_back.exchange(0, std::memory_order_relaxed);
	const auto kept      = stats.replayed_kept.exchange(0, std::memory_order_relaxed);
	const auto completions = stats.replayed_completions.exchange(0, std::memory_order_relaxed);
	const auto early       = stats.replayed_early.exchange(0, std::memory_order_relaxed);
	if (replayed + completions != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-write-replay] summary of the last {:.0f} s: {} guest stores on pages the GPU wrote elsewhere replayed on the "
		    "backing view without waiting for a readback, {} writes the CPU completed for the GPU (labels, DMA immediates, "
		    "EOP data, counters) on such pages queued for the GPU copy, {} of all these taken early by a command reading "
		    "them; on the execution thread, {} merged ranges copied to the GPU copy ({} of them over bytes a GPU write noted "
		    "after the store), {} marked written because their page had no GPU bytes left, {} read back because no copy "
		    "could be made\n",
		    seconds, replayed, completions, early, copied, kept, marked, read_back));
	}
	if (address != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-address-writes] summary of the last {:.0f} s: {:.1f} MiB of resident mirror pages written by shaders through "
		    "device addresses when the write bitmap was read, {:.1f} MiB of them already written by the CPU since\n",
		    seconds, static_cast<double>(address) / (1 << 20), static_cast<double>(dirty) / (1 << 20)));
	}
	if (tracker.waits + pagelock.waits + textures.waits + others.waits != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-locks] summary of the last {:.0f} s: contended acquisitions of a TrackingSpinLock and time spent waiting: "
		    "{} on tracker regions ({:.1f} ms), {} on page manager regions ({:.1f} ms), {} on the texture cache ({:.1f} ms), {} "
		    "on others ({:.1f} ms)\n",
		    seconds, tracker.waits, static_cast<double>(tracker.ns) / 1e6, pagelock.waits,
		    static_cast<double>(pagelock.ns) / 1e6, textures.waits, static_cast<double>(textures.ns) / 1e6, others.waits,
		    static_cast<double>(others.ns) / 1e6));
	}
	if (faults == 0 && uploaded == 0 && written.uploads == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-write-blocks] summary of the last {:.0f} s: {} guest write faults, {} opened their 64 KiB block ({} clean pages "
	    "marked written with them), {} left to the page path; {:.1f} MiB of buffer uploads; faults by owner, first match: {} in "
	    "a command buffer the CP read, {} elsewhere in a command buffer segment, {} in a block with a page the GPU wrote, {} "
	    "watched by an image or texture, {} in a buffer of the cache, {} other; {:.1f} MiB of pages opened with a block handed "
	    "to uploads; {} found their page already open, {} in command memory also watched by an image or table; {} uploads of "
	    "buffers the GPU writes, {} copies made again for pages the guest wrote during the copy, {} uploads that kept the "
	    "region locks through the copy\n",
	    seconds, faults, blocks, pages, faults - std::min(faults, blocks),
	    static_cast<double>(uploaded) / (1024.0 * 1024.0), command, segment, gpu, image, buffer, other,
	    static_cast<double>(opened) / (1024.0 * 1024.0), open, cmd_img, written.uploads, written.again, written.locked));
}

void BufferCache::LogReadbackSummary() {
	LogWriteBlockSummary();
	auto&      stats = g_readback_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto cp_reads    = stats.cp_reads.exchange(0, std::memory_order_relaxed);
	const auto other_reads = stats.other_reads.exchange(0, std::memory_order_relaxed);
	const auto cp_ns       = stats.cp_ns.exchange(0, std::memory_order_relaxed);
	const auto other_ns    = stats.other_ns.exchange(0, std::memory_order_relaxed);
	const auto ordered     = stats.cp_ordered.exchange(0, std::memory_order_relaxed);
	const auto ordered_ns  = stats.cp_ordered_ns.exchange(0, std::memory_order_relaxed);
	const auto not_waited  = stats.cp_not_waited.exchange(0, std::memory_order_relaxed);
	const auto gpu_bytes   = stats.other_gpu_bytes.exchange(0, std::memory_order_relaxed);
	const auto false_share = stats.other_false_sharing.exchange(0, std::memory_order_relaxed);
	const auto staged      = stats.cp_staged.exchange(0, std::memory_order_relaxed);
	const auto replayed    = stats.other_replayed.exchange(0, std::memory_order_relaxed);
	const auto dispatch_ns = stats.other_dispatch_ns.exchange(0, std::memory_order_relaxed);
	const auto wait_ns     = stats.other_wait_ns.exchange(0, std::memory_order_relaxed);
	const auto release_ns  = stats.other_release_ns.exchange(0, std::memory_order_relaxed);
	const auto async_rel   = stats.released_async.exchange(0, std::memory_order_relaxed);
	const auto replayed_cp = stats.replayed_after_copy.exchange(0, std::memory_order_relaxed);
	const auto waited_cp   = stats.waited_after_copy.exchange(0, std::memory_order_relaxed);
	if (cp_reads + other_reads + staged + replayed == 0) {
		return;
	}
	const auto seconds = [](uint64_t ns) { return static_cast<double>(ns) / 1e9; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-readback] summary of the last {:.0f} s: command processor {} readbacks in {:.3f} s ({} after the "
	    "operations it is ordered after only, {:.3f} s waiting for them, {} operations not waited for), {} register "
	    "tables read without a fault; other threads {} readbacks in {:.3f} s ({} of faulted reads on bytes the GPU "
	    "wrote, {} on other bytes of a GPU written page, {} on other bytes replayed on the backing view without a readback; "
	    "{:.3f} s handing them to the execution thread, {:.3f} s waiting for the GPU copy, {:.3f} s releasing them through "
	    "the execution thread; {} released without waiting, the faulted instruction replayed on the copy {} times and "
	    "waiting for the release {} times){}{}{}\n",
	    seconds(static_cast<uint64_t>(now - last)), cp_reads, seconds(cp_ns), ordered, seconds(ordered_ns), not_waited,
	    staged, other_reads, seconds(other_ns), gpu_bytes, false_share, replayed, seconds(dispatch_ns), seconds(wait_ns),
	    seconds(release_ns), async_rel, replayed_cp, waited_cp,
	    stats.line_overflow.load(std::memory_order_relaxed)
	        ? fmt::format("; GPU line table overflowed (reason={})", stats.line_overflow_reason.load(std::memory_order_relaxed))
	        : "",
	    stats.ever_line_overflow.load(std::memory_order_relaxed) ? "; GPU ever-written line table overflowed" : "",
	    stats.line_compactions.load(std::memory_order_relaxed) != 0
	        ? fmt::format("; GPU line compactions={} (last_live={})",
	                      stats.line_compactions.load(std::memory_order_relaxed),
	                      stats.line_compact_live.load(std::memory_order_relaxed))
	        : ""));
}

void BufferCache::ReadMemoryAsyncTimed(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault,
                                       bool command_processor) {
	KYTY_FRAME_STAGE(Readback);
	auto&             gpu         = m_scheduler.Context().GetGpu();
	uint64_t          tick        = 0;
	uint64_t          read_begin  = vaddr;
	uint64_t          read_size   = size;
	uint64_t          pages_begin = 0;
	uint64_t          pages_end   = 0;
	ReadbackQueueRead queue_read;
	std::vector<ReadbackPublication::Ticket> joined_publications;
	const auto request_start = m_trace_writers ? SteadyNs() : 0;
	auto trace = m_trace_writers ? std::make_shared<ReadbackTrace>(vaddr, size, command_processor, guest_fault, is_write) : nullptr;
	uint64_t cp_forward_limit = 0;
	if (command_processor) {
		const auto faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		const auto started        = SteadyNs();
		const auto skipped        = gpu.WaitForOrderedOperations(faulting_begin, faulting_end);
		auto& stats = g_readback_stats;
		if (trace) trace->ordered = SteadyNs() - started;
		stats.cp_ordered.fetch_add(1, std::memory_order_relaxed);
		stats.cp_ordered_ns.fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
		stats.cp_not_waited.fetch_add(skipped, std::memory_order_relaxed);
		if (guest_fault && !is_write) {
			const auto cap =
			    UINT64_MAX - faulting_end < ReadAheadLimit ? UINT64_MAX : faulting_end + ReadAheadLimit;
			cp_forward_limit = gpu.UnorderedForwardLimit(faulting_end, cap);
		}
	}
	const bool page_fault  = guest_fault && size == 1;
	const bool single_page = guest_fault && !command_processor && size != 0 &&
	                         Common::AlignDown(vaddr, TRACKER_PAGE_SIZE) ==
	                             Common::AlignDown(vaddr + size - 1, TRACKER_PAGE_SIZE);
	const auto load_size = page_fault && !is_write ? g_readback_replay.load_size : 0;
	if (trace) trace->decoded_load_bytes = load_size;
	bool joined = false;
	if (single_page) {
		const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		for (const auto& slot: m_readback_slots) {
			if (auto previous = slot.publication.Find(page)) {
				const auto start = trace ? SteadyNs() : 0;
				ReadbackPublication::Wait(previous);
				if (trace) trace->join += SteadyNs() - start;
				joined = true;
			}
		}
	}
	if (!m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		if (trace) {
			trace->path  = joined ? "joined_copy" : "clean_fault";
			trace->total = SteadyNs() - request_start;
		}
		return;
	}
	if (guest_fault && !command_processor && size != 0) {
		const auto fault_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto fault_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		uint64_t   pre_tick    = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			pre_tick = FindInFlightReadback(fault_begin, fault_end, joined_publications);
			if (pre_tick != 0 || joined_publications.empty() ||
			    m_gpu_modified_ranges.Intersects(fault_begin, fault_end - fault_begin)) {
				joined_publications.clear();
			}
		}
		if (!joined_publications.empty()) {
			const auto join_start = trace ? SteadyNs() : 0;
			for (const auto& publication: joined_publications) {
				ReadbackPublication::Wait(publication);
			}
			if (trace) {
				trace->path = "joined_inflight";
				trace->join += SteadyNs() - join_start;
				trace->total = SteadyNs() - request_start;
			}
			return;
		}
	}
	if (TryGuestReadFromFeedback(vaddr, size, is_write, false)) {
		if (trace) {
			trace->path  = "feedback_fast";
			trace->total = SteadyNs() - request_start;
		}
		return;
	}
	bool capture_load = false;
	auto&      split          = g_readback_stats;
	const auto dispatch_start = SteadyNs();
	const auto note_split     = [&](std::atomic<uint64_t>& counter, int64_t since) {
		if (!command_processor) {
			counter.fetch_add(static_cast<uint64_t>(SteadyNs() - since), std::memory_order_relaxed);
		}
	};
	const auto prepare = [&] {
		if (trace) RecordReadbackTraceState(*trace, vaddr, size);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			if (trace) trace->path = "unregistered";
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			if (trace) trace->path = "feedback";
			return;
		}
		const auto read = !guest_fault ? ReadAheadSpan {vaddr, size}
		                  : command_processor
		                      ? ReadAheadSpan {vaddr, is_write ? size : ReadAheadCpSize(vaddr, size, cp_forward_limit)}
		                      : ReadAheadRange(vaddr, size);
		read_begin   = read.begin;
		read_size    = read.size;
		pages_begin  = Common::AlignDown(read_begin, TRACKER_PAGE_SIZE);
		pages_end    = Common::AlignUp(read_begin + read_size, TRACKER_PAGE_SIZE);
		bool joined_clean = false;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			tick = FindInFlightReadback(pages_begin, pages_end, joined_publications);
			if (guest_fault && tick == 0 && !joined_publications.empty() &&
			    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
				joined_clean = true;
			} else if (!joined_publications.empty()) {
				tick = std::max(tick, InFlightReadbackTick(pages_begin, pages_end));
				joined_publications.clear();
			}
		}
		if (joined_clean) {
			if (trace) trace->path = "joined_inflight";
			m_readback_count++;
			return;
		}
		if (trace && tick != 0) trace->path = "inflight";
		m_readback_count++;
		const bool guest_read        = guest_fault && !is_write;
		bool       false_share_write = false;
		if (guest_fault && !command_processor) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			const bool hits_gpu = m_gpu_modified_ranges.Intersects(vaddr, size);
			if (guest_read) {
				(hits_gpu ? g_readback_stats.other_gpu_bytes : g_readback_stats.other_false_sharing)
				    .fetch_add(1, std::memory_order_relaxed);
			} else if (!hits_gpu) {
				false_share_write = true;
			}
		}
		InFlightReadback main_inflight {pages_begin, pages_end, m_scheduler.CurrentTick(), 0, {}};
		if (tick == 0 &&
		    StartReadbackQueueRead(read_begin, read_size, pages_begin, pages_end, queue_read,
		                           guest_read && !command_processor)) {
			if (trace) {
				trace->path = "copy_queue";
				AccumulateReadbackCopies(trace->copy_bytes, vaddr, size, load_size, queue_read.copies, false,
				                         trace->bulk_store);
				for (const auto& follower: queue_read.followers) {
					AccumulateReadbackCopies(trace->copy_bytes, vaddr, size, load_size, follower.copies, true,
					                         trace->bulk_store);
				}
			}
			tick = queue_read.recorded;
			capture_load = (load_size == 4 || load_size == 8) && load_size <= pages_end - vaddr &&
			               !m_texture_cache.IsRegionGpuModified(vaddr, load_size);
		} else if (DownloadMemory<true>(read_begin, read_size, trace.get(), &main_inflight)) {
			if (trace) trace->path = "main_queue";
			tick = std::max(tick, main_inflight.tick);
		} else if (tick == 0) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			tick = std::max(tick, InFlightReadbackTick(pages_begin, pages_end));
		}
		if (guest_read || false_share_write) {
			NoteGuestReadPages(pages_begin, pages_end);
		}
		if (tick == 0) {
			std::lock_guard readback_lock(m_readback_state_mutex);
			ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
			return;
		}
		if (queue_read.slot == nullptr && tick >= m_scheduler.CurrentTick()) {
			m_scheduler.Flush();
		}
	};
	gpu.SendReadbackCommandSync([&] {
		const auto begin = trace ? SteadyNs() : 0;
		prepare();
		if (trace) {
			trace->dispatch_queue = begin - dispatch_start;
			trace->dispatch_work = SteadyNs() - begin;
		}
	});
	if (trace) trace->dispatch_call = SteadyNs() - dispatch_start;
	note_split(split.other_dispatch_ns, dispatch_start);
	if (!joined_publications.empty()) {
		const auto join_start = trace ? SteadyNs() : 0;
		for (const auto& publication: joined_publications) {
			ReadbackPublication::Wait(publication);
		}
		if (trace) {
			trace->join += SteadyNs() - join_start;
			trace->total = SteadyNs() - request_start;
		}
		return;
	}
	if (tick == 0) {
		if (trace) trace->total = SteadyNs() - request_start;
		return;
	}
	const auto release      = [&](Common::UniqueFunction<void>&& operation) {
		const auto release_start = SteadyNs();
		if (trace) {
			operation = [trace, release_start, run = std::move(operation)]() mutable {
				const auto begin = SteadyNs();
				run();
				trace->release_queue = begin - release_start;
				trace->release_work = SteadyNs() - begin;
			};
		}
		const bool replay_after = g_readback_replay.allowed && !is_write &&
		                          (!command_processor || (capture_load && g_readback_replay.copied));
		if (replay_after && gpu.PostReadbackCommand(std::move(operation))) {
			if (trace) {
				trace->async = true;
				g_replay_trace_id = trace->id;
			}
			g_readback_replay.published = true;
			g_readback_replay.begin     = g_readback_replay.copied ? vaddr : pages_begin;
			g_readback_replay.end       = g_readback_replay.copied ? vaddr + load_size : pages_end;
			split.released_async.fetch_add(1, std::memory_order_relaxed);
		} else {
			gpu.SendReadbackCommandSync(std::move(operation));
		}
		if (trace) trace->release_call = SteadyNs() - release_start;
		note_split(split.other_release_ns, release_start);
	};
	const auto wait_start     = SteadyNs();
	const bool direct_release = !command_processor && !(g_readback_replay.allowed && !is_write);
	if (queue_read.slot != nullptr) {
		FinishReadbackQueueRead(queue_read, trace.get(), vaddr, capture_load ? load_size : 0);
		note_split(split.other_wait_ns, wait_start);
		if (direct_release) {
			const auto release_start = SteadyNs();
			CompleteReadbackQueueRelease(vaddr, size, pages_begin, pages_end, is_write, queue_read.slot,
			                             queue_read.publication, queue_read.recorded, queue_read.batch_id,
			                             queue_read.followers);
			if (trace) {
				trace->release_call = SteadyNs() - release_start;
				trace->release_work = trace->release_call;
			}
			note_split(split.other_release_ns, release_start);
		} else {
			release([this, vaddr, size, pages_begin, pages_end, is_write, slot = queue_read.slot,
			         publication = queue_read.publication, recorded = queue_read.recorded,
			         batch_id = queue_read.batch_id, followers = std::move(queue_read.followers)] {
				CompleteReadbackQueueRelease(vaddr, size, pages_begin, pages_end, is_write, slot, publication,
				                             recorded, batch_id, followers);
			});
		}
	} else {
		m_scheduler.GetMasterSemaphore().Wait(tick);
		const auto ready = trace ? SteadyNs() : 0;
		m_scheduler.WaitPriorityOperations(tick);
		if (trace) {
			trace->wait_tick = tick;
			trace->timeline  = ready - wait_start;
			trace->priority  = SteadyNs() - ready;
		}
		note_split(split.other_wait_ns, wait_start);
		if (direct_release) {
			const auto release_start = SteadyNs();
			CompleteMainQueueRelease(vaddr, size, pages_begin, pages_end, tick, is_write);
			if (trace) {
				trace->release_call = SteadyNs() - release_start;
				trace->release_work = trace->release_call;
			}
			note_split(split.other_release_ns, release_start);
		} else {
			release([this, vaddr, size, pages_begin, pages_end, tick, is_write] {
				CompleteMainQueueRelease(vaddr, size, pages_begin, pages_end, tick, is_write);
			});
		}
	}
	if (trace) trace->total = SteadyNs() - request_start;
}

void BufferCache::NoteHotReplayPage(uint64_t address) noexcept {
	const uint64_t page = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	if (page == 0) {
		return;
	}
	const size_t slot = (((page / TRACKER_PAGE_SIZE) * 0x9e3779b97f4a7c15ull) >> 56u) & (HotReplaySlots - 1);
	if (m_hot_replay_slots[slot].load(std::memory_order_relaxed) != page) {
		m_hot_replay_slots[slot].store(page, std::memory_order_release);
		m_hot_replay_pending.store(1, std::memory_order_release);
	}
}

void BufferCache::PromoteHotReadPage(uint64_t page) {
	const auto read  = ++m_guest_reads;
	auto       found = std::ranges::find(m_guest_read_pages, page, &GuestReadPage::page);
	if (found == m_guest_read_pages.end()) {
		if (m_guest_read_pages.size() >= MaxGuestReadPages) {
			found = std::ranges::min_element(m_guest_read_pages, {}, &GuestReadPage::read);
			m_hot_read_pages.erase(found->page);
		} else {
			found = m_guest_read_pages.emplace(m_guest_read_pages.end());
		}
		found->page = page;
		found->hits = 4;
	} else if (found->hits < 4) {
		found->hits = 4;
	}
	found->read = read;
	if (m_hot_read_pages.insert_or_assign(page, ProactiveRetireLease).second) {
		++m_hot_read_epoch;
	}
	m_pending_proactive_pages.push_back(page);
}

void BufferCache::NoteGuestReadPages(uint64_t pages_begin, uint64_t pages_end) {
	const auto read = ++m_guest_reads;
	for (auto page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		auto found = std::ranges::find(m_guest_read_pages, page, &GuestReadPage::page);
		if (found == m_guest_read_pages.end()) {
			if (m_guest_read_pages.size() >= MaxGuestReadPages) {
				found = std::ranges::min_element(m_guest_read_pages, {}, &GuestReadPage::read);
				m_hot_read_pages.erase(found->page);
			} else {
				found = m_guest_read_pages.emplace(m_guest_read_pages.end());
			}
			found->page = page;
			found->hits = 0;
		}
		found->read = read;
		if (found->hits < UINT32_MAX) {
			++found->hits;
		}
		if (found->hits >= 4) {
			if (m_hot_read_pages.insert_or_assign(page, ProactiveRetireLease).second) {
				++m_hot_read_epoch;
			}
		}
	}
}

void BufferCache::NoteProactiveWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_hot_read_pages.empty()) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	if (end - vaddr <= 256 * 1024) {
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
		for (auto page = first; page < last; page += TRACKER_PAGE_SIZE) {
			if (m_hot_read_pages.contains(page)) {
				m_pending_proactive_pages.push_back(page);
			}
		}
		return;
	}
	for (const auto& [page, lease]: m_hot_read_pages) {
		static_cast<void>(lease);
		if (page < end && vaddr < page + TRACKER_PAGE_SIZE) {
			m_pending_proactive_pages.push_back(page);
		}
	}
}

bool BufferCache::StartReadbackQueueRead(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                         ReadbackQueueRead& read, bool followers) {
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	ApplyPendingReplayedWrites();
	uint64_t needed  = m_device_address_tick;
	bool     unknown = false;
	bool     written = false;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		m_gpu_modified_ranges.ForEachInRange(pages_begin, pages_end - pages_begin, [&](uint64_t start,
		                                                                              uint64_t end) {
			const auto latest = m_write_ticks.Latest(start, end);
			unknown |= latest == UINT64_MAX;
			needed  = std::max(needed, latest);
			written = true;
			for (const auto& [pending, bytes]: m_pending_writes) {
				unknown |= pending < end && start < pending + bytes;
			}
		});
	}
	if (!written || unknown || needed > m_scheduler.SubmittedTick()) {
		return false;
	}
	ReadbackQueueSlot* slot = nullptr;
	for (auto& candidate: m_readback_slots) {
		if (!candidate.busy.load(std::memory_order_acquire)) {
			slot = &candidate;
			break;
		}
	}
	if (slot == nullptr) {
		return false;
	}
	read.copies.clear();
	read.followers.clear();
	read.total_size = 0;
	read.batch_id   = 0;
	read.recorded   = m_scheduler.CurrentTick();
	if (++m_next_readback_batch == 0) {
		++m_next_readback_batch;
	}
	const uint64_t batch_id = m_next_readback_batch;
	read.batch_id           = batch_id;
	const InFlightReadback primary_inflight {pages_begin, pages_end, read.recorded, batch_id, {}};
	CollectDownloadCopies(vaddr, size, read.copies, read.total_size, &primary_inflight);
	if (read.copies.empty()) {
		return false;
	}
	if (followers) {
		std::erase_if(m_guest_read_pages, [&](const GuestReadPage& entry) {
			if (entry.read + GuestReadPageLifetime < m_guest_reads) {
				m_hot_read_pages.erase(entry.page);
				return true;
			}
			return false;
		});
		for (const auto& entry: m_guest_read_pages) {
			const auto page = entry.page;
			const auto end  = page + TRACKER_PAGE_SIZE;
			if ((page < pages_end && pages_begin < end) ||
			    m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			if (!Holds(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			uint64_t latest       = m_device_address_tick;
			bool     page_unknown = false;
			bool     page_eligible = false;
			{
				std::lock_guard readback_lock(m_readback_state_mutex);
				if (m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
				    InFlightReadbackTick(page, end) == 0) {
					page_eligible = true;
					m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE,
					                                     [&](uint64_t start, uint64_t finish) {
						                                     const auto tick = m_write_ticks.Latest(start, finish);
						                                     page_unknown |= tick == UINT64_MAX;
						                                     latest = std::max(latest, tick);
						                                     for (const auto& [pending, bytes]: m_pending_writes) {
							                                     page_unknown |=
							                                         pending < finish && start < pending + bytes;
						                                     }
					                                     });
				}
			}
			if (!page_eligible || page_unknown || latest > m_scheduler.SubmittedTick() ||
			    (latest > needed && !m_scheduler.IsFree(latest))) {
				continue;
			}
			auto& follower = read.followers.emplace_back();
			const InFlightReadback follower_inflight {page, end, read.recorded, batch_id, {}};
			CollectDownloadCopies(page, TRACKER_PAGE_SIZE, follower.copies, read.total_size, &follower_inflight);
			if (follower.copies.empty()) {
				read.followers.pop_back();
				continue;
			}
			follower.page = page;
			needed        = std::max(needed, latest);
		}
	}
	CheckMirrorCopies(read.copies);
	std::vector<vk::BufferCopy> regions = read.copies;
	for (const auto& follower: read.followers) {
		CheckMirrorCopies(follower.copies);
		regions.insert(regions.end(), follower.copies.begin(), follower.copies.end());
	}
	read.storage_copies.clear();
	m_guest_mirror->ForEachStorageCopy(regions, GuestMirror::CopyDirection::Download,
	                                   [&](vk::Buffer source, std::span<const vk::BufferCopy> batch) {
		                                   read.storage_copies.push_back({source, {batch.begin(), batch.end()}});
	                                   });
	auto& queue  = slot->queue;
	auto& device = m_graphics.device;
	if (!queue.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		vk::FenceCreateInfo fence_info {};
		fence_info.flags = vk::FenceCreateFlagBits::eSignaled;
		if (MemoryTelemetry::Create(device, pool_info, queue.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = queue.pool,
		     device.allocateCommandBuffers(&allocate, &queue.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &queue.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!queue.staging || queue.staging->Size() < read.total_size) {
		queue.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(read.total_size, 1024 * 1024), 1024 * 1024));
	}
	read.slot   = slot;
	read.needed = needed;
	std::vector<uint64_t> follower_pages;
	if (!read.followers.empty()) {
		follower_pages.reserve(read.followers.size());
		for (const auto& follower: read.followers) {
			follower_pages.push_back(follower.page);
		}
	}
	read.publication = slot->publication.Begin(pages_begin, pages_end, std::move(follower_pages));
	slot->busy.store(true, std::memory_order_release);
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (auto& readback: m_inflight_readbacks) {
			if (readback.batch_id == batch_id && !readback.publication) {
				readback.publication = read.publication;
			}
		}
	}
	m_scheduler.DeferHostOperation(
	    [request = read.publication] { request->copied.wait(false, std::memory_order_acquire); }, true);
	return true;
}

void BufferCache::WaitReadbackQueueCopies() {
	for (auto& slot: m_readback_slots) {
		if (const auto publication = slot.publication.Current()) {
			publication->copied.wait(false, std::memory_order_acquire);
		}
		while (slot.busy.load(std::memory_order_acquire)) {
			if (const auto publication = slot.publication.Current()) {
				publication->copied.wait(false, std::memory_order_acquire);
			} else {
				std::this_thread::yield();
			}
		}
	}
}

void BufferCache::ReadbackQueue::Finish(GraphicContext& graphics) {
	const bool oversized = staging->Size() > 16 * MiB;
	if (oversized) {
		staging.reset();
	}
	if (++completed == 256 || oversized) {
		EXIT_IF(graphics.device.resetCommandPool(pool, vk::CommandPoolResetFlagBits::eReleaseResources) != vk::Result::eSuccess);
		completed = 0;
	}
}

void BufferCache::FinishReadbackQueueRead(ReadbackQueueRead& read, ReadbackTrace* trace, uint64_t fault, uint8_t load_size) {
	KYTY_FRAME_STAGE(Readback);
	auto&      device  = m_graphics.device;
	auto&      queue   = read.slot->queue;
	const auto command = queue.command;
	(void)device.resetFences(1, &queue.fence);
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	const auto staging_handle = queue.staging->Handle();
	const vk::MemoryBarrier2 before {
	    .srcStageMask  = vk::PipelineStageFlagBits2::eTopOfPipe,
	    .srcAccessMask = vk::AccessFlagBits2::eNone,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eCopy,
	    .dstAccessMask = vk::AccessFlagBits2::eTransferRead};
	command.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(before));
	for (const auto& batch: read.storage_copies) {
		command.copyBuffer(batch.source, staging_handle, static_cast<uint32_t>(batch.copies.size()),
		                   batch.copies.data());
	}
	const vk::BufferMemoryBarrier2 after {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eCopy,
	    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eHost,
	    .dstAccessMask       = vk::AccessFlagBits2::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer              = staging_handle,
	    .offset              = 0,
	    .size                = read.total_size};
	command.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(after));
	(void)command.end();
	int64_t start = 0;
	if (trace) {
		start            = SteadyNs();
		trace->wait_tick = read.needed;
	}
	if (read.needed != 0) {
		m_scheduler.GetMasterSemaphore().Wait(read.needed);
	}
	if (trace) {
		const auto ready = SteadyNs();
		trace->timeline  = ready - start;
		start            = ready;
	}
	vk::SubmitInfo submit {};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	{
		std::lock_guard submit_lock(m_readback_queue_mutex);
		if (const auto result = SubmitReadbackQueue(m_graphics.readback_queue, submit, queue.fence, read.needed);
		    result != vk::Result::eSuccess) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkQueueSubmit", "readback", read.needed);
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
	if (const auto result = device.waitForFences(1, &queue.fence, VK_TRUE, UINT64_MAX); result != vk::Result::eSuccess) {
		GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkWaitForFences", "readback", read.needed);
		EXIT("BufferCache: readback queue wait failed\n");
	}
	read.publication->gpu_copied.store(true, std::memory_order_release);
	read.publication->gpu_copied.notify_all();
	const auto ready = trace ? SteadyNs() : 0;
	m_scheduler.WaitPriorityOperations(read.needed);
	if (trace) {
		trace->fence = ready - start;
		start = SteadyNs();
		trace->priority = start - ready;
	}
	queue.staging->Invalidate(0, read.total_size);
	const auto* mapped = queue.staging->Mapped().data();
	for (const auto& copy: read.copies) {
		const auto guest = m_storage->GuestAddress(copy.srcOffset);
		const auto* data = mapped + copy.dstOffset;
		Libs::LibKernel::Memory::WriteBacking(guest, data, copy.size);
		if (load_size && guest <= fault && load_size <= copy.size && fault - guest <= copy.size - load_size) {
			std::memcpy(g_readback_load.data() + fault % 8, data + (fault - guest), load_size);
			g_readback_replay.copied = true;
		}
	}
	for (const auto& follower: read.followers) {
		for (const auto& copy: follower.copies) {
			Libs::LibKernel::Memory::WriteBacking(m_storage->GuestAddress(copy.srcOffset), mapped + copy.dstOffset, copy.size);
		}
	}
	queue.Finish(m_graphics);
	read.slot->busy.store(false, std::memory_order_release);
	read.publication->copied.store(true, std::memory_order_release);
	read.publication->copied.notify_all();
	if (trace) trace->publish = SteadyNs() - start;
}

uint64_t BufferCache::InFlightReadbackTick(uint64_t begin, uint64_t end) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			tick = std::max(tick, readback.tick);
		}
	}
	return tick;
}

uint64_t BufferCache::FindInFlightReadback(uint64_t begin, uint64_t end,
                                           std::vector<ReadbackPublication::Ticket>& publications) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			if (readback.publication) {
				if (readback.publication->superseded.load(std::memory_order_acquire)) {
					continue;
				}
				if (std::find(publications.begin(), publications.end(), readback.publication) == publications.end()) {
					publications.push_back(readback.publication);
				}
			} else {
				tick = std::max(tick, readback.tick);
			}
		}
	}
	return tick;
}

struct BufferCache::CopyFeedback {
	static constexpr uint64_t SlotSize  = 64 * 1024;
	static constexpr size_t   SlotCount = 512;
	struct Slot {
		uint64_t address = 0, size = 0, tick = 0, mapping_epoch = 0, generation = 0, bda_epoch = 0;
	};
	Buffer                      download;
	std::array<Slot, SlotCount> slots {};
	std::vector<std::pair<uint64_t, size_t>> index;
	std::vector<uint64_t>                    consumed_pages;
	size_t                                   cursor          = 0;
	uint64_t                                 next_generation = 0;
	[[nodiscard]] auto UpperBound(uint64_t address) {
		return std::upper_bound(index.begin(), index.end(), address,
		                        [](uint64_t value, const auto& entry) { return value < entry.first; });
	}
	[[nodiscard]] auto LowerBound(uint64_t address) {
		return std::lower_bound(index.begin(), index.end(), address,
		                        [](const auto& entry, uint64_t value) { return entry.first < value; });
	}
	bool Erase(uint64_t address) {
		const auto it = LowerBound(address);
		if (it == index.end() || it->first != address) return false;
		index.erase(it);
		return true;
	}
	bool Insert(uint64_t address, size_t slot) {
		const auto it = LowerBound(address);
		if (it != index.end() && it->first == address) return false;
		index.insert(it, {address, slot});
		return true;
	}
	std::array<uint16_t, 4096> granules {};
	void                       Count(const Slot& slot, int delta) {
		for (uint64_t g = slot.address >> 24u; g <= (slot.address + slot.size - 1) >> 24u; ++g)
			granules[g & 4095u] = static_cast<uint16_t>(granules[g & 4095u] + delta);
	}
	[[nodiscard]] bool MayOverlap(uint64_t vaddr, uint64_t size) const {
		const uint64_t first = vaddr >> 24u, last = (vaddr + size - 1) >> 24u;
		if (size == 0 || last - first >= granules.size()) return true;
		for (uint64_t g = first; g <= last; ++g)
			if (granules[g & 4095u] != 0) return true;
		return false;
	}
	CopyFeedback(GraphicContext& graphics, CommandScheduler& scheduler)
	    : download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	               SlotCount * SlotSize) {
		const auto atom = graphics.physical_device_properties.limits.nonCoherentAtomSize;
		EXIT_IF(atom == 0 || SlotSize % atom != 0);
	}
};

void BufferCache::InvalidateCopyFeedbackLocked(uint64_t vaddr, uint64_t size) noexcept {
	if (!m_copy_feedback || m_copy_feedback->index.empty()) return;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size)) return;
	auto it = feedback.LowerBound(vaddr);
	if (it != feedback.index.begin()) {
		const auto  prior = std::prev(it);
		const auto& slot  = feedback.slots[prior->second];
		if (slot.address + slot.size > vaddr) it = prior;
	}
	auto last = it;
	for (; last != feedback.index.end() && last->first < vaddr + size; ++last) {
		feedback.Count(feedback.slots[last->second], -1);
		feedback.slots[last->second].address    = 0;
		feedback.slots[last->second].generation = ++feedback.next_generation;
	}
	feedback.index.erase(it, last);
	m_copy_feedback_entries.store(feedback.index.size(), std::memory_order_release);
}

void BufferCache::InvalidateCopyFeedback(uint64_t vaddr, uint64_t size) noexcept {
	std::lock_guard feedback_lock(m_copy_feedback_mutex);
	InvalidateCopyFeedbackLocked(vaddr, size);
}

void BufferCache::ScheduleCopyFeedback(uint64_t vaddr, uint64_t size) {
	if (m_resources == nullptr) return;
	const auto mapping_epoch = m_resources->MappingEpoch();
	const auto contains_gpu_dirty = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return m_gpu_modified_ranges.Contains(vaddr, size);
	};
	if (size == 0 || !GuestRange {vaddr, size}.Valid() || ((vaddr | size) & 3u) != 0 ||
	    size > CopyFeedback::SlotSize || !contains_gpu_dirty() ||
	    m_texture_cache.IsRegionRegistered(vaddr, size) || !m_resources->IsMapped(vaddr, size)) {
		return;
	}
	if (!Holds(vaddr, size)) {
		return;
	}
	if (!m_copy_feedback) {
		auto created = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		if (!m_copy_feedback) m_copy_feedback = std::move(created);
	}
	auto&      master          = m_scheduler.GetMasterSemaphore();
	vk::Buffer download_handle = nullptr;
	size_t     selected        = CopyFeedback::SlotCount;
	for (unsigned refresh = 0; refresh < 2 && selected == CopyFeedback::SlotCount; ++refresh) {
		if (refresh != 0) master.Refresh();
		const auto completed = master.KnownGpuTick();
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		auto&           feedback = *m_copy_feedback;
		for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
			for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
				const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
				const auto& slot = feedback.slots[i];
				if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
					selected = i;
					break;
				}
			}
		}
		if (selected == CopyFeedback::SlotCount) {
			continue;
		}
		if (m_resources->MappingEpoch() != mapping_epoch) {
			return;
		}
		auto& slot = feedback.slots[selected];
		if (slot.address != 0 && feedback.Erase(slot.address)) {
			feedback.Count(slot, -1);
		}
		InvalidateCopyFeedbackLocked(vaddr, size);
		slot = {vaddr, size, m_scheduler.CurrentTick(), mapping_epoch, ++feedback.next_generation,
		        m_device_address_epoch.load(std::memory_order_acquire)};
		if (feedback.Insert(vaddr, selected)) feedback.Count(slot, 1);
		m_copy_feedback_entries.store(feedback.index.size(), std::memory_order_release);
		feedback.cursor = (selected + 1) % CopyFeedback::SlotCount;
		download_handle = feedback.download.Handle();
	}
	if (selected == CopyFeedback::SlotCount) {
		return;
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto           native = command.Handle();
	const vk::BufferCopy copy {m_guest_mirror->Offset(vaddr), selected * CopyFeedback::SlotSize, size};
	RecordMirrorDownload(m_graphics, *m_guest_mirror, native, download_handle, std::span {&copy, 1}, nullptr, true);
	command.DeferHostReadBarrier(download_handle, vk::PipelineStageFlagBits::eTransfer,
	                             vk::AccessFlagBits::eTransferWrite);
}

bool BufferCache::TryReadCopyFeedback(uint64_t vaddr, uint64_t size, uint64_t cpu_vaddr, uint64_t cpu_size,
                                      bool is_write, bool allow_wait) {
	KYTY_FRAME_STAGE(Readback);
	if (m_resources == nullptr) return false;
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (!m_storage->IsInBounds(begin, end - begin) || end - begin > CopyFeedback::SlotSize) {
		return false;
	}
	if (!allow_wait) {
		if (m_texture_cache.MayHoldRegisteredPages(begin, end - begin) || HasActiveAheadMirror(begin, end)) {
			return false;
		}
	} else if (m_texture_cache.IsRegionRegistered(begin, end - begin)) {
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> dirty_ranges;
	m_memory_tracker.ForEachDownloadRange<false>(begin, end - begin, [&](uint64_t address, uint64_t bytes) noexcept {
		dirty_ranges.emplace_back(address, bytes);
	});
	if (dirty_ranges.empty()) return false;
	struct Part {
		uint64_t address, size, offset;
		uint64_t slot_address, slot_size, slot_mapping_epoch, slot_generation, slot_bda_epoch;
		size_t   slot_index;
	};
	std::vector<std::pair<uint64_t, uint64_t>> copies;
	std::vector<Part>                          parts;
	const auto                                 mapping_epoch = m_resources->MappingEpoch();
	const auto                                 bda_epoch     = m_device_address_epoch.load(std::memory_order_acquire);
	uint64_t                                   latest_tick   = 0;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (InFlightReadbackTick(begin, end) != 0) return false;
		for (const auto& [address, bytes]: dirty_ranges) {
			m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes, "copy feedback");
			m_gpu_modified_ranges.ForEachInRange(address, bytes,
			                                     [&](uint64_t first, uint64_t last) { copies.emplace_back(first, last - first); });
		}
		if (copies.empty()) return false;
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		if (!m_copy_feedback || m_copy_feedback->index.empty()) return false;
		auto& feedback = *m_copy_feedback;
		for (const auto& [address, bytes_in]: copies) {
			auto cursor = address;
			while (cursor < address + bytes_in) {
				auto it = feedback.UpperBound(cursor);
				if (it == feedback.index.begin()) return false;
				--it;
				const auto& slot = feedback.slots[it->second];
				if (slot.address == 0 || cursor >= slot.address + slot.size || slot.bda_epoch != bda_epoch) return false;
				const auto bytes = std::min(address + bytes_in, slot.address + slot.size) - cursor;
				parts.push_back({cursor, bytes, it->second * CopyFeedback::SlotSize + cursor - slot.address,
				                 slot.address, slot.size, slot.mapping_epoch, slot.generation, slot.bda_epoch,
				                 it->second});
				latest_tick = std::max(latest_tick, slot.tick);
				cursor += bytes;
			}
		}
	}
	for (const auto& part: parts) {
		if (m_resources->UnmappedSince(part.slot_mapping_epoch, part.slot_address, part.slot_size) ||
		    !m_resources->IsMapped(part.slot_address, part.slot_size)) {
			return false;
		}
	}
	if (!m_scheduler.IsFree(latest_tick)) return false;
	if (m_scheduler.PriorityOperationsPendingThrough(latest_tick)) {
		if (!allow_wait) return false;
		m_scheduler.WaitPriorityOperations(latest_tick);
	}
	if (m_resources->MappingEpoch() != mapping_epoch ||
	    m_device_address_epoch.load(std::memory_order_acquire) != bda_epoch) {
		return false;
	}
	std::vector<uint8_t> staging;
	struct ActiveFeedbackGuard {
		std::atomic<uint32_t>& count;
		~ActiveFeedbackGuard() noexcept { count.fetch_sub(1, std::memory_order_release); }
	};
	m_caller_feedback_active.fetch_add(1, std::memory_order_seq_cst);
	const ActiveFeedbackGuard active_feedback {m_caller_feedback_active};
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (InFlightReadbackTick(begin, end) != 0) return false;
		if (!m_gpu_modified_ranges.Intersects(begin, end - begin)) {
			if (is_write) {
				HandOverGpuToCpu(cpu_vaddr, cpu_size, begin, end);
			} else {
				UnmarkGpuModified(begin, end - begin);
			}
			return true;
		}
		for (const auto& [address, bytes]: copies) {
			if (!m_gpu_modified_ranges.Contains(address, bytes)) {
				return false;
			}
		}
		uint64_t total_bytes = 0;
		for (const auto& part: parts) total_bytes += part.size;
		staging.resize(total_bytes);
		{
			std::lock_guard feedback_lock(m_copy_feedback_mutex);
			if (!m_copy_feedback || m_resources->MappingEpoch() != mapping_epoch ||
			    m_device_address_epoch.load(std::memory_order_acquire) != bda_epoch) {
				return false;
			}
			auto& feedback = *m_copy_feedback;
			for (const auto& part: parts) {
				const auto& slot = feedback.slots[part.slot_index];
				if (slot.address == 0 || slot.generation != part.slot_generation ||
				    slot.bda_epoch != part.slot_bda_epoch) {
					return false;
				}
			}
			uint64_t dst = 0;
			for (const auto& part: parts) {
				feedback.download.Invalidate(part.offset, part.size);
				std::memcpy(staging.data() + dst, feedback.download.Mapped().data() + part.offset, part.size);
				dst += part.size;
			}
			if (is_write) {
				InvalidateCopyFeedbackLocked(begin, end - begin);
			}
			for (uint64_t page = begin; page < end && feedback.consumed_pages.size() < MaxGuestReadPages;
			     page += TRACKER_PAGE_SIZE) {
				feedback.consumed_pages.push_back(page);
			}
		}
		uint64_t src = 0;
		for (const auto& part: parts) {
			if (!LibKernel::Memory::TryWriteBacking(part.address, staging.data() + src, part.size)) {
				return false;
			}
			src += part.size;
		}
		for (const auto& [address, bytes]: copies) {
			if (m_gpu_modified_ranges.Subtract(address, bytes)) {
				NoteGpuModifiedChange(address, bytes, false);
			}
		}
		if (!m_gpu_modified_ranges.Intersects(begin, end - begin)) {
			if (is_write) {
				HandOverGpuToCpu(cpu_vaddr, cpu_size, begin, end);
			} else {
				UnmarkGpuModified(begin, end - begin);
			}
		} else {
			ForgetCurrentGpuLines(begin, end - begin);
			return false;
		}
	}
	for (const auto& [address, bytes]: copies) {
		ForgetColorMetadataChecks(address, bytes);
	}
	return true;
}

bool BufferCache::TryGuestReadFromFeedback(uint64_t vaddr, uint64_t size, bool is_write, bool allow_wait) {
	if (m_copy_feedback_entries.load(std::memory_order_acquire) == 0 || m_resources == nullptr ||
	    !GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	if (allow_wait && !IsRegionRegistered(vaddr, size)) return false;
	auto first = vaddr, last = vaddr + size;
	{
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		if (!m_copy_feedback || m_copy_feedback->index.empty()) return false;
		auto& feedback = *m_copy_feedback;
		if (!feedback.MayOverlap(vaddr, size)) return false;
		if (auto it = feedback.UpperBound(vaddr); it != feedback.index.begin()) {
			const auto& slot = feedback.slots[std::prev(it)->second];
			if (slot.address <= vaddr && vaddr < slot.address + slot.size) {
				first = std::min(first, slot.address);
				last  = std::max(last, slot.address + slot.size);
			}
		}
	}
	if (last - first > size && m_storage->IsInBounds(first, last - first) &&
	    TryReadCopyFeedback(first, last - first, vaddr, size, is_write, allow_wait)) {
		return true;
	}
	return TryReadCopyFeedback(vaddr, size, vaddr, size, is_write, allow_wait);
}

void BufferCache::ReleaseReadback(uint64_t vaddr, uint64_t size, uint64_t pages_begin,
                                  uint64_t pages_end, uint64_t tick, bool is_write) {
	std::erase_if(m_inflight_readbacks,
	              [tick](const InFlightReadback& readback) { return readback.tick <= tick; });
	PublishInFlightReadbacksLocked();
	if (InFlightReadbackTick(pages_begin, pages_end) == 0 &&
	    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
		if (is_write) {
			HandOverGpuToCpu(vaddr, size, pages_begin, pages_end);
		} else {
			UnmarkGpuModified(pages_begin, pages_end - pages_begin);
		}
		return;
	}
	const auto write_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto write_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	uint64_t   clean_begin = 0;
	uint64_t   clean_end   = 0;
	const auto flush_clean = [&] {
		if (clean_begin >= clean_end) return;
		if (is_write && clean_begin <= write_begin && write_end <= clean_end) {
			HandOverGpuToCpu(vaddr, size, clean_begin, clean_end);
		} else {
			UnmarkGpuModified(clean_begin, clean_end - clean_begin);
		}
		clean_begin = 0;
		clean_end   = 0;
	};
	for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		if (InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) != 0) {
			flush_clean();
			continue;
		}
		if (m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			flush_clean();
			ForgetCurrentGpuLines(page, TRACKER_PAGE_SIZE);
			continue;
		}
		if (clean_begin == 0) {
			clean_begin = page;
		}
		clean_end = page + TRACKER_PAGE_SIZE;
	}
	flush_clean();
}

void BufferCache::CompleteReadbackQueueRelease(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                               bool is_write, ReadbackQueueSlot* slot,
                                               ReadbackPublication::Ticket publication, uint64_t recorded,
                                               uint64_t batch_id,
                                               std::span<const ReadbackQueueRead::Follower> followers) {
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		const auto own = std::find_if(m_inflight_readbacks.begin(), m_inflight_readbacks.end(),
		                              [&](const InFlightReadback& readback) {
			                              return readback.begin == pages_begin && readback.end == pages_end &&
			                                     readback.tick == recorded && readback.batch_id == batch_id;
		                              });
		if (own != m_inflight_readbacks.end()) {
			m_inflight_readbacks.erase(own);
			PublishInFlightReadbacksLocked();
		}
		ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
		if (!followers.empty()) {
			std::vector<uint64_t> pages;
			pages.reserve(followers.size());
			for (const auto& follower: followers) {
				pages.push_back(follower.page);
			}
			std::sort(pages.begin(), pages.end());
			std::erase_if(m_inflight_readbacks, [&](const InFlightReadback& readback) {
				return readback.tick == recorded && readback.batch_id == batch_id &&
				       readback.end - readback.begin == TRACKER_PAGE_SIZE &&
				       std::binary_search(pages.begin(), pages.end(), readback.begin);
			});
			PublishInFlightReadbacksLocked();
			CompleteFollowerPages(followers);
		}
	}
	slot->publication.Finish(publication);
}

void BufferCache::CompleteFollowerPages(std::span<const ReadbackQueueRead::Follower> followers) {
	for (const auto& follower: followers) {
		if (InFlightReadbackTick(follower.page, follower.page + TRACKER_PAGE_SIZE) == 0) {
			if (!m_gpu_modified_ranges.Intersects(follower.page, TRACKER_PAGE_SIZE)) {
				UnmarkGpuModified(follower.page, TRACKER_PAGE_SIZE);
			} else {
				ForgetCurrentGpuLines(follower.page, TRACKER_PAGE_SIZE);
			}
		}
	}
}

void BufferCache::CompleteMainQueueRelease(uint64_t vaddr, uint64_t size, uint64_t pages_begin, uint64_t pages_end,
                                           uint64_t tick, bool is_write) {
	std::lock_guard readback_lock(m_readback_state_mutex);
	ReleaseReadback(vaddr, size, pages_begin, pages_end, tick, is_write);
}

BufferCache::ReadAheadSpan BufferCache::ReadAheadRange(uint64_t vaddr, uint64_t size) const {
	static constexpr uint64_t MaxReadAhead = ReadAheadLimit;
	const auto                faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto                faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto                mirror_begin   = m_guest_mirror->Base();
	const auto                limit =
	    std::min(mirror_begin + m_guest_mirror->GuestSpan(), faulting_end + MaxReadAhead);
	const auto floor = faulting_begin >= mirror_begin + MaxReadAhead ? faulting_begin - MaxReadAhead : mirror_begin;
	const auto latest_write = [&](uint64_t begin, uint64_t end) {
		uint64_t latest = 0;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest = std::max(latest, m_write_ticks.Latest(first, last));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					latest = UINT64_MAX;
				}
			}
		});
		return latest;
	};
	std::lock_guard readback_lock(m_readback_state_mutex);
	const auto needed = latest_write(faulting_begin, faulting_end);
	const auto current = m_scheduler.CurrentTick();
	if (needed == 0 || needed >= current) {
		return {vaddr, size};
	}
	const auto bound = current - 1;
	auto end    = faulting_end;
	auto cursor = faulting_end;
	while (cursor + TRACKER_PAGE_SIZE <= limit &&
	       !m_texture_cache.IsRegionGpuModified(cursor, TRACKER_PAGE_SIZE)) {
		if (!m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE)) {
			cursor += TRACKER_PAGE_SIZE;
			continue;
		}
		const auto tick = latest_write(cursor, cursor + TRACKER_PAGE_SIZE);
		if (tick == 0 || tick > bound) {
			break;
		}
		cursor += TRACKER_PAGE_SIZE;
		end = cursor;
	}
	auto begin = faulting_begin;
	while (begin >= floor + TRACKER_PAGE_SIZE) {
		const auto page = begin - TRACKER_PAGE_SIZE;
		if (m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) ||
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			break;
		}
		const auto tick = latest_write(page, begin);
		if (tick == 0 || tick > bound) {
			break;
		}
		begin = page;
	}
	const auto read_begin = begin < faulting_begin ? begin : vaddr;
	const auto read_end   = end > faulting_end ? end : vaddr + size;
	return {read_begin, read_end - read_begin};
}

uint64_t BufferCache::ReadAheadCpSize(uint64_t vaddr, uint64_t size, uint64_t forward_limit) const {
	static constexpr uint64_t MaxReadAhead = ReadAheadLimit;
	if (size == 0 || !m_guest_mirror) {
		return size;
	}
	const auto faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto mirror_end     = m_guest_mirror->Base() + m_guest_mirror->GuestSpan();
	const auto cap            = UINT64_MAX - faulting_end < MaxReadAhead ? UINT64_MAX : faulting_end + MaxReadAhead;
	const auto limit          = std::min({mirror_end, cap, Common::AlignDown(forward_limit, TRACKER_PAGE_SIZE)});
	if (limit <= faulting_end) {
		return size;
	}
	const auto latest_write = [&](uint64_t begin, uint64_t end) {
		uint64_t latest = 0;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest = std::max(latest, m_write_ticks.Latest(first, last));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					latest = UINT64_MAX;
				}
			}
		});
		return latest;
	};
	auto end = faulting_end;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		const auto fault_tick = latest_write(faulting_begin, faulting_end);
		const auto needed     = std::max(fault_tick, m_device_address_tick);
		const auto submitted  = m_scheduler.SubmittedTick();
		if (m_device_address_pending || fault_tick == 0 || needed > submitted) {
			return size;
		}
		const auto completed = m_scheduler.GetMasterSemaphore().KnownGpuTick();
		auto       cursor    = faulting_end;
		while (cursor + TRACKER_PAGE_SIZE <= limit &&
		       !m_texture_cache.IsRegionGpuModified(cursor, TRACKER_PAGE_SIZE) &&
		       m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE) &&
		       InFlightReadbackTick(cursor, cursor + TRACKER_PAGE_SIZE) == 0) {
			const auto tick = latest_write(cursor, cursor + TRACKER_PAGE_SIZE);
			if (tick == 0 || tick > submitted || (tick > needed && tick > completed)) {
				break;
			}
			cursor += TRACKER_PAGE_SIZE;
			end = cursor;
		}
	}
	if (end > faulting_end && m_scheduler.HasPendingGuestOperations(faulting_end, end - faulting_end)) {
		auto safe_end = faulting_end;
		while (safe_end < end && !m_scheduler.HasPendingGuestOperations(safe_end, TRACKER_PAGE_SIZE)) {
			safe_end += TRACKER_PAGE_SIZE;
		}
		end = safe_end;
	}
	return end > faulting_end ? end - vaddr : size;
}

bool BufferCache::NoteRefaultedBlocks(uint64_t vaddr, uint64_t size) {
	const auto expires = SteadyNs() + int64_t {MirrorEviction::YoungMs} * 3'000'000;
	const auto block = m_guest_mirror->BlockSize();
	Common::ScopedLock lock {m_refault_mutex};
	bool refaulted = false;
	for (const auto& stale: m_stale_ring) {
		const auto first = std::max(vaddr, stale.begin);
		const auto last = std::min(vaddr + size, stale.end);
		if (last <= first) continue;
		refaulted = true;
		const auto begin = first & ~(block - 1);
		const auto end = Common::AlignUp(last, block);
		const auto existing = std::ranges::find_if(m_refault_ring, [begin, end](const RefaultRange& range) {
			return range.begin == begin && range.end == end;
		});
		if (existing != m_refault_ring.end()) {
			existing->expires = expires;
		} else {
			m_refault_ring[m_refault_ring_next++ % m_refault_ring.size()] = {begin, end, expires};
		}
	}
	return refaulted;
}

void BufferCache::ForgetRefaultedBlocks(uint64_t vaddr, uint64_t size, bool age_eviction) {
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const auto end = vaddr + size;
	const auto clear = [vaddr, end](auto& ring) {
		for (auto& range: ring) {
			if (range.begin < end && vaddr < range.end) range = {};
		}
	};
	Common::ScopedLock lock {m_refault_mutex};
	clear(m_refault_ring);
	clear(m_stale_ring);
	if (age_eviction) m_stale_ring[m_stale_ring_next++ % m_stale_ring.size()] = {vaddr, end};
}

bool BufferCache::IsRefaultedBlock(uint64_t address, uint64_t size, int64_t now) const {
	if (size == 0 || UINT64_MAX - address < size) return false;
	const auto query_end = address + size;
	Common::ScopedLock lock {m_refault_mutex};
	if (m_refault_ring_next == 0) return false;
	for (const auto& [begin, end, expires]: m_refault_ring) {
		if (end <= begin || expires <= now) continue;
		if (begin < query_end && address < end) return true;
	}
	return false;
}

void BufferCache::KeepRefaultedBlocks(GuestMirror::Runs& victims) const {
	KeepRefaultedBlocks(victims, SteadyNs());
}

void BufferCache::KeepRefaultedBlocks(GuestMirror::Runs& victims, int64_t now) const {
	if (victims.empty()) return;
	Common::ScopedLock lock {m_refault_mutex};
	if (m_refault_ring_next == 0) return;
	GuestMirror::Runs kept;
	kept.reserve(victims.size());
	bool changed = false;
	for (const auto& run: victims) {
		GuestMirror::Runs pieces {run};
		for (const auto& [begin, end, expires]: m_refault_ring) {
			if (pieces.empty()) break;
			if (expires <= now) continue;
			GuestMirror::Runs next;
			for (const auto& [first, last]: pieces) {
				if (last <= begin || end <= first) {
					next.emplace_back(first, last);
					continue;
				}
				changed = true;
				if (first < begin) next.emplace_back(first, begin);
				if (end < last) next.emplace_back(end, last);
			}
			pieces.swap(next);
		}
		kept.insert(kept.end(), pieces.begin(), pieces.end());
	}
	if (changed) victims.swap(kept);
}

void BufferCache::CacheFaultedMemory(uint64_t vaddr, uint64_t size) {
	if (NoteRefaultedBlocks(vaddr, size)) {
		Common::HackNotice::Report(
		    "mirror block evicted by age reached again by a device-address fault",
		    "BufferCache::CacheFaultedMemory", 0, 0,
		    "a shader read that memory before its block was bound again (first read may be zero)");
	}
	EnsureRangeContents(vaddr, size);
	m_guest_mirror->NoteDevice(vaddr, size);
}

void BufferCache::FinishHostCopies() {
	KYTY_FRAME_STAGE(Upload);
	DrainHostCopies();
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && m_protect_jobs != 0) {
		copies->WaitFor(m_protect_jobs);
		m_protect_jobs = 0;
	}
}

bool BufferCache::RequestHeapTable(uint64_t vaddr, uint64_t size) {
	const bool owned = m_guest_mirror->Owned(vaddr, size);
	RequestDeviceRange(vaddr, size);
	return owned;
}

void BufferCache::UploadHeapTable(uint64_t vaddr, uint64_t size, const HeapTableBytes& uploaded) {
	RequestRange(vaddr, size);
	if (!m_memory_tracker.IsRegionCpuModified(vaddr, size)) return;
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, false,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, m_storage->Offset(address), bytes);
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    if (copies.empty()) return;
		    TakeOrderedCopies(copies, total_size);
		    if (copies.empty()) return;
		    FinishHostCopies();
		    m_heap_bytes.resize(total_size);
		    for (const auto& copy: copies) {
			    const auto address = m_storage->GuestAddress(copy.dstOffset);
			    if (!LibKernel::Memory::CopySparseMemory(address, m_heap_bytes.data() + copy.srcOffset, copy.size)) {
				    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			    }
			    uploaded(address, std::span<const uint8_t>(m_heap_bytes.data() + copy.srcOffset, copy.size));
		    }
		    Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
		    g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);
		    const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
		                                     vk::BufferUsageFlagBits::eTransferSrc,
		                                     [&](uint8_t* mapped, uint64_t base_offset) {
			                                     std::memcpy(mapped, m_heap_bytes.data(), total_size);
			                                     for (auto& copy: copies) copy.srcOffset += base_offset;
		                                     },
		                                     !m_upload_batching && m_upload_batch_counts.empty(),
		                                     [this] { return FlushAndSubmitUploadBatch(); });
		    RecordUpload(copies, source.first->Handle());
		    copies.clear();
		    total_size = 0;
	    },
	    m_device_sync_pass);
}

void BufferCache::EnsureRangeContents(uint64_t vaddr, uint64_t size) {
	RequestRange(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);
}

std::pair<uint64_t, uint64_t> BufferCache::OwnedRun(uint64_t vaddr, uint64_t size, uint64_t low, uint64_t high) const {
	std::pair<uint64_t, uint64_t> found {vaddr, vaddr + size};
	m_guest_mirror->ForEachOwned(low, high - low, [&](uint64_t begin, uint64_t end) {
		if (begin <= vaddr && vaddr + size <= end) found = {begin, end};
	});
	return found;
}

void BufferCache::ImportGuestMemory(uint64_t vaddr, uint64_t size) {
	m_host_view->Import(vaddr, size);
}

void BufferCache::PrepareHackMarksBuffer() {
	m_fault_manager.PrepareFaultBuffer();
}

void BufferCache::PrepareFaultBuffer(bool may_write, bool materialize_all_labels) {
	if (materialize_all_labels) {
		MaterializeWaitLabels(0, UINT64_MAX);
	}
	m_fault_manager.PrepareFaultBuffer();
	m_host_view->Publish();
	m_host_view->NoteReach();
	if (may_write) m_host_view->NoteStore(m_scheduler.CurrentTick());
	m_guest_stores = m_guest_stores || (may_write && m_host_view->Enabled());
}

void BufferCache::PrepareBdaFaultBuffer(bool may_write, bool materialize_all_labels) {
	PrepareFaultBuffer(may_write, materialize_all_labels);
	m_tracks_bda_uses = true;
}

uint64_t BufferCache::ImportGeneration() {
	m_host_view->Publish();
	return m_host_view->Generation();
}

uint64_t BufferCache::ImportGapGeneration() const noexcept {
	return m_host_view != nullptr ? m_host_view->GapGeneration() : 0;
}

void BufferCache::RequestUnimportedSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	if (spans.empty()) return;
	const auto view_begin = m_guest_mirror->Base();
	const auto view_end   = view_begin + m_guest_mirror->GuestSpan();
	auto&      clamped    = m_request_clamped_spans;
	clamped.clear();
	if (clamped.capacity() < spans.size()) clamped.reserve(spans.size());
	for (const auto& [vaddr, vaddr_end]: spans) {
		if (vaddr >= vaddr_end) continue;
		const auto begin = std::max(vaddr, view_begin);
		const auto end   = std::min(vaddr_end, view_end);
		if (begin < end) clamped.emplace_back(begin, end);
	}
	if (clamped.empty()) return;
	if (clamped.size() > 1) {
		if (!std::ranges::is_sorted(clamped)) std::ranges::sort(clamped);
		size_t merged = 0;
		for (const auto& span: clamped) {
			if (merged != 0 && span.first <= clamped[merged - 1].second) {
				clamped[merged - 1].second = std::max(clamped[merged - 1].second, span.second);
			} else {
				clamped[merged++] = span;
			}
		}
		clamped.resize(merged);
	}
	m_host_view->ClaimSpans(clamped);
	m_host_view->Publish();
	for (const auto& [begin, end]: clamped) {
		m_host_view->ForEachGap(begin, end - begin, [this](uint64_t from, uint64_t to) { RequestDeviceRange(from, to - from); });
	}
}

void BufferCache::RequestUnimportedRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const std::array<std::pair<uint64_t, uint64_t>, 1> single {{{vaddr, vaddr + size}}};
	RequestUnimportedSpans(single);
}

bool BufferCache::SettleInFlightReadbacks(uint64_t vaddr, uint64_t size) {
	uint64_t tick = 0;
	{
		std::vector<ReadbackPublication::Ticket> publications;
		std::lock_guard readback_lock(m_readback_state_mutex);
		tick = FindInFlightReadback(vaddr, vaddr + size, publications);
	}
	if (tick == 0 || tick >= m_scheduler.CurrentTick()) return false;
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	std::lock_guard readback_lock(m_readback_state_mutex);
	std::erase_if(m_inflight_readbacks, [tick](const InFlightReadback& readback) {
		return !readback.publication && readback.tick <= tick;
	});
	PublishInFlightReadbacksLocked();
	return true;
}

bool BufferCache::HasUnimportedLayout(uint64_t mapping_epoch) const noexcept {
	if (m_host_view == nullptr || m_host_view->HasRefreshableHoles()) return false;
	return std::array<uint64_t, 3> {mapping_epoch, RegistrationEpoch(), m_host_view->GapGeneration()} == m_unimported_layout;
}

uint64_t BufferCache::RequestUnimportedRanges(const RangeSet& mapped, uint64_t mapping_epoch, bool measure_expansion) {
	m_host_view->Refresh(m_guest_mirror->Base(), m_guest_mirror->GuestSpan());
	m_host_view->Publish();
	const std::array layout {mapping_epoch, RegistrationEpoch(), m_host_view->GapGeneration()};
	if (layout == m_unimported_layout) return 0;
	uint64_t bytes           = 0;
	uint64_t newly_requested = 0;
	m_host_view->ForEachUnheldGapInRanges(mapped, m_guest_mirror->Base(), m_guest_mirror->GuestSpan(),
	                                      [&](uint64_t from, uint64_t to) {
		RequestDeviceRange(from, to - from, measure_expansion ? &newly_requested : nullptr);
		bytes += to - from;
	});
	m_unimported_bytes  = bytes;
	m_unimported_layout = layout;
	return newly_requested;
}

bool BufferCache::IsResident(uint64_t vaddr) const noexcept {
	const auto block = GuestOffset(vaddr) / MIRROR_BLOCK_SIZE;
	return vaddr >= m_guest_mirror->Base() && block / RESIDENCY_BLOCKS < m_residency_words.size() &&
	       (m_residency_words[block / RESIDENCY_BLOCKS] >> (block % RESIDENCY_BLOCKS) & 1u) != 0;
}

void BufferCache::NotePromotion(uint64_t begin, uint64_t end) {
	if (begin < TRACKER_PAGE_SIZE) begin = TRACKER_PAGE_SIZE;
	if (begin >= end) return;
	m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
	if (m_guest_stores) m_promoted.push_back({begin, end, m_scheduler.CurrentTick()});
}

void BufferCache::TakeOrderedCopies(std::vector<vk::BufferCopy>& copies, uint64_t& total_size) {
	if (m_promoted.empty()) return;
	std::erase_if(m_promoted, [this](const Promoted& run) { return m_scheduler.GetMasterSemaphore().IsFree(run.tick); });
	if (m_promoted.empty()) return;
	const auto& buffer = *m_storage;
	m_ordered_staged.clear();
	m_ordered_direct.clear();
	uint64_t   staged = 0;
	const auto stage  = [&](uint64_t address, uint64_t bytes) {
		if (bytes == 0) return;
		if (!m_ordered_staged.empty() && m_ordered_staged.back().dstOffset + m_ordered_staged.back().size == buffer.Offset(address) &&
		    buffer.GuestAddress(m_ordered_staged.back().dstOffset) + m_ordered_staged.back().size == address) {
			m_ordered_staged.back().size += bytes;
		} else {
			m_ordered_staged.emplace_back(staged, buffer.Offset(address), bytes);
		}
		staged += bytes;
	};
	const auto promoted = [this](uint64_t address) {
		return std::ranges::any_of(m_promoted, [address](const Promoted& run) { return address >= run.begin && address < run.end; });
	};
	uint64_t ordered = 0;
	for (const auto& copy: copies) {
		const auto end = buffer.GuestAddress(copy.dstOffset) + copy.size;
		for (auto cursor = buffer.GuestAddress(copy.dstOffset); cursor < end;) {
			const auto stop = std::min(end, Common::AlignDown(cursor, MIRROR_BLOCK_SIZE) + MIRROR_BLOCK_SIZE);
			auto       done = cursor;
			if (promoted(cursor)) {
				m_host_view->ForEachSource(cursor, stop - cursor, [&](uint64_t begin, uint64_t bytes, vk::Buffer source, uint64_t offset) {
					stage(done, begin - done);
					m_ordered_direct.emplace_back(source, vk::BufferCopy {offset, buffer.Offset(begin), bytes});
					NoteHeapTransfer(begin, bytes);
					ordered += bytes;
					done = begin + bytes;
				});
			}
			stage(done, stop - done);
			cursor = stop;
		}
	}
	if (m_ordered_direct.empty()) return;
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	std::sort(m_ordered_direct.begin(), m_ordered_direct.end(), [](const auto& a, const auto& b) {
		const auto lhs = static_cast<VkBuffer>(a.first);
		const auto rhs = static_cast<VkBuffer>(b.first);
		if (lhs != rhs) return lhs < rhs;
		return a.second.dstOffset < b.second.dstOffset;
	});
	struct OrderedBatch {
		vk::Buffer                  source;
		vk::Buffer                  backing;
		std::vector<vk::BufferCopy> copies;
	};
	std::vector<OrderedBatch>             batches;
	std::vector<vk::BufferCopy>           regions;
	std::vector<vk::BufferMemoryBarrier2> before_barriers;
	std::vector<vk::BufferMemoryBarrier2> after_barriers;
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	const auto buf_rw_access    = Buffer::ReadWriteAccess(m_graphics);
	for (size_t first = 0; first < m_ordered_direct.size();) {
		regions.clear();
		auto       last   = first;
		const auto source = m_ordered_direct[first].first;
		for (; last < m_ordered_direct.size() && m_ordered_direct[last].first == source; last++) {
			regions.push_back(m_ordered_direct[last].second);
		}
		const vk::BufferMemoryBarrier2 src_before {
		    .srcStageMask        = buf_stages,
		    .srcAccessMask       = buf_write_access,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
		    .dstAccessMask       = vk::AccessFlagBits2::eTransferRead,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = source};
		auto src_chunk = CopyBarriers(regions, true, src_before);
		before_barriers.insert(before_barriers.end(), src_chunk.begin(), src_chunk.end());
		m_guest_mirror->ForEachStorageCopy(
		    regions, MirrorCopy::Upload, [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
			    const vk::BufferMemoryBarrier2 before {
			        .srcStageMask        = buf_stages,
			        .srcAccessMask       = buf_write_access,
			        .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
			        .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
			        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			        .buffer              = backing};
			    auto chunk = CopyBarriers(batch, false, before);
			    before_barriers.insert(before_barriers.end(), chunk.begin(), chunk.end());
			    for (auto& after: chunk) {
				    after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
				    after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
				    after.dstStageMask  = buf_stages;
				    after.dstAccessMask = buf_rw_access;
			    }
			    after_barriers.insert(after_barriers.end(), chunk.begin(), chunk.end());
			    batches.push_back({.source = source,
			                       .backing = backing,
			                       .copies = std::vector<vk::BufferCopy>(batch.begin(), batch.end())});
		    });
		first = last;
	}
	if (!batches.empty()) {
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(before_barriers));
		for (const auto& batch: batches) {
			native.copyBuffer(batch.source, batch.backing, static_cast<uint32_t>(batch.copies.size()),
			                  batch.copies.data());
		}
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(after_barriers));
	}
	m_host_view->NoteReach();
	m_host_view->NoteOrderedCopy(ordered);
	copies.assign(m_ordered_staged.begin(), m_ordered_staged.end());
	total_size = staged;
}

void BufferCache::ForgetGuestMemory(uint64_t vaddr, uint64_t size) {
	ForgetRefaultedBlocks(vaddr, size);
	m_host_view->Forget(vaddr, size);
}

void BufferCache::RequestDeviceRange(uint64_t vaddr, uint64_t size, uint64_t* newly_requested) {
	if (vaddr == 0 || size == 0 || !GuestRange {vaddr, size}.Valid()) return;
	RequestRange(vaddr, size, newly_requested);
	m_guest_mirror->NoteDevice(vaddr, size);
}

uint64_t BufferCache::Frame() const noexcept {
	return m_resources != nullptr ? m_resources->FlipNumber() : m_gc_tick;
}

void BufferCache::RequestRange(uint64_t vaddr, uint64_t size, uint64_t* newly_requested) {
	static_assert(GuestMirror::PageBits == CACHING_PAGEBITS);
	if (m_guest_mirror->HasSpoiled() || m_guest_mirror->Starved() != 0) RelieveGuestMirror();
	if (!m_guest_mirror->MapWindows(vaddr, size, true)) {
		EXIT("the GPU requested an unadmitted mirror range 0x%" PRIx64 "+0x%" PRIx64 "\n", vaddr, size);
	}
	m_guest_mirror->Use(vaddr, size);
	if (m_guest_mirror->Owned(vaddr, size)) {
		return;
	}
	AdmitMirrorGrowth(vaddr, size);
	m_fresh.clear();
	m_guest_mirror->NoteRange(vaddr, size, &m_fresh);
	if (!m_fresh.empty() && !m_mirror_pacer.Pressured() && vaddr < m_fresh.front().first && vaddr + size <= m_fresh.back().second) {
		auto last = m_fresh.back().second;
		if (std::find(m_growth_ends.begin(), m_growth_ends.end(), m_fresh.front().first) != m_growth_ends.end()) {
			const auto leap = std::min({StreamLeap, m_guest_mirror->WindowRemaining(last - 1) - 1,
			                            m_guest_mirror->Size() - (m_guest_mirror->Offset(last - 1) + 1),
			                            m_guest_mirror->GuestSpan() - (last - m_guest_mirror->Base())});
			m_guest_mirror->NoteRange(last, leap, &m_fresh);
			m_guest_mirror->Use(last, leap);
			last += leap;
		}
		m_growth_ends[m_growth_next++ % m_growth_ends.size()] = last;
	}
	if (newly_requested != nullptr) {
		for (const auto& [begin, end]: m_fresh) *newly_requested += end - begin;
	}
	for (const auto& [begin, end]: m_fresh) {
		NoteBlockRegions(begin, end, true);
		m_mirror_pacer.NoteFresh(end - begin);
		m_admit_fresh_bytes += end - begin;
	}
	m_fresh.clear();
	const auto begin = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	m_guest_mirror->Own(begin, Common::AlignUp(vaddr + size, CACHING_PAGESIZE) - begin, &m_fresh);
	const auto block = m_guest_mirror->BlockSize();
	for (const auto& [first, last]: m_fresh) {
		SetResident(Common::AlignDown(first, block), Common::AlignUp(last, block), true);
	}
	if (!m_fresh.empty()) {
		m_register_epoch++;
	}
}

void BufferCache::SetResident(uint64_t begin, uint64_t end, bool resident) {
	const auto first = GuestOffset(begin) / MIRROR_BLOCK_SIZE;
	const auto last = GuestOffset(end - 1) / MIRROR_BLOCK_SIZE;
	uint64_t changed = UINT64_MAX, finish = 0;
	constexpr uint32_t resident_mask = (1u << RESIDENCY_BLOCKS) - 1;
	for (auto word = first / RESIDENCY_BLOCKS; word <= last / RESIDENCY_BLOCKS; ++word) {
		const auto low = word == first / RESIDENCY_BLOCKS ? first % RESIDENCY_BLOCKS : 0;
		const auto high = word == last / RESIDENCY_BLOCKS ? last % RESIDENCY_BLOCKS : RESIDENCY_BLOCKS - 1;
		const uint32_t mask = ((2u << high) - 1u) & (~0u << low);
		auto& bits = m_residency_words[word];
		const auto group = GuestAddress(word * RESIDENCY_BLOCKS * MIRROR_BLOCK_SIZE);
		const auto slot = static_cast<uint32_t>(m_guest_mirror->Offset(std::max(begin, group)) >> GuestMirror::WindowBits);
		const auto next = resident ? (slot << RESIDENCY_BLOCKS) | (bits & resident_mask) | mask : bits & ~mask;
		for (auto fresh = (next & ~bits) & resident_mask; fresh != 0;) {
			const auto start = static_cast<uint32_t>(std::countr_zero(fresh));
			const auto length = static_cast<uint32_t>(std::countr_one(fresh >> start));
			const auto from = group + start * MIRROR_BLOCK_SIZE;
			NotePromotion(from, from + length * MIRROR_BLOCK_SIZE);
			fresh &= ~(((1u << length) - 1u) << start);
		}
		if (bits != next) {
			bits = next;
			changed = std::min(changed, word);
			finish = word + 1;
		}
	}
	if (changed == UINT64_MAX) return;
	if (m_upload_batching && !m_upload_batch_counts.empty()) {
		RecordUploadBatch();
	}
	const auto bytes = (finish - changed) * sizeof(uint32_t);
	const auto source = m_staging_buffer.Copy(m_residency_words.data() + changed, bytes, sizeof(uint32_t));
	GetFaultBuffer()->CopyFrom(m_scheduler.Current(), m_staging_buffer, source,
	                           RESIDENCY_OFFSET + changed * sizeof(uint32_t), bytes, false);
}

void BufferCache::NoteBlockRegions(uint64_t begin, uint64_t end, bool insert) {
	const auto block = m_guest_mirror->BlockSize();
	GrowRegionTables((end - 1) / TRACKER_REGION_SIZE);
	for (auto index = begin / TRACKER_REGION_SIZE; index * TRACKER_REGION_SIZE < end; index++) {
		const auto from   = std::max(begin, index * TRACKER_REGION_SIZE);
		const auto to     = std::min(end, (index + 1) * TRACKER_REGION_SIZE);
		const auto blocks = static_cast<uint32_t>(std::max<uint64_t>((to - from) / block, 1));
		const auto bit    = uint64_t {1} << (index % 64);
		const auto word   = index / 64;
		if (insert) {
			m_region_buffer_count[index] += blocks;
			m_buffer_region_bits[word] |= bit;
			m_forced_region_bits[word] |= bit;
			m_active_word_bits[word / 64] |= uint64_t {1} << (word % 64);
			m_region_forces[index]++;
		} else {
			m_region_buffer_count[index] -= std::min(m_region_buffer_count[index], blocks);
			if (m_region_buffer_count[index] == 0) {
				m_buffer_region_bits[word] &= ~bit;
				if (m_buffer_region_bits[word] == 0 && m_forced_region_bits[word] == 0) {
					m_active_word_bits[word / 64] &= ~(uint64_t {1} << (word % 64));
				}
			}
		}
	}
}


bool BufferCache::NoImageStartsAt(uint64_t vaddr) const noexcept {
	return GuestRange {vaddr, 1}.Valid() && !m_texture_cache.MayHoldRegisteredPages(vaddr, 1);
}

Buffer* BufferCache::TryFastMirrorRead(uint64_t vaddr, uint64_t size, bool is_texel_buffer,
                                       bool cpu_known_clean) noexcept {
	if (m_storage == nullptr || m_guest_mirror == nullptr || size == 0 ||
	    !GuestRange {vaddr, size}.Valid()) {
		return nullptr;
	}
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		return nullptr;
	}
	if (MayOverlapWaitLabels(vaddr, vaddr + size)) {
		return nullptr;
	}
	if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
		return nullptr;
	}
	if (!cpu_known_clean && m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		return nullptr;
	}
	if (m_guest_mirror->HasSpoiled() || m_guest_mirror->Starved() != 0 ||
	    !m_guest_mirror->WindowMappedAndPinned(vaddr, size) || !m_guest_mirror->Owned(vaddr, size)) {
		return nullptr;
	}
	m_guest_mirror->Use(vaddr, size);
	return m_storage.get();
}

bool BufferCache::SynchronizeRange(uint64_t vaddr, uint64_t size, bool is_written, bool is_texel_buffer) {
	if (!is_written && !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
			if (m_upload_batching && !m_upload_batch_counts.empty()) {
				RecordUploadBatch();
			}
			return SynchronizeRangeFromImage(vaddr, size);
		}
		return false;
	}
	m_sync_copies.clear();
	uint64_t                    total_size = 0;
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    m_sync_copies.emplace_back(total_size, m_storage->Offset(address), bytes);
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    UploadAndRecordCopies(m_sync_copies, total_size);
		    m_sync_copies.clear();
		    total_size = 0;
	    },
	    m_device_sync_pass);
	if (is_texel_buffer && !is_written && !NoImageStartsAt(vaddr)) {
		if (m_upload_batching && !m_upload_batch_counts.empty()) {
			RecordUploadBatch();
		}
		return SynchronizeRangeFromImage(vaddr, size);
	}
	return false;
}

void BufferCache::RecordUpload(std::span<const vk::BufferCopy> copies, vk::Buffer source) {
	if (source && m_upload_batching && source == m_staging_buffer.Handle()) {
		if (m_upload_batch_counts.empty()) {
			m_upload_batch_tick = m_scheduler.CurrentTick();
		}
		m_upload_batch_counts.push_back(static_cast<uint32_t>(copies.size()));
		m_upload_batch_copies.insert(m_upload_batch_copies.end(), copies.begin(), copies.end());
	} else if (source) {
		if (m_upload_batching) RecordUploadBatch();
		auto& command = m_scheduler.Current();
		command.EndRendering();
		RecordMirrorUpload(m_graphics, *m_guest_mirror, command.Handle(), source, copies);
	}
}

void BufferCache::SynchronizeRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (m_wait_label_count != 0) {
		for (const auto& [address, bytes]: ranges) MaterializeWaitLabels(address, bytes);
	}
	if (m_span_copies.size() < ranges.size()) {
		m_span_copies.resize(ranges.size());
	}
	m_span_sizes.assign(ranges.size(), 0);
	for (size_t index = 0; index < ranges.size(); index++) {
		m_span_copies[index].clear();
	}
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRanges(
	    ranges,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    m_span_copies[index].emplace_back(m_span_sizes[index], m_storage->Offset(address), bytes);
		    m_span_sizes[index] += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    for (size_t index = 0; index < ranges.size(); index++) {
			    UploadAndRecordCopies(m_span_copies[index], m_span_sizes[index]);
		    }
	    },
	    m_device_sync_pass);
}

void BufferCache::UploadAndRecordCopies(std::vector<vk::BufferCopy>& copies, uint64_t total_size, uint64_t max_chunk) {
	if (copies.empty() || total_size == 0) {
		return;
	}
	const uint64_t staging_limit =
	    max_chunk != 0 ? max_chunk : std::max<uint64_t>(m_staging_buffer.Size() / 2, 1);
	if (total_size <= staging_limit) {
		const auto source = UploadCopies(copies, total_size);
		RecordUpload(copies, source);
		return;
	}
	const uint64_t split_limit =
	    staging_limit >= 16 ? Common::AlignDown(staging_limit, uint64_t {16}) : staging_limit;
	std::vector<vk::BufferCopy> chunk;
	uint64_t                    chunk_size  = 0;
	const auto                  flush_chunk = [&] {
		if (chunk.empty()) {
			return;
		}
		const auto source = UploadCopies(chunk, chunk_size);
		RecordUpload(chunk, source);
		chunk.clear();
		chunk_size = 0;
	};
	for (const auto& copy: copies) {
		uint64_t remaining = copy.size;
		uint64_t dst       = copy.dstOffset;
		while (remaining != 0) {
			if (chunk_size != 0 && remaining > staging_limit - chunk_size) {
				flush_chunk();
			}
			const uint64_t room = staging_limit - chunk_size;
			const uint64_t take = remaining > room ? split_limit : remaining;
			chunk.emplace_back(chunk_size, dst, take);
			chunk_size += take;
			dst += take;
			remaining -= take;
		}
	}
	flush_chunk();
}

vk::Buffer BufferCache::UploadCopies(std::vector<vk::BufferCopy>& copies, uint64_t total_size) {
	KYTY_FRAME_STAGE(Upload);
	const auto& buffer = *m_storage;
	if (copies.empty()) {
		return nullptr;
	}
	TakeOrderedCopies(copies, total_size);
	if (copies.empty()) {
		return nullptr;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);

	auto*      host_copies = m_scheduler.HostCopies();
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() &&
	                         GuestGpu::IsGpuThread();
	const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		const bool in_ring =
		    hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
		if (auto& deferred = MemoryTracker::DeferredProtects(); !deferred.empty()) {
			MemoryTracker::CoalesceDeferredProtects();
			bool queued = in_ring;
			for (const auto& copy: copies) {
				queued = queued && LibKernel::Memory::FindBackingPointer(buffer.GuestAddress(copy.dstOffset), copy.size) != nullptr;
			}
			for (const auto& item: deferred) {
				if (queued) {
					host_copies->Call(
					    [](void* manager, uint64_t address, uint64_t size) {
						    static_cast<RegionManager*>(manager)->ApplyDeferredProtection(address, size);
					    },
					    item.manager, item.address, item.size);
				} else {
					item.manager->ApplyDeferredProtection(item.address, item.size);
				}
			}
			deferred.clear();
			if (queued) m_protect_jobs = host_copies->Flush();
		}
		for (auto& copy: copies) {
			const auto  address = buffer.GuestAddress(copy.dstOffset);
			const void* backing =
			    in_ring || m_windows_transient_uploads ? LibKernel::Memory::FindBackingPointer(address, copy.size) : nullptr;
			auto* const destination = mapped + copy.srcOffset;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
			void* alias = m_windows_transient_uploads ? LibKernel::Memory::AcquireWindowsSparseDirectUploadAlias(backing, copy.size) : nullptr;
#endif
			if (in_ring && backing != nullptr) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
				host_copies->Copy(destination, alias != nullptr ? alias : backing, copy.size);
				if (alias != nullptr) {
					host_copies->Call([](void* view, uint64_t, uint64_t) { LibKernel::Memory::ReleaseWindowsSparseDirectUploadAlias(view); }, alias, 0, 0);
				}
#else
				host_copies->Copy(destination, backing, copy.size);
#endif
			} else {
				if (m_protect_jobs != 0 && host_copies != nullptr) {
					host_copies->WaitFor(m_protect_jobs);
					m_protect_jobs = 0;
				}
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
				if (alias != nullptr) {
					std::memcpy(destination, alias, copy.size);
					LibKernel::Memory::ReleaseWindowsSparseDirectUploadAlias(alias);
				} else
#endif
				if (!LibKernel::Memory::CopySparseMemory(address, destination, copy.size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
			}
			copy.srcOffset += base_offset;
		}
	}, !m_upload_batching, [this] { return FlushAndSubmitUploadBatch(); });
	return source.first->Handle();
}

void BufferCache::StreamGuestData(uint8_t* destination, uint64_t vaddr, uint64_t size) {
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (const void* source = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size)) {
			if (m_stream_in_place) {
				copies->CopyInline(destination, source, size);
			} else {
				copies->Copy(destination, source, size);
			}
			return;
		}
	}
	if (!LibKernel::Memory::TryReadBacking(vaddr, destination, size) &&
	    !LibKernel::Memory::CopySparseMemory(vaddr, destination, size)) {
		EXIT("BufferCache: failed to read sparse guest buffer memory at 0x%" PRIx64 " size 0x%" PRIx64
		     "\n",
		     vaddr, size);
	}
}

std::optional<uint64_t> BufferCache::StreamGuestRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return std::nullopt;
	}
	MaterializeWaitLabels(vaddr, size);
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const uint64_t base   = vaddr & ~uint64_t {255};
	const uint64_t bytes  = vaddr + size - base;
	const void*    source = Libs::LibKernel::Memory::FindBackingPointer(base, bytes);
	if (source == nullptr) {
		return std::nullopt;
	}
	auto [mapped, offset] = m_stream_buffer.Map(bytes, 256, false);
	if (mapped == nullptr) {
		return std::nullopt;
	}
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (m_stream_in_place) {
			copies->CopyInline(mapped, source, bytes);
		} else {
			copies->Copy(mapped, source, bytes);
		}
	} else {
		std::memcpy(mapped, source, bytes);
	}
	m_stream_buffer.Commit();
	return offset + (vaddr - base);
}

std::pair<Buffer*, uint64_t> BufferCache::StreamReadRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return {nullptr, 0};
	}
	MaterializeWaitLabels(vaddr, size);
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return {nullptr, 0};
	}
	const auto alignment = std::max<uint64_t>(
	    m_graphics.StorageMinAlignment(),
	    std::max<uint64_t>(m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 16));
	const auto window = m_scheduler.Context().GetRenderExecutor().DrawWindow();
	auto&      stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
	if (stream.vaddr == vaddr && stream.size == size && stream.window == window &&
	    stream.lap == m_stream_buffer.Lap() && stream.write_generation == GpuWriteGeneration() &&
	    (stream.offset & (alignment - 1)) == 0) {
		m_stream_buffer.ExtendWatch(stream.lap, stream.offset, size, m_scheduler.CurrentTick());
		return {&m_stream_buffer, stream.offset};
	}
	auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
	if (mapped == nullptr) {
		return {nullptr, 0};
	}
	StreamGuestData(mapped, vaddr, size);
	m_stream_buffer.Commit();
	stream = {.vaddr            = vaddr,
	          .size             = size,
	          .window           = window,
	          .lap              = m_stream_buffer.Lap(),
	          .write_generation = GpuWriteGeneration(),
	          .offset           = offset};
	return {&m_stream_buffer, offset};
}

std::optional<uint64_t> BufferCache::FindStreamCopy(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return std::nullopt;
	}
	MaterializeWaitLabels(vaddr, size);
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const auto& stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
	if (stream.vaddr == vaddr && stream.size == size &&
	    stream.window == m_scheduler.Context().GetRenderExecutor().DrawWindow() &&
	    stream.lap == m_stream_buffer.Lap() && stream.write_generation == GpuWriteGeneration()) {
		m_stream_buffer.ExtendWatch(stream.lap, stream.offset, size, m_scheduler.CurrentTick());
		return stream.offset;
	}
	return std::nullopt;
}

void BufferCache::NoteStreamCopy(uint64_t vaddr, uint64_t size, uint64_t offset) {
	(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots] = {
	    .vaddr            = vaddr,
	    .size             = size,
	    .window           = m_scheduler.Context().GetRenderExecutor().DrawWindow(),
	    .lap              = m_stream_buffer.Lap(),
	    .write_generation = GpuWriteGeneration(),
	    .offset           = offset};
}

StreamBuffer& BufferCache::GetTableUploadBuffer() {
	if (!m_table_upload) {
		const bool     low_vram           = m_graphics.IsLowVramDiscreteGpu();
		const uint64_t table_upload_bytes = low_vram ? 8 * MiB : 32 * MiB;
		m_table_upload                    = std::make_unique<StreamBuffer>(
		    m_graphics, m_scheduler, low_vram ? MemoryUsage::Upload : MemoryUsage::Stream,
		    table_upload_bytes, MemoryTelemetry::Kind::Upload);
	}
	return *m_table_upload;
}

vk::DeviceAddress BufferCache::TableUpload(const void* data, uint64_t size) {
	auto& upload = GetTableUploadBuffer();
	return upload.BufferDeviceAddress() + upload.Copy(data, size, 16);
}

std::pair<Buffer*, uint64_t> BufferCache::UploadHeapData(
    uint64_t size, const std::function<void(uint8_t*, uint64_t)>& write) {
	return UploadMemory(m_graphics, m_scheduler, m_stream_buffer, size, 16,
	                    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eShaderDeviceAddress |
	                        vk::BufferUsageFlagBits::eStorageBuffer, write, false);
}

uint64_t BufferCache::StreamUpload(const void* data, uint64_t size, uint64_t alignment) {
	auto* copies = m_scheduler.HostCopies();
	if (copies == nullptr || !m_stream_buffer.IsCoherent() || !GuestGpu::IsGpuThread()) {
		return m_stream_buffer.Copy(data, size, alignment);
	}
	const auto [mapped, offset] = m_stream_buffer.Map(size, alignment);
	EXIT_IF(mapped == nullptr);
	copies->CopyInline(mapped, data, size);
	m_stream_buffer.Commit();
	return offset;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRange(uint64_t vaddr, uint64_t size, bool is_written,
                                                      bool is_texel_buffer, ObtainFrom from, HeapWriteSource writer) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	MaterializeWaitLabels(vaddr, size);
	if (is_written) {
		m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	}
	return ObtainSynchronizedRange(vaddr, size, is_written, is_texel_buffer, from, writer);
}

void BufferCache::CheckMirrorRange(uint64_t vaddr, uint64_t size) noexcept {
	if (m_guest_mirror->Requested(vaddr, size)) return;
	m_guest_mirror->NoteUnboundRead();
	if (MirrorCheck()) {
		EXIT("[kyty-mirror] 0x%" PRIx64 " + 0x%" PRIx64 " is used from the mirror while a block of it is not bound\n",
		     vaddr, size);
	}
}

void BufferCache::CheckMirrorCopies(std::span<const vk::BufferCopy> copies) noexcept {
	for (const auto& copy: copies) {
		CheckMirrorRange(m_storage->GuestAddress(copy.srcOffset), copy.size);
	}
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainSynchronizedRange(uint64_t vaddr, uint64_t size, bool is_written,
                                                                  bool is_texel_buffer, ObtainFrom from, HeapWriteSource writer) {
	if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	bool cpu_known_clean = false;
	if (!is_written && size <= CACHING_PAGESIZE && from == ObtainFrom::Any &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		const auto window = m_scheduler.Context().GetRenderExecutor().DrawWindow();
		auto&      stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
		if (stream.vaddr == vaddr && stream.size == size && stream.window == window && stream.lap == m_stream_buffer.Lap() &&
		    stream.write_generation == GpuWriteGeneration()) {
			m_stream_buffer.ExtendWatch(stream.lap, stream.offset, size, m_scheduler.CurrentTick());
			return {&m_stream_buffer, stream.offset};
		}
		if (m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
			const auto alignment =
			    std::max<uint64_t>(m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
			auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
			if (mapped != nullptr) {
				StreamGuestData(mapped, vaddr, size);
				m_stream_buffer.Commit();
				stream = {.vaddr            = vaddr,
				          .size             = size,
				          .window           = window,
				          .lap              = m_stream_buffer.Lap(),
				          .write_generation = GpuWriteGeneration(),
				          .offset           = offset};
				return {&m_stream_buffer, offset};
			}
		} else {
			cpu_known_clean = true;
		}
	}
	if (!is_written) {
		if (Buffer* fast = TryFastMirrorRead(vaddr, size, is_texel_buffer, cpu_known_clean);
		    fast != nullptr) {
			return {fast, m_storage->Offset(vaddr)};
		}
	}
	RequestRange(vaddr, size);
	if (!is_written) {
		(void)SynchronizeRange(vaddr, size, false, is_texel_buffer);
		return {m_storage.get(), m_storage->Offset(vaddr)};
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) InvalidateCopyFeedback(vaddr, size);
	const auto        pending_labels  = m_pending_gpu_label_count.load(std::memory_order_acquire);
	const auto        caller_feedback = m_caller_feedback_active.load(std::memory_order_acquire);
	const auto        remove_epoch    = m_gpu_modified_remove_epoch.load(std::memory_order_acquire);
	const WrittenMemo now {.vaddr                     = vaddr,
	                       .size                      = size,
	                       .cpu_epoch                 = RegionManager::CpuDirtyEpoch(),
	                       .gpu_epoch                 = RegionManager::GpuCleanEpoch(),
	                       .region_epoch              = RangeWrittenModificationEpoch(vaddr, size),
	                       .registration              = RegistrationEpoch(),
	                       .gpu_modified_remove_epoch = remove_epoch};
	const auto set_idx = ((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % WrittenMemoSlots;
	auto&      set     = (*m_written_memo)[set_idx];
	WrittenMemo* hit   = nullptr;
	if (set[0].Covers(now)) {
		hit = &set[0];
	} else if (set[1].Covers(now)) {
		hit = &set[1];
	}
	WrittenMemo* entry = hit;
	if (pending_labels == 0 && caller_feedback == 0 && hit != nullptr && hit->gpu_modified_remove_epoch == remove_epoch) {
		if (MirrorCheck()) CheckMirrorRange(vaddr, size);
	} else {
		bool     need_sync           = false;
		uint64_t locked_remove_epoch = remove_epoch;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			InvalidatePendingGpuLabelsLocked(vaddr, size);
			const bool added = m_gpu_modified_ranges.Add(vaddr, size);
			if (added) {
				NoteGpuModifiedChange(vaddr, size, true);
			}
			locked_remove_epoch = m_gpu_modified_remove_epoch.load(std::memory_order_relaxed);
			need_sync           = added || hit == nullptr;
			if (need_sync && !added) {
				NoteGpuLines(vaddr, size);
			}
		}
		if (need_sync) {
			(void)SynchronizeRange(vaddr, size, true, is_texel_buffer);
			WrittenMemo updated               = now;
			updated.gpu_modified_remove_epoch = locked_remove_epoch;
			if (hit != nullptr) {
				entry = hit;
			} else if (set[0].vaddr == vaddr && set[0].size == size) {
				entry = &set[0];
			} else if (set[1].vaddr == vaddr && set[1].size == size) {
				entry = &set[1];
			} else {
				const uint8_t way           = m_written_memo_way[set_idx] & 1u;
				m_written_memo_way[set_idx] = static_cast<uint8_t>(way ^ 1u);
				entry                       = &set[way];
			}
			*entry = updated;
		} else {
			if (MirrorCheck()) CheckMirrorRange(vaddr, size);
			hit->gpu_modified_remove_epoch = locked_remove_epoch;
		}
	}
	FinishWrittenObtain(vaddr, size, writer, entry);
	return {m_storage.get(), m_storage->Offset(vaddr)};
}

void BufferCache::FinishWrittenObtain(uint64_t vaddr, uint64_t size, HeapWriteSource writer, WrittenMemo* memo) {
	const auto color_epoch = m_color_metadata_mark_epoch.load(std::memory_order_acquire);
	if (memo == nullptr || memo->color_meta_epoch != color_epoch) {
		ForgetCheckedColorMetadataOnly(vaddr, size);
		if (memo != nullptr) memo->color_meta_epoch = color_epoch;
	}
	const auto tex_epoch = m_texture_cache.MetadataStateEpoch();
	if (memo == nullptr || memo->texture_meta_epoch != tex_epoch) {
		m_texture_cache.NoteMetadataWrite(vaddr, size);
		if (memo != nullptr) memo->texture_meta_epoch = tex_epoch;
	}
	InvalidateAheadMirror(vaddr, size);
	InvalidateGpuOrderedLabels(vaddr, size);
	if (size != 0 && m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
		InvalidateKnownGpuWrites(vaddr, size);
	}
	if (size != 0 && m_wait_label_count != 0) {
		const uint64_t begin = vaddr >= 3u ? vaddr - 3u : 0u;
		const uint64_t end   = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
		if (MayOverlapWaitLabels(begin, end) && EraseWaitLabelWords(begin, end)) {
			RebuildWaitLabelFilter();
		}
	}
	if (m_trace_writers && size != 0) {
		std::lock_guard lock(m_readback_state_mutex);
		auto& [shader, immediate] = *m_trace_writers;
		const bool from_shader = writer == HeapWriteSource::Shader;
		(from_shader ? immediate : shader).Subtract(vaddr, size);
		(from_shader ? shader : immediate).Add(vaddr, size);
	}
	NoteHeapTransfer(vaddr, size, writer);
	const auto tick = m_scheduler.CurrentTick();
	if (memo == nullptr || memo->page_write_tick != tick) {
		NotePageWriteTick(vaddr, size);
		if (memo != nullptr) memo->page_write_tick = tick;
	}
	if (memo == nullptr || memo->pending_writes_epoch != m_pending_writes_epoch) {
		if (m_pending_writes.empty() || m_pending_writes.back() != std::pair {vaddr, size}) {
			m_pending_writes.emplace_back(vaddr, size);
		}
		if (memo != nullptr) memo->pending_writes_epoch = m_pending_writes_epoch;
	}
	if (!m_hot_read_pages.empty() && (memo == nullptr || memo->hot_read_epoch != m_hot_read_epoch)) {
		NoteProactiveWrite(vaddr, size);
		if (memo != nullptr) memo->hot_read_epoch = m_hot_read_epoch;
	}
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRangeWithProvenWrites(uint64_t vaddr, uint64_t size, std::span<const GuestRange> writes) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || writes.empty());
	MaterializeWaitLabels(vaddr, size);
	if ((vaddr & 3u) != 0) {
		return ObtainRange(vaddr, size, true, false, ObtainFrom::Any, HeapWriteSource::Shader);
	}
	RequestRange(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);

	for (const auto& range: writes) {
		m_gpu_write_epochs.NoteWrite(range.address, range.size);
		if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
			InvalidateCopyFeedback(range.address, range.size);
		}
		m_scheduler.Context().CollectHotPageWrites(range.address, range.size);
		const auto        pending_labels  = m_pending_gpu_label_count.load(std::memory_order_acquire);
		const auto        caller_feedback = m_caller_feedback_active.load(std::memory_order_acquire);
		const auto        remove_epoch    = m_gpu_modified_remove_epoch.load(std::memory_order_acquire);
		const WrittenMemo now {.vaddr                     = range.address,
		                       .size                      = range.size,
		                       .cpu_epoch                 = RegionManager::CpuDirtyEpoch(),
		                       .gpu_epoch                 = RegionManager::GpuCleanEpoch(),
		                       .region_epoch              = RangeWrittenModificationEpoch(range.address, range.size),
		                       .registration              = RegistrationEpoch(),
		                       .gpu_modified_remove_epoch = remove_epoch};
		const auto   set_idx = ((range.address ^ (range.size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % WrittenMemoSlots;
		auto&        set     = (*m_written_memo)[set_idx];
		WrittenMemo* hit     = nullptr;
		if (set[0].Covers(now)) {
			hit = &set[0];
		} else if (set[1].Covers(now)) {
			hit = &set[1];
		}
		WrittenMemo* entry = hit;
		if (pending_labels == 0 && caller_feedback == 0 && hit != nullptr &&
		    hit->gpu_modified_remove_epoch == remove_epoch) {
			if (MirrorCheck()) CheckMirrorRange(range.address, range.size);
		} else {
			bool     need_sync           = false;
			uint64_t locked_remove_epoch = remove_epoch;
			{
				std::lock_guard readback_lock(m_readback_state_mutex);
				InvalidatePendingGpuLabelsLocked(range.address, range.size);
				const bool added = m_gpu_modified_ranges.Add(range.address, range.size);
				if (added) {
					NoteGpuModifiedChange(range.address, range.size, true);
				}
				locked_remove_epoch = m_gpu_modified_remove_epoch.load(std::memory_order_relaxed);
				need_sync           = added || hit == nullptr;
			}
			if (need_sync) {
				(void)SynchronizeRange(range.address, range.size, true, false);
				WrittenMemo updated               = now;
				updated.gpu_modified_remove_epoch = locked_remove_epoch;
				if (hit != nullptr) {
					entry = hit;
				} else if (set[0].vaddr == range.address && set[0].size == range.size) {
					entry = &set[0];
				} else if (set[1].vaddr == range.address && set[1].size == range.size) {
					entry = &set[1];
				} else {
					const uint8_t way           = m_written_memo_way[set_idx] & 1u;
					m_written_memo_way[set_idx] = static_cast<uint8_t>(way ^ 1u);
					entry                       = &set[way];
				}
				*entry = updated;
			} else {
				if (MirrorCheck()) CheckMirrorRange(range.address, range.size);
				hit->gpu_modified_remove_epoch = locked_remove_epoch;
			}
		}
		FinishWrittenObtain(range.address, range.size, HeapWriteSource::Shader, entry);
	}
	return {m_storage.get(), m_storage->Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainReach(uint64_t vaddr, uint64_t size, GuestRange reach, bool is_written,
                                                      bool is_texel_buffer, std::span<const GuestRange> writes) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || reach.size == 0 || reach.address < vaddr ||
	        reach.End() > vaddr + size);
	if (!m_guest_mirror->MapWindows(vaddr, size)) {
		return ObtainRange(vaddr, size, is_written, is_texel_buffer, ObtainFrom::Any, HeapWriteSource::Shader);
	}
	const auto [buffer, offset] =
	    writes.empty() ? ObtainRange(reach.address, reach.size, is_written, is_texel_buffer, ObtainFrom::Mirror,
	                                 HeapWriteSource::Shader)
	                   : ObtainRangeWithProvenWrites(reach.address, reach.size, writes);
	const auto base = m_storage->Offset(vaddr);
	EXIT_IF(buffer != m_storage.get() || offset != base + (reach.address - vaddr));
	return {m_storage.get(), base};
}

bool BufferCache::PrepareDeviceAddressRead(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return true;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		Common::HackNotice::Report("device address read outside guest memory skipped with the ray tracing data that "
		                           "needed it",
		                           "BufferCache::PrepareDeviceAddressRead", 0, 0,
		                           fmt::format("0x{:x}, {} bytes", vaddr, size));
		return false;
	}
	MaterializeWaitLabels(vaddr, size);
	RequestRange(vaddr, size);
	m_guest_mirror->NoteDevice(vaddr, size);
	(void)SynchronizeRange(vaddr, size, false, false);
	return true;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainRangeForImage(uint64_t vaddr, uint64_t size) {
	if (m_guest_mirror->Holds(vaddr, size) && Holds(vaddr, size)) {
		if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
			m_resources->ApplyReplayedWrites(vaddr, size);
		}
		m_guest_mirror->Use(vaddr, size);
		(void)SynchronizeRange(vaddr, size, false, false);
		return {m_storage.get(), m_storage->Offset(vaddr)};
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainRange(vaddr, size, false, false);
	}
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size) &&
		    !Libs::LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::DrainHostCopies() {
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
		copies->Drain();
	}
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds,
                             bool force_gpu) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (m_upload_batching && !m_upload_batch_counts.empty()) {
		RecordUploadBatch();
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gpu_write_epochs.NoteNonGuest();
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	if ((value & 0xfu) == 0) {
		(void)m_texture_cache.ClearMeta({vaddr, size});
	}
	if (!force_gpu && !IsRegionGpuModified(vaddr, size)) {
		if (const auto tick = m_texture_cache.WriteBackTick(vaddr, size); tick != 0) {
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
		}
		m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
		InvalidateMemory(vaddr, size);
		m_texture_cache.InvalidateMemory(vaddr, size);
		if (m_resources != nullptr && size >= UniformBackingCache::MinSize) {
			m_scheduler.Context().CollectHotPageWrites(vaddr, size);
			if (m_resources->GetUniformBacking().Matches(vaddr, size, value,
			                                             LibKernel::Memory::BackingEpoch(),
			                                             LibKernel::Memory::ProtectionEpoch(),
			                                             m_resources->MappingEpoch())) {
				m_texture_cache.NoteMetaFill(vaddr, size, value, true);
				return;
			}
		}
		DrainHostCopies();
		uint64_t backing_epoch    = 0;
		uint64_t protection_epoch = 0;
		uint64_t mapping_epoch    = 0;
		if (m_resources != nullptr) {
			backing_epoch    = LibKernel::Memory::BackingEpoch();
			protection_epoch = LibKernel::Memory::ProtectionEpoch();
			mapping_epoch    = m_resources->MappingEpoch();
		}
		const void* backing = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size);
		uint64_t    token   = 0;
		if (backing != nullptr && m_resources != nullptr && size >= UniformBackingCache::MinSize &&
		    LibKernel::Memory::IsGpuResourcesInstalled(m_resources) &&
		    LibKernel::Memory::HasUnaliasedBacking(vaddr, size) &&
		    m_resources->GetUniformBacking().ShouldTrackBuffer(vaddr, size, value)) {
			token = m_resources->GetUniformBacking().BeginFill(vaddr, size, false, backing_epoch, protection_epoch,
			                                                   mapping_epoch);
		} else if (m_resources != nullptr) {
			m_resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
		}
		auto* const   target = backing != nullptr ? const_cast<uint8_t*>(static_cast<const uint8_t*>(backing))
		                                          : reinterpret_cast<uint8_t*>(vaddr);
		const uint8_t byte   = static_cast<uint8_t>(value);
		if (value == static_cast<uint32_t>(byte) * 0x01010101u) {
			std::memset(target, byte, size);
		} else {
			std::fill_n(reinterpret_cast<uint32_t*>(target), size / sizeof(uint32_t), value);
		}
		if (token != 0) {
			m_resources->GetUniformBacking().SetSelfNote(token, true);
		}
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		if (token != 0) {
			m_resources->GetUniformBacking().SetSelfNote(token, false);
			m_scheduler.Context().CollectHotPageWrites(vaddr, size);
			const bool epochs_ok = LibKernel::Memory::BackingEpoch() == backing_epoch &&
			                       LibKernel::Memory::ProtectionEpoch() == protection_epoch &&
			                       m_resources->MappingEpoch() == mapping_epoch;
			m_resources->GetUniformBacking().FinishFill(token, vaddr, size, value, backing_epoch, protection_epoch,
			                                            mapping_epoch, epochs_ok);
		}
		m_texture_cache.NoteMetaFill(vaddr, size, value, true);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, TextureCache::BufferWrite::Exact);
	auto [dst, dst_offset] = ObtainRange(vaddr, size, true, true);
	m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
	dst->Fill(dst_offset, size, value);
	m_texture_cache.ApplyPartialBufferCopy(vaddr, size, *dst, dst_offset);
	m_texture_cache.NoteMetaFill(vaddr, size, value, false);
	if (size <= KnownGpuWriteMaxBytes) {
		RecordKnownGpuFill(vaddr, size, value);
	}
}

void BufferCache::FillClearedImage(uint64_t vaddr, uint64_t size, uint32_t value) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr ||
	    vaddr == 0) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (m_upload_batching && !m_upload_batch_counts.empty()) {
		RecordUploadBatch();
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	if ((value & 0xfu) == 0) {
		(void)m_texture_cache.ClearMeta({vaddr, size});
	}
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, TextureCache::BufferWrite::ClearedImage);
	const auto fill_gpu = [&] {
		auto [dst, dst_offset] = ObtainRange(vaddr, size, true, true);
		m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
		dst->Fill(dst_offset, size, value);
		m_texture_cache.NoteMetaFill(vaddr, size, value, false);
	};
	if (IsRegionGpuModified(vaddr, size)) {
		fill_gpu();
		return;
	}
	if (const auto tick = m_texture_cache.WriteBackTick(vaddr, size); tick != 0) {
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
	}
	m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
	InvalidateMemory(vaddr, size);
	ForgetColorMetadataChecks(vaddr, size);
	if (m_resources != nullptr && size >= UniformBackingCache::MinSize) {
		m_scheduler.Context().CollectHotPageWrites(vaddr, size);
		if (m_resources->GetUniformBacking().Matches(vaddr, size, value,
		                                             LibKernel::Memory::BackingEpoch(),
		                                             LibKernel::Memory::ProtectionEpoch(),
		                                             m_resources->MappingEpoch())) {
			m_texture_cache.NoteMetaFill(vaddr, size, value, true);
			return;
		}
	}
	DrainHostCopies();
	uint64_t backing_epoch    = 0;
	uint64_t protection_epoch = 0;
	uint64_t mapping_epoch    = 0;
	if (m_resources != nullptr) {
		backing_epoch    = LibKernel::Memory::BackingEpoch();
		protection_epoch = LibKernel::Memory::ProtectionEpoch();
		mapping_epoch    = m_resources->MappingEpoch();
	}
	if (const void* backing = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size);
	    backing != nullptr) {
		uint64_t token = 0;
		if (m_resources != nullptr && size >= UniformBackingCache::MinSize &&
		    LibKernel::Memory::IsGpuResourcesInstalled(m_resources) &&
		    LibKernel::Memory::HasUnaliasedBacking(vaddr, size)) {
			token = m_resources->GetUniformBacking().BeginFill(vaddr, size, true, backing_epoch, protection_epoch,
			                                                   mapping_epoch);
		} else if (m_resources != nullptr) {
			m_resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
		}
		auto*         target = const_cast<uint8_t*>(static_cast<const uint8_t*>(backing));
		const uint8_t byte   = static_cast<uint8_t>(value);
		if (value == static_cast<uint32_t>(byte) * 0x01010101u) {
			std::memset(target, byte, size);
		} else {
			std::fill_n(reinterpret_cast<uint32_t*>(target), size / sizeof(uint32_t), value);
		}
		if (token != 0) {
			m_resources->GetUniformBacking().SetSelfNote(token, true);
		}
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		if (token != 0) {
			m_resources->GetUniformBacking().SetSelfNote(token, false);
			m_scheduler.Context().CollectHotPageWrites(vaddr, size);
			const bool epochs_ok = LibKernel::Memory::BackingEpoch() == backing_epoch &&
			                       LibKernel::Memory::ProtectionEpoch() == protection_epoch &&
			                       m_resources->MappingEpoch() == mapping_epoch;
			m_resources->GetUniformBacking().FinishFill(token, vaddr, size, value, backing_epoch, protection_epoch,
			                                            mapping_epoch, epochs_ok);
		}
		m_texture_cache.NoteMetaFill(vaddr, size, value, true);
		return;
	}
	if (m_resources != nullptr) {
		m_resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
	}
	constexpr uint64_t                                ChunkBytes = 16u * 1024u;
	std::array<uint32_t, ChunkBytes / sizeof(uint32_t)> block;
	block.fill(value);
	for (uint64_t offset = 0; offset < size; offset += sizeof(block)) {
		if (!LibKernel::Memory::TryWriteBacking(vaddr + offset, block.data(),
		                                        std::min<uint64_t>(sizeof(block), size - offset))) {
			fill_gpu();
			return;
		}
	}
	m_texture_cache.NoteMetaFill(vaddr, size, value, true);
}

bool BufferCache::ReplicateBuffer(uint64_t destination, uint64_t count, uint64_t source,
                                  uint64_t pattern) {
	const auto size = count * sizeof(uint32_t);
	const auto from = pattern * sizeof(uint32_t);
	if (destination == 0 || source == 0 || ((destination | source) & 3u) != 0 || count == 0 ||
	    pattern == 0 || (destination < source + from && source < destination + size) ||
	    IsRegionGpuModified(destination, size) || IsRegionGpuModified(source, from) ||
	    m_texture_cache.FindImageFromRange(source, from)) {
		return false;
	}
	m_gpu_write_epochs.NoteWrite(destination, size);
	(void)m_texture_cache.ClearMeta({destination, size});
	InvalidateMemory(destination, size);
	m_texture_cache.InvalidateMemory(destination, size);
	DrainHostCopies();
	if (m_resources != nullptr) {
		m_resources->GetUniformBacking().InvalidateMemory(destination, size, true);
	}
	auto*      target = reinterpret_cast<uint8_t*>(destination);
	const auto first  = std::min(size, from);
	std::memcpy(target, reinterpret_cast<const void*>(source), first);
	for (uint64_t written = first; written < size;) {
		const auto chunk = std::min(written, size - written);
		std::memcpy(target + written, target, chunk);
		written += chunk;
	}
	LibKernel::Memory::NoteEmulatorWrite(destination, size);
	return true;
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds, bool force_gpu) {
	if (m_upload_batching && !m_upload_batch_counts.empty()) {
		RecordUploadBatch();
	}
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	if (dst_memory) {
		m_gpu_write_epochs.NoteWrite(dst_vaddr, size);
	} else {
		m_gpu_write_epochs.NoteNonGuest();
	}
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (!force_gpu && src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		DrainHostCopies();
		if (m_resources != nullptr) {
			m_resources->GetUniformBacking().InvalidateMemory(dst_vaddr, size, true);
		}
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		LibKernel::Memory::NoteEmulatorWrite(dst_vaddr, size);
		return;
	}

	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size, TextureCache::BufferWrite::Exact);
	}
	bool can_stream_src = false;
	if (src_memory) {
		constexpr uint64_t MaxStreamCopyBytes = 64u * 1024u;
		const bool         overlaps = dst_memory && src_vaddr < dst_vaddr + size && dst_vaddr < src_vaddr + size;
		if (!overlaps && size <= MaxStreamCopyBytes && !IsRegionGpuModified(src_vaddr, size) &&
		    !m_texture_cache.FindImageFromRange(src_vaddr, size) &&
		    m_texture_cache.WriteBackTick(src_vaddr, size) == 0 &&
		    (size <= CACHING_PAGESIZE || m_memory_tracker.IsRegionCpuModified(src_vaddr, size))) {
			MaterializeWaitLabels(src_vaddr, size);
			if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
				m_resources->ApplyReplayedWrites(src_vaddr, size);
			}
			can_stream_src = !IsRegionGpuModified(src_vaddr, size);
		}
	}
	std::pair<Buffer*, uint64_t> src_pair {&m_gds_buffer, src_vaddr};
	std::pair<Buffer*, uint64_t> dst_pair {&m_gds_buffer, dst_vaddr};
	bool                         src_is_stream = false;
	if (can_stream_src) {
		dst_pair = dst_memory ? ObtainRange(dst_vaddr, size, true, true) : std::pair {&m_gds_buffer, dst_vaddr};
		if (m_upload_batching && !m_upload_batch_counts.empty()) {
			RecordUploadBatch();
		}
		const auto [mapped, offset] = m_staging_buffer.Map(size, 16);
		EXIT_IF(mapped == nullptr);
		std::array<uint8_t, KnownGpuWriteMaxBytes> known_copy {};
		bool have_known = false;
		if (const void* backing = Libs::LibKernel::Memory::FindBackingPointer(src_vaddr, size)) {
			const void* copy_source = backing;
			if (dst_memory && size <= KnownGpuWriteMaxBytes) {
				std::memcpy(known_copy.data(), backing, size);
				copy_source = known_copy.data();
				have_known  = true;
			}
			std::memcpy(mapped, copy_source, size);
		} else if (!LibKernel::Memory::TryReadBacking(src_vaddr, mapped, size) &&
		           !LibKernel::Memory::CopySparseMemory(src_vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read sparse guest buffer memory at 0x%" PRIx64
			     " size 0x%" PRIx64 "\n",
			     src_vaddr, size);
		}
		m_staging_buffer.Commit();
		if (have_known) {
			RecordKnownGpuWrite(dst_vaddr, known_copy.data(), size);
		}
		src_pair      = {&m_staging_buffer, offset};
		src_is_stream = true;
	} else {
		if (src_memory) {
			src_pair      = ObtainRange(src_vaddr, size, false, true);
			src_is_stream = src_pair.first == &m_stream_buffer;
		}
		if (dst_memory) {
			dst_pair = ObtainRange(dst_vaddr, size, true, true);
		}
	}
	auto [src, src_offset] = src_pair;
	auto [dst, dst_offset] = dst_pair;
	if (dst_memory) {
		m_texture_cache.ProtectPendingImageWriteBacks(dst_vaddr, size);
	}
	dst->CopyFrom(m_scheduler.Current(), *src, src_offset, dst_offset, size, !src_is_stream);
	if (dst_memory) {
		m_texture_cache.ApplyPartialBufferCopy(dst_vaddr, size, *dst, dst_offset);
	}
}

void BufferCache::WriteTicks::Assign(uint64_t begin, uint64_t end, uint64_t tick) {
	if (begin >= end) {
		return;
	}
	auto& recent = m_recent[((begin ^ (end << 24u)) * 0x9e3779b97f4a7c15ull) >> 56u];
	if (recent.begin == begin && recent.end == end && recent.tick == tick) {
		return;
	}
	recent = {begin, end, tick};
	auto it = m_ranges.lower_bound(begin);
	if (it != m_ranges.end() && it->first == begin && it->second.end == end) {
		it->second.tick = tick;
		return;
	}
	if (it != m_ranges.begin()) {
		const auto previous = std::prev(it);
		if (previous->second.end > begin) {
			const auto right       = previous->second;
			previous->second.end = begin;
			it                     = m_ranges.emplace_hint(it, begin, right);
		}
	}
	while (it != m_ranges.end() && it->first < end) {
		if (it->second.end > end) {
			const auto tail = it->second;
			m_ranges.erase(it);
			m_ranges.emplace(end, tail);
			break;
		}
		it = m_ranges.erase(it);
	}
	m_ranges.emplace(begin, Range {end, tick});
}

uint64_t BufferCache::WriteTicks::Latest(uint64_t begin, uint64_t end) const {
	auto it = m_ranges.upper_bound(begin);
	if (it != m_ranges.begin()) {
		--it;
	}
	uint64_t latest = 0;
	uint64_t cursor = begin;
	for (; it != m_ranges.end() && it->first < end && cursor < end; ++it) {
		if (it->second.end <= cursor) {
			continue;
		}
		if (it->first > cursor) {
			return UINT64_MAX;
		}
		latest = std::max(latest, it->second.tick);
		cursor = it->second.end;
	}
	return cursor >= end ? latest : UINT64_MAX;
}

bool BufferCache::EraseWaitLabelWords(uint64_t begin, uint64_t end) {
	if (m_wait_label_count == 0 || end <= begin) return false;
	bool erased = false;
	for (auto& map: m_wait_labels) {
		if (map.empty()) continue;
		auto it = map.lower_bound(begin);
		if (it != map.begin() && std::prev(it)->second.end > begin) --it;
		while (it != map.end() && it->first < end) {
			const uint64_t r_begin   = it->first;
			const auto     range     = it->second;
			uint64_t       cut_begin = r_begin;
			if (begin > r_begin) {
				const uint64_t delta = begin - r_begin;
				const uint64_t up    = (delta + sizeof(uint32_t) - 1u) & ~uint64_t {sizeof(uint32_t) - 1u};
				if (up >= range.end - r_begin) {
					++it;
					continue;
				}
				cut_begin = r_begin + up;
			}
			uint64_t cut_end = range.end;
			if (end < range.end) {
				const uint64_t delta = end - r_begin;
				const uint64_t up    = (delta + sizeof(uint32_t) - 1u) & ~uint64_t {sizeof(uint32_t) - 1u};
				cut_end              = r_begin + up;
			}
			if (cut_begin >= cut_end) {
				++it;
				continue;
			}
			erased = true;
			if (cut_begin == r_begin && cut_end == range.end) {
				it = map.erase(it);
				--m_wait_label_count;
			} else if (cut_begin == r_begin) {
				const auto hint = map.erase(it);
				it              = map.emplace_hint(hint, cut_end, range);
				++it;
			} else if (cut_end == range.end) {
				it->second.end = cut_begin;
				++it;
			} else {
				it->second.end = cut_begin;
				it             = map.emplace_hint(std::next(it), cut_end, range);
				++m_wait_label_count;
				++it;
			}
		}
	}
	if (m_wait_label_count == 0) {
		m_wait_label_min_tick = UINT64_MAX;
	}
	return erased;
}

void BufferCache::NoteWaitLabel(uint64_t address, uint32_t bytes, uint64_t tick) {
	if (m_resources != nullptr && bytes != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, bytes);
	}
	if (bytes == 0) {
		return;
	}
	const uint64_t span = (uint64_t {bytes} + sizeof(uint32_t) - 1u) & ~uint64_t {sizeof(uint32_t) - 1u};
	if (span == 0 || span > UINT64_MAX - address) {
		return;
	}
	const uint64_t begin = address;
	const uint64_t end   = address + span;
	auto&          map   = m_wait_labels[address & 3u];
	auto           it    = map.lower_bound(begin);
	if (it != map.end() && it->first == begin && it->second.end == end && it->second.tick == tick) {
		return;
	}
	NoteWaitLabelFilter(begin, span);
	if (it != map.begin() && std::prev(it)->second.end > begin) --it;
	while (it != map.end() && it->first < end) {
		const uint64_t r_begin = it->first;
		const auto     range   = it->second;
		if (range.end <= begin) {
			++it;
			continue;
		}
		if (r_begin < begin && range.end > end) {
			if (range.tick == tick) {
				if (tick < m_wait_label_min_tick) m_wait_label_min_tick = tick;
				return;
			}
			it->second.end = begin;
			map.emplace_hint(std::next(it), end, range);
			++m_wait_label_count;
			it = map.emplace_hint(std::next(it), begin, WaitLabelRange {end, tick});
			++m_wait_label_count;
			if (tick < m_wait_label_min_tick) m_wait_label_min_tick = tick;
			return;
		}
		if (r_begin < begin) {
			if (range.tick == tick) {
				const uint64_t merged_end = std::max(range.end, end);
				it->second.end            = merged_end;
				auto next                 = std::next(it);
				while (next != map.end() && next->first <= merged_end) {
					if (next->second.end <= merged_end) {
						next = map.erase(next);
						--m_wait_label_count;
					} else if (next->second.tick == tick) {
						it->second.end = next->second.end;
						map.erase(next);
						--m_wait_label_count;
						break;
					} else if (next->first < merged_end) {
						const auto tail = next->second;
						const auto hint = map.erase(next);
						map.emplace_hint(hint, merged_end, tail);
						break;
					} else {
						break;
					}
				}
				if (tick < m_wait_label_min_tick) m_wait_label_min_tick = tick;
				return;
			}
			it->second.end = begin;
			++it;
		} else if (range.end > end) {
			if (range.tick == tick) {
				const auto hint = map.erase(it);
				auto       ins  = map.emplace_hint(hint, begin, WaitLabelRange {range.end, tick});
				if (ins != map.begin()) {
					const auto prev = std::prev(ins);
					if (prev->second.end == begin && prev->second.tick == tick) {
						prev->second.end = ins->second.end;
						map.erase(ins);
						--m_wait_label_count;
					}
				}
				if (tick < m_wait_label_min_tick) m_wait_label_min_tick = tick;
				return;
			}
			const auto hint = map.erase(it);
			it              = map.emplace_hint(hint, end, range);
			break;
		} else {
			it = map.erase(it);
			--m_wait_label_count;
		}
	}
	bool merged_left = false;
	if (it != map.begin()) {
		const auto prev = std::prev(it);
		if (prev->second.end == begin && prev->second.tick == tick) {
			prev->second.end = end;
			it               = prev;
			merged_left      = true;
		}
	}
	if (!merged_left) {
		it = map.emplace_hint(it, begin, WaitLabelRange {end, tick});
		++m_wait_label_count;
	}
	const auto next = std::next(it);
	if (next != map.end() && next->first == it->second.end && next->second.tick == tick) {
		it->second.end = next->second.end;
		map.erase(next);
		--m_wait_label_count;
	}
	if (tick < m_wait_label_min_tick) m_wait_label_min_tick = tick;
}

void BufferCache::DropWaitLabels(uint64_t address, uint64_t bytes) {
	if (m_wait_label_count == 0 || bytes < sizeof(uint32_t)) return;
	const auto end = bytes > UINT64_MAX - address ? UINT64_MAX : address + bytes;
	if (end < address + sizeof(uint32_t) || !MayOverlapWaitLabels(address, end)) return;
	const auto limit = end - (sizeof(uint32_t) - 1u);
	if (EraseWaitLabelWords(address, limit)) {
		RebuildWaitLabelFilter();
	}
}

void BufferCache::MaterializeWaitLabels(uint64_t address, uint64_t bytes) {
	if (m_resources != nullptr && bytes != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, bytes);
	}
	if (MaterializePendingLabels(address, bytes) && m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, bytes);
	}
}

void BufferCache::MaterializeWaitLabelsInSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	if (m_wait_label_count == 0 || spans.empty()) {
		return;
	}
	uint64_t min_lbl = m_wait_label_min;
	uint64_t max_lbl = m_wait_label_max;
	for (const auto& [begin, end]: spans) {
		if (end <= begin || end <= min_lbl || begin >= max_lbl) {
			continue;
		}
		MaterializeWaitLabels(begin, end - begin);
		if (m_wait_label_count == 0) {
			return;
		}
		min_lbl = m_wait_label_min;
		max_lbl = m_wait_label_max;
	}
}

void BufferCache::MaterializeWaitLabelsInSet(const RangeSet& set) {
	if (m_wait_label_count == 0 || set.Empty()) {
		return;
	}
	const uint64_t first = m_wait_label_min;
	const uint64_t last  = m_wait_label_max;
	if (last <= first || !set.Intersects(first, last - first)) {
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	set.ForEachInRange(first, last - first, [&](uint64_t start, uint64_t stop) {
		ranges.emplace_back(start, stop);
	});
	MaterializeWaitLabelsInSpans(ranges);
}

bool BufferCache::MaterializePendingLabels(uint64_t address, uint64_t bytes) {
	if (m_wait_label_count == 0 || bytes == 0) return false;
	const auto end   = bytes > UINT64_MAX - address ? UINT64_MAX : address + bytes;
	const auto begin = address >= 3u ? address - 3u : 0u;
	if (!MayOverlapWaitLabels(begin, end)) return false;
	bool                        any = false;
	std::vector<StreamLabelRun> runs;
	std::vector<uint32_t>       words;
	const auto                  flush_runs = [&] {
		if (runs.empty()) return;
		if (runs.size() == 1) {
			WriteStreamLabel(runs[0].address, words.data() + runs[0].word_offset,
			                 runs[0].word_count * sizeof(uint32_t));
		} else {
			WriteStreamLabels(runs, words);
		}
		runs.clear();
		words.clear();
	};
	for (auto& map: m_wait_labels) {
		while (!map.empty()) {
			auto it = map.lower_bound(begin);
			if (it != map.begin() && std::prev(it)->second.end > begin) --it;
			uint64_t cut_begin = 0;
			uint64_t cut_end   = 0;
			while (it != map.end() && it->first < end) {
				const uint64_t r_begin = it->first;
				const auto     range   = it->second;
				cut_begin              = r_begin;
				if (begin > r_begin) {
					const uint64_t delta = begin - r_begin;
					const uint64_t up    = (delta + sizeof(uint32_t) - 1u) & ~uint64_t {sizeof(uint32_t) - 1u};
					if (up >= range.end - r_begin) {
						++it;
						continue;
					}
					cut_begin = r_begin + up;
				}
				cut_end = range.end;
				if (end < range.end) {
					const uint64_t delta = end - r_begin;
					const uint64_t up    = (delta + sizeof(uint32_t) - 1u) & ~uint64_t {sizeof(uint32_t) - 1u};
					cut_end              = r_begin + up;
				}
				if (cut_begin < cut_end) break;
				++it;
			}
			if (it == map.end() || it->first >= end || cut_begin >= cut_end) break;
			const uint64_t r_begin = it->first;
			const auto     range   = it->second;
			if (cut_begin == r_begin && cut_end == range.end) {
				map.erase(it);
				--m_wait_label_count;
			} else if (cut_begin == r_begin) {
				const auto hint = map.erase(it);
				map.emplace_hint(hint, cut_end, range);
			} else if (cut_end == range.end) {
				it->second.end = cut_begin;
			} else {
				it->second.end = cut_begin;
				map.emplace_hint(std::next(it), cut_end, range);
				++m_wait_label_count;
			}
			any = true;
			for (uint64_t word_address = cut_begin; word_address < cut_end; word_address += sizeof(uint32_t)) {
				const auto wait_info = m_scheduler.FindPendingWaitLabel(word_address, sizeof(uint32_t));
				if (wait_info.label) {
					if (!wait_info.label->gpu_ordered) {
						const auto word = static_cast<uint32_t>(wait_info.label->value);
						if (!runs.empty() &&
						    word_address == runs.back().address + runs.back().word_count * sizeof(uint32_t)) {
							++runs.back().word_count;
						} else {
							runs.push_back({.address = word_address, .word_offset = words.size(), .word_count = 1});
						}
						words.push_back(word);
					}
				} else if (wait_info.pending_tick != 0) {
					flush_runs();
					if (word_address + sizeof(uint32_t) < cut_end) {
						const auto [ins, inserted] =
						    map.emplace(word_address + sizeof(uint32_t), WaitLabelRange {cut_end, range.tick});
						if (inserted) {
							++m_wait_label_count;
							if (range.tick < m_wait_label_min_tick) m_wait_label_min_tick = range.tick;
						}
						(void)ins;
					}
					KYTY_FRAME_STAGE(Label);
					if (wait_info.pending_tick == m_scheduler.CurrentTick()) {
						Common::FrameProfile::Count(Common::FrameProfile::Counter::LabelSubmitPending);
					}
					m_scheduler.WaitGuestWrites(word_address, sizeof(uint32_t));
					break;
				}
			}
		}
	}
	flush_runs();
	if (m_wait_label_count == 0) {
		m_wait_label_min_tick = UINT64_MAX;
	}
	if (any) {
		RebuildWaitLabelFilter();
	}
	return any;
}

void BufferCache::WriteStreamLabel(uint64_t address, const void* data, uint64_t size) {
	if (m_resources != nullptr && size != 0 && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(address, size);
	}
	m_scheduler.Context().CollectHotPageWrites(address, size);
	m_texture_cache.InvalidateMemoryFromGPU(address, size);
	const auto [buffer, offset] = ObtainSynchronizedRange(address, size, true, true);
	if (m_upload_batching) RecordUploadBatch();
	m_texture_cache.ProtectPendingImageWriteBacks(address, size);
	const auto source_offset = StreamUpload(data, size, sizeof(uint32_t));
	buffer->CopyFrom(m_scheduler.Current(), m_stream_buffer, source_offset, offset, size, false);
	m_texture_cache.ApplyPartialBufferCopy(address, size, *buffer, offset);
}

void BufferCache::WriteStreamLabels(std::span<const StreamLabelRun> runs, std::span<const uint32_t> words) {
	const uint64_t total_bytes = words.size() * sizeof(uint32_t);
	if (runs.empty() || total_bytes == 0) {
		return;
	}
	if (runs.size() == 1 || total_bytes > m_stream_buffer.Size() / 4) {
		for (const auto& run: runs) {
			WriteStreamLabel(run.address, words.data() + run.word_offset, run.word_count * sizeof(uint32_t));
		}
		return;
	}
	struct PreparedLabel {
		Buffer*  buffer      = nullptr;
		uint64_t dst_offset  = 0;
		uint64_t address     = 0;
		uint64_t size        = 0;
		size_t   word_offset = 0;
	};
	std::vector<PreparedLabel> prepared;
	prepared.reserve(runs.size());
	const bool apply_replayed = m_resources != nullptr && m_resources->HasReplayedWrites();
	for (const auto& run: runs) {
		const uint64_t run_bytes = run.word_count * sizeof(uint32_t);
		if (apply_replayed) {
			m_resources->ApplyReplayedWrites(run.address, run_bytes);
		}
		m_scheduler.Context().CollectHotPageWrites(run.address, run_bytes);
		m_texture_cache.InvalidateMemoryFromGPU(run.address, run_bytes);
		const auto [buffer, offset] = ObtainSynchronizedRange(run.address, run_bytes, true, true);
		prepared.push_back({buffer, offset, run.address, run_bytes, run.word_offset});
	}
	if (m_upload_batching) RecordUploadBatch();
	for (const auto& entry: prepared) {
		m_texture_cache.ProtectPendingImageWriteBacks(entry.address, entry.size);
	}
	const auto base_stream = StreamUpload(words.data(), total_bytes, sizeof(uint32_t));
	auto&      command     = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	const auto buf_rw_access    = Buffer::ReadWriteAccess(m_graphics);
	std::vector<vk::BufferMemoryBarrier2> barriers;
	barriers.reserve(prepared.size());
	for (const auto& entry: prepared) {
		barriers.push_back({
		    .srcStageMask        = buf_stages,
		    .srcAccessMask       = buf_write_access,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
		    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = entry.buffer->Handle(),
		    .offset              = entry.dst_offset,
		    .size                = entry.size});
	}
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	const auto src_handle = m_stream_buffer.Handle();
	vk::Buffer dst_handle = nullptr;
	std::vector<vk::BufferCopy> copies;
	copies.reserve(prepared.size());
	const auto flush_copies = [&] {
		if (!copies.empty()) {
			native.copyBuffer(src_handle, dst_handle, static_cast<uint32_t>(copies.size()), copies.data());
			copies.clear();
		}
	};
	for (const auto& entry: prepared) {
		const uint64_t src_offset = base_stream + entry.word_offset * sizeof(uint32_t);
		EXIT_IF(!m_stream_buffer.HoldsOffsets(src_offset, entry.size) ||
		        !entry.buffer->HoldsOffsets(entry.dst_offset, entry.size) ||
		        entry.buffer->Handle() == src_handle);
		if (entry.buffer->Handle() != dst_handle) {
			flush_copies();
			dst_handle = entry.buffer->Handle();
		}
		copies.push_back({src_offset, entry.dst_offset, entry.size});
	}
	flush_copies();
	for (auto& after: barriers) {
		after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = buf_stages;
		after.dstAccessMask = buf_rw_access;
	}
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	for (const auto& entry: prepared) {
		m_texture_cache.ApplyPartialBufferCopy(entry.address, entry.size, *entry.buffer, entry.dst_offset);
	}
}

void BufferCache::InvalidateGpuOrderedLabels(uint64_t vaddr, uint64_t size) {
	if (m_scheduler.HasGpuOrderedLabels()) {
		m_scheduler.InvalidateGpuOrderedLabels(vaddr, size);
	}
}

void BufferCache::WriteWaitLabel(uint64_t address, uint32_t value) {
	WriteStreamLabel(address, &value, sizeof(value));
}

void BufferCache::InvalidatePendingGpuLabelsLocked(uint64_t vaddr, uint64_t size) noexcept {
	if (m_pending_gpu_labels.empty() || size == 0) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	std::erase_if(m_pending_gpu_labels, [vaddr, end](const PendingGpuLabel& entry) {
		return entry.address < end && vaddr < entry.address + entry.size;
	});
	m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
}

bool BufferCache::WriteGpuLabel(uint64_t address, const void* data, uint64_t size, GpuLabelToken* token) {
	if (data == nullptr || (size != sizeof(uint32_t) && size != sizeof(uint64_t)) ||
	    (address & 3u) != 0 || !GuestRange {address, size}.Valid() ||
	    m_storage == nullptr || m_guest_mirror == nullptr || !Holds(address, size) ||
	    (m_texture_cache.MayHoldImages(address, size) &&
	     m_texture_cache.IsRegionRegistered(address, size))) {
		return false;
	}
	std::vector<ReadbackPublication::Ticket> publications;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_inflight_readbacks.empty() &&
		    FindInFlightReadback(address, address + size, publications) != 0) {
			return false;
		}
	}
	if (!publications.empty()) {
		for (const auto& publication: publications) {
			publication->gpu_copied.wait(false, std::memory_order_acquire);
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& publication: publications) {
			publication->superseded.store(true, std::memory_order_release);
		}
	}
	WriteStreamLabel(address, data, size);
	if (token != nullptr && m_resources != nullptr) {
		uint64_t value = 0;
		std::memcpy(&value, data, size);
		uint64_t seq = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			InvalidatePendingGpuLabelsLocked(address, size);
			seq = ++m_gpu_label_seq;
			m_pending_gpu_labels.push_back({address, size, seq});
			m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
		}
		NotePageLabelTick(address, size);
		*token = {
		    .address       = address,
		    .size          = size,
		    .seq           = seq,
		    .mapping_epoch = m_resources->MappingEpoch(),
		    .bda_epoch     = m_device_address_epoch.load(std::memory_order_acquire),
		    .value         = value,
		};
	}
	return true;
}

bool BufferCache::BeginDeferredClockLabel(uint64_t address, uint64_t size, GpuLabelToken* token) {
	if (token == nullptr || size != sizeof(uint64_t) || (address & 3u) != 0 ||
	    !GuestRange {address, size}.Valid() || m_resources == nullptr ||
	    LibKernel::Memory::FindBackingPointer(address, size) == nullptr ||
	    (m_texture_cache.MayHoldImages(address, size) &&
	     m_texture_cache.IsRegionRegistered(address, size))) {
		return false;
	}
	std::vector<ReadbackPublication::Ticket> publications;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_inflight_readbacks.empty() &&
		    FindInFlightReadback(address, address + size, publications) != 0) {
			return false;
		}
	}
	if (!publications.empty()) {
		for (const auto& publication: publications) {
			publication->gpu_copied.wait(false, std::memory_order_acquire);
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& publication: publications) {
			publication->superseded.store(true, std::memory_order_release);
		}
	}
	if (m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
		InvalidateCopyFeedback(address, size);
	}
	uint64_t seq = 0;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		InvalidatePendingGpuLabelsLocked(address, size);
		seq = ++m_gpu_label_seq;
		m_pending_gpu_labels.push_back({address, size, seq});
		m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
	}
	NotePageLabelTick(address, size);
	*token = {
	    .address       = address,
	    .size          = size,
	    .seq           = seq,
	    .mapping_epoch = m_resources->MappingEpoch(),
	    .bda_epoch     = m_device_address_epoch.load(std::memory_order_acquire),
	    .value         = 0,
	};
	return true;
}

void BufferCache::CancelDeferredClockLabel(const GpuLabelToken& token) {
	if (token.seq == 0 || token.size == 0) {
		return;
	}
	std::lock_guard readback_lock(m_readback_state_mutex);
	const auto it = std::find_if(m_pending_gpu_labels.begin(), m_pending_gpu_labels.end(),
	                             [&](const PendingGpuLabel& entry) {
		                             return entry.seq == token.seq && entry.address == token.address &&
		                                    entry.size == token.size;
	                             });
	if (it != m_pending_gpu_labels.end()) {
		m_pending_gpu_labels.erase(it);
		m_pending_gpu_label_count.store(static_cast<uint32_t>(m_pending_gpu_labels.size()), std::memory_order_release);
	}
}

void BufferCache::CompleteDeferredClockLabel(const GpuLabelToken& token, uint64_t value) {
	if (token.seq == 0 || token.size != sizeof(uint64_t) || m_resources == nullptr) {
		return;
	}
	const auto pages_begin = Common::AlignDown(token.address, TRACKER_PAGE_SIZE);
	const auto pages_end   = Common::AlignUp(token.address + token.size, TRACKER_PAGE_SIZE);
	bool       completed   = false;
	{
		auto       mapped_lock = m_resources->TryLockMappedRangesShared();
		const bool mapped_ok   = mapped_lock.owns_lock() &&
		                         !m_resources->UnmappedSinceLocked(token.mapping_epoch, token.address, token.size) &&
		                         m_resources->IsMappedLocked(token.address, token.size);
		if (!mapped_ok && mapped_lock.owns_lock()) {
			mapped_lock.unlock();
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		struct PendingLabelCountSync {
			const std::vector<PendingGpuLabel>& labels;
			std::atomic<uint32_t>&              count;
			~PendingLabelCountSync() noexcept {
				count.store(static_cast<uint32_t>(labels.size()), std::memory_order_release);
			}
		};
		const PendingLabelCountSync sync_label_count {m_pending_gpu_labels, m_pending_gpu_label_count};
		const auto it = std::find_if(m_pending_gpu_labels.begin(), m_pending_gpu_labels.end(),
		                             [&](const PendingGpuLabel& entry) {
			                             return entry.seq == token.seq && entry.address == token.address &&
			                                    entry.size == token.size;
		                             });
		if (it == m_pending_gpu_labels.end()) {
			return;
		}
		m_pending_gpu_labels.erase(it);
		if (!mapped_ok || InFlightReadbackTick(token.address, token.address + token.size) != 0) {
			return;
		}
		if (!LibKernel::Memory::TryWriteBacking(token.address, &value, token.size)) {
			return;
		}
		if (m_gpu_modified_ranges.Subtract(token.address, token.size)) {
			NoteGpuModifiedChange(token.address, token.size, false);
		}
		for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
			    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
			} else {
				ForgetCurrentGpuLines(page, TRACKER_PAGE_SIZE);
			}
		}
		completed = true;
	}
	if (completed) {
		m_resources->NoteCompletionWrite(token.address, token.size);
	}
}

bool BufferCache::PrepareGpuOrderedWrite(uint64_t address, uint64_t size) {
	if (size == 0 || !GuestRange {address, size}.Valid() || m_storage == nullptr ||
	    m_guest_mirror == nullptr || !m_guest_mirror->Holds(address, size)) {
		return false;
	}
	std::vector<ReadbackPublication::Ticket> publications;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (!m_inflight_readbacks.empty() &&
		    FindInFlightReadback(address, address + size, publications) != 0) {
			return false;
		}
	}
	if (!publications.empty()) {
		for (const auto& publication: publications) {
			publication->gpu_copied.wait(false, std::memory_order_acquire);
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		for (const auto& publication: publications) {
			publication->superseded.store(true, std::memory_order_release);
		}
	}
	return true;
}

bool BufferCache::WriteGpuData(uint64_t address, const void* data, uint64_t size) {
	if (data == nullptr || size == 0 || (address & 3u) != 0 || (size & 3u) != 0 ||
	    !PrepareGpuOrderedWrite(address, size)) {
		return false;
	}
	m_gpu_write_epochs.NoteWrite(address, size);
	WriteStreamLabel(address, data, size);
	if (size <= KnownGpuWriteMaxBytes) {
		RecordKnownGpuWrite(address, data, size);
	}
	return true;
}

void BufferCache::CompleteGpuLabel(const GpuLabelToken& token) {
	if (token.seq == 0 || token.size == 0 || m_resources == nullptr) {
		return;
	}
	const auto pages_begin = Common::AlignDown(token.address, TRACKER_PAGE_SIZE);
	const auto pages_end   = Common::AlignUp(token.address + token.size, TRACKER_PAGE_SIZE);
	bool       completed   = false;
	{
		auto       mapped_lock = m_resources->TryLockMappedRangesShared();
		const bool mapped_ok   = mapped_lock.owns_lock() &&
		                         !m_resources->UnmappedSinceLocked(token.mapping_epoch, token.address, token.size) &&
		                         m_resources->IsMappedLocked(token.address, token.size);
		if (!mapped_ok && mapped_lock.owns_lock()) {
			mapped_lock.unlock();
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		struct PendingLabelCountSync {
			const std::vector<PendingGpuLabel>& labels;
			std::atomic<uint32_t>&              count;
			~PendingLabelCountSync() noexcept {
				count.store(static_cast<uint32_t>(labels.size()), std::memory_order_release);
			}
		};
		const PendingLabelCountSync sync_label_count {m_pending_gpu_labels, m_pending_gpu_label_count};
		const auto it = std::find_if(m_pending_gpu_labels.begin(), m_pending_gpu_labels.end(),
		                             [&](const PendingGpuLabel& entry) {
			                             return entry.seq == token.seq && entry.address == token.address &&
			                                    entry.size == token.size;
		                             });
		if (it == m_pending_gpu_labels.end()) {
			return;
		}
		m_pending_gpu_labels.erase(it);
		if (!mapped_ok ||
		    m_device_address_epoch.load(std::memory_order_acquire) != token.bda_epoch ||
		    m_texture_cache.MayHoldImages(token.address, token.size) ||
		    InFlightReadbackTick(pages_begin, pages_end) != 0 ||
		    !m_gpu_modified_ranges.Contains(token.address, token.size)) {
			return;
		}
		const void* backing = LibKernel::Memory::FindBackingPointer(token.address, token.size);
		if (backing == nullptr) {
			return;
		}
		if (m_resources != nullptr) {
			m_resources->GetUniformBacking().InvalidateMemory(token.address, token.size, true);
		}
		void* dst = const_cast<void*>(backing);
		if (token.size == sizeof(uint32_t) && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
			*static_cast<volatile uint32_t*>(dst) = static_cast<uint32_t>(token.value);
		} else if (token.size == sizeof(uint64_t) && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
			*static_cast<volatile uint64_t*>(dst) = token.value;
		} else {
			std::memcpy(dst, &token.value, token.size);
		}
		if (m_gpu_modified_ranges.Subtract(token.address, token.size)) {
			NoteGpuModifiedChange(token.address, token.size, false);
		}
		for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
			    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
			} else {
				ForgetCurrentGpuLines(page, TRACKER_PAGE_SIZE);
			}
		}
		completed = true;
	}
	if (completed) {
		LibKernel::Memory::NoteEmulatorWrite(token.address, token.size);
	}
}

void BufferCache::CompareWaitLabel(uint64_t address, uint32_t bytes, uint64_t reference, uint64_t mask,
                                   uint32_t function, Buffer& result) {
	KYTY_FRAME_STAGE(Label);
	struct Push {
		uint32_t reference[2];
		uint32_t mask[2];
		uint32_t index;
		uint32_t wide;
		uint32_t function;
	};
	if (!m_wait_pipeline) {
		const vk::DescriptorSetLayoutBinding bindings[] {
		    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
		    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
		};
		vk::DescriptorSetLayoutCreateInfo set {};
		set.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
		set.setBindings(bindings);
		RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(&set, nullptr, &m_wait_set_layout),
		                     "create wait label descriptor layout");
		const vk::PushConstantRange range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo layout {};
		layout.setSetLayouts(m_wait_set_layout);
		layout.setPushConstantRanges(range);
		RequireVulkanSuccess(m_graphics.device.createPipelineLayout(&layout, nullptr, &m_wait_layout),
		                     "create wait label pipeline layout");
		m_wait_pipeline = CreateComputePipeline(m_graphics.device, WAIT_REG_MEM_SPV, m_wait_layout, "create wait label pipeline");
	}
	const auto [buffer, offset] = ObtainRange(address, bytes, false, false, ObtainFrom::Mirror);
	FinishHostCopies();
	const auto base = Common::AlignDown(offset, m_graphics.StorageMinAlignment());
	const vk::DescriptorBufferInfo infos[] {
	    {buffer->Handle(), base, offset - base + bytes},
	    {result.Handle(), 0, sizeof(uint32_t)},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding = i;
		writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
		writes[i].descriptorCount = 1;
		writes[i].pBufferInfo = &infos[i];
	}
	const Push push {{static_cast<uint32_t>(reference), static_cast<uint32_t>(reference >> 32u)},
	                 {static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32u)},
	                 static_cast<uint32_t>((offset - base) / 4u), bytes == 8u, function};
	m_scheduler.EndRendering();
	const auto native = m_scheduler.Current().Handle();
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	const std::array<vk::BufferMemoryBarrier2, 2> before {{
	    {.srcStageMask        = buf_stages | vk::PipelineStageFlagBits2::eHost,
	     .srcAccessMask       = buf_write_access | vk::AccessFlagBits2::eHostWrite,
	     .dstStageMask        = vk::PipelineStageFlagBits2::eComputeShader,
	     .dstAccessMask       = vk::AccessFlagBits2::eShaderRead,
	     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	     .buffer              = buffer->Handle(),
	     .offset              = base,
	     .size                = offset - base + bytes},
	    {.srcStageMask        = buf_stages | vk::PipelineStageFlagBits2::eHost,
	     .srcAccessMask       = buf_write_access,
	     .dstStageMask        = vk::PipelineStageFlagBits2::eComputeShader,
	     .dstAccessMask       = vk::AccessFlagBits2::eShaderWrite,
	     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	     .buffer              = result.Handle(),
	     .offset              = 0,
	     .size                = sizeof(uint32_t)},
	}};
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(before));
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_wait_pipeline);
	native.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_wait_layout, 0, writes);
	native.pushConstants(m_wait_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(1, 1, 1);
	m_scheduler.Current().DeferHostReadBarrier(result.Handle(), vk::PipelineStageFlagBits::eComputeShader,
	                                           vk::AccessFlagBits::eShaderWrite);
}

void BufferCache::CommitWriteTicks() {
	if (m_pending_writes.empty() && !m_device_address_pending) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto& [vaddr, size]: m_pending_writes) {
		m_write_ticks.Assign(vaddr, vaddr + size, tick);
	}
	if (!m_mirror_lines.empty()) {
		for (const auto& [vaddr, size]: m_pending_writes) {
			MarkMirrorLinesWritten(vaddr, size, tick);
		}
	}
	m_pending_writes.clear();
	++m_pending_writes_epoch;
	if (m_device_address_pending) {
		m_device_address_pending = false;
		m_device_address_tick    = tick;
	}
}

void BufferCache::MarkMirrorLinesWritten(uint64_t vaddr, uint64_t size, uint64_t tick) {
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	for (auto it = m_mirror_lines.lower_bound(Common::AlignDown(vaddr, MirrorLineSize));
	     it != m_mirror_lines.end() && it->first < end; ++it) {
		InvalidateAheadMirrorLine(it->first);
		auto& line = it->second;
		line.tick  = 0;
		if (line.dirty_tick != tick) {
			line.dirty_tick = tick;
			m_mirror_dirty.push_back(it->first);
		}
	}
}

void BufferCache::AddMirrorLine(uint64_t line) {
	if (m_mirror_free_slots.empty()) {
		if (m_mirror_lines.size() < MaxMirrorLines) {
			m_mirror_free_slots.push_back(static_cast<uint32_t>(m_mirror_lines.size()));
		} else {
			std::vector<uint64_t> uses;
			uses.reserve(m_mirror_lines.size());
			for (auto& [address, entry]: m_mirror_lines) {
				if (entry.last_copy_tick != 0 &&
				    m_mirror_slot_read_tick[entry.slot].load(std::memory_order_relaxed) >= entry.last_copy_tick) {
					entry.unread_copies = 0;
					entry.last_use      = ++m_mirror_uses;
				}
				uses.push_back(entry.last_use);
			}
			std::nth_element(uses.begin(), uses.begin() + uses.size() / 2, uses.end());
			const auto oldest = uses[uses.size() / 2];
			for (auto it = m_mirror_lines.begin(); it != m_mirror_lines.end();) {
				if (it->second.last_use <= oldest) {
					InvalidateAheadMirrorLine(it->first);
					m_mirror_free_slots.push_back(it->second.slot);
					it = m_mirror_lines.erase(it);
				} else {
					++it;
				}
			}
		}
	}
	MirrorLine entry;
	entry.slot = m_mirror_free_slots.back();
	m_mirror_free_slots.pop_back();
	m_mirror_slot_read_tick[entry.slot].store(0, std::memory_order_relaxed);
	entry.last_use   = ++m_mirror_uses;
	entry.dirty_tick = m_scheduler.CurrentTick();
	m_mirror_lines.emplace(line, entry);
	m_mirror_dirty.push_back(line);
}

bool BufferCache::TryReadMirroredGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	KYTY_FRAME_STAGE(Readback);
	if (size == 0 || size > MirrorMaxRead || m_device_address_pending ||
	    !GuestGpu::IsGpuThread()) {
		return false;
	}
	ApplyPendingReplayedWrites();
	uint64_t needed  = m_device_address_tick;
	bool     unknown = false;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (InFlightReadbackTick(vaddr, vaddr + size) != 0) {
			return false;
		}
		for (const auto& [address, bytes]: m_pending_writes) {
			if (address < vaddr + size && vaddr < address + bytes) {
				return false;
			}
		}
		if (size <= KnownGpuWriteMaxBytes && size <= UINT64_MAX - vaddr &&
		    m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
			const uint64_t end = vaddr + size;
			std::lock_guard known_lock(m_known_gpu_writes_mutex);
			for (const auto& entry: m_known_gpu_writes) {
				if (vaddr >= entry.address && end <= entry.address + entry.size) {
					std::memcpy(data, entry.bytes.data() + (vaddr - entry.address), size);
					return true;
				}
			}
		}
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
			const auto latest = m_write_ticks.Latest(start, end);
			unknown |= latest == UINT64_MAX;
			needed = std::max(needed, latest);
		});
	}
	if (unknown) {
		return false;
	}
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
	uint64_t   wait  = 0;
	bool       held  = true;
	std::array<uint32_t, MirrorMaxRead / MirrorLineSize + 1> slots {};
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			AddMirrorLine(line);
			held = false;
			continue;
		}
		auto& entry         = it->second;
		entry.last_use      = ++m_mirror_uses;
		entry.unread_copies = 0;
		if (entry.last_copy_tick != 0) {
			m_mirror_slot_read_tick[entry.slot].store(entry.last_copy_tick, std::memory_order_relaxed);
		}
		slots[(line - first) / MirrorLineSize] = entry.slot;
		if (entry.tick == 0 || entry.tick < needed) {
			held = false;
			if (entry.dirty_tick != m_scheduler.CurrentTick()) {
				entry.dirty_tick = m_scheduler.CurrentTick();
				m_mirror_dirty.push_back(line);
			}
		}
		wait = std::max(wait, entry.tick);
	}
	if (!held || wait >= m_scheduler.CurrentTick()) {
		return false;
	}
	m_scheduler.GetMasterSemaphore().Wait(wait);
	m_scheduler.WaitPriorityOperations(needed);
	if (!Libs::LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return false;
	}
	const auto* mapped = m_mirror->Mapped().data();
	std::lock_guard readback_lock(m_readback_state_mutex);
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		while (start < end) {
			const auto line   = Common::AlignDown(start, MirrorLineSize);
			const auto chunk  = std::min(end, line + MirrorLineSize) - start;
			const auto slot   = slots[(line - first) / MirrorLineSize];
			const auto offset = uint64_t {slot} * MirrorLineSize + (start - line);
			m_mirror->Invalidate(offset, chunk);
			std::memcpy(static_cast<uint8_t*>(data) + (start - vaddr), mapped + offset, chunk);
			Libs::LibKernel::Memory::WriteBacking(start, mapped + offset, chunk);
			start += chunk;
		}
	});
	if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
		NoteGpuModifiedChange(vaddr, size, false);
		UnmarkPagesWithoutGpuBytes(vaddr, size);
		const auto page_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto page_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		if (InFlightReadbackTick(page_begin, page_end) == 0) {
			ForgetCurrentGpuLines(vaddr, size);
		}
	}
	if (m_mirror && m_mirror->IsCoherent()) {
		m_ahead_mirror_mapped.store(mapped, std::memory_order_release);
		for (auto line = first; line < last; line += MirrorLineSize) {
			if (m_gpu_modified_ranges.Intersects(line, MirrorLineSize)) {
				const auto it = m_mirror_lines.find(line);
				if (it != m_mirror_lines.end() && it->second.tick != 0) {
					PublishAheadMirrorLine(line, it->second.slot, it->second.tick);
				}
			}
		}
	}
	return true;
}

void BufferCache::UnmarkPagesWithoutGpuBytes(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end; page += TRACKER_PAGE_SIZE) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) &&
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
		    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
			UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
}

void BufferCache::RecordMirrorCopies(CommandBuffer& command) {
	if (m_wait_label_count != 0) {
		const auto oldest = m_scheduler.OldestPriorityTick();
		if (m_wait_label_min_tick < oldest) {
			uint64_t next_min = UINT64_MAX;
			bool     erased   = false;
			for (auto& map: m_wait_labels) {
				for (auto it = map.begin(); it != map.end();) {
					if (it->second.tick < oldest) {
						it = map.erase(it);
						--m_wait_label_count;
						erased = true;
					} else {
						if (it->second.tick < next_min) next_min = it->second.tick;
						++it;
					}
				}
			}
			m_wait_label_min_tick = next_min;
			if (erased) {
				RebuildWaitLabelFilter();
			}
		}
	}
	if (!GuestGpu::IsGpuThread()) {
		return;
	}
	RecordMirrorCopiesImpl(command);
}

void BufferCache::RecordMirrorCopiesImpl(CommandBuffer& command) {
	uint64_t requested_line = 0;
	while (m_ahead_mirror_requests.Pop(requested_line)) {
		if (m_mirror_lines.find(requested_line) == m_mirror_lines.end() && Holds(requested_line, MirrorLineSize)) {
			AddMirrorLine(requested_line);
		}
	}
	if (m_mirror_dirty.empty()) {
		RecordProactiveFeedback();
		return;
	}
	if (!m_mirror) {
		m_mirror = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                    vk::BufferUsageFlagBits::eTransferDst,
		                                    uint64_t {MaxMirrorLines} * MirrorLineSize);
		if (m_mirror->IsCoherent()) {
			m_ahead_mirror_mapped.store(m_mirror->Mapped().data(), std::memory_order_release);
		}
	}
	std::sort(m_mirror_dirty.begin(), m_mirror_dirty.end());
	m_mirror_dirty.erase(std::unique(m_mirror_dirty.begin(), m_mirror_dirty.end()),
	                     m_mirror_dirty.end());
	const auto tick = m_scheduler.CurrentTick();
	std::vector<vk::BufferCopy> copies;
	copies.reserve(m_mirror_dirty.size());
	struct PublishedLine {
		uint64_t line = 0;
		uint32_t slot = 0;
	};
	std::vector<PublishedLine> to_publish;
	const bool publish = m_ahead_mirror_mapped.load(std::memory_order_relaxed) != nullptr;
	if (publish) {
		to_publish.reserve(m_mirror_dirty.size());
	}
	for (const auto line: m_mirror_dirty) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end() || !Holds(line, MirrorLineSize)) {
			continue;
		}
		auto& entry = it->second;
		if (entry.last_copy_tick != 0) {
			const auto read_tick = m_mirror_slot_read_tick[entry.slot].load(std::memory_order_relaxed);
			if (read_tick >= entry.last_copy_tick) {
				entry.unread_copies = 0;
				entry.last_use      = ++m_mirror_uses;
			} else {
				++entry.unread_copies;
				if (entry.unread_copies >= MaxUnreadMirrorCopies) {
					InvalidateAheadMirrorLine(line);
					m_mirror_free_slots.push_back(entry.slot);
					m_mirror_lines.erase(it);
					continue;
				}
			}
		}
		copies.push_back({m_storage->Offset(line), uint64_t {entry.slot} * MirrorLineSize, MirrorLineSize});
		entry.tick           = tick;
		entry.last_copy_tick = tick;
		if (publish) {
			to_publish.push_back({line, entry.slot});
		}
	}
	m_mirror_dirty.clear();
	if (copies.empty()) {
		RecordProactiveFeedback();
		return;
	}
	command.EndRendering();
	const auto native = command.Handle();
	const vk::BufferMemoryBarrier2 mirror_before {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eCopy,
	    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
	    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer              = m_mirror->Handle(),
	    .offset              = 0,
	    .size                = VK_WHOLE_SIZE};
	RecordMirrorDownload(m_graphics, *m_guest_mirror, native, m_mirror->Handle(), copies, &mirror_before);
	for (const auto& item: to_publish) {
		PublishAheadMirrorLine(item.line, item.slot, tick);
	}
	const vk::BufferMemoryBarrier2 mirror_after {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eCopy,
	    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eHost,
	    .dstAccessMask       = vk::AccessFlagBits2::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer              = m_mirror->Handle(),
	    .offset              = 0,
	    .size                = VK_WHOLE_SIZE};
	native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(mirror_after));
	RecordProactiveFeedback();
}

void BufferCache::RecordProactiveFeedback() {
	if (m_hot_replay_pending.exchange(0, std::memory_order_acq_rel) != 0) {
		for (auto& slot: m_hot_replay_slots) {
			const uint64_t page = slot.exchange(0, std::memory_order_acq_rel);
			if (page != 0) {
				PromoteHotReadPage(page);
			}
		}
	}
	if (m_copy_feedback) {
		std::vector<uint64_t> consumed;
		{
			std::lock_guard feedback_lock(m_copy_feedback_mutex);
			if (m_copy_feedback && !m_copy_feedback->consumed_pages.empty()) {
				consumed.swap(m_copy_feedback->consumed_pages);
			}
		}
		for (const auto page: consumed) {
			if (auto it = m_hot_read_pages.find(page); it != m_hot_read_pages.end()) {
				it->second = ProactiveRetireLease;
			}
		}
	}
	if (m_pending_proactive_pages.empty() || m_resources == nullptr || m_storage == nullptr ||
	    m_guest_mirror == nullptr) {
		m_pending_proactive_pages.clear();
		return;
	}
	static constexpr size_t   MaxPagesPerFlush = 64;
	static constexpr uint64_t MaxBytesPerFlush = 128 * 1024;
	std::sort(m_pending_proactive_pages.begin(), m_pending_proactive_pages.end());
	m_pending_proactive_pages.erase(std::unique(m_pending_proactive_pages.begin(), m_pending_proactive_pages.end()),
	                                m_pending_proactive_pages.end());
	std::vector<uint64_t> candidates;
	candidates.swap(m_pending_proactive_pages);
	++m_hot_read_epoch;
	const auto mapping_epoch = m_resources->MappingEpoch();
	std::vector<uint64_t> eligible;
	eligible.reserve(candidates.size());
	for (const auto page: candidates) {
		if (!Holds(page, TRACKER_PAGE_SIZE) ||
		    m_texture_cache.IsRegionRegistered(page, TRACKER_PAGE_SIZE) ||
		    !m_resources->IsMapped(page, TRACKER_PAGE_SIZE)) {
			continue;
		}
		if (auto it = m_hot_read_pages.find(page); it != m_hot_read_pages.end() && it->second == 0) {
			m_hot_read_pages.erase(it);
			continue;
		}
		eligible.push_back(page);
	}
	if (eligible.empty() || m_resources->MappingEpoch() != mapping_epoch) {
		return;
	}
	if (eligible.size() > MaxPagesPerFlush) {
		const auto start = m_proactive_cursor % eligible.size();
		std::rotate(eligible.begin(), eligible.begin() + static_cast<std::ptrdiff_t>(start), eligible.end());
		m_proactive_cursor = (start + MaxPagesPerFlush) % eligible.size();
	}
	struct ProactivePage {
		uint64_t page        = 0;
		size_t   first_range = 0;
		size_t   range_count = 0;
		bool     has_lease   = false;
		bool     auto_retire = false;
	};
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	std::vector<std::pair<uint64_t, uint64_t>> page_ranges;
	std::vector<ProactivePage>                 proactive_pages;
	uint64_t                                   total_bytes = 0;
	size_t                                     page_count  = 0;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		const auto has_pending_gpu_label = [&](uint64_t page) noexcept {
			for (const auto& label: m_pending_gpu_labels) {
				if (label.address < page + TRACKER_PAGE_SIZE && label.address + label.size > page) {
					return true;
				}
			}
			return false;
		};
		for (const auto page: eligible) {
			if (page_count >= MaxPagesPerFlush || total_bytes >= MaxBytesPerFlush) {
				break;
			}
			if (InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) != 0 ||
			    has_pending_gpu_label(page) ||
			    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			page_ranges.clear();
			uint64_t page_bytes = 0;
			bool     complete   = true;
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE, [&](uint64_t first, uint64_t last) {
				const auto bytes = last - first;
				if (bytes == 0 || ((first | bytes) & 3u) != 0 || bytes > TRACKER_PAGE_SIZE ||
				    bytes > CopyFeedback::SlotSize || page_bytes + bytes > MaxBytesPerFlush - total_bytes) {
					complete = false;
					return;
				}
				page_ranges.emplace_back(first, bytes);
				page_bytes += bytes;
			});
			if (page_ranges.empty()) {
				continue;
			}
			const auto first_range = ranges.size();
			ranges.insert(ranges.end(), page_ranges.begin(), page_ranges.end());
			total_bytes += page_bytes;
			++page_count;
			const auto it        = m_hot_read_pages.find(page);
			const bool has_lease = complete && it != m_hot_read_pages.end();
			const bool retire    = has_lease && it->second > 1u && !IndirectWritesPending() && !m_device_address_pending;
			proactive_pages.push_back({page, first_range, page_ranges.size(), has_lease, retire});
		}
	}
	if (ranges.empty() || m_resources->MappingEpoch() != mapping_epoch) {
		return;
	}
	if (!m_copy_feedback) {
		auto created = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		if (!m_copy_feedback) {
			m_copy_feedback = std::move(created);
		}
	}
	auto& master = m_scheduler.GetMasterSemaphore();
	master.Refresh();
	const auto                  completed       = master.KnownGpuTick();
	const auto                  tick            = m_scheduler.CurrentTick();
	const auto                  bda_epoch       = m_device_address_epoch.load(std::memory_order_acquire);
	vk::Buffer                  download_handle = nullptr;
	std::vector<vk::BufferCopy> copies;
	size_t                      allocated       = 0;
	{
		std::lock_guard feedback_lock(m_copy_feedback_mutex);
		auto& feedback = *m_copy_feedback;
		copies.reserve(ranges.size());
		for (const auto& [vaddr, size]: ranges) {
			size_t selected = CopyFeedback::SlotCount;
			for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
				for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
					const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
					const auto& slot = feedback.slots[i];
					if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
						selected = i;
						break;
					}
				}
			}
			if (selected == CopyFeedback::SlotCount) {
				break;
			}
			auto& slot = feedback.slots[selected];
			if (slot.address != 0 && feedback.Erase(slot.address)) {
				feedback.Count(slot, -1);
			}
			InvalidateCopyFeedbackLocked(vaddr, size);
			copies.push_back({m_guest_mirror->Offset(vaddr), selected * CopyFeedback::SlotSize, size});
			slot = {vaddr, size, tick, mapping_epoch, ++feedback.next_generation, bda_epoch};
			if (feedback.Insert(vaddr, selected)) {
				feedback.Count(slot, 1);
			}
			feedback.cursor = (selected + 1) % CopyFeedback::SlotCount;
			++allocated;
		}
		m_copy_feedback_entries.store(feedback.index.size(), std::memory_order_release);
		download_handle = feedback.download.Handle();
	}
	if (copies.empty()) {
		return;
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	RecordMirrorDownload(m_graphics, *m_guest_mirror, native, download_handle, copies);
	command.DeferHostReadBarrier(download_handle, vk::PipelineStageFlagBits::eTransfer,
	                             vk::AccessFlagBits::eTransferWrite);
	std::vector<uint64_t> retire_pages;
	retire_pages.reserve(proactive_pages.size());
	for (const auto& entry: proactive_pages) {
		if (!entry.has_lease || entry.first_range + entry.range_count > allocated) {
			continue;
		}
		if (auto it = m_hot_read_pages.find(entry.page); it != m_hot_read_pages.end() && it->second != 0) {
			--it->second;
		}
		if (entry.auto_retire) {
			retire_pages.push_back(entry.page);
		}
	}
	if (!retire_pages.empty()) {
		(void)m_scheduler.TryDeferHostOperation(
		    [this, pages = std::move(retire_pages), tick, mapping_epoch, bda_epoch] {
			    CompleteProactiveFeedback(pages, tick, mapping_epoch, bda_epoch);
		    },
		    true);
	}
}

void BufferCache::CompleteProactiveFeedback(std::span<const uint64_t> pages, uint64_t tick, uint64_t mapping_epoch,
                                            uint64_t bda_epoch) {
	if (pages.empty() || m_resources == nullptr) {
		return;
	}
	if (m_device_address_epoch.load(std::memory_order_acquire) != bda_epoch || IndirectWritesPending()) {
		return;
	}
	struct ActiveFeedbackGuard {
		std::atomic<uint32_t>& count;
		~ActiveFeedbackGuard() noexcept { count.fetch_sub(1, std::memory_order_release); }
	};
	m_caller_feedback_active.fetch_add(1, std::memory_order_seq_cst);
	const ActiveFeedbackGuard active_feedback {m_caller_feedback_active};
	auto                      mapped_lock = m_resources->TryLockMappedRangesShared();
	if (!mapped_lock.owns_lock()) {
		return;
	}
	struct Part {
		uint64_t address         = 0;
		uint64_t size            = 0;
		uint64_t dst             = 0;
		uint64_t slot_address    = 0;
		uint64_t slot_generation = 0;
		size_t   slot_index      = 0;
	};
	std::vector<std::pair<uint64_t, uint64_t>> retired_ranges;
	std::vector<std::pair<uint64_t, uint64_t>> dirty_ranges;
	std::vector<Part>                          parts;
	std::vector<Part>                          consumed_slots;
	std::array<uint8_t, TRACKER_PAGE_SIZE>     staging {};
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (m_device_address_epoch.load(std::memory_order_acquire) != bda_epoch || IndirectWritesPending()) {
			return;
		}
		const auto has_pending_gpu_label = [&](uint64_t page) noexcept {
			for (const auto& label: m_pending_gpu_labels) {
				if (label.address < page + TRACKER_PAGE_SIZE && label.address + label.size > page) {
					return true;
				}
			}
			return false;
		};
		for (const auto page: pages) {
			const auto* backing = static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(page, TRACKER_PAGE_SIZE));
			if (backing == nullptr ||
			    m_resources->UnmappedSinceLocked(mapping_epoch, page, TRACKER_PAGE_SIZE) ||
			    !m_resources->IsMappedLocked(page, TRACKER_PAGE_SIZE) ||
			    m_texture_cache.MayHoldRegisteredPages(page, TRACKER_PAGE_SIZE) ||
			    HasActiveAheadMirror(page, page + TRACKER_PAGE_SIZE) ||
			    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) != 0 ||
			    has_pending_gpu_label(page)) {
				continue;
			}
			dirty_ranges.clear();
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE, [&](uint64_t first, uint64_t last) {
				dirty_ranges.emplace_back(first, last - first);
			});
			if (dirty_ranges.empty()) {
				continue;
			}
			parts.clear();
			uint64_t total_bytes = 0;
			bool     covered     = true;
			{
				std::lock_guard feedback_lock(m_copy_feedback_mutex);
				if (!m_copy_feedback || m_copy_feedback->index.empty() ||
				    m_device_address_epoch.load(std::memory_order_acquire) != bda_epoch || IndirectWritesPending()) {
					covered = false;
				} else {
					auto& feedback = *m_copy_feedback;
					for (const auto& [address, bytes_in]: dirty_ranges) {
						auto cursor = address;
						while (cursor < address + bytes_in) {
							auto it = feedback.UpperBound(cursor);
							if (it == feedback.index.begin()) {
								covered = false;
								break;
							}
							--it;
							const auto  slot_index = it->second;
							const auto& slot       = feedback.slots[slot_index];
							if (slot.address == 0 || cursor >= slot.address + slot.size || slot.tick > tick ||
							    m_resources->UnmappedSinceLocked(slot.mapping_epoch, slot.address, slot.size) ||
							    slot.bda_epoch != bda_epoch) {
								covered = false;
								break;
							}
							const auto bytes = std::min(address + bytes_in, slot.address + slot.size) - cursor;
							if (total_bytes + bytes > staging.size()) {
								covered = false;
								break;
							}
							const auto offset = slot_index * CopyFeedback::SlotSize + (cursor - slot.address);
							feedback.download.Invalidate(offset, bytes);
							std::memcpy(staging.data() + total_bytes, feedback.download.Mapped().data() + offset,
							            bytes);
							parts.push_back(
							    {cursor, bytes, total_bytes, slot.address, slot.generation, slot_index});
							total_bytes += bytes;
							cursor += bytes;
						}
						if (!covered) {
							break;
						}
					}
				}
			}
			if (!covered || parts.empty()) {
				continue;
			}
			auto* dst_page = const_cast<uint8_t*>(backing);
			for (const auto& part: parts) {
				std::memcpy(dst_page + (part.address - page), staging.data() + part.dst, part.size);
			}
			for (const auto& [address, bytes]: dirty_ranges) {
				if (m_gpu_modified_ranges.Subtract(address, bytes)) {
					NoteGpuModifiedChange(address, bytes, false);
				}
				retired_ranges.emplace_back(address, bytes);
			}
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
				consumed_slots.insert(consumed_slots.end(), parts.begin(), parts.end());
			}
		}
		if (!consumed_slots.empty()) {
			std::lock_guard feedback_lock(m_copy_feedback_mutex);
			if (m_copy_feedback) {
				auto& feedback = *m_copy_feedback;
				for (const auto& part: consumed_slots) {
					auto& slot = feedback.slots[part.slot_index];
					if (slot.address == part.slot_address && slot.generation == part.slot_generation) {
						if (feedback.Erase(slot.address)) {
							feedback.Count(slot, -1);
						}
						slot.address    = 0;
						slot.generation = ++feedback.next_generation;
					}
				}
				m_copy_feedback_entries.store(feedback.index.size(), std::memory_order_release);
			}
		}
	}
	mapped_lock.unlock();
	for (const auto& [address, bytes]: retired_ranges) {
		LibKernel::Memory::NoteEmulatorWrite(address, bytes);
		ForgetColorMetadataChecks(address, bytes);
	}
}

namespace {

constexpr size_t AheadMirrorHash(uint64_t line) noexcept {
	uint64_t h = (line >> 6u) * 0x9e3779b97f4a7c15ull;
	h ^= h >> 30u;
	return static_cast<size_t>(h);
}

}

void BufferCache::PublishAheadMirrorLine(uint64_t line, uint32_t slot, uint64_t copy_tick) noexcept {
	std::lock_guard write_lock(m_ahead_mirror_write_mutex);
	const auto base   = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
	size_t     target = AheadMirrorSlots;
	for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
		const auto idx   = (base + probe) & (AheadMirrorSlots - 1);
		const auto& entry = m_ahead_mirror_table[idx];
		if (entry.copy_tick.load(std::memory_order_relaxed) == 0) {
			if (target == AheadMirrorSlots) target = idx;
			continue;
		}
		if (entry.line.load(std::memory_order_relaxed) == line) {
			target = idx;
			break;
		}
	}
	if (target == AheadMirrorSlots) {
		target = base;
	}
	auto&      entry     = m_ahead_mirror_table[target];
	const bool was_empty = entry.copy_tick.load(std::memory_order_relaxed) == 0;
	const auto seq       = entry.seq.load(std::memory_order_relaxed);
	entry.seq.store(seq + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	entry.line.store(line, std::memory_order_relaxed);
	entry.slot.store(slot, std::memory_order_relaxed);
	entry.copy_tick.store(copy_tick, std::memory_order_relaxed);
	entry.seq.store(seq + 2, std::memory_order_release);
	if (was_empty) {
		m_ahead_mirror_active.fetch_add(1, std::memory_order_relaxed);
	}
}

void BufferCache::InvalidateAheadMirrorLine(uint64_t line) noexcept {
	if (m_ahead_mirror_active.load(std::memory_order_acquire) == 0) return;
	std::lock_guard write_lock(m_ahead_mirror_write_mutex);
	if (m_ahead_mirror_active.load(std::memory_order_relaxed) == 0) return;
	const auto base = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
	for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
		auto& entry = m_ahead_mirror_table[(base + probe) & (AheadMirrorSlots - 1)];
		if (entry.copy_tick.load(std::memory_order_relaxed) == 0 || entry.line.load(std::memory_order_relaxed) != line) {
			continue;
		}
		const auto seq = entry.seq.load(std::memory_order_relaxed);
		entry.seq.store(seq + 1, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		entry.copy_tick.store(0, std::memory_order_relaxed);
		entry.line.store(0, std::memory_order_relaxed);
		entry.seq.store(seq + 2, std::memory_order_release);
		m_ahead_mirror_active.fetch_sub(1, std::memory_order_relaxed);
	}
}

bool BufferCache::HasActiveAheadMirror(uint64_t begin, uint64_t end) const noexcept {
	if (end <= begin || m_ahead_mirror_active.load(std::memory_order_acquire) == 0) return false;
	const auto first = Common::AlignDown(begin, MirrorLineSize);
	const auto last  = Common::AlignUp(end, MirrorLineSize);
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto base = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
		for (size_t probe = 0; probe < AheadMirrorProbes; ++probe) {
			const auto& entry = m_ahead_mirror_table[(base + probe) & (AheadMirrorSlots - 1)];
			const auto  s1    = entry.seq.load(std::memory_order_acquire);
			if ((s1 & 1u) != 0u) return true;
			const auto copy_tick  = entry.copy_tick.load(std::memory_order_relaxed);
			const auto entry_line = entry.line.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (entry.seq.load(std::memory_order_relaxed) != s1) return true;
			if (copy_tick != 0 && entry_line == line) return true;
		}
	}
	return false;
}

void BufferCache::InvalidateAheadMirror(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0 || m_ahead_mirror_active.load(std::memory_order_acquire) == 0) {
		return;
	}
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto end   = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	const auto last  = end > UINT64_MAX - (MirrorLineSize - 1u) ? UINT64_MAX : Common::AlignUp(end, MirrorLineSize);
	if (last <= first) return;
	if (!GuestGpu::IsGpuThread()) {
		const uint64_t span       = last - first;
		const uint64_t line_count = span / MirrorLineSize + (span % MirrorLineSize != 0u ? 1u : 0u);
		if (line_count <= AheadMirrorSlots) {
			for (uint64_t i = 0; i < line_count; ++i) {
				InvalidateAheadMirrorLine(first + i * MirrorLineSize);
			}
			return;
		}
		std::lock_guard write_lock(m_ahead_mirror_write_mutex);
		for (size_t idx = 0; idx < AheadMirrorSlots; ++idx) {
			auto& entry = m_ahead_mirror_table[idx];
			if (entry.copy_tick.load(std::memory_order_relaxed) == 0) continue;
			const auto entry_line = entry.line.load(std::memory_order_relaxed);
			if (entry_line < first || entry_line >= last) continue;
			const auto seq = entry.seq.load(std::memory_order_relaxed);
			entry.seq.store(seq + 1, std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_release);
			entry.copy_tick.store(0, std::memory_order_relaxed);
			entry.line.store(0, std::memory_order_relaxed);
			entry.seq.store(seq + 2, std::memory_order_release);
			m_ahead_mirror_active.fetch_sub(1, std::memory_order_relaxed);
		}
		return;
	}
	if (m_mirror_lines.empty()) {
		return;
	}
	if (last <= m_mirror_lines.begin()->first || first > m_mirror_lines.rbegin()->first) return;
	for (auto it = m_mirror_lines.lower_bound(first); it != m_mirror_lines.end() && it->first < last; ++it) {
		InvalidateAheadMirrorLine(it->first);
	}
}

bool BufferCache::TryReadAheadMirrored(uint64_t vaddr, void* data, uint64_t size) const noexcept {
	if (size == 0 || size > MirrorMaxRead) return false;
	const auto* mapped = m_ahead_mirror_mapped.load(std::memory_order_acquire);
	if (mapped == nullptr) {
		const auto first = Common::AlignDown(vaddr, MirrorLineSize);
		const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
		for (auto line = first; line < last; line += MirrorLineSize) {
			m_ahead_mirror_requests.Push(line);
		}
		return false;
	}
	const auto completed_tick = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	const auto first          = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last           = Common::AlignUp(vaddr + size, MirrorLineSize);
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto base  = AheadMirrorHash(line) & (AheadMirrorSlots - 1);
		bool       found = false;
		for (size_t probe = 0; probe < AheadMirrorProbes; probe++) {
			const auto& entry = m_ahead_mirror_table[(base + probe) & (AheadMirrorSlots - 1)];
			for (uint32_t attempt = 0; attempt < 2; attempt++) {
				const auto s1 = entry.seq.load(std::memory_order_acquire);
				if ((s1 & 1u) != 0) continue;
				const auto entry_line = entry.line.load(std::memory_order_relaxed);
				const auto slot       = entry.slot.load(std::memory_order_relaxed);
				const auto copy_tick  = entry.copy_tick.load(std::memory_order_relaxed);
				std::atomic_thread_fence(std::memory_order_acquire);
				const auto s2 = entry.seq.load(std::memory_order_relaxed);
				if (s1 != s2) continue;
				if (copy_tick != 0 && entry_line == line && copy_tick <= completed_tick) {
					const auto chunk_begin = std::max(vaddr, line);
					const auto chunk_end   = std::min(vaddr + size, line + MirrorLineSize);
					const auto offset      = uint64_t {slot} * MirrorLineSize + (chunk_begin - line);
					std::memcpy(static_cast<uint8_t*>(data) + (chunk_begin - vaddr), mapped + offset,
					            chunk_end - chunk_begin);
					std::atomic_thread_fence(std::memory_order_acquire);
					if (entry.seq.load(std::memory_order_acquire) != s1) {
						return false;
					}
					if (slot < MaxMirrorLines) {
						m_mirror_slot_read_tick[slot].store(copy_tick, std::memory_order_relaxed);
					}
					found = true;
				}
				break;
			}
			if (found) break;
		}
		if (!found) {
			m_ahead_mirror_requests.Push(line);
			return false;
		}
	}
	return true;
}

bool BufferCache::DownloadOnReadbackQueue(std::span<const vk::BufferCopy> copies, uint64_t total_size) {
	KYTY_FRAME_STAGE(Readback);
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	m_readback_count++;
	const auto& buffer         = *m_storage;
	uint64_t needed = m_device_address_tick;
	const auto readback_begin = buffer.GuestAddress(copies.front().srcOffset);
	const auto readback_end   = buffer.GuestAddress(copies.back().srcOffset) + copies.back().size;
	for (const auto& copy: copies) {
		const auto begin = buffer.GuestAddress(copy.srcOffset);
		const auto end   = begin + copy.size;
		for (const auto& [vaddr, size]: m_pending_writes) {
			if (vaddr < end && begin < vaddr + size) {
				return false;
			}
		}
		needed = std::max(needed, m_write_ticks.Latest(begin, end));
	}
	if (needed >= m_scheduler.CurrentTick()) {
		return false;
	}

#if defined(ANYPS5_KYTY)
	const auto submit_from = std::chrono::steady_clock::now();
	bool       submit_reported = false;
	for (uint32_t spins = 0; m_scheduler.SubmittedTick() < needed; ++spins) {
		if (!submit_reported && (spins & 1023u) == 1023u &&
		    std::chrono::steady_clock::now() - submit_from >= std::chrono::seconds(10)) {
			submit_reported = true;
			std::fprintf(stderr,
			             "[kyty] a readback of 0x%" PRIx64 "-0x%" PRIx64 " has waited 10 s for tick %" PRIu64
			             " to be submitted (submitted %" PRIu64 ")\n",
			             readback_begin, readback_end, needed, m_scheduler.SubmittedTick());
		}
		Common::SpinPause();
	}
#else
	while (m_scheduler.SubmittedTick() < needed) {
		Common::SpinPause();
	}
#endif
	auto& device = m_graphics.device;
	if (!m_readback.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		const vk::FenceCreateInfo fence_info {};
		if (MemoryTelemetry::Create(device, pool_info, m_readback.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = m_readback.pool,
		     device.allocateCommandBuffers(&allocate, &m_readback.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &m_readback.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!m_readback.staging || m_readback.staging->Size() < total_size) {
		m_readback.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(total_size, 1024 * 1024), 4 * MiB));
	}
	auto&                       staging = *m_readback.staging;
	const auto command = m_readback.command;
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	const vk::MemoryBarrier2 before {
	    .srcStageMask  = vk::PipelineStageFlagBits2::eTopOfPipe,
	    .srcAccessMask = vk::AccessFlagBits2::eNone,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eCopy,
	    .dstAccessMask = vk::AccessFlagBits2::eTransferRead};
	command.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(before));
	CopyMirror(*m_guest_mirror, command, staging.Handle(), copies, MirrorCopy::Download);
	const vk::BufferMemoryBarrier2 after {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eCopy,
	    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eHost,
	    .dstAccessMask       = vk::AccessFlagBits2::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer              = staging.Handle(),
	    .offset              = 0,
	    .size                = total_size};
	command.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(after));
	(void)command.end();
	if (needed != 0) {
		m_scheduler.GetMasterSemaphore().Wait(needed);
	}
	vk::SubmitInfo submit {};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	{
		std::lock_guard submit_lock(m_readback_queue_mutex);
		if (const auto result = SubmitReadbackQueue(m_graphics.readback_queue, submit, m_readback.fence, needed);
		    result != vk::Result::eSuccess) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkQueueSubmit", "readback", needed);
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
#if defined(ANYPS5_KYTY)
	constexpr auto     SpinLimit = std::chrono::microseconds(100);
	constexpr uint64_t StallNs   = 10'000'000'000ull;
	const auto         spin_from = std::chrono::steady_clock::now();
	bool               completed = false;
	for (uint32_t spins = 0;; ++spins) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			completed = true;
			break;
		}
		if (status != vk::Result::eNotReady) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, status, "vkGetFenceStatus", "readback", needed);
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		if ((spins & 63u) == 63u && std::chrono::steady_clock::now() - spin_from >= SpinLimit) {
			break;
		}
		Common::SpinPause();
	}
	if (!completed) {
		auto result = device.waitForFences(1, &m_readback.fence, VK_TRUE, StallNs);
		if (result == vk::Result::eTimeout) {
			StallSnapshot::StallWatch watch;
			const auto report = [&] {
				auto& master = m_scheduler.GetMasterSemaphore();
				master.Refresh();
				if (needed != 0 && !master.IsFree(needed)) {
					master.ReportStall(needed, watch);
					return;
				}
				static std::atomic_flag reported = ATOMIC_FLAG_INIT;
				if (!reported.test_and_set()) {
					std::fprintf(stderr,
					             "[kyty] a readback copy of 0x%" PRIx64 "-0x%" PRIx64 " on the readback queue has not "
					             "finished in 10 s although the GPU reached its tick %" PRIu64 " (GPU at %" PRIu64
					             "): the readback queue is stuck\n",
					             readback_begin, readback_end, needed, master.KnownGpuTick());
				}
			};
			while (result == vk::Result::eTimeout) {
				report();
				result = device.waitForFences(1, &m_readback.fence, VK_TRUE, StallNs);
			}
		}
		if (result != vk::Result::eSuccess) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, result, "vkWaitForFences", "readback", needed);
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(result).c_str());
		}
	}
#else
	constexpr auto SpinLimit = std::chrono::microseconds(100);
	const auto     spin_from = std::chrono::steady_clock::now();
	bool           completed = false;
	for (uint32_t spins = 0;; ++spins) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			completed = true;
			break;
		}
		if (status != vk::Result::eNotReady) {
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		if ((spins & 63u) == 63u && std::chrono::steady_clock::now() - spin_from >= SpinLimit) {
			break;
		}
		Common::SpinPause();
	}
	if (!completed) {
		if (const auto result = device.waitForFences(1, &m_readback.fence, VK_TRUE, UINT64_MAX);
		    result != vk::Result::eSuccess) {
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(result).c_str());
		}
	}
#endif
	(void)device.resetFences(1, &m_readback.fence);
	m_scheduler.WaitPriorityOperations(needed);
	staging.Invalidate(0, total_size);
	const auto* mapped = staging.Mapped().data();
	for (const auto& copy: copies) {
		Libs::LibKernel::Memory::WriteBacking(buffer.GuestAddress(copy.srcOffset),
		                                      mapped + copy.dstOffset, copy.size);
	}
	m_readback.Finish(m_graphics);
	return true;
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	return m_guest_mirror->AnyOwned(vaddr, size);
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	std::lock_guard lock(m_color_metadata_mutex);
	uint32_t        mask  = m_checked_color_metadata_mask.load(std::memory_order_relaxed);
	bool            added = false;
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
			mask |= 1u << slot;
			added = true;
		}
	}
	if (added) {
		m_checked_color_metadata_mask.store(mask, std::memory_order_release);
		m_color_metadata_mark_epoch.fetch_add(1, std::memory_order_release);
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	const uint32_t valid_keys = keys & ((1u << m_checked_color_metadata.size()) - 1u);
	if (valid_keys == 0u) {
		return true;
	}
	if ((m_checked_color_metadata_mask.load(std::memory_order_acquire) & valid_keys) != valid_keys) {
		return false;
	}
	std::lock_guard lock(m_color_metadata_mutex);
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((valid_keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetCheckedColorMetadataOnly(uint64_t vaddr, uint64_t size) {
	if (m_checked_color_metadata_mask.load(std::memory_order_acquire) == 0u) {
		return;
	}
	std::lock_guard lock(m_color_metadata_mutex);
	const uint32_t  mask = m_checked_color_metadata_mask.load(std::memory_order_relaxed);
	if (mask == 0u) {
		return;
	}
	uint32_t remaining = 0u;
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((mask & (1u << slot)) == 0u) {
			continue;
		}
		m_checked_color_metadata[slot].Subtract(vaddr, size);
		if (!m_checked_color_metadata[slot].Empty()) {
			remaining |= 1u << slot;
		}
	}
	m_checked_color_metadata_mask.store(remaining, std::memory_order_release);
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	ForgetCheckedColorMetadataOnly(vaddr, size);
	m_texture_cache.NoteMetadataWrite(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::IsRegionTrackedGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

void BufferCache::NoteReplayedWrite() {
	g_write_block_stats.replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteReplayedCompletion() {
	g_write_block_stats.replayed_completions.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteReplayedEarly(uint64_t count) {
	g_write_block_stats.replayed_early.fetch_add(count, std::memory_order_relaxed);
}

void BufferCache::ApplyReplayedWrite(uint64_t vaddr, uint64_t size) {
	auto&      stats = g_write_block_stats;
	const auto begin = Common::AlignDown(vaddr, uint64_t {4});
	const auto end   = Common::AlignUp(vaddr + size, uint64_t {4});
	if (size == 0 || end - begin > TRACKER_PAGE_SIZE || !GuestRange {begin, end - begin}.Valid()) {
		return;
	}
	if (!m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
		m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
		stats.replayed_marked.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	std::array<uint8_t, TRACKER_PAGE_SIZE> data;
	const bool noted_after = [&] {
		std::lock_guard readback_lock(m_readback_state_mutex);
		return m_gpu_modified_ranges.Intersects(begin, end - begin);
	}();
	if (!LibKernel::Memory::TryReadBacking(begin, data.data(), end - begin) ||
	    !WriteAroundGpuWrites(begin, data.data(), end - begin, false)) {
		stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
		InvalidateMemory(begin, end - begin, true);
		return;
	}
	stats.replayed_copied.fetch_add(1, std::memory_order_relaxed);
	if (noted_after) stats.replayed_kept.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::ApplyReplayedWritesBatch(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (ranges.empty()) return;
	auto& stats = g_write_block_stats;
	constexpr uint64_t MaxChunkBytes = 64 * 1024;
	auto& payload = m_replay_payload;
	auto& pending = m_replay_pending;
	auto& copies  = m_replay_copies;
	payload.clear();
	pending.clear();
	copies.clear();
	std::array<uint8_t, TRACKER_PAGE_SIZE> data {};

	const auto flush_chunk = [&] {
		if (pending.empty()) return;
		const auto base_offset = StreamUpload(payload.data(), payload.size(), 4);
		copies.clear();
		copies.reserve(pending.size());
		for (const auto& entry: pending) {
			copies.push_back({base_offset + entry.payload_offset, m_storage->Offset(entry.begin), entry.size});
		}
		auto& command = m_scheduler.Current();
		command.EndRendering();
		RecordMirrorUpload(m_graphics, *m_guest_mirror, command.Handle(), GetUtilityBuffer(MemoryUsage::Stream).Handle(), copies);
		uint64_t last_noted_page = UINT64_MAX;
		for (const auto& entry: pending) {
			const auto first_page = Common::AlignDown(entry.begin, TRACKER_PAGE_SIZE);
			const auto last_page  = Common::AlignUp(entry.end, TRACKER_PAGE_SIZE);
			for (uint64_t page = first_page; page < last_page; page += TRACKER_PAGE_SIZE) {
				if (page != last_noted_page) {
					last_noted_page = page;
					NoteGuestReadPages(page, page + TRACKER_PAGE_SIZE);
				}
			}
			NoteWrite(entry.begin, entry.size);
			m_gpu_write_epochs.NoteWrite(entry.begin, entry.size);
		}
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			for (const auto& entry: pending) {
				InvalidatePendingGpuLabelsLocked(entry.begin, entry.size);
				if (m_gpu_modified_ranges.Intersects(entry.begin, entry.size)) {
					stats.replayed_kept.fetch_add(1, std::memory_order_relaxed);
				}
				if (m_inflight_readbacks.empty() || InFlightReadbackTick(entry.begin, entry.end) == 0) {
					if (m_gpu_modified_ranges.Subtract(entry.begin, entry.size)) {
						NoteGpuModifiedChange(entry.begin, entry.size, false);
						UnmarkPagesWithoutGpuBytes(entry.begin, entry.size);
						const auto page_begin = Common::AlignDown(entry.begin, TRACKER_PAGE_SIZE);
						const auto page_end   = Common::AlignUp(entry.end, TRACKER_PAGE_SIZE);
						if (InFlightReadbackTick(page_begin, page_end) == 0) {
							ForgetCurrentGpuLines(entry.begin, entry.size);
						}
					}
				}
			}
		}
		stats.replayed_copied.fetch_add(pending.size(), std::memory_order_relaxed);
		payload.clear();
		pending.clear();
		copies.clear();
	};

	for (const auto& [raw_begin, raw_end]: ranges) {
		if (raw_end <= raw_begin) continue;
		const auto begin = Common::AlignDown(raw_begin, uint64_t {4});
		const auto end   = Common::AlignUp(raw_end, uint64_t {4});
		const auto size  = end - begin;
		if (size > TRACKER_PAGE_SIZE || !GuestRange {begin, size}.Valid()) continue;
		if (!m_memory_tracker.IsRegionGpuModified(begin, size)) {
			m_memory_tracker.MarkRegionAsCpuModified(begin, size);
			stats.replayed_marked.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		Buffer* buffer = Holds(begin, size) ? m_storage.get() : nullptr;
		if (buffer == nullptr && (IsRegionRegistered(begin, size) || HasGpuDirtyBytes(begin, size))) {
			flush_chunk();
			stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
			InvalidateMemory(begin, size, true);
			continue;
		}
		if (buffer == nullptr) {
			stats.replayed_copied.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		if (payload.size() + size > MaxChunkBytes || (!pending.empty() && begin < pending.back().end)) {
			flush_chunk();
		}
		if (!LibKernel::Memory::TryReadBacking(begin, data.data(), size)) {
			flush_chunk();
			stats.replayed_read_back.fetch_add(1, std::memory_order_relaxed);
			InvalidateMemory(begin, size, true);
			continue;
		}
		const auto payload_offset = payload.size();
		payload.insert(payload.end(), data.data(), data.data() + size);
		pending.push_back({begin, end, payload_offset, size});
	}
	flush_chunk();
}

bool BufferCache::WriteAroundGpuWrites(uint64_t vaddr, const void* data, uint64_t size, bool write_backing) {
	constexpr uint64_t MaxBytes = 4096;
	if (size == 0 || size > MaxBytes || (vaddr & 3u) != 0 || (size & 3u) != 0 ||
	    !GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	const auto held = Holds(vaddr, size);
	if (!held && IsRegionRegistered(vaddr, size)) {
		return false;
	}
	if (!held && HasGpuDirtyBytes(vaddr, size)) {
		return false;
	}
	if (!held) {
		if (write_backing && m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
			InvalidateCopyFeedback(vaddr, size);
		}
		if (write_backing && !Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
			return false;
		}
		return true;
	}
	auto&      stream = GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = StreamUpload(data, size, 4);
	if (!m_memory_tracker.IsRegionGpuModified(vaddr, size) || !Holds(vaddr, size)) {
		return false;
	}
	if (write_backing && m_copy_feedback_entries.load(std::memory_order_acquire) != 0) {
		InvalidateCopyFeedback(vaddr, size);
	}
	bool subtracted = false;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		if (write_backing) {
			const auto*                               src       = static_cast<const uint8_t*>(data);
			uint64_t                                  done      = 0;
			std::array<std::pair<void*, uint64_t>, 2> dsts {};
			size_t                                    dst_count = 0;
			while (done < size && dst_count < dsts.size()) {
				const uint64_t page_rem = TRACKER_PAGE_SIZE - ((vaddr + done) & (TRACKER_PAGE_SIZE - 1u));
				const uint64_t chunk    = std::min(size - done, page_rem);
				const void*    ptr      = LibKernel::Memory::FindBackingPointer(vaddr + done, chunk);
				if (ptr == nullptr) {
					dst_count = 0;
					break;
				}
				dsts[dst_count++] = {const_cast<void*>(ptr), chunk};
				done += chunk;
			}
			if (done != size || dst_count == 0) {
				return false;
			}
			uint64_t off = 0;
			for (size_t i = 0; i < dst_count; ++i) {
				std::memcpy(dsts[i].first, src + off, dsts[i].second);
				off += dsts[i].second;
			}
		}
		InvalidatePendingGpuLabelsLocked(vaddr, size);
		if (m_inflight_readbacks.empty() || InFlightReadbackTick(vaddr, vaddr + size) == 0) {
			if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
				NoteGpuModifiedChange(vaddr, size, false);
				subtracted = true;
			}
		}
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	std::array<vk::BufferCopy, 2> copies;
	size_t                        count = 0;
	for (uint64_t done = 0; done < size;) {
		const auto bytes = m_guest_mirror->ContiguousSize(vaddr + done, size - done);
		if (bytes == 0 || count == copies.size()) EXIT("BufferCache: invalid mirror write range\n");
		copies[count++] = vk::BufferCopy {offset + done, m_guest_mirror->Offset(vaddr + done), bytes};
		done += bytes;
	}
	RecordMirrorUpload(m_graphics, *m_guest_mirror, command.Handle(), stream.Handle(), std::span(copies).first(count));
	NoteWrite(vaddr, size);
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	if (write_backing) {
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
	}
	if (subtracted) {
		std::lock_guard readback_lock(m_readback_state_mutex);
		UnmarkPagesWithoutGpuBytes(vaddr, size);
		const auto page_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto page_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		if (InFlightReadbackTick(page_begin, page_end) == 0) {
			ForgetCurrentGpuLines(vaddr, size);
		}
	}
	return true;
}

void BufferCache::PublishInFlightReadbacksLocked() noexcept {
	const auto seq = m_inflight_snapshot_seq.load(std::memory_order_relaxed);
	m_inflight_snapshot_seq.store(seq + 1, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_acq_rel);
	if (m_inflight_readbacks.empty()) {
		m_inflight_min.store(UINT64_MAX, std::memory_order_relaxed);
		m_inflight_max.store(0, std::memory_order_relaxed);
		m_inflight_count.store(0, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		m_inflight_snapshot_seq.store(seq + 2, std::memory_order_release);
		m_has_inflight_readbacks.store(false, std::memory_order_release);
		return;
	}
	uint64_t min_begin = UINT64_MAX;
	uint64_t max_end   = 0;
	const auto count   = m_inflight_readbacks.size();
	for (size_t i = 0; i < count; ++i) {
		const auto& rb = m_inflight_readbacks[i];
		min_begin      = std::min(min_begin, rb.begin);
		max_end        = std::max(max_end, rb.end);
		if (i < InFlightSnapshotCap) {
			m_inflight_spans[i].begin.store(rb.begin, std::memory_order_relaxed);
			m_inflight_spans[i].end.store(rb.end, std::memory_order_relaxed);
		}
	}
	m_inflight_min.store(min_begin, std::memory_order_relaxed);
	m_inflight_max.store(max_end, std::memory_order_relaxed);
	m_inflight_count.store(static_cast<uint32_t>(std::min<size_t>(count, InFlightSnapshotCap + 1)),
	                       std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	m_inflight_snapshot_seq.store(seq + 2, std::memory_order_release);
	m_has_inflight_readbacks.store(true, std::memory_order_release);
}

bool BufferCache::NoInFlightReadbacksOverlap(uint64_t vaddr, uint64_t size) const noexcept {
	if (!m_has_inflight_readbacks.load(std::memory_order_acquire)) {
		return true;
	}
	const auto seq = m_inflight_snapshot_seq.load(std::memory_order_acquire);
	if ((seq & 1u) != 0u) {
		return false;
	}
	const auto end       = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	const auto count     = m_inflight_count.load(std::memory_order_relaxed);
	const auto min_begin = m_inflight_min.load(std::memory_order_relaxed);
	const auto max_end   = m_inflight_max.load(std::memory_order_relaxed);
	bool       clean     = false;
	if (count == 0 || end <= min_begin || vaddr >= max_end) {
		clean = true;
	} else if (count <= InFlightSnapshotCap) {
		clean = true;
		for (uint32_t i = 0; i < count; ++i) {
			const auto begin_i = m_inflight_spans[i].begin.load(std::memory_order_relaxed);
			const auto end_i   = m_inflight_spans[i].end.load(std::memory_order_relaxed);
			if (begin_i < end && vaddr < end_i) {
				clean = false;
				break;
			}
		}
	}
	if (!clean) {
		return false;
	}
	std::atomic_thread_fence(std::memory_order_acquire);
	return m_inflight_snapshot_seq.load(std::memory_order_acquire) == seq;
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return HasTrackedGpuDirtyBytes(vaddr, size);
}

void BufferCache::CollectNonGpuDirtySubranges(uint64_t vaddr, uint64_t size,
                                              std::vector<std::pair<uint64_t, uint64_t>>& out) {
	if (size == 0) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	if (NoInFlightReadbacksOverlap(vaddr, end - vaddr) && NoGpuBytesNow(vaddr, end - vaddr)) {
		out.emplace_back(vaddr, end - vaddr);
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> blocked;
	{
		std::lock_guard readback_lock(m_readback_state_mutex);
		m_gpu_modified_ranges.ForEachInRange(vaddr, end - vaddr, [&](uint64_t start, uint64_t finish) {
			const auto lo = std::max(vaddr, start);
			const auto hi = std::min(end, finish);
			if (lo < hi) {
				blocked.emplace_back(lo, hi);
			}
		});
		for (const auto& readback: m_inflight_readbacks) {
			const auto lo = std::max(vaddr, readback.begin);
			const auto hi = std::min(end, readback.end);
			if (lo < hi) {
				blocked.emplace_back(lo, hi);
			}
		}
	}
	if (blocked.empty()) {
		out.emplace_back(vaddr, end - vaddr);
		return;
	}
	std::sort(blocked.begin(), blocked.end());
	uint64_t cursor = vaddr;
	for (const auto& [lo, hi]: blocked) {
		if (lo > cursor) {
			out.emplace_back(cursor, lo - cursor);
		}
		cursor = std::max(cursor, hi);
	}
	if (cursor < end) {
		out.emplace_back(cursor, end - cursor);
	}
}

bool BufferCache::HasTrackedGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return false;
	}
	if (NoInFlightReadbacksOverlap(vaddr, size) && NoGpuBytesNow(vaddr, size)) {
		return false;
	}
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr / PageSize;
	std::lock_guard readback_lock(m_readback_state_mutex);
	if (!m_inflight_readbacks.empty() && size != 0 &&
	    InFlightReadbackTick(vaddr, vaddr + size) != 0) {
		return true;
	}
	if (size == 0 || (vaddr + size - 1) / PageSize != page) {
		return m_gpu_modified_ranges.Intersects(vaddr, size);
	}
	auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
	if (mask.page != page) {
		mask.page = page;
		mask.bits.fill(0);
		const auto base = page * PageSize;
		m_gpu_modified_ranges.ForEachInRange(base, PageSize, [&](uint64_t start, uint64_t end) {
			const auto low  = std::max(start, base) - base;
			const auto high = std::min(end, base + PageSize) - base - 1;
			for (auto word = low / 64; word <= high / 64; word++) {
				const auto from = word == low / 64 ? low % 64 : 0;
				const auto to   = word == high / 64 ? high % 64 : 63;
				mask.bits[word] |= (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			}
		});
	}
	const auto first = vaddr % PageSize;
	const auto last  = first + size - 1;
	for (auto word = first / 64; word <= last / 64; word++) {
		const auto low  = word == first / 64 ? first % 64 : 0;
		const auto high = word == last / 64 ? last % 64 : 63;
		const auto bits = (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
		if ((mask.bits[word] & bits) != 0) {
			return true;
		}
	}
	return false;
}

namespace {

constexpr uint64_t GpuLinePageBits            = 12;
constexpr uint64_t GpuLineBits                = 6;
constexpr uint64_t GpuLineMaxPages            = uint64_t {1} << 16u;
constexpr uint64_t GpuLineRangeThresholdPages = uint64_t {1} << 10u;
constexpr uint64_t GpuLineMemoPages           = 256;
constexpr uint64_t GpuLineChunk               = 512;

uint64_t GpuLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base  = page << GpuLinePageBits;
	const auto low   = (std::max(vaddr, base) - base) >> GpuLineBits;
	const auto high  = (std::min(vaddr + size, base + (uint64_t {1} << GpuLinePageBits)) - base - 1) >> GpuLineBits;
	return (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
}

uint64_t GpuFullLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base           = page << GpuLinePageBits;
	const auto page_end       = base + (uint64_t {1} << GpuLinePageBits);
	const auto clamped_begin  = std::max(vaddr, base) - base;
	const auto clamped_end    = std::min(vaddr + size, page_end) - base;
	const auto first_full     = (clamped_begin + 63u) >> GpuLineBits;
	const auto last_full_excl = clamped_end >> GpuLineBits;
	if (first_full >= last_full_excl) {
		return 0;
	}
	return (~uint64_t {0} >> (64u - last_full_excl)) & (~uint64_t {0} << first_full);
}

template <typename Fn>
void ForEachGpuDwordMask(uint64_t page, uint64_t vaddr, uint64_t size, Fn&& fn) {
	const auto base          = page << GpuLinePageBits;
	const auto page_end      = base + (uint64_t {1} << GpuLinePageBits);
	const auto clamped_begin = std::max(vaddr, base) - base;
	const auto clamped_end   = std::min(vaddr + size, page_end) - base;
	if (clamped_begin >= clamped_end) {
		return;
	}
	const auto first_dw = clamped_begin >> 2u;
	const auto last_dw  = (clamped_end - 1u) >> 2u;
	for (auto word = first_dw / 64u; word <= last_dw / 64u; word++) {
		const auto lo   = word == first_dw / 64u ? (first_dw & 63u) : 0u;
		const auto hi   = word == last_dw / 64u ? (last_dw & 63u) : 63u;
		const auto mask = (~uint64_t {0} >> (63u - hi)) & (~uint64_t {0} << lo);
		fn(static_cast<size_t>(word), mask);
	}
}

size_t GpuLineHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u);
}

size_t GpuDwordHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 48u) & ~(size_t {8} - 1u);
}

size_t PageWriteTickHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 52u);
}

}

BufferCache::GpuDwordSlot* BufferCache::FindGpuDwordSlot(uint64_t page) noexcept {
	const auto key  = page + 1;
	const auto base = GpuDwordHash(page);
	for (size_t way = 0; way < GpuDwordWays; way++) {
		auto& slot = m_gpu_dword_slots[base + way];
		if (slot.page.load(std::memory_order_relaxed) == key) {
			return &slot;
		}
	}
	return nullptr;
}

void BufferCache::ReleaseGpuDwordSlot(GpuDwordSlot& slot) noexcept {
	const auto seq = slot.seq.load(std::memory_order_relaxed);
	slot.seq.store(seq + 1, std::memory_order_release);
	slot.page.store(0, std::memory_order_release);
	for (auto& word: slot.dwords) {
		word.store(0, std::memory_order_release);
	}
	slot.seq.store(seq + 2, std::memory_order_release);
}

BufferCache::GpuDwordSlot* BufferCache::FindOrCreateGpuDwordSlot(uint64_t page) noexcept {
	const auto    key       = page + 1;
	const auto    base      = GpuDwordHash(page);
	GpuDwordSlot* free_slot = nullptr;
	for (size_t way = 0; way < GpuDwordWays; way++) {
		auto&      slot    = m_gpu_dword_slots[base + way];
		const auto current = slot.page.load(std::memory_order_relaxed);
		if (current == key) {
			return &slot;
		}
		if (current == 0 && free_slot == nullptr) {
			free_slot = &slot;
		}
	}
	if (free_slot == nullptr) {
		return nullptr;
	}
	const auto seq = free_slot->seq.load(std::memory_order_relaxed);
	free_slot->seq.store(seq + 1, std::memory_order_release);
	for (auto& word: free_slot->dwords) {
		word.store(0, std::memory_order_release);
	}
	free_slot->page.store(key, std::memory_order_release);
	free_slot->seq.store(seq + 2, std::memory_order_release);
	return free_slot;
}

bool BufferCache::CompactCurrentGpuLinesLocked() noexcept {
	if (m_gpu_line_last_compact_live >= GpuLineSlots * 3u / 4u &&
	    m_gpu_line_cleared_since_compact < GpuLineSlots / 16u) {
		return false;
	}
	struct LiveEntry {
		uint64_t page;
		uint64_t current;
		uint64_t full_lines;
	};
	size_t live_count = 0;
	for (size_t i = 0; i < GpuLineSlots; i++) {
		const auto& slot = m_gpu_line_slots[i];
		if (slot.page.load(std::memory_order_relaxed) != 0 && slot.current.load(std::memory_order_relaxed) != 0) {
			live_count++;
		}
	}
	std::unique_ptr<LiveEntry[]> live;
	if (live_count != 0) {
		live.reset(new (std::nothrow) LiveEntry[live_count]);
		if (!live) {
			return false;
		}
		size_t out = 0;
		for (size_t i = 0; i < GpuLineSlots; i++) {
			const auto& slot    = m_gpu_line_slots[i];
			const auto  key     = slot.page.load(std::memory_order_relaxed);
			const auto  current = slot.current.load(std::memory_order_relaxed);
			if (key != 0 && current != 0 && out < live_count) {
				live[out++] = {key - 1, current, slot.full_lines.load(std::memory_order_relaxed)};
			}
		}
		live_count = out;
	}
	m_gpu_line_ever_overflow.store(true, std::memory_order_release);
	g_readback_stats.ever_line_overflow.store(true, std::memory_order_relaxed);
	m_gpu_line_gen.fetch_add(1, std::memory_order_acq_rel);
	std::atomic_thread_fence(std::memory_order_acq_rel);
	for (size_t i = 0; i < GpuLineSlots; i++) {
		auto& slot = m_gpu_line_slots[i];
		slot.page.store(0, std::memory_order_relaxed);
		slot.current.store(0, std::memory_order_relaxed);
		slot.full_lines.store(0, std::memory_order_relaxed);
		slot.ever.store(0, std::memory_order_relaxed);
	}
	for (auto& range: m_gpu_line_memo) {
		range.end.store(0, std::memory_order_relaxed);
	}
	bool all_fit = true;
	for (size_t i = 0; i < live_count; i++) {
		const auto& entry  = live[i];
		const auto  key    = entry.page + 1;
		bool        placed = false;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			auto& slot = m_gpu_line_slots[(GpuLineHash(entry.page) + probe) % GpuLineSlots];
			if (slot.page.load(std::memory_order_relaxed) == 0) {
				slot.page.store(key, std::memory_order_relaxed);
				slot.full_lines.store(entry.full_lines, std::memory_order_relaxed);
				slot.current.store(entry.current, std::memory_order_relaxed);
				placed = true;
				break;
			}
		}
		if (!placed) {
			all_fit = false;
			break;
		}
	}
	m_gpu_line_last_compact_live     = live_count;
	m_gpu_line_cleared_since_compact = 0;
	g_readback_stats.line_compact_live.store(live_count, std::memory_order_relaxed);
	g_readback_stats.line_compactions.fetch_add(1, std::memory_order_relaxed);
	if (!all_fit) {
		m_gpu_line_current_overflow.store(true, std::memory_order_release);
		g_readback_stats.line_overflow_reason.store(2, std::memory_order_relaxed);
		g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
	}
	std::atomic_thread_fence(std::memory_order_release);
	m_gpu_line_gen.fetch_add(1, std::memory_order_release);
	return all_fit;
}

bool BufferCache::InsertCurrentGpuLineRangeLocked(uint64_t vaddr, uint64_t end) noexcept {
	const size_t limit = m_gpu_line_current_range_limit.load(std::memory_order_relaxed);
	if (limit == 0) {
		m_gpu_line_gen.fetch_add(1, std::memory_order_acq_rel);
		std::atomic_thread_fence(std::memory_order_acq_rel);
		m_gpu_line_current_ranges[0].begin.store(vaddr, std::memory_order_relaxed);
		m_gpu_line_current_ranges[0].end.store(end, std::memory_order_relaxed);
		m_gpu_line_current_min.store(vaddr, std::memory_order_relaxed);
		m_gpu_line_current_max.store(end, std::memory_order_relaxed);
		m_gpu_line_current_range_limit.store(1, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		m_gpu_line_gen.fetch_add(1, std::memory_order_release);
		return true;
	}
	for (size_t i = 0; i < limit; i++) {
		const auto& range = m_gpu_line_current_ranges[i];
		const auto  re    = range.end.load(std::memory_order_relaxed);
		if (re != 0 && range.begin.load(std::memory_order_relaxed) <= vaddr && end <= re) {
			return true;
		}
	}
	const auto widen_bounds = [&]() noexcept {
		if (vaddr < m_gpu_line_current_min.load(std::memory_order_relaxed)) {
			m_gpu_line_current_min.store(vaddr, std::memory_order_release);
		}
		if (end > m_gpu_line_current_max.load(std::memory_order_relaxed)) {
			m_gpu_line_current_max.store(end, std::memory_order_release);
		}
	};
	for (size_t i = 0; i < limit; i++) {
		auto& range = m_gpu_line_current_ranges[i];
		if (range.end.load(std::memory_order_relaxed) == 0) {
			widen_bounds();
			range.begin.store(vaddr, std::memory_order_release);
			range.end.store(end, std::memory_order_release);
			return true;
		}
	}
	if (limit < GpuLineRanges) {
		widen_bounds();
		auto& range = m_gpu_line_current_ranges[limit];
		range.begin.store(vaddr, std::memory_order_release);
		range.end.store(end, std::memory_order_release);
		m_gpu_line_current_range_limit.store(static_cast<uint32_t>(limit + 1), std::memory_order_release);
		return true;
	}
	GpuLineRange* freed = nullptr;
	for (auto& range: m_gpu_line_current_ranges) {
		const auto rb = range.begin.load(std::memory_order_relaxed);
		const auto re = range.end.load(std::memory_order_relaxed);
		if (re != 0 && !m_gpu_modified_ranges.Intersects(rb, re - rb) &&
		    (m_inflight_readbacks.empty() || InFlightReadbackTick(rb, re) == 0)) {
			range.end.store(0, std::memory_order_release);
			if (freed == nullptr) {
				freed = &range;
			}
		}
	}
	if (freed != nullptr) {
		m_gpu_line_gen.fetch_add(1, std::memory_order_acq_rel);
		std::atomic_thread_fence(std::memory_order_acq_rel);
		freed->begin.store(vaddr, std::memory_order_relaxed);
		freed->end.store(end, std::memory_order_relaxed);
		uint64_t new_min   = UINT64_MAX;
		uint64_t new_max   = 0;
		size_t   new_limit = 0;
		for (size_t i = 0; i < GpuLineRanges; i++) {
			const auto re = m_gpu_line_current_ranges[i].end.load(std::memory_order_relaxed);
			if (re != 0) {
				const auto rb = m_gpu_line_current_ranges[i].begin.load(std::memory_order_relaxed);
				new_min       = std::min(new_min, rb);
				new_max       = std::max(new_max, re);
				new_limit     = i + 1;
			}
		}
		m_gpu_line_current_min.store(new_min, std::memory_order_relaxed);
		m_gpu_line_current_max.store(new_max, std::memory_order_relaxed);
		m_gpu_line_current_range_limit.store(static_cast<uint32_t>(new_limit), std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		m_gpu_line_gen.fetch_add(1, std::memory_order_release);
		return true;
	}
	std::array<std::pair<uint64_t, uint64_t>, GpuLineRanges + 1> spans {};
	size_t                                                         count = 0;
	for (const auto& range: m_gpu_line_current_ranges) {
		const auto re = range.end.load(std::memory_order_relaxed);
		if (re != 0) {
			spans[count++] = {range.begin.load(std::memory_order_relaxed), re};
		}
	}
	spans[count++] = {vaddr, end};
	std::sort(spans.begin(), spans.begin() + static_cast<ptrdiff_t>(count));
	size_t merged = 0;
	for (size_t i = 0; i < count; i++) {
		if (merged > 0 && spans[i].first <= spans[merged - 1].second) {
			spans[merged - 1].second = std::max(spans[merged - 1].second, spans[i].second);
		} else {
			spans[merged++] = spans[i];
		}
	}
	if (merged > GpuLineRanges) {
		return false;
	}
	m_gpu_line_gen.fetch_add(1, std::memory_order_acq_rel);
	std::atomic_thread_fence(std::memory_order_acq_rel);
	for (size_t i = 0; i < merged; i++) {
		m_gpu_line_current_ranges[i].begin.store(spans[i].first, std::memory_order_relaxed);
		m_gpu_line_current_ranges[i].end.store(spans[i].second, std::memory_order_relaxed);
	}
	for (size_t i = merged; i < GpuLineRanges; i++) {
		m_gpu_line_current_ranges[i].end.store(0, std::memory_order_relaxed);
	}
	m_gpu_line_current_min.store(merged > 0 ? spans[0].first : UINT64_MAX, std::memory_order_relaxed);
	m_gpu_line_current_max.store(merged > 0 ? spans[merged - 1].second : 0, std::memory_order_relaxed);
	m_gpu_line_current_range_limit.store(static_cast<uint32_t>(merged), std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	m_gpu_line_gen.fetch_add(1, std::memory_order_release);
	return true;
}

bool BufferCache::NoteGpuLinePages(uint64_t vaddr, uint64_t size, bool mark_ever, bool set_overflow) noexcept {
	if (size == 0) {
		return true;
	}
	if (m_gpu_line_current_overflow.load(std::memory_order_relaxed)) {
		return false;
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	bool compacted = false;
	for (auto page = first; page <= last; page++) {
		const auto   line_mask    = GpuLineMask(page, vaddr, size);
		auto         full_mask    = GpuFullLineMask(page, vaddr, size);
		const auto   partial_mask = line_mask & ~full_mask;
		const auto   key          = page + 1;
		GpuLineSlot* target       = nullptr;
		const auto   find_slot    = [&]() -> GpuLineSlot* {
			for (size_t probe = 0; probe < GpuLineProbes; probe++) {
				auto&    slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
				uint64_t current = slot.page.load(std::memory_order_acquire);
				if (current == 0 && slot.page.compare_exchange_strong(current, key, std::memory_order_acq_rel)) {
					current = key;
				}
				if (current == key) {
					return &slot;
				}
			}
			return nullptr;
		};
		target = find_slot();
		if (target == nullptr && !compacted) {
			compacted = true;
			if (CompactCurrentGpuLinesLocked()) {
				target = find_slot();
			}
		}
		if (target == nullptr) {
			if (set_overflow) {
				m_gpu_line_current_overflow.store(true, std::memory_order_release);
				uint32_t expected = 0;
				g_readback_stats.line_overflow_reason.compare_exchange_strong(expected, 1, std::memory_order_relaxed);
				g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			}
			return false;
		}
		GpuDwordSlot* dw_slot = partial_mask != 0 ? FindOrCreateGpuDwordSlot(page) : FindGpuDwordSlot(page);
		if (dw_slot != nullptr) {
			ForEachGpuDwordMask(page, vaddr, size, [&](size_t word, uint64_t mask) {
				dw_slot->dwords[word].fetch_or(mask, std::memory_order_release);
			});
		} else if (partial_mask != 0) {
			full_mask |= partial_mask;
		}
		if (full_mask != 0) {
			target->full_lines.fetch_or(full_mask, std::memory_order_release);
		}
		if (mark_ever && !m_gpu_line_ever_overflow.load(std::memory_order_relaxed)) {
			target->ever.fetch_or(line_mask, std::memory_order_release);
		}
		target->current.fetch_or(line_mask, std::memory_order_release);
	}
	return true;
}

bool BufferCache::TryNoteCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	return NoteGpuLinePages(vaddr, size, false, false);
}

void BufferCache::ApplyKeptGpuLinePage(GpuLineSlot& slot, uint64_t page, uint64_t kept_lines,
                                       uint64_t kept_full) noexcept {
	if (kept_lines == 0) {
		if (slot.current.exchange(0, std::memory_order_release) != 0) {
			m_gpu_line_cleared_since_compact++;
		}
		slot.full_lines.store(0, std::memory_order_release);
		if (auto* dw = FindGpuDwordSlot(page)) {
			ReleaseGpuDwordSlot(*dw);
		}
		return;
	}
	const auto kept_partial = kept_lines & ~kept_full;
	if (kept_partial == 0) {
		slot.full_lines.store(kept_full, std::memory_order_release);
		slot.current.store(kept_lines, std::memory_order_release);
		if (auto* dw = FindGpuDwordSlot(page)) {
			ReleaseGpuDwordSlot(*dw);
		}
		return;
	}
	GpuDwordSlot* dw = FindOrCreateGpuDwordSlot(page);
	if (dw == nullptr) {
		kept_full |= kept_partial;
	}
	if (dw != nullptr) {
		std::array<uint64_t, 16> kept_dwords {};
		const auto               base = page << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, uint64_t {1} << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			ForEachGpuDwordMask(page, from, to - from, [&](size_t word, uint64_t mask) { kept_dwords[word] |= mask; });
		});
		for (size_t word = 0; word < kept_dwords.size(); word++) {
			if (kept_dwords[word] != 0) {
				dw->dwords[word].fetch_or(kept_dwords[word], std::memory_order_release);
			}
		}
		slot.full_lines.store(kept_full, std::memory_order_release);
		for (size_t word = 0; word < kept_dwords.size(); word++) {
			dw->dwords[word].store(kept_dwords[word], std::memory_order_release);
		}
		slot.current.store(kept_lines, std::memory_order_release);
		return;
	}
	slot.full_lines.store(kept_full, std::memory_order_release);
	slot.current.store(kept_lines, std::memory_order_release);
}

void BufferCache::RefreshGpuLineSlot(GpuLineSlot& slot, uint64_t page) noexcept {
	uint64_t   kept_lines = 0;
	uint64_t   kept_full  = 0;
	const auto base       = page << GpuLinePageBits;
	m_gpu_modified_ranges.ForEachInRange(base, uint64_t {1} << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
		kept_lines |= GpuLineMask(page, from, to - from);
		kept_full |= GpuFullLineMask(page, from, to - from);
	});
	ApplyKeptGpuLinePage(slot, page, kept_lines, kept_full);
}

void BufferCache::NoteGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineRangeThresholdPages) {
		const auto end = vaddr + size;
		if (!InsertCurrentGpuLineRangeLocked(vaddr, end)) {
			m_gpu_line_current_overflow.store(true, std::memory_order_release);
			uint32_t expected = 0;
			g_readback_stats.line_overflow_reason.compare_exchange_strong(expected, 3, std::memory_order_relaxed);
			g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
		}
		if (!m_gpu_line_ever_overflow.load(std::memory_order_relaxed)) {
			const size_t ever_count = m_gpu_line_ever_range_count.load(std::memory_order_relaxed);
			bool         kept       = false;
			for (size_t i = 0; i < ever_count; i++) {
				const auto& range = m_gpu_line_ever_ranges[i];
				if (range.begin.load(std::memory_order_relaxed) <= vaddr &&
				    end <= range.end.load(std::memory_order_relaxed)) {
					kept = true;
					break;
				}
			}
			if (!kept && ever_count < GpuLineRanges) {
				auto& range = m_gpu_line_ever_ranges[ever_count];
				range.begin.store(vaddr, std::memory_order_relaxed);
				range.end.store(end, std::memory_order_release);
				if (vaddr < m_gpu_line_ever_min.load(std::memory_order_relaxed)) {
					m_gpu_line_ever_min.store(vaddr, std::memory_order_release);
				}
				if (end > m_gpu_line_ever_max.load(std::memory_order_relaxed)) {
					m_gpu_line_ever_max.store(end, std::memory_order_release);
				}
				m_gpu_line_ever_range_count.store(static_cast<uint32_t>(ever_count + 1), std::memory_order_release);
				kept = true;
			}
			if (!kept) {
				m_gpu_line_ever_overflow.store(true, std::memory_order_release);
				g_readback_stats.ever_line_overflow.store(true, std::memory_order_relaxed);
			}
		}
		return;
	}
	const bool memo = last - first >= GpuLineMemoPages;
	if (memo) {
		for (const auto& range: m_gpu_line_memo) {
			if (range.begin.load(std::memory_order_relaxed) <= vaddr && vaddr + size <= range.end.load(std::memory_order_relaxed)) {
				return;
			}
		}
	}
	if (!NoteGpuLinePages(vaddr, size, true, true)) {
		return;
	}
	if (memo) {
		auto& range = m_gpu_line_memo[m_gpu_line_memo_next++ % GpuLineMemo];
		range.end.store(0, std::memory_order_relaxed);
		range.begin.store(vaddr, std::memory_order_relaxed);
		range.end.store(vaddr + size, std::memory_order_release);
	}
}

void BufferCache::NoteEverGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0 || m_gpu_line_ever_overflow.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard readback_lock(m_readback_state_mutex);
	if (m_gpu_line_ever_overflow.load(std::memory_order_relaxed)) {
		return;
	}
	const auto end   = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineRangeThresholdPages) {
		const size_t ever_count = m_gpu_line_ever_range_count.load(std::memory_order_relaxed);
		bool         kept       = false;
		for (size_t i = 0; i < ever_count; i++) {
			const auto& range = m_gpu_line_ever_ranges[i];
			if (range.begin.load(std::memory_order_relaxed) <= vaddr &&
			    end <= range.end.load(std::memory_order_relaxed)) {
				kept = true;
				break;
			}
		}
		if (!kept && ever_count < GpuLineRanges) {
			auto& range = m_gpu_line_ever_ranges[ever_count];
			range.begin.store(vaddr, std::memory_order_relaxed);
			range.end.store(end, std::memory_order_release);
			if (vaddr < m_gpu_line_ever_min.load(std::memory_order_relaxed)) {
				m_gpu_line_ever_min.store(vaddr, std::memory_order_release);
			}
			if (end > m_gpu_line_ever_max.load(std::memory_order_relaxed)) {
				m_gpu_line_ever_max.store(end, std::memory_order_release);
			}
			m_gpu_line_ever_range_count.store(static_cast<uint32_t>(ever_count + 1), std::memory_order_release);
			kept = true;
		}
		if (!kept) {
			m_gpu_line_ever_overflow.store(true, std::memory_order_release);
			g_readback_stats.ever_line_overflow.store(true, std::memory_order_relaxed);
		}
		return;
	}
	const auto clamped_size = end - vaddr;
	for (auto page = first; page <= last; page++) {
		const auto   line_mask = GpuLineMask(page, vaddr, clamped_size);
		const auto   key       = page + 1;
		GpuLineSlot* target    = nullptr;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			auto&    slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			uint64_t current = slot.page.load(std::memory_order_acquire);
			if (current == 0 && slot.page.compare_exchange_strong(current, key, std::memory_order_acq_rel)) {
				current = key;
			}
			if (current == key) {
				target = &slot;
				break;
			}
		}
		if (target == nullptr) {
			m_gpu_line_ever_overflow.store(true, std::memory_order_release);
			g_readback_stats.ever_line_overflow.store(true, std::memory_order_relaxed);
			return;
		}
		target->ever.fetch_or(line_mask, std::memory_order_release);
	}
}

void BufferCache::ForgetCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	for (auto& range: m_gpu_line_memo) {
		if (vaddr < range.end.load(std::memory_order_relaxed) && range.begin.load(std::memory_order_relaxed) < end) {
			range.end.store(0, std::memory_order_release);
		}
	}
	constexpr uint64_t MaxDemoteDirtyPages = 4096;
	const size_t       range_limit         = m_gpu_line_current_range_limit.load(std::memory_order_relaxed);
	if (range_limit != 0 &&
	    end > m_gpu_line_current_min.load(std::memory_order_relaxed) &&
	    vaddr < m_gpu_line_current_max.load(std::memory_order_relaxed)) {
		for (size_t i = 0; i < range_limit; i++) {
			auto&      range       = m_gpu_line_current_ranges[i];
			const auto range_end   = range.end.load(std::memory_order_relaxed);
			const auto range_begin = range.begin.load(std::memory_order_relaxed);
			if (range_end == 0 || vaddr >= range_end || range_begin >= end) {
				continue;
			}
			if (!m_gpu_modified_ranges.Intersects(range_begin, range_end - range_begin)) {
				range.end.store(0, std::memory_order_release);
				continue;
			}
			uint64_t                                   dirty_pages = 0;
			std::vector<std::pair<uint64_t, uint64_t>> subranges;
			m_gpu_modified_ranges.ForEachInRange(range_begin, range_end - range_begin, [&](uint64_t from, uint64_t to) {
				if (dirty_pages > MaxDemoteDirtyPages) {
					return;
				}
				const auto p0 = from >> GpuLinePageBits;
				const auto p1 = (to - 1) >> GpuLinePageBits;
				dirty_pages += p1 - p0 + 1;
				if (dirty_pages <= MaxDemoteDirtyPages) {
					subranges.emplace_back(from, to);
				}
			});
			if (dirty_pages <= MaxDemoteDirtyPages) {
				bool demoted = true;
				for (const auto& [from, to]: subranges) {
					if (!TryNoteCurrentGpuLines(from, to - from)) {
						demoted = false;
						break;
					}
				}
				if (demoted) {
					range.end.store(0, std::memory_order_release);
				}
			}
		}
		size_t new_limit = range_limit;
		while (new_limit > 0 && m_gpu_line_current_ranges[new_limit - 1].end.load(std::memory_order_relaxed) == 0) {
			new_limit--;
		}
		if (new_limit != range_limit) {
			m_gpu_line_current_range_limit.store(static_cast<uint32_t>(new_limit), std::memory_order_release);
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineSlots) {
		for (size_t i = 0; i < GpuLineSlots; i++) {
			auto&      slot = m_gpu_line_slots[i];
			const auto key  = slot.page.load(std::memory_order_acquire);
			if (key != 0 && key - 1 >= first && key - 1 <= last &&
			    slot.current.load(std::memory_order_relaxed) != 0) {
				RefreshGpuLineSlot(slot, key - 1);
			}
		}
		return;
	}
	std::array<GpuLineSlot*, GpuLineChunk> slots {};
	std::array<uint64_t, GpuLineChunk>     kept {};
	std::array<uint64_t, GpuLineChunk>     kept_full {};
	for (auto chunk = first; chunk <= last; chunk += GpuLineChunk) {
		const auto chunk_last = std::min(last, chunk + GpuLineChunk - 1);
		bool       any        = false;
		for (auto page = chunk; page <= chunk_last; page++) {
			auto&      found = slots[page - chunk];
			const auto key   = page + 1;
			found            = nullptr;
			for (size_t probe = 0; probe < GpuLineProbes; probe++) {
				auto&      slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
				const auto current = slot.page.load(std::memory_order_acquire);
				if (current == key) {
					if (slot.current.load(std::memory_order_relaxed) != 0) {
						found = &slot;
						any   = true;
					}
					break;
				}
				if (current == 0) {
					break;
				}
			}
		}
		if (!any) {
			continue;
		}
		std::fill_n(kept.begin(), chunk_last - chunk + 1, 0);
		std::fill_n(kept_full.begin(), chunk_last - chunk + 1, 0);
		const auto base = chunk << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, (chunk_last - chunk + 1) << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			const auto from_page = std::max(from >> GpuLinePageBits, chunk);
			const auto to_page   = std::min((to - 1) >> GpuLinePageBits, chunk_last);
			for (auto page = from_page; page <= to_page; page++) {
				kept[page - chunk] |= GpuLineMask(page, from, to - from);
				kept_full[page - chunk] |= GpuFullLineMask(page, from, to - from);
			}
		});
		for (auto page = chunk; page <= chunk_last; page++) {
			if (auto* slot = slots[page - chunk]; slot != nullptr) {
				ApplyKeptGpuLinePage(*slot, page, kept[page - chunk], kept_full[page - chunk]);
			}
		}
	}
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	if (m_resources != nullptr) {
		m_resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
	}
	InvalidateAheadMirror(vaddr, size);
	if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
		InvalidateKnownGpuWrites(vaddr, size);
	}
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	ForgetCurrentGpuLines(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
}

void BufferCache::HandOverGpuToCpu(uint64_t cpu_vaddr, uint64_t cpu_size, uint64_t gpu_begin, uint64_t gpu_end) {
	if (m_resources != nullptr && gpu_end > gpu_begin) {
		m_resources->GetUniformBacking().InvalidateMemory(gpu_begin, gpu_end - gpu_begin, true);
	}
	InvalidateAheadMirror(gpu_begin, gpu_end - gpu_begin);
	if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
		InvalidateKnownGpuWrites(gpu_begin, gpu_end - gpu_begin);
	}
	m_memory_tracker.HandOverGpuToCpu(gpu_begin, gpu_end - gpu_begin, cpu_vaddr, cpu_size);
	ForgetCurrentGpuLines(Common::AlignDown(gpu_begin, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(gpu_end, TRACKER_PAGE_SIZE) - Common::AlignDown(gpu_begin, TRACKER_PAGE_SIZE));
}

bool BufferCache::GpuLinesClean(uint64_t vaddr, uint64_t size, bool ever) const noexcept {
	if (size == 0) {
		return false;
	}
	const auto gen = m_gpu_line_gen.load(std::memory_order_acquire);
	if ((gen & 1u) != 0u) {
		return false;
	}
	const auto& overflow = ever ? m_gpu_line_ever_overflow : m_gpu_line_current_overflow;
	if (overflow.load(std::memory_order_acquire)) {
		return false;
	}
	const auto   end   = vaddr + size;
	const size_t limit = (ever ? m_gpu_line_ever_range_count : m_gpu_line_current_range_limit)
	                         .load(std::memory_order_acquire);
	if (limit != 0) {
		const auto min_begin = (ever ? m_gpu_line_ever_min : m_gpu_line_current_min)
		                           .load(std::memory_order_acquire);
		const auto max_end = (ever ? m_gpu_line_ever_max : m_gpu_line_current_max)
		                         .load(std::memory_order_acquire);
		if (end > min_begin && vaddr < max_end) {
			const auto& ranges = ever ? m_gpu_line_ever_ranges : m_gpu_line_current_ranges;
			for (size_t i = 0; i < limit; i++) {
				const auto range_end = ranges[i].end.load(std::memory_order_acquire);
				if (range_end != 0 && vaddr < range_end &&
				    ranges[i].begin.load(std::memory_order_acquire) < end) {
					return false;
				}
			}
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	for (auto page = first; page <= last; page++) {
		const auto key   = page + 1;
		bool       found = false;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			const auto& slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			const auto  current = slot.page.load(std::memory_order_acquire);
			if (current == key) {
				const auto line_mask = GpuLineMask(page, vaddr, size);
				if (ever) {
					if ((slot.ever.load(std::memory_order_acquire) & line_mask) != 0) {
						return false;
					}
					found = true;
					break;
				}
				const auto overlap = slot.current.load(std::memory_order_acquire) & line_mask;
				if (overlap == 0) {
					found = true;
					break;
				}
				if ((slot.full_lines.load(std::memory_order_acquire) & overlap) != 0) {
					return false;
				}
				const auto dw_base  = GpuDwordHash(page);
				bool       dw_clean = false;
				for (size_t way = 0; way < GpuDwordWays; way++) {
					const auto& dw  = m_gpu_dword_slots[dw_base + way];
					const auto  seq = dw.seq.load(std::memory_order_acquire);
					if ((seq & 1u) != 0) {
						return false;
					}
					if (dw.page.load(std::memory_order_acquire) != key) {
						continue;
					}
					bool dirty = false;
					ForEachGpuDwordMask(page, vaddr, size, [&](size_t word, uint64_t mask) {
						if ((dw.dwords[word].load(std::memory_order_acquire) & mask) != 0) {
							dirty = true;
						}
					});
					std::atomic_thread_fence(std::memory_order_acquire);
					if (dirty || dw.seq.load(std::memory_order_acquire) != seq ||
					    (slot.full_lines.load(std::memory_order_acquire) & overlap) != 0) {
						return false;
					}
					dw_clean = true;
					break;
				}
				if (!dw_clean) {
					return false;
				}
				found = true;
				break;
			}
			if (current == 0) {
				found = true;
				break;
			}
		}
		if (!found) {
			return false;
		}
	}
	std::atomic_thread_fence(std::memory_order_acquire);
	return m_gpu_line_gen.load(std::memory_order_acquire) == gen;
}

bool BufferCache::NeverGpuWritten(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, true);
}

bool BufferCache::NoGpuBytesNow(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, false);
}

void BufferCache::NotePageWriteTick(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	constexpr uint64_t MaxPages = 64;
	const auto         tick     = m_scheduler.CurrentTick();
	const auto         first    = vaddr >> GpuLinePageBits;
	const auto         last     = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= MaxPages) {
		if (m_bulk_write_tick.load(std::memory_order_relaxed) != tick) {
			m_bulk_write_tick.store(tick, std::memory_order_release);
		}
		return;
	}
	for (auto page = first; page <= last; ++page) {
		auto& slot = m_page_write_ticks[PageWriteTickHash(page)];
		if (slot.load(std::memory_order_relaxed) != tick) {
			slot.store(tick, std::memory_order_release);
		}
	}
}

void BufferCache::NotePageLabelTick(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto tick  = m_scheduler.CurrentTick();
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	for (auto page = first; page <= last; ++page) {
		auto& slot = m_page_label_ticks[PageWriteTickHash(page)];
		if (slot.load(std::memory_order_relaxed) < tick) {
			slot.store(tick, std::memory_order_release);
		}
	}
}

void BufferCache::NoteDeviceAddressWriteTick() noexcept {
	const auto tick = m_scheduler.CurrentTick();
	if (m_device_address_write_tick.load(std::memory_order_relaxed) != tick) {
		m_device_address_write_tick.store(tick, std::memory_order_release);
	}
}

bool BufferCache::CanRetireReplayPage(uint64_t address) const noexcept {
	const auto submitted = m_scheduler.SubmittedTick();
	if (m_device_address_write_tick.load(std::memory_order_acquire) > submitted ||
	    m_bulk_write_tick.load(std::memory_order_acquire) > submitted) {
		return false;
	}
	const auto page = address >> GpuLinePageBits;
	const auto slot = PageWriteTickHash(page);
	if (m_page_write_ticks[slot].load(std::memory_order_acquire) > submitted) {
		return false;
	}
	const auto label_tick = m_page_label_ticks[slot].load(std::memory_order_acquire);
	if (label_tick != 0 && label_tick > m_scheduler.KnownGpuTick()) {
		return false;
	}
	return true;
}

void BufferCache::RecordKnownGpuWrite(uint64_t address, const void* data, uint64_t size) {
	if (data == nullptr || size == 0 || size > KnownGpuWriteMaxBytes || size > UINT64_MAX - address) {
		return;
	}
	const uint64_t end = address + size;
	std::lock_guard lock(m_known_gpu_writes_mutex);
	std::erase_if(m_known_gpu_writes, [address, end](const KnownGpuWrite& entry) {
		return entry.address < end && address < entry.address + entry.size;
	});
	if (m_known_gpu_writes.size() >= KnownGpuWriteCapacity) {
		m_known_gpu_writes.erase(m_known_gpu_writes.begin());
	}
	KnownGpuWrite entry {};
	entry.address = address;
	entry.size    = static_cast<uint32_t>(size);
	std::memcpy(entry.bytes.data(), data, size);
	m_known_gpu_writes.push_back(entry);
	m_known_gpu_write_count.store(static_cast<uint32_t>(m_known_gpu_writes.size()), std::memory_order_release);
}

void BufferCache::RecordKnownGpuFill(uint64_t address, uint64_t size, uint32_t value) {
	if (size == 0 || size > KnownGpuWriteMaxBytes || (size & 3u) != 0 || size > UINT64_MAX - address) {
		return;
	}
	std::array<uint32_t, KnownGpuWriteMaxBytes / sizeof(uint32_t)> words {};
	const size_t count = static_cast<size_t>(size / sizeof(uint32_t));
	for (size_t i = 0; i < count; ++i) {
		words[i] = value;
	}
	RecordKnownGpuWrite(address, words.data(), size);
}

void BufferCache::InvalidateKnownGpuWrites(uint64_t address, uint64_t size) noexcept {
	if (size == 0 || m_known_gpu_write_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	const uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	std::lock_guard lock(m_known_gpu_writes_mutex);
	if (m_known_gpu_writes.empty()) {
		return;
	}
	std::erase_if(m_known_gpu_writes, [address, end](const KnownGpuWrite& entry) {
		return entry.address < end && address < entry.address + entry.size;
	});
	m_known_gpu_write_count.store(static_cast<uint32_t>(m_known_gpu_writes.size()), std::memory_order_release);
}

void BufferCache::ClearKnownGpuWrites() noexcept {
	std::lock_guard lock(m_known_gpu_writes_mutex);
	m_known_gpu_writes.clear();
	m_known_gpu_write_count.store(0, std::memory_order_release);
}

void BufferCache::NoteGpuModifiedChange(uint64_t vaddr, uint64_t size, bool dirty) {
	constexpr uint64_t PageSize = 4096;
	if (size == 0) {
		return;
	}
	if (!dirty) {
		m_gpu_modified_remove_epoch.fetch_add(1, std::memory_order_release);
	}
	InvalidateAheadMirror(vaddr, size);
	InvalidatePendingGpuLabelsLocked(vaddr, size);
	if (m_known_gpu_write_count.load(std::memory_order_acquire) != 0) {
		InvalidateKnownGpuWrites(vaddr, size);
	}
	if (!dirty && m_trace_writers) {
		m_trace_writers->shader.Subtract(vaddr, size);
		m_trace_writers->immediate.Subtract(vaddr, size);
	}
	if (dirty) {
		NoteGpuLines(vaddr, size);
	}
	const auto first = vaddr / PageSize;
	const auto last  = (vaddr + size - 1) / PageSize;
	const auto apply = [&](DirtyPageMask& mask) {
		const auto base = mask.page * PageSize;
		const auto low  = std::max(vaddr, base) - base;
		const auto high = std::min(vaddr + size, base + PageSize) - base - 1;
		for (auto word = low / 64; word <= high / 64; word++) {
			const auto from = word == low / 64 ? low % 64 : 0;
			const auto to   = word == high / 64 ? high % 64 : 63;
			const auto bits = (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			mask.bits[word] = dirty ? mask.bits[word] | bits : mask.bits[word] & ~bits;
		}
	};
	if (last - first >= m_dirty_masks.size()) {
		for (auto& mask: m_dirty_masks) {
			if (mask.page >= first && mask.page <= last) {
				apply(mask);
			}
		}
		return;
	}
	for (auto page = first; page <= last; page++) {
		auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
		if (mask.page == page) {
			apply(mask);
		}
	}
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

bool BufferCache::DropFreedRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return false;
	ForgetRefaultedBlocks(vaddr, size);
	ForgetCommandBuffers(vaddr, size);
	if (!IsRegionRegistered(vaddr, size)) return false;
	InvalidateMemory(vaddr, size);
	return true;
}

void BufferCache::SubmitGuestMirror(SubmitInfo& submit) {
	const auto wait = m_guest_mirror->Submit();
	if (wait.semaphore) submit.AddGatedWait(wait.semaphore, wait.value, wait.gate, wait.owner);
}

void BufferCache::TickGuestMirror() {
	auto&      mirror = *m_guest_mirror;
	const auto now    = static_cast<uint64_t>(SteadyNs());
	if (m_guest_mirror_line == 0) {
		m_guest_mirror_line   = now;
		m_guest_mirror_frames = Frame();
		return;
	}
	if (now - m_guest_mirror_line < 10'000'000'000) return;
	const auto local      = m_graphics.CanReportMemoryUsage() ? m_graphics.GetLocalMemoryUsage() : LocalMemorySample {};
	const auto seconds    = static_cast<double>(now - m_guest_mirror_line) / 1e9;
	const auto frames     = Frame() - std::exchange(m_guest_mirror_frames, Frame());
	const auto evictions  = std::exchange(m_guest_mirror_evictions, 0);
	const auto stats      = mirror.TakeStats();
	const auto per        = [frames](uint64_t value) { return frames != 0 ? static_cast<double>(value) / static_cast<double>(frames) : 0.0; };
	const auto block      = mirror.BlockSize();
	m_guest_mirror_line   = now;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-mirror] summary of the last {:.1f} s: {} frames; {} blocks of {} KiB bound ({:.1f} MiB, {} chunks of {} MiB) "
	    "in a mirror of {} GiB; {} blocks bound in {} vkQueueBindSparse calls ({:.3f} calls and {:.2f} blocks per frame), {:.2f} "
	    "ms in the calls, {:.1f} ms until they were done (longest {:.2f} ms); {} submissions waited for a bind; {} blocks unbound "
	    "in {} evictions by age; {} chunks in host memory; {} waits for the binder before an eviction; "
	    "{} blocks noted outside the mirror; "
	    "{} reads of unbound blocks; "
	    "{} binds waited for device memory ({:.1f} ms), {} blocks given back early for them, {} blocks left unbound; "
	    "device-local memory {} MiB used for a {} MiB target ({} MiB budget); {} bind requests, {:.3f} ms from the request to the bound block on "
	    "average (longest {:.2f} ms)\n",
	    seconds, frames, stats.bound_blocks, block >> 10u, static_cast<double>(stats.bound_blocks * block) / static_cast<double>(MiB),
	    stats.chunks, std::max(GuestMirror::ChunkBytes, block) / MiB, mirror.Size() / GuestMirror::GiB, stats.blocks, stats.calls,
	    per(stats.calls), per(stats.blocks), static_cast<double>(stats.call_ns) / 1e6, static_cast<double>(stats.done_ns) / 1e6,
	    static_cast<double>(stats.longest_ns) / 1e6, stats.waits, stats.unbound_blocks, evictions, stats.spilled_chunks, stats.settles,
	    mirror.OutsideBlocks(),
	    stats.unbound_reads, stats.starvations, static_cast<double>(stats.starved_ns) / 1e6, stats.early_unbinds, stats.spoiled_blocks,
	    local.usage / MiB, local.target / MiB, local.budget / MiB, stats.requests,
	    stats.requests != 0 ? static_cast<double>(stats.request_ns) / 1e6 / static_cast<double>(stats.requests) : 0.0,
	    static_cast<double>(stats.request_longest_ns) / 1e6));
	if (m_host_view->Enabled()) {
		const auto host                     = m_host_view->Totals();
		const auto holes                    = m_host_view->TakeHoleChecks();
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] {} imports of guest memory ({:.1f} MiB), {} refused; {} unmapped imports kept until the GPU work "
		    "recorded before their unmap was done ({} still kept, {} waits for a dispatch that may store through them); "
		    "{:.1f} MiB "
		    "copied in command order into blocks bound behind a dispatch that stores by device address; {:.1f} MiB of mapped "
		    "memory without an import bound for the dispatches whose reach is not known; {} shader accesses went to guest "
		    "memory through an import ({:.2f} per frame); {} unimported holes checked for populated pages, {} kept "
		    "unchecked, {} of them only by the block counts of their own backing file; {} of {} refreshes found no "
		    "backing file or hole changed since a refresh that checked none\n",
		    host.imports, static_cast<double>(host.bytes) / static_cast<double>(MiB), host.refused, host.retired, host.retiring, host.waits,
		    static_cast<double>(host.ordered) / static_cast<double>(MiB),
		    static_cast<double>(m_unimported_bytes) / static_cast<double>(MiB), m_host_accesses, per(m_host_accesses),
		    holes.checked, holes.kept, holes.kept_by_file, holes.quiet, holes.refreshes));
		m_host_accesses = 0;
		if (!m_host_access_read) {
			if (!m_host_access_download) {
				m_host_access_download = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
				                                                  vk::BufferUsageFlagBits::eTransferDst, 16);
			}
			m_host_access_download->CopyFrom(m_scheduler.Current(), *GetFaultBuffer(), HOST_ACCESS_OFFSET, 0, sizeof(uint32_t));
			m_host_access_read = true;
			m_scheduler.DeferHostOperation([this] {
				m_host_access_download->Invalidate(0, sizeof(uint32_t));
				uint32_t value = 0;
				std::memcpy(&value, m_host_access_download->Mapped().data(), sizeof(value));
				m_host_accesses += static_cast<uint32_t>(value - m_host_access_seen);
				m_host_access_seen = value;
				m_host_access_read = false;
			});
		}
	}
}

void BufferCache::RunGarbageCollector() {
	m_gc_tick++;
	m_host_view->Reap();
	const auto stamp = m_mirror_pacer.StampAt(SteadyNs());
	m_guest_mirror->Age(stamp);
	m_mirror_pacer.Fold(stamp);
	m_reclaim_exhausted         = false;
	m_spoiled_reclaim_exhausted = false;
	TickGuestMirror();
	RelieveGuestMirror();
	if (m_guest_mirror->Starved() == 0) EvictOldBlocks();
}

void BufferCache::PaceGuestMirror() {
	RelieveGuestMirror();
	if (m_guest_mirror->Starved() == 0 && m_mirror_pacer.Due(SteadyNs())) EvictOldBlocks();
}

void BufferCache::RelieveGuestMirror() {
	if (m_guest_mirror->HasSpoiled()) {
		const auto spoiled = m_guest_mirror->TakeSpoiled();
		uint64_t   bytes   = 0;
		for (const auto& [begin, end]: spoiled) bytes += end - begin;
		if (!spoiled.empty()) {
			ForgetBlocks(spoiled);
			m_mirror_given_up += bytes;
			constexpr int64_t SpoiledLogIntervalNs = 2'000'000'000;
			const auto        now                  = SteadyNs();
			if (now - m_last_spoiled_log_ns >= SpoiledLogIntervalNs) {
				m_last_spoiled_log_ns = now;
				::Log::WriteToConsoleAndLog(fmt::format(
				    "[kyty-mirror] {:.1f} MiB of requested blocks in {} ranges could not be backed by device memory (first 0x{:x}); "
				    "the operations recorded meanwhile saw them unbound, they are uploaded again on their next request "
				    "({:.1f} MiB so far)\n",
				    static_cast<double>(bytes) / static_cast<double>(MiB), spoiled.size(), spoiled.front().first,
				    static_cast<double>(m_mirror_given_up) / static_cast<double>(MiB)));
			}
			if (!m_spoiled_reclaim_exhausted) {
				const auto reclaim = std::max<uint64_t>(bytes, GuestMirror::ChunkBytes * 2);
				const auto cold    = GiveBackColdBlocks(reclaim, "spoiled blocks after device-memory exhaustion", true);
				const auto given   = cold + (cold < reclaim
				                                 ? GiveBackBlocks(reclaim - cold, m_mirror_pacer.Recent(),
				                                                  "clean blocks unused since the frame before",
				                                                  "spoiled blocks after device-memory exhaustion", true)
				                                 : 0);
				if (given == 0) {
					m_spoiled_reclaim_exhausted = true;
				}
			}
		}
	}
	const auto starved = m_guest_mirror->Starved();
	if (starved == 0) return;
	const auto now = SteadyNs();
	if (now - m_last_relief_ns < ReliefPeriodNs) return;
	m_last_relief_ns = now;
	const auto cold  = GiveBackColdBlocks(starved, "a bind waiting for device memory", true);
	if (cold < starved) {
		(void)GiveBackBlocks(starved - cold, m_mirror_pacer.Recent(),
		                     "clean blocks unused since the frame before",
		                     "a bind waiting for device memory", true);
	}
}

uint64_t BufferCache::GiveBackColdBlocks(uint64_t bytes, const char* reason, bool allow_host) {
	return GiveBackBlocks(bytes, m_mirror_pacer.Cutoff(m_mirror_pacer.StampAt(SteadyNs())), "cold clean blocks", reason, allow_host);
}

uint64_t BufferCache::GiveBackBlocks(uint64_t bytes, uint32_t cutoff, const char* what, const char* reason, bool allow_host) {
	if (cutoff == 0 || bytes == 0) return 0;
	if (m_tracks_bda_uses && !ProcessUseBuffer(true)) return 0;
	GuestMirror::Runs victims;
	const auto block    = m_guest_mirror->BlockSize();
	const auto now      = SteadyNs();
	const auto is_clean = [this, block](uint64_t address) {
		if (m_memory_tracker.IsRegionGpuModified(address, block)) {
			return false;
		}
		std::lock_guard readback_lock(m_readback_state_mutex);
		return !m_gpu_modified_ranges.Intersects(address, block);
	};
	m_guest_mirror->PickCold(
	    bytes, cutoff, victims,
	    [&](uint64_t address) { return is_clean(address) && !IsRefaultedBlock(address, block, now); }, allow_host);
	if (m_tracks_bda_uses) m_guest_mirror->FilterAgeVictims(victims);
	uint64_t given = 0;
	for (const auto& [begin, end]: victims) given += end - begin;
	if (given < bytes) {
		GuestMirror::Runs fallback;
		m_guest_mirror->PickCold(
		    bytes - given, cutoff, fallback,
		    [&](uint64_t address) { return is_clean(address) && IsRefaultedBlock(address, block, now); }, allow_host);
		if (m_tracks_bda_uses) m_guest_mirror->FilterAgeVictims(fallback);
		for (const auto& [begin, end]: fallback) {
			given += end - begin;
			victims.emplace_back(begin, end);
		}
	}
	if (given == 0) return 0;
	auto&      master    = m_scheduler.GetMasterSemaphore();
	const auto submitted = master.SubmittedTick();
	if (submitted != 0 && !master.IsFree(submitted)) master.Wait(submitted);
	ForgetBlocks(victims);
	m_guest_mirror_evictions++;
	m_mirror_given_back += given;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-mirror] gave back {:.1f} MiB of {} in {} ranges for {} ({:.1f} MiB wanted, {:.1f} MiB given back so far)\n",
	    static_cast<double>(given) / static_cast<double>(MiB), what, victims.size(), reason,
	    static_cast<double>(bytes) / static_cast<double>(MiB), static_cast<double>(m_mirror_given_back) / static_cast<double>(MiB)));
	return given;
}

void BufferCache::AdmitMirrorGrowth(uint64_t vaddr, uint64_t size) {
	if (!m_graphics.CanReportMemoryUsage()) return;
	const bool cumulative = m_admit_fresh_bytes >= GuestMirror::AdmitBytes;
	if (size < GuestMirror::AdmitBytes && !cumulative) return;
	const auto growth = m_guest_mirror->UnrequestedBytes(vaddr, size);
	if (growth < GuestMirror::AdmitBytes && !cumulative) return;
	m_admit_fresh_bytes = 0;
	const auto local    = m_graphics.GetLocalMemoryUsage();
	const auto ceiling  = local.target != 0 ? std::min(local.target, local.budget) : local.budget;
	if (ceiling == 0) return;
	const auto wanted = local.usage + growth + MirrorEviction::Margin;
	if (wanted <= ceiling) return;
	const auto  over   = wanted - ceiling;
	const char* reason = growth < GuestMirror::AdmitBytes ? "cumulative mirror growth" : "a large request";
	uint64_t    cold   = 0;
	uint64_t    given  = 0;
	if (!m_reclaim_exhausted) {
		cold  = GiveBackColdBlocks(over, reason, false);
		given = cold + (cold < over ? GiveBackBlocks(over - cold, m_mirror_pacer.Recent(),
		                                             "clean blocks unused since the frame before", reason, false)
		                            : 0);
		if (given == 0) {
			m_reclaim_exhausted = true;
		}
	}
	constexpr int64_t LogIntervalNs = 5'000'000'000;
	const auto        now           = SteadyNs();
	if (given != 0 || now - m_last_admit_log_ns >= LogIntervalNs) {
		m_last_admit_log_ns = now;
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-mirror] a request of {:.1f} MiB at 0x{:x} would take device memory to {:.1f} MiB, over the {:.1f} MiB target "
		    "({:.1f} MiB budget): {:.1f} MiB of cold blocks and {:.1f} MiB of blocks unused since the frame before given back "
		    "first, {:.1f} MiB still over\n",
		    static_cast<double>(growth) / static_cast<double>(MiB), vaddr, static_cast<double>(wanted) / static_cast<double>(MiB),
		    static_cast<double>(ceiling) / static_cast<double>(MiB), static_cast<double>(local.budget) / static_cast<double>(MiB),
		    static_cast<double>(cold) / static_cast<double>(MiB), static_cast<double>(given - cold) / static_cast<double>(MiB),
		    static_cast<double>(over - std::min(over, given)) / static_cast<double>(MiB)));
	}
}

void BufferCache::EvictOldBlocks() {
	KYTY_FRAME_STAGE(Evict);
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	const auto evict_victims = [this](GuestMirror::Runs& victims) -> uint64_t {
		if (victims.empty()) return 0;
		DrainHostCopies();
		if (m_tracks_bda_uses) {
			if (!ProcessUseBuffer(true)) return 0;
			m_guest_mirror->FilterAgeVictims(victims);
			if (victims.empty()) return 0;
		}
		KeepRefaultedBlocks(victims);
		if (victims.empty()) return 0;
		EvictBlocks(victims, true);
		m_guest_mirror_evictions++;
		return victims.size();
	};
	const auto                   now = SteadyNs();
	GuestMirror::EvictionContext context {};
	(void)m_mirror_pacer.Run(
	    now,
	    [this, &context] {
		    const auto local = m_graphics.GetLocalMemoryUsage();
		    context = {Frame(), local.usage, local.target};
		    return MirrorEviction::Memory {local.usage, local.target, local.taken, m_guest_mirror->HostChunks()};
	    },
	    [this, &context](uint64_t over, uint32_t older_than) -> GuestMirror::Runs& {
		    m_guest_mirror->PickVictims(over, older_than, m_victims, &context);
		    return m_victims;
	    },
	    evict_victims);
	if (!m_mirror_pacer.Pressured() && now - m_last_idle_evict_ns >= MirrorEviction::IdleCheckNs) {
		m_last_idle_evict_ns = now;
		if (m_guest_mirror->BoundBytes() > (uint64_t {128} << 20u)) {
			const auto stamp  = m_mirror_pacer.StampAt(now);
			const auto cutoff = stamp > MirrorEviction::IdleLocalMs ? stamp - MirrorEviction::IdleLocalMs : 0u;
			if (cutoff != 0u) {
				m_guest_mirror->PickIdleLocal(cutoff, MirrorEviction::IdleMaxBytes, m_victims);
				(void)evict_victims(m_victims);
			}
		}
	}
}

void BufferCache::ReleaseWindowBlocks(std::span<const uint64_t> windows) {
	GuestMirror::Runs runs;
	for (const auto address: windows) {
		m_guest_mirror->ForEachRequested(address, GuestMirror::WindowSize,
		    [&](uint64_t begin, uint64_t end) { runs.emplace_back(begin, end); });
	}
	EvictBlocks(runs);
	m_guest_mirror->WaitIdle();
}

void BufferCache::EvictBlocks(const GuestMirror::Runs& runs, bool age_eviction) {
	KYTY_FRAME_STAGE(Evict);
	if (runs.empty()) {
		return;
	}
	for (const auto& [begin, end]: runs) {
		if (m_memory_tracker.IsRegionGpuModified(begin, end - begin)) {
			(void)DownloadMemory<true>(begin, end - begin);
		}
	}
	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	WaitReadbackQueueCopies();
	ForgetBlocks(runs, age_eviction);
}

void BufferCache::ForgetBlocks(const GuestMirror::Runs& runs, bool age_eviction) {
	if (runs.empty()) return;
	for (const auto& [begin, end]: runs) {
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			UnmarkGpuModified(begin, end - begin);
			if (m_gpu_modified_ranges.Subtract(begin, end - begin)) {
				NoteGpuModifiedChange(begin, end - begin, false);
			}
		}
		m_memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
		if (m_record_released) {
			m_released_ranges.Add(begin, end - begin);
		}
		ForgetRefaultedBlocks(begin, end - begin, age_eviction);
		SetResident(begin, end, false);
		NoteBlockRegions(begin, end, false);
	}
	const auto epoch = m_registration_epoch.load(std::memory_order_relaxed) + 1;
	for (const auto& [begin, end]: runs) {
		for (auto region = begin / TRACKER_REGION_SIZE; region * TRACKER_REGION_SIZE < end; ++region) {
			m_region_registrations.Store(region, epoch, std::memory_order_release);
		}
	}
	m_registration_epoch.store(epoch, std::memory_order_release);
	m_guest_mirror->Release(runs);
	for (const auto& [begin, end]: runs) {
		m_gpu_write_epochs.NoteWrite(begin, end - begin);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

BufferCache::LdsAllocation BufferCache::TakeLdsPlace(uint64_t size, bool async_compute) {
	const auto     max_storage = uint64_t {m_graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange};
	const auto     alignment   = std::max<uint64_t>(m_graphics.StorageMinAlignment(), 256u);
	const uint64_t request     = std::max<uint64_t>(size, sizeof(uint32_t));
	const uint64_t aligned     = Common::AlignUp(request, alignment);
	EXIT_IF(aligned == 0 || aligned > max_storage);
	auto&              ring        = async_compute ? m_async_lds_ring : m_lds_ring;
	constexpr uint64_t InitialSize = 16 * MiB;
	const uint64_t     cap_limit   = std::min<uint64_t>(
	    max_storage, m_graphics.IsLowVramDiscreteGpu() ? 32 * MiB : 64 * MiB);
	if (ring.buffer == nullptr || ring.buffer->Size() < aligned) {
		uint64_t next_size = ring.buffer != nullptr ? ring.buffer->Size() * 2 : InitialSize;
		next_size          = std::min<uint64_t>(next_size, cap_limit);
		next_size          = std::max<uint64_t>(next_size, Common::AlignUp(aligned, 4 * MiB));
		next_size          = std::min<uint64_t>(next_size, max_storage);
		EXIT_IF(next_size < aligned);
		if (ring.buffer != nullptr) {
			m_scheduler.DeferOperation([old = std::move(ring.buffer)] {});
		}
		constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
		                       vk::BufferUsageFlagBits::eTransferSrc |
		                       vk::BufferUsageFlagBits::eTransferDst;
		ring.buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, usage,
		                                       next_size);
		ring.offset    = aligned;
		ring.used_full = false;
		return {ring.buffer->Handle(), 0, request, false};
	}
	if (ring.used_full || ring.offset > ring.buffer->Size() - aligned) {
		ring.offset    = aligned;
		ring.used_full = false;
		return {ring.buffer->Handle(), 0, request, true};
	}
	const uint64_t place = ring.offset;
	ring.offset += aligned;
	return {ring.buffer->Handle(), place, request, false};
}

BufferCache::LdsAllocation BufferCache::TakeIndirectLds(uint64_t group_bytes, bool async_compute) {
	const auto max_storage = uint64_t {m_graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange};
	EXIT_IF(group_bytes == 0 || group_bytes > max_storage);
	auto&              ring         = async_compute ? m_async_lds_ring : m_lds_ring;
	constexpr uint64_t IndirectBase = 32 * MiB;
	const uint64_t     desired      = std::min<uint64_t>(max_storage, std::max<uint64_t>(IndirectBase, group_bytes));
	if (ring.buffer == nullptr || ring.buffer->Size() < desired) {
		if (ring.buffer != nullptr) {
			m_scheduler.DeferOperation([old = std::move(ring.buffer)] {});
		}
		constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
		                       vk::BufferUsageFlagBits::eTransferSrc |
		                       vk::BufferUsageFlagBits::eTransferDst;
		ring.buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, usage,
		                                       desired);
		ring.offset    = 0;
		ring.used_full = true;
		return {ring.buffer->Handle(), 0, std::min<uint64_t>(ring.buffer->Size(), max_storage), false};
	}
	const bool wrapped = ring.offset != 0 || ring.used_full;
	ring.offset        = 0;
	ring.used_full     = true;
	return {ring.buffer->Handle(), 0, std::min<uint64_t>(ring.buffer->Size(), max_storage), wrapped};
}

bool BufferCache::ProcessUseBuffer(bool before_eviction) {
	return m_fault_manager.ProcessUseBuffer([this](std::span<const uint64_t> pages) {
		for (const auto page: pages) {
			m_guest_mirror->Use(page, MIRROR_BLOCK_SIZE);
		}
	}, before_eviction);
}

void BufferCache::NoteGpuWrites(uint64_t vaddr, uint64_t size, HeapWriteSource writer) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid GPU write range\n");
	}
	if (m_resources != nullptr && m_resources->HasReplayedWrites()) {
		m_resources->ApplyReplayedWrites(vaddr, size);
	}
	m_gpu_write_epochs.NoteWrite(vaddr, size);
	m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	const auto written = [&](uint64_t start, uint64_t finish) {
		m_guest_mirror->Use(start, finish - start);
		NoteWrite(start, finish - start, writer);
		uint64_t marked = 0;
		{
			std::lock_guard readback_lock(m_readback_state_mutex);
			NoteGpuLines(start, finish - start);
			m_memory_tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(start, finish - start, [&](uint64_t page, uint64_t bytes) {
				const auto first = std::max(page, start);
				const auto last  = std::min(page + bytes, finish);
				marked += last - first;
				InvalidatePendingGpuLabelsLocked(first, last - first);
				if (m_gpu_modified_ranges.Add(first, last - first)) {
					NoteGpuModifiedChange(first, last - first, true);
				}
			});
			if (marked < finish - start) {
				ForgetCurrentGpuLines(start, finish - start);
			}
		}
		g_write_block_stats.address_bytes.fetch_add(finish - start, std::memory_order_relaxed);
		g_write_block_stats.address_cpu_dirty_bytes.fetch_add(finish - start - std::min(marked, finish - start),
		                                                      std::memory_order_relaxed);
	};
	m_guest_mirror->ForEachRequested(vaddr, size, [&](uint64_t start, uint64_t finish) {
		uint64_t run = UINT64_MAX;
		for (auto block = start; block < finish; block = std::min(finish, Common::AlignDown(block, MIRROR_BLOCK_SIZE) + MIRROR_BLOCK_SIZE)) {
			if (IsResident(block)) {
				if (run == UINT64_MAX) run = block;
			} else if (run != UINT64_MAX) {
				written(run, block);
				run = UINT64_MAX;
			}
		}
		if (run != UINT64_MAX) written(run, finish);
	});
}

void BufferCache::RecordUploadBatch() {
	if (m_upload_batch_counts.empty()) {
		return;
	}
	EXIT_IF(m_scheduler.CurrentTick() != m_upload_batch_tick);
	auto&      command       = m_scheduler.Current();
	const bool was_rendering = command.IsRendering();
	command.EndRendering();
	const auto native = command.Handle();
	if (!was_rendering && m_upload_batch_copies.size() >= 64 && ScatterUploadBatch(native)) {
		m_upload_batch_counts.clear();
		m_upload_batch_copies.clear();
		return;
	}
	RecordMirrorUpload(m_graphics, *m_guest_mirror, native, m_staging_buffer.Handle(), m_upload_batch_copies);
	m_upload_batch_counts.clear();
	m_upload_batch_copies.clear();
}

void BufferCache::BeginUploadBatch() noexcept {
	if (m_upload_batch_depth++ == 0u) {
		m_upload_batching   = true;
		m_upload_batch_tick = m_scheduler.CurrentTick();
	}
}

void BufferCache::EndUploadBatch() {
	EXIT_IF(m_upload_batch_depth == 0u);
	if (--m_upload_batch_depth == 0u) {
		FlushUploadBatch();
	}
}

void BufferCache::FlushUploadBatch() {
	m_upload_batching = false;
	RecordUploadBatch();
}

bool BufferCache::FlushAndSubmitUploadBatch() {
	RecordUploadBatch();
	if (!m_scheduler.Active() || m_scheduler.Current().IsInvalid()) return false;
	m_scheduler.Flush();
	m_upload_batch_tick = m_scheduler.CurrentTick();
	return true;
}

bool BufferCache::ScatterUploadBatch(const CommandRecorder& native) {
	struct Job {
		uint64_t source;
		uint64_t destination;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(Job) == 32);
	constexpr uint64_t ScatterJobBytes = 4 * 1024;
	constexpr uint32_t MaxJobs         = 65535;
	const auto         staging         = m_staging_buffer.BufferDeviceAddress();
	uint64_t           job_count       = 0;
	if (staging == 0) {
		return false;
	}
	for (const auto& copy: m_upload_batch_copies) {
		if (((copy.srcOffset | copy.dstOffset | copy.size) & 3u) != 0) {
			return false;
		}
		if (copy.size > m_guest_mirror->Storage(copy.dstOffset).bytes) return false;
		job_count += (copy.size + ScatterJobBytes - 1) / ScatterJobBytes;
	}
	if (job_count == 0 || job_count > MaxJobs) {
		return false;
	}
	const auto bytes            = job_count * sizeof(Job);
	const auto [mapped, offset] = m_staging_buffer.Map(bytes, 16, false);
	if (mapped == nullptr) {
		return false;
	}
	uint8_t* job = mapped;
	for (const auto& copy: m_upload_batch_copies) {
		const auto destination = m_guest_mirror->Storage(copy.dstOffset).address;
		for (uint64_t done = 0; done < copy.size; done += ScatterJobBytes) {
			const Job value {staging + copy.srcOffset + done, destination + done,
			                 static_cast<uint32_t>(std::min(ScatterJobBytes, copy.size - done)), 0, 0};
			std::memcpy(job, &value, sizeof(value));
			job += sizeof(value);
		}
	}
	m_staging_buffer.Commit();
	if (!m_scatter_pipeline) {
		const auto                   device = m_graphics.device;
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, 16};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_scatter_layout),
		                     "create buffer scatter pipeline layout");
		const auto                        module = CompileSPV(BUFFER_SCATTER_SPV, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = m_scatter_layout;
		const auto result    = MemoryTelemetry::Create(device, nullptr, pipeline_info, m_scatter_pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create buffer scatter pipeline");
		SetVulkanObjectNameF(device, m_scatter_pipeline, "Kyty.BufferScatter");
	}
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	const auto buf_rw_access    = Buffer::ReadWriteAccess(m_graphics);
	std::vector<vk::BufferMemoryBarrier2> barriers;
	m_guest_mirror->ForEachStorageCopy(
	    m_upload_batch_copies, MirrorCopy::Upload,
	    [&](vk::Buffer backing, std::span<const vk::BufferCopy> batch) {
		    const vk::BufferMemoryBarrier2 before {
		        .srcStageMask        = buf_stages,
		        .srcAccessMask       = buf_write_access,
		        .dstStageMask        = vk::PipelineStageFlagBits2::eComputeShader,
		        .dstAccessMask       = vk::AccessFlagBits2::eShaderWrite,
		        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		        .buffer              = backing};
		    const auto added = CopyBarriers(batch, false, before);
		    barriers.insert(barriers.end(), added.begin(), added.end());
	    });
	if (!barriers.empty()) {
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	}
	struct Push {
		uint64_t jobs;
		uint32_t job_count;
		uint32_t pad;
	} push {staging + offset, static_cast<uint32_t>(job_count), 0};
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_scatter_pipeline);
	native.pushConstants(m_scatter_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(push.job_count, 1, 1);
	if (!barriers.empty()) {
		for (auto& after: barriers) {
			after.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
			after.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
			after.dstStageMask  = buf_stages;
			after.dstAccessMask = buf_rw_access;
		}
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
	}
	return true;
}

struct BufferCache::UploadBatch {
	BufferCache& cache;
	explicit UploadBatch(BufferCache& owner): cache(owner) {
		cache.BeginUploadBatch();
	}
	~UploadBatch() { cache.EndUploadBatch(); }
	UploadBatch(const UploadBatch&)            = delete;
	UploadBatch& operator=(const UploadBatch&) = delete;
};

void BufferCache::SynchronizeBuffersInSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	if (spans.empty()) {
		return;
	}
	const UploadBatch batch {*this};
	auto              active = spans;
	if (spans.size() > 1) {
		m_sync_spans.assign(spans.begin(), spans.end());
		std::ranges::sort(m_sync_spans);
		size_t merged = 0;
		for (const auto& span: m_sync_spans) {
			if (merged != 0 && span.first <= m_sync_spans[merged - 1].second) {
				m_sync_spans[merged - 1].second = std::max(m_sync_spans[merged - 1].second, span.second);
			} else {
				m_sync_spans[merged++] = span;
			}
		}
		m_sync_spans.resize(merged);
		active = m_sync_spans;
	}
	m_span_ranges.clear();
	RegionBits dirty;
	uint64_t   dirty_region = UINT64_MAX;
	bool       region_dirty = false;
	for (const auto& [first, last]: active) {
		for (auto at = first; at < last;) {
			const auto index = at / TRACKER_REGION_SIZE;
			const auto base  = index * TRACKER_REGION_SIZE;
			const auto end   = std::min(last, base + TRACKER_REGION_SIZE);
			if (index != dirty_region) {
				dirty_region        = index;
				const auto word     = index / 64;
				const bool has_bufs = word < m_buffer_region_bits.size() &&
				                      ((m_buffer_region_bits[word] & (uint64_t {1} << (index % 64))) != 0);
				region_dirty = has_bufs && m_memory_tracker.CopyRegionCpuDirty(index, dirty);
			}
			const auto end_page = (end - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE;
			for (auto page = (at - base) / TRACKER_PAGE_SIZE; region_dirty && page < end_page;) {
				const auto [run, after] = dirty.FirstRangeFrom(page);
				if (run >= end_page) {
					break;
				}
				const auto begin  = std::max(base + run * TRACKER_PAGE_SIZE, at);
				const auto finish = std::min(base + std::min<uint64_t>(after, end_page) * TRACKER_PAGE_SIZE, end);
				CollectSpanRanges(begin, finish - begin, m_span_ranges);
				page = after;
			}
			at = end;
		}
	}
	if (!m_span_ranges.empty()) {
		SynchronizeRanges(m_span_ranges);
	}
}

void BufferCache::GrowRegionTables(uint64_t region) {
	if (region < m_region_buffer_count.size()) {
		return;
	}
	const auto words = region / 64 + 1;
	m_region_buffer_count.resize(words * 64, 0);
	m_synced_region_epochs.resize(words * 64, 0);
	m_buffer_region_bits.resize(words, 0);
	m_forced_region_bits.resize(words, 0);
	m_active_word_bits.resize((words + 63) / 64, 0);
	m_region_forces.resize(words * 64, 0);
}

void BufferCache::ForceSynchronization(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_buffer_region_bits.empty()) {
		return;
	}
	const auto first = vaddr / TRACKER_REGION_SIZE;
	const auto last  = std::min<uint64_t>((vaddr + size - 1) / TRACKER_REGION_SIZE, m_region_buffer_count.size() - 1);
	for (auto index = first; index <= last; index++) {
		const auto word = index / 64;
		m_forced_region_bits[word] |= uint64_t {1} << (index % 64);
		m_active_word_bits[word / 64] |= uint64_t {1} << (word % 64);
		m_region_forces[index]++;
	}
}

void BufferCache::AddToSet(RangeSet& set, SetRegions& state, uint64_t address, uint64_t size) {
	const bool covered = state.version == set.Version();
	if (!set.Add(address, size)) {
		return;
	}
	const auto end = address + size;
	for (auto index = address / TRACKER_REGION_SIZE; index <= (end - 1) / TRACKER_REGION_SIZE; index++) {
		if (index < state.regions.size()) {
			state.regions[index] = {};
		}
	}
	if (!covered) {
		return;
	}
	for (auto at = address; at < end;) {
		const auto index    = at / TRACKER_REGION_SIZE;
		const auto base     = index * TRACKER_REGION_SIZE;
		const auto stop     = std::min(end, base + TRACKER_REGION_SIZE);
		const auto found    = std::ranges::lower_bound(state.covered, index);
		const auto position = static_cast<size_t>(found - state.covered.begin());
		if (found == state.covered.end()) {
			state.covered.push_back(index);
			state.covered_pages.emplace_back();
		} else if (*found != index) {
			return;
		}
		state.covered_pages[position].SetRange((at - base) / TRACKER_PAGE_SIZE,
		                                       (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
		at = stop;
	}
	state.version = set.Version();
}

void BufferCache::SynchronizeBuffersInSet(const RangeSet& set, SetRegions& state) {
	const UploadBatch batch {*this};
	const auto sync = ++m_device_syncs;
	m_device_sync_pass = sync;
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages() || cache.m_kept_pages;
		}
	} end_pass {*this};
	auto& regions = state.regions;
	if (regions.size() < m_region_buffer_count.size()) {
		regions.resize(m_region_buffer_count.size());
	}
	if (state.version != set.Version()) {
		state.version = set.Version();
		state.covered.clear();
		state.covered_pages.clear();
		set.ForEach([&](uint64_t begin, uint64_t end) {
			for (auto at = begin; at < end;) {
				const auto index = at / TRACKER_REGION_SIZE;
				const auto base  = index * TRACKER_REGION_SIZE;
				const auto stop  = std::min(end, base + TRACKER_REGION_SIZE);
				if (state.covered.empty() || state.covered.back() != index) {
					state.covered.push_back(index);
					state.covered_pages.emplace_back();
				}
				state.covered_pages.back().SetRange((at - base) / TRACKER_PAGE_SIZE,
				                                    (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
				at = stop;
			}
		});
	}
	m_set_visits.clear();
	size_t covered = 0;
	for (size_t sw = 0; sw < m_active_word_bits.size(); sw++) {
		for (auto wbits = m_active_word_bits[sw]; wbits != 0; wbits &= wbits - 1) {
			const auto word = sw * 64 + static_cast<size_t>(std::countr_zero(wbits));
			for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
				const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
				while (covered < state.covered.size() && state.covered[covered] < index) {
					covered++;
				}
				if (covered != state.covered.size() && state.covered[covered] == index) {
					m_set_visits.emplace_back(index, covered);
				}
			}
		}
	}
	const auto visit = [&](const std::pair<uint64_t, size_t>& region, std::vector<std::pair<uint64_t, uint64_t>>& chunk) {
		const auto index = region.first;
		const auto epoch  = m_memory_tracker.RegionCpuDirtyEpoch(index);
		const auto forces = m_region_forces[index] + 1;
		auto&      synced = regions[index];
		const auto kept   = m_memory_tracker.RegionKeptSync(index);
		if (synced.second == forces && (epoch == 0 || synced.first == epoch) &&
		    (kept == 0 || kept < state.pass)) {
			return;
		}
		RegionBits dirty;
		if (m_memory_tracker.CopyRegionCpuDirty(index, dirty)) {
			dirty &= state.covered_pages[region.second];
			const auto base = index * TRACKER_REGION_SIZE;
			for (size_t page = 0; page < TRACKER_REGION_PAGES;) {
				const auto [first, after] = dirty.FirstRangeFrom(page);
				if (first >= TRACKER_REGION_PAGES) {
					break;
				}
				set.ForEachInRange(base + first * TRACKER_PAGE_SIZE, (after - first) * TRACKER_PAGE_SIZE,
				                   [&](uint64_t start, uint64_t end) {
					                   CollectSpanRanges(start, end - start, chunk);
				                   });
				page = after;
			}
		}
		synced = {epoch, forces};
	};
	constexpr uint32_t Grain  = 8;
	const auto         count  = static_cast<uint32_t>(m_set_visits.size());
	const auto         chunks = (count + Grain - 1) / Grain;
	if (m_set_chunks.size() < chunks) {
		m_set_chunks.resize(chunks);
	}
	GetExecHelpers().ParallelFor(count, Grain, [&](uint32_t begin, uint32_t end) {
		auto& chunk = m_set_chunks[begin / Grain];
		chunk.clear();
		for (auto visited = begin; visited < end; visited++) {
			visit(m_set_visits[visited], chunk);
		}
	});
	m_span_ranges.clear();
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		const auto& collected = m_set_chunks[chunk];
		m_span_ranges.insert(m_span_ranges.end(), collected.begin(), collected.end());
	}
	if (!m_span_ranges.empty()) {
		SynchronizeRanges(m_span_ranges);
	}
	state.pass = sync;
}

void BufferCache::SynchronizeBuffersInRanges(const RangeSet& ranges, bool all) {
	const UploadBatch batch {*this};
	const auto sync    = ++m_device_syncs;
	m_device_sync_pass = sync;
	(void)m_memory_tracker.TakeKeptPages();
	const bool previous_transient_uploads = m_windows_transient_uploads;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	m_windows_transient_uploads = LibKernel::Memory::WindowsSparseDirectTransientUploadsEnabled();
#endif
	struct EndPass {
		BufferCache& cache;
		bool transient_uploads;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages();
			cache.m_windows_transient_uploads = transient_uploads;
		}
	} end_pass {*this, previous_transient_uploads};
	m_sync_regions.clear();
	for (size_t sw = 0; sw < m_active_word_bits.size(); sw++) {
		for (auto wbits = m_active_word_bits[sw]; wbits != 0; wbits &= wbits - 1) {
			const auto wbit = static_cast<uint32_t>(std::countr_zero(wbits));
			const auto word = sw * 64 + static_cast<size_t>(wbit);
			const auto forced = m_forced_region_bits[word];
			m_forced_region_bits[word] = 0;
			const auto active = m_buffer_region_bits[word];
			if (active == 0) {
				m_active_word_bits[sw] &= ~(uint64_t {1} << wbit);
				continue;
			}
			for (auto bits = active; bits != 0; bits &= bits - 1) {
				const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
				const auto epoch = m_memory_tracker.RegionCpuDirtyEpoch(index);
				const auto kept = m_memory_tracker.RegionKeptSync(index);
				if (!all && (forced & (uint64_t {1} << (index % 64))) == 0 &&
				    (epoch == 0 || m_synced_region_epochs[index] == epoch) &&
				    (kept == 0 || kept < m_device_full_pass)) {
					continue;
				}
				m_sync_regions.emplace_back(index, epoch);
			}
		}
	}
	for (const auto& [index, epoch]: m_sync_regions) {
		ranges.ForEachInRange(index * TRACKER_REGION_SIZE, TRACKER_REGION_SIZE,
		                      [this](uint64_t start, uint64_t end) {
			                      SynchronizeBuffersInRange(start, end - start);
		                      });
		m_synced_region_epochs[index] = epoch;
	}
	m_device_full_pass = sync;
}

void BufferCache::SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t MaxGap = 32 * TRACKER_PAGE_SIZE;
	m_memory_tracker.ForEachCpuDirtySpan(vaddr, size, MaxGap, [&](uint64_t span, uint64_t bytes) {
		m_span_ranges.clear();
		CollectSpanRanges(span, bytes, m_span_ranges);
		if (m_span_ranges.size() == 1) {
			(void)SynchronizeRange(m_span_ranges[0].first, m_span_ranges[0].second, false, false);
		} else if (!m_span_ranges.empty()) {
			SynchronizeRanges(m_span_ranges);
		}
	});
}

void BufferCache::CollectSpanRanges(uint64_t span, uint64_t bytes, std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	m_guest_mirror->ForEachRequested(span, bytes, [&](uint64_t start, uint64_t finish) {
		while (start < finish) {
			const auto length = m_guest_mirror->ContiguousSize(start, finish - start);
			EXIT_IF(length == 0);
			ranges.emplace_back(start, length);
			start += length;
		}
	});
}

}
