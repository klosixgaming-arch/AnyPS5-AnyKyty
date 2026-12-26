#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/memoryTelemetry.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Libs::Graphics {

struct StreamBufferTestAccess {
	static uint64_t WatchTickFor(const StreamBuffer& sb, uint64_t offset) {
		uint64_t previous = 0;
		for (size_t i = 0; i < sb.m_current_watch_cursor; ++i) {
			const auto& watch = sb.m_current_watches[i];
			if (offset >= previous && offset < watch.upper_bound) {
				return watch.tick;
			}
			previous = watch.upper_bound;
		}
		return UINT64_MAX;
	}
};

struct UploadBatchFlushTestAccess {
	static Buffer& Storage(BufferCache& cache) { return *cache.m_storage; }
	static StreamBuffer& StreamBuf(BufferCache& cache) { return cache.m_stream_buffer; }
	static std::pair<Buffer*, uint64_t> ObtainSync(BufferCache& cache, uint64_t addr, uint64_t size) {
		return cache.ObtainSynchronizedRange(addr, size, false, false);
	}
	static uint64_t StagingSize(const BufferCache& cache) { return cache.m_staging_buffer.Size(); }

	static uint64_t StagingLap(const BufferCache& cache) { return cache.m_staging_buffer.Lap(); }

	static bool AdvanceStagingToRemaining(BufferCache& cache, uint64_t remaining) {
		auto& staging = cache.m_staging_buffer;
		if (staging.Size() <= remaining) {
			return false;
		}
		const uint64_t fill = staging.Size() - remaining;
		const auto [mapped, offset] = staging.Map(fill, 16, true);
		if (mapped == nullptr) {
			return false;
		}
		staging.Commit();
		return true;
	}

	static void UploadChunked(BufferCache& cache, std::vector<vk::BufferCopy>& copies,
	                          uint64_t total_size, uint64_t max_chunk, bool batched) {
		cache.m_upload_batching   = batched;
		cache.m_upload_batch_tick = cache.m_scheduler.CurrentTick();
		cache.UploadAndRecordCopies(copies, total_size, max_chunk);
		if (batched) {
			cache.FlushUploadBatch();
		}
	}

	static void MarkGpuModified(BufferCache& cache, uint64_t addr, uint64_t size) {
		(void)cache.ObtainSynchronizedRange(addr, size, false, false);
		cache.m_memory_tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(addr, size, [](uint64_t, uint64_t) {});
	}

	static void UnmarkGpuModified(BufferCache& cache, uint64_t addr, uint64_t size) {
		cache.m_memory_tracker.UnmarkRegionAsGpuModified(addr, size);
	}
};

}

namespace {

using namespace Libs::Graphics;
using Access = UploadBatchFlushTestAccess;

constexpr uint64_t MiB          = 1024ull * 1024;
constexpr uint64_t Region       = TRACKER_REGION_SIZE;
constexpr size_t   RegionCount  = 4;
constexpr uint64_t GuestBytes   = (RegionCount + 1) * Region;
constexpr int      CpuReadWrite = 0x03;

uint64_t TemporaryUploads() {
	const auto& charges = MemoryTelemetry::totals[static_cast<size_t>(MemoryTelemetry::Kind::Upload)];
	return charges[0].count.load(std::memory_order_relaxed) + charges[1].count.load(std::memory_order_relaxed);
}

uint32_t PatternWord(uint32_t round, size_t region_index, size_t dword_index) {
	return (round << 24u) ^ (static_cast<uint32_t>(region_index + 1) * 0x9e3779b1u) ^
	       static_cast<uint32_t>(dword_index * 0x85ebca6bu);
}

void FillRegion(uint64_t address, uint32_t round, size_t region_index) {
	const size_t          count = static_cast<size_t>(Region / sizeof(uint32_t));
	std::vector<uint32_t> words(count);
	for (size_t i = 0; i < count; ++i) {
		words[i] = PatternWord(round, region_index, i);
	}
	Libs::LibKernel::Memory::WriteBacking(address, words.data(), Region);
}

const char* VerifyBuffers(CommandScheduler& scheduler, BufferCache& buffers, Buffer& download,
                          uint64_t base, uint32_t round, size_t count) {
	for (size_t r = 0; r < count; ++r) {
		auto& target = Access::Storage(buffers);
		download.CopyFrom(scheduler.Current(), target, target.Offset(base + r * Region), 0, Region);
		scheduler.Finish();
		download.Invalidate(0, Region);
		const auto* words = reinterpret_cast<const uint32_t*>(download.Mapped().data());
		const size_t dwords = static_cast<size_t>(Region / sizeof(uint32_t));
		for (size_t i = 0; i < dwords; ++i) {
			if (words[i] != PatternWord(round, r, i)) {
				return "uploaded GPU buffer bytes did not match guest memory after staging wrap";
			}
		}
	}
	return nullptr;
}

const char* CheckUploadBatchFlush(GraphicContext& graphics, uint64_t base) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& buffers   = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
	struct Cleanup {
		RenderContext& renderer;
		CommandScheduler& scheduler;
		uint64_t base;
		~Cleanup() {
			const auto last = scheduler.CurrentTick();
			scheduler.Wait(last);
			scheduler.WaitPriorityOperations(last);
			renderer.UnmapMemory(base, RegionCount * Region);
		}
	} cleanup {renderer, scheduler, base};

	if (Access::StagingSize(buffers) < 2 * Region) {
		return "staging buffer is smaller than expected";
	}

	Buffer download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                Region);
	RangeSet ranges;
	std::array<std::pair<uint64_t, uint64_t>, RegionCount> spans {};
	for (size_t r = 0; r < RegionCount; ++r) {
		const uint64_t addr = base + r * Region;
		FillRegion(addr, 1u, r);
		buffers.RequestDeviceRange(addr, Region);
		ranges.Add(addr, Region);
		spans[r] = {addr, addr + Region};
	}

	if (!Access::AdvanceStagingToRemaining(buffers, 2 * Region)) {
		return "could not advance staging buffer to pre-wrap boundary";
	}
	const uint64_t lap_before    = Access::StagingLap(buffers);
	const uint64_t allocs_before = TemporaryUploads();

	buffers.SynchronizeBuffersInRanges(ranges, false);

	const uint64_t lap_after    = Access::StagingLap(buffers);
	const uint64_t allocs_after = TemporaryUploads();
	if (lap_after <= lap_before) {
		return "SynchronizeBuffersInRanges did not wrap the staging buffer";
	}
	if (allocs_after > allocs_before) {
		return "SynchronizeBuffersInRanges allocated temporary Upload buffers instead of flushing the batch";
	}
	if (const char* fail = VerifyBuffers(scheduler, buffers, download, base, 1u, RegionCount)) {
		return fail;
	}

	for (size_t r = 0; r < RegionCount; ++r) {
		const uint64_t addr = base + r * Region;
		FillRegion(addr, 2u, r);
		buffers.InvalidateMemory(addr, Region);
	}
	if (!Access::AdvanceStagingToRemaining(buffers, Region)) {
		return "could not advance staging buffer before span sync";
	}
	scheduler.Flush();
	if (!Access::AdvanceStagingToRemaining(buffers, Region)) {
		return "could not wrap staging buffer before span sync";
	}
	const uint64_t span_lap_before    = Access::StagingLap(buffers);
	const uint64_t span_allocs_before = TemporaryUploads();

	buffers.SynchronizeBuffersInSpans(spans);

	if (Access::StagingLap(buffers) <= span_lap_before) {
		return "SynchronizeBuffersInSpans did not wrap the staging buffer";
	}
	if (TemporaryUploads() > span_allocs_before) {
		return "SynchronizeBuffersInSpans allocated temporary Upload buffers";
	}
	if (const char* fail = VerifyBuffers(scheduler, buffers, download, base, 2u, RegionCount)) {
		return fail;
	}

	BufferCache::SetRegions set_state;
	for (size_t r = 0; r < RegionCount; ++r) {
		const uint64_t addr = base + r * Region;
		FillRegion(addr, 3u, r);
		buffers.InvalidateMemory(addr, Region);
	}
	if (!Access::AdvanceStagingToRemaining(buffers, Region)) {
		return "could not advance staging buffer before set sync";
	}
	const uint64_t set_lap_before    = Access::StagingLap(buffers);
	const uint64_t set_allocs_before = TemporaryUploads();

	buffers.SynchronizeBuffersInSet(ranges, set_state);

	if (Access::StagingLap(buffers) <= set_lap_before) {
		return "SynchronizeBuffersInSet did not wrap the staging buffer";
	}
	if (TemporaryUploads() > set_allocs_before) {
		return "SynchronizeBuffersInSet allocated temporary Upload buffers";
	}
	if (const char* fail = VerifyBuffers(scheduler, buffers, download, base, 3u, RegionCount)) {
		return fail;
	}

	for (const bool batched: {false, true}) {
		const uint32_t round = batched ? 5u : 4u;
		FillRegion(base, round, 0);
		buffers.InvalidateMemory(base, Region);
		auto& target = Access::Storage(buffers);
		constexpr uint64_t c0 = 1536ull * 1024;
		constexpr uint64_t c1 = 2048ull * 1024;
		static_assert(Region > c0 + c1);
		const uint64_t c2 = Region - c0 - c1;
		std::vector<vk::BufferCopy> copies {
		    vk::BufferCopy {0, target.Offset(base), c0},
		    vk::BufferCopy {c0, target.Offset(base + c0), c1},
		    vk::BufferCopy {c0 + c1, target.Offset(base + c0 + c1), c2},
		};
		const uint64_t chunk_allocs_before = TemporaryUploads();
		Access::UploadChunked(buffers, copies, Region, 1 * MiB, batched);
		if (TemporaryUploads() > chunk_allocs_before) {
			return "chunked upload allocated temporary Upload buffers";
		}
		if (const char* fail = VerifyBuffers(scheduler, buffers, download, base, round, 1)) {
			return fail;
		}
	}

	{
		for (size_t r = 0; r < RegionCount; ++r) {
			const uint64_t addr = base + r * Region;
			FillRegion(addr, 6u, r);
			buffers.InvalidateMemory(addr, Region);
		}
		{
			const BufferCache::ScopedUploadBatch outer(buffers);
			{
				const BufferCache::ScopedUploadBatch inner(buffers);
				(void)buffers.ObtainRange(base, Region, false, false, ObtainFrom::Any);
				(void)buffers.ObtainRange(base + Region, Region, false, false, ObtainFrom::Any);
			}
			scheduler.Flush();
			(void)buffers.ObtainRange(base + 2 * Region, Region, false, false, ObtainFrom::Any);
			(void)buffers.ObtainRange(base + 3 * Region, Region, false, false, ObtainFrom::Any);
		}
		if (const char* fail = VerifyBuffers(scheduler, buffers, download, base, 6u, RegionCount)) {
			return fail;
		}
	}

	{
		constexpr uint64_t SlotBytes = 256;
		Buffer             gpu_buf(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
		                           vk::BufferUsageFlagBits::eTransferSrc |
		                               vk::BufferUsageFlagBits::eTransferDst,
		                           SlotBytes * 8);
		Buffer             upload_buf(graphics, scheduler, MemoryUsage::Upload, 0,
		                              vk::BufferUsageFlagBits::eTransferSrc, SlotBytes * 4);
		std::array<uint32_t, 4 * (SlotBytes / sizeof(uint32_t))> init {};
		for (size_t s = 0; s < 4; ++s) {
			for (size_t w = 0; w < SlotBytes / sizeof(uint32_t); ++w) {
				init[s * (SlotBytes / sizeof(uint32_t)) + w] =
				    0xA0000000u | (static_cast<uint32_t>(s + 1) << 16u) | static_cast<uint32_t>(w);
			}
		}
		std::memcpy(upload_buf.Mapped().data(), init.data(), sizeof(init));
		upload_buf.Flush(0, sizeof(init));

		auto& cmd = scheduler.Current();
		gpu_buf.CopyFrom(cmd, upload_buf, 0, 0, SlotBytes);
		gpu_buf.CopyFrom(cmd, upload_buf, SlotBytes, SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, upload_buf, 2 * SlotBytes, 2 * SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, upload_buf, 3 * SlotBytes, 3 * SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, gpu_buf, 0, 4 * SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, gpu_buf, 0, 5 * SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, gpu_buf, 4 * SlotBytes, 6 * SlotBytes, SlotBytes);
		gpu_buf.CopyFrom(cmd, gpu_buf, SlotBytes, 0, SlotBytes);
		gpu_buf.CopyFrom(cmd, gpu_buf, 2 * SlotBytes, 5 * SlotBytes, SlotBytes);
		download.CopyFrom(cmd, gpu_buf, 0, 0, SlotBytes * 7);
		scheduler.Finish();
		download.Invalidate(0, SlotBytes * 7);

		const auto* got = reinterpret_cast<const uint32_t*>(download.Mapped().data());
		const std::array<uint32_t, 7> expect_slot {2u, 2u, 3u, 4u, 1u, 3u, 1u};
		for (size_t s = 0; s < expect_slot.size(); ++s) {
			for (size_t w = 0; w < SlotBytes / sizeof(uint32_t); ++w) {
				const uint32_t expected =
				    0xA0000000u | (expect_slot[s] << 16u) | static_cast<uint32_t>(w);
				if (got[s * (SlotBytes / sizeof(uint32_t)) + w] != expected) {
					return "coalesced GPU buffer copies violated RAW/WAR/WAW/RAR ordering";
				}
			}
		}
	}

	{
		constexpr uint64_t StreamBytes = 6336;
		std::array<uint32_t, StreamBytes / sizeof(uint32_t)> expected_v1 {};
		std::array<uint32_t, StreamBytes / sizeof(uint32_t)> expected_v2 {};
		for (size_t i = 0; i < expected_v1.size(); ++i) {
			expected_v1[i] = 0x51000000u ^ static_cast<uint32_t>(i * 0x9e3779b1u);
			expected_v2[i] = 0x62000000u ^ static_cast<uint32_t>(i * 0x85ebca6bu);
		}
		Libs::LibKernel::Memory::WriteBacking(base, expected_v1.data(), StreamBytes);
		buffers.InvalidateMemory(base, StreamBytes);

		const uint64_t epoch0 = renderer.PassSyncEpoch();
		renderer.NoteOperation(100, false, false);
		const uint64_t epoch1 = renderer.PassSyncEpoch();
		if (epoch1 != epoch0 + 1) {
			return "PassSyncEpoch did not advance on new submit_id";
		}
		renderer.NoteOperation(100, false, false);
		if (renderer.PassSyncEpoch() != epoch1) {
			return "PassSyncEpoch advanced without submit or CPU wait";
		}
		renderer.NoteOperation(100, true, false);
		if (renderer.PassSyncEpoch() != epoch1) {
			return "PassSyncEpoch advanced on same-queue GPU wait without CPU wait";
		}
		renderer.NoteOperation(100, true, true);
		const uint64_t epoch2 = renderer.PassSyncEpoch();
		if (epoch2 != epoch1 + 1) {
			return "PassSyncEpoch did not advance on after_cpu_wait";
		}
		renderer.NoteOperation(101, false, false);
		if (renderer.PassSyncEpoch() != epoch2 + 1) {
			return "PassSyncEpoch did not advance on submit change";
		}
		const uint64_t epoch3 = renderer.PassSyncEpoch();

		auto&       cmd = scheduler.Current();
		RenderState empty_pass {};
		empty_pass.width      = 1;
		empty_pass.height     = 1;
		empty_pass.num_layers = 1;
		cmd.BeginRendering(empty_pass);
		if (!cmd.IsRendering() || renderer.PassSyncEpoch() != epoch3) {
			return "BeginRendering changed PassSyncEpoch unexpectedly";
		}

		const auto s1 = buffers.StreamReadRange(base, StreamBytes);
		if (s1.first == nullptr || buffers.InMirror(s1.first)) {
			return "StreamReadRange failed to stream CPU-modified index-sized range";
		}
		if (!cmd.IsRendering() || renderer.PassSyncEpoch() != epoch3) {
			return "StreamReadRange broke an active render pass";
		}
		const auto s2 = buffers.StreamReadRange(base, StreamBytes);
		if (s2 != s1) {
			return "StreamReadRange did not reuse memoized stream copy within the same DrawWindow";
		}
		cmd.EndRendering();
		if (cmd.IsRendering() || renderer.PassSyncEpoch() != epoch3 + 1) {
			return "EndRendering did not advance PassSyncEpoch";
		}
		cmd.EndRendering();
		if (renderer.PassSyncEpoch() != epoch3 + 1) {
			return "redundant EndRendering advanced PassSyncEpoch";
		}

		download.CopyFrom(scheduler.Current(), *s1.first, s1.second, 0, StreamBytes);
		scheduler.Finish();
		download.Invalidate(0, StreamBytes);
		const auto* got_v1 = reinterpret_cast<const uint32_t*>(download.Mapped().data());
		for (size_t i = 0; i < expected_v1.size(); ++i) {
			if (got_v1[i] != expected_v1[i]) {
				return "StreamReadRange copied unexpected initial bytes";
			}
		}

		Libs::LibKernel::Memory::WriteBacking(base, expected_v2.data(), StreamBytes);
		buffers.InvalidateMemory(base, StreamBytes);
		renderer.GetRenderExecutor().AdvanceDrawWindow();
		const auto s3 = buffers.StreamReadRange(base, StreamBytes);
		if (s3.first == nullptr || buffers.InMirror(s3.first)) {
			return "StreamReadRange failed after DrawWindow advance";
		}
		download.CopyFrom(scheduler.Current(), *s3.first, s3.second, 0, StreamBytes);
		scheduler.Finish();
		download.Invalidate(0, StreamBytes);
		const auto* got_v2 = reinterpret_cast<const uint32_t*>(download.Mapped().data());
		for (size_t i = 0; i < expected_v2.size(); ++i) {
			if (got_v2[i] != expected_v2[i]) {
				return "StreamReadRange returned stale bytes after DrawWindow advance";
			}
		}

		constexpr uint64_t MidDrawBytes = 24u * 1024u;
		std::vector<uint32_t> mid_data(MidDrawBytes / sizeof(uint32_t));
		for (size_t i = 0; i < mid_data.size(); ++i) {
			mid_data[i] = 0x7a000000u ^ static_cast<uint32_t>(i * 0x9e3779b1u);
		}
		const uint64_t mid_addr = base + Region;
		Libs::LibKernel::Memory::WriteBacking(mid_addr, mid_data.data(), MidDrawBytes);
		buffers.InvalidateMemory(mid_addr, MidDrawBytes);
		renderer.GetRenderExecutor().AdvanceDrawWindow();
		auto& pass_cmd = scheduler.Current();
		pass_cmd.BeginRendering(empty_pass);
		const uint64_t epoch_mid = renderer.PassSyncEpoch();
		const auto     mid_stream = buffers.StreamReadRange(mid_addr, MidDrawBytes);
		if (mid_stream.first == nullptr || buffers.InMirror(mid_stream.first) ||
		    !pass_cmd.IsRendering() || renderer.PassSyncEpoch() != epoch_mid) {
			return "in-pass 24 KiB StreamReadRange failed or broke the active render pass";
		}
		pass_cmd.EndRendering();
		download.CopyFrom(scheduler.Current(), *mid_stream.first, mid_stream.second, 0, MidDrawBytes);
		scheduler.Finish();
		download.Invalidate(0, MidDrawBytes);
		const auto* got_mid = reinterpret_cast<const uint32_t*>(download.Mapped().data());
		for (size_t i = 0; i < mid_data.size(); ++i) {
			if (got_mid[i] != mid_data[i]) {
				return "in-pass 24 KiB StreamReadRange copied unexpected bytes";
			}
		}
		Access::MarkGpuModified(buffers, mid_addr, MidDrawBytes);
		const auto gpu_mod_stream = buffers.StreamReadRange(mid_addr, MidDrawBytes);
		Access::UnmarkGpuModified(buffers, mid_addr, MidDrawBytes);
		if (gpu_mod_stream.first != nullptr) {
			return "StreamReadRange streamed a GPU-modified range";
		}

		constexpr uint64_t WatchBytes = BufferCache::CACHING_PAGESIZE;
		std::vector<uint32_t> watch_data(WatchBytes / sizeof(uint32_t), 0x55aa1234u);
		const uint64_t watch_addr = base + 2 * Region;
		Libs::LibKernel::Memory::WriteBacking(watch_addr, watch_data.data(), WatchBytes);
		buffers.InvalidateMemory(watch_addr, WatchBytes);
		renderer.GetRenderExecutor().AdvanceDrawWindow();
		const uint64_t tick0 = scheduler.CurrentTick();
		const auto     w0    = buffers.StreamReadRange(watch_addr, WatchBytes);
		if (w0.first == nullptr || buffers.InMirror(w0.first)) {
			return "StreamReadRange failed for watch-extension test";
		}
		scheduler.Flush();
		scheduler.Wait(tick0);
		const uint64_t tick1 = scheduler.CurrentTick();
		if (tick1 <= tick0) {
			return "scheduler tick did not advance after Flush/Wait (1)";
		}
		const auto w1 = buffers.StreamReadRange(watch_addr, WatchBytes);
		if (w1 != w0) {
			return "StreamReadRange did not hit memo after Flush/Wait";
		}
		if (StreamBufferTestAccess::WatchTickFor(Access::StreamBuf(buffers), w0.second) < tick1) {
			return "StreamReadRange memo hit did not extend stream watch tick";
		}
		scheduler.Flush();
		scheduler.Wait(tick1);
		const uint64_t tick2 = scheduler.CurrentTick();
		if (tick2 <= tick1) {
			return "scheduler tick did not advance after Flush/Wait (2)";
		}
		const auto found = buffers.FindStreamCopy(watch_addr, WatchBytes);
		if (!found || *found != w0.second) {
			return "FindStreamCopy did not hit memo after Flush/Wait";
		}
		if (StreamBufferTestAccess::WatchTickFor(Access::StreamBuf(buffers), w0.second) < tick2) {
			return "FindStreamCopy memo hit did not extend stream watch tick";
		}
		scheduler.Flush();
		scheduler.Wait(tick2);
		const uint64_t tick3 = scheduler.CurrentTick();
		if (tick3 <= tick2) {
			return "scheduler tick did not advance after Flush/Wait (3)";
		}
		const auto w3 = Access::ObtainSync(buffers, watch_addr, WatchBytes);
		if (w3 != w0) {
			return "ObtainSynchronizedRange did not hit stream memo after Flush/Wait";
		}
		if (StreamBufferTestAccess::WatchTickFor(Access::StreamBuf(buffers), w0.second) < tick3) {
			return "ObtainSynchronizedRange memo hit did not extend stream watch tick";
		}
	}

	return nullptr;
}

}

extern "C" int RunKytyUploadBatchFlushTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_upload_batch_flush: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_upload_batch_flush: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_upload_batch_flush: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const uint64_t raw         = reinterpret_cast<uint64_t>(guest);
	const uint64_t base        = (raw + Region - 1) / Region * Region;
	const bool     valid_guest = GuestRange {base, RegionCount * Region}.Valid();
	const char*    fail        = valid_guest ? CheckUploadBatchFlush(gpu.graphics, base) : nullptr;
	if (sceKernelMunmap(raw, GuestBytes) != 0) {
		std::fputs("kyty_shim_upload_batch_flush: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (!valid_guest) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_upload_batch_flush: %s: guest range 0x%llx is outside Kyty bounds\n",
		             required ? "FAILED" : "skipped", static_cast<unsigned long long>(base));
		return required ? 1 : 77;
	}
	if (fail != nullptr) {
		std::fprintf(stderr, "kyty_shim_upload_batch_flush: FAILED: %s\n", fail);
		return 1;
	}
	std::puts("kyty_shim_upload_batch_flush: ok");
	return 0;
}
