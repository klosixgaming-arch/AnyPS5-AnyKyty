#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/frameProfile.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/samplerCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/uniformBackingCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/frameGpuTimer.h"
#include "graphics/host_gpu/renderer/indirectWriteTables.h"
#include "graphics/host_gpu/renderer/lodStats.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/strictWatch.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"

#include <array>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <deque>
#include <utility>
#include <vector>

namespace Libs::VideoOut {
class VideoOutDriver;
}

namespace Libs::Graphics {

struct ShaderBufferResource;

class GuestGpu;

enum class BdaFullSyncReason : uint8_t {
	DirectRequest,
	NativeRayQuery,
	ShaderReachUnproven,
	RayQueryHeuristic,
	RecordReachUnproven,
	RayQueryReachUnproven,
	MissingUserData,
	UnmappedTable,
	GpuWrittenTable,
	UnregisteredBvh,
	InvalidRecordTable,
	RecordTableLimit,
};

struct BdaFullSyncCause {
	struct RecordReachFailure {
		const char* check = nullptr;
		const char* reason = nullptr;
		ShaderType stage = ShaderType::Unknown;
	};

	BdaFullSyncReason reason = BdaFullSyncReason::DirectRequest;
	uint64_t          shader_hash = 0;
	RecordReachFailure record_reach_failure {};
};

class RenderContext {
public:
	static constexpr uint64_t SelfSizedHeaderBytes = 4 * BufferCache::CACHING_PAGESIZE;

	explicit RenderContext(GraphicContext&              graphics,
	                       const std::filesystem::path& shader_store = ShaderStorePath());
	~RenderContext();
	KYTY_CLASS_NO_COPY(RenderContext);

	[[nodiscard]] GraphicContext&           GetGraphics() const noexcept { return m_graphics; }
	void NoteFirstGuestCommand(bool compute);
	void                                    InitializeGpu(VideoOut::VideoOutDriver* video_out);
	bool                                    ShutdownGpu(bool closing_process = false);
	void                                    ReleaseDeviceMemory();
	[[nodiscard]] GuestGpu&                 GetGpu() const;
	[[nodiscard]] bool                      HasGpu() const noexcept { return m_gpu != nullptr; }
	[[nodiscard]] VideoOut::VideoOutDriver& GetVideoOut() const;

	Common::Mutex&      GetMutex() { return m_mutex; }
	CommandScheduler&   GetCommandScheduler() { return m_command_scheduler; }
	PipelineCache&      GetPipelineCache() { return m_pipeline_cache; }
	DescriptorHeap&     GetDescriptorHeap() { return m_descriptor_heap; }
	ImageHeap&          GetImageHeap() { return m_image_heap; }
	StrictWatch&         GetStrictWatch() { return m_strict_watch; }
	UniformBackingCache& GetUniformBacking() { return m_uniform_backing; }
	SamplerCache&       GetSamplerCache() { return m_sampler_cache; }
	BufferCache&        GetBufferCache() { return m_buffer_cache; }
	TextureCache&       GetTextureCache() { return m_texture_cache; }
	IndirectWriteTables& GetIndirectWriteTables() { return m_indirect_write_tables; }
	RenderExecutor&     GetRenderExecutor() { return m_render_executor; }
	OcclusionQueries&   GetOcclusionQueries() { return m_occlusion_queries; }
	RayTracing*         GetRayTracing() { return m_ray_tracing.get(); }
	LodStatsCounter&    GetLodStats() { return m_lod_stats; }

	[[nodiscard]] bool HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept;
	[[nodiscard]] bool PrepareReplayedWrite(uint64_t vaddr, uint64_t size) noexcept;
	void               PublishReplayedWrite(uint64_t vaddr, uint64_t size) noexcept;
	void               ApplyReplayedWrites();
	void               ApplyReplayedWrites(uint64_t vaddr, uint64_t size);
	void               PostReplayedWrites() noexcept;
	void               PostReplayedWritesIfOverlapping(uint64_t vaddr, uint64_t size) noexcept;
	[[nodiscard]] bool HasAgedReplayedWrites(int64_t max_age_ns) const noexcept;
	[[nodiscard]] bool HasReplayedWrites() const noexcept {
		return m_replayed_writes_queued.load(std::memory_order_acquire) != 0;
	}
	void PrepareGpuWrite(const void* destination, uint64_t size) noexcept;
	void WriteFromCompletion(void* destination, const void* data, uint64_t size) noexcept;
	[[nodiscard]] bool PublishDeferredBufferReadback(uint64_t address, const void* data, uint64_t size) noexcept;
	void WriteQwordsFromCompletion(void* destination, const uint64_t* values, uint32_t count,
	                               uint64_t stride) noexcept;
	void NoteOperation(uint64_t submit_id, bool after_wait, bool after_cpu_wait = false) noexcept {
		if (submit_id != m_bda_submit || after_wait) {
			m_bda_submit = submit_id;
			m_bda_generation.fetch_add(1, std::memory_order_release);
		}
		if (submit_id != m_pass_sync_submit || after_cpu_wait) {
			m_pass_sync_submit = submit_id;
			m_pass_sync_epoch.fetch_add(1, std::memory_order_release);
			m_render_executor.AdvanceDrawWindow();
		}
	}
	[[nodiscard]] uint64_t PassSyncEpoch() const noexcept { return m_pass_sync_epoch.load(std::memory_order_acquire); }
	void                   AdvancePassSyncEpoch() noexcept { m_pass_sync_epoch.fetch_add(1, std::memory_order_release); }
	[[nodiscard]] bool WriteAroundGpuWrites(void* destination, const void* data, uint64_t size);
	void               CollectHotPageWrites(uint64_t vaddr = 0, uint64_t size = 0);
	[[nodiscard]] bool InvalidateMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size);
	void               MappedRanges(uint64_t vaddr, uint64_t size, RangeSet& out) const;
	void               FreedByGame(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsMapped(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] bool IsMappedLocked(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] std::shared_lock<std::shared_mutex> TryLockMappedRangesShared() const {
		return std::shared_lock<std::shared_mutex>(m_mapped_ranges_mutex, std::try_to_lock);
	}
	[[nodiscard]] uint64_t MappedRangesVersion() const noexcept;
	[[nodiscard]] uint64_t MappingEpoch() const noexcept { return m_mapping_epoch.load(std::memory_order_acquire); }
	[[nodiscard]] bool HasReadWatchers(uint64_t vaddr, uint64_t size) const noexcept {
		return m_page_manager.HasReadWatchers(vaddr, size);
	}
	[[nodiscard]] const std::atomic<uint64_t>* ReadGranules() const noexcept { return m_page_manager.ReadGranules(); }
	[[nodiscard]] bool WatchedSpan(uint64_t vaddr, uint64_t size, uint64_t* first, uint64_t* end) const noexcept {
		return m_page_manager.WatchedSpan(vaddr, size, first, end);
	}
	[[nodiscard]] uint64_t FrameNumber() const noexcept { return m_frame_number; }
#if defined(ANYPS5_KYTY)
	[[nodiscard]] uint64_t FlipNumber() const noexcept { return m_flip_number.load(std::memory_order_relaxed); }
	void NoteFlip() noexcept {
		m_flip_number.fetch_add(1, std::memory_order_relaxed);
		if (Common::FrameProfile::On()) [[unlikely]] ProfileFlip();
	}
#endif
	[[nodiscard]] bool UnmappedSince(uint64_t version, uint64_t vaddr, uint64_t size) const;
	[[nodiscard]] bool UnmappedSinceLocked(uint64_t version, uint64_t vaddr, uint64_t size) const noexcept;
	template <typename Fn>
	[[nodiscard]] bool ForEachUnmapSince(uint64_t version, Fn&& fn) const {
		std::shared_lock lock(m_mapped_ranges_mutex);
		if (version == m_mapped_ranges_version) {
			return true;
		}
		if (version < m_unmap_log_floor) {
			return false;
		}
		for (auto it = m_unmap_log.rbegin(); it != m_unmap_log.rend() && it->version > version; ++it) {
			fn(it->vaddr, it->size);
		}
		return true;
	}
	bool               AdmitMemory(uint64_t address, uint64_t size);
	void               CancelMemoryAdmission(uint64_t address, uint64_t size);
	bool               MapMemory(uint64_t vaddr, uint64_t size);
	void               UnmapMemory(uint64_t vaddr, uint64_t size);
	void               UnmapMemoryRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges);
	void               CacheDmaBases(const ShaderStageRuntime& runtime);
	void               CacheIndexedBufferReads(const ShaderStageRuntime& runtime);
	bool               CacheSelfSizedBuffers(const ShaderStageRuntime& runtime);
	[[nodiscard]] bool SynchronizeDmaFootprint(std::span<const ShaderStageRuntime* const> stages,
	                                           BdaFullSyncCause* cause = nullptr);
	void PrepareBda(bool may_write, bool full_sync = true, BdaWriteTracking tracking = BdaWriteTracking::Unknown,
	                BdaFullSyncCause cause = {}, bool materialize_all_labels = true);
	void               PrepareHackMarks();
	void PrepareShaderBda(std::span<const ShaderStageRuntime* const> stages, bool may_write);
	void               ProcessIndirectWrites();
	void               RunGarbageCollector();
	[[nodiscard]] uint64_t RayQueryUserPointer(const RayTracing::TlasSource& source, std::span<const uint32_t> user);
	void NoteHleTlas(uint64_t header, uint64_t size, std::vector<uint64_t> blases);
	void ForgetHleTlas(uint64_t header);
	void NoteGuestBvhMemory(uint64_t address, uint64_t size);

	void AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void TriggerInterrupt(int event_id, uint32_t context_id);

private:
	friend struct BufferCacheTestAccess;
	friend class BufferCache;
	void ProfileFlip() noexcept;
	void QueueReplayedWrite(uint64_t vaddr, uint64_t size) noexcept;
	void QueueCompletionReplay(uint64_t vaddr, uint64_t size) noexcept;
	void ApplyTakenReplayedWrites(std::vector<std::pair<uint64_t, uint64_t>>& writes, bool early);
	static constexpr size_t ReplayedBloomWords     = 4;
	static constexpr size_t ReplayedBatchThreshold = 512;
	static constexpr uint32_t ReplayedPageBit(uint64_t page) noexcept {
		return static_cast<uint32_t>((page * 0x9e3779b97f4a7c15ull) >> 56u);
	}
	void MarkReplayedBloomLocked(uint64_t vaddr, uint64_t size) noexcept;
	void ClearReplayedBloomLocked() noexcept;
	[[nodiscard]] bool MayHaveReplayedWrites(uint64_t vaddr, uint64_t size) const noexcept;
	void DropReplayedWrites(uint64_t vaddr, uint64_t size) noexcept;
	void NoteCompletionWrite(uint64_t vaddr, uint64_t size, bool note_texture = true) noexcept;
	bool ReserveMirrorRange(uint64_t address, uint64_t size);
	[[nodiscard]] bool RayQueryMemoryReadable(uint64_t address, uint64_t size);
	void CacheTlasMemory(const ShaderStageRuntime& runtime);
	void CacheTlasMemory(const ShaderStageRuntime& runtime, const RayTracing::TlasSource& source, bool note_instances);
	[[nodiscard]] bool SynchronizeDmaReach(std::span<const ShaderStageRuntime* const> stages, bool bind_spans,
	                                       BdaFullSyncCause* cause = nullptr);
	[[nodiscard]] BdaFullSyncCause::RecordReachFailure AddRecordReach(const ShaderStageRuntime& runtime);
	[[nodiscard]] bool AddRayTracingReach(const ShaderStageRuntime& runtime);
	[[nodiscard]] bool RayQueryTableVsharp(const ShaderStageRuntime& runtime, uint32_t table,
	                                       ShaderBufferResource& vsharp);
	[[nodiscard]] bool GuestTlasHeader(const ShaderStageRuntime& runtime, const RayTracing::TlasSource& source,
	                                   uint64_t& header, uint64_t& header_at);
	[[nodiscard]] bool GuestBlasMemory(uint64_t blas, uint64_t& size);
	[[nodiscard]] bool AddBufferTable(const ShaderBufferResource& table);

	struct InterruptEqRegistration {
		LibKernel::EventQueue::KernelEqueue eq       = LibKernel::EventQueue::KERNEL_EQUEUE_INVALID;
		int                                 event_id = 0;
	};

	bool CloseGuestMemory(std::chrono::steady_clock::time_point deadline);
	bool WaitWriteBacks(uint64_t vaddr, uint64_t size);

	struct OwnedSubsystems {
		RenderExecutor   render_executor;
		CommandScheduler command_scheduler;
		DescriptorHeap   descriptor_heap;
		SamplerCache     sampler_cache;
		PageManager      page_manager;
		BufferCache      buffer_cache;
		TextureCache     texture_cache;

		OwnedSubsystems(RenderContext& owner, GraphicContext& graphics);
	};

	GraphicContext&                  m_graphics;
	Common::Mutex                    m_mutex;
	std::unique_ptr<OwnedSubsystems> m_subsystems;
	RenderExecutor&                  m_render_executor;
	CommandScheduler&                m_command_scheduler;
	DescriptorHeap&                  m_descriptor_heap;
	SamplerCache&                    m_sampler_cache;
	PageManager&                     m_page_manager;
	BufferCache&                     m_buffer_cache;
	TextureCache&                    m_texture_cache;
	std::unique_ptr<ImageHeap>       m_image_heap_storage;
	ImageHeap&                       m_image_heap;
	std::unique_ptr<PipelineCache>   m_pipeline_cache_storage;
	PipelineCache&                   m_pipeline_cache;
	std::atomic<uint8_t>      m_first_guest_commands {0};
	StrictWatch               m_strict_watch {m_page_manager};
	UniformBackingCache       m_uniform_backing {m_page_manager};
	IndirectWriteTables       m_indirect_write_tables {*this};
	OcclusionQueries          m_occlusion_queries {*this};
	LodStatsCounter           m_lod_stats {*this};
	mutable std::shared_mutex m_mapped_ranges_mutex;
	std::shared_timed_mutex   m_teardown_mutex;
	std::shared_timed_mutex   m_fault_mutex;
	std::atomic<bool>         m_memory_closed {false};
	std::atomic<bool>         m_reported_cancelled_readback {false};
	std::atomic<bool>         m_faults_closed {false};
	std::atomic<bool>         m_device_released {false};
	std::mutex                m_replayed_writes_mutex;
	std::vector<std::pair<uint64_t, uint64_t>> m_replayed_writes;
	std::vector<std::pair<uint64_t, uint64_t>> m_completion_replays;
	std::vector<std::pair<uint64_t, uint64_t>> m_replayed_invalidations;
	std::atomic<size_t>       m_replayed_writes_queued {0};
	std::array<std::atomic<uint64_t>, ReplayedBloomWords> m_replayed_page_bloom {};
	std::atomic<int64_t>      m_replayed_writes_oldest_ns {0};
	bool                      m_replayed_writes_posted = false;
	RangeSet                  m_mapped_ranges;
	uint64_t                  m_mapped_ranges_version = 0;
	std::atomic<uint64_t>     m_mapping_epoch {0};
	std::vector<std::pair<uint64_t, uint64_t>> m_bda_mapped_since_sync;
	struct UnmapEntry {
		uint64_t version = 0, vaddr = 0, size = 0;
	};
	std::deque<UnmapEntry> m_unmap_log;
	uint64_t               m_unmap_log_floor = 0;
	uint64_t               m_frame_number    = 0;
#if defined(ANYPS5_KYTY)
	std::atomic<uint64_t> m_flip_number {0};
#endif
	std::vector<std::pair<uint64_t, uint64_t>> m_dma_spans;
	std::vector<std::pair<uint64_t, uint64_t>> m_table_runs;
	struct HleTlas {
		uint64_t              header = 0;
		uint64_t              size   = 0;
		std::vector<uint64_t> blases;
	};
	std::vector<HleTlas>         m_hle_tlases;
	std::map<uint64_t, uint64_t> m_guest_bvh_memory;
	struct BufferTable {
		uint64_t                address = 0;
		std::vector<uint8_t>    copy;
		RangeSet                ranges;
		BufferCache::SetRegions regions;
		std::array<uint64_t, 3> compared_in {};
		std::array<uint64_t, 3> synced_in {};
		std::array<uint64_t, 3> bound_in {UINT64_MAX, UINT64_MAX, UINT64_MAX};
		uint32_t                replaced = 0;
		std::vector<std::pair<uint64_t, uint64_t>> written;
	};
	[[nodiscard]] std::array<uint64_t, 3> ReachLayout() const {
		return {m_bda_generation.load(std::memory_order_acquire), m_buffer_cache.RegisterEpoch(), m_mapped_ranges_version};
	}
	std::vector<std::unique_ptr<BufferTable>> m_buffer_tables;
	std::vector<BufferTable*> m_dma_sets;
	std::vector<uint64_t>     m_walk_blases;
	std::array<uint64_t, 3> m_bda_sync_epochs {UINT64_MAX, UINT64_MAX, UINT64_MAX};
	std::atomic<uint64_t> m_bda_generation {1};
	uint64_t m_bda_synced_generation = 0;
	uint64_t m_bda_unbounded_ops = 0;
	bool m_first_bda_expansion_reported = false;
	struct TracedProgram {
		uint64_t unbounded_ops = 0;
		uint8_t  recent        = 0;
	};
	std::map<uint64_t, TracedProgram> m_traced_programs;
	uint64_t m_bda_submit            = UINT64_MAX;
	uint64_t m_pass_sync_submit      = UINT64_MAX;
	std::atomic<uint64_t> m_pass_sync_epoch {1};
	std::unique_ptr<GuestGpu> m_gpu;
	VideoOut::VideoOutDriver* m_video_out = nullptr;
	bool                      m_fault_process_pending = false;
	bool                      m_hack_marks_pending    = false;
	bool                      m_use_scan_pending      = false;
	uint32_t                  m_use_scan_countdown    = 0;

	std::unique_ptr<RayTracing> m_ray_tracing;
	std::unique_ptr<FrameGpuTimer> m_frame_gpu_timer;

	Common::Mutex                        m_interrupt_mutex;
	std::vector<InterruptEqRegistration> m_interrupt_eqs;
};

}

#endif
