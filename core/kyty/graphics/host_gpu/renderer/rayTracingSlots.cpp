#include "graphics/host_gpu/renderer/rayTracing.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "gpu_tiler_shaders/hle_blas_refit_spv.h"
#include "gpu_tiler_shaders/hle_tlas_spv.h"
#include "gpu_tiler_shaders/rt_blas_walk_spv.h"
#include "gpu_tiler_shaders/rt_tlas_walk_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/frameGpuTimer.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>

namespace Libs::Graphics {

namespace {

constexpr uint32_t QueueCapacity    = 1u << 16u;
constexpr uint32_t InstanceCapacity = 1u << 16u;
constexpr uint32_t TableEntries     = 1u << 17u;
constexpr uint32_t SlotCapacity     = 1u << 15u;
constexpr uint32_t MissingCapacity  = 256;
constexpr uint32_t MaxJobs          = 512;
constexpr uint32_t MaxBuildBatches  = 8;
constexpr uint32_t JobCapacity      = MaxJobs * MaxBuildBatches;
constexpr uint32_t HostTableEntries = 1u << 14u;
constexpr uint32_t HostTableProbes  = 32;
constexpr uint32_t LayoutCapacity   = 1u << 16u;
constexpr uint32_t GuestBlasRoot    = 0x25;
constexpr uint32_t ChangedCapacity  = 1024;
constexpr uint32_t PoolCapacity     = 1u << 24u;
constexpr uint64_t PoolQueueMax     = uint64_t {1} << 20u;
constexpr uint64_t BuildScratchSize = uint64_t {64} << 20u;
constexpr uint64_t UploadSize       = uint64_t {64} << 20u;
constexpr uint32_t MaxRetries       = 8;
constexpr uint64_t LateRetryPrepares = 64;
constexpr uint64_t DynamicFrames    = 2;
constexpr uint32_t PhaseStamps      = 5;
constexpr uint32_t ReadbackStamps   = PhaseStamps + 2 * MaxBuildBatches;
constexpr uint64_t EvictScanPrepares = 8;
constexpr uint32_t MaxEvictions     = 256;
constexpr uint64_t MaxSlotTriangles = uint64_t {1} << 21u;
constexpr uint64_t BuildVerticesSize = MaxSlotTriangles * 36 + 512;
constexpr uint64_t MaxSlotBytes     = uint64_t {256} << 20u;
constexpr uint64_t LruMinAge        = 60;
constexpr uint64_t DefragMinWaste   = uint64_t {192} << 20u;
constexpr uint32_t MaxMoves         = 8;
constexpr uint64_t DefragMaxPrepares = 2048;
constexpr uint64_t DefragRest       = 1024;
constexpr uint64_t BudgetMin        = uint64_t {512} << 20u;
constexpr uint64_t BudgetMax        = uint64_t {4096} << 20u;
constexpr size_t   MaxRetryKeys     = 4096;
constexpr uint64_t TableTombstone   = 1;
constexpr uint32_t MaxCompactQueriesPerReadback = 256;
constexpr size_t   MaxCompactQueue              = 1024;
constexpr uint32_t MaxCompactionsPerPrepare     = 16;
constexpr uint64_t MaxCompactBytesPerPrepare    = uint64_t {64} << 20u;

constexpr uint32_t StateSize      = 96;
constexpr uint32_t MissingStride  = 48;
constexpr uint32_t JobStride      = 80;
constexpr uint32_t SlotStride     = 64;
constexpr uint32_t TableStride    = 16;
constexpr uint32_t ContextStride  = 128;
constexpr uint32_t ContextValidAt = 36;
constexpr uint32_t InstanceStride = 64;

constexpr uint32_t ModeCount  = 0;
constexpr uint32_t ModeBuild  = 1;
constexpr uint32_t ModeVerify = 2;
constexpr uint32_t ModeGather = 3;
constexpr uint32_t MaxGathers = 30;
constexpr uint64_t DecompressBytesPerTriangle = 32;

struct RtState {
	uint64_t header_va;
	uint64_t instance_base;
	uint32_t node_limit;
	uint32_t instance_count;
	uint32_t box_count;
	uint32_t overflow;
	uint32_t missing_count;
	uint32_t dispatch[3];
	uint32_t unknown_blas;
	uint32_t inactive;
	uint32_t max_depth;
	uint32_t verify_count;
	uint32_t verify[3];
	uint32_t changed_count;
	uint32_t pool_cursor;
	uint32_t pool_overflow;
	uint64_t exact_context;
};
static_assert(sizeof(RtState) == StateSize);
constexpr uint32_t StateDispatch = offsetof(RtState, dispatch);
constexpr uint32_t StateVerify   = offsetof(RtState, verify);
constexpr uint32_t StateUnmapped = 4u;
constexpr uint32_t StateFull = 3u;

constexpr uint64_t ReadbackMissing   = StateSize;
constexpr uint64_t ReadbackChanged   = ReadbackMissing + uint64_t {MissingCapacity} * MissingStride;
constexpr uint64_t ReadbackUsed      = ReadbackChanged + uint64_t {ChangedCapacity} * 4;
constexpr uint64_t ReadbackSize      = ReadbackUsed + uint64_t {SlotCapacity} * 4;
constexpr uint64_t BuildReadbackSize = uint64_t {JobCapacity} * JobStride;

constexpr uint32_t HeaderInState = 0xffffffffu;

constexpr uint32_t WalkBindings = 1;

struct TlasPush {
	uint64_t user_ptr_va;
	uint64_t state;
	uint64_t queue;
	uint64_t instance_nodes;
	uint64_t instances;
	uint64_t table;
	uint64_t slots;
	uint64_t missing;
	uint64_t context;
	uint64_t tlas_address;
	uint64_t verify_list;
	uint32_t header_offset;
	uint32_t root;
	uint32_t instance_capacity;
	uint32_t table_mask;
	uint32_t prepare_id;
	uint32_t verify;
	std::array<uint32_t, 4> layout;
};
static_assert(sizeof(TlasPush) == 128 && offsetof(TlasPush, layout) % 16 == 0);

struct HleTlasPush {
	uint64_t input_va;
	uint64_t header_va;
	uint64_t scratch;
	uint32_t count;
	uint32_t stride;
	uint32_t format;
	uint32_t padding;
};
static_assert(sizeof(HleTlasPush) == 40);

constexpr uint64_t HleTlasScratchSize = uint64_t {4096 + 1365} * 32;

struct HleRefitPush {
	uint64_t jobs;
	uint64_t pool;
	uint64_t state;
	uint32_t mode;
	uint32_t job_count;
	uint32_t pool_capacity;
	uint32_t layout;
};

constexpr uint32_t HleRefitGeometryStride = 96;
constexpr uint32_t HleRefitBlasStride     = 16;
constexpr uint64_t HleRefitJobsSize       = uint64_t {4} << 20u;
constexpr uint32_t HleRefitPoolCapacity   = 1u << 22u;
constexpr uint32_t HleRefitStateSize      = 16;

struct BlasPush {
	uint64_t jobs;
	uint64_t pool;
	uint64_t slots;
	uint64_t state;
	uint64_t changed;
	uint32_t mode;
	uint32_t pool_capacity;
	uint32_t job_count;
	uint32_t changed_capacity;
	uint32_t prepare_id;
	uint32_t flags;
};

constexpr uint32_t IncompleteWalksNoted = 64;
constexpr uint32_t BlasNodeCountAt80 = 1;
constexpr uint32_t TlasNodeCountBit  = 29;
constexpr uint32_t BlasNodeCountBit  = 31;
constexpr uint32_t BlasPsrHeader     = 2;

constexpr uint64_t AlphaRecordsOffset(uint32_t capacity0, uint32_t capacity1) {
	return ((uint64_t {capacity0} + capacity1) * 16 + 31u) & ~uint64_t {31};
}

struct Job {
	uint64_t blas_va;
	uint32_t root;
	uint32_t slot;
	uint64_t vertices0;
	uint64_t vertices1;
	uint64_t entries;
	uint32_t capacity0;
	uint32_t capacity1;
	uint32_t result;
	uint32_t header_layout;
	uint64_t layout;
	uint32_t layout_count;
	uint32_t mismatches;
	uint32_t leaves;
	uint32_t pad2;
};

constexpr uint32_t JobLayoutMismatch = 16;
constexpr uint32_t JobLayoutStale    = 32;

uint32_t TableHash(uint64_t key) {
	return static_cast<uint32_t>(key >> 6u) * 0x9e3779b1u ^ static_cast<uint32_t>(key >> 32u) * 0x85ebca6bu;
}
static_assert(sizeof(Job) == JobStride);

struct SlotInfo {
	uint64_t as_address;
	uint64_t entry_table;
	uint32_t capacity0;
	uint32_t capacity1;
	uint32_t count0;
	uint32_t count1;
	uint32_t signature;
	uint32_t state;
	uint64_t blas_va;
	uint32_t root;
	uint32_t stamp;
	uint32_t leaf_count;
	uint32_t rebase;
};
static_assert(sizeof(SlotInfo) == SlotStride);

struct MissingEntry {
	uint64_t blas_va;
	uint32_t root;
	uint32_t table_index;
	uint32_t leaf_count;
	uint32_t box_count;
	uint32_t opaque_count;
	uint32_t alpha_count;
	uint32_t node_limit;
	uint32_t flags;
	uint32_t pad[2];
};
static_assert(sizeof(MissingEntry) == MissingStride);

constexpr vk::BufferUsageFlags DataFlags =
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress |
    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc |
    vk::BufferUsageFlagBits::eIndirectBuffer;
constexpr vk::BufferUsageFlags AsFlags =
    DataFlags | vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
    vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR;

constexpr vk::PipelineStageFlags2 AsBuildStage =
    vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;

void StampBuild(const CommandRecorder& command) {
	if (Common::FrameProfile::GpuOps()) [[unlikely]] {
		FrameGpuTimer::StampActive(command, Common::FrameProfile::GpuOp::Other);
	}
}

void MemoryBarrier(const CommandRecorder& command, vk::PipelineStageFlags2 src_stages,
                   vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stages,
                   vk::AccessFlags2 dst_access) {
	vk::MemoryBarrier2 barrier {};
	barrier.srcStageMask  = src_stages;
	barrier.srcAccessMask = src_access;
	barrier.dstStageMask  = dst_stages;
	barrier.dstAccessMask = dst_access;
	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
}

void UpdateBuffer(CommandRecorder& command, CommandScheduler& scheduler, StreamBuffer& upload,
                  vk::Buffer buffer, uint64_t offset, const void* data, uint32_t size) {
	EXIT_IF(size == 0 || size > 65536 || (size & 3u) != 0 || (offset & 3u) != 0);
	const auto src_offset = upload.Copy(data, size, 4);
	command               = scheduler.Current().Handle();
	const vk::BufferCopy region {src_offset, offset, size};
	command.copyBuffer(upload.Handle(), buffer, 1, &region);
}

constexpr vk::BuildAccelerationStructureFlagsKHR BlasFlags =
    vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace |
    vk::BuildAccelerationStructureFlagBitsKHR::eAllowCompaction;
constexpr vk::BuildAccelerationStructureFlagsKHR FastBlasFlags =
    vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild;

vk::AccelerationStructureGeometryKHR TriangleGeometry(uint64_t address, uint32_t capacity,
                                                      bool opaque) {
	vk::AccelerationStructureGeometryKHR geometry {};
	geometry.geometryType = vk::GeometryTypeKHR::eTriangles;
	geometry.flags        = opaque ? vk::GeometryFlagBitsKHR::eOpaque
	                               : vk::GeometryFlagBitsKHR::eNoDuplicateAnyHitInvocation;
	auto& triangles                    = geometry.geometry.triangles;
	triangles.sType                    = vk::StructureType::eAccelerationStructureGeometryTrianglesDataKHR;
	triangles.vertexFormat             = vk::Format::eR32G32B32Sfloat;
	triangles.vertexData.deviceAddress = address;
	triangles.vertexStride             = 12;
	triangles.maxVertex                = capacity * 3 - 1;
	triangles.indexType                = vk::IndexType::eNoneKHR;
	return geometry;
}

}

namespace {
std::atomic<bool> g_device_support {false};

struct RtCounter {
	std::atomic<uint64_t> total {0};
	uint64_t              reported = 0;

	void Add() noexcept { total.store(total.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }
	void Add(uint64_t count) noexcept { total.fetch_add(count, std::memory_order_relaxed); }
	uint64_t TakeDelta() noexcept {
		const auto now   = total.load(std::memory_order_relaxed);
		const auto delta = now - reported;
		reported         = now;
		return delta;
	}
};

constexpr int64_t RtSummaryNs = 10000000000;

struct RtStats {
	RtCounter native;
	std::array<RtCounter, static_cast<size_t>(RayTracing::GuestDispatch::Count)>             guest;
	std::array<std::atomic<uint64_t>, static_cast<size_t>(RayTracing::GuestDispatch::Count)> last_guest {};
	uint32_t                                                                                        guest_calls = 0;
	RtCounter             walks_null_header;
	RtCounter             walks_bad_header;
	std::atomic<uint64_t> last_unpublished {0};
	RtCounter             walks_uncached;
	std::atomic<uint64_t> last_uncached {0};
	RtCounter             walks_overflow;
	std::atomic<uint64_t> last_overflow {0};
	std::atomic<uint32_t> last_overflow_instances {0};
	std::atomic<uint32_t> last_overflow_capacity {0};
	std::atomic<uint32_t> last_overflow_boxes {0};
	RtCounter             walks_incomplete;
	RtCounter             incomplete_instances;
	std::atomic<uint64_t> last_incomplete {0};
	std::atomic<uint64_t>                guest_rays {0};
	uint64_t                             guest_rays_reported = 0;
	std::atomic<uint64_t>                last_guest_rays {0};
	RtCounter                            oracle_returned;
	RtCounter                            oracle_rays;
	RtCounter                            oracle_candidates;
	RtCounter                            oracle_rounds;
	RtCounter                            oracle_waves;
	std::atomic<uint64_t>                last_oracle_returned {0};
	std::atomic<uint64_t>                last_oracle {0};
	ShaderRecompiler::RayTracingPrograms programs_reported {};
	std::atomic<int64_t>                 next_summary_ns {0};
};

RtStats g_rt_stats;

struct PrepareStats {
	RtCounter             prepares;
	RtCounter             verified;
	RtCounter             builds;
	RtCounter             fast_builds;
	RtCounter             gathers;
	RtCounter             triangles;
	RtCounter             deferred;
	RtCounter             changed;
	RtCounter             missing;
	RtCounter             created;
	RtCounter             refused;
	RtCounter             retries;
	RtCounter             count_overflows;
	RtCounter             job_overflows;
	RtCounter             incomplete;
	RtCounter             guest_builds;
	RtCounter             guest_rebuilds;
	RtCounter             decompressed;
	RtCounter             decompressed_again;
	RtCounter             guest_refits;
	RtCounter             host_created;
	RtCounter             instances;
	RtCounter             walks;
	RtCounter             timed;
	std::array<RtCounter, PhaseStamps - 1> phase_ns;
	RtCounter             build_ns;
	std::atomic<uint64_t> arena_used {0};
	std::atomic<uint64_t> arena_local {0};
	std::atomic<uint64_t> arena_host {0};
	std::atomic<uint32_t> instances_max {0};
	std::atomic<uint64_t> largest_refused {0};
	std::atomic<uint32_t> unknown_max {0};
	std::atomic<uint32_t> dynamic {0};
	std::atomic<int64_t>  next_ns {0};
};

PrepareStats g_prepare_stats;

bool PrepareLogEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_RT_PREPARE_LOG");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

void SummarizePreparations(uint64_t frame) {
	if (!PrepareLogEnabled()) return;
	auto&      stats = g_prepare_stats;
	const auto now   = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
	auto next = stats.next_ns.load(std::memory_order_relaxed);
	if (now < next || !stats.next_ns.compare_exchange_strong(next, now + RtSummaryNs) || next == 0) {
		return;
	}
	const auto prepares = stats.prepares.TakeDelta();
	if (prepares == 0) return;
	const auto walks     = stats.walks.TakeDelta();
	const auto instances = stats.instances.TakeDelta();
	const auto setup_ns  = stats.phase_ns[0].TakeDelta();
	const auto build_ns  = std::min(setup_ns, stats.build_ns.TakeDelta());
	constexpr uint64_t MiB = uint64_t {1} << 20u;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[RT] preparations of the last 10 s (frame {}): {} prepares, {} BLAS verifications, {} BLAS builds ({} built "
	    "for speed, {} gathers, {} triangles), {} rebuilds deferred to the next frame, {} dynamic BLASes, {} changed, "
	    "{} missing reported, {} created, {} refused (largest {} triangles), {} retries, {} count overflows, {} build "
	    "overflows, {} incomplete walks (up to {} instances without a built BLAS); guest: {} BLAS builds at new "
	    "addresses, {} rebuilds in place, {} BLASes decompressed, {} decompressed again, {} refits; {} host slots "
	    "created from them; TLAS walks: {}, {} instances on average, {} at most; GPU time of {} timed preparations: "
	    "{:.1f} ms setup and BLAS walks, {:.1f} ms BLAS builds, {:.1f} ms TLAS walk, {:.1f} ms BLAS verification and "
	    "TLAS build, {:.1f} ms readback copies; BLAS arena: {} MiB used, {} MiB in VRAM, {} MiB in host memory\n",
	    frame, prepares, stats.verified.TakeDelta(), stats.builds.TakeDelta(), stats.fast_builds.TakeDelta(),
	    stats.gathers.TakeDelta(), stats.triangles.TakeDelta(), stats.deferred.TakeDelta(),
	    stats.dynamic.load(std::memory_order_relaxed),
	    stats.changed.TakeDelta(), stats.missing.TakeDelta(), stats.created.TakeDelta(), stats.refused.TakeDelta(),
	    stats.largest_refused.exchange(0, std::memory_order_relaxed), stats.retries.TakeDelta(),
	    stats.count_overflows.TakeDelta(), stats.job_overflows.TakeDelta(), stats.incomplete.TakeDelta(),
	    stats.unknown_max.exchange(0, std::memory_order_relaxed), stats.guest_builds.TakeDelta(),
	    stats.guest_rebuilds.TakeDelta(), stats.decompressed.TakeDelta(), stats.decompressed_again.TakeDelta(),
	    stats.guest_refits.TakeDelta(), stats.host_created.TakeDelta(), walks,
	    walks == 0 ? uint64_t {0} : instances / walks, stats.instances_max.exchange(0, std::memory_order_relaxed),
	    stats.timed.TakeDelta(), static_cast<double>(setup_ns - build_ns) / 1e6, static_cast<double>(build_ns) / 1e6,
	    static_cast<double>(stats.phase_ns[1].TakeDelta()) / 1e6, static_cast<double>(stats.phase_ns[2].TakeDelta()) / 1e6,
	    static_cast<double>(stats.phase_ns[3].TakeDelta()) / 1e6,
	    stats.arena_used.load(std::memory_order_relaxed) / MiB, stats.arena_local.load(std::memory_order_relaxed) / MiB,
	    stats.arena_host.load(std::memory_order_relaxed) / MiB));
}

std::string RtShader(uint64_t shader_hash) {
	return shader_hash == 0 ? std::string("unknown") : fmt::format("0x{:016x}", shader_hash);
}

void SummarizeRayTracing() {
	if (!Config::RayTracingStatsEnabled()) return;
	auto&      stats = g_rt_stats;
	const auto now   = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
	auto next = stats.next_summary_ns.load(std::memory_order_relaxed);
	if (now < next || !stats.next_summary_ns.compare_exchange_strong(next, now + RtSummaryNs)) {
		return;
	}
	using Kind           = RayTracing::GuestDispatch;
	const auto native    = stats.native.TakeDelta();
	const auto guest     = [&](Kind kind) { return stats.guest[static_cast<size_t>(kind)].TakeDelta(); };
	const auto last      = [&](Kind kind) {
		return RtShader(stats.last_guest[static_cast<size_t>(kind)].load(std::memory_order_relaxed));
	};
	const auto empty       = guest(Kind::Empty);
	const auto null_header = stats.walks_null_header.TakeDelta();
	const auto bad_header  = stats.walks_bad_header.TakeDelta();
	const auto uncached    = stats.walks_uncached.TakeDelta();
	const auto overflow    = stats.walks_overflow.TakeDelta();
	const auto incomplete  = stats.walks_incomplete.TakeDelta();
	const auto missing     = stats.incomplete_instances.TakeDelta();
	const auto unpublished = null_header + bad_header;
	const auto rays_total = stats.guest_rays.load(std::memory_order_relaxed);
	const auto rays       = rays_total - stats.guest_rays_reported;
	stats.guest_rays_reported  = rays_total;
	const auto oracle_returned   = stats.oracle_returned.TakeDelta();
	const auto oracle_rays       = stats.oracle_rays.TakeDelta();
	const auto oracle_candidates = stats.oracle_candidates.TakeDelta();
	const auto oracle_rounds     = stats.oracle_rounds.TakeDelta();
	const auto oracle_waves      = stats.oracle_waves.TakeDelta();
	const auto oracle            = oracle_returned + oracle_rays + oracle_candidates + oracle_rounds + oracle_waves;
	const auto programs         = ShaderRecompiler::GetRayTracingPrograms();
	const auto new_empty        = programs.empty - stats.programs_reported.empty;
	const auto new_always_guest = programs.always_guest - stats.programs_reported.always_guest;
	const auto new_pixel_guest  = programs.pixel_guest - stats.programs_reported.pixel_guest;
	stats.programs_reported     = programs;
	if (next == 0 || empty + unpublished + uncached + overflow + incomplete + rays + oracle + new_empty +
	                         new_always_guest + new_pixel_guest ==
	                     0) {
		return;
	}
	const auto log = [](const std::string& line) { ::Log::WriteToConsoleAndLog(line + "\n"); };
	log(fmt::format("[RT] summary of the last 10 s: {} dispatches traced through host TLASes, {} ran empty",
	                native, empty));
	if (empty != 0) {
		log(fmt::format("[RT]   {} of programs that no form nor host query serves: their box intersections had no child "
		                "(last cs {})",
		                empty, last(Kind::Empty)));
	}
	if (unpublished != 0) {
		log(fmt::format("[RT]   {} TLAS walks published no context ({} with a null header, {} with a header that is "
		                "not a TLAS; last cs {}): the rays of their dispatches missed",
		                unpublished, null_header, bad_header,
		                RtShader(stats.last_unpublished.load(std::memory_order_relaxed))));
	}
	if (uncached != 0) {
		log(fmt::format("[RT]   {} TLAS walks found TLAS memory not cached yet (last cs {}): counted as incomplete "
		                "walks, cached for the next walks",
		                uncached, RtShader(stats.last_uncached.load(std::memory_order_relaxed))));
	}
	if (overflow != 0) {
		log(fmt::format("[RT]   {} TLAS walks found more box nodes or instances than the host structures hold "
		                "(last cs {}: {} instances for {} host slots, {} box nodes for {}): counted as incomplete walks",
		                overflow, RtShader(stats.last_overflow.load(std::memory_order_relaxed)),
		                stats.last_overflow_instances.load(std::memory_order_relaxed),
		                stats.last_overflow_capacity.load(std::memory_order_relaxed),
		                stats.last_overflow_boxes.load(std::memory_order_relaxed), QueueCapacity));
	}
	if (incomplete != 0) {
		log(fmt::format("[RT]   {} TLAS walks were incomplete, with {} instances whose BLAS the host has not built yet, "
		                "TLAS memory not cached yet or a full host structure (last cs {}): their contexts were published, "
		                "and their rays missed what the host structures left out",
		                incomplete, missing, RtShader(stats.last_incomplete.load(std::memory_order_relaxed))));
	}
	if (rays != 0) {
		log(fmt::format("[RT]   {} rays had no host context or host service and missed (last cs {})", rays,
		                RtShader(stats.last_guest_rays.load(std::memory_order_relaxed))));
	}
	if (oracle != 0) {
		const auto per = [](uint64_t part, uint64_t whole) {
			return whole != 0 ? static_cast<double>(part) / static_cast<double>(whole) : 0.0;
		};
		log(fmt::format("[RT]   oracle: {} rays answered from host ray queries (last cs {}), {:.2f} candidates per ray, "
		                "{:.2f} resume rounds per wave, {} box intersections the walk did not descend: no host context, or a node "
		                "outside the proposed BLAS (last cs {})",
		                oracle_rays, RtShader(stats.last_oracle.load(std::memory_order_relaxed)),
		                per(oracle_candidates, oracle_rays), per(oracle_rounds, oracle_waves), oracle_returned,
		                RtShader(stats.last_oracle_returned.load(std::memory_order_relaxed))));
	}
	if (new_empty + new_always_guest + new_pixel_guest != 0) {
		log(fmt::format("[RT]   programs compiled so far: {} traced natively, {} with BVH walks that run empty (last {}), "
		                "{} with form sites that leave lanes to the guest walk (last cs {}), {} pixel programs kept on the guest "
		                "traversal (last ps {})",
		                programs.native, programs.empty, RtShader(programs.last_empty), programs.always_guest,
		                RtShader(programs.last_always_guest), programs.pixel_guest, RtShader(programs.last_pixel_guest)));
	}
}
}

void RayTracing::NoteGuestDispatch(GuestDispatch kind, uint64_t shader_hash) noexcept {
	auto& stats = g_rt_stats;
	stats.guest[static_cast<size_t>(kind)].Add();
	stats.last_guest[static_cast<size_t>(kind)].store(shader_hash, std::memory_order_relaxed);
	if ((++stats.guest_calls & 63u) == 0) {
		SummarizeRayTracing();
	}
}

void RayTracing::NoteOracle(uint64_t shader_hash, const OracleCounts& counts) {
	auto& stats = g_rt_stats;
	stats.oracle_returned.Add(counts.returned);
	stats.oracle_rays.Add(counts.rays);
	stats.oracle_candidates.Add(counts.candidates);
	stats.oracle_rounds.Add(counts.rounds);
	stats.oracle_waves.Add(counts.waves);
	stats.last_oracle.store(shader_hash, std::memory_order_relaxed);
	if (counts.returned != 0) {
		stats.last_oracle_returned.store(shader_hash, std::memory_order_relaxed);
	}
	SummarizeRayTracing();
}

void RayTracing::NoteGuestRays(uint64_t shader_hash, uint64_t rays) {
	g_rt_stats.guest_rays.fetch_add(rays, std::memory_order_relaxed);
	g_rt_stats.last_guest_rays.store(shader_hash, std::memory_order_relaxed);
	SummarizeRayTracing();
}

void RayTracing::SetDeviceSupport(bool supported) noexcept {
	g_device_support.store(supported, std::memory_order_relaxed);
}

bool RayTracing::NativeTraversals() noexcept {
	return g_device_support.load(std::memory_order_relaxed);
}

bool RayTracing::FindTlasSource(const ShaderRecompiler::IR::ShaderInfo& info,
                                      TlasSource& source) noexcept {
	if (!info.ray_query || !NativeTraversals()) {
		return false;
	}
	source = {info.ray_query_user_sgpr, info.ray_query_header_offset, info.ray_query_root, info.ray_query_layout,
	          info.ray_query_header_slots, info.ray_query_header_vsharp};
	return true;
}

bool RayTracing::HeaderInUserData(const TlasSource& source) noexcept {
	return source.header_offset == ShaderRecompiler::IR::ShaderInfo::UserDataRayQueryHeader;
}

uint64_t RayTracing::UserPointer(const TlasSource& source, std::span<const uint32_t> user, uint32_t user_base,
                                       const std::function<bool(uint64_t, uint64_t)>& readable) {
	if (!source.program.empty()) {
		if (user_base != 0) {
			return 0;
		}
		const auto read = [&](uint64_t address, uint32_t bytes, uint64_t& value) {
			if (!readable(address, bytes)) {
				return false;
			}
			value = 0;
			std::memcpy(&value, reinterpret_cast<const void*>(address), bytes);
			return true;
		};
		const auto address = ShaderRecompiler::IR::EvaluateHeaderProgram(source.program, user, read).value_or(0);
		return (address & 3u) == 0u ? address : 0;
	}
	const auto index = uint64_t {source.user_sgpr} - user_base;
	if (source.user_sgpr < user_base || index + 1u >= user.size()) {
		return 0;
	}
	auto pointer = uint64_t {user[index]} | (uint64_t {user[index + 1u]} << 32u);
	const auto offset = ShaderRecompiler::IR::ResolveRayQueryUserTable(pointer, source.header_vsharp);
	if (offset == ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot) {
		return pointer;
	}
	if (offset == ShaderRecompiler::IR::ShaderInfo::UserDataRayQueryVsharp) {
		return pointer & ((uint64_t {1} << 48u) - 1u);
	}
	std::array<uint32_t, 2> vsharp {};
	if (pointer > UINT64_MAX - offset || !readable(pointer + offset, sizeof(vsharp))) {
		return 0;
	}
	std::memcpy(vsharp.data(), reinterpret_cast<const void*>(pointer + offset), sizeof(vsharp));
	return uint64_t {vsharp[0]} | (uint64_t {vsharp[1] & 0xffffu} << 32u);
}

static_assert(ShaderRecompiler::IR::MaxRayQuerySources <= RayTracing::MaxContexts);

void RayTracing::InvalidateContext(const CommandRecorder& command, uint32_t context) {
	if (!m_enabled || !m_slots_initialized.load(std::memory_order_acquire) || context >= MaxContexts || m_context_table == nullptr) {
		return;
	}
	constexpr auto context_stages = vk::PipelineStageFlagBits2::eAllGraphics |
	                                  vk::PipelineStageFlagBits2::eComputeShader |
	                                  vk::PipelineStageFlagBits2::eTransfer;
	constexpr auto context_access = vk::AccessFlagBits2::eShaderRead |
	                                  vk::AccessFlagBits2::eShaderWrite |
	                                  vk::AccessFlagBits2::eTransferWrite;
	MemoryBarrier(command, context_stages, context_access, vk::PipelineStageFlagBits2::eTransfer,
	              vk::AccessFlagBits2::eTransferWrite);
	command.fillBuffer(m_context_table->Handle(), uint64_t {context} * ContextStride + ContextValidAt, sizeof(uint32_t), 0);
	MemoryBarrier(command, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
	              context_stages, context_access);
}

RayTracing::TlasSource RayTracing::ExtraTlasSource(const ShaderRecompiler::IR::RayQueryExtraSource& extra) noexcept {
	return {extra.user_sgpr,    extra.header_offset, extra.root, extra.layout,
	        {ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot, ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot},
	        extra.header_vsharp, 0, extra.program};
}

bool RayTracing::FindGuestTlasSource(const ShaderRecompiler::IR::ShaderInfo& info,
                                           TlasSource& source) noexcept {
	if (FindTlasSource(info, source)) {
		return true;
	}
	if (!info.bvh || info.ray_query_layout == std::array<uint32_t, 4> {}) {
		return false;
	}
	source = {info.ray_query_user_sgpr, info.ray_query_header_offset, info.ray_query_root, info.ray_query_layout,
	          {ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot, ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot},
	          info.ray_query_header_vsharp};
	return true;
}

RayTracing::GuestTlas RayTracing::ReadGuestTlas(
    uint64_t header, const TlasSource& source, const std::function<bool(uint64_t, uint64_t)>& readable,
    std::vector<std::pair<uint64_t, uint64_t>>& blases) {
	if (header == 0 || (header & 255u) != 0) {
		return {};
	}
	for (const auto& [known, tlas]: m_guest_tlases) {
		if (known == header) {
			return tlas;
		}
	}
	constexpr uint64_t HeaderSize   = 256;
	constexpr uint64_t AddressLimit = uint64_t {1} << 48u;
	constexpr uint64_t MaxExtent = uint64_t {64} * 1024 * 1024;
	if (header > AddressLimit - 2 * MaxExtent || !readable(header, HeaderSize)) {
		return {};
	}
	const auto load = [](uint64_t address, auto& value) {
		std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
	};
	const auto& layout = source.layout;
	const auto node_limit_at = [&](uint64_t bvh, uint32_t bit) {
		uint32_t count = 0;
		load(bvh + (((layout[3] >> bit) & 1u) != 0 ? 80 : 88), count);
		return ((layout[3] >> bit) & 1u) != 0 ? count - 1u : count;
	};
	const uint32_t node_limit = node_limit_at(header, TlasNodeCountBit);
	uint64_t       instance_offset = 0;
	load(header + ((layout[1] >> 16u) & 15u) * 8u, instance_offset);
	if (node_limit >= QueueCapacity || instance_offset >= MaxExtent || (instance_offset & 3u) != 0) {
		return {};
	}
	const auto nodes_end = header + (uint64_t {node_limit} + 1) * 64;
	if (!readable(header, nodes_end - header)) {
		return {};
	}
	const bool     inline_layout = ((layout[3] >> 19u) & 1u) != 0;
	const uint32_t inline_type   = (layout[3] >> 16u) & 7u;
	std::vector<uint32_t> queue {source.root};
	std::vector<uint32_t> leaves;
	bool                  inline_leaf   = false;
	int64_t               last_instance = -1;
	uint32_t              instances     = 0;
	for (size_t i = 0; i < queue.size() && i <= node_limit; i++) {
		const auto address = header + (uint64_t {queue[i] >> 3u} << 6u);
		if (address + 16 > nodes_end) {
			continue;
		}
		std::array<uint32_t, 4> children {};
		load(address, children);
		for (const auto child: children) {
			const auto type = child & 7u;
			if (child == 0xffffffffu) {
				continue;
			}
			if (type == 4u || type == 5u) {
				queue.push_back(child);
			} else if (type < 4u || (inline_layout && type == inline_type)) {
				instances++;
				if (inline_layout && type == inline_type) {
					inline_leaf = true;
				} else {
					leaves.push_back(child >> 3u);
					last_instance = std::max<int64_t>(last_instance, child >> 3u);
				}
			}
		}
	}
	const auto stride        = uint64_t {128} + ((layout[1] >> 30u) & 3u) * 32u;
	const auto instances_end = header + instance_offset + static_cast<uint64_t>(last_instance + 1) * stride;
	const auto inline_end    = inline_layout ? header + (layout[3] & 0xffu) * 8u + 4u + stride : 0;
	const auto end = std::min(std::max({nodes_end, instances_end, inline_end}), header + MaxExtent);

	std::vector<uint64_t> blas_list;
	const auto            record_blas = [&](uint64_t record) {
		const auto dword = ((layout[1] >> 20u) & 15u) | (((layout[3] >> 20u) & 3u) << 4u);
		if ((dword + 2u) * 4u > (stride > 128u ? 160u : 64u) || !readable(record, (dword + 2u) * 4u)) {
			return;
		}
		std::array<uint32_t, 2> words {};
		load(record + dword * 4u, words);
		const auto blas = ((layout[1] >> 24u) & 1u) != 0
		                      ? (uint64_t {words[0]} | (uint64_t {words[1] & 0x3fffffu} << 32u)) << 3u
		                      : uint64_t {words[0]} | (uint64_t {words[1]} << 32u);
		if (blas != 0 && (blas & 255u) == 0 && blas <= AddressLimit - MaxExtent) {
			blas_list.push_back(blas);
		}
	};
	for (const auto leaf: leaves) {
		record_blas(header + instance_offset + uint64_t {leaf} * stride);
	}
	if (inline_leaf) {
		record_blas(header + (layout[3] & 0xffu) * 8u + ((layout[3] >> 28u) & 1u) * 4u);
	}
	std::sort(blas_list.begin(), blas_list.end());
	blas_list.erase(std::unique(blas_list.begin(), blas_list.end()), blas_list.end());
	for (const auto blas: blas_list) {
		if (blas > UINT64_MAX - MaxExtent || !readable(blas, HeaderSize)) {
			continue;
		}
		const auto limit = node_limit_at(blas, BlasNodeCountBit);
		if (limit >= MaxExtent / 64) {
			continue;
		}
		auto                    blas_end = blas + (uint64_t {limit} + 1) * 64;
		std::array<uint32_t, 2> magic {};
		uint32_t                version = 0;
		uint32_t                table   = 0;
		load(blas, magic);
		load(blas + 252, version);
		load(blas + 40, table);
		if (magic[0] == 0x5f525350u && magic[1] == 0x4c485642u && version == 9u && table < MaxExtent) {
			blas_end = std::max(blas_end, blas + table + (uint64_t {limit} + 1) * 4);
		}
		blases.emplace_back(blas, std::min(blas_end, blas + MaxExtent));
	}
	const GuestTlas tlas {end, instances};
	m_guest_tlases[m_guest_tlas_next++ % m_guest_tlases.size()] = {header, tlas};
	return tlas;
}

RayTracing::Allocation RayTracing::Arena::Allocate(uint64_t size, uint64_t alignment) {
	EXIT_IF(alignment == 0 || alignment > 256 || (256 % alignment) != 0);
	size = (size + 255u) & ~uint64_t {255};
	const auto carve = [&](Chunk& chunk, uint64_t offset, uint64_t length) {
		chunk.free_ranges.erase(offset);
		if (length > size) {
			chunk.free_ranges.emplace(offset + size, length - size);
		}
		chunk.free_bytes -= size;
		m_used += size;
		return Allocation {chunk.buffer.get(), offset, chunk.buffer->BufferDeviceAddress() + offset, size};
	};
	if (size <= ChunkSize / 2) {
		Chunk*   best        = nullptr;
		uint64_t best_offset = 0;
		uint64_t best_length = 0;
		const auto better = [&](const Chunk& chunk) {
			if (best == nullptr || chunk.local != best->local) {
				return best == nullptr || chunk.local;
			}
			return chunk.free_bytes < best->free_bytes;
		};
		for (auto& chunk: m_chunks) {
			if (chunk->dedicated || chunk->buffer.get() == m_draining || chunk->free_bytes < size || !better(*chunk)) {
				continue;
			}
			uint64_t offset = 0;
			uint64_t length = UINT64_MAX;
			for (const auto& [range_offset, range_length]: chunk->free_ranges) {
				if (range_length >= size && range_length < length) {
					offset = range_offset;
					length = range_length;
				}
			}
			if (length != UINT64_MAX) {
				best        = chunk.get();
				best_offset = offset;
				best_length = length;
			}
		}
		if (best != nullptr) {
			return carve(*best, best_offset, best_length);
		}
	}
	auto chunk       = std::make_unique<Chunk>();
	chunk->dedicated = size > ChunkSize / 2;
	chunk->buffer    = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
	                                            AsFlags, chunk->dedicated ? size : ChunkSize, MemoryTelemetry::Kind::Blas);
	chunk->free_ranges.emplace(0, chunk->buffer->Size());
	chunk->free_bytes = chunk->buffer->Size();
	chunk->local      = chunk->buffer->IsDeviceLocal();
	m_reserved += chunk->buffer->Size();
	m_local_reserved += chunk->local ? chunk->buffer->Size() : 0;
	m_chunks.push_back(std::move(chunk));
	return carve(*m_chunks.back(), 0, m_chunks.back()->buffer->Size());
}

void RayTracing::Arena::Free(const Allocation& allocation) {
	if (allocation.buffer == nullptr) {
		return;
	}
	const auto it = std::find_if(m_chunks.begin(), m_chunks.end(), [&](const auto& chunk) {
		return chunk->buffer.get() == allocation.buffer;
	});
	EXIT_IF(it == m_chunks.end());
	auto& chunk  = **it;
	auto  offset = allocation.offset;
	auto  length = allocation.size;
	m_used -= length;
	chunk.free_bytes += length;
	auto next = chunk.free_ranges.lower_bound(offset);
	if (next != chunk.free_ranges.end() && offset + length == next->first) {
		length += next->second;
		next = chunk.free_ranges.erase(next);
	}
	if (next != chunk.free_ranges.begin()) {
		const auto previous = std::prev(next);
		if (previous->first + previous->second == offset) {
			offset = previous->first;
			length += previous->second;
			chunk.free_ranges.erase(previous);
		}
	}
	chunk.free_ranges.emplace(offset, length);
	if (chunk.free_bytes == chunk.buffer->Size()) {
		const auto empty = std::count_if(m_chunks.begin(), m_chunks.end(), [](const auto& c) {
			return !c->dedicated && c->free_bytes == c->buffer->Size();
		});
		if (chunk.dedicated || chunk.buffer.get() == m_draining || empty > 1) {
			if (chunk.buffer.get() == m_draining) {
				m_draining = nullptr;
			}
			m_reserved -= chunk.buffer->Size();
			m_local_reserved -= chunk.local ? chunk.buffer->Size() : 0;
			m_chunks.erase(it);
		}
	}
}

bool RayTracing::Arena::BeginDrain() {
	uint64_t total_free = 0;
	for (const auto& chunk: m_chunks) {
		if (!chunk->dedicated) {
			total_free += chunk->free_bytes;
		}
	}
	const Chunk* best      = nullptr;
	uint64_t     best_used = 0;
	for (const auto& chunk: m_chunks) {
		const auto used = chunk->buffer->Size() - chunk->free_bytes;
		if (chunk->dedicated || used == 0 || (best != nullptr && used >= best_used)) {
			continue;
		}
		if (total_free - chunk->free_bytes < used + ChunkSize / 4) {
			continue;
		}
		best      = chunk.get();
		best_used = used;
	}
	m_draining = best != nullptr ? best->buffer.get() : nullptr;
	return best != nullptr;
}

void RayTracing::InitializeSlots() {
	m_enabled = m_graphics.ray_query_enabled || m_graphics.native_ray_tracing_enabled;
	if (!m_enabled) {
		return;
	}
	if (const char* limit = std::getenv("KYTY_RT_ARENA_MB"); limit != nullptr && limit[0] != 0) {
		m_budget = std::strtoull(limit, nullptr, 10) << 20u;
	} else {
		const auto& memory = m_graphics.physical_device_memory_properties;
		uint64_t    heap   = 0;
		for (uint32_t i = 0; i < memory.memoryHeapCount; i++) {
			if (memory.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
				heap = std::max<uint64_t>(heap, memory.memoryHeaps[i].size);
			}
		}
		m_budget = std::clamp(heap / 4, BudgetMin, BudgetMax);
	}
	LOGF("RayTracing: native ray tracing enabled, BLAS memory budget %llu MiB\n",
	     static_cast<unsigned long long>(m_budget >> 20u));
}

bool RayTracing::EnsureSlots() {
	if (!m_enabled) {
		return false;
	}
	if (m_slots_initialized.load(std::memory_order_acquire)) {
		return true;
	}
	Common::LockGuard lock(m_mutex);
	if (m_slots_initialized.load(std::memory_order_relaxed)) {
		return true;
	}
	CreatePipelines();
	CreateBuffers();
	CreateTlas(InstanceCapacity);
	m_slots_initialized.store(true, std::memory_order_release);
	return true;
}

void RayTracing::DestroySlots() {
	if (!m_enabled || !m_slots_initialized.load(std::memory_order_acquire)) {
		return;
	}
	m_slots_initialized.store(false, std::memory_order_release);
	auto device = m_graphics.device;
	if (m_phase_queries != nullptr) {
		device.destroyQueryPool(m_phase_queries);
		m_phase_queries = nullptr;
	}
	if (m_compact_queries != nullptr) {
		device.destroyQueryPool(m_compact_queries);
		m_compact_queries = nullptr;
	}
	for (auto& slot: m_slot_list) {
		if (slot && slot->handle) {
			device.destroyAccelerationStructureKHR(slot->handle);
		}
	}
	for (auto& retired: m_retired) {
		if (retired.handle) {
			device.destroyAccelerationStructureKHR(retired.handle);
		}
	}
	for (auto& tlas: m_tlases) {
		if (tlas.handle) {
			device.destroyAccelerationStructureKHR(tlas.handle);
		}
	}
	MemoryTelemetry::Destroy(device, m_tlas_pipeline);
	MemoryTelemetry::Destroy(device, m_blas_pipeline);
	device.destroyPipelineLayout(m_tlas_layout);
	device.destroyPipelineLayout(m_blas_layout);
	MemoryTelemetry::Destroy(device, m_hle_tlas_pipeline);
	device.destroyPipelineLayout(m_hle_tlas_layout);
	MemoryTelemetry::Destroy(device, m_hle_refit_pipeline);
	device.destroyPipelineLayout(m_hle_refit_layout);
	device.destroyDescriptorSetLayout(m_walk_descriptor_layout);
}

void RayTracing::CreatePipelines() {
	auto device = m_graphics.device;
	std::array<vk::DescriptorSetLayoutBinding, WalkBindings> bindings {};
	for (uint32_t i = 0; i < WalkBindings; i++) {
		bindings[i] = {i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr};
	}
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = WalkBindings;
	layout_info.pBindings    = bindings.data();
	RequireVulkanSuccess(device.createDescriptorSetLayout(&layout_info, nullptr, &m_walk_descriptor_layout),
	                     "create native ray tracing descriptor layout");
	const auto make = [&](std::span<const uint32_t> code, uint32_t push_size,
	                      vk::PipelineLayout& layout, vk::Pipeline& pipeline, const char* name) {
		const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, push_size};
		vk::PipelineLayoutCreateInfo info {};
		info.setLayoutCount         = 1;
		info.pSetLayouts            = &m_walk_descriptor_layout;
		info.pushConstantRangeCount = 1;
		info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&info, nullptr, &layout),
		                     "create native ray tracing pipeline layout");
		const auto module = CompileSPV(code, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = layout;
		const auto result = MemoryTelemetry::Create(device, nullptr, pipeline_info, pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create native ray tracing pipeline");
		SetVulkanObjectNameF(device, pipeline, "%s", name);
	};
	make(RT_TLAS_WALK_SPV, sizeof(TlasPush), m_tlas_layout, m_tlas_pipeline, "RT TLAS walk");
	make(RT_BLAS_WALK_SPV, sizeof(BlasPush), m_blas_layout, m_blas_pipeline, "RT BLAS walk");
	make(HLE_TLAS_SPV, sizeof(HleTlasPush), m_hle_tlas_layout, m_hle_tlas_pipeline, "HLE TLAS build");
	make(HLE_BLAS_REFIT_SPV, sizeof(HleRefitPush), m_hle_refit_layout, m_hle_refit_pipeline,
	     "HLE BLAS refit");
}

void RayTracing::CreateBuffers() {
	const auto make = [&](uint64_t size, vk::BufferUsageFlags flags, const char* name) {
		auto buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
		                                       flags, size);
		SetVulkanObjectNameF(m_graphics.device, buffer->Handle(), "%s", name);
		return buffer;
	};
	m_walk_state          = make(StateSize, DataFlags, "RT state");
	m_queue          = make(uint64_t {QueueCapacity} * 4, DataFlags, "RT queue");
	m_instance_nodes = make(uint64_t {InstanceCapacity} * 4 * MaxContexts, DataFlags, "RT instance nodes");
	m_instances      = make(uint64_t {InstanceCapacity} * InstanceStride, AsFlags, "RT instances");
	m_table          = make(uint64_t {TableEntries + HostTableEntries} * TableStride, DataFlags, "RT BLAS table");
	m_slots          = make(uint64_t {SlotCapacity} * SlotStride, DataFlags, "RT slots");
	m_missing        = make(uint64_t {MissingCapacity} * MissingStride, DataFlags, "RT missing");
	m_context_table        = make(uint64_t {MaxContexts} * ContextStride, DataFlags, "RT context");
	m_pool           = make(uint64_t {PoolCapacity} * 4, DataFlags, "RT walk pool");
	m_verify_list    = make(uint64_t {SlotCapacity} * 4, DataFlags, "RT verify list");
	m_changed        = make(uint64_t {ChangedCapacity} * 4, DataFlags, "RT changed");
	m_jobs           = make(uint64_t {JobCapacity} * JobStride, DataFlags, "RT jobs");
	m_layouts        = make(uint64_t {LayoutCapacity} * 16, DataFlags, "RT build layouts");
	m_host_keys.assign(HostTableEntries, 0);
	m_build_scratch  = make(BuildScratchSize, AsFlags, "RT build scratch");
	m_build_vertices = make(BuildVerticesSize, AsFlags, "RT build vertices");
	m_hle_tlas_scratch = make(HleTlasScratchSize, DataFlags, "HLE TLAS bounds");
	m_hle_jobs       = make(HleRefitJobsSize, DataFlags, "HLE refit jobs");
	m_hle_pool       = make(uint64_t {HleRefitPoolCapacity} * 4, DataFlags, "HLE refit pool");
	m_hle_state      = make(HleRefitStateSize, DataFlags, "HLE refit state");
	m_upload = std::make_unique<StreamBuffer>(
	    m_graphics, m_scheduler,
	    m_graphics.IsLowVramDiscreteGpu() ? MemoryUsage::Upload : MemoryUsage::Stream, UploadSize);
	const uint64_t readback_align =
	    std::max<uint64_t>(256u, m_graphics.physical_device_properties.limits.nonCoherentAtomSize);
	m_readback_stride = (ReadbackSize + readback_align - 1u) & ~(readback_align - 1u);
	m_readback_buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0, AllFlags,
	                                             m_readback_stride * m_readbacks.size());
	SetVulkanObjectNameF(m_graphics.device, m_readback_buffer->Handle(), "RT readbacks");
	for (size_t i = 0; i < m_readbacks.size(); ++i) {
		m_readbacks[i].offset = uint64_t {i} * m_readback_stride;
	}
	m_build_readback_stride = (BuildReadbackSize + readback_align - 1u) & ~(readback_align - 1u);
	m_build_readback_buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0, AllFlags,
	                                                   m_build_readback_stride * m_build_readbacks.size());
	SetVulkanObjectNameF(m_graphics.device, m_build_readback_buffer->Handle(), "RT build readbacks");
	for (size_t i = 0; i < m_build_readbacks.size(); ++i) {
		m_build_readbacks[i].offset = uint64_t {i} * m_build_readback_stride;
	}
	m_context_address = m_context_table->BufferDeviceAddress();
}

std::optional<RayTracing::PreparationOutcome> RayTracing::Outcome(uint64_t preparation) const {
	std::lock_guard lock(m_outcome_mutex);
	const auto&     entry = m_outcomes[preparation % m_outcomes.size()];
	if (preparation == 0 || entry.first != preparation) {
		return std::nullopt;
	}
	return entry.second;
}

vk::Buffer RayTracing::ContextBuffer() const noexcept {
	return m_context_table != nullptr ? m_context_table->Handle() : vk::Buffer {};
}

void RayTracing::CreateTlas(uint32_t capacity) {
	CreateTlasObject(m_tlases[0], capacity);
}

void RayTracing::CreateTlasObject(TlasObject& tlas, uint32_t capacity) {
	auto device = m_graphics.device;
	vk::AccelerationStructureGeometryKHR geometry {};
	geometry.geometryType                       = vk::GeometryTypeKHR::eInstances;
	geometry.geometry.instances.sType           = vk::StructureType::eAccelerationStructureGeometryInstancesDataKHR;
	geometry.geometry.instances.arrayOfPointers = VK_FALSE;
	vk::AccelerationStructureBuildGeometryInfoKHR info {};
	info.type          = vk::AccelerationStructureTypeKHR::eTopLevel;
	info.flags         = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild;
	info.mode          = vk::BuildAccelerationStructureModeKHR::eBuild;
	info.geometryCount = 1;
	info.pGeometries   = &geometry;
	vk::AccelerationStructureBuildSizesInfoKHR sizes {};
	device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &info,
	                                             &capacity, &sizes);
	tlas.storage = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
	                                        AsFlags, sizes.accelerationStructureSize, MemoryTelemetry::Kind::Tlas);
	vk::AccelerationStructureCreateInfoKHR create {};
	create.buffer = tlas.storage->Handle();
	create.size   = sizes.accelerationStructureSize;
	create.type   = vk::AccelerationStructureTypeKHR::eTopLevel;
	RequireVulkanSuccess(device.createAccelerationStructureKHR(&create, nullptr, &tlas.handle),
	                     "create native TLAS");
	vk::AccelerationStructureDeviceAddressInfoKHR address_info {};
	address_info.accelerationStructure = tlas.handle;
	tlas.address        = device.getAccelerationStructureAddressKHR(address_info);
	m_tlas_scratch_size = sizes.buildScratchSize;
	m_tlas_capacity     = capacity;
	EXIT_IF(m_tlas_scratch_size > BuildScratchSize);
}

bool RayTracing::ComputeSlotSizes(uint32_t opaque, uint32_t alpha, SlotSizes& sizes, bool exact) {
	auto device = m_graphics.device;
	const uint64_t capacity0 = exact ? opaque : uint64_t {opaque} + opaque / 8 + 16;
	const uint64_t capacity1 = exact ? alpha : uint64_t {alpha} + alpha / 8 + 16;
	if (capacity0 + capacity1 > MaxSlotTriangles) {
		return false;
	}
	sizes.capacity0 = static_cast<uint32_t>(capacity0);
	sizes.capacity1 = static_cast<uint32_t>(capacity1);
	const std::array geometries {TriangleGeometry(0, sizes.capacity0, true),
	                             TriangleGeometry(0, sizes.capacity1, false)};
	const std::array counts {sizes.capacity0, sizes.capacity1};
	vk::AccelerationStructureBuildGeometryInfoKHR info {};
	info.type          = vk::AccelerationStructureTypeKHR::eBottomLevel;
	info.flags         = BlasFlags;
	info.mode          = vk::BuildAccelerationStructureModeKHR::eBuild;
	info.geometryCount = static_cast<uint32_t>(geometries.size());
	info.pGeometries   = geometries.data();
	vk::AccelerationStructureBuildSizesInfoKHR build {};
	device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &info,
	                                             counts.data(), &build);
	{
		auto fast_info  = info;
		fast_info.flags = FastBlasFlags;
		vk::AccelerationStructureBuildSizesInfoKHR fast {};
		device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &fast_info,
		                                             counts.data(), &fast);
		build.accelerationStructureSize = std::max(build.accelerationStructureSize, fast.accelerationStructureSize);
		build.buildScratchSize          = std::max(build.buildScratchSize, fast.buildScratchSize);
	}
	sizes.storage   = (build.accelerationStructureSize + 255u) & ~uint64_t {255};
	sizes.vertices0 = (uint64_t {sizes.capacity0} * 36 + 255u) & ~uint64_t {255};
	sizes.vertices1 = (uint64_t {sizes.capacity1} * 36 + 255u) & ~uint64_t {255};
	sizes.entries   = (AlphaRecordsOffset(sizes.capacity0, sizes.capacity1) + uint64_t {sizes.capacity1} * 32 + 255u) &
	                ~uint64_t {255};
	sizes.scratch   = build.buildScratchSize;
	if (sizes.scratch > BuildScratchSize || sizes.Vertices() > BuildVerticesSize || sizes.Total() > MaxSlotBytes) {
		return false;
	}
	return m_budget == 0 || m_arena.Used() + sizes.Total() <= m_budget;
}

uint64_t RayTracing::SlotBytes(const Slot& slot) noexcept {
	return slot.storage.size + slot.entries.size;
}

void RayTracing::AllocateSlot(Slot& slot, const SlotSizes& sizes) {
	auto device        = m_graphics.device;
	slot.capacity0     = sizes.capacity0;
	slot.capacity1     = sizes.capacity1;
	slot.storage       = m_arena.Allocate(sizes.storage, 256);
	slot.entries       = m_arena.Allocate(sizes.entries, 256);
	slot.build_scratch = sizes.scratch;
	slot.uncompacted_storage = sizes.storage;
	slot.built         = false;
	slot.compacted     = false;
	vk::AccelerationStructureCreateInfoKHR create {};
	create.buffer = slot.storage.buffer->Handle();
	create.offset = slot.storage.offset;
	create.size   = sizes.storage;
	create.type   = vk::AccelerationStructureTypeKHR::eBottomLevel;
	RequireVulkanSuccess(device.createAccelerationStructureKHR(&create, nullptr, &slot.handle),
	                     "create native BLAS");
	vk::AccelerationStructureDeviceAddressInfoKHR address_info {};
	address_info.accelerationStructure = slot.handle;
	slot.as_address = device.getAccelerationStructureAddressKHR(address_info);
}

bool RayTracing::CreateSlot(const PendingSlot& pending) {
	if (const auto it = m_slots_by_blas.find(pending.blas_va); it != m_slots_by_blas.end()) {
		for (const auto index: it->second) {
			if (m_slot_list[index]->root == pending.root) {
				m_retry.push_back(pending.table_index);
				return true;
			}
		}
	}
	const auto refuse = [&] {
		g_prepare_stats.refused.Add(1);
		const uint64_t triangles = uint64_t {pending.opaque} + pending.alpha;
		for (auto seen = g_prepare_stats.largest_refused.load(std::memory_order_relaxed);
		     seen < triangles &&
		     !g_prepare_stats.largest_refused.compare_exchange_weak(seen, triangles, std::memory_order_relaxed);) {
		}
		return false;
	};
	SlotSizes sizes;
	if (!ComputeSlotSizes(pending.opaque, pending.alpha, sizes)) {
		return refuse();
	}
	uint32_t index = 0;
	if (!m_free_slots.empty()) {
		index = m_free_slots.back();
		m_free_slots.pop_back();
	} else if (m_slot_list.size() < SlotCapacity) {
		index = static_cast<uint32_t>(m_slot_list.size());
		m_slot_list.emplace_back();
	} else {
		return refuse();
	}
	g_prepare_stats.created.Add(1);
	auto slot            = std::make_unique<Slot>();
	slot->blas_va        = pending.blas_va;
	slot->root           = pending.root;
	slot->table_index    = pending.table_index;
	slot->leaf_count     = pending.leaf_count;
	slot->last_use_frame = m_walk_frame;
	AllocateSlot(*slot, sizes);
	slot->needs_build = true;
	m_slots_by_blas[slot->blas_va].push_back(index);
	m_build_queue.push_back(index);
	m_slot_list[index] = std::move(slot);
	m_retries.erase(pending.blas_va ^ (uint64_t {pending.root} << 48u));
	return true;
}

void RayTracing::RetireResources(Slot& slot, uint32_t slot_index) {
	Retired retired {};
	retired.tick        = m_scheduler.CurrentTick();
	retired.prepare_id  = m_prepare_id;
	retired.handle      = slot.handle;
	retired.allocations = {slot.storage, slot.entries};
	retired.slot        = slot_index;
	slot.handle         = nullptr;
	slot.as_address     = 0;
	slot.storage = slot.entries = {};
	for (const auto& allocation: retired.allocations) {
		m_retired_bytes += allocation.size;
	}
	m_retired.push_back(retired);
}

void RayTracing::RetireStorageOnly(vk::AccelerationStructureKHR handle, Allocation storage) {
	Retired retired {};
	retired.tick        = m_scheduler.CurrentTick();
	retired.prepare_id  = m_prepare_id;
	retired.handle      = handle;
	retired.allocations = {storage, {}};
	retired.slot        = UINT32_MAX;
	m_retired_bytes += storage.size;
	m_retired.push_back(retired);
}

void RayTracing::DestroyRetired() {
	auto device = m_graphics.device;
	while (!m_retired.empty()) {
		auto& retired = m_retired.front();
		const bool readbacks_done = retired.slot == UINT32_MAX ||
		                            m_processed_prepare_id >= retired.prepare_id;
		if (!readbacks_done || !m_scheduler.IsFree(retired.tick)) {
			break;
		}
		if (retired.handle) {
			device.destroyAccelerationStructureKHR(retired.handle);
		}
		for (const auto& allocation: retired.allocations) {
			m_retired_bytes -= allocation.size;
			m_arena.Free(allocation);
		}
		if (retired.slot != UINT32_MAX) {
			m_slot_list[retired.slot].reset();
			m_free_slots.push_back(retired.slot);
		}
		m_retired.pop_front();
	}
}

void RayTracing::EvictSlot(uint32_t index) {
	auto& slot       = *m_slot_list[index];
	slot.evicted     = true;
	slot.needs_build = false;
	if (slot.host_table_index != UINT32_MAX) {
		m_host_keys[slot.host_table_index] = TableTombstone;
		m_host_table_writes.emplace_back(slot.host_table_index, TableTombstone, 0);
		slot.host_table_index = UINT32_MAX;
	}
	if (const auto it = m_slots_by_blas.find(slot.blas_va); it != m_slots_by_blas.end()) {
		std::erase(it->second, index);
		if (it->second.empty()) {
			m_slots_by_blas.erase(it);
		}
	}
	RetireResources(slot, index);
}

void RayTracing::EvictUnused(std::vector<uint32_t>& evicted) {
	if (m_walk_frame > EvictFrames) {
		const auto limit = m_walk_frame - EvictFrames;
		for (uint32_t index = 0; index < m_slot_list.size() && evicted.size() < MaxEvictions; index++) {
			auto* slot = m_slot_list[index].get();
			if (slot == nullptr || slot->evicted || slot->last_use_frame >= limit) {
				continue;
			}
			EvictSlot(index);
			evicted.push_back(index);
		}
	}
	EvictOverBudget(evicted);
}

void RayTracing::EvictOverBudget(std::vector<uint32_t>& evicted) {
	const auto live = m_arena.Used() - m_retired_bytes;
	if (m_budget == 0 || live <= m_budget / 8 * 7 || m_walk_frame <= LruMinAge) {
		return;
	}
	const auto                                 limit = m_walk_frame - LruMinAge;
	std::vector<std::pair<uint64_t, uint32_t>> candidates;
	for (uint32_t index = 0; index < m_slot_list.size(); index++) {
		const auto* slot = m_slot_list[index].get();
		if (slot != nullptr && !slot->evicted && slot->last_use_frame < limit) {
			candidates.push_back({slot->last_use_frame, index});
		}
	}
	std::sort(candidates.begin(), candidates.end());
	auto current = live;
	for (const auto& [frame, index]: candidates) {
		if (current <= m_budget / 4 * 3 || evicted.size() >= MaxEvictions) {
			break;
		}
		current -= std::min(current, SlotBytes(*m_slot_list[index]));
		EvictSlot(index);
		evicted.push_back(index);
	}
}

void RayTracing::Defragment(std::vector<uint32_t>& moved) {
	const auto used = m_arena.Used();
	if (m_arena.Draining() == nullptr) {
		if (m_prepare_id < m_defrag_after ||
		    m_arena.Reserved() < used + std::max(DefragMinWaste, used / 2) || !m_arena.BeginDrain()) {
			return;
		}
		m_defrag_started = m_prepare_id;
	}
	const Buffer* chunk   = m_arena.Draining();
	const auto    before  = moved.size();
	const auto    touches = [&](const Allocation& allocation) { return allocation.buffer == chunk; };
	for (uint32_t index = 0; index < m_slot_list.size() && moved.size() - before < MaxMoves; index++) {
		auto* slot = m_slot_list[index].get();
		if (slot == nullptr || slot->evicted || slot->handle == nullptr ||
		    !(touches(slot->storage) || touches(slot->entries))) {
			continue;
		}
		SlotSizes sizes;
		if (!ComputeSlotSizes(slot->capacity0, slot->capacity1, sizes, true)) {
			continue;
		}
		RetireResources(*slot, UINT32_MAX);
		AllocateSlot(*slot, sizes);
		slot->needs_build = true;
		m_build_queue.push_back(index);
		moved.push_back(index);
	}
	if (moved.size() != before) {
		return;
	}
	const bool waiting = std::any_of(m_retired.begin(), m_retired.end(), [&](const Retired& retired) {
		return std::any_of(retired.allocations.begin(), retired.allocations.end(), touches);
	});
	if (!waiting || m_prepare_id - m_defrag_started > DefragMaxPrepares) {
		m_arena.EndDrain();
		m_defrag_after = m_prepare_id + DefragRest;
	}
}

void RayTracing::ReportAgain(uint64_t blas_va, uint32_t root, uint32_t table_index) {
	if (m_retries.size() >= MaxRetryKeys) {
		for (const auto& [key, state]: m_retries) {
			if (state.count > MaxRetries) {
				m_retry.push_back(state.table_index);
			}
		}
		m_retries.clear();
	}
	g_prepare_stats.retries.Add(1);
	auto& state       = m_retries[blas_va ^ (uint64_t {root} << 48u)];
	state.table_index = table_index;
	if (++state.count <= MaxRetries) {
		m_retry.push_back(table_index);
	} else {
		m_late_retries.push_back({m_prepare_id + LateRetryPrepares, table_index});
	}
}

void RayTracing::PendingWalks(std::vector<uint64_t>& blases) {
	if (!m_slots_initialized.load(std::memory_order_acquire)) {
		return;
	}
	Common::LockGuard lock(m_mutex);
	for (const auto& pending: m_new_slots) {
		blases.push_back(pending.blas_va);
	}
	const auto add = [&](uint32_t index) {
		if (index < m_slot_list.size() && m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
			blases.push_back(m_slot_list[index]->blas_va);
		}
	};
	for (const auto index: m_build_queue) {
		add(index);
	}
	for (const auto index: m_dynamic) {
		add(index);
	}
	for (const auto& grow: m_grow) {
		add(grow[0]);
	}
}

void RayTracing::AnnounceWalks(std::span<const uint64_t> blases) {
	if (!m_enabled || !m_slots_initialized.load(std::memory_order_acquire)) {
		return;
	}
	m_announced_walks.assign(blases.begin(), blases.end());
	std::ranges::sort(m_announced_walks);
	m_walks_announced = true;
}

bool RayTracing::RecordBuilds(CommandRecorder& command) {
	bool gathered = false;
	for (uint32_t batch = 0; batch < MaxBuildBatches; batch++) {
		if (batch != 0) {
			Common::LockGuard lock(m_mutex);
			const bool urgent = std::ranges::any_of(m_build_queue, [&](uint32_t index) {
				const auto* slot = m_slot_list[index].get();
				return slot != nullptr && !slot->evicted && slot->needs_build && (!slot->built || slot->replaced);
			});
			if (!urgent) {
				break;
			}
		}
		bool batch_gathered = false;
		if (!RecordBuildBatch(command, batch != 0, batch_gathered)) {
			break;
		}
		gathered |= batch_gathered;
	}
	return gathered;
}

bool RayTracing::Slot::CanGather(uint64_t sequence) const {
	return built && !replaced && refit_seq == sequence && gathers < MaxGathers &&
	       (built_refit_seq + 1 == sequence || (built_refit_seq == sequence && dynamic_until != 0));
}

uint32_t RayTracing::VerifyEpoch(bool psr, bool gathered, uint64_t frame, uint32_t prepare_id) noexcept {
	if (psr || gathered) {
		return prepare_id & 0x7fffffffu;
	}
	return 0x80000000u | static_cast<uint32_t>(frame & 0x7fffffffu);
}

bool RayTracing::Slot::BuildDue(uint64_t frame) const {
	return !built || replaced || refit_seq > built_refit_seq || built_frame != frame;
}

bool RayTracing::EnsurePhaseQueries() {
	if (m_phase_queries != nullptr) {
		return true;
	}
	if (m_phase_failed) {
		return false;
	}
	m_phase_failed = true;
	uint32_t count = 0;
	m_graphics.physical_device.getQueueFamilyProperties(&count, nullptr);
	std::vector<vk::QueueFamilyProperties> families(count);
	m_graphics.physical_device.getQueueFamilyProperties(&count, families.data());
	const uint32_t bits = m_graphics.queue_family < count ? families[m_graphics.queue_family].timestampValidBits : 0;
	if (bits == 0) {
		return false;
	}
	vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eTimestamp,
	                              .queryCount = static_cast<uint32_t>(m_readbacks.size()) * ReadbackStamps};
	vk::QueryPool           pool = nullptr;
	if (m_graphics.device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) {
		return false;
	}
	m_phase_queries = pool;
	m_phase_mask    = bits >= 64 ? UINT64_MAX : (uint64_t {1} << bits) - 1;
	m_phase_ns      = static_cast<double>(m_graphics.physical_device_properties.limits.timestampPeriod);
	m_phase_failed  = false;
	return true;
}

bool RayTracing::EnsureCompactQueries() {
	if (m_compact_queries != nullptr) {
		return true;
	}
	if (m_compact_failed ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdWriteAccelerationStructuresPropertiesKHR == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdCopyAccelerationStructureKHR == nullptr) {
		m_compact_failed = true;
		return false;
	}
	m_compact_failed = true;
	vk::QueryPoolCreateInfo info {};
	info.queryType  = vk::QueryType::eAccelerationStructureCompactedSizeKHR;
	info.queryCount = static_cast<uint32_t>(m_build_readbacks.size()) * MaxCompactQueriesPerReadback;
	vk::QueryPool pool = nullptr;
	if (m_graphics.device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) {
		return false;
	}
	m_compact_queries = pool;
	m_compact_failed  = false;
	return true;
}

void RayTracing::StampPhase(const CommandRecorder& command, uint32_t phase) const {
	if (!m_readbacks[m_readback_index].timed) {
		return;
	}
	const auto pool  = m_phase_queries;
	const auto first = m_readback_index * ReadbackStamps;
	command.Custom([pool, first, phase](vk::CommandBuffer c) {
		if (phase == 0) {
			c.resetQueryPool(pool, first, ReadbackStamps);
		}
		c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, first + phase);
	});
}

void RayTracing::ReadPhases(const Readback& readback) {
	if (!readback.timed || m_phase_queries == nullptr) {
		return;
	}
	const auto first = static_cast<uint32_t>(&readback - m_readbacks.data()) * ReadbackStamps;
	const auto count = PhaseStamps + 2 * std::min(readback.timed_batches, MaxBuildBatches);
	std::array<uint64_t, ReadbackStamps> stamps {};
	if (m_graphics.device.getQueryPoolResults(m_phase_queries, first, count, count * sizeof(uint64_t), stamps.data(),
	                                          sizeof(uint64_t), vk::QueryResultFlagBits::e64) != vk::Result::eSuccess) {
		return;
	}
	for (auto& stamp: stamps) {
		stamp &= m_phase_mask;
	}
	if (!std::is_sorted(stamps.begin(), stamps.begin() + PhaseStamps)) {
		return;
	}
	uint64_t build_ticks = 0;
	for (uint32_t stamp = PhaseStamps; stamp + 1 < count; stamp += 2) {
		if (stamps[stamp] < stamps[0] || stamps[stamp + 1] < stamps[stamp] || stamps[stamp + 1] > stamps[1]) {
			return;
		}
		build_ticks += stamps[stamp + 1] - stamps[stamp];
	}
	g_prepare_stats.timed.Add(1);
	for (uint32_t phase = 0; phase + 1 < PhaseStamps; phase++) {
		g_prepare_stats.phase_ns[phase].Add(
		    static_cast<uint64_t>(static_cast<double>(stamps[phase + 1] - stamps[phase]) * m_phase_ns));
	}
	g_prepare_stats.build_ns.Add(static_cast<uint64_t>(static_cast<double>(build_ticks) * m_phase_ns));
}

bool RayTracing::RecordBuildBatch(CommandRecorder& command, bool urgent_only, bool& gathered_out) {
	auto&                 readback  = m_readbacks[m_readback_index];
	const uint32_t        first_job = readback.build_count;
	std::vector<Job>      jobs, gather_jobs;
	std::vector<uint32_t> slots, gather_slots;
	uint64_t              scratch   = 0;
	uint64_t              vertices  = 0;
	uint64_t              pool_use  = 0;
	const auto            vertex_base = m_build_vertices->BufferDeviceAddress();
	std::vector<std::array<uint32_t, 4>> layouts;
	constexpr uint64_t    Alignment = 256;
	const auto gathers = [&](const Slot* slot) {
		return slot != nullptr && (m_blas_flags & BlasPsrHeader) == 0 && slot->CanGather(m_refit_seq);
	};
	{
		Common::LockGuard lock(m_mutex);
		std::stable_sort(m_build_queue.begin(), m_build_queue.end(), [&](uint32_t a, uint32_t b) {
			const auto* slot_a = m_slot_list[a].get();
			const auto* slot_b = m_slot_list[b].get();
			if (gathers(slot_a) != gathers(slot_b)) {
				return !gathers(slot_a);
			}
			const auto age = [&](const Slot* slot) {
				return slot == nullptr || slot->built_frame == UINT64_MAX ? uint64_t {0} : slot->built_frame;
			};
			return age(slot_a) > age(slot_b);
		});
		std::vector<uint32_t> deferred;
		const auto limit = std::min(MaxJobs, JobCapacity - first_job);
		while (!m_build_queue.empty() && jobs.size() + gather_jobs.size() < limit) {
			const auto index = m_build_queue.back();
			if (m_slot_list[index] == nullptr || m_slot_list[index]->evicted ||
			    !m_slot_list[index]->needs_build) {
				m_build_queue.pop_back();
				continue;
			}
			auto&      slot  = *m_slot_list[index];
			if (slot.compacted) {
				m_build_queue.pop_back();
				deferred.push_back(index);
				continue;
			}
			if (urgent_only && slot.built && !slot.replaced) {
				m_build_queue.pop_back();
				deferred.push_back(index);
				continue;
			}
			if (!slot.BuildDue(m_walk_frame)) {
				m_build_queue.pop_back();
				deferred.push_back(index);
				g_prepare_stats.deferred.Add(1);
				continue;
			}
			const auto size      = (slot.build_scratch + Alignment - 1) & ~(Alignment - 1);
			const auto vertices0 = (uint64_t {slot.capacity0} * 36 + Alignment - 1) & ~(Alignment - 1);
			const auto vertices1 = (uint64_t {slot.capacity1} * 36 + Alignment - 1) & ~(Alignment - 1);
			if (scratch + size > BuildScratchSize || vertices + vertices0 + vertices1 > BuildVerticesSize ||
			    (!slot.layout.empty() && layouts.size() + slot.layout.size() > LayoutCapacity)) {
				break;
			}
			const bool     gathered = gathers(&slot);
			const uint64_t queue =
			    gathered ? 0
			    : slot.leaf_count != 0
			        ? std::min<uint64_t>(uint64_t {slot.leaf_count} + slot.leaf_count / 2 + 64, PoolQueueMax)
			        : PoolQueueMax;
			m_build_queue.pop_back();
			if ((pool_use != 0 && pool_use + queue > PoolCapacity / 2) ||
			    (m_walks_announced && !std::ranges::binary_search(m_announced_walks, slot.blas_va))) {
				deferred.push_back(index);
				continue;
			}
			pool_use += queue;
			slot.needs_build     = false;
			slot.replaced        = false;
			slot.gathers         = gathered ? slot.gathers + 1 : 0;
			slot.built_refit_seq = m_refit_seq;
			scratch += size;
			Job job {slot.blas_va, slot.root, index, vertex_base + vertices,
			         vertex_base + vertices + vertices0, slot.entries.address, slot.capacity0,
			         slot.capacity1, 0, 0, 0, 0, 0};
			vertices += vertices0 + vertices1;
			if (!slot.layout.empty()) {
				job.header_layout = slot.header_layout;
				job.layout        = m_layouts->BufferDeviceAddress() + uint64_t {layouts.size()} * 16;
				job.layout_count  = static_cast<uint32_t>(slot.layout.size());
				layouts.insert(layouts.end(), slot.layout.begin(), slot.layout.end());
			}
			(gathered ? gather_jobs : jobs).push_back(job);
			(gathered ? gather_slots : slots).push_back(index);
		}
		m_build_queue.insert(m_build_queue.end(), deferred.rbegin(), deferred.rend());
	}
	const auto walk_count = static_cast<uint32_t>(jobs.size());
	if (PrepareLogEnabled()) {
		g_prepare_stats.builds.Add(jobs.size() + gather_jobs.size());
		g_prepare_stats.gathers.Add(gather_jobs.size());
		for (const auto& job: jobs) g_prepare_stats.triangles.Add(uint64_t {job.capacity0} + job.capacity1);
		for (const auto& job: gather_jobs) g_prepare_stats.triangles.Add(uint64_t {job.capacity0} + job.capacity1);
	}
	jobs.insert(jobs.end(), gather_jobs.begin(), gather_jobs.end());
	slots.insert(slots.end(), gather_slots.begin(), gather_slots.end());
	if (jobs.empty()) {
		return false;
	}
	if (first_job != 0) {
		MemoryBarrier(command, vk::PipelineStageFlagBits2::eComputeShader | AsBuildStage,
		              vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eShaderRead |
		                  vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
		              vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
		              vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderRead |
		                  vk::AccessFlagBits2::eShaderWrite);
		command.fillBuffer(m_walk_state->Handle(), offsetof(RtState, pool_cursor), sizeof(uint32_t) * 2, 0);
	}
	for (uint32_t i = 0; i < walk_count; i++) {
		const auto     index = slots[i];
		const auto&    slot = *m_slot_list[index];
		const SlotInfo info {.as_address  = slot.as_address,
		                     .entry_table = slot.entries.address,
		                     .capacity0   = slot.capacity0,
		                     .capacity1   = slot.capacity1,
		                     .blas_va     = slot.blas_va,
		                     .root        = slot.root,
		                     .leaf_count  = slot.leaf_count};
		UpdateBuffer(command, m_scheduler, *m_upload, m_slots->Handle(), uint64_t {index} * SlotStride, &info, sizeof(info));
		if (slot.table_index != UINT32_MAX) {
			const uint32_t encoded = index + 1;
			UpdateBuffer(command, m_scheduler, *m_upload, m_table->Handle(), uint64_t {slot.table_index} * TableStride + 8,
			             &encoded, sizeof(encoded));
		}
		if (!slot.layout.empty()) {
			const uint64_t sizes[2] {uint64_t {slot.capacity0} * 36, uint64_t {slot.capacity1} * 36};
			const uint64_t starts[2] {jobs[i].vertices0, jobs[i].vertices1};
			for (uint32_t geometry = 0; geometry < 2; geometry++) {
				if (sizes[geometry] != 0) {
					command.fillBuffer(m_build_vertices->Handle(), starts[geometry] - vertex_base, sizes[geometry],
					                   0x7fc00000u);
				}
			}
			command.fillBuffer(slot.entries.buffer->Handle(), slot.entries.offset, slot.entries.size,
			                   0xffffffffu);
		}
		if (slot.capacity1 != 0) {
			if (!slot.layout.empty()) {
				MemoryBarrier(command, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
				              vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
			}
			command.fillBuffer(slot.entries.buffer->Handle(),
			                   slot.entries.offset + AlphaRecordsOffset(slot.capacity0, slot.capacity1),
			                   uint64_t {slot.capacity1} * 32, 0);
		}
	}
	for (size_t done = 0; done < layouts.size();) {
		const auto chunk = std::min<size_t>(layouts.size() - done, 4096);
		UpdateBuffer(command, m_scheduler, *m_upload, m_layouts->Handle(), uint64_t {done} * 16, &layouts[done],
		             static_cast<uint32_t>(chunk * 16));
		done += chunk;
	}
	const auto jobs_base = m_jobs->BufferDeviceAddress() + uint64_t {first_job} * JobStride;
	UpdateBuffer(command, m_scheduler, *m_upload, m_jobs->Handle(), uint64_t {first_job} * JobStride, jobs.data(),
	             static_cast<uint32_t>(jobs.size() * JobStride));
	MemoryBarrier(command, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
	              vk::PipelineStageFlagBits2::eComputeShader,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
	const BlasPush push {jobs_base,                        m_pool->BufferDeviceAddress(),
	                     m_slots->BufferDeviceAddress(),   m_walk_state->BufferDeviceAddress(),
	                     m_changed->BufferDeviceAddress(), ModeBuild,
	                     PoolCapacity,                     walk_count,
	                     ChangedCapacity,                  m_prepare_id,
	                     m_blas_flags};
	const auto* fault_buffer = m_buffer_cache.GetFaultBuffer();
	const std::array<vk::DescriptorBufferInfo, WalkBindings> walk_infos {{
	    {fault_buffer->Handle(), 0, fault_buffer->Size()},
	}};
	std::array<vk::WriteDescriptorSet, WalkBindings> walk_writes {};
	for (uint32_t i = 0; i < WalkBindings; i++) {
		walk_writes[i].dstBinding      = i;
		walk_writes[i].descriptorCount = 1;
		walk_writes[i].descriptorType  = vk::DescriptorType::eStorageBuffer;
		walk_writes[i].pBufferInfo     = &walk_infos[i];
	}
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_blas_layout, 0, WalkBindings,
	                             walk_writes.data());
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_blas_pipeline);
	command.pushConstants(m_blas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	if (walk_count != jobs.size()) {
		auto gather      = push;
		gather.jobs      = jobs_base + uint64_t {walk_count} * JobStride;
		gather.mode      = ModeGather;
		gather.job_count = static_cast<uint32_t>(jobs.size()) - walk_count;
		uint32_t largest = 0;
		for (size_t i = walk_count; i < jobs.size(); i++) {
			largest = std::max(largest, jobs[i].capacity0 + jobs[i].capacity1);
		}
		const uint32_t groups = std::clamp<uint32_t>((largest + 1023u) / 1024u, 1u, 64u);
		command.pushConstants(m_blas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(gather), &gather);
		command.dispatch(gather.job_count, groups, 1);
		command.pushConstants(m_blas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	}
	if (walk_count != 0) {
		command.dispatch(walk_count, 1, 1);
	}
	MemoryBarrier(command, vk::PipelineStageFlagBits2::eComputeShader,
	              vk::AccessFlagBits2::eShaderWrite, AsBuildStage | vk::PipelineStageFlagBits2::eTransfer,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eTransferRead);

	struct BuildRecord {
		vk::AccelerationStructureKHR handle;
		uint64_t                     vertices0;
		uint64_t                     vertices1;
		uint64_t                     scratch;
		uint32_t                     capacity0;
		uint32_t                     capacity1;
		uint32_t                     fast;
	};
	std::vector<BuildRecord> records;
	uint64_t                 scratch_offset = 0;
	const auto               scratch_base   = m_build_scratch->BufferDeviceAddress();
	for (size_t i = 0; i < slots.size(); i++) {
		auto&      slot = *m_slot_list[slots[i]];
		const bool fast = slot.dynamic_until != 0;
		slot.fast_built = fast;
		if (fast && PrepareLogEnabled()) g_prepare_stats.fast_builds.Add(1);
		records.push_back({slot.handle, jobs[i].vertices0, jobs[i].vertices1,
		                   scratch_base + scratch_offset, slot.capacity0, slot.capacity1, fast ? 1u : 0u});
		scratch_offset += (slot.build_scratch + Alignment - 1) & ~(Alignment - 1);
	}
	const auto* copy  = command.CopyArray(records.data(), records.size());
	const auto  count = static_cast<uint32_t>(records.size());
	const auto  timed_batch = readback.timed && readback.timed_batches < MaxBuildBatches
	                              ? PhaseStamps + 2 * readback.timed_batches++
	                              : 0u;
	if (timed_batch != 0) {
		StampPhase(command, timed_batch);
	}
	command.Custom([copy, count](vk::CommandBuffer c) {
		std::vector<vk::AccelerationStructureGeometryKHR>              geometries(count * 2);
		std::vector<vk::AccelerationStructureBuildGeometryInfoKHR>     infos(count);
		std::vector<vk::AccelerationStructureBuildRangeInfoKHR>        ranges(count * 2);
		std::vector<const vk::AccelerationStructureBuildRangeInfoKHR*> range_pointers(count);
		for (uint32_t i = 0; i < count; i++) {
			geometries[i * 2]     = TriangleGeometry(copy[i].vertices0, copy[i].capacity0, true);
			geometries[i * 2 + 1] = TriangleGeometry(copy[i].vertices1, copy[i].capacity1, false);
			auto& info                     = infos[i];
			info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
			info.flags                     = copy[i].fast != 0 ? FastBlasFlags : BlasFlags;
			info.mode                      = vk::BuildAccelerationStructureModeKHR::eBuild;
			info.dstAccelerationStructure  = copy[i].handle;
			info.geometryCount             = 2;
			info.pGeometries               = &geometries[i * 2];
			info.scratchData.deviceAddress = copy[i].scratch;
			ranges[i * 2].primitiveCount     = copy[i].capacity0;
			ranges[i * 2 + 1].primitiveCount = copy[i].capacity1;
			range_pointers[i]                = &ranges[i * 2];
		}
		c.buildAccelerationStructuresKHR(count, infos.data(), range_pointers.data());
	});
	StampBuild(command);
	MemoryBarrier(command, AsBuildStage, vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
	              AsBuildStage | vk::PipelineStageFlagBits2::eComputeShader |
	                  vk::PipelineStageFlagBits2::eTransfer,
	              vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead |
	                  vk::AccessFlagBits2::eAccelerationStructureWriteKHR |
	                  vk::AccessFlagBits2::eTransferWrite);
	std::vector<vk::AccelerationStructureKHR> compact_handles;
	const uint32_t compact_base = static_cast<uint32_t>(readback.compact_queries.size());
	if (readback.build_slot < m_build_readbacks.size() && compact_base < MaxCompactQueriesPerReadback &&
	    EnsureCompactQueries()) {
		const uint32_t compact_limit = MaxCompactQueriesPerReadback - compact_base;
		for (size_t i = 0; i < slots.size() && compact_handles.size() < compact_limit; i++) {
			if (records[i].fast == 0 && records[i].handle != nullptr) {
				const auto index = slots[i];
				readback.compact_queries.push_back({index, records[i].handle, m_slot_list[index]->storage.size});
				compact_handles.push_back(records[i].handle);
			}
		}
		if (!compact_handles.empty()) {
			const auto  pool        = m_compact_queries;
			const auto  query_first = readback.build_slot * MaxCompactQueriesPerReadback + compact_base;
			const auto  compact_count  = static_cast<uint32_t>(compact_handles.size());
			const auto* copied_handles = command.CopyArray(compact_handles.data(), compact_handles.size());
			command.Custom([pool, query_first, compact_count, copied_handles](vk::CommandBuffer c) {
				c.resetQueryPool(pool, query_first, compact_count);
				c.writeAccelerationStructuresPropertiesKHR(
				    compact_count, copied_handles, vk::QueryType::eAccelerationStructureCompactedSizeKHR, pool,
				    query_first);
			});
		}
	}
	if (timed_batch != 0) {
		StampPhase(command, timed_batch + 1);
	}
	constexpr uint32_t built = 1;
	for (const auto index: slots) {
		UpdateBuffer(command, m_scheduler, *m_upload, m_slots->Handle(), uint64_t {index} * SlotStride + offsetof(SlotInfo, state),
		             &built, sizeof(built));
		m_slot_list[index]->built       = true;
		m_slot_list[index]->built_frame = m_walk_frame;
	}
	gathered_out = walk_count != slots.size();
	readback.build_count += static_cast<uint32_t>(slots.size());
	readback.build_slots.insert(readback.build_slots.end(), slots.begin(), slots.end());
	return true;
}

void RayTracing::Prepare(const CommandRecorder& command, uint64_t user_pointer,
                               const TlasSource& source, const vk::DescriptorBufferInfo& flattened_srt,
                               uint64_t frame, uint64_t shader_hash, bool count_rays, bool per_lane,
                               uint32_t context) {
	(void)command;
	if (!m_enabled || context >= MaxContexts) {
		return;
	}
	CommandRecorder cmd = m_scheduler.Current().Handle();
	if (!source.program.empty() && user_pointer == 0) {
		InvalidateContext(cmd, context);
		return;
	}
	if (!EnsureSlots()) {
		return;
	}
	auto& tlas_object = m_tlases[context];
	if (tlas_object.handle == nullptr) {
		CreateTlasObject(tlas_object, m_tlas_capacity);
	}
	m_reusable = false;
	g_rt_stats.native.Add();
	auto& readback = m_readbacks[m_readback_index];
	if (readback.tick != 0) {
		if (m_scheduler.IsFree(readback.tick)) {
			m_scheduler.PopPendingOperations(false);
		}
		if (readback.tick != 0) {
			KYTY_FRAME_STAGE(Readback);
			m_scheduler.Wait(readback.tick);
			m_scheduler.PopPendingOperations(true);
		}
	}
	cmd = m_scheduler.Current().Handle();
	readback.build_count = 0;
	readback.build_slot  = UINT32_MAX;
	readback.used_limit  = 0;
	readback.build_slots.clear();
	readback.compact_queries.clear();
	readback.timed = PrepareLogEnabled() && EnsurePhaseQueries();
	readback.timed_batches = 0;
	const bool psr        = (source.layout[3] & PsrHeaderLayout) != 0;
	const bool in_user    = HeaderInUserData(source);
	const auto program_key = [&] { return 0xfe000000u | (m_program_keys.Key(source.program) & 0x00ffffffu); };
	const auto source_key = psr                     ? UINT32_MAX
	                        : !source.program.empty() ? program_key()
	                        : in_user               ? 0xffff0000u | source.user_sgpr
	                                                : source.user_sgpr << 16u | source.header_offset;
	readback.source_key   = source_key;
	readback.frame        = frame;
	readback.shader_hash  = shader_hash;
	uint32_t tlas_count      = 0;
	uint32_t used_limit      = 0;
	bool     need_build_slot = false;
	auto&    retry               = m_prepare_retry;
	auto&    evicted             = m_prepare_evicted;
	auto&    compacted_addresses = m_prepare_compacted_addresses;
	auto&    compactions         = m_prepare_compactions;
	auto&    moved               = m_prepare_moved;
	auto&    host_writes         = m_prepare_host_writes;
	retry.clear();
	evicted.clear();
	compacted_addresses.clear();
	compactions.clear();
	moved.clear();
	host_writes.clear();
	std::vector<std::pair<uint32_t, SlotInfo>>                        reallocated;
	std::vector<std::pair<vk::AccelerationStructureKHR, Allocation>> retired_compactions;
	{
		Common::LockGuard lock(m_mutex);
		m_walk_frame = frame;
		DestroyRetired();
		if (PrepareLogEnabled()) {
			g_prepare_stats.arena_used.store(m_arena.Used(), std::memory_order_relaxed);
			g_prepare_stats.arena_local.store(m_arena.LocalReserved(), std::memory_order_relaxed);
			g_prepare_stats.arena_host.store(m_arena.Reserved() - m_arena.LocalReserved(), std::memory_order_relaxed);
		}
		for (const auto index: m_give_up) {
			if (index < m_slot_list.size() && m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
				evicted.push_back({index, m_slot_list[index]->table_index});
				EvictSlot(index);
			}
		}
		m_give_up.clear();
		moved.insert(moved.end(), m_moved_slots.begin(), m_moved_slots.end());
		m_moved_slots.clear();
		for (const auto& pending: m_new_slots) {
			if (!CreateSlot(pending)) {
				ReportAgain(pending.blas_va, pending.root, pending.table_index);
			}
		}
		m_new_slots.clear();
		for (const auto& [index, opaque, alpha]: m_grow) {
			if (m_slot_list[index] == nullptr || m_slot_list[index]->evicted) {
				continue;
			}
			auto& slot = *m_slot_list[index];
			SlotSizes sizes;
			if (!ComputeSlotSizes(opaque, alpha, sizes)) {
				continue;
			}
			RetireResources(slot, UINT32_MAX);
			AllocateSlot(slot, sizes);
			slot.leaf_count  = 0;
			slot.needs_build = true;
			m_build_queue.push_back(index);
			moved.push_back(index);
		}
		m_grow.clear();
		if (m_prepare_id - m_last_scan_prepare >= EvictScanPrepares) {
			m_last_scan_prepare = m_prepare_id;
			std::vector<uint32_t> indices;
			EvictUnused(indices);
			for (const auto index: indices) {
				evicted.push_back({index, m_slot_list[index]->table_index});
			}
			Defragment(moved);
		}
		for (const auto index: m_build_queue) {
			if (index >= m_slot_list.size() || m_slot_list[index] == nullptr || m_slot_list[index]->evicted ||
			    !m_slot_list[index]->needs_build || !m_slot_list[index]->compacted ||
			    m_slot_list[index]->uncompacted_storage == 0) {
				continue;
			}
			auto&      slot     = *m_slot_list[index];
			auto       restored = m_arena.Allocate(slot.uncompacted_storage, 256);
			vk::AccelerationStructureCreateInfoKHR create {};
			create.buffer = restored.buffer->Handle();
			create.offset = restored.offset;
			create.size   = slot.uncompacted_storage;
			create.type   = vk::AccelerationStructureTypeKHR::eBottomLevel;
			vk::AccelerationStructureKHR new_handle = nullptr;
			RequireVulkanSuccess(m_graphics.device.createAccelerationStructureKHR(&create, nullptr, &new_handle),
			                     "restore uncompacted BLAS");
			vk::AccelerationStructureDeviceAddressInfoKHR address_info {};
			address_info.accelerationStructure = new_handle;
			const auto new_address             = m_graphics.device.getAccelerationStructureAddressKHR(address_info);
			RetireStorageOnly(slot.handle, slot.storage);
			slot.storage    = restored;
			slot.handle     = new_handle;
			slot.as_address = new_address;
			slot.compacted  = false;
			slot.built      = false;
			moved.push_back(index);
		}
		for (const auto index: moved) {
			const auto& slot = *m_slot_list[index];
			if (slot.evicted) {
				continue;
			}
			reallocated.push_back({index, SlotInfo {.as_address  = slot.as_address,
			                                        .entry_table = slot.entries.address,
			                                        .capacity0   = slot.capacity0,
			                                        .capacity1   = slot.capacity1,
			                                        .blas_va     = slot.blas_va,
			                                        .root        = slot.root}});
		}
		std::erase_if(m_late_retries, [&](const std::pair<uint64_t, uint32_t>& late) {
			if (late.first > m_prepare_id) {
				return false;
			}
			m_retry.push_back(late.second);
			return true;
		});
		retry.swap(m_retry);
		host_writes.swap(m_host_table_writes);
		std::erase_if(m_dynamic, [&](uint32_t index) {
			auto* released = m_slot_list[index].get();
			if (released == nullptr || released->evicted) {
				return true;
			}
			auto& slot = *released;
			if (slot.dynamic_until <= m_walk_frame) {
				slot.dynamic_until = 0;
				if (slot.fast_built && !slot.needs_build) {
					slot.needs_build = true;
					m_build_queue.push_back(index);
				}
				return true;
			}
			if (!slot.needs_build) {
				slot.needs_build = true;
				m_build_queue.push_back(index);
			}
			return false;
		});
		g_prepare_stats.dynamic.store(static_cast<uint32_t>(m_dynamic.size()), std::memory_order_relaxed);
		if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdCopyAccelerationStructureKHR != nullptr) {
			uint64_t compact_budget_used = 0;
			while (!m_compact_queue.empty() && compactions.size() < MaxCompactionsPerPrepare &&
			       compact_budget_used < MaxCompactBytesPerPrepare) {
				const auto entry = m_compact_queue.front();
				m_compact_queue.pop_front();
				if (entry.slot >= m_slot_list.size() || m_slot_list[entry.slot] == nullptr) {
					continue;
				}
				auto& slot = *m_slot_list[entry.slot];
				if (slot.evicted || !slot.built || slot.needs_build || slot.replaced || slot.dynamic_until != 0 ||
				    slot.fast_built || slot.compacted || slot.handle != entry.src_handle ||
				    slot.refit_seq != slot.built_refit_seq || entry.compacted_size == 0 ||
				    entry.compacted_size >= slot.storage.size) {
					continue;
				}
				auto compact_storage = m_arena.Allocate(entry.compacted_size, 256);
				vk::AccelerationStructureCreateInfoKHR create {};
				create.buffer = compact_storage.buffer->Handle();
				create.offset = compact_storage.offset;
				create.size   = entry.compacted_size;
				create.type   = vk::AccelerationStructureTypeKHR::eBottomLevel;
				vk::AccelerationStructureKHR compact_handle = nullptr;
				RequireVulkanSuccess(
				    m_graphics.device.createAccelerationStructureKHR(&create, nullptr, &compact_handle),
				    "create compacted BLAS");
				vk::AccelerationStructureDeviceAddressInfoKHR address_info {};
				address_info.accelerationStructure = compact_handle;
				const auto compact_address = m_graphics.device.getAccelerationStructureAddressKHR(address_info);
				const auto old_handle      = slot.handle;
				retired_compactions.emplace_back(old_handle, slot.storage);
				slot.storage    = compact_storage;
				slot.handle     = compact_handle;
				slot.as_address = compact_address;
				slot.compacted  = true;
				compacted_addresses.emplace_back(entry.slot, compact_address);
				compactions.push_back({old_handle, compact_handle});
				compact_budget_used += entry.compacted_size;
			}
		}
		const auto counted = std::exchange(m_next_instances, 0u);
		if (counted != 0) {
			m_cpu_counted_sources.insert(source_key);
		}
		const auto last = std::max(m_last_instance_counts[source_key], counted);
		tlas_count      = std::min(m_tlas_capacity,
		                           std::max({m_cpu_counted_sources.contains(source_key) ? 1024u : 4096u,
		                                     m_instance_floors[source_key], (last + last / 4 + 255u) & ~255u}));
		used_limit      = std::min<uint32_t>(static_cast<uint32_t>(m_slot_list.size()), SlotCapacity);
		need_build_slot = !m_build_queue.empty();
	}
	if (need_build_slot) {
		const uint32_t build_slot = m_build_readback_index;
		auto&          build_rb   = m_build_readbacks[build_slot];
		if (build_rb.tick != 0) {
			if (m_scheduler.IsFree(build_rb.tick)) {
				m_scheduler.PopPendingOperations(false);
			}
			if (build_rb.tick != 0) {
				KYTY_FRAME_STAGE(Readback);
				m_scheduler.Wait(build_rb.tick);
				m_scheduler.PopPendingOperations(true);
			}
		}
		readback.build_slot = build_slot;
	}
	cmd = m_scheduler.Current().Handle();
	StampPhase(cmd, 0);
	m_prepare_id++;

	MemoryBarrier(cmd,
	              vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader |
	                  vk::PipelineStageFlagBits2::eTransfer | AsBuildStage,
	              vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
	              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer |
	                  AsBuildStage,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
	                  vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eAccelerationStructureReadKHR |
	                  vk::AccessFlagBits2::eAccelerationStructureWriteKHR);
	if (!m_cleared) {
		m_cleared = true;
		for (const auto* buffer: {m_table.get(), m_slots.get(), m_context_table.get()}) {
			cmd.fillBuffer(buffer->Handle(), 0, buffer->Size(), 0);
		}
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_buffer_cache.GetFaultBuffer()->Handle(),
		             BufferCache::RT_CONTEXT_OFFSET, &m_context_address,
		             sizeof(m_context_address));
	}
	const auto forget = [&](uint32_t table_index) {
		const std::array<uint64_t, 2> tombstone {TableTombstone, 0};
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_table->Handle(), uint64_t {table_index} * TableStride, tombstone.data(),
		             sizeof(tombstone));
	};
	for (const auto index: retry) {
		forget(index);
	}
	for (const auto& [index, table_index]: evicted) {
		constexpr SlotInfo cleared {};
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_slots->Handle(), uint64_t {index} * SlotStride, &cleared, sizeof(cleared));
		if (table_index != UINT32_MAX) {
			forget(table_index);
		}
	}
	for (const auto& [index, key, encoded]: host_writes) {
		const std::array<uint32_t, 4> entry {static_cast<uint32_t>(key), static_cast<uint32_t>(key >> 32u),
		                                     encoded, 0};
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_table->Handle(), uint64_t {TableEntries + index} * TableStride, entry.data(),
		             sizeof(entry));
	}
	for (const auto& [index, info]: reallocated) {
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_slots->Handle(), uint64_t {index} * SlotStride, &info, sizeof(info));
	}
	for (const auto& [index, address]: compacted_addresses) {
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_slots->Handle(),
		             uint64_t {index} * SlotStride + offsetof(SlotInfo, as_address), &address, sizeof(address));
	}
	if (!compactions.empty()) {
		const auto* copies        = cmd.CopyArray(compactions.data(), compactions.size());
		const auto  compact_count = static_cast<uint32_t>(compactions.size());
		cmd.Custom([copies, compact_count](vk::CommandBuffer c) {
			for (uint32_t i = 0; i < compact_count; i++) {
				vk::CopyAccelerationStructureInfoKHR copy_info {};
				copy_info.src  = copies[i].src;
				copy_info.dst  = copies[i].dst;
				copy_info.mode = vk::CopyAccelerationStructureModeKHR::eCompact;
				c.copyAccelerationStructureKHR(&copy_info);
			}
		});
	}
	if (!retired_compactions.empty()) {
		Common::LockGuard lock(m_mutex);
		for (const auto& [old_handle, old_storage]: retired_compactions) {
			RetireStorageOnly(old_handle, old_storage);
		}
	}
	cmd.fillBuffer(m_walk_state->Handle(), 0, StateSize, 0);
	MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer | AsBuildStage,
	              vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
	              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer |
	                  AsBuildStage,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
	                  vk::AccessFlagBits2::eTransferWrite |
	                  vk::AccessFlagBits2::eAccelerationStructureReadKHR);
	const auto in_srt = [&](uint32_t slot) {
		return slot != ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot &&
		       (uint64_t {slot} + 1) * sizeof(uint32_t) <= flattened_srt.range;
	};
	const bool     header_given    = source.header != 0 || psr || in_user;
	const bool     header_in_state = header_given || (flattened_srt.buffer && in_srt(source.header_slots[0]) &&
	                                                  in_srt(source.header_slots[1]));
	const uint64_t given           = in_user ? UserDataHeader(user_pointer) : source.header;
	if (header_given) {
		UpdateBuffer(cmd, m_scheduler, *m_upload, m_walk_state->Handle(), offsetof(RtState, header_va), &given, sizeof(given));
		MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
		              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer,
		              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
		                  vk::AccessFlagBits2::eTransferWrite);
	} else if (header_in_state) {
		const std::array<vk::BufferCopy, 2> words {{
		    {flattened_srt.offset + uint64_t {source.header_slots[0]} * sizeof(uint32_t),
		     offsetof(RtState, header_va), sizeof(uint32_t)},
		    {flattened_srt.offset + uint64_t {source.header_slots[1]} * sizeof(uint32_t),
		     offsetof(RtState, header_va) + sizeof(uint32_t), sizeof(uint32_t)},
		}};
		cmd.copyBuffer(flattened_srt.buffer, m_walk_state->Handle(), static_cast<uint32_t>(words.size()),
		               words.data());
		MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
		              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer,
		              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
		                  vk::AccessFlagBits2::eTransferWrite);
	}

	m_buffer_cache.PrepareFaultBuffer();
	const auto* fault_buffer = m_buffer_cache.GetFaultBuffer();
	const std::array<vk::DescriptorBufferInfo, WalkBindings> infos {{
	    {fault_buffer->Handle(), 0, fault_buffer->Size()},
	}};
	std::array<vk::WriteDescriptorSet, WalkBindings> writes {};
	for (uint32_t i = 0; i < WalkBindings; i++) {
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[i].pBufferInfo     = &infos[i];
	}
	cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_blas_layout, 0, WalkBindings,
	                         writes.data());

	m_blas_flags = (((source.layout[3] >> BlasNodeCountBit) & 1u) != 0 ? BlasNodeCountAt80 : 0u) |
	               (psr ? BlasPsrHeader : 0u);
	const bool gathered = RecordBuilds(cmd);
	m_walks_announced = false;
	StampPhase(cmd, 1);

	cmd.fillBuffer(m_instances->Handle(), 0, uint64_t {tlas_count} * InstanceStride, 0);
	MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
	              vk::PipelineStageFlagBits2::eComputeShader,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
	cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_tlas_layout, 0, WalkBindings,
	                         writes.data());

	if (PrepareLogEnabled()) {
		g_prepare_stats.prepares.Add(1);
		SummarizePreparations(frame);
	}
	const TlasPush tlas_push {
	    .user_ptr_va       = user_pointer,
	    .state             = m_walk_state->BufferDeviceAddress(),
	    .queue             = m_queue->BufferDeviceAddress(),
	    .instance_nodes    = m_instance_nodes->BufferDeviceAddress() + uint64_t {context} * InstanceCapacity * 4,
	    .instances         = m_instances->BufferDeviceAddress(),
	    .table             = m_table->BufferDeviceAddress(),
	    .slots             = m_slots->BufferDeviceAddress(),
	    .missing           = m_missing->BufferDeviceAddress(),
	    .context           = m_context_address + uint64_t {context} * ContextStride,
	    .tlas_address      = tlas_object.address,
	    .verify_list       = m_verify_list->BufferDeviceAddress(),
	    .header_offset     = header_in_state ? HeaderInState : source.header_offset,
	    .root              = source.root,
	    .instance_capacity = tlas_count,
	    .table_mask        = TableEntries - 1,
	    .prepare_id        = VerifyEpoch(psr, gathered, frame, m_prepare_id),
	    .verify            = 1u | (count_rays ? 2u : 0u) | (per_lane ? 4u : 0u) | 8u,
	    .layout            = source.layout,
	};
	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, m_tlas_pipeline);
	cmd.pushConstants(m_tlas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(tlas_push),
	                  &tlas_push);
	cmd.dispatch(1, 1, 1);
	MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
	              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eDrawIndirect |
	                  AsBuildStage,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
	                  vk::AccessFlagBits2::eIndirectCommandRead);
	StampPhase(cmd, 2);

	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, m_blas_pipeline);
	cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_blas_layout, 0, WalkBindings,
	                         writes.data());
	BlasPush blas_push {m_missing->BufferDeviceAddress(), m_pool->BufferDeviceAddress(),
	                    m_slots->BufferDeviceAddress(),   m_walk_state->BufferDeviceAddress(),
	                    m_changed->BufferDeviceAddress(), ModeCount,
	                    PoolCapacity,                     0,
	                    ChangedCapacity,                  m_prepare_id,
	                    m_blas_flags};
	cmd.pushConstants(m_blas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(blas_push),
	                  &blas_push);
	cmd.dispatchIndirect(m_walk_state->Handle(), StateDispatch);
	blas_push.jobs = m_verify_list->BufferDeviceAddress();
	blas_push.mode = ModeVerify;
	cmd.pushConstants(m_blas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(blas_push),
	                  &blas_push);
	cmd.dispatchIndirect(m_walk_state->Handle(), StateVerify);

	{
		const auto handle    = tlas_object.handle;
		const auto instances = m_instances->BufferDeviceAddress();
		const auto scratch   = m_build_scratch->BufferDeviceAddress();
		cmd.Custom([handle, instances, scratch, tlas_count](vk::CommandBuffer c) {
			vk::AccelerationStructureGeometryKHR geometry {};
			geometry.geometryType = vk::GeometryTypeKHR::eInstances;
			geometry.geometry.instances.sType =
			    vk::StructureType::eAccelerationStructureGeometryInstancesDataKHR;
			geometry.geometry.instances.arrayOfPointers    = VK_FALSE;
			geometry.geometry.instances.data.deviceAddress = instances;
			vk::AccelerationStructureBuildGeometryInfoKHR info {};
			info.type                      = vk::AccelerationStructureTypeKHR::eTopLevel;
			info.flags                     = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild;
			info.mode                      = vk::BuildAccelerationStructureModeKHR::eBuild;
			info.dstAccelerationStructure  = handle;
			info.geometryCount             = 1;
			info.pGeometries               = &geometry;
			info.scratchData.deviceAddress = scratch;
			vk::AccelerationStructureBuildRangeInfoKHR range {};
			range.primitiveCount      = tlas_count;
			const auto* range_pointer = &range;
			c.buildAccelerationStructuresKHR(1, &info, &range_pointer);
		});
		StampBuild(cmd);
	}
	MemoryBarrier(cmd, AsBuildStage | vk::PipelineStageFlagBits2::eComputeShader,
	              vk::AccessFlagBits2::eAccelerationStructureWriteKHR | vk::AccessFlagBits2::eShaderWrite,
	              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eAllGraphics |
	                  vk::PipelineStageFlagBits2::eTransfer,
	              vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead |
	                  vk::AccessFlagBits2::eTransferRead);
	StampPhase(cmd, 3);

	const uint64_t       base         = readback.offset;
	const auto           dst          = m_readback_buffer->Handle();
	const uint64_t       current_tick = m_scheduler.CurrentTick();
	const vk::BufferCopy state_copy {0, base, StateSize};
	const vk::BufferCopy missing_copy {0, base + ReadbackMissing, uint64_t {MissingCapacity} * MissingStride};
	const vk::BufferCopy changed_copy {0, base + ReadbackChanged, uint64_t {ChangedCapacity} * 4};
	cmd.copyBuffer(m_walk_state->Handle(), dst, 1, &state_copy);
	cmd.copyBuffer(m_missing->Handle(), dst, 1, &missing_copy);
	if (readback.build_count != 0) {
		auto&                build_rb = m_build_readbacks[readback.build_slot];
		const vk::BufferCopy jobs_copy {0, build_rb.offset, uint64_t {readback.build_count} * JobStride};
		const auto           build_dst = m_build_readback_buffer->Handle();
		cmd.copyBuffer(m_jobs->Handle(), build_dst, 1, &jobs_copy);
		if (m_build_readback_barrier_tick != current_tick) {
			m_scheduler.Current().DeferHostReadBarrier(build_dst, vk::PipelineStageFlagBits::eTransfer,
			                                           vk::AccessFlagBits::eTransferWrite);
			m_build_readback_barrier_tick = current_tick;
		}
		build_rb.tick          = current_tick;
		m_build_readback_index = (m_build_readback_index + 1) % m_build_readbacks.size();
	} else {
		readback.build_slot = UINT32_MAX;
	}
	cmd.copyBuffer(m_changed->Handle(), dst, 1, &changed_copy);
	if (used_limit != 0) {
		const vk::BufferCopy used_copy {0, base + ReadbackUsed, uint64_t {used_limit} * 4};
		cmd.copyBuffer(m_verify_list->Handle(), dst, 1, &used_copy);
	}
	MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer, {},
	              vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer, {});
	if (m_readback_barrier_tick != current_tick) {
		m_scheduler.Current().DeferHostReadBarrier(dst, vk::PipelineStageFlagBits::eTransfer,
		                                           vk::AccessFlagBits::eTransferWrite);
		m_readback_barrier_tick = current_tick;
	}
	StampPhase(cmd, 4);
	readback.tick        = current_tick;
	readback.used_limit  = used_limit;
	readback.prepare_id  = m_prepare_id;
	readback.capacity    = tlas_count;
	readback.preparation = m_preparations.load(std::memory_order_relaxed) + 1;
	m_preparations.store(readback.preparation, std::memory_order_release);
	m_scheduler.DeferHostOperation([this, &readback] { ProcessReadback(readback); });
	m_readback_index = (m_readback_index + 1) % m_readbacks.size();
}

void RayTracing::ProcessReadback(Readback& readback) {
	ReadPhases(readback);
	const uint64_t align = std::max<uint64_t>(256u, m_graphics.physical_device_properties.limits.nonCoherentAtomSize);
	const uint64_t valid_bytes     = ReadbackUsed + uint64_t {readback.used_limit} * 4;
	const uint64_t invalidate_size = std::min(m_readback_stride, (valid_bytes + align - 1u) & ~(align - 1u));
	m_readback_buffer->Invalidate(readback.offset, invalidate_size);
	const auto* bytes = m_readback_buffer->Mapped().data() + readback.offset;
	RtState     state {};
	std::memcpy(&state, bytes, sizeof(state));
	const auto               missing_count = std::min(state.missing_count, MissingCapacity);
	{
		std::lock_guard outcome(m_outcome_mutex);
		m_outcomes[readback.preparation % m_outcomes.size()] = {
		    readback.preparation,
		    {std::max(state.missing_count, state.unknown_blas),
		     state.dispatch[1] != 0 && (state.overflow & StateUnmapped) != 0, (state.overflow & StateFull) != 0}};
	}
	std::vector<PendingSlot> pending;
	std::vector<uint32_t>    retry;
	Common::LockGuard        lock(m_mutex);
	m_processed_prepare_id = std::max(m_processed_prepare_id, readback.prepare_id);
	if (state.dispatch[1] == 0) {
		(state.header_va == 0 ? g_rt_stats.walks_null_header : g_rt_stats.walks_bad_header).Add();
		g_rt_stats.last_unpublished.store(readback.shader_hash, std::memory_order_relaxed);
	} else if ((state.overflow & StateUnmapped) != 0) {
		g_rt_stats.walks_uncached.Add();
		g_rt_stats.last_uncached.store(readback.shader_hash, std::memory_order_relaxed);
	}
	if (state.dispatch[1] != 0) {
		const bool complete = state.unknown_blas == 0 && (state.overflow & (StateFull | StateUnmapped)) == 0;
		auto&      run      = m_incomplete[readback.source_key];
		if (complete) {
			run.count = 0;
		} else {
			g_prepare_stats.incomplete.Add(1);
			for (auto seen = g_prepare_stats.unknown_max.load(std::memory_order_relaxed);
			     seen < state.unknown_blas &&
			     !g_prepare_stats.unknown_max.compare_exchange_weak(seen, state.unknown_blas, std::memory_order_relaxed);) {
			}
			g_rt_stats.walks_incomplete.Add();
			g_rt_stats.incomplete_instances.Add(state.unknown_blas);
			g_rt_stats.last_incomplete.store(readback.shader_hash, std::memory_order_relaxed);
			if (++run.count >= IncompleteWalksNoted && !run.noted) {
				run.noted = true;
				::Log::WriteToConsoleAndLog(fmt::format(
				    "[RT] host TLAS of cs {}: {} incomplete walks in a row ({} instances without a built BLAS): its rays "
				    "miss these instances until a walk finds every BLAS\n",
				    RtShader(readback.shader_hash), run.count, state.unknown_blas));
			}
		}
	}
	if ((state.overflow & StateFull) != 0) {
		g_rt_stats.walks_overflow.Add();
		g_rt_stats.last_overflow.store(readback.shader_hash, std::memory_order_relaxed);
		g_rt_stats.last_overflow_instances.store(state.instance_count, std::memory_order_relaxed);
		g_rt_stats.last_overflow_capacity.store(readback.capacity, std::memory_order_relaxed);
		g_rt_stats.last_overflow_boxes.store(state.box_count, std::memory_order_relaxed);
		auto& floor = m_instance_floors[readback.source_key];
		floor       = std::max(floor, (state.instance_count + 255u) & ~255u);
	}
	SummarizeRayTracing();
	if (PrepareLogEnabled()) {
		g_prepare_stats.walks.Add(1);
		g_prepare_stats.instances.Add(state.instance_count);
		for (auto seen = g_prepare_stats.instances_max.load(std::memory_order_relaxed);
		     seen < state.instance_count &&
		     !g_prepare_stats.instances_max.compare_exchange_weak(seen, state.instance_count, std::memory_order_relaxed);) {
		}
	}
	g_prepare_stats.missing.Add(missing_count);
	g_prepare_stats.verified.Add(std::min(state.verify_count, SlotCapacity));
	for (uint32_t i = 0; i < missing_count; i++) {
		MissingEntry entry {};
		std::memcpy(&entry, bytes + ReadbackMissing + uint64_t {i} * MissingStride, sizeof(entry));
		if (entry.flags != 0) {
			g_prepare_stats.count_overflows.Add(1);
		}
		if (entry.flags != 0 || entry.leaf_count == 0) {
			ReportAgain(entry.blas_va, entry.root, entry.table_index);
			continue;
		}
		m_new_slots.push_back({entry.blas_va, entry.root, entry.table_index, entry.leaf_count,
		                       entry.opaque_count, entry.alpha_count});
	}
	const uint8_t* job_bytes = nullptr;
	if (readback.build_count != 0 && readback.build_slot < m_build_readbacks.size()) {
		const auto&    build_rb   = m_build_readbacks[readback.build_slot];
		const uint64_t jobs_bytes = std::min(m_build_readback_stride,
		                                     ((uint64_t {readback.build_count} * JobStride) + align - 1u) & ~(align - 1u));
		m_build_readback_buffer->Invalidate(build_rb.offset, jobs_bytes);
		job_bytes = m_build_readback_buffer->Mapped().data() + build_rb.offset;
	}
	for (uint32_t i = 0; job_bytes != nullptr && i < readback.build_count && i < readback.build_slots.size(); i++) {
		Job job {};
		std::memcpy(&job, job_bytes + uint64_t {i} * JobStride, sizeof(job));
		if ((job.result & 1u) == 0 && ((job.result >> 1u) & 5u) != 0) {
			g_prepare_stats.job_overflows.Add(1);
			const auto index = readback.build_slots[i];
			if (m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
				auto& slot = *m_slot_list[index];
				if (((job.result >> 1u) & 1u) != 0) {
					slot.leaf_count = 0;
				}
				if (!slot.needs_build) {
					slot.needs_build = true;
					m_build_queue.push_back(index);
				}
			}
		}
		if ((job.result & (JobLayoutMismatch | JobLayoutStale)) != 0) {
			const auto index = readback.build_slots[i];
			if (m_slot_list[index] != nullptr && !m_slot_list[index]->evicted &&
			    !m_slot_list[index]->layout.empty()) {
				m_give_up.push_back(index);
			}
			continue;
		}
		if (job.leaves != 0 && (job.result & 0xfu) == 0) {
			const auto index = readback.build_slots[i];
			if (m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
				m_slot_list[index]->leaf_count = job.leaves;
			}
		}
		if ((job.result & 0xfu) == 0 && job.layout == 0) {
			const auto index = readback.build_slots[i];
			if (m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
				const auto& slot = *m_slot_list[index];
				if (slot.capacity0 > job.capacity0 * 2 + 1024 || slot.capacity1 > job.capacity1 * 2 + 1024) {
					m_grow.push_back({index, job.capacity0, job.capacity1});
				}
			}
		}
		if ((job.result & 1u) != 0) {
			const auto index = readback.build_slots[i];
			if (m_slot_list[index] != nullptr && !m_slot_list[index]->evicted) {
				m_grow.push_back({index, job.capacity0, job.capacity1});
			}
		}
	}
	const auto changed = std::min(state.changed_count, ChangedCapacity);
	g_prepare_stats.changed.Add(changed);
	for (uint32_t i = 0; i < changed; i++) {
		uint32_t index = 0;
		std::memcpy(&index, bytes + ReadbackChanged + uint64_t {i} * 4, sizeof(index));
		if (index >= m_slot_list.size() || m_slot_list[index] == nullptr ||
		    m_slot_list[index]->evicted) {
			continue;
		}
		auto& slot = *m_slot_list[index];
		if (slot.dynamic_until == 0) {
			m_dynamic.push_back(index);
		}
		slot.dynamic_until = std::max(m_walk_frame, readback.frame) + DynamicFrames;
		if (!slot.needs_build) {
			slot.needs_build = true;
			m_build_queue.push_back(index);
		}
	}
	const auto used = std::min(state.verify_count, readback.used_limit);
	for (uint32_t i = 0; i < used; i++) {
		uint32_t index = 0;
		std::memcpy(&index, bytes + ReadbackUsed + uint64_t {i} * 4, sizeof(index));
		if (index < m_slot_list.size() && m_slot_list[index] != nullptr &&
		    !m_slot_list[index]->evicted) {
			auto& slot          = *m_slot_list[index];
			slot.last_use_frame = std::max(slot.last_use_frame, readback.frame);
		}
	}
	m_last_instance_counts[readback.source_key] = state.instance_count;
	if (!readback.compact_queries.empty() && m_compact_queries != nullptr &&
	    readback.build_slot < m_build_readbacks.size()) {
		const auto first = readback.build_slot * MaxCompactQueriesPerReadback;
		const auto count = static_cast<uint32_t>(readback.compact_queries.size());
		std::vector<uint64_t> compact_sizes(count);
		if (m_graphics.device.getQueryPoolResults(m_compact_queries, first, count, count * sizeof(uint64_t),
		                                          compact_sizes.data(), sizeof(uint64_t),
		                                          vk::QueryResultFlagBits::e64) == vk::Result::eSuccess) {
			for (uint32_t i = 0; i < count && m_compact_queue.size() < MaxCompactQueue; i++) {
				const auto&    q       = readback.compact_queries[i];
				const uint64_t aligned = (compact_sizes[i] + 255u) & ~uint64_t {255};
				if (aligned == 0 || aligned + 4096 > q.storage_size || aligned * 10 > q.storage_size * 9) {
					continue;
				}
				if (q.slot >= m_slot_list.size() || m_slot_list[q.slot] == nullptr) {
					continue;
				}
				const auto& slot = *m_slot_list[q.slot];
				if (slot.evicted || !slot.built || slot.needs_build || slot.replaced || slot.dynamic_until != 0 ||
				    slot.fast_built || slot.compacted || slot.handle != q.handle ||
				    slot.refit_seq != slot.built_refit_seq) {
					continue;
				}
				m_compact_queue.push_back({q.slot, q.handle, aligned});
			}
		}
		readback.compact_queries.clear();
	}
	if (readback.build_slot < m_build_readbacks.size()) {
		m_build_readbacks[readback.build_slot].tick = 0;
		readback.build_slot                         = UINT32_MAX;
	}
	readback.tick = 0;
}

uint32_t RayTracing::HleTlasHeader(uint32_t count, HleTlasFormat format,
                                         std::array<uint32_t, 32>& header) noexcept {
	count          = std::min(count, HleTlasMaxInstances);
	uint32_t nodes = 0;
	for (uint32_t n = std::max((count + 3u) / 4u, 1u);; n = (n + 3u) / 4u) {
		nodes += n;
		if (n == 1u) {
			break;
		}
	}
	const uint32_t instance_offset = 256u + nodes * 128u;
	header                         = {};
	header[0]                      = 0x5f525350u;
	header[1]                      = 0x4c485642u;
	header[4]                      = instance_offset + count * 128u;
	if (format == HleTlasFormat::Base252) {
		header[2]  = 0xbbe6e938u;
		header[6]  = 0x24u;
		header[10] = instance_offset;
		header[20] = count + 4u;
		header[29] = count;
	} else {
		header[2]  = 0x5d1cba8cu;
		header[6]  = 0x00020024u;
		header[12] = instance_offset;
		header[22] = count + 4u;
		header[28] = count;
	}
	return header[4];
}

void RayTracing::RecordHleTlas(const CommandRecorder& command, uint64_t input_va,
                                     uint32_t count, uint32_t stride, uint64_t header_va,
                                     HleTlasFormat format) {
	NoteGuestOperation();
	if (!m_enabled || header_va == 0 || (count != 0 && input_va == 0) || !EnsureSlots()) {
		return;
	}
	constexpr auto rt_producer_stages =
	    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader |
	    vk::PipelineStageFlagBits2::eTransfer | AsBuildStage;
	MemoryBarrier(command, rt_producer_stages,
	              vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
	              vk::PipelineStageFlagBits2::eComputeShader,
	              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
	auto* fault_buffer = m_buffer_cache.GetFaultBuffer();
	const vk::DescriptorBufferInfo fault_info {fault_buffer->Handle(), 0, fault_buffer->Size()};
	vk::WriteDescriptorSet write {};
	write.dstBinding      = 0;
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &fault_info;
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_hle_tlas_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_hle_tlas_layout, 0, 1, &write);
	const HleTlasPush push {input_va,
	                        header_va,
	                        m_hle_tlas_scratch->BufferDeviceAddress(),
	                        count,
	                        stride,
	                        static_cast<uint32_t>(format),
	                        0};
	command.pushConstants(m_hle_tlas_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	MemoryBarrier(command, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
	              rt_producer_stages,
	              vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
}

void RayTracing::NoteGuestBlasBuilds(std::span<const GuestBlasBuild> builds) {
	NoteGuestOperation();
	if (!m_enabled || !EnsureSlots()) {
		return;
	}
	Common::LockGuard lock(m_mutex);
	for (const auto& build: builds) {
		if (build.blas_va == 0 || build.geometries.empty()) {
			continue;
		}
		std::vector<std::array<uint32_t, 4>> layout;
		std::array<uint64_t, 2>              totals {};
		for (const auto& [triangles, opaque]: build.geometries) {
			auto& total = totals[opaque ? 0 : 1];
			layout.push_back({static_cast<uint32_t>(total), triangles, opaque ? 1u : 0u, 0u});
			total += triangles;
		}
		if (totals[0] + totals[1] == 0 || totals[0] + totals[1] > MaxSlotTriangles) {
			continue;
		}
		const auto capacity0 = static_cast<uint32_t>(std::max<uint64_t>(totals[0], 1));
		const auto capacity1 = static_cast<uint32_t>(std::max<uint64_t>(totals[1], 1));
		uint32_t index = UINT32_MAX;
		if (const auto it = m_slots_by_blas.find(build.blas_va); it != m_slots_by_blas.end()) {
			for (const auto candidate: it->second) {
				if (m_slot_list[candidate]->root == GuestBlasRoot) {
					index = candidate;
				}
			}
		}
		if (index != UINT32_MAX) {
			auto& slot = *m_slot_list[index];
			if (slot.capacity0 != capacity0 || slot.capacity1 != capacity1) {
				SlotSizes sizes;
				if (!ComputeSlotSizes(capacity0, capacity1, sizes, true)) {
					continue;
				}
				RetireResources(slot, UINT32_MAX);
				AllocateSlot(slot, sizes);
				m_moved_slots.push_back(index);
			}
			slot.layout        = std::move(layout);
			slot.header_layout = build.header_layout;
			slot.leaf_count = static_cast<uint32_t>(totals[0] + totals[1]);
			slot.replaced   = true;
			g_prepare_stats.guest_rebuilds.Add(1);
			if (!slot.needs_build) {
				slot.needs_build = true;
				m_build_queue.push_back(index);
			}
			continue;
		}
		g_prepare_stats.guest_builds.Add(1);
		SlotSizes sizes;
		if (!ComputeSlotSizes(capacity0, capacity1, sizes, true)) {
			continue;
		}
		if (const auto created = CreateHostSlot(build.blas_va, sizes); created != UINT32_MAX) {
			auto& slot         = *m_slot_list[created];
			slot.layout        = std::move(layout);
			slot.header_layout = build.header_layout;
			slot.leaf_count    = static_cast<uint32_t>(totals[0] + totals[1]);
		}
	}
}

uint32_t RayTracing::FindHostSlotIndex(uint64_t blas_va) const {
	if (const auto it = m_slots_by_blas.find(blas_va); it != m_slots_by_blas.end()) {
		for (const auto candidate: it->second) {
			if (m_slot_list[candidate]->root == GuestBlasRoot) {
				return candidate;
			}
		}
	}
	return UINT32_MAX;
}

uint32_t RayTracing::CreateHostSlot(uint64_t blas_va, const SlotSizes& sizes) {
	const uint64_t key  = blas_va ^ (uint64_t {GuestBlasRoot} << 48u);
	const uint32_t hash = TableHash(key);
	uint32_t       host = UINT32_MAX;
	for (uint32_t probe = 0; probe < HostTableProbes; probe++) {
		const uint32_t candidate = (hash + probe) & (HostTableEntries - 1);
		if (m_host_keys[candidate] == 0 || m_host_keys[candidate] == TableTombstone) {
			host = candidate;
			break;
		}
	}
	if (host == UINT32_MAX) {
		return UINT32_MAX;
	}
	uint32_t index = UINT32_MAX;
	if (!m_free_slots.empty()) {
		index = m_free_slots.back();
		m_free_slots.pop_back();
	} else if (m_slot_list.size() < SlotCapacity) {
		index = static_cast<uint32_t>(m_slot_list.size());
		m_slot_list.emplace_back();
	} else {
		return UINT32_MAX;
	}
	auto slot              = std::make_unique<Slot>();
	slot->blas_va          = blas_va;
	slot->root             = GuestBlasRoot;
	slot->table_index      = UINT32_MAX;
	slot->host_table_index = host;
	slot->last_use_frame   = m_walk_frame;
	AllocateSlot(*slot, sizes);
	slot->needs_build = true;
	m_slots_by_blas[blas_va].push_back(index);
	m_build_queue.push_back(index);
	m_slot_list[index] = std::move(slot);
	m_host_keys[host]  = key;
	m_host_table_writes.emplace_back(host, key, index + 1);
	g_prepare_stats.host_created.Add(1);
	return index;
}

void RayTracing::NoteGuestBlasDecompressed(uint64_t blas_va, uint64_t memory_size) {
	NoteGuestOperation();
	if (!m_enabled || blas_va == 0 || !EnsureSlots()) {
		return;
	}
	Common::LockGuard lock(m_mutex);
	if (const auto index = FindHostSlotIndex(blas_va); index != UINT32_MAX) {
		auto& slot     = *m_slot_list[index];
		slot.layout.clear();
		slot.refit_seq = 0;
		slot.replaced  = true;
		g_prepare_stats.decompressed_again.Add(1);
		if (!slot.needs_build) {
			slot.needs_build = true;
			m_build_queue.push_back(index);
		}
		return;
	}
	const auto bound = static_cast<uint32_t>(
	    std::clamp<uint64_t>(memory_size / DecompressBytesPerTriangle, 1, MaxSlotTriangles / 2));
	g_prepare_stats.decompressed.Add(1);
	SlotSizes sizes;
	if (memory_size == 0 || !ComputeSlotSizes(bound, bound, sizes, true)) {
		return;
	}
	if (const auto created = CreateHostSlot(blas_va, sizes); created != UINT32_MAX) {
		m_slot_list[created]->leaf_count = bound;
	}
}

std::vector<std::pair<uint64_t, uint32_t>> RayTracing::DropHleRefitOutsideGuest(
    std::vector<uint64_t>& blases, std::vector<uint32_t>& sizes, std::vector<HleRefitGeometry>& geometries,
    const std::function<uint32_t(uint64_t)>& read_size) {
	std::vector<std::pair<uint64_t, uint32_t>> dropped;
	sizes.clear();
	size_t kept = 0;
	for (size_t i = 0; i < blases.size(); i++) {
		const auto blas = blases[i];
		uint32_t   size = 0;
		if (blas != 0) {
			if (!GuestRange {blas, HleRefitBlasHeaderBytes}.Valid()) {
				dropped.emplace_back(blas, 0u);
				continue;
			}
			size = read_size(blas);
			if (size > HleRefitBlasHeaderBytes && !GuestRange {blas, size}.Valid()) {
				dropped.emplace_back(blas, size);
				continue;
			}
		}
		blases[kept++] = blas;
		sizes.push_back(size);
	}
	blases.resize(kept);
	if (!dropped.empty()) {
		std::erase_if(geometries, [&](const HleRefitGeometry& geometry) {
			return std::ranges::any_of(dropped, [&](const auto& entry) { return entry.first == geometry.blas; });
		});
	}
	return dropped;
}

void RayTracing::RecordHleRefit(const CommandRecorder& command, std::span<const uint64_t> blases,
                                      std::span<const HleRefitGeometry> geometries, uint32_t header_layout,
                                      bool arguments) {
	NoteGuestOperation();
	if (!m_enabled || blases.empty() || !EnsureSlots()) {
		return;
	}
	static_assert(sizeof(HleRefitGeometry) == HleRefitGeometryStride);
	if (!arguments) {
		Common::LockGuard lock(m_mutex);
		m_refit_seq++;
		g_prepare_stats.guest_refits.Add(blases.size());
		for (const auto blas: blases) {
			if (const auto it = m_slots_by_blas.find(blas); it != m_slots_by_blas.end()) {
				for (const auto index: it->second) {
					auto& slot     = *m_slot_list[index];
					slot.refit_seq = m_refit_seq;
					if (slot.built && !slot.needs_build) {
						slot.needs_build = true;
						m_build_queue.push_back(index);
					}
				}
			}
		}
	}
	CommandRecorder cmd = command;
	const auto upload = [&](uint64_t offset, const uint8_t* data, uint64_t size) {
		for (uint64_t done = 0; done < size;) {
			const auto chunk = static_cast<uint32_t>(std::min<uint64_t>(size - done, 65536));
			UpdateBuffer(cmd, m_scheduler, *m_upload, m_hle_jobs->Handle(), offset + done, data + done, chunk);
			done += chunk;
		}
	};
	auto* fault_buffer = m_buffer_cache.GetFaultBuffer();
	const vk::DescriptorBufferInfo fault_info {fault_buffer->Handle(), 0, fault_buffer->Size()};
	vk::WriteDescriptorSet write {};
	write.dstBinding      = 0;
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &fault_info;
	const auto jobs = m_hle_jobs->BufferDeviceAddress();
	const auto pass = [&](std::span<const HleRefitGeometry> batch_geometries, std::span<const uint64_t> batch_blases) {
		const uint64_t geometry_bytes = uint64_t {HleRefitGeometryStride} * batch_geometries.size();
		const uint64_t blas_offset    = (geometry_bytes + 255u) & ~uint64_t {255};
		const uint64_t blas_bytes     = uint64_t {HleRefitBlasStride} * batch_blases.size();
		MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eAllCommands,
		              vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
		              vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
		              vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderRead |
		                  vk::AccessFlagBits2::eShaderWrite);
		if (geometry_bytes != 0) {
			upload(0, reinterpret_cast<const uint8_t*>(batch_geometries.data()), geometry_bytes);
		}
		if (blas_bytes != 0) {
			std::vector<uint64_t> blas_jobs(batch_blases.size() * 2);
			for (size_t i = 0; i < batch_blases.size(); i++) {
				blas_jobs[i * 2] = batch_blases[i];
			}
			upload(blas_offset, reinterpret_cast<const uint8_t*>(blas_jobs.data()), blas_bytes);
		}
		cmd.fillBuffer(m_hle_state->Handle(), 0, HleRefitStateSize, 0);
		MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
		              vk::PipelineStageFlagBits2::eComputeShader,
		              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
		cmd.bindPipeline(vk::PipelineBindPoint::eCompute, m_hle_refit_pipeline);
		cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_hle_refit_layout, 0, 1, &write);
		HleRefitPush push {jobs,
		                   m_hle_pool->BufferDeviceAddress(),
		                   m_hle_state->BufferDeviceAddress(),
		                   0,
		                   static_cast<uint32_t>(batch_geometries.size()),
		                   HleRefitPoolCapacity,
		                   header_layout};
		if (!batch_geometries.empty()) {
			cmd.pushConstants(m_hle_refit_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
			cmd.dispatch(static_cast<uint32_t>(batch_geometries.size()), 1, 1);
			MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
			              vk::PipelineStageFlagBits2::eComputeShader,
			              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
		}
		if (!batch_blases.empty()) {
			push.jobs      = jobs + blas_offset;
			push.mode      = arguments ? 2 : 1;
			push.job_count = static_cast<uint32_t>(batch_blases.size());
			cmd.pushConstants(m_hle_refit_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
			cmd.dispatch(static_cast<uint32_t>(batch_blases.size()), 1, 1);
		}
		MemoryBarrier(cmd, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
		              vk::PipelineStageFlagBits2::eAllCommands,
		              vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
	};
	const uint64_t geometry_bytes = uint64_t {HleRefitGeometryStride} * geometries.size();
	const uint64_t blas_bytes     = uint64_t {HleRefitBlasStride} * blases.size();
	if (((geometry_bytes + 255u) & ~uint64_t {255}) + blas_bytes <= HleRefitJobsSize) {
		pass(geometries, blases);
		return;
	}
	constexpr size_t GeometryBatch = HleRefitJobsSize / HleRefitGeometryStride;
	constexpr size_t BlasBatch     = HleRefitJobsSize / HleRefitBlasStride;
	for (size_t first = 0; first < geometries.size(); first += GeometryBatch) {
		pass(geometries.subspan(first, std::min(GeometryBatch, geometries.size() - first)), {});
	}
	for (size_t first = 0; first < blases.size(); first += BlasBatch) {
		pass({}, blases.subspan(first, std::min(BlasBatch, blases.size() - first)));
	}
}

}
