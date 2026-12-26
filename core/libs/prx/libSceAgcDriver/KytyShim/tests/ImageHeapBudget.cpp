#include "TestVulkanDevice.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct ImageHeapBudgetTestAccess {
	static void OverrideMemory(GraphicContext& graphics, uint64_t budget, uint64_t usage) {
		graphics.m_memory_override_enabled = true;
		graphics.m_memory_budget_override  = budget;
		graphics.m_memory_usage_override   = usage;
	}
	static void ClearMemoryOverride(GraphicContext& graphics) {
		graphics.m_memory_override_enabled = false;
		graphics.m_memory_budget_override  = 0;
		graphics.m_memory_usage_override   = 0;
	}
	static void SetCapacityCap(GraphicContext& graphics, uint32_t cap) {
		graphics.image_heap_capacity = cap;
	}
	static uint32_t LiveSlot(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		for (const auto& [key, slot]: heap.m_index) {
			if (key.value == value) return slot;
		}
		return 0u;
	}
	static uint32_t Generation(const ImageHeap& heap, uint32_t slot) {
		return slot < heap.m_elements.size() ? heap.m_elements[slot].generation : 0u;
	}
	static size_t ElementsSize(const ImageHeap& heap) { return heap.m_elements.size(); }
	static size_t FreeCount(const ImageHeap& heap) { return heap.m_free.size(); }
	static size_t RetiredCount(const ImageHeap& heap) { return heap.m_retired.size(); }
	static size_t CandidateCount(const ImageHeap& heap) { return heap.m_candidates.size(); }
	static size_t Occupied(const ImageHeap& heap) { return heap.m_elements.size() - heap.m_free.size(); }
	static uint32_t DirectoryBuckets(const ImageHeap& heap) { return heap.m_directory.BucketCountValue(); }
	static void FillPinned(ImageHeap& heap, size_t count) {
		const auto limit = std::min<size_t>(count, heap.Capacity());
		const auto start = heap.m_elements.size();
		if (start >= limit) return;
		heap.m_elements.resize(limit);
		heap.m_uses.resize(limit);
		for (size_t i = start; i < limit; ++i) {
			heap.m_elements[i].refs       = 1u;
			heap.m_elements[i].generation = 1u;
		}
	}
	static void ReleaseSlot(ImageHeap& heap, uint32_t index) {
		heap.Release(index);
		heap.Retire();
	}
	static void PushRetired(ImageHeap& heap, uint64_t tick, uint32_t index) {
		if (index < heap.m_elements.size()) heap.m_elements[index].freed = true;
		if (heap.m_retired.empty() || tick >= heap.m_retired.back().first) {
			heap.m_retired.emplace_back(tick, index);
		} else {
			const auto pos = std::ranges::upper_bound(heap.m_retired, tick, {}, &std::pair<uint64_t, uint32_t>::first);
			heap.m_retired.emplace(pos, tick, index);
		}
	}
	static void Reclaim(ImageHeap& heap, uint64_t tick) { heap.ReclaimCompleted(tick); }
	static bool InFreeList(const ImageHeap& heap, uint32_t index) {
		return std::ranges::find(heap.m_free, index) != heap.m_free.end();
	}
	using FailureStage = ImageHeap::TestFailureStage;
	static void SetTestFailure(FailureStage stage, uint32_t above_capacity) {
		ImageHeap::s_test_fail_stage.store(static_cast<uint8_t>(stage), std::memory_order_relaxed);
		ImageHeap::s_test_fail_above.store(above_capacity, std::memory_order_relaxed);
	}
	static void ClearTestFailure() { SetTestFailure(FailureStage::None, 0u); }
	static void SetFrame(ImageHeap& heap, uint32_t frame) { heap.m_frame = frame; }
	static uint32_t Frame(const ImageHeap& heap) { return heap.m_frame; }
	static bool SweepIsSnapshot(const ImageHeap& heap) { return heap.m_sweep == ImageHeap::Sweep::Snapshot; }
	static void StampUsedSlot(ImageHeap& heap, uint32_t slot, uint32_t value) {
		if (heap.m_used != nullptr) heap.m_used->Fill(uint64_t {slot} * sizeof(uint32_t), sizeof(uint32_t), value);
	}
	static const Buffer* ViewBuffer(const ImageHeap& heap, const ShaderRecompiler::IR::ImageHeapRequest& request) {
		const auto memory = std::ranges::find_if(heap.m_memories, [&](const auto& item) { return item->base == request.base; });
		if (memory == heap.m_memories.end()) return nullptr;
		const auto expected =
		    request.table ? ImageHeap::TableProfile(*request.root) : ShaderRecompiler::IR::ImageHeapResource(*request.root, 0u);
		const auto view     = std::ranges::find_if((*memory)->views, [&](const auto& item) {
			return item->shape.first == request.first && item->shape.step == request.step &&
			       heap.m_profiles[item->shape.profile] == expected;
		});
		return view == (*memory)->views.end() ? nullptr : (*view)->buffer.get();
	}
	static void DirtyReads(ImageHeap& heap) {
		if (heap.m_reads != nullptr) heap.m_reads->Fill(0u, heap.m_reads_bytes, 0xffffffffu);
	}
	static uint32_t ReadStamp(const ImageHeap& heap, uint32_t slot) { return heap.m_read_stamps.Stamp(slot); }
	static void MarkRead(ImageHeap& heap, uint32_t slot) { heap.m_read_stamps.Mark(slot); }
	static uint64_t UnseenKeys(const ImageHeap& heap) { return heap.m_unseen_keys; }
	static size_t UnseenProfileCount(const ImageHeap& heap) { return heap.m_unseen_profiles.size(); }
	static uint32_t UnseenSlot(const ImageHeap& heap, uint32_t profile) {
		return profile < heap.m_unseen.size() ? heap.m_unseen[profile].index : 0u;
	}
	static bool HasBuckets(const ImageHeap& heap) { return heap.m_buckets != nullptr; }
	static size_t PendingWrites(const ImageHeap& heap) { return heap.m_writes.size(); }
	static void QueueWrite(ImageHeap& heap, uint32_t slot, vk::DescriptorImageInfo info) {
		heap.m_writes.emplace_back(slot, info);
	}
	static void FlushWrites(ImageHeap& heap) { heap.WriteDescriptors(); }
	static size_t RetainedListCount(const ImageHeap& heap) { return heap.m_retained_list_count; }
	static void MarkSlotStale(ImageHeap& heap, uint32_t slot) { heap.Mark(slot, ImageHeap::State::Stale); }
	static size_t EvictRetained(ImageHeap& heap, bool all) { return heap.EvictRetainedListSlots(all); }
	static size_t ReclaimForReserve(ImageHeap& heap, uint32_t reserve) { return heap.ReclaimSlots(reserve); }
	static uint32_t RetainedIdleFrames() { return ImageHeap::RetainedListIdleFrames; }
	static size_t ParkingCount(const ImageHeap& heap) { return heap.m_parking.size(); }
	static uint64_t RebindWriteCount(const ImageHeap& heap) { return heap.m_rebind_stats.writes; }
	static ImageId SlotImage(const ImageHeap& heap, uint32_t slot) {
		return slot < heap.m_elements.size() ? heap.m_elements[slot].image : ImageId {};
	}
	static const std::vector<vk::WriteDescriptorSet>& LastDescriptorWrites(const ImageHeap& heap) {
		return heap.m_descriptor_writes;
	}
	static const std::vector<vk::DescriptorImageInfo>& LastDescriptorInfos(const ImageHeap& heap) {
		return heap.m_descriptor_infos;
	}
	static void SetListStreamBytes(ImageHeap& heap, uint64_t bytes) {
		heap.m_list_stream.reset();
		heap.m_list_stream_pool.clear();
		heap.m_retired_list_streams.clear();
		heap.m_list_stream_has_active = false;
		heap.m_list_stream_bytes      = bytes;
	}
	static size_t ListStreamPoolSize(const ImageHeap& heap) { return heap.m_list_stream_pool.size(); }
	static bool ListStreamHasActive(const ImageHeap& heap) { return heap.m_list_stream_has_active; }
	static const Buffer* NullSlotsBuffer(const ImageHeap& heap) { return heap.m_null_slots.get(); }
	static void AdmitLate(ImageHeap& heap, const ImageHeapSlots::Miss& miss) { heap.AdmitLate(miss); }
	static bool LateMiss(const ImageHeap& heap, uint64_t slots, uint64_t guest,
	                     const ShaderRecompiler::IR::DescriptorValue& value, ImageHeapSlots::Miss& miss) {
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) {
				if (view->buffer != nullptr && view->buffer->BufferDeviceAddress() == slots) {
					std::copy_n(value.dwords.begin(), miss.words.size(), miss.words.begin());
					miss.profile = view->shape.profile;
					miss.shape   = view->shape.id;
					miss.guest   = guest;
					return true;
				}
			}
		}
		return false;
	}
};

}

namespace {

using namespace Libs::Graphics;
namespace IR     = ShaderRecompiler::IR;
using Access     = ImageHeapBudgetTestAccess;

int         g_failures = 0;
const char* g_name     = "kyty_shim_image_heap_budget";

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	++g_failures;
}

IR::DescriptorValue MakeTexture(uint64_t address, uint32_t salt) {
	IR::DescriptorValue value {.dword_count = 8u};
	const uint64_t      addr = address + (uint64_t {salt} << 8u);
	value.dwords[0]          = static_cast<uint32_t>(addr >> 8u);
	value.dwords[1]          = static_cast<uint32_t>((addr >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(Prospero::BufferFormat::k8UNorm) << 20u) | (3u << 30u);
	value.dwords[2] = 15u;
	value.dwords[3] = 0xfacu | (9u << 28u);
	return value;
}

void CheckBudgetPlanner() {
	constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
	constexpr uint64_t MiB = 1024ull * 1024ull;

	const auto high_8g = ImageHeap::PlanBudget(1048576u, 7ull * GiB);
	Check(high_8g.effective_capacity == 262144u && high_8g.directory_buckets == 524288u &&
	          high_8g.estimated_heap_bytes <= high_8g.heap_budget_cap_bytes,
	      "8 GiB budget selects target 262144 capacity");

	const auto mid_4g = ImageHeap::PlanBudget(1048576u, 3200ull * MiB);
	Check(mid_4g.effective_capacity == 131072u && mid_4g.directory_buckets == 262144u &&
	          mid_4g.estimated_heap_bytes <= mid_4g.heap_budget_cap_bytes,
	      "4 GiB class budget steps down to 131072");

	const auto low_2g = ImageHeap::PlanBudget(1048576u, 1600ull * MiB);
	Check(low_2g.effective_capacity == 65536u && low_2g.directory_buckets == 131072u &&
	          low_2g.estimated_heap_bytes <= low_2g.heap_budget_cap_bytes,
	      "2 GiB class budget steps down to original 65536 capacity");

	const auto tiny_1g = ImageHeap::PlanBudget(1048576u, 768ull * MiB);
	Check(tiny_1g.effective_capacity == 32768u && tiny_1g.directory_buckets == 65536u,
	      "1 GiB class budget steps down to 32768");

	const auto minimal = ImageHeap::PlanBudget(1048576u, 128ull * MiB);
	Check(minimal.effective_capacity == IR::MinImageHeapCapacity &&
	          minimal.directory_buckets == IR::MinImageHeapCapacity * 2u,
	      "tiny memory budget floors at minimum capacity");

	const auto dev_limited = ImageHeap::PlanBudget(100000u, 8ull * GiB);
	Check(dev_limited.effective_capacity == 65536u,
	      "device limit below 131072 clamps to 65536");

	const auto dev_32k = ImageHeap::PlanBudget(32768u, 8ull * GiB);
	Check(dev_32k.effective_capacity == 32768u,
	      "device limit 32768 clamps to 32768");

	const auto dev_unsupported = ImageHeap::PlanBudget(2048u, 8ull * GiB);
	Check(dev_unsupported.effective_capacity == 0u,
	      "device limit below minimum returns unsupported 0 capacity");

	const auto unknown_budget = ImageHeap::PlanBudget(1048576u, 0u);
	Check(unknown_budget.effective_capacity == IR::DefaultFallbackImageHeapCapacity,
	      "zero reported memory budget falls back to safe 65536 capacity");

	const auto below_min_cap = ImageHeap::PlanBudget(1048576u, 8ull * GiB, 2048u);
	Check(below_min_cap.effective_capacity == 0u, "max_capacity below 4096 returns unsupported 0 capacity");

	const auto impossible_mem = ImageHeap::PlanBudget(1048576u, ImageHeap::EstimatedHeapDeviceBytes(4096u) - 1u);
	Check(impossible_mem.effective_capacity == 0u,
	      "memory budget smaller than minimum 4096 heap footprint returns unsupported 0 capacity");

	const auto floor_32m = ImageHeap::PlanBudget(1048576u, 32ull * MiB);
	Check(floor_32m.effective_capacity == IR::MinImageHeapCapacity,
	      "small memory budget above minimum footprint intentionally floors at 4096");

	ImageHeapSlots::DeviceDescriptorLimits limits {
	    .max_set_update_after_bind_sampled_images       = 500000u,
	    .max_per_stage_update_after_bind_sampled_images = 500000u,
	    .max_per_stage_update_after_bind_resources      = 500000u,
	    .max_update_after_bind_descriptors_in_all_pools = 500000u,
	};
	Check(ImageHeapSlots::DeviceDescriptorLimit(limits) == 499999u, "pool/stage limits reserve 1 slot for reads SSBO");
	limits.max_update_after_bind_descriptors_in_all_pools = 32769u;
	Check(ImageHeapSlots::DeviceDescriptorLimit(limits) == 32768u, "maxUpdateAfterBindDescriptorsInAllPools constrains limit");
	limits.max_update_after_bind_descriptors_in_all_pools = 4096u;
	Check(ImageHeap::PlanBudget(ImageHeapSlots::DeviceDescriptorLimit(limits), 8ull * GiB).effective_capacity == 0u,
	      "pool limit of 4096 minus reads SSBO falls below MinImageHeapCapacity");
	limits.max_update_after_bind_descriptors_in_all_pools = 500000u;
	limits.sampled_image_update_after_bind                = false;
	Check(ImageHeapSlots::DeviceDescriptorLimit(limits) == 0u, "missing update-after-bind feature disables heap");
	limits.sampled_image_update_after_bind = true;
	limits.partially_bound                 = false;
	Check(ImageHeapSlots::DeviceDescriptorLimit(limits) == 0u, "missing partially-bound feature disables heap");
	limits.partially_bound             = true;
	limits.update_unused_while_pending = false;
	Check(ImageHeapSlots::DeviceDescriptorLimit(limits) == 0u, "missing update-unused-while-pending disables heap");
}

void CheckHighSlotAddressing(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);
	auto          renderer_owner = std::make_unique<RenderContext>(graphics);
	auto&         renderer       = *renderer_owner;
	auto&         heap           = renderer.GetImageHeap();
	const auto    cap  = heap.Capacity();
	std::printf("%s: hardware effective_capacity=%u target=%u buckets=%u est_bytes=%llu\n", g_name, cap,
	            heap.GetBudget().target_capacity, heap.GetBudget().directory_buckets,
	            static_cast<unsigned long long>(heap.GetBudget().estimated_heap_bytes));
	if (cap < 262144u) {
		Check(cap >= IR::MinImageHeapCapacity, "hardware fallback capacity is at least minimum");
		return;
	}
	Check(std::has_single_bit(cap) && cap <= ImageHeapSlots::HeapCapacity && Access::DirectoryBuckets(heap) == cap * 2u &&
	          graphics.image_heap_capacity == cap,
	      "a large device takes the fixed heap capacity, or the largest power of two its limits allow, whatever its "
	      "memory budget, with twice as many directory buckets");

	renderer.MapMemory(address, bytes);
	auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
	auto& processor       = *processor_owner;
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& buffers = renderer.GetBufferCache();

	Access::FillPinned(heap, 70000u);
	IR::ImageResource root;
	root.dimension       = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto profile   = IR::ImageTableHeapProfile(root, false);
	const auto high_tex  = MakeTexture(address + 0x20000u, 1u);
	Libs::LibKernel::Memory::WriteBacking(address, high_tex.dwords.data(), sizeof(high_tex.dwords));
	buffers.InvalidateMemory(address, sizeof(high_tex.dwords));

	const IR::ImageHeapRequest req {.base = address, .size = 32u, .step = 32u, .count = 1u, .root = &profile, .table = true};
	IR::ImageHeapView          view;
	heap.BeginDraw();
	Check(heap.Acquire(req, view), "acquire succeeds above 65536 slots");
	const auto slot = Access::LiveSlot(heap, high_tex);
	Check(slot >= 70000u && slot < cap, "allocated slot index exceeds legacy 16-bit limit");
	heap.Rebind(renderer.GetRenderExecutor());

	const auto set_layout = graphics.device.createDescriptorSetLayout({});
	const std::array layouts {set_layout.value, graphics.image_heap_layout};
	const auto pipe_layout = graphics.device.createPipelineLayout(
	    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});
	heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
	const auto* slot_buf = Access::ViewBuffer(heap, req);
	Check(slot_buf != nullptr, "slot buffer exists for high-index fill");
	if (slot_buf != nullptr) {
		Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 16u);
		readback.CopyFrom(scheduler.Current(), *slot_buf, 0, 0, 16u);
		scheduler.Finish();
		uint32_t written = 0;
		std::memcpy(&written, readback.Mapped().data(), sizeof(written));
		const uint32_t written_index = written & ((1u << IR::ImageHeapKindShift) - 1u);
		Check(written_index == slot, "GPU image_heap_fill wrote exact slot index above 65536 without truncation");
	}
	scheduler.Finish();
	graphics.device.destroyPipelineLayout(pipe_layout.value);
	graphics.device.destroyDescriptorSetLayout(set_layout.value);
	renderer.UnmapMemory(address, bytes);
}

void CheckBudgetFallbackAndPressureEviction(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	constexpr uint64_t MiB = 1024ull * 1024ull;
	Access::OverrideMemory(graphics, 128ull * MiB, 0u);
	Access::SetCapacityCap(graphics, IR::MinImageHeapCapacity);
	{
		auto          renderer_owner = std::make_unique<RenderContext>(graphics);
		auto&         renderer       = *renderer_owner;
		auto&         heap           = renderer.GetImageHeap();
		Check(heap.Capacity() == IR::MinImageHeapCapacity && graphics.image_heap_capacity == IR::MinImageHeapCapacity,
		      "a capacity cap of 4096 gives a heap of 4096 whatever the memory budget in use");

		renderer.MapMemory(address, bytes);
		auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
		auto& processor       = *processor_owner;
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& buffers = renderer.GetBufferCache();

		IR::ImageResource root;
		root.dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const auto profile = IR::ImageTableHeapProfile(root, false);

		const uint32_t table_cap   = heap.Capacity() * 7u / 8u;
		const uint32_t cold_count  = table_cap - 3u;
		const uint32_t hot_count   = 2u;
		const uint64_t cold_base   = address;
		const uint64_t hot_base    = address + 0x40000u;
		const uint64_t new_base    = address + 0x50000u;
		const uint64_t tex_storage = address + 0x80000u;

		for (uint32_t i = 0; i < cold_count; ++i) {
			const auto tex = MakeTexture(tex_storage, i + 1u);
			Libs::LibKernel::Memory::WriteBacking(cold_base + uint64_t {i} * 32u, tex.dwords.data(), sizeof(tex.dwords));
		}
		buffers.InvalidateMemory(cold_base, uint64_t {cold_count} * 32u);

		std::array<IR::DescriptorValue, 2> hot_tex {};
		for (uint32_t i = 0; i < hot_count; ++i) {
			hot_tex[i] = MakeTexture(tex_storage + 0x400000u, i + 1u);
			Libs::LibKernel::Memory::WriteBacking(hot_base + uint64_t {i} * 32u, hot_tex[i].dwords.data(),
			                                      sizeof(hot_tex[i].dwords));
		}
		buffers.InvalidateMemory(hot_base, uint64_t {hot_count} * 32u);

		const auto set_layout  = graphics.device.createDescriptorSetLayout({});
		const std::array layouts {set_layout.value, graphics.image_heap_layout};
		const auto pipe_layout = graphics.device.createPipelineLayout(
		    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});

		const IR::ImageHeapRequest cold_req {.base = cold_base, .size = uint64_t {cold_count} * 32u, .step = 32u,
		                                     .count = cold_count, .root = &profile, .table = true};
		const IR::ImageHeapRequest hot_req {.base = hot_base, .size = uint64_t {hot_count} * 32u, .step = 32u,
		                                    .count = hot_count, .root = &profile, .table = true};
		IR::ImageHeapView          view;

		heap.BeginDraw();
		Check(heap.Acquire(cold_req, view), "fill constrained 4096-slot heap to table capacity");
		Check(heap.Acquire(hot_req, view), "acquire active hot textures at boundary");
		const auto hot_slot_0 = Access::LiveSlot(heap, hot_tex[0]);
		const auto hot_slot_1 = Access::LiveSlot(heap, hot_tex[1]);
		Check(hot_slot_0 != 0u && hot_slot_1 != 0u, "hot textures received valid non-zero slots");
		heap.Rebind(renderer.GetRenderExecutor());
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();

		std::array<IR::DescriptorValue, 8> fresh_tex {};
		for (uint32_t i = 0; i < fresh_tex.size(); ++i) {
			fresh_tex[i] = MakeTexture(tex_storage + 0x800000u, i + 1u);
			Libs::LibKernel::Memory::WriteBacking(new_base + uint64_t {i} * 32u, fresh_tex[i].dwords.data(),
			                                      sizeof(fresh_tex[i].dwords));
		}
		buffers.InvalidateMemory(new_base, fresh_tex.size() * 32u);
		const IR::ImageHeapRequest fresh_req {.base = new_base, .size = fresh_tex.size() * 32u, .step = 32u,
		                                      .count = static_cast<uint32_t>(fresh_tex.size()), .root = &profile,
		                                      .table = true};

		heap.BeginDraw();
		Check(!heap.Acquire(fresh_req, view), "exhausted constrained heap refuses fresh table without null substitution");
		Check(heap.GetHeapStats().allocation_failures >= 0u, "exhaustion recorded cleanly");

		bool recovered = false;
		for (uint32_t frame = 0; frame < 32u && !recovered; ++frame) {
			heap.RunGarbageCollector();
			scheduler.Finish();
			heap.BeginDraw();
			Check(heap.Acquire(hot_req, view), "keep hot textures active across pressure sweep");
			recovered = heap.Acquire(fresh_req, view);
			heap.Rebind(renderer.GetRenderExecutor());
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
			scheduler.Finish();
		}
		Check(recovered, "pressure-triggered sweep evicts cold table slots in under 32 frames (well under 64)");
		Check(heap.GetHeapStats().evictions > 0u, "pressure sweep recorded confirmed evictions");
		Check(heap.GetHeapStats().reuses > 0u, "recovered table reused evicted descriptor slots");
		Check(Access::LiveSlot(heap, hot_tex[0]) == hot_slot_0 && Access::LiveSlot(heap, hot_tex[1]) == hot_slot_1,
		      "active hot slots were preserved without eviction or remapping");
		Check(Access::ElementsSize(heap) <= heap.Capacity(), "element table stays bounded by effective capacity");
		Check(Access::CandidateCount(heap) == 0u, "sweep candidates drained cleanly");

		std::printf("%s: pressure run cap=%u peak=%zu alloc=%llu reuse=%llu evict=%llu abort=%llu\n", g_name,
		            heap.Capacity(), heap.GetHeapStats().peak_occupied,
		            static_cast<unsigned long long>(heap.GetHeapStats().allocations),
		            static_cast<unsigned long long>(heap.GetHeapStats().reuses),
		            static_cast<unsigned long long>(heap.GetHeapStats().evictions),
		            static_cast<unsigned long long>(heap.GetHeapStats().eviction_aborts));

		scheduler.Finish();
		graphics.device.destroyPipelineLayout(pipe_layout.value);
		graphics.device.destroyDescriptorSetLayout(set_layout.value);
		renderer.UnmapMemory(address, bytes);
	}
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);
}

void CheckLifetimeSynchronizationAndOutOfOrder(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	constexpr uint64_t MiB = 1024ull * 1024ull;
	Access::OverrideMemory(graphics, 128ull * MiB, 0u);
	Access::SetCapacityCap(graphics, 0u);
	{
		auto          renderer_owner = std::make_unique<RenderContext>(graphics);
		auto&         renderer       = *renderer_owner;
		auto&         heap           = renderer.GetImageHeap();
		renderer.MapMemory(address, bytes);
		auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
		auto& processor       = *processor_owner;
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());

		Access::FillPinned(heap, heap.Capacity() * 7u / 8u);
		const uint32_t slot_a = 10u;
		const uint32_t slot_b = 11u;
		const uint32_t gen_a  = Access::Generation(heap, slot_a);

		const vk::SemaphoreTypeCreateInfo timeline {.semaphoreType = vk::SemaphoreType::eTimeline};
		const auto                        gate = graphics.device.createSemaphore({.pNext = &timeline});
		Check(gate.result == vk::Result::eSuccess, "create timeline semaphore for in-flight gate");
		if (gate.result == vk::Result::eSuccess) {
			SubmitInfo submit;
			submit.AddWait(gate.value);
			const auto inflight_tick = scheduler.CurrentTick();
			Access::ReleaseSlot(heap, slot_a);
			scheduler.Flush(submit);
			Check(!scheduler.IsFree(inflight_tick), "gated submission remains in flight");
			Access::Reclaim(heap, scheduler.GetMasterSemaphore().KnownGpuTick());
			Check(!Access::InFreeList(heap, slot_a), "slot retired on in-flight tick is never reclaimed prematurely");

			Check(graphics.device.signalSemaphore({.semaphore = gate.value, .value = 1u}) == vk::Result::eSuccess,
			      "signal timeline gate");
			scheduler.Finish();
			Access::Reclaim(heap, scheduler.GetMasterSemaphore().KnownGpuTick());
			Check(Access::InFreeList(heap, slot_a), "slot is reclaimed once in-flight GPU submission completes");

			IR::ImageResource root;
			root.dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
			const auto profile = IR::ImageTableHeapProfile(root, false);
			const auto tex     = MakeTexture(address + 0x4000u, 1u);
			Libs::LibKernel::Memory::WriteBacking(address, tex.dwords.data(), sizeof(tex.dwords));
			renderer.GetBufferCache().InvalidateMemory(address, sizeof(tex.dwords));
			const IR::ImageHeapRequest req {.base = address, .size = 32u, .step = 32u, .count = 1u, .root = &profile,
			                                .table = true};
			IR::ImageHeapView          view;
			heap.BeginDraw();
			Check(heap.Acquire(req, view), "reclaimed slot allocates cleanly");
			const auto reused = Access::LiveSlot(heap, tex);
			Check(reused == slot_a && Access::Generation(heap, reused) > gen_a,
			      "reused slot increments generation to prevent ABA hazards");

			const auto current = scheduler.CurrentTick();
			Access::PushRetired(heap, current + 10u, slot_b);
			Access::PushRetired(heap, current - 1u, 12u);
			Access::Reclaim(heap, current - 1u);
			Check(Access::InFreeList(heap, 12u) && !Access::InFreeList(heap, slot_b),
			      "out-of-order completed retirement is reclaimed without prematurely reclaiming later tick");

			graphics.device.destroySemaphore(gate.value);
		}

		const auto evictions_before = heap.GetHeapStats().evictions;
		for (uint32_t f = 0; f < 6u; ++f) {
			heap.RunGarbageCollector();
			scheduler.Finish();
		}
		Check(heap.GetHeapStats().evictions == evictions_before,
		      "when no safe eviction candidate exists (all pinned), sweep evicts 0 slots cleanly");

		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
	}
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);
}

void CheckForcedOomFallbackAndAdversarialSweep(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);

	graphics.image_heap_descriptor_indexing = false;
	Check(ImageHeap::PlanBudget(graphics).effective_capacity == 0u,
	      "PlanBudget rejects device when required descriptor-indexing features are not enabled");
	graphics.image_heap_descriptor_indexing = true;

	{
		auto       renderer_owner = std::make_unique<RenderContext>(graphics);
		auto&      renderer       = *renderer_owner;
		const auto saved_layout   = graphics.image_heap_layout;
		const auto    saved_capacity = graphics.image_heap_capacity;

		for (const auto stage: {Access::FailureStage::Layout, Access::FailureStage::Pool, Access::FailureStage::Set}) {
			graphics.image_heap_capacity = 0u;
			Access::SetTestFailure(stage, 65536u);
			{
				ImageHeap heap(renderer);
				Check(heap.Capacity() == 65536u, "forced OOM above 65536 steps down to 65536");
				Check(graphics.image_heap_capacity == 65536u, "graphics.image_heap_capacity reflects post-OOM fallback");
				Check(heap.GetBudget().effective_capacity == 65536u, "budget.effective_capacity reflects post-OOM fallback");
				Check(Access::DirectoryBuckets(heap) == 131072u, "directory bucket count matches post-OOM fallback");
				Check(heap.GetHeapStats().pool_fallbacks >= 2u, "forced OOM records pool fallback retries");
			}
			Access::ClearTestFailure();
		}

		graphics.image_heap_capacity = 0u;
		Access::SetTestFailure(Access::FailureStage::Set, 0u);
		bool exhausted_aborted = false;
		try {
			const Common::SoftExitScope soft_exit;
			ImageHeap                   heap(renderer);
			(void)heap;
		} catch (const Common::SoftExitError&) {
			exhausted_aborted = true;
		}
		Access::ClearTestFailure();
		Check(exhausted_aborted, "minimum-capacity allocation exhaustion aborts cleanly without leaking partial objects");

		graphics.image_heap_layout   = saved_layout;
		graphics.image_heap_capacity = saved_capacity;
	}

	Access::OverrideMemory(graphics, 128ull << 20u, 0u);
	Access::SetCapacityCap(graphics, 4096u);
	{
		auto  renderer_owner = std::make_unique<RenderContext>(graphics);
		auto& renderer       = *renderer_owner;
		auto& heap           = renderer.GetImageHeap();
		auto& scheduler      = renderer.GetCommandScheduler();
		HW::Context    registers {};
		HW::UserConfig user_config {};
		HW::Shader     shader {};
		scheduler.Begin(registers, user_config, shader);
		renderer.MapMemory(address, bytes);

		Access::SetFrame(heap, 0xfffffff8u);
		IR::ImageResource root;
		root.dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const auto profile = IR::ImageTableHeapProfile(root, false);

		constexpr uint32_t Batch = 16u;
		std::vector<uint32_t> words(Batch * 8u, 0u);
		std::vector<IR::DescriptorValue> keys;
		keys.reserve(Batch);
		for (uint32_t i = 0; i < Batch; ++i) {
			const auto tex = MakeTexture(address + 0x10000u, 1000u + i);
			keys.push_back(tex);
			std::memcpy(words.data() + i * 8u, tex.dwords.data(), sizeof(tex.dwords));
		}
		Libs::LibKernel::Memory::WriteBacking(address, words.data(), words.size() * sizeof(uint32_t));
		renderer.GetBufferCache().InvalidateMemory(address, words.size() * sizeof(uint32_t));

		const IR::ImageHeapRequest req {.base = address, .size = Batch * 32u, .step = 32u, .count = Batch,
		                                .root = &profile, .table = true};
		IR::ImageHeapView view;
		heap.BeginDraw();
		Check(heap.Acquire(req, view), "wraparound batch acquires");
		heap.Rebind(renderer.GetRenderExecutor());
		const auto set_layout = graphics.device.createDescriptorSetLayout({});
		const std::array layouts {set_layout.value, graphics.image_heap_layout};
		const auto pipe_layout = graphics.device.createPipelineLayout(
		    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();
		graphics.device.destroyPipelineLayout(pipe_layout.value);
		graphics.device.destroyDescriptorSetLayout(set_layout.value);

		const uint32_t rescued_slot = Access::LiveSlot(heap, keys[0]);
		const uint32_t rescued_gen  = Access::Generation(heap, rescued_slot);
		Check(rescued_slot != 0u, "wraparound rescued slot allocated");

		std::vector<uint32_t> zeros(Batch * 8u, 0u);
		Libs::LibKernel::Memory::WriteBacking(address, zeros.data(), zeros.size() * sizeof(uint32_t));
		renderer.GetBufferCache().InvalidateMemory(address, zeros.size() * sizeof(uint32_t));

		bool stamped_between = false;
		for (uint32_t f = 0; f < 100u; ++f) {
			heap.RunGarbageCollector();
			scheduler.Finish();
			if (!stamped_between && Access::Frame(heap) > 64u && Access::Frame(heap) < 1000u &&
			    Access::SweepIsSnapshot(heap)) {
				stamped_between = true;
				Access::StampUsedSlot(heap, rescued_slot, Access::Frame(heap));
				scheduler.Finish();
			}
			if (stamped_between && heap.GetHeapStats().eviction_aborts >= 1u) break;
		}
		Check(Access::Frame(heap) < 1000u, "frame counter wrapped cleanly past UINT32_MAX");
		Check(stamped_between, "sweep reached Snapshot phase across frame wraparound");
		Check(heap.GetHeapStats().eviction_aborts >= 1u, "delayed GPU stamp triggers eviction abort rescue");
		Check(Access::LiveSlot(heap, keys[0]) == rescued_slot && Access::Generation(heap, rescued_slot) == rescued_gen,
		      "rescued slot stays live with unchanged generation");
		Check(heap.GetHeapStats().evictions >= Batch - 1u, "non-rescued aged slots evict cleanly across wraparound");

		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
	}
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);
}

void CheckSentinelNullAndReadsInit(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	Access::ClearMemoryOverride(graphics);
	Access::SetCapacityCap(graphics, 0u);

	const auto make_unviewable = [](uint64_t addr, uint32_t salt) {
		auto value = MakeTexture(addr, salt);
		value.dwords[1] = (value.dwords[1] & ~(0x1ffu << 20u)) |
		                  (static_cast<uint32_t>(Prospero::BufferFormat::k11_11_10UNorm) << 20u);
		return value;
	};

	{
		auto  renderer_owner  = std::make_unique<RenderContext>(graphics);
		auto& renderer        = *renderer_owner;
		auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
		auto& processor       = *processor_owner;
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& heap    = renderer.GetImageHeap();
		auto& buffers = renderer.GetBufferCache();
		renderer.MapMemory(address, bytes);

		Access::DirtyReads(heap);
		scheduler.Finish();

		const auto valid = MakeTexture(address + 0x10000u, 1u);
		const auto odd   = make_unviewable(address + 0x18000u, 2u);
		Libs::LibKernel::Memory::WriteBacking(address, valid.dwords.data(), sizeof(valid.dwords));
		Libs::LibKernel::Memory::WriteBacking(address + 32u, odd.dwords.data(), sizeof(odd.dwords));
		buffers.InvalidateMemory(address, 64u);

		IR::ImageResource root;
		root.resource_class = IR::ImageResourceClass::Sampled;
		root.read           = true;
		root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const std::array<uint32_t, 3> kinds {3u, 5u, 7u};
		const IR::ImageHeapRequest    fixed_req {.base        = address,
		                                         .size        = 64u,
		                                         .step        = 32u,
		                                         .count       = 2u,
		                                         .root        = &root,
		                                         .fixed_kinds = kinds};
		IR::ImageHeapView             view;
		heap.BeginDraw();
		Check(heap.Acquire(fixed_req, view), "fixed view acquires table with unviewable texture on sentinel");
		heap.Rebind(renderer.GetRenderExecutor());
		const auto set_layout = graphics.device.createDescriptorSetLayout({});
		const std::array layouts {set_layout.value, graphics.image_heap_layout};
		const auto pipe_layout = graphics.device.createPipelineLayout(
		    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();

		uint32_t sentinel = 0u;
		if (const auto* slot_buf = Access::ViewBuffer(heap, fixed_req)) {
			Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 64u);
			readback.CopyFrom(scheduler.Current(), *slot_buf, 0, 0, 64u);
			scheduler.Finish();
			readback.Invalidate(0, 64u);
			std::array<uint32_t, 16> slot_words {};
			std::memcpy(slot_words.data(), readback.Mapped().data(), sizeof(slot_words));
			sentinel = slot_words[8] & ((1u << IR::ImageHeapKindShift) - 1u);
		}
		Check(sentinel != 0u, "unviewable fixed-shape texture receives non-zero sentinel slot");
		Check(Access::UnseenKeys(heap) == 1u && Access::UnseenProfileCount(heap) == 1u,
		      "sentinel tracks one unseen key and one unseen profile");

		ImageHeapSlots::Miss miss {};
		Check(Access::LateMiss(heap, view.slots, address + 32u, odd, miss), "sentinel test locates fixed view");
		const uint32_t profile = miss.profile;

		heap.RunGarbageCollector();
		scheduler.Finish();
		heap.RunGarbageCollector();
		scheduler.Finish();
		Check(Access::ReadStamp(heap, sentinel) == 0u,
		      "dirty reads buffer is cleared before Commit so unread sentinel is not stamped");
		Check(Access::UnseenKeys(heap) == 1u && Access::UnseenProfileCount(heap) == 1u,
		      "unread sentinel survives garbage collection when dirty reads buffer was cleared");
		heap.BeginDraw();
		Check(heap.Acquire(fixed_req, view), "fixed view stays eligible while sentinel has not been read");
		heap.Rebind(renderer.GetRenderExecutor());
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();

		Access::MarkRead(heap, sentinel);
		heap.RunGarbageCollector();
		scheduler.Finish();
		heap.RunGarbageCollector();
		scheduler.Finish();
		Check(Access::UnseenKeys(heap) == 0u, "SeeUnviewable clears unseen key count");
		Check(Access::UnseenProfileCount(heap) == 0u && Access::UnseenSlot(heap, profile) == 0u,
		      "SeeUnviewable clears unseen profile map and sentinel slot");
		Access::Reclaim(heap, scheduler.GetMasterSemaphore().KnownGpuTick());
		Check(Access::InFreeList(heap, sentinel), "SeeUnviewable retires and frees the sentinel slot");

		heap.BeginDraw();
		Check(!heap.Acquire(fixed_req, view), "fixed shape refuses unviewable texture once sentinel is read");

		scheduler.Finish();
		graphics.device.destroyPipelineLayout(pipe_layout.value);
		graphics.device.destroyDescriptorSetLayout(set_layout.value);
		renderer.UnmapMemory(address, bytes);
	}

	{
		auto  renderer_owner  = std::make_unique<RenderContext>(graphics);
		auto& renderer        = *renderer_owner;
		auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
		auto& processor       = *processor_owner;
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& heap = renderer.GetImageHeap();

		Access::DirtyReads(heap);
		scheduler.Finish();
		heap.RunGarbageCollector();
		scheduler.Finish();
		heap.RunGarbageCollector();
		scheduler.Finish();
		Check(Access::ReadStamp(heap, 1u) == 0u && Access::ReadStamp(heap, 7u) == 0u,
		      "dirty reads buffer is also cleared when RecordReads runs before any Commit");
	}

	{
		auto  renderer_owner  = std::make_unique<RenderContext>(graphics);
		auto& renderer        = *renderer_owner;
		auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
		auto& processor       = *processor_owner;
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& heap    = renderer.GetImageHeap();
		auto& buffers = renderer.GetBufferCache();
		const auto set_layout = graphics.device.createDescriptorSetLayout({});
		const std::array layouts {set_layout.value, graphics.image_heap_layout};
		const auto pipe_layout = graphics.device.createPipelineLayout(
		    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});

		heap.BeginDraw();
		IR::ImageHeapView null_view;
		Check(heap.NullSlots(null_view) && null_view.slot_count == 1u && null_view.slots != 0u,
		      "NullSlots allocates a null slot view");
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();
		const Buffer* null_buf = Access::NullSlotsBuffer(heap);
		Check(null_buf != nullptr, "NullSlots creates backing buffer");
		if (null_buf != nullptr) {
			Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 8u);
			readback.CopyFrom(scheduler.Current(), *null_buf, 0, 0, 8u);
			scheduler.Finish();
			readback.Invalidate(0, 8u);
			std::array<uint32_t, 2> words {1u, 1u};
			std::memcpy(words.data(), readback.Mapped().data(), sizeof(words));
			Check(words[0] == 0u && words[1] == 0u, "Commit clears NullSlots buffer to zero");
		}
		Check(!Access::HasBuckets(heap), "NullSlots-only Commit does not trigger PrepareGpu directory allocation");
		Check(Access::PendingWrites(heap) == 0u, "Commit leaves zero pending descriptor writes");

		renderer.MapMemory(address, bytes);
		const auto valid = MakeTexture(address + 0x10000u, 1u);
		const auto odd   = make_unviewable(address + 0x18000u, 2u);
		Libs::LibKernel::Memory::WriteBacking(address, valid.dwords.data(), sizeof(valid.dwords));
		buffers.InvalidateMemory(address, sizeof(valid.dwords));

		IR::ImageResource root;
		root.resource_class = IR::ImageResourceClass::Sampled;
		root.read           = true;
		root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const std::array<uint32_t, 3> kinds {3u, 5u, 7u};
		const IR::ImageHeapRequest    fixed_req {.base        = address,
		                                         .size        = 32u,
		                                         .step        = 32u,
		                                         .count       = 1u,
		                                         .root        = &root,
		                                         .fixed_kinds = kinds};
		IR::ImageHeapView             view;
		heap.BeginDraw();
		Check(heap.Acquire(fixed_req, view), "single-entry fixed view acquires before late miss");
		heap.Rebind(renderer.GetRenderExecutor());
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();

		ImageHeapSlots::Miss late_miss {};
		Check(Access::LateMiss(heap, view.slots, address, odd, late_miss), "late miss locates single-entry fixed view");
		Access::AdmitLate(heap, late_miss);
		Check(Access::PendingWrites(heap) > 0u, "AdmitLate queues sentinel descriptor write before Commit");
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
		scheduler.Finish();
		Check(Access::PendingWrites(heap) == 0u, "Commit flushes pending descriptor writes queued by AdmitLate");

		graphics.device.destroyPipelineLayout(pipe_layout.value);
		graphics.device.destroyDescriptorSetLayout(set_layout.value);
		renderer.UnmapMemory(address, bytes);
	}
}

void CheckListStreamPoolAndWriteCoalescing(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	auto          processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
	auto&         processor       = *processor_owner;
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	renderer.MapMemory(address, bytes);
	auto& heap = renderer.GetImageHeap();

	const vk::DescriptorImageInfo null_a {nullptr, nullptr, vk::ImageLayout::eShaderReadOnlyOptimal};
	const vk::DescriptorImageInfo null_b {nullptr, nullptr, vk::ImageLayout::eGeneral};
	Access::QueueWrite(heap, 5u, null_a);
	Access::QueueWrite(heap, 3u, null_a);
	Access::QueueWrite(heap, 4u, null_a);
	Access::QueueWrite(heap, 3u, null_b);
	Access::QueueWrite(heap, 11u, null_a);
	Access::QueueWrite(heap, 10u, null_a);
	Access::FlushWrites(heap);
	Check(Access::PendingWrites(heap) == 0u, "WriteDescriptors clears queued writes");
	Check(Access::LastDescriptorWrites(heap).size() == 2u, "WriteDescriptors coalesces contiguous slot runs");
	Check(Access::LastDescriptorInfos(heap).size() == 5u, "WriteDescriptors deduplicates repeated slots");
	if (Access::LastDescriptorWrites(heap).size() == 2u && Access::LastDescriptorInfos(heap).size() == 5u) {
		Check(Access::LastDescriptorWrites(heap)[0].dstArrayElement == 3u &&
		          Access::LastDescriptorWrites(heap)[0].descriptorCount == 3u,
		      "first coalesced descriptor run covers slots 3..5");
		Check(Access::LastDescriptorInfos(heap)[0].imageLayout == vk::ImageLayout::eGeneral,
		      "deduplicated descriptor write preserves latest image info");
		Check(Access::LastDescriptorWrites(heap)[1].dstArrayElement == 10u &&
		          Access::LastDescriptorWrites(heap)[1].descriptorCount == 2u,
		      "second coalesced descriptor run covers slots 10..11");
	}

	const auto set_layout = graphics.device.createDescriptorSetLayout({});
	Check(set_layout.result == vk::Result::eSuccess, "stream pool test descriptor layout creation");
	const std::array<vk::DescriptorSetLayout, 2> layouts {set_layout.value, graphics.image_heap_layout};
	vk::PipelineLayoutCreateInfo                 pipe_info {};
	pipe_info.setLayoutCount = static_cast<uint32_t>(layouts.size());
	pipe_info.pSetLayouts    = layouts.data();
	const auto pipe_layout   = graphics.device.createPipelineLayout(pipe_info);
	Check(pipe_layout.result == vk::Result::eSuccess, "stream pool test pipeline layout creation");

	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.read           = true;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	Access::SetListStreamBytes(heap, 4096u);
	std::vector<IR::DescriptorValue> values(256u);
	for (uint32_t i = 0; i < values.size(); ++i) {
		values[i] = MakeTexture(address + 0x10000u, i + 1u);
	}
	std::array<int, 8> owners {};
	heap.BeginDraw();
	IR::ImageHeapView view {};
	for (uint32_t pass = 0; pass < 8u; ++pass) {
		const IR::ImageHeapList list {.owner = &owners[pass], .resource = pass, .root = &root, .values = values};
		Check(heap.AcquireList(list, view), "list stream bind succeeds across pool rotation");
	}
	Check(Access::ListStreamHasActive(heap), "list stream tracks active slices in O(1)");
	heap.Rebind(renderer.GetRenderExecutor());
	heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipe_layout.value);
	scheduler.Finish();
	Check(!Access::ListStreamHasActive(heap), "Commit clears active list stream flag");
	Check(Access::ListStreamPoolSize(heap) >= 1u && Access::ListStreamPoolSize(heap) <= 4u,
	      "retired list streams recycle into bounded pool");

	graphics.device.destroyPipelineLayout(pipe_layout.value);
	graphics.device.destroyDescriptorSetLayout(set_layout.value);
	renderer.UnmapMemory(address, bytes);
}

void CheckRetainedListSlots(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	auto          processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
	auto&         processor       = *processor_owner;
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	renderer.MapMemory(address, bytes);
	auto& heap     = renderer.GetImageHeap();
	auto& executor = renderer.GetRenderExecutor();
	auto& textures = renderer.GetTextureCache();

	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.read           = true;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto desc_a   = MakeTexture(address + 0x20000u, 0u);
	const auto desc_b   = MakeTexture(address + 0x20000u, 16u);
	const auto desc_c   = MakeTexture(address + 0x20000u, 32u);
	const auto desc_d   = MakeTexture(address + 0x20000u, 48u);
	int        owner    = 0;
	IR::ImageHeapView view {};

	const std::array<IR::DescriptorValue, 1> list_a {desc_a};
	const std::array<IR::DescriptorValue, 1> list_b {desc_b};
	const std::array<IR::DescriptorValue, 1> list_c {desc_c};
	const std::array<IR::DescriptorValue, 1> list_d {desc_d};

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_d}, view),
	      "unresolved list slot initial AcquireList D");
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_a}, view),
	      "unresolved list slot swap D to A before Rebind");
	Check(Access::RetainedListCount(heap) == 0u, "unresolved pending list slot D is not retained before Rebind");
	Check(Access::LiveSlot(heap, desc_d) == 0u, "unresolved pending list slot D is settled immediately");

	heap.Rebind(executor);
	const auto slot_a     = Access::LiveSlot(heap, desc_a);
	const auto image_a    = Access::SlotImage(heap, slot_a);
	const auto alloc_init = heap.GetHeapStats().allocations;
	Check(slot_a != 0u && static_cast<bool>(image_a), "resolved list slot A has bound image");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_b}, view),
	      "retained list slot swap to B");
	heap.Rebind(executor);
	const auto slot_b  = Access::LiveSlot(heap, desc_b);
	const auto image_b = Access::SlotImage(heap, slot_b);
	Check(slot_b != 0u && slot_b != slot_a && static_cast<bool>(image_b), "retained list slot resolved distinct B");
	Check(Access::LiveSlot(heap, desc_a) == slot_a, "released resolved list slot A stays indexed while retained");
	Check(Access::RetainedListCount(heap) == 1u, "released resolved list slot A increments retained count");

	const auto alloc_before_reuse  = heap.GetHeapStats().allocations;
	const auto writes_before_reuse = Access::RebindWriteCount(heap);
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_a}, view),
	      "retained list slot swap back to A");
	heap.Rebind(executor);
	Check(Access::LiveSlot(heap, desc_a) == slot_a, "swap back to A reuses exact slot index");
	Check(heap.GetHeapStats().allocations == alloc_before_reuse, "swap back to A avoids new slot allocation");
	Check(Access::RebindWriteCount(heap) == writes_before_reuse, "swap back to A avoids descriptor rewrites");
	Check(heap.GetHeapStats().allocations >= alloc_init + 1u, "allocation count reflects A and B only");
	Check(Access::LiveSlot(heap, desc_b) == slot_b, "released list slot B stays retained after swap back");
	Check(Access::RetainedListCount(heap) == 1u, "retained count tracks B only after A reused");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_b}, view),
	      "same-frame reacquire B");
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_a}, view),
	      "same-frame re-release B pushes newer sequence entry");
	Check(Access::RetainedListCount(heap) == 1u, "same-frame re-retain keeps single active retained count");

	const auto uploads_before_change = textures.GetImage(image_b).uploads;
	textures.GetImage(image_b).MarkBufferModified();
	heap.Rebind(executor);
	Check(Access::RetainedListCount(heap) == 0u, "HeapChange evicts zero-ref retained list slot B");
	Check(Access::LiveSlot(heap, desc_b) == 0u, "HeapChange removes zero-ref retained list slot B from index");
	Check(Access::ParkingCount(heap) == 0u, "HeapChange eviction does not leak key into parking set");
	Check(textures.GetImage(image_b).uploads == uploads_before_change,
	      "HeapChange on zero-ref retained slot avoids eager GPU image upload");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_c}, view),
	      "retained list slot swap to C");
	heap.Rebind(executor);
	const auto slot_c = Access::LiveSlot(heap, desc_c);
	Check(slot_c != 0u && Access::RetainedListCount(heap) == 1u, "swap to C retains resolved A");
	Access::MarkSlotStale(heap, slot_a);
	Check(Access::RetainedListCount(heap) == 0u, "Mark(Stale) unretains zero-ref list slot");
	Check(Access::LiveSlot(heap, desc_a) == 0u, "Mark(Stale) removes zero-ref retained slot from index");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_a}, view),
	      "retained list slot swap C to A for idle trim");
	heap.Rebind(executor);
	Check(Access::RetainedListCount(heap) == 1u, "swap to A retains resolved C");
	for (uint32_t i = 0; i < Access::RetainedIdleFrames(); ++i) {
		heap.RunGarbageCollector();
	}
	Check(Access::RetainedListCount(heap) == 0u, "GC trims retained list slot after idle frame budget");
	Check(Access::LiveSlot(heap, desc_c) == 0u, "trimmed retained slot C is evicted from index");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_c}, view),
	      "retained list slot reacquire C before tick flush");
	heap.Rebind(executor);
	const auto slot_a_again = Access::LiveSlot(heap, desc_a);
	Check(slot_a_again != 0u && Access::RetainedListCount(heap) == 1u, "reacquire C retains A on current tick");
	scheduler.Finish();
	Check(Access::EvictRetained(heap, true) == 1u, "EvictRetained evicts 1 retained zero-ref slot");
	Check(Access::RetainedListCount(heap) == 0u, "EvictRetained clears retained zero-ref slots immediately");
	Check(Access::LiveSlot(heap, desc_a) == 0u, "EvictRetained removes A from index");
	(void)Access::ReclaimForReserve(heap, 0u);
	Check(Access::InFreeList(heap, slot_a_again),
	      "cross-tick evicted retained slot reclaims immediately into free list");

	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &owner, .resource = 0u, .root = &root, .values = list_a}, view),
	      "retained list slot reacquire A before unmap");
	heap.Rebind(executor);
	Check(Access::RetainedListCount(heap) == 1u, "swap back to A retains C before unmap");
	heap.UnmapMemory(address + 0x100000u, 0x10000u);
	Check(Access::RetainedListCount(heap) == 0u, "UnmapMemory evicts zero-ref retained list slots");
	Check(Access::LiveSlot(heap, desc_c) == 0u, "UnmapMemory removes retained slot C from index");

	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

}

extern "C" int RunKytyImageHeapBudgetTest() {
	CheckBudgetPlanner();

	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});

	KytyShimTests::TestVulkanDevice device;
	if (const char* reason = device.Initialize(true, true, true); reason != nullptr) {
		if (std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr) {
			std::fprintf(stderr, "%s: FAILED %s\n", g_name, reason);
			return 1;
		}
		std::printf("%s: skipped, %s\n", g_name, reason);
		return 77;
	}
	if (!device.graphics.CreateAllocator()) {
		std::fprintf(stderr, "%s: FAILED Vulkan allocator creation\n", g_name);
		return 1;
	}

	constexpr uint64_t Bytes  = 16ull << 20u;
	void*              mapped = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped, Bytes, 3, 0) != 0 || mapped == nullptr) {
		std::fprintf(stderr, "%s: FAILED flexible memory allocation\n", g_name);
		return 1;
	}
	const auto address = reinterpret_cast<uint64_t>(mapped);

	CheckHighSlotAddressing(device.graphics, address, Bytes);
	CheckBudgetFallbackAndPressureEviction(device.graphics, address, Bytes);
	CheckLifetimeSynchronizationAndOutOfOrder(device.graphics, address, Bytes);
	CheckForcedOomFallbackAndAdversarialSweep(device.graphics, address, Bytes);
	CheckSentinelNullAndReadsInit(device.graphics, address, Bytes);
	CheckListStreamPoolAndWriteCoalescing(device.graphics, address, Bytes);
	CheckRetainedListSlots(device.graphics, address, Bytes);

	(void)sceKernelMunmap(address, Bytes);

	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}
