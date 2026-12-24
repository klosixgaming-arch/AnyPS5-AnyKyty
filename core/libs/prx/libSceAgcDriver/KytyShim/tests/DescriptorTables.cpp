#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libc/include/RunReport.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct TextureCacheTestAccess {
	static void Untrack(TextureCache& cache, ImageId id) {
		Common::ScopedLock lock {cache.m_lock};
		cache.UntrackImage(id);
	}
	static void ReleaseDepthCopies(TextureCache& cache, ImageId color_id) {
		Common::ScopedLock lock {cache.m_lock};
		cache.ReleaseDepthCopies(color_id);
	}
};

struct ImageHeapTestAccess {
	static size_t TableLimit(const ImageHeap& heap) { return static_cast<size_t>(heap.Capacity()) * 7u / 8u; }

	static void VerifyDiscovery(ImageHeap& heap) { heap.m_verify_discovery = true; }

	static ImageId BoundImage(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		const auto index = LiveSlot(heap, value);
		return index != 0u ? heap.m_elements[index].image : ImageId {};
	}

	static ImageId ElementImage(const ImageHeap& heap, uint32_t slot) {
		return slot != 0u && slot < heap.m_elements.size() ? heap.m_elements[slot].image : ImageId {};
	}

	static bool CanReuseDcc(ImageHeap& heap) {
		if (heap.m_dcc_active.size() + heap.m_dcc_settled.size() + heap.m_dcc_watched.size() != 1u) return false;
		auto& entry = !heap.m_dcc_active.empty()
		                  ? heap.m_dcc_active.front()
		                  : (!heap.m_dcc_settled.empty() ? heap.m_dcc_settled.front() : heap.m_dcc_watched.front());
		bool settled = false;
		bool watched = false;
		return heap.ReuseDcc(entry, settled, watched);
	}
	static size_t   DccSettledCount(const ImageHeap& heap) { return heap.m_dcc_settled.size(); }
	static uint64_t DccSettledSkips(const ImageHeap& heap) { return heap.m_rebind_stats.dcc_settled_skips; }
	static uint64_t DccSettledScans(const ImageHeap& heap) { return heap.m_rebind_stats.dcc_settled_scans; }
	static size_t   DccWatchedCount(const ImageHeap& heap) { return heap.m_dcc_watched.size(); }
	static size_t   DccActiveCount(const ImageHeap& heap) { return heap.m_dcc_active.size(); }
	static uint64_t DccWatchedSkips(const ImageHeap& heap) { return heap.m_rebind_stats.dcc_watched_skips; }
	static uint64_t DccWatchedScans(const ImageHeap& heap) { return heap.m_rebind_stats.dcc_watched_scans; }

	static bool CanReuseHeld(ImageHeap& heap) {
		return heap.m_held.size() == 1 && heap.RangeUnchanged(heap.m_held.front());
	}

	static void Fill(ImageHeap& heap) {
		const auto limit    = TableLimit(heap);
		const auto occupied = heap.m_elements.size();
		heap.m_elements.resize(limit);
		heap.m_uses.resize(limit);
		for (size_t i = occupied; i < limit; ++i) {
			heap.m_elements[i].refs       = 1;
			heap.m_elements[i].generation = 1;
		}
	}

	static void Release(ImageHeap& heap, uint32_t index) {
		heap.Release(index);
		heap.Retire();
	}

	static size_t Pending(const ImageHeap& heap) { return heap.m_pending.size(); }
	static size_t Occupied(const ImageHeap& heap) { return heap.m_elements.size() - heap.m_free.size(); }
	static uint64_t Resolves(const ImageHeap& heap) { return heap.m_cost_total.resolves + heap.m_cost.resolves; }
	static uint64_t Deferred(const ImageHeap& heap) { return heap.m_cost_total.deferred + heap.m_cost.deferred; }
	static uint64_t DccChecks(const ImageHeap& heap) { return heap.m_cost_total.dcc + heap.m_cost.dcc; }
	static uint64_t RetryBarriers(const ImageHeap& heap) {
		return heap.m_cost_total.retry_barriers + heap.m_cost.retry_barriers;
	}
	static uint64_t TransitBarriers(const ImageHeap& heap) {
		return heap.m_cost_total.transit_barriers + heap.m_cost.transit_barriers;
	}
	static uint64_t ListBarriers(const ImageHeap& heap) {
		return heap.m_cost_total.list_barriers + heap.m_cost.list_barriers;
	}
	static size_t   ActiveDcc(const ImageHeap& heap) { return heap.m_dcc_active.size(); }
	static uint64_t Declines(const ImageHeap& heap) {
		uint64_t count = 0;
		for (const auto declines: heap.m_declines) count += declines;
		return count;
	}
	static size_t TableSlotsFree(const ImageHeap& heap) {
		const auto limit = TableLimit(heap);
		return limit - std::min(limit, Occupied(heap));
	}
	static size_t ViewBytes() { return sizeof(ImageHeap::View); }

	static size_t TableListSlotsTracked(const ImageHeap& heap) { return heap.m_table_list_slots; }

	static size_t TableListSlotsActual(const ImageHeap& heap) {
		size_t total = 0;
		for (const auto& [_, list]: heap.m_lists) {
			if (list.shape != nullptr && heap.m_table_profiles[list.shape->profile]) {
				total += list.slots.capacity();
			}
		}
		return total;
	}

	static size_t ListOrder(const ImageHeap& heap, const void* owner) {
		const auto found = heap.m_lists.find({owner, 0u});
		return found != heap.m_lists.end() ? found->second.order : 0u;
	}

	static void MarkStaleAndRepoint(ImageHeap& heap, uint32_t slot) {
		heap.Mark(slot, ImageHeap::State::Stale);
		heap.Repoint();
	}

	static uint32_t LiveSlot(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		for (const auto& [key, slot]: heap.m_index) {
			if (key.value == value) return slot;
		}
		return 0u;
	}

	static size_t Buffers(const ImageHeap& heap) {
		size_t count = 0;
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) count += view->buffer != nullptr;
		}
		return count;
	}

	static const Buffer* ListBuffer(const ImageHeap& heap, const void* owner) {
		const auto list = heap.m_lists.find({owner, 0u});
		return list == heap.m_lists.end() ? nullptr : list->second.buffer.get();
	}

	static size_t ListStreamSliceCount(const ImageHeap& heap, const void* owner) {
		const auto list = heap.m_lists.find({owner, 0u});
		return list == heap.m_lists.end() ? 0u : list->second.stream_slices.size();
	}

	static uint32_t ListStreamWord(const ImageHeap& heap, const void* owner, size_t slot) {
		const auto list = heap.m_lists.find({owner, 0u});
		if (list == heap.m_lists.end() || list->second.stream_slices.empty()) return UINT32_MAX;
		const auto& slice = list->second.stream_slices.back();
		if (slice.mapped == nullptr || slot >= slice.slots || slot >= list->second.slots.size()) return UINT32_MAX;
		uint32_t word = 0;
		std::memcpy(&word, slice.mapped + slot * sizeof(uint32_t), sizeof(word));
		return word;
	}

	static uint32_t ListSlotWord(const ImageHeap& heap, const void* owner, size_t slot) {
		const auto list = heap.m_lists.find({owner, 0u});
		if (list == heap.m_lists.end() || slot >= list->second.slots.size()) {
			return UINT32_MAX;
		}
		return list->second.slots[slot];
	}

	static void SetListStreamBytes(ImageHeap& heap, uint64_t bytes) {
		heap.m_list_stream_bytes      = bytes;
		heap.m_list_stream_pool_limit = 1u;
		heap.m_list_stream.reset();
		heap.m_list_stream_pool.clear();
		heap.m_retired_list_streams.clear();
		heap.m_list_stream_has_active = false;
	}

	static const Buffer* ViewBuffer(const ImageHeap& heap, const ShaderRecompiler::IR::ImageHeapRequest& request) {
		const auto memory = std::ranges::find_if(heap.m_memories, [&](const auto& item) { return item->base == request.base; });
		if (memory == heap.m_memories.end()) return nullptr;
		const auto expected = request.table ? ImageHeap::TableProfile(*request.root)
		                                    : ShaderRecompiler::IR::ImageHeapResource(*request.root, 0u);
		const auto view     = std::ranges::find_if((*memory)->views, [&](const auto& item) {
			return item->shape.first == request.first && item->shape.step == request.step &&
			       heap.m_table_profiles[item->shape.profile] == request.table &&
			       heap.m_bounded_profiles[item->shape.profile] == request.bounded &&
			       heap.m_profiles[item->shape.profile] == expected;
		});
		return view == (*memory)->views.end() ? nullptr : (*view)->buffer.get();
	}

	static uint32_t DirectorySlot(const ImageHeap& heap, const ShaderRecompiler::IR::ImageHeapRequest& request,
	                              const ShaderRecompiler::IR::DescriptorValue& value) {
		const auto expected = request.table ? ImageHeap::TableProfile(*request.root)
		                                    : ShaderRecompiler::IR::ImageHeapResource(*request.root, 0u);
		for (uint32_t profile = 0; profile < heap.m_profiles.size(); ++profile) {
			if (heap.m_table_profiles[profile] == request.table &&
			    heap.m_bounded_profiles[profile] == request.bounded && heap.m_profiles[profile] == expected) {
				const auto* bucket = heap.m_directory.Find(value.dwords, profile);
				return bucket != nullptr ? (bucket->value & ImageHeapSlots::IndexMask) : 0u;
			}
		}
		return 0u;
	}

	static bool Matches(const ImageHeap& heap, const ShaderRecompiler::IR::ImageHeapRequest& request,
	                    const ShaderRecompiler::IR::ImageTableSnapshot& table, const std::array<ImageId, 4>& images,
	                    std::span<const uint32_t> slots) {
		for (size_t i = 1; i < table.mapping.size(); ++i) {
			const auto offset = (request.first + (i - 1u) * request.step) / 4u;
			if (offset >= slots.size()) return false;
			const auto slot = slots[offset] & ((1u << ShaderRecompiler::IR::ImageHeapKindShift) - 1u);
			const auto ordinal = table.mapping[i];
			if (ordinal == 0u) {
				if (slot != 0u) return false;
				continue;
			}
			if (slot == 0u || slot >= heap.m_elements.size() || heap.m_elements[slot].key.value != table.slots[ordinal] ||
			    heap.m_elements[slot].image != images[ordinal]) return false;
		}
		return true;
	}
};

}

namespace {

using namespace Libs::Graphics;

int         g_failures = 0;
const char* g_name     = "kyty_shim_descriptor_tables";

void Check(bool condition, const std::string& what, uint32_t element = UINT32_MAX) {
	if (condition) return;
	if (element == UINT32_MAX) {
		std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	} else {
		std::fprintf(stderr, "%s: FAILED %s at element %u\n", g_name, what.c_str(), element);
	}
	g_failures++;
}

int Finish() {
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}

namespace IR = ShaderRecompiler::IR;

IR::DescriptorValue HeapTexture(uint64_t address) {
	IR::DescriptorValue value {.dword_count = 8u};
	value.dwords[0] = static_cast<uint32_t>(address >> 8u);
	value.dwords[1] = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                 (static_cast<uint32_t>(Prospero::BufferFormat::k8UNorm) << 20u) | (3u << 30u);
	value.dwords[2] = 15u;
	value.dwords[3] = 0xfacu | (9u << 28u);
	return value;
}

void CheckHeapExhaustion(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	auto  renderer_owner = std::make_unique<RenderContext>(graphics);
	auto& renderer       = *renderer_owner;
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap = renderer.GetImageHeap();
	auto& buffers = renderer.GetBufferCache();
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto profile = IR::ImageTableHeapProfile(root, false);
	const auto texture_a = HeapTexture(address + 0x4000u);
	const auto texture_b = HeapTexture(address + 0x8000u);
	const auto texture_c = HeapTexture(address + 0xc000u);
	const auto write = [&](uint64_t target, const IR::DescriptorValue& value) {
		Libs::LibKernel::Memory::WriteBacking(target, value.dwords.data(), sizeof(value.dwords));
		buffers.InvalidateMemory(target, sizeof(value.dwords));
	};
	write(address, texture_a);
	const IR::ImageHeapRequest resident {.base = address, .size = 32u, .step = 32u, .count = 1u, .root = &profile, .table = true};
	IR::ImageHeapView result;
	if (!heap.Acquire(resident, result)) {
		Check(false, "direct binding before exhaustion");
		return;
	}
	ImageHeapTestAccess::Fill(heap);

	constexpr uint32_t aliases = 4096;
	IR::ImageTableSnapshot table {.slots = {{}, texture_a, texture_b, texture_c},
	                             .mapping = std::vector<uint32_t>(aliases + 3u, 1u), .slots_id = 2};
	table.mapping.front() = aliases + 2u;
	table.mapping[aliases + 1u] = 2;
	table.mapping[aliases + 2u] = 3;
	const IR::ImageHeapRequest request {.base = address + 0x10000u, .size = (aliases + 2u) * 32u,
	                                    .step = 32u, .count = aliases + 2u, .root = &profile, .table = true};
	const auto write_table = [&](const IR::ImageHeapRequest& target, const IR::ImageTableSnapshot& source) {
		for (size_t i = 1; i < source.mapping.size(); ++i) {
			write(target.base + target.first + (i - 1u) * target.step, source.slots[source.mapping[i]]);
		}
		heap.BeginDraw();
	};
	write_table(request, table);
	const auto pending = ImageHeapTestAccess::Pending(heap);
	Check(!heap.Acquire(request, result), "full heap falls back for a mixed table with two missing slots");
	std::printf("%s: first failure, occupied including null=%zu, free for tables=0, required=2, heap_bytes=%zu, view_bytes=%zu\n",
	            g_name, ImageHeapTestAccess::Occupied(heap), sizeof(ImageHeap), ImageHeapTestAccess::ViewBytes());
	size_t failed_buffers = 0;
	for (uint32_t window = 0; window < 8; ++window) {
		for (uint32_t gc = 0; gc < 33; ++gc) {
			heap.BeginDraw();
			Check(heap.Acquire(resident, result), "keep the resident alias across reclamation windows");
			heap.RunGarbageCollector();
		}
		heap.BeginDraw();
		Check(!heap.Acquire(request, result), "a recreated exhausted view uses fallback");
		failed_buffers += ImageHeapTestAccess::Buffers(heap) - 1u;
		scheduler.Wait(scheduler.CurrentTick());
	}
	std::printf("%s: 8 recreated exhausted views, unnecessary_slot_buffers=%zu\n", g_name, failed_buffers);
	Check(failed_buffers == 0u, "recreated exhausted views must not allocate slot buffers");
	const auto device = graphics.device;
	const auto extensions = graphics.physical_device.enumerateDeviceExtensionProperties(nullptr);
	const bool memory_budget = extensions.result == vk::Result::eSuccess &&
	    std::ranges::any_of(extensions.value, [](const auto& extension) {
		    return std::strcmp(extension.extensionName.data(), VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
	    });
	vk::DeviceSize peak_device_bytes = 0;
	const auto sample_memory = [&] {
		if (!memory_budget) return;
		vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
		vk::PhysicalDeviceMemoryProperties2 properties {.pNext = &budget};
		graphics.physical_device.getMemoryProperties2(&properties);
		vk::DeviceSize usage = 0;
		for (uint32_t i = 0; i < properties.memoryProperties.memoryHeapCount; ++i) {
			if (properties.memoryProperties.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
				usage += budget.heapUsage[i];
			}
		}
		peak_device_bytes = std::max(peak_device_bytes, usage);
	};
	auto fallback_root = profile;
	fallback_root.heap = false;
	fallback_root.table = 0;
	fallback_root.table_capacity = 256;
	fallback_root.table_descriptor_base = 1;
	fallback_root.descriptor_index = 0;
	const auto fallback_descriptors = fallback_root.table_descriptor_base + fallback_root.table_capacity;
	const auto kind = *IR::DescriptorBindingForImage(fallback_root);
	ShaderModule module;
	module.info.stage = ShaderType::Compute;
	module.info.info.images.push_back(fallback_root);
	module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = fallback_descriptors;
	module.info.bindings.descriptor_mask = uint64_t {1} << static_cast<size_t>(kind);
	const IR::ResourceSnapshot fallback {.images = {{.dword_count = 8u}},
	                                     .image_tables = {std::make_shared<const IR::ImageTableSnapshot>(table)}};
	const ShaderStageRuntime runtime {&module, &fallback};
	const vk::DescriptorSetLayoutBinding binding {
	    IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampledImage,
	    fallback_descriptors, vk::ShaderStageFlagBits::eCompute};
	const auto set_layout = device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &binding});
	if (set_layout.result != vk::Result::eSuccess) {
		Check(false, "fallback descriptor set layout");
		return;
	}
	DescriptorHeap::RegisterLayout(set_layout.value, std::span(&binding, 1u));
	const auto layout = device.createPipelineLayout({.setLayoutCount = 1u, .pSetLayouts = &set_layout.value});
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "fallback pipeline layout");
		device.destroyDescriptorSetLayout(set_layout.value);
		return;
	}
	const std::array layouts {set_layout.value, graphics.image_heap_layout};
	const auto heap_layout = device.createPipelineLayout({.setLayoutCount = static_cast<uint32_t>(layouts.size()),
	                                                       .pSetLayouts = layouts.data()});
	if (heap_layout.result != vk::Result::eSuccess) {
		Check(false, "direct pipeline layout");
		device.destroyPipelineLayout(layout.value);
		device.destroyDescriptorSetLayout(set_layout.value);
		return;
	}
	const PipelineCache::Pipeline pipeline {.pipeline_layout = layout.value, .descriptor_set_layout = set_layout.value,
	                                       .push_stages = vk::ShaderStageFlagBits::eCompute};
	PreparedBindings prepared;
	auto& executor = renderer.GetRenderExecutor();
	const auto matches = [&](const IR::ImageHeapRequest& target, const IR::ImageTableSnapshot& expected,
	                         const std::array<ImageId, 4>& images) {
		const auto* slots_buffer = ImageHeapTestAccess::ViewBuffer(heap, target);
		if (slots_buffer == nullptr) return false;
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, heap_layout.value);
		const auto slot_bytes = std::min<uint64_t>(target.size & ~uint64_t {3}, slots_buffer->Size());
		Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, slot_bytes);
		readback.CopyFrom(scheduler.Current(), *slots_buffer, 0, 0, slot_bytes);
		scheduler.Finish();
		std::vector<uint32_t> slots(slot_bytes / sizeof(uint32_t));
		std::memcpy(slots.data(), readback.Mapped().data(), slot_bytes);
		return ImageHeapTestAccess::Matches(heap, target, expected, images, slots);
	};
	const auto bind_fallback = [&] {
		RenderExecutorTestAccess::Reset(executor);
		executor.PrepareBindings(runtime, prepared);
		executor.RebindImages(prepared);
		std::array stages {&prepared};
		executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipeline, stages);
	};
	bind_fallback();
	sample_memory();
	std::array<ImageId, 4> fallback_images {};
	for (size_t i = 1; i < fallback_images.size() && i < prepared.table_slots.size(); ++i) {
		fallback_images[i] = prepared.table_images[prepared.table_slots[i]]->image_id;
	}
	Check(std::ranges::all_of(std::span(fallback_images).subspan(1), [](ImageId id) { return static_cast<bool>(id); }),
	      "the fallback resolved all three non-null descriptors");
	const auto retry = [&](uint32_t repeats) {
		std::chrono::nanoseconds direct {}, binding_time {};
		uint32_t failures = 0;
		for (uint32_t i = 0; i < repeats; ++i) {
			heap.BeginDraw();
			const auto start = std::chrono::steady_clock::now();
			const bool acquired = heap.Acquire(request, result);
			const auto after_direct = std::chrono::steady_clock::now();
			direct += after_direct - start;
			if (!acquired) {
				++failures;
				bind_fallback();
				binding_time += std::chrono::steady_clock::now() - after_direct;
			}
			if ((i + 1u) % 64u == 0u) {
				sample_memory();
				scheduler.Wait(scheduler.CurrentTick());
			}
		}
		std::printf("%s: %u failed requests, direct_ns=%lld fallback_ns=%lld pending_allocations=%zu\n",
		            g_name, failures, static_cast<long long>(direct.count()), static_cast<long long>(binding_time.count()),
		            ImageHeapTestAccess::Pending(heap) - pending);
		Check(failures == repeats, "exhausted requests consistently use fallback");
	};
	retry(4096);
	ImageHeapTestAccess::Release(heap, 2);
	scheduler.Wait(scheduler.CurrentTick());
	heap.BeginDraw();
	Check(heap.Acquire(resident, result), "keep the resident alias while reclaiming one slot");
	heap.RunGarbageCollector();
	auto replacement = request;
	replacement.base = address + 0x40000u;
	write_table(replacement, table);
	Check(!heap.Acquire(replacement, result), "a fresh alias-heavy view needs two slots when only one is free");
	Check(ImageHeapTestAccess::Pending(heap) == pending, "insufficient reclamation must not allocate a partial view");
	retry(4096);
	std::printf("%s: after insufficient reclamation, occupied including null=%zu, free for tables=%zu, required=2\n",
	            g_name, ImageHeapTestAccess::Occupied(heap), ImageHeapTestAccess::TableSlotsFree(heap));
	Check(ImageHeapTestAccess::Pending(heap) == pending && ImageHeapTestAccess::TableSlotsFree(heap) == 1,
	      "insufficient reclaim must not intern then roll back a slot");
	std::printf("%s: fallback persistent ring sets=%zu\n", g_name, RenderExecutorTestAccess::RingSets(executor, prepared));
	ImageHeapTestAccess::Release(heap, 3);
	Check(!heap.Acquire(request, result), "a slot retired on the current tick cannot count as free");
	scheduler.Wait(scheduler.CurrentTick());
	const vk::SemaphoreTypeCreateInfo timeline {.semaphoreType = vk::SemaphoreType::eTimeline};
	const auto gate = device.createSemaphore({.pNext = &timeline});
	if (gate.result != vk::Result::eSuccess) {
		Check(false, "fallback submission gate");
		scheduler.Finish();
		device.destroyPipelineLayout(heap_layout.value);
		device.destroyPipelineLayout(layout.value);
		device.destroyDescriptorSetLayout(set_layout.value);
		return;
	}
	bind_fallback();
	SubmitInfo submit;
	submit.AddWait(gate.value);
	const auto fallback_tick = scheduler.CurrentTick();
	scheduler.Flush(submit);
	Check(!scheduler.IsFree(fallback_tick), "the previous fallback descriptor set is in flight");
	const bool recovered = heap.Acquire(request, result);
	Check(recovered, "two completed slots recover the alias-heavy direct binding");
	heap.Rebind(executor);
	sample_memory();
	Check(device.signalSemaphore({.semaphore = gate.value, .value = 1u}) == vk::Result::eSuccess, "release the fallback submission");
	scheduler.Finish();
	device.destroySemaphore(gate.value);
	if (recovered) {
		Check(matches(request, table, fallback_images), "recovered heap preserves the fallback descriptor at every ordinal");
	}

	const auto full = ImageHeapTestAccess::Pending(heap);
	IR::ImageTableSnapshot unique {.slots = {{}, texture_a, texture_b, texture_c}, .mapping = {260, 1, 2, 3},
	                               .slots_id = 3};
	for (uint32_t i = 4; i <= 260; ++i) {
		unique.slots.push_back(HeapTexture(address + uint64_t {i} * 0x10000u));
		unique.mapping.push_back(i);
	}
	auto changed = replacement;
	changed.size = 260u * 32u;
	changed.count = 260u;
	write_table(changed, unique);
	Check(!heap.Acquire(changed, result) && ImageHeapTestAccess::Pending(heap) == full,
	      "mostly unique replacement at the same owner stays on fallback without allocating");
	const IR::ImageTableSnapshot remapped {.slots = {{}, texture_c}, .mapping = {4, 1, 1, 1, 1}, .slots_id = 4};
	changed.size = 4u * 32u;
	changed.count = 4u;
	write_table(changed, remapped);
	Check(heap.Acquire(changed, result), "a changed snapshot can use resident aliases at zero free slots");

	write(address, texture_a);
	write(address + 32u, texture_b);
	write(address + 64u, unique.slots[4]);
	const IR::ImageHeapRequest mapped {.base = address, .size = 96, .step = 32, .count = 3, .root = &profile, .table = true};
	heap.BeginDraw();
	Check(!heap.Acquire(mapped, result), "memory-backed view starts on fallback");
	std::thread invalidator([&] {
		for (uint32_t i = 0; i < 128; ++i) buffers.InvalidateMemory(address, 96u);
	});
	bool exhausted = true;
	for (uint32_t i = 0; i < 128; ++i) {
		heap.BeginDraw();
		exhausted &= !heap.Acquire(mapped, result);
	}
	invalidator.join();
	Check(exhausted, "concurrent invalidation preserves the memory-backed failure");
	write(address + 64u, texture_c);
	heap.BeginDraw();
	Check(heap.Acquire(mapped, result), "memory-backed descriptor mutation invalidates a failed request");
	IR::ImageTableSnapshot expected {.slots = {{}, texture_a, texture_b, texture_c}, .mapping = {3, 1, 2, 3}};
	heap.Rebind(executor);
	Check(matches(mapped, expected, fallback_images), "changed descriptors select the current images");
	auto truncated = mapped;
	truncated.size = 76u;
	Check(!heap.Acquire(truncated, result) && matches(mapped, expected, fallback_images),
	      "a different extent in the same draw preserves the active view and uses fallback");
	expected.mapping.back() = 0u;
	heap.BeginDraw();
	Check(heap.Acquire(truncated, result) && matches(truncated, expected, fallback_images),
	      "truncating a descriptor clears its previous image");
	renderer.UnmapMemory(address, 0x4000u);
	renderer.MapMemory(address, 0x4000u);
	write(address + 64u, texture_a);
	heap.BeginDraw();
	Check(heap.Acquire(mapped, result), "a view remapped at the same guest address uses the new table");
	expected.mapping.back() = 1u;
	heap.Rebind(executor);
	Check(matches(mapped, expected, fallback_images), "remapped slots resolve to the current images");

	const IR::ImageTableSnapshot keep {.slots = {{}, texture_a, texture_c}, .mapping = {2, 1, 2}};
	changed.size = 64u;
	changed.count = 2u;
	write_table(changed, keep);
	Check(heap.Acquire(changed, result), "keep the two unchanged images resident");
	renderer.UnmapMemory(request.base, request.size);
	const auto old_slot = ImageHeapTestAccess::LiveSlot(heap, texture_b);
	const auto next = HeapTexture(address + 0x38000u);
	write(address + 32u, next);
	heap.BeginDraw();
	Check(!heap.Acquire(mapped, result), "the retired image slot cannot be overwritten on the recording tick");
	bool recycled = false;
	for (uint32_t frame = 0; frame < 256u && !recycled; ++frame) {
		heap.RunGarbageCollector();
		scheduler.Finish();
		heap.BeginDraw();
		Check(heap.Acquire(changed, result), "keep the two unchanged images resident while the replaced slot ages");
		recycled = heap.Acquire(mapped, result);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, heap_layout.value);
	}
	Check(recycled, "a completed image slot accepts a different descriptor");
	heap.Rebind(executor);
	const auto next_image = executor.ResolveTexture(IR::ImageTableHeapResource(profile, next), next, true).image_id;
	expected.slots[2] = next;
	auto next_images = fallback_images;
	next_images[2] = next_image;
	Check(old_slot != 0u && old_slot == ImageHeapTestAccess::LiveSlot(heap, next) &&
	      next_image && next_image != fallback_images[2] && matches(mapped, expected, next_images),
	      "a recycled slot resolves the replacement image at every ordinal");
	scheduler.Finish();
	device.destroyPipelineLayout(heap_layout.value);
	device.destroyPipelineLayout(layout.value);
	device.destroyDescriptorSetLayout(set_layout.value);
	renderer.UnmapMemory(address, bytes);
	if (memory_budget) {
		std::printf("%s: sampled peak device-local bytes=%llu\n", g_name,
		            static_cast<unsigned long long>(peak_device_bytes));
	}
}

void CheckHeapReserve(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap = renderer.GetImageHeap();
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto profile = IR::ImageTableHeapProfile(root, false);
	const auto texture = HeapTexture(address + 0x4000u);
	Libs::LibKernel::Memory::WriteBacking(address, texture.dwords.data(), sizeof(texture.dwords));
	ImageHeapTestAccess::Fill(heap);

	IR::ImageHeapRequest request {.base = address, .size = 32u, .step = 32u, .count = 1u, .root = &profile, .table = true};
	IR::ImageHeapView result;
	heap.BeginDraw();
	Check(!heap.Acquire(request, result), "a descriptor table cannot consume the indirect reserve");
	request.table = false;
	request.root  = &root;
	Check(heap.Acquire(request, result) && ImageHeapTestAccess::LiveSlot(heap, texture) >= ImageHeapTestAccess::TableLimit(heap),
	      "a non-table indirect view can allocate from the indirect reserve");
	heap.Rebind(renderer.GetRenderExecutor());
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void CheckHeapListEviction(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap = renderer.GetImageHeap();
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto profile = IR::ImageTableHeapProfile(root, false);
	constexpr uint32_t entries = IR::MaxIndirectDescriptorProbes;
	const auto texture = HeapTexture(address + 0x4000u);
	IR::ImageTableSnapshot table {.slots = {{}, texture}, .mapping = std::vector<uint32_t>(entries + 1u)};
	table.mapping[0] = entries;
	std::array<uint8_t, 9> owners {};
	IR::ImageHeapView result;
	const auto acquire = [&](size_t owner, uint32_t offset) {
		table.offset = offset;
		table.mapping.back() = owner == 0 || owner == 8 ? 1u : 0u;
		return heap.AcquireList({.owner = &owners[owner], .root = &profile, .table = &table}, result);
	};
	heap.BeginDraw();
	for (size_t owner = 0; owner < owners.size() - 1u; ++owner) {
		Check(acquire(owner, 0u), "fill the table list budget with active lists");
	}
	Check(acquire(0, 32u) && result.slot_count == (entries - 1u) * 8u + 9u,
	      "a full table fits with a nonzero aligned offset");
	Check(ImageHeapTestAccess::TableListSlotsTracked(heap) == ImageHeapTestAccess::TableListSlotsActual(heap),
	      "table list slot accounting matches actual capacities after growth");
	Check(acquire(1, 0u), "growing a table charges only its reserved slots");
	Check(!acquire(8, 0u), "table list admission cannot evict a list used by this draw");
	Check(ImageHeapTestAccess::ListOrder(heap, &owners[0]) != 0u &&
	          ImageHeapTestAccess::ListOrder(heap, &owners[0]) < ImageHeapTestAccess::ListOrder(heap, &owners[1]),
	      "table lists receive persistent monotonically increasing order");
	const auto* oldest = ImageHeapTestAccess::ListBuffer(heap, &owners[0]);
	if (oldest == nullptr) return;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "create the empty descriptor set layout");
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "create the table list pipeline layout");
		return;
	}
	const auto expected = ImageHeapTestAccess::LiveSlot(heap, texture);
	heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                sizeof(uint32_t));
	readback.CopyFrom(scheduler.Current(), *oldest, (entries - 1u) * 32u + 32u, 0, sizeof(uint32_t));

	heap.BeginDraw();
	Check(acquire(1, 0u), "refresh the second table list");
	heap.BeginDraw();
	for (size_t owner = 2; owner < owners.size() - 1u; ++owner) {
		Check(acquire(owner, 0u), "reuse a resident table list");
	}
	Check(acquire(8, 0u) && ImageHeapTestAccess::ListBuffer(heap, &owners[0]) == nullptr,
	      "table list admission reclaims the inactive list");
	Check(ImageHeapTestAccess::TableListSlotsTracked(heap) == ImageHeapTestAccess::TableListSlotsActual(heap),
	      "table list slot accounting matches actual capacities after eviction");
	Check(ImageHeapTestAccess::LiveSlot(heap, texture) == expected,
	      "eviction preserves the slot shared with the replacement list");
	Check(acquire(1, 0u) && !acquire(0, 0u), "eviction preserves the newer list and all lists used by this draw");
	scheduler.Finish();
	readback.Invalidate(0, sizeof(uint32_t));
	uint32_t last_slot = UINT32_MAX;
	std::memcpy(&last_slot, readback.Mapped().data(), sizeof(last_slot));
	Check(expected != 0u && last_slot == expected, "the evicted buffer remains valid for a recorded GPU read");
	graphics.device.destroyPipelineLayout(layout.value);
}

struct ListReadPush {
	vk::DeviceAddress list_a;
	vk::DeviceAddress list_b;
	vk::DeviceAddress out;
};

struct ListReadPipeline {
	vk::PipelineLayout layout   = nullptr;
	vk::ShaderModule   shader   = nullptr;
	vk::Pipeline       pipeline = nullptr;

	void Destroy(vk::Device device) {
		if (pipeline) device.destroyPipeline(pipeline);
		if (shader) device.destroyShaderModule(shader);
		if (layout) device.destroyPipelineLayout(layout);
		pipeline = nullptr;
		shader   = nullptr;
		layout   = nullptr;
	}
};

bool MakeListReadPipeline(GraphicContext& graphics, ListReadPipeline& out) {
	const std::string source = R"(
               OpCapability Shader
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %push
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %Words Block
               OpMemberDecorate %Words 0 Offset 0
               OpDecorate %arr ArrayStride 4
               OpDecorate %Push Block
               OpMemberDecorate %Push 0 Offset 0
               OpMemberDecorate %Push 1 Offset 8
               OpMemberDecorate %Push 2 Offset 16
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %u32 = OpTypeInt 32 0
        %i32 = OpTypeInt 32 1
         %c0 = OpConstant %i32 0
         %c1 = OpConstant %i32 1
         %c2 = OpConstant %i32 2
         %c3 = OpConstant %i32 3
         %c4 = OpConstant %u32 4
        %arr = OpTypeArray %u32 %c4
      %Words = OpTypeStruct %arr
  %words_ptr = OpTypePointer PhysicalStorageBuffer %Words
   %word_ptr = OpTypePointer PhysicalStorageBuffer %u32
       %Push = OpTypeStruct %words_ptr %words_ptr %words_ptr
   %push_ptr = OpTypePointer PushConstant %Push
       %push = OpVariable %push_ptr PushConstant
 %push_words = OpTypePointer PushConstant %words_ptr
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %pa = OpAccessChain %push_words %push %c0
          %a = OpLoad %words_ptr %pa
         %pb = OpAccessChain %push_words %push %c1
          %b = OpLoad %words_ptr %pb
         %po = OpAccessChain %push_words %push %c2
          %o = OpLoad %words_ptr %po
        %pa1 = OpAccessChain %word_ptr %a %c0 %c1
         %a1 = OpLoad %u32 %pa1 Aligned 4
        %pa2 = OpAccessChain %word_ptr %a %c0 %c2
         %a2 = OpLoad %u32 %pa2 Aligned 4
        %pb1 = OpAccessChain %word_ptr %b %c0 %c1
         %b1 = OpLoad %u32 %pb1 Aligned 4
        %pb2 = OpAccessChain %word_ptr %b %c0 %c2
         %b2 = OpLoad %u32 %pb2 Aligned 4
        %po0 = OpAccessChain %word_ptr %o %c0 %c0
               OpStore %po0 %a1 Aligned 4
        %po1 = OpAccessChain %word_ptr %o %c0 %c1
               OpStore %po1 %a2 Aligned 4
        %po2 = OpAccessChain %word_ptr %o %c0 %c2
               OpStore %po2 %b1 Aligned 4
        %po3 = OpAccessChain %word_ptr %o %c0 %c3
               OpStore %po3 %b2 Aligned 4
               OpReturn
               OpFunctionEnd
)";
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	if (!tools.Assemble(source, &spirv) || !tools.Validate(spirv)) {
		return false;
	}
	const vk::PushConstantRange range {.stageFlags = vk::ShaderStageFlagBits::eCompute,
	                                   .offset     = 0u,
	                                   .size       = sizeof(ListReadPush)};
	const auto layout = graphics.device.createPipelineLayout({.pushConstantRangeCount = 1u, .pPushConstantRanges = &range});
	if (layout.result != vk::Result::eSuccess) {
		return false;
	}
	out.layout = layout.value;
	const auto shader =
	    graphics.device.createShaderModule({.codeSize = spirv.size() * sizeof(uint32_t), .pCode = spirv.data()});
	if (shader.result != vk::Result::eSuccess) {
		out.Destroy(graphics.device);
		return false;
	}
	out.shader = shader.value;
	vk::ComputePipelineCreateInfo info;
	info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	info.stage.module = out.shader;
	info.stage.pName  = "main";
	info.layout       = out.layout;
	const auto pipeline = graphics.device.createComputePipeline(nullptr, info);
	if (pipeline.result != vk::Result::eSuccess) {
		out.Destroy(graphics.device);
		return false;
	}
	out.pipeline = pipeline.value;
	return true;
}

void RecordListRead(Libs::Graphics::CommandBuffer& command, const ListReadPipeline& reader, vk::DeviceAddress list_a,
                    vk::DeviceAddress list_b, vk::DeviceAddress out) {
	command.EndRendering();
	const auto        native = command.Handle();
	const ListReadPush push {.list_a = list_a, .list_b = list_b, .out = out};
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eShaderRead,
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eComputeShader, {}, 1u, &before, 0u, nullptr, 0u, nullptr);
	native.bindPipeline(vk::PipelineBindPoint::eCompute, reader.pipeline);
	native.pushConstants(reader.layout, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push), &push);
	native.dispatch(1u, 1u, 1u);
	const vk::MemoryBarrier after {
	    .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	    .dstAccessMask = vk::AccessFlagBits::eHostRead,
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1u, &after,
	                       0u, nullptr, 0u, nullptr);
}

void CheckHeapSmallListStreaming(GraphicContext& graphics, uint64_t address) {
	ListReadPipeline reader;
	if (!MakeListReadPipeline(graphics, reader)) {
		Check(false, "small list stream: create PhysicalStorageBuffer compute reader pipeline");
		return;
	}
	const auto create_heap_layout = [&]() -> vk::PipelineLayout {
		const auto empty = graphics.device.createDescriptorSetLayout({});
		if (empty.result != vk::Result::eSuccess) return nullptr;
		const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
		const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
		graphics.device.destroyDescriptorSetLayout(empty.value);
		return layout.result == vk::Result::eSuccess ? layout.value : nullptr;
	};

	{
		RenderContext renderer(graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		const auto layout   = create_heap_layout();
		if (!layout) {
			Check(false, "small list stream: create pipeline layout");
			scheduler.Finish();
			reader.Destroy(graphics.device);
			return;
		}
		IR::ImageResource root;
		root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const std::array<IR::DescriptorValue, 2> set_a {HeapTexture(address + 0x4000u), HeapTexture(address + 0x8000u)};
		const std::array<IR::DescriptorValue, 2> set_b {HeapTexture(address + 0xc000u), HeapTexture(address + 0x10000u)};
		Buffer out(graphics, scheduler, MemoryUsage::Download, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		           16u);
		std::memset(out.Mapped().data(), 0xff, out.Size());
		uint8_t                                  owner     = 0;
		vk::DeviceAddress                        prev_addr = 0;
		for (uint32_t draw = 0; draw < 16u; ++draw) {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const auto& values   = (draw & 1u) == 0u ? set_a : set_b;
			const bool  admitted = heap.AcquireList({.owner = &owner, .root = &root, .values = values}, view);
			Check(admitted && view.slots != 0 && view.slot_count == 3u,
			      "small list stream: non-table small list returns a valid device address");
			Check(ImageHeapTestAccess::ListBuffer(heap, &owner) == nullptr,
			      "small list stream: non-table small list does not allocate a persistent DeviceLocal buffer");
			Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner) == 1u,
			      "small list stream: active draw tracks exactly one streamed slice before Commit");
			Check(view.slots != prev_addr, "small list stream: each draw allocates a fresh streamed slice");
			prev_addr = view.slots;
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
			Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner) == 0u,
			      "small list stream: Commit clears streamed slices after upload");
		}
		Check(ImageHeapTestAccess::ListBarriers(heap) == 0u,
		      "small list stream: changing small non-table lists across 16 draws emits zero list barriers");

		IR::ImageHeapView repoint_view;
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner, .root = &root, .values = set_a}, repoint_view),
		      "small list stream: reacquire small list before repoint");
		const auto old_word = ImageHeapTestAccess::ListStreamWord(heap, &owner, 1u);
		Check(old_word != 0u && old_word != UINT32_MAX,
		      "small list stream: initial streamed slot word is populated");
		const auto old_order = ImageHeapTestAccess::ListOrder(heap, &owner);
		ImageHeapTestAccess::MarkStaleAndRepoint(heap, old_word & ((1u << IR::ImageHeapKindShift) - 1u));
		Check(old_order != 0u && ImageHeapTestAccess::ListOrder(heap, &owner) == old_order,
		      "small list stream: repoint preserves persistent list order");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner) == 0u,
		      "small list stream: Commit clears streamed slices after repoint");
		const auto new_word = ImageHeapTestAccess::ListSlotWord(heap, &owner, 1u);
		Check(new_word != old_word && new_word != 0u && new_word != UINT32_MAX,
		      "small list stream: repoint updates list slot word");
		RecordListRead(scheduler.Current(), reader, repoint_view.slots, repoint_view.slots, out.BufferDeviceAddress());
		Check(ImageHeapTestAccess::ListBarriers(heap) == 0u,
		      "small list stream: repoint patch commits with zero list barriers");
		scheduler.Finish();
		out.Invalidate(0, 16u);
		std::array<uint32_t, 4> got {};
		std::memcpy(got.data(), out.Mapped().data(), sizeof(got));
		Check(got[0] == new_word, "small list stream: shader read observes Commit repoint patch in streamed slice");
		graphics.device.destroyPipelineLayout(layout);
	}

	const auto     atom        = std::max<uint64_t>(16u, graphics.physical_device_properties.limits.nonCoherentAtomSize);
	const uint64_t slice_bytes = ((atom + 15u) / 16u) * 16u;
	const size_t   list_count  = static_cast<size_t>(slice_bytes / sizeof(uint32_t) - 2u);
	std::vector<IR::DescriptorValue> values_a(list_count);
	std::vector<IR::DescriptorValue> values_b(list_count);
	std::vector<IR::DescriptorValue> values_c(list_count);
	values_a[0] = HeapTexture(address + 0x14000u);
	values_a[1] = HeapTexture(address + 0x18000u);
	values_b[0] = HeapTexture(address + 0x1c000u);
	values_b[1] = HeapTexture(address + 0x20000u);
	values_c[0] = HeapTexture(address + 0x24000u);
	values_c[1] = HeapTexture(address + 0x28000u);
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;

	{
		RenderContext renderer(graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		const auto layout   = create_heap_layout();
		if (!layout) {
			Check(false, "small list wrap: create pipeline layout");
			scheduler.Finish();
			reader.Destroy(graphics.device);
			return;
		}
		ImageHeapTestAccess::SetListStreamBytes(heap, slice_bytes);
		Buffer out(graphics, scheduler, MemoryUsage::Download, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		           16u);
		std::memset(out.Mapped().data(), 0xff, out.Size());

		uint8_t           owner_a = 0, owner_b = 0, owner_c = 0;
		IR::ImageHeapView view_a, view_b, view_c;
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_a, .root = &root, .values = values_a}, view_a),
		      "small list wrap: acquire first list in draw");
		Check(heap.AcquireList({.owner = &owner_b, .root = &root, .values = values_b}, view_b),
		      "small list wrap: acquire wrapping second list in same draw");
		const auto expected_a1_before = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 1u);
		const auto expected_a2        = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 2u);
		const auto expected_b1        = ImageHeapTestAccess::ListSlotWord(heap, &owner_b, 1u);
		const auto expected_b2        = ImageHeapTestAccess::ListSlotWord(heap, &owner_b, 2u);
		Check(expected_a1_before != 0u && expected_a2 != 0u && expected_b1 != 0u && expected_b2 != 0u &&
		          expected_a1_before != expected_b1 && expected_a2 != expected_b2,
		      "small list wrap: both lists carry distinct slot words");
		ImageHeapTestAccess::MarkStaleAndRepoint(heap, expected_a1_before & ((1u << IR::ImageHeapKindShift) - 1u));
		const auto expected_a1_after = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 1u);
		Check(expected_a1_after != expected_a1_before && expected_a1_after != 0u && expected_a1_after != UINT32_MAX,
		      "small list wrap: repoint updates first list slot word before Commit");

		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		RecordListRead(scheduler.Current(), reader, view_a.slots, view_b.slots, out.BufferDeviceAddress());

		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_c, .root = &root, .values = values_c}, view_c),
		      "small list wrap: subsequent draw acquires third list while previous draw is in flight");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);

		scheduler.Finish();
		out.Invalidate(0, 16u);
		std::array<uint32_t, 4> got {};
		std::memcpy(got.data(), out.Mapped().data(), sizeof(got));
		Check(got[0] == expected_a1_after && got[1] == expected_a2 && got[2] == expected_b1 && got[3] == expected_b2,
		      "small list wrap: shader read observes both wrapped lists and Commit repoint patch intact");
		graphics.device.destroyPipelineLayout(layout);
	}

	{
		RenderContext renderer(graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		const auto layout   = create_heap_layout();
		if (!layout) {
			Check(false, "small list tick change: create pipeline layout");
			scheduler.Finish();
			reader.Destroy(graphics.device);
			return;
		}
		ImageHeapTestAccess::SetListStreamBytes(heap, slice_bytes * 2u);
		Buffer out(graphics, scheduler, MemoryUsage::Download, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		           16u);
		std::memset(out.Mapped().data(), 0xff, out.Size());

		uint8_t           owner_a = 0, owner_b = 0, owner_c = 0;
		IR::ImageHeapView view_a, view_b, view_c;
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_a, .root = &root, .values = values_a}, view_a),
		      "small list tick change: acquire first list in draw");
		const auto expected_a1 = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 1u);
		const auto expected_a2 = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 2u);

		const auto t1 = scheduler.CurrentTick();
		scheduler.Flush();
		scheduler.Wait(t1);
		const auto t2 = scheduler.CurrentTick();
		Check(scheduler.IsFree(t1) && t2 > t1,
		      "small list tick change: flush advances tick and completes first acquisition tick");

		Check(heap.AcquireList({.owner = &owner_b, .root = &root, .values = values_b}, view_b),
		      "small list tick change: acquire second list in same draw after tick advance");
		const auto expected_b1 = ImageHeapTestAccess::ListSlotWord(heap, &owner_b, 1u);
		const auto expected_b2 = ImageHeapTestAccess::ListSlotWord(heap, &owner_b, 2u);
		Check(expected_a1 != expected_b1 && expected_a2 != expected_b2,
		      "small list tick change: lists carry distinct slot words");

		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		RecordListRead(scheduler.Current(), reader, view_a.slots, view_b.slots, out.BufferDeviceAddress());

		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_c, .root = &root, .values = values_c}, view_c),
		      "small list tick change: wrapping follow-up draw acquires overwriting slice");
		Check(scheduler.IsFree(t2),
		      "small list tick change: wrapping overwrite waits for draw tick holding extended watch");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);

		scheduler.Finish();
		out.Invalidate(0, 16u);
		std::array<uint32_t, 4> got {};
		std::memcpy(got.data(), out.Mapped().data(), sizeof(got));
		Check(got[0] == expected_a1 && got[1] == expected_a2 && got[2] == expected_b1 && got[3] == expected_b2,
		      "small list tick change: shader read observes both lists intact across tick advance and wrap");
		graphics.device.destroyPipelineLayout(layout);
	}

	{
		RenderContext renderer(graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		const auto layout   = create_heap_layout();
		if (!layout) {
			Check(false, "small list same-key reacquire: create pipeline layout");
			scheduler.Finish();
			reader.Destroy(graphics.device);
			return;
		}
		ImageHeapTestAccess::SetListStreamBytes(heap, slice_bytes * 2u);
		Buffer out(graphics, scheduler, MemoryUsage::Download, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		           16u);
		std::memset(out.Mapped().data(), 0xff, out.Size());

		uint8_t           owner_k = 0, owner_c = 0;
		IR::ImageHeapView view_k1, view_k2, view_c;
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_k, .root = &root, .values = values_a}, view_k1),
		      "small list same-key reacquire: acquire first slice");
		const auto expected_k1_before = ImageHeapTestAccess::ListSlotWord(heap, &owner_k, 1u);
		const auto expected_k2        = ImageHeapTestAccess::ListSlotWord(heap, &owner_k, 2u);

		const auto t1 = scheduler.CurrentTick();
		scheduler.Flush();
		scheduler.Wait(t1);
		const auto t2 = scheduler.CurrentTick();
		Check(scheduler.IsFree(t1) && t2 > t1,
		      "small list same-key reacquire: flush advances tick before reacquire");

		Check(heap.AcquireList({.owner = &owner_k, .root = &root, .values = values_a}, view_k2),
		      "small list same-key reacquire: reacquire same key after tick advance");
		Check(view_k1.slots != view_k2.slots,
		      "small list same-key reacquire: second acquisition allocates a new address");
		ImageHeapTestAccess::MarkStaleAndRepoint(heap, expected_k1_before & ((1u << IR::ImageHeapKindShift) - 1u));
		const auto expected_k1_after = ImageHeapTestAccess::ListSlotWord(heap, &owner_k, 1u);
		Check(expected_k1_after != expected_k1_before && expected_k1_after != 0u && expected_k1_after != UINT32_MAX,
		      "small list same-key reacquire: repoint updates key slot word before Commit");

		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		RecordListRead(scheduler.Current(), reader, view_k1.slots, view_k2.slots, out.BufferDeviceAddress());

		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_c, .root = &root, .values = values_c}, view_c),
		      "small list same-key reacquire: wrapping follow-up draw acquires overwriting slice");
		Check(scheduler.IsFree(t2),
		      "small list same-key reacquire: wrapping overwrite waits for both extended slice watches");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);

		scheduler.Finish();
		out.Invalidate(0, 16u);
		std::array<uint32_t, 4> got {};
		std::memcpy(got.data(), out.Mapped().data(), sizeof(got));
		Check(got[0] == expected_k1_after && got[1] == expected_k2 && got[2] == expected_k1_after && got[3] == expected_k2,
		      "small list same-key reacquire: shader read observes repointed words at both returned addresses");
		graphics.device.destroyPipelineLayout(layout);
	}

	{
		RenderContext renderer(graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		const auto layout   = create_heap_layout();
		if (!layout) {
			Check(false, "small list inactive retire reacquire: create pipeline layout");
			scheduler.Finish();
			reader.Destroy(graphics.device);
			return;
		}
		ImageHeapTestAccess::SetListStreamBytes(heap, slice_bytes);
		Buffer out(graphics, scheduler, MemoryUsage::Download, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		           16u);
		std::memset(out.Mapped().data(), 0xff, out.Size());

		uint8_t           owner_a = 0, owner_b = 0, owner_c = 0;
		IR::ImageHeapView view_a1, view_b, view_c, view_a2;
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_a, .root = &root, .values = values_a}, view_a1),
		      "small list inactive retire reacquire: acquire inactive owner_a in draw 1");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner_a) == 0u,
		      "small list inactive retire reacquire: draw 1 Commit clears owner_a slices");

		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_b, .root = &root, .values = values_b}, view_b),
		      "small list inactive retire reacquire: acquire owner_b in draw 2");
		Check(heap.AcquireList({.owner = &owner_c, .root = &root, .values = values_c}, view_c),
		      "small list inactive retire reacquire: acquire owner_c to retire draw 1 stream in draw 2");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		scheduler.Finish();

		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		heap.BeginDraw();
		Check(heap.AcquireList({.owner = &owner_a, .root = &root, .values = values_c}, view_a2),
		      "small list inactive retire reacquire: dirty reacquire owner_a after retired stream deletion");
		Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner_a) == 1u,
		      "small list inactive retire reacquire: draw 3 tracks fresh slice on owner_a");
		const auto expected_1 = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 1u);
		const auto expected_2 = ImageHeapTestAccess::ListSlotWord(heap, &owner_a, 2u);
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout);
		Check(ImageHeapTestAccess::ListStreamSliceCount(heap, &owner_a) == 0u,
		      "small list inactive retire reacquire: draw 3 Commit clears owner_a slices");
		RecordListRead(scheduler.Current(), reader, view_a2.slots, view_a2.slots, out.BufferDeviceAddress());

		scheduler.Finish();
		out.Invalidate(0, 16u);
		std::array<uint32_t, 4> got {};
		std::memcpy(got.data(), out.Mapped().data(), sizeof(got));
		Check(got[0] == expected_1 && got[1] == expected_2,
		      "small list inactive retire reacquire: shader read observes updated slot words cleanly");
		graphics.device.destroyPipelineLayout(layout);
	}

	reader.Destroy(graphics.device);
}

void CheckHeapDiscovery(GraphicContext& graphics, uint64_t address, uint64_t bytes, bool verify) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap = renderer.GetImageHeap();
	auto& executor = renderer.GetRenderExecutor();
	if (verify) ImageHeapTestAccess::VerifyDiscovery(heap);
	const auto data = (address + 0x1ffffu) & ~uint64_t {0xffffu};
	const auto metadata = data + 0x10000u;
	auto dcc = HeapTexture(data);
	dcc.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
	dcc.dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
	dcc.dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	std::array<uint8_t, 4096> codes;
	codes.fill(0xff);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto owner = HeapTexture(data + 0x20000u);
	auto held = owner;
	held.dwords[2] = 10u | (2u << 14u);
	auto written = owner;
	const auto written_image =
	    executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, written)), written).image_id;
	Check(static_cast<bool>(written_image), "bind the owner before the heap admits it");
	if (written_image) renderer.GetTextureCache().GetImage(written_image).MarkGpuModified();
	const auto clean_owner = HeapTexture(data + 0x60000u);
	auto clean_held = clean_owner;
	clean_held.dwords[2] = 10u | (2u << 14u);
	std::array values {dcc, owner, held, clean_owner, clean_held};
	IR::ImageHeapView view;
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &values, .root = &root, .values = values}, view), "admit discovery list");
	heap.Rebind(executor);
	const auto dcc_image = ImageHeapTestAccess::BoundImage(heap, dcc);
	Check(dcc_image && ImageHeapTestAccess::BoundImage(heap, owner) == written_image &&
	          !ImageHeapTestAccess::BoundImage(heap, held),
	      "DCC and owner bind while the extent held by the GPU-written owner stays null");
	const auto clean_image = ImageHeapTestAccess::BoundImage(heap, clean_owner);
	const auto clean_held_image = ImageHeapTestAccess::BoundImage(heap, clean_held);
	Check(clean_image && clean_held_image && clean_image != clean_held_image,
	      "an extent beside a clean owner binds its own image");
	if (verify) {
		Check(ImageHeapTestAccess::CanReuseDcc(heap), "exact DCC image with settled metadata");
		Check(ImageHeapTestAccess::CanReuseHeld(heap), "an incompatible extent is held by the GPU-written pinned image");
	}
	auto unrelated = HeapTexture(data + 0x30000u);
	const auto binding = executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, unrelated)), unrelated);
	Check(static_cast<bool>(binding.image_id), "register an image outside both ranges");
	renderer.UnmapMemory(data + 0x40000u, 0x4000u);
	renderer.MapMemory(data + 0x40000u, 0x4000u);
	for (uint32_t i = 0; i < 512u; ++i) heap.Rebind(executor);
	Check(ImageHeapTestAccess::BoundImage(heap, dcc) == dcc_image && !ImageHeapTestAccess::BoundImage(heap, held),
	      "unrelated changes preserve both bindings");
	if (verify) {
		Check(ImageHeapTestAccess::CanReuseDcc(heap) && ImageHeapTestAccess::CanReuseHeld(heap),
		      "carry both discoveries across unrelated changes");
	}
	codes.fill(0);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	renderer.GetBufferCache().InvalidateMemory(metadata, codes.size());
	if (verify) {
		Check(!ImageHeapTestAccess::CanReuseDcc(heap), "CPU-written DCC clear needs materialization");
	}
	heap.Rebind(executor);
	if (verify) {
		auto&      textures            = renderer.GetTextureCache();
		auto&      img                 = textures.GetImage(dcc_image);
		const auto writes_after_clear  = img.write_count;
		const auto content_after_clear = img.ContentVersion();
		const auto ver_after_clear     = textures.ImageVersion(dcc_image);
		(void)img.GetBarriers(img.ReadLayout(), vk::AccessFlagBits2::eShaderRead,
		                      vk::PipelineStageFlagBits2::eAllGraphics |
		                          vk::PipelineStageFlagBits2::eComputeShader,
		                      std::nullopt);
		Check(textures.ImageVersion(dcc_image) != ver_after_clear &&
		          img.ContentVersion() == content_after_clear &&
		          img.write_count == writes_after_clear,
		      "read-only layout barrier keeps image content version constant");
		Check(ImageHeapTestAccess::CanReuseDcc(heap),
		      "applied DCC clear is reused across read-only layout transitions");
		heap.Rebind(executor);
		Check(img.write_count == writes_after_clear,
		      "applied DCC clear avoids redundant GPU clear on rebind");
		const auto ver_before_heap_notify = textures.ImageVersion(dcc_image);
		img.LayoutChanged(true);
		Check(textures.ImageVersion(dcc_image) != ver_before_heap_notify &&
		          img.ContentVersion() == content_after_clear,
		      "LayoutChanged(true) bumps ImageVersion without bumping ContentVersion");
		(void)img.GetBarriers(img.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
		                      vk::PipelineStageFlagBits2::eTransfer, std::nullopt);
		Check(img.write_count == writes_after_clear + 1u &&
		          img.ContentVersion() != content_after_clear &&
		          !ImageHeapTestAccess::CanReuseDcc(heap),
		      "write barrier bumps ContentVersion and invalidates applied DCC clear");
	}
	values[1] = {};
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &values, .root = &root, .values = values}, view), "release the conflicting extent");
	unrelated = HeapTexture(data + 0x38000u);
	const auto next = executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, unrelated)), unrelated);
	Check(static_cast<bool>(next.image_id), "trigger held discovery after unpinning");
	heap.Rebind(executor);
	Check(static_cast<bool>(ImageHeapTestAccess::BoundImage(heap, held)), "unpinning lets the held extent resolve");
	renderer.UnmapMemory(data, 0x10000u);
	Check(ImageHeapTestAccess::LiveSlot(heap, dcc) == 0u, "unmap removes the affected serial");
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void CheckFixedTableMetadataBacking(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& executor = renderer.GetRenderExecutor();
	const auto data = (address + 0x1ffffu) & ~uint64_t {0xffffu};
	const auto metadata = data + 0x10000u;
	auto dcc = HeapTexture(data);
	dcc.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
	dcc.dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
	dcc.dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	root.numeric_class  = Prospero::TextureNumericClass::Float;
	constexpr uint64_t Page = 0x4000u;
	if (sceKernelMunmap(metadata, Page) != 0) {
		Check(false, "unmap DCC metadata backing");
		return;
	}
	namespace Profile = Common::FrameProfile;
	static std::atomic<unsigned> failures {0};
	failures.store(0, std::memory_order_relaxed);
	Profile::SetFailureSink([](uint8_t kind, uint8_t cause, int32_t format, int32_t view) noexcept {
		if (kind == static_cast<uint8_t>(RunReport::FailureKind::NullImage) &&
		    cause == static_cast<uint8_t>(RunReport::NullImageCause::UnreadableMemory) &&
		    format == VK_FORMAT_R8_UNORM && view == format) {
			failures.fetch_add(1, std::memory_order_relaxed);
		} else {
			failures.fetch_add(2, std::memory_order_relaxed);
		}
	});
	const auto profile_failures = Profile::FailureSerial();
	Check(!Profile::On(), "the frame profiler is off");
	const IR::DescriptorValue empty {.dword_count = 8u};
	Check(!executor.ResolveTexture(root, empty).image_id && failures == 0,
	      "an empty guest texture returns a null image without reporting a failure");
	Check(!RenderExecutorTestAccess::ResolveTableSlot(executor, root, dcc) && failures == 1,
	      "unreadable DCC metadata reports a null image failure with the requested format");
	Check(Profile::FailureSerial() == profile_failures, "the disabled frame profiler recorded no failures");
	Profile::SetFailureSink(nullptr);

#ifdef _WIN32
	void* zero_metadata = reinterpret_cast<void*>(metadata);
	if (DoMapZero_nid_no_patch(&zero_metadata, Page, 0x10, 0x10) != 0 || reinterpret_cast<uint64_t>(zero_metadata) != metadata) {
		Check(false, "map DCC metadata as zero pages");
		return;
	}
	Check(static_cast<bool>(RenderExecutorTestAccess::ResolveTableSlot(executor, root, dcc)),
	      "fixed table slot resolves when the metadata is zero pages");
	if (sceKernelMunmap(metadata, Page) != 0) {
		Check(false, "unmap zero DCC metadata");
		return;
	}
#endif

	void* metadata_backing = reinterpret_cast<void*>(metadata);
	if (sceKernelMapFlexibleMemory(&metadata_backing, Page, 3, 0x90) != 0 ||
	    reinterpret_cast<uint64_t>(metadata_backing) != metadata) {
		Check(false, "restore DCC metadata backing");
		return;
	}
	std::array<uint8_t, 4096> codes;
	codes.fill(0xff);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	Check(static_cast<bool>(RenderExecutorTestAccess::ResolveTableSlot(executor, root, dcc)),
	      "fixed table slot resolves when the metadata gets backing");
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

IR::DescriptorValue DedupTexture(uint64_t address, Prospero::BufferFormat format,
                                 Prospero::TileMode tile = Prospero::TileMode::kLinear,
                                 Prospero::ImageType type = Prospero::ImageType::kColor2D) {
	IR::DescriptorValue value {.dword_count = 8u};
	constexpr uint32_t width  = 63u;
	constexpr uint32_t height = 63u;
	const uint32_t     swizzle =
	    (format == Prospero::BufferFormat::k16UNorm || format == Prospero::BufferFormat::k32Float) ? 0x204u : 0xfacu;
	value.dwords[0] = static_cast<uint32_t>(address >> 8u);
	value.dwords[1] = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(format) << 20u) | ((width & 3u) << 30u);
	value.dwords[2] = ((width >> 2u) & 0xfffu) | (height << 14u);
	value.dwords[3] = swizzle | (static_cast<uint32_t>(tile) << 20u) |
	                  (static_cast<uint32_t>(type) << 28u);
	return value;
}

void CheckHeapProfileDedup(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap    = renderer.GetImageHeap();
	auto&      buffers = renderer.GetBufferCache();
	auto&      executor = renderer.GetRenderExecutor();
	const auto aligned = (address + 0xffffu) & ~uint64_t {0xffffu};
	const auto table_addr       = aligned;
	const auto list_addr        = aligned + 0x1000u;
	const auto array_table_addr = aligned + 0x2000u;
	const auto unorm_a = DedupTexture(aligned + 0x20000u, Prospero::BufferFormat::k8_8_8_8UNorm);
	const auto srgb_b  = DedupTexture(aligned + 0x40000u, Prospero::BufferFormat::k8_8_8_8Srgb);
	const auto depth_c = DedupTexture(aligned + 0x60000u, Prospero::BufferFormat::k32Float, Prospero::TileMode::kDepth);
	const auto unorm_d = DedupTexture(aligned + 0x80000u, Prospero::BufferFormat::k8UNorm);
	const auto array_e = DedupTexture(aligned + 0xa0000u, Prospero::BufferFormat::k8_8_8_8UNorm,
	                                  Prospero::TileMode::kLinear, Prospero::ImageType::kColor2DArray);
	const std::array values {unorm_a, srgb_b, depth_c, unorm_d};
	std::vector<uint32_t> pattern(64u * 64u, 0x3f800000u);
	for (size_t i = 0; i < values.size(); ++i) {
		const auto tex_addr = aligned + uint64_t {i + 1u} * 0x20000u;
		Libs::LibKernel::Memory::WriteBacking(tex_addr, pattern.data(), pattern.size() * sizeof(uint32_t));
		buffers.InvalidateMemory(tex_addr, pattern.size() * sizeof(uint32_t));
		Libs::LibKernel::Memory::WriteBacking(table_addr + i * 32u, values[i].dwords.data(), sizeof(values[i].dwords));
	}
	buffers.InvalidateMemory(table_addr, values.size() * 32u);
	Libs::LibKernel::Memory::WriteBacking(aligned + 0xa0000u, pattern.data(), pattern.size() * sizeof(uint32_t));
	buffers.InvalidateMemory(aligned + 0xa0000u, pattern.size() * sizeof(uint32_t));
	Libs::LibKernel::Memory::WriteBacking(list_addr, unorm_a.dwords.data(), sizeof(unorm_a.dwords));
	Libs::LibKernel::Memory::WriteBacking(list_addr + 32u, array_e.dwords.data(), sizeof(array_e.dwords));
	buffers.InvalidateMemory(list_addr, 64u);
	Libs::LibKernel::Memory::WriteBacking(array_table_addr, array_e.dwords.data(), sizeof(array_e.dwords));
	buffers.InvalidateMemory(array_table_addr, sizeof(array_e.dwords));

	IR::ImageResource base_root;
	base_root.dimension              = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	base_root.mip_mode               = IR::ImageMipMode::None;
	base_root.unfiltered_access_only = false;
	base_root.sample_access_only     = true;
	auto alt_access                  = base_root;
	alt_access.unfiltered_access_only = true;
	alt_access.sample_access_only     = false;

	const auto base_profile    = IR::ImageTableHeapProfile(base_root, false);
	const auto alt_profile     = IR::ImageTableHeapProfile(alt_access, false);
	const auto degamma_profile = IR::ImageTableHeapProfile(base_root, true);
	auto       depth_root      = base_root;
	depth_root.depth_compare   = true;
	const auto depth_profile   = IR::ImageTableHeapProfile(depth_root, false);
	const auto both_profile    = IR::ImageTableHeapProfile(depth_root, true);
	auto       array_root      = base_root;
	array_root.dimension       = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
	const auto array_profile   = IR::ImageTableHeapProfile(array_root, false);

	const auto make_table_req = [&](const IR::ImageResource& profile) {
		return IR::ImageHeapRequest {.base = table_addr, .size = 128u, .step = 32u, .count = 4u,
		                             .root = &profile, .table = true};
	};
	const auto base_req    = make_table_req(base_profile);
	const auto alt_req     = make_table_req(alt_profile);
	const auto degamma_req = make_table_req(degamma_profile);
	const auto depth_req   = make_table_req(depth_profile);
	const auto both_req    = make_table_req(both_profile);
	const auto array_req   = make_table_req(array_profile);

	heap.BeginDraw();
	IR::ImageHeapView base_view, alt_view, degamma_view, depth_view, both_view, array_view;
	Check(heap.Acquire(base_req, base_view), "profile dedup: acquire base table view");
	Check(ImageHeapTestAccess::Occupied(heap) == 5u, "profile dedup: base view allocates 4 non-null slots");
	Check(heap.Acquire(alt_req, alt_view), "profile dedup: acquire access-variant table view");
	Check(alt_view.slots == base_view.slots && ImageHeapTestAccess::Buffers(heap) == 1u &&
	          ImageHeapTestAccess::Occupied(heap) == 5u,
	      "profile dedup: access-flag variants share view buffer and occupy no new slots");

	Check(heap.Acquire(degamma_req, degamma_view), "profile dedup: acquire skip_degamma view");
	Check(ImageHeapTestAccess::Occupied(heap) == 6u,
	      "profile dedup: skip_degamma only allocates 1 extra slot for the sRGB descriptor");
	Check(ImageHeapTestAccess::DirectorySlot(heap, degamma_req, unorm_a) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a) &&
	          ImageHeapTestAccess::DirectorySlot(heap, degamma_req, depth_c) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, depth_c) &&
	          ImageHeapTestAccess::DirectorySlot(heap, degamma_req, unorm_d) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_d) &&
	          ImageHeapTestAccess::DirectorySlot(heap, degamma_req, srgb_b) !=
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, srgb_b),
	      "profile dedup: skip_degamma shares non-sRGB slots and separates the sRGB slot");

	Check(heap.Acquire(depth_req, depth_view), "profile dedup: acquire depth_compare view");
	Check(ImageHeapTestAccess::Occupied(heap) == 7u,
	      "profile dedup: depth_compare only allocates 1 extra slot for the depth descriptor");
	Check(ImageHeapTestAccess::DirectorySlot(heap, depth_req, unorm_a) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a) &&
	          ImageHeapTestAccess::DirectorySlot(heap, depth_req, srgb_b) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, srgb_b) &&
	          ImageHeapTestAccess::DirectorySlot(heap, depth_req, unorm_d) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_d) &&
	          ImageHeapTestAccess::DirectorySlot(heap, depth_req, depth_c) !=
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, depth_c),
	      "profile dedup: depth_compare shares non-depth slots and separates the depth slot");

	Check(heap.Acquire(both_req, both_view), "profile dedup: acquire combined skip_degamma + depth_compare view");
	Check(ImageHeapTestAccess::Occupied(heap) == 7u,
	      "profile dedup: combined skip_degamma + depth_compare allocates zero extra slots");
	Check(ImageHeapTestAccess::DirectorySlot(heap, both_req, unorm_a) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a) &&
	          ImageHeapTestAccess::DirectorySlot(heap, both_req, srgb_b) ==
	              ImageHeapTestAccess::DirectorySlot(heap, degamma_req, srgb_b) &&
	          ImageHeapTestAccess::DirectorySlot(heap, both_req, depth_c) ==
	              ImageHeapTestAccess::DirectorySlot(heap, depth_req, depth_c) &&
	          ImageHeapTestAccess::DirectorySlot(heap, both_req, unorm_d) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_d),
	      "profile dedup: combined profile maps each format to its matching deduplicated slot");

	Check(heap.Acquire(array_req, array_view), "profile dedup: acquire Dim2DArray view");
	Check(ImageHeapTestAccess::Occupied(heap) == 11u &&
	          ImageHeapTestAccess::DirectorySlot(heap, array_req, unorm_a) !=
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a),
	      "profile dedup: Dim2DArray stays separated from Dim2D slots");

	IR::ImageHeapRequest list_unbounded {.base = list_addr, .size = 32u, .step = 32u, .count = 1u,
	                                     .root = &base_root, .table = false, .bounded = false};
	IR::ImageHeapRequest list_bounded = list_unbounded;
	list_bounded.bounded              = true;
	IR::ImageHeapRequest array_table_e {.base = array_table_addr, .size = 32u, .step = 32u, .count = 1u,
	                                    .root = &array_profile, .table = true};
	IR::ImageHeapRequest array_unbounded {.base = list_addr + 32u, .size = 32u, .step = 32u, .count = 1u,
	                                      .root = &array_root, .table = false, .bounded = false};
	IR::ImageHeapView unbounded_view, bounded_view, array_table_e_view, array_unbounded_view;
	Check(heap.Acquire(list_unbounded, unbounded_view), "profile dedup: acquire unbounded non-table view");
	Check(ImageHeapTestAccess::Occupied(heap) == 11u &&
	          ImageHeapTestAccess::DirectorySlot(heap, list_unbounded, unorm_a) ==
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a),
	      "profile dedup: unbounded non-table view shares slots with table view");
	Check(heap.Acquire(list_bounded, bounded_view), "profile dedup: acquire bounded non-table view");
	Check(ImageHeapTestAccess::Occupied(heap) == 11u &&
	          ImageHeapTestAccess::DirectorySlot(heap, list_bounded, unorm_a) ==
	              ImageHeapTestAccess::DirectorySlot(heap, list_unbounded, unorm_a),
	      "profile dedup: bounded and unbounded non-table views share key slots");
	Check(heap.Acquire(array_table_e, array_table_e_view), "profile dedup: acquire table Dim2DArray kColor2DArray view");
	Check(ImageHeapTestAccess::Occupied(heap) == 12u, "profile dedup: Dim2DArray kColor2DArray allocates 1 slot");
	Check(heap.Acquire(array_unbounded, array_unbounded_view),
	      "profile dedup: acquire non-table Dim2DArray view");
	Check(ImageHeapTestAccess::Occupied(heap) == 12u &&
	          ImageHeapTestAccess::DirectorySlot(heap, array_unbounded, array_e) ==
	              ImageHeapTestAccess::DirectorySlot(heap, array_table_e, array_e) &&
	          ImageHeapTestAccess::DirectorySlot(heap, array_unbounded, array_e) !=
	              ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a),
	      "profile dedup: non-table Dim2DArray shares slots with table Dim2DArray and stays separated from Dim2D");

	heap.Rebind(executor);
	auto&      textures        = renderer.GetTextureCache();
	const auto base_unorm_slot  = ImageHeapTestAccess::DirectorySlot(heap, base_req, unorm_a);
	const auto array_unorm_slot = ImageHeapTestAccess::DirectorySlot(heap, array_table_e, array_e);
	const auto base_unorm_id    = ImageHeapTestAccess::ElementImage(heap, base_unorm_slot);
	const auto array_unorm_id   = ImageHeapTestAccess::ElementImage(heap, array_unorm_slot);
	Check(base_unorm_id && array_unorm_id, "profile dedup: Rebind resolves both Dim2D and Dim2DArray slots");
	if (base_unorm_id) {
		vk::ImageView dim2d_view = nullptr;
		for (const auto& cached: textures.GetImage(base_unorm_id).views) {
			if (cached.info.type == vk::ImageViewType::e2D) dim2d_view = cached.view;
		}
		Check(static_cast<bool>(dim2d_view), "profile dedup: Dim2D view resolves a valid 2D VkImageView");
	}
	if (array_unorm_id) {
		vk::ImageView array_view_h = nullptr;
		for (const auto& cached: textures.GetImage(array_unorm_id).views) {
			if (cached.info.type == vk::ImageViewType::e2DArray) array_view_h = cached.view;
		}
		Check(static_cast<bool>(array_view_h), "profile dedup: Dim2DArray view resolves a valid 2DArray VkImageView");
	}
	const auto base_srgb_slot  = ImageHeapTestAccess::DirectorySlot(heap, base_req, srgb_b);
	const auto degam_srgb_slot = ImageHeapTestAccess::DirectorySlot(heap, degamma_req, srgb_b);
	const auto base_srgb_id    = ImageHeapTestAccess::ElementImage(heap, base_srgb_slot);
	const auto degam_srgb_id   = ImageHeapTestAccess::ElementImage(heap, degam_srgb_slot);
	Check(base_srgb_id && degam_srgb_id, "profile dedup: Rebind resolves both sRGB slots");
	if (base_srgb_id) {
		const auto& views = textures.GetImage(base_srgb_id).views;
		vk::ImageView srgb_view  = nullptr;
		vk::ImageView unorm_view = nullptr;
		for (const auto& cached: views) {
			if (cached.info.format == vk::Format::eR8G8B8A8Srgb) srgb_view = cached.view;
			if (cached.info.format == vk::Format::eR8G8B8A8Unorm) unorm_view = cached.view;
		}
		Check(srgb_view && unorm_view && srgb_view != unorm_view,
		      "profile dedup: sRGB and skip_degamma resolve distinct VkImageView handles");
	}
	const auto base_depth_slot = ImageHeapTestAccess::DirectorySlot(heap, base_req, depth_c);
	const auto cmp_depth_slot  = ImageHeapTestAccess::DirectorySlot(heap, depth_req, depth_c);
	const auto base_depth_id   = ImageHeapTestAccess::ElementImage(heap, base_depth_slot);
	const auto cmp_depth_id    = ImageHeapTestAccess::ElementImage(heap, cmp_depth_slot);
	Check(base_depth_id && cmp_depth_id && base_depth_id != cmp_depth_id,
	      "profile dedup: base depth descriptor and depth_compare resolve distinct images");
	if (base_depth_id && cmp_depth_id) {
		vk::ImageView color_view   = nullptr;
		vk::ImageView depth_view_h = nullptr;
		for (const auto& cached: textures.GetImage(base_depth_id).views) {
			if (cached.info.format == vk::Format::eR32Sfloat) color_view = cached.view;
		}
		for (const auto& cached: textures.GetImage(cmp_depth_id).views) {
			if (cached.info.format == vk::Format::eD32Sfloat) depth_view_h = cached.view;
		}
		Check(color_view && depth_view_h && color_view != depth_view_h,
		      "profile dedup: base and depth_compare resolve distinct VkImageView handles");
	}

	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "profile dedup: empty descriptor set layout");
		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto                    layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "profile dedup: pipeline layout");
		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
		return;
	}
	heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
	const auto check_slot_buffer = [&](const std::string& label, const IR::ImageHeapRequest& req,
	                                   std::span<const IR::DescriptorValue> items) {
		const auto* slots_buffer = ImageHeapTestAccess::ViewBuffer(heap, req);
		Check(slots_buffer != nullptr, label + ": view buffer exists");
		if (slots_buffer == nullptr) return;
		const auto slot_bytes = std::min<uint64_t>(req.size & ~uint64_t {3}, slots_buffer->Size());
		Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, slot_bytes);
		readback.CopyFrom(scheduler.Current(), *slots_buffer, 0, 0, slot_bytes);
		scheduler.Finish();
		std::vector<uint32_t> slots(slot_bytes / sizeof(uint32_t));
		std::memcpy(slots.data(), readback.Mapped().data(), slot_bytes);
		constexpr uint32_t Element = (1u << IR::ImageHeapKindShift) - 1u;
		for (size_t i = 0; i < items.size(); ++i) {
			const auto expected = ImageHeapTestAccess::DirectorySlot(heap, req, items[i]);
			const auto actual   = (i * 8u < slots.size()) ? (slots[i * 8u] & Element) : 0u;
			Check(expected != 0u && actual == expected, label + ": filled slot word matches directory",
			      static_cast<uint32_t>(i));
		}
	};
	check_slot_buffer("base", base_req, values);
	check_slot_buffer("degamma", degamma_req, values);
	check_slot_buffer("depth", depth_req, values);
	check_slot_buffer("both", both_req, values);
	check_slot_buffer("array", array_req, values);
	check_slot_buffer("list-unbounded", list_unbounded, std::span {values}.first(1));
	check_slot_buffer("list-bounded", list_bounded, std::span {values}.first(1));
	const std::array array_items {array_e};
	check_slot_buffer("array-table-e", array_table_e, array_items);
	check_slot_buffer("array-unbounded", array_unbounded, array_items);

	scheduler.Finish();
	graphics.device.destroyPipelineLayout(layout.value);
	renderer.UnmapMemory(address, bytes);
}

void CheckHeapDispatchBarriers(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, bytes);
	};
	constexpr size_t   Images     = 8;
	constexpr uint32_t Dispatches = 64;
	const auto         base       = (address + 0xffffu) & ~uint64_t {0xffffu};
	if (base + Images * 0x20000u > address + bytes) {
		Check(false, "dispatch barriers: the guest mapping holds the DCC images");
		finish(nullptr);
		return;
	}
	std::array<IR::DescriptorValue, Images> values {};
	std::array<uint8_t, 4096>               codes {};
	for (size_t i = 0; i < Images; ++i) {
		const auto data     = base + i * 0x20000u;
		const auto metadata = data + 0x10000u;
		values[i]           = HeapTexture(data);
		values[i].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		values[i].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		values[i].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
		Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
		buffers.InvalidateMemory(metadata, codes.size());
	}
	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dispatch barriers: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dispatch barriers: pipeline layout");
		finish(nullptr);
		return;
	}
	const auto dispatch = [&] {
		IR::ImageHeapView view;
		heap.BeginDraw();
		const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		return admitted;
	};
	Check(dispatch(), "dispatch barriers: the heap admits the DCC images a dispatch reads");
	std::array<ImageId, Images> images {};
	bool                        bound = true;
	for (size_t i = 0; i < Images; ++i) {
		images[i] = ImageHeapTestAccess::BoundImage(heap, values[i]);
		bound     = bound && static_cast<bool>(images[i]);
	}
	Check(bound, "dispatch barriers: every DCC image binds through the heap");
	if (!bound) {
		finish(layout.value);
		return;
	}
	const auto write = [&] {
		for (const auto id: images) {
			auto& image = textures.GetImage(id);
			image.MarkGpuModified();
			(void)image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
			                        vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
		}
	};
	const auto run = [&](uint32_t dispatches, uint64_t& barriers, uint64_t& resolves) {
		const auto barriers_before = CommandRecorder::RecordedBarriers();
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		bool       admitted        = true;
		for (uint32_t i = 0; i < dispatches; ++i) {
			write();
			admitted = dispatch() && admitted;
		}
		barriers = CommandRecorder::RecordedBarriers() - barriers_before;
		resolves = ImageHeapTestAccess::Resolves(heap) - resolves_before;
		return admitted;
	};
	uint64_t same_barriers = 0, same_resolves = 0;
	Check(run(Dispatches, same_barriers, same_resolves), "dispatch barriers: every dispatch of the frame keeps its heap view");
	std::array<uint8_t, 256> texels {};
	texels.fill(0x5a);
	Check(renderer.InvalidateMemoryForWrite(base, texels.size()), "dispatch barriers: the CPU write lands in mapped memory");
	Libs::LibKernel::Memory::WriteBacking(base, texels.data(), texels.size());
	const auto cpu_before = ImageHeapTestAccess::Resolves(heap);
	Check(dispatch(), "dispatch barriers: the dispatch after a CPU write keeps its heap view");
	const auto cpu_resolves = ImageHeapTestAccess::Resolves(heap) - cpu_before;
	Check(cpu_resolves == 1u, "dispatch barriers: a CPU write to a DCC image is resolved in the frame it lands in");
	heap.RunGarbageCollector();
	uint64_t next_barriers = 0, next_resolves = 0;
	Check(run(Dispatches, next_barriers, next_resolves), "dispatch barriers: every dispatch of the next frame keeps its heap view");
	std::printf("%s: %u dispatches writing %zu DCC heap images: %" PRIu64 " barriers and %" PRIu64
	            " resolutions in the frame that bound them, %" PRIu64 " barriers and %" PRIu64
	            " resolutions in the next frame, %" PRIu64 " left for the next frame, %" PRIu64
	            " resolutions after a CPU write\n",
	            g_name, Dispatches, Images, same_barriers, same_resolves, next_barriers, next_resolves,
	            ImageHeapTestAccess::Deferred(heap), cpu_resolves);
	Check(same_resolves == 0u, "dispatch barriers: a DCC image is not resolved again in the frame that resolved it");
	Check(next_resolves == Images, "dispatch barriers: each written DCC image is resolved again once in the next frame");
	Check(same_barriers <= Dispatches * 2u && next_barriers <= Dispatches * 2u + Images * 4u,
	      "dispatch barriers: the heap records a bounded number of barriers per dispatch, whatever the number of "
	      "written DCC images");
	bool kept = true;
	for (size_t i = 0; i < Images; ++i) kept = kept && ImageHeapTestAccess::BoundImage(heap, values[i]) == images[i];
	Check(kept, "dispatch barriers: the written DCC images keep their slots");
	finish(layout.value);
}

void CheckHeapMultiViewDcc(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	auto  renderer_owner = std::make_unique<RenderContext>(graphics);
	auto& renderer       = *renderer_owner;
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, bytes);
	};
	const auto base = (address + 0xffffu) & ~uint64_t {0xffffu};
	if (base + 0x20000u > address + bytes) {
		Check(false, "dcc multi-view: the guest mapping holds the aliased DCC views");
		finish(nullptr);
		return;
	}
	const auto                        data     = base;
	const auto                        metadata = base + 0x10000u;
	std::array<uint8_t, 4096>         codes {};
	codes.fill(0xc0);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	buffers.InvalidateMemory(metadata, codes.size());
	std::vector<IR::DescriptorValue> values(2);
	values[0] = HeapTexture(data);
	values[0].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
	values[0].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
	values[0].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	values[1]           = values[0];
	values[1].dwords[6] |= (1u << 22u);
	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dcc multi-view: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dcc multi-view: pipeline layout");
		finish(nullptr);
		return;
	}
	const auto dispatch = [&] {
		IR::ImageHeapView view;
		heap.BeginDraw();
		const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		return admitted;
	};
	Check(dispatch(), "dcc multi-view: the heap admits both aliased DCC views");
	const auto id0 = ImageHeapTestAccess::BoundImage(heap, values[0]);
	const auto id1 = ImageHeapTestAccess::BoundImage(heap, values[1]);
	Check(static_cast<bool>(id0) && id0 == id1, "dcc multi-view: alternating DccAlphaPos views share one cached image");
	if (!id0 || id0 != id1) {
		finish(layout.value);
		return;
	}
	auto& shared_image = textures.GetImage(id0);
	shared_image.MarkGpuModified();
	(void)shared_image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
	                               vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
	const auto resolve_ver_before   = shared_image.ContentVersion();
	const auto resolve_retry_before = ImageHeapTestAccess::RetryBarriers(heap);
	Check(dispatch(), "dcc multi-view: GPU-written aliased DCC views stay bound");
	Check(shared_image.ContentVersion() == resolve_ver_before,
	      "dcc multi-view: alternating DccAlphaPos views do not churn ContentVersion");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - resolve_retry_before == 1u,
	      "dcc multi-view: identical color clear across both views executes once, not once per view");
	Check(ImageHeapTestAccess::DccWatchedCount(heap) == 2u && ImageHeapTestAccess::DccActiveCount(heap) == 0u,
	      "dcc multi-view: both aliased views promote to m_dcc_watched without churning ContentVersion");
	const auto steady_checks_before        = ImageHeapTestAccess::DccChecks(heap);
	const auto steady_resolves_before      = ImageHeapTestAccess::Resolves(heap);
	const auto steady_retry_before         = ImageHeapTestAccess::RetryBarriers(heap);
	const auto steady_transit_before       = ImageHeapTestAccess::TransitBarriers(heap);
	const auto steady_watched_skips_before = ImageHeapTestAccess::DccWatchedSkips(heap);
	for (uint32_t i = 0; i < 8u; ++i) {
		Check(dispatch(), "dcc multi-view: steady rebinds keep both aliased DCC views");
	}
	Check(ImageHeapTestAccess::DccChecks(heap) - steady_checks_before == 0u,
	      "dcc multi-view: post-resolve stamps skip active checks across steady rebinds");
	Check(ImageHeapTestAccess::Resolves(heap) - steady_resolves_before == 0u,
	      "dcc multi-view: steady rebinds do not re-resolve aliased DCC views");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - steady_retry_before == 0u,
	      "dcc multi-view: steady rebinds emit zero retry clear barriers");
	Check(ImageHeapTestAccess::TransitBarriers(heap) - steady_transit_before == 0u,
	      "dcc multi-view: steady rebinds emit zero read-transition barriers");
	Check(ImageHeapTestAccess::DccWatchedSkips(heap) - steady_watched_skips_before == 8u,
	      "dcc multi-view: steady rebinds hit m_dcc_watched fast skip on every draw");
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	buffers.InvalidateMemory(metadata, codes.size());
	const auto same_ver_before           = shared_image.ContentVersion();
	const auto same_watched_scans_before = ImageHeapTestAccess::DccWatchedScans(heap);
	const auto same_resolves_before      = ImageHeapTestAccess::Resolves(heap);
	const auto same_retry_before         = ImageHeapTestAccess::RetryBarriers(heap);
	const auto same_transit_before       = ImageHeapTestAccess::TransitBarriers(heap);
	Check(dispatch(), "dcc multi-view: repeating the same clear keeps aliased DCC views bound");
	Check(ImageHeapTestAccess::DccWatchedScans(heap) - same_watched_scans_before == 1u,
	      "dcc multi-view: metadata invalidation wakes m_dcc_watched scan");
	Check(ImageHeapTestAccess::Resolves(heap) - same_resolves_before == 2u,
	      "dcc multi-view: metadata invalidation re-runs clear check on both views");
	Check(shared_image.ContentVersion() == same_ver_before,
	      "dcc multi-view: matching clear re-check preserves ContentVersion");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - same_retry_before == 0u,
	      "dcc multi-view: already-applied color clear emits zero retry barriers");
	Check(ImageHeapTestAccess::TransitBarriers(heap) - same_transit_before == 0u,
	      "dcc multi-view: skipped clear preserves read layout without transit barriers");
	const auto repromote_ver_before     = shared_image.ContentVersion();
	const auto repromote_retry_before   = ImageHeapTestAccess::RetryBarriers(heap);
	const auto repromote_transit_before = ImageHeapTestAccess::TransitBarriers(heap);
	Check(dispatch(), "dcc multi-view: demoted aliased DCC views re-promote after skipped clear");
	Check(shared_image.ContentVersion() == repromote_ver_before,
	      "dcc multi-view: re-promotion after skipped clear preserves ContentVersion");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - repromote_retry_before == 0u,
	      "dcc multi-view: re-promotion after skipped clear emits zero retry barriers");
	Check(ImageHeapTestAccess::TransitBarriers(heap) - repromote_transit_before == 0u,
	      "dcc multi-view: re-promotion after skipped clear emits zero transit barriers");
	Check(ImageHeapTestAccess::DccWatchedCount(heap) == 2u && ImageHeapTestAccess::DccActiveCount(heap) == 0u,
	      "dcc multi-view: both demoted views re-promote to m_dcc_watched");
	const auto after_skip_checks   = ImageHeapTestAccess::DccChecks(heap);
	const auto after_skip_resolves = ImageHeapTestAccess::Resolves(heap);
	const auto after_skip_retry    = ImageHeapTestAccess::RetryBarriers(heap);
	const auto after_skip_transit  = ImageHeapTestAccess::TransitBarriers(heap);
	Check(dispatch(), "dcc multi-view: steady dispatch after re-promotion keeps aliased DCC views");
	Check(ImageHeapTestAccess::DccChecks(heap) - after_skip_checks == 0u,
	      "dcc multi-view: steady dispatch after re-promotion emits zero active checks");
	Check(ImageHeapTestAccess::Resolves(heap) - after_skip_resolves == 0u,
	      "dcc multi-view: steady dispatch after re-promotion emits zero resolves");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - after_skip_retry == 0u,
	      "dcc multi-view: steady dispatch after re-promotion emits zero retry barriers");
	Check(ImageHeapTestAccess::TransitBarriers(heap) - after_skip_transit == 0u,
	      "dcc multi-view: steady dispatch after re-promotion emits zero transit barriers");
	codes.fill(0x80);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	buffers.InvalidateMemory(metadata, codes.size());
	const auto conflict_ver_before   = shared_image.ContentVersion();
	const auto conflict_retry_before = ImageHeapTestAccess::RetryBarriers(heap);
	Check(dispatch(), "dcc multi-view: conflicting clear keeps aliased DCC views bound");
	Check(shared_image.ContentVersion() > conflict_ver_before,
	      "dcc multi-view: conflicting clear updates ContentVersion");
	Check(ImageHeapTestAccess::RetryBarriers(heap) > conflict_retry_before,
	      "dcc multi-view: conflicting clear executes new clear barrier");
	finish(layout.value);
}

void CheckHeapDccAliasedAndNarrowScans(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	{
		auto  renderer_owner = std::make_unique<RenderContext>(graphics);
		auto& renderer       = *renderer_owner;
		renderer.MapMemory(address, bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		auto&      textures = renderer.GetTextureCache();
		auto&      buffers  = renderer.GetBufferCache();
		const auto finish   = [&](vk::PipelineLayout layout) {
			scheduler.Finish();
			if (layout) graphics.device.destroyPipelineLayout(layout);
			renderer.UnmapMemory(address, bytes);
		};
		const auto base = (address + 0xffffu) & ~uint64_t {0xffffu};
		if (base + 0x40000u > address + bytes) {
			Check(false, "dcc aliased stamp: guest mapping holds aliased DCC test layout");
			finish(nullptr);
			return;
		}
		const auto                data     = base;
		const auto                metadata = base + 0x10000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
		buffers.InvalidateMemory(metadata, codes.size());
		std::vector<IR::DescriptorValue> values(1);
		values[0] = HeapTexture(data);
		values[0].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		values[0].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		values[0].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
		IR::ImageResource root;
		root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const auto empty = graphics.device.createDescriptorSetLayout({});
		if (empty.result != vk::Result::eSuccess) {
			Check(false, "dcc aliased stamp: empty descriptor set layout");
			finish(nullptr);
			return;
		}
		const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
		const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
		graphics.device.destroyDescriptorSetLayout(empty.value);
		if (layout.result != vk::Result::eSuccess) {
			Check(false, "dcc aliased stamp: pipeline layout");
			finish(nullptr);
			return;
		}
		auto alias_desc     = HeapTexture(data);
		alias_desc.dwords[1] = static_cast<uint32_t>((data >> 40u) & 0xffu) |
		                       (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | (3u << 30u);
		const auto alias_binding =
		    executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, alias_desc)), alias_desc);
		if (!alias_binding.image_id) {
			Check(false, "dcc aliased stamp: overlapping alias registers");
			finish(layout.value);
			return;
		}
		const auto dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc aliased stamp: admit aliased DCC texture");
		Check(ImageHeapTestAccess::DccActiveCount(heap) == 1u &&
		          ImageHeapTestAccess::DccSettledCount(heap) == 0u &&
		          ImageHeapTestAccess::DccWatchedCount(heap) == 0u,
		      "dcc aliased stamp: aliased DCC texture stays in m_dcc_active");
		Check(dispatch(), "dcc aliased stamp: second dispatch resolves and stamps aliased entry");
		Check(dispatch(), "dcc aliased stamp: warm-up dispatch confirms steady state");
		const auto steady_checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto steady_resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 6u; ++i) {
			Check(dispatch(), "dcc aliased stamp: steady dispatch keeps aliased entry");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == steady_checks_before,
		      "dcc aliased stamp: stamped aliased entry skips active checks across steady dispatches");
		Check(ImageHeapTestAccess::Resolves(heap) == steady_resolves_before,
		      "dcc aliased stamp: stamped aliased entry skips resolves across steady dispatches");

		const auto unrelated_page = base + 0x30000u;
		buffers.InvalidateMemory(unrelated_page, 0x1000u);
		Check(dispatch(), "dcc aliased stamp: unrelated same-region CPU write keeps aliased entry");
		Check(ImageHeapTestAccess::DccChecks(heap) == steady_checks_before,
		      "dcc aliased stamp: unrelated same-region CPU write does not invalidate stamp");
		Check(ImageHeapTestAccess::Resolves(heap) == steady_resolves_before,
		      "dcc aliased stamp: unrelated same-region CPU write does not re-resolve entry");

		auto& alias_image = textures.GetImage(alias_binding.image_id);
		alias_image.MarkGpuModified();
		(void)alias_image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
		                              vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
		const auto inv_checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto inv_resolves_before = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc aliased stamp: alias write triggers re-check");
		Check(ImageHeapTestAccess::DccChecks(heap) == inv_checks_before + 1u,
		      "dcc aliased stamp: alias write invalidates aliased DCC stamp once");
		Check(ImageHeapTestAccess::Resolves(heap) == inv_resolves_before + 1u,
		      "dcc aliased stamp: alias write re-resolves aliased DCC entry once");
		Check(dispatch(), "dcc aliased stamp: settle post-write dispatch");
		const auto resteady_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto resteady_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch() && ImageHeapTestAccess::DccChecks(heap) == resteady_checks &&
		          ImageHeapTestAccess::Resolves(heap) == resteady_resolves,
		      "dcc aliased stamp: restamps cleanly after alias write");

		for (uint32_t extra = 1u; extra <= 32u; ++extra) {
			auto extra_desc = HeapTexture(data + uint64_t {extra % 8u} * 0x100u);
			extra_desc.dwords[2] = 7u + (extra << 14u);
			const auto extra_bind = executor.ResolveTexture(
			    IR::ImageHeapResource(root, IR::ImageHeapKind(root, extra_desc)), extra_desc);
			Check(static_cast<bool>(extra_bind.image_id), "dcc aliased stamp: register extra overlapping alias");
		}
		Check(dispatch(), "dcc aliased stamp: overflow alias check");
		const auto overflow_checks_before = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc aliased stamp: overflow alias fallback dispatches safely");
		Check(ImageHeapTestAccess::DccChecks(heap) > overflow_checks_before,
		      "dcc aliased stamp: exceeding max tracked aliases falls back without stamping");
		finish(layout.value);
	}

	{
		auto  renderer_owner = std::make_unique<RenderContext>(graphics);
		auto& renderer       = *renderer_owner;
		renderer.MapMemory(address, bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&      heap     = renderer.GetImageHeap();
		auto&      executor = renderer.GetRenderExecutor();
		auto&      textures = renderer.GetTextureCache();
		auto&      buffers  = renderer.GetBufferCache();
		const auto finish   = [&](vk::PipelineLayout layout) {
			scheduler.Finish();
			if (layout) graphics.device.destroyPipelineLayout(layout);
			renderer.UnmapMemory(address, bytes);
		};
		constexpr size_t WatchedCount = 8;
		constexpr size_t SettledCount = 8;
		constexpr size_t TotalImages  = WatchedCount + SettledCount;
		const auto       base         = (address + 0xffffu) & ~uint64_t {0xffffu};
		if (base + TotalImages * 0x20000u > address + bytes) {
			Check(false, "dcc narrow scan: guest mapping holds all test images");
			finish(nullptr);
			return;
		}
		std::vector<IR::DescriptorValue> values(TotalImages);
		std::array<uint8_t, 4096>        codes {};
		for (size_t i = 0; i < TotalImages; ++i) {
			codes.fill(i < WatchedCount ? uint8_t {0xc0u} : uint8_t {0xffu});
			const auto data     = base + i * 0x20000u;
			const auto metadata = data + 0x10000u;
			values[i]           = HeapTexture(data);
			values[i].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
			values[i].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
			values[i].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
			Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
			buffers.InvalidateMemory(metadata, codes.size());
		}
		IR::ImageResource root;
		root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const auto empty = graphics.device.createDescriptorSetLayout({});
		if (empty.result != vk::Result::eSuccess) {
			Check(false, "dcc narrow scan: empty descriptor set layout");
			finish(nullptr);
			return;
		}
		const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
		const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
		graphics.device.destroyDescriptorSetLayout(empty.value);
		if (layout.result != vk::Result::eSuccess) {
			Check(false, "dcc narrow scan: pipeline layout");
			finish(nullptr);
			return;
		}
		const auto dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc narrow scan: admit watched and settled DCC images");
		std::vector<ImageId> images(TotalImages);
		for (size_t i = 0; i < TotalImages; ++i) {
			images[i] = ImageHeapTestAccess::BoundImage(heap, values[i]);
			if (!images[i]) {
				Check(false, "dcc narrow scan: all DCC images bound");
				finish(layout.value);
				return;
			}
		}
		for (size_t i = 0; i < WatchedCount; ++i) {
			auto& image = textures.GetImage(images[i]);
			image.MarkGpuModified();
			(void)image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
			                        vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
		}
		Check(dispatch(), "dcc narrow scan: arm watched metadata watches");
		heap.RunGarbageCollector();
		Check(dispatch(), "dcc narrow scan: promote watched and settled DCC entries");
		Check(ImageHeapTestAccess::DccWatchedCount(heap) == WatchedCount &&
		          ImageHeapTestAccess::DccSettledCount(heap) == SettledCount &&
		          ImageHeapTestAccess::DccActiveCount(heap) == 0u,
		      "dcc narrow scan: expected initial watched/settled split");

		heap.RunGarbageCollector();
		auto& dirty_watched = textures.GetImage(images[0]);
		dirty_watched.ContentChanged();
		const auto w_scans_before  = ImageHeapTestAccess::DccWatchedScans(heap);
		const auto s_skips_before  = ImageHeapTestAccess::DccSettledSkips(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc narrow scan: dispatch after dirtying one watched image");
		Check(ImageHeapTestAccess::DccWatchedScans(heap) == w_scans_before + 1u,
		      "dcc narrow scan: dirtying one watched image triggers watched scan");
		Check(ImageHeapTestAccess::DccSettledSkips(heap) == s_skips_before + 1u,
		      "dcc narrow scan: dirtying watched image keeps settled skip intact");
		Check(ImageHeapTestAccess::Resolves(heap) == resolves_before + 1u,
		      "dcc narrow scan: narrow watched scan retries only the 1 modified image");
		Check(ImageHeapTestAccess::DccWatchedCount(heap) == WatchedCount - 1u &&
		          ImageHeapTestAccess::DccActiveCount(heap) == 1u,
		      "dcc narrow scan: untouched watched images stay in m_dcc_watched");

		heap.RunGarbageCollector();
		Check(dispatch(), "dcc narrow scan: dirty watched image re-promotes");
		Check(ImageHeapTestAccess::DccWatchedCount(heap) == WatchedCount,
		      "dcc narrow scan: watched count restores to full");

		const auto s_meta = base + WatchedCount * 0x20000u + 0x10000u;
		codes.fill(0x80);
		Libs::LibKernel::Memory::WriteBacking(s_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(s_meta, codes.size());
		const auto s_scans_before   = ImageHeapTestAccess::DccSettledScans(heap);
		const auto w_skips_before   = ImageHeapTestAccess::DccWatchedSkips(heap);
		const auto s_resolves_after = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc narrow scan: dispatch after invalidating one settled metadata");
		Check(ImageHeapTestAccess::DccSettledScans(heap) == s_scans_before + 1u,
		      "dcc narrow scan: invalidating one settled image triggers settled scan");
		Check(ImageHeapTestAccess::DccWatchedSkips(heap) == w_skips_before + 1u,
		      "dcc narrow scan: invalidating settled image keeps watched skip intact");
		Check(ImageHeapTestAccess::Resolves(heap) == s_resolves_after + 1u,
		      "dcc narrow scan: narrow settled scan retries only the 1 invalidated image");
		Check(ImageHeapTestAccess::DccSettledCount(heap) == SettledCount - 1u,
		      "dcc narrow scan: untouched settled images remain in m_dcc_settled");
		finish(layout.value);
	}
}

void CheckHeapDccEpochFilters(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	const auto base      = (address + 0xfffffu) & ~uint64_t {0xfffffu};
	const auto gap       = base + 0x200000u;
	const auto gap_bytes = uint64_t {0x10000u};
	const auto right     = base + 0x400000u;
	if (right + 0x80000u > address + bytes) {
		Check(false, "dcc epoch filters: guest mapping holds the split DCC test layout");
		return;
	}
	auto          renderer_owner = std::make_unique<RenderContext>(graphics);
	auto&         renderer       = *renderer_owner;
	const auto    left_bytes     = gap - address;
	const auto    right_bytes = address + bytes - right;
	renderer.MapMemory(address, left_bytes);
	renderer.MapMemory(right, right_bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, left_bytes);
		renderer.UnmapMemory(right, right_bytes);
	};

	const std::array<std::pair<uint64_t, uint8_t>, 4> specs {{
	    {base, 0xc0u},
	    {right, 0xc0u},
	    {base + 0x20000u, 0xffu},
	    {right + 0x20000u, 0xffu},
	}};
	std::vector<IR::DescriptorValue> values(specs.size());
	std::array<uint8_t, 4096>        codes {};
	for (size_t i = 0; i < specs.size(); ++i) {
		const auto data     = specs[i].first;
		const auto metadata = data + 0x10000u;
		values[i]           = HeapTexture(data);
		values[i].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		values[i].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		values[i].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
		codes.fill(specs[i].second);
		Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
		buffers.InvalidateMemory(metadata, codes.size());
	}
	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dcc epoch filters: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dcc epoch filters: pipeline layout");
		finish(nullptr);
		return;
	}
	const auto dispatch = [&] {
		IR::ImageHeapView view;
		heap.BeginDraw();
		const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		return admitted;
	};
	Check(dispatch(), "dcc epoch filters: the heap admits the split DCC images");
	for (size_t i = 0; i < 2u; ++i) {
		const auto id = ImageHeapTestAccess::BoundImage(heap, values[i]);
		if (!id) {
			Check(false, "dcc epoch filters: watched DCC image bound");
			finish(layout.value);
			return;
		}
		auto& image = textures.GetImage(id);
		image.MarkGpuModified();
		(void)image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
		                        vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
	}
	Check(dispatch(), "dcc epoch filters: GPU-written DCC images arm metadata watch");
	heap.RunGarbageCollector();
	Check(dispatch(), "dcc epoch filters: remaining DCC images finish promoting");
	Check(ImageHeapTestAccess::DccSettledCount(heap) == 2u && ImageHeapTestAccess::DccWatchedCount(heap) == 2u &&
	          ImageHeapTestAccess::DccActiveCount(heap) == 0u,
	      "dcc epoch filters: settled and watched DCC images promote cleanly");

	const auto settled_scans_0 = ImageHeapTestAccess::DccSettledScans(heap);
	const auto settled_skips_0 = ImageHeapTestAccess::DccSettledSkips(heap);
	const auto watched_scans_0 = ImageHeapTestAccess::DccWatchedScans(heap);
	const auto watched_skips_0 = ImageHeapTestAccess::DccWatchedSkips(heap);
	renderer.MapMemory(gap, gap_bytes);
	renderer.UnmapMemory(gap, gap_bytes);
	Check(dispatch(), "dcc epoch filters: gap unmap keeps DCC images bound");
	Check(ImageHeapTestAccess::DccSettledScans(heap) == settled_scans_0 &&
	          ImageHeapTestAccess::DccSettledSkips(heap) == settled_skips_0 + 1u,
	      "dcc epoch filters: non-overlapping gap unmap skips settled DCC scan");
	Check(ImageHeapTestAccess::DccWatchedScans(heap) == watched_scans_0 &&
	          ImageHeapTestAccess::DccWatchedSkips(heap) == watched_skips_0 + 1u,
	      "dcc epoch filters: non-overlapping gap unmap skips watched DCC scan");

	const auto settled_scans_1 = ImageHeapTestAccess::DccSettledScans(heap);
	const auto settled_skips_1 = ImageHeapTestAccess::DccSettledSkips(heap);
	const auto watched_scans_1 = ImageHeapTestAccess::DccWatchedScans(heap);
	const auto watched_skips_1 = ImageHeapTestAccess::DccWatchedSkips(heap);
	void*      extra           = nullptr;
	if (sceKernelMapFlexibleMemory(&extra, 0x10000u, 3, 0) != 0 || extra == nullptr) {
		Check(false, "dcc epoch filters: map unrelated flexible backing");
		finish(layout.value);
		return;
	}
	Check(sceKernelMunmap(reinterpret_cast<uint64_t>(extra), 0x10000u) == 0,
	      "dcc epoch filters: unmap unrelated flexible backing");
	Check(dispatch(), "dcc epoch filters: unrelated backing epoch change keeps DCC images bound");
	Check(ImageHeapTestAccess::DccSettledScans(heap) == settled_scans_1 &&
	          ImageHeapTestAccess::DccSettledSkips(heap) == settled_skips_1 + 1u,
	      "dcc epoch filters: unrelated backing change skips settled DCC scan");
	Check(ImageHeapTestAccess::DccWatchedScans(heap) == watched_scans_1 &&
	          ImageHeapTestAccess::DccWatchedSkips(heap) == watched_skips_1 + 1u,
	      "dcc epoch filters: unrelated backing change skips watched DCC scan");

	const auto watched_scans_2 = ImageHeapTestAccess::DccWatchedScans(heap);
	renderer.UnmapMemory(base, 0x20000u);
	renderer.MapMemory(base, 0x20000u);
	Check(dispatch(), "dcc epoch filters: overlapping unmap dispatch succeeds");
	Check(ImageHeapTestAccess::DccWatchedScans(heap) == watched_scans_2 + 1u,
	      "dcc epoch filters: overlapping unmap triggers watched DCC scan");

	finish(layout.value);
}

void CheckHeapDccSubviewCoverage(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	auto  renderer_owner = std::make_unique<RenderContext>(graphics);
	auto& renderer       = *renderer_owner;
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, bytes);
	};
	const auto base = (address + 0xffffu) & ~uint64_t {0xffffu};
	if (base + 0x48000u > address + bytes) {
		Check(false, "dcc subview: the guest mapping holds the multi-slice DCC image");
		finish(nullptr);
		return;
	}
	const auto set_dcc = [](IR::DescriptorValue& value, uint64_t metadata) {
		value.dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		value.dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	};
	const auto data             = base;
	const auto metadata         = base + 0x20000u;
	const auto settled_metadata = base + 0x28000u;
	const auto other_metadata   = base + 0x30000u;
	const auto merge_metadata   = base + 0x38000u;
	const auto rev_metadata     = base + 0x40000u;
	std::array<uint8_t, 8192>  codes {};
	std::array<uint8_t, 12288> settled_codes {};
	codes.fill(0xc0);
	settled_codes.fill(0xff);
	for (const auto meta_addr: {metadata, other_metadata, merge_metadata, rev_metadata}) {
		Libs::LibKernel::Memory::WriteBacking(meta_addr, codes.data(), codes.size());
		buffers.InvalidateMemory(meta_addr, codes.size());
	}
	Libs::LibKernel::Memory::WriteBacking(settled_metadata, settled_codes.data(), settled_codes.size());
	buffers.InvalidateMemory(settled_metadata, settled_codes.size());
	auto full_val = DedupTexture(data, Prospero::BufferFormat::k8_8_8_8UNorm, Prospero::TileMode::kRenderTarget,
	                             Prospero::ImageType::kColor2DArray);
	full_val.dwords[4] = 1u;
	set_dcc(full_val, metadata);

	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dcc subview: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dcc subview: pipeline layout");
		finish(nullptr);
		return;
	}
	std::vector<IR::DescriptorValue> values {full_val};
	const auto                       dispatch = [&] {
		IR::ImageHeapView view;
		heap.BeginDraw();
		const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		return admitted;
	};
	Check(dispatch(), "dcc subview: the heap admits the 2-layer DCC array");
	const auto id0 = ImageHeapTestAccess::BoundImage(heap, full_val);
	Check(static_cast<bool>(id0), "dcc subview: the 2-layer DCC array binds");
	if (!id0) {
		finish(layout.value);
		return;
	}
	auto&      shared_image = textures.GetImage(id0);
	const auto slice_stride =
	    shared_image.info.tiled_slice_stride != 0 ? shared_image.info.tiled_slice_stride : shared_image.info.data.size / 2u;
	const auto meta_size  = shared_image.info.metadata.range.size;
	const auto meta_slice = meta_size / 2u;
	Check(meta_slice != 0u && meta_size == 2u * meta_slice &&
	          shared_image.info.metadata.range == GuestRange {metadata, meta_size} &&
	          shared_image.color_metadata_base == metadata,
	      "dcc subview: the initial 2-layer image records the full metadata range and base");

	auto sub_slice0      = full_val;
	sub_slice0.dwords[4] = 0u;
	auto sub_slice1      = DedupTexture(data + slice_stride, Prospero::BufferFormat::k8_8_8_8UNorm,
	                                    Prospero::TileMode::kRenderTarget, Prospero::ImageType::kColor2DArray);
	sub_slice1.dwords[4] = 0u;
	set_dcc(sub_slice1, metadata + meta_slice);

	shared_image.MarkGpuModified();
	(void)shared_image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
	                               vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
	values = {full_val, sub_slice0, sub_slice1};
	Check(dispatch(), "dcc subview: the heap admits the full view alongside 1-slice sub-views");
	Check(ImageHeapTestAccess::BoundImage(heap, full_val) == id0 &&
	          ImageHeapTestAccess::BoundImage(heap, sub_slice0) == id0 &&
	          ImageHeapTestAccess::BoundImage(heap, sub_slice1) == id0,
	      "dcc subview: all sub-views resolve onto the shared 2-layer image");
	const auto steady_ver     = shared_image.ContentVersion();
	const auto retry_before   = ImageHeapTestAccess::RetryBarriers(heap);
	const auto transit_before = ImageHeapTestAccess::TransitBarriers(heap);
	for (uint32_t i = 0; i < 8u; ++i) {
		Check(dispatch(), "dcc subview: steady rebinds keep all views bound");
	}
	Check(shared_image.info.metadata.range == GuestRange {metadata, meta_size},
	      "dcc subview: 1-slice sub-views do not shrink the cached image metadata range");
	Check(shared_image.ContentVersion() == steady_ver,
	      "dcc subview: 1-slice sub-views preserve ContentVersion across steady rebinds");
	Check(ImageHeapTestAccess::RetryBarriers(heap) - retry_before == 0u,
	      "dcc subview: steady rebinds across sub-views emit zero retry clear barriers");
	Check(ImageHeapTestAccess::TransitBarriers(heap) - transit_before == 0u,
	      "dcc subview: steady rebinds across sub-views emit zero read-transition barriers");

	auto sampled_res           = root;
	sampled_res.resource_class = IR::ImageResourceClass::Sampled;
	sampled_res.numeric_class  = Prospero::TextureNumericClass::Float;
	sampled_res.read           = true;
	const auto full_tex        = executor.ResolveTexture(sampled_res, full_val, true);
	const auto sub0_tex        = executor.ResolveTexture(sampled_res, sub_slice0, true);
	const auto sub1_tex        = executor.ResolveTexture(sampled_res, sub_slice1, true);
	Check(full_tex.image_id == id0 && sub0_tex.image_id == id0 && sub1_tex.image_id == id0,
	      "dcc subview: ResolveTexture maps full and slice sub-views to the same image");
	Check(shared_image.ContentVersion() == steady_ver,
	      "dcc subview: direct ResolveTexture calls across sub-views preserve ContentVersion");
	const auto serial    = shared_image.serial;
	const auto sub1_view = TextureCache::ComputeColorClearView(sub1_tex.desc, 0u);
	Check(textures.ColorClearApplied(id0, full_tex.desc, nullptr, nullptr, nullptr, &serial) &&
	          textures.ColorClearApplied(id0, sub0_tex.desc, nullptr, nullptr, nullptr, &serial) &&
	          textures.ColorClearApplied(id0, sub1_tex.desc, nullptr, nullptr, &sub1_view, &serial),
	      "dcc subview: ColorClearApplied accepts full and slice sub-views under the covering range");
	Check(CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base, sub0_tex.desc.info) &&
	          CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base, sub1_tex.desc.info),
	      "dcc subview: CoversColorMetadataSurface proves both slice metadata ranges");

	Check(!CoversColorMetadataSurface(shared_image.info, std::nullopt, sub1_tex.desc.info),
	      "dcc subview: covering bytes alone do not prove a subresource mapping");
	auto swapped_sub0                   = sub0_tex.desc.info;
	swapped_sub0.metadata.range.address = metadata + meta_slice;
	auto swapped_sub1                   = sub1_tex.desc.info;
	swapped_sub1.metadata.range.address = metadata;
	Check(!CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base, swapped_sub0) &&
	          !CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base, swapped_sub1),
	      "dcc subview: swapped slice metadata addresses inside covering range are rejected");

	auto settled_full = full_val;
	set_dcc(settled_full, settled_metadata + meta_slice);
	auto settled_sub0 = sub_slice0;
	set_dcc(settled_sub0, settled_metadata);
	const auto settled_full_tex = executor.ResolveTexture(sampled_res, settled_full, true);
	Check(settled_full_tex.image_id == id0 &&
	          shared_image.info.metadata.range == GuestRange {settled_metadata + meta_slice, meta_size} &&
	          shared_image.color_metadata_base == settled_metadata + meta_slice &&
	          textures.IsSampledImageCurrent(id0, settled_full_tex.desc, true),
	      "dcc subview: settled full view sets base at settled_metadata + meta_slice");
	const auto settled_ver = shared_image.ContentVersion();
	(void)executor.ResolveTexture(sampled_res, settled_sub0, true);
	Check(shared_image.info.metadata.range == GuestRange {settled_metadata, meta_slice} &&
	          shared_image.color_metadata_base == settled_metadata &&
	          shared_image.ContentVersion() > settled_ver &&
	          !textures.IsSampledImageCurrent(id0, settled_full_tex.desc, true) &&
	          !CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base,
	                                      settled_full_tex.desc.info),
	      "dcc subview: mismatched layer-0 metadata base does not union and invalidates prior settled full view");

	auto valid_settled_full = full_val;
	set_dcc(valid_settled_full, settled_metadata);
	auto valid_settled_sub1 = sub_slice1;
	set_dcc(valid_settled_sub1, settled_metadata + meta_slice);
	const auto valid_settled_full_tex = executor.ResolveTexture(sampled_res, valid_settled_full, true);
	const auto valid_settled_ver      = shared_image.ContentVersion();
	(void)executor.ResolveTexture(sampled_res, settled_sub0, true);
	(void)executor.ResolveTexture(sampled_res, valid_settled_sub1, true);
	Check(valid_settled_full_tex.image_id == id0 &&
	          shared_image.info.metadata.range == GuestRange {settled_metadata, meta_size} &&
	          shared_image.color_metadata_base == settled_metadata &&
	          shared_image.ContentVersion() == valid_settled_ver &&
	          textures.IsSampledImageCurrent(id0, valid_settled_full_tex.desc, true),
	      "dcc subview: matching layer-0 metadata base preserves settled full coverage");

	auto disjoint_val = full_val;
	set_dcc(disjoint_val, other_metadata);
	const auto disjoint_tex = executor.ResolveTexture(sampled_res, disjoint_val, true);
	Check(disjoint_tex.image_id == id0 && shared_image.ContentVersion() > valid_settled_ver &&
	          shared_image.info.metadata.range == GuestRange {other_metadata, meta_size} &&
	          shared_image.color_metadata_base == other_metadata,
	      "dcc subview: a disjoint metadata address updates image metadata, base, and ContentVersion");

	auto merge_sub0 = sub_slice0;
	set_dcc(merge_sub0, merge_metadata);
	auto merge_sub1 = sub_slice1;
	set_dcc(merge_sub1, merge_metadata + meta_slice);
	auto merge_full = full_val;
	set_dcc(merge_full, merge_metadata);
	(void)executor.ResolveTexture(sampled_res, merge_sub0, true);
	Check(shared_image.info.metadata.range == GuestRange {merge_metadata, meta_slice} &&
	          shared_image.color_metadata_base == merge_metadata,
	      "dcc subview: resolving a disjoint 1-slice sub-view switches to that slice");
	(void)executor.ResolveTexture(sampled_res, merge_sub1, true);
	Check(shared_image.info.metadata.range == GuestRange {merge_metadata, meta_size} &&
	          shared_image.color_metadata_base == merge_metadata,
	      "dcc subview: adjacent slice sub-views widen metadata to cover both slices");
	const auto merged_ver     = shared_image.ContentVersion();
	const auto merge_full_tex = executor.ResolveTexture(sampled_res, merge_full, true);
	Check(shared_image.ContentVersion() == merged_ver &&
	          shared_image.info.metadata.range == GuestRange {merge_metadata, meta_size} &&
	          CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base,
	                                     merge_full_tex.desc.info),
	      "dcc subview: subsequent full-view resolution reuses merged metadata without ContentVersion churn");

	auto rev_sub1 = sub_slice1;
	set_dcc(rev_sub1, rev_metadata + meta_slice);
	auto rev_sub0 = sub_slice0;
	set_dcc(rev_sub0, rev_metadata);
	auto rev_full = full_val;
	set_dcc(rev_full, rev_metadata);
	(void)executor.ResolveTexture(sampled_res, rev_sub1, true);
	Check(shared_image.info.metadata.range == GuestRange {rev_metadata + meta_slice, meta_slice} &&
	          shared_image.color_metadata_base == rev_metadata,
	      "dcc subview: reverse-order slice-1 sub-view records canonical layer-0 metadata base");
	(void)executor.ResolveTexture(sampled_res, rev_sub0, true);
	Check(shared_image.info.metadata.range == GuestRange {rev_metadata, meta_size} &&
	          shared_image.color_metadata_base == rev_metadata,
	      "dcc subview: reverse-order adjacent slice-0 widens metadata to full covering range");
	const auto rev_ver      = shared_image.ContentVersion();
	const auto rev_full_tex = executor.ResolveTexture(sampled_res, rev_full, true);
	Check(shared_image.ContentVersion() == rev_ver &&
	          shared_image.info.metadata.range == GuestRange {rev_metadata, meta_size} &&
	          CoversColorMetadataSurface(shared_image.info, shared_image.color_metadata_base,
	                                     rev_full_tex.desc.info),
	      "dcc subview: reverse-order full-view resolution reuses merged metadata without ContentVersion churn");
	finish(layout.value);
}

[[gnu::noinline]] void CheckHeapDccActiveStamping(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	const auto base      = (address + 0xfffffu) & ~uint64_t {0xfffffu};
	const auto gap       = base + 0x200000u;
	const auto gap_bytes = uint64_t {0x10000u};
	const auto right     = base + 0x400000u;
	if (right + 0x100000u > address + bytes) {
		Check(false, "dcc active stamping: guest mapping holds all test layouts");
		return;
	}
	auto renderer   = std::make_unique<RenderContext>(graphics);
	const auto left_bytes  = gap - address;
	const auto right_bytes = address + bytes - right;
	renderer->MapMemory(address, left_bytes);
	renderer->MapMemory(right, right_bytes);
	auto processor = std::make_unique<CommandProcessor>(*renderer, 0);
	processor->Reset();
	auto& scheduler = renderer->GetCommandScheduler();
	scheduler.Begin(processor->GetCtx(), processor->GetUcfg(), processor->GetShCtx());
	auto&      heap     = renderer->GetImageHeap();
	auto&      executor = renderer->GetRenderExecutor();
	auto&      textures = renderer->GetTextureCache();
	auto&      buffers  = renderer->GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer->UnmapMemory(address, left_bytes);
		renderer->UnmapMemory(right, right_bytes);
	};
	const auto set_dcc = [](IR::DescriptorValue& value, uint64_t metadata) {
		value.dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		value.dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	};
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dcc active stamping: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dcc active stamping: pipeline layout");
		finish(nullptr);
		return;
	}

	{
		const auto                 sub_data      = base;
		const auto                 sub_meta      = base + 0x20000u;
		const auto                 disjoint_meta = base + 0x30000u;
		std::vector<uint8_t> codes(8192, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(sub_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(sub_meta, codes.size());
		Libs::LibKernel::Memory::WriteBacking(disjoint_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(disjoint_meta, codes.size());
		auto full_val      = DedupTexture(sub_data, Prospero::BufferFormat::k8_8_8_8UNorm,
		                                  Prospero::TileMode::kRenderTarget, Prospero::ImageType::kColor2DArray);
		full_val.dwords[4] = 1u;
		set_dcc(full_val, sub_meta);
		IR::ImageResource root;
		root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
		std::vector<IR::DescriptorValue> values {full_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit 2-layer DCC array");
		const auto id0 = ImageHeapTestAccess::BoundImage(heap, full_val);
		Check(static_cast<bool>(id0), "dcc active stamping: 2-layer DCC array binds");
		if (!id0) {
			finish(layout.value);
			return;
		}
		auto&      shared_image = textures.GetImage(id0);
		const auto slice_stride = shared_image.info.tiled_slice_stride != 0
		                              ? shared_image.info.tiled_slice_stride
		                              : shared_image.info.data.size / 2u;
		const auto meta_slice   = shared_image.info.metadata.range.size / 2u;
		auto       sub_slice0   = full_val;
		sub_slice0.dwords[4]    = 0u;
		auto sub_slice1         = DedupTexture(sub_data + slice_stride, Prospero::BufferFormat::k8_8_8_8UNorm,
		                                       Prospero::TileMode::kRenderTarget, Prospero::ImageType::kColor2DArray);
		sub_slice1.dwords[4]    = 0u;
		set_dcc(sub_slice1, sub_meta + meta_slice);
		shared_image.MarkGpuModified();
		(void)shared_image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
		                               vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
		values = {sub_slice0, sub_slice1};
		Check(dispatch(), "dcc active stamping: admit covering sub-views");
		Check(dispatch(), "dcc active stamping: stamp covering sub-views");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 6u; ++i) {
			Check(dispatch(), "dcc active stamping: steady covering sub-view dispatch");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before,
		      "dcc active stamping: covering sub-views skip active checks across steady dispatches");
		Check(ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc active stamping: covering sub-views skip resolves across steady dispatches");

		auto sampled_res           = root;
		sampled_res.resource_class = IR::ImageResourceClass::Sampled;
		sampled_res.numeric_class  = Prospero::TextureNumericClass::Float;
		sampled_res.read           = true;
		auto disjoint_val          = full_val;
		set_dcc(disjoint_val, disjoint_meta);
		(void)executor.ResolveTexture(sampled_res, disjoint_val, true);
		const auto inv_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto inv_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc active stamping: dispatch after disjoint metadata update");
		Check(ImageHeapTestAccess::DccChecks(heap) > inv_checks &&
		          ImageHeapTestAccess::Resolves(heap) > inv_resolves,
		      "dcc active stamping: disjoint metadata update invalidates sub-view stamp");
	}

	{
		const auto                aliased_data = base + 0x80000u;
		const auto                aliased_meta = base + 0x90000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(aliased_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(aliased_meta, codes.size());
		auto dcc_val      = HeapTexture(aliased_data);
		dcc_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_val, aliased_meta);
		IR::ImageResource root;
		root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit aliased target image");
		auto alias_desc     = HeapTexture(aliased_data);
		alias_desc.dwords[1] = static_cast<uint32_t>((aliased_data >> 40u) & 0xffu) |
		                       (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | (3u << 30u);
		const auto alias_bind =
		    executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, alias_desc)), alias_desc);
		Check(static_cast<bool>(alias_bind.image_id), "dcc active stamping: register alias after initial bind");
		Check(dispatch(), "dcc active stamping: resolve with stale pre-resolve image_epoch installs stamp");
		const auto post_resolve_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto post_resolve_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc active stamping: next dispatch reuses post-resolve stamp");
		Check(ImageHeapTestAccess::DccChecks(heap) == post_resolve_checks &&
		          ImageHeapTestAccess::Resolves(heap) == post_resolve_resolves,
		      "dcc active stamping: post-resolve aliased stamp holds without second check");

		auto unrelated_desc = HeapTexture(right);
		(void)executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, unrelated_desc)),
		                              unrelated_desc);
		renderer->MapMemory(gap, gap_bytes);
		renderer->UnmapMemory(gap, gap_bytes);
		void* extra = nullptr;
		if (sceKernelMapFlexibleMemory(&extra, 0x10000u, 3, 0) != 0 || extra == nullptr) {
			Check(false, "dcc active stamping: map unrelated flexible backing");
			finish(layout.value);
			return;
		}
		Check(sceKernelMunmap(reinterpret_cast<uint64_t>(extra), 0x10000u) == 0,
		      "dcc active stamping: unmap unrelated flexible backing");
		const auto epoch_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto epoch_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc active stamping: dispatch after unrelated image/mapping/backing epochs");
		Check(ImageHeapTestAccess::DccChecks(heap) == epoch_checks &&
		          ImageHeapTestAccess::Resolves(heap) == epoch_resolves,
		      "dcc active stamping: unrelated epochs do not invalidate aliased DCC stamp");

		auto& color_alias             = textures.GetImage(alias_bind.image_id);
		color_alias.binding.is_target = true;
		Check(dispatch(), "dcc active stamping: dispatch after color alias becomes target under same_backing");
		Check(ImageHeapTestAccess::DccChecks(heap) == epoch_checks &&
		          ImageHeapTestAccess::Resolves(heap) == epoch_resolves,
		      "dcc active stamping: same_backing color alias is_target toggle does not invalidate stamp");
		color_alias.binding.is_target = false;

		heap.RunGarbageCollector();
		Check(dispatch(), "dcc active stamping: dispatch across frame boundary with resolved aliased stamp");
		Check(ImageHeapTestAccess::DccChecks(heap) == epoch_checks &&
		          ImageHeapTestAccess::Resolves(heap) == epoch_resolves,
		      "dcc active stamping: resolved aliased DCC stamp persists across frame boundary");
	}

	{
		const auto                settled_data = base + 0x100000u;
		const auto                settled_meta = base + 0x110000u;
		std::vector<uint8_t> codes(4096, 0xff);
		Libs::LibKernel::Memory::WriteBacking(settled_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(settled_meta, codes.size());
		auto dcc_val = HeapTexture(settled_data);
		dcc_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_val, settled_meta);
		IR::ImageResource root;
		root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto alias_desc     = HeapTexture(settled_data);
		alias_desc.dwords[1] = static_cast<uint32_t>((settled_data >> 40u) & 0xffu) |
		                       (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | (3u << 30u);
		const auto alias_bind =
		    executor.ResolveTexture(IR::ImageHeapResource(root, IR::ImageHeapKind(root, alias_desc)), alias_desc);
		if (!alias_bind.image_id) {
			Check(false, "dcc active stamping: settled alias registers");
			finish(layout.value);
			return;
		}
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit settled aliased DCC image");
		const auto dcc_id = ImageHeapTestAccess::BoundImage(heap, dcc_val);
		if (!dcc_id) {
			Check(false, "dcc active stamping: settled aliased DCC image bound");
			finish(layout.value);
			return;
		}
		auto& dcc_image = textures.GetImage(dcc_id);
		dcc_image.MarkGpuModified();
		(void)dcc_image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eColorAttachmentWrite,
		                            vk::PipelineStageFlagBits2::eColorAttachmentOutput, std::nullopt);
		Check(dispatch(), "dcc active stamping: settle aliased 0xff DCC stamp");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 8u; ++i) {
			dcc_image.ContentChanged();
			Check(dispatch(), "dcc active stamping: settled aliased dispatch with ContentChanged");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc active stamping: settled aliased DCC stamp skips ContentVersion churn");

		std::ranges::fill(codes, uint8_t {0xc0});
		Libs::LibKernel::Memory::WriteBacking(settled_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(settled_meta, codes.size());
		const auto meta_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc active stamping: dispatch after settled metadata becomes 0xc0");
		Check(ImageHeapTestAccess::Resolves(heap) > meta_resolves,
		      "dcc active stamping: 0xc0 metadata write invalidates settled aliased stamp");

		Check(dispatch(), "dcc active stamping: restamp after 0xc0 transition");
		auto& alias_image = textures.GetImage(alias_bind.image_id);
		alias_image.ContentChanged();
		const auto alias_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc active stamping: dispatch after settled alias ContentChanged");
		Check(ImageHeapTestAccess::Resolves(heap) > alias_resolves,
		      "dcc active stamping: alias ContentChanged still invalidates settled aliased stamp");
	}

	{
		const auto                depth_data = right + 0x40000u;
		const auto                depth_meta = right + 0x50000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(depth_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(depth_meta, codes.size());
		auto dcc_val = HeapTexture(depth_data);
		dcc_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_val, depth_meta);
		IR::ImageResource root;
		root.dimension             = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto depth_res             = root;
		depth_res.resource_class   = IR::ImageResourceClass::Sampled;
		depth_res.numeric_class    = Prospero::TextureNumericClass::Float;
		depth_res.read             = true;
		depth_res.depth_compare    = true;
		const auto depth_desc      = DedupTexture(depth_data, Prospero::BufferFormat::k32Float, Prospero::TileMode::kDepth);
		const auto depth_bind      = executor.ResolveTexture(depth_res, depth_desc);
		if (!depth_bind.image_id) {
			Check(false, "dcc active stamping: overlapping depth alias registers");
			finish(layout.value);
			return;
		}
		auto& depth_image = textures.GetImage(depth_bind.image_id);
		Check(depth_image.info.IsDepth(), "dcc active stamping: overlapping depth alias is a depth image");
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit color DCC image with depth alias");
		Check(dispatch(), "dcc active stamping: stamp color DCC image with depth alias");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 4u; ++i) {
			Check(dispatch(), "dcc active stamping: steady dispatch with depth alias");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc active stamping: depth-aliased color DCC image skips steady checks");

		depth_image.ContentChanged();
		const auto content_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: dispatch after depth alias ContentChanged");
		Check(ImageHeapTestAccess::DccChecks(heap) > content_checks,
		      "dcc active stamping: depth alias ContentChanged invalidates stamp");
		const auto restamp_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: steady dispatch after depth alias restamp");
		Check(ImageHeapTestAccess::DccChecks(heap) == restamp_checks,
		      "dcc active stamping: depth-aliased stamp holds after restamp");

		depth_image.binding.is_target = true;
		const auto tgt_checks         = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: dispatch after depth alias becomes target");
		Check(ImageHeapTestAccess::DccChecks(heap) > tgt_checks,
		      "dcc active stamping: depth alias binding.is_target toggle invalidates stamp");
		depth_image.binding.is_target = false;
		Check(dispatch(), "dcc active stamping: restamp after depth alias target cleared");

		depth_image.pending_htile_clear.store(true, std::memory_order_release);
		Check(dispatch(), "dcc active stamping: dispatch with pending HTILE clear on depth alias");
		const auto htile_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: second dispatch with pending HTILE clear");
		Check(ImageHeapTestAccess::DccChecks(heap) > htile_checks,
		      "dcc active stamping: pending HTILE clear on depth alias prevents stamping");
		depth_image.pending_htile_clear.store(false, std::memory_order_release);
		Check(dispatch(), "dcc active stamping: dispatch after HTILE clear completes");
		const auto cleared_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: steady dispatch after HTILE clear");
		Check(ImageHeapTestAccess::DccChecks(heap) == cleared_checks,
		      "dcc active stamping: clearing pending HTILE clear restores stamping");
	}

	{
		const auto           unm_data = right + 0x80000u;
		const auto           unm_meta = right + 0x90000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(unm_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(unm_meta, codes.size());
		auto dcc_val = HeapTexture(unm_data);
		dcc_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_val, unm_meta);
		auto alias_val = HeapTexture(unm_data);
		alias_val.dwords[2] = 7u | (7u << 14u);
		alias_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(alias_val, gap);
		IR::ImageResource root;
		root.dimension           = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto alias_res           = root;
		alias_res.resource_class = IR::ImageResourceClass::Sampled;
		alias_res.numeric_class  = Prospero::TextureNumericClass::Float;
		alias_res.read           = true;
		const auto alias_bind    = executor.ResolveTexture(alias_res, alias_val);
		if (!alias_bind.image_id) {
			Check(false, "dcc active stamping: unmapped-metadata alias registers");
			finish(layout.value);
			return;
		}
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit DCC image with unmapped-metadata alias");
		Check(dispatch(), "dcc active stamping: stamp DCC image with unmapped-metadata alias");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 4u; ++i) {
			Check(dispatch(), "dcc active stamping: steady dispatch with unmapped-metadata alias");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc active stamping: unmapped-metadata alias skips steady checks");
		textures.GetImage(alias_bind.image_id).ContentChanged();
		const auto inv_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: dispatch after unmapped-metadata alias ContentChanged");
		Check(ImageHeapTestAccess::DccChecks(heap) > inv_checks,
		      "dcc active stamping: unmapped-metadata alias ContentChanged invalidates stamp");
	}

	{
		const auto           dual_data = base + 0x180000u;
		const auto           meta_a    = base + 0x190000u;
		const auto           meta_b    = base + 0x1a0000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(meta_a, codes.data(), codes.size());
		buffers.InvalidateMemory(meta_a, codes.size());
		Libs::LibKernel::Memory::WriteBacking(meta_b, codes.data(), codes.size());
		buffers.InvalidateMemory(meta_b, codes.size());
		auto val_a = HeapTexture(dual_data);
		val_a.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(val_a, meta_a);
		auto val_b = val_a;
		set_dcc(val_b, meta_b);
		auto alias_val      = HeapTexture(dual_data);
		alias_val.dwords[2] = 7u | (7u << 14u);
		alias_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		IR::ImageResource root;
		root.dimension           = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto alias_res           = root;
		alias_res.resource_class = IR::ImageResourceClass::Sampled;
		alias_res.numeric_class  = Prospero::TextureNumericClass::Float;
		alias_res.read           = true;
		const auto alias_bind    = executor.ResolveTexture(alias_res, alias_val);
		if (!alias_bind.image_id) {
			Check(false, "dcc multi-meta: alias registers");
			finish(layout.value);
			return;
		}
		std::vector<IR::DescriptorValue> values {val_a, val_b};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc multi-meta: admit dual DCC metadata views");
		const auto id_a = ImageHeapTestAccess::BoundImage(heap, val_a);
		const auto id_b = ImageHeapTestAccess::BoundImage(heap, val_b);
		Check(static_cast<bool>(id_a) && id_a == id_b, "dcc multi-meta: both views share one image");
		if (!id_a || id_a != id_b) {
			finish(layout.value);
			return;
		}
		Check(dispatch(), "dcc multi-meta: stabilize dual DCC metadata views");
		Check(dispatch(), "dcc multi-meta: stamp dual DCC metadata views");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		const auto ver_before      = textures.GetImage(id_a).ContentVersion();
		for (uint32_t i = 0; i < 6u; ++i) {
			Check(dispatch(), "dcc multi-meta: steady dispatch with dual DCC metadata");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before &&
		          textures.GetImage(id_a).ContentVersion() == ver_before,
		      "dcc multi-meta: dual disjoint DCC metadata skips steady checks without ContentVersion churn");
		std::vector<uint8_t> dirty(4096, 0x00);
		Libs::LibKernel::Memory::WriteBacking(meta_a, dirty.data(), dirty.size());
		buffers.InvalidateMemory(meta_a, dirty.size());
		const auto inv_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto inv_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc multi-meta: dispatch after modifying meta_a");
		Check(ImageHeapTestAccess::DccChecks(heap) > inv_checks &&
		          ImageHeapTestAccess::Resolves(heap) > inv_resolves,
		      "dcc multi-meta: modifying meta_a invalidates stamp");
	}

	{
		const auto           mip_data      = right;
		const auto           mip_meta_full = right + 0x20000u;
		const auto           mip_meta_1    = right + 0x30000u;
		std::vector<uint8_t> codes(16384, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(mip_meta_full, codes.data(), codes.size());
		buffers.InvalidateMemory(mip_meta_full, codes.size());
		Libs::LibKernel::Memory::WriteBacking(mip_meta_1, codes.data(), codes.size());
		buffers.InvalidateMemory(mip_meta_1, codes.size());
		auto full_val      = HeapTexture(mip_data);
		full_val.dwords[2] = 63u | (63u << 14u);
		full_val.dwords[3] = 0xfacu | (static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u) |
		                     (2u << 16u) | (9u << 28u);
		set_dcc(full_val, mip_meta_full);
		auto mip1_val      = HeapTexture(mip_data);
		mip1_val.dwords[2] = 63u | (63u << 14u);
		mip1_val.dwords[3] = 0xfacu | (static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u) |
		                     (9u << 28u);
		set_dcc(mip1_val, mip_meta_1);
		auto alias_val      = HeapTexture(mip_data);
		alias_val.dwords[2] = 7u | (7u << 14u);
		alias_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		IR::ImageResource root;
		root.dimension           = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto alias_res           = root;
		alias_res.resource_class = IR::ImageResourceClass::Sampled;
		alias_res.numeric_class  = Prospero::TextureNumericClass::Float;
		alias_res.read           = true;
		const auto alias_bind    = executor.ResolveTexture(alias_res, alias_val);
		if (!alias_bind.image_id) {
			Check(false, "dcc multi-meta exact: alias registers");
			finish(layout.value);
			return;
		}
		std::vector<IR::DescriptorValue> values {full_val, mip1_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc multi-meta exact: admit 3-mip and 1-mip DCC views");
		const auto id_full = ImageHeapTestAccess::BoundImage(heap, full_val);
		const auto id_mip1 = ImageHeapTestAccess::BoundImage(heap, mip1_val);
		Check(static_cast<bool>(id_full) && id_full == id_mip1,
		      "dcc multi-meta exact: 3-mip and 1-mip views share one image");
		if (!id_full || id_full != id_mip1) {
			finish(layout.value);
			return;
		}
		Check(dispatch(), "dcc multi-meta exact: stabilize 3-mip and 1-mip views");
		Check(dispatch(), "dcc multi-meta exact: stamp 3-mip and 1-mip views");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		const auto ver_before      = textures.GetImage(id_full).ContentVersion();
		for (uint32_t i = 0; i < 6u; ++i) {
			Check(dispatch(), "dcc multi-meta exact: steady dispatch with 3-mip and 1-mip views");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before &&
		          textures.GetImage(id_full).ContentVersion() == ver_before,
		      "dcc multi-meta exact: 1-mip exact view skips steady checks without ContentVersion churn");
		std::vector<uint8_t> dirty(4096, 0x00);
		Libs::LibKernel::Memory::WriteBacking(mip_meta_1, dirty.data(), dirty.size());
		buffers.InvalidateMemory(mip_meta_1, dirty.size());
		const auto inv_checks   = ImageHeapTestAccess::DccChecks(heap);
		const auto inv_resolves = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch(), "dcc multi-meta exact: dispatch after modifying mip_meta_1");
		Check(ImageHeapTestAccess::DccChecks(heap) > inv_checks &&
		          ImageHeapTestAccess::Resolves(heap) > inv_resolves,
		      "dcc multi-meta exact: modifying mip_meta_1 invalidates stamp");
	}

	{
		const auto           st_depth_data = base + 0x1c0000u;
		const auto           st_data       = base + 0x1d0000u;
		const auto           st_meta       = base + 0x1e0000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(st_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(st_meta, codes.size());
		auto dcc_val = HeapTexture(st_data);
		dcc_val.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_val, st_meta);
		IR::ImageResource root;
		root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		TextureCache::ImageDesc depth_desc {};
		depth_desc.type                      = TextureCache::BindingType::DepthTarget;
		depth_desc.info.data                 = {st_depth_data, 0x10000u};
		depth_desc.info.stencil              = {st_data, 0x10000u};
		depth_desc.info.pixel_format         = vk::Format::eD32SfloatS8Uint;
		depth_desc.info.guest_format         = Prospero::BufferFormat::k32Float;
		depth_desc.info.type                 = Prospero::ImageType::kColor2D;
		depth_desc.info.extent               = vk::Extent3D {16u, 16u, 1u};
		depth_desc.info.resources            = {1u, 1u};
		depth_desc.info.tile_mode            = Prospero::TileMode::kDepth;
		depth_desc.info.bytes_per_block      = 4u;
		depth_desc.info.pitch                = 64u;
		depth_desc.info.UpdateSize();
		depth_desc.info.stencil              = {st_data, 0x10000u};
		depth_desc.view_info.format          = vk::Format::eD32SfloatS8Uint;
		depth_desc.view_info.type            = vk::ImageViewType::e2D;
		depth_desc.view_info.aspect          = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
		depth_desc.view_info.usage           = vk::ImageUsageFlagBits::eDepthStencilAttachment;
		const auto depth_id                  = textures.FindImage(depth_desc, true);
		ImageId    stencil_id {};
		const auto depth_view = depth_id
		                            ? textures.FindDepthTarget(depth_id, depth_desc, &stencil_id, {1.0f, 0u})
		                            : vk::ImageView {};
		if (!depth_id || !depth_view || !stencil_id) {
			Check(false, "dcc stencil alias: depth+stencil target registers");
			finish(layout.value);
			return;
		}
		auto& stencil_image = textures.GetImage(stencil_id);
		auto& depth_image   = textures.GetImage(depth_id);
		Check(stencil_image.depth_id == depth_id && stencil_image.registered,
		      "dcc stencil alias: stencil plane links to parent depth image");
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc stencil alias: admit color DCC image overlapping stencil plane");
		Check(dispatch(), "dcc stencil alias: stamp color DCC image overlapping stencil plane");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 4u; ++i) {
			Check(dispatch(), "dcc stencil alias: steady dispatch with stencil-plane alias");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc stencil alias: stencil-plane alias skips steady checks");
		depth_image.ContentChanged();
		const auto inv_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc stencil alias: dispatch after parent depth ContentChanged");
		Check(ImageHeapTestAccess::DccChecks(heap) > inv_checks,
		      "dcc stencil alias: parent depth ContentChanged invalidates stamp");
	}

	{
		const auto           data_a = right + 0xc0000u;
		const auto           meta_a = right + 0xd0000u;
		const auto           data_b = right + 0xe0000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(meta_a, codes.data(), codes.size());
		buffers.InvalidateMemory(meta_a, codes.size());
		auto dcc_a = HeapTexture(data_a);
		dcc_a.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		set_dcc(dcc_a, meta_a);
		auto alias_a      = HeapTexture(data_a);
		alias_a.dwords[2] = 7u | (7u << 14u);
		alias_a.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		IR::ImageResource root;
		root.dimension           = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		auto alias_res           = root;
		alias_res.resource_class = IR::ImageResourceClass::Sampled;
		alias_res.numeric_class  = Prospero::TextureNumericClass::Float;
		alias_res.read           = true;
		const auto alias_bind    = executor.ResolveTexture(alias_res, alias_a);
		if (!alias_bind.image_id) {
			Check(false, "dcc dormant skip: alias registers");
			finish(layout.value);
			return;
		}
		auto                             plain_b = HeapTexture(data_b);
		std::vector<IR::DescriptorValue> values_a {dcc_a};
		std::vector<IR::DescriptorValue> values_b {plain_b};
		const auto                       dispatch_list = [&](std::vector<IR::DescriptorValue>& vals) {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &vals, .root = &root, .values = vals}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch_list(values_a), "dcc dormant skip: admit list A");
		Check(dispatch_list(values_a), "dcc dormant skip: stamp list A");
		textures.GetImage(alias_bind.image_id).ContentChanged();
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		Check(dispatch_list(values_b), "dcc dormant skip: dispatch unrelated list B");
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc dormant skip: dormant aliased DCC entry is skipped during unrelated dispatch");
		Check(dispatch_list(values_a), "dcc dormant skip: dispatch list A again after alias change");
		Check(ImageHeapTestAccess::DccChecks(heap) > checks_before &&
		          ImageHeapTestAccess::Resolves(heap) > resolves_before,
		      "dcc dormant skip: aliased DCC entry is re-checked and resolved when list A becomes active");
	}

	{
		const auto           depth_data = right + 0x100000u;
		const auto           depth_meta = right + 0x110000u;
		std::vector<uint8_t> codes(4096, 0xc0);
		Libs::LibKernel::Memory::WriteBacking(depth_meta, codes.data(), codes.size());
		buffers.InvalidateMemory(depth_meta, codes.size());
		auto dcc_val = DedupTexture(depth_data, Prospero::BufferFormat::k32Float, Prospero::TileMode::kRenderTarget);
		set_dcc(dcc_val, depth_meta);
		IR::ImageResource root;
		root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		root.resource_class = IR::ImageResourceClass::Sampled;
		root.numeric_class  = Prospero::TextureNumericClass::Float;
		root.read           = true;
		root.depth_compare  = true;
		std::vector<IR::DescriptorValue> values {dcc_val};
		const auto                       dispatch = [&] {
			IR::ImageHeapView view;
			heap.BeginDraw();
			const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
			heap.Rebind(executor);
			heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
			return admitted;
		};
		Check(dispatch(), "dcc active stamping: admit depth-format DCC image");
		const auto depth_id = ImageHeapTestAccess::BoundImage(heap, dcc_val);
		if (!depth_id) {
			Check(false, "dcc active stamping: depth-format DCC image binds");
			finish(layout.value);
			return;
		}
		auto& depth_image = textures.GetImage(depth_id);
		Check(depth_image.info.IsDepth() && !depth_image.depth_id && !depth_image.info.HasStencil(),
		      "dcc active stamping: depth-format DCC target is a plain depth image");
		Check(dispatch(), "dcc active stamping: stamp depth-format DCC image");
		const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
		const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
		for (uint32_t i = 0; i < 4u; ++i) {
			Check(dispatch(), "dcc active stamping: steady dispatch with depth-format DCC image");
		}
		Check(ImageHeapTestAccess::DccChecks(heap) == checks_before &&
		          ImageHeapTestAccess::Resolves(heap) == resolves_before,
		      "dcc active stamping: depth-format DCC image skips steady checks and resolves");

		depth_image.ContentChanged();
		const auto content_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: dispatch after depth-format DCC ContentChanged");
		Check(ImageHeapTestAccess::DccChecks(heap) > content_checks,
		      "dcc active stamping: depth-format DCC ContentChanged invalidates stamp");
		const auto restamp_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: steady dispatch after depth-format DCC restamp");
		Check(ImageHeapTestAccess::DccChecks(heap) == restamp_checks,
		      "dcc active stamping: depth-format DCC stamp holds after restamp");

		depth_image.binding.is_target = true;
		const auto tgt_checks         = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: dispatch after depth-format DCC becomes target");
		Check(ImageHeapTestAccess::DccChecks(heap) > tgt_checks,
		      "dcc active stamping: depth-format DCC binding.is_target toggle invalidates stamp");
		depth_image.binding.is_target = false;
		Check(dispatch(), "dcc active stamping: restamp after depth-format DCC target cleared");

		depth_image.pending_htile_clear.store(true, std::memory_order_release);
		Check(dispatch(), "dcc active stamping: dispatch with pending HTILE clear on depth-format DCC");
		const auto htile_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: second dispatch with pending HTILE clear on depth-format DCC");
		Check(ImageHeapTestAccess::DccChecks(heap) > htile_checks,
		      "dcc active stamping: pending HTILE clear prevents stamping depth-format DCC");
		depth_image.pending_htile_clear.store(false, std::memory_order_release);
		Check(dispatch(), "dcc active stamping: dispatch after depth-format DCC HTILE clear completes");
		const auto cleared_checks = ImageHeapTestAccess::DccChecks(heap);
		Check(dispatch(), "dcc active stamping: steady dispatch after depth-format DCC HTILE clear");
		Check(ImageHeapTestAccess::DccChecks(heap) == cleared_checks,
		      "dcc active stamping: clearing pending HTILE clear restores depth-format DCC stamping");
	}

	finish(layout.value);
}

void CheckHeapDccEpoch(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	{
		auto  renderer_owner = std::make_unique<RenderContext>(graphics);
		auto& renderer       = *renderer_owner;
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, bytes);
	};
	constexpr size_t   Images  = 348;
	constexpr uint32_t Rebinds = 256;
	const auto         base    = (address + 0xffffu) & ~uint64_t {0xffffu};
	if (base + Images * 0x20000u > address + bytes) {
		Check(false, "dcc epoch: the guest mapping holds the DCC images");
		finish(nullptr);
		return;
	}
	std::vector<IR::DescriptorValue> values(Images);
	std::array<uint8_t, 4096>        codes {};
	for (size_t i = 0; i < Images; ++i) {
		const auto data     = base + i * 0x20000u;
		const auto metadata = data + 0x10000u;
		values[i]           = HeapTexture(data);
		values[i].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		values[i].dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
		values[i].dwords[7] = static_cast<uint32_t>(metadata >> 16u);
		Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
		buffers.InvalidateMemory(metadata, codes.size());
	}
	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "dcc epoch: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "dcc epoch: pipeline layout");
		finish(nullptr);
		return;
	}
	uint64_t   rebind_ns = 0;
	const auto dispatch  = [&] {
		IR::ImageHeapView view;
		heap.BeginDraw();
		const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
		const auto start    = std::chrono::steady_clock::now();
		heap.Rebind(executor);
		rebind_ns += static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		return admitted;
	};
	Check(dispatch(), "dcc epoch: the heap admits the DCC images a dispatch reads");
	std::vector<ImageId> images(Images);
	bool                 bound = true;
	for (size_t i = 0; i < Images; ++i) {
		images[i] = ImageHeapTestAccess::BoundImage(heap, values[i]);
		bound     = bound && static_cast<bool>(images[i]);
	}
	Check(bound, "dcc epoch: every DCC image binds through the heap");
	if (!bound) {
		finish(layout.value);
		return;
	}
	for (const auto id: images) {
		auto& image = textures.GetImage(id);
		image.MarkGpuModified();
		(void)image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite,
		                        vk::PipelineStageFlagBits2::eComputeShader, std::nullopt);
	}
	const auto checks_written = ImageHeapTestAccess::DccChecks(heap);
	Check(dispatch(), "dcc epoch: the dispatch after the GPU writes keeps its heap view");
	const auto written_checks = ImageHeapTestAccess::DccChecks(heap) - checks_written;
	Check(ImageHeapTestAccess::ActiveDcc(heap) == Images, "dcc epoch: the written DCC images stay active discoveries");
	const auto checks_before   = ImageHeapTestAccess::DccChecks(heap);
	const auto resolves_before = ImageHeapTestAccess::Resolves(heap);
	rebind_ns                  = 0;
	bool admitted              = true;
	for (uint32_t i = 0; i < Rebinds; ++i) admitted = dispatch() && admitted;
	const auto steady_ns       = rebind_ns;
	const auto steady_checks   = ImageHeapTestAccess::DccChecks(heap) - checks_before;
	const auto steady_resolves = ImageHeapTestAccess::Resolves(heap) - resolves_before;
	Check(admitted, "dcc epoch: every rebind keeps its heap view");
	std::array<uint8_t, 256> texels {};
	texels.fill(0x5a);
	Check(renderer.InvalidateMemoryForWrite(base, texels.size()), "dcc epoch: the CPU write lands in mapped memory");
	Libs::LibKernel::Memory::WriteBacking(base, texels.data(), texels.size());
	const auto cpu_before = ImageHeapTestAccess::Resolves(heap);
	Check(dispatch(), "dcc epoch: the dispatch after a CPU write keeps its heap view");
	const auto cpu_resolves = ImageHeapTestAccess::Resolves(heap) - cpu_before;
	const auto post_cpu_checks_before   = ImageHeapTestAccess::DccChecks(heap);
	const auto post_cpu_resolves_before = ImageHeapTestAccess::Resolves(heap);
	Check(dispatch(), "dcc epoch: repeated dispatch after a CPU-write resolve keeps its heap view");
	const auto post_cpu_checks   = ImageHeapTestAccess::DccChecks(heap) - post_cpu_checks_before;
	const auto post_cpu_resolves = ImageHeapTestAccess::Resolves(heap) - post_cpu_resolves_before;
	heap.RunGarbageCollector();
	const auto next_before = ImageHeapTestAccess::Resolves(heap);
	Check(dispatch(), "dcc epoch: the first dispatch of the next frame keeps its heap view");
	const auto next_resolves = ImageHeapTestAccess::Resolves(heap) - next_before;
	std::printf("%s: %zu active DCC heap images, %u rebinds: %.2f us of CPU per rebind, %" PRIu64
	            " DCC re-checks and %" PRIu64 " resolutions in total; %" PRIu64
	            " re-checks after the GPU writes, %" PRIu64 " resolutions after a CPU write, %" PRIu64
	            " in the next frame\n",
	            g_name, Images, Rebinds, static_cast<double>(steady_ns) / Rebinds / 1000.0, steady_checks,
	            steady_resolves, written_checks, cpu_resolves, next_resolves);
	Check(written_checks == Images, "dcc epoch: GPU writes to the DCC images re-check each of them once");
	Check(steady_checks == 0u, "dcc epoch: repeated rebinds with unchanged DCC entries re-check none of them");
	Check(steady_resolves == 0u, "dcc epoch: repeated rebinds with unchanged DCC entries resolve none of them");
	Check(cpu_resolves == 1u, "dcc epoch: a CPU write to a DCC image is resolved before the image is read");
	Check(post_cpu_checks == 0u,
	      "dcc epoch: a resolved DCC entry refreshes its active stamp without re-checking");
	Check(post_cpu_resolves == 0u,
	      "dcc epoch: a resolved DCC entry refreshes its active stamp without re-resolving");
	Check(next_resolves == Images - 1u,
	      "dcc epoch: each DCC image still written by the GPU is resolved again once in the next frame");
	bool kept = true;
	for (size_t i = 0; i < Images; ++i) kept = kept && ImageHeapTestAccess::BoundImage(heap, values[i]) == images[i];
	Check(kept, "dcc epoch: the DCC images keep their slots");
	finish(layout.value);
	}
	CheckHeapMultiViewDcc(graphics, address, bytes);
	CheckHeapDccEpochFilters(graphics, address, bytes);
	CheckHeapDccAliasedAndNarrowScans(graphics, address, bytes);
	CheckHeapDccSubviewCoverage(graphics, address, bytes);
}

void CheckHeapSlotBarriers(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	auto&      buffers  = renderer.GetBufferCache();
	const auto finish   = [&](vk::PipelineLayout layout) {
		scheduler.Finish();
		if (layout) graphics.device.destroyPipelineLayout(layout);
		renderer.UnmapMemory(address, bytes);
	};
	constexpr size_t Slots = 256;
	const auto       base  = (address + 0xffffu) & ~uint64_t {0xffffu};
	if (base + Slots * 0x20000u > address + bytes) {
		Check(false, "slot barriers: the guest mapping holds the textures");
		finish(nullptr);
		return;
	}
	std::vector<IR::DescriptorValue> values(Slots);
	std::vector<uint8_t>             texels(0x10000u);
	for (size_t i = 0; i < Slots; ++i) {
		const auto data = base + i * 0x20000u;
		values[i]       = HeapTexture(data);
		if (i % 2u == 1u) values[i].dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
		std::fill(texels.begin(), texels.end(), static_cast<uint8_t>(i + 1u));
		Libs::LibKernel::Memory::WriteBacking(data, texels.data(), texels.size());
		buffers.InvalidateMemory(data, texels.size());
	}
	IR::ImageResource root;
	root.dimension   = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto empty = graphics.device.createDescriptorSetLayout({});
	if (empty.result != vk::Result::eSuccess) {
		Check(false, "slot barriers: empty descriptor set layout");
		finish(nullptr);
		return;
	}
	const vk::DescriptorSetLayout sets[] {empty.value, graphics.image_heap_layout};
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 2u, .pSetLayouts = sets});
	graphics.device.destroyDescriptorSetLayout(empty.value);
	if (layout.result != vk::Result::eSuccess) {
		Check(false, "slot barriers: pipeline layout");
		finish(nullptr);
		return;
	}
	IR::ImageHeapView view;
	heap.BeginDraw();
	const bool admitted = heap.AcquireList({.owner = &values, .root = &root, .values = values}, view);
	Check(admitted, "slot barriers: the heap admits the new textures of a tick");
	const auto pending_before = ImageHeapTestAccess::Pending(heap);
	const auto barriers_start = CommandRecorder::RecordedBarriers();
	const auto start          = std::chrono::steady_clock::now();
	heap.Rebind(executor);
	const auto rebind_ns = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
	const auto rebind_barriers = CommandRecorder::RecordedBarriers() - barriers_start;
	heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
	const auto tick_barriers = CommandRecorder::RecordedBarriers() - barriers_start;
	size_t     bound         = 0;
	size_t     uploaded      = 0;
	for (size_t i = 0; i < Slots; ++i) {
		const auto id = ImageHeapTestAccess::BoundImage(heap, values[i]);
		if (!id) continue;
		++bound;
		const auto& image = textures.GetImage(id);
		uploaded += image.uploads != 0u && !image.IsCpuDirty() && !image.IsBufferModified();
	}
	std::printf("%s: %zu new slots (%zu pending, %zu tiled) in one tick: %" PRIu64 " barriers in the rebind, %" PRIu64
	            " in the tick, %.1f us of CPU in the rebind, %zu bound, %zu uploaded\n",
	            g_name, Slots, pending_before, Slots / 2u, rebind_barriers, tick_barriers,
	            static_cast<double>(rebind_ns) / 1000.0, bound, uploaded);
	Check(bound == Slots, "slot barriers: every new texture binds through the heap");
	Check(uploaded == Slots, "slot barriers: every new texture holds its guest texels");
	Check(rebind_barriers <= 4u, "slot barriers: the new slots of a tick share one barrier batch");

	const auto pinned_id = ImageHeapTestAccess::BoundImage(heap, values[0]);
	Check(static_cast<bool>(pinned_id), "slot barriers: first slot has a bound image");
	if (pinned_id) {
		auto& pinned_image = textures.GetImage(pinned_id);
		const auto shader_read = vk::AccessFlagBits2::eShaderRead;
		pinned_image.binding.is_target = true;
		pinned_image.Transit(pinned_image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
		                     std::nullopt, scheduler.Current().Handle());
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		bool layout_only_consumed = false;
		{
			std::scoped_lock lock {Image::heap_mutex};
			layout_only_consumed = Image::heap_changes.empty();
		}
		Check(layout_only_consumed,
		      "slot barriers: Commit consumes handled layout-only heap change without leaving rebind work");
		Check(!pinned_image.Settled(pinned_image.ReadLayout(), shader_read),
		      "slot barriers: Commit leaves a bound target in its current layout");
		pinned_image.binding.is_target = false;
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		Check(pinned_image.Settled(pinned_image.ReadLayout(), shader_read),
		      "slot barriers: deferred layout change reaches shader-read state after unbinding");

		pinned_image.LayoutChanged(true, true);
		pinned_image.LayoutChanged(true, false);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
		bool state_change_kept = false;
		{
			std::scoped_lock lock {Image::heap_mutex};
			state_change_kept = !Image::heap_changes.empty();
		}
		Check(state_change_kept,
		      "slot barriers: Commit retains non-layout-only heap change for subsequent Rebind");
		heap.Rebind(executor);
		heap.Commit(scheduler.Current(), vk::PipelineBindPoint::eCompute, layout.value);
	}

	finish(layout.value);
}

void CheckHeapGlobalTable(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&              heap        = renderer.GetImageHeap();
	auto&              buffers     = renderer.GetBufferCache();
	constexpr uint32_t Entries     = 131072u;
	constexpr uint64_t TableBytes  = uint64_t {Entries} * 32u;
	const auto         table       = (address + TableBytes - 1u) & ~(TableBytes - 1u);
	if (table + TableBytes > address + bytes) {
		Check(false, "global table: the guest mapping holds the table");
		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
		return;
	}
	if (ImageHeapTestAccess::TableLimit(heap) < Entries + 1u) {
		std::printf("%s: a heap of %u slots cannot hold a table of %u textures on this device\n", g_name,
		            heap.Capacity(), Entries);
		Check(heap.Capacity() < ImageHeapSlots::HeapCapacity, "global table: only a device that limits the heap skips the table");
		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
		return;
	}
	std::vector<uint32_t> words(size_t {Entries} * 8u);
	for (uint32_t i = 0; i < Entries; ++i) {
		const auto value = DedupTexture((uint64_t {1} << 36u) + (uint64_t {i} << 16u), Prospero::BufferFormat::k8_8_8_8UNorm);
		std::memcpy(&words[size_t {i} * 8u], value.dwords.data(), sizeof(value.dwords));
	}
	Libs::LibKernel::Memory::WriteBacking(table, words.data(), TableBytes);
	buffers.InvalidateMemory(table, TableBytes);
	IR::ImageResource base_root;
	base_root.dimension          = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	base_root.mip_mode           = IR::ImageMipMode::None;
	base_root.sample_access_only = true;
	auto access_root                   = base_root;
	access_root.sample_access_only     = false;
	access_root.unfiltered_access_only = true;
	auto depth_root          = base_root;
	depth_root.depth_compare = true;
	auto mip_root     = base_root;
	mip_root.mip_mode = IR::ImageMipMode::Dynamic;
	const std::array<std::pair<const char*, IR::ImageResource>, 5> profiles {{
	    {"sampled", IR::ImageTableHeapProfile(base_root, false)},
	    {"unfiltered", IR::ImageTableHeapProfile(access_root, false)},
	    {"sRGB without degamma", IR::ImageTableHeapProfile(base_root, true)},
	    {"depth compare", IR::ImageTableHeapProfile(depth_root, false)},
	    {"dynamic mips", IR::ImageTableHeapProfile(mip_root, false)},
	}};
	const auto occupied = ImageHeapTestAccess::Occupied(heap);
	for (const auto& [name, profile]: profiles) {
		IR::ImageHeapView view;
		heap.BeginDraw();
		Check(heap.Acquire({.base = table, .size = TableBytes, .step = 32u, .count = Entries, .root = &profile, .table = true},
		                   view),
		      std::string("global table: the heap admits a table of 131072 textures read as ") + name);
		Check(view.slot_count == TableBytes / 4u && ImageHeapTestAccess::Occupied(heap) == occupied + Entries,
		      std::string("global table: the table read as ") + name + " shares the slots of the first one");
	}
	std::printf("%s: %u textures in one table take %zu of %u slots under %zu shader profiles\n", g_name, Entries,
	            ImageHeapTestAccess::Occupied(heap) - occupied, heap.Capacity(), profiles.size());
	Check(ImageHeapTestAccess::Declines(heap) == 0u, "global table: no heap view is refused");
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

enum class HeapCase { DispatchBarriers, GlobalTable, DccEpoch, DccActiveStamping, SlotBarriers };

int HeapCost(HeapCase which) {
	constexpr std::array<const char*, 5> Names {"kyty_shim_image_heap_dispatch_barriers", "kyty_shim_image_heap_global_table",
	                                            "kyty_shim_image_heap_dcc_epoch",
	                                            "kyty_shim_image_heap_dcc_active_stamping", "kyty_shim_image_heap_slot_barriers"};
	g_name = Names[static_cast<size_t>(which)];
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	void*              guest = nullptr;
	const uint64_t     bytes = which == HeapCase::GlobalTable      ? 0x1000000u
	                           : which == HeapCase::DispatchBarriers ? 0x400000u
	                                                                 : 0x3000000u;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the heap tables and textures");
		return Finish();
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	if (ClassifyGuestMapping(address, bytes) == GuestMappingSpace::CpuOnly) {
		if (sceKernelMunmap(address, bytes) != 0) {
			Check(false, "release the CPU-only guest allocation");
			return Finish();
		}
		std::fprintf(stderr, "%s: guest allocation at %p lies outside the GPU address ranges\n", g_name, guest);
		return 77;
	}
	switch (which) {
		case HeapCase::DispatchBarriers: CheckHeapDispatchBarriers(gpu.graphics, address, bytes); break;
		case HeapCase::GlobalTable: CheckHeapGlobalTable(gpu.graphics, address, bytes); break;
		case HeapCase::DccEpoch: CheckHeapDccEpoch(gpu.graphics, address, bytes); break;
		case HeapCase::DccActiveStamping: CheckHeapDccActiveStamping(gpu.graphics, address, bytes); break;
		case HeapCase::SlotBarriers: CheckHeapSlotBarriers(gpu.graphics, address, bytes); break;
	}
	Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	return Finish();
}

void CheckWatchedDccClearing(GraphicContext& graphics, uint64_t address, uint64_t bytes);

int HeapReplay(bool discovery, bool verify = false) {
	g_name = discovery ? "kyty_shim_image_heap_discovery" : "kyty_shim_image_heap_exhaustion";
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	void* guest = nullptr;
	constexpr uint64_t bytes = 0x100000u;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the descriptor table and textures");
		return Finish();
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	if (discovery && ClassifyGuestMapping(address, bytes) == GuestMappingSpace::CpuOnly) {
		if (sceKernelMunmap(address, bytes) != 0) {
			Check(false, "release the CPU-only guest allocation");
			return Finish();
		}
		std::fprintf(stderr, "%s: guest allocation at %p lies outside the GPU address ranges\n", g_name, guest);
		return 77;
	}
	if (discovery) {
		CheckHeapDiscovery(gpu.graphics, address, bytes, verify);
		if (verify) {
			CheckFixedTableMetadataBacking(gpu.graphics, address, bytes);
			CheckWatchedDccClearing(gpu.graphics, address, bytes);
		}
	} else {
		CheckHeapExhaustion(gpu.graphics, address, bytes);
		CheckHeapReserve(gpu.graphics, address, bytes);
		CheckHeapListEviction(gpu.graphics, address);
		CheckHeapSmallListStreaming(gpu.graphics, address);
		CheckHeapProfileDedup(gpu.graphics, address, bytes);
	}
	Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	return Finish();
}

alignas(256) constexpr std::array<uint32_t, 31> RuntimeTableLoop {
    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
};

alignas(256) std::array<uint32_t, 0x80u>  g_runtime_samplers {};
alignas(256) std::array<uint32_t, 0x100u> g_runtime_entries {};

struct RefusingHeap final: IR::ImageHeapSource {
	bool Acquire(const IR::ImageHeapRequest&, IR::ImageHeapView&) override { return false; }
};

bool ReadRuntimeTable(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0u) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(static_cast<uintptr_t>(address)), values.size_bytes());
	return true;
}

void CheckRuntimeTableLayout(GraphicContext& graphics, uint64_t address) {
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = 64u;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = 64u;
	compute.host_subgroup_size = 64u;
	compute.thread_ids_num     = 1;
	g_runtime_samplers.fill(0u);
	g_runtime_samplers[0x40u] = 0x12u;
	g_runtime_entries.fill(0u);
	for (uint32_t entry = 0; entry < 2u; ++entry) {
		const auto texture = HeapTexture(address + 0x4000u + entry * 0x4000u);
		std::copy(texture.dwords.begin(), texture.dwords.end(), g_runtime_entries.begin() + entry * 8u);
	}
	std::array<uint32_t, 16> user {};
	const auto samplers = reinterpret_cast<uintptr_t>(g_runtime_samplers.data());
	const auto entries  = reinterpret_cast<uintptr_t>(g_runtime_entries.data());
	user[0] = static_cast<uint32_t>(samplers);
	user[1] = static_cast<uint32_t>(samplers >> 32u);
	user[2] = 2u;
	user[4] = static_cast<uint32_t>(entries);
	user[5] = static_cast<uint32_t>(entries >> 32u);
	user[6] = 1024u;
	user[7] = 0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u);
	ShaderRecompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64u;
	options.shader_hash        = 0x7ab1fu;
	options.dump_ir            = false;
	options.user_data          = user;
	options.input_info.compute = &compute;
	const auto source     = ShaderRecompiler::PrepareShaderSource(RuntimeTableLoop, options);
	auto       translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1u || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "run-time table layout: the program reads one image through a table");
		return;
	}
	auto& indirect        = *plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect.table_source = plan.info.buffers.front().source;
	indirect.table_array  = true;
	indirect.table_mask   = 0x7fu;
	indirect.table_offset = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;
	IR::ConfigureRecompiler();
	RefusingHeap                     heap;
	const IR::SrtRuntime             runtime {.user_data = user, .read_specialization_memory = ReadRuntimeTable, .image_heap = &heap};
	IR::ResourceSnapshot             snapshot;
	IR::ResourceSpecialization       fallback;
	Check(IR::ComputeHeapImage(plan, 0u), "run-time table layout: a compute table reads the image heap");
	plan.stage       = ShaderType::Pixel;
	const bool built = IR::MaterializeFallbackResources(plan, runtime, snapshot, fallback);
	plan.stage       = ShaderType::Compute;
	if (!built || fallback.images.empty() || fallback.images[0].table_capacity != IR::RuntimeTableCapacity) {
		Check(false, "run-time table layout: the graphics fallback reads its table at run time");
		return;
	}
	auto compiled = ShaderRecompiler::CompileProgram(std::move(translated), options, fallback, 0u);
	ShaderModule module;
	module.info = std::move(compiled.program).TakeCompiledInfo();
	vk::ShaderModuleCreateInfo module_info;
	module_info.codeSize = compiled.spirv.size() * sizeof(uint32_t);
	module_info.pCode    = compiled.spirv.data();
	if (graphics.device.createShaderModule(&module_info, nullptr, &module.module) != vk::Result::eSuccess) {
		Check(false, "run-time table layout: shader module");
		return;
	}
	PipelineCache::Pipeline pipeline;
	const auto created = CreateComputePipeline(graphics, pipeline, module, nullptr, ComputePipelineCacheMode::Full, nullptr);
	Check(created == vk::Result::eSuccess && pipeline.pipeline && pipeline.pipeline_layout && pipeline.uses_runtime_tables,
	      "run-time table layout: the pipeline of a run-time table module gets its three sets");
	if (pipeline.pipeline) graphics.device.destroyPipeline(pipeline.pipeline);
	if (pipeline.pipeline_layout) graphics.device.destroyPipelineLayout(pipeline.pipeline_layout);
	if (pipeline.descriptor_set_layout) graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout);
	graphics.device.destroyShaderModule(module.module);
}

void CheckRuntimeTableBindings(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!graphics.runtime_table_layout) {
		Check(false, "run-time tables: the device announces run-time image tables");
		return;
	}
	CheckRuntimeTableLayout(graphics, address);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& executor = renderer.GetRenderExecutor();
	const auto device = graphics.device;
	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.numeric_class  = Prospero::TextureNumericClass::Float;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	root.read           = true;
	root.table                 = 0;
	root.table_capacity        = IR::RuntimeTableCapacity;
	root.descriptor_index      = 0u;
	root.table_descriptor_base = 0u;
	const auto kind = *IR::DescriptorBindingForImage(root);
	ShaderModule module;
	module.info.stage = ShaderType::Compute;
	module.info.info.images.push_back(root);
	module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = 1u;
	module.info.bindings.descriptor_mask     = uint64_t {1} << static_cast<size_t>(kind);
	module.info.bindings.runtime_table_count = 1u;
	const IR::DescriptorValue null_value {.dword_count = 8u};
	const auto texture_a = HeapTexture(address + 0x4000u);
	const auto texture_b = HeapTexture(address + 0x8000u);
	const auto texture_c = HeapTexture(address + 0xc000u);
	const auto snapshot  = [&](std::vector<IR::DescriptorValue> slots, uint64_t slots_id) {
		return IR::ResourceSnapshot {.images       = {null_value},
		                             .image_tables = {std::make_shared<const IR::ImageTableSnapshot>(
		                                 IR::ImageTableSnapshot {.slots = std::move(slots), .slots_id = slots_id})}};
	};
	const auto ab = snapshot({null_value, texture_a, texture_b}, 7001u);
	const auto ac = snapshot({null_value, texture_a, texture_c}, 7002u);
	std::vector<IR::DescriptorValue> wide_slots(IR::MaxIndirectDescriptorProbes + 1u, texture_a);
	wide_slots[0]   = null_value;
	const auto wide = snapshot(std::move(wide_slots), 7003u);
	std::vector<IR::DescriptorValue> many(size_t {graphics.runtime_table_limit} + 1u, texture_a);
	many[0]           = null_value;
	const auto huge   = snapshot(std::move(many), 7004u);
	const ShaderStageRuntime ab_stage {&module, &ab};
	const ShaderStageRuntime ac_stage {&module, &ac};
	const ShaderStageRuntime wide_stage {&module, &wide};
	const ShaderStageRuntime huge_stage {&module, &huge};
	Check(RenderExecutorTestAccess::RuntimeTablesFit(executor, ab_stage), "run-time tables: a three-slot table fits");
	Check(RenderExecutorTestAccess::RuntimeTablesFit(executor, wide_stage) ==
	          (graphics.runtime_table_limit > IR::MaxIndirectDescriptorProbes),
	      "run-time tables: a table above 65,536 slots is bound when the device indexes it");
	Check(!RenderExecutorTestAccess::RuntimeTablesFit(executor, huge_stage),
	      "run-time tables: a table beyond the device limit is skipped, not bound");

	const vk::DescriptorSetLayoutBinding binding {IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampledImage, 1u,
	                                              vk::ShaderStageFlagBits::eCompute};
	const auto set_layout = device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &binding});
	if (set_layout.result != vk::Result::eSuccess) {
		Check(false, "run-time tables: set 0 layout");
		return;
	}
	DescriptorHeap::RegisterLayout(set_layout.value, std::span(&binding, 1u));
	const std::array layouts {set_layout.value, graphics.empty_set_layout, graphics.runtime_table_layout};
	const auto pipeline_layout = device.createPipelineLayout(
	    {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()});
	if (pipeline_layout.result != vk::Result::eSuccess) {
		Check(false, "run-time tables: pipeline layout");
		device.destroyDescriptorSetLayout(set_layout.value);
		return;
	}
	PipelineCache::Pipeline pipeline;
	pipeline.pipeline_layout       = pipeline_layout.value;
	pipeline.descriptor_set_layout = set_layout.value;
	pipeline.push_stages           = vk::ShaderStageFlagBits::eCompute;
	pipeline.uses_runtime_tables   = true;
	const auto commit = [&](const ShaderStageRuntime& stage) {
		PreparedBindings prepared;
		executor.PrepareBindings(stage, prepared);
		executor.RebindImages(prepared);
		std::array stages {&prepared};
		executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipeline, stages);
		return prepared;
	};
	const auto first = commit(ab_stage);
	const auto set   = RenderExecutorTestAccess::RuntimeTableSet(executor);
	Check(first.runtime_table_images.size() == 3u && first.runtime_table_images[1]->image_id &&
	          first.runtime_table_images[1]->image_view && first.runtime_table_images[2]->image_view &&
	          first.runtime_table_images[2]->image_id &&
	          first.runtime_table_images[1]->image_id != first.runtime_table_images[2]->image_id,
	      "run-time tables: every live slot is resolved to its own texture");
	Check(first.shader_data.size() > module.info.bindings.RuntimeTableDword() &&
	          first.shader_data[module.info.bindings.RuntimeTableDword()] == 0u,
	      "run-time tables: the root's base word is written");
	Check(static_cast<bool>(set), "run-time tables: a set 2 was bound");
	(void)commit(ab_stage);
	Check(RenderExecutorTestAccess::RuntimeTableSet(executor) == set,
	      "run-time tables: unchanged live descriptors bind the same set again");
	const auto before_images = RenderExecutorTestAccess::RuntimeImages(executor);
	RenderExecutorTestAccess::BindImage(executor, before_images[1], false);
	const auto ro_bound = commit(ab_stage);
	Check(ro_bound.runtime_table_slots.empty() && RenderExecutorTestAccess::RuntimeTableSet(executor) == set,
	      "run-time tables: read-only bound images stay skipped");
	RenderExecutorTestAccess::BindImage(executor, before_images[1], true);
	const auto rw_bound = commit(ab_stage);
	Check(!rw_bound.runtime_table_slots.empty(), "run-time tables: storage bound images are still checked");
	RenderExecutorTestAccess::Reset(executor);
	renderer.GetTextureCache().UnmapMemory(address + 0x8000u, 0x1000u);
	(void)commit(ab_stage);
	const auto after_serial = RenderExecutorTestAccess::RuntimeTableSet(executor);
	Check(after_serial && after_serial != set,
	      "run-time tables: an image recreated behind the same view gets a new set");
	const auto after_images = RenderExecutorTestAccess::RuntimeImages(executor);
	const auto after_infos  = RenderExecutorTestAccess::RuntimeInfos(executor);
	Check(before_images.size() == 3u && after_images.size() == 3u && after_infos.size() == 3u && after_images[2] &&
	          after_images[1] == before_images[1] && after_infos[2].imageView != nullptr &&
	          std::ranges::any_of(renderer.GetTextureCache().GetImage(after_images[2]).views,
	                              [&](const CachedImageView& view) { return view.view == after_infos[2].imageView; }),
	      "run-time tables: the recreated image's own view is written, the other slot is kept");
	(void)commit(ac_stage);
	Check(RenderExecutorTestAccess::RuntimeTableSet(executor) != after_serial,
	      "run-time tables: other live descriptors get a new set");
	scheduler.Finish();
	scheduler.Wait(scheduler.CurrentTick());
	RenderExecutorTestAccess::Reset(executor);
	device.destroyPipelineLayout(pipeline_layout.value);
	device.destroyDescriptorSetLayout(set_layout.value);
	renderer.UnmapMemory(address, bytes);
}

struct RuntimeTableRig {
	GraphicContext&          graphics;
	RenderContext&           renderer;
	CommandScheduler&        scheduler;
	RenderExecutor&          executor;
	ShaderModule             module;
	PipelineCache::Pipeline  pipeline;
	vk::DescriptorSetLayout  set_layout      = nullptr;
	vk::PipelineLayout       pipeline_layout = nullptr;

	RuntimeTableRig(GraphicContext& graphics, RenderContext& renderer, CommandScheduler& scheduler, uint32_t roots)
	    : graphics(graphics), renderer(renderer), scheduler(scheduler), executor(renderer.GetRenderExecutor()) {
		IR::ImageResource root;
		root.resource_class        = IR::ImageResourceClass::Sampled;
		root.numeric_class         = Prospero::TextureNumericClass::Float;
		root.dimension             = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		root.read                  = true;
		root.table_capacity        = IR::RuntimeTableCapacity;
		root.descriptor_index      = 0u;
		root.table_descriptor_base = 0u;
		const auto kind = *IR::DescriptorBindingForImage(root);
		module.info.stage = ShaderType::Compute;
		for (uint32_t index = 0; index < roots; ++index) {
			root.table = index;
			module.info.info.images.push_back(root);
		}
		module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = roots;
		module.info.bindings.descriptor_mask     = uint64_t {1} << static_cast<size_t>(kind);
		module.info.bindings.runtime_table_count = roots;
		const vk::DescriptorSetLayoutBinding binding {IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampledImage,
		                                              roots, vk::ShaderStageFlagBits::eCompute};
		const auto device = graphics.device;
		set_layout        = device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &binding}).value;
		DescriptorHeap::RegisterLayout(set_layout, std::span(&binding, 1u));
		const std::array layouts {set_layout, graphics.empty_set_layout, graphics.runtime_table_layout};
		pipeline_layout = device.createPipelineLayout(
		                            {.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()})
		                      .value;
		pipeline.pipeline_layout       = pipeline_layout;
		pipeline.descriptor_set_layout = set_layout;
		pipeline.push_stages           = vk::ShaderStageFlagBits::eCompute;
		pipeline.uses_runtime_tables   = true;
	}
	~RuntimeTableRig() {
		graphics.device.destroyPipelineLayout(pipeline_layout);
		graphics.device.destroyDescriptorSetLayout(set_layout);
	}
	KYTY_CLASS_NO_COPY(RuntimeTableRig);

	void Dispatch(const IR::ResourceSnapshot& snapshot, PreparedBindings& prepared) {
		const ShaderStageRuntime stage {&module, &snapshot};
		executor.PrepareBindings(stage, prepared);
		executor.RebindImages(prepared);
		std::array stages {&prepared};
		executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipeline, stages);
		RenderExecutorTestAccess::Reset(executor);
	}
};

struct RuntimeTableTextures {
	uint64_t                         base   = 0;
	uint64_t                         stride = 0x100u;
	std::vector<IR::DescriptorValue> values;

	RuntimeTableTextures(uint64_t base, uint32_t count, uint64_t stride = 0x100u): base(base), stride(stride) {
		values.reserve(count);
		for (uint32_t index = 0; index < count; ++index) values.push_back(HeapTexture(Address(index)));
	}
	[[nodiscard]] uint64_t Address(uint32_t index) const { return base + uint64_t {index} * stride; }
	[[nodiscard]] static uint64_t Bytes(uint32_t count, uint64_t stride = 0x100u) { return uint64_t {count} * stride; }
};

IR::ImageTableSnapshotPtr RuntimeTable(const RuntimeTableTextures& textures, uint32_t slots, uint32_t shift, uint64_t slots_id,
                                       uint64_t base) {
	IR::ImageTableSnapshot table {.base = base, .size = uint64_t {slots} * 32u, .slots_id = slots_id};
	table.slots.reserve(slots);
	table.slots.push_back(IR::DescriptorValue {.dword_count = 8u});
	const auto count = static_cast<uint32_t>(textures.values.size());
	for (uint32_t slot = 1; slot < slots; ++slot) table.slots.push_back(textures.values[(slot + shift) % count]);
	return std::make_shared<const IR::ImageTableSnapshot>(std::move(table));
}

int RuntimeTablesBench(int argc, char** argv) {
	g_name = "kyty_shim_runtime_image_table_bench";
	uint32_t images = 16384, slots = 60000, tables = 2, rounds = 40;
	for (int i = 2; i + 1 < argc; i += 2) {
		const std::string_view arg = argv[i];
		const auto             value = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
		if (arg == "--images") images = value;
		else if (arg == "--slots") slots = value;
		else if (arg == "--tables") tables = value;
		else if (arg == "--rounds") rounds = value;
	}
	images = std::max(images, 1u);
	slots  = std::clamp(slots, 2u, IR::MaxIndirectDescriptorProbes);
	tables = std::max(tables, 1u);
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return 77;
	}
	if (!gpu.graphics.runtime_descriptor_arrays || !gpu.graphics.CreateAllocator()) return 77;
	const uint64_t bytes = (RuntimeTableTextures::Bytes(images) + 0x10000u + 0xfffffu) & ~uint64_t {0xfffffu};
	void*          guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the bench textures");
		return Finish();
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	{
		RenderContext renderer(gpu.graphics);
		renderer.MapMemory(address, bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		{
			RuntimeTableRig            rig(gpu.graphics, renderer, scheduler, 1u);
			const RuntimeTableTextures textures(address + 0x10000u, images);
			const IR::DescriptorValue  null_value {.dword_count = 8u};
			std::vector<IR::ResourceSnapshot> snapshots;
			for (uint32_t table = 0; table < tables; ++table) {
				snapshots.push_back({.images       = {null_value},
				                     .image_tables = {RuntimeTable(textures, slots, table * 977u, 9000u + table,
				                                                   address + table * 0x1000u)}});
			}
			std::vector<PreparedBindings> prepared(tables);
			using Clock = std::chrono::steady_clock;
			std::vector<double> first(tables), steady;
			uint64_t            set_changes = 0;
			auto                last_set    = vk::DescriptorSet {};
			auto                settled     = RenderExecutorTestAccess::RuntimeStats(rig.executor);
			for (uint32_t round = 0; round < rounds; ++round) {
				if (round == 2u) settled = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				for (uint32_t table = 0; table < tables; ++table) {
					const auto start = Clock::now();
					rig.Dispatch(snapshots[table], prepared[table]);
					const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
					(round == 0 ? first[table] : steady.emplace_back()) = us;
					const auto set = RenderExecutorTestAccess::RuntimeTableSet(rig.executor);
					if (round != 0 && set != last_set) set_changes++;
					last_set = set;
				}
				scheduler.Flush();
			}
			std::ranges::sort(steady);
			double mean = 0;
			for (const auto us: steady) mean += us;
			mean /= static_cast<double>(std::max<size_t>(steady.size(), 1u));
			std::printf("%s: %u textures, %u live slots per table, %u tables in turn, %u rounds\n", g_name, images, slots, tables,
			            rounds);
			std::printf("%s: first dispatch of each table %.0f us; later dispatches mean %.1f us, median %.1f us, max %.1f us; "
			            "%llu of %zu later dispatches bound another set 2\n",
			            g_name, first.front(), mean, steady.empty() ? 0.0 : steady[steady.size() / 2],
			            steady.empty() ? 0.0 : steady.back(), static_cast<unsigned long long>(set_changes), steady.size());
			const auto end    = RenderExecutorTestAccess::RuntimeStats(rig.executor);
			const auto counted = static_cast<double>(std::max<uint64_t>(end.dispatches - settled.dispatches, 1u));
			std::printf("%s: from round 3 on, per dispatch: %.2f slots checked, %.2f slots written; %llu of %llu dispatches "
			            "bound their set with no slot work; %llu state builds in all\n",
			            g_name, static_cast<double>(end.slots_checked - settled.slots_checked) / counted,
			            static_cast<double>(end.slots_written - settled.slots_written) / counted,
			            static_cast<unsigned long long>(end.untouched - settled.untouched),
			            static_cast<unsigned long long>(end.dispatches - settled.dispatches),
			            static_cast<unsigned long long>(end.built));
			scheduler.Finish();
			scheduler.Wait(scheduler.CurrentTick());
			RenderExecutorTestAccess::Reset(rig.executor);
		}
		renderer.UnmapMemory(address, bytes);
	}
	Check(sceKernelMunmap(address, bytes) == 0, "unmap bench backing");
	return Finish();
}

struct RuntimeTableDevice {
	KytyShimTests::TestVulkanDevice gpu;
	uint64_t                        address = 0;
	uint64_t                        bytes   = 0;

	int Open(uint64_t want) {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		if (const auto* unavailable = gpu.Initialize(true, true)) {
			std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
			return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
		}
		if (!gpu.graphics.runtime_descriptor_arrays) {
			std::fprintf(stderr, "%s: skipped, the device has no variable count descriptor arrays\n", g_name);
			return 77;
		}
		if (!gpu.graphics.CreateAllocator()) return 1;
		bytes       = (want + 0xfffffu) & ~uint64_t {0xfffffu};
		void* guest = nullptr;
		if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
			Check(false, "map backing for the table textures");
			return 1;
		}
		address = reinterpret_cast<uint64_t>(guest);
		return 0;
	}
	~RuntimeTableDevice() {
		if (address != 0u) Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	}
};

int FixedTablesBench(int argc, char** argv) {
	g_name = "kyty_shim_fixed_image_table_bench";
	uint32_t images = 8192, slots = 60000, programs = 32, rounds = 6, views = 1, bases = 1;
	for (int i = 2; i + 1 < argc; i += 2) {
		const std::string_view arg   = argv[i];
		const auto             value = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
		if (arg == "--images") images = value;
		else if (arg == "--slots") slots = value;
		else if (arg == "--programs") programs = value;
		else if (arg == "--rounds") rounds = value;
		else if (arg == "--views") views = value;
		else if (arg == "--bases") bases = value;
	}
	images   = std::max(images, 1u);
	slots    = std::clamp(slots, 2u, IR::MaxIndirectDescriptorProbes);
	programs = std::max(programs, 1u);
	views    = std::clamp(views, 1u, 8u);
	bases    = std::max(bases, 1u);
	RuntimeTableDevice device;
	if (const auto code = device.Open(RuntimeTableTextures::Bytes(images) + 0x20000u); code != 0) return code == 77 ? 77 : Finish();
	{
		RenderContext renderer(device.gpu.graphics);
		renderer.MapMemory(device.address, device.bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&                      executor = renderer.GetRenderExecutor();
		const RuntimeTableTextures textures(device.address + 0x20000u, images);
		const auto                 capacity = std::bit_ceil(std::max(slots, 256u));
		IR::ImageResource          root;
		root.resource_class   = IR::ImageResourceClass::Sampled;
		root.numeric_class    = Prospero::TextureNumericClass::Float;
		root.dimension        = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		root.read             = true;
		root.table            = 0;
		root.table_capacity   = capacity;
		root.descriptor_index = 0;
		const auto kind       = *IR::DescriptorBindingForImage(root);
		std::vector<vk::DescriptorSetLayout> set_layouts;
		std::vector<vk::PipelineLayout>      layouts;
		std::vector<PipelineCache::Pipeline> pipelines;
		for (uint32_t base = 0; base < bases; ++base) {
			const vk::DescriptorSetLayoutBinding binding {IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampledImage,
			                                              1u + base + capacity, vk::ShaderStageFlagBits::eCompute};
			set_layouts.push_back(device.gpu.graphics.device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &binding}).value);
			DescriptorHeap::RegisterLayout(set_layouts.back(), std::span(&binding, 1u));
			layouts.push_back(
			    device.gpu.graphics.device.createPipelineLayout({.setLayoutCount = 1u, .pSetLayouts = &set_layouts.back()}).value);
			pipelines.push_back({.pipeline_layout       = layouts.back(),
			                     .descriptor_set_layout = set_layouts.back(),
			                     .push_stages           = vk::ShaderStageFlagBits::eCompute});
		}
		std::vector<std::unique_ptr<ShaderModule>> modules;
		for (uint32_t program = 0; program < programs; ++program) {
			auto&      module = *modules.emplace_back(std::make_unique<ShaderModule>());
			const auto view   = program % views;
			const auto base   = program % bases;
			auto       own    = root;
			own.table_descriptor_base  = 1u + base;
			own.skip_degamma           = (view & 1u) != 0u;
			own.unfiltered_access_only = (view & 2u) != 0u;
			own.sample_access_only     = (view & 4u) != 0u;
			module.info.stage          = ShaderType::Compute;
			module.info.info.images.push_back(own);
			module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = 1u + base + capacity;
			module.info.bindings.descriptor_mask = uint64_t {1} << static_cast<size_t>(kind);
		}
		const IR::DescriptorValue  null_value {.dword_count = 8u};
		const IR::ResourceSnapshot snapshot {.images       = {null_value},
		                                     .image_tables = {RuntimeTable(textures, slots, 0u, 4242u, device.address)}};
		std::vector<PreparedBindings> prepared(programs);
		using Clock = std::chrono::steady_clock;
		std::vector<double> steady;
		double              first = 0;
		auto                before = RenderExecutorTestAccess::RuntimeStats(executor);
		for (uint32_t round = 0; round < rounds; ++round) {
			if (round == 1u) before = RenderExecutorTestAccess::RuntimeStats(executor);
			for (uint32_t program = 0; program < programs; ++program) {
				const ShaderStageRuntime stage {modules[program].get(), &snapshot};
				const auto               start = Clock::now();
				executor.PrepareBindings(stage, prepared[program]);
				executor.RebindImages(prepared[program]);
				std::array stages {&prepared[program]};
				executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipelines[program % bases], stages);
				RenderExecutorTestAccess::Reset(executor);
				const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
				if (round == 0u) first += us / programs;
				else steady.push_back(us);
				if ((program + 1u) % 64u == 0u) scheduler.Flush();
			}
			scheduler.Flush();
		}
		const auto after = RenderExecutorTestAccess::RuntimeStats(executor);
		std::ranges::sort(steady);
		double mean = 0;
		for (const auto us: steady) mean += us;
		mean /= static_cast<double>(std::max<size_t>(steady.size(), 1u));
		const auto states = RenderExecutorTestAccess::TableStates(executor);
		const auto bytes  = RenderExecutorTestAccess::TableStateBytesTotal(executor);
		std::printf("%s: %u programs in turn over %u views and %u table bases, one fixed table of %u slots (%u live) each, %u "
		            "textures, %u rounds\n",
		            g_name, programs, views, bases, capacity, slots, images, rounds);
		std::printf("%s: first round %.0f us per preparation; later rounds mean %.1f us, median %.1f us, max %.1f us\n", g_name,
		            first, mean, steady.empty() ? 0.0 : steady[steady.size() / 2], steady.empty() ? 0.0 : steady.back());
		std::printf("%s: later rounds: %llu preparations, %llu reused their state, %llu new states, %llu evicted; %zu states "
		            "kept, %.1f MiB, %.1f MiB each\n",
		            g_name, static_cast<unsigned long long>(after.fixed_prepared - before.fixed_prepared),
		            static_cast<unsigned long long>(after.fixed_reused - before.fixed_reused),
		            static_cast<unsigned long long>(after.fixed_created - before.fixed_created),
		            static_cast<unsigned long long>(after.fixed_retired - before.fixed_retired), states,
		            static_cast<double>(bytes) / static_cast<double>(1u << 20u),
		            static_cast<double>(bytes) / static_cast<double>(std::max<size_t>(states, 1u)) / static_cast<double>(1u << 20u));
		Check(after.fixed_reused - before.fixed_reused == after.fixed_prepared - before.fixed_prepared,
		      "every later preparation reuses its fixed table state");
		Check(states == views, "programs that read the same table through the same view share one state");
		scheduler.Finish();
		scheduler.Wait(scheduler.CurrentTick());
		RenderExecutorTestAccess::Reset(executor);
		for (const auto layout: layouts) device.gpu.graphics.device.destroyPipelineLayout(layout);
		for (const auto layout: set_layouts) device.gpu.graphics.device.destroyDescriptorSetLayout(layout);
		renderer.UnmapMemory(device.address, device.bytes);
	}
	return Finish();
}

void CheckDepthCopyTableWatch(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	const auto source_addr = (address + 0xffffu) & ~uint64_t {0xffffu};
	auto       float_tex   = HeapTexture(source_addr);
	float_tex.dwords[1]    = static_cast<uint32_t>((source_addr >> 40u) & 0xffu) |
	                         (static_cast<uint32_t>(Prospero::BufferFormat::k32Float) << 20u) | (3u << 30u);
	float_tex.dwords[3]    = 0x204u | (9u << 28u);

	IR::ImageResource color_root;
	color_root.resource_class = IR::ImageResourceClass::Sampled;
	color_root.numeric_class  = Prospero::TextureNumericClass::Float;
	color_root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	color_root.read           = true;

	const auto color_binding = executor.ResolveTexture(color_root, float_tex);
	const auto source_id     = color_binding.image_id;
	Check(static_cast<bool>(source_id), "depth-copy watch: resolve float color source image");
	if (!source_id) {
		scheduler.Finish();
		scheduler.Wait(scheduler.CurrentTick());
		renderer.UnmapMemory(address, bytes);
		return;
	}
	(void)textures.FindTexture(source_id, color_binding.desc);
	scheduler.Finish();
	scheduler.Wait(scheduler.CurrentTick());

	RuntimeTableRig rt_rig(graphics, renderer, scheduler, 1u);
	rt_rig.module.info.info.images[0].depth_compare = true;

	ShaderModule fixed_module;
	auto         fixed_root     = color_root;
	fixed_root.depth_compare    = true;
	fixed_root.table            = 0u;
	fixed_root.table_capacity   = 16u;
	fixed_root.descriptor_index = 0u;
	fixed_root.table_descriptor_base = 0u;
	const auto kind = *IR::DescriptorBindingForImage(fixed_root);
	fixed_module.info.stage = ShaderType::Compute;
	fixed_module.info.info.images.push_back(fixed_root);
	fixed_module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = fixed_root.table_capacity;
	fixed_module.info.bindings.descriptor_mask = uint64_t {1} << static_cast<size_t>(kind);
	const vk::DescriptorSetLayoutBinding fixed_binding {IR::NativeBinding(ShaderType::Compute, kind),
	                                                    vk::DescriptorType::eSampledImage,
	                                                    fixed_root.table_capacity,
	                                                    vk::ShaderStageFlagBits::eCompute};
	const auto fixed_set_layout =
	    graphics.device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &fixed_binding}).value;
	DescriptorHeap::RegisterLayout(fixed_set_layout, std::span(&fixed_binding, 1u));
	const auto fixed_pipeline_layout =
	    graphics.device.createPipelineLayout({.setLayoutCount = 1u, .pSetLayouts = &fixed_set_layout}).value;
	PipelineCache::Pipeline fixed_pipeline {.pipeline_layout = fixed_pipeline_layout,
	                                        .descriptor_set_layout = fixed_set_layout,
	                                        .push_stages = vk::ShaderStageFlagBits::eCompute};

	const IR::DescriptorValue  null_value {.dword_count = 8u};
	const IR::ResourceSnapshot snapshot {
	    .images       = {null_value},
	    .image_tables = {std::make_shared<const IR::ImageTableSnapshot>(IR::ImageTableSnapshot {
	        .base = address, .size = 0x1000u, .slots = {null_value, float_tex}, .slots_id = 8801u})}};

	PreparedBindings rt_prepared;
	PreparedBindings fixed_prepared;
	const auto       settle = [&] {
		scheduler.Flush();
		scheduler.Wait(scheduler.CurrentTick());
	};
	const auto rt_dispatch = [&] {
		const auto before = RenderExecutorTestAccess::RuntimeStats(executor);
		rt_rig.Dispatch(snapshot, rt_prepared);
		auto delta = RenderExecutorTestAccess::RuntimeStats(executor);
		delta.slots_checked -= before.slots_checked;
		delta.slots_written -= before.slots_written;
		delta.untouched -= before.untouched;
		delta.always -= before.always;
		return delta;
	};
	const auto fixed_dispatch = [&](uint64_t& candidates_out, size_t& pending_out, size_t& always_out) {
		const ShaderStageRuntime stage {&fixed_module, &snapshot};
		const auto               before_candidates = RenderExecutorTestAccess::FixedCandidates(executor);
		executor.PrepareBindings(stage, fixed_prepared);
		executor.RebindImages(fixed_prepared);
		std::array stages {&fixed_prepared};
		executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, fixed_pipeline, stages);
		candidates_out = RenderExecutorTestAccess::FixedCandidates(executor) - before_candidates;
		pending_out    = RenderExecutorTestAccess::FixedPendingCount(executor, fixed_prepared);
		always_out     = RenderExecutorTestAccess::FixedAlwaysCount(executor, fixed_prepared);
		RenderExecutorTestAccess::Reset(executor);
	};
	const auto settle_both = [&] {
		(void)rt_dispatch();
		uint64_t cand = 0;
		size_t   pend = 0;
		size_t   alw  = 0;
		fixed_dispatch(cand, pend, alw);
		settle();
		const auto rt_warm = rt_dispatch();
		(void)rt_warm;
		fixed_dispatch(cand, pend, alw);
		settle();
	};
	const auto verify_steady = [&](const std::string& phase) {
		const auto rt_steady = rt_dispatch();
		Check(RenderExecutorTestAccess::RuntimeAlwaysCount(executor) == 0u,
		      phase + ": runtime table does not keep current depth copy in always");
		Check(rt_steady.slots_checked == 0u && rt_steady.slots_written == 0u && rt_steady.untouched == 1u,
		      phase + ": runtime table with current depth copy hits untouched steady state");
		uint64_t cand = 0;
		size_t   pend = 0;
		size_t   alw  = 0;
		fixed_dispatch(cand, pend, alw);
		Check(alw == 0u && pend == 0u && cand == 0u,
		      phase + ": fixed table leaves current depth copy out of always/pending with 0 candidates");
		settle();
	};

	settle_both();
	const auto rt_imgs = RenderExecutorTestAccess::RuntimeImages(executor);
	Check(rt_imgs.size() == 2u && rt_imgs[1] && rt_imgs[1] != source_id,
	      "depth-copy watch: runtime table resolves distinct depth copy");
	if (rt_imgs.size() < 2u || !rt_imgs[1] || rt_imgs[1] == source_id) {
		scheduler.Finish();
		scheduler.Wait(scheduler.CurrentTick());
		RenderExecutorTestAccess::Reset(executor);
		graphics.device.destroyPipelineLayout(fixed_pipeline_layout);
		graphics.device.destroyDescriptorSetLayout(fixed_set_layout);
		renderer.UnmapMemory(address, bytes);
		return;
	}
	const ImageId copy_id = rt_imgs[1];
	Check(textures.GetImage(copy_id).is_depth_copy && textures.GetImage(copy_id).depth_copy_source == source_id &&
	          textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: depth copy is current after initial commit");
	verify_steady("initial");

	auto&      source             = textures.GetImage(source_id);
	const auto copy_ver_before_w1 = textures.ImageVersion(copy_id);
	const auto writes_before_w1   = source.write_count;
	(void)source.GetBarriers(source.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
	                         vk::PipelineStageFlagBits2::eTransfer, std::nullopt);
	Check(source.write_count == writes_before_w1 + 1u &&
	          textures.ImageVersion(copy_id) != copy_ver_before_w1 &&
	          !textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: write transition bumps depth copy version and marks it stale");

	const auto src_ver_before_w2  = textures.ImageVersion(source_id);
	const auto copy_ver_before_w2 = textures.ImageVersion(copy_id);
	(void)source.GetBarriers(source.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
	                         vk::PipelineStageFlagBits2::eTransfer, std::nullopt);
	Check(source.write_count == writes_before_w1 + 2u &&
	          textures.ImageVersion(source_id) == src_ver_before_w2 &&
	          textures.ImageVersion(copy_id) != copy_ver_before_w2,
	      "depth-copy watch: repeated same-layout write notifies copy without bumping source version");

	const auto rt_after_write = rt_dispatch();
	Check(rt_after_write.slots_checked == 1u &&
	          textures.DepthCopyCurrent(textures.GetImage(copy_id)) &&
	          textures.GetImage(copy_id).depth_copy_writes == source.write_count,
	      "depth-copy watch: runtime table wakes and refreshes stale depth copy");
	(void)source.GetBarriers(source.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
	                         vk::PipelineStageFlagBits2::eTransfer, std::nullopt);
	uint64_t cand_after_write = 0;
	size_t   pend_after_write = 0;
	size_t   alw_after_write  = 0;
	fixed_dispatch(cand_after_write, pend_after_write, alw_after_write);
	Check(cand_after_write == 1u && pend_after_write == 0u &&
	          textures.DepthCopyCurrent(textures.GetImage(copy_id)) &&
	          textures.GetImage(copy_id).depth_copy_writes == source.write_count,
	      "depth-copy watch: fixed table wakes, refreshes depth copy, and exits pending");
	settle_both();
	verify_steady("after write");

	const auto copy_ver_cpu = textures.ImageVersion(copy_id);
	source.MarkCpuDirty();
	Check(textures.ImageVersion(copy_id) != copy_ver_cpu &&
	          !textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: MarkCpuDirty notifies copy");
	settle_both();
	Check(textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: depth copy refreshes cleanly after CPU dirty");
	settle();
	verify_steady("after cpu dirty");

	const auto copy_ver_buf = textures.ImageVersion(copy_id);
	source.MarkBufferModified();
	Check(textures.ImageVersion(copy_id) != copy_ver_buf &&
	          !textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: MarkBufferModified notifies copy");
	source.ClearBufferModified();
	settle_both();
	Check(textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: depth copy recovers after ClearBufferModified");
	settle();
	verify_steady("after buffer modified");

	const auto copy_ver_untrack = textures.ImageVersion(copy_id);
	TextureCacheTestAccess::Untrack(textures, source_id);
	Check(textures.ImageVersion(copy_id) != copy_ver_untrack &&
	          !textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: UntrackImage notifies copy");
	settle_both();
	Check(textures.DepthCopyCurrent(textures.GetImage(copy_id)),
	      "depth-copy watch: depth copy retracks source and returns current");
	settle();
	verify_steady("after untrack");

	const auto copy_ver_release = textures.ImageVersion(copy_id);
	TextureCacheTestAccess::ReleaseDepthCopies(textures, source_id);
	Check(textures.ImageVersion(copy_id) != copy_ver_release,
	      "depth-copy watch: ReleaseDepthCopies notifies copy");
	const auto rt_reacquire = rt_dispatch();
	const auto rt_imgs2     = RenderExecutorTestAccess::RuntimeImages(executor);
	Check(rt_reacquire.slots_checked == 1u && rt_imgs2.size() == 2u && rt_imgs2[1] && rt_imgs2[1] != copy_id,
	      "depth-copy watch: runtime table wakes and re-resolves new depth copy after release");
	uint64_t cand_rel = 0;
	size_t   pend_rel = 0;
	size_t   alw_rel  = 0;
	fixed_dispatch(cand_rel, pend_rel, alw_rel);
	Check(cand_rel == 1u && pend_rel == 0u,
	      "depth-copy watch: fixed table wakes and re-resolves new depth copy after release");
	settle_both();
	verify_steady("after release");

	scheduler.Finish();
	scheduler.Wait(scheduler.CurrentTick());
	RenderExecutorTestAccess::Reset(executor);
	graphics.device.destroyPipelineLayout(fixed_pipeline_layout);
	graphics.device.destroyDescriptorSetLayout(fixed_set_layout);
	renderer.UnmapMemory(address, bytes);
}

void CheckWatchedDccClearing(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	const auto data     = (address + 0x1ffffu) & ~uint64_t {0xffffu};
	const auto metadata = data + 0x10000u;
	auto       dcc      = HeapTexture(data);
	dcc.dwords[3] |= static_cast<uint32_t>(Prospero::TileMode::kRenderTarget) << 20u;
	dcc.dwords[6] = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
	dcc.dwords[7] = static_cast<uint32_t>(metadata >> 16u);
	std::array<uint8_t, 4096> codes {};
	codes.fill(0xff);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());

	RuntimeTableRig rt_rig(graphics, renderer, scheduler, 1u);
	IR::ImageResource fixed_root;
	fixed_root.resource_class        = IR::ImageResourceClass::Sampled;
	fixed_root.numeric_class         = Prospero::TextureNumericClass::Float;
	fixed_root.dimension             = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	fixed_root.read                  = true;
	fixed_root.table                 = 0u;
	fixed_root.table_capacity        = 16u;
	fixed_root.descriptor_index      = 0u;
	fixed_root.table_descriptor_base = 0u;
	ShaderModule fixed_module;
	const auto   kind       = *IR::DescriptorBindingForImage(fixed_root);
	fixed_module.info.stage = ShaderType::Compute;
	fixed_module.info.info.images.push_back(fixed_root);
	fixed_module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] = fixed_root.table_capacity;
	fixed_module.info.bindings.descriptor_mask = uint64_t {1} << static_cast<size_t>(kind);
	const vk::DescriptorSetLayoutBinding fixed_binding {IR::NativeBinding(ShaderType::Compute, kind),
	                                                    vk::DescriptorType::eSampledImage,
	                                                    fixed_root.table_capacity,
	                                                    vk::ShaderStageFlagBits::eCompute};
	const auto fixed_set_layout =
	    graphics.device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &fixed_binding}).value;
	DescriptorHeap::RegisterLayout(fixed_set_layout, std::span(&fixed_binding, 1u));
	const auto fixed_pipeline_layout =
	    graphics.device.createPipelineLayout({.setLayoutCount = 1u, .pSetLayouts = &fixed_set_layout}).value;
	PipelineCache::Pipeline fixed_pipeline {.pipeline_layout = fixed_pipeline_layout,
	                                        .descriptor_set_layout = fixed_set_layout,
	                                        .push_stages = vk::ShaderStageFlagBits::eCompute};

	const IR::DescriptorValue  null_value {.dword_count = 8u};
	const IR::ResourceSnapshot snapshot {
	    .images       = {null_value},
	    .image_tables = {std::make_shared<const IR::ImageTableSnapshot>(IR::ImageTableSnapshot {
	        .base = address, .size = 0x1000u, .slots = {null_value, dcc}, .slots_id = 9901u})}};

	PreparedBindings rt_prepared;
	PreparedBindings fixed_prepared;
	const auto       fixed_dispatch = [&] {
		const ShaderStageRuntime stage {&fixed_module, &snapshot};
		executor.PrepareBindings(stage, fixed_prepared);
		executor.RebindImages(fixed_prepared);
		std::array stages {&fixed_prepared};
		executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, fixed_pipeline, stages);
		RenderExecutorTestAccess::Reset(executor);
	};
	const auto rt_dispatch = [&] {
		const auto before = RenderExecutorTestAccess::RuntimeStats(executor);
		rt_rig.Dispatch(snapshot, rt_prepared);
		auto delta = RenderExecutorTestAccess::RuntimeStats(executor);
		delta.slots_checked -= before.slots_checked;
		delta.untouched -= before.untouched;
		return delta;
	};

	IR::ImageResource heap_root;
	heap_root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	std::array heap_values {dcc};
	IR::ImageHeapView heap_view;
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &heap_values, .root = &heap_root, .values = heap_values}, heap_view),
	      "watched DCC: admit ImageHeap list");
	heap.Rebind(executor);
	const auto dcc_image = ImageHeapTestAccess::BoundImage(heap, dcc);
	Check(static_cast<bool>(dcc_image), "watched DCC: resolve DCC image");

	codes.fill(0x00);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	renderer.GetBufferCache().InvalidateMemory(metadata, codes.size());
	for (uint32_t pass = 0; pass < 3u; ++pass) {
		heap.Rebind(executor);
		fixed_dispatch();
		(void)rt_dispatch();
		scheduler.Flush();
		scheduler.Wait(scheduler.CurrentTick());
	}
	Check(ImageHeapTestAccess::DccWatchedCount(heap) == 1u && ImageHeapTestAccess::DccActiveCount(heap) == 0u,
	      "watched DCC: ImageHeap promotes clear-applied DCC image to m_dcc_watched");
	Check(RenderExecutorTestAccess::FixedAlwaysWatchedCount(executor, fixed_prepared) == 1u &&
	          RenderExecutorTestAccess::FixedAlwaysCount(executor, fixed_prepared) == 0u,
	      "watched DCC: fixed table promotes clear-applied DCC element to always_watched");
	Check(RenderExecutorTestAccess::RuntimeAlwaysWatchedCount(executor) == 1u &&
	          RenderExecutorTestAccess::RuntimeAlwaysCount(executor) == 0u,
	      "watched DCC: runtime table promotes clear-applied DCC slot to always_watched");

	const auto skips_before = ImageHeapTestAccess::DccWatchedSkips(heap);
	const auto scans_before = ImageHeapTestAccess::DccWatchedScans(heap);
	heap.Rebind(executor);
	fixed_dispatch();
	const auto rt_steady = rt_dispatch();
	Check(ImageHeapTestAccess::DccWatchedSkips(heap) == skips_before + 1u &&
	          ImageHeapTestAccess::DccWatchedScans(heap) == scans_before,
	      "watched DCC: ImageHeap skips m_dcc_watched scan when steady");
	Check(rt_steady.slots_checked == 0u && rt_steady.untouched == 1u &&
	          RenderExecutorTestAccess::RuntimeAlwaysWatchedCount(executor) == 1u,
	      "watched DCC: runtime table hits untouched steady state in always_watched");
	Check(RenderExecutorTestAccess::FixedAlwaysWatchedCount(executor, fixed_prepared) == 1u &&
	          RenderExecutorTestAccess::FixedAlwaysCount(executor, fixed_prepared) == 0u,
	      "watched DCC: fixed table remains in always_watched when steady");

	textures.GetImage(dcc_image).ContentChanged();
	heap.Rebind(executor);
	Check(ImageHeapTestAccess::DccWatchedScans(heap) == scans_before + 1u &&
	          ImageHeapTestAccess::DccWatchedCount(heap) == 0u,
	      "watched DCC: ContentChanged wakes ImageHeap and demotes m_dcc_watched");
	textures.GetImage(dcc_image).ContentChanged();
	fixed_dispatch();
	Check(RenderExecutorTestAccess::FixedAlwaysWatchedCount(executor, fixed_prepared) == 0u,
	      "watched DCC: ContentChanged demotes fixed always_watched");
	textures.GetImage(dcc_image).ContentChanged();
	(void)rt_dispatch();
	Check(RenderExecutorTestAccess::RuntimeAlwaysWatchedCount(executor) == 0u,
	      "watched DCC: ContentChanged demotes runtime always_watched");

	scheduler.Finish();
	scheduler.Wait(scheduler.CurrentTick());
	RenderExecutorTestAccess::Reset(executor);
	graphics.device.destroyPipelineLayout(fixed_pipeline_layout);
	graphics.device.destroyDescriptorSetLayout(fixed_set_layout);
	renderer.UnmapMemory(address, bytes);
}

int RuntimeTablesIncremental() {
	g_name = "kyty_shim_runtime_image_table_incremental";
	constexpr uint32_t Images = 2048, Slots = 2048;
	constexpr uint64_t Stride    = 0x10000u;
	constexpr uint32_t PageSlots = static_cast<uint32_t>((uint64_t {1} << TextureCache::ImagePageBits) / Stride);
	RuntimeTableDevice device;
	if (const auto code = device.Open(RuntimeTableTextures::Bytes(Images, Stride) + 0x100000u); code != 0) return code == 77 ? 77 : Finish();
	{
		RenderContext renderer(device.gpu.graphics);
		renderer.MapMemory(device.address, device.bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		{
			RuntimeTableRig            rig(device.gpu.graphics, renderer, scheduler, 1u);
			const RuntimeTableTextures textures(device.address + 0x100000u, Images, Stride);
			const IR::DescriptorValue  null_value {.dword_count = 8u};
			const auto snapshot_of = [&](IR::ImageTableSnapshotPtr table) {
				return IR::ResourceSnapshot {.images = {null_value}, .image_tables = {std::move(table)}};
			};
			const auto first_table = RuntimeTable(textures, Slots, 0u, 501u, device.address);
			const auto first       = snapshot_of(first_table);
			PreparedBindings prepared;
			const auto settle = [&] {
				scheduler.Flush();
				scheduler.Wait(scheduler.CurrentTick());
			};
			const auto dispatch = [&](const IR::ResourceSnapshot& snapshot) {
				const auto before = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				rig.Dispatch(snapshot, prepared);
				auto delta          = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				delta.slots_checked -= before.slots_checked;
				delta.slots_written -= before.slots_written;
				delta.untouched     -= before.untouched;
				delta.built         -= before.built;
				delta.patched       -= before.patched;
				delta.rewritten     -= before.rewritten;
				delta.always        -= before.always;
				delta.full_marks    -= before.full_marks;
				return delta;
			};
			auto built = dispatch(first);
			Check(built.built == 1u && built.slots_written == Slots && built.rewritten == 1u,
			      "the first dispatch builds the state and writes every live slot once");
			const auto set = RenderExecutorTestAccess::RuntimeTableSet(rig.executor);
			settle();
			(void)dispatch(first);
			settle();
			for (int repeat = 0; repeat < 3; ++repeat) {
				const auto steady = dispatch(first);
				Check(steady.slots_checked == 0u && steady.slots_written == 0u && steady.untouched == 1u && steady.built == 0u,
				      "an unchanged table binds its set with no slot work");
				Check(RenderExecutorTestAccess::RuntimeTableSet(rig.executor) == set, "an unchanged table binds the same set");
				settle();
			}
			auto changed_slots = first_table->slots;
			changed_slots[100] = textures.values[7];
			changed_slots[300] = textures.values[9];
			IR::ImageTableSnapshot changed_table {.base = first_table->base, .size = first_table->size, .slots = changed_slots,
			                                      .slots_id = 502u};
			const auto changed = snapshot_of(std::make_shared<const IR::ImageTableSnapshot>(std::move(changed_table)));
			const auto patch   = dispatch(changed);
			Check(patch.built == 0u && patch.slots_checked == 2u && patch.slots_written == 2u && patch.patched == 1u,
			      "two changed table entries check and write two slots");
			Check(RenderExecutorTestAccess::RuntimeTableSet(rig.executor) == set, "a settled set is patched in place");
			auto infos  = RenderExecutorTestAccess::RuntimeInfos(rig.executor);
			auto images = RenderExecutorTestAccess::RuntimeImages(rig.executor);
			Check(images.size() == Slots && infos.size() == Slots && images[100] == images[7] && images[300] == images[9] &&
			          infos[100] == infos[7] && infos[300] == infos[9] && images[100] != images[101],
			      "the changed slots hold the views of their new descriptors");
			settle();
			(void)dispatch(changed);
			settle();
			const auto quiet = dispatch(changed);
			Check(quiet.slots_checked == 0u && quiet.slots_written == 0u, "the patched table settles back to no slot work");
			settle();
			const auto old_images = RenderExecutorTestAccess::RuntimeImages(rig.executor);
			const auto victim     = 1500u % Slots;
			renderer.GetTextureCache().UnmapMemory(textures.Address(victim), Stride);
			const auto recreated = dispatch(changed);
			infos                = RenderExecutorTestAccess::RuntimeInfos(rig.executor);
			images               = RenderExecutorTestAccess::RuntimeImages(rig.executor);
			const auto& cache    = renderer.GetTextureCache();
			const auto  slot     = victim;
			Check(recreated.built == 0u && recreated.slots_checked >= 1u && recreated.slots_checked <= 2u * PageSlots + 4u &&
			          recreated.slots_written == 1u,
			      "a recreated image checks and rewrites only its own slot");
			Check(images[slot] && infos[slot].imageView != nullptr &&
			          std::ranges::any_of(const_cast<TextureCache&>(cache).GetImage(images[slot]).views,
			                              [&](const CachedImageView& view) { return view.view == infos[slot].imageView; }),
			      "the slot of a recreated image holds a view of the new image (H1)");
			size_t kept = 0;
			for (uint32_t other = 1; other < Slots; ++other) kept += other != slot && images[other] == old_images[other] ? 1u : 0u;
			Check(kept == Slots - 2u, "the other slots keep their images");
			int settling = 0;
			for (; settling < 3; ++settling) {
				settle();
				const auto step = dispatch(changed);
				Check(step.slots_written == 0u && step.slots_checked <= 2u * PageSlots + 4u,
				      "settling after a recreation writes nothing and checks only the recreated page");
				if (step.slots_checked == 0u) break;
			}
			Check(settling < 3, "the table settles back to no slot work within three dispatches of a recreation");
			settle();
			const auto after = dispatch(changed);
			Check(after.slots_checked == 0u && after.slots_written == 0u && after.untouched == 1u,
			      "the table stays settled after a recreation");
			const auto same_view = RenderExecutorTestAccess::RuntimeInfos(rig.executor);
			RenderExecutorTestAccess::RenewRuntimeSlotImage(rig.executor, renderer.GetTextureCache(), 900u % Slots);
			settle();
			const auto renewed       = dispatch(changed);
			const auto renewed_infos = RenderExecutorTestAccess::RuntimeInfos(rig.executor);
			Check(renewed.slots_checked == 1u && renewed.slots_written == 1u && renewed_infos.size() == same_view.size() &&
			          renewed_infos[900u % Slots] == same_view[900u % Slots],
			      "an image renewed behind the same view handle is written again (H1)");
			settle();
			(void)dispatch(changed);
			settle();
			const auto renewed_quiet = dispatch(changed);
			Check(renewed_quiet.slots_checked == 0u && renewed_quiet.slots_written == 0u,
			      "the table settles after an image renewed behind the same view handle");
			const auto other_table = RuntimeTable(textures, Slots, 333u, 503u, device.address + 0x10000u);
			const auto other       = snapshot_of(other_table);
			PreparedBindings other_prepared;
			for (int round = 0; round < 3; ++round) {
				const auto before = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				rig.Dispatch(other, other_prepared);
				rig.Dispatch(changed, prepared);
				settle();
				const auto end = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				if (round == 2) {
					Check(end.slots_written == before.slots_written && end.slots_checked == before.slots_checked &&
					          end.untouched == before.untouched + 2u,
					      "two tables in turn each keep their own set with no slot work");
				}
			}
			Check(RenderExecutorTestAccess::RuntimeStates(rig.executor) == 2u, "one state per table");
			scheduler.Finish();
			scheduler.Wait(scheduler.CurrentTick());
			RenderExecutorTestAccess::Reset(rig.executor);
		}
		renderer.UnmapMemory(device.address, device.bytes);
	}
	{
		RenderContext renderer(device.gpu.graphics);
		renderer.MapMemory(device.address, device.bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		{
			constexpr uint32_t         Roots = 3u;
			RuntimeTableRig            rig(device.gpu.graphics, renderer, scheduler, Roots);
			const RuntimeTableTextures textures(device.address + 0x100000u, Images, Stride);
			const IR::DescriptorValue  null_value {.dword_count = 8u};
			const std::vector<IR::DescriptorValue> null_images(Roots, null_value);
			const auto snapshot_of = [&](uint32_t slots, uint64_t slots_id) {
				auto table     = RuntimeTable(textures, slots, 0u, slots_id, device.address);
				auto copy      = *table;
				copy.size      = 0x100000u;
				auto table_ptr = std::make_shared<const IR::ImageTableSnapshot>(std::move(copy));
				return IR::ResourceSnapshot {.images = null_images, .image_tables = {table_ptr, table_ptr, table_ptr}};
			};
			const auto settle = [&] {
				scheduler.Flush();
				scheduler.Wait(scheduler.CurrentTick());
			};
			const auto dispatch = [&](const IR::ResourceSnapshot& snapshot, std::array<uint32_t, Roots>& bases) {
				PreparedBindings prepared;
				const ShaderStageRuntime stage {&rig.module, &snapshot};
				const auto before = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				rig.executor.PrepareBindings(stage, prepared);
				const auto base_dword = rig.module.info.bindings.RuntimeTableDword();
				for (uint32_t root = 0; root < Roots; ++root) {
					bases[root] = prepared.shader_data[base_dword + root];
				}
				rig.executor.RebindImages(prepared);
				std::array stages {&prepared};
				rig.executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, rig.pipeline, stages);
				RenderExecutorTestAccess::Reset(rig.executor);
				auto delta          = RenderExecutorTestAccess::RuntimeStats(rig.executor);
				delta.slots_checked -= before.slots_checked;
				delta.slots_written -= before.slots_written;
				delta.untouched     -= before.untouched;
				delta.built         -= before.built;
				delta.patched       -= before.patched;
				delta.rewritten     -= before.rewritten;
				return delta;
			};
			const auto snap_300  = snapshot_of(300u, 601u);
			const auto snap_320  = snapshot_of(320u, 602u);
			const auto snap_350  = snapshot_of(350u, 603u);
			const auto snap_310  = snapshot_of(310u, 604u);
			const auto snap_1020 = snapshot_of(1020u, 605u);
			const auto snap_1030 = snapshot_of(1030u, 606u);
			const auto snap_1040 = snapshot_of(1040u, 607u);
			std::array<uint32_t, Roots> bases {};
			const auto init = dispatch(snap_300, bases);
			Check(init.built == 1u && RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u &&
			          bases == std::array<uint32_t, Roots> {0u, 1024u, 2048u},
			      "multi-root table pads intermediate ranges to keep stable bases");
			const auto set = RenderExecutorTestAccess::RuntimeTableSet(rig.executor);
			settle();
			(void)dispatch(snap_300, bases);
			settle();
			const auto grow_1 = dispatch(snap_320, bases);
			Check(grow_1.built == 0u && grow_1.patched == 1u && grow_1.slots_checked == Roots * 20u &&
			          grow_1.slots_written == Roots * 20u && bases == std::array<uint32_t, Roots> {0u, 1024u, 2048u} &&
			          RenderExecutorTestAccess::RuntimeTableSet(rig.executor) == set &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u,
			      "growing within a padded stride patches only new slots in place");
			settle();
			(void)dispatch(snap_320, bases);
			settle();
			const auto grow_2 = dispatch(snap_350, bases);
			Check(grow_2.built == 0u && grow_2.patched == 1u && grow_2.slots_checked == Roots * 30u &&
			          grow_2.slots_written == Roots * 30u && bases == std::array<uint32_t, Roots> {0u, 1024u, 2048u} &&
			          RenderExecutorTestAccess::RuntimeTableSet(rig.executor) == set &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u,
			      "a second incremental growth reuses the same settled descriptor set");
			settle();
			const auto shrink = dispatch(snap_310, bases);
			Check(shrink.built == 0u && shrink.slots_checked == 0u && shrink.slots_written == 0u &&
			          bases == std::array<uint32_t, Roots> {0u, 1024u, 2048u} &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u &&
			          RenderExecutorTestAccess::RuntimeImages(rig.executor).size() == 2048u + 310u,
			      "shrinking within a padded stride keeps bases and trims trailing slots");
			settle();
			renderer.GetTextureCache().UnmapMemory(textures.Address(340u), Stride);
			const auto after_shrink_unmap = dispatch(snap_310, bases);
			Check(after_shrink_unmap.built == 0u && after_shrink_unmap.slots_checked == 0u &&
			          after_shrink_unmap.slots_written == 0u,
			      "unmapping a shrunk slot's backing leaves the active runtime table undisturbed");
			settle();
			const auto near_boundary = dispatch(snap_1020, bases);
			Check(near_boundary.built == 0u && bases == std::array<uint32_t, Roots> {0u, 1024u, 2048u} &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u,
			      "growing up to the padded bucket edge still avoids a state rebuild");
			settle();
			const auto cross_boundary = dispatch(snap_1030, bases);
			Check(cross_boundary.built == 1u && bases == std::array<uint32_t, Roots> {0u, 2048u, 4096u} &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u,
			      "crossing a padded bucket boundary rebuilds the state in place without leaking");
			settle();
			(void)dispatch(snap_1030, bases);
			settle();
			const auto post_cross_grow = dispatch(snap_1040, bases);
			Check(post_cross_grow.built == 0u && post_cross_grow.slots_checked == Roots * 10u &&
			          post_cross_grow.slots_written == Roots * 10u &&
			          bases == std::array<uint32_t, Roots> {0u, 2048u, 4096u} &&
			          RenderExecutorTestAccess::RuntimeStates(rig.executor) == 1u,
			      "further growth in the new bucket patches incrementally in place");
			scheduler.Finish();
			scheduler.Wait(scheduler.CurrentTick());
			RenderExecutorTestAccess::Reset(rig.executor);
		}
		renderer.UnmapMemory(device.address, device.bytes);
	}
	if (g_failures == 0) {
		CheckDepthCopyTableWatch(device.gpu.graphics, device.address, device.bytes);
	}
	return Finish();
}

int RuntimeTablesReplay() {
	g_name = "kyty_shim_runtime_image_table_bindings";
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.runtime_descriptor_arrays) {
		std::fprintf(stderr, "%s: skipped, the device has no variable count descriptor arrays\n", g_name);
		return 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	void* guest = nullptr;
	constexpr uint64_t bytes = 0x100000u;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the run-time table textures");
		return Finish();
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	CheckRuntimeTableBindings(gpu.graphics, address, bytes);
	Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	return Finish();
}

constexpr uint32_t TableCapacity = 256;
constexpr uint32_t SlotCount     = 2 * TableCapacity;
constexpr uint32_t HeadGap       = 16;
constexpr uint32_t MiddleGap     = 8;
constexpr uint32_t Tail          = 4;
constexpr uint32_t ElementCount  = HeadGap + TableCapacity + MiddleGap + TableCapacity + Tail;

std::vector<ImageTableFill> Tables(uint32_t head, uint32_t middle) {
	return {{.base = head, .capacity = TableCapacity, .first_slot = TableCapacity},
	        {.base = head + TableCapacity + middle, .capacity = TableCapacity, .first_slot = 0}};
}

const ImageTableFill* TableOf(std::span<const ImageTableFill> tables, uint32_t element) {
	for (const auto& table: tables) {
		if (element >= table.base && element < table.base + table.capacity) return &table;
	}
	return nullptr;
}

vk::ImageView FakeView(uint64_t value) {
	return vk::ImageView(reinterpret_cast<VkImageView>(static_cast<uintptr_t>(value)));
}

vk::DescriptorSet FakeSet(uint64_t value) {
	return vk::DescriptorSet(reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(value)));
}

vk::DescriptorImageInfo FakeInfo(uint64_t view) {
	return {nullptr, view == 0 ? nullptr : FakeView(view), vk::ImageLayout::eShaderReadOnlyOptimal};
}

struct Fills {
	std::vector<vk::WriteDescriptorSet> gaps;
	std::vector<vk::WriteDescriptorSet> writes;
	std::vector<vk::CopyDescriptorSet>  copies;

	[[nodiscard]] uint64_t Copied() const {
		uint64_t count = 0;
		for (const auto& copy: copies) count += copy.descriptorCount;
		return count;
	}
};

struct HostCase {
	uint32_t                             binding = 3;
	uint32_t                             count   = 0;
	std::vector<ImageTableFill>          tables;
	std::vector<vk::DescriptorImageInfo> images;
	std::vector<vk::DescriptorImageInfo> slot_infos;
	vk::DescriptorSet                    persistent = FakeSet(0xabc000u);

	[[nodiscard]] vk::WriteDescriptorSet Whole() const {
		vk::WriteDescriptorSet whole {};
		whole.dstBinding      = binding;
		whole.descriptorType  = vk::DescriptorType::eSampledImage;
		whole.descriptorCount = count;
		whole.pImageInfo      = images.data();
		return whole;
	}

	[[nodiscard]] Fills Emit(bool writes, std::span<const uint8_t> live) const {
		Fills fills;
		AppendImageTableGaps(Whole(), tables, fills.gaps);
		AppendImageTableFills(Whole(), tables, writes, persistent, slot_infos, live, fills.writes, fills.copies);
		return fills;
	}
};

HostCase MakeHostCase(uint32_t head, uint32_t middle, uint32_t tail) {
	HostCase result;
	result.tables = Tables(head, middle);
	result.count  = head + TableCapacity + middle + TableCapacity + tail;
	result.images.resize(result.count);
	for (uint32_t element = 0; element < result.count; element++) {
		result.images[element] = {nullptr, FakeView(0x100000u + element), vk::ImageLayout::eGeneral};
	}
	result.slot_infos.resize(SlotCount);
	for (uint32_t slot = 0; slot < SlotCount; slot++) {
		result.slot_infos[slot] = FakeInfo(slot % 7 == 0 ? 0 : 0x200000u + slot);
	}
	return result;
}

void VerifyFills(const std::string& name, const HostCase& c, const Fills& fills, bool writes,
                 std::span<const uint8_t> live) {
	struct Source {
		int                            hits        = 0;
		bool                           copy        = false;
		const vk::DescriptorImageInfo* info        = nullptr;
		uint32_t                       src_element = 0;
	};
	std::vector<Source> sources(c.count);
	const auto put_write = [&](const vk::WriteDescriptorSet& write) {
		Check(write.dstBinding == c.binding, name + ": write binding");
		Check(write.descriptorType == vk::DescriptorType::eSampledImage, name + ": write type");
		Check(!write.dstSet, name + ": write set left to the caller");
		Check(write.descriptorCount != 0, name + ": empty write");
		for (uint32_t k = 0; k < write.descriptorCount; k++) {
			const auto element = write.dstArrayElement + k;
			if (element >= c.count) {
				Check(false, name + ": write past the binding", element);
				return;
			}
			sources[element].hits++;
			sources[element].copy = false;
			sources[element].info = write.pImageInfo + k;
		}
	};
	for (const auto& write: fills.gaps) put_write(write);
	for (const auto& write: fills.writes) put_write(write);
	for (const auto& copy: fills.copies) {
		Check(copy.srcSet == c.persistent, name + ": copy source set");
		Check(!copy.dstSet, name + ": copy destination left to the caller");
		Check(copy.srcBinding == c.binding && copy.dstBinding == c.binding, name + ": copy binding");
		Check(copy.srcArrayElement == copy.dstArrayElement, name + ": copy keeps the element");
		Check(copy.descriptorCount != 0, name + ": empty copy");
		for (uint32_t k = 0; k < copy.descriptorCount; k++) {
			const auto element = copy.dstArrayElement + k;
			if (element >= c.count) {
				Check(false, name + ": copy past the binding", element);
				return;
			}
			sources[element].hits++;
			sources[element].copy        = true;
			sources[element].src_element = copy.srcArrayElement + k;
		}
	}
	uint64_t not_alive = 0;
	for (uint32_t element = 0; element < c.count; element++) {
		const auto& source = sources[element];
		Check(source.hits == 1, name + ": element filled exactly once", element);
		const auto* table = TableOf(c.tables, element);
		if (table == nullptr) {
			Check(!source.copy && source.info == &c.images[element], name + ": gap from the binding's infos",
			      element);
			continue;
		}
		const auto slot  = table->first_slot + (element - table->base);
		const bool alive = live.empty() || live[slot] != 0;
		if (!writes || !alive) {
			Check(source.copy && source.src_element == element,
			      name + ": table element copied from the persistent set", element);
			not_alive += writes ? 1 : 0;
		} else {
			Check(!source.copy && source.info == &c.slot_infos[slot], name + ": table element written from its slot",
			      element);
		}
	}
	if (writes) {
		Check(fills.Copied() == not_alive, name + ": only slots not proven alive are copied");
	} else {
		Check(fills.writes.empty(), name + ": copy mode writes no table");
		Check(fills.copies.size() == c.tables.size(), name + ": copy mode has one copy per table");
	}
}

void CheckCopyMode(bool writes) {
	const auto c     = MakeHostCase(HeadGap, MiddleGap, Tail);
	const auto fills = c.Emit(writes, {});
	VerifyFills("copies", c, fills, false, {});
	for (size_t t = 0; t < fills.copies.size() && t < c.tables.size(); t++) {
		Check(fills.copies[t].srcArrayElement == c.tables[t].base &&
		          fills.copies[t].descriptorCount == c.tables[t].capacity,
		      "copies: one whole-capacity copy per table");
	}
}

void CheckGaps() {
	const auto c = MakeHostCase(HeadGap, MiddleGap, Tail);
	Fills      fills;
	AppendImageTableGaps(c.Whole(), c.tables, fills.gaps);
	const std::array<std::pair<uint32_t, uint32_t>, 3> expected {
	    {{0u, HeadGap}, {HeadGap + TableCapacity, MiddleGap}, {ElementCount - Tail, Tail}}};
	Check(fills.gaps.size() == expected.size(), "gaps: a head, a middle and a tail gap");
	for (size_t index = 0; index < fills.gaps.size() && index < expected.size(); index++) {
		const auto& gap = fills.gaps[index];
		Check(gap.dstArrayElement == expected[index].first && gap.descriptorCount == expected[index].second &&
		          gap.pImageInfo == c.images.data() + expected[index].first,
		      "gaps: gap " + std::to_string(index) + " at its element, from the binding's infos");
	}
	const auto full = MakeHostCase(0, 0, 0);
	Fills      none;
	AppendImageTableGaps(full.Whole(), full.tables, none.gaps);
	Check(none.gaps.empty(), "gaps: a binding made only of tables has no gap");
}

void CheckFills() {
	CheckCopyMode(false);
	{
		const auto c     = MakeHostCase(HeadGap, MiddleGap, Tail);
		const auto fills = c.Emit(true, {});
		VerifyFills("writes", c, fills, true, {});
		Check(fills.copies.empty(), "writes: no copies");
		Check(fills.writes.size() == c.tables.size(), "writes: one write per table");
		for (size_t t = 0; t < fills.writes.size() && t < c.tables.size(); t++) {
			Check(fills.writes[t].dstArrayElement == c.tables[t].base &&
			          fills.writes[t].descriptorCount == c.tables[t].capacity &&
			          fills.writes[t].pImageInfo == c.slot_infos.data() + c.tables[t].first_slot,
			      "writes: whole table written from its first slot");
		}
	}
	{
		const auto           c = MakeHostCase(HeadGap, MiddleGap, Tail);
		std::vector<uint8_t> live(SlotCount, 1);
		for (const uint32_t slot: {0u, 3u, 4u, 5u, 255u, 256u, 511u}) live[slot] = 0;
		const auto fills = c.Emit(true, live);
		VerifyFills("fallback", c, fills, true, live);
		Check(fills.writes.size() == 3, "fallback: the runs proven alive are written");
		Check(fills.copies.size() == 5, "fallback: the runs not proven alive are copied");
		Check(fills.Copied() == 7, "fallback: seven slots copied");
	}
	{
		const auto           c = MakeHostCase(0, 0, 0);
		std::vector<uint8_t> live(SlotCount, 0);
		const auto           fills = c.Emit(true, live);
		VerifyFills("no slot alive", c, fills, true, live);
		Check(fills.writes.empty(), "no slot alive: no table writes");
		Check(fills.copies.size() == 2, "no slot alive: one copy per table");
	}
}

void CheckSeeds() {
	const auto  c     = MakeHostCase(HeadGap, MiddleGap, Tail);
	const auto  set   = FakeSet(0xdef000u);
	const auto& table = c.tables[0];
	std::vector<vk::WriteDescriptorSet> writes;
	std::vector<vk::CopyDescriptorSet>  copies;
	AppendImageTableSeed(c.binding, vk::DescriptorType::eSampledImage, table, true, set, c.persistent, c.slot_infos,
	                     writes, copies);
	Check(copies.empty() && writes.size() == 1, "seed writes: one write");
	if (writes.size() == 1) {
		const auto& seed = writes[0];
		Check(seed.dstSet == c.persistent && seed.dstBinding == c.binding && seed.dstArrayElement == table.base &&
		          seed.descriptorCount == table.capacity && seed.descriptorType == vk::DescriptorType::eSampledImage,
		      "seed writes: the table's elements of the persistent set");
		Check(seed.pImageInfo == c.slot_infos.data() + table.first_slot, "seed writes: from the table's first slot");
	}
	writes.clear();
	AppendImageTableSeed(c.binding, vk::DescriptorType::eSampledImage, table, false, set, c.persistent, c.slot_infos,
	                     writes, copies);
	Check(writes.empty() && copies.size() == 1, "seed copies: one copy");
	if (copies.size() == 1) {
		const auto& seed = copies[0];
		Check(seed.srcSet == set && seed.dstSet == c.persistent && seed.srcBinding == c.binding &&
		          seed.dstBinding == c.binding && seed.srcArrayElement == table.base &&
		          seed.dstArrayElement == table.base && seed.descriptorCount == table.capacity,
		      "seed copies: the table's elements from the draw's set into the persistent set");
	}
}

void CheckSetUpdate() {
	const auto                          set        = FakeSet(0x111000u);
	const auto                          persistent = FakeSet(0x222000u);
	std::vector<vk::WriteDescriptorSet> writes(2);
	writes[0].dstBinding = 1;
	writes[1].dstBinding = 2;
	std::vector<vk::WriteDescriptorSet> table_writes(1);
	table_writes[0].dstBinding = 3;
	std::vector<vk::CopyDescriptorSet> copies(1);
	copies[0].srcSet = persistent;
	std::vector<vk::WriteDescriptorSet> slot_set_writes(1);
	slot_set_writes[0].dstSet     = persistent;
	slot_set_writes[0].dstBinding = 4;
	PatchTableSetUpdate(set, writes, table_writes, copies, slot_set_writes);
	Check(writes.size() == 4, "set update: binding, table and slot set writes in one list");
	for (size_t index = 0; index < writes.size(); index++) {
		Check(writes[index].dstBinding == index + 1, "set update: writes in order " + std::to_string(index));
		Check(writes[index].dstSet == (index < 3 ? set : persistent),
		      "set update: write " + std::to_string(index) + " goes to its set");
	}
	Check(copies[0].dstSet == set && copies[0].srcSet == persistent, "set update: copies go to the set");
}

void CheckBindingFills() {
	const auto c           = MakeHostCase(HeadGap, MiddleGap, Tail);
	const int  state_a     = 0;
	const int  state_b     = 0;
	const auto other_set   = FakeSet(0xbbb000u);
	const auto binding_for = [&](const int* state, vk::DescriptorSet persistent) {
		ImageTableBinding binding {
		    .state = state, .persistent = persistent, .slot_infos = c.slot_infos, .whole = c.Whole()};
		for (const auto& table: c.tables) binding.tables[binding.count++] = table;
		return binding;
	};
	const std::vector<ImageTableBinding> bindings {binding_for(&state_a, c.persistent),
	                                               binding_for(&state_a, c.persistent),
	                                               binding_for(&state_b, other_set),
	                                               binding_for(&state_a, c.persistent)};
	std::vector<uint8_t> first_proof(SlotCount, 1);
	first_proof[5] = 0;
	std::vector<const void*> proved;
	const auto               prove = [&](const void* state) {
		proved.push_back(state);
		return proved.size() == 1 ? std::span<const uint8_t> {first_proof} : std::span<const uint8_t> {};
	};
	Fills fills;
	AppendTableBindingFills(bindings, true, prove, fills.writes, fills.copies);
	Check(proved == std::vector<const void*> {&state_a, &state_b, &state_a},
	      "binding fills: a state is proven once per run of its bindings and again after another state");
	Check(fills.copies.size() == 2 && fills.Copied() == 2,
	      "binding fills: the slot the first proof failed is copied in both bindings of its run, and nothing after "
	      "the passing proofs");
	Check(fills.writes.size() == 10, "binding fills: the other runs and tables are written");
	for (const auto& copy: fills.copies) {
		Check(copy.srcSet == c.persistent && copy.dstArrayElement == c.tables[1].base + 5,
		      "binding fills: the failed slot is copied from its binding's persistent set");
	}
	proved.clear();
	Fills copies;
	AppendTableBindingFills(bindings, false, prove, copies.writes, copies.copies);
	Check(proved.empty(), "binding fills: copy mode proves nothing");
	Check(copies.writes.empty() && copies.copies.size() == 8, "binding fills: copy mode copies every table");
	for (size_t index = 0; index < copies.copies.size(); index++) {
		Check(copies.copies[index].srcSet == (index / 2 == 2 ? other_set : c.persistent),
		      "binding fills: each binding copies from its own persistent set");
	}
}

void CheckLiveElements() {
	const std::vector<vk::DescriptorImageInfo> infos {FakeInfo(0x11), FakeInfo(0), FakeInfo(0x22), FakeInfo(0x33),
	                                                  FakeInfo(0x66)};
	const auto views = [](std::initializer_list<uint64_t> handles) {
		std::vector<CachedImageView> result;
		for (const auto handle: handles) result.push_back({.info = {}, .view = FakeView(handle)});
		return result;
	};
	const std::vector<CachedImageView> pinned_image   = views({0x10, 0x11});
	const std::vector<CachedImageView> other_image    = views({0x44, 0x55});
	const std::vector<CachedImageView> reused_handles = views({0x66});
	const std::array<const std::vector<CachedImageView>*, 5> images {&pinned_image, &pinned_image, nullptr,
	                                                                 &other_image, &reused_handles};
	std::vector<uint32_t> asked;
	std::vector<uint8_t>  live;
	MarkLiveTableElements(
	    infos,
	    [&](size_t index) {
		    asked.push_back(static_cast<uint32_t>(index));
		    return images[index];
	    },
	    live);
	const std::array<uint8_t, 5> expected {1, 1, 0, 0, 1};
	const std::array<const char*, 5> reasons {"a view its image lists", "a null view", "an image no longer in its slot",
	                                          "a slot now holding an image that does not list the view",
	                                          "a slot now holding an image that lists the same handle"};
	Check(live.size() == expected.size(), "live elements: one mark per element");
	for (uint32_t index = 0; index < expected.size() && index < live.size(); index++) {
		Check(live[index] == expected[index], std::string("live elements: an element with ") + reasons[index],
		      index);
	}
	Check(std::ranges::find(asked, 1u) == asked.end(), "live elements: a null view needs no image");
}

void CheckLiveSlots() {
	const std::vector<vk::DescriptorImageInfo> infos {FakeInfo(0x11), FakeInfo(0x22), FakeInfo(0), FakeInfo(0x44)};
	const std::vector<uint8_t>                 element_live {1, 0, 1, 1};
	const std::vector<uint32_t>                slots {0, 0, 1, 2, 3, 3, 7, 1};
	const std::vector<vk::DescriptorImageInfo> slot_infos {FakeInfo(0x11), FakeInfo(0x99), FakeInfo(0x22),
	                                                       FakeInfo(0),    FakeInfo(0x44), FakeInfo(0x55),
	                                                       FakeInfo(0x66), FakeInfo(0)};
	const std::vector<uint8_t>                 expected {1, 0, 0, 1, 1, 0, 0, 1};
	const std::array<const char*, 8>           reasons {"the view of its element",
	                                                    "a view that is not its element's",
	                                                    "the view of an element not proven alive",
	                                                    "a null view",
	                                                    "the view of its element",
	                                                    "a view that is not its element's",
	                                                    "an element past the table's elements",
	                                                    "a null view of an element not proven alive"};
	std::vector<uint8_t> live;
	Check(!MarkLiveTableSlots(slots, slot_infos, infos, element_live, live),
	      "live slots: a slot not proven alive is reported");
	Check(live.size() == expected.size(), "live slots: one mark per slot");
	for (uint32_t slot = 0; slot < expected.size() && slot < live.size(); slot++) {
		Check(live[slot] == expected[slot], std::string("live slots: a slot holding ") + reasons[slot], slot);
	}
	const std::vector<uint32_t>                live_slots {0, 3, 2, 3};
	const std::vector<vk::DescriptorImageInfo> live_infos {FakeInfo(0x11), FakeInfo(0x44), FakeInfo(0),
	                                                       FakeInfo(0x44)};
	Check(MarkLiveTableSlots(live_slots, live_infos, infos, element_live, live) &&
	          std::ranges::all_of(live, [](uint8_t mark) { return mark == 1; }),
	      "live slots: every slot proven alive");
}

constexpr std::array DefaultDrivers {vk::DriverId::eMesaRadv, vk::DriverId::eNvidiaProprietary,
                                     vk::DriverId::eAmdProprietary, vk::DriverId::eMesaLlvmpipe,
                                     vk::DriverId::eMoltenvk};

void CheckDriverDefault(const std::string& what) {
	for (const auto driver: DefaultDrivers) {
		const bool expected = driver == vk::DriverId::eMesaRadv;
		Check(TableDescriptorWrites(driver) == expected, what + ": tables are " + (expected ? "written" : "copied") +
		                                                     " on " + vk::to_string(driver));
	}
}

int HostTests() {
	CheckGaps();
	CheckFills();
	CheckSeeds();
	CheckSetUpdate();
	CheckBindingFills();
	CheckLiveElements();
	CheckLiveSlots();
	if (std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES") == nullptr) {
		CheckDriverDefault("KYTY_TABLE_DESCRIPTOR_WRITES unset");
	}
	return Finish();
}

int DefaultSwitch(const char* expected) {
	g_name            = "kyty_shim_descriptor_tables_switch";
	const char* value = std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES");
	Check(value != nullptr && std::strcmp(value, expected) == 0,
	      std::string("run with KYTY_TABLE_DESCRIPTOR_WRITES='") + expected + "'");
	CheckDriverDefault(std::string("KYTY_TABLE_DESCRIPTOR_WRITES='") + expected + "'");
	return Finish();
}

int WritesSwitch(const char* expected) {
	g_name            = "kyty_shim_descriptor_tables_switch";
	const char* value = std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES");
	Check(value != nullptr && std::strcmp(value, expected) == 0,
	      std::string("run with KYTY_TABLE_DESCRIPTOR_WRITES='") + expected + "'");
	for (const auto driver: DefaultDrivers) {
		Check(TableDescriptorWrites(driver), std::string("KYTY_TABLE_DESCRIPTOR_WRITES='") + expected +
		                                         "': tables are written on " + vk::to_string(driver));
	}
	return Finish();
}

int CopiesSwitch() {
	g_name            = "kyty_shim_descriptor_tables_copies";
	const char* value = std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES");
	Check(value != nullptr && std::strcmp(value, "0") == 0, "run with KYTY_TABLE_DESCRIPTOR_WRITES=0");
	for (const auto driver: DefaultDrivers) {
		Check(!TableDescriptorWrites(driver),
		      "KYTY_TABLE_DESCRIPTOR_WRITES=0: tables are copied on " + vk::to_string(driver));
	}
	const bool writes = TableDescriptorWrites(vk::DriverId::eMesaRadv);
	CheckCopyMode(writes);
	return Finish();
}

int BadSwitch() {
	g_name            = "kyty_shim_descriptor_tables_bad";
	const char* value  = std::getenv("KYTY_TABLE_DESCRIPTOR_WRITES");
	const bool  writes = TableDescriptorWrites(vk::DriverId::eMesaRadv);
	std::fprintf(stderr, "%s: KYTY_TABLE_DESCRIPTOR_WRITES=%s did not stop (read as %d)\n", g_name,
	             value == nullptr ? "(unset)" : value, writes ? 1 : 0);
	return 1;
}

constexpr uint32_t ImageCount = 4;

constexpr std::array<std::array<uint32_t, 4>, ImageCount> Texels {
    {{1u, 100u, 200u, 250u}, {17u, 101u, 201u, 250u}, {33u, 102u, 202u, 250u}, {49u, 103u, 203u, 250u}}};

std::string FetchShader() {
	return R"(
               OpCapability Shader
               OpCapability SampledImageArrayDynamicIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %group
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %group BuiltIn WorkgroupId
               OpDecorate %images DescriptorSet 0
               OpDecorate %images Binding 0
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 1
               OpDecorate %texels ArrayStride 16
               OpMemberDecorate %block 0 Offset 0
               OpDecorate %block Block
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %uint3 = OpTypeVector %uint 3
      %uint4 = OpTypeVector %uint 4
       %int2 = OpTypeVector %int 2
      %image = OpTypeImage %uint 2D 0 0 0 1 Unknown
      %count = OpConstant %uint )" +
	       std::to_string(ElementCount) + R"(
      %array = OpTypeArray %image %count
  %array_ptr = OpTypePointer UniformConstant %array
  %image_ptr = OpTypePointer UniformConstant %image
     %images = OpVariable %array_ptr UniformConstant
     %texels = OpTypeRuntimeArray %uint4
      %block = OpTypeStruct %texels
  %block_ptr = OpTypePointer StorageBuffer %block
        %out = OpVariable %block_ptr StorageBuffer
  %texel_ptr = OpTypePointer StorageBuffer %uint4
  %input_ptr = OpTypePointer Input %uint3
      %group = OpVariable %input_ptr Input
       %zero = OpConstant %int 0
     %origin = OpConstantComposite %int2 %zero %zero
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %id = OpLoad %uint3 %group
          %x = OpCompositeExtract %uint %id 0
     %source = OpAccessChain %image_ptr %images %x
     %loaded = OpLoad %image %source
      %texel = OpImageFetch %uint4 %loaded %origin Lod %zero
     %target = OpAccessChain %texel_ptr %out %zero %x
               OpStore %target %texel
               OpReturn
               OpFunctionEnd
)";
}

void Require(bool value, const std::string& what) {
	if (value) return;
	std::fprintf(stderr, "%s: %s\n", g_name, what.c_str());
	std::abort();
}

template <class T>
T Checked(vk::ResultValue<T> result, const char* what) {
	Require(result.result == vk::Result::eSuccess, std::string(what) + " failed: " + vk::to_string(result.result));
	return std::move(result.value);
}

void Checked(vk::Result result, const char* what) {
	Require(result == vk::Result::eSuccess, std::string(what) + " failed: " + vk::to_string(result));
}

int NoDevice(const char* why) {
	const char* required = std::getenv("ANYPS5_REQUIRE_VULKAN");
	Require(required == nullptr || std::strcmp(required, "1") != 0, std::string("ANYPS5_REQUIRE_VULKAN=1 and ") + why);
	std::printf("%s: skipped, %s\n", g_name, why);
	return 77;
}

std::vector<uint32_t> AssembleFetchShader() {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_1);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(FetchShader(), &spirv), "the fetch shader does not assemble: " + messages);
	Require(tools.Validate(spirv), "the fetch shader is not valid SPIR-V: " + messages);
	return spirv;
}

struct DrawDevice {
	vk::Instance       instance;
	vk::PhysicalDevice physical;
	vk::Device         device;
	vk::Queue          queue;
	uint32_t           family = 0;
	std::string        name;
};

int OpenDevice(DrawDevice& out) {
	static const vk::detail::DynamicLoader loader;
	if (!loader.success()) return NoDevice("the Vulkan loader is missing");
	auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
	dispatch.init(loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));
	vk::ApplicationInfo application;
	application.apiVersion = VK_API_VERSION_1_3;
	vk::InstanceCreateInfo instance_info;
	instance_info.pApplicationInfo = &application;
	const auto created             = vk::createInstance(instance_info);
	if (created.result != vk::Result::eSuccess) return NoDevice("no Vulkan 1.3 instance");
	out.instance = created.value;
	dispatch.init(out.instance);

	for (const auto candidate: KytyShimTests::SelectPhysicalDevicesForFixture(
	         Checked(out.instance.enumeratePhysicalDevices(), "device enumeration"))) {
		const auto extensions = Checked(candidate.enumerateDeviceExtensionProperties(), "extension enumeration");
		const bool has_robustness2 = std::ranges::any_of(extensions, [](const vk::ExtensionProperties& extension) {
			return std::strcmp(extension.extensionName.data(), VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0;
		});
		if (!has_robustness2) continue;
		vk::PhysicalDeviceRobustness2FeaturesEXT robustness2;
		vk::PhysicalDeviceFeatures2              features;
		features.pNext = &robustness2;
		candidate.getFeatures2(&features);
		const auto properties = candidate.getProperties();
		const auto families   = candidate.getQueueFamilyProperties();
		const auto compute    = std::ranges::find_if(families, [](const auto& queue) {
			return static_cast<bool>(queue.queueFlags & vk::QueueFlagBits::eCompute);
		});
		if (!robustness2.nullDescriptor || !features.features.shaderSampledImageArrayDynamicIndexing ||
		    compute == families.end() || properties.apiVersion < VK_API_VERSION_1_1 ||
		    properties.limits.maxPerStageDescriptorSampledImages < ElementCount ||
		    properties.limits.maxDescriptorSetSampledImages < ElementCount)
			continue;
		const bool software = properties.deviceType == vk::PhysicalDeviceType::eCpu;
		if (out.physical && !software) continue;
		out.physical = candidate;
		out.family   = static_cast<uint32_t>(compute - families.begin());
		if (software) break;
	}
	if (!out.physical) return NoDevice("no device with nullDescriptor and 540 sampled images per stage");

	const float               priority = 1.0f;
	vk::DeviceQueueCreateInfo queue_info;
	queue_info.queueFamilyIndex = out.family;
	queue_info.queueCount       = 1;
	queue_info.pQueuePriorities = &priority;
	vk::PhysicalDeviceRobustness2FeaturesEXT robustness2;
	robustness2.nullDescriptor = VK_TRUE;
	vk::PhysicalDeviceFeatures2 features;
	features.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
	features.pNext                                           = &robustness2;
	const char* const    extension                           = VK_EXT_ROBUSTNESS_2_EXTENSION_NAME;
	vk::DeviceCreateInfo device_info;
	device_info.pNext                   = &features;
	device_info.queueCreateInfoCount    = 1;
	device_info.pQueueCreateInfos       = &queue_info;
	device_info.enabledExtensionCount   = 1;
	device_info.ppEnabledExtensionNames = &extension;
	out.device                          = Checked(out.physical.createDevice(device_info), "device creation");
	vk::PhysicalDeviceDriverProperties driver;
	vk::PhysicalDeviceProperties2      properties;
	properties.pNext = &driver;
	out.physical.getProperties2(&properties);
	out.name = std::string(properties.properties.deviceName.data()) + " (" + driver.driverName.data() + ", " +
	           driver.driverInfo.data() + ")";
	dispatch.init(out.device);
	out.queue = out.device.getQueue(out.family, 0);
	return 0;
}

struct Expected {
	bool     null  = false;
	uint32_t image = 0;
};

std::string TableIdShader(uint32_t binding, uint32_t count, uint32_t base) {
	return R"(
               OpCapability Shader
               OpCapability SampledImageArrayDynamicIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %group
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %group BuiltIn WorkgroupId
               OpDecorate %images DescriptorSet 0
               OpDecorate %images Binding )" +
	       std::to_string(binding) + R"(
               OpDecorate %out DescriptorSet 1
               OpDecorate %out Binding 0
               OpDecorate %ids ArrayStride 4
               OpMemberDecorate %block 0 Offset 0
               OpDecorate %block Block
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
      %uint3 = OpTypeVector %uint 3
     %float4 = OpTypeVector %float 4
       %int2 = OpTypeVector %int 2
      %image = OpTypeImage %float 2D 0 0 0 1 Unknown
      %count = OpConstant %uint )" +
	       std::to_string(count) + R"(
      %array = OpTypeArray %image %count
  %array_ptr = OpTypePointer UniformConstant %array
  %image_ptr = OpTypePointer UniformConstant %image
     %images = OpVariable %array_ptr UniformConstant
        %ids = OpTypeRuntimeArray %uint
      %block = OpTypeStruct %ids
  %block_ptr = OpTypePointer StorageBuffer %block
        %out = OpVariable %block_ptr StorageBuffer
     %id_ptr = OpTypePointer StorageBuffer %uint
  %input_ptr = OpTypePointer Input %uint3
      %group = OpVariable %input_ptr Input
       %zero = OpConstant %int 0
        %one = OpConstant %int 1
       %base = OpConstant %uint )" +
	       std::to_string(base) + R"(
      %scale = OpConstant %float 255
       %half = OpConstant %float 0.5
      %eight = OpConstant %uint 8
    %origin0 = OpConstantComposite %int2 %zero %zero
    %origin1 = OpConstantComposite %int2 %one %zero
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %id = OpLoad %uint3 %group
          %x = OpCompositeExtract %uint %id 0
      %index = OpIAdd %uint %x %base
     %source = OpAccessChain %image_ptr %images %index
     %loaded = OpLoad %image %source
         %t0 = OpImageFetch %float4 %loaded %origin0 Lod %zero
         %t1 = OpImageFetch %float4 %loaded %origin1 Lod %zero
         %r0 = OpCompositeExtract %float %t0 0
         %r1 = OpCompositeExtract %float %t1 0
         %s0 = OpFMul %float %r0 %scale
         %s1 = OpFMul %float %r1 %scale
         %a0 = OpFAdd %float %s0 %half
         %a1 = OpFAdd %float %s1 %half
         %u0 = OpConvertFToU %uint %a0
         %u1 = OpConvertFToU %uint %a1
         %hi = OpShiftLeftLogical %uint %u1 %eight
          %v = OpBitwiseOr %uint %u0 %hi
     %target = OpAccessChain %id_ptr %out %zero %x
               OpStore %target %v
               OpReturn
               OpFunctionEnd
)";
}

struct FailFirstFixedTableSet {
	inline static PFN_vkAllocateDescriptorSets original = nullptr;
	inline static uint32_t calls = 0;

	FailFirstFixedTableSet() {
		original = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateDescriptorSets;
		calls = 0;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateDescriptorSets = Allocate;
	}

	~FailFirstFixedTableSet() { VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateDescriptorSets = original; }

	static VKAPI_ATTR VkResult VKAPI_CALL Allocate(VkDevice device, const VkDescriptorSetAllocateInfo* info,
	                                              VkDescriptorSet* sets) {
		if (++calls == 1) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		return original(device, info, sets);
	}
};

void CheckFixedTableRingRecovery(GraphicContext& graphics) {
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eSampledImage, 512,
	                                              vk::ShaderStageFlagBits::eCompute};
	const auto layout = Checked(graphics.device.createDescriptorSetLayout({.bindingCount = 1, .pBindings = &binding}),
	                            "descriptor pressure layout");
	DescriptorHeap::RegisterLayout(layout, std::span(&binding, 1));
	{
		RenderContext context(graphics);
		auto& executor = context.GetRenderExecutor();
		auto& timeline = context.GetCommandScheduler().GetMasterSemaphore();
		using Access = RenderExecutorTestAccess;
		const auto pending = timeline.CurrentTick();
		Require(Access::AllocateFixedTableRing(executor, 1, 1, 0, layout), "old completed set exists");
		Require(Access::AllocateFixedTableRing(executor, 2, 2, pending, layout), "unfinished set exists");
		Require(Access::AllocateFixedTableRing(executor, 3, 4, 0, layout), "active table set exists");
		Access::FinishFixedTablePreparations(executor, 3);
		{
			const FailFirstFixedTableSet failure;
			Check(Access::AllocateFixedTableRing(executor, 4, 5, pending, layout),
			      "set allocation retries after reclaiming an old completed ring");
			Check(FailFirstFixedTableSet::calls == 2, "one bounded pressure retry");
		}
		Check(Access::FixedTableRingCount(executor, 1) == 0, "completed inactive ring released");
		Check(Access::FixedTableRingCount(executor, 2) == 1, "uncompleted ring retained");
		Check(Access::FixedTableRingCount(executor, 3) == 1, "currently prepared table retained");
	}
	graphics.device.destroyDescriptorSetLayout(layout);
}

int FixedTablesContent() {
	g_name = "kyty_shim_fixed_image_table_content";
	constexpr uint32_t Images = 600, Slots = 300, Capacity = 512, Programs = 8, Rounds = 4;
	RuntimeTableDevice device;
	if (const auto code = device.Open(RuntimeTableTextures::Bytes(Images) + 0x20000u); code != 0) return code == 77 ? 77 : Finish();
	CheckFixedTableRingRecovery(device.gpu.graphics);
	{
		RenderContext renderer(device.gpu.graphics);
		renderer.MapMemory(device.address, device.bytes);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto&                      executor = renderer.GetRenderExecutor();
		const auto                 vk_device = device.gpu.graphics.device;
		const RuntimeTableTextures textures(device.address + 0x20000u, Images);
		for (uint32_t index = 0; index < Images; ++index) {
			auto* texels = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(textures.Address(index)));
			texels[0]    = static_cast<uint8_t>(index & 0xffu);
			texels[1]    = static_cast<uint8_t>(index >> 8u);
		}
		const auto table_of = [&](uint32_t multiplier, uint32_t shift, uint64_t slots_id, uint64_t base) {
			IR::ImageTableSnapshot table {.base = base, .size = uint64_t {Slots} * 32u, .slots_id = slots_id};
			table.slots.push_back(IR::DescriptorValue {.dword_count = 8u});
			for (uint32_t slot = 1; slot < Slots; ++slot) table.slots.push_back(textures.values[(slot * multiplier + shift) % Images]);
			return std::make_shared<const IR::ImageTableSnapshot>(std::move(table));
		};
		const std::array tables {table_of(7u, 0u, 61u, device.address), table_of(13u, 5u, 62u, device.address + 0x1000u)};
		const auto expected = [&](uint32_t table, uint32_t slot) {
			return table == 0u ? (slot * 7u) % Images : (slot * 13u + 5u) % Images;
		};
		IR::ImageResource root;
		root.resource_class   = IR::ImageResourceClass::Sampled;
		root.numeric_class    = Prospero::TextureNumericClass::Float;
		root.dimension        = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		root.read             = true;
		root.table            = 0;
		root.table_capacity   = Capacity;
		root.descriptor_index = 0;
		const auto kind       = *IR::DescriptorBindingForImage(root);
		const auto binding    = IR::NativeBinding(ShaderType::Compute, kind);
		const vk::DescriptorSetLayoutBinding out_binding {0u, vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute};
		const auto out_layout = Checked(vk_device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &out_binding}), "output layout");
		const vk::DescriptorPoolSize out_size {vk::DescriptorType::eStorageBuffer, Programs};
		const auto out_pool = Checked(vk_device.createDescriptorPool({.maxSets = Programs, .poolSizeCount = 1u, .pPoolSizes = &out_size}),
		                              "output pool");
		const auto memory_types = device.gpu.graphics.physical_device.getMemoryProperties();
		struct Program {
			std::unique_ptr<ShaderModule> module;
			vk::DescriptorSetLayout       set_layout;
			vk::PipelineLayout            layout;
			vk::ShaderModule              shader;
			vk::Pipeline                  pipeline;
			PipelineCache::Pipeline       binding;
			vk::Buffer                    out;
			vk::DeviceMemory              memory;
			uint32_t*                     ids = nullptr;
			vk::DescriptorSet             out_set;
			IR::ResourceSnapshot          snapshot;
			PreparedBindings              prepared;
			uint32_t                      table = 0;
		};
		std::vector<Program> programs(Programs);
		for (uint32_t index = 0; index < Programs; ++index) {
			auto&      program = programs[index];
			const auto base    = 1u + index;
			program.table      = index < 6u ? 0u : 1u;
			auto own           = root;
			own.table_descriptor_base = base;
			program.module             = std::make_unique<ShaderModule>();
			program.module->info.stage = ShaderType::Compute;
			program.module->info.info.images.push_back(own);
			program.module->info.bindings.descriptor_counts[static_cast<size_t>(kind)] = base + Capacity;
			program.module->info.bindings.descriptor_mask = uint64_t {1} << static_cast<size_t>(kind);
			program.snapshot = {.images = {IR::DescriptorValue {.dword_count = 8u}}, .image_tables = {tables[program.table]}};
			const vk::DescriptorSetLayoutBinding set_binding {binding, vk::DescriptorType::eSampledImage, base + Capacity,
			                                                  vk::ShaderStageFlagBits::eCompute};
			program.set_layout = Checked(vk_device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &set_binding}), "set layout");
			DescriptorHeap::RegisterLayout(program.set_layout, std::span(&set_binding, 1u));
			const std::array layouts {program.set_layout, out_layout};
			program.layout = Checked(
			    vk_device.createPipelineLayout({.setLayoutCount = static_cast<uint32_t>(layouts.size()), .pSetLayouts = layouts.data()}),
			    "pipeline layout");
			spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_1);
			std::vector<uint32_t> spirv;
			Require(tools.Assemble(TableIdShader(binding, base + Capacity, base), &spirv) && tools.Validate(spirv),
			        "the table id shader assembles");
			program.shader = Checked(vk_device.createShaderModule({.codeSize = spirv.size() * sizeof(uint32_t), .pCode = spirv.data()}),
			                         "shader module");
			vk::ComputePipelineCreateInfo pipeline_info;
			pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
			pipeline_info.stage.module = program.shader;
			pipeline_info.stage.pName  = "main";
			pipeline_info.layout       = program.layout;
			program.pipeline = Checked(vk_device.createComputePipeline(nullptr, pipeline_info), "pipeline");
			program.binding  = {.pipeline_layout = program.layout, .descriptor_set_layout = program.set_layout,
			                    .push_stages = vk::ShaderStageFlagBits::eCompute};
			program.out      = Checked(vk_device.createBuffer({.size = Slots * 4u, .usage = vk::BufferUsageFlagBits::eStorageBuffer}),
			                           "output buffer");
			const auto needs = vk_device.getBufferMemoryRequirements(program.out);
			const auto host  = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
			for (uint32_t type = 0; type < memory_types.memoryTypeCount && !program.memory; ++type) {
				if ((needs.memoryTypeBits >> type & 1u) != 0u && (memory_types.memoryTypes[type].propertyFlags & host) == host) {
					program.memory = Checked(vk_device.allocateMemory({.allocationSize = needs.size, .memoryTypeIndex = type}), "output memory");
				}
			}
			Require(static_cast<bool>(program.memory), "host visible memory for the output");
			Checked(vk_device.bindBufferMemory(program.out, program.memory, 0), "output binding");
			program.ids = static_cast<uint32_t*>(Checked(vk_device.mapMemory(program.memory, 0, VK_WHOLE_SIZE), "output mapping"));
			program.out_set = Checked(vk_device.allocateDescriptorSets({.descriptorPool = out_pool, .descriptorSetCount = 1u,
			                                                            .pSetLayouts = &out_layout}),
			                          "output set")
			                      .front();
			const vk::DescriptorBufferInfo out_info {program.out, 0u, VK_WHOLE_SIZE};
			const vk::WriteDescriptorSet   out_write {.dstSet = program.out_set, .dstBinding = 0u, .descriptorCount = 1u,
			                                          .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &out_info};
			vk_device.updateDescriptorSets(1, &out_write, 0, nullptr);
		}
		for (uint32_t round = 0; round < Rounds; ++round) {
			for (auto& program: programs) std::fill_n(program.ids, Slots, 0xffffffffu);
			const auto before = RenderExecutorTestAccess::RuntimeStats(executor);
			for (auto& program: programs) {
				const ShaderStageRuntime stage {program.module.get(), &program.snapshot};
				executor.PrepareBindings(stage, program.prepared);
				executor.RebindImages(program.prepared);
				std::array stages {&program.prepared};
				executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, program.binding, stages);
				const auto command = scheduler.Current().Handle();
				command.bindPipeline(vk::PipelineBindPoint::eCompute, program.pipeline);
				command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, program.layout, 1u, 1u, &program.out_set, 0u, nullptr);
				command.dispatch(Slots, 1u, 1u);
				vk::MemoryBarrier barrier;
				barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
				barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
				command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
				                        nullptr, 0, nullptr);
				RenderExecutorTestAccess::Reset(executor);
			}
			const auto tick = scheduler.CurrentTick();
			scheduler.Flush();
			scheduler.Wait(tick);
			const auto after = RenderExecutorTestAccess::RuntimeStats(executor);
			for (uint32_t index = 0; index < Programs; ++index) {
				const auto& program = programs[index];
				uint32_t    wrong   = 0;
				for (uint32_t slot = 1; slot < Slots; ++slot) {
					if (program.ids[slot] != expected(program.table, slot) && wrong++ < 3u) {
						std::fprintf(stderr, "%s: round %u program %u (base %u, table %u) slot %u read texture %u, expected %u\n", g_name,
						             round, index, 1u + index, program.table, slot, program.ids[slot], expected(program.table, slot));
					}
				}
				Check(wrong == 0u, "every program reads the texture of each slot of its own table at its own base, round " +
				                       std::to_string(round) + ", program " + std::to_string(index));
			}
			if (round != 0u) {
				Check(after.fixed_reused - before.fixed_reused == Programs, "every later preparation reuses a shared state");
			}
		}
		Check(RenderExecutorTestAccess::TableStates(executor) == 2u, "two tables read through the same view keep two states");
		scheduler.Finish();
		scheduler.Wait(scheduler.CurrentTick());
		RenderExecutorTestAccess::Reset(executor);
		for (auto& program: programs) {
			vk_device.destroyPipeline(program.pipeline);
			vk_device.destroyShaderModule(program.shader);
			vk_device.destroyPipelineLayout(program.layout);
			vk_device.destroyDescriptorSetLayout(program.set_layout);
			vk_device.unmapMemory(program.memory);
			vk_device.destroyBuffer(program.out);
			vk_device.freeMemory(program.memory);
		}
		vk_device.destroyDescriptorPool(out_pool);
		vk_device.destroyDescriptorSetLayout(out_layout);
		renderer.UnmapMemory(device.address, device.bytes);
	}
	if (g_failures == 0) {
		RenderContext    renderer(device.gpu.graphics);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		ImageInfo info {};
		info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
		info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
		info.type            = Prospero::ImageType::kColor2D;
		info.extent          = vk::Extent3D {4u, 4u, 1u};
		info.resources       = {2u, 1u};
		info.pitch           = 64u;
		info.bytes_per_block = 4u;
		info.UpdateSize();
		info.data = {};

		std::atomic<uint32_t> version {0};
		const auto stages = vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader;
		{
			Image image(device.gpu.graphics, scheduler, info);
			image.version       = &version;
			image.version_index = 1u;
			const auto xfer = image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eTransferRead,
			                                    vk::PipelineStageFlagBits2::eTransfer, std::nullopt);
			Check(!xfer.empty(), "initial transition to transfer read emits a barrier");
			const auto read = image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
			                                    stages, std::nullopt);
			if (device.gpu.graphics.unified_image_layouts_enabled) {
				Check(read.empty(), "unified image layouts merge shader read with transfer read");
				Check(image.Settled(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead),
				      "merged transfer and shader reader access stays ReadReady and Settled");
			}
			const auto head_before = Image::change_journal.Head();
			const auto repeat = image.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
			                                      stages, std::nullopt);
			Check(repeat.empty() && Image::change_journal.Head() == head_before,
			      "repeated shader read emits no barrier and no Image::change_journal push");

			Image partial(device.gpu.graphics, scheduler, info);
			partial.version       = &version;
			partial.version_index = 2u;
			const auto mip0 = partial.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
			                                      stages, ImageSubresourceRange {0u, 1u, 0u, 1u});
			Check(!mip0.empty() && partial.backing.subresource_states.size() == 2u,
			      "partial mip0 transition splits subresource states");
			const auto mip1 = partial.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
			                                      stages, ImageSubresourceRange {1u, 1u, 0u, 1u});
			Check(!mip1.empty() && partial.backing.subresource_states.empty() &&
			          partial.Settled(partial.ReadLayout(), vk::AccessFlagBits2::eShaderRead),
			      "matching partial mip transitions coalesce to uniform Settled state");
			const auto partial_head = Image::change_journal.Head();
			const auto partial_repeat =
			    partial.GetBarriers(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, stages,
			                        ImageSubresourceRange {0u, 1u, 0u, 1u});
			Check(partial_repeat.empty() && partial.backing.subresource_states.empty() &&
			          Image::change_journal.Head() == partial_head,
			      "repeated partial shader read stays coalesced with no Image::change_journal push");
		}
		scheduler.Finish();
		scheduler.Wait(scheduler.CurrentTick());
	}
	return Finish();
}

int DrawTables() {
	g_name           = "kyty_shim_descriptor_tables_draw";
	const auto spirv = AssembleFetchShader();
	DrawDevice gpu;
	if (const auto skipped = OpenDevice(gpu); skipped != 0) return skipped;
	const auto device = gpu.device;

	const auto memory_types = gpu.physical.getMemoryProperties();
	const auto allocate     = [&](const vk::MemoryRequirements& needs, vk::MemoryPropertyFlags flags) {
		for (uint32_t type = 0; type < memory_types.memoryTypeCount; type++) {
			if ((needs.memoryTypeBits >> type & 1u) == 0u ||
			    (memory_types.memoryTypes[type].propertyFlags & flags) != flags)
				continue;
			vk::MemoryAllocateInfo info;
			info.allocationSize  = needs.size;
			info.memoryTypeIndex = type;
			return Checked(device.allocateMemory(info), "memory allocation");
		}
		Require(false, "the device has no memory type for the test");
		return vk::DeviceMemory {};
	};

	vk::CommandPoolCreateInfo pool_info;
	pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	pool_info.queueFamilyIndex = gpu.family;
	const auto command_pool    = Checked(device.createCommandPool(pool_info), "command pool creation");
	vk::CommandBufferAllocateInfo command_info;
	command_info.commandPool        = command_pool;
	command_info.commandBufferCount = 1;
	const auto command = Checked(device.allocateCommandBuffers(command_info), "command allocation").front();
	const auto submit  = [&](const auto& record, const char* what) {
		Checked(command.reset(), "command reset");
		vk::CommandBufferBeginInfo begin;
		begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
		Checked(command.begin(begin), "command begin");
		record();
		Checked(command.end(), "command end");
		vk::SubmitInfo info;
		info.commandBufferCount = 1;
		info.pCommandBuffers    = &command;
		Checked(gpu.queue.submit(1, &info, nullptr), what);
		Checked(device.waitIdle(), what);
	};

	constexpr auto                           Format = vk::Format::eR8G8B8A8Uint;
	const vk::ImageSubresourceRange          whole {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
	std::array<vk::Image, ImageCount>        images;
	std::array<vk::DeviceMemory, ImageCount> image_memory;
	std::array<vk::ImageView, ImageCount>    views;
	for (uint32_t index = 0; index < ImageCount; index++) {
		vk::ImageCreateInfo image_info;
		image_info.imageType   = vk::ImageType::e2D;
		image_info.format      = Format;
		image_info.extent      = vk::Extent3D {1u, 1u, 1u};
		image_info.mipLevels   = 1;
		image_info.arrayLayers = 1;
		image_info.samples     = vk::SampleCountFlagBits::e1;
		image_info.usage       = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
		images[index]          = Checked(device.createImage(image_info), "image creation");
		image_memory[index]    = allocate(device.getImageMemoryRequirements(images[index]), {});
		Checked(device.bindImageMemory(images[index], image_memory[index], 0), "image binding");
		vk::ImageViewCreateInfo view_info;
		view_info.image            = images[index];
		view_info.viewType         = vk::ImageViewType::e2D;
		view_info.format           = Format;
		view_info.subresourceRange = whole;
		views[index]               = Checked(device.createImageView(view_info), "view creation");
	}
	const auto clear_images = [&] {
		for (uint32_t index = 0; index < ImageCount; index++) {
			vk::ImageMemoryBarrier barrier;
			barrier.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
			barrier.oldLayout           = vk::ImageLayout::eUndefined;
			barrier.newLayout           = vk::ImageLayout::eTransferDstOptimal;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.image               = images[index];
			barrier.subresourceRange    = whole;
			command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer, {},
			                        0, nullptr, 0, nullptr, 1, &barrier);
			vk::ClearColorValue color {};
			color.setUint32(Texels[index]);
			command.clearColorImage(images[index], vk::ImageLayout::eTransferDstOptimal, &color, 1, &whole);
			barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
			barrier.oldLayout     = vk::ImageLayout::eTransferDstOptimal;
			barrier.newLayout     = vk::ImageLayout::eShaderReadOnlyOptimal;
			command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
			                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
		}
	};
	submit(clear_images, "the image clears");

	constexpr vk::DeviceSize OutputBytes = vk::DeviceSize {ElementCount} * 16u;
	vk::BufferCreateInfo     buffer_info;
	buffer_info.size         = OutputBytes;
	buffer_info.usage        = vk::BufferUsageFlagBits::eStorageBuffer;
	const auto output        = Checked(device.createBuffer(buffer_info), "buffer creation");
	const auto output_memory = allocate(device.getBufferMemoryRequirements(output),
	                                    vk::MemoryPropertyFlagBits::eHostVisible |
	                                        vk::MemoryPropertyFlagBits::eHostCoherent);
	Checked(device.bindBufferMemory(output, output_memory, 0), "buffer binding");
	auto* texels =
	    static_cast<uint32_t*>(Checked(device.mapMemory(output_memory, 0, VK_WHOLE_SIZE), "buffer mapping"));

	std::array<vk::DescriptorSetLayoutBinding, 2> bindings;
	bindings[0].binding         = 0;
	bindings[0].descriptorType  = vk::DescriptorType::eSampledImage;
	bindings[0].descriptorCount = ElementCount;
	bindings[0].stageFlags      = vk::ShaderStageFlagBits::eCompute;
	bindings[1].binding         = 1;
	bindings[1].descriptorType  = vk::DescriptorType::eStorageBuffer;
	bindings[1].descriptorCount = 1;
	bindings[1].stageFlags      = vk::ShaderStageFlagBits::eCompute;
	vk::DescriptorSetLayoutCreateInfo set_layout_info;
	set_layout_info.bindingCount = static_cast<uint32_t>(bindings.size());
	set_layout_info.pBindings    = bindings.data();
	const auto set_layout = Checked(device.createDescriptorSetLayout(set_layout_info), "set layout creation");
	constexpr uint32_t                          SetCount = 12;
	const std::array<vk::DescriptorPoolSize, 2> sizes {
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, ElementCount * SetCount},
	    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, SetCount}};
	vk::DescriptorPoolCreateInfo descriptor_pool_info;
	descriptor_pool_info.maxSets       = SetCount;
	descriptor_pool_info.poolSizeCount = static_cast<uint32_t>(sizes.size());
	descriptor_pool_info.pPoolSizes    = sizes.data();
	const auto descriptor_pool = Checked(device.createDescriptorPool(descriptor_pool_info), "descriptor pool creation");
	const auto new_set = [&] {
		vk::DescriptorSetAllocateInfo info;
		info.descriptorPool     = descriptor_pool;
		info.descriptorSetCount = 1;
		info.pSetLayouts        = &set_layout;
		return Checked(device.allocateDescriptorSets(info), "set allocation").front();
	};

	vk::PipelineLayoutCreateInfo layout_info;
	layout_info.setLayoutCount = 1;
	layout_info.pSetLayouts    = &set_layout;
	const auto pipeline_layout = Checked(device.createPipelineLayout(layout_info), "pipeline layout creation");
	vk::ShaderModuleCreateInfo module_info;
	module_info.codeSize = spirv.size() * sizeof(uint32_t);
	module_info.pCode    = spirv.data();
	const auto module    = Checked(device.createShaderModule(module_info), "module creation");
	vk::ComputePipelineCreateInfo pipeline_info;
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = module;
	pipeline_info.stage.pName  = "main";
	pipeline_info.layout       = pipeline_layout;
	const auto pipeline = Checked(device.createComputePipeline(nullptr, pipeline_info), "pipeline creation");

	const auto tables = Tables(HeadGap, MiddleGap);
	const auto info   = [&](const Expected& value) {
		return vk::DescriptorImageInfo {nullptr, value.null ? nullptr : views[value.image],
		                                vk::ImageLayout::eShaderReadOnlyOptimal};
	};
	std::vector<Expected> slot_values(SlotCount);
	for (uint32_t slot = 0; slot < SlotCount; slot++) {
		slot_values[slot] = {.null = slot % 9 == 0, .image = (slot * 7u + slot / 13u) % ImageCount};
	}
	std::vector<Expected> element_values(ElementCount);
	for (uint32_t element = 0; element < ElementCount; element++) {
		element_values[element] = {.null = false, .image = (element * 3u + 1u) % ImageCount};
	}
	std::vector<vk::DescriptorImageInfo> slot_infos(SlotCount);
	std::vector<vk::DescriptorImageInfo> element_infos(ElementCount);
	std::vector<vk::DescriptorImageInfo> rebuilt_infos(ElementCount);
	const auto refresh_infos = [&] {
		for (uint32_t slot = 0; slot < SlotCount; slot++) slot_infos[slot] = info(slot_values[slot]);
		for (uint32_t element = 0; element < ElementCount; element++) {
			element_infos[element] = info(element_values[element]);
			const auto* table      = TableOf(tables, element);
			rebuilt_infos[element] =
			    table == nullptr ? element_infos[element] : slot_infos[table->first_slot + element - table->base];
		}
	};
	refresh_infos();
	const vk::DescriptorBufferInfo output_info {output, 0, VK_WHOLE_SIZE};
	vk::WriteDescriptorSet         binding_write {};
	binding_write.dstBinding      = 0;
	binding_write.descriptorType  = vk::DescriptorType::eSampledImage;
	binding_write.descriptorCount = ElementCount;
	binding_write.pImageInfo      = element_infos.data();
	vk::WriteDescriptorSet output_write {};
	output_write.dstBinding      = 1;
	output_write.descriptorCount = 1;
	output_write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	output_write.pBufferInfo     = &output_info;

	const auto update = [&](vk::DescriptorSet set, std::vector<vk::WriteDescriptorSet> writes,
	                        std::span<const vk::WriteDescriptorSet> table_writes,
	                        std::vector<vk::CopyDescriptorSet>      copies,
	                        std::span<const vk::WriteDescriptorSet> slot_set_writes) {
		writes.push_back(output_write);
		PatchTableSetUpdate(set, writes, table_writes, copies, slot_set_writes);
		device.updateDescriptorSets(static_cast<uint32_t>(writes.size()), writes.data(),
		                            static_cast<uint32_t>(copies.size()), copies.data());
	};
	const auto fill = [&](vk::DescriptorSet set, bool writes, vk::DescriptorSet persistent,
	                      std::span<const uint8_t> live, std::span<const vk::WriteDescriptorSet> slot_set_writes,
	                      const std::string& what) {
		Fills fills;
		AppendImageTableGaps(binding_write, tables, fills.gaps);
		AppendImageTableFills(binding_write, tables, writes, persistent, slot_infos, live, fills.writes, fills.copies);
		uint64_t not_alive = 0;
		for (const auto mark: live) not_alive += mark == 0 ? 1u : 0u;
		if (writes) {
			Check(fills.Copied() == not_alive, what + ": only slots not proven alive are copied");
			Check(!fills.writes.empty(), what + ": tables are written");
		} else {
			Check(fills.writes.empty() && fills.copies.size() == tables.size(), what + ": each table is one copy");
		}
		update(set, fills.gaps, fills.writes, fills.copies, slot_set_writes);
	};

	uint32_t   runs    = 0;
	uint32_t   checked = 0;
	const auto run     = [&](vk::DescriptorSet set, const std::string& what) {
		std::memset(texels, 0xff, OutputBytes);
		const auto dispatch = [&] {
			command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
			command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &set, 0, nullptr);
			command.dispatch(ElementCount, 1, 1);
		};
		submit(dispatch, what.c_str());
		runs++;
		uint32_t wrong = 0;
		for (uint32_t element = 0; element < ElementCount; element++) {
			const auto* table = TableOf(tables, element);
			const auto  expected =
			    table == nullptr ? element_values[element] : slot_values[table->first_slot + element - table->base];
			const auto* got = texels + size_t {element} * 4u;
			const bool  ok  = expected.null ? got[0] == 0u && got[1] == 0u && got[2] == 0u &&
			                                    (got[3] == 0u || got[3] == 1u)
			                                  : std::equal(got, got + 4, Texels[expected.image].begin());
			if (!ok && wrong++ < 4) {
				std::fprintf(stderr, "%s: %s: element %u holds (%u %u %u %u), expected %s %u\n", g_name,
				             what.c_str(), element, got[0], got[1], got[2], got[3],
				             expected.null ? "null" : "image", expected.image);
			}
			checked++;
		}
		Check(wrong == 0, what + ": " + std::to_string(wrong) + " of " + std::to_string(ElementCount) +
		                      " elements differ from the host copy");
	};

	const auto rebuilt = new_set();
	{
		auto rebuilt_write       = binding_write;
		rebuilt_write.pImageInfo = rebuilt_infos.data();
		update(rebuilt, {rebuilt_write}, {}, {}, {});
	}
	run(rebuilt, "the draw that rebuilt its tables");
	const auto copy_persistent  = new_set();
	const auto write_persistent = new_set();
	{
		std::vector<vk::WriteDescriptorSet> seed_writes;
		std::vector<vk::CopyDescriptorSet>  seed_copies;
		for (const auto& table: tables) {
			AppendImageTableSeed(0, vk::DescriptorType::eSampledImage, table, false, rebuilt, copy_persistent,
			                     slot_infos, seed_writes, seed_copies);
			AppendImageTableSeed(0, vk::DescriptorType::eSampledImage, table, true, rebuilt, write_persistent,
			                     slot_infos, seed_writes, seed_copies);
		}
		device.updateDescriptorSets(static_cast<uint32_t>(seed_writes.size()), seed_writes.data(),
		                            static_cast<uint32_t>(seed_copies.size()), seed_copies.data());
	}

	const auto copied  = new_set();
	const auto written = new_set();
	const auto mixed   = new_set();
	fill(copied, false, copy_persistent, {}, {}, "copy mode");
	run(copied, "copy mode");
	fill(written, true, write_persistent, {}, {}, "write mode");
	run(written, "write mode");
	std::vector<uint8_t> live(SlotCount, 1);
	for (const uint32_t slot: {0u, 1u, 2u, 100u, 255u, 256u, 400u, 511u}) live[slot] = 0;
	for (uint32_t slot = 300; slot < 310; slot++) live[slot] = 0;
	fill(mixed, true, write_persistent, live, {}, "write mode with slots not proven alive");
	run(mixed, "write mode with slots not proven alive");

	const std::array<uint32_t, 3> changed_slots {9u, 300u, 511u};
	Require(slot_values[9].null && !slot_values[300].null && !slot_values[511].null,
	        "the changed slots are a null slot and two image slots");
	slot_values[9]   = {.null = false, .image = 1u};
	slot_values[300] = {.null = true, .image = 0u};
	slot_values[511] = {.null = false, .image = (slot_values[511].image + 2u) % ImageCount};
	refresh_infos();
	const auto slot_writes = [&](vk::DescriptorSet set, std::span<const uint32_t> slots) {
		std::vector<vk::WriteDescriptorSet> result;
		for (const auto slot: slots) {
			const auto& table     = slot >= TableCapacity ? tables[0] : tables[1];
			auto        write     = binding_write;
			write.dstSet          = set;
			write.dstArrayElement = table.base + slot - table.first_slot;
			write.descriptorCount = 1;
			write.pImageInfo      = slot_infos.data() + slot;
			result.push_back(write);
		}
		return result;
	};
	const auto copied_again  = new_set();
	const auto written_again = new_set();
	const auto mixed_again   = new_set();
	fill(copied_again, false, copy_persistent, {}, slot_writes(copy_persistent, changed_slots),
	     "copy mode after a null, an image and a view-to-null change");
	run(copied_again, "copy mode after three slots changed");
	std::vector<uint8_t> live_again(SlotCount, 1);
	for (const auto slot: changed_slots) live_again[slot] = 0;
	live_again[10] = 0;
	fill(mixed_again, true, write_persistent, live_again, slot_writes(write_persistent, changed_slots),
	     "write mode after three slots changed, the changed slots not proven alive");
	run(mixed_again, "write mode after three slots changed, the changed slots not proven alive");
	fill(written_again, true, write_persistent, {}, {}, "write mode after three slots changed");
	run(written_again, "write mode after three slots changed");
	for (const auto set: {copied, written}) {
		const auto catch_up = slot_writes(set, changed_slots);
		device.updateDescriptorSets(static_cast<uint32_t>(catch_up.size()), catch_up.data(), 0, nullptr);
	}
	run(copied, "the copy mode set caught up with the three changed slots");
	run(written, "the write mode set caught up with the three changed slots");
	const auto full_slots = slot_values;
	std::vector<uint32_t> removed;
	for (uint32_t slot = TableCapacity / 2; slot < TableCapacity; ++slot) {
		if (slot_values[slot].null) continue;
		slot_values[slot].null = true;
		removed.push_back(slot);
	}
	refresh_infos();
	const auto copy_shrunk = new_set();
	const auto write_shrunk = new_set();
	fill(copy_shrunk, false, copy_persistent, {}, slot_writes(copy_persistent, removed),
	     "copy mode after shrinking a table");
	run(copy_shrunk, "copy mode after shrinking a table");
	for (const auto slot: removed) live_again[slot] = 0;
	fill(write_shrunk, true, write_persistent, live_again, slot_writes(write_persistent, removed),
	     "write mode after shrinking a table");
	run(write_shrunk, "write mode after shrinking a table");
	slot_values = full_slots;
	refresh_infos();
	const auto regrown = new_set();
	fill(regrown, false, copy_persistent, {}, slot_writes(copy_persistent, removed), "copy mode after regrowing a table");
	run(regrown, "copy mode after regrowing a table");

	device.destroyPipeline(pipeline);
	device.destroyShaderModule(module);
	device.destroyPipelineLayout(pipeline_layout);
	device.destroyDescriptorPool(descriptor_pool);
	device.destroyDescriptorSetLayout(set_layout);
	device.destroyCommandPool(command_pool);
	device.unmapMemory(output_memory);
	device.destroyBuffer(output);
	device.freeMemory(output_memory);
	for (uint32_t index = 0; index < ImageCount; index++) {
		device.destroyImageView(views[index]);
		device.destroyImage(images[index]);
		device.freeMemory(image_memory[index]);
	}
	device.destroy();
	gpu.instance.destroy();
	if (g_failures != 0) return Finish();
	std::printf("%s: ok, %u dispatches of %u elements, %u checked, on %s\n", g_name, runs, ElementCount, checked,
	            gpu.name.c_str());
	return 0;
}

}

extern "C" int RunKytyDescriptorTablesTest(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "heap-exhaustion") == 0) return HeapReplay(false);
	if (argc > 1 && std::strcmp(argv[1], "runtime-tables") == 0) return RuntimeTablesReplay();
	if (argc > 1 && std::strcmp(argv[1], "runtime-tables-bench") == 0) return RuntimeTablesBench(argc, argv);
	if (argc > 1 && std::strcmp(argv[1], "fixed-tables-bench") == 0) return FixedTablesBench(argc, argv);
	if (argc > 1 && std::strcmp(argv[1], "fixed-tables-content") == 0) return FixedTablesContent();
	if (argc > 1 && std::strcmp(argv[1], "runtime-tables-incremental") == 0) return RuntimeTablesIncremental();
	if (argc > 1 && std::strcmp(argv[1], "heap-discovery") == 0) return HeapReplay(true);
	if (argc > 1 && std::strcmp(argv[1], "heap-discovery-checked") == 0) return HeapReplay(true, true);
	if (argc > 1 && std::strcmp(argv[1], "heap-dispatch-barriers") == 0) return HeapCost(HeapCase::DispatchBarriers);
	if (argc > 1 && std::strcmp(argv[1], "heap-global-table") == 0) return HeapCost(HeapCase::GlobalTable);
	if (argc > 1 && std::strcmp(argv[1], "heap-dcc-epoch") == 0) return HeapCost(HeapCase::DccEpoch);
	if (argc > 1 && std::strcmp(argv[1], "heap-dcc-active-stamping") == 0)
		return HeapCost(HeapCase::DccActiveStamping);
	if (argc > 1 && std::strcmp(argv[1], "heap-slot-barriers") == 0) return HeapCost(HeapCase::SlotBarriers);
	if (argc > 1 && std::strcmp(argv[1], "draw") == 0) return DrawTables();
	if (argc > 1 && std::strcmp(argv[1], "copies") == 0) return CopiesSwitch();
	if (argc > 1 && std::strcmp(argv[1], "bad") == 0) return BadSwitch();
	if (argc > 1 && std::strcmp(argv[1], "empty") == 0) return DefaultSwitch("");
	if (argc > 1 && std::strcmp(argv[1], "one") == 0) return WritesSwitch("1");
	return HostTests();
}
