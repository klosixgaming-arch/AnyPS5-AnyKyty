#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/alignment.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/memoryTelemetry.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct ImageHeapReadsTestAccess {
	using Clock = std::chrono::steady_clock;

	static void Collect(ImageHeap& heap, Clock::time_point now) { heap.CollectAt(now); }
	static vk::DescriptorSet Set(const ImageHeap& heap) { return heap.m_set; }
	static const Buffer& Reads(const ImageHeap& heap) { return *heap.m_reads; }
	static size_t Parking(const ImageHeap& heap) { return heap.m_parking.size(); }
	static size_t ListCount(const ImageHeap& heap) { return heap.m_lists.size(); }

	static uint32_t Slot(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		for (const auto& [key, slot]: heap.m_index) {
			if (key.value == value) return slot;
		}
		return 0u;
	}
	static bool     Parked(const ImageHeap& heap, uint32_t slot) { return heap.m_elements[slot].parked; }
	static ImageId  ImageOf(const ImageHeap& heap, uint32_t slot) { return heap.m_elements[slot].image; }
	static uint32_t ReadStamp(const ImageHeap& heap, uint32_t slot) { return heap.m_read_stamps.Stamp(slot); }

	static Image* Find(TextureCache& textures, ImageId id) { return textures.m_slot_images.try_get(id); }
	static void   ClearColorUnorm(TextureCache& textures, CommandBuffer& command, ImageId id, vk::Format format,
	                              uint8_t value) {
		Common::ScopedLock              lock {textures.m_lock};
		vk::ClearValue                  clear {};
		clear.color.float32[0] = static_cast<float>(value) / 255.0f;
		clear.color.float32[1] = 0.0f;
		clear.color.float32[2] = 0.0f;
		clear.color.float32[3] = 1.0f;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
		textures.ClearImage(command, id, format, range, clear);
	}

	static void Pressure(GraphicContext& graphics, uint64_t budget, uint64_t usage) {
		graphics.m_memory_override_enabled = true;
		graphics.m_memory_budget_override  = budget;
		graphics.m_memory_usage_override   = usage;
	}
	static void Relax(GraphicContext& graphics) { graphics.m_memory_override_enabled = false; }
	static bool Crowded(const ImageHeap& heap) { return heap.m_crowded; }
	static void MarkRead(ImageHeap& heap, uint32_t slot) { heap.m_read_stamps.Mark(slot); }
	static void Fill(ImageHeap& heap, CommandBuffer& command) { heap.RecordFills(command); }
	struct SaturationBackup {
		uint32_t slots_kept_from_tables = 0;
		uint32_t slots_kept_for_lists   = 0;
	};
	static SaturationBackup g_saturation_backup;
	static void             SaturateHeap(ImageHeap& heap) {
		g_saturation_backup = {
		    .slots_kept_from_tables = heap.m_slots_kept_from_tables,
		    .slots_kept_for_lists   = heap.m_slots_kept_for_lists,
		};
		heap.m_slots_kept_from_tables = heap.m_capacity;
		heap.m_slots_kept_for_lists   = heap.m_capacity;
	}
	static void RestoreHeap(ImageHeap& heap) {
		heap.m_slots_kept_from_tables = g_saturation_backup.slots_kept_from_tables;
		heap.m_slots_kept_for_lists   = g_saturation_backup.slots_kept_for_lists;
	}
	static void AdmitLate(ImageHeap& heap, const ImageHeapSlots::Miss& miss) { heap.AdmitLate(miss); }
	static const ImageHeap::View* ViewOf(const ImageHeap& heap, uint64_t slots) {
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) {
				if (view->buffer != nullptr && view->buffer->BufferDeviceAddress() == slots) return view.get();
			}
		}
		return nullptr;
	}
	static bool Overflowed(const ImageHeap& heap, uint64_t slots) {
		const auto* view = ViewOf(heap, slots);
		return view != nullptr && view->overflowed;
	}
	static bool LateMiss(const ImageHeap& heap, uint64_t slots, uint64_t guest, const ShaderRecompiler::IR::DescriptorValue& value,
	                     ImageHeapSlots::Miss& miss) {
		const auto* view = ViewOf(heap, slots);
		if (view == nullptr) return false;
		std::copy_n(value.dwords.begin(), miss.words.size(), miss.words.begin());
		miss.profile = view->shape.profile;
		miss.shape   = view->shape.id;
		miss.guest   = guest;
		return true;
	}
	static const Buffer* SlotBuffer(const ImageHeap& heap, uint64_t address) {
		if (heap.m_null_slots != nullptr && heap.m_null_slots->BufferDeviceAddress() == address) return heap.m_null_slots.get();
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) {
				if (view->buffer != nullptr && view->buffer->BufferDeviceAddress() == address) return view->buffer.get();
			}
		}
		return nullptr;
	}
	static bool Overridden(const GraphicContext& graphics) { return graphics.m_memory_override_enabled; }
	static void FillPinned(ImageHeap& heap, size_t count) {
		const auto start = heap.m_elements.size();
		if (start >= count) return;
		heap.m_elements.resize(count);
		heap.m_uses.resize(count);
		for (size_t i = start; i < count; ++i) {
			heap.m_elements[i].refs       = 1u;
			heap.m_elements[i].generation = 1u;
		}
	}
	static void Vacate(ImageHeap& heap, uint32_t index) {
		heap.m_elements[index].refs = 0u;
		heap.m_free.push_back(index);
	}
	static bool CanSpill(const GraphicContext& graphics) { return graphics.spill_allocator != nullptr; }
	static uint64_t Updates(const ImageHeap& heap) { return heap.m_cost_total.updates + heap.m_cost.updates; }

	static std::string Views(const ImageHeap& heap, uint32_t slot) {
		std::string text = " profiles " + std::to_string(heap.m_elements[slot].table_profiles.size()) + ", views";
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) {
				text += " " + std::to_string(view->shape.profile) + (view->full ? " full" : " partial") + " " +
				        std::to_string(view->count);
			}
		}
		return text;
	}

	static std::vector<uint32_t> PendingProbes(const ImageHeap& heap) {
		std::vector<uint32_t> probes;
		for (const auto& memory: heap.m_memories) {
			for (const auto& view: memory->views) {
				for (const auto& range: view->pending) {
					for (auto probe = range.begin; probe < range.end; ++probe) probes.push_back(probe);
				}
			}
		}
		std::ranges::sort(probes);
		probes.erase(std::ranges::unique(probes).begin(), probes.end());
		return probes;
	}

	static bool CheckParkedSpilledRetention(GraphicContext& graphics, TextureCache& textures, uint64_t address) {
		Pressure(graphics, 6ull << 30u, 6ull << 30u);
		ImageInfo depth_info {};
		depth_info.data.address    = address + 0x80000u;
		depth_info.pixel_format    = vk::Format::eD16Unorm;
		depth_info.guest_format    = Prospero::BufferFormat::k16UNorm;
		depth_info.extent          = vk::Extent3D {64, 64, 1};
		depth_info.pitch           = 64;
		depth_info.bytes_per_block = sizeof(uint16_t);
		depth_info.UpdateSize();

		ImageInfo spilled_info {};
		spilled_info.data.address    = address + 0x90000u;
		spilled_info.pixel_format    = vk::Format::eR16Unorm;
		spilled_info.guest_format    = Prospero::BufferFormat::k16UNorm;
		spilled_info.extent          = vk::Extent3D {64, 64, 1};
		spilled_info.pitch           = 64;
		spilled_info.bytes_per_block = sizeof(uint16_t);
		spilled_info.UpdateSize();

		ImageId depth_id {};
		ImageId spilled_id {};
		bool    depth_local      = false;
		bool    spilled_nonlocal = false;
		{
			Common::ScopedLock lock {textures.m_lock};
			depth_id         = textures.InsertImage(depth_info, ImageAllocation::PreferDevice);
			spilled_id       = textures.InsertImage(spilled_info, ImageAllocation::Texture);
			depth_local      = graphics.ImageCountsAgainstLocalBudget(textures.m_slot_images[depth_id].backing);
			spilled_nonlocal = !graphics.ImageCountsAgainstLocalBudget(textures.m_slot_images[spilled_id].backing);
			textures.ParkImage(depth_id);
			textures.ParkImage(spilled_id);
		}
		textures.RunGarbageCollector();
		bool ok = true;
		{
			Common::ScopedLock lock {textures.m_lock};
			const auto         restored_depth = textures.UnparkImage(depth_info);
			if (depth_local && restored_depth) ok = false;
			if (restored_depth) textures.FreeImage(restored_depth);
			const auto restored_spilled = textures.UnparkImage(spilled_info);
			if (spilled_nonlocal) {
				if (restored_spilled != spilled_id) {
					ok = false;
					if (restored_spilled) textures.FreeImage(restored_spilled);
				} else if (ok) {
					textures.ParkImage(restored_spilled);
				} else {
					textures.FreeImage(restored_spilled);
				}
			} else if (restored_spilled) {
				ok = false;
				textures.FreeImage(restored_spilled);
			}
		}
		if (spilled_nonlocal && ok) {
			for (int i = 0; i < 17; ++i) {
				textures.RunGarbageCollector();
			}
			Common::ScopedLock lock {textures.m_lock};
			const auto         expired = textures.UnparkImage(spilled_info);
			if (expired) {
				ok = false;
				textures.FreeImage(expired);
			}
		}
		Relax(graphics);
		(void)graphics.TrimRecycledImages();
		return ok;
	}
};

inline ImageHeapReadsTestAccess::SaturationBackup ImageHeapReadsTestAccess::g_saturation_backup {};

namespace ImageHeapReadsHelpers {

ImageId ImageOf(const ImageHeap& heap, uint32_t slot) {
	return ImageHeapReadsTestAccess::ImageOf(heap, slot);
}

const Buffer* SlotBuffer(const ImageHeap& heap, uint64_t address) {
	return ImageHeapReadsTestAccess::SlotBuffer(heap, address);
}

void Fill(ImageHeap& heap, CommandBuffer& command) {
	ImageHeapReadsTestAccess::Fill(heap, command);
}

void SaturateHeap(ImageHeap& heap) {
	ImageHeapReadsTestAccess::SaturateHeap(heap);
}

void RestoreHeap(ImageHeap& heap) {
	ImageHeapReadsTestAccess::RestoreHeap(heap);
}

}

}

namespace {

using namespace Libs::Graphics;
namespace IR = ShaderRecompiler::IR;
using Access = ImageHeapReadsTestAccess;
using Clock  = std::chrono::steady_clock;

int         g_failures = 0;
const char* g_name     = "kyty_shim_image_heap_reads";

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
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

constexpr uint32_t TexelCount = 16;
constexpr uint32_t Textures   = 4;
constexpr uint32_t Lanes      = 64;

IR::DescriptorValue SquareTexture(uint64_t address, uint32_t side) {
	IR::DescriptorValue value {.dword_count = 8u};
	value.dwords[0] = static_cast<uint32_t>(address >> 8u);
	value.dwords[1] = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(Prospero::BufferFormat::k8UNorm) << 20u) | (((side - 1u) & 0x3u) << 30u);
	value.dwords[2] = (side - 1u) >> 2u | (side - 1u) << 14u;
	value.dwords[3] = 0xfacu | (9u << 28u);
	return value;
}

IR::DescriptorValue HeapTexture(uint64_t address, Prospero::BufferFormat format = Prospero::BufferFormat::k8UNorm) {
	IR::DescriptorValue value {.dword_count = 8u};
	value.dwords[0] = static_cast<uint32_t>(address >> 8u);
	value.dwords[1] = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(format) << 20u) | (3u << 30u);
	value.dwords[2] = TexelCount - 1u;
	value.dwords[3] = 0xfacu | (9u << 28u);
	return value;
}

std::string ShaderText(bool mark, bool fetch, Prospero::TextureNumericClass numeric = Prospero::TextureNumericClass::Float) {
	std::string text = R"(
OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformBallot
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %images %reads %out %push
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %images DescriptorSet 1
OpDecorate %images Binding 0
OpDecorate %reads DescriptorSet 1
OpDecorate %reads Binding 1
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %Words 0 Offset 0
OpDecorate %Words Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpMemberDecorate %Push 2 Offset 8
OpDecorate %Push Block
OpDecorate %image_ptr NonUniform
OpDecorate %image NonUniform
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%v3u = OpTypeVector %u32 3
%v2i = OpTypeVector %i32 2
%v4f = OpTypeVector %f32 4
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c5 = OpConstant %u32 5
%c15 = OpConstant %u32 15
%c31 = OpConstant %u32 31
%cmask = OpConstant %u32 65535
%i0 = OpConstant %i32 0
%ptr_in = OpTypePointer Input %v3u
%ptr_in_u32 = OpTypePointer Input %u32
%gid = OpVariable %ptr_in Input
%lid = OpVariable %ptr_in Input
%img = OpTypeImage %f32 2D 0 0 0 1 Unknown
%cheap = OpConstant %u32 65536
%img_array = OpTypeArray %img %cheap
%ptr_images = OpTypePointer UniformConstant %img_array
%ptr_img = OpTypePointer UniformConstant %img
%images = OpVariable %ptr_images UniformConstant
%runtime = OpTypeRuntimeArray %u32
%Words = OpTypeStruct %runtime
%ptr_words = OpTypePointer StorageBuffer %Words
%ptr_word = OpTypePointer StorageBuffer %u32
%reads = OpVariable %ptr_words StorageBuffer
%out = OpVariable %ptr_words StorageBuffer
%Push = OpTypeStruct %u32 %u32 %u32
%ptr_push = OpTypePointer PushConstant %Push
%ptr_push_u32 = OpTypePointer PushConstant %u32
%push = OpVariable %ptr_push PushConstant
%ptr_fn_u32 = OpTypePointer Function %u32
%main = OpFunction %void None %fn
%entry = OpLabel
%acc = OpVariable %ptr_fn_u32 Function
%iter = OpVariable %ptr_fn_u32 Function
OpStore %acc %c0
OpStore %iter %c0
%gid_x_ptr = OpAccessChain %ptr_in_u32 %gid %c0
%gid_x = OpLoad %u32 %gid_x_ptr
%lid_x_ptr = OpAccessChain %ptr_in_u32 %lid %c0
%lid_x = OpLoad %u32 %lid_x_ptr
%p0 = OpAccessChain %ptr_push_u32 %push %c0
%index0 = OpLoad %u32 %p0
%p1 = OpAccessChain %ptr_push_u32 %push %c1
%index1 = OpLoad %u32 %p1
%p2 = OpAccessChain %ptr_push_u32 %push %c2
%count = OpLoad %u32 %p2
%odd_bit = OpBitwiseAnd %u32 %lid_x %c1
%odd = OpINotEqual %bool %odd_bit %c0
%selected = OpSelect %u32 %odd %index1 %index0
OpBranch %header
%header = OpLabel
OpLoopMerge %done %continue None
OpBranch %check
%check = OpLabel
%i = OpLoad %u32 %iter
%more = OpULessThan %bool %i %count
OpBranchConditional %more %body %done
%body = OpLabel
%element = OpBitwiseAnd %u32 %selected %cmask
)";
	if (fetch) {
		text += R"(
%x_sum = OpIAdd %u32 %gid_x %i
%x = OpBitwiseAnd %u32 %x_sum %c15
%x_i = OpBitcast %i32 %x
%coord = OpCompositeConstruct %v2i %x_i %i0
%image_ptr = OpAccessChain %ptr_img %images %element
%image = OpLoad %img %image_ptr
%texel = OpImageFetch %v4f %image %coord Lod %i0
%red = OpCompositeExtract %f32 %texel 0
%bits = OpBitcast %u32 %red
%old_acc = OpLoad %u32 %acc
%new_acc = OpBitwiseXor %u32 %old_acc %bits
OpStore %acc %new_acc
)";
	} else {
		text += R"(
%image_ptr = OpAccessChain %ptr_img %images %element
%image = OpLoad %img %image_ptr
)";
	}
	if (mark) {
		text += R"(
%word = OpShiftRightLogical %u32 %element %c5
%word_ptr = OpAccessChain %ptr_word %reads %c0 %word
%low = OpBitwiseAnd %u32 %element %c31
%bit = OpShiftLeftLogical %u32 %c1 %low
%seen_word = OpLoad %u32 %word_ptr
%seen_bits = OpBitwiseAnd %u32 %seen_word %bit
%unseen = OpIEqual %bool %seen_bits %c0
OpSelectionMerge %checked None
OpBranchConditional %unseen %vote %checked
%vote = OpLabel
%first = OpGroupNonUniformBroadcastFirst %u32 %c3 %element
%elected = OpGroupNonUniformElect %bool %c3
%other = OpINotEqual %bool %element %first
%store = OpLogicalOr %bool %elected %other
OpSelectionMerge %marked None
OpBranchConditional %store %mark %marked
%mark = OpLabel
%previous = OpAtomicOr %u32 %word_ptr %c1 %c0 %bit
OpBranch %marked
%marked = OpLabel
OpBranch %checked
%checked = OpLabel
)";
	}
	text += R"(
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %u32 %i %c1
OpStore %iter %next
OpBranch %header
%done = OpLabel
%out_ptr = OpAccessChain %ptr_word %out %c0 %gid_x
%result = OpLoad %u32 %acc
OpStore %out_ptr %result
OpReturn
OpFunctionEnd
)";
	if (numeric != Prospero::TextureNumericClass::Float) {
		const std::string scalar = numeric == Prospero::TextureNumericClass::Uint ? "%u32" : "%i32";
		for (const auto& [from, to]: {std::pair {std::string("%v4f = OpTypeVector %f32"), "%v4f = OpTypeVector " + scalar},
		                             std::pair {std::string("%img = OpTypeImage %f32"), "%img = OpTypeImage " + scalar},
		                             std::pair {std::string("%red = OpCompositeExtract %f32"), "%red = OpCompositeExtract " + scalar}}) {
			const auto at = text.find(from);
			if (at != std::string::npos) text.replace(at, from.size(), to);
		}
	}
	return text;
}

enum class Mark { None, Vote, VoteNoBranch, Every, Seen, SeenVote };

std::string CostAccess(Mark mark, uint32_t k, const char* index, const char* x_base) {
	const auto n = std::to_string(k);
	std::string text = "%element_" + n + " = OpBitwiseAnd %u32 " + index + " %cmask\n" +
	                   "%x_sum_" + n + " = OpIAdd %u32 " + x_base + " %k" + n + "\n" +
	                   "%x_" + n + " = OpBitwiseAnd %u32 %x_sum_" + n + " %c15\n" +
	                   "%x_i_" + n + " = OpBitcast %i32 %x_" + n + "\n" +
	                   "%coord_" + n + " = OpCompositeConstruct %v2i %x_i_" + n + " %i0\n" +
	                   "%image_ptr_" + n + " = OpAccessChain %ptr_img %images %element_" + n + "\n" +
	                   "%image_" + n + " = OpLoad %img %image_ptr_" + n + "\n" +
	                   "%texel_" + n + " = OpImageFetch %v4f %image_" + n + " %coord_" + n + " Lod %i0\n" +
	                   "%red_" + n + " = OpCompositeExtract %f32 %texel_" + n + " 0\n" +
	                   "%bits_" + n + " = OpBitcast %u32 %red_" + n + "\n" +
	                   "%old_acc_" + n + " = OpLoad %u32 %acc\n" +
	                   "%new_acc_" + n + " = OpBitwiseXor %u32 %old_acc_" + n + " %bits_" + n + "\n" +
	                   "OpStore %acc %new_acc_" + n + "\n";
	if (mark == Mark::None) return text;
	text += "%word_" + n + " = OpShiftRightLogical %u32 %element_" + n + " %c5\n" +
	        "%word_ptr_" + n + " = OpAccessChain %ptr_word %reads %c0 %word_" + n + "\n" +
	        "%low_" + n + " = OpBitwiseAnd %u32 %element_" + n + " %c31\n" +
	        "%bit_" + n + " = OpShiftLeftLogical %u32 %c1 %low_" + n + "\n";
	if (mark == Mark::SeenVote) {
		return text + "%seen_" + n + " = OpLoad %u32 %word_ptr_" + n + "\n" + "%seen_bits_" + n + " = OpBitwiseAnd %u32 %seen_" + n +
		       " %bit_" + n + "\n" + "%unseen_" + n + " = OpIEqual %bool %seen_bits_" + n + " %c0\n" +
		       "OpSelectionMerge %checked_" + n + " None\n" + "OpBranchConditional %unseen_" + n + " %vote_" + n + " %checked_" + n +
		       "\n" + "%vote_" + n + " = OpLabel\n" + "%first_" + n + " = OpGroupNonUniformBroadcastFirst %u32 %c3 %element_" + n +
		       "\n" + "%elected_" + n + " = OpGroupNonUniformElect %bool %c3\n" + "%other_" + n + " = OpINotEqual %bool %element_" + n +
		       " %first_" + n + "\n" + "%store_" + n + " = OpLogicalOr %bool %elected_" + n + " %other_" + n + "\n" +
		       "OpSelectionMerge %marked_" + n + " None\n" + "OpBranchConditional %store_" + n + " %mark_" + n + " %marked_" + n +
		       "\n" + "%mark_" + n + " = OpLabel\n" + "%previous_" + n + " = OpAtomicOr %u32 %word_ptr_" + n + " %c1 %c0 %bit_" + n +
		       "\n" + "OpBranch %marked_" + n + "\n" + "%marked_" + n + " = OpLabel\n" + "OpBranch %checked_" + n + "\n" +
		       "%checked_" + n + " = OpLabel\n";
	}
	if (mark == Mark::Seen) {
		return text + "%seen_" + n + " = OpLoad %u32 %word_ptr_" + n + "\n" + "%seen_bits_" + n + " = OpBitwiseAnd %u32 %seen_" + n +
		       " %bit_" + n + "\n" + "%unseen_" + n + " = OpIEqual %bool %seen_bits_" + n + " %c0\n" +
		       "OpSelectionMerge %marked_" + n + " None\n" + "OpBranchConditional %unseen_" + n + " %mark_" + n + " %marked_" + n +
		       "\n" + "%mark_" + n + " = OpLabel\n" + "%previous_" + n + " = OpAtomicOr %u32 %word_ptr_" + n + " %c1 %c0 %bit_" + n +
		       "\n" + "OpBranch %marked_" + n + "\n" + "%marked_" + n + " = OpLabel\n";
	}
	if (mark == Mark::Every) {
		return text + "%previous_" + n + " = OpAtomicOr %u32 %word_ptr_" + n + " %c1 %c0 %bit_" + n + "\n";
	}
	text += "%first_" + n + " = OpGroupNonUniformBroadcastFirst %u32 %c3 %element_" + n + "\n" +
	        "%elected_" + n + " = OpGroupNonUniformElect %bool %c3\n" +
	        "%other_" + n + " = OpINotEqual %bool %element_" + n + " %first_" + n + "\n" +
	        "%store_" + n + " = OpLogicalOr %bool %elected_" + n + " %other_" + n + "\n";
	if (mark == Mark::VoteNoBranch) {
		return text + "%masked_" + n + " = OpSelect %u32 %store_" + n + " %bit_" + n + " %c0\n" +
		       "%previous_" + n + " = OpAtomicOr %u32 %word_ptr_" + n + " %c1 %c0 %masked_" + n + "\n";
	}
	return text + "OpSelectionMerge %marked_" + n + " None\n" +
	       "OpBranchConditional %store_" + n + " %mark_" + n + " %marked_" + n + "\n" +
	       "%mark_" + n + " = OpLabel\n" +
	       "%previous_" + n + " = OpAtomicOr %u32 %word_ptr_" + n + " %c1 %c0 %bit_" + n + "\n" +
	       "OpBranch %marked_" + n + "\n" +
	       "%marked_" + n + " = OpLabel\n";
}

constexpr uint32_t StraightAccesses = 8;

std::string CostText(Mark mark, bool loop) {
	std::string text = R"(
OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformBallot
OpCapability ShaderNonUniform
OpCapability SampledImageArrayNonUniformIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lid %images %reads %out %push
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %images DescriptorSet 1
OpDecorate %images Binding 0
OpDecorate %reads DescriptorSet 1
OpDecorate %reads Binding 1
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %Words 0 Offset 0
OpDecorate %Words Block
OpMemberDecorate %Push 0 Offset 0
OpMemberDecorate %Push 1 Offset 4
OpMemberDecorate %Push 2 Offset 8
OpMemberDecorate %Push 3 Offset 12
OpDecorate %Push Block
@DECOR@
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%v3u = OpTypeVector %u32 3
%v2i = OpTypeVector %i32 2
%v4f = OpTypeVector %f32 4
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c5 = OpConstant %u32 5
%c15 = OpConstant %u32 15
%k0 = OpConstant %u32 0
%k1 = OpConstant %u32 1
%k2 = OpConstant %u32 2
%k3 = OpConstant %u32 3
%k4 = OpConstant %u32 4
%k5 = OpConstant %u32 5
%k6 = OpConstant %u32 6
%k7 = OpConstant %u32 7
%c31 = OpConstant %u32 31
%cmask = OpConstant %u32 65535
%i0 = OpConstant %i32 0
%ptr_in = OpTypePointer Input %v3u
%ptr_in_u32 = OpTypePointer Input %u32
%gid = OpVariable %ptr_in Input
%lid = OpVariable %ptr_in Input
%img = OpTypeImage %f32 2D 0 0 0 1 Unknown
%cheap = OpConstant %u32 65536
%img_array = OpTypeArray %img %cheap
%ptr_images = OpTypePointer UniformConstant %img_array
%ptr_img = OpTypePointer UniformConstant %img
%images = OpVariable %ptr_images UniformConstant
%runtime = OpTypeRuntimeArray %u32
%Words = OpTypeStruct %runtime
%ptr_words = OpTypePointer StorageBuffer %Words
%ptr_word = OpTypePointer StorageBuffer %u32
%reads = OpVariable %ptr_words StorageBuffer
%out = OpVariable %ptr_words StorageBuffer
%Push = OpTypeStruct %u32 %u32 %u32 %u32
%ptr_push = OpTypePointer PushConstant %Push
%ptr_push_u32 = OpTypePointer PushConstant %u32
%push = OpVariable %ptr_push PushConstant
%ptr_fn_u32 = OpTypePointer Function %u32
%main = OpFunction %void None %fn
%entry = OpLabel
%acc = OpVariable %ptr_fn_u32 Function
%iter = OpVariable %ptr_fn_u32 Function
OpStore %acc %c0
OpStore %iter %c0
%gid_x_ptr = OpAccessChain %ptr_in_u32 %gid %c0
%gid_x = OpLoad %u32 %gid_x_ptr
%lid_x_ptr = OpAccessChain %ptr_in_u32 %lid %c0
%lid_x = OpLoad %u32 %lid_x_ptr
%p0 = OpAccessChain %ptr_push_u32 %push %c0
%index0 = OpLoad %u32 %p0
%p1 = OpAccessChain %ptr_push_u32 %push %c1
%index1 = OpLoad %u32 %p1
%p2 = OpAccessChain %ptr_push_u32 %push %c2
%count = OpLoad %u32 %p2
%p3 = OpAccessChain %ptr_push_u32 %push %c3
%lane_mask = OpLoad %u32 %p3
%odd_bit = OpBitwiseAnd %u32 %lid_x %lane_mask
%odd = OpINotEqual %bool %odd_bit %c0
%selected = OpSelect %u32 %odd %index1 %index0
)";
	std::string decorations;
	for (uint32_t k = 0; k < (loop ? 1u : StraightAccesses); ++k) {
		decorations += "OpDecorate %image_ptr_" + std::to_string(k) + " NonUniform\nOpDecorate %image_" + std::to_string(k) +
		               " NonUniform\n";
	}
	text.replace(text.find("@DECOR@"), 7, decorations);
	if (loop) {
		text += R"(
OpBranch %header
%header = OpLabel
OpLoopMerge %done %continue None
OpBranch %check
%check = OpLabel
%i = OpLoad %u32 %iter
%more = OpULessThan %bool %i %count
OpBranchConditional %more %body %done
%body = OpLabel
%x_base = OpIAdd %u32 %gid_x %i
)";
		text += CostAccess(mark, 0, "%selected", "%x_base");
		text += R"(
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %u32 %i %c1
OpStore %iter %next
OpBranch %header
%done = OpLabel
)";
	} else {
		text += "%alternate = OpSelect %u32 %odd %index0 %index1\n";
		for (uint32_t k = 0; k < StraightAccesses; ++k) {
			text += CostAccess(mark, k, (k & 1u) ? "%alternate" : "%selected", "%gid_x");
		}
	}
	text += R"(
%out_ptr = OpAccessChain %ptr_word %out %c0 %gid_x
%result = OpLoad %u32 %acc
OpStore %out_ptr %result
OpReturn
OpFunctionEnd
)";
	return text;
}

std::optional<std::vector<uint32_t>> Assemble(const std::string& text, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	std::vector<uint32_t> spirv;
	if (!tools.Assemble(text, &spirv) || !tools.Validate(spirv)) return std::nullopt;
	return spirv;
}

struct Kernel {
	vk::Device              device;
	vk::DescriptorSetLayout out_layout;
	vk::DescriptorPool      pool;
	vk::DescriptorSet       out_set;
	vk::PipelineLayout      layout;
	vk::Pipeline            marked;
	vk::Pipeline            plain;
	vk::Pipeline            mark_only;
	std::vector<vk::Pipeline> extra;
	vk::QueryPool           queries;
	std::unique_ptr<Buffer> out;
	std::unique_ptr<Buffer> host;
	uint32_t                lanes = 0;

	~Kernel() {
		if (!device) return;
		for (const auto pipeline: {marked, plain, mark_only}) {
			if (pipeline) device.destroyPipeline(pipeline);
		}
		for (const auto pipeline: extra) {
			if (pipeline) device.destroyPipeline(pipeline);
		}
		if (layout) device.destroyPipelineLayout(layout);
		if (pool) device.destroyDescriptorPool(pool);
		if (out_layout) device.destroyDescriptorSetLayout(out_layout);
		if (queries) device.destroyQueryPool(queries);
	}
};

vk::Pipeline Pipeline(Kernel& kernel, const std::string& text) {
	std::string messages;
	const auto  spirv = Assemble(text, messages);
	if (!spirv) {
		Check(false, "the marking shader assembles and validates: " + messages);
		return nullptr;
	}
	const auto module = kernel.device.createShaderModule({.codeSize = spirv->size() * sizeof(uint32_t), .pCode = spirv->data()});
	if (module.result != vk::Result::eSuccess) return nullptr;
	const vk::ComputePipelineCreateInfo info {
	    .stage  = {.stage = vk::ShaderStageFlagBits::eCompute, .module = module.value, .pName = "main"},
	    .layout = kernel.layout};
	auto pipeline = kernel.device.createComputePipelines(nullptr, info);
	kernel.device.destroyShaderModule(module.value);
	return pipeline.result == vk::Result::eSuccess ? pipeline.value.front() : nullptr;
}

bool MakeKernel(GraphicContext& graphics, CommandScheduler& scheduler, Kernel& kernel, uint32_t lanes) {
	kernel.device = graphics.device;
	kernel.lanes  = lanes;
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute};
	kernel.out_layout = graphics.device.createDescriptorSetLayout({.bindingCount = 1, .pBindings = &binding}).value;
	const std::array set_layouts {kernel.out_layout, graphics.image_heap_layout};
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, 4 * sizeof(uint32_t)};
	kernel.layout = graphics.device
	                    .createPipelineLayout({.setLayoutCount         = static_cast<uint32_t>(set_layouts.size()),
	                                           .pSetLayouts            = set_layouts.data(),
	                                           .pushConstantRangeCount = 1,
	                                           .pPushConstantRanges    = &push})
	                    .value;
	const vk::DescriptorPoolSize size {vk::DescriptorType::eStorageBuffer, 1};
	kernel.pool    = graphics.device.createDescriptorPool({.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size}).value;
	kernel.out_set = graphics.device.allocateDescriptorSets({.descriptorPool = kernel.pool, .descriptorSetCount = 1,
	                                                          .pSetLayouts = &kernel.out_layout})
	                     .value.front();
	const auto bytes = uint64_t {lanes} * sizeof(uint32_t);
	kernel.out = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                      vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
	                                      bytes);
	kernel.host = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
	                                       vk::BufferUsageFlagBits::eTransferDst, bytes);
	const vk::DescriptorBufferInfo out_info {kernel.out->Handle(), 0, bytes};
	const vk::WriteDescriptorSet   write {.dstSet          = kernel.out_set,
	                                      .descriptorCount = 1,
	                                      .descriptorType  = vk::DescriptorType::eStorageBuffer,
	                                      .pBufferInfo     = &out_info};
	graphics.device.updateDescriptorSets(write, {});
	kernel.queries = graphics.device.createQueryPool({.queryType = vk::QueryType::eTimestamp, .queryCount = 2}).value;
	kernel.marked    = Pipeline(kernel, ShaderText(true, true));
	kernel.plain     = Pipeline(kernel, ShaderText(false, true));
	kernel.mark_only = Pipeline(kernel, ShaderText(true, false));
	return kernel.marked && kernel.plain && kernel.mark_only;
}

void Run(ImageHeap& heap, CommandScheduler& scheduler, Kernel& kernel, vk::Pipeline pipeline, uint32_t index0,
         uint32_t index1, uint32_t iterations, uint32_t groups, uint32_t lane_mask = 1u, bool timed = false) {
	auto& command = scheduler.Current();
	command.EndRendering();
	heap.Commit(command, vk::PipelineBindPoint::eCompute, kernel.layout);
	const std::array<uint32_t, 4> push {index0, index1, iterations, lane_mask};
	const auto layout = kernel.layout;
	const auto set    = kernel.out_set;
	const auto pool   = kernel.queries;
	const auto out    = kernel.out->Handle();
	const auto host   = kernel.host->Handle();
	command.Handle().Custom([=](vk::CommandBuffer native) {
		native.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
		native.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout, 0, set, {});
		native.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), push.data());
		if (timed) {
			native.resetQueryPool(pool, 0, 2);
			native.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, pool, 0);
		}
		native.dispatch(groups, 1, 1);
		if (timed) native.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, pool, 1);
		const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eShaderRead};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
		                       vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader, {}, barrier,
		                       {}, {});
		const vk::BufferCopy copy {0, 0, uint64_t {Lanes} * sizeof(uint32_t)};
		native.copyBuffer(out, host, copy);
	});
}

void Wait(CommandScheduler& scheduler) {
	const auto tick = scheduler.CurrentTick();
	scheduler.Finish();
	scheduler.Wait(tick);
}

std::vector<uint32_t> Lanes0(Kernel& kernel) {
	std::vector<uint32_t> values(Lanes);
	kernel.host->Invalidate(0, values.size() * sizeof(uint32_t));
	std::memcpy(values.data(), kernel.host->Mapped().data(), values.size() * sizeof(uint32_t));
	return values;
}

std::vector<uint8_t> ReadImage(CommandScheduler& scheduler, GraphicContext& graphics, Image& image) {
	const auto bytes = uint64_t {TexelCount};
	Buffer     host(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, bytes);
	auto&      command = scheduler.Current();
	command.EndRendering();
	image.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {}, command.Handle());
	const auto source = image.backing.image;
	const auto target = host.Handle();
	command.Handle().Custom([=](vk::CommandBuffer native) {
		const vk::BufferImageCopy region {.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
		                                  .imageExtent      = {TexelCount, 1, 1}};
		native.copyImageToBuffer(source, vk::ImageLayout::eTransferSrcOptimal, target, region);
	});
	Wait(scheduler);
	std::vector<uint8_t> values(bytes);
	host.Invalidate(0, bytes);
	std::memcpy(values.data(), host.Mapped().data(), bytes);
	return values;
}

bool BitmapClear(CommandScheduler& scheduler, GraphicContext& graphics, const ImageHeap& heap) {
	const auto& reads = Access::Reads(heap);
	Buffer      host(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, reads.Size());
	auto&       command = scheduler.Current();
	command.EndRendering();
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 1,
	                                 &barrier, 0, nullptr, 0, nullptr);
	host.CopyFrom(command, reads, 0, 0, reads.Size());
	Wait(scheduler);
	host.Invalidate(0, reads.Size());
	std::vector<uint32_t> words(reads.Size() / sizeof(uint32_t));
	std::memcpy(words.data(), host.Mapped().data(), reads.Size());
	return std::ranges::all_of(words, [](uint32_t word) { return word == 0u; });
}

uint32_t TexelBits(uint8_t value) {
	const float unorm = static_cast<float>(value) / 255.0f;
	uint32_t    bits  = 0;
	std::memcpy(&bits, &unorm, sizeof(bits));
	return bits;
}

bool SameTexel(uint32_t bits, uint8_t expected) {
	float value = 0.0f;
	std::memcpy(&value, &bits, sizeof(value));
	return std::lround(value * 255.0f) == expected && (expected != 0u || bits == 0u);
}

void CheckReads(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map the texture table into the GPU mirror");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);

	std::array<IR::DescriptorValue, Textures>                  values {};
	std::array<std::array<uint8_t, TexelCount>, Textures>      texels {};
	for (uint32_t texture = 0; texture < Textures; ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * 0x4000u;
		values[texture] = HeapTexture(base);
		for (uint32_t texel = 0; texel < TexelCount; ++texel) {
			texels[texture][texel] = static_cast<uint8_t>(1u + texture * 37u + texel * 11u);
		}
		Libs::LibKernel::Memory::WriteBacking(base, texels[texture].data(), TexelCount);
		buffers.InvalidateMemory(base, TexelCount);
		Libs::LibKernel::Memory::WriteBacking(address + uint64_t {texture} * 32u, values[texture].dwords.data(),
		                                      sizeof(values[texture].dwords));
		buffers.InvalidateMemory(address + uint64_t {texture} * 32u, sizeof(values[texture].dwords));
	}
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto                 profile = IR::ImageTableHeapProfile(root, false);
	const IR::ImageHeapRequest request {.base  = address,
	                                    .size  = Textures * 32u,
	                                    .step  = 32u,
	                                    .count = Textures,
	                                    .root  = &profile,
	                                    .table = true};
	IR::ImageHeapView view;
	heap.BeginDraw();
	if (!heap.Acquire(request, view)) {
		Check(false, "the heap admits a table of four textures");
		return;
	}
	heap.Rebind(executor);
	constexpr uint32_t Read = 0, Unread = 1, Target = 2, Written = 3;
	std::array<uint32_t, Textures> slots {};
	std::array<ImageId, Textures>  images {};
	for (uint32_t texture = 0; texture < Textures; ++texture) {
		slots[texture]  = Access::Slot(heap, values[texture]);
		images[texture] = slots[texture] != 0u ? Access::ImageOf(heap, slots[texture]) : ImageId {};
		Check(slots[texture] != 0u && static_cast<bool>(images[texture]), "each texture resolves to a heap slot and an image");
	}
	if (!std::ranges::all_of(images, [](ImageId id) { return static_cast<bool>(id); })) return;
	auto*      layout_image = Access::Find(textures, images[Read]);
	const auto updates      = Access::Updates(heap);
	layout_image->LayoutChanged(true, true);
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table is drawn again after a layout-only change");
	heap.Rebind(executor);
	Check(Access::Updates(heap) == updates, "a layout-only change of a heap texture does not update the image");
	Check(Access::Slot(heap, values[Read]) == slots[Read] && Access::ImageOf(heap, slots[Read]) == images[Read],
	      "a layout-only change keeps the slot and the image of the texture");
	layout_image->LayoutChanged(true, true);
	layout_image->MarkCpuDirty();
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table is drawn again after a layout and a content change");
	heap.Rebind(executor);
	Check(Access::Updates(heap) == updates + 1u && !layout_image->IsCpuDirty(),
	      "a content change of a texture is not hidden by a layout-only change of the same texture");
	Access::Find(textures, images[Target])->usage.render_target = true;
	Access::Find(textures, images[Written])->MarkGpuModified();
	{
		const auto rel_before = Image::BindingReleaseEpoch();
		Image::NoteBindingRelease();
		Check(Image::BindingReleaseEpoch() == rel_before + 1u,
		      "Image::NoteBindingRelease advances Image::BindingReleaseEpoch");
		{
			auto& test_img = *Access::Find(textures, images[Target]);
			const auto auto_before = Image::BindingReleaseEpoch();
			test_img.binding.is_target = true;
			Check(Image::BindingReleaseEpoch() == auto_before,
			      "setting binding.is_target true does not advance BindingReleaseEpoch");
			test_img.binding.is_target = false;
			Check(Image::BindingReleaseEpoch() == auto_before + 1u,
			      "clearing binding.is_target automatically advances BindingReleaseEpoch");
			test_img.binding.shader_write = true;
			test_img.binding = {};
			Check(Image::BindingReleaseEpoch() == auto_before + 2u,
			      "resetting binding={} automatically advances BindingReleaseEpoch");
		}
		const bool wl_init = buffers.HasWaitLabels();
		buffers.NoteWaitLabel(address, 4, scheduler.CurrentTick());
		Check(buffers.HasWaitLabels(), "BufferCache::HasWaitLabels reports active wait labels");
		buffers.DropWaitLabels(address, 4);
		Check(buffers.HasWaitLabels() == wl_init,
		      "BufferCache::HasWaitLabels returns to prior state after DropWaitLabels");
		auto* const w_img = Access::Find(textures, images[Written]);
		const auto  w_ver = textures.ImageVersion(images[Written]);
		const auto  w_view = !w_img->views.empty() ? w_img->views.front().view : vk::ImageView {};
		Check(!textures.ConfirmStorageTexture(images[Written], w_img->serial, w_ver, vk::ImageView {}),
		      "ConfirmStorageTexture rejects null image view");
		Check(!textures.ConfirmStorageTexture(images[Written], w_img->serial, w_ver + 1u, w_view),
		      "ConfirmStorageTexture rejects mismatched image version");
		if (w_view && w_img->IsTracked() && !w_img->IsCpuDirty() && !w_img->IsBufferModified()) {
			const auto prev_rb = w_img->readback_begin;
			if (prev_rb == 0) {
				w_img->readback_begin = Common::AlignDown(w_img->info.data.address, TRACKER_PAGE_SIZE);
			}
			const bool confirmed = textures.ConfirmStorageTexture(images[Written], w_img->serial, w_ver, w_view);
			w_img->readback_begin = prev_rb;
			Check(confirmed && textures.ImageVersion(images[Written]) > w_ver,
			      "ConfirmStorageTexture confirms clean tracked GPU-modified storage image and advances version");
		}
	}
	const auto before = ReadImage(scheduler, graphics, *Access::Find(textures, images[Unread]));
	Check(std::ranges::equal(before, texels[Unread]), "the unread texture holds the guest bytes before eviction");

	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes)) {
		Check(false, "the marking pipelines");
		return;
	}
	const auto t0 = Clock::now();
	Run(heap, scheduler, kernel, kernel.marked, slots[Read], slots[Read], 1, 1);
	Access::Collect(heap, t0 + std::chrono::seconds(1));
	Wait(scheduler);
	const auto first = Lanes0(kernel);
	Check(SameTexel(first[0], texels[Read][0]) && SameTexel(first[5], texels[Read][5]),
	      "a heap read through the marking shader returns the texture");
	Check(BitmapClear(scheduler, graphics, heap), "the device bitmap is zero after the readback copies it");
	Run(heap, scheduler, kernel, kernel.marked, slots[Read], slots[Read], 1, 1);
	Access::Collect(heap, t0 + std::chrono::seconds(62));
	Wait(scheduler);
	Check(Access::ReadStamp(heap, slots[Read]) != 0u, "a shader read stamps its slot");
	Check(Access::ReadStamp(heap, slots[Unread]) == 0u, "an unread slot has no read stamp");
	Access::Pressure(graphics, uint64_t {4} << 30u, uint64_t {38} << 27u);
	Access::Collect(heap, t0 + std::chrono::seconds(63));
	Check(Access::Parking(heap) == 1u, "only the texture unread for 60 s is parked");
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table stays on the heap while a slot is parked");
	heap.Rebind(executor);
	const auto parked = Access::Slot(heap, values[Unread]);
	Check(parked != 0u && parked != slots[Unread] && Access::Parked(heap, parked) && !Access::ImageOf(heap, parked),
	      "the unread texture moves to a parked slot with a null descriptor");
	for (const auto texture: {Read, Target, Written}) {
		const auto slot = Access::Slot(heap, values[texture]);
		Check(slot == slots[texture] && !Access::Parked(heap, slot) && Access::ImageOf(heap, slot) == images[texture],
		      "a read texture, a render target and a GPU-written texture keep their slot and image");
	}
	Check(Access::Find(textures, images[Unread])->heap_refs.load() == 0u, "the parked texture is no longer pinned by the heap");
	Check(Access::Find(textures, images[Read])->heap_refs.load() != 0u, "the read texture stays pinned");

	Common::DebugCounters::SetEnabled(true);
	const auto evictions = Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureEvictions);
	for (uint32_t pass = 0; pass < 8u; ++pass) {
		heap.BeginDraw();
		(void)heap.Acquire(request, view);
		heap.Rebind(executor);
		Run(heap, scheduler, kernel, kernel.marked, slots[Read], slots[Read], 1, 1);
		textures.RunGarbageCollector();
		Wait(scheduler);
	}
	const auto* evicted = Access::Find(textures, images[Unread]);
	Check(evicted == nullptr || !evicted->registered, "the texture cache frees the parked texture under pressure");
	Check(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureEvictions) > evictions,
	      "the eviction is counted");
	for (const auto texture: {Read, Target, Written}) {
		const auto* image = Access::Find(textures, images[texture]);
		Check(image != nullptr && image->registered, "the read texture, the target and the GPU-written texture stay");
	}

	Access::Collect(heap, t0 + std::chrono::seconds(64));
	Wait(scheduler);
	Access::Collect(heap, t0 + std::chrono::seconds(65));
	Wait(scheduler);
	const auto stamp = Access::ReadStamp(heap, slots[Read]);
	Access::Collect(heap, t0 + std::chrono::seconds(66));
	Wait(scheduler);
	Access::Collect(heap, t0 + std::chrono::seconds(67));
	Wait(scheduler);
	Check(Access::ReadStamp(heap, slots[Read]) == stamp, "a cleared bitmap reports no read when no shader ran");
	Check(BitmapClear(scheduler, graphics, heap), "the device bitmap stays zero without reads");

	Run(heap, scheduler, kernel, kernel.marked, parked, slots[Read], 1, 1);
	Wait(scheduler);
	const auto null_reads = Lanes0(kernel);
	Check(null_reads[0] == 0u && SameTexel(null_reads[1], texels[Read][1]),
	      "a parked slot reads zero while its neighbour lane reads the live texture");
	Access::Collect(heap, t0 + std::chrono::seconds(68));
	Wait(scheduler);
	Access::Collect(heap, t0 + std::chrono::seconds(69));
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table is admitted after the read");
	heap.Rebind(executor);
	const auto back = Access::Slot(heap, values[Unread]);
	const auto back_image = back != 0u ? Access::ImageOf(heap, back) : ImageId {};
	Check(back != 0u && back != parked && !Access::Parked(heap, back) && static_cast<bool>(back_image),
	      "a parked slot read by a shader comes back with an image");
	Run(heap, scheduler, kernel, kernel.marked, back, back, 1, 1);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[3], texels[Unread][3]), "the shader reads the texture again through its new slot");
	if (back_image) {
		auto* image = Access::Find(textures, back_image);
		Check(image != nullptr && image->heap_refs.load() != 0u, "the texture made again is pinned by the heap");
		if (image != nullptr) {
			const auto after = ReadImage(scheduler, graphics, *image);
			Check(after == before, "the texture made again from guest memory has the same bytes");
		}
	}
	Access::Relax(graphics);
	{
		auto* target_img = Access::Find(textures, images[Target]);
		Check(target_img != nullptr, "target image exists before unread BufferModified test");
		if (target_img != nullptr) {
			const auto updates_before = Access::Updates(heap);
			target_img->MarkBufferModified();
			heap.BeginDraw();
			Check(heap.Acquire(request, view), "table remains live across unread BufferModified rebind");
			heap.Rebind(executor);
			Check(Access::Updates(heap) == updates_before,
			      "unread BufferModified target parks without re-uploading");
			const auto parked_target = Access::Slot(heap, values[Target]);
			Check(parked_target != 0u && parked_target != slots[Target] &&
			          Access::Parked(heap, parked_target) && !Access::ImageOf(heap, parked_target),
			      "unread BufferModified target moves to a parked slot");
			Run(heap, scheduler, kernel, kernel.marked, parked_target, parked_target, 1, 1);
			Wait(scheduler);
			Access::Collect(heap, t0 + std::chrono::seconds(70));
			Wait(scheduler);
			Access::Collect(heap, t0 + std::chrono::seconds(71));
			heap.BeginDraw();
			Check(heap.Acquire(request, view), "table stays live after reading parked BufferModified target");
			heap.Rebind(executor);
			const auto unparked_target = Access::Slot(heap, values[Target]);
			Check(unparked_target != 0u && unparked_target != parked_target &&
			          !Access::Parked(heap, unparked_target) &&
			          static_cast<bool>(Access::ImageOf(heap, unparked_target)),
			      "parked BufferModified target unparks cleanly when sampled");
		}
	}
	{
		const uint64_t alias_addr = address + 0x40000u;
		ImageInfo      alias_a {};
		alias_a.data.address    = alias_addr;
		alias_a.pixel_format    = vk::Format::eR8G8B8A8Unorm;
		alias_a.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
		alias_a.extent          = vk::Extent3D {64, 16, 1};
		alias_a.pitch           = 64;
		alias_a.bytes_per_block = 4;
		alias_a.UpdateSize();
		ImageInfo alias_b {};
		alias_b.data.address    = alias_addr;
		alias_b.pixel_format    = vk::Format::eR32Uint;
		alias_b.guest_format    = Prospero::BufferFormat::k32UInt;
		alias_b.extent          = vk::Extent3D {64, 16, 1};
		alias_b.pitch           = 64;
		alias_b.bytes_per_block = 4;
		alias_b.UpdateSize();
		Check(alias_a.data.size == alias_b.data.size, "multi-alias clear images match byte size");
		ImageViewInfo view_a {};
		view_a.format = alias_a.pixel_format;
		view_a.type   = vk::ImageViewType::e2D;
		view_a.usage  = vk::ImageUsageFlagBits::eColorAttachment;
		ImageViewInfo view_b {};
		view_b.format = alias_b.pixel_format;
		view_b.type   = vk::ImageViewType::e2D;
		view_b.usage  = vk::ImageUsageFlagBits::eColorAttachment;
		TextureCache::ImageDesc desc_a {alias_a, view_a, TextureCache::BindingType::RenderTarget};
		TextureCache::ImageDesc desc_b {alias_b, view_b, TextureCache::BindingType::RenderTarget};
		const auto              id_a = textures.FindImage(desc_a, true);
		const auto              id_b = textures.FindImage(desc_b, true);
		Check(static_cast<bool>(id_a) && static_cast<bool>(id_b) && id_a != id_b,
		      "multi-alias clear test registered two distinct images at the same address and size");
		const bool cleared = textures.ClearImageFromBuffer(scheduler.Current(), alias_addr, alias_a.data.size, 0u);
		Check(cleared, "ClearImageFromBuffer succeeds with multiple matching-size aliases");
		if (cleared) {
			const auto* img_a = Access::Find(textures, id_a);
			const auto* img_b = Access::Find(textures, id_b);
			Check(img_a != nullptr && img_a->IsGpuModified() && img_b != nullptr && img_b->IsGpuModified(),
			      "ClearImageFromBuffer clears and marks all matching-size aliases");
		}
	}
	{
		int                                 idle_owner = 0;
		std::array<IR::DescriptorValue, 1>  list_vals {values[Written]};
		IR::ImageHeapList                   idle_list {.owner  = &idle_owner,
		                                               .resource = 0u,
		                                               .root   = &root,
		                                               .values = list_vals};
		IR::ImageHeapView                   idle_view {};
		heap.BeginDraw();
		Check(heap.AcquireList(idle_list, idle_view), "idle list acquires successfully");
		heap.Rebind(executor);
		Check(Access::ListCount(heap) == 1u, "idle list is tracked after acquisition");
		heap.BeginDraw();
		for (int frame = 0; frame < 66; ++frame) {
			Access::Collect(heap, t0 + std::chrono::seconds(72 + frame));
		}
		Wait(scheduler);
		Access::Collect(heap, t0 + std::chrono::seconds(140));
		Check(Access::ListCount(heap) == 0u,
		      "idle list is reclaimed after IdleListFrames without acquisition");
	}
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
	std::printf("%s: parked=%llu read_again=%llu readbacks=%llu\n", g_name,
	            static_cast<unsigned long long>(heap.Reads().parked),
	            static_cast<unsigned long long>(heap.Reads().unparked),
	            static_cast<unsigned long long>(heap.Reads().readbacks));
}

void CheckDeferredListUpdates(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map backing for deferred list update check");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);

	const uint64_t base_a = address + 0x20000u;
	const uint64_t base_b = address + 0x24000u;
	const auto     val_a  = HeapTexture(base_a);
	const auto     val_b  = HeapTexture(base_b);
	const auto     write_texels = [&](uint64_t base, uint8_t value) {
		std::array<uint8_t, TexelCount> data {};
		data.fill(value);
		Libs::LibKernel::Memory::WriteBacking(base, data.data(), TexelCount);
		buffers.InvalidateMemory(base, TexelCount);
	};
	write_texels(base_a, 0x22u);
	write_texels(base_b, 0x33u);

	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	int                                owner_a = 0;
	int                                owner_b = 0;
	std::array<IR::DescriptorValue, 1> vals_a {val_a};
	std::array<IR::DescriptorValue, 1> vals_b {val_b};
	const IR::ImageHeapList            list_a {.owner = &owner_a, .resource = 0u, .root = &root, .values = vals_a};
	const IR::ImageHeapList            list_b {.owner = &owner_b, .resource = 0u, .root = &root, .values = vals_b};
	IR::ImageHeapView                  view_a {};
	IR::ImageHeapView                  view_b {};

	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes)) {
		Check(false, "create pipelines for deferred list update check");
		return;
	}

	heap.BeginDraw();
	Check(heap.AcquireList(list_a, view_a), "acquire list A initially");
	heap.Rebind(executor);
	const auto slot_a = Access::Slot(heap, val_a);
	const auto id_a   = slot_a != 0u ? Access::ImageOf(heap, slot_a) : ImageId {};
	auto*      img_a  = id_a ? Access::Find(textures, id_a) : nullptr;
	Check(slot_a != 0u && img_a != nullptr, "list A resolves to a live image");
	if (img_a == nullptr) {
		scheduler.Finish();
		renderer.UnmapMemory(address, bytes);
		return;
	}
	Run(heap, scheduler, kernel, kernel.plain, slot_a, slot_a, 1u, 1u);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[0], 0x22u), "list A samples initial texel value");

	heap.BeginDraw();
	Check(heap.AcquireList(list_b, view_b), "acquire list B initially");
	heap.Rebind(executor);
	const auto slot_b = Access::Slot(heap, val_b);
	Check(slot_b != 0u, "list B resolves to a live slot");
	Run(heap, scheduler, kernel, kernel.plain, slot_b, slot_b, 1u, 1u);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[0], 0x33u), "list B samples initial texel value");

	write_texels(base_a, 0x77u);
	const auto uploads_before = img_a->uploads;
	const auto updates_before = Access::Updates(heap);
	img_a->MarkBufferModified();

	heap.BeginDraw();
	Check(heap.AcquireList(list_b, view_b), "re-acquire list B while list A is inactive");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before && Access::Updates(heap) == updates_before && img_a->IsBufferModified(),
	      "inactive list-only BufferModified image is deferred without uploading");
	Run(heap, scheduler, kernel, kernel.plain, slot_b, slot_b, 1u, 1u);
	Wait(scheduler);

	Access::ClearColorUnorm(textures, scheduler.Current(), id_a, img_a->backing.format, 0xAAu);
	heap.BeginDraw();
	Check(heap.AcquireList(list_a, view_a), "re-acquire list A after full GPU overwrite");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before && Access::Updates(heap) == updates_before && !img_a->IsBufferModified(),
	      "deferred inactive list-only image skipped upload after GPU overwrite");
	Run(heap, scheduler, kernel, kernel.plain, slot_a, slot_a, 1u, 1u);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[0], 0xAAu), "list A samples GPU-overwritten texel cleanly after deferred skip");

	write_texels(base_a, 0x55u);
	img_a->MarkBufferModified();
	heap.BeginDraw();
	Check(heap.AcquireList(list_b, view_b), "run unrelated list B after second BufferModified");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before && Access::Updates(heap) == updates_before && img_a->IsBufferModified(),
	      "second inactive BufferModified stays deferred during unrelated list B");
	Run(heap, scheduler, kernel, kernel.plain, slot_b, slot_b, 1u, 1u);
	Wait(scheduler);

	heap.BeginDraw();
	Check(heap.AcquireList(list_a, view_a), "activate list A to flush deferred BufferModified");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before + 1u && !img_a->IsBufferModified(),
	      "activating list A flushes deferred BufferModified upload once");
	Run(heap, scheduler, kernel, kernel.plain, slot_a, slot_a, 1u, 1u);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[0], 0x55u), "list A samples newly uploaded BufferModified texel");

	write_texels(base_a, 0xCCu);
	const auto uploads_before_promote = img_a->uploads;
	img_a->MarkBufferModified();
	heap.BeginDraw();
	Check(heap.AcquireList(list_b, view_b), "defer list A before bindless table promotion");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before_promote && img_a->IsBufferModified(),
	      "list A update stays deferred before table promotion");
	Run(heap, scheduler, kernel, kernel.plain, slot_b, slot_b, 1u, 1u);
	Wait(scheduler);

	Libs::LibKernel::Memory::WriteBacking(address, val_a.dwords.data(), sizeof(val_a.dwords));
	buffers.InvalidateMemory(address, sizeof(val_a.dwords));
	const auto                 profile = IR::ImageTableHeapProfile(root, false);
	const IR::ImageHeapRequest table_req {.base  = address,
	                                      .size  = 32u,
	                                      .step  = 32u,
	                                      .count = 1u,
	                                      .root  = &profile,
	                                      .table = true};
	IR::ImageHeapView table_view {};
	heap.BeginDraw();
	Check(heap.Acquire(table_req, table_view), "acquire bindless table promoting deferred list element");
	heap.Rebind(executor);
	Check(img_a->uploads == uploads_before_promote + 1u && !img_a->IsBufferModified(),
	      "promoting deferred list element to bindless table flushes upload");
	Run(heap, scheduler, kernel, kernel.plain, slot_a, slot_a, 1u, 1u);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[0], 0xCCu), "promoted table element samples updated BufferModified texel");

	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

std::vector<uint32_t> SlotWords(CommandScheduler& scheduler, GraphicContext& graphics, const ImageHeap& heap,
                                uint64_t slots, uint32_t count) {
	const auto* source = Access::SlotBuffer(heap, slots);
	if (source == nullptr) return {};
	const auto bytes = uint64_t {count} * sizeof(uint32_t);
	Buffer     host(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, bytes);
	auto&      command = scheduler.Current();
	command.EndRendering();
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 1,
	                                 &barrier, 0, nullptr, 0, nullptr);
	host.CopyFrom(command, *source, 0, 0, bytes);
	Wait(scheduler);
	host.Invalidate(0, bytes);
	std::vector<uint32_t> words(count);
	std::memcpy(words.data(), host.Mapped().data(), bytes);
	return words;
}

void CheckFormatReads(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map the format sampling fixture");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap      = renderer.GetImageHeap();
	auto& buffers   = renderer.GetBufferCache();
	auto& executor  = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);
	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes)) {
		Check(false, "create format sampling pipelines");
		return;
	}
	using F = Prospero::BufferFormat;
	using N = Prospero::TextureNumericClass;
	constexpr std::array formats {F::k16UInt, F::k16SInt, F::k16UNorm, F::k8_8_8_8Srgb,
	                             F::kBc1UNorm, F::kBc1Srgb, F::kBc3UNorm, F::kBc3Srgb};
	for (size_t index = 0; index < formats.size(); ++index) {
		const auto format     = formats[index];
		const auto numeric    = Prospero::SampledTextureNumericClass(format);
		const bool compressed = index >= 4u;
		const bool srgb       = format == F::k8_8_8_8Srgb || format == F::kBc1Srgb || format == F::kBc3Srgb;
		const float tolerance = compressed ? 0.005f : srgb ? 1.0f / 255.0f : 0.0001f;
		std::array<uint8_t, 0x1000>      payload {};
		std::array<uint32_t, TexelCount> expected {};
		for (uint32_t x = 0; x < TexelCount; ++x) {
			const uint16_t raw = numeric == N::Sint ? static_cast<uint16_t>(-1 - static_cast<int32_t>(x) * 2047) :
			                     static_cast<uint16_t>(65535u - x * 4093u);
			float red = static_cast<float>(raw) / 65535.0f;
			if (compressed) {
				const size_t block_size = index >= 6u ? 16u : 8u;
				const auto block = (x / 4u) * block_size;
				const auto color = block + (block_size == 16u ? 8u : 0u);
				payload[block] = 255u;
				payload[color] = 0u;
				payload[color + 1u] = 128u;
				payload[color + 2u] = 31u;
				payload[color + 4u] = static_cast<uint8_t>((x / 4u) % 2u == 0u ? 0u : 85u);
				red = (x / 4u) % 2u == 0u ? 132.0f / 255.0f : 0.0f;
			} else if (format == F::k8_8_8_8Srgb) {
				payload[x * 4u] = static_cast<uint8_t>(64u + x * 11u);
				red = payload[x * 4u] / 255.0f;
			} else {
				std::memcpy(payload.data() + x * sizeof(raw), &raw, sizeof(raw));
			}
			if (srgb) red = red <= 0.04045f ? red / 12.92f : std::pow((red + 0.055f) / 1.055f, 2.4f);
			if (numeric == N::Uint) expected[x] = raw;
			else if (numeric == N::Sint) expected[x] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
			else std::memcpy(&expected[x], &red, sizeof(red));
		}
		const auto base = address + 0x10000u + index * payload.size();
		const auto value = HeapTexture(base, format);
		Libs::LibKernel::Memory::WriteBacking(base, payload.data(), payload.size());
		Libs::LibKernel::Memory::WriteBacking(address, value.dwords.data(), sizeof(value.dwords));
		buffers.InvalidateMemory(address, bytes);
		IR::ImageResource root;
		root.resource_class = IR::ImageResourceClass::Sampled;
		root.read           = true;
		root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		const auto kinds = IR::GenericHeapKinds(root);
		const IR::ImageHeapRequest request {.base = address, .size = 32u, .step = 32u, .count = 1u,
		                                    .root = &root, .fixed_kinds = kinds};
		IR::ImageHeapView view;
		heap.BeginDraw();
		if (!heap.Acquire(request, view)) {
			Check(false, "admit the sampled format into the typed heap");
			continue;
		}
		heap.Rebind(executor);
		Access::Fill(heap, scheduler.Current());
		const auto words = SlotWords(scheduler, graphics, heap, view.slots, 8u);
		if (words.empty() || words[0] == 0u) {
			Check(false, "the sampled format has a non-null heap slot: " + std::to_string(static_cast<uint32_t>(format)));
			continue;
		}
		Check((words[0] >> IR::ImageHeapKindShift) == (numeric == N::Uint ? 1u : numeric == N::Sint ? 2u : 0u),
		      "the sampled format selects its typed heap arm");
		const auto pipeline = Pipeline(kernel, ShaderText(false, true, numeric));
		Check(static_cast<bool>(pipeline), "assemble the typed fetch shader");
		if (!pipeline) continue;
		kernel.extra.push_back(pipeline);
		const auto slot = words[0] & ((1u << IR::ImageHeapKindShift) - 1u);
		Run(heap, scheduler, kernel, pipeline, slot, slot, 1u, 1u);
		Wait(scheduler);
		const auto actual = Lanes0(kernel);
		for (uint32_t lane = 0; lane < Lanes; ++lane) {
			const auto wanted = expected[lane % TexelCount];
			float got_float = 0.0f, wanted_float = 0.0f;
			std::memcpy(&got_float, &actual[lane], sizeof(got_float));
			std::memcpy(&wanted_float, &wanted, sizeof(wanted_float));
			Check(numeric == N::Float ? std::isfinite(got_float) && std::abs(got_float - wanted_float) <= tolerance :
			                           actual[lane] == wanted,
			      "sampled texel matches the format oracle: format=" + std::to_string(static_cast<uint32_t>(format)) +
			      " lane=" + std::to_string(lane) + " actual=" + std::to_string(got_float) + " expected=" + std::to_string(wanted_float) +
			      " actual_bits=" + std::to_string(actual[lane]) + " expected_bits=" + std::to_string(wanted));
		}
		std::printf("%s: sampled format=%u numeric=%u lanes=%u\n", g_name, static_cast<uint32_t>(format),
		            static_cast<uint32_t>(numeric), Lanes);
	}
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void CheckFixedArms(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map the texture table into the GPU mirror");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap    = renderer.GetImageHeap();
	auto& buffers = renderer.GetBufferCache();
	RenderExecutorTestAccess::Reset(renderer.GetRenderExecutor());

	const std::array<Prospero::BufferFormat, 2> formats {Prospero::BufferFormat::k8UInt, Prospero::BufferFormat::k8UNorm};
	std::array<IR::DescriptorValue, 2>          values {};
	const auto odd = HeapTexture(address + 0x18000u, Prospero::BufferFormat::k11_11_10UNorm);
	for (const uint64_t table: {address + 0x400u, address + 0x600u}) {
		Libs::LibKernel::Memory::WriteBacking(table + 32u, odd.dwords.data(), sizeof(odd.dwords));
		buffers.InvalidateMemory(table + 32u, sizeof(odd.dwords));
	}
	for (uint32_t texture = 0; texture < values.size(); ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * 0x4000u;
		values[texture] = HeapTexture(base, formats[texture]);
		std::array<uint8_t, TexelCount> texels {};
		texels.fill(static_cast<uint8_t>(7u + texture));
		Libs::LibKernel::Memory::WriteBacking(base, texels.data(), TexelCount);
		buffers.InvalidateMemory(base, TexelCount);
		for (const uint64_t table: {address, address + 0x200u, address + 0x400u, address + 0x600u}) {
			if (texture == 1u && table >= address + 0x400u) continue;
			Libs::LibKernel::Memory::WriteBacking(table + uint64_t {texture} * 32u, values[texture].dwords.data(),
			                                      sizeof(values[texture].dwords));
			buffers.InvalidateMemory(table + uint64_t {texture} * 32u, sizeof(values[texture].dwords));
		}
	}
	auto volume = HeapTexture(address + 0x18000u);
	volume.dwords[3] = 0xfacu | (static_cast<uint32_t>(Prospero::ImageType::kColor3D) << 28u);
	for (const auto& [offset, value]: {std::pair {0u, values[0]}, std::pair {32u, volume}}) {
		Libs::LibKernel::Memory::WriteBacking(address + 0x800u + offset, value.dwords.data(), sizeof(value.dwords));
		buffers.InvalidateMemory(address + 0x800u + offset, sizeof(value.dwords));
	}
	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.read           = true;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const std::array<uint32_t, 3> kinds {3u, 5u, 7u};
	const std::array<uint32_t, 1> float_only {3u};
	const IR::ImageHeapRequest    discovered {.base = address, .size = 64u, .step = 32u, .count = 2u, .root = &root};
	auto                          fixed = discovered;
	fixed.fixed_kinds                   = kinds;
	auto narrow                         = discovered;
	narrow.base                         = address + 0x200u;
	narrow.fixed_kinds                  = float_only;

	heap.BeginDraw();
	auto odd_fixed      = fixed;
	odd_fixed.base      = address + 0x400u;
	auto odd_discovered = discovered;
	odd_discovered.base = address + 0x600u;
	auto mixed_fixed    = fixed;
	mixed_fixed.base    = address + 0x800u;
	mixed_fixed.bounded = true;
	auto unbounded_fixed    = fixed;
	unbounded_fixed.base    = address + 0x800u;
	IR::ImageHeapView exact_view, fixed_view, narrow_view, null_view, odd_view, odd_fixed_view, mixed_view, unbounded_view;
	Check(heap.Acquire(discovered, exact_view), "the heap admits a table of a uint and a float texture");
	Check(heap.Acquire(fixed, fixed_view), "the heap admits the same table with fixed kinds");
	Check(!heap.Acquire(narrow, narrow_view), "a table with a kind outside the fixed list is refused");
	Check(heap.Acquire(odd_discovered, odd_view), "a discovered shape reads a texture it cannot type as null");
	Check(heap.Acquire(odd_fixed, odd_fixed_view),
	      "a fixed shape admits a texture it cannot type on a sentinel slot while no shader reads it");
	Check(heap.Acquire(mixed_fixed, mixed_view),
	      "a fixed shape admits a bounded table holding a texture of another dimension, which every form of it reads as null");
	Check(heap.Acquire(unbounded_fixed, unbounded_view),
	      "a fixed shape admits a table that is not bounded when it holds a texture of another dimension, which no "
	      "arm of it can read, as null");
	Check(heap.NullSlots(null_view) && null_view.slot_count == 1u && null_view.slots != 0u,
	      "the heap hands out an empty slot buffer");
	Check(exact_view.kinds.size() == 2u && fixed_view.kinds.size() == kinds.size(),
	      "a fixed shape lists every fixed kind, a discovered shape only the kinds it saw");
	heap.Rebind(renderer.GetRenderExecutor());
	auto& command = scheduler.Current();
	command.EndRendering();
	Access::Fill(heap, command);
	Wait(scheduler);
	const auto exact_table = SlotWords(scheduler, graphics, heap, exact_view.slots, 16u);
	const auto fixed_table = SlotWords(scheduler, graphics, heap, fixed_view.slots, 16u);
	const auto null_words  = SlotWords(scheduler, graphics, heap, null_view.slots, 2u);
	const auto mixed_table = SlotWords(scheduler, graphics, heap, mixed_view.slots, 16u);
	Check(mixed_table.size() == 16u && mixed_table[0] != 0u && mixed_table[8] == 0u,
	      "the fixed shape gives the texture of the root dimension a slot and the texture of another dimension none");
	constexpr uint32_t Element         = (1u << IR::ImageHeapKindShift) - 1u;
	const auto         odd_table       = SlotWords(scheduler, graphics, heap, odd_fixed_view.slots, 16u);
	const auto         sentinel        = odd_table.size() == 16u ? odd_table[8] & Element : 0u;
	Check(odd_table.size() == 16u && (odd_table[0] & Element) != 0u && sentinel != 0u &&
	          sentinel != (odd_table[0] & Element),
	      "the texture a fixed shape cannot type points at a sentinel slot of its own");
	const auto unbounded_table = SlotWords(scheduler, graphics, heap, unbounded_view.slots, 16u);
	Check(unbounded_table.size() == 16u && unbounded_table[0] != 0u && unbounded_table[8] == 0u,
	      "the unbounded fixed shape also gives the texture of another dimension no slot");
	std::vector<uint32_t> exact_words, fixed_words;
	if (exact_table.size() == 16u && fixed_table.size() == 16u) {
		exact_words = {exact_table[0], exact_table[8]};
		fixed_words = {fixed_table[0], fixed_table[8]};
	}
	if (exact_words.size() != 2u || fixed_words.size() != 2u || null_words.size() != 2u) {
		Check(false, "read back the slot buffers");
	} else {
		Check((exact_words[0] >> IR::ImageHeapKindShift) == 0u && (exact_words[1] >> IR::ImageHeapKindShift) == 1u,
		      "a discovered shape numbers its arms in the order the table shows its kinds");
		Check((fixed_words[0] >> IR::ImageHeapKindShift) == 1u && (fixed_words[1] >> IR::ImageHeapKindShift) == 0u,
		      "a fixed shape gives each texture the arm of its kind in the fixed list");
		Check((fixed_words[0] & Element) == (exact_words[0] & Element) && (fixed_words[0] & Element) != 0u &&
		          (fixed_words[1] & Element) == (exact_words[1] & Element) && (fixed_words[1] & Element) != 0u,
		      "both shapes point at the same heap elements");
		Check(null_words[0] == 0u && null_words[1] == 0u, "the empty slot buffer reads zero");
	}
	const auto late = HeapTexture(address + 0x1c000u, Prospero::BufferFormat::k11_11_10UNorm);
	ImageHeapSlots::Miss fixed_miss {}, exact_miss {};
	Check(Access::LateMiss(heap, fixed_view.slots, address + 32u, late, fixed_miss) &&
	          Access::LateMiss(heap, exact_view.slots, address + 32u, late, exact_miss),
	      "the admitted views are found for a late miss");
	Check(!Access::Overflowed(heap, fixed_view.slots), "the fixed view is admitted before the late miss");
	Access::AdmitLate(heap, exact_miss);
	Check(!Access::Overflowed(heap, exact_view.slots), "a discovered view keeps a late texture of no kind as null");
	Access::AdmitLate(heap, fixed_miss);
	Check(!Access::Overflowed(heap, fixed_view.slots),
	      "a fixed view keeps a texture of no kind that arrives late on its sentinel while no shader reads it");
	ImageHeapSlots::Miss dropped_miss {}, untyped_miss {};
	Check(Access::LateMiss(heap, mixed_view.slots, address + 0x800u + 32u, volume, dropped_miss) &&
	          Access::LateMiss(heap, mixed_view.slots, address + 0x800u + 32u, late, untyped_miss),
	      "the bounded fixed view is found for a late miss");
	Check(!Access::Overflowed(heap, mixed_view.slots), "the bounded fixed view is admitted before the late miss");
	Access::AdmitLate(heap, dropped_miss);
	Access::AdmitLate(heap, dropped_miss);
	Check(!Access::Overflowed(heap, mixed_view.slots),
	      "a bounded fixed view keeps a texture of another dimension that arrives late as null, the first time and after");
	Access::AdmitLate(heap, untyped_miss);
	Check(!Access::Overflowed(heap, mixed_view.slots),
	      "a bounded fixed view keeps a texture of no kind that arrives late on its sentinel too");
	ImageHeapSlots::Miss foreign_miss {};
	Check(Access::LateMiss(heap, unbounded_view.slots, address + 0x800u + 32u, volume, foreign_miss),
	      "the unbounded fixed view is found for a late miss");
	Access::AdmitLate(heap, foreign_miss);
	Check(!Access::Overflowed(heap, unbounded_view.slots),
	      "an unbounded fixed view keeps a texture of another dimension that arrives late as null");
	Access::MarkRead(heap, sentinel);
	Access::Collect(heap, Clock::now());
	Wait(scheduler);
	Access::Collect(heap, Clock::now());
	heap.BeginDraw();
	Check(!heap.Acquire(odd_fixed, odd_fixed_view),
	      "once a shader reads the sentinel, the fixed shape refuses the texture it cannot type");
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
	std::printf("%s: exact=%08x,%08x fixed=%08x,%08x\n", g_name, exact_words.empty() ? 0u : exact_words[0],
	            exact_words.size() < 2u ? 0u : exact_words[1], fixed_words.empty() ? 0u : fixed_words[0],
	            fixed_words.size() < 2u ? 0u : fixed_words[1]);
}

void CheckReuseInFlight(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	constexpr uint32_t Count  = 16385u;
	constexpr uint32_t Groups = 256u;
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map the textures into the GPU mirror");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);
	std::array<IR::DescriptorValue, 2> values {};
	for (uint32_t texture = 0; texture < values.size(); ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * 0x4000u;
		values[texture] = HeapTexture(base, Prospero::BufferFormat::k32UInt);
		std::array<uint32_t, TexelCount> texels {};
		texels.fill(texture + 1u);
		Libs::LibKernel::Memory::WriteBacking(base, texels.data(), sizeof(texels));
		buffers.InvalidateMemory(base, sizeof(texels));
	}
	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes * Groups)) {
		Check(false, "build the reading kernels");
		return;
	}
	auto       text = ShaderText(false, true, Prospero::TextureNumericClass::Uint);
	const auto xor_at = text.find("OpBitwiseXor %u32 %old_acc %bits");
	if (xor_at != std::string::npos) text.replace(xor_at, std::strlen("OpBitwiseXor"), "OpIAdd");
	const auto sum = Pipeline(kernel, text);
	kernel.extra.push_back(sum);
	if (!sum) {
		Check(false, "build the summing kernel");
		return;
	}
	IR::ImageResource root;
	root.resource_class = IR::ImageResourceClass::Sampled;
	root.read           = true;
	root.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const std::array<uint32_t, 3> kinds {3u, 5u, 7u};
	const int                     reader = 0, other = 0;
	const IR::DescriptorValue     none {.dword_count = 8u};
	const auto list = [&](const int& owner, const IR::DescriptorValue& value) {
		return IR::ImageHeapList {.owner = &owner, .resource = 0u, .root = &root, .values = std::span(&value, 1u), .fixed_kinds = kinds};
	};
	constexpr uint32_t Vacant = 1000u;
	Access::FillPinned(heap, heap.Capacity());
	Access::Vacate(heap, Vacant);
	heap.BeginDraw();
	IR::ImageHeapView view;
	Check(heap.AcquireList(list(reader, values[0]), view), "the only free slot takes the first texture");
	const auto slot = Access::Slot(heap, values[0]);
	Check(slot == Vacant, "the first texture holds the only free slot of the heap, not " + std::to_string(slot));
	heap.Rebind(executor);
	Run(heap, scheduler, kernel, sum, slot, slot, Count, Groups);
	const auto reading = scheduler.CurrentTick();
	scheduler.Flush();
	Check(!scheduler.IsFree(reading), "the dispatch that reads the slot is still running when the slot is released");
	heap.BeginDraw();
	Check(heap.AcquireList(list(reader, none), view), "the reading list lets its texture go");
	IR::ImageHeapView refused;
	Check(!heap.AcquireList(list(other, values[1]), refused),
	      "a full heap refuses a texture whose only slot is still read, rather than binding it as null");
	scheduler.Flush();
	heap.BeginDraw();
	IR::ImageHeapView handed;
	Check(heap.AcquireList(list(other, values[1]), handed), "the slot is handed over once its reader can complete");
	Check(Access::Slot(heap, values[1]) == slot, "the second texture reuses the slot of the first");
	Check(scheduler.IsFree(reading), "the slot is reused only after the dispatch that reads it has completed");
	const auto first = Lanes0(kernel);
	Check(std::ranges::all_of(first, [](uint32_t value) { return value == Count; }),
	      "the dispatch in flight read only the first texture: lane 0 summed " + std::to_string(first[0]) + ", not " +
	          std::to_string(Count));
	heap.Rebind(executor);
	Run(heap, scheduler, kernel, sum, slot, slot, 3u, 1u);
	Wait(scheduler);
	const auto second = Lanes0(kernel);
	Check(std::ranges::all_of(second, [](uint32_t value) { return value == 6u; }),
	      "a dispatch after the handover reads the second texture: lane 0 summed " + std::to_string(second[0]));
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void CheckCrowded(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);

	constexpr uint32_t Hot = 0, Once = 1, ColdFirst = 2, ColdSecond = 3, HotAlias = 4, ColdAlias = 5;
	constexpr uint32_t TableSize = ColdAlias + 1;
	std::array<IR::DescriptorValue, TableSize>             values {};
	std::array<std::array<uint8_t, TexelCount>, TableSize> texels {};
	for (uint32_t texture = 0; texture < TableSize; ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * 0x4000u;
		values[texture] = HeapTexture(base);
		for (uint32_t texel = 0; texel < TexelCount; ++texel) {
			texels[texture][texel] = static_cast<uint8_t>(3u + texture * 41u + texel * 13u);
		}
		Libs::LibKernel::Memory::WriteBacking(base, texels[texture].data(), TexelCount);
		buffers.InvalidateMemory(base, TexelCount);
		if (texture == HotAlias || texture == ColdAlias) {
			values[texture] = values[texture == HotAlias ? Hot : ColdFirst];
			values[texture].dwords[3] ^= 1u << 3u;
		}
		Libs::LibKernel::Memory::WriteBacking(address + uint64_t {texture} * 32u, values[texture].dwords.data(),
		                                      sizeof(values[texture].dwords));
		buffers.InvalidateMemory(address + uint64_t {texture} * 32u, sizeof(values[texture].dwords));
	}
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto                 profile = IR::ImageTableHeapProfile(root, false);
	const IR::ImageHeapRequest request {.base  = address,
	                                    .size  = TableSize * 32u,
	                                    .step  = 32u,
	                                    .count = TableSize,
	                                    .root  = &profile,
	                                    .table = true};
	IR::ImageHeapView view;
	heap.BeginDraw();
	if (!heap.Acquire(request, view)) {
		Check(false, "the heap admits the table with aliased views");
		return;
	}
	heap.Rebind(executor);

	std::array<uint32_t, TableSize> slots {};
	std::array<ImageId, TableSize>  images {};
	for (uint32_t texture = 0; texture < TableSize; ++texture) {
		slots[texture]  = Access::Slot(heap, values[texture]);
		images[texture] = slots[texture] != 0u ? Access::ImageOf(heap, slots[texture]) : ImageId {};
		Check(slots[texture] != 0u && static_cast<bool>(images[texture]), "each texture resolves to a heap slot and an image");
	}
	if (!std::ranges::all_of(images, [](ImageId id) { return static_cast<bool>(id); })) return;
	Check(images[Hot] == images[HotAlias] && slots[Hot] != slots[HotAlias] &&
	          images[ColdFirst] == images[ColdAlias] && slots[ColdFirst] != slots[ColdAlias],
	      "different component mappings pin the same allocation through distinct slots");
	std::array<uint64_t, TableSize> charges {};
	for (uint32_t texture = 0; texture < TableSize; ++texture) {
		const auto& charge = Access::Find(textures, images[texture])->backing.charge;
		charges[texture]   = charge.bytes;
		Check(charge.local && charge.bytes != 0u, "each texture is charged to device-local memory");
	}
	const auto cold_before = ReadImage(scheduler, graphics, *Access::Find(textures, images[ColdFirst]));
	Check(std::ranges::equal(cold_before, texels[ColdFirst]), "the cold texture holds the guest bytes before eviction");

	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes)) {
		Check(false, "the marking pipelines");
		return;
	}
	const auto t0 = Clock::now();
	const auto at = [&](uint32_t ms) { return t0 + std::chrono::milliseconds(ms); };
	Run(heap, scheduler, kernel, kernel.marked, slots[Hot], slots[Once], 1, 1);
	Access::Collect(heap, at(100));
	Wait(scheduler);
	for (uint32_t pass = 1; pass <= 6u; ++pass) {
		Run(heap, scheduler, kernel, kernel.marked, slots[Hot], slots[Hot], 1, 1);
		Access::Collect(heap, at(100u + pass * 600u));
		Wait(scheduler);
	}
	Check(Access::ReadStamp(heap, slots[Hot]) > Access::ReadStamp(heap, slots[Once]) &&
	          Access::ReadStamp(heap, slots[Once]) != 0u && Access::ReadStamp(heap, slots[ColdFirst]) == 0u,
	      "the read stamps order the hot, the once read and the cold textures");
	Check(Access::Parking(heap) == 0u && !Access::Crowded(heap), "nothing is parked below the crowded mark");

	const uint64_t two_cold = charges[ColdFirst] + charges[ColdSecond];
	const uint64_t wanted   = two_cold - std::min(charges[ColdFirst], charges[ColdSecond]) / 2u;
	const uint64_t unit     = wanted / 5u;
	const uint64_t budget   = unit * 100u;
	const uint64_t usage    = GraphicContext::HeapImageThreshold(budget, true) + wanted;
	Check(usage >= GraphicContext::HeapImageThreshold(budget), "the test usage is past the crowded mark");
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table is drawn again before the crowded check");
	heap.Rebind(executor);
	Run(heap, scheduler, kernel, kernel.marked, slots[Hot], slots[Hot], 1, 1);
	Wait(scheduler);
	Access::Pressure(graphics, budget, usage);
	Check(graphics.LocalMemoryCrowded(), "the context reports crowded device-local memory");
	Access::Collect(heap, at(4800));
	Check(Access::Crowded(heap), "the heap enters the crowded state at the high watermark");
	Check(Access::Parking(heap) == 3u, "both cold images and the second view of the first image are parked");
	Check(heap.Reads().crowded_bytes == two_cold && heap.Reads().live == 4u, "aliases count once toward the release target");
	const auto pending = Access::PendingProbes(heap);
	std::string probes = Access::Views(heap, slots[ColdFirst]) + ";";
	for (const auto probe: pending) probes += " " + std::to_string(probe);
	Check(std::ranges::binary_search(pending, ColdFirst) && std::ranges::binary_search(pending, ColdSecond) &&
	          std::ranges::binary_search(pending, ColdAlias) && !std::ranges::binary_search(pending, HotAlias) &&
	          !std::ranges::binary_search(pending, Hot) && !std::ranges::binary_search(pending, Once),
	      "the batched repend queues the probes of the parked textures only (pending:" + probes + ")");
	for (const auto texture: {ColdFirst, ColdSecond, ColdAlias}) {
		Check(Access::Find(textures, images[texture])->heap_refs.load() == 0u, "a parked texture is no longer pinned");
	}
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table stays on the heap while slots are parked");
	heap.Rebind(executor);
	for (const auto texture: {ColdFirst, ColdSecond, ColdAlias}) {
		const auto slot = Access::Slot(heap, values[texture]);
		Check(slot != 0u && slot != slots[texture] && Access::Parked(heap, slot) && !Access::ImageOf(heap, slot),
		      "a cold texture moves to a parked slot with a null descriptor");
	}
	for (const auto texture: {Hot, Once, HotAlias}) {
		const auto slot = Access::Slot(heap, values[texture]);
		Check(slot == slots[texture] && !Access::Parked(heap, slot) && Access::ImageOf(heap, slot) == images[texture],
		      "the hot and the once read textures keep their slot and image");
	}
	Common::DebugCounters::SetEnabled(true);
	const auto evictions = Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureEvictions);
	textures.RunGarbageCollector();
	for (const auto texture: {ColdFirst, ColdSecond, ColdAlias}) {
		const auto* image = Access::Find(textures, images[texture]);
		Check(image == nullptr || !image->registered, "the texture cache frees a parked texture in the same pass");
	}
	Check(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureEvictions) >= evictions + 2u,
	      "the two evictions are counted");
	for (const auto texture: {Hot, Once, HotAlias}) {
		const auto* image = Access::Find(textures, images[texture]);
		Check(image != nullptr && image->registered, "the hot and the once read textures stay");
	}
	Wait(scheduler);

	Access::Pressure(graphics, budget, unit * 95u);
	Access::Collect(heap, at(5100));
	Wait(scheduler);
	Check(Access::Parking(heap) == 1u, "a higher usage parks the texture read once, the next least read");
	heap.BeginDraw();
	(void)heap.Acquire(request, view);
	heap.Rebind(executor);
	const auto hot = Access::Slot(heap, values[Hot]);
	Check(hot == slots[Hot] && !Access::Parked(heap, hot), "a texture read in each of the last readbacks is never parked");
	const auto once = Access::Slot(heap, values[Once]);
	Check(once != slots[Once] && Access::Parked(heap, once), "the texture read once moves to a parked slot");
	textures.RunGarbageCollector();
	Wait(scheduler);

	const auto parked = Access::Slot(heap, values[ColdFirst]);
	Run(heap, scheduler, kernel, kernel.marked, parked, slots[Hot], 1, 1);
	Wait(scheduler);
	const auto null_reads = Lanes0(kernel);
	Check(null_reads[0] == 0u && SameTexel(null_reads[1], texels[Hot][1]),
	      "a parked slot reads zero while its neighbour lane reads the hot texture");
	Access::Collect(heap, at(5400));
	Wait(scheduler);
	Access::Collect(heap, at(5700));
	heap.BeginDraw();
	Check(heap.Acquire(request, view), "the table is admitted after the read");
	heap.Rebind(executor);
	const auto back       = Access::Slot(heap, values[ColdFirst]);
	const auto back_image = back != 0u ? Access::ImageOf(heap, back) : ImageId {};
	Check(back != 0u && back != parked && !Access::Parked(heap, back) && static_cast<bool>(back_image),
	      "a parked slot read by a shader comes back with an image");
	if (back_image) {
		auto* image = Access::Find(textures, back_image);
		Check(image != nullptr && ReadImage(scheduler, graphics, *image) == cold_before,
		      "the texture made again has the same bytes");
	}
	graphics.TrimRecycledImages();
	vk::ImageCreateInfo heap_info {};
	heap_info.imageType     = vk::ImageType::e2D;
	heap_info.format        = vk::Format::eR8G8B8A8Unorm;
	heap_info.extent        = vk::Extent3D {48, 48, 1};
	heap_info.mipLevels     = 1;
	heap_info.arrayLayers   = 1;
	heap_info.samples       = vk::SampleCountFlagBits::e1;
	heap_info.tiling        = vk::ImageTiling::eOptimal;
	heap_info.usage         = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
	heap_info.sharingMode   = vk::SharingMode::eExclusive;
	heap_info.initialLayout = vk::ImageLayout::eUndefined;
	Check(GraphicContext::HeapImageThreshold(100ull << 30u) == (83ull << 30u), "large heaps reserve at most two extra GiB");
	Access::Pressure(graphics, 100ull << 20u, 69ull << 20u);
	Check(!graphics.LocalMemoryCrowded(), "heap allocation still prefers local memory at 69 percent");
	Access::Pressure(graphics, 100ull << 20u, 70ull << 20u);
	VulkanImage crowded_image {};
	Check(graphics.CreateImage(heap_info, crowded_image, ImageAllocation::HeapTexture) && crowded_image.spilled == Access::CanSpill(graphics) &&
	          crowded_image.charge.local != Access::CanSpill(graphics),
	      "a heap image made while memory is crowded is placed in system memory");
	if (crowded_image.image) graphics.DeleteImage(crowded_image);
	Run(heap, scheduler, kernel, kernel.marked, back, back, 1, 1);
	Wait(scheduler);
	Check(SameTexel(Lanes0(kernel)[3], texels[ColdFirst][3]), "the shader reads the texture again through its new slot");
	Access::Pressure(graphics, budget, GraphicContext::HeapImageThreshold(budget, true) - 1u);
	Access::Collect(heap, at(6100));
	Check(!Access::Crowded(heap) && !graphics.LocalMemoryCrowded(), "the crowded state ends below the low watermark");
	graphics.TrimRecycledImages();
	VulkanImage relaxed_image {};
	Check(graphics.CreateImage(heap_info, relaxed_image, ImageAllocation::HeapTexture) && !relaxed_image.spilled && relaxed_image.charge.local,
	      "a heap image made below the crowded mark stays on device-local memory");
	if (relaxed_image.image) graphics.DeleteImage(relaxed_image);
	graphics.TrimRecycledImages();
	Check(Access::CheckParkedSpilledRetention(graphics, textures, address),
	      "crowded GC discards local parked images while keeping non-local parked images until aged out");
	Access::Relax(graphics);
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
	std::printf("%s: crowded parks=%llu (%llu bytes) read_again=%llu readbacks=%llu\n", g_name,
	            static_cast<unsigned long long>(heap.Reads().crowded),
	            static_cast<unsigned long long>(heap.Reads().crowded_bytes),
	            static_cast<unsigned long long>(heap.Reads().unparked),
	            static_cast<unsigned long long>(heap.Reads().readbacks));
}

constexpr uint32_t ScaleTextures = 8192;
constexpr uint32_t ScaleSide     = 64;
constexpr uint64_t ScaleBytes    = 0x10000u + uint64_t {ScaleTextures} * ScaleSide * ScaleSide;

void MeasureCrowded(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	using Clock      = std::chrono::steady_clock;
	const auto since = [](Clock::time_point start) {
		return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
	};
	RenderContext renderer(graphics);
	renderer.MapMemory(address, bytes);
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& textures = renderer.GetTextureCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);
	std::vector<IR::DescriptorValue> values(ScaleTextures);
	std::vector<uint8_t>             texels(uint64_t {ScaleSide} * ScaleSide);
	for (uint32_t texture = 0; texture < ScaleTextures; ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * texels.size();
		values[texture] = SquareTexture(base, ScaleSide);
		for (size_t texel = 0; texel < texels.size(); ++texel) texels[texel] = static_cast<uint8_t>(texture * 7u + texel);
		Libs::LibKernel::Memory::WriteBacking(base, texels.data(), texels.size());
		Libs::LibKernel::Memory::WriteBacking(address + uint64_t {texture} * 32u, values[texture].dwords.data(),
		                                      sizeof(values[texture].dwords));
	}
	buffers.InvalidateMemory(address, bytes);
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto                 profile = IR::ImageTableHeapProfile(root, false);
	const IR::ImageHeapRequest request {.base  = address,
	                                    .size  = ScaleTextures * 32u,
	                                    .step  = 32u,
	                                    .count = ScaleTextures,
	                                    .root  = &profile,
	                                    .table = true};
	IR::ImageHeapView view;
	const auto        resolve_start = Clock::now();
	for (uint32_t attempt = 0; attempt < 4u; ++attempt) {
		heap.BeginDraw();
		(void)heap.Acquire(request, view);
		heap.Rebind(executor);
	}
	const auto resolve_ms = since(resolve_start);
	std::vector<uint32_t> slots(ScaleTextures);
	uint32_t              resolved = 0;
	for (uint32_t texture = 0; texture < ScaleTextures; ++texture) {
		slots[texture] = Access::Slot(heap, values[texture]);
		if (slots[texture] != 0u && Access::ImageOf(heap, slots[texture])) ++resolved;
	}
	Check(resolved == ScaleTextures, "every texture of the large table resolves to a heap slot (" + std::to_string(resolved) + ")");
	if (resolved != ScaleTextures) return;
	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Lanes)) {
		Check(false, "the marking pipelines");
		return;
	}
	constexpr uint32_t Hot = ScaleTextures / 4u;
	const auto         t0  = Clock::now();
	const auto         at  = [&](uint32_t ms) { return t0 + std::chrono::milliseconds(ms); };
	for (uint32_t pass = 0; pass <= 6u; ++pass) {
		for (uint32_t texture = 0; texture < Hot; ++texture) Access::MarkRead(heap, slots[texture]);
		Run(heap, scheduler, kernel, kernel.marked, slots[0], slots[1], 1, 1);
		Access::Collect(heap, at(100u + pass * 600u));
		Wait(scheduler);
	}
	const auto& local_heap = MemoryTelemetry::totals[static_cast<size_t>(MemoryTelemetry::Kind::HeapTexture)][1];
	const auto  live       = local_heap.bytes.load();
	const auto  live_count = local_heap.count.load();
	const auto  real       = [&] {
        const bool overridden = Access::Overridden(graphics);
        if (overridden) Access::Relax(graphics);
        const auto local = graphics.GetLocalMemoryUsage();
        const auto space = graphics.LocalBlockSpace();
        return std::pair {local.usage, space};
	};
	const auto before = real();
	for (uint32_t texture = 0; texture < Hot; ++texture) Access::MarkRead(heap, slots[texture]);
	const uint64_t budget = live * 10u;
	const uint64_t usage  = GraphicContext::HeapImageThreshold(budget);
	const uint64_t wanted = usage - GraphicContext::HeapImageThreshold(budget, true);
	Access::Pressure(graphics, budget, usage);
	const auto check_start = Clock::now();
	Access::Collect(heap, at(4800));
	const auto check_ms     = since(check_start);
	const auto parked       = heap.Reads().crowded;
	const auto parked_bytes = heap.Reads().crowded_bytes;
	const auto rebind_start = Clock::now();
	heap.BeginDraw();
	(void)heap.Acquire(request, view);
	heap.Rebind(executor);
	const auto rebind_ms = since(rebind_start);
	const auto gc_start  = Clock::now();
	textures.RunGarbageCollector();
	const auto gc_ms = since(gc_start);
	Wait(scheduler);
	Run(heap, scheduler, kernel, kernel.marked, slots[0], slots[1], 1, 1);
	Wait(scheduler);
	graphics.TrimRecycledImages();
	const auto after_live  = local_heap.bytes.load();
	const auto after_count = local_heap.count.load();
	const auto after       = real();
	uint32_t   hot_parked  = 0;
	for (uint32_t texture = 0; texture < Hot; ++texture) {
		const auto slot = Access::Slot(heap, values[texture]);
		if (slot != slots[texture] || Access::Parked(heap, slot)) ++hot_parked;
	}
	Check(hot_parked == 0u, "no texture read in the last readbacks is parked (" + std::to_string(hot_parked) + ")");
	Check(parked_bytes >= wanted && parked_bytes < wanted + live / live_count * 2u,
	      "the crowded check parks the bytes it needs and stops there");
	Check(live - after_live >= parked_bytes, "the texture cache frees on device-local memory every byte the heap parked");
	std::printf("%s: %u textures of %ux%u (%llu heap images, %.1f MiB on device-local memory) resolved in %.1f ms; "
	            "%u read in each readback; asked %.1f MiB, crowded check %.2f ms parked %llu slots (%.1f MiB); rebind %.2f ms; "
	            "texture collection %.2f ms; heap images on device-local memory %.1f -> %.1f MiB (%llu -> %llu); "
	            "process device-local usage %.1f -> %.1f MiB, free space inside VMA blocks %.1f -> %.1f MiB\n",
	            g_name, ScaleTextures, ScaleSide, ScaleSide, static_cast<unsigned long long>(live_count),
	            static_cast<double>(live) / 1048576.0, resolve_ms, Hot, static_cast<double>(wanted) / 1048576.0, check_ms,
	            static_cast<unsigned long long>(parked), static_cast<double>(parked_bytes) / 1048576.0, rebind_ms, gc_ms,
	            static_cast<double>(live) / 1048576.0, static_cast<double>(after_live) / 1048576.0,
	            static_cast<unsigned long long>(live_count), static_cast<unsigned long long>(after_count),
	            static_cast<double>(before.first) / 1048576.0, static_cast<double>(after.first) / 1048576.0,
	            static_cast<double>(before.second) / 1048576.0, static_cast<double>(after.second) / 1048576.0);
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void MeasureCost(GraphicContext& graphics, uint64_t address, uint64_t bytes) {
	RenderContext renderer(graphics);
	if (!renderer.MapMemory(address, bytes)) {
		Check(false, "map the texture table into the GPU mirror");
		return;
	}
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto& heap     = renderer.GetImageHeap();
	auto& buffers  = renderer.GetBufferCache();
	auto& executor = renderer.GetRenderExecutor();
	RenderExecutorTestAccess::Reset(executor);
	std::array<IR::DescriptorValue, 2> values {};
	for (uint32_t texture = 0; texture < values.size(); ++texture) {
		const auto base = address + 0x10000u + uint64_t {texture} * 0x4000u;
		values[texture] = HeapTexture(base);
		std::array<uint8_t, TexelCount> texels {};
		for (uint32_t texel = 0; texel < TexelCount; ++texel) texels[texel] = static_cast<uint8_t>(texel * 7u + texture);
		Libs::LibKernel::Memory::WriteBacking(base, texels.data(), TexelCount);
		buffers.InvalidateMemory(base, TexelCount);
		Libs::LibKernel::Memory::WriteBacking(address + uint64_t {texture} * 32u, values[texture].dwords.data(),
		                                      sizeof(values[texture].dwords));
		buffers.InvalidateMemory(address + uint64_t {texture} * 32u, sizeof(values[texture].dwords));
	}
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	const auto                 profile = IR::ImageTableHeapProfile(root, false);
	const IR::ImageHeapRequest request {.base = address, .size = 64u, .step = 32u, .count = 2u, .root = &profile, .table = true};
	IR::ImageHeapView view;
	heap.BeginDraw();
	if (!heap.Acquire(request, view)) {
		Check(false, "the cost table is admitted");
		return;
	}
	heap.Rebind(executor);
	const auto a = Access::Slot(heap, values[0]);
	const auto b = Access::Slot(heap, values[1]);
	if (a == 0u || b == 0u || std::max(a, b) - std::min(a, b) != 1u) {
		Check(false, "the cost table acquired two consecutive live heap slots");
		return;
	}
	constexpr uint32_t Groups     = 16384;
	constexpr uint32_t Iterations = 64;
	Kernel kernel;
	if (!MakeKernel(graphics, scheduler, kernel, Groups * Lanes)) {
		Check(false, "the cost pipelines");
		return;
	}
	const auto period = graphics.physical_device.getProperties().limits.timestampPeriod;
	const auto time   = [&](vk::Pipeline pipeline, bool divergent) {
		double best = 1e30;
		for (uint32_t repeat = 0; repeat < 7u; ++repeat) {
			Run(heap, scheduler, kernel, pipeline, a, b, Iterations, Groups, divergent ? 1u : 0u, true);
			Wait(scheduler);
			std::array<uint64_t, 2> stamps {};
			if (graphics.device.getQueryPoolResults(kernel.queries, 0, 2, sizeof(stamps), stamps.data(), sizeof(uint64_t),
			                                        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait) !=
			    vk::Result::eSuccess) {
				return -1.0;
			}
			if (repeat != 0u) best = std::min(best, static_cast<double>(stamps[1] - stamps[0]) * period);
			heap.RunGarbageCollector();
		}
		return best;
	};
	const std::array<std::pair<Mark, const char*>, 6> marks {std::pair {Mark::None, "no mark"},
	                                                          std::pair {Mark::Vote, "vote and branch"},
	                                                          std::pair {Mark::VoteNoBranch, "vote, no branch"},
	                                                          std::pair {Mark::Every, "every lane, no vote"},
	                                                          std::pair {Mark::Seen, "load, then OR if unset"},
	                                                          std::pair {Mark::SeenVote, "load, then vote and OR if unset (emitted)"}};
	for (const bool loop: {true, false}) {
		const double accesses = double {Groups} * Lanes * (loop ? Iterations : StraightAccesses);
		std::array<vk::Pipeline, marks.size()> pipelines {};
		for (size_t mark = 0; mark < marks.size(); ++mark) {
			pipelines[mark] = Pipeline(kernel, CostText(marks[mark].first, loop));
			kernel.extra.push_back(pipelines[mark]);
		}
		if (std::ranges::any_of(pipelines, [](vk::Pipeline pipeline) { return !pipeline; })) {
			Check(false, "the cost pipelines assemble");
			return;
		}
		for (const bool divergent: {false, true}) {
			std::array<double, marks.size()> times {};
			for (size_t mark = 0; mark < marks.size(); ++mark) times[mark] = time(pipelines[mark], divergent);
			std::printf("%s: %s, %s index, %.0f fetches:", g_name, loop ? "loop of 64 fetches" : "8 straight fetches",
			            divergent ? "two-way divergent" : "wave-uniform", accesses);
			for (size_t mark = 0; mark < marks.size(); ++mark) {
				std::printf(" %s %.3f ms (%+.4f ns per access);", marks[mark].second, times[mark] / 1e6,
				            (times[mark] - times[0]) / accesses);
			}
			std::printf("\n");
			Check(std::ranges::all_of(times, [](double value) { return value > 0.0; }), "the timestamps are read");
		}
	}
	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

}

extern "C" int RunKytyImageHeapDepthAndBcTest();

extern "C" int RunKytyImageHeapReadsTest(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "depth-bc") == 0) {
		return RunKytyImageHeapDepthAndBcTest();
	}
	const bool cost    = argc > 1 && std::strcmp(argv[1], "cost") == 0;
	const bool crowded = argc > 1 && std::strcmp(argv[1], "crowded") == 0;
	const bool scale   = argc > 1 && std::strcmp(argv[1], "crowded-scale") == 0;
	const bool fixed   = argc > 1 && std::strcmp(argv[1], "fixed") == 0;
	const bool formats = argc > 1 && std::strcmp(argv[1], "formats") == 0;
	const bool reuse   = argc > 1 && std::strcmp(argv[1], "reuse") == 0;
	if (reuse) g_name = "kyty_shim_image_heap_reuse_in_flight";
	if (formats) g_name = "kyty_shim_image_heap_format_reads";
	if (fixed) g_name = "kyty_shim_image_heap_fixed_arms";
	if (cost) g_name = "kyty_shim_image_heap_reads_cost";
	if (crowded) g_name = "kyty_shim_image_heap_reads_crowded";
	if (scale) g_name = "kyty_shim_image_heap_reads_crowded_scale";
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
	const uint64_t     bytes = scale ? Common::AlignUp(ScaleBytes, size_t {0x100000u}) : uint64_t {0x100000u};
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the table and textures");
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
	if (reuse) {
		CheckReuseInFlight(gpu.graphics, address, bytes);
	} else if (formats) {
		CheckFormatReads(gpu.graphics, address, bytes);
	} else if (cost) {
		MeasureCost(gpu.graphics, address, bytes);
	} else if (crowded) {
		CheckCrowded(gpu.graphics, address, bytes);
	} else if (scale) {
		MeasureCrowded(gpu.graphics, address, bytes);
	} else if (fixed) {
		CheckFixedArms(gpu.graphics, address, bytes);
	} else {
		CheckReads(gpu.graphics, address, bytes);
		CheckDeferredListUpdates(gpu.graphics, address, bytes);
	}
	Check(sceKernelMunmap(address, bytes) == 0, "unmap test backing");
	return Finish();
}
