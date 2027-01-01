#include "graphics/host_gpu/renderer/image/image.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <fmt/format.h>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

[[nodiscard]] vk::ImageType HostImageType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor3D: return vk::ImageType::e3D;
		case Prospero::ImageType::kColor2D: return vk::ImageType::e2D;
		default: EXIT("non-base image type: %u\n", static_cast<uint32_t>(type));
	}
}

[[nodiscard]] vk::ImageCreateFlags
ImageCreateFlags(const GraphicContext& graphics, const ImageInfo& info, vk::ImageUsageFlags usage) {
	vk::ImageCreateFlags flags {};
	if (DepthAspectTransferFormat(info.pixel_format) == vk::Format::eUndefined) {
		flags |= vk::ImageCreateFlagBits::eMutableFormat;
		if (info.IsBlock() && graphics.supports_block_texel_view) {
			flags |= vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
		}
	}
	if (usage & vk::ImageUsageFlagBits::eStorage) {
		flags |= vk::ImageCreateFlagBits::eExtendedUsage;
	}
	if (info.IsVolume()) {
		flags |= vk::ImageCreateFlagBits::e2DArrayCompatible;
	}
	return flags;
}

[[nodiscard]] bool HasFormatFeature(vk::FormatProperties      properties,
                                    vk::FormatFeatureFlagBits feature) {
	return static_cast<bool>(properties.optimalTilingFeatures & feature);
}

[[nodiscard]] vk::Format UncompressedBlockStorageFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eBc1RgbUnormBlock:
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaUnormBlock:
		case vk::Format::eBc1RgbaSrgbBlock:
		case vk::Format::eBc4UnormBlock:
		case vk::Format::eBc4SnormBlock: return vk::Format::eR32G32Uint;
		case vk::Format::eBc2UnormBlock:
		case vk::Format::eBc2SrgbBlock:
		case vk::Format::eBc3UnormBlock:
		case vk::Format::eBc3SrgbBlock:
		case vk::Format::eBc5UnormBlock:
		case vk::Format::eBc5SnormBlock:
		case vk::Format::eBc6HUfloatBlock:
		case vk::Format::eBc6HSfloatBlock:
		case vk::Format::eBc7UnormBlock:
		case vk::Format::eBc7SrgbBlock: return vk::Format::eR32G32B32A32Uint;
		default: return vk::Format::eUndefined;
	}
}

[[nodiscard]] vk::ImageUsageFlags ImageUsageFlags(GraphicContext& graphics, const ImageInfo& info) {
	auto usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
	if (info.IsBlock()) {
		usage |= vk::ImageUsageFlagBits::eSampled;
		if (graphics.supports_block_texel_view) {
			const auto storage     = usage | vk::ImageUsageFlagBits::eStorage;
			const auto view_format = UncompressedBlockStorageFormat(info.pixel_format);
			const bool view_storage =
			    view_format != vk::Format::eUndefined &&
			    HasFormatFeature(graphics.GetFormatProperties(view_format),
			                     vk::FormatFeatureFlagBits::eStorageImage);
			if (view_storage &&
			    graphics.GetImageFormatProperties(info.pixel_format, HostImageType(info.type),
			                                      vk::ImageTiling::eOptimal, usage,
			                                      ImageCreateFlags(graphics, info, storage),
			                                      nullptr) == vk::Result::eSuccess) {
				usage = storage;
			} else {
				static std::atomic_flag warned = ATOMIC_FLAG_INIT;
				if (!warned.test_and_set(std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(fmt::format(
					    "Warning: format {} does not support storage access; block-compressed "
					    "textures written by the guest will not render.\n",
					    vk::to_string(info.pixel_format)));
				}
			}
		}
		return usage;
	}
	const auto properties = graphics.GetFormatProperties(info.pixel_format);
	if (HasFormatFeature(properties, vk::FormatFeatureFlagBits::eSampledImage)) {
		usage |= vk::ImageUsageFlagBits::eSampled;
	}
	if (DepthAspectTransferFormat(info.pixel_format) != vk::Format::eUndefined) {
		usage |= vk::ImageUsageFlagBits::eDepthStencilAttachment;
		if (graphics.attachment_feedback_loop_enabled && (usage & vk::ImageUsageFlagBits::eSampled)) {
			usage |= vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT;
		}
		return usage;
	}
	if (HasFormatFeature(properties, vk::FormatFeatureFlagBits::eColorAttachment)) {
		usage |= vk::ImageUsageFlagBits::eColorAttachment;
	}
	if (graphics.GetPhysicalDeviceProperties().limits.storageImageSampleCounts &
	    static_cast<vk::SampleCountFlagBits>(info.samples)) {
		usage |= vk::ImageUsageFlagBits::eStorage;
	}
	return usage;
}

void ValidateOptionalRange(GuestRange range, const char* name) {
	if (!range.ValidOrEmpty()) {
		EXIT("invalid %s image range: address=0x%016llx size=0x%016llx\n", name,
		     static_cast<unsigned long long>(range.address),
		     static_cast<unsigned long long>(range.size));
	}
}

bool IsReadOnlyLayout(vk::ImageLayout layout) {
	switch (layout) {
		case vk::ImageLayout::eDepthStencilReadOnlyOptimal:
		case vk::ImageLayout::eShaderReadOnlyOptimal:
		case vk::ImageLayout::eDepthReadOnlyOptimal:
		case vk::ImageLayout::eStencilReadOnlyOptimal:
		case vk::ImageLayout::eReadOnlyOptimal: return true;
		default: return false;
	}
}

bool CoveredReadOnlyUse(const VulkanImageState& state, vk::ImageLayout layout,
                        vk::AccessFlags2 access, vk::PipelineStageFlags2 stage) {
	return state.layout == layout && IsReadOnlyLayout(layout) && !(access & ~state.access_mask) &&
	       !(stage & ~state.pl_stage);
}

VulkanImageState NextImageState(const VulkanImageState& state, vk::ImageLayout layout,
                                vk::AccessFlags2 access, vk::PipelineStageFlags2 stage) {
	if (state.layout == layout && IsReadOnlyLayout(layout)) {
		return {state.pl_stage | stage, state.access_mask | access, layout};
	}
	return {stage, access, layout};
}

}

vk::ImageAspectFlags Image::FullAspectMask(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eX8D24UnormPack32:
		case vk::Format::eD32Sfloat: return vk::ImageAspectFlagBits::eDepth;
		case vk::Format::eS8Uint: return vk::ImageAspectFlagBits::eStencil;
		case vk::Format::eD16UnormS8Uint:
		case vk::Format::eD24UnormS8Uint:
		case vk::Format::eD32SfloatS8Uint:
			return vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
		default: return vk::ImageAspectFlagBits::eColor;
	}
}

static bool AttachmentKeepsShaderRead(vk::ImageLayout layout, vk::AccessFlags2 access,
                                      vk::ImageLayout destination_layout,
                                      vk::AccessFlags2 destination_access) {
	constexpr auto attachment = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
	                            vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
	return layout == destination_layout &&
	       (layout == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal ||
	        layout == vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal) &&
	       (access & attachment) == attachment && (destination_access & attachment) == attachment &&
	       static_cast<bool>(access & vk::AccessFlagBits2::eShaderRead) &&
	       !(destination_access & vk::AccessFlagBits2::eShaderRead) &&
	       (access ^ destination_access) == vk::AccessFlagBits2::eShaderRead;
}

bool Image::TryWholeImageBarrier(vk::ImageLayout destination_layout,
                                 vk::AccessFlags2 destination_access,
                                 vk::PipelineStageFlags2 destination_stage,
                                 std::optional<ImageSubresourceRange> range,
                                 bool from_color_clear,
                                 vk::ImageMemoryBarrier2& out_barrier,
                                 bool& emitted) {
	if (backing.image == nullptr) {
		emitted = false;
		return true;
	}
	if (range && info.IsVolume()) {
		range->base_layer  = 0;
		range->layer_count = 1;
	}
	const bool partial =
	    range && (range->base_level != 0 || range->level_count != info.resources.levels ||
	              range->base_layer != 0 || range->layer_count != info.resources.layers);
	if (partial || !backing.subresource_states.empty()) {
		return false;
	}
	constexpr vk::AccessFlags2 WriteAccess =
	    vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eShaderStorageWrite |
	    vk::AccessFlagBits2::eColorAttachmentWrite |
	    vk::AccessFlagBits2::eDepthStencilAttachmentWrite | vk::AccessFlagBits2::eTransferWrite |
	    vk::AccessFlagBits2::eHostWrite | vk::AccessFlagBits2::eMemoryWrite;
	if (destination_access & WriteAccess) {
		write_count++;
		if (!from_color_clear) {
			ContentChanged();
		}
		NotifyDepthCopies();
	}
	auto& state = backing.state;
	constexpr vk::AccessFlags2 repeated_writes =
	    vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderWrite |
	    vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderStorageWrite;
	const bool shared_read = m_graphics.unified_image_layouts_enabled &&
	                         destination_layout == vk::ImageLayout::eGeneral && destination_access &&
	                         !(destination_access & ~ReaderAccess);
	if (shared_read && state.layout == destination_layout && state.access_mask &&
	    !(state.access_mask & ~ReaderAccess)) {
		state.pl_stage |= destination_stage;
		state.access_mask |= destination_access;
		emitted = false;
		return true;
	}
	if (CoveredReadOnlyUse(state, destination_layout, destination_access, destination_stage)) {
		emitted = false;
		return true;
	}
	const bool repeated_write = static_cast<bool>(state.access_mask & repeated_writes);
	if (state.layout == destination_layout && state.access_mask == destination_access &&
	    (state.pl_stage & destination_stage) == destination_stage && !repeated_write) {
		emitted = false;
		return true;
	}
	if (AttachmentKeepsShaderRead(state.layout, state.access_mask, destination_layout,
	                              destination_access)) {
		state.access_mask |= destination_access;
		state.pl_stage |= destination_stage;
		emitted = false;
		return true;
	}
	constexpr vk::PipelineStageFlags2 SharedReadStages =
	    vk::PipelineStageFlagBits2::ePreRasterizationShaders |
	    vk::PipelineStageFlagBits2::eFragmentShader |
	    vk::PipelineStageFlagBits2::eComputeShader |
	    vk::PipelineStageFlagBits2::eAllTransfer;
	constexpr vk::AccessFlags2 SharedReadAccess =
	    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eTransferRead;
	const vk::PipelineStageFlags2 barrier_stage =
	    shared_read ? SharedReadStages : destination_stage;
	const vk::AccessFlags2 barrier_access =
	    shared_read ? SharedReadAccess : destination_access;
	out_barrier                                 = {};
	out_barrier.srcStageMask                    = state.pl_stage;
	out_barrier.srcAccessMask                   = state.access_mask;
	out_barrier.dstStageMask                    = barrier_stage;
	out_barrier.dstAccessMask                   = barrier_access;
	out_barrier.oldLayout                       = state.layout;
	out_barrier.newLayout                       = destination_layout;
	out_barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	out_barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	out_barrier.image                           = backing.image;
	out_barrier.subresourceRange.aspectMask     = FullAspectMask(backing.format);
	out_barrier.subresourceRange.baseMipLevel   = 0;
	out_barrier.subresourceRange.levelCount     = VK_REMAINING_MIP_LEVELS;
	out_barrier.subresourceRange.baseArrayLayer = 0;
	out_barrier.subresourceRange.layerCount     = VK_REMAINING_ARRAY_LAYERS;
	const bool from_shader_read =
	    out_barrier.oldLayout == ReadLayout() &&
	    (out_barrier.oldLayout != out_barrier.newLayout || !out_barrier.dstAccessMask ||
	     static_cast<bool>(out_barrier.dstAccessMask & ~ReaderAccess)) &&
	    (m_graphics.unified_image_layouts_enabled
	         ? static_cast<bool>(out_barrier.srcAccessMask & vk::AccessFlagBits2::eShaderRead)
	         : out_barrier.srcAccessMask == vk::AccessFlagBits2::eShaderRead);
	if (from_shader_read) {
		LayoutChanged(true, true);
	} else if (state.layout != destination_layout || state.access_mask != destination_access ||
	           out_barrier.oldLayout != out_barrier.newLayout ||
	           out_barrier.srcAccessMask != out_barrier.dstAccessMask) {
		LayoutChanged(false);
	}
	state   = NextImageState(state, destination_layout, destination_access, destination_stage);
	emitted = true;
	return true;
}

size_t Image::AppendBarriers(Barriers& out, vk::ImageLayout destination_layout,
                             vk::AccessFlags2 destination_access, vk::PipelineStageFlags2 destination_stage,
                             std::optional<ImageSubresourceRange> range, bool from_color_clear) {
	vk::ImageMemoryBarrier2 single {};
	bool                    emitted = false;
	if (TryWholeImageBarrier(destination_layout, destination_access, destination_stage, range,
	                         from_color_clear, single, emitted)) {
		if (emitted) {
			out.push_back(single);
			return 1;
		}
		return 0;
	}
	constexpr vk::AccessFlags2 WriteAccess =
	    vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eShaderStorageWrite |
	    vk::AccessFlagBits2::eColorAttachmentWrite |
	    vk::AccessFlagBits2::eDepthStencilAttachmentWrite | vk::AccessFlagBits2::eTransferWrite |
	    vk::AccessFlagBits2::eHostWrite | vk::AccessFlagBits2::eMemoryWrite;
	if (destination_access & WriteAccess) {
		write_count++;
		if (!from_color_clear) {
			ContentChanged();
		}
		NotifyDepthCopies();
	}
	auto& state              = backing.state;
	auto& subresource_states = backing.subresource_states;
	if (range && info.IsVolume()) {
		range->base_layer  = 0;
		range->layer_count = 1;
	}

	const bool partial =
	    range && (range->base_level != 0 || range->level_count != info.resources.levels ||
	              range->base_layer != 0 || range->layer_count != info.resources.layers);
	const bool has_subresource_states = !subresource_states.empty();

	constexpr vk::AccessFlags2 repeated_writes =
	    vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderWrite |
	    vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderStorageWrite;
	const bool shared_read = m_graphics.unified_image_layouts_enabled &&
	                         destination_layout == vk::ImageLayout::eGeneral && destination_access &&
	                         !(destination_access & ~ReaderAccess);
	constexpr vk::PipelineStageFlags2 SharedReadStages =
	    vk::PipelineStageFlagBits2::ePreRasterizationShaders |
	    vk::PipelineStageFlagBits2::eFragmentShader |
	    vk::PipelineStageFlagBits2::eComputeShader |
	    vk::PipelineStageFlagBits2::eAllTransfer;
	constexpr vk::AccessFlags2 SharedReadAccess =
	    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eTransferRead;
	const vk::PipelineStageFlags2 barrier_stage =
	    shared_read ? SharedReadStages : destination_stage;
	const vk::AccessFlags2 barrier_access =
	    shared_read ? SharedReadAccess : destination_access;
	VulkanImageState combined {destination_stage, destination_access, destination_layout};
	bool             subresource_changed = false;
	const auto       merge_readers       = [&](VulkanImageState& previous) {
		if (!shared_read || previous.layout != destination_layout || !previous.access_mask ||
		    (previous.access_mask & ~ReaderAccess)) return false;
		const auto next_stage  = previous.pl_stage | destination_stage;
		const auto next_access = previous.access_mask | destination_access;
		subresource_changed |= next_stage != previous.pl_stage || next_access != previous.access_mask;
		previous.pl_stage    = next_stage;
		previous.access_mask = next_access;
		combined.pl_stage |= previous.pl_stage;
		combined.access_mask |= previous.access_mask;
		return true;
	};
	const size_t start = out.size();
	if (partial || has_subresource_states) {
		if (!has_subresource_states) {
			const bool repeated_write = static_cast<bool>(state.access_mask & repeated_writes);
			if (!repeated_write && state.layout == destination_layout &&
			    (state.pl_stage & destination_stage) == destination_stage &&
			    ((shared_read && state.access_mask && !(state.access_mask & ~ReaderAccess)) ||
			     state.access_mask == destination_access)) {
				return 0;
			}
			if (CoveredReadOnlyUse(state, destination_layout, destination_access, destination_stage)) {
				return 0;
			}
			subresource_states.resize(info.resources.levels * info.resources.layers, state);
		}

		const uint32_t base_level  = partial ? range->base_level : 0;
		const uint32_t level_count = partial ? range->level_count : info.resources.levels;
		const uint32_t base_layer  = partial ? range->base_layer : 0;
		const uint32_t layer_count = partial ? range->layer_count : info.resources.layers;
		for (uint32_t level = base_level; level < base_level + level_count; level++) {
			for (uint32_t layer = base_layer; layer < base_layer + layer_count; layer++) {
				const auto index = level * info.resources.layers + layer;
				EXIT_IF(index >= subresource_states.size());
				auto& subresource_state = subresource_states[index];

				const bool repeated_write = static_cast<bool>(subresource_state.access_mask & repeated_writes);
				if (merge_readers(subresource_state)) continue;
				if (CoveredReadOnlyUse(subresource_state, destination_layout, destination_access, destination_stage)) {
					combined.pl_stage |= subresource_state.pl_stage;
					combined.access_mask |= subresource_state.access_mask;
					continue;
				}
				if (AttachmentKeepsShaderRead(subresource_state.layout, subresource_state.access_mask,
				                              destination_layout, destination_access)) {
					subresource_state.access_mask |= destination_access;
					subresource_state.pl_stage |= destination_stage;
					subresource_changed = true;
					continue;
				}
				if (subresource_state.layout != destination_layout ||
				    subresource_state.access_mask != destination_access ||
				    (subresource_state.pl_stage & destination_stage) != destination_stage ||
				    repeated_write) {
					vk::ImageMemoryBarrier2 barrier {};
					barrier.srcStageMask                    = subresource_state.pl_stage;
					barrier.srcAccessMask                   = subresource_state.access_mask;
					barrier.dstStageMask                    = barrier_stage;
					barrier.dstAccessMask                   = barrier_access;
					barrier.oldLayout                       = subresource_state.layout;
					barrier.newLayout                       = destination_layout;
					barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
					barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
					barrier.image                           = backing.image;
					barrier.subresourceRange.aspectMask     = FullAspectMask(backing.format);
					barrier.subresourceRange.baseMipLevel   = level;
					barrier.subresourceRange.levelCount     = 1;
					barrier.subresourceRange.baseArrayLayer = layer;
					barrier.subresourceRange.layerCount     = 1;
					if (out.size() > start &&
					    out.back().subresourceRange.baseMipLevel == level &&
					    out.back().subresourceRange.baseArrayLayer +
					            out.back().subresourceRange.layerCount == layer &&
					    out.back().oldLayout == barrier.oldLayout &&
					    out.back().srcAccessMask == barrier.srcAccessMask &&
					    out.back().srcStageMask == barrier.srcStageMask) {
						out.back().subresourceRange.layerCount++;
					} else {
						out.push_back(barrier);
					}
					subresource_state   = NextImageState(subresource_state, destination_layout, destination_access, destination_stage);
					if (IsReadOnlyLayout(destination_layout)) {
						combined.pl_stage |= subresource_state.pl_stage;
						combined.access_mask |= subresource_state.access_mask;
					}
					subresource_changed = true;
				}
			}
		}

		if (!partial && (!IsReadOnlyLayout(destination_layout) || shared_read)) {
			subresource_states.clear();
		} else if (!subresource_states.empty()) {
			const auto& first   = subresource_states.front();
			const bool  uniform = std::ranges::all_of(subresource_states, [&](const VulkanImageState& entry) {
				return entry.layout == first.layout && entry.access_mask == first.access_mask &&
				       entry.pl_stage == first.pl_stage;
			});
			if (uniform) {
				combined = first;
				subresource_states.clear();
				subresource_changed = true;
			}
		}
		if (out.size() == start && !subresource_changed) {
			return 0;
		}
	} else {
		const bool repeated_write = static_cast<bool>(state.access_mask & repeated_writes);
		if (merge_readers(state)) return 0;
		if (CoveredReadOnlyUse(state, destination_layout, destination_access, destination_stage)) {
			return 0;
		}
		if (state.layout == destination_layout && state.access_mask == destination_access &&
		    (state.pl_stage & destination_stage) == destination_stage && !repeated_write) {
			return 0;
		}
		if (AttachmentKeepsShaderRead(state.layout, state.access_mask, destination_layout,
		                              destination_access)) {
			state.access_mask |= destination_access;
			state.pl_stage |= destination_stage;
			return 0;
		}

		vk::ImageMemoryBarrier2 barrier {};
		barrier.srcStageMask                    = state.pl_stage;
		barrier.srcAccessMask                   = state.access_mask;
		barrier.dstStageMask                    = barrier_stage;
		barrier.dstAccessMask                   = barrier_access;
		barrier.oldLayout                       = state.layout;
		barrier.newLayout                       = destination_layout;
		barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
		barrier.image                           = backing.image;
		barrier.subresourceRange.aspectMask     = FullAspectMask(backing.format);
		barrier.subresourceRange.baseMipLevel   = 0;
		barrier.subresourceRange.levelCount     = VK_REMAINING_MIP_LEVELS;
		barrier.subresourceRange.baseArrayLayer = 0;
		barrier.subresourceRange.layerCount     = VK_REMAINING_ARRAY_LAYERS;
		out.push_back(barrier);
		combined = NextImageState(state, destination_layout, destination_access, destination_stage);
	}

	const auto added = std::span {out}.subspan(start);
	if (std::ranges::any_of(added, [&](const vk::ImageMemoryBarrier2& barrier) {
		    return barrier.oldLayout == ReadLayout() &&
		           (barrier.oldLayout != barrier.newLayout || !barrier.dstAccessMask ||
		            static_cast<bool>(barrier.dstAccessMask & ~ReaderAccess)) &&
		           (m_graphics.unified_image_layouts_enabled
		                ? static_cast<bool>(barrier.srcAccessMask & vk::AccessFlagBits2::eShaderRead)
		                : barrier.srcAccessMask == vk::AccessFlagBits2::eShaderRead);
	    })) {
		LayoutChanged(true, true);
	} else if (state.layout != destination_layout || state.access_mask != destination_access ||
	           std::ranges::any_of(added, [](const vk::ImageMemoryBarrier2& barrier) {
		           return barrier.oldLayout != barrier.newLayout ||
		                  barrier.srcAccessMask != barrier.dstAccessMask;
	           })) {
		LayoutChanged(false);
	}
	state = combined;
	return added.size();
}

Image::Barriers Image::GetBarriers(vk::ImageLayout                      destination_layout,
                                   vk::AccessFlags2                     destination_access,
                                   vk::PipelineStageFlags2              destination_stage,
                                   std::optional<ImageSubresourceRange> range,
                                   bool                                 from_color_clear) {
	Barriers barriers;
	(void)AppendBarriers(barriers, destination_layout, destination_access, destination_stage, range, from_color_clear);
	return barriers;
}

namespace {

[[nodiscard]] vk::PipelineStageFlags2 AccessStages(vk::AccessFlags2 access) noexcept {
	constexpr auto transfer =
	    vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite;
	constexpr auto color =
	    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
	constexpr auto depth = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
	                       vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
	if (access) {
		if (!(access & ~color)) {
			return vk::PipelineStageFlagBits2::eColorAttachmentOutput;
		}
		if (!(access & ~depth)) {
			return vk::PipelineStageFlagBits2::eEarlyFragmentTests |
			       vk::PipelineStageFlagBits2::eLateFragmentTests;
		}
	}
	vk::PipelineStageFlags2 stages {};
	if (static_cast<bool>(access & transfer)) {
		stages |= vk::PipelineStageFlagBits2::eTransfer;
	}
	if (!access || static_cast<bool>(access & ~vk::AccessFlags2 {transfer})) {
		stages |=
		    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader;
	}
	return stages;
}

}

size_t Image::AppendTransitBarriers(Barriers& out, vk::ImageLayout destination_layout,
                                    vk::AccessFlags2 destination_access,
                                    std::optional<ImageSubresourceRange> range, bool from_color_clear) {
	return AppendBarriers(out, destination_layout, destination_access, AccessStages(destination_access), range,
	                      from_color_clear);
}

void Image::Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
                    std::optional<ImageSubresourceRange> range, CommandRecorder command_buffer,
                    bool from_color_clear) {
	const auto destination_stage = AccessStages(destination_access);
	vk::ImageMemoryBarrier2 single {};
	bool                    emitted = false;
	Barriers                barriers;
	if (TryWholeImageBarrier(destination_layout, destination_access, destination_stage, range,
	                         from_color_clear, single, emitted)) {
		if (!emitted) {
			return;
		}
		m_scheduler.EndRendering();
		vk::DependencyInfo dependency {};
		dependency.imageMemoryBarrierCount = 1u;
		dependency.pImageMemoryBarriers    = &single;
		command_buffer.pipelineBarrier2(dependency);
		return;
	}
	barriers =
	    GetBarriers(destination_layout, destination_access, destination_stage, range, from_color_clear);
	if (barriers.empty()) {
		return;
	}
	m_scheduler.EndRendering();
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
	dependency.pImageMemoryBarriers    = barriers.data();
	command_buffer.pipelineBarrier2(dependency);
}

void Image::Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
                   uint64_t size) {
	EXIT_IF(copies.empty() || buffer == nullptr || size == 0);
	if (backing.image == nullptr) {
		return;
	}
	++uploads;
	m_scheduler.EndRendering();
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	vk::BufferMemoryBarrier2 buffer_barrier {};
	buffer_barrier.srcStageMask        = buf_stages | vk::PipelineStageFlagBits2::eHost;
	buffer_barrier.srcAccessMask       = buf_write_access | vk::AccessFlagBits2::eHostWrite;
	buffer_barrier.dstStageMask        = vk::PipelineStageFlagBits2::eCopy;
	buffer_barrier.dstAccessMask       = vk::AccessFlagBits2::eTransferRead;
	buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	buffer_barrier.buffer              = buffer;
	buffer_barrier.offset              = offset;
	buffer_barrier.size                = size;
	vk::ImageMemoryBarrier2 single {};
	bool                    emitted = false;
	Barriers                image_barriers;
	if (!TryWholeImageBarrier(TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
	                          vk::PipelineStageFlagBits2::eCopy, {}, false, single, emitted)) {
		image_barriers =
		    GetBarriers(TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
		                vk::PipelineStageFlagBits2::eCopy, {});
	}
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &buffer_barrier;
	dependency.imageMemoryBarrierCount =
	    emitted ? 1u : static_cast<uint32_t>(image_barriers.size());
	dependency.pImageMemoryBarriers = emitted ? &single : image_barriers.data();
	auto command                        = m_scheduler.Current().Handle();
	command.pipelineBarrier2(dependency);
	command.copyBufferToImage(buffer, backing.image, TransferDstLayout(),
	                          static_cast<uint32_t>(copies.size()), copies.data());
	buffer_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
	buffer_barrier.srcAccessMask = vk::AccessFlagBits2::eNone;
	buffer_barrier.dstStageMask  = buf_stages;
	buffer_barrier.dstAccessMask = vk::AccessFlagBits2::eNone;
	dependency.dependencyFlags         = {};
	dependency.imageMemoryBarrierCount = 0;
	dependency.pImageMemoryBarriers    = nullptr;
	command.pipelineBarrier2(dependency);
}

void Image::Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer,
                     uint64_t offset, uint64_t size) {
	EXIT_IF(copies.empty() || buffer == nullptr || size == 0);
	if (backing.image == nullptr) {
		return;
	}
	m_scheduler.EndRendering();
	const auto buf_stages       = Buffer::AccessStages(m_graphics);
	const auto buf_write_access = Buffer::WriteAccess(m_graphics);
	const auto buf_rw_access    = Buffer::ReadWriteAccess(m_graphics);
	vk::BufferMemoryBarrier2 buffer_barrier {};
	buffer_barrier.srcStageMask        = buf_stages | vk::PipelineStageFlagBits2::eHost;
	buffer_barrier.srcAccessMask       = buf_write_access | vk::AccessFlagBits2::eHostWrite;
	buffer_barrier.dstStageMask        = vk::PipelineStageFlagBits2::eCopy;
	buffer_barrier.dstAccessMask       = vk::AccessFlagBits2::eTransferWrite;
	buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	buffer_barrier.buffer              = buffer;
	buffer_barrier.offset              = offset;
	buffer_barrier.size                = size;
	vk::ImageMemoryBarrier2 single {};
	bool                    emitted = false;
	Barriers                image_barriers;
	if (!TryWholeImageBarrier(TransferSrcLayout(), vk::AccessFlagBits2::eTransferRead,
	                          vk::PipelineStageFlagBits2::eTransfer, {}, false, single, emitted)) {
		image_barriers =
		    GetBarriers(TransferSrcLayout(), vk::AccessFlagBits2::eTransferRead,
		                vk::PipelineStageFlagBits2::eTransfer, {});
	}
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &buffer_barrier;
	dependency.imageMemoryBarrierCount =
	    emitted ? 1u : static_cast<uint32_t>(image_barriers.size());
	dependency.pImageMemoryBarriers = emitted ? &single : image_barriers.data();
	auto command                        = m_scheduler.Current().Handle();
	command.pipelineBarrier2(dependency);
	command.copyImageToBuffer(backing.image, TransferSrcLayout(), buffer,
	                          static_cast<uint32_t>(copies.size()), copies.data());
	buffer_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
	buffer_barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
	buffer_barrier.dstStageMask  = buf_stages;
	buffer_barrier.dstAccessMask = buf_rw_access;
	dependency.dependencyFlags         = {};
	dependency.imageMemoryBarrierCount = 0;
	dependency.pImageMemoryBarriers    = nullptr;
	command.pipelineBarrier2(dependency);
}

std::pair<uint32_t, uint32_t> Image::SanitizeCopyLayers(const Image& source,
                                                        const Image& destination, uint32_t depth) {
	const auto source_type        = source.backing.image_type;
	const auto destination_type   = destination.backing.image_type;
	uint32_t   source_layers      = source.backing.layers;
	uint32_t   destination_layers = destination.backing.layers;
	if (source_type == vk::ImageType::e3D) {
		source_layers = 1;
	}
	if (destination_type == vk::ImageType::e3D) {
		destination_layers = 1;
	}
	if (source_type == destination_type) {
		source_layers = destination_layers = std::min(source_layers, destination_layers);
	} else if (source_type == vk::ImageType::e2D) {
		source_layers = std::min(source.backing.layers, depth);
	} else {
		destination_layers = std::min(destination.backing.layers, depth);
	}
	return {source_layers, destination_layers};
}

void Image::PrepareTransfer(CommandRecorder command, Image& source, ImageSubresourceRange source_range,
                            ImageSubresourceRange destination_range, vk::PipelineStageFlagBits2 stage) {
	vk::ImageMemoryBarrier2 read_single {};
	bool                    read_emitted = false;
	Barriers                reads;
	const bool              read_whole = source.TryWholeImageBarrier(
        source.TransferSrcLayout(), vk::AccessFlagBits2::eTransferRead,
        vk::PipelineStageFlagBits2::eTransfer, source_range, false, read_single, read_emitted);
	if (!read_whole) {
		reads = source.GetBarriers(source.TransferSrcLayout(), vk::AccessFlagBits2::eTransferRead,
		                           vk::PipelineStageFlagBits2::eTransfer, source_range);
	}
	vk::ImageMemoryBarrier2 write_single {};
	bool                    write_emitted = false;
	Barriers                writes;
	const bool              write_whole = TryWholeImageBarrier(
        TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, stage, destination_range, false,
        write_single, write_emitted);
	if (!write_whole) {
		writes = GetBarriers(TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, stage,
		                     destination_range);
	}
	const auto submit_span = [&](std::span<const vk::ImageMemoryBarrier2> barriers) {
		if (!barriers.empty()) {
			vk::DependencyInfo dependency {};
			dependency.setImageMemoryBarriers(barriers);
			command.pipelineBarrier2(dependency);
		}
	};
	const uint32_t read_count =
	    read_whole ? (read_emitted ? 1u : 0u) : static_cast<uint32_t>(reads.size());
	if (source.backing.image == backing.image || read_count == 0u) {
		if (read_whole) {
			if (read_emitted) submit_span({&read_single, 1});
		} else {
			submit_span(reads);
		}
		if (write_whole) {
			if (write_emitted) submit_span({&write_single, 1});
		} else {
			submit_span(writes);
		}
	} else if (read_whole && write_whole) {
		const std::array<vk::ImageMemoryBarrier2, 2> both {read_single, write_single};
		submit_span(std::span<const vk::ImageMemoryBarrier2>(both.data(), write_emitted ? 2u : 1u));
	} else {
		if (read_whole) {
			reads.push_back(read_single);
		}
		if (write_whole) {
			if (write_emitted) reads.push_back(write_single);
		} else {
			reads.insert(reads.end(), writes.begin(), writes.end());
		}
		submit_span(reads);
	}
}

void Image::CopyImage(Image& source) {
	EXIT_IF(source.backing.samples != backing.samples);
	if (backing.image == nullptr || source.backing.image == nullptr) {
		return;
	}
	m_scheduler.EndRendering();
	const uint32_t levels     = std::min(source.backing.mip_levels, backing.mip_levels);
	uint32_t       base_depth = source.backing.extent.depth;
	if (source.backing.image_type == backing.image_type) {
		base_depth = std::min(base_depth, backing.extent.depth);
	} else if (backing.image_type == vk::ImageType::e3D) {
		base_depth = backing.extent.depth;
	}
	const bool same_format = source.backing.format == backing.format;
	const auto source_aspect =
	    same_format ? FullAspectMask(source.backing.format)
	                : FullAspectMask(source.backing.format) & ~vk::ImageAspectFlagBits::eStencil;
	const auto destination_aspect =
	    same_format ? FullAspectMask(backing.format)
	                : FullAspectMask(backing.format) & ~vk::ImageAspectFlagBits::eStencil;
	std::array<vk::ImageCopy, std::tuple_size_v<decltype(ImageInfo::mip_layout)>> copies {};
	for (uint32_t level = 0; level < levels; level++) {
		const auto width  = std::min(std::max(source.backing.extent.width >> level, 1u),
		                             std::max(backing.extent.width >> level, 1u));
		const auto height = std::min(std::max(source.backing.extent.height >> level, 1u),
		                             std::max(backing.extent.height >> level, 1u));
		const auto depth  = std::max(base_depth >> level, 1u);
		const auto [source_layers, destination_layers] = SanitizeCopyLayers(source, *this, depth);

		auto& copy          = copies[level];
		copy.srcSubresource = {source_aspect, level, 0, 1};
		copy.dstSubresource = {destination_aspect, level, 0, 1};
		if (source.backing.image_type == backing.image_type) {
			if (source.backing.image_type == vk::ImageType::e3D) {
				copy.extent = {width, height, depth};
			} else {
				copy.srcSubresource.layerCount = std::min(source_layers, destination_layers);
				copy.dstSubresource.layerCount = copy.srcSubresource.layerCount;
				copy.extent                    = {width, height, 1};
			}
		} else if (source.backing.image_type == vk::ImageType::e2D) {
			copy.srcSubresource.layerCount = source_layers;
			copy.extent                    = {width, height, source_layers};
		} else {
			copy.dstSubresource.layerCount = destination_layers;
			copy.extent                    = {width, height, destination_layers};
		}
	}
	auto command = m_scheduler.Current().Handle();
	PrepareTransfer(command, source, {0, levels, 0, copies[0].srcSubresource.layerCount},
	                {0, levels, 0, copies[0].dstSubresource.layerCount}, vk::PipelineStageFlagBits2::eCopy);
	command.copyImage(source.backing.image, source.TransferSrcLayout(), backing.image,
	                  TransferDstLayout(), levels, copies.data());
}

void Image::Resolve(Image& source, const ImageSubresourceRange& source_range,
                    const ImageSubresourceRange& destination_range) {
	if (backing.image == nullptr || source.backing.image == nullptr) {
		return;
	}
	EXIT_IF(backing.samples != 1 || source.backing.image_type != vk::ImageType::e2D ||
	        backing.image_type != vk::ImageType::e2D || source_range.level_count != 1 ||
	        destination_range.level_count != 1 ||
	        source_range.base_level >= source.backing.mip_levels ||
	        destination_range.base_level >= backing.mip_levels ||
	        source_range.base_layer >= source.backing.layers ||
	        destination_range.base_layer >= backing.layers);
	const auto layers       = std::min({source_range.layer_count, destination_range.layer_count,
	                                    source.backing.layers - source_range.base_layer,
	                                    backing.layers - destination_range.base_layer});
	const auto source_width = std::max(source.backing.extent.width >> source_range.base_level, 1u);
	const auto source_height =
	    std::max(source.backing.extent.height >> source_range.base_level, 1u);
	const auto destination_width =
	    std::max(backing.extent.width >> destination_range.base_level, 1u);
	const auto destination_height =
	    std::max(backing.extent.height >> destination_range.base_level, 1u);
	const bool copy = source.backing.samples == 1;
	EXIT_IF(layers == 0 ||
	        (copy ? !ImageViewOps::FormatsCompatible(source.backing.format, backing.format)
	              : source.backing.format != backing.format));
	auto resolved_source_range             = source_range;
	auto resolved_destination_range        = destination_range;
	resolved_source_range.layer_count      = layers;
	resolved_destination_range.layer_count = layers;
	const vk::Extent3D resolve_extent {std::min(source_width, destination_width),
	                                   std::min(source_height, destination_height), 1};

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	PrepareTransfer(command, source, resolved_source_range, resolved_destination_range,
	                copy ? vk::PipelineStageFlagBits2::eCopy : vk::PipelineStageFlagBits2::eResolve);
	if (copy) {
		vk::ImageCopy region {};
		region.srcSubresource = {vk::ImageAspectFlagBits::eColor, resolved_source_range.base_level,
		                         resolved_source_range.base_layer, layers};
		region.dstSubresource = {vk::ImageAspectFlagBits::eColor,
		                         resolved_destination_range.base_level,
		                         resolved_destination_range.base_layer, layers};
		region.extent         = resolve_extent;
		command.copyImage(source.backing.image, source.TransferSrcLayout(), backing.image,
		                  TransferDstLayout(), region);
	} else {
		vk::ImageResolve region {};
		region.srcSubresource = {vk::ImageAspectFlagBits::eColor, resolved_source_range.base_level,
		                         resolved_source_range.base_layer, layers};
		region.dstSubresource = {vk::ImageAspectFlagBits::eColor,
		                         resolved_destination_range.base_level,
		                         resolved_destination_range.base_layer, layers};
		region.extent         = resolve_extent;
		command.resolveImage(source.backing.image, source.TransferSrcLayout(),
		                     backing.image, TransferDstLayout(), region);
	}
}

uint32_t Image::CopyRows(uint64_t row_size, uint32_t rows, uint64_t capacity) noexcept {
	if (row_size == 0 || rows == 0 || row_size > capacity) {
		return 0;
	}
	return static_cast<uint32_t>(std::min<uint64_t>(rows, capacity / row_size));
}

void Image::CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler) {
	EXIT_IF(buffer.Handle() == nullptr || source.backing.samples != 1 || backing.samples != 1);
	if (backing.image == nullptr || source.backing.image == nullptr) {
		return;
	}
	m_scheduler.EndRendering();
	const uint32_t levels = std::min(source.backing.mip_levels, backing.mip_levels);
	const auto     source_aspect =
	    FullAspectMask(source.backing.format) & ~vk::ImageAspectFlagBits::eStencil;
	const auto destination_aspect =
	    FullAspectMask(backing.format) & ~vk::ImageAspectFlagBits::eStencil;
	const auto     source_bytes      = DepthAspectTransferBytes(source.backing.format) != 0
	                                       ? DepthAspectTransferBytes(source.backing.format)
	                                       : source.info.bytes_per_block;
	const auto     destination_bytes = DepthAspectTransferBytes(backing.format) != 0
	                                       ? DepthAspectTransferBytes(backing.format)
	                                       : info.bytes_per_block;
	const uint32_t source_block      = source.info.IsBlock() ? 4u : 1u;
	const uint32_t destination_block = info.IsBlock() ? 4u : 1u;
	EXIT_IF(levels == 0 || source_bytes == 0 || source_bytes != destination_bytes ||
	        source_block != destination_block);
	const auto source_transform = source.info.GetColorTransform();
	const auto target_transform = info.GetColorTransform();

	vk::BufferMemoryBarrier2 barrier {};
	barrier.srcStageMask        = vk::PipelineStageFlagBits2::eTransfer;
	barrier.dstStageMask        = vk::PipelineStageFlagBits2::eTransfer;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = buffer.Handle();
	barrier.offset              = 0;
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &barrier;
	auto command                        = m_scheduler.Current().Handle();
	const auto source_slices = source.info.IsVolume() ? source.backing.extent.depth : source.backing.layers;
	const auto destination_slices = info.IsVolume() ? backing.extent.depth : backing.layers;
	const auto slices = std::min(source_slices, destination_slices);
	PrepareTransfer(command, source, {0, levels, 0, slices}, {0, levels, 0, slices},
	                vk::PipelineStageFlagBits2::eCopy);
	for (uint32_t level = 0; level < levels; level++) {
		const auto width             = std::max(source.backing.extent.width >> level, 1u);
		const auto height            = std::max(source.backing.extent.height >> level, 1u);
		const auto source_depth      = source.backing.image_type == vk::ImageType::e3D
		                                   ? std::max(source.backing.extent.depth >> level, 1u)
		                                   : source.backing.layers;
		const auto destination_depth = backing.image_type == vk::ImageType::e3D
		                                   ? std::max(backing.extent.depth >> level, 1u)
		                                   : backing.layers;
		const auto slices            = std::min(source_depth, destination_depth);
		const auto block_rows        = (height + source_block - 1) / source_block;
		const auto row_size =
		    static_cast<uint64_t>((width + source_block - 1) / source_block) * source_bytes;
		const auto rows_per_copy = CopyRows(row_size, block_rows, buffer.Size());
		EXIT_IF(slices == 0 || rows_per_copy == 0);
		for (uint32_t slice = 0; slice < slices; slice++) {
			for (uint32_t block_row = 0; block_row < block_rows; block_row += rows_per_copy) {
				const auto          copy_rows   = std::min(rows_per_copy, block_rows - block_row);
				const auto          y           = block_row * source_block;
				const auto          copy_height = std::min(copy_rows * source_block, height - y);
				const auto          copy_size   = row_size * copy_rows;
				vk::BufferImageCopy source_copy {};
				source_copy.imageSubresource = {
				    source_aspect, level,
				    source.backing.image_type == vk::ImageType::e3D ? 0u : slice, 1};
				source_copy.imageOffset           = {0, static_cast<int32_t>(y),
				                                     source.backing.image_type == vk::ImageType::e3D
				                                         ? static_cast<int32_t>(slice)
				                                         : 0};
				source_copy.imageExtent           = {width, copy_height, 1};
				auto destination_copy             = source_copy;
				destination_copy.imageSubresource = {
				    destination_aspect, level,
				    backing.image_type == vk::ImageType::e3D ? 0u : slice, 1};
				destination_copy.imageOffset.z =
				    backing.image_type == vk::ImageType::e3D ? static_cast<int32_t>(slice) : 0;
				barrier.size          = copy_size;
				barrier.srcAccessMask = vk::AccessFlagBits2::eTransferRead;
				barrier.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
				command.pipelineBarrier2(dependency);
				command.copyImageToBuffer(source.backing.image,
				                          source.TransferSrcLayout(), buffer.Handle(),
				                          source_copy);
				if (source_transform != target_transform) {
					const TileManager::Result bytes {buffer.Handle(), 0, copy_size};
					if (source_transform != ColorTransform::None) {
						tiler.TransformColor(bytes, bytes, source_transform, false);
					}
					if (target_transform != ColorTransform::None) {
						tiler.TransformColor(bytes, bytes, target_transform, true);
					}
				} else {
					barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
					barrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
					command.pipelineBarrier2(dependency);
				}
				command.copyBufferToImage(buffer.Handle(), backing.image,
				                          TransferDstLayout(), destination_copy);
			}
		}
	}
}

void Image::CopyMip(Image& source, uint32_t mip, uint32_t layer) {
	EXIT_IF(source.backing.samples != backing.samples || mip >= backing.mip_levels ||
	        layer >= backing.layers);
	if (backing.image == nullptr || source.backing.image == nullptr) {
		return;
	}
	m_scheduler.EndRendering();
	const auto width  = std::max(backing.extent.width >> mip, 1u);
	const auto height = std::max(backing.extent.height >> mip, 1u);
	const auto depth  = std::max(backing.extent.depth >> mip, 1u);
	EXIT_IF(width != source.backing.extent.width || height != source.backing.extent.height);
	auto [source_layers, destination_layers] = SanitizeCopyLayers(source, *this, depth);
	uint32_t copy_depth                      = depth;
	if (backing.image_type != vk::ImageType::e3D) {
		destination_layers = std::min(destination_layers, backing.layers - layer);
		if (source.backing.image_type == vk::ImageType::e3D) {
			copy_depth = destination_layers;
		} else {
			source_layers = std::min(source_layers, destination_layers);
			copy_depth    = 1u;
		}
	} else if (source.backing.image_type == vk::ImageType::e2D) {
		copy_depth = source_layers;
	}
	const auto aspects = FullAspectMask(source.backing.format);
	EXIT_IF(aspects != FullAspectMask(backing.format));
	std::array<vk::ImageCopy, 2> copies {};
	uint32_t                     copy_count = 0;
	for (const auto aspect: {vk::ImageAspectFlagBits::eColor, vk::ImageAspectFlagBits::eDepth,
	                         vk::ImageAspectFlagBits::eStencil}) {
		if (!static_cast<bool>(aspects & aspect)) {
			continue;
		}
		auto& copy          = copies[copy_count++];
		copy.srcSubresource = {aspect, 0, 0, source_layers};
		copy.dstSubresource = {aspect, mip, layer, destination_layers};
		copy.extent         = {width, height, copy_depth};
	}
	auto command = m_scheduler.Current().Handle();
	PrepareTransfer(command, source, {0, 1, 0, source_layers}, {mip, 1, layer, destination_layers},
	                vk::PipelineStageFlagBits2::eCopy);
	command.copyImage(source.backing.image, source.TransferSrcLayout(), backing.image,
	                  TransferDstLayout(), copy_count, copies.data());
}

namespace ImageOps {

void Validate(const ImageInfo& info) {
	ValidateOptionalRange(info.data, "data");
	ValidateOptionalRange(info.stencil, "stencil");

	if (info.pixel_format == vk::Format::eUndefined) {
		const bool metadata_empty =
		    info.metadata.range.Empty() && info.metadata.kind == ImageMetadataKind::None &&
		    info.metadata.compression == VideoOutCompression::Uncompressed &&
		    !info.metadata.stencil_compressed;
		if (info.data.Empty() || info.HasStencil() || !metadata_empty || info.extent.width == 0 ||
		    info.extent.height == 0 || info.extent.depth == 0 || info.resources.levels != 1 ||
		    info.resources.layers != 1 || info.samples != 1 || info.pitch != 0 ||
		    info.bytes_per_block != 0) {
			EXIT("invalid stencil association image\n");
		}
		return;
	}

	if (info.extent.width == 0 || info.extent.height == 0 || info.extent.depth == 0 ||
	    info.resources.levels == 0 || info.resources.levels > info.mip_layout.size() ||
	    info.resources.layers == 0 || info.samples == 0 ||
	    vulkan_sample_count(info.samples) == vk::SampleCountFlagBits {} ||
	    info.bytes_per_block == 0 || (info.data.address != 0 && info.pitch == 0)) {
		EXIT("invalid image geometry or format\n");
	}
	if (info.resources.levels > info.HostLevels()) {
		EXIT("mip chain longer than a host image of its extent holds\n");
	}

	switch (info.type) {
		case Prospero::ImageType::kColor3D:
			if (info.resources.layers != 1) {
				EXIT("3D images cannot have array layers\n");
			}
			break;
		case Prospero::ImageType::kColor2D:
			if (info.extent.depth != 1) {
				EXIT("invalid 2D image shape\n");
			}
			break;
		default: EXIT("non-base image type: %u\n", static_cast<uint32_t>(info.type));
	}
	if (info.samples > 1 && info.resources.levels != 1) {
		EXIT("multisampled images cannot have mip levels\n");
	}

	if (info.metadata.stencil_compressed && !info.HasStencil()) {
		EXIT("compressed stencil metadata requires a stencil plane\n");
	}
	switch (info.metadata.kind) {
		case ImageMetadataKind::None:
			if (!info.metadata.range.Empty() ||
			    info.metadata.compression != VideoOutCompression::Uncompressed ||
			    info.metadata.stencil_compressed) {
				EXIT("metadata-free image has metadata state\n");
			}
			break;
		case ImageMetadataKind::Htile:
			if (!info.metadata.range.Valid() ||
			    info.metadata.compression != VideoOutCompression::Uncompressed) {
				EXIT("invalid HTILE metadata\n");
			}
			break;
		case ImageMetadataKind::Dcc:
		case ImageMetadataKind::Cmask:
			if (!GuestRange {info.metadata.range.address,
			                 std::max<uint64_t>(info.metadata.range.size, 1)}.Valid() ||
			    info.metadata.compression == VideoOutCompression::Unsupported) {
				EXIT("invalid color metadata\n");
			}
			break;
	}
}

Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element) {
	switch (bytes_per_element) {
		case 1: return Prospero::BufferFormat::k8UNorm;
		case 2: return Prospero::BufferFormat::k16UNorm;
		case 4: return Prospero::BufferFormat::k32Float;
		case 8: return Prospero::BufferFormat::k16_16_16_16Float;
		case 16: return Prospero::BufferFormat::k32_32_32_32Float;
		default: EXIT("unsupported render-target element size: %u\n", bytes_per_element);
	}
}

}

Image::Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& image_info)
    : Image(graphics, scheduler, image_info, ImageAllocation::PreferDevice) {}

Image::Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& image_info,
             ImageAllocation allocation)
    : info(image_info),
      stencil_subresources {0, image_info.resources.levels, 0, image_info.resources.layers},
      m_graphics(graphics), m_scheduler(scheduler) {
	KYTY_PROFILER_FUNCTION();
	ImageOps::Validate(info);
	if (const auto mapped = MapColorMetadataSubresource(info, info)) {
		color_metadata_base = mapped->canonical_base;
	}
	m_cpu_dirty =
	    !info.data.Empty() && info.metadata.compression == VideoOutCompression::Uncompressed;
	if (info.pixel_format == vk::Format::eUndefined) {
		return;
	}

	vk::ImageCreateInfo create {};
	create.usage         = ImageUsageFlags(graphics, info);
	create.flags         = ImageCreateFlags(graphics, info, create.usage);
	create.imageType     = HostImageType(info.type);
	create.extent        = info.extent;
	create.mipLevels     = info.resources.levels;
	create.arrayLayers   = info.IsVolume() ? 1u : info.resources.layers;
	create.format        = info.pixel_format;
	create.tiling        = vk::ImageTiling::eOptimal;
	create.initialLayout = vk::ImageLayout::eUndefined;
	create.samples       = vulkan_sample_count(info.samples);

	vk::ImageFormatProperties properties {};
	const auto query_usage =
	    info.IsBlock() && (create.flags & vk::ImageCreateFlagBits::eExtendedUsage)
	        ? (create.usage & ~vk::ImageUsageFlagBits::eStorage)
	        : create.usage;
	if (graphics.GetImageFormatProperties(create.format, create.imageType, create.tiling,
	                                      query_usage, create.flags,
	                                      &properties) != vk::Result::eSuccess ||
	    !static_cast<bool>(properties.sampleCounts & create.samples)) {
		EXIT("image format does not support required usage: format=%d type=%d usage=0x%x "
		     "flags=0x%x samples=%u\n",
		     static_cast<int>(create.format), static_cast<int>(create.imageType),
		     static_cast<vk::ImageUsageFlags::MaskType>(create.usage),
		     static_cast<vk::ImageCreateFlags::MaskType>(create.flags), info.samples);
	}

	if (!graphics.CreateImage(create, backing, allocation)) {
		EXIT("failed to create image: extent=%ux%ux%u format=%d layers=%u levels=%u\n",
		     create.extent.width, create.extent.height, create.extent.depth,
		     static_cast<int>(create.format), create.arrayLayers, create.mipLevels);
	}
	SetVulkanObjectNameF(
	    graphics.device, backing.image,
	    "Kyty.Image[guest=0x{:016x} size=0x{:x} extent={}x{}x{} format={} mips={} layers={} samples={}]",
	    info.data.address, info.data.size, info.extent.width, info.extent.height, info.extent.depth,
	    static_cast<uint32_t>(info.pixel_format), info.resources.levels, info.resources.layers,
	    info.samples);
}

uint64_t Image::HashGuestEdges() const {
	std::array<uint8_t, TRACKER_PAGE_SIZE * 2> bytes;
	const auto                                 range = info.data;
	const uint64_t head_end =
	    std::min(range.End(), Common::AlignUp(range.address, TRACKER_PAGE_SIZE));
	const uint64_t tail_begin =
	    std::max(range.address, Common::AlignDown(range.End(), TRACKER_PAGE_SIZE));
	const uint64_t head_size    = head_end - range.address;
	const uint64_t tail_address = tail_begin < head_end ? head_end : tail_begin;
	const uint64_t tail_size    = range.End() - tail_address;
	if ((head_size != 0 &&
	     !LibKernel::Memory::TryReadBacking(range.address, bytes.data(), head_size)) ||
	    (tail_size != 0 &&
	     !LibKernel::Memory::TryReadBacking(tail_address, bytes.data() + head_size, tail_size))) {
		EXIT("Image: failed to hash guest backing\n");
	}
	return XXH3_64bits(bytes.data(), static_cast<size_t>(head_size + tail_size));
}

bool Image::CoversExtraColorMetadata(const ImageInfo& view) const noexcept {
	if (extra_color_meta_count == 0 ||
	    (view.metadata.kind != ImageMetadataKind::Dcc &&
	     view.metadata.kind != ImageMetadataKind::Cmask) ||
	    !view.metadata.range.Valid()) {
		return false;
	}
	bool                                    mapped_computed = false;
	std::optional<ColorMetadataSubresource> mapped;
	for (uint8_t i = 0; i < extra_color_meta_count; ++i) {
		const auto& entry = extra_color_metas[i];
		if (entry.kind != view.metadata.kind || entry.compression != view.metadata.compression) {
			continue;
		}
		if (entry.exact_view) {
			if (entry.range == view.metadata.range && entry.view_data == view.data &&
			    entry.view_extent == view.extent && entry.view_resources == view.resources) {
				return true;
			}
			continue;
		}
		if (!entry.canonical_base) {
			continue;
		}
		if (!mapped_computed) {
			mapped          = MapColorMetadataSubresource(info, view);
			mapped_computed = true;
		}
		if (!mapped || *entry.canonical_base != mapped->canonical_base ||
		    entry.range.address < *entry.canonical_base ||
		    entry.range.End() > *entry.canonical_base + mapped->total_size) {
			continue;
		}
		const GuestRange expected {*entry.canonical_base + mapped->offset, mapped->size};
		if (view.metadata.range == expected && entry.range.address <= expected.address &&
		    expected.End() <= entry.range.End()) {
			return true;
		}
	}
	return false;
}

bool Image::CoversColorMetadata(const ImageInfo& view) const noexcept {
	return CoversColorMetadataSurface(info, color_metadata_base, view) || CoversExtraColorMetadata(view);
}

void Image::RecordExtraColorMetadata(const ExtraColorMetadata& entry) noexcept {
	if (entry.range.Empty() ||
	    (entry.kind != ImageMetadataKind::Dcc && entry.kind != ImageMetadataKind::Cmask)) {
		return;
	}
	for (uint8_t i = 0; i < extra_color_meta_count; ++i) {
		auto& cur = extra_color_metas[i];
		if (entry.exact_view) {
			if (cur.exact_view && cur.kind == entry.kind && cur.compression == entry.compression &&
			    cur.range == entry.range && cur.view_data == entry.view_data &&
			    cur.view_extent == entry.view_extent && cur.view_resources == entry.view_resources) {
				return;
			}
		} else if (entry.canonical_base && !cur.exact_view && cur.canonical_base == entry.canonical_base &&
		           cur.kind == entry.kind && cur.compression == entry.compression &&
		           cur.range.address <= entry.range.End() && entry.range.address <= cur.range.End()) {
			const auto begin = std::min(cur.range.address, entry.range.address);
			const auto end   = std::max(cur.range.End(), entry.range.End());
			cur.range        = {begin, end - begin};
			return;
		}
	}
	if (extra_color_meta_count < MaxExtraColorMetas) {
		extra_color_metas[extra_color_meta_count++] = entry;
		return;
	}
	extra_color_metas[extra_color_meta_next] = entry;
	extra_color_meta_next = static_cast<uint8_t>((extra_color_meta_next + 1u) % MaxExtraColorMetas);
}

void Image::ClearExtraColorMetadata() noexcept {
	extra_color_meta_count = 0;
	extra_color_meta_next  = 0;
}

Image::~Image() {
	KYTY_PROFILER_FUNCTION();
	for (const auto& cached: views) {
		m_graphics.device.destroyImageView(cached.view, nullptr);
	}
	if (backing.image != nullptr) {
		m_graphics.DeleteImage(backing);
	}
}

}
