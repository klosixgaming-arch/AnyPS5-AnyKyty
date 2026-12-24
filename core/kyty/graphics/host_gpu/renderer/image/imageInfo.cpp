#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include "common/alignment.h"

namespace Libs::Graphics {
namespace {

uint64_t Multiply(uint64_t left, uint64_t right) {
	EXIT_IF(right != 0 && left > UINT64_MAX / right);
	return left * right;
}

uint64_t Add(uint64_t left, uint64_t right) {
	EXIT_IF(right > UINT64_MAX - left);
	return left + right;
}

bool IsDepthPlane(const ImageInfo& info) {
	return (info.IsDepth() || info.pixel_format == vk::Format::eS8Uint) &&
	       (info.tile_mode == Prospero::TileMode::kDepth ||
	        info.tile_mode == Prospero::TileMode::kLinear);
}

GuestRange TiledMipRange(const ImageInfo& info, uint32_t level) {
	const auto& block = info.tiling.block;
	if (info.tile_mode != Prospero::TileMode::kStandard4KB ||
	    block.family != TileBlockFamily::Standard4KB || info.IsVolume() || info.samples != 1 ||
	    info.HasMetadata() || level >= info.resources.levels || level >= info.mip_layout.size() ||
	    info.tiling.texel_width == 0 || info.tiling.texel_height == 0) {
		return {};
	}
	const auto extent = info.MipExtent(level);
	const auto width  = (extent.width + info.tiling.texel_width - 1u) / info.tiling.texel_width;
	const auto height = (extent.height + info.tiling.texel_height - 1u) / info.tiling.texel_height;
	const auto& mip   = info.mip_layout[level];
	uint32_t last = 0, origin = 0;
	if (!std::has_single_bit(width) || !std::has_single_bit(height) ||
	    width > block.block_width || height > block.block_height ||
	    mip.tail_x > block.block_width - width || mip.tail_y > block.block_height - height ||
	    mip.tail_x % width != 0 || mip.tail_y % height != 0 ||
	    !TileGetBlockOffset(block, width - 1u, height - 1u, 0, last) ||
	    !TileGetBlockOffset(block, mip.tail_x, mip.tail_y, 0, origin)) {
		return {};
	}
	const uint64_t size = uint64_t {last} + block.bytes_per_element;
	if ((origin & (std::bit_ceil(size) - 1u)) != 0 || size > block.block_size - origin ||
	    mip.offset > UINT64_MAX - origin) {
		return {};
	}
	return {mip.offset + origin, size};
}

uint32_t CompactMipSize(const ImageInfo& info) {
	if (info.resources.levels != 1 || info.resources.layers != 1) {
		return 0;
	}
	const auto range = TiledMipRange(info, 0);
	if (range.size == 0 || range.size % 4 != 0 || range.address != 0) {
		return 0;
	}
	const auto alignment = std::max<uint64_t>(256, std::bit_ceil(range.size));
	const auto in_block  = info.data.address & (info.tiling.block.block_size - 1u);
	return (info.data.address & (alignment - 1u)) == 0 &&
	               range.size <= info.tiling.block.block_size - in_block
	           ? static_cast<uint32_t>(range.size)
	           : 0;
}

struct TiledLayoutKey {
	Prospero::BufferFormat guest_format = Prospero::BufferFormat::kInvalid;
	Prospero::TileMode     tile_mode    = Prospero::TileMode::kLinear;
	bool                   volume       = false;
	uint32_t               width        = 0;
	uint32_t               height       = 0;
	uint32_t               depth        = 1;
	uint32_t               levels       = 1;
	uint32_t               layers       = 1;
	uint32_t               pitch        = 0;

	bool operator==(const TiledLayoutKey&) const = default;
};

size_t HashTiledLayoutKey(const TiledLayoutKey& key) noexcept {
	uint64_t h = (uint64_t {static_cast<uint32_t>(key.guest_format)} << 32u) |
	             (uint64_t {static_cast<uint32_t>(key.tile_mode)} << 1u) |
	             uint64_t {key.volume};
	h ^= (uint64_t {key.width} | (uint64_t {key.height} << 32u)) * 0x9e3779b97f4a7c15ull;
	h ^= (uint64_t {key.depth} | (uint64_t {key.levels} << 32u)) * 0xbf58476d1ce4e5b9ull;
	h ^= (uint64_t {key.layers} | (uint64_t {key.pitch} << 32u)) * 0x94d049bb133111ebull;
	h ^= h >> 30u;
	h *= 0xbf58476d1ce4e5b9ull;
	return static_cast<size_t>(h ^ (h >> 27u));
}

struct TiledLayoutCacheEntry {
	TiledLayoutKey               key {};
	TileTextureBlockLayout       tiling {};
	uint32_t                     first_tail_level = 16;
	uint64_t                     block_slice_size = 0;
	uint64_t                     total_size       = 0;
	std::array<ImageMipInfo, 16> mip_layout {};
	bool                         valid = false;
};

constexpr size_t                                                        TiledLayoutCacheSize = 128;
thread_local std::array<TiledLayoutCacheEntry, TiledLayoutCacheSize>    g_tiled_layout_cache {};

}

vk::Extent3D ImageInfo::MipExtent(uint32_t level) const {
	EXIT_IF(level >= resources.levels || level >= mip_layout.size());
	return {std::max(extent.width >> level, 1u), std::max(extent.height >> level, 1u),
	        IsVolume() ? std::max(extent.depth >> level, 1u) : resources.layers};
}

bool ImageInfo::HasElementLayout() const {
	TileTextureElementLayout element {};
	return TileGetTextureElementLayout(guest_format, element);
}

bool ImageInfo::HasTiledLayout() const {
	TileTextureElementLayout element {};
	if (samples > 1 || !IsTiled() || (IsDepthPlane(*this) && resources.levels == 1) ||
	    !TileGetTextureElementLayout(guest_format, element)) {
		return true;
	}
	TileTextureBlockLayout layout {};
	return TileGetTextureBlockLayout(guest_format, tile_mode, IsVolume(), layout);
}

void ImageInfo::UpdateSize() {
	EXIT_IF(guest_format == Prospero::BufferFormat::kInvalid || extent.width == 0 ||
	        extent.height == 0 || extent.depth == 0 || resources.levels == 0 ||
	        resources.levels > mip_layout.size() || resources.layers == 0 || samples == 0 ||
	        !std::has_single_bit(samples));
	const bool auto_size = data.size == 0;
	TileTextureElementLayout element {};
	EXIT_NOT_IMPLEMENTED(!TileGetTextureElementLayout(guest_format, element));
	if (bytes_per_block == 0) {
		bytes_per_block = element.bytes;
	}
	EXIT_IF(bytes_per_block != element.bytes);
	tiling                         = {};
	tiling.texel_width             = element.texel_width;
	tiling.texel_height            = element.texel_height;
	tiling.block.bytes_per_element = element.bytes;
	tiled_slice_stride             = 0;
	linear_slice_stride            = 0;
	first_tail_level               = 16;

	if (samples > 1) {
		mip_layout = {};
		EXIT_NOT_IMPLEMENTED(IsVolume() || resources.levels != 1 ||
		                     (tile_mode != Prospero::TileMode::kDepth &&
		                      tile_mode != Prospero::TileMode::kRenderTarget));
		const auto fragments = std::countr_zero(samples);
		if (pitch == 0) {
			pitch = TileGetRenderTargetPitch(extent.width, bytes_per_block, fragments);
		}
		EXIT_NOT_IMPLEMENTED(!TileGetTextureBlockLayout(guest_format, tile_mode, false, tiling));
		if (data.size == 0) {
			TileSizeAlign slice {};
			EXIT_NOT_IMPLEMENTED(!TileGetRenderTargetSize(extent.width, extent.height, pitch,
			                                              bytes_per_block, slice, fragments));
			data.size = Multiply(slice.size, resources.layers);
		}
		EXIT_IF(data.size % resources.layers != 0);
		tiled_slice_stride = data.size / resources.layers;
		mip_layout[0]      = {0, data.size, pitch, extent.height};
		return;
	}

	if (pitch == 0) {
		pitch = TileGetTexturePitch(guest_format, extent.width, tile_mode);
	}
	EXIT_IF(pitch == 0);
	if (IsDepthPlane(*this) && resources.levels == 1) {
		mip_layout = {};
		EXIT_NOT_IMPLEMENTED(IsVolume());
		if (IsTiled()) {
			EXIT_NOT_IMPLEMENTED(
			    !TileGetTextureBlockLayout(guest_format, tile_mode, false, tiling));
		}
		if (data.size == 0) {
			TileSizeAlign slice {};
			TileGetTextureSize(guest_format, extent.width, extent.height, 1, tile_mode, &slice,
			                   nullptr, nullptr);
			data.size = Multiply(slice.size, resources.layers);
		}
		EXIT_IF(data.size % resources.layers != 0);
		const auto slice = data.size / resources.layers;
		EXIT_IF(Multiply(Multiply(pitch, extent.height), bytes_per_block) > slice);
		linear_slice_stride = slice;
		tiled_slice_stride  = IsTiled() ? slice : 0;
		mip_layout[0]       = {0, data.size, pitch, extent.height, 0, slice, pitch};
		return;
	}
	if (!IsTiled()) {
		mip_layout = {};
		TileSizeAlign  total {};
		TileSizeOffset offsets[16] {};
		TilePaddedSize padded[16] {};
		TileGetTextureSize(guest_format, extent.width, extent.height, resources.levels, tile_mode,
		                   &total, offsets, padded);
		if (data.size == 0) {
			data.size = Multiply(total.size, TransferLayers());
		}
		for (uint32_t level = 0; level < resources.levels; ++level) {
			auto& mip         = mip_layout[level];
			mip.offset        = offsets[level].offset;
			mip.size          = Multiply(offsets[level].size, MipExtent(level).depth);
			mip.pitch         = padded[level].width / element.texel_width;
			mip.height        = padded[level].height / element.texel_height;
			mip.linear_offset = offsets[level].offset;
			mip.linear_size   = offsets[level].size;
			mip.linear_pitch  = mip.pitch;
			linear_slice_stride =
			    std::max(linear_slice_stride, Add(mip.linear_offset, mip.linear_size));
		}
		if (TransferLayers() > 1 && data.size % TransferLayers() == 0) {
			linear_slice_stride = std::max(linear_slice_stride, data.size / TransferLayers());
		}
	} else {
		const TiledLayoutKey key {guest_format,
		                          tile_mode,
		                          IsVolume(),
		                          extent.width,
		                          extent.height,
		                          IsVolume() ? extent.depth : 1u,
		                          resources.levels,
		                          resources.layers,
		                          pitch};
		auto&                slot =
		    g_tiled_layout_cache[HashTiledLayoutKey(key) & (TiledLayoutCacheSize - 1u)];
		if (slot.valid && slot.key == key) [[likely]] {
			tiling             = slot.tiling;
			first_tail_level   = slot.first_tail_level;
			tiled_slice_stride = slot.block_slice_size;
			mip_layout         = slot.mip_layout;
			if (data.size == 0) {
				data.size = slot.total_size;
			}
		} else {
			mip_layout = {};
			TileSurfaceLayout            surface {};
			const TileSurfaceDescription description {guest_format,
			                                          tile_mode,
			                                          IsVolume() ? TileSurfaceDimension::Dim3D
			                                                     : TileSurfaceDimension::Dim2D,
			                                          extent.width,
			                                          extent.height,
			                                          IsVolume() ? extent.depth : 1u,
			                                          resources.levels,
			                                          resources.layers};
#if defined(ANYPS5_KYTY)
			if (!TileGetTiledTextureLayout(description, surface)) {
				EXIT("Not implemented (!TileGetTiledTextureLayout(description, surface)): format %u, tile mode %u, %s %ux%ux%u, "
				     "%u levels, %u layers, %u samples, pitch %u, size 0x%llx",
				     static_cast<uint32_t>(guest_format), static_cast<uint32_t>(tile_mode), IsVolume() ? "3D" : "2D",
				     extent.width, extent.height, extent.depth, resources.levels, resources.layers, samples, pitch,
				     static_cast<unsigned long long>(data.size));
			}
#else
			EXIT_NOT_IMPLEMENTED(!TileGetTiledTextureLayout(description, surface));
#endif
			tiling             = surface.texture;
			first_tail_level   = surface.first_tail_level;
			tiled_slice_stride = surface.block_slice_size;
			if (data.size == 0) {
				data.size = surface.total_size;
			}
			uint64_t linear_offset = 0;
			uint32_t mip_pitch     = IsVolume() ? extent.width : pitch;
			for (uint32_t level = 0; level < resources.levels; ++level) {
				const auto& source = surface.mips[level];
				auto&       mip    = mip_layout[level];
				const auto  active = MipExtent(level);
				mip.offset         = source.offset;
				mip.size           = Multiply(source.size, IsVolume() ? 1u : resources.layers);
				mip.pitch          = source.padded_width;
				mip.height         = source.padded_height;
				mip.tail_x         = source.tail_x;
				mip.tail_y         = source.tail_y;
				mip.linear_pitch =
				    Common::AlignUp(mip_pitch, element.texel_width) / element.texel_width;
				const auto rows =
				    Common::AlignUp(active.height, element.texel_height) / element.texel_height;
				mip.linear_size      = Multiply(Multiply(mip.linear_pitch, rows), element.bytes);
				const auto alignment = std::max(element.bytes, 4u);
				EXIT_IF(linear_offset > UINT64_MAX - (alignment - 1u));
				mip.linear_offset = Common::AlignUp<uint64_t>(linear_offset, alignment);
				linear_offset     = Add(mip.linear_offset, Multiply(mip.linear_size, active.depth));
				mip_pitch         = std::max(mip_pitch >> 1u, 1u);
			}
			slot.key              = key;
			slot.tiling           = tiling;
			slot.first_tail_level = first_tail_level;
			slot.block_slice_size = surface.block_slice_size;
			slot.total_size       = surface.total_size;
			slot.mip_layout       = mip_layout;
			slot.valid            = true;
		}
		if (!IsVolume() && resources.layers > 1 && data.size % resources.layers == 0) {
			tiled_slice_stride = std::max(tiled_slice_stride, data.size / resources.layers);
		}
		const auto compact_size = CompactMipSize(*this);
		if (compact_size != 0 && (auto_size || data.size == compact_size)) {
			data.size = mip_layout[0].size = compact_size;
		}
	}
}

uint32_t ImageInfo::DataAlignment() const {
	if (!IsTiled()) {
		return 256;
	}
	const auto compact_size = CompactMipSize(*this);
	if (compact_size != 0 && data.size == compact_size && mip_layout[0].size == compact_size) {
		return std::max(256u, std::bit_ceil(compact_size));
	}
	return tiling.block.block_size;
}

int32_t ImageInfo::SliceOf(const ImageInfo& container, int32_t mip) const noexcept {
	if (!IsCompatible(container) || tile_mode != container.tile_mode || type != container.type ||
	    IsVolume() || resources.levels != 1 || resources.layers == 0 ||
	    container.resources.layers == 0 || mip < 0 ||
	    static_cast<uint32_t>(mip) >= container.resources.levels ||
	    container.resources.levels > container.mip_layout.size() ||
	    !data.Valid() || !container.data.Valid() || data.address < container.data.address ||
	    data.End() > container.data.End()) {
		return -1;
	}
	if (HasStencil() != container.HasStencil() ||
	    (HasStencil() && (stencil.address < container.stencil.address ||
	                      stencil.End() > container.stencil.End()))) {
		return -1;
	}

	const auto  level  = static_cast<uint32_t>(mip);
	const auto& layout = container.mip_layout[level];
	if (extent.width != std::max(container.extent.width >> level, 1u) ||
	    extent.height != std::max(container.extent.height >> level, 1u) ||
	    extent.depth != container.extent.depth || mip_layout[0].pitch != layout.pitch ||
	    mip_layout[0].height != layout.height || layout.size == 0 ||
	    layout.size % container.resources.layers != 0 ||
	    container.data.size % container.resources.layers != 0 ||
	    data.size % resources.layers != 0) {
		return -1;
	}

	const auto slice_stride = container.data.size / container.resources.layers;
	const auto child_stride = data.size / resources.layers;
	auto mip_offset = layout.offset;
	auto mip_size   = layout.size / container.resources.layers;
	const auto compact_size = CompactMipSize(*this);
	if (compact_size != 0 && child_stride == compact_size && mip_layout[0].size == compact_size) {
		const auto range = TiledMipRange(container, level);
		if (range.size != compact_size) {
			return -1;
		}
		mip_offset = range.address;
		mip_size   = range.size;
	} else if (mip_layout[0].tail_x != layout.tail_x || mip_layout[0].tail_y != layout.tail_y) {
		return -1;
	}
	if (child_stride != mip_size || mip_offset >= slice_stride ||
	    child_stride > slice_stride - mip_offset ||
	    (resources.layers > 1 && child_stride != slice_stride)) {
		return -1;
	}
	const auto address_delta = data.address - container.data.address;
	if (address_delta < mip_offset || (address_delta - mip_offset) % slice_stride != 0) {
		return -1;
	}
	const auto layer = (address_delta - mip_offset) / slice_stride;
	if (layer > INT32_MAX || layer >= container.resources.layers ||
	    resources.layers > container.resources.layers - layer) {
		return -1;
	}
	return static_cast<int32_t>(layer);
}

uint64_t ImageInfo::LinearSize(uint32_t levels) const {
	levels = levels == 0 ? resources.levels : levels;
	EXIT_IF(levels == 0 || levels > resources.levels || levels > mip_layout.size());
	if (linear_slice_stride == 0) {
		const auto& mip = mip_layout[levels - 1u];
		return Add(mip.linear_offset, Multiply(mip.linear_size, MipExtent(levels - 1u).depth));
	}
	uint64_t size = 0;
	for (uint32_t level = 0; level < levels; ++level) {
		const auto& mip    = mip_layout[level];
		const auto  slices = MipExtent(level).depth;
		const auto  last   = Add(mip.linear_offset, Multiply(slices - 1u, linear_slice_stride));
		size               = std::max(size, Add(last, mip.linear_size));
	}
	return size;
}

std::vector<vk::BufferImageCopy> ImageInfo::BufferCopies(uint64_t buffer_offset,
                                                         uint32_t levels) const {
	levels = levels == 0 ? resources.levels : levels;
	EXIT_IF(levels > resources.levels || levels > mip_layout.size() || tiling.texel_width == 0 ||
	        tiling.texel_height == 0);
	auto aspect = vk::ImageAspectFlagBits::eColor;
	if (IsDepth()) {
		aspect = vk::ImageAspectFlagBits::eDepth;
	} else if (pixel_format == vk::Format::eS8Uint) {
		aspect = vk::ImageAspectFlagBits::eStencil;
	}
	std::vector<vk::BufferImageCopy> copies;
	std::array<uint32_t, 16>         image_heights {};
	uint64_t                         count = 0;
	for (uint32_t level = 0; level < levels; ++level) {
		const auto& mip    = mip_layout[level];
		const auto  active = MipExtent(level);
		if (linear_slice_stride == 0) {
			image_heights[level] = Common::AlignUp(active.height, tiling.texel_height);
		} else {
			const auto row_bytes = Multiply(mip.linear_pitch, tiling.block.bytes_per_element);
			EXIT_IF(row_bytes == 0);
			const auto rows = linear_slice_stride / row_bytes;
			if (linear_slice_stride % row_bytes == 0 &&
			    rows >=
			        (uint64_t {active.height} + tiling.texel_height - 1u) / tiling.texel_height &&
			    rows <= UINT32_MAX / tiling.texel_height) {
				image_heights[level] = static_cast<uint32_t>(rows) * tiling.texel_height;
			}
		}
		count += image_heights[level] != 0 ? 1u : active.depth;
	}
	copies.reserve(static_cast<size_t>(count));
	for (uint32_t level = 0; level < levels; ++level) {
		const auto&         mip    = mip_layout[level];
		const auto          active = MipExtent(level);
		vk::BufferImageCopy copy {};
		copy.bufferOffset      = Add(buffer_offset, mip.linear_offset);
		copy.bufferRowLength   = mip.linear_pitch * tiling.texel_width;
		copy.bufferImageHeight = image_heights[level];
		copy.imageSubresource  = {aspect, level, 0, 1};
		copy.imageExtent       = {active.width, active.height, 1};
		if (image_heights[level] == 0) {
			copy.bufferImageHeight = IsTiled() ? Common::AlignUp(active.height, tiling.texel_height)
			                                   : mip.height * tiling.texel_height;
			for (uint32_t slice = 0; slice < active.depth; ++slice) {
				copy.bufferOffset                    = Add(Add(buffer_offset, mip.linear_offset),
				                                           Multiply(slice, linear_slice_stride));
				copy.imageSubresource.baseArrayLayer = IsVolume() ? 0u : slice;
				copy.imageOffset.z                   = IsVolume() ? static_cast<int32_t>(slice) : 0;
				copies.push_back(copy);
			}
		} else {
			copy.imageSubresource.layerCount = IsVolume() ? 1u : active.depth;
			copy.imageExtent.depth           = IsVolume() ? active.depth : 1u;
			copies.push_back(copy);
		}
	}
	return copies;
}

bool ImageInfo::LayersTransferable() const {
	if (!IsTiled() || IsVolume() || samples != 1 || resources.layers < 2 || HasMetadata() ||
	    HasStencil() || tiling.texel_width == 0 || tiling.texel_height == 0 ||
	    tiling.block.block_depth != 1 || tiled_slice_stride == 0 || data.size == 0 ||
	    data.size % resources.layers != 0 || tiled_slice_stride != data.size / resources.layers) {
		return false;
	}
	for (uint32_t level = 0; level < resources.levels; ++level) {
		const auto& mip = mip_layout[level];
		if (mip.size % resources.layers != 0 ||
		    mip.offset > tiled_slice_stride || mip.size / resources.layers > tiled_slice_stride - mip.offset) {
			return false;
		}
	}
	return true;
}

ImageInfo::LayerRunLayout ImageInfo::LayerRunLinearLayout(uint32_t count) const {
	LayerRunLayout layout {};
	for (uint32_t level = 0; level < resources.levels; ++level) {
		const auto& mip = mip_layout[level];
		if (linear_slice_stride != 0) {
			layout.offsets[level] = mip.linear_offset;
			layout.size = std::max(layout.size, Add(Add(mip.linear_offset,
			                                           Multiply(count - 1u, linear_slice_stride)),
			                                       mip.linear_size));
		} else {
			const auto alignment  = std::max(tiling.block.bytes_per_element, 4u);
			const auto offset     = Common::AlignUp<uint64_t>(layout.size, alignment);
			layout.offsets[level] = offset;
			layout.size           = Add(offset, Multiply(mip.linear_size, count));
		}
	}
	return layout;
}

std::vector<vk::BufferImageCopy> ImageInfo::BufferCopiesLayers(uint32_t first, uint32_t count,
                                                               uint64_t buffer_offset) const {
	EXIT_IF(!LayersTransferable() || count == 0 || first >= resources.layers ||
	        count > resources.layers - first);
	const auto aspect = IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                              : pixel_format == vk::Format::eS8Uint
	                                    ? vk::ImageAspectFlagBits::eStencil
	                                    : vk::ImageAspectFlagBits::eColor;
	const auto layout = LayerRunLinearLayout(count);
	std::vector<vk::BufferImageCopy> copies;
	for (uint32_t level = 0; level < resources.levels; ++level) {
		const auto& mip    = mip_layout[level];
		const auto  active = MipExtent(level);
		uint32_t    image_height = 0;
		if (linear_slice_stride == 0) {
			image_height = Common::AlignUp(active.height, tiling.texel_height);
		} else {
			const auto row_bytes = Multiply(mip.linear_pitch, tiling.block.bytes_per_element);
			EXIT_IF(row_bytes == 0);
			const auto rows = linear_slice_stride / row_bytes;
			if (linear_slice_stride % row_bytes == 0 &&
			    rows >= (uint64_t {active.height} + tiling.texel_height - 1u) / tiling.texel_height &&
			    rows <= UINT32_MAX / tiling.texel_height) {
				image_height = static_cast<uint32_t>(rows) * tiling.texel_height;
			}
		}
		vk::BufferImageCopy copy {};
		copy.bufferOffset      = Add(buffer_offset, layout.offsets[level]);
		copy.bufferRowLength   = mip.linear_pitch * tiling.texel_width;
		copy.bufferImageHeight = image_height;
		copy.imageSubresource  = {aspect, level, first, 1};
		copy.imageExtent       = {active.width, active.height, 1};
		if (image_height == 0) {
			copy.bufferImageHeight = Common::AlignUp(active.height, tiling.texel_height);
			for (uint32_t slice = 0; slice < count; ++slice) {
				copy.bufferOffset = Add(Add(buffer_offset, layout.offsets[level]),
				                        Multiply(slice, linear_slice_stride));
				copy.imageSubresource.baseArrayLayer = first + slice;
				copies.push_back(copy);
			}
		} else {
			copy.imageSubresource.layerCount = count;
			copies.push_back(copy);
		}
	}
	return copies;
}

std::optional<ColorMetadataSubresource>
MapColorMetadataSubresource(const ImageInfo& host, const ImageInfo& view) noexcept {
	if ((view.metadata.kind != ImageMetadataKind::Dcc &&
	     view.metadata.kind != ImageMetadataKind::Cmask) ||
	    !view.metadata.range.Valid()) {
		return std::nullopt;
	}
	const uint32_t host_layers = host.TransferLayers();
	if (host_layers == 0 || host.resources.levels == 0 ||
	    host.resources.levels > host.mip_layout.size()) {
		return std::nullopt;
	}
	TileSizeAlign                  host_total {};
	std::array<TileSizeOffset, 16> host_mips {};
	if (view.metadata.kind == ImageMetadataKind::Dcc) {
		if (host.samples == 0 ||
		    !TileGetDccSize(host.extent.width, host.extent.height, host_layers,
		                    host.bytes_per_block, host.resources.levels, host.tile_mode,
		                    host_total, static_cast<uint32_t>(std::countr_zero(host.samples)),
		                    host_mips.data())) {
			return std::nullopt;
		}
	} else {
		if (!TileGetCmaskSize(host.extent.width, host.extent.height, host_layers,
		                      host.resources.levels, host_total)) {
			return std::nullopt;
		}
		host_mips[0] = {.size = static_cast<uint32_t>(host_total.size / host_layers), .offset = 0};
	}
	if (host_total.size == 0 || host_total.size % host_layers != 0) {
		return std::nullopt;
	}
	const uint64_t total_size = host_total.size;
	const uint64_t slice_size = total_size / host_layers;

	if (view.data.address == host.data.address && view.tile_mode == host.tile_mode &&
	    view.type == host.type && view.samples == host.samples &&
	    view.bytes_per_block == host.bytes_per_block &&
	    view.GetColorTransform() == host.GetColorTransform() && view.extent == host.extent &&
	    view.resources.levels == host.resources.levels) {
		const uint32_t view_layers = view.TransferLayers();
		if (host.IsVolume()) {
			if (view.data != host.data || view_layers != host_layers) {
				return std::nullopt;
			}
		} else if (view_layers == 0 || view_layers > host_layers || !host.data.Valid() ||
		           !view.data.Valid() || host.data.size % host_layers != 0 ||
		           view.data.size % view.resources.layers != 0 ||
		           view.data.size / view.resources.layers != host.data.size / host_layers) {
			return std::nullopt;
		}
		const uint64_t expected_size = slice_size * view_layers;
		if (view.metadata.range.size == expected_size &&
		    GuestRange {view.metadata.range.address, total_size}.Valid()) {
			return ColorMetadataSubresource {view.metadata.range.address, 0, expected_size,
			                                 total_size};
		}
		return std::nullopt;
	}

	const int32_t mip   = view.MipOf(host);
	const int32_t layer = mip >= 0 ? view.SliceOf(host, mip) : -1;
	if (mip < 0 || layer < 0) {
		return std::nullopt;
	}
	const auto u_mip       = static_cast<uint32_t>(mip);
	const auto u_layer     = static_cast<uint32_t>(layer);
	const auto view_layers = view.resources.layers;
	if (u_mip >= host.resources.levels || u_layer >= host_layers || view_layers == 0 ||
	    view_layers > host_layers - u_layer || host_mips[u_mip].size == 0) {
		return std::nullopt;
	}
	uint64_t offset        = 0;
	uint64_t expected_size = 0;
	if (view_layers == 1) {
		offset        = slice_size * u_layer + host_mips[u_mip].offset;
		expected_size = host_mips[u_mip].size;
	} else {
		if (host_mips[u_mip].offset != 0 || host_mips[u_mip].size != slice_size) {
			return std::nullopt;
		}
		offset        = slice_size * u_layer;
		expected_size = slice_size * view_layers;
	}
	if (view.metadata.range.size != expected_size || offset > total_size ||
	    expected_size > total_size - offset || view.metadata.range.address < offset) {
		return std::nullopt;
	}
	const uint64_t canonical_base = view.metadata.range.address - offset;
	if (!GuestRange {canonical_base, total_size}.Valid()) {
		return std::nullopt;
	}
	return ColorMetadataSubresource {canonical_base, offset, expected_size, total_size};
}

bool CoversColorMetadataSurface(const ImageInfo&        host,
                                std::optional<uint64_t> host_metadata_base,
                                const ImageInfo&        view) noexcept {
	if (host.metadata.kind != view.metadata.kind) {
		return false;
	}
	if (host.metadata.kind != ImageMetadataKind::Dcc &&
	    host.metadata.kind != ImageMetadataKind::Cmask) {
		return host.metadata == view.metadata;
	}
	if (host.metadata.compression != view.metadata.compression || !host.metadata.range.Valid() ||
	    !view.metadata.range.Valid()) {
		return false;
	}
	const auto mapped = MapColorMetadataSubresource(host, view);
	if (!mapped || !host_metadata_base) {
		return SameColorMetadataSurface(host.metadata, view.metadata) && host.data == view.data &&
		       host.extent == view.extent && host.resources == view.resources;
	}
	if (*host_metadata_base != mapped->canonical_base) {
		return false;
	}
	if (host.metadata.range.address < *host_metadata_base ||
	    host.metadata.range.End() > *host_metadata_base + mapped->total_size) {
		return false;
	}
	const GuestRange expected {*host_metadata_base + mapped->offset, mapped->size};
	return view.metadata.range == expected && host.metadata.range.address <= expected.address &&
	       expected.End() <= host.metadata.range.End();
}

}
