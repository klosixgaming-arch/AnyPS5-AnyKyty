#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GPUBUFFERINVALIDATION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GPUBUFFERINVALIDATION_H_

#include <cstdint>

namespace Libs::Graphics {

enum class GpuBufferWrite : uint8_t { Binding, Exact, ClearedImage };

enum class GpuBufferImageAction : uint8_t { Keep, ClearGpuModified, Invalidate };

[[nodiscard]] constexpr GpuBufferImageAction ClassifyGpuBufferImageInvalidation(
    GpuBufferWrite write, uint64_t image_address, uint64_t image_size, uint64_t written_address,
    uint64_t written_size, bool is_depth_alias, bool can_download, bool has_stencil,
    bool is_gpu_modified) noexcept {
	if (write == GpuBufferWrite::ClearedImage && image_address == written_address &&
	    image_size == written_size) {
		return !is_depth_alias && can_download && !has_stencil
		           ? GpuBufferImageAction::ClearGpuModified
		           : GpuBufferImageAction::Keep;
	}
	const bool starts_here = image_address == written_address &&
	                         write != GpuBufferWrite::ClearedImage;
	const bool covered = image_address >= written_address &&
	                     image_address - written_address <= written_size &&
	                     image_size <= written_size - (image_address - written_address);
	if (!starts_here && (write == GpuBufferWrite::Binding || is_depth_alias || !can_download ||
	                     (is_gpu_modified && !covered))) {
		return GpuBufferImageAction::Keep;
	}
	return GpuBufferImageAction::Invalidate;
}

}

#endif
