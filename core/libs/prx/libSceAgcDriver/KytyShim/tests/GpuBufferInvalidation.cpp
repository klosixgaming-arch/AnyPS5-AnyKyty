#include "graphics/host_gpu/renderer/cache/gpuBufferInvalidation.h"

#include <cstdint>
#include <cstdio>

namespace {

using Libs::Graphics::ClassifyGpuBufferImageInvalidation;
using Libs::Graphics::GpuBufferImageAction;
using Libs::Graphics::GpuBufferWrite;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		++g_failures;
	}
}

void CheckClearedImageCases() {
	constexpr uint64_t Base = 0x200000000ull;
	constexpr uint64_t Layer = 0x10000ull;
	constexpr uint64_t TwoLayers = 2 * Layer;

	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, TwoLayers, Base,
	                                         TwoLayers, false, true, false, true) ==
	          GpuBufferImageAction::ClearGpuModified,
	      "exact cleared image drops GPU-modified without forcing reload");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, TwoLayers, Base,
	                                         TwoLayers, false, false, false, true) ==
	          GpuBufferImageAction::Keep,
	      "un-downloadable exact cleared image keeps GPU-modified");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, TwoLayers, Base,
	                                         TwoLayers, false, true, true, true) ==
	          GpuBufferImageAction::Keep,
	      "depth-stencil exact cleared image keeps GPU-modified");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, TwoLayers, Base,
	                                         TwoLayers, true, true, false, true) ==
	          GpuBufferImageAction::Keep,
	      "stencil depth_id exact cleared image keeps GPU-modified");

	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, 3 * Layer, Base,
	                                         TwoLayers, false, true, false, true) ==
	          GpuBufferImageAction::Keep,
	      "longer GPU-modified image at same base keeps untouched tail");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base, 3 * Layer, Base,
	                                         TwoLayers, false, true, false, false) ==
	          GpuBufferImageAction::Invalidate,
	      "longer clean image at same base reloads overwritten prefix");

	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base + Layer, Layer,
	                                         Base, TwoLayers, false, true, false, true) ==
	          GpuBufferImageAction::Invalidate,
	      "covered GPU-modified image inside fill range invalidates");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::ClearedImage, Base + Layer, Layer,
	                                         Base, TwoLayers, true, true, false, true) ==
	          GpuBufferImageAction::Keep,
	      "covered depth_id alias inside fill range is untouched");
}

void CheckExactBufferWriteCases() {
	constexpr uint64_t Base = 0x300000000ull;
	constexpr uint64_t Layer = 0x10000ull;

	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base, 2 * Layer, Base,
	                                         Layer / 2, false, true, false, true) ==
	          GpuBufferImageAction::Invalidate,
	      "exact write at image base invalidates GPU-modified image");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base, 2 * Layer, Base + Layer,
	                                         Layer / 2, false, true, false, false) ==
	          GpuBufferImageAction::Invalidate,
	      "partial exact write into clean image invalidates for reload");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base, 2 * Layer, Base + Layer,
	                                         Layer / 2, false, true, false, true) ==
	          GpuBufferImageAction::Keep,
	      "partial exact write into GPU-modified image preserves image for partial patch");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base + Layer, Layer, Base,
	                                         2 * Layer, false, true, false, true) ==
	          GpuBufferImageAction::Invalidate,
	      "covering exact write starting before GPU-modified image invalidates it");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base, 2 * Layer, Base + Layer,
	                                         Layer / 2, false, false, false, false) ==
	          GpuBufferImageAction::Keep,
	      "non-base exact write ignores un-downloadable image");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, Base, 2 * Layer, Base + Layer,
	                                         Layer / 2, true, true, false, false) ==
	          GpuBufferImageAction::Keep,
	      "non-base exact write ignores depth_id alias");
}

void CheckBindingCases() {
	constexpr uint64_t Base = 0x400000000ull;
	constexpr uint64_t Layer = 0x10000ull;

	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Binding, Base, 2 * Layer, Base,
	                                         2 * Layer, false, true, false, true) ==
	          GpuBufferImageAction::Invalidate,
	      "shader binding at image base invalidates image");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Binding, Base + Layer, Layer, Base,
	                                         2 * Layer, false, true, false, false) ==
	          GpuBufferImageAction::Keep,
	      "shader binding starting before clean image keeps non-base rule");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Binding, Base, 2 * Layer, Base + Layer,
	                                         Layer / 2, false, true, false, false) ==
	          GpuBufferImageAction::Keep,
	      "shader binding inside clean image keeps non-base rule");
}

void CheckOverflowSafety() {
	constexpr uint64_t NearMax = UINT64_MAX - 0xfffu;
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, NearMax, 0x1000u,
	                                         NearMax - 0x1000u, 0x2000u, false, true, false, true) ==
	          GpuBufferImageAction::Invalidate,
	      "covered range near UINT64_MAX does not overflow");
	Check(ClassifyGpuBufferImageInvalidation(GpuBufferWrite::Exact, NearMax, 0x2000u,
	                                         NearMax - 0x1000u, 0x1800u, false, true, false, true) ==
	          GpuBufferImageAction::Keep,
	      "uncovered range near UINT64_MAX does not wrap into covered");
}

}

int main() {
	CheckClearedImageCases();
	CheckExactBufferWriteCases();
	CheckBindingCases();
	CheckOverflowSafety();
	if (g_failures != 0) {
		std::fprintf(stderr, "kyty_shim_gpu_buffer_invalidation: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_gpu_buffer_invalidation: ok\n");
	return 0;
}
