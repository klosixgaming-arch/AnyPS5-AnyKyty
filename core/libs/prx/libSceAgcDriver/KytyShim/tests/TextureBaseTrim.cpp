#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/guestMappingSpace.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace IR = ShaderRecompiler::IR;

int         g_failures = 0;
const char* g_name     = "kyty_shim_texture_base_trim";

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	g_failures++;
}

constexpr uint32_t Size       = 256;
constexpr uint32_t LastLevel  = 8;
constexpr uint64_t RegionSize = 0x200000u;

IR::DescriptorValue ValueWith(uint64_t address, uint32_t size, uint32_t last_level,
                              Prospero::TileMode tile_mode, uint32_t base_level, uint32_t min_lod = 0u) {
	IR::DescriptorValue value {.dword_count = 8u};
	const auto          extent = size - 1u;
	value.dwords[0]            = static_cast<uint32_t>(address >> 8u);
	value.dwords[1]            = static_cast<uint32_t>((address >> 40u) & 0xffu) | ((min_lod & 0xfffu) << 8u) |
	                  (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | ((extent & 3u) << 30u);
	value.dwords[2] = ((extent >> 2u) & 0xfffu) | (extent << 14u);
	value.dwords[3] = 0xfacu | (base_level << 12u) | (last_level << 16u) |
	                  (static_cast<uint32_t>(tile_mode) << 20u) |
	                  (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
	value.dwords[4] = 0u;
	value.dwords[5] = last_level << 4u;
	return value;
}

IR::DescriptorValue Value(uint64_t address, uint32_t base_level, uint32_t min_lod = 0u) {
	return ValueWith(address, Size, LastLevel, Prospero::TileMode::kStandard64KB, base_level, min_lod);
}

IR::ImageResource Sampled() {
	IR::ImageResource resource;
	resource.resource_class = IR::ImageResourceClass::Sampled;
	resource.read           = true;
	resource.numeric_class  = Prospero::TextureNumericClass::Float;
	resource.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	return resource;
}

struct Fixture {
	GraphicContext&  graphics;
	uint64_t         address;
	uint64_t         bytes;
	uint64_t         next;
	RenderContext    renderer;
	CommandProcessor processor;

	Fixture(GraphicContext& graphics, uint64_t address, uint64_t bytes)
	    : graphics(graphics), address(address), bytes(bytes), next(address), renderer(graphics),
	      processor(renderer, 0) {
		renderer.MapMemory(address, bytes);
		processor.Reset();
		renderer.GetCommandScheduler().Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	}

	~Fixture() {
		renderer.GetCommandScheduler().Finish();
		renderer.UnmapMemory(address, bytes);
	}

	uint64_t Region() {
		const auto region = next;
		next += RegionSize;
		Check(next <= address + bytes, "the test regions fit in the guest backing");
		return region;
	}

	TextureBinding Resolve(uint64_t at, uint32_t base_level, uint32_t min_lod = 0u) {
		const auto value = Value(at, base_level, min_lod);
		return renderer.GetRenderExecutor().ResolveTexture(Sampled(), value);
	}

	TextureBinding ResolveWith(uint64_t at, uint32_t size, uint32_t last_level,
	                           Prospero::TileMode tile_mode, uint32_t base_level, uint32_t min_lod = 0u) {
		const auto value = ValueWith(at, size, last_level, tile_mode, base_level, min_lod);
		return renderer.GetRenderExecutor().ResolveTexture(Sampled(), value);
	}

	void Write(uint64_t at, uint16_t seed) {
		std::vector<uint16_t> words(RegionSize / sizeof(uint16_t));
		for (size_t i = 0; i < words.size(); ++i) words[i] = static_cast<uint16_t>(seed + i * 7u);
		Libs::LibKernel::Memory::WriteBacking(at, words.data(), RegionSize);
		(void)renderer.InvalidateMemory(at, RegionSize);
	}

	std::vector<uint8_t> Read(ImageId id, uint32_t level) {
		auto&          textures  = renderer.GetTextureCache();
		auto&          scheduler = renderer.GetCommandScheduler();
		const auto&    info      = textures.GetImage(id).info;
		const uint32_t width     = std::max(info.extent.width >> level, 1u);
		const uint32_t height    = std::max(info.extent.height >> level, 1u);
		const uint64_t size      = static_cast<uint64_t>(width) * height * 4u;
		textures.UpdateImage(id);
		Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, size);
		const std::array region {vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, level, 0, 1}, {},
		                                              vk::Extent3D {width, height, 1}}};
		textures.GetImage(id).Download(region, readback.Handle(), 0, size);
		const auto tick = scheduler.CurrentTick();
		scheduler.Wait(tick);
		scheduler.WaitPriorityOperations(tick);
		readback.Invalidate(0, size);
		std::vector<uint8_t> texels(size);
		std::memcpy(texels.data(), readback.Mapped().data(), size);
		return texels;
	}
};

struct Bound {
	ImageId  id;
	uint32_t width      = 0;
	uint32_t levels     = 0;
	uint32_t base_level = 0;
};

Bound Describe(Fixture& fixture, const TextureBinding& binding) {
	if (!binding.image_id) return {};
	const auto& info = fixture.renderer.GetTextureCache().GetImage(binding.image_id).info;
	return {binding.image_id, info.extent.width, info.resources.levels, binding.desc.view_info.base_level};
}

void Trims(Fixture& fixture, bool enabled) {
	const auto at = fixture.Region();
	fixture.Write(at, 0x1357u);
	const auto cut = Describe(fixture, fixture.Resolve(at, 2));
	Check(static_cast<bool>(cut.id), "a texture with base level 2 binds");
	if (!cut.id) return;
	if (enabled) {
		Check(cut.width == Size >> 2u && cut.levels == LastLevel + 1u - 2u && cut.base_level == 0u,
		      "a texture with base level 2 is kept from level 2 (width " + std::to_string(cut.width) + ", " +
		          std::to_string(cut.levels) + " levels, view base " + std::to_string(cut.base_level) + ")");
	} else {
		Check(cut.width == Size && cut.levels == LastLevel + 1u && cut.base_level == 2u,
		      "KYTY_TEXTURE_BASE_TRIM=0 keeps every level");
	}

	const auto whole_at = fixture.Region();
	fixture.Write(whole_at, 0x1357u);
	const auto whole = Describe(fixture, fixture.Resolve(whole_at, 0));
	Check(static_cast<bool>(whole.id) && whole.width == Size && whole.levels == LastLevel + 1u,
	      "a texture with base level 0 keeps every level");
	if (!whole.id) return;
	for (uint32_t level = 0; level + 2u <= LastLevel; level++) {
		Check(fixture.Read(cut.id, enabled ? level : level + 2u) ==
		          fixture.Read(whole.id, level + 2u),
		      "level " + std::to_string(level + 2u) + " holds the same texels with and without the finer levels");
	}

	const auto finer = Describe(fixture, fixture.Resolve(at, 0));
	Check(static_cast<bool>(finer.id) && finer.width == Size && finer.levels == LastLevel + 1u,
	      "a later descriptor with base level 0 binds every level");
}

void SelectsDistinctMipLevelWithBaseAndMinLod(Fixture& fixture, bool enabled) {
	constexpr uint32_t distinct_size       = 512u;
	constexpr uint32_t distinct_last_level = 9u;
	const auto         layout_at           = fixture.Region();
	fixture.Write(layout_at, 0x1010u);
	const auto layout_binding = fixture.ResolveWith(layout_at, distinct_size, distinct_last_level,
	                                                Prospero::TileMode::kStandard4KB, 0u);
	Check(static_cast<bool>(layout_binding.image_id), "distinct-mip layout image binds");
	if (!layout_binding.image_id) return;
	const auto layout_info = fixture.renderer.GetTextureCache().GetImage(layout_binding.image_id).info;
	Check(layout_info.first_tail_level >= 5u,
	      "distinct-mip kStandard4KB texture keeps mips 0..4 outside tail (got " +
	          std::to_string(layout_info.first_tail_level) + ")");
	if (layout_info.first_tail_level < 5u) return;

	const auto at = fixture.Region();
	for (uint32_t k = 0; k < layout_info.first_tail_level; ++k) {
		const auto& mip = layout_info.mip_layout[k];
		if (mip.size == 0 || mip.offset + mip.size > RegionSize) {
			Check(false, "distinct-mip level fits inside guest region");
			return;
		}
		std::vector<uint8_t> fill(static_cast<size_t>(mip.size));
		const uint8_t        r = static_cast<uint8_t>(0x11u + k * 0x11u);
		const uint8_t        g = static_cast<uint8_t>(0x22u + k * 0x11u);
		const uint8_t        b = static_cast<uint8_t>(0x33u + k * 0x11u);
		for (size_t i = 0; i + 3 < fill.size(); i += 4) {
			fill[i + 0] = r;
			fill[i + 1] = g;
			fill[i + 2] = b;
			fill[i + 3] = 0xffu;
		}
		Libs::LibKernel::Memory::WriteBacking(at + mip.offset, fill.data(), mip.size);
	}
	(void)fixture.renderer.InvalidateMemory(at, RegionSize);

	const auto binding = fixture.ResolveWith(at, distinct_size, distinct_last_level,
	                                         Prospero::TileMode::kStandard4KB, 2u, 3u * 256u);
	Check(static_cast<bool>(binding.image_id), "distinct-mip trimmed image with min_lod binds");
	if (!binding.image_id) return;
	const auto& view = binding.desc.view_info;
	Check(view.base_level == (enabled ? 0u : 2u),
	      "distinct-mip view base_level matches trim mode (got " + std::to_string(view.base_level) + ")");
	Check(view.min_lod == 256u,
	      "distinct-mip view min_lod is relative to base_level (got " + std::to_string(view.min_lod) + ")");
	const uint32_t physical = view.base_level + (view.min_lod >> 8u);
	Check(physical == (enabled ? 1u : 3u), "distinct-mip physical level index matches guest level 3");
	const auto texels = fixture.Read(binding.image_id, physical);
	Check(texels.size() >= 4u && texels[0] == 0x44u && texels[1] == 0x55u && texels[2] == 0x66u && texels[3] == 0xffu,
	      "distinct-mip physical level holds guest mip 3 constant texels");
	const auto coarser = fixture.Read(binding.image_id, physical + 1u);
	Check(coarser.size() >= 4u && coarser[0] == 0x55u && coarser[1] == 0x66u && coarser[2] == 0x77u && coarser[3] == 0xffu,
	      "distinct-mip next coarser level holds guest mip 4 constant texels");

	const auto tail_at  = fixture.Region();
	const auto whole_at = fixture.Region();
	fixture.Write(tail_at, 0x1010u);
	fixture.Write(whole_at, 0x1010u);
	const auto whole = fixture.Resolve(whole_at, 0u);
	const auto tail  = fixture.Resolve(tail_at, 2u, 3u * 256u);
	Check(static_cast<bool>(whole.image_id) && static_cast<bool>(tail.image_id),
	      "mip-tail kStandard64KB whole and trimmed images bind");
	if (!whole.image_id || !tail.image_id) return;
	const auto& tail_view = tail.desc.view_info;
	Check(tail_view.base_level == (enabled ? 0u : 2u),
	      "mip-tail view base_level matches trim mode (got " + std::to_string(tail_view.base_level) + ")");
	Check(tail_view.min_lod == 256u,
	      "mip-tail view min_lod is relative to base_level (got " + std::to_string(tail_view.min_lod) + ")");
	const uint32_t tail_physical = tail_view.base_level + (tail_view.min_lod >> 8u);
	Check(tail_physical == (enabled ? 1u : 3u), "mip-tail physical level index matches guest level 3");
	Check(fixture.Read(tail.image_id, tail_physical) == fixture.Read(whole.image_id, 3u),
	      "mip-tail physical level matches whole guest mip 3");
	Check(fixture.Read(tail.image_id, tail_physical + 1u) == fixture.Read(whole.image_id, 4u),
	      "mip-tail next coarser level matches whole guest mip 4");
}

void ReuseSearchUsesHalfOpenBoundaries(Fixture& fixture) {
	Check(!ImageRangeOverlaps(0x100000u, 0x10000u, 0x110000u, 0x10000u),
	      "half-open adjacent right does not overlap");
	Check(!ImageRangeOverlaps(0x110000u, 0x10000u, 0x100000u, 0x10000u),
	      "half-open adjacent left does not overlap");
	Check(ImageRangeOverlaps(0x100000u, 0x10000u, 0x10ffffu, 1u),
	      "half-open 1-byte tail overlaps");
	constexpr uint64_t high = (uint64_t {1} << 44u) - 0x20000u;
	Check(!ImageRangeOverlaps(high, 0x10000u, high + 0x10000u, 0x10000u),
	      "half-open high-44bit adjacent does not overlap");
	Check(ImageRangeOverlaps(high, 0x10001u, high + 0x10000u, 0x10000u),
	      "half-open high-44bit 1-byte overlap detected");

	const auto probe_region = fixture.Region();
	fixture.Write(probe_region, 0x5151u);
	const auto probe = fixture.Resolve(probe_region, 0u);
	Check(static_cast<bool>(probe.image_id), "half-open probe image binds");
	if (!probe.image_id) return;
	auto&          textures  = fixture.renderer.GetTextureCache();
	const uint64_t full_size = textures.GetImage(probe.image_id).info.data.size;

	const uint64_t region    = fixture.Region();
	const uint64_t neighbor  = 0x4000u;
	const uint64_t at        = region + 0x10000u;
	const uint64_t left_at   = at - neighbor;
	const uint64_t right_at  = at + full_size;
	Check(right_at + neighbor <= region + RegionSize, "half-open neighbors fit inside region");
	if (right_at + neighbor > region + RegionSize) return;
	fixture.Write(region, 0x6262u);

	const auto make_neighbor = [&](uint64_t addr) {
		TextureCache::ImageDesc desc {};
		desc.info.data.address     = addr;
		desc.info.type             = Prospero::ImageType::kColor2D;
		desc.info.tile_mode        = Prospero::TileMode::kLinear;
		desc.info.guest_format     = Prospero::BufferFormat::k8_8_8_8UNorm;
		desc.info.pixel_format     = vk::Format::eR8G8B8A8Unorm;
		desc.info.extent           = vk::Extent3D {64u, 64u, 1u};
		desc.info.pitch            = 64u;
		desc.info.resources.levels = 1u;
		desc.info.resources.layers = 1u;
		desc.info.UpdateSize();
		desc.type                  = TextureCache::BindingType::Texture;
		desc.view_info.format      = desc.info.pixel_format;
		desc.view_info.usage       = vk::ImageUsageFlagBits::eSampled;
		const auto id = textures.FindImage(desc);
		Check(static_cast<bool>(id) && textures.GetImage(id).info.data.size == neighbor,
		      "half-open neighbor image matches expected 16 KiB size");
		if (id) textures.GetImage(id).MarkGpuModified();
	};
	make_neighbor(left_at);
	make_neighbor(right_at);

	const auto cut = Describe(fixture, fixture.Resolve(at, 2u));
	Check(static_cast<bool>(cut.id) && cut.width == Size >> 2u && cut.base_level == 0u,
	      "strictly adjacent GPU-written neighbors do not block TrimToBaseLevel");
}

void ReusesCoarserCut(Fixture& fixture) {
	const auto at = fixture.Region();
	fixture.Write(at, 0x2468u);
	const auto first = Describe(fixture, fixture.Resolve(at, 1));
	Check(static_cast<bool>(first.id) && first.width == Size >> 1u, "a texture with base level 1 is kept from level 1");
	const auto second = Describe(fixture, fixture.Resolve(at, 3));
	Check(second.id == first.id && second.base_level == 2u,
	      "base level 3 reuses the image kept from level 1 with view base 2 (view base " +
	          std::to_string(second.base_level) + ")");
}

void CutsAtTheNearestMatchingLevel(Fixture& fixture) {
	const auto at    = fixture.Region();
	fixture.Write(at, 0x4680u);
	const auto bound = Describe(fixture, fixture.Resolve(at, LastLevel - 1u));
	Check(static_cast<bool>(bound.id) && bound.base_level < LastLevel - 1u &&
	          bound.width == Size >> (LastLevel - 1u - bound.base_level),
	      "a base level whose chain does not match the guest layout is cut at a coarser matching level (width " +
	          std::to_string(bound.width) + ", view base " + std::to_string(bound.base_level) + ")");
}

void KeepsWholeUnderGpuWrites(Fixture& fixture) {
	const auto at = fixture.Region();
	fixture.Write(at, 0x3579u);
	const auto whole = Describe(fixture, fixture.Resolve(at, 0));
	Check(static_cast<bool>(whole.id), "a texture with base level 0 binds");
	if (!whole.id) return;
	fixture.renderer.GetTextureCache().GetImage(whole.id).MarkGpuModified();
	const auto later = Describe(fixture, fixture.Resolve(at, 2));
	Check(later.id == whole.id && later.width == Size && later.base_level == 2u,
	      "a texture over an image the GPU wrote keeps every level");
}

void TracksGpuModifiedImagePages(Fixture& fixture) {
	const auto region = fixture.Region();
	fixture.Write(region, 0x1357u);
	const uint64_t at    = (region + 0xfffffu) & ~uint64_t {0xfffffu};
	const auto     whole = Describe(fixture, fixture.Resolve(at, 0));
	Check(static_cast<bool>(whole.id), "a texture for GPU-modified page tracking binds");
	if (!whole.id) return;
	auto&          textures      = fixture.renderer.GetTextureCache();
	const auto     data          = textures.GetImage(whole.id).info.data;
	const uint64_t neighbor_page = (data.End() + 4095u) & ~uint64_t {4095u};
	const uint64_t last_page     = (data.End() - 1u) & ~uint64_t {4095u};
	Check((neighbor_page >> 20u) == (data.address >> 20u) && neighbor_page + 4096u <= region + RegionSize,
	      "the test image shares a 1 MiB page with a neighbouring 4 KiB page");

	struct GpuResourcesScope {
		explicit GpuResourcesScope(RenderContext& renderer) { Libs::LibKernel::Memory::InstallGpuResources(&renderer); }
		~GpuResourcesScope() { Libs::LibKernel::Memory::InstallGpuResources(nullptr); }
	} const scope(fixture.renderer);

	Check(textures.MayHoldImages(data.address, 4096u) && textures.MayHoldImages(neighbor_page, 4096u),
	      "the 1 MiB registered page table covers both the image and its neighbour");
	Check(!textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          !textures.MayHoldGpuModifiedImages(neighbor_page, 4096u),
	      "a read-only registered image leaves its 4 KiB GPU-modified page counts empty");
	Check(Libs::LibKernel::Memory::FindAheadAroundBackingPage(data.address) != nullptr &&
	          Libs::LibKernel::Memory::FindAheadAroundBackingPage(neighbor_page) != nullptr,
	      "ahead reads allow both the read-only image page and neighbour page");

	textures.MarkGpuWritten(whole.id);
	Check(textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          textures.MayHoldGpuModifiedImages(last_page, 4096u) &&
	          !textures.MayHoldGpuModifiedImages(neighbor_page, 4096u),
	      "marking an image GPU-written lights only its own 4 KiB pages");
	const auto* const data_page_backing     = Libs::LibKernel::Memory::FindAheadAroundBackingPage(data.address);
	const auto* const neighbor_page_backing = Libs::LibKernel::Memory::FindAheadAroundBackingPage(neighbor_page);
	Check(data_page_backing != nullptr && neighbor_page_backing != nullptr,
	      "ahead reads keep the backing page for both GPU-modified image pages and neighbour pages");
	uint32_t ahead_word = 0;
	Check(!Libs::LibKernel::Memory::TryReadAroundGpuWritesAhead(data.address, &ahead_word, sizeof(ahead_word),
	                                                            data_page_backing) &&
	          Libs::LibKernel::Memory::TryReadAroundGpuWritesAhead(neighbor_page, &ahead_word, sizeof(ahead_word),
	                                                               neighbor_page_backing),
	      "ahead reads refuse a dword inside a GPU-written image while allowing the neighbour page");
	if (data.End() + sizeof(uint32_t) <= last_page + 4096u) {
		const auto* const last_page_backing = Libs::LibKernel::Memory::FindAheadAroundBackingPage(last_page);
		Check(last_page_backing != nullptr &&
		          Libs::LibKernel::Memory::TryReadAroundGpuWritesAhead(data.End(), &ahead_word, sizeof(ahead_word),
		                                                               last_page_backing),
		      "ahead reads allow a dword on the same 4 KiB page outside the GPU-written image");
	}

	{
		auto& buffers = fixture.renderer.GetBufferCache();
		(void)buffers.ObtainRange(data.address, 4u, true);
		(void)buffers.ObtainRange(neighbor_page, 4u, true);
		Check(Libs::LibKernel::Memory::MayHaveGpuBytesAhead(data.address + 8u, 4u),
		      "ahead GPU-produced checks stay conservative on a GPU-modified image page");
		Check(Libs::LibKernel::Memory::MayHaveGpuBytesAhead(neighbor_page, 4u) &&
		          !Libs::LibKernel::Memory::MayHaveGpuBytesAhead(neighbor_page + 4u, 4u),
		      "ahead GPU-produced checks distinguish a GPU-written dword from an adjacent clean dword on non-image pages");
		const uint32_t zero = 0;
		Check(buffers.WriteAroundGpuWrites(data.address, &zero, sizeof(zero)) &&
		          buffers.WriteAroundGpuWrites(neighbor_page, &zero, sizeof(zero)),
		      "ahead GPU-produced test ranges clean up cleanly");
	}

	(void)textures.InvalidateMemory(data.address, 4096u);
	Check(!textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          Libs::LibKernel::Memory::FindAheadAroundBackingPage(data.address) != nullptr,
	      "CPU invalidation clears the GPU-modified 4 KiB image page state");

	textures.MarkGpuWritten(whole.id);
	Check(textures.MayHoldGpuModifiedImages(data.address, 4096u),
	      "a subsequent GPU write re-arms the 4 KiB GPU-modified image pages");
	textures.InvalidateMemoryFromGPU(data.address, data.size);
	Check(!textures.MayHoldGpuModifiedImages(data.address, 4096u),
	      "GPU buffer invalidation clears the 4 KiB GPU-modified image pages");

	textures.MarkGpuWritten(whole.id);
	Check(textures.MayHoldGpuModifiedImages(data.address, 4096u),
	      "re-marking GPU-written arms the 4 KiB pages before unmap");

	TextureCache::ImageDesc sub_desc {};
	sub_desc.info.data.address      = neighbor_page;
	sub_desc.info.pixel_format      = vk::Format::eR8G8B8A8Unorm;
	sub_desc.info.guest_format      = Prospero::BufferFormat::k8_8_8_8UNorm;
	sub_desc.info.extent            = vk::Extent3D {16u, 8u, 1u};
	sub_desc.info.pitch             = 16u;
	sub_desc.info.resources.levels  = 1u;
	sub_desc.info.UpdateSize();
	sub_desc.type             = TextureCache::BindingType::Storage;
	sub_desc.view_info.format = sub_desc.info.pixel_format;
	sub_desc.view_info.usage  = vk::ImageUsageFlagBits::eStorage;
	const auto sub_id         = textures.FindImage(sub_desc);
	const bool sub_bound      = static_cast<bool>(sub_id) && static_cast<bool>(textures.FindTexture(sub_id, sub_desc));
	Check(sub_bound, "a sub-page linear storage image binds on the neighbour 4 KiB page");
	if (sub_bound) {
		const auto sub_data = textures.GetImage(sub_id).info.data;
		Check(sub_data.size < 4096u && sub_data.End() + sizeof(uint32_t) <= neighbor_page + 4096u,
		      "the sub-page image leaves room on the same 4 KiB page");
		textures.MarkGpuWritten(sub_id);
		const auto* const sub_backing = Libs::LibKernel::Memory::FindAheadAroundBackingPage(sub_data.address);
		Check(sub_backing != nullptr &&
		          !Libs::LibKernel::Memory::TryReadAroundGpuWritesAhead(sub_data.address, &ahead_word,
		                                                               sizeof(ahead_word), sub_backing) &&
		          Libs::LibKernel::Memory::TryReadAroundGpuWritesAhead(sub_data.End(), &ahead_word, sizeof(ahead_word),
		                                                               sub_backing),
		      "ahead reads refuse inside a sub-page GPU-written image and allow outside it on the same 4 KiB page");
	}

	textures.UnmapMemory(at, 0x100000u);
	Check(!textures.MayHoldGpuModifiedImages(data.address, 4096u),
	      "unmapping frees the image and clears its 4 KiB GPU-modified page counts");
}

void LockFree4kGates(Fixture& fixture) {
	const auto region = fixture.Region();
	fixture.Write(region, 0x2468u);
	const uint64_t at    = (region + 0xfffffu) & ~uint64_t {0xfffffu};
	const auto     whole = Describe(fixture, fixture.Resolve(at, 0));
	Check(static_cast<bool>(whole.id), "a texture for 4 KiB lock-free gate tests binds");
	if (!whole.id) return;

	auto&          textures      = fixture.renderer.GetTextureCache();
	const auto     data          = textures.GetImage(whole.id).info.data;
	const uint64_t neighbor_page = (data.End() + 4095u) & ~uint64_t {4095u};
	const uint64_t lazy_addr     = ((neighbor_page + 0x10000u) + 0xffffu) & ~uint64_t {0xffffu};
	const uint64_t lazy_bytes    = 0x40000u;
	const uint64_t lazy_neighbor = lazy_addr + lazy_bytes;
	Check((neighbor_page >> 20u) == (data.address >> 20u) &&
	          (lazy_neighbor >> 20u) == (data.address >> 20u) &&
	          lazy_neighbor + 4096u <= at + 0x100000u &&
	          at + 0x100000u <= region + RegionSize,
	      "read-only image, linear lazy image, and neighbor pages share one 1 MiB bucket");

	Check(textures.MayHoldImages(neighbor_page, 4096u) &&
	          textures.MayHoldRegisteredPages(data.address, 4096u) &&
	          !textures.MayHoldRegisteredPages(neighbor_page, 4096u),
	      "4 KiB registered page counts exclude neighbor page in shared 1 MiB bucket");
	Check(!textures.IsRegionRegistered(neighbor_page, 4096u) &&
	          textures.IsRegionRegistered(data.address, 4096u),
	      "IsRegionRegistered uses 4 KiB page precision inside shared 1 MiB bucket");
	Check(!textures.IsRegionGpuModified(data.address, 4096u) &&
	          !textures.IsRegionGpuModified(neighbor_page, 4096u, true),
	      "read-only image and neighbor stay unflagged across IsRegionGpuModified");
	Check(!textures.HasGpuWrittenImages(neighbor_page, 4096u) &&
	          !textures.HasImageStartingAt(neighbor_page) &&
	          !textures.InvalidateMemory(neighbor_page, 4096u),
	      "HasGpuWrittenImages, HasImageStartingAt, and InvalidateMemory skip unbacked 4 KiB neighbor");

	TextureCache::ImageDesc lazy_desc {};
	lazy_desc.info.data.address      = lazy_addr;
	lazy_desc.info.pixel_format      = vk::Format::eR8G8B8A8Unorm;
	lazy_desc.info.guest_format      = Prospero::BufferFormat::k8_8_8_8UNorm;
	lazy_desc.info.extent            = vk::Extent3D {256u, 256u, 1u};
	lazy_desc.info.pitch             = 256u;
	lazy_desc.info.resources.levels  = 1u;
	lazy_desc.info.UpdateSize();
	lazy_desc.type             = TextureCache::BindingType::Storage;
	lazy_desc.view_info.format = lazy_desc.info.pixel_format;
	lazy_desc.view_info.usage  = vk::ImageUsageFlagBits::eStorage;
	const auto lazy_id         = textures.FindImage(lazy_desc);
	const bool lazy_bound      = static_cast<bool>(lazy_id) && static_cast<bool>(textures.FindTexture(lazy_id, lazy_desc));
	Check(lazy_bound && textures.GetImage(lazy_id).readback_begin != 0u,
	      "linear >=256 KiB storage image arms lazy readback");
	Check(textures.MayHoldLazyReadbackPages(lazy_addr, 4096u) &&
	          !textures.MayHoldLazyReadbackPages(lazy_neighbor, 4096u) &&
	          !textures.MayHoldLazyReadbackPages(neighbor_page, 4096u),
	      "4 KiB lazy-readback page counts arm only the linear storage pages");
	Check(!textures.MayHoldRegisteredPages(neighbor_page, 4096u) &&
	          !textures.MayHoldRegisteredPages(lazy_neighbor, 4096u),
	      "neighbor gaps remain absent from 4 KiB registered page counts alongside linear image");

	(void)TrackingSpinLock::TakeContention(SpinLockClass::Textures);
	std::atomic<bool>     stop {false};
	std::atomic<uint32_t> worker_iters {0};
	std::thread           worker([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            (void)textures.ImageEpochInRegion(data.address, 4096u);
            worker_iters.fetch_add(1u, std::memory_order_relaxed);
        }
    });
	while (worker_iters.load(std::memory_order_relaxed) < 100u) {
		std::this_thread::yield();
	}
	bool       all_ok        = true;
	const auto free_start    = std::chrono::steady_clock::now();
	for (int iter = 0; iter < 20000; ++iter) {
		all_ok = all_ok && !textures.IsRegionGpuModified(neighbor_page, 4096u) &&
		         !textures.IsRegionGpuModified(neighbor_page, 4096u, true) &&
		         !textures.IsRegionGpuModified(lazy_neighbor, 4096u) &&
		         !textures.IsRegionGpuModified(lazy_neighbor, 4096u, true) &&
		         !textures.IsRegionRegistered(neighbor_page, 4096u) &&
		         !textures.HasGpuWrittenImages(neighbor_page, 4096u) &&
		         !textures.HasImageStartingAt(neighbor_page) &&
		         !textures.InvalidateMemory(neighbor_page, 4096u);
		textures.FlushLazyReadback(lazy_neighbor, 4096u);
	}
	const auto free_ns =
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - free_start).count();
	const auto free_contention = TrackingSpinLock::TakeContention(SpinLockClass::Textures);

	bool       locked_ok    = true;
	const auto locked_start = std::chrono::steady_clock::now();
	for (int iter = 0; iter < 20000; ++iter) {
		locked_ok = locked_ok && !textures.IsRegionGpuModified(data.address, 4096u);
	}
	const auto locked_ns =
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - locked_start).count();
	const auto locked_contention = TrackingSpinLock::TakeContention(SpinLockClass::Textures);

	stop.store(true, std::memory_order_relaxed);
	worker.join();
	std::printf("kyty_shim_texture_base_trim: ab lockfree_ns=%lld lockfree_waits=%llu locked_ns=%lld locked_waits=%llu\n",
	            static_cast<long long>(free_ns), static_cast<unsigned long long>(free_contention.waits),
	            static_cast<long long>(locked_ns), static_cast<unsigned long long>(locked_contention.waits));
	Check(all_ok && locked_ok,
	      "lock-free 4 KiB gate queries and locked registered queries return expected results under concurrent ImageEpochInRegion");
	Check(free_contention.waits == 0u,
	      "lock-free 4 KiB gate queries and FlushLazyReadback miss incur zero TextureCache::m_lock contention (waits=" +
	          std::to_string(free_contention.waits) + ")");

	Check(textures.MayHoldLazyReadbackPages(lazy_addr, 4096u),
	      "FlushLazyReadback on unrelated neighbor page leaves linear lazy image armed");
	Check(textures.InvalidateMemory(data.address, 4096u) &&
	          textures.GetImage(whole.id).IsCpuDirty(),
	      "InvalidateMemory on backed read-only image page returns true and marks image dirty");

	textures.MarkGpuWritten(whole.id);
	Check(textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          textures.IsRegionGpuModified(data.address, 4096u),
	      "MarkGpuWritten re-arms 4 KiB GPU-modified page counts on registered image");
	Check(textures.InvalidateMemory(data.address, 4096u) &&
	          !textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          !textures.IsRegionGpuModified(data.address, 4096u),
	      "fault invalidation clears GPU-modified 4 KiB page counts and IsRegionGpuModified on same page");

	textures.UnmapMemory(at, 0x100000u);
	const uint64_t leaf_base = at & ~uint64_t {0x3fffffu};
	const uint64_t leaf_span = 0x400000u;
	Check(!textures.MayHoldLazyReadbackPages(lazy_addr, 4096u) &&
	          !textures.MayHoldGpuModifiedImages(data.address, 4096u) &&
	          !textures.MayHoldGpuModifiedImages(lazy_addr, 4096u) &&
	          !textures.MayHoldRegisteredPages(leaf_base, leaf_span) &&
	          !textures.IsRegionRegistered(at, 0x100000u),
	      "unmapping disarms lazy readback, clears GPU-modified pages, and empties vacated 4 MiB registered leaf");
}

IR::DescriptorValue SmallTiledValue(uint64_t address) {
	IR::DescriptorValue value {.dword_count = 8u};
	constexpr uint32_t  extent = 63u;
	value.dwords[0]            = static_cast<uint32_t>(address >> 8u);
	value.dwords[1]            = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | ((extent & 3u) << 30u);
	value.dwords[2] = ((extent >> 2u) & 0xfffu) | (extent << 14u);
	value.dwords[3] = 0xfacu | (static_cast<uint32_t>(Prospero::TileMode::kStandard64KB) << 20u) |
	                  (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
	value.dwords[4] = 0u;
	value.dwords[5] = 0u;
	return value;
}

void BatchesUpdateImagesAndDefersHostBarriers(Fixture& fixture) {
	constexpr size_t   Count  = 8u;
	constexpr uint64_t Stride = 0x20000u;
	const auto         region = fixture.Region();
	auto&              textures = fixture.renderer.GetTextureCache();
	auto&              scheduler = fixture.renderer.GetCommandScheduler();
	auto&              executor  = fixture.renderer.GetRenderExecutor();

	std::array<uint64_t, Count> addrs {};
	std::array<ImageId, Count>  ids {};
	std::vector<uint16_t>       words(Stride / sizeof(uint16_t));
	for (size_t i = 0; i < Count; ++i) {
		addrs[i] = region + i * Stride;
		for (size_t w = 0; w < words.size(); ++w) {
			words[w] = static_cast<uint16_t>(0x1000u + i * 0x101u + w * 5u);
		}
		Libs::LibKernel::Memory::WriteBacking(addrs[i], words.data(), Stride);
		(void)fixture.renderer.InvalidateMemory(addrs[i], Stride);
		ids[i] = executor.ResolveTexture(Sampled(), SmallTiledValue(addrs[i])).image_id;
		Check(static_cast<bool>(ids[i]), "batched update test texture " + std::to_string(i) + " binds");
	}
	const uint64_t ref_addr = region + Count * Stride;
	for (size_t w = 0; w < words.size(); ++w) {
		words[w] = static_cast<uint16_t>(0x5500u + w * 5u);
	}
	Libs::LibKernel::Memory::WriteBacking(ref_addr, words.data(), Stride);
	(void)fixture.renderer.InvalidateMemory(ref_addr, Stride);
	const ImageId ref_id = executor.ResolveTexture(Sampled(), SmallTiledValue(ref_addr)).image_id;
	Check(static_cast<bool>(ref_id), "reference single-update texture binds");
	if (!ref_id) return;

	for (size_t i = 0; i < Count; ++i) {
		if (!ids[i]) return;
		textures.UpdateImage(ids[i]);
	}
	textures.UpdateImage(ref_id);

	for (size_t i = 0; i < Count; ++i) {
		for (size_t w = 0; w < words.size(); ++w) {
			words[w] = static_cast<uint16_t>(0x7000u + i * 0x101u + w * 11u);
		}
		Libs::LibKernel::Memory::WriteBacking(addrs[i], words.data(), Stride);
		(void)fixture.renderer.InvalidateMemory(addrs[i], Stride);
	}
	for (size_t w = 0; w < words.size(); ++w) {
		words[w] = static_cast<uint16_t>(0x7000u + 3u * 0x101u + w * 11u);
	}
	Libs::LibKernel::Memory::WriteBacking(ref_addr, words.data(), Stride);
	(void)fixture.renderer.InvalidateMemory(ref_addr, Stride);

	std::vector<ImageId> request(ids.begin(), ids.end());
	request.push_back(ids[0]);
	request.push_back(ids[3]);
	const uint64_t before_barriers = CommandRecorder::RecordedBarriers();
	textures.UpdateImages(request, true);
	const uint64_t batched_barriers = CommandRecorder::RecordedBarriers() - before_barriers;
	Check(batched_barriers > 0u && batched_barriers <= 6u,
	      "UpdateImages batches 8 dirty tiled images into <= 6 barriers (got " +
	          std::to_string(batched_barriers) + ")");

	textures.UpdateImage(ref_id);
	const auto ref_texels    = fixture.Read(ref_id, 0);
	const auto target_texels = fixture.Read(ids[3], 0);
	Check(!ref_texels.empty() && target_texels == ref_texels,
	      "UpdateImages uploads identical texels to single UpdateImage");
	for (size_t i = 0; i < Count; ++i) {
		Check(!textures.GetImage(ids[i]).IsCpuDirty(),
		      "UpdateImages clears CPU-dirty state for image " + std::to_string(i));
	}

	Buffer host_a(fixture.graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 64u);
	Buffer host_b(fixture.graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, 64u);
	auto&  cmd                 = scheduler.Current();
	const uint64_t before_host = CommandRecorder::RecordedBarriers();
	cmd.DeferHostReadBarrier(host_a.Handle(), vk::PipelineStageFlagBits::eTransfer,
	                         vk::AccessFlagBits::eTransferWrite);
	cmd.DeferHostReadBarrier(host_a.Handle(), vk::PipelineStageFlagBits::eComputeShader,
	                         vk::AccessFlagBits::eShaderWrite);
	cmd.DeferHostReadBarrier(host_b.Handle(), vk::PipelineStageFlagBits::eTransfer,
	                         vk::AccessFlagBits::eTransferWrite);
	Check(CommandRecorder::RecordedBarriers() == before_host,
	      "DeferHostReadBarrier does not emit immediate pipeline barriers");
	cmd.FlushDeferredHostReadBarriers();
	const uint64_t after_flush = CommandRecorder::RecordedBarriers();
	Check(after_flush == before_host + 1u,
	      "FlushDeferredHostReadBarriers emits exactly one coalesced barrier (got " +
	          std::to_string(after_flush - before_host) + ")");
	cmd.FlushDeferredHostReadBarriers();
	Check(CommandRecorder::RecordedBarriers() == after_flush,
	      "second FlushDeferredHostReadBarriers is a no-op");
	scheduler.Finish();
}

void StressLockFree4kGates(GraphicContext& graphics, uint64_t base, uint64_t bytes) {
	auto            stress_owner = std::make_unique<RenderContext>(graphics);
	auto&           stress       = *stress_owner;
	stress.InitializeGpu(nullptr);
	auto&           gpu       = stress.GetGpu();
	auto&           textures  = stress.GetTextureCache();
	auto&           scheduler = stress.GetCommandScheduler();
	auto            processor_owner = std::make_unique<CommandProcessor>(stress, 0);
	auto&           processor       = *processor_owner;

	const uint64_t at = (base + 0x3fffffu) & ~uint64_t {0x3fffffu};
	Check(at + 0x200000u <= base + bytes, "stress test 2 MiB span in one 4 MiB leaf fits guest mapping");
	std::vector<uint16_t> words(0x200000u / sizeof(uint16_t));
	for (size_t i = 0; i < words.size(); ++i) words[i] = static_cast<uint16_t>(0x3141u + i * 7u);
	Libs::LibKernel::Memory::WriteBacking(at, words.data(), 0x200000u);

	GuestRange     perm_data {};
	ImageId        perm_id {};
	uint64_t       neighbor_page = 0;
	uint64_t       lazy_base     = 0;
	constexpr uint64_t LazyBytes = 0x40000u;
	TextureCache::ImageDesc lazy_desc {};

	gpu.SendCommandSync([&] {
		stress.MapMemory(base, bytes);
		processor.Reset();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		(void)stress.InvalidateMemory(at, 0x200000u);
		const auto perm_binding = stress.GetRenderExecutor().ResolveTexture(Sampled(), Value(at, 0));
		perm_id                 = perm_binding.image_id;
		Check(static_cast<bool>(perm_id), "stress test binds permanent texture in shared 4 MiB leaf");
		if (perm_id) {
			perm_data     = textures.GetImage(perm_id).info.data;
			neighbor_page = (perm_data.End() + 4095u) & ~uint64_t {4095u};
			lazy_base     = ((neighbor_page + 0x10000u) + 0xffffu) & ~uint64_t {0xffffu};
			textures.MarkGpuWritten(perm_id);
		}
		lazy_desc.info.data.address      = lazy_base;
		lazy_desc.info.pixel_format      = vk::Format::eR8G8B8A8Unorm;
		lazy_desc.info.guest_format      = Prospero::BufferFormat::k8_8_8_8UNorm;
		lazy_desc.info.extent            = vk::Extent3D {256u, 256u, 1u};
		lazy_desc.info.pitch             = 256u;
		lazy_desc.info.resources.levels  = 1u;
		lazy_desc.info.UpdateSize();
		lazy_desc.type             = TextureCache::BindingType::Storage;
		lazy_desc.view_info.format = lazy_desc.info.pixel_format;
		lazy_desc.view_info.usage  = vk::ImageUsageFlagBits::eStorage;
	});

	if (perm_id && lazy_base + 200u * 4096u + LazyBytes + 4096u <= at + 0x200000u) {
		std::atomic<bool>     stress_stop {false};
		std::atomic<uint64_t> lazy_phase {0};
		std::atomic<uint64_t> active_lazy_addr {0};
		std::atomic<uint64_t> reader_iters {0};
		std::atomic<uint64_t> false_negatives {0};
		std::atomic<uint64_t> same_page_checks {0};
		std::atomic<uint64_t> same_page_false_negatives {0};
		std::thread           stress_reader([&] {
            while (!stress_stop.load(std::memory_order_relaxed)) {
                const bool ok = textures.IsRegionGpuModified(perm_data.address, 4096u) &&
                                textures.IsRegionGpuModified(perm_data.address, 4096u, true) &&
                                textures.IsRegionRegistered(perm_data.address, 4096u) &&
                                textures.HasGpuWrittenImages(perm_data.address, 4096u) &&
                                textures.HasImageStartingAt(perm_data.address) &&
                                textures.MayHoldGpuModifiedImages(perm_data.address, 4096u) &&
                                textures.MayHoldRegisteredPages(perm_data.address, 4096u);
                if (!ok) false_negatives.fetch_add(1u, std::memory_order_relaxed);
                const uint64_t p1 = lazy_phase.load(std::memory_order_acquire);
                if ((p1 & 1u) != 0u) {
                    const uint64_t addr    = active_lazy_addr.load(std::memory_order_relaxed);
                    const bool     ok_lazy = textures.IsRegionGpuModified(addr, 4096u) &&
                                         textures.IsRegionGpuModified(addr, 4096u, true) &&
                                         textures.IsRegionRegistered(addr, 4096u) &&
                                         textures.HasGpuWrittenImages(addr, 4096u) &&
                                         textures.MayHoldRegisteredPages(addr, 4096u) &&
                                         textures.MayHoldGpuModifiedImages(addr, 4096u) &&
                                         textures.MayHoldLazyReadbackPages(addr, 4096u);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    const uint64_t p2 = lazy_phase.load(std::memory_order_acquire);
                    if (p1 == p2) {
                        same_page_checks.fetch_add(1u, std::memory_order_relaxed);
                        if (!ok_lazy) same_page_false_negatives.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                textures.FlushLazyReadback(neighbor_page, 4096u);
                reader_iters.fetch_add(1u, std::memory_order_relaxed);
            }
        });

		for (int iter = 0; iter < 200; ++iter) {
			const uint64_t iter_addr       = lazy_base + static_cast<uint64_t>(iter) * 4096u;
			lazy_desc.info.data.address    = iter_addr;
			bool armed                     = false;
			gpu.SendCommandSync([&] {
				const auto sib_id = textures.FindImage(lazy_desc);
				if (sib_id) {
					(void)textures.FindTexture(sib_id, lazy_desc);
					textures.MarkGpuWritten(sib_id);
					armed = textures.GetImage(sib_id).readback_begin != 0u;
				}
			});
			Check(armed, "stress worker binds, arms lazy readback, and marks sibling image GPU-written");
			const uint64_t odd           = static_cast<uint64_t>(iter) * 2u + 1u;
			const uint64_t before_checks = same_page_checks.load(std::memory_order_relaxed);
			active_lazy_addr.store(iter_addr, std::memory_order_relaxed);
			lazy_phase.store(odd, std::memory_order_release);
			while (same_page_checks.load(std::memory_order_relaxed) == before_checks) {
				std::this_thread::yield();
			}
			lazy_phase.store(odd + 1u, std::memory_order_seq_cst);
			if ((iter & 1) == 1) {
				textures.FlushLazyReadback(iter_addr, 4096u);
				Check(!textures.MayHoldLazyReadbackPages(iter_addr, 4096u),
				      "FlushLazyReadback on same page disarms lazy readback gates");
			}
			gpu.SendCommandSync([&] {
				(void)textures.InvalidateMemory(iter_addr, 4096u);
				textures.UnmapMemory(iter_addr, LazyBytes);
				if ((iter & 31) == 31) {
					scheduler.Finish();
					scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
				}
			});
		}

		stress_stop.store(true, std::memory_order_relaxed);
		stress_reader.join();
		std::printf("kyty_shim_texture_base_trim: stress_iters=200 reader_iters=%llu false_negatives=%llu "
		            "same_page_checks=%llu same_page_false_negatives=%llu\n",
		            static_cast<unsigned long long>(reader_iters.load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(false_negatives.load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(same_page_checks.load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(same_page_false_negatives.load(std::memory_order_relaxed)));
		Check(reader_iters.load(std::memory_order_relaxed) > 0u &&
		          false_negatives.load(std::memory_order_relaxed) == 0u &&
		          same_page_checks.load(std::memory_order_relaxed) >= 200u &&
		          same_page_false_negatives.load(std::memory_order_relaxed) == 0u,
		      "concurrent registration, GPU-write, invalidation, and lazy-readback transitions cause zero false negatives");
	} else {
		Check(false, "stress test sibling layout fits shared 4 MiB leaf");
	}

	gpu.SendCommandSync([&] {
		if (scheduler.Active()) scheduler.Finish();
		stress.UnmapMemory(base, bytes);
	});
	gpu.WaitForIdle();
	stress.ShutdownGpu();
}

void AllowsEqualAddressIncompatibleMipOverlap(Fixture& fixture) {
	const uint64_t region = fixture.Region();
	fixture.Write(region, 0x3579u);
	const uint64_t at = (region + 0xffffu) & ~uint64_t {0xffffu};
	auto&          textures = fixture.renderer.GetTextureCache();

	TextureCache::ImageDesc cached_desc {};
	cached_desc.info.data.address     = at;
	cached_desc.info.type             = Prospero::ImageType::kColor2D;
	cached_desc.info.tile_mode        = Prospero::TileMode::kStandard4KB;
	cached_desc.info.guest_format     = Prospero::BufferFormat::kBc1UNorm;
	cached_desc.info.pixel_format     = vk::Format::eBc1RgbaUnormBlock;
	cached_desc.info.extent           = vk::Extent3D {64u, 64u, 1u};
	cached_desc.info.pitch            = 64u;
	cached_desc.info.resources.levels = 6u;
	cached_desc.info.resources.layers = 1u;
	cached_desc.info.UpdateSize();
	cached_desc.type                  = TextureCache::BindingType::Texture;
	cached_desc.view_info.format      = cached_desc.info.pixel_format;
	cached_desc.view_info.level_count = 6u;
	const auto cached_id              = textures.FindImage(cached_desc);
	Check(static_cast<bool>(cached_id), "initial 64x64 6-mip BC1 image registers");
	if (!cached_id) return;

	TextureCache::ImageDesc overlap_desc = cached_desc;
	overlap_desc.info.data.size          = 0u;
	overlap_desc.info.extent             = vk::Extent3D {64u, 65u, 1u};
	overlap_desc.info.resources.levels   = 4u;
	overlap_desc.info.UpdateSize();
	overlap_desc.view_info.level_count   = 4u;
	Check(overlap_desc.info.BlockExtent() == cached_desc.info.BlockExtent() &&
	          overlap_desc.info.data.size > cached_desc.info.data.size,
	      "equal-address 64x65 4-mip BC1 shares BlockExtent with larger backing size than 64x64 6-mip");

	const auto overlap_id = textures.FindImage(overlap_desc);
	Check(static_cast<bool>(overlap_id) && overlap_id != cached_id &&
	          textures.GetImage(overlap_id).info.extent == overlap_desc.info.extent &&
	          textures.GetImage(overlap_id).info.resources.levels == 4u,
	      "equal-address incompatible mip-layout overlap allocates replacement without aborting");
}

void LockFreeInvalidationAndMetaChecks(Fixture& fixture) {
	const uint64_t region = fixture.Region();
	const uint64_t at     = (region + 0xffffu) & ~uint64_t {0xffffu};
	auto&          textures = fixture.renderer.GetTextureCache();

	TextureCache::ImageDesc desc {};
	desc.info.data.address     = at;
	desc.info.type             = Prospero::ImageType::kColor2D;
	desc.info.tile_mode        = Prospero::TileMode::kLinear;
	desc.info.guest_format     = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.pixel_format     = vk::Format::eR8G8B8A8Unorm;
	desc.info.extent           = vk::Extent3D {64u, 64u, 1u};
	desc.info.pitch            = 64u;
	desc.info.resources.levels = 1u;
	desc.info.resources.layers = 1u;
	desc.info.UpdateSize();
	desc.type                  = TextureCache::BindingType::Texture;
	desc.view_info.format      = desc.info.pixel_format;
	desc.view_info.usage       = vk::ImageUsageFlagBits::eSampled;

	const auto id = textures.FindImage(desc);
	Check(static_cast<bool>(id), "LockFreeInvalidationAndMetaChecks creates test image");
	if (!id) return;
	(void)textures.FindTexture(id, desc);
	Check(!textures.IsRegionGpuModified(at, desc.info.data.size) &&
	          textures.TryIsRegionGpuModified(at, desc.info.data.size) == std::optional<bool> {false},
	      "clean registered image reports not GPU-modified through lock-free gate");
	textures.MarkGpuWritten(id);
	Check(textures.IsRegionGpuModified(at, desc.info.data.size) &&
	          textures.TryIsRegionGpuModified(at, desc.info.data.size) == std::optional<bool> {true},
	      "GPU-written image reports GPU-modified");
	textures.InvalidateMemoryFromGPU(at + 4096u, 4096u);
	Check(textures.IsRegionGpuModified(at, desc.info.data.size),
	      "InvalidateMemoryFromGPU on non-base offset preserves GPU-modified image");
	textures.InvalidateMemoryFromGPU(at, desc.info.data.size);
	Check(!textures.IsRegionGpuModified(at, desc.info.data.size) &&
	          textures.TryIsRegionGpuModified(at, desc.info.data.size) == std::optional<bool> {false} &&
	          textures.GetImage(id).IsBufferModified(),
	      "InvalidateMemoryFromGPU at exact image base clears GPU-modified and marks buffer-modified");
	Check(!textures.IsMeta(at) && !textures.CoversMeta(at, 4096u) && !textures.IsMetaCleared(at, 0u, 1u) &&
	          !textures.ClearMeta({at, 4096u}),
	      "surface meta fast paths return false outside metadata bounds");
	Check(textures.FindImageFromRange(at, desc.info.data.size, false) == id &&
	          !textures.FindImageFromRange(at + desc.info.data.size + 65536u, 4096u, false),
	      "FindImageFromRange finds exact image and skips unregistered pages");
}

void PerMipBufferModifiedDiscardAndPartialRefresh(Fixture& fixture) {
	const auto at = fixture.Region();
	auto&      textures  = fixture.renderer.GetTextureCache();
	auto&      buffers   = fixture.renderer.GetBufferCache();
	auto&      scheduler = fixture.renderer.GetCommandScheduler();

	TextureCache::ImageDesc base_desc {};
	base_desc.info.data.address     = at;
	base_desc.info.type             = Prospero::ImageType::kColor2D;
	base_desc.info.tile_mode        = Prospero::TileMode::kLinear;
	base_desc.info.guest_format     = Prospero::BufferFormat::k8_8_8_8UNorm;
	base_desc.info.pixel_format     = vk::Format::eR8G8B8A8Unorm;
	base_desc.info.extent           = vk::Extent3D {64u, 64u, 1u};
	base_desc.info.pitch            = 64u;
	base_desc.info.resources.levels = 4u;
	base_desc.info.resources.layers = 1u;
	base_desc.info.UpdateSize();
	base_desc.type                  = TextureCache::BindingType::Texture;
	base_desc.view_info.format      = base_desc.info.pixel_format;
	base_desc.view_info.usage       = vk::ImageUsageFlagBits::eSampled;
	base_desc.view_info.base_level  = 0u;
	base_desc.view_info.level_count = 4u;

	const std::vector<uint32_t> init_words(static_cast<size_t>(base_desc.info.data.size / 4u), 0x11223344u);
	Libs::LibKernel::Memory::WriteBacking(at, init_words.data(), base_desc.info.data.size);
	(void)fixture.renderer.InvalidateMemory(at, base_desc.info.data.size);

	const auto id = textures.FindImage(base_desc);
	Check(static_cast<bool>(id), "per-mip discard 4-mip image created");
	if (!id) return;
	(void)textures.FindTexture(id, base_desc, false);
	auto& image = textures.GetImage(id);

	IR::ProvenImageOverwrite overwrite {};
	overwrite.dmask = 0xfu;
	IR::ComputeOverwriteDispatch dispatch {};
	dispatch.threads = {8u, 8u, 1u};
	TextureCache::ImageDesc storage_desc = base_desc;
	storage_desc.type                    = TextureCache::BindingType::Storage;
	storage_desc.view_info.usage         = vk::ImageUsageFlagBits::eStorage;
	storage_desc.view_info.level_count   = 1u;
	for (uint32_t mip = 0; mip < 4u; ++mip) {
		storage_desc.view_info.base_level = mip;
		const uint32_t mip_w              = 64u >> mip;
		dispatch.groups                   = {(mip_w + 7u) / 8u, (mip_w + 7u) / 8u, 1u};
		Check(RenderExecutor::CanDiscardStorageImage(image, storage_desc, overwrite, dispatch),
		      "CanDiscardStorageImage accepts full-coverage single mip " + std::to_string(mip));
		if (mip_w > 8u) {
			auto under = dispatch;
			under.groups[0] -= 1u;
			Check(!RenderExecutor::CanDiscardStorageImage(image, storage_desc, overwrite, under),
			      "CanDiscardStorageImage rejects under-covered mip " + std::to_string(mip));
		}
	}
	TextureCache::ImageDesc multi_storage = storage_desc;
	multi_storage.view_info.base_level    = 0u;
	multi_storage.view_info.level_count   = 2u;
	dispatch.groups                       = {8u, 8u, 1u};
	Check(!RenderExecutor::CanDiscardStorageImage(image, multi_storage, overwrite, dispatch),
	      "CanDiscardStorageImage rejects multi-level storage views");

	textures.InvalidateMemoryFromGPU(at, image.info.data.size);
	Check(image.IsBufferModified() && image.BufferModifiedMips() == 0xfu && !image.IsPartialBufferModified(),
	      "InvalidateMemoryFromGPU marks all 4 mips buffer-modified");
	const auto uploads_before = image.uploads;
	for (uint32_t mip = 0; mip < 4u; ++mip) {
		storage_desc.view_info.base_level = mip;
		(void)textures.FindTexture(id, storage_desc, true);
		Check(image.uploads == uploads_before,
		      "per-mip storage discard skips upload on mip " + std::to_string(mip));
		Check(!image.IsMipRangeBufferModified(mip, 1u),
		      "per-mip storage discard clears dirty bit on mip " + std::to_string(mip));
		Check(image.IsPartialBufferModified() == (mip < 3u),
		      "partial buffer-modified state matches remaining dirty mips on mip " + std::to_string(mip));
		TextureCache::ImageDesc read_mip = base_desc;
		read_mip.view_info.base_level    = mip;
		read_mip.view_info.level_count   = 1u;
		(void)textures.FindTexture(id, read_mip, false);
		Check(image.uploads == uploads_before,
		      "single-mip sampled read of clean mip skips upload on mip " + std::to_string(mip));
	}
	Check(!image.IsBufferModified() && image.BufferModifiedMips() == 0u,
	      "discarding all 4 mips clears BufferModified completely");
	(void)textures.FindTexture(id, base_desc, false);
	Check(image.uploads == uploads_before, "full-chain sampled read after 4-mip pyramid discard does zero uploads");

	const std::vector<uint32_t> fill_words(static_cast<size_t>(image.info.data.size / 4u), 0x55667788u);
	Libs::LibKernel::Memory::WriteBacking(at, fill_words.data(), image.info.data.size);
	buffers.InvalidateMemory(at, image.info.data.size);
	textures.InvalidateMemoryFromGPU(at, image.info.data.size);
	Check(image.IsBufferModified() && image.BufferModifiedMips() == 0xfu,
	      "InvalidateMemoryFromGPU marks all 4 mips buffer-modified before partial refresh test");
	storage_desc.view_info.base_level = 0u;
	(void)textures.FindTexture(id, storage_desc, true);
	Check(image.IsPartialBufferModified() && image.BufferModifiedMips() == 0xeu,
	      "discarding mip 0 leaves mips 1..3 dirty");

	const vk::ImageSubresourceRange mip0_range {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
	const vk::ClearColorValue       mip0_color {std::array<float, 4> {
        static_cast<float>(0xdd) / 255.0f, static_cast<float>(0xcc) / 255.0f,
        static_cast<float>(0xbb) / 255.0f, static_cast<float>(0xaa) / 255.0f}};
	auto& command = scheduler.Current();
	command.EndRendering();
	image.Transit(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite,
	              ImageSubresourceRange {0u, 1u, 0u, 1u}, command.Handle());
	command.Handle().clearColorImage(image.backing.image, image.TransferDstLayout(), &mip0_color, 1u, &mip0_range);

	(void)textures.FindTexture(id, base_desc, false);
	Check(!image.IsBufferModified() && image.BufferModifiedMips() == 0u,
	      "full-chain read flushes remaining dirty mips 1..3 and clears BufferModified");
	const auto mip0_bytes = fixture.Read(id, 0u);
	const auto mip1_bytes = fixture.Read(id, 1u);
	uint32_t   mip0_word  = 0;
	uint32_t   mip1_word  = 0;
	std::memcpy(&mip0_word, mip0_bytes.data(), sizeof(mip0_word));
	std::memcpy(&mip1_word, mip1_bytes.data(), sizeof(mip1_word));
	Check(mip0_word == 0xaabbccddu, "partial refresh preserves GPU-written mip 0 texels");
	Check(mip1_word == 0x55667788u, "partial refresh uploads buffer-modified mip 1 texels");
}

int Replay() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	const char* setting = std::getenv("KYTY_TEXTURE_BASE_TRIM");
	const bool  enabled = setting == nullptr || std::string_view(setting) != "0";
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	void*              guest = nullptr;
	constexpr uint64_t bytes = 0x2400000u;
	if (sceKernelMapFlexibleMemory(&guest, bytes, 3, 0) != 0 || guest == nullptr) {
		Check(false, "map backing for the textures");
		return 1;
	}
	const auto mapped = reinterpret_cast<uint64_t>(guest);
	if (ClassifyGuestMapping(mapped, bytes) == GuestMappingSpace::CpuOnly) {
		(void)sceKernelMunmap(mapped, bytes);
		std::fprintf(stderr, "%s: guest allocation at %p lies outside the GPU address ranges\n", g_name, guest);
		return 77;
	}
	const auto base = (mapped + 0xffffu) & ~uint64_t {0xffffu};
	{
		auto fixture = std::make_unique<Fixture>(gpu.graphics, base, bytes - (base - mapped));
		Trims(*fixture, enabled);
		SelectsDistinctMipLevelWithBaseAndMinLod(*fixture, enabled);
		TracksGpuModifiedImagePages(*fixture);
		LockFree4kGates(*fixture);
		BatchesUpdateImagesAndDefersHostBarriers(*fixture);
		AllowsEqualAddressIncompatibleMipOverlap(*fixture);
		LockFreeInvalidationAndMetaChecks(*fixture);
		PerMipBufferModifiedDiscardAndPartialRefresh(*fixture);
		if (enabled) {
			ReusesCoarserCut(*fixture);
			CutsAtTheNearestMatchingLevel(*fixture);
			KeepsWholeUnderGpuWrites(*fixture);
			ReuseSearchUsesHalfOpenBoundaries(*fixture);
		}
	}
	StressLockFree4kGates(gpu.graphics, base, bytes - (base - mapped));
	Check(sceKernelMunmap(mapped, bytes) == 0, "unmap test backing");
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}

}

extern "C" int RunKytyTextureBaseTrimTest(int, char**) {
	return Replay();
}
