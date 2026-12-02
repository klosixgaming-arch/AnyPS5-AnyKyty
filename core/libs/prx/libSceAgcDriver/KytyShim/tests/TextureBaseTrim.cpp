#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/guestMappingSpace.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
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

IR::DescriptorValue Value(uint64_t address, uint32_t base_level) {
	IR::DescriptorValue value {.dword_count = 8u};
	const auto          extent = Size - 1u;
	value.dwords[0]            = static_cast<uint32_t>(address >> 8u);
	value.dwords[1]            = static_cast<uint32_t>((address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) | ((extent & 3u) << 30u);
	value.dwords[2] = ((extent >> 2u) & 0xfffu) | (extent << 14u);
	value.dwords[3] = 0xfacu | (base_level << 12u) | (LastLevel << 16u) |
	                  (static_cast<uint32_t>(Prospero::TileMode::kStandard64KB) << 20u) |
	                  (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
	value.dwords[4] = 0u;
	value.dwords[5] = LastLevel << 4u;
	return value;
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

	TextureBinding Resolve(uint64_t at, uint32_t base_level) {
		const auto value = Value(at, base_level);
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
	Check(Libs::LibKernel::Memory::FindAheadAroundBackingPage(data.address) == nullptr &&
	          Libs::LibKernel::Memory::FindAheadAroundBackingPage(neighbor_page) != nullptr,
	      "ahead reads skip only the GPU-modified image pages within the 1 MiB bucket");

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
	textures.UnmapMemory(at, 0x100000u);
	Check(!textures.MayHoldGpuModifiedImages(data.address, 4096u),
	      "unmapping frees the image and clears its 4 KiB GPU-modified page counts");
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
	constexpr uint64_t bytes = 0x1000000u;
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
		Fixture fixture(gpu.graphics, base, bytes - (base - mapped));
		Trims(fixture, enabled);
		TracksGpuModifiedImagePages(fixture);
		if (enabled) {
			ReusesCoarserCut(fixture);
			CutsAtTheNearestMatchingLevel(fixture);
			KeepsWholeUnderGpuWrites(fixture);
		}
	}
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
