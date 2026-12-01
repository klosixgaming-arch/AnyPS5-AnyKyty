#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/indirectWriteTables.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace Libs::Graphics {

struct BufferCacheTestAccess {
	static vk::BufferCopy Copy(BufferCache& cache, uint64_t address, uint64_t size, uint64_t staging_offset = 0) {
		return {cache.m_storage->Offset(address), staging_offset, size};
	}

	static std::array<uint64_t, 3> Count(BufferCache& cache, uint64_t address, uint64_t size,
	                                     uint64_t decoded_load_bytes, std::span<const vk::BufferCopy> primary,
	                                     std::span<const vk::BufferCopy> followers) {
		BufferCache::ReadbackCopyBytes bytes;
		cache.AccumulateReadbackCopies(bytes, address, size, decoded_load_bytes, primary, false);
		cache.AccumulateReadbackCopies(bytes, address, size, decoded_load_bytes, followers, true);
		return {bytes.requested, bytes.read_ahead, bytes.followers};
	}
};

}

namespace {

using namespace Libs::Graphics;

constexpr uint64_t Page = TRACKER_PAGE_SIZE;
constexpr uint64_t Block = 0x10000;
constexpr uint64_t GuestBytes = 3 * Block;
constexpr int CpuReadWrite = 0x03;
constexpr uint32_t GameValue = 0x600dcafe;

uint64_t BlockAt(uint64_t address, uint32_t index) {
	return (address + Block - 1) / Block * Block + uint64_t {index} * Block;
}

const char* CheckReadbackCopyAttribution(BufferCache& buffers, uint64_t block) {
	const auto fault = block + Page - 4;
	const std::array<vk::BufferCopy, 3> primary {{
	    BufferCacheTestAccess::Copy(buffers, block + Page - 64, 64),
	    BufferCacheTestAccess::Copy(buffers, block + Page, 64),
	    BufferCacheTestAccess::Copy(buffers, block + 2 * Page, 17),
	}};
	const std::array<vk::BufferCopy, 1> followers {{
	    BufferCacheTestAccess::Copy(buffers, block + 3 * Page, 31),
	}};
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 8, primary, followers) !=
	    std::array<uint64_t, 3> {128, 17, 31}) {
		return "a cross-page decoded load did not count both pages as requested";
	}
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 0, primary, followers) !=
	    std::array<uint64_t, 3> {64, 81, 31}) {
		return "a page without a decoded load width did not count adjacent pages as read-ahead";
	}
	const std::array<vk::BufferCopy, 2> unaligned {{
	    BufferCacheTestAccess::Copy(buffers, block + 4 * Page, 7),
	    BufferCacheTestAccess::Copy(buffers, block + 4 * Page + 64, 7, 64),
	}};
	if (BufferCacheTestAccess::Count(buffers, block + 4 * Page, 7, 0, unaligned, {}) !=
	    std::array<uint64_t, 3> {14, 0, 0}) {
		return "unaligned copies counted staging padding instead of payload bytes";
	}
	if (BufferCacheTestAccess::Count(buffers, fault, 1, 8, {}, {}) !=
	    std::array<uint64_t, 3> {0, 0, 0}) {
		return "a request without a new copy counted transferred bytes";
	}
	return nullptr;
}

const char* CheckGpuPageLeftByWriteAround(BufferCache& buffers, uint64_t block) {
	const auto page = block + 3 * Page;
	(void)buffers.ObtainRange(page, sizeof(GameValue), true);
	if (!buffers.IsRegionGpuModified(page, Page)) {
		return "a written buffer range did not make its page GPU-dirty";
	}
	if (!buffers.WriteAroundGpuWrites(page, &GameValue, sizeof(GameValue))) {
		return "the game write was not served around the GPU write";
	}
	uint32_t memory = 0;
	if (!Libs::LibKernel::Memory::TryReadBacking(page, &memory, sizeof(memory)) || memory != GameValue) {
		return "the game write did not reach the guest memory";
	}
	if (buffers.IsRegionGpuModified(page, Page)) {
		return "a page without GPU bytes stayed GPU-dirty after WriteAroundGpuWrites";
	}
	return nullptr;
}

const char* CheckMarkAheadWaitsForIndirectWrites(RenderContext& renderer, BufferCache& buffers, uint64_t block) {
	(void)buffers.ObtainRange(block, Block, false, false);
	buffers.InvalidateFaultedPage(block + Page);
	auto& tables = renderer.GetIndirectWriteTables();
	tables.NotePendingWrites();
	buffers.InvalidateFaultedPage(block + 2 * Page);
	const bool marked_ahead = buffers.IsRegionCpuDirty(block + 3 * Page, Page);
	buffers.NoteGpuWrites(block + 3 * Page, Page);
	const bool noted = buffers.IsRegionGpuModified(block + 3 * Page, Page);
	if (tables.TakePendingWrites()) {
		buffers.EndIndirectWrites();
	}
	if (marked_ahead) {
		return "a write fault marked pages ahead while indirect GPU writes were pending";
	}
	if (!noted) {
		return "an indirect GPU write noted after a write fault was ignored";
	}
	const std::array<uint8_t, Page> zero {};
	if (!buffers.WriteAroundGpuWrites(block + 3 * Page, zero.data(), zero.size()) ||
	    buffers.IsRegionGpuModified(block + 3 * Page, Page)) {
		return "the indirect GPU write could not be cleared again";
	}
	return nullptr;
}

const char* CheckMarkAheadStillMarks(BufferCache& buffers, uint64_t block) {
	buffers.InvalidateFaultedPage(block + Page);
	buffers.InvalidateFaultedPage(block + 2 * Page);
	if (!buffers.IsRegionCpuDirty(block + 3 * Page, Page) || !buffers.IsRegionCpuDirty(block + Block - Page, Page)) {
		return "a write fault after a CPU-dirty page no longer marked the rest of its block";
	}
	return nullptr;
}

const char* CheckSubPageGpuLinesClearAfterPartialClean(BufferCache& buffers, uint64_t page) {
	(void)buffers.ObtainRange(page, 64, true);
	(void)buffers.ObtainRange(page + 256, 64, true);
	if (buffers.NoGpuBytesNow(page, 64) || buffers.NoGpuBytesNow(page + 256, 64)) {
		return "written sub-page GPU ranges did not mark their GPU line bits";
	}
	std::array<uint8_t, 64> payload {};
	payload.fill(0x5au);
	if (!buffers.WriteAroundGpuWrites(page, payload.data(), payload.size())) {
		return "WriteAroundGpuWrites refused the first sub-page range";
	}
	if (!buffers.IsRegionGpuModified(page, Page)) {
		return "clearing one sub-page range dropped page-level GPU dirty state early";
	}
	if (!buffers.NoGpuBytesNow(page, 64)) {
		return "cleaned sub-page GPU line bits remained dirty on a partially dirty page";
	}
	if (buffers.NoGpuBytesNow(page + 256, 64)) {
		return "cleaning one sub-page range cleared an untouched dirty sub-range on the same page";
	}
	if (!buffers.WriteAroundGpuWrites(page + 256, payload.data(), payload.size())) {
		return "WriteAroundGpuWrites refused the remaining sub-page range";
	}
	if (!buffers.NoGpuBytesNow(page + 256, 64) || buffers.IsRegionGpuModified(page, Page)) {
		return "cleaning the final sub-page range left the page GPU-dirty";
	}
	return nullptr;
}

const char* CheckGpuModifiedImagePages(RenderContext& renderer, uint64_t block) {
	struct GpuResourcesGuard {
		explicit GpuResourcesGuard(RenderContext& context) noexcept {
			Libs::LibKernel::Memory::InstallGpuResources(&context);
		}
		~GpuResourcesGuard() { Libs::LibKernel::Memory::InstallGpuResources(nullptr); }
	} guard(renderer);

	const uint64_t img_addr = block + 2 * Page;
	const uint64_t neighbor =
	    ((img_addr + Page) >> 20) == (img_addr >> 20) ? (img_addr + Page) : (img_addr - Page);

	TextureCache::ImageDesc desc {};
	desc.type                 = TextureCache::BindingType::RenderTarget;
	desc.info.data            = {img_addr, 0};
	desc.info.pixel_format    = vk::Format::eR16G16B16A16Uint;
	desc.info.guest_format    = Prospero::BufferFormat::k16_16_16_16UInt;
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = vk::Extent3D {32, 16, 1};
	desc.info.pitch           = 32;
	desc.info.resources       = {1, 1};
	desc.info.bytes_per_block = 8;
	desc.info.samples         = 1;
	desc.info.tile_mode       = Prospero::TileMode::kLinear;
	desc.info.UpdateSize();
	desc.view_info.format      = vk::Format::eR16G16B16A16Uint;
	desc.view_info.type        = vk::ImageViewType::e2D;
	desc.view_info.aspect      = vk::ImageAspectFlagBits::eColor;
	desc.view_info.level_count = 1;
	desc.view_info.layer_count = 1;
	desc.view_info.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	if (desc.info.data.size != Page) {
		return "unexpected size for single-page test image";
	}

	auto&      textures = renderer.GetTextureCache();
	const auto id       = textures.FindImage(desc);
	if (!id) {
		return "could not register single-page test image";
	}
	if (!textures.MayHoldImages(img_addr, Page) || !textures.MayHoldImages(neighbor, Page)) {
		return "MayHoldImages did not cover the registered image and its 1 MiB neighbor";
	}
	if (textures.MayHoldGpuModifiedImages(img_addr, Page) ||
	    textures.MayHoldGpuModifiedImages(neighbor, Page)) {
		return "a clean registered image blocked MayHoldGpuModifiedImages";
	}
	if (Libs::LibKernel::Memory::FindAheadAroundBackingPage(img_addr) == nullptr ||
	    Libs::LibKernel::Memory::FindAheadAroundBackingPage(neighbor) == nullptr) {
		return "a clean registered image blocked FindAheadAroundBackingPage";
	}
	textures.MarkGpuWritten(id);
	if (!textures.MayHoldGpuModifiedImages(img_addr, Page) ||
	    Libs::LibKernel::Memory::FindAheadAroundBackingPage(img_addr) != nullptr) {
		return "a GPU-modified image page was not refused by ahead-around reads";
	}
	if (textures.MayHoldGpuModifiedImages(neighbor, Page) ||
	    Libs::LibKernel::Memory::FindAheadAroundBackingPage(neighbor) == nullptr) {
		return "a GPU-modified image blocked an adjacent clean 4 KiB page in the same 1 MiB bucket";
	}
	textures.InvalidateMemoryFromGPU(img_addr, Page);
	if (textures.MayHoldGpuModifiedImages(img_addr, Page) ||
	    Libs::LibKernel::Memory::FindAheadAroundBackingPage(img_addr) == nullptr) {
		return "clearing GPU-modified image state did not restore ahead-around backing lookups";
	}
	return nullptr;
}

int Report(const char* failure) {
	if (failure == nullptr) {
		return 0;
	}
	std::fprintf(stderr, "kyty_shim_buffer_cache_pages: FAILED: %s\n", failure);
	return 1;
}

int CheckBufferCachePages(Libs::Graphics::GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	const auto first = BlockAt(address, 0);
	(void)buffers.ObtainRange(first, Block, false, false);
	int failures = Report(buffers.IsRegionCpuDirty(first, Block) ? "a buffer read did not leave its pages clean" : nullptr);
	if (failures == 0) {
		failures += Report(CheckReadbackCopyAttribution(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckGpuPageLeftByWriteAround(buffers, first));
	}
	if (failures == 0) {
		failures += Report(CheckMarkAheadWaitsForIndirectWrites(renderer, buffers, BlockAt(address, 1)));
		failures += Report(CheckMarkAheadStillMarks(buffers, first));
	}
	if (failures == 0) {
		const auto third = BlockAt(address, 2);
		failures += Report(CheckSubPageGpuLinesClearAfterPartialClean(buffers, third));
		failures += Report(CheckGpuModifiedImagePages(renderer, third));
	}
	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	(void)buffers.DropFreedRange(address, GuestBytes);
	return failures;
}


}

extern "C" int RunKytyBufferCachePagesTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_buffer_cache_pages: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	constexpr uint64_t Mapped = GuestBytes + Block;
	if (sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto failures = CheckBufferCachePages(gpu.graphics, BlockAt(address, 0));
	if (sceKernelMunmap(address, Mapped) != 0) {
		std::fputs("kyty_shim_buffer_cache_pages: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_buffer_cache_pages: ok");
	return 0;
}
