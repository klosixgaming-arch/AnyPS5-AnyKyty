#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "kernel/memory.h"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct BufferCacheTestAccess {
	static void DiscardGpuWrites(BufferCache& cache, uint64_t address, uint64_t size) {
		cache.DiscardGpuWrites(address, size);
	}
};

struct TextureCacheTestAccess {
	static ImageId Create(TextureCache& cache, const ImageInfo& info) {
		Common::ScopedLock lock {cache.m_lock};
		return cache.InsertImage(info);
	}

	static void ClearLayers(TextureCache& cache, CommandBuffer& command, ImageId image,
	                        uint32_t first, uint32_t count, uint32_t value) {
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, first, count};
		const vk::ClearValue clear {.color = {.uint32 = {std::array<uint32_t, 4> {value, 0, 0, 0}}}};
		cache.ClearImage(command, image, vk::Format::eR32Uint, range, clear);
	}

	static void ClearDepthLayer(TextureCache& cache, CommandBuffer& command, ImageId image,
	                            uint32_t layer, float depth, bool preserve) {
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eDepth, 0, 1, layer, 1};
		const TextureCache::ClearLayers run {layer, 1, {.depthStencil = {depth, 0}}};
		Common::ScopedLock lock {cache.m_lock};
		cache.ClearImageLayers(command, image, vk::Format::eD32Sfloat, range, {&run, 1}, preserve);
	}

	static bool QueueDownload(TextureCache& cache, ImageId image) {
		Common::ScopedLock lock {cache.m_lock};
		return cache.DownloadImageMemory(image);
	}

	static void Copy(TextureCache& cache, ImageId destination, ImageId source) {
		Common::ScopedLock lock {cache.m_lock};
		cache.CopyImage(destination, source);
	}

	static void Upload(TextureCache& cache, ImageId image, Buffer& source, uint64_t offset) {
		Common::ScopedLock lock {cache.m_lock};
		cache.UploadImage(cache.m_slot_images[image], source, offset);
	}

	static void Download(TextureCache& cache, ImageId image, Buffer& destination, uint64_t offset,
	                     uint64_t size) {
		Common::ScopedLock lock {cache.m_lock};
		cache.DownloadImage(cache.m_slot_images[image], destination, offset, size, 1);
	}

	static void CommitGpuWrite(TextureCache& cache, ImageId image) {
		Common::ScopedLock lock {cache.m_lock};
		cache.CommitGpuWrite(cache.m_slot_images[image]);
	}

	static bool Watched(TextureCache& cache, uint64_t address) {
		return cache.m_page_manager.IsWatched(address);
	}

	static std::array<bool, 2> ApplyPendingClears(TextureCache& cache, const ImageInfo& info) {
		Common::ScopedLock         lock {cache.m_lock};
		TextureCache::MetaDataInfo meta {};
		cache.ApplyPendingMetaClears(info, meta);
		return {meta.clear_mask.test(0), meta.clear_mask.test(1)};
	}
};

}

namespace {

using namespace Libs::Graphics;

constexpr uint64_t GuestBytes = 0x20000;
constexpr int CpuReadWrite = 0x03;
constexpr int GpuReadWrite = 0x30;
constexpr int MapFixed = 0x10;
constexpr uint32_t ImageWords = 64;
constexpr uint32_t CopyWord = 9;
constexpr uint32_t FillWord = 21;
constexpr uint32_t WriteWords = 4;
constexpr uint32_t ImageValue = 0x19283746;
constexpr uint32_t CopyValue = 0xdecafbad;
constexpr uint32_t FillValue = 0x1234fedc;
constexpr uint32_t CpuValue = 0x5aa5c33c;
constexpr uint64_t MultisampleGuestBytes = 0x100000;
constexpr uint64_t MultisampleAlignment = 0x10000;

constexpr uint64_t DepthGuestBytes = 0x180000;
constexpr uint64_t StencilGuestBytes = 0x18000;

const char* CheckSampledBcNeighbors(GraphicContext& graphics, uint64_t base) {
	if (!graphics.physical_device.getFeatures().textureCompressionBC) {
		return nullptr;
	}
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	TextureCache::ImageDesc bc {};
	bc.info.data.address = base;
	bc.info.pixel_format = vk::Format::eBc1RgbaUnormBlock;
	bc.info.guest_format = Prospero::BufferFormat::kBc1UNorm;
	bc.info.extent = vk::Extent3D {64, 64, 1};
	bc.info.pitch = 64;
	bc.info.resources = {4, 1};
	bc.info.UpdateSize();
	bc.view_info.format = bc.info.pixel_format;
	bc.view_info.level_count = 4;

	TextureCache::ImageDesc raw {};
	raw.info.data.address = base + 0x100;
	raw.info.pixel_format = vk::Format::eR16G16B16A16Uint;
	raw.info.guest_format = Prospero::BufferFormat::k16_16_16_16UInt;
	raw.info.extent = vk::Extent3D {4, 4, 1};
	raw.info.pitch = 4;
	raw.info.UpdateSize();
	raw.view_info.format = raw.info.pixel_format;

	const auto bc_id = textures.FindImage(bc);
	(void)textures.FindTexture(bc_id, bc);
	const auto raw_id = textures.FindImage(raw);
	(void)textures.FindTexture(raw_id, raw);
	const bool retained = textures.FindImage(bc) == bc_id && textures.FindImage(raw) == raw_id;
	raw.type = TextureCache::BindingType::Storage;
	raw.view_info.usage = vk::ImageUsageFlagBits::eStorage;
	(void)textures.FindImage(raw);
	const auto reloaded_bc = textures.FindImage(bc);
	(void)textures.InvalidateMemory(base, raw.info.data.address - base);
	(void)textures.FindImage(raw);
	const auto next_bc = textures.FindImage(bc);
	raw.type = TextureCache::BindingType::Texture;
	raw.view_info.usage = vk::ImageUsageFlagBits::eSampled;
	(void)textures.FindImage(raw);
	raw.type = TextureCache::BindingType::RenderTarget;
	raw.view_info.usage = vk::ImageUsageFlagBits::eColorAttachment;
	(void)textures.FindImage(raw);
	const bool resolved_target = textures.FindImage(bc) != next_bc;
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	if (!retained) return "sampled BC neighbors evicted each other";
	if (reloaded_bc == bc_id) return "an overlapping BC storage request did not retire its alias";
	if (next_bc == reloaded_bc) return "an overlapping BC storage request did not retire its CPU-dirty alias";
	if (!resolved_target) return "an overlapping BC color target did not retire its alias";
	return nullptr;
}

const char* CheckHtileClearBeforeRead(GraphicContext& graphics, uint64_t base) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 32;
	constexpr uint32_t Height = 32;
	constexpr uint32_t Layers = 3;
	constexpr uint64_t Bytes = Width * Height * Layers * sizeof(float);
	constexpr auto Depth = vk::ImageAspectFlagBits::eDepth;
	constexpr auto ClearAspect = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	constexpr uint64_t MetaOffset = 0xc000;
	constexpr uint64_t MetaSlice = 0x400;
	const uint64_t meta = base + MetaOffset;
	ImageInfo info {};
	info.data.address = base;
	info.pixel_format = vk::Format::eD32Sfloat;
	info.guest_format = Prospero::BufferFormat::k32Float;
	info.extent = vk::Extent3D {Width, Height, 1};
	info.pitch = Width;
	info.resources = {1, Layers};
	info.htile_initial_clear = false;
	info.UpdateSize();
	info.metadata.kind = ImageMetadataKind::Htile;
	info.metadata.range = {meta, MetaSlice * Layers};

	TextureCache::ImageDesc target {.info = info, .type = TextureCache::BindingType::DepthTarget};
	target.view_info.format = info.pixel_format;
	target.view_info.type = vk::ImageViewType::e2DArray;
	target.view_info.aspect = Depth;
	target.view_info.usage = ClearAspect;
	target.view_info.layer_count = Layers;
	const auto source = TextureCacheTestAccess::Create(textures, info);
	(void)textures.FindDepthTarget(source, target, nullptr, {0.25f, 0});
	auto& image = textures.GetImage(source);
	const auto command = scheduler.Current().Handle();
	image.Transit(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, {}, command);
	const vk::ClearDepthStencilValue prior {0.75f, 0};
	const vk::ImageSubresourceRange range {Depth, 0, 1, 0, Layers};
	command.clearDepthStencilImage(image.backing.image, image.TransferDstLayout(), &prior, 1, &range);
	auto sampled = target;
	sampled.type = TextureCache::BindingType::Texture;
	sampled.view_info.usage = vk::ImageUsageFlagBits::eSampled;
	TextureDescDerivation lookup {};
	lookup.found = {.image = {source, image.serial},
	                .desc = sampled,
	                .view = textures.FindTexture(source, sampled),
	                .image_set_epoch = textures.ImageSetEpoch(),
	                .state = ImageLookupState::Of(source, image),
	                .valid = true};
	auto& executor = renderer.GetRenderExecutor();
	TextureBinding reused {};
	const bool reusable = RenderExecutorTestAccess::ReuseTexture(executor, lookup, reused);
	const bool covers_rounded = textures.CoversMeta(meta, MetaSlice + sizeof(uint32_t));
	const bool marked = textures.ClearMeta({meta, MetaSlice + sizeof(uint32_t)}) &&
	                    textures.ClearMeta({meta + 2 * MetaSlice, MetaSlice});
	const bool precise = textures.IsMetaCleared(meta, 0) && !textures.IsMetaCleared(meta, 1) &&
	                     textures.IsMetaCleared(meta, 1, 2);
	const bool reused_after_clear = RenderExecutorTestAccess::ReuseTexture(executor, lookup, reused);
	auto layers = target.view_info;
	layers.layer_count = 2;
	const bool loaded_mixed = textures.ConsumeHtileClear(source, layers);
	const bool kept_other = !textures.IsMetaCleared(meta, 0, 2) && textures.IsMetaCleared(meta, 2);
	(void)textures.FindTexture(source, sampled);

	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0,
	                vk::BufferUsageFlagBits::eTransferDst, Bytes * 3);
	const auto download = [&](Image& from, uint64_t offset) {
		const std::array region {vk::BufferImageCopy {offset, 0, 0, {Depth, 0, 0, Layers}, {}, info.extent}};
		from.Download(region, readback.Handle(), offset, Bytes);
	};
	download(image, 0);

	(void)textures.FindDepthTarget(source, target, nullptr, {0.125f, 0});
	const bool marked_view = textures.ClearMeta({meta, MetaSlice * Layers});
	layers.base_layer = 1;
	const bool loaded_view = textures.ConsumeHtileClear(source, layers);
	const bool consumed_view = textures.IsMetaCleared(meta, 0) && !textures.IsMetaCleared(meta, 1, 2);
	const auto oversized = MetaSlice * (Layers + 1);
	const bool covers_oversized = textures.CoversMeta(meta, oversized);
	const bool marked_copy = textures.ClearMeta({meta, oversized});
	const bool clipped_copy = !textures.IsMetaCleared(meta, Layers);
	info.data.address += 0x10000;
	info.metadata = {};
	const auto destination = TextureCacheTestAccess::Create(textures, info);
	TextureCacheTestAccess::Copy(textures, destination, source);
	download(textures.GetImage(destination), Bytes);

	(void)textures.FindDepthTarget(source, target, nullptr, {0.5f, 0});
	const bool marked_feedback = textures.ClearMeta({meta + MetaSlice, MetaSlice});
	const auto feedback = textures.CopyDepthForFeedback(source, {0, 1, 0, Layers}, Depth);
	download(textures.GetImage(feedback), Bytes * 2);
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	if (!covers_rounded || covers_oversized || !clipped_copy) {
		return "rounded HTile writes did not keep exactly the covered layers or an oversized write was consumed";
	}
	if (!marked || !marked_view || !marked_copy || !marked_feedback) return "could not mark the HTile clear";
	if (!reusable || reused_after_clear) return "a cached depth view ignored the pending HTile clear";
	if (!precise || loaded_mixed || !kept_other || !loaded_view || !consumed_view) {
		return "HTile clears covered the wrong layers";
	}

	readback.Invalidate(0, Bytes * 3);
	const auto* pixels = reinterpret_cast<const float*>(readback.Mapped().data());
	constexpr uint32_t Pixels = Width * Height * Layers;
	for (uint32_t i = 0; i < Pixels; ++i) {
		const float expected = i / (Width * Height) == 1 ? 0.75f : 0.25f;
		if (pixels[i] != expected) return "a depth texture read stale texels after an HTile clear";
		if (pixels[Pixels + i] != 0.125f) return "a depth copy read stale texels after an HTile clear";
		const float expected_feedback = i / (Width * Height) == 1 ? 0.5f : 0.125f;
		if (pixels[2 * Pixels + i] != expected_feedback) return "a depth feedback copy read stale texels";
	}
	const auto clear = [&](uint32_t layer, float depth, bool preserve = true) {
		TextureCacheTestAccess::ClearDepthLayer(textures, scheduler.Current(), source, layer, depth, preserve);
		return image.ContentVersion();
	};
	const auto first_clear = clear(0, 0.375f);
	const auto repeated = clear(0, 0.375f) == first_clear;
	const auto next_clear = clear(1, 0.625f);
	const auto repeated_next = clear(1, 0.625f) == next_clear;
	const auto overwrite = clear(1, 0.25f, false);
	const auto final_clear = clear(1, 0.625f);
	const auto final_tick = scheduler.CurrentTick();
	scheduler.Wait(final_tick);
	scheduler.WaitPriorityOperations(final_tick);
	if (!repeated || !repeated_next) return "an identical depth clear changed the content version";
	if (next_clear == first_clear) return "a clear of a different depth layer kept the old content version";
	if (final_clear == overwrite) return "an intervening depth write did not expire the saved clear";
	return nullptr;
}

const char* CheckFilledMetaClearReachesBind(GraphicContext& graphics, uint64_t base) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 64;
	constexpr uint32_t Height = 64;
	constexpr uint32_t Layers = 2;
	constexpr uint64_t SliceBytes = 0x400;
	constexpr uint64_t MetaBytes = SliceBytes * Layers;
	constexpr uint64_t Stride = 0x8000;
	constexpr uint64_t MetaOffset = 0x6000;
	constexpr uint64_t SourceOffset = 0x7000;
	constexpr uint64_t WriteBytes = 16;
	constexpr uint32_t Cases = 43;
	static_assert(Stride * Cases <= DepthGuestBytes);
	constexpr uint32_t Expanded = 0xffffffffu;
	constexpr uint32_t StencilCleared = 0xf0u;
	constexpr uint32_t StencilKept = 0x100u;
	const std::vector<uint32_t> backing(DepthGuestBytes / sizeof(uint32_t), Expanded);
	if (!Libs::LibKernel::Memory::TryWriteBacking(base, backing.data(), DepthGuestBytes)) {
		return "could not write the depth backing";
	}
	uint64_t next = base;
	const auto bind = [&](const auto& between) {
		const auto depth_address = next;
		const auto meta_address = next + MetaOffset;
		next += Stride;
		between(meta_address, depth_address + SourceOffset);
		ImageInfo info;
		info.data.address = depth_address;
		info.pixel_format = vk::Format::eD16Unorm;
		info.guest_format = Prospero::BufferFormat::k16UNorm;
		info.extent = vk::Extent3D {Width, Height, 1};
		info.pitch = Width;
		info.bytes_per_block = sizeof(uint16_t);
		info.resources = {1, Layers};
		info.UpdateSize();
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta_address, MetaBytes};
		info.htile_initial_clear = false;
		const auto id = TextureCacheTestAccess::Create(textures, info);
		TextureCache::ImageDesc desc {.info = info};
		desc.type = TextureCache::BindingType::DepthTarget;
		desc.view_info.format = info.pixel_format;
		desc.view_info.type = vk::ImageViewType::e2DArray;
		desc.view_info.aspect = vk::ImageAspectFlagBits::eDepth;
		desc.view_info.base_level = 0;
		desc.view_info.level_count = 1;
		desc.view_info.base_layer = 0;
		desc.view_info.layer_count = Layers;
		desc.view_info.usage = vk::ImageUsageFlagBits::eDepthStencilAttachment;
		(void)textures.FindDepthTarget(id, desc, nullptr);
		return std::array<bool, 2> {textures.IsMetaCleared(meta_address, 0), textures.IsMetaCleared(meta_address, 1)};
	};
	const auto fill = [&](uint64_t address, uint64_t size, uint32_t value) {
		buffers.FillBuffer(address, size, value, false);
	};
	const auto gpu_write = [&](uint64_t address, uint64_t size) {
		(void)buffers.ObtainRange(address, size, true, false);
	};
	const std::array<uint32_t, 4> overwrite {1, 2, 3, 4};
	const auto none = std::array<bool, 2> {false, false};
	const auto both = std::array<bool, 2> {true, true};
	const auto first = std::array<bool, 2> {true, false};
	const auto second = std::array<bool, 2> {false, true};
	const char* failure = nullptr;
	const auto expect = [&failure](std::array<bool, 2> actual, std::array<bool, 2> wanted, const char* message) {
		if (failure == nullptr && actual != wanted) failure = message;
	};
	expect(bind([&](uint64_t meta, uint64_t) { fill(meta, MetaBytes, 0); }), both,
	       "a fill that clears the HTile of both layers before the bind did not clear them");
	expect(bind([&](uint64_t meta, uint64_t) { fill(meta, SliceBytes, 0); }), first,
	       "a fill of the first layer's HTile did not clear exactly that layer");
	expect(bind([&](uint64_t meta, uint64_t) { fill(meta + SliceBytes, SliceBytes, 0); }), second,
	       "a fill of the second layer's HTile did not clear exactly that layer");
	expect(bind([&](uint64_t meta, uint64_t) { fill(meta, MetaBytes, Expanded); }), none,
	       "a fill that does not clear the HTile cleared it");
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, MetaBytes, 0);
		       fill(meta + SliceBytes, WriteBytes, Expanded);
	       }),
	       none, "a clear overwritten by a DMA fill before the bind was kept");
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, MetaBytes, 0);
		       std::memcpy(reinterpret_cast<void*>(meta), overwrite.data(), sizeof(overwrite));
	       }),
	       second, "a clear overwritten by a host store before the bind was kept for the overwritten layer");
	expect(bind([&](uint64_t meta, uint64_t) {
		       gpu_write(meta, MetaBytes);
		       fill(meta, MetaBytes, 0);
	       }),
	       both, "a GPU-side fill that clears the HTile before the bind did not clear it");
	expect(bind([&](uint64_t meta, uint64_t) {
		       gpu_write(meta, MetaBytes);
		       fill(meta, MetaBytes, 0);
		       gpu_write(meta + SliceBytes, WriteBytes);
	       }),
	       none, "a clear overwritten by a written buffer binding before the bind was kept");
	expect(bind([&](uint64_t meta, uint64_t source) {
		       gpu_write(meta, MetaBytes);
		       fill(meta, MetaBytes, 0);
		       buffers.CopyBuffer(meta + SliceBytes, source, WriteBytes, false, false);
	       }),
	       none, "a clear overwritten by a DMA copy before the bind was kept");
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, MetaBytes, 0);
		       textures.RunGarbageCollector();
	       }),
	       both, "a clear from the previous GC tick was not kept");
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, MetaBytes, 0);
		       textures.RunGarbageCollector();
		       textures.RunGarbageCollector();
	       }),
	       none, "a clear older than one GC tick was kept");
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, MetaBytes, 0);
		       textures.UnmapMemory(meta, MetaBytes);
	       }),
	       none, "a clear in memory unmapped before the bind was kept");
	const auto stencil = [&](uint32_t value) {
		const auto meta_address = next + MetaOffset;
		next += Stride;
		fill(meta_address, MetaBytes, value);
		ImageInfo info;
		info.resources = {1, Layers};
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta_address, MetaBytes};
		info.metadata.stencil_compressed = true;
		return TextureCacheTestAccess::ApplyPendingClears(textures, info);
	};
	expect(stencil(StencilCleared), both,
	       "a fill that clears depth and stencil HTile did not clear stencil-compressed metadata");
	expect(stencil(StencilKept), none, "a fill that keeps stencil memory cleared stencil-compressed metadata");
	const auto pending = [&](uint64_t meta) {
		ImageInfo info;
		info.resources = {1, Layers};
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta, MetaBytes};
		return TextureCacheTestAccess::ApplyPendingClears(textures, info);
	};
	const auto slot = [&]() {
		const auto meta = next + MetaOffset;
		next += Stride;
		return meta;
	};
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		expect(pending(meta), both, "a record noted without a fill in memory that clears the HTile did not clear it");
	}
	const auto image_write = [&](uint64_t address) {
		ImageInfo info;
		info.data.address = address;
		info.pixel_format = vk::Format::eR32Uint;
		info.guest_format = Prospero::BufferFormat::k32UInt;
		info.extent = vk::Extent3D {static_cast<uint32_t>(MetaBytes / sizeof(uint32_t)), 1, 1};
		info.pitch = static_cast<uint32_t>(MetaBytes / sizeof(uint32_t));
		info.UpdateSize();
		TextureCacheTestAccess::CommitGpuWrite(textures, TextureCacheTestAccess::Create(textures, info));
	};
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		image_write(meta);
		expect(pending(meta), none, "a clear overwritten by an image write before the bind was kept");
	}
	{
		const auto meta = next + MetaOffset;
		(void)bind([](uint64_t, uint64_t) {});
		textures.NoteMetaFill(meta - SliceBytes, MetaBytes + SliceBytes, 0, false);
		expect(pending(meta), none, "a fill that overlaps a live metadata entry without starting at it was recorded");
		textures.NoteMetaFill(meta + SliceBytes, SliceBytes, 0, false);
		expect(pending(meta), none, "a fill inside a live metadata entry was recorded");
	}
	const auto watched = [&](uint64_t meta) { return TextureCacheTestAccess::Watched(textures, meta); };
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		const bool held = watched(meta);
		expect(pending(meta), both, "a replaced record of a fill on the GPU did not clear the HTile");
		expect({held, watched(meta)}, first,
		       "a record of a fill on the GPU did not write-protect its range exactly until it was applied");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, true);
		expect({watched(meta), false}, none, "a record of a fill done in memory write-protected its range");
		(void)pending(meta);
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		(void)textures.InvalidateMemory(meta + MetaBytes, sizeof(uint32_t));
		expect({watched(meta), false}, none, "a write elsewhere on its page did not release a record's protection");
		expect(pending(meta), none, "a record of a fill on the GPU was kept after a write elsewhere on its page");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		textures.RunGarbageCollector();
		textures.RunGarbageCollector();
		expect({watched(meta), false}, none, "a record aged out by the GC kept its protection");
		expect(pending(meta), none, "a record of a fill on the GPU older than one GC tick was kept");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		textures.UnmapMemory(meta, MetaBytes);
		expect({watched(meta), false}, none, "a record dropped by an unmap kept its protection");
		expect(pending(meta), none, "a record of a fill on the GPU was kept after an unmap");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		textures.NoteMetadataWrite(meta + SliceBytes, WriteBytes);
		expect({watched(meta), false}, none, "a record dropped by a written binding kept its protection");
		expect(pending(meta), none, "a record of a fill on the GPU was kept after a written binding over it");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		(void)renderer.HandleFault(PageFaultAccess::Write, meta + MetaBytes);
		expect({watched(meta), false}, none, "a write fault elsewhere on its page did not release a record's protection");
		expect(pending(meta), none, "a record of a fill on the GPU was kept after a write fault on its page");
	}
	{
		const auto meta = slot();
		textures.NoteMetaFill(meta, SliceBytes, 0, false);
		textures.NoteMetaFill(meta + SliceBytes, SliceBytes, 0, false);
		ImageInfo info;
		info.resources = {1, 1};
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta, SliceBytes};
		const bool applied = TextureCacheTestAccess::ApplyPendingClears(textures, info)[0];
		const bool held = watched(meta);
		textures.NoteMetadataWrite(meta + SliceBytes, WriteBytes);
		expect({applied, held}, both, "two records of fills on the GPU on one page did not hold it until both were gone");
		expect({watched(meta), false}, none, "two records of fills on the GPU on one page left it protected");
	}
	{
		constexpr uint32_t Records = 300;
		const auto meta = slot();
		for (uint32_t record = 0; record < Records; ++record) {
			textures.NoteMetaFill(meta + record * sizeof(uint32_t), sizeof(uint32_t), 0, false);
		}
		const bool held = watched(meta);
		textures.NoteMetadataWrite(meta, Records * sizeof(uint32_t));
		expect({held, watched(meta)}, first, "300 records of fills on the GPU on one page did not hold it exactly until dropped");
	}
	{
		constexpr uint64_t SpanBytes = 0x2000;
		const auto middle = slot();
		const auto start = middle - 2 * SliceBytes;
		const auto tail = start + SpanBytes;
		textures.NoteMetaFill(start, SpanBytes, 0, false);
		textures.NoteMetaFill(tail, SliceBytes, 0, false);
		expect({watched(start), watched(middle)}, both,
		       "a record of a fill on the GPU over three pages did not protect its first and middle pages");
		expect({watched(tail), false}, first, "a record of a fill on the GPU over three pages did not protect its last page");
		textures.NoteMetadataWrite(start, WriteBytes);
		expect({watched(start), watched(middle)}, none,
		       "a dropped record over three pages left its first or middle page protected");
		expect({watched(tail), false}, first,
		       "a dropped record over three pages released its last page while another record held it");
		textures.NoteMetadataWrite(tail, WriteBytes);
		expect({watched(tail), false}, none, "the last record on a shared page left it protected after it was dropped");
	}
	expect(bind([&](uint64_t meta, uint64_t) {
		       fill(meta, SliceBytes, 0);
		       fill(meta + SliceBytes, SliceBytes, 0);
	       }),
	       both, "fills in memory of both layers' HTile on one page did not clear both layers");
	const auto depth = [&](uint64_t depth_address, uint64_t meta_address, uint32_t layers) {
		ImageInfo info;
		info.data.address = depth_address;
		info.pixel_format = vk::Format::eD16Unorm;
		info.guest_format = Prospero::BufferFormat::k16UNorm;
		info.extent = vk::Extent3D {Width, Height, 1};
		info.pitch = Width;
		info.bytes_per_block = sizeof(uint16_t);
		info.resources = {1, layers};
		info.UpdateSize();
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta_address, SliceBytes * layers};
		info.htile_initial_clear = false;
		TextureCache::ImageDesc desc {.info = info};
		desc.type = TextureCache::BindingType::DepthTarget;
		desc.view_info.format = info.pixel_format;
		desc.view_info.type = vk::ImageViewType::e2DArray;
		desc.view_info.aspect = vk::ImageAspectFlagBits::eDepth;
		desc.view_info.base_level = 0;
		desc.view_info.level_count = 1;
		desc.view_info.base_layer = 0;
		desc.view_info.layer_count = layers;
		desc.view_info.usage = vk::ImageUsageFlagBits::eDepthStencilAttachment;
		return std::pair {TextureCacheTestAccess::Create(textures, info), desc};
	};
	const auto acquire = [&](const std::pair<ImageId, TextureCache::ImageDesc>& target) {
		(void)textures.FindDepthTarget(target.first, target.second, nullptr);
		const auto meta = target.second.info.metadata.range.address;
		return std::array<bool, 2> {textures.IsMetaCleared(meta, 0), textures.IsMetaCleared(meta, 1)};
	};
	const auto takeover = [&](uint32_t value, bool rebind) {
		const auto depth_address = next;
		const auto meta = next + MetaOffset;
		next += Stride;
		const auto older = depth(depth_address, meta, 1);
		(void)acquire(older);
		textures.NoteMetaFill(meta, MetaBytes, value, false);
		if (rebind) (void)acquire(older);
		return acquire(depth(depth_address + Width * Height * sizeof(uint16_t), meta, Layers));
	};
	expect(takeover(0, false), both,
	       "a fill on the GPU at an HTile entry owned by an older target with a one-slice range did not clear both layers of "
	       "the target that takes the entry over");
	expect(takeover(Expanded, false), none,
	       "a fill on the GPU with the expanded value cleared the target that takes over the entry of an older target");
	expect(takeover(0, true), none,
	       "a fill on the GPU followed by a bind of the entry's owner cleared the target that takes the entry over later");
	const auto covering = [&](bool below, const auto& between) {
		const auto depth_address = next;
		const auto meta = next + MetaOffset;
		next += 2 * Stride;
		const auto older = depth(depth_address, meta, 1);
		(void)acquire(older);
		const auto other = below ? depth(depth_address + Stride, meta - SliceBytes, Layers)
		                         : depth(depth_address + Stride, meta + SliceBytes, 1);
		(void)acquire(other);
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		between(meta, other);
		return acquire(depth(depth_address + Stride + Layers * Width * Height * sizeof(uint16_t), meta, Layers));
	};
	const auto unchanged = [](uint64_t, const std::pair<ImageId, TextureCache::ImageDesc>&) {};
	const auto rebind = [&](uint64_t, const std::pair<ImageId, TextureCache::ImageDesc>& other) { (void)acquire(other); };
	expect(covering(false, unchanged), both,
	       "a fill on the GPU that starts at an HTile entry and covers another entry did not clear both layers of the target "
	       "that takes the entry over");
	expect(covering(true, unchanged), both,
	       "a fill on the GPU that starts at an HTile entry that a lower entry reaches into did not clear both layers of the "
	       "target that takes the entry over");
	expect(covering(false, [&](uint64_t meta, const auto&) { textures.NoteMetadataWrite(meta, MetaBytes); }), none,
	       "a fill that starts at an HTile entry and covers another entry cleared the target that takes the entry over after a "
	       "metadata write");
	expect(covering(false, [&](uint64_t meta, const auto&) { image_write(meta); }), none,
	       "a fill that starts at an HTile entry and covers another entry cleared the target that takes the entry over after an "
	       "image write");
	expect(covering(false, rebind), none,
	       "a fill that starts at an HTile entry and covers another entry cleared the target that takes the entry over after a "
	       "bind of the covered entry's owner");
	expect(covering(true, rebind), none,
	       "a fill that starts at an HTile entry that a lower entry reaches into cleared the target that takes the entry over "
	       "after a bind of the lower entry's owner");
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	BufferCacheTestAccess::DiscardGpuWrites(buffers, base, DepthGuestBytes);
	(void)buffers.DropFreedRange(base, DepthGuestBytes);
	return failure;
}

const char* CheckSharedBackingFill(GraphicContext& graphics) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint64_t Bytes = 0x10000;
	constexpr uint64_t SliceBytes = 0x400;
	constexpr uint64_t MetaBytes = SliceBytes * 2;
	const auto direct_size = static_cast<int64_t>(sceKernelGetDirectMemorySize());
	int64_t phys = -1;
	int64_t other = -1;
	if (sceKernelAllocateDirectMemory(0, direct_size, Bytes, 0, 0, &phys) != 0 || phys < 0 ||
	    sceKernelAllocateDirectMemory(0, direct_size, Bytes, 0, 0, &other) != 0 || other < 0) {
		return "could not allocate direct memory for the shared HTile";
	}
	void* mapped = nullptr;
	if (sceKernelMapDirectMemory(&mapped, Bytes, CpuReadWrite | GpuReadWrite, 0, phys, 0) != 0 || mapped == nullptr) {
		return "could not map the shared HTile memory";
	}
	const auto meta = reinterpret_cast<uint64_t>(mapped);
	const auto none = std::array<bool, 2> {false, false};
	const auto both = std::array<bool, 2> {true, true};
	const char* failure = nullptr;
	const auto expect = [&failure](std::array<bool, 2> actual, std::array<bool, 2> wanted, const char* message) {
		if (failure == nullptr && actual != wanted) failure = message;
	};
	const auto pending = [&]() {
		ImageInfo info;
		info.resources = {1, 2};
		info.metadata.kind = ImageMetadataKind::Htile;
		info.metadata.range = GuestRange {meta, MetaBytes};
		return TextureCacheTestAccess::ApplyPendingClears(textures, info);
	};
	const auto watched = [&]() { return TextureCacheTestAccess::Watched(textures, meta); };
	uint64_t alias = 0;
	const auto map_alias = [&]() {
		void* second = nullptr;
		if (sceKernelMapDirectMemory(&second, Bytes, CpuReadWrite | GpuReadWrite, 0, phys, 0) != 0 || second == nullptr) {
			failure = failure != nullptr ? failure : "could not map the HTile memory a second time";
			return false;
		}
		alias = reinterpret_cast<uint64_t>(second);
		return true;
	};
	const auto unmap_alias = [&]() {
		if (sceKernelMunmap(alias, Bytes) != 0 && failure == nullptr) failure = "could not unmap the second mapping";
	};

	textures.NoteMetaFill(meta, MetaBytes, 0, false);
	expect(pending(), both, "a record of a fill on the GPU over memory mapped once did not clear the HTile");
	if (map_alias()) {
		textures.NoteMetaFill(meta, MetaBytes, 0, false);
		expect({watched(), false}, none, "a declined record of a fill on the GPU over memory mapped twice write-protected it");
		expect(pending(), none, "a record of a fill on the GPU over memory mapped twice was kept");
		unmap_alias();
	}
	textures.NoteMetaFill(meta, MetaBytes, 0, false);
	if (map_alias()) {
		expect(pending(), none, "a record of a fill on the GPU was applied after a second mapping of its memory appeared");
		unmap_alias();
	}
	textures.NoteMetaFill(meta, MetaBytes, 0, false);
	if (map_alias()) {
		unmap_alias();
		expect(pending(), none, "a record of a fill on the GPU was applied after a second mapping of its memory came and went");
	}
	std::memset(mapped, 0, MetaBytes);
	textures.NoteMetaFill(meta, MetaBytes, 0, true);
	expect(pending(), both, "a record of a fill done in memory over memory mapped once did not clear the HTile");
	if (map_alias()) {
		textures.NoteMetaFill(meta, MetaBytes, 0, true);
		expect(pending(), none, "a record of a fill done in memory over memory mapped twice was kept");
		unmap_alias();
	}
	textures.NoteMetaFill(meta, MetaBytes, 0, false);
	void* remapped = mapped;
	if (sceKernelMapDirectMemory(&remapped, Bytes, CpuReadWrite | GpuReadWrite, MapFixed, other, 0) != 0 || remapped != mapped) {
		failure = failure != nullptr ? failure : "could not map other memory at the HTile address";
	} else {
		expect(pending(), none, "a record of a fill on the GPU was applied after its address was mapped to other memory");
	}
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	if (sceKernelMunmap(meta, Bytes) != 0 && failure == nullptr) failure = "could not unmap the HTile memory";
	if ((sceKernelReleaseDirectMemory(phys, Bytes) != 0 || sceKernelReleaseDirectMemory(other, Bytes) != 0) && failure == nullptr) {
		failure = "could not release the HTile memory";
	}
	return failure;
}

const char* CheckWriteBackOrder(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint64_t Bytes = WriteWords * sizeof(uint32_t);
	const auto source = address + GuestBytes / 2;
	const auto destination = address + CopyWord * sizeof(uint32_t);
	const auto fill_address = address + FillWord * sizeof(uint32_t);
	auto [source_buffer, source_offset] = buffers.ObtainRange(source, Bytes, true, false);
	source_buffer->Fill(source_offset, Bytes, CopyValue);
	auto [fill_buffer, fill_offset] = buffers.ObtainRange(fill_address, Bytes, true, false);
	fill_buffer->Fill(fill_offset, Bytes, 0);

	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR32Uint;
	info.guest_format = Prospero::BufferFormat::k32UInt;
	info.extent = vk::Extent3D {ImageWords, 1, 1};
	info.pitch = ImageWords;
	info.UpdateSize();
	const auto id = TextureCacheTestAccess::Create(textures, info);
	auto& image = textures.GetImage(id);
	const auto native = scheduler.Current().Handle();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
	const vk::ClearColorValue clear {.uint32 = {std::array<uint32_t, 4> {ImageValue, 0, 0, 0}}};
	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	native.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &clear, 1, &range);
	textures.MarkGpuWritten(id);
	const auto tick = scheduler.CurrentTick();
	const bool queued = TextureCacheTestAccess::QueueDownload(textures, id) &&
	                    textures.WriteBackTick(destination, Bytes) == tick;
	buffers.CopyBuffer(destination, source, Bytes, false, false);
	buffers.FillBuffer(fill_address, Bytes, FillValue, false);
	const bool same_tick = scheduler.CurrentTick() == tick;

	const auto [target_buffer, target_offset] = buffers.ObtainRange(destination, Bytes, false, false);
	Buffer copied(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	              2 * Bytes);
	copied.CopyFrom(scheduler.Current(), *target_buffer, target_offset, 0, Bytes);
	copied.CopyFrom(scheduler.Current(), *fill_buffer, fill_offset, Bytes, Bytes);
	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	BufferCacheTestAccess::DiscardGpuWrites(buffers, address, GuestBytes);
	(void)buffers.DropFreedRange(address, GuestBytes);
	if (!queued) return "the image write-back was not pending before the buffer writes";
	if (!same_tick) return "the image download and buffer transfers did not share a tick";
	copied.Invalidate(0, 2 * Bytes);
	std::array<uint32_t, 2 * WriteWords> buffer_values {};
	std::memcpy(buffer_values.data(), copied.Mapped().data(), sizeof(buffer_values));
	for (uint32_t i = 0; i < WriteWords; ++i) {
		if (buffer_values[i] != CopyValue || buffer_values[WriteWords + i] != FillValue) {
			return "the buffer transfers did not write the expected GPU data";
		}
	}
	std::array<uint32_t, ImageWords> backing {};
	if (!Libs::LibKernel::Memory::TryReadBacking(address, backing.data(), sizeof(backing))) {
		return "could not read the guest backing";
	}
	for (uint32_t i = 0; i < ImageWords; ++i) {
		const bool overlap = (i >= CopyWord && i < CopyWord + WriteWords) ||
		                     (i >= FillWord && i < FillWord + WriteWords);
		if (backing[i] != (overlap ? 0 : ImageValue)) {
			return overlap ? "old image data was published over the newer GPU buffer range"
			               : "the image write-back lost nonoverlapping bytes";
		}
	}
	if (textures.WriteBackTick(destination, Bytes) != 0) return "the write-back remained pending";
	return nullptr;
}

const char* CheckWriteBackRefreshesBufferCopy(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint64_t Bytes = ImageWords * sizeof(uint32_t);
	constexpr uint64_t CoverBytes = GuestBytes / 4;
	(void)buffers.ObtainRange(address, CoverBytes, false);
	const bool clean = !buffers.IsRegionCpuDirty(address, CoverBytes);

	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR32Uint;
	info.guest_format = Prospero::BufferFormat::k32UInt;
	info.extent = vk::Extent3D {ImageWords, 1, 1};
	info.pitch = ImageWords;
	info.UpdateSize();
	const auto id = TextureCacheTestAccess::Create(textures, info);
	auto& image = textures.GetImage(id);
	const auto native = scheduler.Current().Handle();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
	const vk::ClearColorValue clear {.uint32 = {std::array<uint32_t, 4> {ImageValue, 0, 0, 0}}};
	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	native.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &clear, 1, &range);
	textures.MarkGpuWritten(id);
	const bool queued = TextureCacheTestAccess::QueueDownload(textures, id);
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	const bool invalidated = buffers.IsRegionCpuDirty(address, Bytes);

	const auto [buffer, offset] = buffers.ObtainRange(address, CoverBytes, false);
	Buffer copied(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, Bytes);
	copied.CopyFrom(scheduler.Current(), *buffer, offset, 0, Bytes);
	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	(void)buffers.DropFreedRange(address, CoverBytes);
	if (!clean) return "the buffer read did not leave the image pages clean";
	if (!queued) return "the second image write-back was not queued";
	if (!invalidated) return "the image write-back left the pages of an older buffer copy clean";
	copied.Invalidate(0, Bytes);
	std::array<uint32_t, ImageWords> values {};
	std::memcpy(values.data(), copied.Mapped().data(), sizeof(values));
	for (const auto value: values) {
		if (value != ImageValue) return "a buffer read after the image write-back served the copy from before it";
	}
	return nullptr;
}

const char* CheckLayeredColorClear(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 32, Layers = 4, Slice = 4096;
	const auto metadata = address + 0x40000;
	TextureCache::ImageDesc desc {};
	desc.info.data.address = address;
	desc.info.pixel_format = vk::Format::eR8G8B8A8Unorm;
	desc.info.guest_format = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.extent = vk::Extent3D {Width, Width, 1};
	desc.info.resources.layers = Layers;
	desc.info.UpdateSize();
	desc.info.metadata.kind = ImageMetadataKind::Dcc;
	desc.info.metadata.range = {metadata, Layers * Slice};
	desc.view_info.format = desc.info.pixel_format;
	desc.view_info.type = vk::ImageViewType::e2DArray;
	desc.view_info.layer_count = Layers;
	desc.candidate = true;
	std::array<uint8_t, Layers * Slice> codes {};
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	(void)buffers.ObtainRange(metadata, codes.size(), false, true);
	const auto id = textures.FindImage(desc);
	auto& image = textures.GetImage(id);
	const auto initial = image.write_count;
	const bool unchanged = textures.FindImage(desc) == id && image.write_count == initial;
	std::fill(codes.begin() + Slice, codes.begin() + 2 * Slice, uint8_t {0xc0});
	std::fill(codes.begin() + 2 * Slice, codes.end(), uint8_t {0x40});
	codes.back() = 0xff;
	buffers.InvalidateMemory(metadata, codes.size());
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	(void)textures.FindImage(desc);
	const bool grouped = image.write_count == initial + 1;

	constexpr uint64_t Bytes = Width * Width * Layers * sizeof(uint32_t);
	Buffer output(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, Bytes);
	const std::array copies {vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, Layers},
	                                             {}, desc.info.extent}};
	image.Download(copies, output.Handle(), 0, Bytes);
	scheduler.Finish();
	output.Invalidate(0, Bytes);
	constexpr std::array<uint32_t, Layers> expected {0, 0xffffffffu, 0xff000000u, 0};
	const auto* pixels = reinterpret_cast<const uint32_t*>(output.Mapped().data());
	for (uint32_t layer = 0; layer < Layers; ++layer) {
		if (!std::all_of(pixels + layer * Width * Width, pixels + (layer + 1) * Width * Width,
		                 [&](uint32_t pixel) { return pixel == expected[layer]; })) {
			return "mixed clear codes or nonuniform metadata produced incorrect layer bytes";
		}
	}
	if (initial != 1 || !unchanged || !grouped) return "layered clear repeated an upload, transition or settled clear";
	return nullptr;
}

const char* CheckAppliedColorClearDedup(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width  = 64u;
	constexpr uint32_t Height = 16u;
	auto make_desc = [&](uint32_t w, uint32_t h) {
		TextureCache::ImageDesc desc {};
		desc.info.data.address    = address;
		desc.info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
		desc.info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
		desc.info.extent          = vk::Extent3D {w, h, 1u};
		desc.info.pitch           = w;
		desc.info.bytes_per_block = 4u;
		desc.info.UpdateSize();
		desc.view_info.format = desc.info.pixel_format;
		desc.view_info.type   = vk::ImageViewType::e2D;
		desc.view_info.usage  = vk::ImageUsageFlagBits::eColorAttachment;
		desc.type             = TextureCache::BindingType::RenderTarget;
		return desc;
	};
	auto desc_a = make_desc(Width, Height);
	auto desc_b = make_desc(Width * 2u, Height / 2u);
	const auto id_a = textures.FindImage(desc_a, true);
	const auto id_b = textures.FindImage(desc_b, true);
	if (!id_a || !id_b || id_a == id_b) {
		return "could not register two color clear dedup aliases";
	}
	auto& img_a = textures.GetImage(id_a);
	auto& img_b = textures.GetImage(id_b);
	const uint64_t bytes = desc_a.info.data.size;
	if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0u)) {
		return "initial color clear from buffer failed";
	}
	const auto writes_a0 = img_a.write_count;
	const auto writes_b0 = img_b.write_count;
	const auto seq_b0    = img_b.gpu_write_sequence;
	if (writes_a0 == 0 || writes_b0 == 0) {
		return "initial color clear did not record writes on both aliases";
	}
	if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0u)) {
		return "repeated identical color clear failed";
	}
	if (img_a.write_count != writes_a0 || img_b.write_count != writes_b0) {
		return "repeated identical color clear did not deduplicate untouched aliases";
	}
	if (img_b.gpu_write_sequence <= seq_b0) {
		return "deduplicated full-image color clear did not advance gpu_write_sequence";
	}
	img_a.Transit(img_a.PreferredLayout(vk::ImageLayout::eColorAttachmentOptimal),
	              vk::AccessFlagBits2::eColorAttachmentWrite, {}, scheduler.Current().Handle());
	const auto writes_a1 = img_a.write_count;
	if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0u)) {
		return "color clear after single-alias render write failed";
	}
	if (img_a.write_count != writes_a1 + 1u || img_b.write_count != writes_b0) {
		return "color clear did not selectively re-clear only the modified alias";
	}
	const auto writes_a2 = img_a.write_count;
	if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0xffffffffu)) {
		return "different-value color clear failed";
	}
	if (img_a.write_count != writes_a2 + 1u || img_b.write_count != writes_b0 + 1u) {
		return "different-value color clear was incorrectly skipped";
	}
	const auto writes_b2 = img_b.write_count;
	textures.InvalidateMemoryFromGPU(address, bytes);
	if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0xffffffffu)) {
		return "color clear after BufferModified invalidation failed";
	}
	if (img_b.write_count != writes_b2 + 1u) {
		return "color clear skipped a BufferModified image";
	}
	Buffer output(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, bytes);
	const std::array copies {
	    vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {}, desc_b.info.extent}};
	img_b.Download(copies, output.Handle(), 0, bytes);
	scheduler.Finish();
	output.Invalidate(0, bytes);
	const auto* pixels = reinterpret_cast<const uint32_t*>(output.Mapped().data());
	if (!std::all_of(pixels, pixels + Width * Height, [](uint32_t px) { return px == 0xffffffffu; })) {
		return "color clear dedup readback mismatched expected clear color";
	}
	return nullptr;
}

const char* CheckRepeatedDetile(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR32Uint;
	info.guest_format = Prospero::BufferFormat::k32UInt;
	info.extent = vk::Extent3D {128, 128, 1};
	info.resources.levels = 4;
	info.tile_mode = Prospero::TileMode::kStandard4KB;
	info.UpdateSize();
	const auto bytes = info.data.size;
	const auto source = address + 4 * bytes;
	const auto target = TextureCacheTestAccess::Create(textures, info);
	info.data.address += 2 * bytes;
	const auto reference = TextureCacheTestAccess::Create(textures, info);
	textures.MarkGpuWritten(target);
	textures.MarkGpuWritten(reference);
	std::vector<uint32_t> data(bytes / sizeof(uint32_t));
	for (uint32_t i = 0; i < data.size(); ++i) data[i] = ImageValue ^ i;
	Libs::LibKernel::Memory::WriteBacking(source, data.data(), bytes);
	(void)buffers.ObtainRange(source, bytes, false, true);
	auto& image = textures.GetImage(target);
	auto& shadow = textures.GetImage(reference);
	Buffer output(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	              2 * info.LinearSize());
	const auto compare = [&] {
		const auto copies = info.BufferCopies(0);
		image.Download(copies, output.Handle(), 0, info.LinearSize());
		shadow.Download(info.BufferCopies(info.LinearSize()), output.Handle(), info.LinearSize(), info.LinearSize());
		const auto tick = scheduler.CurrentTick();
		scheduler.Wait(tick);
		scheduler.WaitPriorityOperations(tick);
		output.Invalidate(0, 2 * info.LinearSize());
		return std::memcmp(output.Mapped().data(), output.Mapped().data() + info.LinearSize(), info.LinearSize()) == 0;
	};
	const char* failure = nullptr;
	for (uint32_t step = 0; step < 5 && failure == nullptr; ++step) {
		if (step != 0 && !textures.CopyToImage(address, source, bytes)) {
			failure = "could not restore the tiled copy after readback";
			break;
		}
		if (step == 1) {
			buffers.InvalidateMemory(source, bytes);
			data[17] ^= 0xffffffffu;
			Libs::LibKernel::Memory::WriteBacking(source, data.data(), bytes);
		} else if (step == 2) {
			if (!textures.ClearImageFromBuffer(scheduler.Current(), address, bytes, 0)) {
				failure = "the destination image clear was rejected";
				break;
			}
		} else if (step == 3) {
			(void)textures.InvalidateMemory(address, bytes);
			Libs::LibKernel::Memory::WriteBacking(address, data.data(), bytes);
			textures.UpdateImage(target);
			textures.MarkGpuWritten(target);
		} else if (step == 4) {
			const auto [buffer, offset] = buffers.ObtainRange(source, bytes, true, false);
			buffer->Fill(offset, bytes, FillValue);
		}
		textures.MarkGpuWritten(reference);
		const auto before = image.write_count;
		if (!textures.CopyToImage(address, source, bytes) || image.write_count == before ||
		    !textures.CopyToImage(info.data.address, source, bytes)) {
			failure = "a changed tiled copy did not refresh both images";
			break;
		}
		const auto copied = image.write_count;
		if (!textures.CopyToImage(address, source, bytes) || (step == 0 && image.write_count != copied)) {
			failure = "the unchanged tracked copy ran the detiler again";
			break;
		}
		if (step == 0) {
			buffers.CopyBuffer(address, source, bytes, false, false);
			if (image.write_count != copied) failure = "the repeated DMA copy ran the detiler again";
		}
		if (!compare()) failure = "the resident tiled copy differs from the reference detile";
	}
	scheduler.Finish();
	BufferCacheTestAccess::DiscardGpuWrites(buffers, address, 5 * bytes);
	(void)buffers.DropFreedRange(address, 5 * bytes);
	return failure;
}

const char* CheckPartialBufferWrite(GraphicContext& graphics, uint64_t address,
                                    Prospero::TileMode mode, bool fill) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 64;
	constexpr uint32_t Height = 32;
	constexpr uint64_t TexelBytes = sizeof(uint32_t);
	constexpr uint64_t CopyBytes = WriteWords * TexelBytes;
	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR32Uint;
	info.guest_format = Prospero::BufferFormat::k32UInt;
	info.extent = vk::Extent3D {Width, Height, 1};
	info.tile_mode = mode;
	info.UpdateSize();
	const auto id = TextureCacheTestAccess::Create(textures, info);
	auto& image = textures.GetImage(id);

	std::array<uint32_t, Width * Height> pixels {};
	for (uint32_t i = 0; i < pixels.size(); ++i) {
		pixels[i] = ImageValue + i;
	}
	Buffer initial(graphics, scheduler, MemoryUsage::Upload, 0,
	               vk::BufferUsageFlagBits::eTransferSrc, sizeof(pixels));
	std::memcpy(initial.Mapped().data(), pixels.data(), sizeof(pixels));
	initial.Flush(0, sizeof(pixels));
	const std::array copies {vk::BufferImageCopy {
	    0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {}, info.extent}};
	image.Upload(copies, initial.Handle(), 0, sizeof(pixels));
	textures.MarkGpuWritten(id);

	const auto& block = info.tiling.block;
	const uint64_t offset = info.IsTiled() ? block.block_size - 2 * TexelBytes
	                                      : (Width + 5) * TexelBytes;
	if (fill) {
		(void)buffers.ObtainRange(address + offset, CopyBytes, true, false);
		buffers.FillBuffer(address + offset, CopyBytes, CopyValue, false);
	} else {
		const auto source = address + GuestBytes / 4;
		const auto [source_buffer, source_offset] = buffers.ObtainRange(source, CopyBytes, true, false);
		source_buffer->Fill(source_offset, CopyBytes, CopyValue);
		buffers.CopyBuffer(address + offset, source, CopyBytes, false, false);
	}

	TextureCache::ImageDesc desc {.info = info};
	desc.view_info.format = info.pixel_format;
	const auto view = textures.FindTexture(id, desc);
	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0,
	                vk::BufferUsageFlagBits::eTransferDst, sizeof(pixels));
	image.Download(copies, readback.Handle(), 0, sizeof(pixels));
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	readback.Invalidate(0, sizeof(pixels));
	std::array<uint32_t, Width * Height> actual {};
	std::memcpy(actual.data(), readback.Mapped().data(), sizeof(actual));
	BufferCacheTestAccess::DiscardGpuWrites(buffers, address, GuestBytes / 2);
	(void)buffers.DropFreedRange(address, GuestBytes / 2);
	if (!view) return "could not rebind the resident image after the partial buffer write";

	uint32_t covered = 0;
	bool stale = false;
	const auto& mip = info.mip_layout[0];
	for (uint32_t y = 0; y < Height; ++y) {
		for (uint32_t x = 0; x < Width; ++x) {
			uint64_t guest_offset = (uint64_t {y} * mip.linear_pitch + x) * TexelBytes;
			if (info.IsTiled()) {
				uint32_t in_block = 0;
				if (!TileGetBlockOffset(block, x % block.block_width, y % block.block_height, 0,
				                        in_block)) {
					return "could not map a tiled texel in the reference";
				}
				const auto block_index = y / block.block_height * (mip.pitch / block.block_width) +
				                         x / block.block_width;
				guest_offset = mip.offset + uint64_t {block_index} * block.block_size + in_block;
			}
			const auto index = y * Width + x;
			if (guest_offset >= offset && guest_offset < offset + CopyBytes) {
				covered++;
				stale |= actual[index] != CopyValue;
			} else if (actual[index] != pixels[index]) {
				return "the partial buffer write changed texels outside its guest range";
			}
		}
	}
	if (covered != WriteWords) return "the reference did not cover the written words";
	return stale ? "the resident image still held stale texels after the partial buffer write" : nullptr;
}

const char* CheckRangePicksLatestWrite(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint64_t PairStride = 0x1000;
	const auto create = [&](uint64_t at, bool packed) {
		ImageInfo info;
		info.data.address = at;
		info.pixel_format = packed ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR32Uint;
		info.guest_format = packed ? Prospero::BufferFormat::k8_8_8_8UNorm : Prospero::BufferFormat::k32UInt;
		info.extent = vk::Extent3D {ImageWords, 1, 1};
		info.pitch = ImageWords;
		info.UpdateSize();
		return TextureCacheTestAccess::Create(textures, info);
	};
	const auto write = [&](ImageId id) {
		auto& image = textures.GetImage(id);
		const auto native = scheduler.Current().Handle();
		image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
		const bool packed = image.info.pixel_format == vk::Format::eR8G8B8A8Unorm;
		const vk::ClearColorValue clear =
		    packed ? vk::ClearColorValue {.float32 = {std::array<float, 4> {1.0f, 0.0f, 0.0f, 1.0f}}}
		           : vk::ClearColorValue {.uint32 = {std::array<uint32_t, 4> {ImageValue, 0, 0, 0}}};
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
		native.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &clear, 1, &range);
		textures.MarkGpuWritten(id);
	};

	const auto first = create(address, false);
	const auto second = create(address, true);
	const auto size = textures.GetImage(first).info.data.size;
	const bool equal = textures.GetImage(second).info.data.size == size;
	write(first);
	write(second);
	const auto later_registered = textures.FindImageFromRange(address, size);

	const auto reversed_first = create(address + PairStride, false);
	const auto reversed_second = create(address + PairStride, true);
	write(reversed_second);
	write(reversed_first);
	const auto earlier_registered = textures.FindImageFromRange(address + PairStride, size);

	const auto unwritten_first = create(address + 2 * PairStride, false);
	(void)create(address + 2 * PairStride, true);
	const auto unwritten = textures.FindImageFromRange(address + 2 * PairStride, size, false);

	const auto last = scheduler.CurrentTick();
	scheduler.Wait(last);
	scheduler.WaitPriorityOperations(last);
	if (!equal) return "the two images at one address differ in data size";
	if (!later_registered || !earlier_registered) return "the range read-back found no GPU-written image";
	if (later_registered != second || earlier_registered != reversed_first) {
		return "the range read-back did not pick the image the GPU wrote last";
	}
	if (unwritten != unwritten_first) return "the unwritten pair did not keep the first match";
	return nullptr;
}

const char* CheckLayerTransfers(GraphicContext& graphics, uint64_t address) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Layers = 4;
	constexpr uint32_t Width = 64;
	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR32Uint;
	info.guest_format = Prospero::BufferFormat::k32UInt;
	info.extent = vk::Extent3D {Width, 1, 1};
	info.pitch = Width;
	info.resources = {1, Layers};
	info.UpdateSize();
	if (info.data.size > GuestBytes / 2) return "the layer transfer does not fit its backing";
	const auto source = TextureCacheTestAccess::Create(textures, info);
	info.data.address += GuestBytes / 2;
	const auto destination = TextureCacheTestAccess::Create(textures, info);
	auto& command = scheduler.Current();
	TextureCacheTestAccess::ClearLayers(textures, command, source, 0, Layers, ImageValue);
	TextureCacheTestAccess::ClearLayers(textures, command, destination, 0, Layers, FillValue);
	TextureCacheTestAccess::ClearLayers(textures, command, source, 1, 2, CopyValue);
	auto& from = textures.GetImage(source);
	auto& to = textures.GetImage(destination);
	to.Resolve(from, {0, 1, 1, 2}, {0, 1, 0, 2});
	TextureCacheTestAccess::ClearLayers(textures, command, destination, 1, 1, CpuValue);
	to.Resolve(from, {0, 1, 0, 1}, {0, 1, 2, 1});

	constexpr uint64_t Bytes = Width * Layers * sizeof(uint32_t);
	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, Bytes);
	const std::array regions {vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, Layers},
	                                               {}, info.extent}};
	to.Download(regions, readback.Handle(), 0, Bytes);
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	readback.Invalidate(0, Bytes);
	const std::array expected {CopyValue, CpuValue, ImageValue, FillValue};
	const auto* pixels = reinterpret_cast<const uint32_t*>(readback.Mapped().data());
	for (uint32_t i = 0; i < Width * Layers; ++i) {
		if (pixels[i] != expected[i / Width]) return "layer transfer changed the wrong texels";
	}
	if (graphics.unified_image_layouts_enabled) {
		constexpr auto layout = vk::ImageLayout::eGeneral;
		constexpr auto shader_read = vk::AccessFlagBits2::eShaderRead;
		constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
		constexpr auto transfer = vk::PipelineStageFlagBits2::eTransfer;
		const auto sample = to.GetBarriers(layout, shader_read, compute, ImageSubresourceRange {0, 1, 1, 1});
		const auto copy = to.GetBarriers(layout, vk::AccessFlagBits2::eTransferRead, transfer, {});
		if (!sample.empty() || !copy.empty()) return "compatible image readers produced a barrier";
		const auto write = to.GetBarriers(layout, vk::AccessFlagBits2::eTransferWrite, transfer, {});
		if (write.size() != 1 || write[0].oldLayout != layout || write[0].newLayout != layout ||
		    (write[0].srcStageMask & (compute | transfer)) != (compute | transfer) ||
		    (write[0].srcAccessMask & (shader_read | vk::AccessFlagBits2::eTransferRead)) !=
		        (shader_read | vk::AccessFlagBits2::eTransferRead)) {
			return "the next writer did not wait for readers of every layer";
		}
	}
	return nullptr;
}

struct LayerFormat {
	vk::Format             host;
	Prospero::BufferFormat guest;
};

const char* CheckLargerRequestOverGpuWrites(GraphicContext& graphics, uint64_t address,
                                            LayerFormat cached_format, LayerFormat requested_format,
                                            uint32_t requested_levels) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 64;
	constexpr uint32_t Height = 4;
	constexpr uint32_t CachedLayers = 4;
	constexpr uint32_t RequestedLayers = 6;
	constexpr uint32_t CachedWords = CachedLayers * Width * Height;
	constexpr uint32_t RequestedWords = RequestedLayers * Width * Height;
	const auto layered = [address](LayerFormat format, uint32_t levels, uint32_t layers) {
		ImageInfo info;
		info.data.address = address;
		info.pixel_format = format.host;
		info.guest_format = format.guest;
		info.extent = vk::Extent3D {Width, Height, 1};
		info.pitch = Width;
		info.resources = {levels, layers};
		info.UpdateSize();
		return info;
	};
	const auto cached_info = layered(cached_format, 1, CachedLayers);
	const auto requested_info = layered(requested_format, requested_levels, RequestedLayers);
	const bool keeps = requested_levels == 1;
	if (requested_info.data.size > GuestBytes / 8) return "the layered image does not fit its guest range";
	const std::vector<uint32_t> guest(requested_info.data.size / sizeof(uint32_t), FillValue);
	if (!Libs::LibKernel::Memory::TryWriteBacking(address, guest.data(), requested_info.data.size)) {
		return "could not write the guest backing";
	}

	std::vector<uint32_t> written(CachedWords);
	for (uint32_t i = 0; i < CachedWords; ++i) {
		written[i] = ImageValue + i;
	}
	const std::array cached_copies {vk::BufferImageCopy {
	    0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, CachedLayers}, {}, cached_info.extent}};
	const std::array requested_copies {vk::BufferImageCopy {
	    0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, RequestedLayers}, {}, requested_info.extent}};
	Buffer initial(graphics, scheduler, MemoryUsage::Upload, 0, vk::BufferUsageFlagBits::eTransferSrc,
	               CachedWords * sizeof(uint32_t));
	std::memcpy(initial.Mapped().data(), written.data(), CachedWords * sizeof(uint32_t));
	initial.Flush(0, CachedWords * sizeof(uint32_t));
	const auto cached = TextureCacheTestAccess::Create(textures, cached_info);
	textures.GetImage(cached).Upload(cached_copies, initial.Handle(), 0, CachedWords * sizeof(uint32_t));
	textures.MarkGpuWritten(cached);

	TextureCache::ImageDesc desc {.info = requested_info};
	desc.view_info.format = requested_info.pixel_format;
	const auto found = textures.FindImage(desc);
	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                RequestedWords * sizeof(uint32_t));
	bool kept_gpu_write = false;
	uint32_t found_layers = 0;
	if (found) {
		textures.UpdateImage(found);
		auto& image = textures.GetImage(found);
		kept_gpu_write = image.IsGpuModified();
		found_layers = image.info.resources.layers;
		image.Download(requested_copies, readback.Handle(), 0, RequestedWords * sizeof(uint32_t));
	}
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	(void)buffers.DropFreedRange(address, requested_info.data.size);
	if (found_layers != RequestedLayers) return "the larger request found no image with its layers";
	readback.Invalidate(0, RequestedWords * sizeof(uint32_t));
	std::vector<uint32_t> actual(RequestedWords);
	std::memcpy(actual.data(), readback.Mapped().data(), RequestedWords * sizeof(uint32_t));
	for (uint32_t i = 0; i < CachedWords; ++i) {
		if (actual[i] != (keeps ? written[i] : FillValue)) {
			return keeps ? "a request for more layers dropped the GPU-written layers"
			             : "an image with fewer levels was copied into the request's layers";
		}
	}
	for (uint32_t i = CachedWords; i < RequestedWords; ++i) {
		if (actual[i] != FillValue) return "the added layers were not loaded from guest memory";
	}
	if (kept_gpu_write != keeps) {
		return keeps ? "the image that kept the GPU-written layers is not marked GPU-written"
		             : "the image loaded from guest memory is marked GPU-written";
	}
	return nullptr;
}

const char* CheckLargerRequestOverInvalidatedWrites(GraphicContext& graphics, uint64_t address, uint64_t limit,
                                                    LayerFormat cached_format, LayerFormat requested_format,
                                                    uint32_t samples) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	auto& buffers = renderer.GetBufferCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 32;
	constexpr uint32_t Height = 4;
	constexpr uint32_t CachedLayers = 4;
	constexpr uint32_t RequestedLayers = 6;
	constexpr uint32_t CachedWords = CachedLayers * Width * Height;
	constexpr uint32_t RequestedWords = RequestedLayers * Width * Height;
	const auto layered = [address, samples](LayerFormat format, uint32_t layers) {
		ImageInfo info;
		info.data.address = address;
		info.pixel_format = format.host;
		info.guest_format = format.guest;
		info.extent = vk::Extent3D {Width, Height, 1};
		info.tile_mode = samples == 1 ? Prospero::TileMode::kLinear : Prospero::TileMode::kRenderTarget;
		info.pitch = samples == 1 ? Width : 0;
		info.samples = samples;
		info.resources = {1, layers};
		info.UpdateSize();
		return info;
	};
	const auto cached_info = layered(cached_format, CachedLayers);
	const auto requested_info = layered(requested_format, RequestedLayers);
	if (requested_info.data.size > limit) return "the layered image does not fit its guest range";
	std::vector<uint32_t> guest(requested_info.data.size / sizeof(uint32_t), FillValue);
	if (!Libs::LibKernel::Memory::TryWriteBacking(address, guest.data(), requested_info.data.size)) {
		return "could not write the guest backing";
	}

	const auto cached = TextureCacheTestAccess::Create(textures, cached_info);
	{
		auto& image = textures.GetImage(cached);
		const auto native = scheduler.Current().Handle();
		image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
		const vk::ClearColorValue clear {.float32 = {std::array<float, 4> {1.0f, 0.5f, 0.25f, 1.0f}}};
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, CachedLayers};
		native.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &clear, 1, &range);
	}
	textures.MarkGpuWritten(cached);
	std::fill(guest.begin(), guest.begin() + cached_info.data.size / sizeof(uint32_t), CpuValue);
	if (!Libs::LibKernel::Memory::TryWriteBacking(address, guest.data(), cached_info.data.size)) {
		return "could not write the guest backing";
	}
	(void)textures.InvalidateMemory(address, cached_info.data.size);
	const auto& invalidated = textures.GetImage(cached);
	const bool stale = invalidated.IsGpuModified() && invalidated.IsDefinitelyCpuDirty();

	TextureCache::ImageDesc desc {.info = requested_info};
	desc.view_info.format = requested_info.pixel_format;
	const auto found = textures.FindImage(desc);
	const std::array requested_copies {vk::BufferImageCopy {
	    0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, RequestedLayers}, {}, requested_info.extent}};
	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                RequestedWords * sizeof(uint32_t));
	uint32_t found_layers = 0;
	if (found) {
		auto& image = textures.GetImage(found);
		found_layers = image.info.resources.layers;
		if (samples == 1) {
			textures.UpdateImage(found);
			image.Download(requested_copies, readback.Handle(), 0, RequestedWords * sizeof(uint32_t));
		}
	}
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	(void)buffers.DropFreedRange(address, requested_info.data.size);
	if (!stale) return "the guest write did not invalidate the GPU-written image";
	if (found_layers != RequestedLayers) return "the larger request found no image with its layers";
	if (samples != 1) return nullptr;
	readback.Invalidate(0, RequestedWords * sizeof(uint32_t));
	std::vector<uint32_t> actual(RequestedWords);
	std::memcpy(actual.data(), readback.Mapped().data(), RequestedWords * sizeof(uint32_t));
	for (uint32_t i = 0; i < CachedWords; ++i) {
		if (actual[i] != CpuValue) return "a request for more layers kept GPU writes over a newer guest write";
	}
	for (uint32_t i = CachedWords; i < RequestedWords; ++i) {
		if (actual[i] != FillValue) return "the added layers were not loaded from guest memory";
	}
	return nullptr;
}

}

const char* CheckAdoptedStencilKeepsContent(GraphicContext& graphics, uint64_t address, bool gpu_written,
                                            Prospero::TileMode mode) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 64;
	constexpr uint32_t Height = 32;
	constexpr uint64_t StencilBytes = uint64_t {Width} * Height;
	constexpr uint64_t DepthOffset = 0x1000;
	std::array<uint8_t, StencilBytes> guest_bytes {};
	std::array<uint8_t, StencilBytes> gpu_bytes {};
	for (uint32_t i = 0; i < StencilBytes; ++i) {
		guest_bytes[i] = static_cast<uint8_t>(i * 7u % 251u + 1u);
		gpu_bytes[i] = static_cast<uint8_t>(i * 13u % 241u + 3u);
	}
	if (!Libs::LibKernel::Memory::TryWriteBacking(address, guest_bytes.data(), StencilBytes)) {
		return "could not write the stencil backing";
	}
	ImageInfo info;
	info.data.address = address;
	info.pixel_format = vk::Format::eR8Uint;
	info.guest_format = Prospero::BufferFormat::k8UInt;
	info.extent = vk::Extent3D {Width, Height, 1};
	info.pitch = Width;
	info.bytes_per_block = 1;
	info.tile_mode = mode;
	info.UpdateSize();
	const auto id = TextureCacheTestAccess::Create(textures, info);
	TextureCache::ImageDesc texture {.info = info};
	texture.view_info.format = info.pixel_format;
	if (!textures.FindTexture(id, texture)) return "could not bind the 8-bit image as a texture";
	Buffer written(graphics, scheduler, MemoryUsage::Upload, 0, vk::BufferUsageFlagBits::eTransferSrc,
	               StencilBytes);
	if (gpu_written) {
		std::memcpy(written.Mapped().data(), gpu_bytes.data(), StencilBytes);
		written.Flush(0, StencilBytes);
		const std::array copies {vk::BufferImageCopy {
		    0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {}, info.extent}};
		textures.GetImage(id).Upload(copies, written.Handle(), 0, StencilBytes);
		textures.MarkGpuWritten(id);
	}

	ImageInfo depth_info;
	depth_info.data.address = address + DepthOffset;
	depth_info.pixel_format = vk::Format::eD32SfloatS8Uint;
	depth_info.guest_format = Prospero::BufferFormat::k32Float;
	depth_info.extent = info.extent;
	depth_info.pitch = Width;
	depth_info.bytes_per_block = sizeof(float);
	depth_info.stencil = GuestRange {address, info.data.size};
	depth_info.UpdateSize();
	const auto depth_id = TextureCacheTestAccess::Create(textures, depth_info);
	TextureCache::ImageDesc desc {.info = depth_info};
	desc.type = TextureCache::BindingType::DepthTarget;
	desc.view_info.format = depth_info.pixel_format;
	desc.view_info.type = vk::ImageViewType::e2D;
	desc.view_info.aspect = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
	desc.view_info.base_level = 0;
	desc.view_info.level_count = 1;
	desc.view_info.base_layer = 0;
	desc.view_info.layer_count = 1;
	desc.view_info.usage = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	ImageId stencil_id {};
	(void)textures.FindDepthTarget(depth_id, desc, &stencil_id);
	const bool carried = gpu_written && mode == Prospero::TileMode::kLinear;
	const char* failure = nullptr;
	if (stencil_id != id) {
		failure = "the depth target did not take the 8-bit image as its stencil plane";
	} else if (gpu_written && !carried && textures.GetImage(stencil_id).IsGpuModified()) {
		failure = "the stencil plane kept the GPU-modified flag of an image whose content it did not carry";
	}

	Buffer readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                StencilBytes);
	const std::array stencil_copy {vk::BufferImageCopy {
	    0, 0, 0, {vk::ImageAspectFlagBits::eStencil, 0, 0, 1}, {}, info.extent}};
	textures.GetImage(depth_id).Download(stencil_copy, readback.Handle(), 0, StencilBytes);
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	if (failure != nullptr) return failure;
	readback.Invalidate(0, StencilBytes);
	const auto& expected = carried ? gpu_bytes : guest_bytes;
	if (std::memcmp(readback.Mapped().data(), expected.data(), StencilBytes) != 0) {
		if (carried) return "the stencil plane lost the GPU-written content of the 8-bit image it took over";
		return gpu_written ? "the stencil plane did not get the guest content of a GPU-written image with another tile mode"
		                   : "the stencil plane lost the guest content of the 8-bit image it took over";
	}
	return nullptr;
}

const char* CheckAliasedCandidateColorClear(GraphicContext& graphics) {
	RenderContext renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Width = 32;
	constexpr uint32_t Slice = 4096;
	constexpr uint64_t MetaOffset = 0x40000;
	constexpr uint64_t Bytes = 0x80000;
	const auto direct_size = static_cast<int64_t>(sceKernelGetDirectMemorySize());
	int64_t phys = -1;
	if (sceKernelAllocateDirectMemory(0, direct_size, Bytes, 0, 0, &phys) != 0 || phys < 0) {
		return "could not allocate direct memory for aliased candidate DCC clear";
	}
	void* mapped1 = nullptr;
	void* mapped2 = nullptr;
	if (sceKernelMapDirectMemory(&mapped1, Bytes, CpuReadWrite | GpuReadWrite, 0, phys, 0) != 0 || mapped1 == nullptr ||
	    sceKernelMapDirectMemory(&mapped2, Bytes, CpuReadWrite | GpuReadWrite, 0, phys, 0) != 0 || mapped2 == nullptr) {
		return "could not map direct memory twice for aliased candidate DCC clear";
	}
	const auto va1 = reinterpret_cast<uint64_t>(mapped1);
	const auto va2 = reinterpret_cast<uint64_t>(mapped2);
	const auto meta1 = va1 + MetaOffset;
	const auto meta2 = va2 + MetaOffset;

	uint64_t stamp = 0;
	uint64_t data_stamp = 0;
	uint64_t meta_stamp = 0;
	if (Libs::LibKernel::Memory::SoleBackingStamp(va1, 0x10000, &stamp) != Libs::LibKernel::Memory::BackingShare::Aliased ||
	    Libs::LibKernel::Memory::SoleBackingStamp(meta1, Slice, &stamp) != Libs::LibKernel::Memory::BackingShare::Aliased ||
	    Libs::LibKernel::Memory::BackingStamp(va1, 0x10000, &data_stamp) != Libs::LibKernel::Memory::BackingShare::Aliased ||
	    Libs::LibKernel::Memory::BackingStamp(meta1, Slice, &meta_stamp) != Libs::LibKernel::Memory::BackingShare::Aliased) {
		return "BackingStamp did not report aliased direct memory";
	}

	TextureCache::ImageDesc desc {};
	desc.info.data.address = va1;
	desc.info.pixel_format = vk::Format::eR8G8B8A8Unorm;
	desc.info.guest_format = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.extent = vk::Extent3D {Width, Width, 1};
	desc.info.resources.layers = 1;
	desc.info.UpdateSize();
	desc.info.metadata.kind = ImageMetadataKind::Dcc;
	desc.info.metadata.range = {meta1, Slice};
	desc.view_info.format = desc.info.pixel_format;
	desc.view_info.type = vk::ImageViewType::e2D;
	desc.view_info.layer_count = 1;
	desc.candidate = true;

	std::array<uint8_t, Slice> codes {};
	codes.fill(0x00);
	Libs::LibKernel::Memory::WriteBacking(meta1, codes.data(), codes.size());
	const auto id = textures.FindImage(desc);
	auto& image = textures.GetImage(id);
	const auto initial = image.write_count;
	const char* failure = nullptr;
	bool fast_cpu = false;
	TextureCache::ColorClearWatchAliases watch_aliases {};
	uint64_t watch_first = 0;
	uint64_t watch_end = 0;
	if (initial != 1) {
		failure = "aliased candidate DCC clear did not perform initial clear";
	} else if (!textures.ColorClearApplied(id, desc, nullptr, nullptr, nullptr, nullptr, &fast_cpu, nullptr,
	                                        &watch_aliases) ||
	           !fast_cpu || watch_aliases.count != 1 || watch_aliases.ranges[0].address != meta2 ||
	           watch_aliases.ranges[0].size != Slice || !renderer.WatchedSpan(meta2, Slice, &watch_first, &watch_end)) {
		failure = "aliased candidate DCC clear did not report ColorClearApplied";
	}
	const auto read_barriers = image.GetBarriers(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead,
	                                             vk::PipelineStageFlagBits2::eFragmentShader, std::nullopt);
	if (!read_barriers.empty()) {
		vk::DependencyInfo read_dependency {};
		read_dependency.setImageMemoryBarriers(read_barriers);
		scheduler.Current().Handle().pipelineBarrier2(read_dependency);
	}
	fast_cpu = false;
	watch_aliases = {};
	if (failure == nullptr &&
	    (!textures.ColorClearApplied(id, desc, nullptr, nullptr, nullptr, nullptr, &fast_cpu, nullptr,
	                                 &watch_aliases) ||
	     !fast_cpu || watch_aliases.count != 1 || textures.FindImage(desc) != id || image.write_count != initial)) {
		failure = "aliased candidate DCC clear repeated GPU clear after read-only layout barrier";
	}

	codes.fill(0xc0);
	Libs::LibKernel::Memory::WriteBacking(meta2, codes.data(), codes.size());
	const bool faulted_alias = renderer.HandleFault(PageFaultAccess::Write, meta2);
	if (failure == nullptr && (!faulted_alias || textures.ColorClearApplied(id, desc))) {
		failure = "aliased candidate DCC clear ignored silent metadata write through second mapping";
	}
	(void)textures.FindImage(desc);
	if (failure == nullptr && image.write_count != initial + 1) {
		failure = "aliased candidate DCC clear did not re-clear after alias metadata write";
	}

	constexpr uint64_t DownloadBytes = uint64_t {Width} * Width * sizeof(uint32_t);
	Buffer output(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst, DownloadBytes);
	const std::array copies {vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
	                                              {}, desc.info.extent}};
	image.Download(copies, output.Handle(), 0, DownloadBytes);
	scheduler.Finish();
	output.Invalidate(0, DownloadBytes);
	const auto* pixels = reinterpret_cast<const uint32_t*>(output.Mapped().data());
	if (failure == nullptr &&
	    !std::all_of(pixels, pixels + Width * Width, [](uint32_t pixel) { return pixel == 0xffffffffu; })) {
		failure = "aliased candidate DCC clear produced wrong cleared texels after alias write";
	}

	void* unrelated = nullptr;
	if (failure == nullptr &&
	    (sceKernelMapFlexibleMemory(&unrelated, 0x4000, CpuReadWrite, 0) != 0 || unrelated == nullptr ||
	     sceKernelMunmap(reinterpret_cast<uint64_t>(unrelated), 0x4000) != 0)) {
		failure = "could not exercise unrelated BackingEpoch bump";
	}
	fast_cpu = false;
	watch_aliases = {};
	if (failure == nullptr &&
	    (!textures.ColorClearApplied(id, desc, nullptr, nullptr, nullptr, nullptr, &fast_cpu, nullptr,
	                                 &watch_aliases) ||
	     !fast_cpu || watch_aliases.count != 1)) {
		failure = "aliased candidate DCC clear lost reuse across unrelated BackingEpoch change";
	}

	auto& buffers = renderer.GetBufferCache();
	(void)buffers.ObtainRange(meta2, Slice, true, false);
	buffers.FillBuffer(meta2, Slice, 0xc0c0c0c0u, false);
	if (failure == nullptr &&
	    (!buffers.IsRegionGpuModified(meta2, Slice) || buffers.IsRegionGpuModified(meta1, Slice))) {
		failure = "aliased candidate DCC clear test did not mark only alias mapping GPU-modified";
	}
	(void)textures.FindImage(desc);
	fast_cpu = false;
	watch_aliases = {};
	if (failure == nullptr &&
	    (!textures.ColorClearApplied(id, desc, nullptr, nullptr, nullptr, nullptr, &fast_cpu, nullptr,
	                                 &watch_aliases) ||
	     !fast_cpu || watch_aliases.count != 1 || watch_aliases.ranges[0].address != meta2)) {
		failure = "aliased candidate DCC clear failed with pre-existing GPU-modified alias";
	}
	buffers.FillBuffer(meta2, Slice, 0x00000000u, false);
	auto gpu_fail = TextureCache::ColorClearFailReason::None;
	fast_cpu = false;
	watch_aliases = {};
	if (failure == nullptr &&
	    (textures.ColorClearApplied(id, desc, nullptr, &gpu_fail, nullptr, nullptr, &fast_cpu, nullptr,
	                                &watch_aliases) ||
	     gpu_fail != TextureCache::ColorClearFailReason::GpuOwned)) {
		failure = "aliased candidate DCC clear ignored new GPU write on alias mapping";
	}
	scheduler.Finish();
	BufferCacheTestAccess::DiscardGpuWrites(buffers, meta2, Slice);
	(void)buffers.DropFreedRange(meta2, Slice);

	if (sceKernelMunmap(va2, Bytes) != 0 && failure == nullptr) {
		failure = "could not unmap second direct memory alias";
	}
	uint64_t after_unmap_stamp = 0;
	if (failure == nullptr &&
	    (Libs::LibKernel::Memory::BackingStamp(meta1, Slice, &after_unmap_stamp) !=
	         Libs::LibKernel::Memory::BackingShare::Sole ||
	     after_unmap_stamp == meta_stamp || textures.ColorClearApplied(id, desc))) {
		failure = "aliased candidate DCC clear kept stale stamps after alias unmap";
	}
	scheduler.Finish();
	renderer.UnmapMemory(va2, Bytes);
	renderer.UnmapMemory(va1, Bytes);
	if (sceKernelMunmap(va1, Bytes) != 0 && failure == nullptr) {
		failure = "could not unmap primary direct memory mapping";
	}
	if (sceKernelReleaseDirectMemory(phys, Bytes) != 0 && failure == nullptr) {
		failure = "could not release direct memory for aliased candidate DCC clear";
	}
	return failure;
}

const char* CheckTiledImageLazyReadback(GraphicContext& graphics) {
	constexpr uint64_t MapBytes = 0x30000;
	void* mapped_ptr = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped_ptr, MapBytes, CpuReadWrite, 0) != 0 || mapped_ptr == nullptr) {
		return "could not map guest backing for tiled lazy readback";
	}
	const auto mapped = reinterpret_cast<uint64_t>(mapped_ptr);
	const auto addr0  = (mapped + 0xffffu) & ~uint64_t {0xffffu};
	const auto addr1  = addr0 + 0x10000u;
	if (addr1 + 0x10000u > mapped + MapBytes) {
		(void)sceKernelMunmap(mapped, MapBytes);
		return "aligned tiled slots exceeded mapped guest backing";
	}

	std::vector<uint16_t> sentinel(0x20000u / sizeof(uint16_t), 0xbeefu);
	Libs::LibKernel::Memory::WriteBacking(addr0, sentinel.data(), sentinel.size() * sizeof(uint16_t));

	TextureCache::ImageDesc desc {};
	desc.info.data.address      = addr0;
	desc.info.pixel_format      = vk::Format::eR16G16B16A16Sfloat;
	desc.info.guest_format      = Prospero::BufferFormat::k16_16_16_16Float;
	desc.info.tile_mode         = Prospero::TileMode::kRenderTarget;
	desc.info.extent            = vk::Extent3D {9u, 1u, 1u};
	desc.info.pitch             = 9u;
	desc.info.resources.levels  = 1u;
	desc.info.resources.layers  = 1u;
	desc.info.UpdateSize();
	desc.type             = TextureCache::BindingType::RenderTarget;
	desc.view_info.format = desc.info.pixel_format;
	desc.view_info.usage  = vk::ImageUsageFlagBits::eColorAttachment;

	if (!desc.info.IsTiled() || desc.info.data.size != 0x10000u) {
		(void)sceKernelMunmap(mapped, MapBytes);
		return "tiled test image descriptor did not match expected 64 KiB layout";
	}

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto&            gpu       = renderer.GetGpu();
		auto&            scheduler = renderer.GetCommandScheduler();
		auto&            textures  = renderer.GetTextureCache();
		CommandProcessor producer(renderer, 0);

		bool armed0 = false;
		gpu.SendCommandSync([&] {
			renderer.MapMemory(mapped, MapBytes);
			producer.Reset();
			scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
			(void)renderer.InvalidateMemory(mapped, MapBytes);
			const auto id = textures.FindImage(desc);
			(void)textures.FindRenderTarget(id, desc);
			armed0 = id && textures.GetImage(id).readback_begin != 0u &&
			         textures.MayHoldLazyReadbackPages(addr0, desc.info.data.size);
			if (armed0) {
				auto& image = textures.GetImage(id);
				const auto command = scheduler.Current().Handle();
				image.Transit(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, {}, command);
				const vk::ClearColorValue clear {std::array<float, 4> {0.5f, 0.25f, 0.75f, 1.0f}};
				const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
				command.clearColorImage(image.backing.image, image.TransferDstLayout(), &clear, 1u, &range);
				textures.MarkGpuWritten(id);
			}
		});
		if (!armed0) {
			failure = "tiled GPU-written image did not arm lazy readback";
		}

		if (failure == nullptr) {
			textures.FlushLazyReadback(addr0, 1u);
			if (textures.MayHoldLazyReadbackPages(addr0, desc.info.data.size)) {
				failure = "FlushLazyReadback did not disarm tiled image";
			}
		}

		if (failure == nullptr) {
			std::array<uint16_t, 4> pixel0 {};
			std::array<uint16_t, 4> pixel8 {};
			const std::array<uint16_t, 4> expected {0x3800u, 0x3400u, 0x3a00u, 0x3c00u};
			if (!Libs::LibKernel::Memory::TryReadBacking(addr0, pixel0.data(), sizeof(pixel0)) ||
			    !Libs::LibKernel::Memory::TryReadBacking(addr0 + 0x2100u, pixel8.data(), sizeof(pixel8)) ||
			    pixel0 != expected || pixel8 != expected) {
				failure = "tiled lazy readback did not write swizzled texels to guest backing";
			}
		}

		if (failure == nullptr) {
			desc.info.data.address = addr1;
			bool armed1_before = false;
			bool armed1_after  = false;
			gpu.SendCommandSync([&] {
				const auto id1 = textures.FindImage(desc);
				(void)textures.FindRenderTarget(id1, desc);
				armed1_before = id1 && textures.GetImage(id1).readback_begin != 0u &&
				                textures.MayHoldLazyReadbackPages(addr1, desc.info.data.size);
			});
			(void)textures.InvalidateMemory(addr1, 1u);
			gpu.SendCommandSync([&] {
				const auto id2 = textures.FindImage(desc);
				(void)textures.FindRenderTarget(id2, desc);
				armed1_after = id2 && textures.GetImage(id2).readback_begin != 0u &&
				               textures.MayHoldLazyReadbackPages(addr1, desc.info.data.size);
			});
			if (!armed1_before || !armed1_after) {
				failure = "CPU write invalidation promoted tiled lazy readback into eager download";
			}
		}

		if (failure == nullptr) {
			bool deferred_ok       = false;
			bool rearmed_ok        = false;
			bool kept_after_gc     = false;
			bool drained_after_gc  = false;
			bool flushed_ok        = false;
			bool rearmed_post_flush = false;
			gpu.SendCommandSync([&] {
				textures.InvalidateMemoryFromGPU(addr1, desc.info.data.size, TextureCache::BufferWrite::Exact);
				const auto id = textures.FindImage(desc);
				deferred_ok = id && textures.GetImage(id).readback_begin != 0u &&
				              textures.GetImage(id).readback_disarm_pending &&
				              !textures.HasGpuWrittenImages(addr1, desc.info.data.size);
				if (deferred_ok) {
					(void)textures.FindRenderTarget(id, desc);
					rearmed_ok = textures.GetImage(id).readback_begin != 0u &&
					             !textures.GetImage(id).readback_disarm_pending &&
					             textures.HasGpuWrittenImages(addr1, desc.info.data.size);
				}
				if (rearmed_ok) {
					for (int i = 0; i < 4; ++i) {
						textures.RunGarbageCollector();
					}
					kept_after_gc = textures.GetImage(id).readback_begin != 0u &&
					                !textures.GetImage(id).readback_disarm_pending &&
					                textures.HasGpuWrittenImages(addr1, desc.info.data.size);
				}
				if (kept_after_gc) {
					textures.InvalidateMemoryFromGPU(addr1, desc.info.data.size, TextureCache::BufferWrite::Exact);
					for (int i = 0; i < 3; ++i) {
						textures.RunGarbageCollector();
					}
					drained_after_gc = textures.GetImage(id).readback_begin == 0u &&
					                   !textures.GetImage(id).readback_disarm_pending &&
					                   !textures.MayHoldLazyReadbackPages(addr1, desc.info.data.size);
				}
				if (drained_after_gc) {
					const auto id_again = textures.FindImage(desc);
					(void)textures.FindRenderTarget(id_again, desc);
					textures.InvalidateMemoryFromGPU(addr1, desc.info.data.size, TextureCache::BufferWrite::Exact);
				}
			});
			if (!deferred_ok) {
				failure = "InvalidateMemoryFromGPU did not defer lazy readback disarm";
			} else if (!rearmed_ok) {
				failure = "rewriting tiled image did not cancel pending deferred lazy disarm";
			} else if (!kept_after_gc) {
				failure = "GC disarmed a tiled image whose deferred disarm had been cancelled";
			} else if (!drained_after_gc) {
				failure = "GC did not drain expired deferred lazy disarm";
			} else {
				textures.FlushLazyReadback(addr1, 1u, true);
				flushed_ok = !textures.MayHoldLazyReadbackPages(addr1, desc.info.data.size);
				gpu.SendCommandSync([&] {
					const auto id = textures.FindImage(desc);
					(void)textures.FindRenderTarget(id, desc);
					rearmed_post_flush = id && textures.GetImage(id).readback_begin != 0u &&
					                     textures.MayHoldLazyReadbackPages(addr1, desc.info.data.size);
				});
				if (!flushed_ok) {
					failure = "FlushLazyReadback did not disarm pending deferred lazy disarm";
				} else if (!rearmed_post_flush) {
					failure = "FlushLazyReadback on deferred-disarm image promoted it to eager download";
				}
			}
		}

		gpu.SendCommandSync([&] {
			scheduler.Finish();
			renderer.UnmapMemory(mapped, MapBytes);
		});
	}

	if (sceKernelMunmap(mapped, MapBytes) != 0 && failure == nullptr) {
		failure = "could not unmap tiled lazy readback guest backing";
	}
	return failure;
}

const char* CheckTiledLazyReadbackKeepsCompletionWrites(GraphicContext& graphics) {
	constexpr uint64_t MapBytes = 0x40000u;
	void* mapped_ptr = nullptr;
	if (sceKernelMapFlexibleMemory(&mapped_ptr, MapBytes, CpuReadWrite, 0) != 0 || mapped_ptr == nullptr) {
		return "could not map occlusion completion ordering backing";
	}
	const auto mapped = reinterpret_cast<uint64_t>(mapped_ptr);
	const auto addr0  = (mapped + 0xffffu) & ~uint64_t {0xffffu};
	if (addr0 + 0x10000u > mapped + MapBytes) {
		(void)sceKernelMunmap(mapped, MapBytes);
		return "aligned occlusion completion slot exceeded mapped backing";
	}

	std::vector<uint16_t> sentinel(0x10000u / sizeof(uint16_t), 0xbeefu);
	Libs::LibKernel::Memory::WriteBacking(addr0, sentinel.data(), sentinel.size() * sizeof(uint16_t));

	TextureCache::ImageDesc desc {};
	desc.info.data.address      = addr0;
	desc.info.pixel_format      = vk::Format::eR16G16B16A16Sfloat;
	desc.info.guest_format      = Prospero::BufferFormat::k16_16_16_16Float;
	desc.info.tile_mode         = Prospero::TileMode::kRenderTarget;
	desc.info.extent            = vk::Extent3D {9u, 1u, 1u};
	desc.info.pitch             = 9u;
	desc.info.resources.levels  = 1u;
	desc.info.resources.layers  = 1u;
	desc.info.UpdateSize();
	desc.type             = TextureCache::BindingType::RenderTarget;
	desc.view_info.format = desc.info.pixel_format;
	desc.view_info.usage  = vk::ImageUsageFlagBits::eColorAttachment;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto&            gpu       = renderer.GetGpu();
		auto&            scheduler = renderer.GetCommandScheduler();
		auto&            textures  = renderer.GetTextureCache();
		auto&            queries   = renderer.GetOcclusionQueries();
		CommandProcessor producer(renderer, 0);
		if (!queries.Enabled()) {
			(void)sceKernelMunmap(mapped, MapBytes);
			return "occlusion completion ordering test needs an occlusion query pool";
		}

		bool     armed     = false;
		uint64_t dump_tick = 0;
		gpu.SendCommandSync([&] {
			renderer.MapMemory(mapped, MapBytes);
			producer.Reset();
			scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
			(void)renderer.InvalidateMemory(mapped, MapBytes);
			const auto id = textures.FindImage(desc);
			(void)textures.FindRenderTarget(id, desc);
			armed = id && textures.GetImage(id).readback_begin != 0u &&
			        textures.MayHoldLazyReadbackPages(addr0, desc.info.data.size);
			if (armed) {
				auto& image = textures.GetImage(id);
				const auto command = scheduler.Current().Handle();
				image.Transit(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, {}, command);
				const vk::ClearColorValue clear {std::array<float, 4> {0.5f, 0.25f, 0.75f, 1.0f}};
				const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
				command.clearColorImage(image.backing.image, image.TransferDstLayout(), &clear, 1u, &range);
				textures.MarkGpuWritten(id);
				dump_tick = scheduler.CurrentTick();
				queries.Dump(scheduler, addr0);
			}
			scheduler.Finish();
			if (dump_tick != 0u) {
				scheduler.WaitPriorityOperations(dump_tick);
			}
		});
		gpu.SendUrgentCommandSync([&] {}, false);
		gpu.SendCommandSync([&] { scheduler.Finish(); });
		if (!armed) {
			failure = "tiled image in occlusion completion test did not arm lazy readback";
		} else if (textures.MayHoldLazyReadbackPages(addr0, desc.info.data.size)) {
			failure = "occlusion completion write did not flush and disarm tiled image";
		}

		const std::array<uint16_t, 4> expected {0x3800u, 0x3400u, 0x3a00u, 0x3c00u};
		if (failure == nullptr) {
			for (uint32_t db = 0; db < OcclusionCounters::DbCount; ++db) {
				uint64_t qword = 0;
				if (!Libs::LibKernel::Memory::TryReadBacking(addr0 + db * OcclusionCounters::DbStride,
				                                            &qword, sizeof(qword)) ||
				    (qword & OcclusionCounters::ReadyBit) == 0u) {
					failure = "tiled lazy readback overwrote newer occlusion completion write";
					break;
				}
			}
		}

		if (failure == nullptr) {
			std::array<uint16_t, 4> gap_pixel {};
			std::array<uint16_t, 4> pixel8 {};
			if (!Libs::LibKernel::Memory::TryReadBacking(addr0 + sizeof(uint64_t), gap_pixel.data(),
			                                            sizeof(gap_pixel)) ||
			    !Libs::LibKernel::Memory::TryReadBacking(addr0 + 0x2100u, pixel8.data(), sizeof(pixel8)) ||
			    gap_pixel != expected || pixel8 != expected) {
				failure = "tiled lazy readback did not publish bytes uncovered by occlusion dump";
			}
		}

		if (failure == nullptr) {
			gpu.SendCommandSync([&] {
				const auto id = textures.FindImage(desc);
				(void)textures.FindRenderTarget(id, desc);
				auto& image = textures.GetImage(id);
				const auto command = scheduler.Current().Handle();
				image.Transit(image.TransferDstLayout(), vk::AccessFlagBits2::eTransferWrite, {}, command);
				const vk::ClearColorValue clear {std::array<float, 4> {0.5f, 0.25f, 0.75f, 1.0f}};
				const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
				command.clearColorImage(image.backing.image, image.TransferDstLayout(), &clear, 1u, &range);
				textures.MarkGpuWritten(id);
			});
			textures.FlushLazyReadback(addr0, 1u);
			std::array<uint16_t, 4> pixel0 {};
			if (!Libs::LibKernel::Memory::TryReadBacking(addr0, pixel0.data(), sizeof(pixel0)) ||
			    pixel0 != expected) {
				failure = "newer tiled GPU clear did not overwrite older completion write on readback";
			}
		}

		gpu.SendCommandSync([&] {
			scheduler.Finish();
			renderer.UnmapMemory(mapped, MapBytes);
		});
	}

	if (sceKernelMunmap(mapped, MapBytes) != 0 && failure == nullptr) {
		failure = "could not unmap occlusion completion ordering backing";
	}
	return failure;
}

extern "C" int RunKytyImageWriteBackAliasTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	auto& graphics = gpu.graphics;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_image_write_back_alias: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (graphics.mirror_size == 0) {
		graphics.mirror_size = 32 * GuestMirror::WindowSize;
	}
	if (!graphics.CreateAllocator()) {
		std::fputs("kyty_shim_image_write_back_alias: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_image_write_back_alias: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address = reinterpret_cast<uint64_t>(guest);
	auto failure = CheckLayerTransfers(graphics, address);
	if (failure == nullptr) {
		failure = CheckSampledBcNeighbors(graphics, address);
	}
	if (failure == nullptr) {
		failure = CheckWriteBackOrder(graphics, address);
	}
	if (failure == nullptr) {
		failure = CheckWriteBackRefreshesBufferCopy(graphics, address + GuestBytes / 4);
	}
	for (const auto mode: {Prospero::TileMode::kLinear, Prospero::TileMode::kStandard4KB}) {
		for (const bool fill: {false, true}) {
			if (failure == nullptr) {
				failure = CheckPartialBufferWrite(graphics, address + GuestBytes / 2, mode, fill);
			}
		}
	}
	constexpr LayerFormat Words {vk::Format::eR32Uint, Prospero::BufferFormat::k32UInt};
	constexpr LayerFormat Bytes {vk::Format::eR8G8B8A8Unorm, Prospero::BufferFormat::k8_8_8_8UNorm};
	constexpr LayerFormat SwappedBytes {vk::Format::eB8G8R8A8Unorm, Prospero::BufferFormat::k8_8_8_8UNorm};
	if (failure == nullptr) {
		failure = CheckLargerRequestOverGpuWrites(graphics, address + GuestBytes / 8 * 5, Words, Bytes, 1);
	}
	if (failure == nullptr) {
		failure = CheckLargerRequestOverGpuWrites(graphics, address + GuestBytes / 8 * 6, SwappedBytes, Bytes, 1);
	}
	if (failure == nullptr) {
		failure = CheckLargerRequestOverGpuWrites(graphics, address + GuestBytes / 8 * 5, Words, Bytes, 2);
	}
	if (failure == nullptr) {
		failure = CheckLargerRequestOverInvalidatedWrites(graphics, address + GuestBytes / 8 * 5, GuestBytes / 8,
		                                                  SwappedBytes, Bytes, 1);
	}
	if (failure == nullptr) {
		constexpr uint64_t Mapped = MultisampleGuestBytes + MultisampleAlignment;
		void* multisample_guest = nullptr;
		if (sceKernelMapFlexibleMemory(&multisample_guest, Mapped, CpuReadWrite, 0) != 0 ||
		    multisample_guest == nullptr) {
			failure = "could not map the multisample backing";
		} else {
			const auto mapped = reinterpret_cast<uint64_t>(multisample_guest);
			const auto aligned = (mapped + MultisampleAlignment - 1) & ~(MultisampleAlignment - 1);
			failure = CheckLargerRequestOverInvalidatedWrites(graphics, aligned, MultisampleGuestBytes,
			                                                  SwappedBytes, Bytes, 4);
			if (sceKernelMunmap(mapped, Mapped) != 0 && failure == nullptr) {
				failure = "could not unmap the multisample backing";
			}
		}
	}
	if (failure == nullptr) {
		failure = CheckRangePicksLatestWrite(graphics, address + GuestBytes / 8 * 7);
	}
	if (failure == nullptr) {
		void* depth_guest = nullptr;
		if (sceKernelMapFlexibleMemory(&depth_guest, DepthGuestBytes, CpuReadWrite, 0) != 0 || depth_guest == nullptr) {
			failure = "could not map the depth backing";
		} else {
			const auto depth_address = reinterpret_cast<uint64_t>(depth_guest);
			failure = CheckLayeredColorClear(graphics, depth_address);
			if (failure == nullptr) failure = CheckAppliedColorClearDedup(graphics, depth_address + 0x80000);
			if (failure == nullptr) failure = CheckRepeatedDetile(graphics, depth_address);
			if (failure == nullptr) failure = CheckHtileClearBeforeRead(graphics, depth_address);
			if (failure == nullptr) failure = CheckFilledMetaClearReachesBind(graphics, depth_address);
			if (sceKernelMunmap(depth_address, DepthGuestBytes) != 0 && failure == nullptr) {
				failure = "could not unmap the depth backing";
			}
		}
	}
	if (failure == nullptr) {
		void* stencil_guest = nullptr;
		if (sceKernelMapFlexibleMemory(&stencil_guest, StencilGuestBytes, CpuReadWrite, 0) != 0 || stencil_guest == nullptr) {
			failure = "could not map the stencil backing";
		} else {
			const auto stencil_address = reinterpret_cast<uint64_t>(stencil_guest);
			constexpr uint64_t Case = StencilGuestBytes / 3;
			failure = CheckAdoptedStencilKeepsContent(graphics, stencil_address, false, Prospero::TileMode::kLinear);
			if (failure == nullptr) {
				failure = CheckAdoptedStencilKeepsContent(graphics, stencil_address + Case, true, Prospero::TileMode::kLinear);
			}
			if (failure == nullptr) {
				failure = CheckAdoptedStencilKeepsContent(graphics, stencil_address + 2 * Case, true,
				                                          Prospero::TileMode::kStandard4KB);
			}
			if (sceKernelMunmap(stencil_address, StencilGuestBytes) != 0 && failure == nullptr) {
				failure = "could not unmap the stencil backing";
			}
		}
	}
	if (failure == nullptr) {
		failure = CheckSharedBackingFill(graphics);
	}
	if (failure == nullptr) {
		failure = CheckAliasedCandidateColorClear(graphics);
	}
	if (failure == nullptr) {
		failure = CheckTiledImageLazyReadback(graphics);
	}
	if (failure == nullptr) {
		failure = CheckTiledLazyReadbackKeepsCompletionWrites(graphics);
	}
	if (sceKernelMunmap(address, GuestBytes) != 0) {
		std::fputs("kyty_shim_image_write_back_alias: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failure != nullptr) {
		std::fprintf(stderr, "kyty_shim_image_write_back_alias: FAILED: %s\n", failure);
		return 1;
	}
	std::puts("kyty_shim_image_write_back_alias: ok");
	return 0;
}
