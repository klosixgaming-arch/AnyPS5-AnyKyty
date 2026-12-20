#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/guestMappingSpace.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct ImageHeapHeldTestAccess {
	static uint32_t LiveSlot(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		for (const auto& [key, slot]: heap.m_index) {
			if (key.value == value) return slot;
		}
		return 0u;
	}
	static ImageId BoundImage(const ImageHeap& heap, const ShaderRecompiler::IR::DescriptorValue& value) {
		const auto slot = LiveSlot(heap, value);
		return slot != 0u ? heap.m_elements[slot].image : ImageId {};
	}
	static size_t   HeldCount(const ImageHeap& heap) { return heap.m_held.size(); }
	static bool     CanReuseHeld(ImageHeap& heap) {
		return heap.m_held.size() == 1u && heap.RangeUnchanged(heap.m_held.front());
	}
	static uint64_t HeldSkips(const ImageHeap& heap) { return heap.m_rebind_stats.held_skips; }
	static uint64_t HeldScans(const ImageHeap& heap) { return heap.m_rebind_stats.held_scans; }
	static uint64_t Resolves(const ImageHeap& heap) { return heap.m_cost_total.resolves + heap.m_cost.resolves; }
};

}

namespace {

using namespace Libs::Graphics;
namespace IR = ShaderRecompiler::IR;

int         g_failures = 0;
const char* g_name     = "kyty_shim_table_texture_formats";
bool        g_verbose  = false;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	g_failures++;
}

struct Texture {
	uint64_t               address  = 0;
	Prospero::BufferFormat format   = Prospero::BufferFormat::k8_8_8_8UNorm;
	Prospero::TileMode     tile     = Prospero::TileMode::kStandard64KB;
	uint32_t               width    = 64;
	uint32_t               height   = 64;
	uint32_t               max_mip  = 0;
	Prospero::ImageType    type     = Prospero::ImageType::kColor2D;
	uint32_t               layers   = 1;
	uint32_t               swizzle  = 0;
};

IR::DescriptorValue Value(const Texture& texture) {
	IR::DescriptorValue value {.dword_count = 8u};
	const auto width  = texture.width - 1u;
	const auto height = texture.height - 1u;
	value.dwords[0]   = static_cast<uint32_t>(texture.address >> 8u);
	value.dwords[1]   = static_cast<uint32_t>((texture.address >> 40u) & 0xffu) |
	                  (static_cast<uint32_t>(texture.format) << 20u) | ((width & 3u) << 30u);
	value.dwords[2] = ((width >> 2u) & 0xfffu) | (height << 14u);
	const bool single = texture.format == Prospero::BufferFormat::k16UNorm ||
	                    texture.format == Prospero::BufferFormat::k32Float;
	const auto swizzle = texture.swizzle != 0u ? texture.swizzle : single ? 0x204u : 0xfacu;
	value.dwords[3] = swizzle | (texture.max_mip << 16u) |
	                  (static_cast<uint32_t>(texture.tile) << 20u) |
	                  (static_cast<uint32_t>(texture.type) << 28u);
	value.dwords[4] = texture.layers - 1u;
	value.dwords[5] = texture.max_mip << 4u;
	return value;
}

IR::ImageResource Sampled(bool depth_compare, bool array) {
	IR::ImageResource resource;
	resource.resource_class = IR::ImageResourceClass::Sampled;
	resource.read           = true;
	resource.numeric_class  = Prospero::TextureNumericClass::Float;
	resource.dimension      = array ? ShaderRecompiler::Decoder::ImageDimension::Dim2DArray
	                                : ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	resource.depth_compare  = depth_compare;
	return resource;
}

enum class Path { HeapTable, TypedHeap, PipelineTable, Exact };

const char* PathName(Path path) {
	switch (path) {
		case Path::HeapTable: return "image heap table";
		case Path::TypedHeap: return "typed image heap";
		case Path::PipelineTable: return "pipeline table";
		case Path::Exact: return "exact path";
	}
	return "";
}

struct Outcome {
	bool       bound    = false;
	bool       declined = false;
	vk::Format image_format {};
	vk::Format view_format {};
	uint32_t   width  = 0;
	uint32_t   height = 0;
	uint32_t   levels = 0;
	uint32_t   layers = 0;
	bool       depth  = false;
};

struct Fixture {
	GraphicContext&  graphics;
	uint64_t         address;
	uint64_t         bytes;
	uint64_t         next;
	RenderContext    renderer;
	CommandProcessor processor;
	std::vector<ImageId> held;

	Fixture(GraphicContext& graphics, uint64_t address, uint64_t bytes)
	    : graphics(graphics), address(address), bytes(bytes), next(address), renderer(graphics),
	      processor(renderer, 0) {
		renderer.MapMemory(address, bytes);
		processor.Reset();
		renderer.GetCommandScheduler().Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	}

	~Fixture() {
		for (const auto id: held) renderer.GetTextureCache().GetImage(id).heap_refs.store(0u, std::memory_order_relaxed);
		renderer.GetCommandScheduler().Finish();
		renderer.UnmapMemory(address, bytes);
	}

	uint64_t Region() {
		constexpr uint64_t RegionBytes = 0x80000u;
		const auto         region      = next;
		next += RegionBytes;
		Check(next <= address + bytes, "the test regions fit in the guest backing");
		return region;
	}

	TextureBinding Resolve(Path path, const IR::ImageResource& root, const Texture& texture) {
		auto&      executor = renderer.GetRenderExecutor();
		auto       value    = Value(texture);
		switch (path) {
			case Path::HeapTable: {
				const auto profile = IR::ImageTableHeapProfile(root, false);
				return executor.ResolveTexture(IR::ImageTableHeapResource(profile, value), value, true);
			}
			case Path::TypedHeap: {
				const auto kind = IR::ImageHeapKind(root, value);
				return executor.ResolveTexture(IR::ImageHeapResource(root, kind), value);
			}
			case Path::PipelineTable: return executor.ResolveTexture(root, value, true);
			case Path::Exact: return executor.ResolveTexture(root, value);
		}
		return {};
	}

	Outcome Describe(const TextureBinding& binding) {
		Outcome outcome;
		outcome.declined = binding.declined;
		if (!binding.image_id) return outcome;
		auto&       image = renderer.GetTextureCache().GetImage(binding.image_id);
		const auto& info  = image.info;
		outcome.bound        = true;
		outcome.image_format = info.pixel_format;
		outcome.view_format  = binding.desc.view_info.format;
		outcome.width        = info.extent.width;
		outcome.height       = info.extent.height;
		outcome.levels       = info.resources.levels;
		outcome.layers       = info.resources.layers;
		outcome.depth        = info.IsDepth();
		return outcome;
	}

	ImageId DepthTarget(uint64_t at, vk::Format format, Prospero::BufferFormat guest, uint32_t bytes_per_element,
	                    uint32_t width, uint32_t height, uint32_t layers) {
		TextureCache::ImageDesc desc {};
		desc.type                 = TextureCache::BindingType::DepthTarget;
		desc.info.data            = {at, 0};
		desc.info.pixel_format    = format;
		desc.info.guest_format    = guest;
		desc.info.type            = Prospero::ImageType::kColor2D;
		desc.info.extent          = vk::Extent3D {width, height, 1};
		desc.info.resources       = {1, layers};
		desc.info.bytes_per_block = bytes_per_element;
		desc.info.samples         = 1;
		desc.info.tile_mode       = Prospero::TileMode::kDepth;
		desc.info.UpdateSize();
		desc.view_info.format      = format;
		desc.view_info.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
		desc.view_info.aspect      = vk::ImageAspectFlagBits::eDepth;
		desc.view_info.level_count = 1;
		desc.view_info.layer_count = layers;
		desc.view_info.usage       = vk::ImageUsageFlagBits::eDepthStencilAttachment;
		auto&      textures = renderer.GetTextureCache();
		const auto id       = textures.FindImage(desc);
		(void)textures.FindDepthTarget(id, desc, nullptr, {1.0f, 0});
		return id;
	}
};

struct Scenario {
	const char*                                    name;
	IR::ImageResource                              root;
	Texture                                        texture;
	std::function<void(Fixture&, const Texture&)> setup;
};

std::string Show(const Outcome& outcome) {
	if (!outcome.bound) return outcome.declined ? "null (declined view)" : "null";
	char text[192];
	std::snprintf(text, sizeof(text), "%s image %s view %s %ux%u %ux%u",
	              outcome.depth ? "depth" : "color", vk::to_string(outcome.image_format).c_str(),
	              vk::to_string(outcome.view_format).c_str(), outcome.width, outcome.height, outcome.levels,
	              outcome.layers);
	return text;
}

bool Same(const Outcome& table, const Outcome& exact) {
	return table.bound == exact.bound && table.view_format == exact.view_format && table.width == exact.width &&
	       table.height == exact.height && table.levels == exact.levels && table.layers == exact.layers &&
	       (table.image_format == exact.image_format || table.depth);
}

void Run(Fixture& fixture, const Scenario& scenario) {
	const auto resolve = [&](Path path) {
		auto texture    = scenario.texture;
		texture.address = fixture.Region();
		if (scenario.setup) scenario.setup(fixture, texture);
		const auto outcome = fixture.Describe(fixture.Resolve(path, scenario.root, texture));
		if (g_verbose) std::printf("%s: %s, %s: %s\n", g_name, scenario.name, PathName(path), Show(outcome).c_str());
		return outcome;
	};
	const auto exact = resolve(Path::Exact);
	Check(exact.bound, std::string(scenario.name) + ": the exact path binds the texture");
	for (const auto path: {Path::HeapTable, Path::TypedHeap, Path::PipelineTable}) {
		if (path == Path::HeapTable && scenario.root.numeric_class != Prospero::TextureNumericClass::Float) continue;
		if (path == Path::TypedHeap) {
			auto       value = Value(scenario.texture);
			const auto kinds = IR::GenericHeapKinds(scenario.root);
			Check(std::ranges::find(kinds, IR::ImageHeapKind(scenario.root, value)) != kinds.end(),
			      std::string(scenario.name) + ": the typed image heap has a fixed arm for the texture");
		}
		const auto table = resolve(path);
		Check(Same(table, exact), std::string(scenario.name) + ": the " + PathName(path) + " binds " + Show(table) +
		                              " where the exact path binds " + Show(exact));
	}
}

void WriteGuest(Fixture& fixture, uint64_t address, uint64_t bytes, uint16_t seed) {
	std::vector<uint16_t> words(bytes / sizeof(uint16_t));
	for (size_t i = 0; i < words.size(); ++i) words[i] = static_cast<uint16_t>(seed + i * 7u);
	Libs::LibKernel::Memory::WriteBacking(address, words.data(), bytes);
	(void)fixture.renderer.InvalidateMemory(address, bytes);
}

std::vector<uint16_t> ReadImage(Fixture& fixture, ImageId id, uint32_t width, uint32_t height) {
	auto&          textures  = fixture.renderer.GetTextureCache();
	auto&          scheduler = fixture.renderer.GetCommandScheduler();
	const uint64_t bytes     = static_cast<uint64_t>(width) * height * sizeof(uint16_t);
	textures.UpdateImage(id);
	Buffer readback(fixture.graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	                bytes);
	const std::array region {vk::BufferImageCopy {0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {},
	                                              vk::Extent3D {width, height, 1}}};
	textures.GetImage(id).Download(region, readback.Handle(), 0, bytes);
	const auto tick = scheduler.CurrentTick();
	scheduler.Wait(tick);
	scheduler.WaitPriorityOperations(tick);
	readback.Invalidate(0, bytes);
	std::vector<uint16_t> texels(static_cast<size_t>(width) * height);
	std::memcpy(texels.data(), readback.Mapped().data(), bytes);
	return texels;
}

void CheckHeldExtents(Fixture& fixture, const IR::ImageResource& root) {
	for (const bool gpu_written: {false, true}) {
		const Texture texture {.address = fixture.Region(), .format = Prospero::BufferFormat::k16UNorm};
		auto          reference = texture;
		reference.address       = fixture.Region();
		auto other              = texture;
		other.width             = 128u;
		other.height            = 128u;
		auto&      textures = fixture.renderer.GetTextureCache();
		const auto held     = fixture.Resolve(Path::Exact, root, other);
		Check(static_cast<bool>(held.image_id), "the heap image of another extent binds");
		if (!held.image_id) continue;
		const auto bytes = held.desc.info.data.size;
		auto&      owner = textures.GetImage(held.image_id);
		owner.heap_refs.store(1u, std::memory_order_relaxed);
		fixture.held.push_back(held.image_id);
		if (gpu_written) {
			owner.usage.render_target = true;
			owner.MarkGpuModified();
		}
		WriteGuest(fixture, texture.address, bytes, 0x1234u);
		const auto binding = fixture.Resolve(Path::HeapTable, root, texture);
		if (g_verbose) {
			std::printf("%s: R16Unorm beside a %s heap image of another extent, %s: %s\n", g_name,
			            gpu_written ? "GPU-written" : "clean", PathName(Path::HeapTable),
			            Show(fixture.Describe(binding)).c_str());
		}
		if (gpu_written) {
			Check(!binding.image_id, "a GPU-written heap image of another extent still holds its address");
			textures.UpdateImage(held.image_id);
			Check(!textures.GetImage(held.image_id).IsGpuModified(),
			      "full CPU upload clears gpu-modified state on held image");
			const auto after = fixture.Resolve(Path::HeapTable, root, texture);
			Check(after.image_id && after.image_id != held.image_id,
			      "the texture binds its own image once the held image is refreshed by CPU write");
			continue;
		}
		Check(binding.image_id && binding.image_id != held.image_id,
		      "the texture binds its own image beside a clean heap image of another extent");
		if (!binding.image_id) continue;
		WriteGuest(fixture, reference.address, bytes, 0x1234u);
		const auto exact = fixture.Resolve(Path::Exact, root, reference).image_id;
		Check(static_cast<bool>(exact), "the reference texture binds");
		if (!exact) continue;
		const auto first = ReadImage(fixture, exact, texture.width, texture.height);
		Check(ReadImage(fixture, binding.image_id, texture.width, texture.height) == first,
		      "the coexisting texture holds the same texels as the exact path");
		WriteGuest(fixture, texture.address, bytes, 0x9876u);
		WriteGuest(fixture, reference.address, bytes, 0x9876u);
		const auto again = fixture.Resolve(Path::HeapTable, root, texture);
		const auto second_exact = fixture.Resolve(Path::Exact, root, reference).image_id;
		Check(again.image_id && second_exact, "both textures bind again after the guest write");
		if (!again.image_id || !second_exact) continue;
		const auto second = ReadImage(fixture, second_exact, texture.width, texture.height);
		Check(second != first, "the guest write changes the reference texels");
		Check(ReadImage(fixture, again.image_id, texture.width, texture.height) == second,
		      "the coexisting texture refreshes after the guest write");
		Check(textures.GetImage(held.image_id).registered, "the heap image of another extent stays in place");
	}
}

void CheckNonAttachmentViewUsage(Fixture& fixture, const IR::ImageResource& color) {
	const auto at = fixture.Region();
	const Texture rgba {.address = at, .format = Prospero::BufferFormat::k8_8_8_8UNorm, .max_mip = 0};
	const auto    base_binding = fixture.Resolve(Path::Exact, color, rgba);
	Check(static_cast<bool>(base_binding.image_id), "RGBA8 base image binds for aliased view test");
	if (base_binding.image_id) {
		auto&      textures = fixture.renderer.GetTextureCache();
		auto&      image    = textures.GetImage(base_binding.image_id);
		const bool has_color_usage =
		    static_cast<bool>(image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment);
		Check(has_color_usage, "RGBA8 base image includes color attachment usage");
		const Texture rgb9e5 {.address = at, .format = Prospero::BufferFormat::k9_9_9_5Float, .max_mip = 0};
		const auto    alias_binding = fixture.Resolve(Path::Exact, color, rgb9e5);
		Check(alias_binding.image_id == base_binding.image_id,
		      "E5B9G9R9 view reuses the RGBA8 backing image");
		Check(alias_binding.desc.view_info.format == vk::Format::eE5B9G9R9UfloatPack32,
		      "E5B9G9R9 alias preserves the requested view format");
		const auto rgb9e5_features =
		    fixture.graphics.GetFormatProperties(vk::Format::eE5B9G9R9UfloatPack32).optimalTilingFeatures;
		const auto rgb9e5_usage = ImageViewOps::NonStorageViewUsage(image.backing.usage, rgb9e5_features);
		if (!(rgb9e5_features & vk::FormatFeatureFlagBits::eColorAttachment)) {
			Check(!(rgb9e5_usage & vk::ImageUsageFlagBits::eColorAttachment),
			      "NonStorageViewUsage clears color attachment usage for E5B9G9R9");
		}
		Check(static_cast<bool>(rgb9e5_usage & vk::ImageUsageFlagBits::eSampled),
		      "NonStorageViewUsage keeps sampled usage for E5B9G9R9");
		Check(!(rgb9e5_usage & vk::ImageUsageFlagBits::eStorage),
		      "NonStorageViewUsage strips storage usage from non-storage views");
		Check(static_cast<bool>(image.FindView(alias_binding.desc.view_info)),
		      "E5B9G9R9 view creates cleanly over a color-attachment RGBA8 image");
	}

	Check(ImageViewOps::NonStorageViewUsage(
	          vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eDepthStencilAttachment |
	              vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT,
	          vk::FormatFeatureFlagBits::eSampledImage) == vk::ImageUsageFlagBits::eSampled,
	      "NonStorageViewUsage strips feedback loop usage when no attachment usage remains");

	const auto at2 = fixture.Region();
	const Texture r8_unorm {.address = at2, .format = Prospero::BufferFormat::k8UNorm, .max_mip = 0};
	const auto    r8_base = fixture.Resolve(Path::Exact, color, r8_unorm);
	Check(static_cast<bool>(r8_base.image_id), "R8Unorm base image binds for sRGB view test");
	const auto r8_srgb_features = fixture.graphics.GetFormatProperties(vk::Format::eR8Srgb).optimalTilingFeatures;
	if (r8_base.image_id && (r8_srgb_features & vk::FormatFeatureFlagBits::eSampledImage)) {
		auto& image = fixture.renderer.GetTextureCache().GetImage(r8_base.image_id);
		if (!(r8_srgb_features & vk::FormatFeatureFlagBits::eColorAttachment)) {
			Check(!(ImageViewOps::NonStorageViewUsage(image.backing.usage, r8_srgb_features) &
			        vk::ImageUsageFlagBits::eColorAttachment),
			      "NonStorageViewUsage clears color attachment usage for R8Srgb");
		}
		auto srgb_view   = r8_base.desc.view_info;
		srgb_view.format = vk::Format::eR8Srgb;
		Check(static_cast<bool>(image.FindView(srgb_view)),
		      "R8Srgb view creates cleanly over a color-attachment R8Unorm image");
	}
}

void CheckMultiOverlapHeld(GraphicContext& graphics, uint64_t address, uint64_t bytes,
                           const IR::ImageResource& color, bool bc) {
	auto  renderer_owner  = std::make_unique<RenderContext>(graphics);
	auto& renderer        = *renderer_owner;
	renderer.MapMemory(address, bytes);
	auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
	auto& processor       = *processor_owner;
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	const auto data     = (address + 0xffffu) & ~uint64_t {0xffffu};

	const Texture holder_tex {.address = data, .format = Prospero::BufferFormat::k8_8_8_8UNorm};
	auto          holder_val = Value(holder_tex);
	const auto    holder_id =
	    executor.ResolveTexture(IR::ImageHeapResource(color, IR::ImageHeapKind(color, holder_val)), holder_val).image_id;
	Check(static_cast<bool>(holder_id), "multi-overlap held test binds the holder image");
	if (holder_id) textures.GetImage(holder_id).MarkGpuModified();

	const Texture other_tex {.address = data + 0x40000u, .format = Prospero::BufferFormat::k8_8_8_8UNorm};
	auto          other_val = Value(other_tex);
	const auto    other_id =
	    executor.ResolveTexture(IR::ImageHeapResource(color, IR::ImageHeapKind(color, other_val)), other_val).image_id;
	Check(static_cast<bool>(other_id), "multi-overlap held test binds a second image inside the held range");

	const Texture held_tex {.address = data,
	                        .format  = bc ? Prospero::BufferFormat::kBc5UNorm : Prospero::BufferFormat::k8_8_8_8UNorm,
	                        .width   = 1024u,
	                        .height  = 1024u};
	const auto    held_val = Value(held_tex);

	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	std::array        values {holder_val, held_val};
	IR::ImageHeapView view;
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &values, .root = &root, .values = values}, view),
	      "multi-overlap held test admits list");
	heap.Rebind(executor);
	Check(ImageHeapHeldTestAccess::BoundImage(heap, holder_val) == holder_id &&
	          !ImageHeapHeldTestAccess::BoundImage(heap, held_val),
	      "GPU-written holder keeps overlapping large texture held even with multiple overlaps");
	Check(ImageHeapHeldTestAccess::HeldCount(heap) == 1u && ImageHeapHeldTestAccess::CanReuseHeld(heap),
	      "multi-overlap held entry retains its sole_image holder");

	const auto resolves_before   = ImageHeapHeldTestAccess::Resolves(heap);
	const auto held_skips_before = ImageHeapHeldTestAccess::HeldSkips(heap);
	const auto held_scans_before = ImageHeapHeldTestAccess::HeldScans(heap);
	for (uint32_t i = 0; i < 4u; ++i) {
		const Texture unrelated {.address = data + 0x400000u + uint64_t {i} * 0x20000u,
		                         .format  = Prospero::BufferFormat::k8_8_8_8UNorm};
		auto          unrelated_val = Value(unrelated);
		Check(static_cast<bool>(executor.ResolveTexture(
		          IR::ImageHeapResource(color, IR::ImageHeapKind(color, unrelated_val)), unrelated_val)
		                            .image_id),
		      "multi-overlap held test inserts unrelated image outside held bounds");
		heap.Rebind(executor);
	}
	Check(ImageHeapHeldTestAccess::HeldSkips(heap) > held_skips_before &&
	          ImageHeapHeldTestAccess::HeldScans(heap) == held_scans_before &&
	          ImageHeapHeldTestAccess::Resolves(heap) == resolves_before &&
	          !ImageHeapHeldTestAccess::BoundImage(heap, held_val),
	      "unrelated image insertions skip rescanning and re-resolving the multi-overlap held entry");

	if (holder_id) {
		const auto holder_size = textures.GetImage(holder_id).info.data.size;
		textures.InvalidateMemoryFromGPU(data, holder_size);
		Check(!textures.GetImage(holder_id).IsGpuModified(),
		      "InvalidateMemoryFromGPU clears gpu-modified state on holder");
	}
	heap.Rebind(executor);
	Check(ImageHeapHeldTestAccess::Resolves(heap) > resolves_before &&
	          static_cast<bool>(ImageHeapHeldTestAccess::BoundImage(heap, held_val)),
	      "ClearGpuModified via GpuClearedEpoch wakes held scan and binds previously held multi-overlap texture");

	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

void CheckSpeculativeDccClearDoesNotHoldExtent(GraphicContext& graphics, uint64_t address, uint64_t bytes,
                                              const IR::ImageResource& color) {
	auto  renderer_owner  = std::make_unique<RenderContext>(graphics);
	auto& renderer        = *renderer_owner;
	renderer.MapMemory(address, bytes);
	auto  processor_owner = std::make_unique<CommandProcessor>(renderer, 0);
	auto& processor       = *processor_owner;
	processor.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	auto&      heap     = renderer.GetImageHeap();
	auto&      executor = renderer.GetRenderExecutor();
	auto&      textures = renderer.GetTextureCache();
	const auto data     = (address + 0x1ffffu) & ~uint64_t {0xffffu};
	const auto metadata = data + 0x20000u;

	const Texture dcc_tex {.address = data,
	                       .format  = Prospero::BufferFormat::k8_8_8_8UNorm,
	                       .tile    = Prospero::TileMode::kRenderTarget,
	                       .width   = 64u,
	                       .height  = 64u};
	auto          dcc_val = Value(dcc_tex);
	dcc_val.dwords[6]     = (1u << 21u) | static_cast<uint32_t>((metadata >> 8u) << 24u);
	dcc_val.dwords[7]     = static_cast<uint32_t>(metadata >> 16u);
	std::array<uint8_t, 4096> codes;
	codes.fill(0xffu);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());

	const auto dcc_id =
	    executor.ResolveTexture(IR::ImageHeapResource(color, IR::ImageHeapKind(color, dcc_val)), dcc_val).image_id;
	Check(static_cast<bool>(dcc_id), "speculative DCC test binds the initial DCC image");
	if (dcc_id) textures.GetImage(dcc_id).MarkGpuModified();

	const Texture held1 {.address = data, .format = Prospero::BufferFormat::k8_8_8_8UNorm, .width = 128u, .height = 128u};
	const auto    held1_val = Value(held1);
	IR::ImageResource root;
	root.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	std::array        values {dcc_val, held1_val};
	IR::ImageHeapView view;
	heap.BeginDraw();
	Check(heap.AcquireList({.owner = &values, .root = &root, .values = values}, view),
	      "speculative DCC test admits initial list");
	heap.Rebind(executor);
	Check(ImageHeapHeldTestAccess::BoundImage(heap, dcc_val) == dcc_id &&
	          !ImageHeapHeldTestAccess::BoundImage(heap, held1_val),
	      "GPU-modified DCC image holds overlapping extent before CPU overwrite");

	std::vector<uint8_t> pixels(0x10000u, 0x5au);
	Libs::LibKernel::Memory::WriteBacking(data, pixels.data(), pixels.size());
	(void)renderer.InvalidateMemory(data, pixels.size());
	codes.fill(0x00u);
	Libs::LibKernel::Memory::WriteBacking(metadata, codes.data(), codes.size());
	renderer.GetBufferCache().InvalidateMemory(metadata, codes.size());

	heap.Rebind(executor);
	if (dcc_id) {
		const auto& dcc_image = textures.GetImage(dcc_id);
		Check(dcc_image.IsGpuModified() && !dcc_image.HasGpuContent(),
		      "speculative DCC clear after CPU upload sets IsGpuModified without HasGpuContent");
	}
	Check(static_cast<bool>(ImageHeapHeldTestAccess::BoundImage(heap, held1_val)),
	      "held extent unblocks after CPU overwrite of DCC holder");

	Texture held2 {.address = data, .format = Prospero::BufferFormat::k8_8_8_8UNorm, .width = 256u, .height = 256u};
	auto    held2_val = Value(held2);
	const auto profile = IR::ImageTableHeapProfile(color, false);
	const auto direct  = executor.ResolveTexture(IR::ImageTableHeapResource(profile, held2_val), held2_val, true);
	Check(static_cast<bool>(direct.image_id),
	      "speculative DCC clear on existing image does not refuse new extent at same address");

	scheduler.Finish();
	renderer.UnmapMemory(address, bytes);
}

int Replay() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	g_verbose = std::getenv("KYTY_TEST_VERBOSE") != nullptr;
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		std::fprintf(stderr, "%s: %s\n", g_name, unavailable);
		return std::getenv("ANYPS5_REQUIRE_VULKAN") ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) return 1;
	const bool bc = gpu.graphics.physical_device.getFeatures().textureCompressionBC;
	void*              guest = nullptr;
	constexpr uint64_t bytes = 0x4000000u;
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

	const auto color   = Sampled(false, false);
	const auto compare = Sampled(true, false);
	auto uint_color          = color;
	uint_color.numeric_class = Prospero::TextureNumericClass::Uint;
	auto sint_color          = color;
	sint_color.numeric_class = Prospero::TextureNumericClass::Sint;
	const auto texture = [&](Texture value) { return value; };
	const auto exact_first = [](const IR::ImageResource& root) {
		return [root](Fixture& fixture, const Texture& value) {
			(void)fixture.Resolve(Path::Exact, root, value);
		};
	};
	const auto target = [](vk::Format format, Prospero::BufferFormat guest_format, uint32_t element, uint32_t layers) {
		return [=](Fixture& fixture, const Texture& value) {
			(void)fixture.DepthTarget(value.address, format, guest_format, element, value.width, value.height,
			                          layers);
		};
	};

	std::vector<Scenario> scenarios {
	    {"R16Uint with mips", uint_color,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UInt, .max_mip = 6, .swizzle = 0x204u}), {}},
	    {"R16Sint with mips", sint_color,
	     texture({.address = base, .format = Prospero::BufferFormat::k16SInt, .max_mip = 6, .swizzle = 0x204u}), {}},
	    {"R16Unorm alone", color, texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .max_mip = 6}), {}},
	    {"R16Unorm over itself", color,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .max_mip = 6}), exact_first(color)},
	    {"R16Unorm over a D16 target", color,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .tile = Prospero::TileMode::kDepth}),
	     target(vk::Format::eD16Unorm, Prospero::BufferFormat::k16UNorm, 2u, 1u)},
	    {"R16Unorm with mips over a D16 target", color,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .tile = Prospero::TileMode::kDepth,
	              .max_mip = 3}),
	     target(vk::Format::eD16Unorm, Prospero::BufferFormat::k16UNorm, 2u, 1u)},
	    {"D32Sfloat over a D32 target", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k32Float, .tile = Prospero::TileMode::kDepth}),
	     target(vk::Format::eD32Sfloat, Prospero::BufferFormat::k32Float, 4u, 1u)},
	    {"D32Sfloat with mips over a D32 target", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k32Float, .tile = Prospero::TileMode::kDepth,
	              .max_mip = 3}),
	     target(vk::Format::eD32Sfloat, Prospero::BufferFormat::k32Float, 4u, 1u)},
	    {"D32Sfloat array over a smaller D32 target", Sampled(true, true),
	     texture({.address = base, .format = Prospero::BufferFormat::k32Float, .tile = Prospero::TileMode::kDepth,
	              .type = Prospero::ImageType::kColor2DArray, .layers = 4}),
	     target(vk::Format::eD32Sfloat, Prospero::BufferFormat::k32Float, 4u, 1u)},
	    {"D32Sfloat over an R32Sfloat texture", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k32Float, .max_mip = 6}), exact_first(color)},
	    {"D32Sfloat over a depth-tiled R32Sfloat texture", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k32Float, .tile = Prospero::TileMode::kDepth}),
	     exact_first(color)},
	    {"D16Unorm over an R16Unorm texture", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .max_mip = 6}), exact_first(color)},
	    {"D16Unorm over a D16 target", compare,
	     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .tile = Prospero::TileMode::kDepth}),
	     target(vk::Format::eD16Unorm, Prospero::BufferFormat::k16UNorm, 2u, 1u)},
	};
	const auto heap_image = [](const IR::ImageResource& root, uint32_t width, uint32_t height) {
		return [=](Fixture& fixture, const Texture& value) {
			auto other   = value;
			other.width  = width;
			other.height = height;
			const auto id = fixture.Resolve(Path::Exact, root, other).image_id;
			if (!id) return;
			fixture.renderer.GetTextureCache().GetImage(id).heap_refs.store(1u, std::memory_order_relaxed);
			fixture.held.push_back(id);
		};
	};
	scenarios.push_back({"R16Unorm beside a clean heap image of another extent", color,
	                     texture({.address = base, .format = Prospero::BufferFormat::k16UNorm, .max_mip = 6}),
	                     heap_image(color, 128u, 128u)});
	if (bc) {
		scenarios.push_back({"Bc3SrgbBlock with mips", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc3Srgb, .max_mip = 6}), {}});
		scenarios.push_back({"Bc6HUfloatBlock with mips", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc6UFloat, .max_mip = 6}), {}});
		scenarios.push_back({"Bc6HSfloatBlock with mips", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc6SFloat, .max_mip = 6}), {}});
		scenarios.push_back({"Bc7SrgbBlock with mips", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc7Srgb, .max_mip = 6}), {}});
		scenarios.push_back({"Bc1RgbaSrgbBlock beside a clean heap image of another extent", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc1Srgb, .max_mip = 6}),
		                     heap_image(color, 128u, 128u)});
		scenarios.push_back({"Bc1RgbaSrgbBlock alone", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc1Srgb, .max_mip = 6}), {}});
		scenarios.push_back({"Bc1RgbaSrgbBlock over itself", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc1Srgb, .max_mip = 6}),
		                     exact_first(color)});
		scenarios.push_back({"Bc1RgbaSrgbBlock over its unorm view", color,
		                     texture({.address = base, .format = Prospero::BufferFormat::kBc1Srgb, .max_mip = 6}),
		                     [color](Fixture& fixture, const Texture& value) {
			                     auto unorm   = value;
			                     unorm.format = Prospero::BufferFormat::kBc1UNorm;
			                     (void)fixture.Resolve(Path::Exact, color, unorm);
		                     }});
	} else {
		std::printf("%s: no BC texture support, BC cases skipped\n", g_name);
	}
	{
		auto  fixture_owner = std::make_unique<Fixture>(gpu.graphics, base, bytes - (base - mapped));
		auto& fixture       = *fixture_owner;
		for (const auto& scenario: scenarios) Run(fixture, scenario);
		CheckHeldExtents(fixture, color);
		CheckNonAttachmentViewUsage(fixture, color);
		for (const auto path: {Path::HeapTable, Path::PipelineTable}) {
			const Texture deeper {.address = fixture.Region(),
			                      .format  = Prospero::BufferFormat::k32Float,
			                      .tile    = Prospero::TileMode::kDepth,
			                      .max_mip = 3};
			const auto target_id = fixture.DepthTarget(deeper.address, vk::Format::eD32Sfloat,
			                                           Prospero::BufferFormat::k32Float, 4u, 64u, 64u, 1u);
			auto& textures = fixture.renderer.GetTextureCache();
			textures.GetImage(target_id).binding.is_target = true;
			const auto binding = fixture.Resolve(path, compare, deeper);
			auto&      target  = textures.GetImage(target_id);
			if (g_verbose) {
				std::printf("%s: D32Sfloat with mips over the bound D32 target, %s: %s\n", g_name, PathName(path),
				            Show(fixture.Describe(binding)).c_str());
			}
			Check(!binding.image_id && target.registered && target.info.resources.levels == 1u,
			      std::string("the ") + PathName(path) + " leaves the bound depth target in place");
			target.binding.is_target = false;
		}
	}
	CheckMultiOverlapHeld(gpu.graphics, base, bytes - (base - mapped), color, bc);
	CheckSpeculativeDccClearDoesNotHoldExtent(gpu.graphics, base, bytes - (base - mapped), color);

	Check(sceKernelMunmap(mapped, bytes) == 0, "unmap test backing");
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", g_name);
	return 0;
}

}

extern "C" int RunKytyTableTextureFormatsTest(int, char**) {
	return Replay();
}
