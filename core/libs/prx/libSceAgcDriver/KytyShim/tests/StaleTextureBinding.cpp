#include "RenderExecutorTestAccess.h"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;

constexpr uint64_t GuestBytes      = 0x40000;
constexpr uint64_t CaseBytes       = GuestBytes / 2;
constexpr int      CpuReadWrite    = 0x03;
constexpr uint32_t Width           = 64;
constexpr uint32_t Height          = 64;
constexpr uint32_t IdentitySwizzle = 4u | 5u << 3u | 6u << 6u | 7u << 9u;

void Require(bool value, const std::string& what) {
	if (!value) {
		throw std::runtime_error(what);
	}
}

ShaderRecompiler::IR::DescriptorValue LinearTexture(uint64_t address, uint32_t last_level) {
	const auto                            format = static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm);
	ShaderRecompiler::IR::DescriptorValue value {.dword_count = 8};
	value.dwords[0] = static_cast<uint32_t>(address >> 8u);
	value.dwords[1] = static_cast<uint32_t>(address >> 40u) | format << 20u | ((Width - 1u) & 0x3u) << 30u;
	value.dwords[2] = (Width - 1u) >> 2u | (Height - 1u) << 14u;
	value.dwords[3] = IdentitySwizzle | last_level << 16u | static_cast<uint32_t>(Prospero::TileMode::kLinear) << 20u |
	                  static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u;
	value.dwords[5] = last_level << 4u;
	return value;
}

ShaderRecompiler::IR::ImageResource SampledImage() {
	ShaderRecompiler::IR::ImageResource image;
	image.resource_class = ShaderRecompiler::IR::ImageResourceClass::Sampled;
	image.numeric_class  = Prospero::TextureNumericClass::Float;
	image.dimension      = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	image.read           = true;
	return image;
}

void CheckRebind(GraphicContext& graphics, uint64_t base, bool table) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	auto& executor  = renderer.GetRenderExecutor();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	ShaderModule plain;
	plain.info.stage = ShaderType::Compute;
	plain.info.info.images.push_back(SampledImage());
	auto root           = SampledImage();
	root.table          = 0;
	root.table_capacity = 2;
	ShaderModule tabled;
	tabled.info.stage = ShaderType::Compute;
	tabled.info.info.images.push_back(root);

	const auto                                   address = base;
	const ShaderRecompiler::IR::DescriptorValue  null_value {.dword_count = 8};
	const auto                                   texture_value = LinearTexture(address, 0);
	const ShaderRecompiler::IR::ResourceSnapshot texture {.images = {texture_value}};
	const ShaderRecompiler::IR::ResourceSnapshot texture_table {
	    .images       = {null_value},
	    .image_tables = {std::make_shared<ShaderRecompiler::IR::ImageTableSnapshot>(
	        ShaderRecompiler::IR::ImageTableSnapshot {.slots = {null_value, texture_value}, .slots_id = 1})}};
	const ShaderRecompiler::IR::ResourceSnapshot mipmapped {.images = {LinearTexture(address, 1)}};
	const ShaderRecompiler::IR::ResourceSnapshot unrelated {.images = {LinearTexture(base + CaseBytes / 2, 0)}};
	const ShaderStageRuntime texture_stage = table ? ShaderStageRuntime {&tabled, &texture_table}
	                                               : ShaderStageRuntime {&plain, &texture};
	const ShaderStageRuntime mipmapped_stage {&plain, &mipmapped};
	const ShaderStageRuntime unrelated_stage {&plain, &unrelated};
	PreparedBindings         first;
	PreparedBindings         second;
	PreparedBindings         third;
	const char*              path = table ? "table texture" : "texture";

	executor.PrepareBindings(texture_stage, first);
	const auto binding = [&]() -> TextureBinding& {
		if (!table) {
			return first.images.at(0);
		}
		Require(first.table_slots.size() == 2, "the table texture was not prepared");
		return *first.table_images.at(first.table_slots[1]);
	};
	const auto handed = binding().image_id;
	Require(static_cast<bool>(handed), std::string(path) + ": the texture was not resolved");
	executor.PrepareBindings(mipmapped_stage, second);
	Require(second.images.at(0).image_id && second.images.at(0).image_id != handed,
	        std::string(path) + ": the mipmapped texture at the same address did not replace the texture's image");
	scheduler.Wait(scheduler.CurrentTick());
	scheduler.PopPendingOperations();
	auto other = std::make_unique<RenderExecutor>(renderer);
	other->PrepareBindings(unrelated_stage, third);
	Require(third.images.at(0).image_id == handed,
	        std::string(path) + ": the unrelated texture did not take the freed image slot");
	const auto unrelated_binding = textures.GetImage(handed).binding;
	const auto unrelated_pins    = textures.GetImage(handed).table_pins;
	Require(unrelated_binding.is_bound, std::string(path) + ": the unrelated texture was not bound");
	Require(ImageViewOps::FormatsCompatible(textures.GetImage(handed).backing.format,
	                                        binding().desc.view_info.format),
	        std::string(path) + ": the unrelated texture cannot take a view of the texture's format");

	executor.RebindImages(first);
	const auto& rebound = binding();
	Require(static_cast<bool>(rebound.image_id), std::string(path) + ": RebindImages left the texture unbound");
	auto& image = textures.GetImage(rebound.image_id);
	Require(image.info.data.address == address,
	        std::string(path) + ": RebindImages bound the texture to the unrelated image that took its slot");
	Require(rebound.TableImage() == TableImageRef {rebound.image_id, image.serial},
	        std::string(path) + ": the rebound texture does not carry the serial of its image");
	Require(std::ranges::find(image.views, rebound.image_view, &CachedImageView::view) != image.views.end(),
	        std::string(path) + ": the rebound view is not a view of the texture's image");
	const auto& kept = textures.GetImage(handed);
	Require(kept.binding.is_bound == unrelated_binding.is_bound &&
	            kept.binding.is_target == unrelated_binding.is_target &&
	            kept.binding.needs_rebind == unrelated_binding.needs_rebind &&
	            kept.binding.force_general == unrelated_binding.force_general &&
	            kept.binding.shader_write == unrelated_binding.shader_write && kept.table_pins == unrelated_pins,
	        std::string(path) + ": RebindImages changed the binding state of the unrelated image in the slot");

	RenderExecutorTestAccess::Reset(executor);
	Require(!image.binding.is_bound && kept.binding.is_bound,
	        std::string(path) + ": resetting bindings did not respect the image owners");
	RenderExecutorTestAccess::Reset(*other);
	Require(!kept.binding.is_bound, std::string(path) + ": the replacement binding was not reset");
}

bool SameDescription(const TextureCache::ImageDesc& a, const TextureCache::ImageDesc& b) {
	const auto& x = a.info;
	const auto& y = b.info;
	return x.data == y.data && x.stencil == y.stencil && x.metadata == y.metadata &&
	       x.pixel_format == y.pixel_format && x.guest_format == y.guest_format && x.type == y.type &&
	       x.extent == y.extent && x.resources == y.resources && x.pitch == y.pitch &&
	       x.bytes_per_block == y.bytes_per_block && x.samples == y.samples && x.tile_mode == y.tile_mode &&
	       x.bgra16 == y.bgra16 && x.tiled_slice_stride == y.tiled_slice_stride &&
	       x.linear_slice_stride == y.linear_slice_stride && x.first_tail_level == y.first_tail_level &&
	       a.view_info == b.view_info && a.type == b.type && a.heap == b.heap && a.candidate == b.candidate;
}

void CheckKeptDescription(GraphicContext& graphics, uint64_t base) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& executor  = renderer.GetRenderExecutor();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	ShaderModule plain;
	plain.info.stage = ShaderType::Compute;
	plain.info.info.images.push_back(SampledImage());
	const ShaderRecompiler::IR::ResourceSnapshot texture {.images = {LinearTexture(base, 0)}};
	const ShaderStageRuntime                     stage {&plain, &texture};
	PreparedBindings                             prepared;

	executor.PrepareBindings(stage, prepared);
	Require(static_cast<bool>(prepared.images.at(0).image_id), "kept description: the texture was not resolved");
	Require(prepared.images.at(0).lookup != nullptr && !prepared.images.at(0).reused,
	        "kept description: the first binding did not come from a new lookup");
	executor.RebindImages(prepared);
	RenderExecutorTestAccess::Reset(executor);
	const auto first_revision = prepared.images.at(0).copied_revision;
	Require(prepared.images.at(0).copied_from != nullptr && first_revision != 0,
	        "kept description: the recorded lookup was not noted on the binding");

	for (int pass = 0; pass < 2; ++pass) {
		executor.PrepareBindings(stage, prepared);
		const auto& binding = prepared.images.at(0);
		Require(binding.reused && binding.lookup != nullptr, "kept description: the lookup was not reused");
		Require(binding.copied_from == binding.lookup && binding.copied_revision == binding.lookup->found.revision &&
		            binding.copied_revision == first_revision,
		        "kept description: the reused binding does not carry the revision of its lookup");
		Require(binding.image_id == binding.lookup->found.image.id &&
		            binding.image_serial == binding.lookup->found.image.serial &&
		            binding.image_view == binding.lookup->found.view,
		        "kept description: the reused binding does not hold the image of its lookup");
		Require(SameDescription(binding.desc, binding.lookup->found.desc),
		        "kept description: the kept description differs from the lookup it carries the revision of");
		executor.RebindImages(prepared);
		RenderExecutorTestAccess::Reset(executor);
	}
}

void CheckComputeBindingSets(GraphicContext& graphics, uint64_t base) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& executor = renderer.GetRenderExecutor();

	constexpr size_t                           Programs = 16;
	constexpr uint32_t                         Tables   = 10;
	std::vector<std::unique_ptr<ShaderModule>> modules;
	for (size_t i = 0; i < Programs; ++i) {
		modules.push_back(std::make_unique<ShaderModule>());
		modules.back()->info.stage = ShaderType::Compute;
		modules.back()->info.info.images.push_back(SampledImage());
	}
	std::vector<ShaderRecompiler::IR::ResourceSnapshot> snapshots(Tables);
	for (uint32_t table = 0; table < Tables; ++table) {
		snapshots[table].images = {LinearTexture(base + uint64_t {table} * 0x100u, 0)};
	}
	const auto set = [&](size_t program, uint32_t table) {
		return &executor.ComputeBindings(ShaderStageRuntime {modules.at(program).get(), &snapshots.at(table)});
	};

	auto* const a = set(0, 0);
	auto* const b = set(1, 0);
	Require(a != b, "compute binding sets: two programs share a set");
	Require(set(0, 0) == a && set(1, 0) == b && set(0, 0) == a,
	        "compute binding sets: alternating programs did not find their own sets again");
	auto* const a1 = set(0, 1);
	Require(a1 != a && set(0, 0) == a && set(0, 1) == a1,
	        "compute binding sets: one program alternating between two tables did not keep a set for each");

	std::vector<PreparedBindings*> own;
	for (uint32_t table = 0; table < Tables; ++table) {
		own.push_back(set(2, table));
	}
	Require(set(0, 0) == a && set(1, 0) == b && set(0, 1) == a1,
	        "compute binding sets: a program with many tables evicted the sets of other programs");
	Require(set(2, Tables - 1u) == own.back(), "compute binding sets: the newest table of a program lost its set");

	auto       other = std::make_unique<RenderExecutor>(renderer);
	const auto take  = [&](size_t program) {
		return &other->ComputeBindings(ShaderStageRuntime {modules.at(program).get(), &snapshots.at(0)});
	};
	auto* const large = take(3);
	large->images.resize(2048);
	for (size_t program = 4; program < 11; ++program) {
		(void)take(program);
	}
	for (size_t program = 4; program < 11; ++program) {
		(void)take(program);
	}
	auto* const replaced = take(11);
	Require(replaced == large, "compute binding sets: the least recently used set was not the one replaced");
	Require(replaced->images.capacity() == 0u,
	        "compute binding sets: a set taken over by another program kept the capacity of a large image array");
}

uint64_t ResidentBytes() {
	std::ifstream statm("/proc/self/statm");
	uint64_t      size     = 0;
	uint64_t      resident = 0;
	statm >> size >> resident;
	return resident * 4096u;
}

void CheckTableStateBudget(GraphicContext& graphics, uint64_t base) {
	namespace IR = ShaderRecompiler::IR;
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& executor  = renderer.GetRenderExecutor();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	constexpr uint32_t Programs = 24;
	constexpr uint32_t Capacity = 65536;
	constexpr uint32_t Rounds   = 6;
	constexpr uint32_t Others   = 300;
	auto               root     = SampledImage();
	root.table                  = 0;
	root.table_capacity         = Capacity;
	root.table_descriptor_base  = 1;
	root.descriptor_index       = 0;
	const auto kind             = *IR::DescriptorBindingForImage(root);
	const auto descriptors      = root.table_descriptor_base + root.table_capacity;
	const vk::DescriptorSetLayoutBinding binding {IR::NativeBinding(ShaderType::Compute, kind),
	                                              vk::DescriptorType::eSampledImage, descriptors,
	                                              vk::ShaderStageFlagBits::eCompute};
	const auto set_layout = graphics.device.createDescriptorSetLayout({.bindingCount = 1u, .pBindings = &binding});
	Require(set_layout.result == vk::Result::eSuccess, "table state budget: descriptor set layout");
	DescriptorHeap::RegisterLayout(set_layout.value, std::span(&binding, 1u));
	const auto layout = graphics.device.createPipelineLayout({.setLayoutCount = 1u, .pSetLayouts = &set_layout.value});
	Require(layout.result == vk::Result::eSuccess, "table state budget: pipeline layout");
	const PipelineCache::Pipeline pipeline {.pipeline_layout       = layout.value,
	                                        .descriptor_set_layout = set_layout.value,
	                                        .push_stages           = vk::ShaderStageFlagBits::eCompute};

	auto&              heap        = renderer.GetDescriptorHeap();
	constexpr uint32_t Pools       = 16;
	const auto         before_sets = ResidentBytes();
	std::vector<vk::DescriptorSet> sets;
	for (uint32_t i = 0; i < Pools; ++i) sets.push_back(heap.CommitPersistent(set_layout.value));
	const auto after_sets = ResidentBytes();
	for (const auto set: sets) heap.ReleasePersistent(set);
	const auto per_descriptor =
	    after_sets > before_sets ? static_cast<double>(after_sets - before_sets) / (Pools * double {descriptors}) : 0.0;

	const IR::DescriptorValue        null_value {.dword_count = 8};
	std::vector<IR::DescriptorValue> slots(Capacity, null_value);
	for (uint32_t slot = 1; slot < Capacity; ++slot) {
		slots[slot] = LinearTexture(base + uint64_t {slot % 4u} * Width * Height * 4u, 0);
	}
	std::vector<std::unique_ptr<ShaderModule>> modules;
	std::vector<IR::ResourceSnapshot>          snapshots;
	snapshots.reserve(Programs);
	for (uint32_t program = 0; program < Programs; ++program) {
		auto module                                                        = std::make_unique<ShaderModule>();
		module->info.stage                                                 = ShaderType::Compute;
		module->info.info.images.push_back(root);
		module->info.bindings.descriptor_counts[static_cast<size_t>(kind)] = descriptors;
		module->info.bindings.descriptor_mask                              = uint64_t {1} << static_cast<size_t>(kind);
		modules.push_back(std::move(module));
		snapshots.push_back({.images       = {null_value},
		                     .image_tables = {std::make_shared<IR::ImageTableSnapshot>(
		                         IR::ImageTableSnapshot {.slots = slots, .slots_id = program + 1u})}});
	}
	ShaderModule plain;
	plain.info.stage = ShaderType::Compute;
	plain.info.info.images.push_back(SampledImage());
	const IR::ResourceSnapshot     plain_snapshot {.images = {LinearTexture(base, 0)}};
	const ShaderStageRuntime       plain_stage {&plain, &plain_snapshot};
	PreparedBindings               plain_prepared;
	std::vector<PreparedBindings>  prepared(Programs);
	uint64_t                       reused   = 0;
	uint64_t                       measured = 0;
	std::vector<size_t>            kept;
	for (uint32_t round = 0; round < Rounds; ++round) {
		for (uint32_t program = 0; program < Programs; ++program) {
			RenderExecutorTestAccess::Reset(executor);
			const ShaderStageRuntime stage {modules[program].get(), &snapshots[program]};
			executor.PrepareBindings(stage, prepared[program]);
			if (round >= 2) {
				++measured;
				reused += prepared[program].tables_reused ? 1u : 0u;
			}
			executor.RebindImages(prepared[program]);
			std::array stages {&prepared[program]};
			executor.CommitBindings(scheduler.Current(), vk::PipelineBindPoint::eCompute, pipeline, stages);
			if ((program + 1u) % 8u == 0u) scheduler.Wait(scheduler.CurrentTick());
		}
		for (uint32_t i = 0; i < Others; ++i) {
			RenderExecutorTestAccess::Reset(executor);
			executor.PrepareBindings(plain_stage, plain_prepared);
		}
		kept.push_back(RenderExecutorTestAccess::TableStates(executor));
	}
	RenderExecutorTestAccess::Reset(executor);
	scheduler.Wait(scheduler.CurrentTick());
	std::string rounds;
	for (const auto states: kept) rounds += (rounds.empty() ? "" : ",") + std::to_string(states);
	std::printf("kyty_shim_stale_texture_binding: table state budget: %llu of %llu preparations reused their table state, "
	            "states kept after each round %s; a persistent set of %u descriptors adds %.1f resident bytes per "
	            "descriptor\n",
	            static_cast<unsigned long long>(reused), static_cast<unsigned long long>(measured), rounds.c_str(),
	            descriptors, per_descriptor);
	std::fflush(stdout);
	const auto bytes = RenderExecutorTestAccess::TableStateBytesTotal(executor);
	std::printf("kyty_shim_stale_texture_binding: table state budget: %.1f MiB kept of a 4096 MiB ceiling\n",
	            static_cast<double>(bytes) / double {1u << 20u});
	Require(bytes <= (size_t {4} << 30u), "table state budget: the retained table states passed the 4096 MiB ceiling");
	Require(reused == measured, "table state budget: programs whose states fit the ceiling reuse them every round");
	graphics.device.destroyPipelineLayout(layout.value);
	graphics.device.destroyDescriptorSetLayout(set_layout.value);
}

void CheckColorTargetRebind(GraphicContext& graphics, uint64_t base) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	auto& executor  = renderer.GetRenderExecutor();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	ShaderModule plain;
	plain.info.stage = ShaderType::Compute;
	plain.info.info.images.push_back(SampledImage());
	const ShaderRecompiler::IR::ResourceSnapshot texture {.images = {LinearTexture(base, 0)}};
	const ShaderRecompiler::IR::ResourceSnapshot mipmapped {.images = {LinearTexture(base, 1)}};
	const ShaderRecompiler::IR::ResourceSnapshot unrelated {
	    .images = {LinearTexture(base + CaseBytes / 2, 0)}};
	const ShaderStageRuntime texture_stage {&plain, &texture};
	const ShaderStageRuntime mipmapped_stage {&plain, &mipmapped};
	const ShaderStageRuntime unrelated_stage {&plain, &unrelated};
	PreparedBindings first;
	PreparedBindings second;
	PreparedBindings third;

	executor.PrepareBindings(texture_stage, first);
	RenderColorInfo target;
	target.desc                 = first.images.at(0).desc;
	target.desc.type            = TextureCache::BindingType::RenderTarget;
	target.desc.view_info.usage = vk::ImageUsageFlagBits::eColorAttachment;
	target.image_id             = textures.FindImage(target.desc);
	Require(static_cast<bool>(target.image_id), "color target: the target was not resolved");
	target.image_serial = textures.GetImage(target.image_id).serial;
	RenderExecutorTestAccess::BindRenderTarget(executor, target.image_id);
	const auto handed = target.image_id;
	executor.PrepareBindings(mipmapped_stage, second);
	Require(second.images.at(0).image_id && second.images.at(0).image_id != handed,
	        "color target: the mipmapped image did not replace the target");
	scheduler.Wait(scheduler.CurrentTick());
	scheduler.PopPendingOperations();
	auto other = std::make_unique<RenderExecutor>(renderer);
	other->PrepareBindings(unrelated_stage, third);
	Require(third.images.at(0).image_id == handed,
	        "color target: the unrelated texture did not take the freed image slot");
	const auto unrelated_binding = textures.GetImage(handed).binding;
	Require(unrelated_binding.is_bound && !unrelated_binding.needs_rebind,
	        "color target: the unrelated texture was not a valid binding");
	Require(ImageViewOps::FormatsCompatible(textures.GetImage(handed).backing.format,
	                                        target.desc.view_info.format),
	        "color target: the unrelated image is not view compatible");

	RenderExecutorTestAccess::PrepareColorTargets(executor, std::span {&target, 1});
	Require(textures.GetImage(target.image_id).info.data.address == base,
	        "color target: the target bound the unrelated image that took its slot");
	Require(target.image_serial == textures.GetImage(target.image_id).serial,
	        "color target: the target did not carry the serial of its image");
	const auto& kept = textures.GetImage(handed);
	Require(kept.binding.is_bound == unrelated_binding.is_bound &&
	            kept.binding.is_target == unrelated_binding.is_target &&
	            kept.binding.needs_rebind == unrelated_binding.needs_rebind &&
	            kept.binding.force_general == unrelated_binding.force_general &&
	            kept.binding.shader_write == unrelated_binding.shader_write,
	        "color target: the refresh changed the unrelated image binding");
	RenderExecutorTestAccess::Reset(executor);
	Require(kept.binding.is_bound, "color target: resetting the target changed the unrelated binding");
	RenderExecutorTestAccess::Reset(*other);
	Require(!kept.binding.is_bound, "color target: the replacement binding was not reset");
}

void CheckRegionQueriesFastPath(GraphicContext& graphics, uint64_t base) {
	RenderContext    renderer(graphics);
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	auto& scheduler = renderer.GetCommandScheduler();
	auto& textures  = renderer.GetTextureCache();
	auto& executor  = renderer.GetRenderExecutor();
	scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

	Require(!textures.MayHoldImages(base, 4096u) && !textures.IsRegionRegistered(base, 4096u) &&
	            !textures.HasImageStartingAt(base) && !textures.IsRegionGpuModified(base, 4096u) &&
	            !textures.HasGpuWrittenImages(base, 4096u),
	        "region queries fast-path: empty bucket reported registered or modified images");

	ShaderModule plain;
	plain.info.stage = ShaderType::Compute;
	plain.info.info.images.push_back(SampledImage());
	const ShaderRecompiler::IR::ResourceSnapshot texture {.images = {LinearTexture(base, 0)}};
	const ShaderStageRuntime                     stage {&plain, &texture};
	PreparedBindings                             prepared;
	executor.PrepareBindings(stage, prepared);
	const auto id = prepared.images.at(0).image_id;
	Require(static_cast<bool>(id), "region queries fast-path: texture did not resolve");
	Require(textures.MayHoldImages(base, 4096u) && textures.IsRegionRegistered(base, 4096u) &&
	            textures.HasImageStartingAt(base) && !textures.IsRegionGpuModified(base, 4096u) &&
	            !textures.HasGpuWrittenImages(base, 4096u),
	        "region queries fast-path: clean registered image state mismatch");

	textures.MarkGpuWritten(id);
	Require(textures.IsRegionGpuModified(base, 4096u) && textures.HasGpuWrittenImages(base, 4096u),
	        "region queries fast-path: GPU-written image was not reported modified");

	const auto empty = (base + 0x100000u) & ~uint64_t {0xfffffu};
	Require(!textures.MayHoldImages(empty, 4096u) && !textures.IsRegionRegistered(empty, 4096u) &&
	            !textures.HasImageStartingAt(empty) && !textures.IsRegionGpuModified(empty, 4096u) &&
	            !textures.HasGpuWrittenImages(empty, 4096u),
	        "region queries fast-path: empty neighboring 1 MiB bucket reported images");

	Require(!textures.IsRegionRegistered(base, 0) && !textures.IsRegionGpuModified(base, 0) &&
	            !textures.HasGpuWrittenImages(base, 0),
	        "region queries fast-path: zero-sized range reported images");

	RenderExecutorTestAccess::Reset(executor);
	textures.UnmapMemory(base, CaseBytes);
	Require(!textures.MayHoldImages(base, 4096u) && !textures.IsRegionRegistered(base, 4096u) &&
	            !textures.HasImageStartingAt(base) && !textures.IsRegionGpuModified(base, 4096u) &&
	            !textures.HasGpuWrittenImages(base, 4096u),
	        "region queries fast-path: unmapped bucket retained registered or modified images");
}

}

extern "C" int RunKytyStaleTextureBindingTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(true, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_stale_texture_binding: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_stale_texture_binding: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_stale_texture_binding: FAILED: could not map guest memory\n", stderr);
		return 1;
	}
	const auto  address = reinterpret_cast<uint64_t>(guest);
	std::string failure;
	for (const bool table: {false, true}) {
		try {
			CheckRebind(gpu.graphics, address + (table ? CaseBytes : 0), table);
		} catch (const std::exception& error) {
			failure += failure.empty() ? error.what() : std::string("; ") + error.what();
		}
	}
	try {
		CheckComputeBindingSets(gpu.graphics, address + CaseBytes / 4);
	} catch (const std::exception& error) {
		failure += failure.empty() ? error.what() : std::string("; ") + error.what();
	}
	try {
		CheckKeptDescription(gpu.graphics, address + CaseBytes / 4);
	} catch (const std::exception& error) {
		failure += failure.empty() ? error.what() : std::string("; ") + error.what();
	}
	try {
		CheckTableStateBudget(gpu.graphics, address + CaseBytes / 4);
	} catch (const std::exception& error) {
		failure += failure.empty() ? error.what() : std::string("; ") + error.what();
	}
	try {
		CheckColorTargetRebind(gpu.graphics, address);
	} catch (const std::exception& error) {
		failure += failure.empty() ? error.what() : std::string("; ") + error.what();
	}
	try {
		CheckRegionQueriesFastPath(gpu.graphics, address);
	} catch (const std::exception& error) {
		failure += failure.empty() ? error.what() : std::string("; ") + error.what();
	}
	if (sceKernelMunmap(address, GuestBytes) != 0 && failure.empty()) {
		failure = "could not unmap guest memory";
	}
	if (!failure.empty()) {
		std::fprintf(stderr, "kyty_shim_stale_texture_binding: FAILED: %s\n", failure.c_str());
		return 1;
	}
	std::puts("kyty_shim_stale_texture_binding: ok");
	return 0;
}
