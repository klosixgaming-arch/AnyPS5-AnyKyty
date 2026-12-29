#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <bit>
#include <cstdlib>
#include <cstring>
#include <xxhash.h>

namespace Libs::Graphics {

bool LdsLaneSyncEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY76_LDS_SYNC");
		const bool  on    = value == nullptr || std::strcmp(value, "0") != 0;
		Log::WriteToConsoleAndLog(on ? "76 LDS lane sync: on (wave64 halves)\n" : "76 LDS lane sync: off\n");
		return on;
	}();
	return enabled;
}

bool F32ProductNoContractionEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_F32_PRODUCT_NO_CONTRACTION");
		const bool  on    = value == nullptr || std::strcmp(value, "0") != 0;
		Log::WriteToConsoleAndLog(on ? "f32 product NoContraction: on\n" : "f32 product NoContraction: off\n");
		return on;
	}();
	return enabled;
}

bool SelectGuardedLoadsEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SELECT_GUARDED_LOADS");
		const bool  on    = value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
		if (on) {
			Log::WriteToConsoleAndLog("select guarded loads: on\n");
		}
		return on;
	}();
	return enabled;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

vk::ShaderStageFlagBits NativeShaderStage(ShaderType stage) {
	switch (stage) {
		case ShaderType::Local:
		case ShaderType::Vertex: return vk::ShaderStageFlagBits::eVertex;
		case ShaderType::Mesh: return vk::ShaderStageFlagBits::eMeshEXT;
		case ShaderType::TessellationControl: return vk::ShaderStageFlagBits::eTessellationControl;
		case ShaderType::TessellationEvaluation:
			return vk::ShaderStageFlagBits::eTessellationEvaluation;
		case ShaderType::Pixel: return vk::ShaderStageFlagBits::eFragment;
		case ShaderType::Compute: return vk::ShaderStageFlagBits::eCompute;
		default: EXIT("unknown native shader stage\n");
	}
}

vk::DescriptorType NativeDescriptorType(ShaderRecompiler::IR::DescriptorBindingKind kind) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case Kind::Samplers: return vk::DescriptorType::eSampler;
		case Kind::Buffers:
		case Kind::Gds:
		case Kind::FaultBuffer:
		case Kind::FlattenedSrt:
		case Kind::ShaderData:
		case Kind::SharedMemory:
		case Kind::MipStats: return vk::DescriptorType::eStorageBuffer;
		case Kind::UniformBuffers: return vk::DescriptorType::eUniformBuffer;
#if defined(ANYPS5_KYTY)
		case Kind::PackedTargets: return vk::DescriptorType::eStorageImage;
#endif
		case Kind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorType NativeDescriptorType(const ShaderRecompiler::IR::Bindings&        bindings,
                                        ShaderRecompiler::IR::DescriptorBindingKind kind) {
	if (kind == ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt && bindings.flattened_srt_uniform) {
		return vk::DescriptorType::eUniformBuffer;
	}
	return NativeDescriptorType(kind);
}

static vk::DescriptorType ResolveLayoutDescriptorType(const ShaderRecompiler::IR::Bindings&        bindings,
                                                      ShaderRecompiler::IR::DescriptorBindingKind kind,
                                                      bool native_bindings) {
	using Kind        = ShaderRecompiler::IR::DescriptorBindingKind;
	const auto native = NativeDescriptorType(bindings, kind);
	if (!native_bindings || (kind != Kind::FlattenedSrt && kind != Kind::ShaderData)) {
		return native;
	}
	return native == vk::DescriptorType::eUniformBuffer ? vk::DescriptorType::eUniformBufferDynamic
	                                                    : vk::DescriptorType::eStorageBufferDynamic;
}

void AddGraphicsLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                               const ShaderRecompiler::IR::CompiledShaderInfo& program,
                               vk::ShaderStageFlagBits stage, bool native_bindings) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	const auto mask_all = program.bindings.descriptor_mask;
	descriptor_bindings.reserve(descriptor_bindings.size() + static_cast<size_t>(std::popcount(mask_all)));
	for (auto mask = mask_all; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind  = static_cast<Kind>(index);
		const auto type  = ResolveLayoutDescriptorType(program.bindings, kind, native_bindings);
		descriptor_bindings.push_back({ShaderRecompiler::IR::NativeBinding(program.stage, kind), type,
		                               program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

}

#if defined(ANYPS5_KYTY)

#include "graphics/guest_gpu/hardwareContext.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <ranges>
#include <tuple>
#include <type_traits>

namespace Libs::Graphics {

namespace {

std::atomic_bool g_dynamic_depth_clip = false;

}

void SetDynamicDepthClip(bool dynamic) {
	g_dynamic_depth_clip.store(dynamic, std::memory_order_relaxed);
}

bool DynamicDepthClip() {
	return g_dynamic_depth_clip.load(std::memory_order_relaxed);
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

PipelineStaticParameters LibraryStaticParameters(const HW::Context& context, const HW::UserConfig& user_config,
                                                 bool tessellation, const ShaderTessellationInputInfo& tess, bool ps_active,
                                                 bool ps_sample_shading) {
	PipelineStaticParameters params {};
	const auto& mc           = context.GetModeControl();
	const auto& clip_control = context.GetClipControl();
	const bool  rect_list    = Prospero::IsRectList(user_config.GetPrimType());
	params.negative_one_to_one = !clip_control.dx_clip_space;
#if defined(ANYPS5_KYTY)
	params.depth_clip_enable   = clip_control.IsZClipEnabled() || DynamicDepthClip();
#else
	params.depth_clip_enable   = clip_control.IsZClipEnabled();
#endif
	params.provoking_vtx_last  = mc.provoking_vtx_last;
	params.polygon_mode = ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		params.patch_control_points = tess.input_control_points;
		params.merged_hull          = tess.merged_hull == 1u ? 1u : 0u;
	} else if (rect_list) {
		params.patch_control_points = 3;
	}
	uint32_t   samples = 0;
	const auto mask    = context.GetRenderTargetMask();
	if (mask != 0) {
		for (uint32_t slot = 0; slot < 8 && samples == 0; slot++) {
			if (((mask >> (slot * 4u)) & 0x0fu) == 0) {
				continue;
			}
			const auto& target = context.GetRenderTarget(slot);
			if (target.base.addr != 0) {
				samples = render_sample_count(target.attrib.num_fragments);
			}
		}
	}
	if (samples == 0) {
		const auto& depth = context.GetDepthRenderTarget();
		samples           = depth.z_info.format != Prospero::DepthFormat::kInvalid ? render_sample_count(depth.z_info.num_samples)
		                                             : render_sample_count(context.GetAaConfig().msaa_num_samples);
	}
	params.samples                  = samples;
	params.sample_shading_enable    = ps_active && samples > 1 && ps_sample_shading;
	params.alpha_to_coverage_enable = ps_active && context.GetShaderRegisters().AlphaToMask();
	return params;
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

namespace {

struct StackKeyBuilder {
	static constexpr size_t InlineCapacity = 512;
	char                    inline_buf[InlineCapacity];
	size_t                  inline_size = 0;
	std::string             overflow;

	template <typename T>
	void Append(const T& value) {
		static_assert(std::is_trivially_copyable_v<T>);
		if (overflow.empty()) {
			if (inline_size + sizeof(value) <= InlineCapacity) {
				std::memcpy(inline_buf + inline_size, &value, sizeof(value));
				inline_size += sizeof(value);
				return;
			}
			overflow.reserve(std::max(InlineCapacity * 2u, inline_size + sizeof(value)));
			overflow.append(inline_buf, inline_size);
		}
		overflow.append(reinterpret_cast<const char*>(&value), sizeof(value));
	}

	std::string Finish() {
		if (overflow.empty()) {
			return std::string(inline_buf, inline_size);
		}
		return std::move(overflow);
	}
};

void AppendWord(std::string& key, uint32_t word) {
	key.append(reinterpret_cast<const char*>(&word), sizeof(word));
}

void AppendStageLayoutBindings(std::string& key, const ShaderRecompiler::IR::CompiledShaderInfo& program,
                               vk::ShaderStageFlagBits stage, bool native_bindings) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind  = static_cast<Kind>(index);
		const auto type  = ResolveLayoutDescriptorType(program.bindings, kind, native_bindings);
		const uint32_t words[4] = {
		    ShaderRecompiler::IR::NativeBinding(program.stage, kind),
		    static_cast<uint32_t>(type),
		    program.bindings.descriptor_counts[index],
		    static_cast<uint32_t>(stage),
		};
		key.append(reinterpret_cast<const char*>(words), sizeof(words));
	}
}

}

std::string GraphicsLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native) {
	uint32_t pre_count          = 0;
	uint32_t frag_count         = 0;
	bool     image_heap         = false;
	bool     pre_ray_query      = false;
	bool     fragment_ray_query = false;
	for (size_t index = 0; index < stages.size(); index++) {
		const auto* stage = stages[index];
		if (stage == nullptr) continue;
		const auto count = static_cast<uint32_t>(std::popcount(stage->info.bindings.descriptor_mask));
		if (index == 3) {
			frag_count += count;
			fragment_ray_query |= stage->info.info.ray_query;
		} else {
			pre_count += count;
			pre_ray_query |= stage->info.info.ray_query;
		}
		image_heap |= stage->info.info.uses_image_heap;
	}
	std::string key;
	key.reserve(3u + sizeof(uint32_t) * 2u + static_cast<size_t>(pre_count + frag_count) * 4u * sizeof(uint32_t));
	key.push_back(native ? '\1' : '\0');
	key.push_back(image_heap ? '\1' : '\0');
	key.push_back((pre_ray_query || fragment_ray_query) ? '\1' : '\0');
	AppendWord(key, pre_count);
	for (size_t index = 0; index < 3; index++) {
		const auto* stage = stages[index];
		if (stage == nullptr) continue;
		AppendStageLayoutBindings(key, stage->info, NativeShaderStage(stage->info.stage), native);
	}
	AppendWord(key, frag_count);
	if (const auto* stage = stages[3]; stage != nullptr) {
		AppendStageLayoutBindings(key, stage->info, NativeShaderStage(stage->info.stage), native);
	}
	return key;
}

std::string GraphicsLibraryLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native,
                                     PipelineLibraryPart part) {
	const bool   is_fragment = part == PipelineLibraryPart::FragmentShader;
	const size_t begin       = is_fragment ? 3u : 0u;
	const size_t end         = is_fragment ? 4u : 3u;
	uint32_t     count       = 0;
	bool         ray_query   = false;
	for (size_t index = begin; index < end; index++) {
		const auto* stage = stages[index];
		if (stage == nullptr) continue;
		count += static_cast<uint32_t>(std::popcount(stage->info.bindings.descriptor_mask));
		ray_query |= stage->info.info.ray_query;
	}
	std::string key;
	key.reserve(3u + sizeof(uint32_t) + static_cast<size_t>(count) * 4u * sizeof(uint32_t));
	key.push_back(native ? '\1' : '\0');
	key.push_back(static_cast<char>(part));
	key.push_back(ray_query ? '\1' : '\0');
	AppendWord(key, count);
	for (size_t index = begin; index < end; index++) {
		const auto* stage = stages[index];
		if (stage == nullptr) continue;
		AppendStageLayoutBindings(key, stage->info, NativeShaderStage(stage->info.stage), native);
	}
	return key;
}

StageLibraryStates ChooseStageLibraryStates(std::span<const GraphicsPipelineKey> recorded) {
	using Raster   = std::tuple<bool, bool, uint32_t, bool, uint32_t>;
	using Fragment = std::tuple<uint32_t, bool, bool>;
	std::map<Raster, size_t>   raster;
	std::map<Fragment, size_t> fragment;
	std::map<Fragment, std::map<Fragment, size_t>> fragment_forms;
	for (const auto& key: recorded) {
		const auto& params = key.static_params;
		raster[{params.negative_one_to_one, params.depth_clip_enable || DynamicDepthClip(), params.merged_hull,
		        params.provoking_vtx_last, static_cast<uint32_t>(params.polygon_mode)}]++;
		const Fragment state {params.samples, params.sample_shading_enable, params.alpha_to_coverage_enable};
		const Fragment form = params.sample_shading_enable ? state : Fragment {};
		fragment[form]++;
		fragment_forms[form][state]++;
	}
	const auto ranked = [&](const auto& counts, size_t kept) {
		using Entry = std::pair<typename std::decay_t<decltype(counts)>::key_type, size_t>;
		std::vector<Entry> entries(counts.begin(), counts.end());
		std::ranges::stable_sort(entries, std::ranges::greater {}, &Entry::second);
		std::vector<typename Entry::first_type> chosen;
		for (const auto& [state, count]: entries) {
			if (chosen.size() == kept || (!chosen.empty() && count * StageLibraryStates::MinimumShare < recorded.size())) {
				break;
			}
			chosen.push_back(state);
		}
		return chosen;
	};
	StageLibraryStates states;
	for (const auto& state: ranked(raster, StageLibraryStates::PreRasterizationKept)) {
		auto&    params  = states.pre_rasterization.emplace_back().static_params;
		uint32_t polygon = 0;
		std::tie(params.negative_one_to_one, params.depth_clip_enable, params.merged_hull, params.provoking_vtx_last,
		         polygon)   = state;
		params.polygon_mode = static_cast<vk::PolygonMode>(polygon);
	}
	for (const auto& form: ranked(fragment, StageLibraryStates::FragmentKept)) {
		const auto& forms = fragment_forms[form];
		const auto  state = std::ranges::max_element(forms, {}, [](const auto& entry) { return entry.second; })->first;
		auto&       params = states.fragment.emplace_back().static_params;
		std::tie(params.samples, params.sample_shading_enable, params.alpha_to_coverage_enable) = state;
	}
	if (states.pre_rasterization.empty()) states.pre_rasterization.emplace_back();
	if (states.fragment.empty()) states.fragment.emplace_back();
	return states;
}

std::string LibraryPartKey(PipelineLibraryPart part, const GraphicsPipelineKey& key,
                           const std::array<const ShaderModule*, 4>& stages, vk::PipelineLayout layout) {
	const auto&     params = key.static_params;
	StackKeyBuilder builder;
	switch (part) {
		case PipelineLibraryPart::VertexInput:
			builder.Append(key.vertex_input);
			builder.Append(params.topology);
			builder.Append(params.primitive_restart_enable);
			for (uint32_t index = 0; index < key.vertex_input.attribute_count; index++) {
				builder.Append(stages[0]->vertex_formats[index]);
			}
			break;
		case PipelineLibraryPart::PreRasterization:
			builder.Append(static_cast<VkPipelineLayout>(layout));
			for (size_t i = 0; i < 3; ++i) builder.Append(key.stage_ids[i]);
			if (params.patch_control_points != 0 && stages[1] == nullptr && stages[3] != nullptr) {
				for (const auto& parameter: stages[3]->rect_parameters) {
					builder.Append(parameter.input_location);
					builder.Append(parameter.output_location);
					builder.Append(parameter.flat);
				}
			}
			builder.Append(params.negative_one_to_one);
			if (!DynamicDepthClip()) builder.Append(params.depth_clip_enable);
			builder.Append(params.patch_control_points);
			builder.Append(params.merged_hull);
			if (params.mesh_layer_count != 0u) {
				builder.Append(params.mesh_layer_base);
				builder.Append(params.mesh_layer_count);
			}
			builder.Append(params.provoking_vtx_last);
			builder.Append(params.polygon_mode);
			break;
		case PipelineLibraryPart::FragmentShader: {
			builder.Append(static_cast<VkPipelineLayout>(layout));
			builder.Append(key.stage_ids[3]);
			if (FragmentLibraryMultisample(params, FragmentReadsSamples(stages[3]))) {
				builder.Append(params.samples);
				builder.Append(params.sample_shading_enable);
				builder.Append(params.alpha_to_coverage_enable);
			}
			if (params.mesh_layer_count != 0u && stages[3] != nullptr &&
			    std::ranges::any_of(stages[3]->info.info.inputs, [](const auto& input) {
				    return input.kind == ShaderRecompiler::IR::StageInputKind::Layer;
			    })) {
				builder.Append(params.mesh_layer_base);
			}
			break;
		}
		case PipelineLibraryPart::FragmentOutput:
			builder.Append(key.rendering);
			builder.Append(params.samples);
			builder.Append(params.sample_shading_enable);
			builder.Append(params.alpha_to_coverage_enable);
			builder.Append(params.color_mask);
			builder.Append(params.blend_enable);
			builder.Append(params.color_srcblend);
			builder.Append(params.color_destblend);
			builder.Append(params.color_comb_fcn);
			builder.Append(params.separate_alpha_blend);
			builder.Append(params.alpha_srcblend);
			builder.Append(params.alpha_destblend);
			builder.Append(params.alpha_comb_fcn);
			break;
	}
	return builder.Finish();
}

}

#endif
