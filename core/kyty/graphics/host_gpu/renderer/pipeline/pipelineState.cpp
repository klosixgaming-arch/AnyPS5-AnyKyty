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

void AddGraphicsLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                               const ShaderRecompiler::IR::CompiledShaderInfo& program,
                               vk::ShaderStageFlagBits stage, bool native_bindings) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index  = std::countr_zero(mask);
		const auto kind   = static_cast<Kind>(index);
		const auto native = NativeDescriptorType(program.bindings, kind);
		const auto type   = !native_bindings || (kind != Kind::FlattenedSrt && kind != Kind::ShaderData)
		                        ? native
		                    : native == vk::DescriptorType::eUniformBuffer ? vk::DescriptorType::eUniformBufferDynamic
		                                                                   : vk::DescriptorType::eStorageBufferDynamic;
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
		params.merged_hull          = tess.merged_hull;
	} else if (rect_list) {
		params.patch_control_points = 3;
	}
	uint32_t   samples = 0;
	const auto mask    = context.GetRenderTargetMask();
	for (uint32_t slot = 0; slot < 8 && samples == 0; slot++) {
		const auto& target = context.GetRenderTarget(slot);
		if (((mask >> (slot * 4u)) & 0x0fu) != 0 && target.base.addr != 0) {
			samples = render_sample_count(target.attrib.num_fragments);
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

template <typename T>
void Append(std::string& key, const T& value) {
	static_assert(std::is_trivially_copyable_v<T>);
	key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

void AppendBindings(std::string& key, std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto append = [&](uint32_t word) { key.append(reinterpret_cast<const char*>(&word), sizeof(word)); };
	append(static_cast<uint32_t>(bindings.size()));
	for (const auto& binding: bindings) {
		append(binding.binding);
		append(static_cast<uint32_t>(binding.descriptorType));
		append(binding.descriptorCount);
		append(static_cast<uint32_t>(binding.stageFlags));
	}
}

void CollectLayoutBindings(const std::array<const ShaderModule*, 4>& stages, bool native,
                           std::vector<vk::DescriptorSetLayoutBinding>& pre_rasterization,
                           std::vector<vk::DescriptorSetLayoutBinding>& fragment, bool& image_heap) {
	for (size_t index = 0; index < stages.size(); index++) {
		const auto* stage = stages[index];
		if (stage == nullptr) continue;
		const auto flag = NativeShaderStage(stage->info.stage);
		AddGraphicsLayoutBindings(index == 3 ? fragment : pre_rasterization, stage->info, flag, native);
		image_heap |= stage->info.info.uses_image_heap;
	}
}

}

std::string GraphicsLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native) {
	std::vector<vk::DescriptorSetLayoutBinding> pre_rasterization;
	std::vector<vk::DescriptorSetLayoutBinding> fragment;
	bool                                        image_heap = false;
	CollectLayoutBindings(stages, native, pre_rasterization, fragment, image_heap);
	std::string key;
	key.push_back(native ? '\1' : '\0');
	key.push_back(image_heap ? '\1' : '\0');
	AppendBindings(key, pre_rasterization);
	AppendBindings(key, fragment);
	return key;
}

std::string GraphicsLibraryLayoutKey(const std::array<const ShaderModule*, 4>& stages, bool native,
                                     PipelineLibraryPart part) {
	std::vector<vk::DescriptorSetLayoutBinding> pre_rasterization;
	std::vector<vk::DescriptorSetLayoutBinding> fragment;
	bool                                        image_heap = false;
	CollectLayoutBindings(stages, native, pre_rasterization, fragment, image_heap);
	std::string key;
	key.push_back(native ? '\1' : '\0');
	key.push_back(static_cast<char>(part));
	AppendBindings(key, part == PipelineLibraryPart::FragmentShader ? fragment : pre_rasterization);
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
	const auto& params = key.static_params;
	std::string result;
	switch (part) {
		case PipelineLibraryPart::VertexInput:
			Append(result, key.vertex_input);
			Append(result, params.topology);
			Append(result, params.primitive_restart_enable);
			for (uint32_t index = 0; index < key.vertex_input.attribute_count; index++) {
				Append(result, stages[0]->vertex_formats[index]);
			}
			break;
		case PipelineLibraryPart::PreRasterization:
			Append(result, static_cast<VkPipelineLayout>(layout));
			for (size_t i = 0; i < 3; ++i) Append(result, key.stage_ids[i]);
			if (params.patch_control_points != 0 && stages[1] == nullptr && stages[3] != nullptr) {
				for (const auto& parameter: stages[3]->rect_parameters) {
					Append(result, parameter.input_location);
					Append(result, parameter.output_location);
					Append(result, parameter.flat);
				}
			}
			Append(result, params.negative_one_to_one);
			if (!DynamicDepthClip()) Append(result, params.depth_clip_enable);
			Append(result, params.patch_control_points);
			Append(result, params.merged_hull);
			Append(result, params.provoking_vtx_last);
			Append(result, params.polygon_mode);
			break;
		case PipelineLibraryPart::FragmentShader:
			Append(result, static_cast<VkPipelineLayout>(layout));
			Append(result, key.stage_ids[3]);
			if (FragmentLibraryMultisample(params, FragmentReadsSamples(stages[3]))) {
				Append(result, params.samples);
				Append(result, params.sample_shading_enable);
				Append(result, params.alpha_to_coverage_enable);
			}
			break;
		case PipelineLibraryPart::FragmentOutput:
			Append(result, key.rendering);
			Append(result, params.samples);
			Append(result, params.sample_shading_enable);
			Append(result, params.alpha_to_coverage_enable);
			Append(result, params.color_mask);
			Append(result, params.blend_enable);
			Append(result, params.color_srcblend);
			Append(result, params.color_destblend);
			Append(result, params.color_comb_fcn);
			Append(result, params.separate_alpha_blend);
			Append(result, params.alpha_srcblend);
			Append(result, params.alpha_destblend);
			Append(result, params.alpha_comb_fcn);
			break;
	}
	return result;
}

}

#endif
