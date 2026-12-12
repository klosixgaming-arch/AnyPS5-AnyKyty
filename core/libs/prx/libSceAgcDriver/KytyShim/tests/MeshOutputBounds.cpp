#include "TestVulkanDevice.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;

constexpr const char* Name = "kyty_shim_mesh_output_bounds";

constexpr std::array<uint32_t, 25> MeshDynamicAllocCode {
    0xbf068009u, 0xbf850016u, 0xbefc0308u, 0xbf900009u, 0x7e0202f3u, 0x7e0402f3u, 0x7e060280u,
    0x7e0802f2u, 0x7e0a02ffu, 0x40400000u, 0x7d840084u, 0x02020b01u, 0x7d840088u, 0x02040b02u,
    0xf80000cfu, 0x04030201u, 0x7e1002ffu, 0x00200400u, 0x38101009u, 0x7d840080u, 0xbe80246au,
    0xf8000941u, 0x00000008u, 0xbefe0400u, 0xbf810000u,
};

constexpr std::array<uint32_t, 27> MeshOobIndexLayerCode {
    0xbefc03ffu, 0x00002003u, 0xbf900009u, 0x7e0202f3u, 0x7e0402f3u, 0x7e060280u, 0x7e0802f2u,
    0x7e0a02ffu, 0x40400000u, 0x7d840084u, 0x02020b01u, 0x7d840088u, 0x02040b02u, 0x7e0c0280u,
    0x7e0e0281u, 0x7d840084u, 0x020c0f06u, 0x7e100208u, 0x7e120209u, 0x02101308u, 0xf80000cfu,
    0x04030201u, 0xf80000d4u, 0x00060000u, 0xf8000941u, 0x00000008u, 0xbf810000u,
};

constexpr std::array<uint32_t, 72> SolidPixelSpirv {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x0000000cu, 0x00000000u, 0x00020011u, 0x00000001u,
    0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00000009u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00040047u, 0x00000009u, 0x0000001eu,
    0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
    0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
    0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0007002cu, 0x00000007u, 0x0000000bu,
    0x0000000au, 0x0000000au, 0x0000000au, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u, 0x0000000bu,
    0x000100fdu, 0x00010038u,
};

constexpr uint32_t MaxVertices   = 4u;
constexpr uint32_t MaxPrimitives = 2u;
constexpr uint32_t Layers        = 2u;

void Require(bool condition, const std::string& message) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, message.c_str());
	std::exit(1);
}

template <class T>
T Checked(vk::ResultValue<T> result, const char* what) {
	Require(result.result == vk::Result::eSuccess,
	        std::string(what) + " failed: " + vk::to_string(result.result));
	return std::move(result.value);
}

void Checked(vk::Result result, const char* what) {
	Require(result == vk::Result::eSuccess, std::string(what) + " failed: " + vk::to_string(result));
}

int NoDevice(const char* why) {
	const char* required = std::getenv("ANYPS5_REQUIRE_VULKAN");
	Require(required == nullptr || std::strcmp(required, "1") != 0,
	        std::string("ANYPS5_REQUIRE_VULKAN=1 and ") + why);
	std::printf("%s_draw: skipped, %s\n", Name, why);
	return 77;
}

std::vector<uint32_t> CompileMesh(bool with_layer, uint32_t host_subgroup_size, bool pad_lds,
                                  Prospero::PrimitiveType input_primitive = Prospero::PrimitiveType::kPointList,
                                  uint32_t vertices_per_group = 3u, uint32_t primitives_per_group = MaxPrimitives,
                                  uint32_t max_vertices = MaxVertices, uint32_t max_primitives = MaxPrimitives) {
	std::vector<uint32_t> code;
	if (with_layer) {
		code.assign(MeshOobIndexLayerCode.begin(), MeshOobIndexLayerCode.end());
	} else {
		code.assign(MeshDynamicAllocCode.begin(), MeshDynamicAllocCode.end());
	}

	ShaderVertexInputInfo vertex {};
	vertex.logical_stage              = ShaderType::Mesh;
	vertex.wave_size                  = 64u;
	vertex.pa_cl_vs_out_cntl          = with_layer ? ((1u << 21u) | (1u << 18u)) : 0u;
	vertex.mesh.threads_num[0]        = 64u;
	vertex.mesh.threads_num[1]        = 1u;
	vertex.mesh.threads_num[2]        = 1u;
	vertex.mesh.host_subgroup_size    = host_subgroup_size;
	vertex.mesh.vertices_per_group    = vertices_per_group;
	vertex.mesh.primitives_per_group  = primitives_per_group;
	vertex.mesh.max_vertices          = max_vertices;
	vertex.mesh.max_primitives        = max_primitives;
	vertex.mesh.input_primitive       = static_cast<uint32_t>(input_primitive);
	vertex.mesh.output_primitive_size = 3u;
	vertex.mesh.provoking_vertex      = 0u;
	vertex.mesh.fast_launch           = false;

	std::array<uint32_t, 2>    user_data {};
	Recompiler::Spirv::Profile profile {.mesh_lds_padding = pad_lds};
	Recompiler::CompileOptions options {};
	options.stage             = ShaderType::Mesh;
	options.wave_size         = 64u;
	options.user_data_base    = 8u;
	options.user_data         = user_data;
	options.shader_hash       = with_layer ? 0x626f756e64000001ull : 0x626f756e64000002ull;
	options.profile           = &profile;
	options.input_info.vertex = &vertex;

	const auto                       source     = Recompiler::PrepareShaderSource(code, options);
	auto                             translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto                       plan       = Recompiler::IR::ExtractResourcePlan(translated.program);
	const Recompiler::IR::SrtRuntime runtime {.user_data = user_data};
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	Require(Recompiler::IR::MaterializeResources(plan, runtime, snapshot, specialization),
	        "failed to materialize mesh resources");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization,
	                                           Recompiler::IR::PushData::MeshDrawDwordCount);

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer(
	    [&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		    messages += message;
		    messages += '\n';
	    });
	spvtools::ValidatorOptions validator;
	validator.SetUniformBufferStandardLayout(true);
	validator.SetScalarBlockLayout(true);
	Require(tools.Validate(compiled.spirv.data(), compiled.spirv.size(), validator),
	        std::string("SPIR-V validation failed:\n") + messages);
	return compiled.spirv;
}

struct InstRecord {
	spv::Op               op;
	std::vector<uint32_t> words;
};

void VerifyMainSpirv(const std::vector<uint32_t>& words, uint32_t lane_count,
                     uint32_t expected_max_vertices = MaxVertices,
                     uint32_t expected_max_primitives = MaxPrimitives) {
	uint32_t                              main_id = 0;
	std::unordered_map<uint32_t, uint32_t> constants;
	std::unordered_map<uint32_t, spv::StorageClass> var_storage;
	std::unordered_set<uint32_t>          prim_index_vars;
	std::unordered_map<uint32_t, InstRecord> defs;
	std::vector<InstRecord>               main_insts;
	bool                                  in_main = false;

	for (size_t at = 5; at < words.size();) {
		const auto count = words[at] >> spv::WordCountShift;
		const auto op    = static_cast<spv::Op>(words[at] & spv::OpCodeMask);
		Require(count > 0u && at + count <= words.size(), "truncated SPIR-V instruction");
		std::vector<uint32_t> inst_words(words.begin() + at, words.begin() + at + count);
		if (op == spv::OpEntryPoint && count >= 3u) {
			main_id = inst_words[2];
		} else if (op == spv::OpConstant && count == 4u) {
			constants[inst_words[2]] = inst_words[3];
		} else if (op == spv::OpVariable && count >= 4u) {
			var_storage[inst_words[2]] = static_cast<spv::StorageClass>(inst_words[3]);
		} else if (op == spv::OpDecorate && count >= 4u &&
		           static_cast<spv::Decoration>(inst_words[2]) == spv::DecorationBuiltIn &&
		           static_cast<spv::BuiltIn>(inst_words[3]) == spv::BuiltInPrimitiveTriangleIndicesEXT) {
			prim_index_vars.insert(inst_words[1]);
		} else if (op == spv::OpFunction && count >= 3u) {
			in_main = inst_words[2] == main_id;
		} else if (op == spv::OpFunctionEnd) {
			in_main = false;
		} else if (in_main) {
			main_insts.push_back({op, inst_words});
			const bool has_result =
			    op == spv::OpAccessChain || op == spv::OpExtInst || op == spv::OpSelect ||
			    op == spv::OpUGreaterThanEqual || op == spv::OpLogicalOr || op == spv::OpINotEqual ||
			    op == spv::OpCompositeConstruct || op == spv::OpLoad || op == spv::OpIEqual;
			if (has_result && count >= 3u) {
				defs[inst_words[2]] = {op, inst_words};
			}
		}
		at += count;
	}

	Require(main_id != 0u && !main_insts.empty(), "missing main mesh entry function");

	size_t first_call_idx = main_insts.size();
	for (size_t i = 0; i < main_insts.size(); i++) {
		if (main_insts[i].op == spv::OpFunctionCall) {
			first_call_idx = i;
			break;
		}
	}
	Require(first_call_idx < main_insts.size(), "missing OpFunctionCall to mesh guest function");

	std::set<uint32_t> alloc_zero_indices;
	uint32_t           prim_culled_init_count = 0;
	bool               barrier_before_call    = false;
	for (size_t i = 0; i < first_call_idx; i++) {
		const auto& inst = main_insts[i];
		if (inst.op == spv::OpControlBarrier) {
			barrier_before_call = true;
			continue;
		}
		if (inst.op != spv::OpStore || inst.words.size() < 3u) {
			continue;
		}
		const auto ptr_it = defs.find(inst.words[1]);
		const auto val_it = constants.find(inst.words[2]);
		if (ptr_it == defs.end() || val_it == constants.end() ||
		    ptr_it->second.op != spv::OpAccessChain || ptr_it->second.words.size() < 5u) {
			continue;
		}
		const auto base_var = ptr_it->second.words[3];
		const auto st_it    = var_storage.find(base_var);
		if (st_it == var_storage.end()) continue;
		if (st_it->second == spv::StorageClassWorkgroup && val_it->second == 0u) {
			if (const auto idx_it = constants.find(ptr_it->second.words[4]); idx_it != constants.end()) {
				alloc_zero_indices.insert(idx_it->second);
			}
		} else if (st_it->second == spv::StorageClassPrivate && val_it->second == 0x80000000u) {
			prim_culled_init_count++;
		}
	}
	Require(alloc_zero_indices.contains(0u) && alloc_zero_indices.contains(1u),
	        "main did not zero-initialize mesh_allocation[0..1] before guest call");
	Require(prim_culled_init_count == lane_count,
	        "main did not initialize mesh_primitive_data to culled sentinel before guest call");
	Require(!barrier_before_call, "unexpected OpControlBarrier before mesh guest call");

	bool verified_set_mesh_outputs = false;
	uint32_t vertices_id           = 0;
	for (const auto& inst: main_insts) {
		if (inst.op != spv::OpSetMeshOutputsEXT || inst.words.size() < 3u) continue;
		vertices_id          = inst.words[1];
		const auto prims_id  = inst.words[2];
		const auto v_def     = defs.find(vertices_id);
		const auto p_def     = defs.find(prims_id);
		Require(v_def != defs.end() && v_def->second.op == spv::OpExtInst &&
		            v_def->second.words.size() >= 7u &&
		            v_def->second.words[4] == static_cast<uint32_t>(GLSLstd450UMin),
		        "OpSetMeshOutputsEXT vertex count is not UMin-clamped");
		Require(constants.contains(v_def->second.words[6]) &&
		            constants.at(v_def->second.words[6]) == expected_max_vertices,
		        "OpSetMeshOutputsEXT vertex clamp bound does not match max_vertices");
		Require(p_def != defs.end() && p_def->second.op == spv::OpSelect &&
		            p_def->second.words.size() >= 6u,
		        "OpSetMeshOutputsEXT primitive count is not guarded against zero vertices");
		const auto zero_val = constants.find(p_def->second.words[4]);
		Require(zero_val != constants.end() && zero_val->second == 0u,
		        "OpSelect for primitives with zero vertices did not select 0");
		const auto clamp_p = defs.find(p_def->second.words[5]);
		Require(clamp_p != defs.end() && clamp_p->second.op == spv::OpExtInst &&
		            clamp_p->second.words.size() >= 7u &&
		            clamp_p->second.words[4] == static_cast<uint32_t>(GLSLstd450UMin) &&
		            constants.contains(clamp_p->second.words[6]) &&
		            constants.at(clamp_p->second.words[6]) == expected_max_primitives,
		        "OpSetMeshOutputsEXT primitive clamp bound does not match max_primitives");
		verified_set_mesh_outputs = true;
	}
	Require(verified_set_mesh_outputs, "missing OpSetMeshOutputsEXT in main");

	bool verified_prim_clamp = false;
	for (const auto& inst: main_insts) {
		if (inst.op != spv::OpStore || inst.words.size() < 3u) continue;
		const auto ptr_it = defs.find(inst.words[1]);
		if (ptr_it == defs.end() || ptr_it->second.op != spv::OpAccessChain ||
		    ptr_it->second.words.size() < 4u || !prim_index_vars.contains(ptr_it->second.words[3])) {
			continue;
		}
		const auto val_it = defs.find(inst.words[2]);
		Require(val_it != defs.end() && val_it->second.op == spv::OpCompositeConstruct &&
		            val_it->second.words.size() >= 6u,
		        "primitive index store is not a composite vertex vector");
		for (size_t c = 0; c < 3u; c++) {
			const auto comp_it = defs.find(val_it->second.words[3u + c]);
			Require(comp_it != defs.end() && comp_it->second.op == spv::OpExtInst &&
			            comp_it->second.words.size() >= 7u &&
			            comp_it->second.words[4] == static_cast<uint32_t>(GLSLstd450UMin),
			        "primitive vertex index is not UMin-clamped");
		}
		verified_prim_clamp = true;
	}
	Require(verified_prim_clamp, "missing primitive triangle index store verification");

	bool has_oob_compare = false;
	for (const auto& inst: main_insts) {
		if (inst.op == spv::OpUGreaterThanEqual && inst.words.size() >= 5u &&
		    inst.words[4] == vertices_id) {
			has_oob_compare = true;
			break;
		}
	}
	Require(has_oob_compare, "missing out-of-bounds vertex index comparison against vertices");
}

void VerifyCodegen() {
	ShaderMeshInputInfo points {};
	points.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kPointList);
	Require(points.InputPrimitiveSize() == 1u && points.InputPrimitiveStep() == 1u && points.InputVertexCount(5u) == 5u,
	        "point mesh input sizing changed");
	ShaderMeshInputInfo lines {};
	lines.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kLineList);
	Require(lines.InputPrimitiveSize() == 2u && lines.InputPrimitiveStep() == 2u && lines.InputVertexCount(4u) == 8u,
	        "line list mesh input sizing changed");
	ShaderMeshInputInfo line_strip {};
	line_strip.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kLineStrip);
	Require(line_strip.InputPrimitiveSize() == 2u && line_strip.InputPrimitiveStep() == 1u &&
	            line_strip.InputVertexCount(63u) == 64u && line_strip.InputPrimitiveCount(64u) == 63u &&
	            line_strip.InputPrimitiveCount(1u) == 0u,
	        "line strip mesh input sizing changed");
	ShaderMeshInputInfo fan {};
	fan.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kTriFan);
	Require(fan.InputPrimitiveSize() == 3u && fan.InputPrimitiveStep() == 1u && fan.InputVertexCount(30u) == 32u &&
	            fan.InputPrimitiveCount(32u) == 30u && fan.InputPrimitiveCount(2u) == 0u,
	        "tri fan mesh input sizing changed");
	ShaderMeshInputInfo tri_strip {};
	tri_strip.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kTriStrip);
	Require(tri_strip.InputPrimitiveSize() == 3u && tri_strip.InputPrimitiveStep() == 1u &&
	            tri_strip.InputVertexCount(30u) == 32u,
	        "tri strip mesh input sizing changed");

	for (const uint32_t subgroup: {32u, 64u}) {
		for (const bool pad: {false, true}) {
			const uint32_t lanes = 64u / subgroup;
			VerifyMainSpirv(CompileMesh(false, subgroup, pad), lanes);
			VerifyMainSpirv(CompileMesh(true, subgroup, pad), lanes);
		}
	}
	VerifyMainSpirv(CompileMesh(false, 32u, false, Prospero::PrimitiveType::kLineStrip, 64u, 63u, 64u, 63u), 2u, 64u, 63u);
}

int DrawMeshOutputBounds() {
	const vk::detail::DynamicLoader loader;
	if (!loader.success()) return NoDevice("the Vulkan loader is missing");
	auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
	dispatch.init(loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));
	vk::ApplicationInfo application;
	application.apiVersion = VK_API_VERSION_1_3;
	vk::InstanceCreateInfo instance_info;
	instance_info.pApplicationInfo = &application;
	const auto created             = vk::createInstance(instance_info);
	if (created.result != vk::Result::eSuccess) return NoDevice("no Vulkan 1.3 instance");
	const auto instance = created.value;
	dispatch.init(instance);

	vk::PhysicalDevice physical;
	uint32_t           family           = 0;
	uint32_t           subgroup         = 0;
	bool               has_gpl          = false;
	bool               skipped_llvmpipe = false;
	std::string        llvmpipe_info;
	const auto         candidates = KytyShimTests::SelectPhysicalDevicesForFixture(
	    Checked(instance.enumeratePhysicalDevices(), "device enumeration"));
	for (const auto candidate: candidates) {
		const auto extensions = Checked(candidate.enumerateDeviceExtensionProperties(nullptr),
		                                "device extension enumeration");
		const auto has_ext    = [&](const char* ext) {
			return std::ranges::any_of(extensions, [ext](const auto& props) {
				return std::string_view(props.extensionName.data()) == ext;
			});
		};
		if (!has_ext(VK_EXT_MESH_SHADER_EXTENSION_NAME)) continue;
		const bool candidate_gpl = has_ext(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) &&
		                           has_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);

		vk::PhysicalDeviceMeshShaderFeaturesEXT             mesh_features;
		vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_features;
		vk::PhysicalDeviceVulkan12Features                  v12_features;
		vk::PhysicalDeviceVulkan13Features                  v13_features;
		vk::PhysicalDeviceFeatures2                         features;
		v13_features.pNext  = &v12_features;
		v12_features.pNext  = &mesh_features;
		mesh_features.pNext = candidate_gpl ? &gpl_features : nullptr;
		features.pNext      = &v13_features;
		candidate.getFeatures2(&features);

		const auto families = candidate.getQueueFamilyProperties();
		const auto graphics = std::ranges::find_if(families, [](const auto& queue) {
			return static_cast<bool>(queue.queueFlags & vk::QueueFlagBits::eGraphics);
		});
		if (!mesh_features.meshShader || !v12_features.shaderOutputLayer ||
		    !v12_features.bufferDeviceAddress || !v12_features.uniformBufferStandardLayout ||
		    !v13_features.dynamicRendering || !features.features.shaderInt64 ||
		    graphics == families.end()) {
			continue;
		}
		vk::PhysicalDeviceDriverProperties      driver_props;
		vk::PhysicalDeviceVulkan11Properties    props11;
		vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_props;
		vk::PhysicalDeviceProperties2           props;
		driver_props.pNext = &mesh_props;
		props11.pNext      = &driver_props;
		props.pNext        = &props11;
		candidate.getProperties2(&props);
		if (mesh_props.maxMeshWorkGroupInvocations < 64u ||
		    mesh_props.maxMeshWorkGroupSize[0] < 64u || mesh_props.maxMeshOutputVertices < MaxVertices ||
		    mesh_props.maxMeshOutputPrimitives < MaxPrimitives ||
		    mesh_props.maxMeshOutputLayers < Layers ||
		    (props11.subgroupSize != 32u && props11.subgroupSize != 64u)) {
			continue;
		}
		if (driver_props.driverID == vk::DriverId::eMesaLlvmpipe &&
		    props.properties.driverVersion <= VK_MAKE_API_VERSION(0, 26, 2, 4)) {
			skipped_llvmpipe = true;
			llvmpipe_info    = driver_props.driverInfo.data();
			continue;
		}
		const bool software = props.properties.deviceType == vk::PhysicalDeviceType::eCpu;
		if (physical && software) continue;
		physical = candidate;
		family   = static_cast<uint32_t>(graphics - families.begin());
		subgroup = props11.subgroupSize;
		has_gpl  = candidate_gpl && gpl_features.graphicsPipelineLibrary;
		if (!software) break;
	}
	if (!physical) {
		instance.destroy();
		if (skipped_llvmpipe) {
			std::printf("%s_draw: skipped, the device has no mesh shader compiler that handles "
			            "these programs (llvmpipe %s)\n",
			            Name, llvmpipe_info.c_str());
			return 77;
		}
		if (!candidates.empty()) {
			std::printf("%s_draw: skipped, the device does not support VK_EXT_mesh_shader, "
			            "shaderOutputLayer, dynamic rendering, and subgroup size 32 or 64\n",
			            Name);
			return 77;
		}
		return NoDevice("no usable Vulkan device");
	}

	const auto dynamic_alloc_mesh   = CompileMesh(false, subgroup, false);
	const auto oob_index_layer_mesh = CompileMesh(true, subgroup, false);

	std::vector<const char*> enabled_extensions {VK_EXT_MESH_SHADER_EXTENSION_NAME};
	if (has_gpl) {
		enabled_extensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
		enabled_extensions.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
	}
	const float               priority = 1.0f;
	vk::DeviceQueueCreateInfo queue_info;
	queue_info.queueFamilyIndex = family;
	queue_info.queueCount       = 1;
	queue_info.pQueuePriorities = &priority;

	vk::PhysicalDeviceMeshShaderFeaturesEXT              mesh_features;
	mesh_features.meshShader = VK_TRUE;
	vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_features;
	gpl_features.graphicsPipelineLibrary = VK_TRUE;
	vk::PhysicalDeviceVulkan12Features v12_features;
	v12_features.shaderOutputLayer           = VK_TRUE;
	v12_features.bufferDeviceAddress         = VK_TRUE;
	v12_features.uniformBufferStandardLayout = VK_TRUE;
	vk::PhysicalDeviceVulkan13Features v13_features;
	v13_features.dynamicRendering = VK_TRUE;
	v13_features.pNext            = &v12_features;
	v12_features.pNext            = &mesh_features;
	mesh_features.pNext           = has_gpl ? &gpl_features : nullptr;
	vk::PhysicalDeviceFeatures2 features;
	features.features.shaderInt64 = VK_TRUE;
	features.pNext                = &v13_features;

	vk::DeviceCreateInfo device_info;
	device_info.pNext                   = &features;
	device_info.queueCreateInfoCount    = 1;
	device_info.pQueueCreateInfos       = &queue_info;
	device_info.enabledExtensionCount   = static_cast<uint32_t>(enabled_extensions.size());
	device_info.ppEnabledExtensionNames = enabled_extensions.data();
	const auto device                   = Checked(physical.createDevice(device_info), "device creation");
	dispatch.init(device);

	vk::PhysicalDeviceDriverProperties driver;
	vk::PhysicalDeviceProperties2      properties;
	properties.pNext = &driver;
	physical.getProperties2(&properties);
	const auto gpu_name = std::string(properties.properties.deviceName.data()) + " (" +
	                      driver.driverName.data() + ", " + driver.driverInfo.data() + ")";
	const auto queue = device.getQueue(family, 0);

	const auto make_module = [&](const std::vector<uint32_t>& words, const char* what) {
		vk::ShaderModuleCreateInfo info;
		info.codeSize = words.size() * sizeof(uint32_t);
		info.pCode    = words.data();
		return Checked(device.createShaderModule(info), what);
	};
	const auto dynamic_alloc_module   = make_module(dynamic_alloc_mesh, "dynamic alloc mesh module");
	const auto oob_index_layer_module = make_module(oob_index_layer_mesh, "oob index layer mesh module");
	vk::ShaderModuleCreateInfo pixel_mod_info;
	pixel_mod_info.codeSize = SolidPixelSpirv.size() * sizeof(uint32_t);
	pixel_mod_info.pCode    = SolidPixelSpirv.data();
	const auto pixel_module = Checked(device.createShaderModule(pixel_mod_info), "pixel shader module");

	vk::PushConstantRange push_range;
	push_range.stageFlags = vk::ShaderStageFlagBits::eMeshEXT | vk::ShaderStageFlagBits::eFragment;
	push_range.offset     = 0;
	push_range.size       = Recompiler::IR::NativePushConstantSize;
	vk::PipelineLayoutCreateInfo layout_info;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push_range;
	const auto layout = Checked(device.createPipelineLayout(layout_info), "pipeline layout");

	constexpr uint32_t Side       = 4u;
	constexpr uint32_t Pixels     = Side * Side;
	constexpr uint32_t LayerBytes = Pixels * 4u;
	constexpr auto     Format     = vk::Format::eR8G8B8A8Unorm;

	vk::Viewport viewport {0.0f, 0.0f, static_cast<float>(Side), static_cast<float>(Side), 0.0f, 1.0f};
	vk::Rect2D   scissor {{0, 0}, {Side, Side}};
	vk::PipelineViewportStateCreateInfo viewports;
	viewports.viewportCount = 1;
	viewports.pViewports    = &viewport;
	viewports.scissorCount  = 1;
	viewports.pScissors     = &scissor;

	vk::PipelineRasterizationStateCreateInfo raster;
	raster.polygonMode = vk::PolygonMode::eFill;
	raster.cullMode    = vk::CullModeFlagBits::eNone;
	raster.lineWidth   = 1.0f;

	vk::PipelineMultisampleStateCreateInfo multisample;
	multisample.rasterizationSamples = vk::SampleCountFlagBits::e1;

	vk::PipelineColorBlendAttachmentState blend_target;
	blend_target.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
	vk::PipelineColorBlendStateCreateInfo blend;
	blend.attachmentCount = 1;
	blend.pAttachments    = &blend_target;

	const auto build_pipeline = [&](vk::ShaderModule mesh_mod, const char* label) {
		vk::PipelineShaderStageCreateInfo mesh_stage;
		mesh_stage.stage  = vk::ShaderStageFlagBits::eMeshEXT;
		mesh_stage.module = mesh_mod;
		mesh_stage.pName  = "main";

		if (has_gpl) {
			vk::PipelineRenderingCreateInfo          view_only;
			vk::GraphicsPipelineLibraryCreateInfoEXT lib_info;
			lib_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;
			lib_info.pNext = &view_only;
			vk::GraphicsPipelineCreateInfo lib_pipe_info;
			lib_pipe_info.pNext               = &lib_info;
			lib_pipe_info.flags               = vk::PipelineCreateFlagBits::eLibraryKHR;
			lib_pipe_info.stageCount          = 1;
			lib_pipe_info.pStages             = &mesh_stage;
			lib_pipe_info.pViewportState      = &viewports;
			lib_pipe_info.pRasterizationState = &raster;
			lib_pipe_info.layout              = layout;
			const auto library = Checked(device.createGraphicsPipeline(nullptr, lib_pipe_info),
			                             (std::string("pre-rasterization library: ") + label).c_str());
			device.destroyPipeline(library);
		}

		std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
		stages[0]        = mesh_stage;
		stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
		stages[1].module = pixel_module;
		stages[1].pName  = "main";

		vk::PipelineRenderingCreateInfo rendering;
		rendering.colorAttachmentCount    = 1;
		rendering.pColorAttachmentFormats = &Format;

		vk::GraphicsPipelineCreateInfo pipeline_info;
		pipeline_info.pNext               = &rendering;
		pipeline_info.stageCount          = static_cast<uint32_t>(stages.size());
		pipeline_info.pStages             = stages.data();
		pipeline_info.pViewportState      = &viewports;
		pipeline_info.pRasterizationState = &raster;
		pipeline_info.pMultisampleState   = &multisample;
		pipeline_info.pColorBlendState    = &blend;
		pipeline_info.layout              = layout;
		return Checked(device.createGraphicsPipeline(nullptr, pipeline_info),
		               (std::string("whole mesh pipeline: ") + label).c_str());
	};

	const auto dynamic_alloc_pipeline   = build_pipeline(dynamic_alloc_module, "dynamic alloc");
	const auto oob_index_layer_pipeline = build_pipeline(oob_index_layer_module, "oob index layer");

	const auto memory_types = physical.getMemoryProperties();
	const auto allocate     = [&](const vk::MemoryRequirements& needs, vk::MemoryPropertyFlags flags) {
		for (uint32_t type = 0; type < memory_types.memoryTypeCount; type++) {
			if (((needs.memoryTypeBits >> type) & 1u) == 0u ||
			    (memory_types.memoryTypes[type].propertyFlags & flags) != flags) {
				continue;
			}
			vk::MemoryAllocateInfo info;
			info.allocationSize  = needs.size;
			info.memoryTypeIndex = type;
			return Checked(device.allocateMemory(info), "memory allocation");
		}
		Require(false, "no suitable memory type");
		return vk::DeviceMemory {};
	};

	vk::ImageCreateInfo image_info;
	image_info.imageType   = vk::ImageType::e2D;
	image_info.format      = Format;
	image_info.extent      = vk::Extent3D {Side, Side, 1u};
	image_info.mipLevels   = 1u;
	image_info.arrayLayers = Layers;
	image_info.samples     = vk::SampleCountFlagBits::e1;
	image_info.tiling      = vk::ImageTiling::eOptimal;
	image_info.usage       = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc;
	const auto image        = Checked(device.createImage(image_info), "image creation");
	const auto image_memory = allocate(device.getImageMemoryRequirements(image),
	                                   vk::MemoryPropertyFlagBits::eDeviceLocal);
	Checked(device.bindImageMemory(image, image_memory, 0), "image bind");

	const vk::ImageSubresourceRange whole {vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, Layers};
	vk::ImageViewCreateInfo         view_info;
	view_info.image            = image;
	view_info.viewType         = vk::ImageViewType::e2DArray;
	view_info.format           = Format;
	view_info.subresourceRange = whole;
	const auto view            = Checked(device.createImageView(view_info), "image view creation");

	vk::BufferCreateInfo buffer_info;
	buffer_info.size  = LayerBytes * Layers;
	buffer_info.usage = vk::BufferUsageFlagBits::eTransferDst;
	const auto buffer = Checked(device.createBuffer(buffer_info), "readback buffer creation");
	const auto buffer_memory =
	    allocate(device.getBufferMemoryRequirements(buffer),
	             vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
	Checked(device.bindBufferMemory(buffer, buffer_memory, 0), "buffer bind");

	vk::CommandPoolCreateInfo pool_info;
	pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	pool_info.queueFamilyIndex = family;
	const auto pool            = Checked(device.createCommandPool(pool_info), "command pool");
	vk::CommandBufferAllocateInfo command_info;
	command_info.commandPool        = pool;
	command_info.commandBufferCount = 1;
	const auto command =
	    Checked(device.allocateCommandBuffers(command_info), "command buffer").front();

	const auto run_draw = [&](vk::Pipeline pipeline, uint32_t s8, uint32_t s9) -> std::pair<uint32_t, uint32_t> {
		const auto move = [&](vk::ImageLayout from, vk::ImageLayout to, vk::AccessFlags source,
		                      vk::AccessFlags target, vk::PipelineStageFlags before,
		                      vk::PipelineStageFlags after) {
			vk::ImageMemoryBarrier barrier;
			barrier.srcAccessMask       = source;
			barrier.dstAccessMask       = target;
			barrier.oldLayout           = from;
			barrier.newLayout           = to;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.image               = image;
			barrier.subresourceRange    = whole;
			command.pipelineBarrier(before, after, {}, 0, nullptr, 0, nullptr, 1, &barrier);
		};

		Checked(command.reset(), "command reset");
		Checked(command.begin(vk::CommandBufferBeginInfo {}), "command begin");
		move(vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal, {},
		     vk::AccessFlagBits::eColorAttachmentWrite, vk::PipelineStageFlagBits::eTopOfPipe,
		     vk::PipelineStageFlagBits::eColorAttachmentOutput);
		vk::RenderingAttachmentInfo target;
		target.imageView   = view;
		target.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
		target.loadOp      = vk::AttachmentLoadOp::eClear;
		target.storeOp     = vk::AttachmentStoreOp::eStore;
		vk::RenderingInfo pass;
		pass.renderArea           = scissor;
		pass.layerCount           = Layers;
		pass.colorAttachmentCount = 1;
		pass.pColorAttachments    = &target;
		command.beginRendering(&pass);
		command.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
		std::array<uint32_t, Recompiler::IR::NativePushConstantSize / 4u> push {};
		push[0]                                                 = 3u;
		push[Recompiler::IR::PushData::MeshDrawDwordCount + 0u] = s8;
		push[Recompiler::IR::PushData::MeshDrawDwordCount + 1u] = s9;
		command.pushConstants(layout, push_range.stageFlags, 0, Recompiler::IR::NativePushConstantSize,
		                      push.data());
		command.drawMeshTasksEXT(1u, 1u, 1u);
		command.endRendering();
		move(vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eTransferSrcOptimal,
		     vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eTransferRead,
		     vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eTransfer);
		vk::BufferImageCopy copy;
		copy.imageSubresource = vk::ImageSubresourceLayers {vk::ImageAspectFlagBits::eColor, 0u, 0u, Layers};
		copy.imageExtent      = vk::Extent3D {Side, Side, 1u};
		command.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, buffer, 1, &copy);
		vk::BufferMemoryBarrier readback_barrier;
		readback_barrier.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
		readback_barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
		readback_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		readback_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		readback_barrier.buffer              = buffer;
		readback_barrier.offset              = 0;
		readback_barrier.size                = LayerBytes * Layers;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                        vk::PipelineStageFlagBits::eHost, {}, {}, readback_barrier, {});
		Checked(command.end(), "command end");

		vk::SubmitInfo submit;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers    = &command;
		Checked(queue.submit(1, &submit, nullptr), "queue submit");
		Checked(device.waitIdle(), "device waitIdle");

		const auto* bytes =
		    static_cast<const uint8_t*>(Checked(device.mapMemory(buffer_memory, 0, LayerBytes * Layers),
		                                        "readback map"));
		uint32_t layer0_lit = 0;
		uint32_t layer1_lit = 0;
		for (uint32_t i = 0; i < Pixels; i++) {
			if (bytes[i * 4u] != 0u) layer0_lit++;
			if (bytes[LayerBytes + i * 4u] != 0u) layer1_lit++;
		}
		device.unmapMemory(buffer_memory);
		return {layer0_lit, layer1_lit};
	};

	const auto expect = [&](const char* what, std::pair<uint32_t, uint32_t> got, uint32_t want0,
	                        uint32_t want1) {
		Require(got.first == want0 && got.second == want1,
		        std::string(what) + ": got layer0=" + std::to_string(got.first) + " layer1=" +
		            std::to_string(got.second) + ", expected " + std::to_string(want0) + "/" +
		            std::to_string(want1));
	};

	expect("valid layer 0 primitive control draws on layer 0",
	       run_draw(oob_index_layer_pipeline, 0x00200400u, 0x80000801u), Pixels, 0u);
	expect("primitive with non-provoking index >= max_vertices is culled",
	       run_draw(oob_index_layer_pipeline, 0x00500400u, 0x80000801u), 0u, 0u);
	expect("primitive with provoking index >= max_vertices is clamped and culled",
	       run_draw(oob_index_layer_pipeline, 0x00200407u, 0x80000801u), 0u, 0u);
	expect("primitive with index == vertices is culled while valid sibling on layer 1 draws",
	       run_draw(oob_index_layer_pipeline, 0x00200403u, 0x00000801u), 0u, Pixels);

	expect("skipped MeshAllocate renders zero primitives",
	       run_draw(dynamic_alloc_pipeline, (1u << 12u) | 3u, 0u), 0u, 0u);
	expect("in-bounds dynamic alloc draws triangle",
	       run_draw(dynamic_alloc_pipeline, (1u << 12u) | 3u, 0x40000000u), Pixels, 0u);
	expect("over-allocated vertices and primitives are clamped safely",
	       run_draw(dynamic_alloc_pipeline, (500u << 12u) | 500u, 0x40000000u), Pixels, 0u);
	expect("unexported primitive lanes default to culled when over-allocated",
	       run_draw(dynamic_alloc_pipeline, (500u << 12u) | 500u, 0x80000000u), 0u, 0u);
	expect("zero vertices forces zero primitives",
	       run_draw(dynamic_alloc_pipeline, (1u << 12u) | 0u, 0x40000000u), 0u, 0u);

	device.destroyCommandPool(pool);
	device.destroyBuffer(buffer);
	device.freeMemory(buffer_memory);
	device.destroyImageView(view);
	device.destroyImage(image);
	device.freeMemory(image_memory);
	device.destroyPipeline(oob_index_layer_pipeline);
	device.destroyPipeline(dynamic_alloc_pipeline);
	device.destroyPipelineLayout(layout);
	device.destroyShaderModule(pixel_module);
	device.destroyShaderModule(oob_index_layer_module);
	device.destroyShaderModule(dynamic_alloc_module);
	device.destroy();
	instance.destroy();
	std::printf("%s_draw: ok, subgroup=%u gpl=%s mesh output bounds passed on %s\n", Name,
	            subgroup, has_gpl ? "on" : "off", gpu_name.c_str());
	return 0;
}

}

int main(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "draw") == 0) return DrawMeshOutputBounds();
	VerifyCodegen();
	std::printf("%s: ok\n", Name);
	return 0;
}
