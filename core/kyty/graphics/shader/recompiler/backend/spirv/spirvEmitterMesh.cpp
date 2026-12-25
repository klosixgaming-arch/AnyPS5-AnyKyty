#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t MeshArray(EmitterState& state, spv::StorageClass storage, uint32_t type, uint32_t count) {
	const auto array = state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	return state.builder.DefineGlobalVariable(TypePointer(state, storage, array), storage);
}

uint32_t MeshElement(EmitterState& state, uint32_t variable, spv::StorageClass storage,
                     uint32_t type, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, type), pointer,
	                          variable, index);
	return pointer;
}

uint32_t MeshLoad(EmitterState& state, uint32_t variable, spv::StorageClass storage, uint32_t type,
                  uint32_t index) {
	const auto pointer = MeshElement(state, variable, storage, type, index);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, value, pointer);
	return value;
}

uint32_t MeshOutputType(EmitterState& state, IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Layer: return TypeU32(state);
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return TypeF32(state);
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return TypeF32Vector(state, 4);
		default: EXIT("unsupported mesh output kind=%u\n", static_cast<uint32_t>(kind));
	}
}

uint32_t MeshPrimitiveType(EmitterState& state) {
	const auto size = state.input_info.vertex->mesh.output_primitive_size;
	return size == 1u ? TypeU32(state) : TypeU32Vector(state, size);
}

uint32_t MeshPerPrimitiveType(EmitterState& state, bool has_layer) {
	if (has_layer) {
		return state.builder.DecoratedType(
		    spv::OpTypeStruct,
		    {{spv::OpMemberDecorate, {0, spv::DecorationBuiltIn, spv::BuiltInCullPrimitiveEXT}},
		     {spv::OpMemberDecorate, {0, spv::DecorationPerPrimitiveEXT}},
		     {spv::OpMemberDecorate, {1, spv::DecorationBuiltIn, spv::BuiltInLayer}},
		     {spv::OpMemberDecorate, {1, spv::DecorationPerPrimitiveEXT}},
		     {spv::OpDecorate, {spv::DecorationBlock}}},
		    TypeBool(state), TypeU32(state));
	}
	return state.builder.DecoratedType(
	    spv::OpTypeStruct,
	    {{spv::OpMemberDecorate, {0, spv::DecorationBuiltIn, spv::BuiltInCullPrimitiveEXT}},
	     {spv::OpMemberDecorate, {0, spv::DecorationPerPrimitiveEXT}},
	     {spv::OpDecorate, {spv::DecorationBlock}}},
	    TypeBool(state));
}

uint32_t MeshPrimitiveMember(EmitterState& state, uint32_t type, uint32_t index, uint32_t member) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type),
	                          pointer, state.mesh_per_primitive, index, ConstantU32(state, member));
	return pointer;
}

}

void DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                       uint32_t cull_distance_count) {
	const auto& mesh      = state.input_info.vertex->mesh;
	const bool  has_layer = std::ranges::any_of(state.outputs, [](const OutputBinding& output) {
		return output.kind == IR::StageOutputKind::Layer;
	});
	const auto per_primitive = MeshPerPrimitiveType(state, has_layer);
	state.builder.AddName(per_primitive, "gl_MeshPerPrimitiveEXT");
	state.mesh_per_primitive =
	    MeshArray(state, spv::StorageClassOutput, per_primitive, mesh.max_primitives);
	state.builder.AddName(state.mesh_per_primitive, "gl_MeshPrimitivesEXT");
	for (auto& output: state.outputs) {
		const auto type  = MeshOutputType(state, output.kind);
		const bool clip  = output.kind == IR::StageOutputKind::ClipDistance;
		const bool cull  = output.kind == IR::StageOutputKind::CullDistance;
		const bool layer = output.kind == IR::StageOutputKind::Layer;
		if (layer) {
			output.variable_id = state.mesh_per_primitive;
		} else {
			auto& variable = clip ? state.clip_distance_variable
			                 : cull ? state.cull_distance_variable : output.variable_id;
			if (variable == 0) {
				const auto element_type =
				    clip || cull
				        ? state.builder.Type(spv::OpTypeArray, type,
				                             ConstantU32(state, clip ? clip_distance_count
				                                                     : cull_distance_count))
				        : type;
				variable = MeshArray(state, spv::StorageClassOutput, element_type, mesh.max_vertices);
				state.interface_variables.push_back(variable);
				state.builder.AddName(variable, output.debug_name.c_str());
				if (output.kind == IR::StageOutputKind::Parameter) {
					state.builder.AddAnnotation(spv::OpDecorate, variable,
					                            spv::DecorationLocation, output.location);
				} else {
					const auto builtin = clip ? spv::BuiltInClipDistance
					                     : cull ? spv::BuiltInCullDistance
					                            : spv::BuiltInPosition;
					state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn,
					                            builtin);
					if (output.kind == IR::StageOutputKind::Position) {
						state.builder.AddAnnotation(spv::OpDecorate, variable,
						                            spv::DecorationInvariant);
					}
				}
			}
			output.variable_id = variable;
		}
		output.mesh_data_variable =
		    MeshArray(state, layer ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, type,
		              layer ? mesh.max_vertices : state.lane_count);
	}
	if (state.profile.mesh_lds_padding) {
		const auto allocation_length = state.builder.SpecConstant(
		    TypeU32(state), MeshAllocationLengthSpecId, MeshAllocationBaseDwords);
		const auto allocation_array =
		    state.builder.Type(spv::OpTypeArray, TypeU32(state), allocation_length);
		state.mesh_allocation = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassWorkgroup, allocation_array), spv::StorageClassWorkgroup);
	} else {
		state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), MeshAllocationBaseDwords);
	}
	state.mesh_primitive_data =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.mesh_primitives = MeshArray(state, spv::StorageClassOutput, MeshPrimitiveType(state),
	                                  mesh.max_primitives);
	state.interface_variables.push_back(state.mesh_primitives);
	state.interface_variables.push_back(state.mesh_per_primitive);
	constexpr spv::BuiltIn indices[] = {spv::BuiltInPrimitivePointIndicesEXT,
	                                    spv::BuiltInPrimitiveLineIndicesEXT,
	                                    spv::BuiltInPrimitiveTriangleIndicesEXT};
	EXIT_IF(mesh.output_primitive_size == 0u || mesh.output_primitive_size > 3u);
	state.builder.AddAnnotation(spv::OpDecorate, state.mesh_primitives, spv::DecorationBuiltIn,
	                            indices[mesh.output_primitive_size - 1u]);
}

uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	const auto output = std::ranges::find_if(state.outputs, [=](const OutputBinding& binding) {
		return binding.kind == kind && binding.index == index;
	});
	if (output == state.outputs.end()) {
		EXIT("mesh export has no output binding: kind=%u index=%u\n", static_cast<uint32_t>(kind),
		     index);
	}
	const bool shared = kind == IR::StageOutputKind::Layer;
	return MeshElement(
	    state, output->mesh_data_variable,
	    shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, MeshOutputType(state, kind),
	    shared ? EmitLocalInvocationIndex(state) : ConstantU32(state, state.lane_half));
}

uint32_t MeshPrimitivePointer(EmitterState& state) {
	return MeshElement(state, state.mesh_primitive_data, spv::StorageClassPrivate, TypeU32(state),
	                   ConstantU32(state, state.lane_half));
}

void EmitMeshLayerStore(EmitterState& state, uint32_t layer) {
	const auto index    = EmitLocalInvocationIndex(state);
	const auto in_range = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpULessThan, TypeBool(state), in_range, index,
	                          ConstantU32(state, state.input_info.vertex->mesh.max_vertices));
	EmitIfCondition(state, in_range, [&] {
		const auto output = std::ranges::find_if(state.outputs, [](const OutputBinding& binding) {
			return binding.kind == IR::StageOutputKind::Layer;
		});
		if (output == state.outputs.end()) {
			EXIT("mesh export has no output binding: kind=%u index=0\n",
			     static_cast<uint32_t>(IR::StageOutputKind::Layer));
		}
		const auto pointer = MeshElement(state, output->mesh_data_variable,
		                                 spv::StorageClassWorkgroup, TypeU32(state), index);
		state.builder.AddFunction(spv::OpStore, pointer, layer);
	});
}

void EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		const auto allocation = ctx.Arg(inst, 0);
		for (uint32_t field = 0; field < 2; field++) {
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), value, allocation,
			                          ConstantU32(state, field * 12u),
			                          ConstantU32(state, field == 0 ? 10u : 11u));
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup,
			                TypeU32(state), ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
	});
}

void EmitMeshEntryPoint(EmitterState& state) {
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	state.lane_half       = 0;
	const auto zero_first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), zero_first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, zero_first, [&] {
		for (uint32_t field = 0; field < 2; field++) {
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup, TypeU32(state),
			                ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, ConstantU32(state, 0));
		}
	});
	const auto& mesh = state.input_info.vertex->mesh;
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half    = half;
		const auto pointer = MeshElement(state, state.mesh_primitive_data, spv::StorageClassPrivate,
		                                 TypeU32(state), ConstantU32(state, half));
		state.builder.AddFunction(spv::OpStore, pointer, ConstantU32(state, 0x80000000u));
		for (const auto& output: state.outputs) {
			if (output.kind != IR::StageOutputKind::Layer) {
				continue;
			}
			const auto index    = EmitLocalInvocationIndex(state);
			const auto in_range = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpULessThan, TypeBool(state), in_range, index,
			                          ConstantU32(state, mesh.max_vertices));
			EmitIfCondition(state, in_range, [&] {
				const auto layer_ptr =
				    MeshElement(state, output.mesh_data_variable, spv::StorageClassWorkgroup,
				                TypeU32(state), index);
				state.builder.AddFunction(spv::OpStore, layer_ptr, ConstantU32(state, 0));
			});
		}
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	EmitBarrier(state);
	const auto raw_verts = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                TypeU32(state), ConstantU32(state, 0));
	const auto raw_prims = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                TypeU32(state), ConstantU32(state, 1));
	const auto vertices  = EmitUMin32(state, raw_verts, ConstantU32(state, mesh.max_vertices));
	const auto  no_verts  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), no_verts, vertices,
	                          ConstantU32(state, 0));
	const auto clamped_prims =
	    EmitUMin32(state, raw_prims, ConstantU32(state, mesh.max_primitives));
	const auto primitives = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), primitives, no_verts,
	                          ConstantU32(state, 0), clamped_prims);
	state.builder.AddFunction(spv::OpSetMeshOutputsEXT, vertices, primitives);
	const auto max_vertex =
	    EmitBinaryU32(state, spv::OpISub, EmitUMax32(state, vertices, ConstantU32(state, 1)),
	                  ConstantU32(state, 1));
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value =
				    MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate, type,
				             ConstantU32(state, half));
				uint32_t pointer;
				if (output.kind == IR::StageOutputKind::ClipDistance ||
				    output.kind == IR::StageOutputKind::CullDistance) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type), pointer,
					    output.variable_id, index, ConstantU32(state, output.index));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput, type, index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index,
		                          primitives);
		EmitIfCondition(state, is_primitive, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data, spv::StorageClassPrivate,
			                             TypeU32(state), ConstantU32(state, half));
			const auto size = state.input_info.vertex->mesh.output_primitive_size;
			const auto type = MeshPrimitiveType(state);
			uint32_t   vertex[3] {};
			uint32_t   any_oob = 0;
			for (uint32_t component = 0; component < size; component++) {
				const auto raw_idx = state.builder.AllocateId();
				state.builder.AddFunction(
				    spv::OpBitFieldUExtract, TypeU32(state), raw_idx, packed,
				    ConstantU32(state, component * 10u), ConstantU32(state, 9));
				const auto oob = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpUGreaterThanEqual, TypeBool(state), oob, raw_idx,
				                          vertices);
				if (any_oob == 0) {
					any_oob = oob;
				} else {
					const auto merged = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpLogicalOr, TypeBool(state), merged, any_oob,
					                          oob);
					any_oob = merged;
				}
				vertex[component] = EmitUMin32(state, raw_idx, max_vertex);
			}
			auto primitive = vertex[0];
			if (size > 1u) {
				primitive = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, type, primitive,
				                          std::span<const uint32_t>(vertex, size));
			}
			state.builder.AddFunction(
			    spv::OpStore,
			    MeshElement(state, state.mesh_primitives, spv::StorageClassOutput, type, index),
			    primitive);
			const auto null_bit =
			    EmitBinaryU32(state, spv::OpBitwiseAnd, packed, ConstantU32(state, 0x80000000u));
			const auto culled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), culled, null_bit,
			                          ConstantU32(state, 0));
			const auto oob_culled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLogicalOr, TypeBool(state), oob_culled, culled,
			                          any_oob);
			auto decision = oob_culled;
			for (const auto& output: state.outputs) {
				if (output.kind != IR::StageOutputKind::Layer) {
					continue;
				}
				const auto layer = MeshLoad(state, output.mesh_data_variable,
				                            spv::StorageClassWorkgroup, TypeU32(state),
				                            vertex[state.input_info.vertex->mesh.provoking_vertex]);
				const auto base =
				    state.builder.SpecConstant(TypeU32(state), MeshLayerBaseSpecId, 0u);
				const auto count =
				    state.builder.SpecConstant(TypeU32(state), MeshLayerCountSpecId, 0u);
				const auto relative   = EmitBinaryU32(state, spv::OpISub, layer, base);
				const auto unwindowed = state.builder.AllocateId();
				const auto in_range   = state.builder.AllocateId();
				const auto inside     = state.builder.AllocateId();
				const auto outside    = state.builder.AllocateId();
				const auto selected   = state.builder.AllocateId();
				const auto discarded  = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpIEqual, TypeBool(state), unwindowed, count,
				                          ConstantU32(state, 0));
				state.builder.AddFunction(spv::OpULessThan, TypeBool(state), in_range, relative,
				                          count);
				state.builder.AddFunction(spv::OpLogicalOr, TypeBool(state), inside, unwindowed,
				                          in_range);
				state.builder.AddFunction(spv::OpLogicalNot, TypeBool(state), outside, inside);
				state.builder.AddFunction(spv::OpSelect, TypeU32(state), selected, inside, relative,
				                          ConstantU32(state, 0));
				state.builder.AddFunction(spv::OpLogicalOr, TypeBool(state), discarded, decision,
				                          outside);
				decision = discarded;
				state.builder.AddFunction(
				    spv::OpStore, MeshPrimitiveMember(state, TypeU32(state), index, 1), selected);
			}
			state.builder.AddFunction(
			    spv::OpStore, MeshPrimitiveMember(state, TypeBool(state), index, 0), decision);
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

}

namespace Libs::Graphics::ShaderRecompiler::Spirv {

uint32_t MeshWorkgroupBytes(std::span<const uint32_t> spirv) {
	if (spirv.size() < 5u || spirv[0] != spv::MagicNumber) {
		return 0;
	}
	std::unordered_set<uint32_t>           aliased;
	std::unordered_map<uint32_t, uint64_t> array_strides;
	std::unordered_map<uint64_t, uint64_t> member_offsets;
	std::unordered_map<uint32_t, uint64_t> constants;
	std::unordered_map<uint32_t, uint64_t> type_sizes;
	std::unordered_map<uint32_t, uint32_t> workgroup_pointer_elem;
	uint64_t                               total       = 0;
	uint64_t                               aliased_max = 0;
	for (size_t at = 5; at < spirv.size();) {
		const uint32_t count = spirv[at] >> spv::WordCountShift;
		if (count == 0 || at + count > spirv.size()) {
			return 0;
		}
		const auto opcode = static_cast<spv::Op>(spirv[at] & spv::OpCodeMask);
		if (opcode == spv::OpFunction) break;
		if (opcode == spv::OpDecorate && count >= 3u) {
			const auto deco = static_cast<spv::Decoration>(spirv[at + 2u]);
			if (deco == spv::DecorationAliased) {
				aliased.insert(spirv[at + 1u]);
			} else if (deco == spv::DecorationArrayStride && count >= 4u) {
				array_strides[spirv[at + 1u]] = spirv[at + 3u];
			}
		} else if (opcode == spv::OpMemberDecorate && count >= 5u &&
		           static_cast<spv::Decoration>(spirv[at + 3u]) == spv::DecorationOffset) {
			const uint64_t key = (static_cast<uint64_t>(spirv[at + 1u]) << 32u) | spirv[at + 2u];
			member_offsets[key] = spirv[at + 4u];
		} else if ((opcode == spv::OpConstant || opcode == spv::OpSpecConstant) && count == 4u) {
			constants[spirv[at + 2u]] = spirv[at + 3u];
		} else if (opcode == spv::OpTypeBool && count >= 2u) {
			type_sizes[spirv[at + 1u]] = 4u;
		} else if ((opcode == spv::OpTypeInt || opcode == spv::OpTypeFloat) && count >= 3u) {
			type_sizes[spirv[at + 1u]] = std::max<uint64_t>(spirv[at + 2u] / 8u, 1u);
		} else if (opcode == spv::OpTypeArray && count >= 4u) {
			const auto elem = type_sizes.find(spirv[at + 2u]);
			const auto len  = constants.find(spirv[at + 3u]);
			if (elem != type_sizes.end() && len != constants.end()) {
				const auto     stride_it = array_strides.find(spirv[at + 1u]);
				const uint64_t stride    = stride_it != array_strides.end() ? stride_it->second : elem->second;
				type_sizes[spirv[at + 1u]] = std::min<uint64_t>(stride * len->second, UINT32_MAX);
			}
		} else if (opcode == spv::OpTypeStruct && count >= 2u) {
			uint64_t end = 0;
			for (uint32_t i = 2u; i < count; i++) {
				const uint64_t key = (static_cast<uint64_t>(spirv[at + 1u]) << 32u) | (i - 2u);
				const auto member = type_sizes.find(spirv[at + i]);
				const auto offset = member_offsets.find(key);
				if (member == type_sizes.end() || offset == member_offsets.end()) {
					end = UINT32_MAX;
					break;
				}
				end = std::max(end, offset->second + member->second);
			}
			type_sizes[spirv[at + 1u]] = std::min<uint64_t>(end, UINT32_MAX);
		} else if (opcode == spv::OpTypePointer && count >= 4u &&
		           static_cast<spv::StorageClass>(spirv[at + 2u]) == spv::StorageClassWorkgroup) {
			workgroup_pointer_elem[spirv[at + 1u]] = spirv[at + 3u];
		} else if (opcode == spv::OpVariable && count >= 4u &&
		           static_cast<spv::StorageClass>(spirv[at + 3u]) == spv::StorageClassWorkgroup) {
			const auto ptr = workgroup_pointer_elem.find(spirv[at + 1u]);
			if (ptr == workgroup_pointer_elem.end()) return 0;
			const auto size = type_sizes.find(ptr->second);
			if (size == type_sizes.end()) return 0;
			if (aliased.contains(spirv[at + 2u])) {
				aliased_max = std::max(aliased_max, size->second);
			} else {
				total += size->second;
			}
		}
		at += count;
	}
	return static_cast<uint32_t>(
	    std::min<uint64_t>(total + aliased_max, std::numeric_limits<uint32_t>::max()));
}

}
