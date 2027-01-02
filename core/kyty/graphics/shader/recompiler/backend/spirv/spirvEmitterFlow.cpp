#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "common/logging/log.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <mutex>
#include <optional>
#include <set>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

void NoteFirstLaneShuffle(const EmitterState& state) {
	static std::mutex mutex;
	static std::set<std::pair<ShaderType, uint64_t>> shaders;
	{
		std::scoped_lock lock(mutex);
		if (!shaders.emplace(state.program.stage, state.program.shader_hash).second) {
			return;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader {} 0x{:016x}: using the legacy first-lane shuffle despite unadvertised subgroup support "
	    "(stages=0x{:x}, ballot={}, shuffle={}, quad={})\n",
	    StageName(state.program.stage), state.program.shader_hash, state.profile.subgroup_stages,
	    state.profile.subgroup_ballot, state.profile.subgroup_shuffle, state.profile.subgroup_quad));
}

bool UserDataDwordIndex(const EmitterState& state, IR::ScalarReg reg, uint32_t& dword_index) {
	const auto register_index = IR::RegIndex(reg);
	const auto& registers = state.program.info.user_data_registers;
	const auto  found     = std::lower_bound(registers.begin(), registers.end(), register_index);
	if (found == registers.end() || *found != register_index) {
		return false;
	}
	dword_index = static_cast<uint32_t>(found - registers.begin());
	return true;
}

uint32_t EmitInterpolatedBarycentrics(EmitterState& state, uint32_t variable, bool at_sample) {
	const auto coordinates = state.builder.AllocateId();
	state.builder.RequireCapability(spv::CapabilityInterpolationFunction);
	if (at_sample) {
		const auto sample_id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeI32(state), sample_id,
		                          InputVariableForKind(state, IR::StageInputKind::SampleId));
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
		                          GlslStd450(state), GLSLstd450InterpolateAtSample, variable,
		                          sample_id);
	} else {
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
		                          GlslStd450(state), GLSLstd450InterpolateAtCentroid, variable);
	}
	return coordinates;
}

uint32_t EmitBuiltinU32(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	if (kind == IR::StageInputKind::PackedAncillary) {
		const auto primitive = EmitPushDataLoad(state, ConstantU32(state, IR::PushData::AncillaryDrawDword));
		const auto sample = EmitBinaryU32(state, spv::OpShiftLeftLogical,
		                                  EmitBuiltinU32(state, IR::StageInputKind::SampleId, 0),
		                                  ConstantU32(state, 8));
		const auto layer = EmitBinaryU32(state, spv::OpShiftLeftLogical,
		                                 EmitBuiltinU32(state, IR::StageInputKind::Layer, 0),
		                                 ConstantU32(state, 16));
		return EmitBinaryU32(state, spv::OpBitwiseOr, primitive,
		                     EmitBinaryU32(state, spv::OpBitwiseOr, sample, layer));
	}
	if (kind == IR::StageInputKind::LocalInvocationIndex) {
		return EmitLocalInvocationIndex(state);
	}
	if (state.lane_count == 2 && (kind == IR::StageInputKind::LocalInvocationId ||
	                              kind == IR::StageInputKind::GlobalInvocationId)) {
		const auto* cs      = ShaderWorkgroupInput(state.program.stage, state.input_info);
		if (cs == nullptr) {
			return ConstantU32(state, 0);
		}
		uint32_t    divisor = 1;
		for (uint32_t axis = 0; axis < component; axis++) {
			divisor *= std::max(cs->threads_num[axis], 1u);
		}
		const auto size = std::max(cs->threads_num[component], 1u);
		uint32_t   local = ConstantU32(state, 0);
		if (size > 1u) {
			const auto flat    = EmitLocalInvocationIndex(state);
			uint32_t   divided = flat;
			if (divisor > 1u) {
				divided = std::has_single_bit(divisor)
				              ? EmitBinaryU32(state, spv::OpShiftRightLogical, flat,
				                              ConstantU32(state, static_cast<uint32_t>(std::countr_zero(divisor))))
				              : EmitBinaryU32(state, spv::OpUDiv, flat, ConstantU32(state, divisor));
			}
			const uint64_t total_threads = uint64_t {std::max(cs->threads_num[0], 1u)} *
			                               std::max(cs->threads_num[1], 1u) *
			                               std::max(cs->threads_num[2], 1u);
			if (component == 2u && total_threads % 64u == 0u) {
				local = divided;
			} else if (std::has_single_bit(size)) {
				local = EmitBinaryU32(state, spv::OpBitwiseAnd, divided, ConstantU32(state, size - 1u));
			} else {
				local = EmitBinaryU32(state, spv::OpUMod, divided, ConstantU32(state, size));
			}
		}
		if (kind == IR::StageInputKind::LocalInvocationId) {
			return local;
		}
		const auto group = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, component);
		if (size == 1u) {
			return group;
		}
		const auto base = std::has_single_bit(size)
		                      ? EmitBinaryU32(state, spv::OpShiftLeftLogical, group,
		                                      ConstantU32(state, static_cast<uint32_t>(std::countr_zero(size))))
		                      : EmitBinaryU32(state, spv::OpIMul, group, ConstantU32(state, size));
		return EmitAddU32(state, local, base);
	}
	const bool centroid = kind == IR::StageInputKind::BaryCoordSmoothCentroid;
	const bool sample = kind == IR::StageInputKind::BaryCoordSmoothSample;
	const auto variable = InputVariableForKind(
	    state, centroid || sample ? IR::StageInputKind::BaryCoordSmooth : kind);
	if (variable == 0) {
		return ConstantU32(state, 0);
	}
	if (kind == IR::StageInputKind::FrontFacing) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeBool(state), value, variable);
		const bool all_bits = state.input_info.pixel->ps_front_face_all_bits;
		const auto front = ConstantU32(state, all_bits ? 0xffffffffu : 0x3f800000u);
		const auto back  = ConstantU32(state, all_bits ? 0u : 0xbf800000u);
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), bits, value, front, back);
		return bits;
	}
	if (kind == IR::StageInputKind::VertexIndex || kind == IR::StageInputKind::InstanceIndex ||
	    kind == IR::StageInputKind::InvocationId || kind == IR::StageInputKind::PrimitiveId ||
	    kind == IR::StageInputKind::Layer || kind == IR::StageInputKind::SampleId ||
	    kind == IR::StageInputKind::BaseVertex || kind == IR::StageInputKind::BaseInstance) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeI32(state), value, variable);
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		if (kind == IR::StageInputKind::Layer) {
			const auto base = state.builder.SpecConstant(TypeU32(state), MeshLayerBaseSpecId, 0u);
			return EmitAddU32(state, bits, base);
		}
		return bits;
	}
	if (kind == IR::StageInputKind::FragCoord || kind == IR::StageInputKind::TessCoord) {
		const auto pointer = state.builder.AllocateId();
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, variable, ConstantU32(state, component));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	if (centroid || sample || kind == IR::StageInputKind::BaryCoordSmooth ||
	    kind == IR::StageInputKind::BaryCoordNoPerspective) {
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		if (centroid || sample) {
			auto& coordinates = sample ? state.sample_barycentrics : state.centroid_barycentrics;
			if (coordinates == 0) {
				coordinates = EmitInterpolatedBarycentrics(state, variable, sample);
			}
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), value,
			                          coordinates, component + 1u);
		} else {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain,
			                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
			                          pointer, variable, ConstantU32(state, component + 1u));
			state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		}
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	return EmitInputComponentU32(state, kind, component);
}

uint32_t EmitSourceLaneActive(ValueEmitContext& ctx, uint32_t exec, uint32_t lane) {
	auto&      state  = ctx.state;
	const auto scope  = ConstantU32(state, spv::ScopeSubgroup);
	const auto ballot = EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(state, scope, exec);
	if (ctx.half != 0) {
		lane = EmitAndConstant(state, lane, 31);
	}
	return EmitNative<spv::OpGroupNonUniformBallotBitExtract, IR::Type::U1>(state, scope, ballot,
	                                                                        lane);
}

uint32_t EmitDppWriteCondition(ValueEmitContext& ctx, const IR::DppMoveFlags& flags,
                               uint32_t exec) {
	auto&    state    = ctx.state;
	uint32_t writable = exec;
	uint32_t lane     = 0;
	const auto enable = [&](uint32_t mask, uint32_t group_shift) {
		if (mask == 0xfu) return;
		lane = lane != 0 ? lane : EmitSubgroupLocalInvocationId(state);
		const auto group = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, lane, ConstantU32(state, group_shift), ConstantU32(state, 2));
		const auto bit = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, ConstantU32(state, mask), group, ConstantU32(state, 1));
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0)));
	};
	enable(flags.bank_mask, 2u);
	enable(flags.row_mask, 4u);
	const bool row_shift = flags.control > 0x100u && flags.control < 0x120u &&
	                       flags.control != 0x110u;
	if (flags.bound_control || (flags.fetch_inactive && !row_shift)) {
		return writable;
	}
	const auto target = EmitDppTargetLane(state, flags);
	if (row_shift) {
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable, target.valid);
	}
	if (!flags.fetch_inactive) {
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  EmitSourceLaneActive(ctx, exec, target.lane));
	}
	return writable;
}

uint32_t LoadVertexParameter(EmitterState& state, const InputBinding& input, uint32_t vertex,
                             uint32_t chan) {
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassInput, TypeF32(state)), pointer,
	                          input.variable_id, ConstantU32(state, vertex),
	                          ConstantU32(state, chan & 3u));
	state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
	return value;
}

uint32_t LoadProvokingParameter(EmitterState& state, const InputBinding& input, uint32_t chan) {
	const auto last = Binary(state, spv::OpINotEqual, TypeBool(state),
	                         Binary(state, spv::OpBitwiseAnd, TypeU32(state), EmitDrawWord(state, ShaderDrawWords::Flags),
	                                ConstantU32(state, ShaderDrawWords::LastVertex)),
	                         ConstantU32(state, 0));
	return Select(state, TypeF32(state), last, LoadVertexParameter(state, input, 2, chan),
	              LoadVertexParameter(state, input, 0, chan));
}

uint32_t MapExportComponents(EmitterState& state, uint32_t value, uint32_t vector_type, uint32_t export_index) {
	const auto component_type = vector_type == TypeF32Vector(state, 4)   ? TypeF32(state)
	                            : vector_type == TypeI32Vector(state, 4) ? TypeI32(state)
	                                                                     : TypeU32(state);
	const auto word  = EmitDrawWord(state, ShaderDrawWords::MappingWord(export_index));
	const auto shift = ShaderDrawWords::MappingShift(export_index);
	uint32_t   components[4] {};
	for (uint32_t component = 0; component < 4u; component++) {
		const auto select = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), select, word,
		                          ConstantU32(state, shift + component * 2u), ConstantU32(state, 2));
		components[component] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpVectorExtractDynamic, component_type, components[component], value, select);
	}
	const auto mapped = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, vector_type, mapped, components[0], components[1],
	                          components[2], components[3]);
	return mapped;
}

uint32_t EmitPixelAttribute(EmitterState& state, const InputBinding& input, uint32_t attr,
                            uint32_t chan, bool linear, std::optional<uint32_t> half) {
	const auto select = [&](uint32_t value) {
		if (!half) {
			return value;
		}
		const auto bits     = state.builder.AllocateId();
		const auto unpacked = state.builder.AllocateId();
		const auto word     = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
		                          GlslStd450(state), GLSLstd450UnpackHalf2x16, bits);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), word, unpacked, *half);
		return word;
	};
	if (!input.per_vertex) {
		const auto vector    = state.builder.AllocateId();
		const auto component = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeF32Vector(state, 4), vector, input.variable_id);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), component, vector,
		                          chan & 3u);
		return select(component);
	}
	if (PixelParameterIsFlat(state, attr)) {
		return select(LoadProvokingParameter(state, input, chan));
	}
	const auto barycentric_kind = linear ? IR::StageInputKind::BaryCoordNoPerspective
	                                     : IR::StageInputKind::BaryCoordSmooth;
	const auto barycentric      = InputVariableForKind(state, barycentric_kind);
	const auto base             = select(LoadVertexParameter(state, input, 0, chan));
	auto       sum              = base;
	for (uint32_t vertex = 1; vertex < 3u; vertex++) {
		const auto pointer = state.builder.AllocateId();
		const auto weight  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, barycentric, ConstantU32(state, vertex));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), weight, pointer);
		const auto delta = Binary(state, spv::OpFSub, TypeF32(state),
		                          select(LoadVertexParameter(state, input, vertex, chan)), base);
		sum = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, delta, weight, sum);
	}
	return sum;
}

uint32_t EmitAttribute(EmitterState& state, uint32_t attr, uint32_t chan, bool linear) {
	const auto* input = InputBindingForParameter(state, attr);
	if (input == nullptr || input->variable_id == 0) {
		return ConstantU32(state, 0);
	}
	if (state.program.stage == ShaderType::Vertex || state.program.stage == ShaderType::Local) {
		return EmitVertexParameterComponentU32(state, *input, chan & 3u);
	}
	const auto value = EmitPixelAttribute(state, *input, attr, chan, linear, std::nullopt);
	const auto bits  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t EmitInterpolationParameter(ValueEmitContext& ctx, uint32_t attr, uint32_t chan,
                                    uint32_t mode) {
	auto&       state = ctx.state;
	const auto* input = InputBindingForParameter(state, attr);
	if (input == nullptr || input->variable_id == 0) {
		return ConstantU32(state, 0);
	}
	if (!input->per_vertex) {
		return EmitAttribute(ctx.state, attr, chan, input->no_perspective);
	}
	uint32_t value = mode == 2u && PixelParameterIsFlat(state, attr)
	                     ? LoadProvokingParameter(state, *input, chan)
	                     : LoadVertexParameter(state, *input, (mode + 1u) % 3u, chan);
	if (!PixelParameterIsCustom(state, attr) && mode < 2u) {
		const auto delta = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFSub, TypeF32(state), delta, value,
		                          LoadVertexParameter(state, *input, 0, chan));
		value = delta;
	}
	const auto bits = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t MrtOutputMode(const EmitterState& state, const IR::ExportInfo& exp) {
	if (state.program.stage != ShaderType::Pixel || exp.kind != IR::ExportTargetKind::Mrt ||
	    exp.index >= std::size(state.input_info.pixel->target_output_mode)) {
		return 0;
	}
	return state.input_info.pixel->target_output_mode[exp.index];
}

uint32_t ExportRawComponent(ValueEmitContext& ctx, uint32_t vector, uint32_t component) {
	const auto value = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), value, vector,
	                              component);
	return value;
}

uint32_t ExportVector(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp,
                      uint32_t vector_type) {
	auto&      state          = ctx.state;
	const bool     integer_output = vector_type != TypeF32Vector(state, 4);
	const uint32_t output_mode    = MrtOutputMode(state, exp);
	const bool     export_32_ar   = !exp.compr && output_mode == 3u;
	if (exp.compr && !integer_output) {
		auto unpack = GLSLstd450UnpackHalf2x16;
		switch (output_mode) {
			case 5: unpack = GLSLstd450UnpackUnorm2x16; break;
			case 6: unpack = GLSLstd450UnpackSnorm2x16; break;
			default: break;
		}
		uint32_t f32[4] = {ConstantF32(state, 0), ConstantF32(state, 0), ConstantF32(state, 0),
		                   ConstantF32(state, 0x3f800000u)};
		for (uint32_t pair = 0; pair < 2u; pair++) {
			if ((exp.en & (3u << (pair * 2u))) == 0u) {
				continue;
			}
			const auto packed   = state.builder.AllocateId();
			const auto unpacked = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), packed, data, pair);
			state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
			                          GlslStd450(state), unpack, packed);
			for (uint32_t lane = 0; lane < 2u; lane++) {
				const auto component = pair * 2u + lane;
				if (((exp.en >> component) & 1u) != 0u) {
					f32[component] = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state),
					                          f32[component], unpacked, lane);
				}
			}
		}
		const auto vector = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), vector,
		                          f32[0], f32[1], f32[2], f32[3]);
		return vector;
	}
	if (exp.compr || exp.en != 0xfu || export_32_ar) {
		uint32_t raw[4] = {
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, integer_output ? 1u : 0x3f800000u),
		};
		if (exp.compr) {
			const auto extract = vector_type == TypeU32Vector(state, 4) ? spv::OpBitFieldUExtract
			                                                            : spv::OpBitFieldSExtract;
			for (uint32_t pair = 0; pair < 2u; pair++) {
				if ((exp.en & (3u << (pair * 2u))) == 0u) {
					continue;
				}
				const auto packed = ExportRawComponent(ctx, data, pair);
				for (uint32_t lane = 0; lane < 2u; lane++) {
					const auto component = pair * 2u + lane;
					if (((exp.en >> component) & 1u) == 0u) {
						continue;
					}
					raw[component] = state.builder.AllocateId();
					state.builder.AddFunction(extract, TypeU32(state), raw[component], packed,
					                          ConstantU32(state, lane * 16u),
					                          ConstantU32(state, 16));
				}
			}
		} else if (export_32_ar) {
			if ((exp.en & 1u) != 0u) {
				raw[0] = ExportRawComponent(ctx, data, 0u);
			}
			if ((exp.en & 2u) != 0u) {
				raw[3] = ExportRawComponent(ctx, data, 1u);
			} else if ((exp.en & 8u) != 0u) {
				raw[3] = ExportRawComponent(ctx, data, 3u);
			}
		} else {
			for (uint32_t component = 0; component < 4u; component++) {
				if (((exp.en >> component) & 1u) != 0u) {
					raw[component] = ExportRawComponent(ctx, data, component);
				}
			}
		}
		data = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), data,
		                          raw[0], raw[1], raw[2], raw[3]);
	}
	if (vector_type == TypeU32Vector(state, 4)) {
		return data;
	}
	return Unary(state, spv::OpBitcast, vector_type, data);
}

uint32_t DistancePointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	if (state.program.stage == ShaderType::Mesh) {
		return MeshOutputPointer(state, kind, index);
	}
	const auto variable = kind == IR::StageOutputKind::ClipDistance ? state.clip_distance_variable
	                                                                : state.cull_distance_variable;
	const auto pointer  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassOutput, TypeF32(state)), pointer,
	                          variable, ConstantU32(state, index));
	return pointer;
}

void EmitUserClipDistances(EmitterState& state, uint32_t position) {
	uint32_t index = 0;
	for (auto mask = state.user_clip_planes; mask != 0; mask &= mask - 1u) {
		const auto dword = state.program.bindings.ClipPlaneDword() + 4u * std::countr_zero(mask);
		uint32_t   components[4] {};
		for (uint32_t i = 0; i < 4; i++) {
			components[i] = Unary(state, spv::OpBitcast, TypeF32(state),
			                      EmitShaderDataDwordLoad(state, dword + i));
		}
		const auto plane = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), plane,
		                          components[0], components[1], components[2], components[3]);
		state.builder.AddFunction(
		    spv::OpStore, DistancePointer(state, IR::StageOutputKind::ClipDistance, index++),
		    Binary(state, spv::OpDot, TypeF32(state), plane, position));
	}
}

void EmitAuxPositionExport(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp) {
	auto& state = ctx.state;
	for (uint32_t component = 0; component < 4; component++) {
		if ((exp.en & (1u << component)) == 0) {
			continue;
		}
		const auto output = IR::DecodePositionExportComponent(
		    state.input_info.vertex->pa_cl_vs_out_cntl, exp.index, component);
		if (output.layer || output.viewport) {
			const auto raw = ExportRawComponent(ctx, data, component);
			if (output.layer) {
				const auto layer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), layer, raw,
				                          ConstantU32(state, 0x7ffu));
				if (state.program.stage == ShaderType::Mesh) {
					EmitMeshLayerStore(state, layer);
				} else {
					state.builder.AddFunction(spv::OpStore, state.layer_variable, layer);
				}
			}
			if (output.viewport) {
				const auto viewport = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), viewport, raw,
				                          ConstantU32(state, 16), ConstantU32(state, 4));
				state.builder.AddFunction(spv::OpStore, state.viewport_index_variable, viewport);
			}
			continue;
		}
		if (!output.point_size && output.clip_distance == UINT32_MAX &&
		    output.cull_distance == UINT32_MAX) {
			continue;
		}

		const auto raw = ExportRawComponent(ctx, data, component);
		const auto f32 = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
		if (output.point_size) {
			state.builder.AddFunction(spv::OpStore, state.point_size_variable, f32);
			continue;
		}
		auto StoreDistance = [&](IR::StageOutputKind kind, uint32_t index) {
			if (index != UINT32_MAX) {
				state.builder.AddFunction(spv::OpStore, DistancePointer(state, kind, index), f32);
			}
		};
		StoreDistance(IR::StageOutputKind::ClipDistance, output.clip_distance);
		StoreDistance(IR::StageOutputKind::CullDistance, output.cull_distance);
	}
}

uint32_t ConvertClipCoordinate(EmitterState& state, uint32_t coordinate, float scale,
                               float offset, float half_extent) {
	const auto window  = state.builder.AllocateId();
	const auto biased  = state.builder.AllocateId();
	const auto divided = state.builder.AllocateId();
	const auto ndc     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFMul, TypeF32(state), window, coordinate,
	                          ConstantF32Value(state, scale));
	state.builder.AddFunction(spv::OpFAdd, TypeF32(state), biased, window,
	                          ConstantF32Value(state, offset));
	state.builder.AddFunction(spv::OpFDiv, TypeF32(state), divided, biased,
	                          ConstantF32Value(state, half_extent));
	state.builder.AddFunction(spv::OpFSub, TypeF32(state), ndc, divided,
	                          ConstantF32Value(state, 1.0f));
	return ndc;
}

uint32_t ConvertPositionToClipSpace(EmitterState& state, uint32_t position) {
	const auto& transform = state.input_info.vertex->clip_space;
	uint32_t    components[4] {};
	for (uint32_t i = 0; i < 4; i++) {
		components[i] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), components[i], position,
		                          i);
	}
	components[0] = ConvertClipCoordinate(state, components[0], transform.scale[0],
	                                      transform.offset[0], transform.half_extent[0]);
	components[1] = ConvertClipCoordinate(state, components[1], transform.scale[1],
	                                      transform.offset[1], transform.half_extent[1]);
	const auto converted = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), converted,
	                          components[0], components[1], components[2], components[3]);
	return converted;
}

}
uint32_t EmitWqmU64(EmitterState& state, uint32_t value) {
	const auto shifted_one = state.builder.AllocateId();
	const auto merged_one  = state.builder.AllocateId();
	const auto shifted_two = state.builder.AllocateId();
	const auto merged_two  = state.builder.AllocateId();
	const auto quad_bits   = state.builder.AllocateId();
	const auto result      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_one, value,
	                          ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_one, value, shifted_one);
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_two, merged_one,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_two, merged_one,
	                          shifted_two);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU64(state), quad_bits, merged_two,
	                          ConstantU64(state, 0x1111111111111111ull));
	state.builder.AddFunction(spv::OpIMul, TypeU64(state), result, quad_bits,
	                          ConstantU64(state, 15));
	const auto stage_bit  = 1u << static_cast<uint32_t>(state.program.stage);
	const bool has_ballot = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_ballot;
	if (state.program.stage != ShaderType::Pixel || state.lane_count != 1u || !has_ballot) {
		return result;
	}
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
	const auto active = QuadLanes(state) ? QuadBallot(state, ConstantBool(state, true))
	                                     : EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(
	                                           state, ConstantU32(state, spv::ScopeSubgroup), ConstantBool(state, true));
	const auto low = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), low, active, 0);
	uint32_t high = ConstantU32(state, 0);
	if (state.program.wave_size == 64u) {
		high = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), high, active, 1);
	}
	const auto active_mask = PackU64(state, low, high);
	const auto masked      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU64(state), masked, result, active_mask);
	return masked;
}

void EmitSetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state = ctx.state;
	const auto& exp   = ctx.Export(inst);
	const auto  exec  = ctx.Arg(inst, 1);
	if (state.program.stage == ShaderType::Pixel && exp.vm && state.program.info.pixel_valid_mask &&
	    state.pixel_valid_mask_variable != 0) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), value, exec, ConstantU32(state, 1),
		                          ConstantU32(state, 0));
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable, value);
	}
	if (exp.kind == IR::ExportTargetKind::Null || exp.en == 0u) {
		return;
	}
	if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
	    exp.index != 0 && state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
		return;
	}
	EmitIfCondition(state, exec, [&]() {
		const auto data = ctx.Arg(inst, 0);
		if (exp.kind == IR::ExportTargetKind::Primitive) {
			if (state.program.stage == ShaderType::Mesh) {
				state.builder.AddFunction(spv::OpStore, MeshPrimitivePointer(state),
				                          ExportRawComponent(ctx, data, 0));
			}
			return;
		}
		if (exp.kind == IR::ExportTargetKind::Position && exp.index != 0) {
			EmitAuxPositionExport(ctx, data, exp);
			return;
		}
		if (exp.kind == IR::ExportTargetKind::MrtZ) {
			if ((exp.en & 1u) != 0u && state.depth_variable != 0) {
				const auto raw = ExportRawComponent(ctx, data, 0);
				const auto f32 = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
				state.builder.AddFunction(spv::OpStore, state.depth_variable, f32);
			}
			if ((exp.en & 4u) != 0u && state.sample_mask_variable != 0) {
				const auto raw     = ExportRawComponent(ctx, data, 2);
				const auto value   = state.builder.AllocateId();
				const auto pointer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), value, raw);
				state.builder.AddFunction(
				    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, TypeI32(state)),
				    pointer, state.sample_mask_variable, ConstantU32(state, 0));
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
			return;
		}
		const auto variable =
		    state.program.stage == ShaderType::Mesh ? 0u : OutputVariableForExport(state, exp);
		if (state.program.stage != ShaderType::Mesh && variable == 0) {
			return;
		}
		const auto vector_type = MrtOutputMode(state, exp) != 0u ? MrtOutputType(state, exp.index)
		                                                         : TypeF32Vector(state, 4);
		auto       value       = ExportVector(ctx, data, exp, vector_type);
		if (state.mark_frag_coord_variable != 0 && exp.kind == IR::ExportTargetKind::Mrt) {
			value = MarkerFragment(state, vector_type);
		}
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index == 0 && vector_type == TypeF32Vector(state, 4) &&
		    state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
			const auto blend_output =
			    OutputVariableForExport(state, {.kind = IR::ExportTargetKind::Mrt, .index = 1});
			if (blend_output != 0) {
				auto alpha = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, alpha, value, value,
				                          3u, 3u, 3u, 3u);
				uint32_t alpha_factor = 0;
				switch (state.input_info.pixel->alpha_blend_source) {
					case ShaderAlphaBlendSource::SourceAlphaOne:
						alpha_factor = ConstantF32Value(state, 1.0f);
						break;
					case ShaderAlphaBlendSource::SourceAlphaZero:
						alpha_factor = ConstantF32Value(state, 0.0f);
						break;
					default: break;
				}
				if (alpha_factor != 0) {
					const auto mapping = state.input_info.pixel->target_export_mapping[0];
					for (uint32_t component = 0; component < 4; component++) {
						if (mapping.Map(component) != 3u) continue;
						const auto factors = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeInsert, vector_type, factors,
						                          alpha_factor, alpha, component);
						alpha = factors;
						break;
					}
				}
				state.builder.AddFunction(spv::OpStore, blend_output, alpha);
			}
		}
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index < state.input_info.pixel->target_export_mapping.size()) {
			const auto mapping = state.input_info.pixel->target_export_mapping[exp.index];
#if defined(ANYPS5_KYTY)
			const auto unmapped = value;
#endif
			if (ShaderPixelExportMappingIsData(*state.input_info.pixel, exp.index)) {
				value = MapExportComponents(state, value, vector_type, exp.index);
			} else if (!mapping.IsIdentity()) {
				const auto mapped = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, mapped, value, value,
				                          mapping.Map(0), mapping.Map(1), mapping.Map(2),
				                          mapping.Map(3));
				value = mapped;
			}
			if ((state.input_info.pixel->target_packed_unorm_mask & (1u << exp.index)) != 0u) {
				if (exp.compr || MrtOutputMode(state, exp) != 9u ||
				    (mapping.ApplyMask(exp.en) & 7u) != 7u) {
					EXIT("unsupported packed UNorm EXP: export=%u mode=%u en=0x%x compr=%u\n",
					     exp.index, MrtOutputMode(state, exp), exp.en, static_cast<uint32_t>(exp.compr));
				}
#if defined(ANYPS5_KYTY)
				if ((state.input_info.pixel->target_packed_blend_mask & (1u << exp.index)) != 0u) {
					EXIT_IF(vector_type != TypeF32Vector(state, 4));
					const auto alpha = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), alpha, unmapped, 3u);
					const auto source = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeInsert, vector_type, source, alpha, value, 3u);
					state.builder.AddFunction(spv::OpStore, state.packed_source_variables[exp.index], source);
					state.builder.AddFunction(spv::OpStore, state.packed_pending_variables[exp.index],
					                          ConstantU32(state, 1u));
					return;
				}
#endif
				const auto info = Format::GetFormatInfo(Prospero::BufferFormat::k11_11_10UNorm);
				const auto rounding = (state.input_info.pixel->target_round_mode & (1u << exp.index)) != 0
				                          ? UnormRounding::Truncate : UnormRounding::HalfUp;
				const auto raw = Unary(state, spv::OpBitcast, TypeU32Vector(state, 4), value);
				auto packed = ConstantU32(state, 0);
				for (uint32_t component = 0; component < info.component_count; component++) {
					const auto encoded = EncodePackedColorComponent(
					    state, info, component, ExportRawComponent(ctx, raw, component), 32u, rounding);
					packed = component == 0u ? encoded
					    : Binary(state, spv::OpBitwiseOr, TypeU32(state), packed, encoded);
				}
				value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), value,
				                          packed, ConstantU32(state, 0), ConstantU32(state, 0),
				                          ConstantU32(state, 0));
			}
		}
		if (exp.kind == IR::ExportTargetKind::Position &&
		    state.input_info.vertex->clip_space.enabled) {
			value = ConvertPositionToClipSpace(state, value);
		}
		if (exp.kind == IR::ExportTargetKind::Position && state.user_clip_planes != 0) {
			EmitUserClipDistances(state, value);
		}
		if (state.program.stage == ShaderType::Mesh) {
			const auto kind = exp.kind == IR::ExportTargetKind::Position
			                      ? IR::StageOutputKind::Position
			                      : IR::StageOutputKind::Parameter;
			state.builder.AddFunction(spv::OpStore, MeshOutputPointer(state, kind, exp.index),
			                          value);
		} else if (exp.kind == IR::ExportTargetKind::Position) {
			if (state.invalid_position_clip_distance != UINT32_MAX) {
				const auto zero = state.builder.Constant(spv::OpConstantNull, TypeF32Vector(state, 4));
				const auto equal = state.builder.AllocateId();
				const auto invalid = state.builder.AllocateId();
				const auto distance = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFOrdEqual, TypeBoolVector(state, 4), equal,
				                          value, zero);
				state.builder.AddFunction(spv::OpAll, TypeBool(state), invalid, equal);
				state.builder.AddFunction(spv::OpSelect, TypeF32(state), distance, invalid,
				                          ConstantF32Value(state, -1.0f),
				                          ConstantF32Value(state, 0.0f));
				state.builder.AddFunction(spv::OpStore,
				                          DistancePointer(state, IR::StageOutputKind::ClipDistance,
				                                          state.invalid_position_clip_distance),
				                          distance);
				static std::atomic_bool logged = false;
				if (!logged.exchange(true, std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(
					    "Shader: emitted zero-position clip guard\n");
				}
			}
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(
			    spv::OpAccessChain,
			    TypePointer(state, spv::StorageClassOutput, TypeF32Vector(state, 4)), pointer,
			    variable, ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		} else {
			state.builder.AddFunction(spv::OpStore, variable, value);
		}
	});
}

uint32_t EmitIdentity(ValueEmitContext&, uint32_t value) {
	return value;
}

void EmitVoid(ValueEmitContext&) {}

void EmitStoreCompletion(EmitterState& state) {
	const auto semantics = ConstantU32(state, spv::MemorySemanticsReleaseMask |
	                                              spv::MemorySemanticsUniformMemoryMask |
	                                              spv::MemorySemanticsImageMemoryMask);
	if (state.profile.wave_barriers_only && state.program.stage == ShaderType::Compute &&
	    state.split_hints == nullptr) {
		state.builder.AddFunction(spv::OpMemoryBarrier, ConstantU32(state, spv::ScopeDevice),
		                          semantics);
		return;
	}
	state.builder.AddFunction(
	    spv::OpControlBarrier, ConstantU32(state, spv::ScopeSubgroup),
	    ConstantU32(state, spv::ScopeDevice), semantics);
}

void EmitDataCacheInvalidate(EmitterState& state) {
	state.builder.AddFunction(
	    spv::OpMemoryBarrier, ConstantU32(state, spv::ScopeDevice),
	    ConstantU32(state, spv::MemorySemanticsAcquireMask | spv::MemorySemanticsUniformMemoryMask |
	                          spv::MemorySemanticsImageMemoryMask));
}

void EmitBarrier(EmitterState& state) {
	const auto tessellation = state.program.stage == ShaderType::TessellationControl;
	if (!tessellation && ShaderWorkgroupInput(state.program.stage, state.input_info) == nullptr) {
		return;
	}
	const auto memory_scope = tessellation ? spv::ScopeInvocation : spv::ScopeWorkgroup;
	auto memory = state.lds_storage_class == spv::StorageClassStorageBuffer
	                  ? spv::MemorySemanticsUniformMemoryMask
	                  : spv::MemorySemanticsWorkgroupMemoryMask;
	const auto written = [](const auto& resource) { return resource.written; };
	if (std::ranges::any_of(state.program.info.buffers, written) ||
	    std::ranges::any_of(state.program.info.images, written)) {
		memory = memory | spv::MemorySemanticsUniformMemoryMask |
		         spv::MemorySemanticsImageMemoryMask;
	}
	const auto semantics = tessellation ? spv::MemorySemanticsMaskNone
	                                    : spv::MemorySemanticsAcquireReleaseMask | memory;
	state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
	                          ConstantU32(state, memory_scope), ConstantU32(state, semantics));
	if (!tessellation && state.lds_storage_class == spv::StorageClassWorkgroup) {
		state.lds_sync_state = EmitterState::LdsSyncState::Clean;
	}
}

uint32_t EmitLaneId(EmitterState& state) {
	return state.program.stage == ShaderType::TessellationControl
	           ? EmitBuiltinU32(state, IR::StageInputKind::InvocationId, 0)
	           : EmitSubgroupLocalInvocationId(state);
}

uint32_t EmitMeshDrawParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto index  = inst.Arg(0).U32();
	const auto count  = state.mesh_payload != 0 ? IR::PushData::MeshTaskPayloadDwordCount
	                                            : IR::PushData::MeshDrawDwordCount;
	if (state.program.stage != ShaderType::Mesh || index >= count) {
		ctx.Fail(inst, "invalid mesh draw parameter");
	}
	if (state.mesh_payload == 0) {
		return EmitPushDataLoad(state, ConstantU32(state, index));
	}
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpAccessChain, TypeU32ElementPointer(state, spv::StorageClassTaskPayloadWorkgroupEXT),
	    pointer, state.mesh_payload, ConstantU32(state, index));
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	return value;
}

uint32_t EmitDrawWord(EmitterState& state, uint32_t word) {
	if (word >= state.program.bindings.draw_word_count) return ConstantU32(state, 0);
	return EmitShaderDataDwordLoad(state, state.program.bindings.DrawWordDword() + word);
}

uint32_t EmitGetDrawWord(ValueEmitContext& ctx, const IR::Inst& inst) {
	if (!inst.Arg(0).IsImmediate() || inst.Arg(0).U32() >= ShaderDrawWords::Max ||
	    inst.Arg(0).U32() >= ctx.state.program.bindings.draw_word_count) {
		ctx.Fail(inst, "invalid draw word");
	}
	return EmitDrawWord(ctx.state, inst.Arg(0).U32());
}

uint32_t EmitGetUserData(EmitterState& state, IR::ScalarReg reg) {

	uint32_t dword = 0;
	if (!UserDataDwordIndex(state, reg, dword)) {
		return ConstantU32(state, 0);
	} else {
		return EmitShaderDataDwordLoad(state, dword);
	}
}

uint32_t EmitGetBuiltin(ValueEmitContext& ctx, IR::Value kind, IR::Value index) {
	return EmitBuiltinU32(ctx.state, static_cast<IR::StageInputKind>(kind.U32()), index.U32());
}

void EmitDispatchThreadExtents(EmitterState& state) {
	state.dispatch_thread_extents = {};
	if (state.program.stage != ShaderType::Compute || !state.program.info.uses_dispatch_threads ||
	    state.program.bindings.dispatch_thread_dword == IR::PushData::NoStart) {
		return;
	}
	const auto start    = state.program.bindings.dispatch_thread_dword;
	const auto u32      = TypeU32(state);
	const auto v3       = TypeU32Vector(state, 3);
	const auto marker   = EmitShaderDataDwordLoad(state, start);
	const auto indirect = Binary(state, spv::OpIEqual, TypeBool(state), marker,
	                             ConstantU32(state, IR::DispatchExtentAddressMarker));
	const auto extents  = EmitValueIfElse(
	    state, indirect, v3,
	    [&] {
		    const auto base = PackU64(
		        state, EmitShaderDataDwordLoad(state, start + IR::DispatchExtentAddressDword),
		        EmitShaderDataDwordLoad(state, start + IR::DispatchExtentAddressDword + 1u));
		    std::array<uint32_t, 3> loaded {};
		    for (uint32_t axis = 0; axis < 3u; ++axis) {
			    const auto address = axis == 0u ? base
			                                    : Binary(state, spv::OpIAdd, TypeU64(state), base,
			                                             ConstantU64(state, axis * 4u));
			    loaded[axis] = state.builder.AllocateId();
			    state.builder.AddFunction(
			        spv::OpLoad, u32, loaded[axis],
			        Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
			        spv::MemoryAccessAlignedMask, 4u);
		    }
		    const auto result = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpCompositeConstruct, v3, result, loaded[0], loaded[1],
		                              loaded[2]);
		    return result;
	    },
	    [&] {
		    const auto x      = Unary(state, spv::OpNot, u32, marker);
		    const auto y      = Unary(state, spv::OpNot, u32, EmitShaderDataDwordLoad(state, start + 1u));
		    const auto z      = Unary(state, spv::OpNot, u32, EmitShaderDataDwordLoad(state, start + 2u));
		    const auto result = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpCompositeConstruct, v3, result, x, y, z);
		    return result;
	    });
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		state.dispatch_thread_extents[axis] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, state.dispatch_thread_extents[axis],
		                          extents, axis);
	}
}

uint32_t EmitGetDispatchThreadExtent(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto start = state.program.bindings.dispatch_thread_dword;
	if (start == IR::PushData::NoStart || !inst.Arg(0).IsImmediate() || inst.Arg(0).U32() >= 3u) {
		ctx.Fail(inst, "invalid dispatch thread extent");
	}
	const auto axis = inst.Arg(0).U32();
	if (state.dispatch_thread_extents[axis] != 0u) {
		return state.dispatch_thread_extents[axis];
	}
	const auto u32      = TypeU32(state);
	const auto marker   = EmitShaderDataDwordLoad(state, start);
	const auto word     = axis == 0u ? marker : EmitShaderDataDwordLoad(state, start + axis);
	const auto indirect = Binary(state, spv::OpIEqual, TypeBool(state), marker,
	                             ConstantU32(state, IR::DispatchExtentAddressMarker));
	return EmitValueIfElse(
	    state, indirect, u32,
	    [&] {
		    const auto base    = PackU64(state, EmitShaderDataDwordLoad(state, start + IR::DispatchExtentAddressDword),
		                                 EmitShaderDataDwordLoad(state, start + IR::DispatchExtentAddressDword + 1u));
		    const auto address = Binary(state, spv::OpIAdd, TypeU64(state), base, ConstantU64(state, axis * 4u));
		    const auto value   = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpLoad, u32, value,
		                              Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
		                              spv::MemoryAccessAlignedMask, 4u);
		    return value;
	    },
	    [&] { return Unary(state, spv::OpNot, u32, word); });
}

uint32_t EmitUndefU1(EmitterState& state, const IR::Inst& inst) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpUndef, TypeId(state, inst.GetType()), result);
	return result;
}

uint32_t EmitDppMoveU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state       = ctx.state;
	const auto flags       = inst.Flags<IR::DppMoveFlags>();
	const auto type        = TypeId(state, inst.Arg(0).GetType());
	const auto scope       = ConstantU32(state, spv::ScopeSubgroup);
	const auto stage_bit   = 1u << static_cast<uint32_t>(state.program.stage);
	const bool quad_lanes  = QuadLanes(state);
	const bool has_shuffle = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_shuffle;
	const bool has_quad    = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_quad;
	uint32_t   shuffled    = 0;
	uint32_t   target_lane = 0;
	uint32_t   valid       = ConstantBool(state, true);
	if (const auto xor_mask = DppXorMask(flags); xor_mask && !quad_lanes && (*xor_mask == 0u || has_shuffle)) {
		if (*xor_mask == 0u) {
			shuffled = ctx.Arg(inst, 0);
		} else {
			state.builder.RequireCapability(spv::CapabilityGroupNonUniformShuffle);
			shuffled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformShuffleXor, type, shuffled, scope,
			                          ctx.Arg(inst, 0), ConstantU32(state, *xor_mask));
		}
	} else if (const auto quad_lane = DppQuadBroadcastLane(flags); quad_lane && has_quad) {
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformQuad);
		shuffled = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, type, shuffled, scope,
		                          ctx.Arg(inst, 0), ConstantU32(state, *quad_lane));
	} else {
		const auto target = EmitDppTargetLane(state, flags);
		target_lane       = target.lane;
		valid             = target.valid;
		shuffled          = ctx.ShuffleInHalf(inst, 0, target.lane);
	}
	if (flags.fetch_inactive) {
		const bool row_shift = !flags.dpp8 && flags.control > 0x100u && flags.control < 0x120u &&
		                       flags.control != 0x110u;
		return row_shift
		           ? EmitNative<spv::OpSelect, IR::Type::U32>(state, valid, shuffled,
		                                                      ConstantU32(state, 0))
		           : shuffled;
	}
	if (target_lane == 0u) {
		target_lane = EmitDppTargetLane(state, flags).lane;
	}
	uint32_t source_active = 0;
	if (!quad_lanes) {
		const auto safe_lane = valid == ConstantBool(state, true)
		                           ? target_lane
		                           : EmitAndConstant(state, target_lane,
		                                             ctx.other_half != nullptr
		                                                 ? 31u
		                                                 : state.program.wave_size - 1u);
		source_active = EmitSourceLaneActive(ctx, ctx.Arg(inst, 1), safe_lane);
	} else {
		const auto ballot = ctx.Ballot(inst.Arg(1));
		source_active     = EmitBallotLaneActiveBool(state, ballot, target_lane);
	}
	const auto can_fetch = valid == ConstantBool(state, true)
	                           ? source_active
	                           : EmitLogicalAndBool(state, valid, source_active);
	return EmitNative<spv::OpSelect, IR::Type::U32>(state, can_fetch, shuffled,
	                                                ConstantU32(state, 0));
}

uint32_t EmitDppUpdateU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto flags = inst.Flags<IR::DppMoveFlags>();
	const auto write = EmitDppWriteCondition(ctx, flags, ctx.Arg(inst, 2));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, write, ctx.Arg(inst, 0),
	                                                ctx.Arg(inst, 1));
}

uint32_t EmitConditionRef(ValueEmitContext& ctx, const IR::Inst& inst) {
	if (ctx.other_half != nullptr && ctx.half != 0) return ctx.other_half->Result(inst);
	const auto kind = inst.Flags<CFG::BranchCondition>();
	if (kind == CFG::BranchCondition::ScalarInstruction) return ctx.Arg(inst, 0);
	const bool zero = kind == CFG::BranchCondition::ExecZero ||
	                  kind == CFG::BranchCondition::VccZero || kind == CFG::BranchCondition::SccZero;
	auto predicate = ctx.Arg(inst, 0);
	if (ctx.other_half != nullptr) {
		predicate = Binary(ctx.state, zero ? spv::OpLogicalAnd : spv::OpLogicalOr,
		                   TypeBool(ctx.state), predicate, ctx.HalfArg(inst, 0, 1));
	}
	auto&      state     = ctx.state;
	const auto stage_bit = 1u << static_cast<uint32_t>(state.program.stage);
	if (state.profile.subgroup_vote && (state.profile.subgroup_stages & stage_bit) != 0) {
		state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformVote);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(zero ? spv::OpGroupNonUniformAll : spv::OpGroupNonUniformAny,
		                          TypeBool(state), result, ConstantU32(state, spv::ScopeSubgroup),
		                          predicate);
		return result;
	}
	const auto u32    = TypeU32(state);
	const auto ballot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
	                          ConstantU32(state, spv::ScopeSubgroup),
	                          zero ? Unary(state, spv::OpLogicalNot, TypeBool(state), predicate) : predicate);
	const auto word = [&](uint32_t index) {
		const auto bits = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, bits, ballot, index);
		return bits;
	};
	auto lanes = word(0);
	if (ctx.other_half == nullptr && state.lane_count == 1u && state.program.wave_size == 64u) {
		lanes = Binary(state, spv::OpBitwiseOr, u32, lanes, word(1));
	}
	return Binary(state, zero ? spv::OpIEqual : spv::OpINotEqual, TypeBool(state), lanes,
	              ConstantU32(state, 0));
}

uint32_t EmitBallot(ValueEmitContext& ctx, IR::Value predicate) {
	ctx.quad_read     = true;
	const auto result = ctx.Ballot(predicate);
	ctx.quad_read     = false;
	return result;
}

uint32_t EmitLiveMask(EmitterState& state) {
	const auto helper =
	    EmitNative<spv::OpLoad, IR::Type::U1>(state, state.helper_invocation_variable);
	return EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(
	    state, ConstantU32(state, spv::ScopeSubgroup), EmitLogicalNotBool(state, helper));
}

uint32_t EmitReadFirstLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state     = ctx.state;
	const auto stage_bit = 1u << static_cast<uint32_t>(state.program.stage);
	const bool has_ballot = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_ballot;
	if (has_ballot && !QuadLanes(state) && ctx.other_half == nullptr &&
	    state.program.stage != ShaderType::Pixel) {
		const auto exec_arg = inst.Arg(1).Resolve();
		if (exec_arg.IsImmediate() && exec_arg.U1()) {
			state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
			state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
			const auto result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformBroadcastFirst, TypeU32(state), result,
			                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0));
			return result;
		}
	}
	if (has_ballot && !QuadLanes(state) && state.profile.subgroup_arithmetic &&
	    state.program.stage != ShaderType::Pixel) {
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformArithmetic);
		const auto u32     = TypeU32(state);
		if (state.profile.subgroup_extended_types && state.split_hints == nullptr) {
			state.builder.RequireCapability(spv::CapabilityInt64);
			const auto u64       = TypeU64(state);
			const auto candidate = [&](uint32_t active, uint32_t lane, uint32_t value) {
				const auto rank = Select(state, u32, active, lane,
				                         EmitBinaryU32(state, spv::OpIAdd, lane, ConstantU32(state, 128)));
				return PackU64(state, value, rank);
			};
			const auto invocation = EmitSubgroupLocalInvocationId(state);
			auto       key        = 0u;
			if (ctx.other_half == nullptr) {
				key = candidate(ctx.Def(inst.Arg(1)), invocation, ctx.Arg(inst, 0));
			} else {
				const auto low_lane  = Binary(state, spv::OpBitwiseAnd, u32, invocation, ConstantU32(state, 31));
				const auto low_flag  = ctx.half == 0 ? ctx.Def(inst.Arg(1)) : ctx.other_half->Def(inst.Arg(1));
				const auto high_flag = ctx.half == 1 ? ctx.Def(inst.Arg(1)) : ctx.other_half->Def(inst.Arg(1));
				const auto low       = candidate(low_flag, low_lane, ctx.HalfArg(inst, 0, 0));
				const auto high      = candidate(high_flag, EmitBinaryU32(state, spv::OpIAdd, low_lane, ConstantU32(state, 32)),
				                                 ctx.HalfArg(inst, 0, 1));
				key = Select(state, u64, Binary(state, spv::OpULessThan, TypeBool(state), low, high), low, high);
			}
			const auto least = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformUMin, u64, least, ConstantU32(state, spv::ScopeSubgroup),
			                          spv::GroupOperationReduce, key);
			return Unary(state, spv::OpUConvert, u32, least);
		}
		const auto first   = ctx.FirstLane(ctx.Ballot(inst.Arg(1)));
		auto       lane    = first;
		auto       value   = ctx.Arg(inst, 0);
		auto       invocation = EmitSubgroupLocalInvocationId(state);
		if (ctx.other_half != nullptr) {
			lane       = Binary(state, spv::OpBitwiseAnd, u32, first, ConstantU32(state, 31));
			invocation = Binary(state, spv::OpBitwiseAnd, u32, invocation, ConstantU32(state, 31));
			value      = Select(state, u32,
			                    Binary(state, spv::OpINotEqual, TypeBool(state),
			                           Binary(state, spv::OpBitwiseAnd, u32, first, ConstantU32(state, 32)),
			                           ConstantU32(state, 0)),
			                    ctx.HalfArg(inst, 0, 1), ctx.HalfArg(inst, 0, 0));
		}
		const auto is_first = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpIEqual, TypeBool(state), is_first, invocation, lane);
		const auto part = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, u32, part, is_first, value, ConstantU32(state, 0));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBitwiseOr, u32, result,
		                          ConstantU32(state, spv::ScopeSubgroup), spv::GroupOperationReduce,
		                          part);
		return result;
	}
	if (!has_ballot || !state.profile.subgroup_shuffle || (QuadLanes(state) && !state.profile.subgroup_quad)) {
		NoteFirstLaneShuffle(state);
	}
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformShuffle);
	ctx.quad_read     = true;
	const auto ballot = ctx.Ballot(inst.Arg(1));
	const auto lane   = ctx.FirstLane(ballot);
	const auto result = ctx.Shuffle(inst, 0, lane);
	ctx.quad_read     = false;
	return result;
}

uint32_t EmitReadLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto stage_bit  = 1u << static_cast<uint32_t>(ctx.state.program.stage);
	const bool has_ballot = (ctx.state.profile.subgroup_stages & stage_bit) != 0 && ctx.state.profile.subgroup_ballot;
	const auto lane       = inst.Arg(1).Resolve();
	if (has_ballot && !QuadLanes(ctx.state) && lane.IsImmediate() && lane.GetType() == IR::Type::U32) {
		const auto index = lane.U32();
		if (ctx.other_half != nullptr ? index < 64u : index < ctx.state.program.wave_size) {
			auto&      state     = ctx.state;
			const auto type      = TypeId(state, inst.Arg(0).GetType());
			const auto src       = ctx.other_half != nullptr ? ctx.HalfArg(inst, 0, index >> 5u)
			                                                 : ctx.Arg(inst, 0);
			const auto phys_lane = ctx.other_half != nullptr ? index & 31u : index;
			state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
			const auto result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformBroadcast, type, result,
			                          ConstantU32(state, spv::ScopeSubgroup), src,
			                          ConstantU32(state, phys_lane));
			return result;
		}
	}
	ctx.quad_read     = true;
	const auto result = ctx.Shuffle(inst, 0, ctx.Arg(inst, 1));
	ctx.quad_read     = false;
	return result;
}

template <spv::Op Reduce, auto Combine>
static uint32_t EmitSubgroupReduceU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	auto value = ctx.Arg(inst, 0);
	if (ctx.other_half != nullptr) {
		value = Combine(state, ctx.HalfArg(inst, 0, 0), ctx.HalfArg(inst, 0, 1));
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(Reduce, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), spv::GroupOperationReduce,
	                          value);
	return result;
}

uint32_t EmitSubgroupUMinU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitSubgroupReduceU32<spv::OpGroupNonUniformUMin, EmitUMin32>(ctx, inst);
}

uint32_t EmitSubgroupUMaxU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitSubgroupReduceU32<spv::OpGroupNonUniformUMax, EmitUMax32>(ctx, inst);
}

uint32_t EmitSubgroupOrU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitSubgroupReduceU32<spv::OpGroupNonUniformBitwiseOr, EmitOrU32>(ctx, inst);
}

uint32_t EmitWriteLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto hit   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), hit,
	                          EmitSubgroupLocalInvocationId(state), ctx.Arg(inst, 2));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, hit, ctx.Arg(inst, 1),
	                                                ctx.Arg(inst, 0));
}

uint32_t EmitPermlane16U32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state    = ctx.state;
	const auto flags    = inst.Flags<IR::PermlaneFlags>();
	const auto lo       = inst.Arg(1).Resolve();
	const auto hi       = inst.Arg(2).Resolve();
	const auto stage_bit   = 1u << static_cast<uint32_t>(state.program.stage);
	const bool has_shuffle = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_shuffle;
	const bool identity    = lo.IsImmediate() && lo.GetType() == IR::Type::U32 && lo.U32() == 0x76543210u &&
	                         hi.IsImmediate() && hi.GetType() == IR::Type::U32 && hi.U32() == 0xfedcba98u;
	if (identity && (!flags.x16 || (!QuadLanes(state) && has_shuffle))) {
		uint32_t shuffled = ctx.Arg(inst, 0);
		if (flags.x16) {
			state.builder.RequireCapability(spv::CapabilityGroupNonUniformShuffle);
			shuffled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformShuffleXor, TypeU32(state), shuffled,
			                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0),
			                          ConstantU32(state, 16u));
		}
		if (flags.fetch_inactive) {
			return shuffled;
		}
		if (!flags.x16) {
			return Select(state, TypeU32(state), ctx.Arg(inst, 3), shuffled, ctx.Arg(inst, 4));
		}
		const auto target = Binary(state, spv::OpBitwiseXor, TypeU32(state),
		                           EmitSubgroupLocalInvocationId(state), ConstantU32(state, 16u));
		return Select(state, TypeU32(state), EmitSourceLaneActive(ctx, ctx.Arg(inst, 3), target),
		              shuffled, ctx.Arg(inst, 4));
	}
	const auto subid    = EmitSubgroupLocalInvocationId(state);
	const auto row      = state.builder.AllocateId();
	const auto lane     = state.builder.AllocateId();
	const auto lane8    = state.builder.AllocateId();
	const auto shift    = state.builder.AllocateId();
	const auto upper    = state.builder.AllocateId();
	const auto selected = state.builder.AllocateId();
	const auto shifted  = state.builder.AllocateId();
	const auto index    = state.builder.AllocateId();
	const auto target   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), row, subid,
	                          ConstantU32(state, 0xfffffff0u));
	const auto row_value =
	    flags.x16 ? Binary(state, spv::OpBitwiseXor, TypeU32(state), row, ConstantU32(state, 16))
		          : row;
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane, subid,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane8, lane,
	                          ConstantU32(state, 7));
	state.builder.AddFunction(spv::OpShiftLeftLogical, TypeU32(state), shift, lane8,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpUGreaterThanEqual, TypeBool(state), upper, lane,
	                          ConstantU32(state, 8));
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), selected, upper, ctx.Arg(inst, 2),
	                          ctx.Arg(inst, 1));
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU32(state), shifted, selected, shift);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), index, shifted,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU32(state), target, row_value, index);
	const auto shuffled = ctx.ShuffleInHalf(inst, 0, target);
	if (flags.fetch_inactive) {
		return shuffled;
	}
	return Select(state, TypeU32(state), EmitSourceLaneActive(ctx, ctx.Arg(inst, 3), target),
	              shuffled, ctx.Arg(inst, 4));
}

uint32_t EmitGetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitAttribute(ctx.state, inst.Arg(0).U32(), inst.Arg(1).U32(),
	                     inst.Flags<IR::AttributeFlags>().linear);
}

uint32_t EmitGetAttributeF16(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto attr  = inst.Arg(0).U32();
	const auto* input = InputBindingForParameter(ctx.state, attr);
	if (input == nullptr || input->variable_id == 0) {
		return ConstantF32(ctx.state, 0);
	}
	return EmitPixelAttribute(ctx.state, *input, attr,
	                          inst.Arg(1).U32(), inst.Flags<IR::AttributeFlags>().linear,
	                          inst.Arg(2).U32());
}

uint32_t EmitGetInterpolationParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitInterpolationParameter(ctx, inst.Arg(0).U32(), inst.Arg(1).U32(), inst.Arg(2).U32());
}

uint32_t EmitGetShaderBase(ValueEmitContext& ctx) {
	return ctx.Def(IR::Value(uint64_t {0}));
}

uint32_t EmitReadCallWord(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.flattened_srt_variable == 0) ctx.Fail(inst, "requires the flattened SRT descriptor");
	const auto index   = static_cast<uint32_t>(state.program.srt_reads.size()) + inst.Arg(0).U32();
	if (const auto uniform = state.program.bindings.flattened_srt_uniform_index;
	    uniform != UINT32_MAX && index < IR::FlattenedSrtUniformWords) {
		return LoadUniformBufferWord(state, uniform, ConstantU32(state, index));
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, state.flattened_srt_pointer, pointer,
	                          state.flattened_srt_variable, ConstantU32(state, 0),
	                          ConstantU32(state, index));
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	return value;
}

uint32_t EmitReadRealtimeClock(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto period = state.profile.device_clock_period_ps;
	if (period == 0u) {
		ctx.Fail(inst, "requires shaderDeviceClock");
	}
	state.builder.RequireExtension("SPV_KHR_shader_clock");
	state.builder.RequireCapability(spv::CapabilityShaderClockKHR);
	const auto clock =
	    Unary(state, spv::OpReadClockKHR, TypeU64(state), ConstantU32(state, spv::ScopeDevice));
	const uint32_t divisor = (10000u + period / 2u) / period;
	if (divisor <= 1u) {
		return clock;
	}
	const auto u64     = TypeU64(state);
	const auto pair    = state.builder.Type(spv::OpTypeStruct, u64, u64);
	const auto magic   = ConstantU64(state, ~uint64_t {0} / divisor + 1u);
	const auto product = Binary(state, spv::OpUMulExtended, pair, clock, magic);
	return EmitNative<spv::OpCompositeExtract, IR::Type::U64>(state, product, 1u);
}

void EmitUnreachable(ValueEmitContext& ctx, const IR::Inst& inst) {
	ctx.Fail(inst, "must be lowered before SPIR-V emission");
}

}
