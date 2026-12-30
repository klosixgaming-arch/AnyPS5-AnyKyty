#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/shader/recompiler/frontend/decode/ImageOps.h"

#include <algorithm>
#include <bit>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t DmaskComponentIndex(uint32_t dmask, uint32_t component) {
	uint32_t index = 0;
	for (uint32_t i = 0; i < component; i++) {
		index += (dmask >> i) & 1u;
	}
	return index;
}

uint32_t DmaskComponent(uint32_t dmask, uint32_t index) {
	for (uint32_t component = 0; component < 4u; component++) {
		if (((dmask >> component) & 1u) != 0u && index-- == 0u) return component;
	}
	return 0u;
}

uint32_t ImageGatherComponent(uint32_t dmask) {
	switch (dmask) {
		case 0x2u: return 1;
		case 0x4u: return 2;
		case 0x8u: return 3;
		default: return 0;
	}
}

bool HasFlag(const IR::MemoryInfo& mem, uint32_t flag) {
	return (mem.image_sample_flags & flag) != 0u;
}

uint32_t AddressU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                    uint32_t component) {
	const auto layout = Decoder::ImageAddressComponentLayout(mem.image_sample_flags,
	                                                         mem.image_dimension, component);
	const auto packed = layout.bit_offset / 32u;
	if (packed >= address.NumArgs()) return ConstantU32(ctx.state, 0);
	auto value = ctx.Def(address.Arg(packed));
	if (layout.bit_width == 16u) {
		if ((layout.bit_offset & 31u) != 0u) {
			value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
			               ConstantU32(ctx.state, 16));
		}
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), value,
		               ConstantU32(ctx.state, 0xffffu));
	}
	return value;
}

uint32_t AddressF32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                    uint32_t component) {
	const auto value  = AddressU32(ctx, mem, address, component);
	const auto layout = Decoder::ImageAddressComponentLayout(mem.image_sample_flags,
	                                                         mem.image_dimension, component);
	return layout.bit_width == 16u ? EmitF16BitsToF32(ctx.state, value)
	                               : Unary(ctx.state, spv::OpBitcast, TypeF32(ctx.state), value);
}

ImageSampleLayout Layout(const IR::MemoryInfo& mem) {
	ImageSampleLayout layout;
	uint32_t          cursor = 0;
	const auto&       info   = ImageDimensionInfoFor(mem.image_dimension);
	if (HasFlag(mem, Decoder::ImageSampleFlagOffset)) layout.offset = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagBias)) layout.bias = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagCompare)) layout.dref = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagDerivative)) {
		layout.grad_x = cursor;
		cursor += info.spatial_components;
		layout.grad_y = cursor;
		cursor += info.spatial_components;
	}
	layout.coord = cursor;
	cursor += info.coordinate_components;
	if (HasFlag(mem, Decoder::ImageSampleFlagLod)) layout.lod = cursor++;
	if (HasFlag(mem, Decoder::ImageSampleFlagLodClamp)) layout.clamp = cursor++;
	return layout;
}

uint32_t ZeroF32(EmitterState& state) {
	return ConstantF32(state, 0);
}

uint32_t GatherMip(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                   const IR::Inst& address, const ImageSampleLayout& layout, uint32_t mip_count) {
	auto& state = ctx.state;
	const auto Extract = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first),
		                           ConstantU32(state, count));
	};
	const auto LodFixed = [&](uint32_t word, uint32_t first) {
		return Binary(state, spv::OpFMul, TypeF32(state),
		              Unary(state, spv::OpConvertUToF, TypeF32(state), Extract(word, first, 12)),
		              ConstantF32Value(state, 1.0f / 256.0f));
	};
	const auto sampler_control = ctx.Arg(inst, 6);
	const auto mip_filter = Extract(sampler_control, 26, 2);
	const auto preclamp = Binary(state, spv::OpINotEqual, TypeBool(state),
	                            Extract(sampler_control, 28, 1), ConstantU32(state, 0));
	const auto zero = ZeroF32(state);
	const auto rounding = Select(state, TypeF32(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), mip_filter, ConstantU32(state, 1)),
	    ConstantF32Value(state, 0.5f), zero);
	const auto base_level = Extract(ctx.Arg(inst, 4), 12, 4);
	const auto base = Unary(state, spv::OpConvertUToF, TypeF32(state), base_level);
	const auto minimum = Binary(state, spv::OpFSub, TypeF32(state),
	                            LodFixed(ctx.Arg(inst, 3), 8), base);
	const auto last_view = EmitUMin32(
	    state, Binary(state, spv::OpISub, TypeU32(state), Extract(ctx.Arg(inst, 4), 16, 4), base_level),
	    ConstantU32(state, mip_count > 0u ? mip_count - 1u : 0u));
	const auto last = Unary(state, spv::OpConvertUToF, TypeF32(state), last_view);
	auto lod = Binary(state, spv::OpFAdd, TypeF32(state),
	                  AddressF32(ctx, mem, address, layout.lod),
	                  Select(state, TypeF32(state), preclamp, rounding, zero));
	lod = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(
	    state, lod, LodFixed(ctx.Arg(inst, 5), 0), LodFixed(ctx.Arg(inst, 5), 12));
	lod = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, lod, minimum);
	lod = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(state, lod, zero, last);
	lod = Binary(state, spv::OpFAdd, TypeF32(state), lod,
	             Select(state, TypeF32(state), preclamp, zero, rounding));
	const auto mip = EmitUMin32(state, Unary(state, spv::OpConvertFToU, TypeU32(state), lod), last_view);
	const auto mip_none = Binary(state, spv::OpIEqual, TypeBool(state),
	                            mip_filter, ConstantU32(state, 0));
	return Select(state, TypeU32(state), mip_none, ConstantU32(state, 0), mip);
}

uint32_t CubeAxis(EmitterState& state, uint32_t value) {
	return Binary(state, spv::OpFSub, TypeF32(state), value, ConstantF32(state, 0x3f800000u));
}

uint32_t CubeLayer(EmitterState& state, uint32_t value) {
	const auto guest = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertFToU, TypeU32(state), guest, value);
	const auto padding = Binary(
	    state, spv::OpShiftLeftLogical, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), guest, ConstantU32(state, 3)),
	    ConstantU32(state, 1));
	const auto host   = Binary(state, spv::OpISub, TypeU32(state), guest, padding);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertUToF, TypeF32(state), result, host);
	return result;
}

uint32_t CoordF32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                  uint32_t first, uint32_t components, bool cube = false, uint32_t row = 0,
                  uint32_t cube_flag = 0u) {
	auto&    state = ctx.state;
	uint32_t values[3] {AddressF32(ctx, mem, address, first)};
	uint32_t count = 1;
	if (row != 0u) values[count++] = row;
	for (uint32_t index = 1; index < components; index++) {
		values[count++] = mem.image_address_components > first + index
		                      ? AddressF32(ctx, mem, address, first + index)
		                      : ZeroF32(state);
	}
	if (cube_flag != 0u) {
		const auto f32 = TypeF32(state);
		values[0] = Select(state, f32, cube_flag, CubeAxis(state, values[0]), values[0]);
		values[1] = Select(state, f32, cube_flag, CubeAxis(state, values[1]), values[1]);
		if (count == 3u) values[2] = Select(state, f32, cube_flag, CubeLayer(state, values[2]), values[2]);
	} else if (cube) {
		values[0] = CubeAxis(state, values[0]);
		values[1] = CubeAxis(state, values[1]);
		if (count == 3u) values[2] = CubeLayer(state, values[2]);
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, count), result,
	                          std::span(values).first(count));
	return result;
}

uint32_t RowCenter(EmitterState& state, ImageDimension dimension) {
	return ImageDimensionInfoFor(dimension).one_dimensional ? ConstantF32Value(state, 0.5f) : 0u;
}

uint32_t CoordU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                  ImageDimension dimension) {
	const auto& info = ImageDimensionInfoFor(dimension);
	uint32_t    values[3] {AddressU32(ctx, mem, address, 0)};
	uint32_t    count = 1;
	if (info.one_dimensional) values[count++] = ConstantU32(ctx.state, 0);
	for (uint32_t index = 1; index < info.coordinate_components; index++) {
		values[count++] = mem.image_address_components > index
		                      ? AddressU32(ctx, mem, address, index)
		                      : ConstantU32(ctx.state, 0);
	}
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, count),
	                              result, std::span(values).first(count));
	return result;
}

uint32_t LodU32(ValueEmitContext& ctx, const IR::MemoryInfo& mem, const IR::Inst& address,
                ImageDimension dimension) {
	const auto component = ImageDimensionInfoFor(dimension).coordinate_components;
	return mem.image_has_mip && mem.image_address_components > component
	           ? AddressU32(ctx, mem, address, component)
	           : ConstantU32(ctx.state, 0);
}

uint32_t FloatBits(ValueEmitContext& ctx, uint32_t value) {
	return Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), value);
}

uint32_t SampledComponentBits(ValueEmitContext& ctx, uint32_t value,
                              Prospero::TextureNumericClass numeric_class) {
	if (numeric_class == Prospero::TextureNumericClass::Uint) {
		return value;
	}
	return Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), value);
}

uint32_t SampledComponentZero(EmitterState& state, Prospero::TextureNumericClass numeric_class) {
	switch (numeric_class) {
		case Prospero::TextureNumericClass::Float: return ZeroF32(state);
		case Prospero::TextureNumericClass::Uint: return ConstantU32(state, 0);
		case Prospero::TextureNumericClass::Sint: return ConstantI32(state, 0);
		case Prospero::TextureNumericClass::Unsupported: break;
	}
	EXIT("invalid sampled image numeric class");
}

uint32_t ResultVector(ValueEmitContext& ctx, uint32_t value,
                      Prospero::TextureNumericClass numeric_class, bool dref,
                      const IR::MemoryInfo& mem, bool gather = false) {
	auto value_class = numeric_class;
	const auto conversion = ctx.state.program.info.images[mem.resource].conversion_format;
	if (conversion != Prospero::BufferFormat::kInvalid) {
		value_class = Prospero::SampledTextureNumericClass(conversion);
	}
	if (dref) {
		value_class = Prospero::TextureNumericClass::Float;
	}
	const bool integer = value_class == Prospero::TextureNumericClass::Uint ||
	                     value_class == Prospero::TextureNumericClass::Sint;
	if (mem.data_bits == 16u) {
		uint32_t   packed[4] = {ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0),
		                        ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0)};
		const auto scalar    = [&](uint32_t index) {
			if (dref) return value;
			const auto component = gather ? index : DmaskComponent(mem.dmask, index);
			const auto result    = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract,
			                              ImageScalarType(ctx.state, value_class), result, value,
			                              component);
			return result;
		};
		for (uint32_t word = 0; word < mem.data_dwords; word++) {
			const auto low_index  = word * 2u;
			const auto high_index = low_index + 1u;
			const auto low        = scalar(low_index);
			const auto high       = high_index < mem.component_count
			                            ? scalar(high_index)
			                            : SampledComponentZero(ctx.state, value_class);
			if (integer) {
				const auto low_bits  = SampledComponentBits(ctx, low, value_class);
				const auto high_bits = SampledComponentBits(ctx, high, value_class);
				const auto mask      = ConstantU32(ctx.state, 0xffffu);
				packed[word] =
				    Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
				           Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), low_bits, mask),
				           Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
				                  Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
				                         high_bits, mask),
				                  ConstantU32(ctx.state, 16u)));
			} else {
				const auto pair = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
				                              TypeF32Vector(ctx.state, 2), pair, low, high);
				packed[word] = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpExtInst, TypeU32(ctx.state), packed[word],
				                              GlslStd450(ctx.state), GLSLstd450PackHalf2x16, pair);
			}
		}
		const auto result = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4),
		                              result, packed[0], packed[1], packed[2], packed[3]);
		return result;
	}
	if (!dref)
		return value_class == Prospero::TextureNumericClass::Uint
		           ? value : Unary(ctx.state, spv::OpBitcast, TypeU32Vector(ctx.state, 4), value);
	const auto result = ctx.state.builder.AllocateId();
	const auto zero = ConstantU32(ctx.state, 0);
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4), result,
	                              FloatBits(ctx, value), zero, zero, zero);
	return result;
}

uint32_t ImageTableSlot(EmitterState& state, uint32_t resource, uint32_t key) {
	const auto& image = state.program.info.images.at(resource);
	const auto LoadTableMapping = [&](uint32_t index) {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, state.flattened_srt_pointer,
		                          pointer, state.flattened_srt_variable, ConstantU32(state, 0),
		                          index);
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
		return value;
	};
	const auto entry    = Binary(state, spv::OpBitwiseAnd, TypeU32(state), key,
	                             ConstantU32(state, image.table_entry_mask));
	const bool dynamic_mapping = state.program.generic_graphics || image.table_mapping_offset == IR::RuntimeTableMapping;
	const auto base = dynamic_mapping
	                      ? EmitShaderDataDwordLoad(state, state.program.bindings.ImageBankDword() + resource)
	                      : ConstantU32(state, image.table_mapping_offset);
	const auto first = dynamic_mapping ? EmitAddU32(state, base, ConstantU32(state, 1u))
	                                                 : ConstantU32(state, image.table_mapping_offset + 1u);
	const auto count    = LoadTableMapping(base);
	const auto in_range = Binary(state, spv::OpULessThan, TypeBool(state), entry, count);
	const auto clamped  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), clamped, in_range, entry,
	                          ConstantU32(state, 0));
	const auto mapped =
	    LoadTableMapping(Binary(state, spv::OpIAdd, TypeU32(state), clamped, first));
	const auto slot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), slot, in_range, mapped,
	                          ConstantU32(state, 0));
	const auto table_base = image.table_capacity == IR::RuntimeTableCapacity
	                            ? EmitShaderDataDwordLoad(state, state.program.bindings.RuntimeTableDword() + resource)
	                            : ConstantU32(state, image.table_descriptor_base);
	return Binary(state, spv::OpIAdd, TypeU32(state), slot, table_base);
}

uint32_t ImageTableElement(ValueEmitContext& ctx, const IR::Inst& inst,
                           uint32_t resource, uint32_t key_override = 0u) {
	auto&       state  = ctx.state;
	const auto& image = state.program.info.images.at(resource);
	const auto* handle = inst.Arg(0).ResolveInstruction();
	if (handle == nullptr || handle->NumArgs() == 0u || state.flattened_srt_variable == 0 ||
	    image.table_descriptor_base == UINT32_MAX) {
		ctx.Fail(inst, "has no image table runtime mapping");
	}
	return ImageTableSlot(state, resource, key_override != 0u ? key_override : ctx.Def(handle->Arg(0)));
}

template <typename EmitQuery>
uint32_t EmitSubgroupUniformImageQuery(EmitterState& state, uint32_t resource, uint32_t mip,
                                       uint32_t array_index, uint32_t result_type,
                                       EmitQuery&& emit_query) {
	if (array_index == 0u) {
		return emit_query(LoadUniformImageDescriptor(state, resource, mip, 0u));
	}
	const auto& resource_info = state.program.info.images.at(resource);
	const auto  kind          = *IR::DescriptorBindingForImage(resource_info);
	if (IsUniformDirectHeapImage(state, resource, kind)) {
		return emit_query(LoadUniformImageDescriptor(state, resource, mip, array_index));
	}
	const auto stage_bit  = 1u << static_cast<uint32_t>(state.program.stage);
	const bool has_ballot = (state.profile.subgroup_stages & stage_bit) != 0 && state.profile.subgroup_ballot;
	if (!has_ballot || state.split_hints != nullptr) {
		return emit_query(LoadImageDescriptor(state, resource, mip, array_index));
	}
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
	const auto loop   = state.builder.AllocateId();
	const auto hit    = state.builder.AllocateId();
	const auto cont   = state.builder.AllocateId();
	const auto merge  = state.builder.AllocateId();
	const auto first  = state.builder.AllocateId();
	const auto match  = state.builder.AllocateId();
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBranch, loop);
	EmitLabel(state, loop);
	state.builder.AddFunction(spv::OpGroupNonUniformBroadcastFirst, TypeU32(state), first,
	                          ConstantU32(state, spv::ScopeSubgroup), array_index);
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), match, array_index, first);
	state.builder.AddFunction(spv::OpLoopMerge, merge, cont, spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, match, hit, cont);
	EmitLabel(state, hit);
	const auto image        = LoadUniformImageDescriptor(state, resource, mip, first);
	const auto query_result = emit_query(image);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, cont);
	state.builder.AddFunction(spv::OpBranch, loop);
	EmitLabel(state, merge);
	state.builder.AddFunction(spv::OpPhi, result_type, result, query_result, hit);
	return result;
}

uint32_t QueryDimensions(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                         const IR::Inst& address, uint32_t resource, uint32_t array_index) {
	const auto  dimension = ctx.state.program.info.images.at(resource).dimension;
	const auto& info      = ImageDimensionInfoFor(dimension);
	const auto  lod = info.multisampled != 0u ? 0u : AddressU32(ctx, mem, address, 0);
	return EmitSubgroupUniformImageQuery(
	    ctx.state, resource, 0u, array_index, TypeU32Vector(ctx.state, 4),
	    [&](uint32_t image) {
		    const auto size = ctx.state.builder.AllocateId();
		    if (info.multisampled != 0u) {
			    ctx.state.builder.AddFunction(spv::OpImageQuerySize,
			                                  ImageViewSizeType(ctx.state, dimension), size, image);
		    } else {
			    ctx.state.builder.AddFunction(spv::OpImageQuerySizeLod,
			                                  ImageViewSizeType(ctx.state, dimension), size, image,
			                                  lod);
		    }
		    uint32_t result[4] = {ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0),
		                          ConstantU32(ctx.state, 0), ConstantU32(ctx.state, 0)};
		    for (uint32_t index = 0; index < info.coordinate_components; index++) {
			    const auto component = info.one_dimensional && index != 0u ? index + 1u : index;
			    result[index]        = ctx.state.builder.AllocateId();
			    ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
			                                  result[index], size, component);
		    }
		    if (info.multisampled == 0u) {
			    result[3] = ctx.state.builder.AllocateId();
			    ctx.state.builder.AddFunction(spv::OpImageQueryLevels, TypeU32(ctx.state),
			                                  result[3], image);
		    }
		    const auto vector = ctx.state.builder.AllocateId();
		    ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(ctx.state, 4),
		                                  vector, result[0], result[1], result[2], result[3]);
		    return vector;
	    });
}

uint32_t PackedOffset(ValueEmitContext& ctx, IR::Value value, ImageDimension dimension,
                      uint32_t& mask) {
	const auto& info       = ImageDimensionInfoFor(dimension);
	const auto  spatial    = info.spatial_components;
	const auto  components = info.one_dimensional ? 2u : spatial;
	uint32_t    values[3] {};
	if (info.one_dimensional) values[1] = ConstantI32(ctx.state, 0);
	if (value.IsImmediate()) {
		for (uint32_t index = 0; index < spatial; index++) {
			const auto bits = (value.U32() >> (index * 8u)) & 0x3fu;
			values[index] = ConstantI32(ctx.state, static_cast<int32_t>(bits ^ 0x20u) - 0x20);
		}
		mask |= spv::ImageOperandsConstOffsetMask;
		return ctx.state.builder.Constant(spv::OpConstantComposite,
		                                  TypeI32Vector(ctx.state, components),
		                                  std::span(values).first(components));
	}
	ctx.state.builder.RequireCapability(spv::CapabilityImageGatherExtended);
	mask |= spv::ImageOperandsOffsetMask;
	const auto packed = Unary(ctx.state, spv::OpBitcast, TypeI32(ctx.state), ctx.Def(value));
	for (uint32_t index = 0; index < spatial; index++) {
		values[index] = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpBitFieldSExtract, TypeI32(ctx.state), values[index],
		                              packed, ConstantU32(ctx.state, index * 8u),
		                              ConstantU32(ctx.state, 6));
	}
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct, TypeI32Vector(ctx.state, components),
	                              result, std::span(values).first(components));
	return result;
}

uint32_t HorizontalOffsets(EmitterState& state) {
	const auto count      = ConstantU32(state, 4);
	const auto array_type = state.builder.Type(spv::OpTypeArray, TypeI32Vector(state, 2), count);
	uint32_t   offsets[4] {};
	for (uint32_t index = 0; index < 4u; index++) {
		offsets[index] = state.builder.Constant(spv::OpConstantComposite, TypeI32Vector(state, 2),
		                                        ConstantI32(state, static_cast<int32_t>(index) - 1),
		                                        ConstantI32(state, 0));
	}
	return state.builder.Constant(spv::OpConstantComposite, array_type, offsets[0], offsets[1],
	                              offsets[2], offsets[3]);
}

uint32_t InverseSwizzle(uint32_t swizzle, uint32_t component) {
	for (uint32_t source = 0; source < 4u; source++) {
		if (((swizzle >> (source * 3u)) & 7u) == 4u + component) return source;
	}
	return UINT32_MAX;
}

Format::BufferFormatInfo ImageConversionFormat(const EmitterState&   state,
                                               const IR::MemoryInfo& mem) {
	const auto& image = state.program.info.images[mem.resource];
	const auto format = image.conversion_format;
	if (format == Prospero::BufferFormat::kInvalid || IR::NarrowImageAtomic(image)) return {};
	const auto info = Format::GetFormatInfo(format);
	if (IR::ReadsDepthBits(image)) return info;
	const bool raw_signed = IR::RawSignedStorageFormat(image, format) != Prospero::BufferFormat::kInvalid;
	EXIT_IF((Prospero::RemapTextureFormat(format) == format && !raw_signed) || info.component_count == 0u ||
	        info.component_count > 4u);
	EXIT_IF(!raw_signed && info.type != Format::ComponentType::Uscaled &&
	        info.type != Format::ComponentType::Sscaled &&
	        ((info.type != Format::ComponentType::Uint &&
	          info.type != Format::ComponentType::Unorm) || !info.packed_bitfield ||
	         info.byte_size != sizeof(uint32_t)));
	return info;
}

uint32_t SrgbCurve(EmitterState& state, uint32_t value);

uint32_t DecodeSrgb(EmitterState& state, const IR::MemoryInfo& mem, uint32_t value) {
	const auto& image  = state.program.info.images[mem.resource];
	const auto  format = image.srgb_decode;
	const auto  root   = image.indirect_root;
	if (root < state.program.info.images.size() &&
	    state.program.info.images[root].indirect_mapping_offset == IR::RuntimeImageBank &&
	    image.indirect_mapping_offset == IR::RuntimeImageBank && image.numeric_class == Prospero::TextureNumericClass::Float &&
	    format == Prospero::BufferFormat::kInvalid) {
		const auto mask = (state.profile.r8_srgb_views ? 0u : IR::ImageBankSrgb8) |
		                  (state.profile.r8g8_srgb_views ? 0u : IR::ImageBankSrgb88);
		if (mask == 0u) return value;
		const auto bank   = EmitShaderDataDwordLoad(state, state.program.bindings.ImageBankDword() + root);
		const auto decode = Binary(state, spv::OpINotEqual, TypeBool(state),
		                           Binary(state, spv::OpBitwiseAnd, TypeU32(state), bank, ConstantU32(state, mask)),
		                           ConstantU32(state, 0u));
		const auto lanes = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeBoolVector(state, 4), lanes, decode, decode, decode, decode);
		return Select(state, TypeF32Vector(state, 4), lanes, SrgbCurve(state, value), value);
	}
	if (format == Prospero::BufferFormat::kInvalid ||
	    (format == Prospero::BufferFormat::k8Srgb ? state.profile.r8_srgb_views
	                                              : state.profile.r8g8_srgb_views)) {
		return value;
	}
	return SrgbCurve(state, value);
}

uint32_t SrgbCurve(EmitterState& state, uint32_t value) {
	const auto type     = TypeF32Vector(state, 4);
	const auto constant = [&](float scalar) {
		const auto id = ConstantF32Value(state, scalar);
		return state.builder.Constant(spv::OpConstantComposite, type, id, id, id, id);
	};
	const auto curve = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpExtInst, type, curve, GlslStd450(state), GLSLstd450Pow,
	    Binary(state, spv::OpFMul, type,
	           Binary(state, spv::OpFAdd, type, value, constant(0.055f)), constant(1.0f / 1.055f)),
	    constant(2.4f));
	const auto low = Binary(state, spv::OpFOrdLessThanEqual, TypeBoolVector(state, 4), value,
	                        constant(0.04045f));
	return Select(state, type, low,
	              Binary(state, spv::OpFMul, type, value, constant(1.0f / 12.92f)), curve);
}

uint32_t ExtractPackedImageComponent(EmitterState& state, const Format::BufferFormatInfo& info,
                                     uint32_t packed, uint32_t type, uint32_t component) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitFieldUExtract, type, result, packed,
	                          ConstantU32(state, info.component_bit_offset[component]),
	                          ConstantU32(state, info.component_bits[component]));
	return result;
}

uint32_t ImageGatherSource(const EmitterState& state, const IR::MemoryInfo& mem) {
	const auto component = ImageGatherComponent(mem.dmask);
	const auto info      = ImageConversionFormat(state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) return component;
	if (info.packed_bitfield) return 0u;
	const auto selector =
	    (state.program.info.images[mem.resource].shader_swizzle >> (component * 3u)) & 7u;
	return selector >= 4u ? (selector - 4u) % info.component_count : 0u;
}

float ScaledTexelFactor(const Format::BufferFormatInfo& info) {
	if (info.type != Format::ComponentType::Uscaled && info.type != Format::ComponentType::Sscaled) {
		return 255.0f;
	}
	const auto bits = info.component_bits[0];
	return static_cast<float>(info.type == Format::ComponentType::Sscaled ? (1u << (bits - 1u)) - 1u
	                                                                      : (1u << bits) - 1u);
}

uint32_t UnpackImageTexel(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t texel,
                          bool exact = false) {
	const auto info = ImageConversionFormat(ctx.state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) return DecodeSrgb(ctx.state, mem, texel);

	const auto numeric_class = ctx.state.program.info.images[mem.resource].numeric_class;
	const auto scalar_type   = ImageScalarType(ctx.state, numeric_class);
	const bool integer       = info.packed_bitfield || info.type == Format::ComponentType::Uint;
	uint32_t   packed        = 0;
	if (info.packed_bitfield) {
		packed = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpCompositeExtract, scalar_type, packed, texel, 0u);
	}
	uint32_t components[4] {};
	for (uint32_t component = 0; component < info.component_count; component++) {
		if (info.packed_bitfield) {
			components[component] =
			    ExtractPackedImageComponent(ctx.state, info, packed, scalar_type, component);
			components[component] =
			    NormalizeFormatComponent(ctx.state, info, component, components[component]);
		} else {
			components[component] = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract, scalar_type,
			                              components[component], texel, component);
			const auto scale = info.type == Format::ComponentType::Sscaled
			                       ? ScaledTexelFactor(info)
			                       : static_cast<float>((1u << info.component_bits[component]) - 1u);
			components[component] = Binary(ctx.state, spv::OpFMul, scalar_type, components[component],
			                               ConstantF32Value(ctx.state, scale));
			if (integer) {
				components[component] =
				    Unary(ctx.state, spv::OpConvertFToU, TypeU32(ctx.state),
				          Binary(ctx.state, spv::OpFAdd, scalar_type, components[component],
				                 ConstantF32Value(ctx.state, 0.5f)));
			} else if (exact && (info.type == Format::ComponentType::Sscaled ||
			                     (info.type == Format::ComponentType::Uscaled &&
			                      info.component_bits[0] > 8u))) {
				const auto rounded = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpExtInst, scalar_type, rounded,
				                              GlslStd450(ctx.state), GLSLstd450RoundEven,
				                              components[component]);
				components[component] = rounded;
			}
		}
	}
	for (uint32_t component = info.component_count; component < 4u; component++) {
		components[component] = components[component % info.component_count];
	}

	const auto swizzle = ctx.state.program.info.images[mem.resource].shader_swizzle;
	uint32_t   selected[4] {};
	for (uint32_t component = 0; component < 4u; component++) {
		const auto selector = (swizzle >> (component * 3u)) & 7u;
		if (selector == 1u) {
			selected[component] = integer
			    ? ConstantU32(ctx.state, Format::FormattedConstantBits(info, Format::FormattedSourceKind::One))
			    : ConstantF32Value(ctx.state, 1.0f);
		} else if (selector >= 4u) {
			selected[component] = components[selector - 4u];
		} else {
			selected[component] = integer ? ConstantU32(ctx.state, 0u) : ZeroF32(ctx.state);
		}
	}
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
	                              integer ? TypeU32Vector(ctx.state, 4) : TypeF32Vector(ctx.state, 4),
	                              result, selected[0], selected[1], selected[2], selected[3]);
	return info.type == Format::ComponentType::Unorm
	           ? Unary(ctx.state, spv::OpBitcast, TypeF32Vector(ctx.state, 4), result) : result;
}

uint32_t UnpackImageGather(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t gathered) {
	const auto info = ImageConversionFormat(ctx.state, mem);
	if (info.format == Prospero::BufferFormat::kInvalid) {
		return DecodeSrgb(ctx.state, mem, gathered);
	}

	const auto component = ImageGatherComponent(mem.dmask);
	const auto selector =
	    (ctx.state.program.info.images[mem.resource].shader_swizzle >> (component * 3u)) & 7u;
	const auto numeric_class = ctx.state.program.info.images[mem.resource].numeric_class;
	const auto vector_type   = ImageVectorType(ctx.state, numeric_class, 4);
	if (selector < 4u) {
		uint32_t value;
		switch (info.type) {
			case Format::ComponentType::Uscaled:
			case Format::ComponentType::Sscaled:
				value = ConstantF32Value(ctx.state, selector == 1u ? 1.0f : 0.0f);
				break;
			default: value = ConstantU32(ctx.state, selector == 1u ? 1u : 0u); break;
		}
		return ctx.state.builder.Constant(spv::OpConstantComposite, vector_type, value, value,
		                                  value, value);
	}
	if (!info.packed_bitfield) {
		const auto scale  = ConstantF32Value(ctx.state, ScaledTexelFactor(info));
		const auto scales = ctx.state.builder.Constant(spv::OpConstantComposite, vector_type,
		                                                scale, scale, scale, scale);
		return Binary(ctx.state, spv::OpFMul, vector_type, gathered, scales);
	}

	return ExtractPackedImageComponent(ctx.state, info, gathered, TypeU32Vector(ctx.state, 4),
	                                   (selector - 4u) % info.component_count);
}

uint32_t SamplePackedUnormLz(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t coord) {
	auto& state = ctx.state;
	const auto& image = state.program.info.images[mem.resource];
	const auto info = ImageConversionFormat(state, mem);
	const auto sampled = MakeSampledImage(state, mem.resource,
	                                     LoadSamplerDescriptor(state, mem.sampler));
	const auto gathered = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageGather, TypeU32Vector(state, 4), gathered, sampled,
	                          coord, ConstantU32(state, 0u));
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	const auto size = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageQuerySizeLod, TypeU32Vector(state, 2), size,
	                          LoadImageDescriptor(state, mem.resource), ConstantU32(state, 0u));
	const auto size_f32 = Unary(state, spv::OpConvertUToF, TypeF32Vector(state, 2), size);
	const auto half = ConstantF32Value(state, 0.5f);
	const auto halves = state.builder.Constant(spv::OpConstantComposite,
	                                           TypeF32Vector(state, 2), half, half);
	const auto fractions = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpExtInst, TypeF32Vector(state, 2), fractions, GlslStd450(state), GLSLstd450Fract,
	    Binary(state, spv::OpFSub, TypeF32Vector(state, 2),
	           Binary(state, spv::OpFMul, TypeF32Vector(state, 2), coord, size_f32), halves));
	uint32_t fraction[2];
	uint32_t complement[2];
	for (uint32_t axis = 0; axis < 2u; axis++) {
		fraction[axis] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), fraction[axis],
		                          fractions, axis);
		complement[axis] = Binary(state, spv::OpFSub, TypeF32(state),
		                          ConstantF32Value(state, 1.0f), fraction[axis]);
	}
	const auto weights = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpCompositeConstruct, TypeF32Vector(state, 4), weights,
	    Binary(state, spv::OpFMul, TypeF32(state), complement[0], fraction[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), fraction[0], fraction[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), fraction[0], complement[1]),
	    Binary(state, spv::OpFMul, TypeF32(state), complement[0], complement[1]));
	uint32_t decoded[4] {};
	uint32_t selected[4] {ZeroF32(state), ZeroF32(state), ZeroF32(state), ZeroF32(state)};
	for (uint32_t component = 0; component < 4u; component++) {
		if ((mem.dmask & (1u << component)) == 0u) continue;
		const auto selector = (image.shader_swizzle >> (component * 3u)) & 7u;
		if (selector == 1u) {
			selected[component] = ConstantF32Value(state, 1.0f);
		} else if (selector >= 4u) {
			const auto physical = (selector - 4u) % info.component_count;
			if (decoded[physical] == 0u) {
				const auto texels = Unary(
				    state, spv::OpConvertUToF, TypeF32Vector(state, 4),
				    ExtractPackedImageComponent(state, info, gathered,
				                                TypeU32Vector(state, 4), physical));
				decoded[physical] = Binary(
				    state, spv::OpFMul, TypeF32(state),
				    Binary(state, spv::OpDot, TypeF32(state), texels, weights),
				    ConstantF32Value(state, 1.0f / ((1u << info.component_bits[physical]) - 1u)));
			}
			selected[component] = decoded[physical];
		}
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), result,
	                          selected[0], selected[1], selected[2], selected[3]);
	return result;
}

uint32_t StoreBankedTexel(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t data, bool integer,
                          uint32_t root) {
	auto&      state  = ctx.state;
	const auto u32    = TypeU32(state);
	const auto scalar = integer ? u32 : TypeF32(state);
	const auto zero   = integer ? ConstantU32(state, 0u) : ZeroF32(state);
	const auto bank   = EmitShaderDataDwordLoad(state, state.program.bindings.ImageBankDword() + root);
	const auto dmask  = mem.dmask != 0u ? mem.dmask : 1u;
	std::array<uint32_t, 4> sources {};
	for (uint32_t source = 0; source < 4u; source++) {
		if (((dmask >> source) & 1u) == 0u) continue;
		const auto packed_index = DmaskComponentIndex(dmask, source);
		auto       raw          = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, raw, data,
		                          mem.data_bits == 16u ? packed_index / 2u : packed_index);
		if (mem.data_bits == 16u) {
			if ((packed_index & 1u) != 0u) raw = Binary(state, spv::OpShiftRightLogical, u32, raw, ConstantU32(state, 16u));
			raw = Binary(state, spv::OpBitwiseAnd, u32, raw, ConstantU32(state, 0xffffu));
		}
		sources[source] = integer ? raw
		                  : mem.data_bits == 16u ? EmitF16BitsToF32(state, raw)
		                                         : Unary(state, spv::OpBitcast, TypeF32(state), raw);
	}
	const auto vec4_type        = integer ? TypeU32Vector(state, 4) : TypeF32Vector(state, 4);
	const auto swizzle_mask     = ConstantU32(state, 0xfffu << IR::ImageBankSwizzleShift);
	const auto identity_swizzle = ConstantU32(state, IR::ShaderImageIdentitySwizzle << IR::ImageBankSwizzleShift);
	const auto is_identity      = Binary(state, spv::OpIEqual, TypeBool(state),
	                                     Binary(state, spv::OpBitwiseAnd, u32, bank, swizzle_mask),
	                                     identity_swizzle);
	return EmitValueIfElse(
	    state, is_identity, vec4_type,
	    [&] {
		    const auto texel = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpCompositeConstruct, vec4_type, texel,
		                              sources[0] != 0u ? sources[0] : zero,
		                              sources[1] != 0u ? sources[1] : zero,
		                              sources[2] != 0u ? sources[2] : zero,
		                              sources[3] != 0u ? sources[3] : zero);
		    return texel;
	    },
	    [&] {
		    std::array<uint32_t, 4> selectors {};
		    for (uint32_t source = 0; source < 4u; source++) {
			    if (sources[source] == 0u) continue;
			    selectors[source] = state.builder.AllocateId();
			    state.builder.AddFunction(spv::OpBitFieldUExtract, u32, selectors[source], bank,
			                              ConstantU32(state, IR::ImageBankSwizzleShift + source * 3u),
			                              ConstantU32(state, 3u));
		    }
		    uint32_t values[4] {zero, zero, zero, zero};
		    for (uint32_t component = 0; component < 4u; component++) {
			    for (uint32_t source = 4u; source-- > 0u;) {
				    if (sources[source] == 0u) continue;
				    const auto hit = Binary(state, spv::OpIEqual, TypeBool(state), selectors[source],
				                            ConstantU32(state, 4u + component));
				    values[component] = Select(state, scalar, hit, sources[source], values[component]);
			    }
		    }
		    const auto texel = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpCompositeConstruct, vec4_type, texel, values[0], values[1],
		                              values[2], values[3]);
		    return texel;
	    });
}

uint32_t StoreTexel(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t data, bool integer) {
	const auto& image   = ctx.state.program.info.images[mem.resource];
	const auto swizzle = image.shader_swizzle;
	const auto info = ImageConversionFormat(ctx.state, mem);
	const bool converted = info.format != Prospero::BufferFormat::kInvalid;
	if (!converted && image.resource_class == IR::ImageResourceClass::Storage &&
	    image.indirect_root < ctx.state.program.info.images.size() &&
	    image.indirect_mapping_offset == IR::RuntimeImageBank &&
	    ctx.state.program.info.images[image.indirect_root].indirect_mapping_offset == IR::RuntimeImageBank)
		return StoreBankedTexel(ctx, mem, data, integer, image.indirect_root);
	const bool packed = info.packed_bitfield;
	EXIT_IF(converted && info.type != Format::ComponentType::Sint &&
	        (!packed || (info.type != Format::ComponentType::Uint &&
	                     info.type != Format::ComponentType::Unorm)));
	const auto zero = ConstantU32(ctx.state, 0);
	uint32_t values[4] {zero, zero, zero, zero};
	auto packed_value = zero;
	const auto dmask = mem.dmask != 0u ? mem.dmask : 1u;
	for (uint32_t component = 0; component < (converted ? info.component_count : 4u); component++) {
		const auto source = InverseSwizzle(swizzle, component);
		const bool selected = source < 4u && ((dmask >> source) & 1u) != 0u;
		uint32_t raw = zero;
		if (selected) {
			const auto packed_index = DmaskComponentIndex(dmask, source);
			raw                     = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), raw, data,
			                              mem.data_bits == 16u ? packed_index / 2u : packed_index);
			if (mem.data_bits == 16u) {
				if ((packed_index & 1u) != 0u) {
					raw = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), raw,
					             ConstantU32(ctx.state, 16u));
				}
				if (!packed) {
					raw = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), raw,
					             ConstantU32(ctx.state, 0xffffu));
				}
			}
		}
		if (converted) {
			if (!selected) continue;
			if (!packed) {
				values[component] =
				    EncodeFormattedStoreComponent(ctx.state, info, component, raw, mem.data_bits);
				continue;
			}
			const auto value =
			    EncodePackedColorComponent(ctx.state, info, component, raw, mem.data_bits);
			packed_value = packed_value == zero ? value
			    : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), packed_value, value);
			continue;
		}
		values[component] = integer ? raw
		                    : mem.data_bits == 16u
		                        ? EmitF16BitsToF32(ctx.state, raw)
		                        : Unary(ctx.state, spv::OpBitcast, TypeF32(ctx.state), raw);
	}
	if (packed) values[0] = packed_value;
	const auto texel = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeConstruct,
	                              integer ? TypeU32Vector(ctx.state, 4)
	                                      : TypeF32Vector(ctx.state, 4),
	                              texel, values[0], values[1], values[2], values[3]);
	return texel;
}

void EmitHeapRead(EmitterState& state, uint32_t entry) {
	EXIT_IF(state.heap_reads_variable == 0);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
	const auto u32     = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto scope   = ConstantU32(state, spv::ScopeSubgroup);
	const auto element = Binary(state, spv::OpBitwiseAnd, u32, entry, ConstantU32(state, (1u << IR::ImageHeapKindShift) - 1u));
	const auto mark    = [&] {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
		                          state.heap_reads_variable, ConstantU32(state, 0),
		                          Binary(state, spv::OpShiftRightLogical, u32, element, ConstantU32(state, 5u)));
		const auto bit = Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1u),
		                        Binary(state, spv::OpBitwiseAnd, u32, element, ConstantU32(state, 31u)));
		const auto seen = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, seen, pointer);
		const auto unseen = Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, seen, bit),
		                           ConstantU32(state, 0u));
		EmitIfCondition(state, unseen, [&] {
			const auto first = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformBroadcastFirst, u32, first, scope, element);
			const auto elected = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformElect, boolean, elected, scope);
			const auto store = Binary(state, spv::OpLogicalOr, boolean, elected,
			                          Binary(state, spv::OpINotEqual, boolean, element, first));
			EmitIfCondition(state, store, [&] {
				const auto previous = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAtomicOr, u32, previous, pointer, ConstantU32(state, spv::ScopeDevice),
				                          ConstantU32(state, spv::MemorySemanticsMaskNone), bit);
			});
		});
	};
	if (state.program.stage != ShaderType::Pixel) {
		mark();
		return;
	}
	EXIT_IF(state.helper_invocation_variable == 0);
	const auto helper = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, boolean, helper, state.helper_invocation_variable);
	EmitIfCondition(state, Unary(state, spv::OpLogicalNot, boolean, helper), mark);
}

bool PairedCubeHeap(const EmitterState& state, const IR::ImageResource& image, uint32_t kinds) {
	if (kinds < 2u || (kinds & 1u) != 0u) return false;
	const auto& images = state.program.info.images;
	for (uint32_t pair = 0; pair < kinds / 2u; ++pair) {
		const auto& a = images[image.indirect_resources[pair * 2u + 1u]];
		const auto& b = images[image.indirect_resources[pair * 2u + 2u]];
		if (a.cube || !b.cube || a.dimension != b.dimension ||
		    a.numeric_class != b.numeric_class || a.resource_class != b.resource_class ||
		    IR::DescriptorBindingForImage(a) != IR::DescriptorBindingForImage(b) ||
		    a.conversion_format != b.conversion_format || a.srgb_decode != b.srgb_decode ||
		    a.shader_swizzle != b.shader_swizzle || a.mip_mode != b.mip_mode ||
		    a.mip_count != b.mip_count || a.heap != b.heap ||
		    a.table_capacity != b.table_capacity || a.r128 != b.r128 ||
		    a.skip_degamma != b.skip_degamma) {
			return false;
		}
	}
	return true;
}

uint32_t ImageHeapEntry(ValueEmitContext& ctx, const IR::Inst& inst, const IR::ImageResource& image,
                        uint32_t key_override, bool& marked) {
	auto& state = ctx.state;
	if (IsDirectHeapImage(state, image)) {
		if (state.flattened_srt_variable == 0 || image.indirect_resources.size() < 2u) {
			ctx.Fail(inst, "has no image heap mapping");
		}
		marked = false;
		return EmitDirectImageHeapEntry(state, image.indirect_mapping_offset);
	}
	const auto* handle = inst.Arg(0).ResolveInstruction();
	const auto* source = image.source < state.program.descriptor_sources.size()
	                         ? &state.program.descriptor_sources[image.source]
	                         : nullptr;
	if (handle == nullptr || source == nullptr || !source->indirect_descriptor.has_value() ||
	    handle->NumArgs() == 0u) {
		ctx.Fail(inst, "has invalid indirect image key provenance");
	}
	const auto key = key_override != 0u ? key_override : ctx.Def(handle->Arg(0));
	if ((!state.program.table_mode && state.flattened_srt_variable == 0) || image.indirect_resources.size() < 2u) {
		ctx.Fail(inst, "has no indirect image runtime mapping");
	}
	uint32_t mapping_offset = image.indirect_mapping_offset;
	if (state.program.table_mode) {
		const auto& heaps = state.program.table_plan.heap_images;
		const auto  found = std::ranges::find(heaps, image.indirect_root, &IR::TablePlan::HeapImage::image_index);
		if (found == heaps.end()) {
			ctx.Fail(inst, "has no table image heap mapping");
		}
		mapping_offset = state.program.table_plan.HeapImageDword(static_cast<size_t>(found - heaps.begin()));
	}
	marked = true;
	const auto heap_key = IsImageTableArraySource(state, image.source)
	                          ? EmitImageTableHeapKey(state, image.source, key)
	                          : key;
	return IsRecordTableSource(state, image.source)
	    ? EmitImageHeapEntry(state,
	                         Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
	                                EmitRecordTableIndex(state, key, ctx.Def(handle->Arg(1)),
	                                                     mapping_offset,
	                                                     image.indirect_search_iterations),
	                                ConstantU32(state, 2u)),
	                         mapping_offset - 3u)
	    : EmitImageHeapEntry(state, heap_key, mapping_offset);
}

template <typename Emit>
auto EmitImageAccess(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t result_type,
                     const Emit& emit, uint32_t key_override = 0u, uint32_t view = IR::ImageResource::NoIndirectImage) {
	auto& state = ctx.state;
	if (view == IR::ImageResource::NoIndirectImage) view = ctx.Memory(inst).resource;
	const auto& image = state.program.info.images.at(view);
	if (image.table_capacity != 0u) return emit(view, ImageTableElement(ctx, inst, view, key_override), 0u);
	if (image.indirect_root != view) return emit(view, 0u, 0u);
	const auto heap_arms = [&](uint32_t entry, bool marked = true) {
		if (marked) EmitHeapRead(state, entry);
		const auto kinds = static_cast<uint32_t>(image.indirect_resources.size()) - 1u;
		if (kinds == 1u) return emit(image.indirect_resources[1], entry, 0u);
		const auto element = Binary(state, spv::OpBitwiseAnd, TypeU32(state), entry,
		                            ConstantU32(state, (1u << IR::ImageHeapKindShift) - 1u));
		const auto kind_index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), entry,
		                               ConstantU32(state, IR::ImageHeapKindShift));
		if (PairedCubeHeap(state, image, kinds)) {
			const auto cube_flag = Binary(
			    state, spv::OpINotEqual, TypeBool(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), kind_index, ConstantU32(state, 1u)),
			    ConstantU32(state, 0u));
			const auto pair_count = kinds / 2u;
			if (pair_count == 1u) return emit(image.indirect_resources[1u], element, cube_flag);
			const auto EmitPair = [&](uint32_t pair) {
				return emit(image.indirect_resources[pair * 2u + 1u], element, cube_flag);
			};
			return EmitIndexSwitch(
			    state, Binary(state, spv::OpShiftRightLogical, TypeU32(state), kind_index, ConstantU32(state, 1u)),
			    pair_count, result_type, EmitPair);
		}
		const auto EmitKind = [&](uint32_t kind) {
			return emit(image.indirect_resources[kind + 1u], element, 0u);
		};
		return EmitIndexSwitch(state, kind_index, kinds, result_type, EmitKind);
	};
	if (image.heap) {
		bool marked = true;
		const auto entry = ImageHeapEntry(ctx, inst, image, key_override, marked);
		return heap_arms(entry, marked);
	}
	if ((state.program.generic_graphics || image.indirect_mapping_offset == IR::RuntimeImageBank) &&
	    image.indirect_search_iterations == 0u) {
		auto bank = EmitShaderDataDwordLoad(state, state.program.bindings.ImageBankDword() + view);
		if (image.indirect_mapping_offset == IR::RuntimeImageBank)
			bank = Binary(state, spv::OpBitwiseAnd, TypeU32(state), bank, ConstantU32(state, IR::ImageBankArmMask));
		return EmitIndexSwitch(state, bank, static_cast<uint32_t>(image.indirect_resources.size()), result_type,
		                       [&](uint32_t index) { return emit(image.indirect_resources[index], 0u, 0u); });
	}
	const auto* handle = inst.Arg(0).ResolveInstruction();
	const auto* source = image.source < state.program.descriptor_sources.size()
	                         ? &state.program.descriptor_sources[image.source]
	                         : nullptr;
	if (handle == nullptr || source == nullptr || !source->indirect_descriptor.has_value() ||
	    handle->NumArgs() == 0u) {
		ctx.Fail(inst, "has invalid indirect image key provenance");
	}
	const auto key = key_override != 0u ? key_override : ctx.Def(handle->Arg(0));
	if (state.flattened_srt_variable == 0 || image.indirect_resources.size() < 2u) {
		ctx.Fail(inst, "has no indirect image runtime mapping");
	}
	const auto selected = IsRecordTableSource(state, image.source)
	    ? EmitRecordTableIndex(state, key, ctx.Def(handle->Arg(1)), image.indirect_mapping_offset,
	                           image.indirect_search_iterations)
	    : EmitIndirectResourceIndex(state, key, image.indirect_mapping_offset,
	                                image.indirect_search_iterations, 0u);
	const auto SameType = [&](uint32_t lhs, uint32_t rhs) {
		const auto& first = state.program.info.images[lhs];
		const auto& second = state.program.info.images[rhs];
		return first.dimension == second.dimension && first.cube == second.cube &&
		       IR::DescriptorBindingForImage(first) == IR::DescriptorBindingForImage(second) &&
		       (inst.GetOpcode() != IR::ValueOpcode::ImageWrite ||
		        first.shader_swizzle == second.shader_swizzle) &&
		       first.mip_count == 1u && second.mip_count == 1u;
	};
	struct ImageGroup { uint32_t resource; uint32_t count; };
	std::vector<ImageGroup> groups;
	std::vector<uint32_t> ordinal_groups;
	for (const auto resource: image.indirect_resources) {
		const auto found = std::ranges::find_if(groups, [&](const ImageGroup& group) {
			return SameType(resource, group.resource);
		});
		ordinal_groups.push_back(static_cast<uint32_t>(found - groups.begin()));
		if (found == groups.end()) groups.push_back({resource, 1u});
		else ++found->count;
	}
	const bool dynamic_slot = std::ranges::any_of(groups, [](const ImageGroup& group) {
		return group.count > 1u;
	});
	auto group_index = ConstantU32(state, 0u);
	auto slot_bias = ConstantU32(state, image.descriptor_index);
	auto previous_bias = image.descriptor_index;
	for (uint32_t ordinal = 1; ordinal < image.indirect_resources.size(); ++ordinal) {
		const auto& candidate = state.program.info.images[image.indirect_resources[ordinal]];
		const auto bias = candidate.descriptor_index - ordinal;
		const bool select_group = ordinal_groups[ordinal] != ordinal_groups[ordinal - 1u];
		const bool select_slot = dynamic_slot && bias != previous_bias;
		previous_bias = bias;
		if (!select_group && !select_slot) continue;
		const auto at_or_after = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state),
		                               selected, ConstantU32(state, ordinal));
		if (select_group) group_index = Select(state, TypeU32(state), at_or_after,
		                                      ConstantU32(state, ordinal_groups[ordinal]), group_index);
		if (select_slot) slot_bias = Select(state, TypeU32(state), at_or_after,
		                                   ConstantU32(state, bias), slot_bias);
	}
	const auto slot = dynamic_slot
	    ? Binary(state, spv::OpIAdd, TypeU32(state), selected, slot_bias) : 0u;
	const auto EmitGroup = [&](uint32_t index) {
		const auto& group = groups[index];
		return emit(group.resource, group.count == 1u ? 0u : slot, 0u);
	};
	return groups.size() == 1u
	           ? EmitGroup(0u)
	           : EmitIndexSwitch(state, group_index, static_cast<uint32_t>(groups.size()),
	                             result_type, EmitGroup);
}

template <typename Emit>
uint32_t EmitImageViewResult(ValueEmitContext& ctx, const IR::Inst& inst, const Emit& emit,
                             uint32_t key_override, uint32_t view) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	const auto& image = state.program.info.images[view];
	const bool gather = inst.GetOpcode() == IR::ValueOpcode::ImageGatherRaw;
	const bool dref = HasFlag(mem, Decoder::ImageSampleFlagCompare);
	const bool scalar = dref && !gather;
	const bool mixed = std::ranges::any_of(image.indirect_resources, [&](uint32_t resource) {
		return state.program.info.images[resource].numeric_class != image.numeric_class;
	});
	const auto native_type = [&](uint32_t resource) {
		return scalar ? TypeF32(state) : ImageVectorType(
		    state, dref ? Prospero::TextureNumericClass::Float
		                : state.program.info.images[resource].numeric_class, 4);
	};
	const auto result_bits = [&](uint32_t resource, uint32_t value) {
		auto candidate_mem = mem;
		candidate_mem.resource = resource;
		if (!scalar) {
			value = gather ? UnpackImageGather(ctx, candidate_mem, value)
			               : UnpackImageTexel(ctx, candidate_mem, value,
			                                  inst.GetOpcode() == IR::ValueOpcode::ImageRead);
		}
		return ResultVector(ctx, value,
		                    dref ? Prospero::TextureNumericClass::Float
		                         : state.program.info.images[resource].numeric_class,
		                    scalar, candidate_mem, gather);
	};
	const auto value = EmitImageAccess(
	    ctx, inst, mixed ? TypeU32Vector(state, 4) : native_type(view),
	    [&](uint32_t resource, uint32_t array_index, uint32_t cube_flag) {
		    const auto native = emit(resource, array_index, native_type(resource), cube_flag);
		    return mixed ? result_bits(resource, native) : native;
	    },
	    key_override, view);
	return mixed ? value : result_bits(view, value);
}

uint32_t SelectImageVector(EmitterState& state, uint32_t components, uint32_t type, uint32_t condition,
                           uint32_t yes, uint32_t no) {
	const auto mask = state.builder.AllocateId();
	const std::array lanes {condition, condition, condition, condition};
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeBoolVector(state, components), mask,
	                          std::span(lanes).first(components));
	return Select(state, type, mask, yes, no);
}

template <typename Emit>
uint32_t EmitImageResult(ValueEmitContext& ctx, const IR::Inst& inst, const Emit& emit,
                         uint32_t key_override = 0u) {
	auto&       state    = ctx.state;
	const auto& mem      = ctx.Memory(inst);
	const auto  view     = mem.resource;
	const auto  raw_view = state.program.info.images[view].paired_view;
	if (raw_view == IR::ImageResource::NoIndirectImage) {
		return EmitImageViewResult(ctx, inst, emit, key_override, view);
	}
	const auto& raw = state.program.info.images[raw_view];
	if (!raw.skip_degamma && !raw.heap && raw.table_capacity == 0u &&
	    std::ranges::none_of(raw.indirect_resources, [&](uint32_t child) {
		    return state.program.info.images[child].skip_degamma;
	    })) {
		return EmitImageViewResult(ctx, inst, emit, key_override, view);
	}
	const auto* handle = inst.Arg(1).ResolveInstruction();
	const auto  skip   = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state),
	                            ctx.Def(handle->Arg(0)), ConstantU32(state, 0x80000000u));
	const bool  queries_lod =
	    state.mip_stats_variable != 0 && state.mip_stats_records && HasFlag(mem, Decoder::ImageSampleFlagDerivative);
	const bool  implicit_lod =
	    state.program.stage == ShaderType::Pixel && inst.GetOpcode() == IR::ValueOpcode::ImageSampleRaw &&
	    !HasFlag(mem, Decoder::ImageSampleFlagLevelZero) && !HasFlag(mem, Decoder::ImageSampleFlagLod) &&
	    (!HasFlag(mem, Decoder::ImageSampleFlagDerivative) || queries_lod);
	if (!implicit_lod) {
		return EmitValueIfElse(
		    state, skip, TypeU32Vector(state, 4),
		    [&] { return EmitImageViewResult(ctx, inst, emit, key_override, raw_view); },
		    [&] { return EmitImageViewResult(ctx, inst, emit, key_override, view); });
	}
	const auto decoded = EmitImageViewResult(ctx, inst, emit, key_override, view);
	const auto encoded = EmitImageViewResult(ctx, inst, emit, key_override, raw_view);
	return SelectImageVector(state, 4u, TypeU32Vector(state, 4), skip, encoded, decoded);
}

uint32_t SamplerArrayIndex(EmitterState& state, uint32_t ordinal,
                           const std::vector<uint32_t>& candidates) {
	const auto count = static_cast<uint32_t>(candidates.size());
	const auto gap = std::adjacent_find(candidates.begin() + 1, candidates.end(),
	    [](uint32_t lhs, uint32_t rhs) { return rhs != lhs + 1u; });
	if (count == 1u || gap != candidates.end()) {
		return EmitIndexSwitch(state, ordinal, count, TypeU32(state),
		                       [&](uint32_t item) { return ConstantU32(state, candidates[item]); });
	}
	const auto offset = Binary(state, spv::OpISub, TypeU32(state), ordinal, ConstantU32(state, 1u));
	const auto in_table = Binary(state, spv::OpULessThan, TypeBool(state), offset,
	                             ConstantU32(state, count - 1u));
	const auto index = Binary(state, spv::OpIAdd, TypeU32(state), offset,
	                          ConstantU32(state, candidates[1]));
	return Select(state, TypeU32(state), in_table, index, ConstantU32(state, candidates[0]));
}

struct ImageSampler {
	uint32_t id = 0;
	bool dynamic = false;
	uint32_t texel_coords = 0;
};

uint32_t RuntimeSamplerOrdinal(ValueEmitContext& ctx, const IR::Inst& handle, const IR::SamplerResource& sampler,
                               uint32_t& texel_coords) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto field = [&](uint32_t word, uint32_t offset, uint32_t mask) {
		const auto shifted = offset == 0u ? word : Binary(state, spv::OpShiftRightLogical, u32, word,
		                                                  ConstantU32(state, offset));
		return Binary(state, spv::OpBitwiseAnd, u32, shifted, ConstantU32(state, mask));
	};
	const auto address_class = [&](uint32_t clamp) {
		const auto shift = Binary(state, spv::OpShiftLeftLogical, u32, clamp, ConstantU32(state, 1u));
		return Binary(state, spv::OpBitwiseAnd, u32,
		              Binary(state, spv::OpShiftRightLogical, u32,
		                     ConstantU32(state, IR::SamplerResource::RuntimeAddressClassTable), shift),
		              ConstantU32(state, 3u));
	};
	const auto mul_add = [&](uint32_t value, uint32_t factor, uint32_t addend) {
		return Binary(state, spv::OpIAdd, u32, Binary(state, spv::OpIMul, u32, value, ConstantU32(state, factor)),
		              addend);
	};
	const auto w0         = ctx.Def(handle.Arg(0));
	const auto w2         = ctx.Def(handle.Arg(2));
	const auto address_x  = address_class(field(w0, 0u, 7u));
	const auto mag        = field(w2, 20u, 3u);
	const auto min        = field(w2, 22u, 3u);
	const auto filters    = Binary(state, spv::OpBitwiseOr, u32, mag, min);
	const auto linear     = Binary(state, spv::OpBitwiseAnd, u32, filters, ConstantU32(state, 1u));
	const auto address_y = address_class(field(w0, 3u, 7u));
	const auto address = mul_add(address_x, IR::SamplerResource::RuntimeAddressClasses, address_y);
	const auto raw_mip = field(w2, 26u, 3u);
	const auto mip = Select(state, u32, Binary(state, spv::OpULessThan, TypeBool(state), raw_mip,
	                                          ConstantU32(state, IR::SamplerResource::RuntimeMipClasses)),
	                        raw_mip, ConstantU32(state, IR::SamplerResource::RuntimeMipClasses - 1u));
	if (sampler.depth_compare) {
		const auto function = mul_add(field(w0, 12u, 7u), 2u, linear);
		return mul_add(mul_add(function, IR::SamplerResource::RuntimeAddressClasses *
		                                IR::SamplerResource::RuntimeAddressClasses, address),
		               IR::SamplerResource::RuntimeMipClasses, mip);
	}
	texel_coords = Binary(state, spv::OpINotEqual, TypeBool(state), field(w0, 15u, 1u), ConstantU32(state, 0u));
	if (sampler.integer_border) {
		const auto enabled = Select(state, u32, Binary(state, spv::OpINotEqual, TypeBool(state), mip,
		                                               ConstantU32(state, 0u)), ConstantU32(state, 1u), mip);
		return Select(state, u32, texel_coords, ConstantU32(state, IR::SamplerResource::RuntimeClampEdgeXY * 2u),
		              mul_add(address, 2u, enabled));
	}
	const auto aniso     = Binary(state, spv::OpINotEqual, TypeBool(state),
	                              Binary(state, spv::OpBitwiseAnd, u32, filters, ConstantU32(state, 2u)),
	                              ConstantU32(state, 0u));
	const auto blend     = Binary(state, spv::OpBitwiseOr, u32,
	                              Binary(state, spv::OpShiftLeftLogical, u32,
	                                     Binary(state, spv::OpBitwiseAnd, u32, mag, ConstantU32(state, 1u)),
	                                     ConstantU32(state, 1u)),
	                              Binary(state, spv::OpBitwiseAnd, u32, min, ConstantU32(state, 1u)));
	const auto filter    = Select(state, u32, aniso, ConstantU32(state, 4u), blend);
	const auto plain = mul_add(mul_add(address, IR::SamplerResource::RuntimeFilterClasses, filter),
	                           IR::SamplerResource::RuntimeMipClasses, mip);
	constexpr auto edge = IR::SamplerResource::RuntimeClampEdgeXY * IR::SamplerResource::RuntimeFilterClasses;
	const auto unnormalized_key = Select(state, u32, Binary(state, spv::OpINotEqual, TypeBool(state),
	                                                       field(w2, 20u, 1u), ConstantU32(state, 0u)),
	                                     ConstantU32(state, (edge + 3u) * IR::SamplerResource::RuntimeMipClasses),
	                                     ConstantU32(state, edge * IR::SamplerResource::RuntimeMipClasses));
	return Select(state, u32, texel_coords, unnormalized_key, plain);
}

std::array<ImageSampler, 2> LoadImageSamplers(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	const auto& samplers = state.program.info.samplers;
	const auto& root = samplers.at(mem.sampler);
	std::array<ImageSampler, 2> result {};
	const auto load = [&](const IR::ImageResource& image) {
		const bool integer = image.numeric_class != Prospero::TextureNumericClass::Float;
		auto& sampler = result[integer];
		if (sampler.id != 0u) return;
		uint32_t index = mem.sampler;
		if (root.integer_border != integer) {
			const auto found = std::ranges::find_if(samplers, [&](const auto& candidate) {
				return candidate.snapshot_index == root.snapshot_index &&
				       candidate.integer_border == integer &&
				       candidate.depth_compare == root.depth_compare;
			});
			if (found == samplers.end()) ctx.Fail(inst, "has no typed sampler variant");
			index = static_cast<uint32_t>(found - samplers.begin());
		}
		uint32_t array_index = 0;
		const auto& candidates = samplers[index].indirect_resources;
		if (!candidates.empty()) {
			const auto* handle = inst.Arg(1).ResolveInstruction();
			if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetSamplerResource)
				ctx.Fail(inst, "has invalid finite sampler key provenance");
			auto selected = samplers[index].runtime_descriptor
			                    ? RuntimeSamplerOrdinal(ctx, *handle, samplers[index], sampler.texel_coords)
			                    : ctx.Def(handle->Arg(0));
			if (!samplers[index].runtime_descriptor &&
			    samplers[index].indirect_root != IR::SamplerResource::NoIndirectSampler)
				selected = IsRecordTableSource(state, samplers[index].source)
				    ? EmitRecordTableIndex(state, selected, ctx.Def(handle->Arg(1)),
				                           samplers[index].indirect_mapping_offset,
				                           samplers[index].indirect_search_iterations)
				    : EmitIndirectResourceIndex(state, selected,
				          samplers[index].indirect_mapping_offset,
				          samplers[index].indirect_search_iterations, 0u);
			array_index = SamplerArrayIndex(state, selected, candidates);
		}
		sampler.id = LoadSamplerDescriptor(state, index, array_index);
		sampler.dynamic = array_index != 0u;
	};
	const auto& image = state.program.info.images[mem.resource];
	load(image);
	for (const auto candidate: image.indirect_resources) load(state.program.info.images[candidate]);
	return result;
}

uint32_t SampleCoordinates(EmitterState& state, const ImageSampler& sampler, uint32_t resource,
                           uint32_t array_index, uint32_t coords, bool spatial_only = false) {
	if (sampler.texel_coords == 0u) return coords;
	const auto  dimension = state.program.info.images[resource].dimension;
	const auto& info      = ImageDimensionInfoFor(dimension);
	const auto  count     = (spatial_only ? info.spatial_components : info.coordinate_components) + info.one_dimensional;
	const auto  type      = TypeF32Vector(state, count);
	state.builder.RequireCapability(spv::CapabilityImageQuery);
	return EmitValueOrDefaultIfCondition(state, sampler.texel_coords, type, coords, [&] {
		const auto size_type = ImageViewSizeType(state, dimension);
		const auto size      = EmitSubgroupUniformImageQuery(
		    state, resource, 0u, array_index, size_type, [&](uint32_t image) {
			    const auto queried = state.builder.AllocateId();
			    state.builder.AddFunction(spv::OpImageQuerySizeLod, size_type, queried, image,
			                              ConstantU32(state, 0u));
			    return queried;
		    });
		std::array<uint32_t, 3> scale;
		for (uint32_t i = 0; i < count; ++i) {
			scale[i] = ConstantF32Value(state, 1.0f);
			if (i >= info.spatial_components) continue;
			const auto extent = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), extent, size, i);
			scale[i] =
			    Unary(state, spv::OpConvertUToF, TypeF32(state), EmitUMax32(state, extent, ConstantU32(state, 1u)));
		}
		const auto divisor = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, type, divisor, std::span(scale).first(count));
		return Binary(state, spv::OpFDiv, type, coords, divisor);
	});
}

constexpr uint32_t MipStatsEntries       = 257;
constexpr uint32_t MipStatsNoCounterFlag = 0x8000u;

uint32_t MipStatsElement(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.mip_stats_variable, ConstantU32(state, 0), index);
	return pointer;
}

struct MipStatsSample {
	uint32_t finest  = 0;
	uint32_t counted = 0;
};

MipStatsSample EmitMipStatsSample(EmitterState& state, uint32_t field, uint32_t lod) {
	const auto base_level = Binary(
	    state, spv::OpBitwiseAnd, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), field, ConstantU32(state, 8)),
	    ConstantU32(state, 0xfu));
	const auto absolute = Binary(state, spv::OpFAdd, TypeF32(state), lod,
	                             Unary(state, spv::OpConvertUToF, TypeF32(state), base_level));
	const auto clamped  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), clamped, GlslStd450(state),
	                          GLSLstd450FClamp, absolute, ConstantF32Value(state, 0.0f),
	                          ConstantF32Value(state, 14.0f));
	const auto floored = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), floored, GlslStd450(state),
	                          GLSLstd450Floor, clamped);
	const auto level = Unary(state, spv::OpConvertFToU, TypeU32(state), floored);
	MipStatsSample sample;
	sample.finest = level;
	const auto threshold_fixed = Binary(
	    state, spv::OpBitwiseAnd, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), field, ConstantU32(state, 16)),
	    ConstantU32(state, 0xfffu));
	const auto threshold =
	    Binary(state, spv::OpFMul, TypeF32(state),
	           Unary(state, spv::OpConvertUToF, TypeF32(state), threshold_fixed),
	           ConstantF32Value(state, 1.0f / 256.0f));
	const auto below = Binary(state, spv::OpFOrdLessThan, TypeBool(state), clamped, threshold);
	sample.counted =
	    Select(state, TypeU32(state), below, ConstantU32(state, 1), ConstantU32(state, 0));
	return sample;
}

void EmitMipStatsRecord(EmitterState& state, uint32_t field, uint32_t lod) {
	const auto counter =
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), field, ConstantU32(state, 0xffu));
	const auto sample         = EmitMipStatsSample(state, field, lod);
	const auto finest_pointer = MipStatsElement(state, counter);
	const auto current        = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), current, finest_pointer);
	const auto lower = Binary(state, spv::OpULessThan, TypeBool(state), sample.finest, current);
	EmitIfCondition(state, lower, [&]() {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicUMin, TypeU32(state), result, finest_pointer,
		                          ConstantU32(state, spv::ScopeDevice),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone), sample.finest);
	});
	const auto any =
	    Binary(state, spv::OpINotEqual, TypeBool(state), sample.counted, ConstantU32(state, 0));
	EmitIfCondition(state, any, [&]() {
		const auto count_index = Binary(state, spv::OpIAdd, TypeU32(state), counter,
		                                ConstantU32(state, MipStatsEntries));
		const auto result      = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicIAdd, TypeU32(state), result,
		                          MipStatsElement(state, count_index),
		                          ConstantU32(state, spv::ScopeDevice),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone),
		                          ConstantU32(state, 1));
	});
}

uint32_t NarrowImageAtomicValue(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t old) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	const auto sext  = [&](uint32_t word) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitFieldSExtract, u32, result, word, ConstantU32(state, 0u), ConstantU32(state, 8u));
		return result;
	};
	const auto ext = [&](uint32_t instruction) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, u32, result, GlslStd450(state), instruction, sext(old), sext(value));
		return result;
	};
	switch (inst.GetOpcode()) {
		case IR::ValueOpcode::ImageAtomicIAdd32: return Binary(state, spv::OpIAdd, u32, old, value);
		case IR::ValueOpcode::ImageAtomicSMin32: return ext(GLSLstd450SMin);
		case IR::ValueOpcode::ImageAtomicSMax32: return ext(GLSLstd450SMax);
		default: break;
	}
	ctx.Fail(inst, "has no 8-bit image atomic emitter");
	return old;
}

uint32_t EmitNarrowImageAtomic(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t pointer) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto low   = [&](uint32_t value) { return Binary(state, spv::OpBitwiseAnd, u32, value, ConstantU32(state, 0xffu)); };
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	const auto scope = ConstantU32(state, spv::ScopeDevice);
	const auto none  = ConstantU32(state, spv::MemorySemanticsMaskNone);
	const auto native = [&](spv::Op opcode, uint32_t operand) {
		const auto old = state.builder.AllocateId();
		state.builder.AddFunction(opcode, u32, old, pointer, scope, none, operand);
		return old;
	};
	switch (inst.GetOpcode()) {
		case IR::ValueOpcode::ImageAtomicOr32: return native(spv::OpAtomicOr, low(value));
		case IR::ValueOpcode::ImageAtomicAnd32: return native(spv::OpAtomicAnd, low(value));
		case IR::ValueOpcode::ImageAtomicXor32: return native(spv::OpAtomicXor, low(value));
		case IR::ValueOpcode::ImageAtomicUMin32: return native(spv::OpAtomicUMin, low(value));
		case IR::ValueOpcode::ImageAtomicUMax32: return native(spv::OpAtomicUMax, low(value));
		case IR::ValueOpcode::ImageAtomicSwap32: return native(spv::OpAtomicExchange, low(value));
		case IR::ValueOpcode::ImageAtomicCompareSwap32: {
			const auto old = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAtomicCompareExchange, u32, old, pointer, scope, none, none,
			                          low(ctx.Arg(inst, inst.NumArgs() - 3)), low(value));
			return old;
		}
		case IR::ValueOpcode::ImageAtomicIAdd32:
		case IR::ValueOpcode::ImageAtomicSMin32:
		case IR::ValueOpcode::ImageAtomicSMax32:
			return AtomicUpdate(state, pointer, IR::ResourceKind::Image,
			                    [&](uint32_t old) { return low(NarrowImageAtomicValue(ctx, inst, old)); });
		default: break;
	}
	ctx.Fail(inst, "has no 8-bit image atomic emitter");
	return 0;
}

	std::optional<EmitterState::ImageHeapHelperKey> ImageHeapHelperKeyFor(
	    const EmitterState& state, const IR::Inst& inst) {
		if (state.flattened_srt_variable == 0) return std::nullopt;
		const auto op = inst.GetOpcode();
		if (op != IR::ValueOpcode::ImageRead && op != IR::ValueOpcode::ImageSampleRaw) return std::nullopt;
		const auto& mem = state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
		const auto& image = state.program.info.images.at(mem.resource);
		if (image.table_capacity != 0u || !image.heap || image.indirect_root != mem.resource ||
		    image.indirect_resources.size() < 3u) {
			return std::nullopt;
		}
		if (image.paired_view != IR::ImageResource::NoIndirectImage) return std::nullopt;
		const auto kinds = static_cast<uint32_t>(image.indirect_resources.size()) - 1u;
		const bool paired_cube = PairedCubeHeap(state, image, kinds);
		if (paired_cube && kinds / 2u < 2u) return std::nullopt;
		const auto& first = state.program.info.images[image.indirect_resources[1u]];
		if (ImageDimensionInfoFor(first.dimension).multisampled != 0u) return std::nullopt;
		if (image.conversion_format != Prospero::BufferFormat::kInvalid || image.skip_degamma ||
		    image.srgb_decode != Prospero::BufferFormat::kInvalid) {
			return std::nullopt;
		}
		for (uint32_t i = 1u; i < image.indirect_resources.size(); ++i) {
			const auto& cand = state.program.info.images[image.indirect_resources[i]];
			if (cand.conversion_format != Prospero::BufferFormat::kInvalid || cand.skip_degamma ||
			    cand.srgb_decode != Prospero::BufferFormat::kInvalid ||
			    cand.shader_swizzle != image.shader_swizzle ||
			    cand.dimension != first.dimension || (!paired_cube && cand.cube != first.cube)) {
				return std::nullopt;
			}
		}
		if (op == IR::ValueOpcode::ImageRead) {
			return EmitterState::ImageHeapHelperKey {
			    .root_resource   = mem.resource,
			    .is_sample       = false,
			    .dmask           = mem.dmask,
			    .data_dwords     = mem.data_dwords,
			    .data_bits       = mem.data_bits,
			    .component_count = mem.component_count,
			};
		}
		const bool dref = HasFlag(mem, Decoder::ImageSampleFlagCompare);
		const bool explicit_lod = HasFlag(mem, Decoder::ImageSampleFlagDerivative) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLod) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLevelZero) ||
		                          state.program.stage != ShaderType::Pixel;
		const auto layout = Layout(mem);
		if (dref || !explicit_lod || HasFlag(mem, Decoder::ImageSampleFlagDerivative) ||
		    layout.offset != NoImageComponent || layout.clamp != NoImageComponent ||
		    (state.mip_stats_variable != 0 && state.mip_stats_records)) {
			return std::nullopt;
		}
		const auto& samplers = state.program.info.samplers;
		const auto& root = samplers.at(mem.sampler);
		uint32_t sampler_indices[2] = {mem.sampler, mem.sampler};
		bool     uses_sampler[2]    = {false, false};
		for (uint32_t i = 1u; i < image.indirect_resources.size(); ++i) {
			const bool integer = state.program.info.images[image.indirect_resources[i]].numeric_class !=
			                     Prospero::TextureNumericClass::Float;
			uses_sampler[integer] = true;
			if (root.integer_border != integer) {
				const auto found = std::ranges::find_if(samplers, [&](const auto& candidate) {
					return candidate.snapshot_index == root.snapshot_index &&
					       candidate.integer_border == integer &&
					       candidate.depth_compare == root.depth_compare;
				});
				if (found == samplers.end()) return std::nullopt;
				sampler_indices[integer] = static_cast<uint32_t>(found - samplers.begin());
			}
			if (!samplers[sampler_indices[integer]].indirect_resources.empty() ||
			    samplers[sampler_indices[integer]].runtime_descriptor) {
				return std::nullopt;
			}
		}
		const uint32_t sampler_float = uses_sampler[0] ? sampler_indices[0] : sampler_indices[1];
		const uint32_t sampler_int   = uses_sampler[1] ? sampler_indices[1] : sampler_indices[0];
		return EmitterState::ImageHeapHelperKey {
		    .root_resource   = mem.resource,
		    .is_sample       = true,
		    .sampler_dynamic = false,
		    .sampler_float   = sampler_float,
		    .sampler_int     = sampler_int,
		    .dmask           = mem.dmask,
		    .data_dwords     = mem.data_dwords,
		    .data_bits       = mem.data_bits,
		    .component_count = mem.component_count,
		};
	}

	}

	void DefineImageHeapFunctions(ValueEmitContext& ctx) {
		auto& state = ctx.state;
		std::map<EmitterState::ImageHeapHelperKey, uint32_t> counts;
		for (const auto* block: state.program.blocks) {
			for (const auto& inst: *block) {
				if (const auto key = ImageHeapHelperKeyFor(state, inst)) {
					++counts[*key];
				}
			}
		}
		const auto u32 = TypeU32(state);
		const auto f32 = TypeF32(state);
		const auto u4  = TypeU32Vector(state, 4);
		for (const auto& [key, count]: counts) {
			if (count < 2u) continue;
			const auto& image = state.program.info.images[key.root_resource];
			const auto kinds = static_cast<uint32_t>(image.indirect_resources.size()) - 1u;
			const bool paired_cube = PairedCubeHeap(state, image, kinds);
			const auto& first = state.program.info.images[image.indirect_resources[1u]];
			const auto& dim_info = ImageDimensionInfoFor(first.dimension);
			const uint32_t coord_count = dim_info.coordinate_components + dim_info.one_dimensional;
			const uint32_t coord_type = key.is_sample ? TypeF32Vector(state, coord_count) : TypeU32Vector(state, coord_count);
			const uint32_t lod_type = key.is_sample ? f32 : u32;
			const auto function = state.builder.AllocateId();
			state.image_heap_helpers.emplace(key, function);
			const auto signature = state.builder.Type(spv::OpTypeFunction, u4, u32, coord_type, lod_type);
			const auto control = spv::FunctionControlMaskNone;
			state.builder.AddName(function, key.is_sample ? "sample_image_heap" : "fetch_image_heap");
			state.builder.AddFunction(spv::OpFunction, u4, function, control, signature);
			const auto entry = state.builder.AllocateId();
			const auto coord_arg = state.builder.AllocateId();
			const auto lod_arg = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionParameter, u32, entry);
			state.builder.AddFunction(spv::OpFunctionParameter, coord_type, coord_arg);
			state.builder.AddFunction(spv::OpFunctionParameter, lod_type, lod_arg);
			EmitLabel(state, state.builder.AllocateId());
			const auto element = Binary(state, spv::OpBitwiseAnd, u32, entry,
			                            ConstantU32(state, (1u << IR::ImageHeapKindShift) - 1u));
			const auto kind_index = Binary(state, spv::OpShiftRightLogical, u32, entry,
			                               ConstantU32(state, IR::ImageHeapKindShift));
			IR::MemoryInfo base_mem {};
			base_mem.resource        = key.root_resource;
			base_mem.dmask           = key.dmask;
			base_mem.data_dwords     = key.data_dwords;
			base_mem.data_bits       = key.data_bits;
			base_mem.component_count = key.component_count;
			const auto emit_arm = [&](uint32_t resource, uint32_t coord_val, uint32_t sampler_float_id, uint32_t sampler_int_id) {
				const auto& cand = state.program.info.images[resource];
				const auto native_type = ImageVectorType(state, cand.numeric_class, 4);
				const auto res_id = state.builder.AllocateId();
				if (key.is_sample) {
					const auto sampler_id = cand.numeric_class != Prospero::TextureNumericClass::Float
					                            ? sampler_int_id : sampler_float_id;
					const auto sampled = MakeSampledImage(state, resource, sampler_id, 0u, element, false);
					state.builder.AddFunction(spv::OpImageSampleExplicitLod, native_type, res_id, sampled,
					                          coord_val, spv::ImageOperandsLodMask, lod_arg);
				} else {
					const auto descriptor = LoadImageDescriptor(state, resource, 0u, element);
					state.builder.AddFunction(spv::OpImageFetch, native_type, res_id, descriptor,
					                          coord_val, spv::ImageOperandsLodMask, lod_arg);
				}
				auto cand_mem = base_mem;
				cand_mem.resource = resource;
				const auto unpacked = UnpackImageTexel(ctx, cand_mem, res_id, !key.is_sample);
				return ResultVector(ctx, unpacked, cand.numeric_class, false, cand_mem);
			};
			uint32_t result = 0;
			if (paired_cube) {
				uint32_t sample_coord = coord_arg;
				if (key.is_sample) {
					const auto cube_flag = Binary(state, spv::OpINotEqual, TypeBool(state),
					                              Binary(state, spv::OpBitwiseAnd, u32, kind_index, ConstantU32(state, 1u)),
					                              ConstantU32(state, 0u));
					uint32_t c[3] {};
					for (uint32_t i = 0; i < coord_count; ++i) {
						c[i] = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeExtract, f32, c[i], coord_arg, i);
					}
					c[0] = Select(state, f32, cube_flag, CubeAxis(state, c[0]), c[0]);
					c[1] = Select(state, f32, cube_flag, CubeAxis(state, c[1]), c[1]);
					if (coord_count == 3u) c[2] = Select(state, f32, cube_flag, CubeLayer(state, c[2]), c[2]);
					sample_coord = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeConstruct, coord_type, sample_coord,
					                          std::span(c).first(coord_count));
				}
				const auto sampler_float_id = key.is_sample ? LoadSamplerDescriptor(state, key.sampler_float, 0u) : 0u;
				const auto sampler_int_id = key.is_sample
				    ? (key.sampler_int == key.sampler_float ? sampler_float_id : LoadSamplerDescriptor(state, key.sampler_int, 0u))
				    : 0u;
				result = EmitIndexSwitch(
				    state, Binary(state, spv::OpShiftRightLogical, u32, kind_index, ConstantU32(state, 1u)),
				    kinds / 2u, u4, [&](uint32_t pair) {
					    return emit_arm(image.indirect_resources[pair * 2u + 1u], sample_coord, sampler_float_id, sampler_int_id);
				    });
			} else {
				const auto sampler_float_id = key.is_sample ? LoadSamplerDescriptor(state, key.sampler_float, 0u) : 0u;
				const auto sampler_int_id = key.is_sample
				    ? (key.sampler_int == key.sampler_float ? sampler_float_id : LoadSamplerDescriptor(state, key.sampler_int, 0u))
				    : 0u;
				result = EmitIndexSwitch(state, kind_index, kinds, u4, [&](uint32_t kind) {
					return emit_arm(image.indirect_resources[kind + 1u], coord_arg, sampler_float_id, sampler_int_id);
				});
			}
			state.builder.AddFunction(spv::OpReturnValue, result);
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}

void EmitImage(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto op         = inst.GetOpcode();
	const auto image_info = IR::ImageOpcodeInfoOf(op);
	auto&       state     = ctx.state;
	const auto& mem       = ctx.Memory(inst);
	const auto  image_arg = inst.Arg(0);
	ctx.ResourceIndex(image_arg, IR::ValueOpcode::GetImageResource);
	const auto& image   = state.program.info.images.at(mem.resource);
	const auto* address = ctx.ImageAddress(inst.Arg(image_info.needs_sampler ? 2 : 1));
	if (op == IR::ValueOpcode::ImageQueryDimensions) {
		state.builder.RequireCapability(spv::CapabilityImageQuery);
		ctx.Define(inst, EmitImageAccess(ctx, inst, TypeU32Vector(state, 4),
		    [&](uint32_t resource, uint32_t array_index, uint32_t) {
			    return QueryDimensions(ctx, mem, *address, resource, array_index);
		    }));
		return;
	}
	if (image_info.needs_sampler &&
	    image.conversion_format == Prospero::BufferFormat::k11_11_10UNorm) {
		if (op != IR::ValueOpcode::ImageSampleRaw ||
		    image.dimension != ImageDimension::Dim2D ||
		    mem.image_dimension != ImageDimension::Dim2D || mem.data_bits != 32u ||
		    mem.image_sample_flags != Decoder::ImageSampleFlagLevelZero ||
		    image.indirect_root != IR::ImageResource::NoIndirectImage || image.table_capacity != 0u ||
		    !state.program.info.samplers.at(mem.sampler).indirect_resources.empty()) {
			ctx.Fail(inst, "packed UNorm sampling requires a direct 2D sample_lz");
			return;
		}
		const auto coord = CoordF32(ctx, mem, *address, Layout(mem).coord, 2u);
		ctx.Define(inst, ResultVector(ctx, SamplePackedUnormLz(ctx, mem, coord),
		                              Prospero::TextureNumericClass::Float, false, mem));
		return;
	}
	if (op == IR::ValueOpcode::ImageQueryLod) {
		state.builder.RequireCapability(spv::CapabilityImageQuery);
		const auto samplers = LoadImageSamplers(ctx, inst);
		const auto lod = EmitImageAccess(ctx, inst, TypeF32Vector(state, 2),
		    [&](uint32_t resource, uint32_t array_index, uint32_t cube_flag) {
			    const auto& candidate = state.program.info.images[resource];
			    const auto sampler = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
			    const auto sampled_coord = SampleCoordinates(
			        state, sampler, resource, array_index,
			        CoordF32(ctx, mem, *address, 0,
			                 ImageDimensionInfoFor(candidate.dimension).spatial_components,
			                 candidate.cube, RowCenter(state, candidate.dimension), cube_flag),
			        true);
			    const auto sampled =
			        MakeSampledImage(state, resource, sampler.id, 0u, array_index, sampler.dynamic);
			    const auto query = state.builder.AllocateId();
			    state.builder.AddFunction(spv::OpImageQueryLod, TypeF32Vector(state, 2), query,
			                              sampled, sampled_coord);
			    return query;
		    });
		uint32_t values[4] = {ConstantU32(state, 0), ConstantU32(state, 0), ConstantU32(state, 0),
		                      ConstantU32(state, 0)};
		for (uint32_t index = 0; index < 2u; index++) {
			const auto component = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), component, lod,
			                          index);
			values[index] = FloatBits(ctx, component);
		}
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), result,
		                          values[0], values[1], values[2], values[3]);
		ctx.Define(inst, result);
		return;
	}
	if (op == IR::ValueOpcode::ImageRead) {
		const auto condition = ctx.Arg(inst, 2);
		ctx.Define(
		    inst,
		    EmitValueOrDefaultIfCondition(
		        state, condition, TypeU32Vector(state, 4), ConstantU32CompositeZero(state, 4),
		        [&]() {
			        if (const auto hkey = ImageHeapHelperKeyFor(state, inst)) {
				        if (const auto found = state.image_heap_helpers.find(*hkey);
				            found != state.image_heap_helpers.end()) {
					        bool marked = true;
					        const auto entry = ImageHeapEntry(ctx, inst, image, 0u, marked);
					        if (marked) EmitHeapRead(state, entry);
					        const auto& first = state.program.info.images[image.indirect_resources[1u]];
					        const auto coord = CoordU32(ctx, mem, *address, first.dimension);
					        const auto lod = LodU32(ctx, mem, *address, mem.image_dimension);
					        const auto res = state.builder.AllocateId();
					        state.builder.AddFunction(spv::OpFunctionCall, TypeU32Vector(state, 4), res,
					                                  found->second, entry, coord, lod);
					        return res;
				        }
			        }
			        const bool same_dim = image.indirect_root == mem.resource &&
			                              image.indirect_resources.size() > 1u &&
			                              image.paired_view == IR::ImageResource::NoIndirectImage &&
			                              std::ranges::all_of(image.indirect_resources, [&](uint32_t r) {
				        return state.program.info.images[r].dimension == image.dimension;
			        });
			        const auto hoisted_dim = image.dimension;
			        const auto& hoisted_info = ImageDimensionInfoFor(hoisted_dim);
			        const uint32_t hoisted_coord = same_dim ? CoordU32(ctx, mem, *address, hoisted_dim) : 0u;
			        const uint32_t hoisted_lod = same_dim && hoisted_info.multisampled == 0u
			            ? LodU32(ctx, mem, *address, mem.image_dimension) : 0u;
			        const uint32_t hoisted_sample = same_dim && hoisted_info.multisampled != 0u
			            ? AddressU32(ctx, mem, *address, hoisted_info.coordinate_components) : 0u;
			        return EmitImageResult(
			            ctx, inst, [&](uint32_t resource, uint32_t array_index, uint32_t result_type, uint32_t) {
				        const auto& candidate = state.program.info.images[resource];
				        const auto dimension = candidate.dimension;
				        const auto& dimension_info = ImageDimensionInfoFor(dimension);
				        const auto descriptor = LoadImageDescriptor(state, resource, 0u, array_index);
				        const auto fetched = state.builder.AllocateId();
				        const auto coord = same_dim ? hoisted_coord : CoordU32(ctx, mem, *address, dimension);
				        if (dimension_info.multisampled != 0u) {
					        state.builder.AddFunction(
					            spv::OpImageFetch, result_type, fetched,
					            descriptor, coord, spv::ImageOperandsSampleMask,
					            same_dim ? hoisted_sample : AddressU32(ctx, mem, *address, dimension_info.coordinate_components));
				        } else {
					        state.builder.AddFunction(
					            spv::OpImageFetch, result_type, fetched,
					            descriptor, coord, spv::ImageOperandsLodMask,
					            same_dim ? hoisted_lod : LodU32(ctx, mem, *address, mem.image_dimension));
				        }
				        return fetched;
			            });
		        }));
		return;
	}
	if (op == IR::ValueOpcode::ImageWrite) {
		EmitIfCondition(state, ctx.Arg(inst, 3), [&]() {
			EmitImageAccess(ctx, inst, 0u, [&](uint32_t resource, uint32_t array_index, uint32_t) {
				const auto& candidate = state.program.info.images[resource];
				auto selected = mem;
				selected.resource = resource;
				const auto mip_lod = candidate.mip_mode == IR::ImageMipMode::Dynamic
				    ? LodU32(ctx, mem, *address, mem.image_dimension) : 0u;
				const auto coord = CoordU32(ctx, mem, *address, candidate.dimension);
				const auto& dimension_info = ImageDimensionInfoFor(candidate.dimension);
				const auto sample = dimension_info.multisampled != 0u
				    ? AddressU32(ctx, mem, *address, dimension_info.coordinate_components) : 0u;
				auto texel = StoreTexel(ctx, selected, ctx.Arg(inst, 2),
				    candidate.numeric_class == Prospero::TextureNumericClass::Uint);
				if (IR::NarrowImageAtomic(candidate)) {
					const auto u32  = TypeU32(state);
					const auto low  = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, u32, low, texel, 0u);
					const auto zero = ConstantU32(state, 0u);
					texel           = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), texel,
					                          Binary(state, spv::OpBitwiseAnd, u32, low, ConstantU32(state, 0xffu)), zero,
					                          zero, zero);
				}
				if (MarkedProgram(state.program.shader_hash)) {
					const auto axis = [&](uint32_t index) {
						if (index >= dimension_info.coordinate_components) return ConstantU32(state, 0u);
						if (dimension_info.coordinate_components == 1u) return coord;
						const auto value = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, coord, index);
						return value;
					};
					texel = MarkerTexel(state, axis(0), axis(1),
					                    candidate.numeric_class == Prospero::TextureNumericClass::Uint
					                        ? TypeU32Vector(state, 4) : TypeF32Vector(state, 4));
				}
				EmitStorageImageWrite(state, resource, mip_lod, coord, texel, array_index, sample);
			});
		});
		return;
	}
	if (op == IR::ValueOpcode::ImageSampleRaw || op == IR::ValueOpcode::ImageGatherRaw) {
		const auto  dimension      = image.dimension;
		const auto& dimension_info = ImageDimensionInfoFor(dimension);
		const auto  layout         = Layout(mem);
		const bool  dref           = HasFlag(mem, Decoder::ImageSampleFlagCompare);
		IR::Value offset_value;
		if (layout.offset != NoImageComponent) {
			const auto value = address->Arg(layout.offset).Resolve();
			offset_value = IR::ResolveActiveU32(value, inst.Arg(inst.NumArgs() - 1u).Resolve());
			if (offset_value.IsEmpty()) offset_value = value;
		}
		const auto converted = [&state](uint32_t resource) {
			return state.program.info.images[resource].conversion_format != Prospero::BufferFormat::kInvalid;
		};
		if (dref && (converted(mem.resource) ||
		             std::ranges::any_of(state.program.info.images[mem.resource].indirect_resources, converted))) {
			ctx.Fail(inst, "uses depth comparison with a converted image");
			return;
		}
		const auto multisampled = [&state](uint32_t resource) {
			const auto dimension = state.program.info.images[resource].dimension;
			return dimension == ImageDimension::Dim2DMsaa || dimension == ImageDimension::Dim2DMsaaArray;
		};
		const auto volume = [&state](uint32_t resource) {
			return state.program.info.images[resource].dimension == ImageDimension::Dim3D;
		};
		const auto& indirect_images = state.program.info.images[mem.resource].indirect_resources;
		if (multisampled(mem.resource) || std::ranges::any_of(indirect_images, multisampled)) {
			ctx.Fail(inst, "samples a multisampled image");
			return;
		}
		if (dref && (volume(mem.resource) || std::ranges::any_of(indirect_images, volume))) {
			ctx.Fail(inst, "uses depth comparison with a 3D image");
			return;
		}
		if (op == IR::ValueOpcode::ImageGatherRaw &&
		    (volume(mem.resource) || std::ranges::any_of(indirect_images, volume))) {
			ctx.Fail(inst, "gathers from a 3D image");
			return;
		}
		if (op == IR::ValueOpcode::ImageGatherRaw) {
			uint32_t dref_value = 0;
			if (dref) {
				dref_value = layout.dref != NoImageComponent ? AddressF32(ctx, mem, *address, layout.dref) : ZeroF32(state);
			}
			const auto samplers = LoadImageSamplers(ctx, inst);
			const auto EmitGather = [&](uint32_t resource, uint32_t array_index, uint32_t result_type,
			                            uint32_t cube_flag) {
				const auto& candidate = state.program.info.images[resource];
				auto        arm_mem   = mem;
				arm_mem.resource      = resource;
				const auto component_or_dref = dref ? dref_value : ConstantU32(state, ImageGatherSource(state, arm_mem));
				const auto sampler = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
				const auto dimension = candidate.dimension;
				const auto coord = CoordF32(ctx, mem, *address, layout.coord,
				                            ImageDimensionInfoFor(dimension).coordinate_components,
				                            candidate.cube, RowCenter(state, dimension), cube_flag);
				uint32_t operand_mask = 0;
				uint32_t offset = 0;
				if (HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					operand_mask = spv::ImageOperandsConstOffsetsMask;
					offset       = HorizontalOffsets(state);
				} else if (layout.offset != NoImageComponent) {
					offset = PackedOffset(ctx, offset_value, dimension, operand_mask);
				}
				const auto EmitMip = [&](uint32_t mip) {
					const auto sampled_coord =
					    SampleCoordinates(state, sampler, resource, array_index, coord);
					const auto sampled = MakeSampledImage(state, resource, sampler.id, mip, array_index,
					                                      sampler.dynamic);
					const auto sample = state.builder.AllocateId();
					const std::array operands {operand_mask, offset};
					state.builder.AddFunction(
					    dref ? spv::OpImageDrefGather : spv::OpImageGather, result_type,
					    sample, sampled, sampled_coord, component_or_dref,
					    std::span(operands).first(operand_mask != 0u ? 2u : 0u));
					return sample;
				};
				const auto gathered =
				    candidate.mip_mode == IR::ImageMipMode::Dynamic && candidate.mip_count > 1u
				        ? EmitIndexSwitch(
				              state,
				              GatherMip(ctx, inst, mem, *address, layout, candidate.mip_count),
				              candidate.mip_count, result_type, EmitMip)
				        : EmitMip(0u);
				if (!ImageDimensionInfoFor(dimension).one_dimensional ||
				    HasFlag(mem, Decoder::ImageSampleFlagGatherHorizontal)) {
					return gathered;
				}
				const auto result = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, result_type, result, gathered,
				                          gathered, 3u, 2u, 2u, 3u);
				return result;
			};
			ctx.Define(inst, EmitImageResult(ctx, inst, EmitGather));
			return;
		}
		const bool explicit_lod = HasFlag(mem, Decoder::ImageSampleFlagDerivative) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLod) ||
		                          HasFlag(mem, Decoder::ImageSampleFlagLevelZero) ||
		                          state.program.stage != ShaderType::Pixel;
		auto       opcode       = spv::OpImageSampleImplicitLod;
		if (explicit_lod) {
			opcode = dref ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
		} else if (dref) {
			opcode = spv::OpImageSampleDrefImplicitLod;
		}
		uint32_t dref_value  = 0;
		if (dref) {
			dref_value  = ZeroF32(state);
			if (layout.dref != NoImageComponent) {
				dref_value = AddressF32(ctx, mem, *address, layout.dref);
			}
		}
		uint32_t min_lod = 0;
		if (layout.clamp != NoImageComponent) {
			min_lod = AddressF32(ctx, mem, *address, layout.clamp);
		}
		std::array<uint32_t, 5> operands {};
		size_t operand_count = 0;
		if (HasFlag(mem, Decoder::ImageSampleFlagDerivative)) {
			const auto row = dimension_info.one_dimensional ? ZeroF32(state) : 0u;
			operands[0]    = spv::ImageOperandsGradMask;
			operands[1]    = CoordF32(ctx, mem, *address, layout.grad_x,
			                          dimension_info.spatial_components, false, row);
			operands[2]    = CoordF32(ctx, mem, *address, layout.grad_y,
			                          dimension_info.spatial_components, false, row);
			operand_count  = 3;
		} else if (explicit_lod) {
			auto lod = ZeroF32(state);
			if (HasFlag(mem, Decoder::ImageSampleFlagLod) && layout.lod != NoImageComponent) {
				lod = AddressF32(ctx, mem, *address, layout.lod);
			}
			if (min_lod != 0) {
				lod     = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, lod, min_lod);
				min_lod = 0;
			}
			operands[0] = spv::ImageOperandsLodMask;
			operands[1] = lod;
			operand_count = 2;
		} else if (layout.bias != NoImageComponent) {
			operands[0] = spv::ImageOperandsBiasMask;
			operands[1] = AddressF32(ctx, mem, *address, layout.bias);
			operand_count = 2;
		}
		if (min_lod != 0 && !state.profile.shader_resource_min_lod) {
			ctx.Fail(inst, "requires shaderResourceMinLod for a shader LOD clamp");
		}
		if (layout.offset != NoImageComponent && !offset_value.IsImmediate() &&
		    !state.profile.maintenance8) {
			ctx.Fail(inst, "requires maintenance8 for a dynamic sample texel offset");
		}
		if (const auto hkey = ImageHeapHelperKeyFor(state, inst)) {
			if (const auto found = state.image_heap_helpers.find(*hkey); found != state.image_heap_helpers.end()) {
				bool marked = true;
				const auto entry = ImageHeapEntry(ctx, inst, image, 0u, marked);
				if (marked) EmitHeapRead(state, entry);
				const auto& first = state.program.info.images[image.indirect_resources[1u]];
				const auto coord = CoordF32(ctx, mem, *address, layout.coord,
				                            ImageDimensionInfoFor(first.dimension).coordinate_components,
				                            first.cube, RowCenter(state, first.dimension), 0u);
				const auto res = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFunctionCall, TypeU32Vector(state, 4), res, found->second,
				                          entry, coord, operands[1]);
				ctx.Define(inst, res);
				return;
			}
		}
		const auto samplers = LoadImageSamplers(ctx, inst);
		const bool same_sample_coord = image.indirect_root == mem.resource &&
		                               image.indirect_resources.size() > 1u &&
		                               image.paired_view == IR::ImageResource::NoIndirectImage &&
		                               !HasFlag(mem, Decoder::ImageSampleFlagDerivative) &&
		                               !(image.heap && image.indirect_resources.size() > 1u &&
		                                 PairedCubeHeap(state, image,
		                                                static_cast<uint32_t>(image.indirect_resources.size()) - 1u)) &&
		                               std::ranges::all_of(image.indirect_resources, [&](uint32_t r) {
			                               const auto& c = state.program.info.images[r];
			                               return c.dimension == image.dimension && c.cube == image.cube;
		                               });
		const uint32_t hoisted_sample_coord = same_sample_coord
		    ? CoordF32(ctx, mem, *address, layout.coord, dimension_info.coordinate_components,
		               image.cube, RowCenter(state, image.dimension), 0u)
		    : 0u;
		const auto EmitSample = [&](uint32_t resource, uint32_t array_index, uint32_t result_type,
		                            uint32_t cube_flag) {
			const auto& candidate = state.program.info.images[resource];
			const auto sampler = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
			auto sample_operands = operands;
			auto sample_operand_count = operand_count;
			if (HasFlag(mem, Decoder::ImageSampleFlagDerivative)) {
				const auto& arm_info = ImageDimensionInfoFor(candidate.dimension);
				const auto  row      = arm_info.one_dimensional ? ZeroF32(state) : 0u;
				sample_operands[1]   = CoordF32(ctx, mem, *address, layout.grad_x, arm_info.spatial_components, false, row);
				sample_operands[2]   = CoordF32(ctx, mem, *address, layout.grad_y, arm_info.spatial_components, false, row);
			}
			if (layout.offset != NoImageComponent) {
				sample_operand_count = std::max(size_t{1}, sample_operand_count);
				sample_operands[sample_operand_count++] = PackedOffset(
				    ctx, offset_value, candidate.dimension, sample_operands[0]);
			}
			if (min_lod != 0) {
				state.builder.RequireCapability(spv::CapabilityMinLod);
				sample_operand_count = std::max(size_t{1}, sample_operand_count);
				sample_operands[0] |= spv::ImageOperandsMinLodMask;
				sample_operands[sample_operand_count++] = min_lod;
			}
			const auto coord = same_sample_coord
			    ? hoisted_sample_coord
			    : CoordF32(ctx, mem, *address, layout.coord,
			               ImageDimensionInfoFor(candidate.dimension).coordinate_components,
			               candidate.cube, RowCenter(state, candidate.dimension), cube_flag);
			const auto sampled_coord =
			    SampleCoordinates(state, sampler, resource, array_index, coord);
			const auto sampled = MakeSampledImage(state, resource, sampler.id, 0u, array_index,
			                                      sampler.dynamic);
			const auto sample = state.builder.AllocateId();
			state.builder.AddFunction(opcode, result_type, sample, sampled,
			                          sampled_coord,
			                          std::span(&dref_value, dref ? 1u : 0u),
			                          std::span<const uint32_t>(sample_operands).first(sample_operand_count));
			if (state.mip_stats_variable != 0 && state.mip_stats_records && array_index == 0u &&
			    !candidate.heap && candidate.table_capacity == 0u &&
			    resource < state.program.bindings.mip_stats_count) {
				const auto field = EmitShaderDataDwordLoad(
				    state, state.program.bindings.MipStatsDword() + resource);
				const auto has_counter = Binary(
				    state, spv::OpIEqual, TypeBool(state),
				    Binary(state, spv::OpBitwiseAnd, TypeU32(state), field,
				           ConstantU32(state, MipStatsNoCounterFlag)),
				    ConstantU32(state, 0));
				EmitIfCondition(state, has_counter, [&]() {
					auto lod = ZeroF32(state);
					if (HasFlag(mem, Decoder::ImageSampleFlagLevelZero)) {
					} else if (HasFlag(mem, Decoder::ImageSampleFlagLod) &&
					           layout.lod != NoImageComponent) {
						lod = AddressF32(ctx, mem, *address, layout.lod);
					} else {
						state.builder.RequireCapability(spv::CapabilityImageQuery);
						const auto sampled_coord = SampleCoordinates(
						    state, sampler, resource, 0u,
						    CoordF32(ctx, mem, *address, layout.coord,
						             ImageDimensionInfoFor(candidate.dimension).spatial_components,
						             candidate.cube, RowCenter(state, candidate.dimension), cube_flag),
						    true);
						const auto sampled =
						    MakeSampledImage(state, resource, sampler.id, 0u, 0u, sampler.dynamic);
						const auto query = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpImageQueryLod, TypeF32Vector(state, 2), query,
						                          sampled, sampled_coord);
						lod = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), lod,
						                          query, 1u);
						if (!explicit_lod && layout.bias != NoImageComponent) {
							lod = Binary(state, spv::OpFAdd, TypeF32(state), lod,
							             AddressF32(ctx, mem, *address, layout.bias));
						}
					}
					EmitMipStatsRecord(state, field, lod);
				});
			}
			return sample;
		};
		ctx.Define(inst, EmitImageResult(ctx, inst, EmitSample));
		return;
	}
	if (image_info.access == IR::ImageAccess::Atomic) {
		const auto dimension = image.dimension;
		const auto result_type = TypeId(state, inst.GetType());
		const auto zero = image.atomic64 ? ConstantU64(state, 0) : ConstantU32(state, 0);
		const auto EmitAtomicArm = [&](uint32_t resource) {
			const auto coord = CoordU32(ctx, mem, *address, dimension);
			const bool float_atomic = op == IR::ValueOpcode::ImageAtomicFMin32 || op == IR::ValueOpcode::ImageAtomicFMax32;
			const bool narrow = IR::NarrowImageAtomic(state.program.info.images.at(resource));
			if (narrow && float_atomic) return zero;
			const auto pointer      = state.builder.AllocateId();
			const auto pointer_type = state.builder.Type(spv::OpTypePointer, spv::StorageClassImage,
			                                             image.atomic64 ? TypeU64(state) : TypeU32(state));
			state.builder.AddFunction(spv::OpImageTexelPointer, pointer_type, pointer,
			                          ImageDescriptorPointer(state, resource), coord, ConstantU32(state, 0));
			if (narrow) return EmitNarrowImageAtomic(ctx, inst, pointer);
			if (float_atomic) {
				return AtomicUpdate(state, pointer, IR::ResourceKind::Image, [&](uint32_t old) {
					return EmitFloatAtomicReplacement(state, old, ctx.Arg(inst, 2),
					                                  op == IR::ValueOpcode::ImageAtomicFMax32);
				});
			}
			return EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice, spv::MemorySemanticsMaskNone);
		};
		const bool armed = image.indirect_root == mem.resource && image.indirect_mapping_offset == IR::RuntimeImageBank &&
		                   image.indirect_resources.size() > 1u;
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		                     state, ctx.Arg(inst, inst.NumArgs() - 1), result_type, zero, [&]() {
			                     if (!armed) return EmitAtomicArm(mem.resource);
			                     const auto bank = Binary(
			                         state, spv::OpBitwiseAnd, TypeU32(state),
			                         EmitShaderDataDwordLoad(state, state.program.bindings.ImageBankDword() + mem.resource),
			                         ConstantU32(state, IR::ImageBankArmMask));
			                     return EmitIndexSwitch(state, bank, static_cast<uint32_t>(image.indirect_resources.size()),
			                                            result_type, [&](uint32_t arm) {
				                                            return EmitAtomicArm(image.indirect_resources[arm]);
			                                            });
		                     }));
		return;
	}
	ctx.Fail(inst, "has no image SPIR-V emitter");
}

bool IsImageTableSampleLod(const EmitterState& state, const IR::Inst& inst) {
	if (inst.GetOpcode() != IR::ValueOpcode::ImageSampleRaw || state.flattened_srt_variable == 0) {
		return false;
	}
	const auto& mem   = state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
	const auto& image = state.program.info.images.at(mem.resource);
	const bool table = image.table_capacity != 0u
	                       ? image.table_descriptor_base != UINT32_MAX
	                       : image.heap && image.indirect_root == mem.resource &&
	                             image.indirect_resources.size() >= 2u &&
	                             IsImageTableArraySource(state, image.source);
	return mem.image_sample_flags == Decoder::ImageSampleFlagLod && mem.data_bits == 32u && table &&
	       image.dimension == ImageDimension::Dim2D && !image.cube &&
	       image.numeric_class == Prospero::TextureNumericClass::Float &&
	       image.conversion_format == Prospero::BufferFormat::kInvalid;
}

uint32_t EmitImageTableSampleLod(ValueEmitContext& ctx, const IR::Inst& sample, uint32_t key,
                                 uint32_t u, uint32_t v, uint32_t lod) {
	auto&       state    = ctx.state;
	const auto& mem      = ctx.Memory(sample);
	const auto& image    = state.program.info.images.at(mem.resource);
	if (image.heap || state.program.info.samplers[mem.sampler].runtime_descriptor)
		return EmitImageSampleLodAtKey(ctx, sample, key, u, v, lod);
	const auto  samplers = LoadImageSamplers(ctx, sample);
	const auto& sampler  = samplers[0];
	const auto  sampled  = MakeSampledImage(state, mem.resource, sampler.id, 0u,
	                                        ImageTableSlot(state, mem.resource, key), sampler.dynamic);
	const auto  coord    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), coord, u, v);
	const auto texel = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpImageSampleExplicitLod,
	                          ImageVectorType(state, image.numeric_class, 4), texel, sampled, coord,
	                          spv::ImageOperandsLodMask, lod);
	return ResultVector(ctx, UnpackImageTexel(ctx, mem, texel), image.numeric_class, false, mem);
}

bool IsImageKeySampleLod(const EmitterState& state, const IR::Inst& inst) {
	if (inst.GetOpcode() != IR::ValueOpcode::ImageSampleRaw || state.flattened_srt_variable == 0) {
		return false;
	}
	const auto& mem   = state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
	const auto& image = state.program.info.images.at(mem.resource);
	const bool keyed = image.table_capacity != 0u
	                       ? image.table_descriptor_base != UINT32_MAX
	                       : image.indirect_root == mem.resource && image.indirect_resources.size() >= 2u &&
	                             image.indirect_mapping_offset != IR::RuntimeImageBank &&
	                             !IsRecordTableSource(state, image.source) && !IsDirectHeapImage(state, image);
	return keyed && mem.image_sample_flags == Decoder::ImageSampleFlagLod && mem.data_bits == 32u &&
	       image.dimension == ImageDimension::Dim2D && !image.cube &&
	       image.numeric_class == Prospero::TextureNumericClass::Float &&
	       image.conversion_format == Prospero::BufferFormat::kInvalid;
}

uint32_t EmitImageSampleLodAtKey(ValueEmitContext& ctx, const IR::Inst& sample, uint32_t key,
                                 uint32_t u, uint32_t v, uint32_t lod) {
	auto&      state    = ctx.state;
	const auto samplers = LoadImageSamplers(ctx, sample);
	const auto coord    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), coord, u, v);
	return EmitImageResult(
	    ctx, sample,
	    [&](uint32_t resource, uint32_t array_index, uint32_t result_type, uint32_t) {
		    const auto& candidate = state.program.info.images[resource];
		    const auto  sampler   = samplers[candidate.numeric_class != Prospero::TextureNumericClass::Float];
		    const auto  sampled_coord = SampleCoordinates(state, sampler, resource, array_index, coord);
		    const auto  sampled   = MakeSampledImage(state, resource, sampler.id, 0u, array_index, sampler.dynamic);
		    const auto  texel     = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpImageSampleExplicitLod, result_type, texel, sampled,
		                              sampled_coord, spv::ImageOperandsLodMask, lod);
		    return texel;
	    },
	    key);
}

}
