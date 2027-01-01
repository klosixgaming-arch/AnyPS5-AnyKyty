#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <tuple>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

void EmitLdsLaneSync(EmitterState& state, const IR::MemoryInfo& mem, bool is_write) {
	if (mem.kind == IR::ResourceKind::FlatLocal) {
		if (is_write) {
			state.lds_sync_state = EmitterState::LdsSyncState::Dirty;
		} else if (state.lds_sync_state == EmitterState::LdsSyncState::Clean) {
			state.lds_sync_state = EmitterState::LdsSyncState::Read;
		}
		return;
	}
	if (!state.profile.lds_lane_sync || state.program.stage != ShaderType::Compute || mem.kind != IR::ResourceKind::Lds ||
	    state.lane_count != 2 ||
	    state.lds_storage_class != spv::StorageClassWorkgroup || state.program.info.bvh_stack) {
		return;
	}
	const bool need_sync = is_write ? state.lds_sync_state != EmitterState::LdsSyncState::Clean
	                                : state.lds_sync_state == EmitterState::LdsSyncState::Dirty;
	if (need_sync) {
		const auto semantics = ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask |
		                                              spv::MemorySemanticsWorkgroupMemoryMask);
		if (state.profile.wave_barriers_only) {
			state.builder.AddFunction(spv::OpMemoryBarrier, ConstantU32(state, spv::ScopeSubgroup),
			                          semantics);
		} else {
			state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeSubgroup),
			                          ConstantU32(state, spv::ScopeWorkgroup), semantics);
		}
	}
	state.lds_sync_state = is_write ? EmitterState::LdsSyncState::Dirty : EmitterState::LdsSyncState::Read;
}

uint32_t AndCondition(EmitterState& state, uint32_t lhs, uint32_t rhs) {
	return Binary(state, spv::OpLogicalAnd, TypeBool(state), lhs, rhs);
}

uint32_t EmitDsMaskedLaneRead(EmitterState& state, uint32_t source, uint32_t target,
                              uint32_t exec) {
	if (state.lane_count == 2) {
		target = Binary(state, spv::OpBitwiseAnd, TypeU32(state), target, ConstantU32(state, 31));
	}
	const auto shuffled = EmitSubgroupShuffle(state, TypeU32(state), source, target);
	const auto source_exec = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeBool(state), source_exec,
	                          ConstantU32(state, spv::ScopeSubgroup), exec, target);
	const auto source_active =
	    AndCondition(state, source_exec, EmitSubgroupLaneActiveBool(state, target));
	return Select(state, TypeU32(state), source_active, shuffled, ConstantU32(state, 0));
}

struct BufferAddress {
	uint32_t offset;
	uint32_t byte;
};

BufferAddress CalculateBufferAddress(EmitterState& state, uint32_t index, uint32_t offset,
                                     uint32_t soffset, uint32_t immediate, uint32_t stride,
                                     uint32_t swizzle, uint32_t index_stride) {
	const auto zero = ConstantU32(state, 0);
	const auto one  = ConstantU32(state, 1);
	const auto add = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero ? rhs : rhs == zero ? lhs
		                                      : Binary(state, spv::OpIAdd, TypeU32(state), lhs, rhs);
	};
	const auto mul = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero || rhs == zero ? zero
		       : lhs == one              ? rhs
		       : rhs == one              ? lhs
		                                 : Binary(state, spv::OpIMul, TypeU32(state), lhs, rhs);
	};
	if (immediate != 0u) {
		offset = add(offset, ConstantU32(state, immediate));
	}
	auto address = add(mul(index, stride), offset);
	if (swizzle != 0u) {
		const auto index_shift =
		    Binary(state, spv::OpIAdd, TypeU32(state), index_stride, ConstantU32(state, 3));
		const auto indices = Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		                            ConstantU32(state, 1), index_shift);
		const auto index_msb =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), index, index_shift);
		const auto index_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), index,
		           Binary(state, spv::OpISub, TypeU32(state), indices, ConstantU32(state, 1)));
		const auto offset_msb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u));
		const auto offset_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, 3u));
		const auto msb = mul(add(mul(index_msb, stride), offset_msb), indices);
		const auto lsb = add(Binary(state, spv::OpShiftLeftLogical, TypeU32(state), index_lsb,
		                            ConstantU32(state, 2u)), offset_lsb);
		address = Select(state, TypeU32(state), swizzle, add(msb, lsb), address);
	}
	return {offset, add(address, soffset)};
}

uint32_t BufferLane(EmitterState& state) {
	const auto id = state.lane_count == 1 && state.program.lane_local ? EmitLocalInvocationIndex(state)
	                                                                  : EmitSubgroupLocalInvocationId(state);
	return Binary(state, spv::OpBitwiseAnd, TypeU32(state), id, ConstantU32(state, 63));
}

uint32_t RuntimeBufferLane(EmitterState& state, EmitterState::BufferBounds& bounds) {
	auto& lane = bounds.lane[state.lane_half];
	if (lane == 0u) {
		lane = state.builder.InFunctionPrologue([&] {
			const auto subgroup_size = state.input_info.compute->host_subgroup_size;
			const auto index = subgroup_size != 0u && subgroup_size < 32u
			    ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), EmitLocalInvocationIndex(state),
			             ConstantU32(state, state.program.wave_size - 1u))
			    : BufferLane(state);
			return Select(state, TypeU32(state), bounds.add_tid, index, ConstantU32(state, 0));
		});
	}
	return lane;
}

uint32_t RuntimeBufferAddress(EmitterState& state, EmitterState::BufferBounds& bounds, uint32_t index, uint32_t offset,
                              uint32_t soffset, uint32_t immediate, uint32_t stride) {
	const auto u32 = TypeU32(state);
	if (bounds.swizzle_shift == 0u && (bounds.swizzle == 0u || bounds.index_stride == 0u)) {
		bounds.swizzle_shift = bounds.swizzle_mask = ConstantU32(state, 0);
	} else if (bounds.swizzle_shift == 0u) {
		std::tie(bounds.swizzle_shift, bounds.swizzle_mask) = state.builder.InFunctionPrologue([&] {
			const auto shift = Select(state, u32, bounds.swizzle,
			                          Binary(state, spv::OpIAdd, u32, bounds.index_stride, ConstantU32(state, 3)),
			                          ConstantU32(state, 0));
			const auto mask = Binary(state, spv::OpISub, u32,
			                         Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1), shift),
			                         ConstantU32(state, 1));
			return std::pair {shift, mask};
		});
	}
	const auto zero_u32 = ConstantU32(state, 0u);
	const bool const_offset = offset == zero_u32;
	if (bounds.swizzle_shift == zero_u32) {
		if (const_offset) {
			offset = immediate != 0u ? ConstantU32(state, immediate) : zero_u32;
		} else if (immediate != 0u) {
			offset = Binary(state, spv::OpIAdd, u32, offset, ConstantU32(state, immediate));
		}
		const auto scaled = index == zero_u32
		                        ? zero_u32
		                        : Binary(state, spv::OpIMul, u32, index, stride);
		const auto address = offset == zero_u32 ? scaled : Binary(state, spv::OpIAdd, u32, scaled, offset);
		return soffset == zero_u32 ? address : Binary(state, spv::OpIAdd, u32, address, soffset);
	}
	const auto shift = bounds.swizzle_shift;
	const auto base_record = Binary(state, spv::OpIMul, u32,
	                                Binary(state, spv::OpShiftRightLogical, u32, index, shift), stride);
	const auto base_lane = Binary(state, spv::OpShiftLeftLogical, u32,
	                              Binary(state, spv::OpBitwiseAnd, u32, index, bounds.swizzle_mask), ConstantU32(state, 2u));
	uint32_t record = 0u;
	uint32_t lane = 0u;
	if (const_offset) {
		const uint32_t imm_hi = immediate & ~3u;
		const uint32_t imm_lo = immediate & 3u;
		record = imm_hi == 0u ? base_record : Binary(state, spv::OpIAdd, u32, base_record, ConstantU32(state, imm_hi));
		lane = imm_lo == 0u ? base_lane : Binary(state, spv::OpIAdd, u32, base_lane, ConstantU32(state, imm_lo));
	} else {
		if (immediate != 0u) offset = Binary(state, spv::OpIAdd, u32, offset, ConstantU32(state, immediate));
		record = Binary(state, spv::OpIAdd, u32, base_record,
		                Binary(state, spv::OpBitwiseAnd, u32, offset, ConstantU32(state, ~3u)));
		lane = Binary(state, spv::OpIAdd, u32, base_lane,
		              Binary(state, spv::OpBitwiseAnd, u32, offset, ConstantU32(state, 3u)));
	}
	const auto address = Binary(state, spv::OpIAdd, u32, Binary(state, spv::OpShiftLeftLogical, u32, record, shift), lane);
	return soffset == zero_u32 ? address : Binary(state, spv::OpIAdd, u32, address, soffset);
}

uint32_t BufferStrideValue(EmitterState& state, const IR::MemoryInfo& mem, uint32_t packed) {
	const auto stride = packed & IR::BufferStrideMask;
	const bool swizzle = stride != 0u && (packed & (1u << 14u)) != 0u;
	if (state.program.table_mode && !swizzle && mem.resource < state.table_strides.size()) {
		const auto value = state.table_strides[mem.resource];
		return value != 0u ? value : ConstantU32(state, stride);
	}
	if (IR::HasRuntimeStride(packed)) {
		const auto binding = state.program.info.buffers[mem.resource].descriptor_index;
		const auto value = binding < state.memory_strides.size() ? state.memory_strides[binding] : 0u;
		if (value == 0u) {
			ExitDescriptorBindingFailure(state, IR::DescriptorBindingKind::Buffers, mem.resource,
			                             "the buffer's run-time stride was not prepared");
		}
		return value;
	}
	return ConstantU32(state, stride);
}

struct BufferAddressArgs {
	uint32_t index          = 0u;
	uint32_t voffset        = 0u;
	uint32_t soffset        = 0u;
	uint32_t dynamic_offset = 0u;
};

uint32_t BufferByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                           BufferAddressArgs args = {}) {
	auto&      state   = ctx.state;
	const auto packed  = StorageBufferPackedStride(state, mem);
	const auto stride  = packed & IR::BufferStrideMask;
	auto       index   = args.index != 0u ? args.index : ctx.Arg(inst, 1);
	auto       voffset = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
	const auto soffset = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
	uint32_t   immediate = mem.offset;
	if (args.dynamic_offset != 0u && args.dynamic_offset != ConstantU32(state, 0u)) {
		voffset   = Binary(state, spv::OpIAdd, TypeU32(state), voffset, args.dynamic_offset);
		immediate = 0u;
	}
	if ((packed & IR::RuntimeBufferAddressing) != 0u) {
		const auto binding = state.program.info.buffers[mem.resource].descriptor_index;
		auto& bounds = state.memory_bounds[binding];
		if (bounds.add_tid != 0u) index = EmitAddU32(state, index, RuntimeBufferLane(state, bounds));
		return RuntimeBufferAddress(state, bounds, index, voffset, soffset, immediate,
		                            state.memory_strides[binding]);
	}
	if ((packed & (1u << 20u)) != 0u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, BufferLane(state));
	}
	const bool swizzle     = stride != 0u && (packed & (1u << 14u)) != 0u;
	const auto live_stride = BufferStrideValue(state, mem, packed);
	const auto address     = CalculateBufferAddress(state, index, voffset, soffset, immediate,
	                                                live_stride,
	                                                swizzle ? ConstantBool(state, true) : 0u,
	                                                ConstantU32(state, (packed >> 16u) & 3u))
	                             .byte;
	if (state.program.table_mode && !swizzle && mem.resource < state.table_index_checks.size() &&
	    state.table_index_checks[mem.resource] != 0u) {
		if (index == ConstantU32(state, 0)) {
			return address;
		}
		constexpr auto end   = IR::BufferResource::MaxIndexCheckedSize;
		auto&          limit = state.table_max_checked_index[mem.resource];
		if (limit == 0u) {
			limit = state.builder.InFunctionPrologue([&] {
				const auto u32     = TypeU32(state);
				const auto boolean = TypeBool(state);
				const auto table_stride = state.table_strides[mem.resource];
				const auto active  = AndCondition(
				    state, state.table_index_checks[mem.resource],
				    Binary(state, spv::OpINotEqual, boolean, table_stride, ConstantU32(state, 0u)));
				const auto max_index = Binary(state, spv::OpUDiv, u32, ConstantU32(state, end - 1u),
				                              EmitUMax32(state, table_stride, ConstantU32(state, 1u)));
				return Select(state, u32, active, max_index, ConstantU32(state, UINT32_MAX));
			});
		}
		const auto valid = Binary(state, spv::OpULessThanEqual, TypeBool(state), index, limit);
		return Select(state, TypeU32(state), valid, address, ConstantU32(state, end));
	}
	if ((packed & IR::BufferResource::IndexCheckBit) == 0u || stride == 0u ||
	    IR::HasRuntimeStride(packed) || index == ConstantU32(state, 0)) {
		return address;
	}
	constexpr auto end   = IR::BufferResource::MaxIndexCheckedSize;
	const auto     valid = Binary(state, spv::OpULessThan, TypeBool(state), index,
	                              ConstantU32(state, end / stride));
	return Select(state, TypeU32(state), valid, address, ConstantU32(state, end));
}

uint32_t AddU64Low(EmitterState& state, uint32_t low, uint32_t high, uint32_t add_low,
                   uint32_t add_high, uint32_t& out_high) {
	const auto result = Binary(state, spv::OpIAdd, TypeU32(state), low, add_low);
	const auto carry  = Binary(state, spv::OpULessThan, TypeBool(state), result, low);
	out_high =
	    Binary(state, spv::OpIAdd, TypeU32(state),
	           Binary(state, spv::OpIAdd, TypeU32(state), high, add_high),
	           Select(state, TypeU32(state), carry, ConstantU32(state, 1), ConstantU32(state, 0)));
	return result;
}

uint32_t AddAddressOffset(EmitterState& state, const IR::MemoryInfo& mem, uint32_t low,
                          uint32_t& high) {
	const auto immediate = static_cast<int32_t>(mem.offset);
	if (immediate == 0) return low;
	const auto immediate_low  = ConstantU32(state, static_cast<uint32_t>(immediate));
	const auto immediate_high = ConstantU32(state, immediate < 0 ? UINT32_MAX : 0u);
	return AddU64Low(state, low, high, immediate_low, immediate_high, high);
}

uint32_t ScratchByteAddress(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t low,
                            uint32_t high) {
	auto& state = ctx.state;
	low = AddAddressOffset(state, mem, low, high);
	const auto valid = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, 0));
	return Select(state, TypeU32(state), valid, low, ConstantU32(state, UINT32_MAX));
}

uint32_t GuestAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto& state = ctx.state;
	auto  low   = ctx.Arg(inst, 1);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, ~3u));
	}
	uint32_t address = 0;
	if (mem.address_is_full) {
		address = PackU64(state, low, ctx.Arg(inst, 2));
	} else {
		const auto* handle = inst.Arg(0).Resolve().TryInstruction();
		if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetAddressResource ||
		    handle->NumArgs() != 2) {
			ctx.Fail(inst, "has no address base pair");
			return ConstantU64(state, 0);
		}
		auto base_low = ctx.Arg(*handle, 0);
		if (mem.kind == IR::ResourceKind::ScalarAddress) {
			base_low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), base_low,
			                  ConstantU32(state, ~3u));
		}
		const auto base = PackU64(state, base_low, ctx.Arg(*handle, 1));
		address         = Binary(state, spv::OpIAdd, TypeU64(state), base,
		                         Unary(state, spv::OpUConvert, TypeU64(state), low));
	}
	auto immediate = static_cast<int32_t>(mem.offset);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		immediate = static_cast<int32_t>(static_cast<uint32_t>(immediate) & ~3u);
	}
	return immediate == 0
	           ? address
	           : Binary(state, spv::OpIAdd, TypeU64(state), address,
	                    ConstantU64(state, static_cast<uint64_t>(static_cast<int64_t>(immediate))));
}

uint32_t FaultElementPointer(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.fault_buffer_variable, ConstantU32(state, 0), index);
	return pointer;
}

uint32_t BdaPageIndex(EmitterState& state, uint32_t address, uint32_t shift = BufferCache::CACHING_PAGEBITS) {
	const auto type     = TypeU64(state);
	const auto extended = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), address,
	                             ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase));
	const auto packed   = Select(state, type, extended,
	                             Binary(state, spv::OpISub, type, address,
	                                    ConstantU64(state,
	                                        LibKernel::Memory::kExtendedMemoryBase - LOWER_ADDRESS_SIZE)),
	                             address);
	const auto page64   = Binary(state, spv::OpShiftRightLogical, type, packed,
	                             ConstantU64(state, shift));
	return Unary(state, spv::OpUConvert, TypeU32(state), page64);
}

uint32_t BdaAddressRepresentable(EmitterState& state, uint32_t address) {
	const auto b     = TypeBool(state);
	const auto lower = Binary(state, spv::OpULessThan, b, address, ConstantU64(state, LOWER_ADDRESS_SIZE));
	const auto extended = AndCondition(
	    state, Binary(state, spv::OpUGreaterThanEqual, b, address, ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase)),
	    Binary(state, spv::OpULessThan, b,
	           Binary(state, spv::OpISub, TypeU64(state), address, ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase)),
	           ConstantU64(state, LibKernel::Memory::kExtendedMemorySize)));
	return Binary(state, spv::OpLogicalOr, b, lower, extended);
}

void RecordBdaPageBit(EmitterState& state, uint32_t page, uint64_t bitmap_offset) {
	const auto word = Binary(
	    state, spv::OpIAdd, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), page, ConstantU32(state, 5)),
	    ConstantU32(state, static_cast<uint32_t>(bitmap_offset / sizeof(uint32_t))));
	const auto bit =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
	const auto pointer = FaultElementPointer(state, word);
	const auto scope   = ConstantU32(state, spv::ScopeDevice);
	const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	const auto missing =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), value, bit), ConstantU32(state, 0));
	EmitIfCondition(state, missing, [&]() {
		state.builder.AddFunction(spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
		                          pointer, scope, relaxed, bit);
	});
}

void RecordBdaWrite(EmitterState& state, uint32_t page) {
	static_assert(BufferCache::WRITE_BITMAP_OFFSET % sizeof(uint32_t) == 0 &&
	              BufferCache::WRITE_BITMAP_OFFSET / sizeof(uint32_t) <= UINT32_MAX);
	RecordBdaPageBit(state, page, BufferCache::WRITE_BITMAP_OFFSET);
}

uint32_t MissingBdaDword(EmitterState& state) {
	return ConstantU32(state, state.program.info.bvh ? ~0u : 0u);
}

uint32_t EmitBdaPointerLoad(EmitterState& state, uint32_t bda, bool coherent) {
	auto pointer = state.builder.AllocateId();
	if (coherent) {
		const auto block = state.builder.DecoratedType(
		    spv::OpTypeStruct, {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
		                        {spv::OpMemberDecorate, {0, spv::DecorationCoherent}},
		                        {spv::OpDecorate, {spv::DecorationBlock}}}, TypeU32(state));
		state.builder.AddFunction(
		    spv::OpConvertUToPtr, TypePointer(state, spv::StorageClassPhysicalStorageBuffer, block),
		    pointer, bda);
		const auto base = pointer;
		pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, TypePhysicalU32Pointer(state), pointer,
		                          base, ConstantU32(state, 0));
	} else {
		state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
		                          bda);
	}
	const auto value = state.builder.AllocateId();
	const bool polls = coherent && LoadPolls(state);
	if (state.profile.atomic_coherent_loads && state.program.stage == ShaderType::Compute &&
	    polls) {
		state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), value, pointer,
		                          ConstantU32(state, spv::ScopeDevice),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone));
		return value;
	}
	constexpr uint32_t alignment = sizeof(uint32_t);
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer,
	                          spv::MemoryAccessAlignedMask |
	                              (polls ? spv::MemoryAccessVolatileMask
	                                     : spv::MemoryAccessMaskNone),
	                          alignment);
	return value;
}

uint32_t LoadBdaDwordIf(ValueEmitContext& ctx, uint32_t condition, uint32_t address, bool coherent = false) {
	auto& state = ctx.state;
	if (condition == ConstantBool(state, true)) condition = 0;
	auto [entry, inserted] = state.bda_load_functions.try_emplace(
	    std::array {uint32_t(coherent), uint32_t(condition != 0)}, 0u);
	if (inserted) entry->second = state.builder.AllocateId();
	const auto function = entry->second;
	const auto result   = state.builder.AllocateId();
	if (condition != 0) {
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), result, function, condition, address);
	} else {
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), result, function, address);
	}
	return result;
}

uint32_t LoadBdaDword(ValueEmitContext& ctx, uint32_t address, bool coherent = false) {
	return LoadBdaDwordIf(ctx, 0, address, coherent);
}

uint32_t LoadPresentBdaDword(EmitterState& state, uint32_t bda, bool coherent, uint32_t missing) {
	const auto present = Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
	const auto pointer = Select(state, TypeU64(state), present, bda, LoadMirrorMetadata64(state, BufferCache::HOST_TABLE_OFFSET));
	return Select(state, TypeU32(state), present, EmitBdaPointerLoad(state, pointer, coherent), missing);
}

uint32_t LoadBdaPointerDword(ValueEmitContext& ctx, uint32_t bda, bool coherent, uint32_t missing) {
	return LoadPresentBdaDword(ctx.state, bda, coherent, missing);
}

std::pair<uint32_t, uint32_t> LoadBdaCrossingDwords(ValueEmitContext& ctx, uint32_t aligned, uint32_t low,
                                                    uint32_t crosses, bool coherent) {
	auto&      state = ctx.state;
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	static_assert(BufferCache::CACHING_PAGESIZE <= (uint64_t {1} << 32u));
	const auto last_dword =
	    ConstantU32(state, static_cast<uint32_t>(BufferCache::CACHING_PAGESIZE - 1u) & ~3u);
	const auto next_page = Binary(
	    state, spv::OpLogicalAnd, boolean, crosses,
	    Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, low, last_dword), last_dword));
	const auto zero      = ConstantU64(state, 0);
	const auto preheader = state.current_label;
	const auto header    = state.builder.AllocateId();
	const auto body      = state.builder.AllocateId();
	const auto latch     = state.builder.AllocateId();
	const auto merge     = state.builder.AllocateId();
	const auto pass      = state.builder.AllocateId();
	const auto kept      = state.builder.AllocateId();
	const auto pointer   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBranch, header);
	EmitLabel(state, header);
	state.builder.AddFunction(spv::OpPhi, boolean, pass, ConstantBool(state, false), preheader,
	                          ConstantBool(state, true), latch);
	state.builder.AddFunction(spv::OpPhi, u64, kept, zero, preheader, pointer, latch);
	state.builder.AddFunction(spv::OpLoopMerge, merge, latch, spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranch, body);
	EmitLabel(state, body);
	const auto step = Select(state, u64, pass, ConstantU64(state, sizeof(uint32_t)), zero);
	state.builder.AddFunction(spv::OpCopyObject, u64, pointer,
	                          GetBdaPointer(state, Binary(state, spv::OpIAdd, u64, aligned, step)));
	state.builder.AddFunction(spv::OpBranch, latch);
	EmitLabel(state, latch);
	const auto again =
	    Binary(state, spv::OpLogicalAnd, boolean, next_page, Unary(state, spv::OpLogicalNot, boolean, pass));
	state.builder.AddFunction(spv::OpBranchConditional, again, header, merge);
	EmitLabel(state, merge);
	const auto first_pointer = Select(state, u64, pass, kept, pointer);
	const auto same_page_next =
	    Select(state, u64,
	           Binary(state, spv::OpLogicalAnd, boolean, crosses,
	                  Binary(state, spv::OpINotEqual, boolean, first_pointer, zero)),
	           Binary(state, spv::OpIAdd, u64, first_pointer, ConstantU64(state, sizeof(uint32_t))), zero);
	const auto second_pointer = Select(state, u64, pass, pointer, same_page_next);
	const auto first  = LoadBdaPointerDword(ctx, first_pointer, coherent, MissingBdaDword(state));
	const auto second = EmitValueOrZeroIfCondition(state, crosses, [&]() {
		return LoadBdaPointerDword(ctx, second_pointer, coherent, MissingBdaDword(state));
	});
	return {first, second};
}

bool IsAligned4(IR::Value value, uint32_t depth = 0) {
	value = value.Resolve();
	if (value.IsImmediate()) return value.GetType() == IR::Type::U32 && (value.U32() & 3u) == 0u;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth == 8u) return false;
	const auto aligned = [&](size_t arg) { return IsAligned4(inst->Arg(arg), depth + 1u); };
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::BitwiseAnd32:
		case IR::ValueOpcode::IMul32: return aligned(0) || aligned(1);
		case IR::ValueOpcode::ShiftLeftLogical32: {
			const auto shift = inst->Arg(1).Resolve();
			return aligned(0) || (shift.IsImmediate() && shift.GetType() == IR::Type::U32 &&
			                      shift.U32() >= 2u && shift.U32() < 32u);
		}
		case IR::ValueOpcode::IAdd32:
		case IR::ValueOpcode::ISub32:
		case IR::ValueOpcode::BitwiseOr32:
		case IR::ValueOpcode::BitwiseXor32: return aligned(0) && aligned(1);
		case IR::ValueOpcode::SelectU32: return aligned(1) && aligned(2);
		default: return false;
	}
}

bool IsGuestAddressAligned4(const IR::Inst& inst, const IR::MemoryInfo& mem) {
	if (mem.kind == IR::ResourceKind::ScalarAddress) return true;
	if ((mem.offset & 3u) != 0u || !IsAligned4(inst.Arg(1))) return false;
	if (mem.address_is_full) return true;
	const auto* handle = inst.Arg(0).Resolve().TryInstruction();
	return handle != nullptr && handle->GetOpcode() == IR::ValueOpcode::GetAddressResource &&
	       handle->NumArgs() == 2 && IsAligned4(handle->Arg(0));
}

uint32_t LoadBda(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t address, uint32_t active, uint32_t bits,
                 bool coherent = false) {
	auto&       state = ctx.state;
	const auto& mem   = ctx.Memory(inst);
	return EmitValueOrZeroIfCondition(state, active, [&]() {
		if (IsGuestAddressAligned4(inst, mem)) {
			if (bits == 32u) return LoadBdaDword(ctx, address, coherent);
			if (bits == 16u) {
				return Binary(state, spv::OpBitwiseAnd, TypeU32(state), LoadBdaDword(ctx, address, coherent),
				              ConstantU32(state, 0xffffu));
			}
		}
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto low  = Unary(state, spv::OpUConvert, TypeU32(state), address);
		const auto byte = Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 3));
		uint32_t   first = 0, second = 0;
		if (bits == 8u) {
			first  = LoadBdaDword(ctx, aligned, coherent);
			second = ConstantU32(state, 0);
		} else {
			const auto crosses = Binary(state, bits == 16u ? spv::OpUGreaterThan : spv::OpINotEqual,
			                            TypeBool(state), byte, ConstantU32(state, bits == 16u ? 2u : 0u));
			std::tie(first, second) = LoadBdaCrossingDwords(ctx, aligned, low, crosses, coherent);
		}
		const auto shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3));
		const auto upper_shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		           Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                  Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 4), byte),
		                  ConstantU32(state, 3)),
		           ConstantU32(state, 3));
		const auto merged =
		    Binary(state, spv::OpBitwiseOr, TypeU32(state),
		           Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, shift),
		           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), second, upper_shift));
		return bits == 32u ? merged
		                   : Binary(state, spv::OpBitwiseAnd, TypeU32(state), merged,
		                            ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
	});
}

constexpr uint64_t BdaGroupPage =
    std::min<uint64_t>({GuestHostView::PageSize, uint64_t {1} << BufferCache::MIRROR_BLOCK_BITS, GuestMirror::WindowSize});
constexpr int64_t BdaGroupSpan = 252;
static_assert(LOWER_ADDRESS_SIZE % BdaGroupPage == 0 && LibKernel::Memory::kExtendedMemoryBase % BdaGroupPage == 0 &&
              LibKernel::Memory::kExtendedMemorySize % BdaGroupPage == 0 && BdaGroupPage > uint64_t {BdaGroupSpan} + 8u);

bool BdaGroupScalar(const IR::Program& program, const IR::Inst& inst, bool& scalar) {
	if (inst.GetOpcode() != IR::ValueOpcode::ReadConstBuffer && inst.GetOpcode() != IR::ValueOpcode::LoadAddressU32) {
		return false;
	}
	const auto& mem = program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
	if (inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) {
		scalar = true;
		return !mem.planning_only && mem.kind == IR::ResourceKind::IndirectBuffer &&
		       static_cast<int32_t>(mem.offset) >= 0;
	}
	if (mem.planning_only || mem.kind == IR::ResourceKind::FlatLocal || mem.kind == IR::ResourceKind::Scratch) return false;
	scalar = mem.kind == IR::ResourceKind::ScalarAddress;
	return scalar || IR::AddressOpcodeInfoOf(inst.GetOpcode()).access == IR::AddressAccess::Read;
}

int64_t BdaGroupOffset(const IR::MemoryInfo& mem, bool scalar) {
	const auto offset = scalar ? mem.offset & ~3u : mem.offset;
	return static_cast<int64_t>(static_cast<int32_t>(offset));
}

bool SameBdaGroup(const IR::Program& program, const IR::Inst& a, const IR::Inst& b) {
	const auto& x = program.memory_info.at(a.Flags<IR::MemoryFlags>().index);
	const auto& y = program.memory_info.at(b.Flags<IR::MemoryFlags>().index);
	if (a.GetOpcode() != b.GetOpcode() || x.kind != y.kind || x.coherent != y.coherent ||
	    x.address_is_full != y.address_is_full || a.NumArgs() != b.NumArgs()) {
		return false;
	}
	for (size_t index = 0; index < a.NumArgs(); index++) {
		if (!(a.Arg(index).Resolve() == b.Arg(index).Resolve())) return false;
	}
	const bool scalar = x.kind == IR::ResourceKind::ScalarAddress || x.kind == IR::ResourceKind::IndirectBuffer;
	return (BdaGroupOffset(x, scalar) - BdaGroupOffset(y, scalar)) % 4 == 0;
}

void PlanBdaGroups(EmitterState& state) {
	state.bda_groups_planned = true;
	const auto& program = state.program;
	for (const auto* block: program.blocks) {
		std::vector<const IR::Inst*> candidates;
		std::vector<bool>            scalars;
		for (const auto& inst: *block) {
			bool scalar = false;
			if (BdaGroupScalar(program, inst, scalar)) {
				candidates.push_back(&inst);
				scalars.push_back(scalar);
			}
		}
		std::vector<bool> taken(candidates.size(), false);
		for (size_t i = 0; i < candidates.size(); i++) {
			if (taken[i]) continue;
			const auto& lead   = *candidates[i];
			const auto  origin = BdaGroupOffset(program.memory_info.at(lead.Flags<IR::MemoryFlags>().index), scalars[i]);
			std::vector<std::pair<const IR::Inst*, int64_t>> members {{&lead, 0}};
			int64_t low = 0, high = 0;
			for (size_t j = i + 1; j < candidates.size(); j++) {
				if (taken[j] || scalars[j] != scalars[i] || !SameBdaGroup(program, lead, *candidates[j])) continue;
				const auto delta =
				    BdaGroupOffset(program.memory_info.at(candidates[j]->Flags<IR::MemoryFlags>().index), scalars[i]) - origin;
				if (std::max(high, delta) - std::min(low, delta) > BdaGroupSpan) continue;
				low  = std::min(low, delta);
				high = std::max(high, delta);
				taken[j] = true;
				members.emplace_back(candidates[j], delta);
			}
			if (members.size() < 2u) continue;
			for (const auto& [member, delta]: members) {
				state.bda_group_plan[member] = {.leader = &lead, .delta = delta, .low = low, .high = high, .scalar = scalars[i]};
			}
		}
	}
}

const BdaGroupPlan* FindBdaGroup(EmitterState& state, const IR::Inst& inst) {
	if (!state.bda_groups_planned) PlanBdaGroups(state);
	const auto found = state.bda_group_plan.find(&inst);
	return found == state.bda_group_plan.end() ? nullptr : &found->second;
}

std::pair<uint32_t, uint32_t> ResolveBdaGroupPages(EmitterState& state, uint32_t first, uint32_t last, uint32_t crosses) {
	const auto u64 = TypeU64(state), boolean = TypeBool(state);
	const auto zero      = ConstantU64(state, 0);
	const auto preheader = state.current_label;
	const auto header    = state.builder.AllocateId();
	const auto body      = state.builder.AllocateId();
	const auto latch     = state.builder.AllocateId();
	const auto merge     = state.builder.AllocateId();
	const auto pass      = state.builder.AllocateId();
	const auto kept      = state.builder.AllocateId();
	const auto pointer   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBranch, header);
	EmitLabel(state, header);
	state.builder.AddFunction(spv::OpPhi, boolean, pass, ConstantBool(state, false), preheader,
	                          ConstantBool(state, true), latch);
	state.builder.AddFunction(spv::OpPhi, u64, kept, zero, preheader, pointer, latch);
	state.builder.AddFunction(spv::OpLoopMerge, merge, latch, spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranch, body);
	EmitLabel(state, body);
	state.builder.AddFunction(spv::OpCopyObject, u64, pointer, GetBdaPointer(state, Select(state, u64, pass, last, first)));
	state.builder.AddFunction(spv::OpBranch, latch);
	EmitLabel(state, latch);
	state.builder.AddFunction(spv::OpBranchConditional,
	                          Binary(state, spv::OpLogicalAnd, boolean, crosses, Unary(state, spv::OpLogicalNot, boolean, pass)),
	                          header, merge);
	EmitLabel(state, merge);
	return {Select(state, u64, pass, kept, pointer), Select(state, u64, pass, pointer, zero)};
}

BdaGroupPointers EmitBdaGroupPointers(EmitterState& state, BdaGroupPointers group, uint32_t first, uint32_t active) {
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	group.page_low = Binary(state, spv::OpBitwiseAnd, u32, Unary(state, spv::OpUConvert, u32, first),
	                        ConstantU32(state, static_cast<uint32_t>(BdaGroupPage - 1u)));
	const auto last = Binary(state, spv::OpIAdd, u64, first, Unary(state, spv::OpUConvert, u64, group.last_delta));
	const auto crosses =
	    Binary(state, spv::OpUGreaterThanEqual, boolean, Binary(state, spv::OpIAdd, u32, group.page_low, group.last_delta),
	           ConstantU32(state, static_cast<uint32_t>(BdaGroupPage)));
	if (active == ConstantBool(state, true)) {
		std::tie(group.first, group.last) = ResolveBdaGroupPages(state, first, last, crosses);
		return group;
	}
	const auto zero        = ConstantU64(state, 0);
	const auto header      = state.current_label;
	const auto then_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, active, then_label, merge_label);
	EmitLabel(state, then_label);
	const auto [first_pointer, last_pointer] = ResolveBdaGroupPages(state, first, last, crosses);
	const auto then_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, merge_label);
	group.first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, u64, group.first, first_pointer, then_exit, zero, header);
	group.last = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, u64, group.last, last_pointer, then_exit, zero, header);
	return group;
}

BdaGroupPointers EmitBdaGroup(ValueEmitContext& ctx, const BdaGroupPlan& plan, uint32_t address, uint32_t active) {
	auto&      state = ctx.state;
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	BdaGroupPointers group {.epoch = state.block_epoch, .delta = plan.delta};
	const auto start =
	    plan.low == plan.delta
	        ? address
	        : Binary(state, spv::OpIAdd, u64, address, ConstantU64(state, static_cast<uint64_t>(plan.low - plan.delta)));
	const auto span = static_cast<uint32_t>(plan.high - plan.low);
	uint32_t   first = start;
	if (plan.scalar) {
		group.byte       = ConstantU32(state, 0);
		group.unaligned  = ConstantBool(state, false);
		group.last_delta = ConstantU32(state, span);
	} else {
		first            = Binary(state, spv::OpBitwiseAnd, u64, start, ConstantU64(state, ~uint64_t {3}));
		group.byte       = Binary(state, spv::OpBitwiseAnd, u32, Unary(state, spv::OpUConvert, u32, start), ConstantU32(state, 3));
		group.unaligned  = Binary(state, spv::OpINotEqual, boolean, group.byte, ConstantU32(state, 0));
		group.last_delta = Select(state, u32, group.unaligned, ConstantU32(state, span + 4u), ConstantU32(state, span));
	}
	return EmitBdaGroupPointers(state, group, first, active == 0 ? ConstantBool(state, true) : active);
}

uint32_t BdaGroupDwordPointer(EmitterState& state, const BdaGroupPointers& group, uint32_t rel) {
	const auto u64 = TypeU64(state), boolean = TypeBool(state);
	const auto zero     = ConstantU64(state, 0);
	const auto in_first = Binary(state, spv::OpULessThan, boolean, group.page_low,
	                             ConstantU32(state, static_cast<uint32_t>(BdaGroupPage) - rel));
	const auto base     = Select(state, u64, in_first, group.first, group.last);
	const auto offset   = Select(state, u64, in_first, ConstantU64(state, rel),
	                             Binary(state, spv::OpISub, u64, ConstantU64(state, rel),
	                                    Unary(state, spv::OpUConvert, u64, group.last_delta)));
	return Select(state, u64, Binary(state, spv::OpINotEqual, boolean, base, zero),
	              Binary(state, spv::OpIAdd, u64, base, offset), zero);
}

uint32_t LoadGroupedBda(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem, const BdaGroupPlan& plan) {
	auto&    state  = ctx.state;
	uint32_t active = ConstantBool(state, true);
	if (!plan.scalar) {
		const size_t exec_index = inst.NumArgs() - 1u;
		active                  = ctx.Arg(inst, exec_index);
		if (state.lane_count == 2u && state.pair_shared.contains(&inst)) {
			const auto exec_val = inst.Arg(exec_index).Resolve();
			if (!exec_val.IsImmediate() && !state.pair_shared.contains(exec_val.TryInstruction())) {
				active = Binary(state, spv::OpLogicalOr, TypeBool(state), active,
				                ctx.HalfArg(inst, exec_index, 1u));
			}
		}
	}
	auto       found  = ctx.bda_groups.find(plan.leader);
	if (found == ctx.bda_groups.end() || found->second.epoch != state.block_epoch) {
		found = ctx.bda_groups.insert_or_assign(plan.leader, EmitBdaGroup(ctx, plan, GuestAddress(ctx, inst, mem), active)).first;
	}
	const auto& group = found->second;
	const auto  rel   = static_cast<uint32_t>(plan.delta - plan.low);
	const auto  dword = [&](uint32_t at) {
		return LoadBdaPointerDword(ctx, BdaGroupDwordPointer(state, group, at), !plan.scalar && mem.coherent,
		                           MissingBdaDword(state));
	};
	if (plan.scalar) return dword(rel);
	return EmitValueOrZeroIfCondition(state, active, [&]() {
		const auto u32    = TypeU32(state);
		const auto first  = dword(rel);
		const auto second = EmitValueOrZeroIfCondition(state, group.unaligned, [&]() { return dword(rel + 4u); });
		const auto shift  = Binary(state, spv::OpShiftLeftLogical, u32, group.byte, ConstantU32(state, 3));
		const auto upper_shift =
		    Binary(state, spv::OpShiftLeftLogical, u32,
		           Binary(state, spv::OpBitwiseAnd, u32, Binary(state, spv::OpISub, u32, ConstantU32(state, 4), group.byte),
		                  ConstantU32(state, 3)),
		           ConstantU32(state, 3));
		return Binary(state, spv::OpBitwiseOr, u32, Binary(state, spv::OpShiftRightLogical, u32, first, shift),
		              Binary(state, spv::OpShiftLeftLogical, u32, second, upper_shift));
	});
}

uint32_t ByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                     uint32_t prefix = 0, BufferAddressArgs args = {}) {
	if (mem.kind == IR::ResourceKind::Buffer) {
		const auto resource = ctx.state.program.info.buffers.at(mem.resource).descriptor_index;
		if (prefix == 0u) {
			prefix = ctx.state.program.table_mode ? ConstantU32(ctx.state, 0)
			                                      : ctx.state.memory_byte_offsets[resource];
		}
		const auto base = BufferByteAddress(ctx, inst, mem, args);
		if (prefix == ConstantU32(ctx.state, 0)) {
			return base;
		}
		const auto address = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), base, prefix);
		return Select(ctx.state, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), address, prefix),
		              address, ConstantU32(ctx.state, UINT32_MAX));
	}
	if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
		if (mem.offset == 0u) {
			return ctx.Arg(inst, 0);
		}
		return Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), ctx.Arg(inst, 0),
		              ConstantU32(ctx.state, mem.offset));
	}
	if (mem.kind != IR::ResourceKind::Scratch) {
		EXIT("physical address memory must use the BDA emitter\n");
	}
	return ScratchByteAddress(ctx, mem, ctx.Arg(inst, 1), ctx.Arg(inst, 2));
}

uint32_t DwordIndex(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                    uint32_t prefix = 0, BufferAddressArgs args = {}) {
	return Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state),
	              ByteAddress(ctx, inst, mem, prefix, args), ConstantU32(ctx.state, 2));
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index);

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits);

template <typename Fn>
auto EmitBufferAccess(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                      uint32_t components, Fn&& emit) {
	auto& state = ctx.state;
	constexpr bool has_result = !std::is_void_v<
	    std::invoke_result_t<Fn, const IR::MemoryInfo&, const MemoryResourceAccess&>>;
	const auto access = [&](uint32_t resource) {
		mem.resource = resource;
		if (mem.kind == IR::ResourceKind::Buffer) {
			const auto& buffer = state.program.info.buffers[resource];
			if (buffer.packed_stride == 0u &&
			    buffer.source < state.program.descriptor_sources.size() &&
			    state.program.descriptor_sources[buffer.source].indirect_descriptor) {
				return emit(mem, MemoryResourceAccess{});
			}
		}
		return emit(mem, PrepareMemoryResourceAccess(state, mem));
	};
	if (mem.kind != IR::ResourceKind::Buffer ||
	    state.program.info.buffers[mem.resource].indirect_root != mem.resource) {
		return access(mem.resource);
	}
	const auto root_resource = mem.resource;
	const auto& buffer = state.program.info.buffers[root_resource];
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto selected = ctx.Arg(handle, 0);
	const auto representative = SharedIndirectBufferResource(state, root_resource);
	const auto shared = representative != UINT32_MAX;
	const auto empty_root = shared && buffer.packed_stride == 0u;
	const auto selected_access = [&]() {
		if (shared) {
			const auto root_slot = buffer.descriptor_index;
			const auto child_slot = state.program.info.buffers[buffer.indirect_resources[1]].descriptor_index;
			auto slot = EmitAddU32(state, selected, ConstantU32(state, child_slot - 1u));
			if (!empty_root && child_slot != root_slot + 1u) {
				slot = Select(state, TypeU32(state),
				    Binary(state, spv::OpIEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
				    ConstantU32(state, root_slot), slot);
			}
			mem.resource = representative;
			return emit(mem, PrepareMemoryResourceAccess(state, mem, slot));
		}
		return EmitIndexSwitch(state, selected, buffer.indirect_resources.size(),
		                       has_result ? TypeU32Composite(state, components) : 0u,
		                       [&](uint32_t item) { return access(buffer.indirect_resources[item]); });
	};
	if constexpr (!has_result) {
		if (!shared) return selected_access();
	}
	auto valid = Binary(state, spv::OpULessThan, TypeBool(state), selected,
	                          ConstantU32(state, buffer.indirect_resources.size()));
	if constexpr (has_result) {
		return EmitValueOrDefaultIfCondition(state, valid, TypeU32Composite(state, components),
		    ConstantU32CompositeZero(state, components), [&]() {
			    if (!empty_root) return selected_access();
			    return EmitValueOrDefaultIfCondition(state,
			        Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
			        TypeU32Composite(state, components), access(root_resource), selected_access);
		    });
	} else {
		if (empty_root) valid = AndCondition(state, valid,
		    Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)));
		EmitIfCondition(state, valid, selected_access);
	}
}

struct BufferAccessSize {
	uint32_t bytes = 0;
	uint32_t dynamic = 0;
};

uint32_t LiveBufferIndexInBounds(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                                 uint32_t element_bits, uint32_t payload, uint32_t access_bytes) {
	auto& state = ctx.state;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto binding = buffer.descriptor_index;
	auto& bounds = state.memory_bounds[binding];
	const bool static_add_tid = (buffer.packed_stride & (1u << 20u)) != 0u;
	const auto live_lane = bounds.add_tid != 0u ? RuntimeBufferLane(state, bounds) : 0u;
	const auto width = element_bits / 8u;
	const auto u32 = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto stride = state.memory_strides[binding];
	auto [record, fresh] = bounds.records.try_emplace({width, static_add_tid || live_lane != 0u ? state.lane_half : 0u});
	if (fresh) {
		record->second = state.builder.InFunctionPrologue([&] {
			const auto bytes = Binary(state, spv::OpBitwiseAnd, u32, state.memory_byte_sizes[binding],
			                          ConstantU32(state, ~(width - 1u)));
			const auto base = state.memory_byte_offsets[binding];
			auto available = Binary(state, spv::OpUGreaterThan, boolean, bytes, base);
			const auto range = Binary(state, spv::OpISub, u32, bytes, base);
			auto last = Binary(state, spv::OpUDiv, u32, Binary(state, spv::OpISub, u32, range, ConstantU32(state, 1u)),
			                   EmitUMax32(state, stride, ConstantU32(state, 1u)));
			if (static_add_tid || live_lane != 0u) {
				const auto lane = live_lane != 0u ? live_lane : BufferLane(state);
				available = AndCondition(state, available, Binary(state, spv::OpUGreaterThanEqual, boolean, last, lane));
				last = Binary(state, spv::OpISub, u32, last, lane);
			}
			const auto limit = Select(state, u32, bounds.structured, last, ConstantU32(state, UINT32_MAX));
			return EmitterState::BufferBounds::Records {limit, available};
		});
	}
	const auto index_ok = Binary(state, spv::OpULessThanEqual, boolean, ctx.Arg(inst, 1), record->second.last);
	const auto offset_ok = [&](uint32_t limit) {
		return AndCondition(state, payload, AndCondition(state, index_ok,
		    Binary(state, spv::OpULessThan, boolean, Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(inst, 2)), limit)));
	};
	const uint64_t extent = uint64_t{mem.offset} + std::max(access_bytes, 1u);
	auto [offset, missing] = bounds.offsets.try_emplace({record->second.available, extent});
	if (missing) {
		offset->second = state.builder.InFunctionPrologue([&] {
			auto limit = ConstantU32(state, 0u);
			if (extent <= IR::BufferStrideMask) {
				const auto required = static_cast<uint32_t>(extent);
				const auto fits = AndCondition(state, record->second.available,
				                               Binary(state, spv::OpUGreaterThanEqual, boolean, stride, ConstantU32(state, required)));
				const auto end = Binary(state, spv::OpISub, u32, stride, ConstantU32(state, required - 1u));
				limit = Select(state, u32, fits, end, limit);
			}
			return Select(state, TypeU64(state), bounds.structured, Unary(state, spv::OpUConvert, TypeU64(state), limit),
			              ConstantU64(state, uint64_t{1} << 32u));
		});
	}
	return offset_ok(offset->second);
}

uint32_t TableBufferIndexInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                  uint32_t element_bits, uint32_t payload, uint32_t access_bytes,
                                  uint32_t index_arg, uint32_t voffset_arg) {
	auto&      state          = ctx.state;
	const auto& buffer        = state.program.info.buffers[mem.resource];
	auto&      bounds         = state.table_bounds[mem.resource];
	const auto structured     = state.table_structured_bounds[mem.resource];
	const auto stride         = state.table_strides[mem.resource];
	const bool static_add_tid = (buffer.packed_stride & (1u << 20u)) != 0u;
	const auto width_key      = element_bits == 64u ? 8u : 4u;
	const auto u32            = TypeU32(state);
	const auto boolean        = TypeBool(state);
	auto [record, fresh] = bounds.records.try_emplace({width_key, static_add_tid ? state.lane_half : 0u});
	if (fresh) {
		record->second = state.builder.InFunctionPrologue([&] {
			const auto u64    = TypeU64(state);
			const auto dwords = width_key == 8u
			    ? Binary(state, spv::OpBitwiseAnd, u32, state.table_lengths[mem.resource], ConstantU32(state, ~1u))
			    : state.table_lengths[mem.resource];
			const auto bytes = Binary(state, spv::OpShiftLeftLogical, u64,
			                          Unary(state, spv::OpUConvert, u64, dwords), ConstantU32(state, 2u));
			auto available   = Binary(state, spv::OpINotEqual, boolean, dwords, ConstantU32(state, 0u));
			auto last64      = Binary(state, spv::OpUDiv, u64,
			                          Binary(state, spv::OpISub, u64, bytes, ConstantU64(state, 1u)),
			                          Unary(state, spv::OpUConvert, u64,
			                                EmitUMax32(state, stride, ConstantU32(state, 1u))));
			if (static_add_tid) {
				const auto lane = Unary(state, spv::OpUConvert, u64, BufferLane(state));
				available = AndCondition(state, available,
				                         Binary(state, spv::OpUGreaterThanEqual, boolean, last64, lane));
				last64 = Binary(state, spv::OpISub, u64, last64, lane);
			}
			const auto fits_u32 = Binary(state, spv::OpULessThanEqual, boolean, last64, ConstantU64(state, UINT32_MAX));
			const auto last     = Select(state, u32, fits_u32, Unary(state, spv::OpUConvert, u32, last64),
			                             ConstantU32(state, UINT32_MAX));
			const auto limit = Select(state, u32, structured, last, ConstantU32(state, UINT32_MAX));
			return EmitterState::TableBounds::Records {limit, available};
		});
	}
	const uint64_t extent = uint64_t {mem.offset} + std::max(access_bytes, 1u);
	auto [offset, missing] = bounds.offsets.try_emplace({record->second.available, extent});
	if (missing) {
		offset->second = state.builder.InFunctionPrologue([&] {
			const auto not_structured = Unary(state, spv::OpLogicalNot, boolean, structured);
			if (extent > IR::BufferStrideMask) {
				return EmitterState::TableBounds::Offset {ConstantU32(state, UINT32_MAX), not_structured};
			}
			const auto required = static_cast<uint32_t>(extent);
			const auto fits = AndCondition(state, record->second.available,
			                               Binary(state, spv::OpUGreaterThanEqual, boolean, stride,
			                                      ConstantU32(state, required)));
			const auto allowed = Binary(state, spv::OpLogicalOr, boolean, not_structured, fits);
			const auto max_offset = Select(state, u32, structured,
			                               Binary(state, spv::OpISub, u32, stride, ConstantU32(state, required)),
			                               ConstantU32(state, UINT32_MAX));
			return EmitterState::TableBounds::Offset {max_offset, allowed};
		});
	}
	auto check = offset->second.allowed;
	if (index_arg != ConstantU32(state, 0)) {
		check = AndCondition(state, check,
		                     Binary(state, spv::OpULessThanEqual, boolean, index_arg, record->second.last));
	}
	if (voffset_arg != ConstantU32(state, 0)) {
		check = AndCondition(state, check,
		                     Binary(state, spv::OpULessThanEqual, boolean, voffset_arg, offset->second.max));
	}
	return payload != 0u ? AndCondition(state, payload, check) : check;
}

uint32_t BufferIndexInBounds(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             uint32_t payload_in_bounds, BufferAccessSize size = {},
                             BufferAddressArgs args = {}) {
	if (mem.kind != IR::ResourceKind::Buffer) return payload_in_bounds;
	auto& state = ctx.state;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto& sources = state.program.descriptor_sources;
	const bool structured = (buffer.packed_stride & IR::StructuredBufferBounds) != 0u;
	const auto binding = buffer.descriptor_index;
	const bool static_raw = (buffer.packed_stride & (IR::ExactBufferBounds | IR::BufferStrideMask | (1u << 14u))) ==
	                        IR::ExactBufferBounds;
	const auto live_raw = binding < state.memory_bounds.size() ? state.memory_bounds[binding].raw : 0u;
	const auto payload_bytes = size.dynamic != 0u ? size.dynamic : ConstantU32(state, size.bytes);
	const auto voffset_arg = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
	const auto soffset_arg = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
	const auto index_arg   = args.index != 0u ? args.index : ctx.Arg(inst, 1);
	const auto zero_u32 = ConstantU32(state, 0u);
	const bool has_dynamic_offset = args.dynamic_offset != 0u && args.dynamic_offset != zero_u32;
	uint32_t raw_in_bounds = 0u;
	if (!resource.physical && (static_raw || live_raw != 0u)) {
		const auto u32 = TypeU32(state);
		const auto boolean = TypeBool(state);
		const auto bytes = resource.byte_size;
		const auto offset = has_dynamic_offset
		    ? Binary(state, spv::OpIAdd, u32, voffset_arg, args.dynamic_offset)
		    : mem.offset == 0u ? voffset_arg
		    : voffset_arg == zero_u32 ? ConstantU32(state, mem.offset)
		    : Binary(state, spv::OpIAdd, u32, voffset_arg, ConstantU32(state, mem.offset));
		const auto offset_no_wrap = (has_dynamic_offset || (mem.offset != 0u && voffset_arg != zero_u32))
		                                ? Binary(state, spv::OpUGreaterThanEqual, boolean, offset, voffset_arg)
		                                : ConstantBool(state, true);
		const auto soffset = soffset_arg;
		if (!resource.non_uniform && binding < state.memory_bounds.size() &&
		    bytes == state.memory_byte_sizes[binding] && resource.byte_offset == state.memory_byte_offsets[binding] &&
		    soffset == zero_u32 && size.dynamic == 0u) {
			auto& bounds = state.memory_bounds[binding];
			if (bounds.raw_avail == 0u) {
				std::tie(bounds.raw_avail, bounds.raw_ge_offset) = state.builder.InFunctionPrologue([&] {
					const auto avail = Binary(state, spv::OpISub, u32, bytes, resource.byte_offset);
					const auto ge = Binary(state, spv::OpUGreaterThanEqual, boolean, bytes, resource.byte_offset);
					return std::pair {avail, ge};
				});
			}
			auto [entry, inserted] = bounds.raw_zero_soff_bounds.try_emplace(size.bytes, std::pair {0u, 0u});
			if (inserted) {
				entry->second = state.builder.InFunctionPrologue([&] {
					const auto avail_ok = AndCondition(state, bounds.raw_ge_offset,
					                                   Binary(state, spv::OpULessThanEqual, boolean,
					                                          payload_bytes, bounds.raw_avail));
					const auto max_off = Binary(state, spv::OpISub, u32, bounds.raw_avail, payload_bytes);
					return std::pair {avail_ok, max_off};
				});
			}
			const auto [avail_ok, max_offset] = entry->second;
			const auto off_ok = offset == zero_u32
			    ? avail_ok
			    : AndCondition(state, avail_ok,
			                   AndCondition(state, offset_no_wrap,
			                                Binary(state, spv::OpULessThanEqual, boolean, offset, max_offset)));
			raw_in_bounds = payload_in_bounds != 0u ? AndCondition(state, payload_in_bounds, off_ok) : off_ok;
		} else {
			const auto available = Binary(state, spv::OpISub, u32, bytes, resource.byte_offset);
			const auto after_soffset = Binary(state, spv::OpISub, u32, available, soffset);
			const auto max_offset = Binary(state, spv::OpISub, u32, after_soffset, payload_bytes);
			raw_in_bounds = AndCondition(state, payload_in_bounds, AndCondition(state,
			    AndCondition(state, Binary(state, spv::OpUGreaterThanEqual, boolean, bytes, resource.byte_offset),
			                 Binary(state, spv::OpULessThanEqual, boolean, soffset, available)),
			    AndCondition(state, Binary(state, spv::OpULessThanEqual, boolean, payload_bytes, after_soffset),
			                 AndCondition(state, offset_no_wrap,
			                              Binary(state, spv::OpULessThanEqual, boolean, offset, max_offset)))));
		}
		if (static_raw) return raw_in_bounds;
	}
	const auto bound_raw = [&](uint32_t ordinary) {
		return raw_in_bounds == 0u ? ordinary
		    : Select(state, TypeBool(state), live_raw, raw_in_bounds,
		             ordinary != 0u ? ordinary : ConstantBool(state, true));
	};
	const bool indexed = buffer.source < sources.size() &&
	    sources[buffer.source].indirect_descriptor &&
	    sources[buffer.source].indirect_descriptor->indexed;
	const auto live_bounds =
	    !indexed && state.program.table_mode && mem.resource < state.table_structured_bounds.size() &&
	            state.table_structured_bounds[mem.resource] != 0u
	        ? state.table_structured_bounds[mem.resource]
	        : (!indexed && binding < state.memory_bounds.size() ? state.memory_bounds[binding].structured : 0u);
	if (live_bounds != 0u && size.dynamic == 0u && !resource.non_uniform && !resource.physical &&
	    !has_dynamic_offset && args.index == 0u)
		return bound_raw(LiveBufferIndexInBounds(ctx, inst, mem, resource.element_bits, payload_in_bounds, size.bytes));
	if (live_bounds != 0u && state.program.table_mode && resource.physical && size.dynamic == 0u &&
	    !resource.non_uniform && !has_dynamic_offset &&
	    mem.resource < state.table_bounds.size() &&
	    (buffer.packed_stride & IR::RuntimeBufferAddressing) == 0u)
		return bound_raw(TableBufferIndexInBounds(ctx, mem, resource.element_bits, payload_in_bounds, size.bytes,
		                                          index_arg, voffset_arg));
	if (!structured && !indexed && live_bounds == 0u) return bound_raw(payload_in_bounds);
	const auto stride = BufferStrideValue(state, mem, buffer.packed_stride);
	const auto bytes = size.dynamic != 0u && !resource.physical ? resource.byte_size
	    : Binary(state, spv::OpIMul, TypeU32(state), resource.length, ConstantU32(state, resource.element_bits / 8u));
	const bool use_hoisted_max = !indexed && !resource.physical && !resource.non_uniform && size.dynamic != 0u &&
	    live_bounds != 0u && binding < state.memory_bounds.size() &&
	    state.memory_bounds[binding].struct_max_idx != 0u;
	const auto record_fits = [&](uint32_t record) {
		if (use_hoisted_max) {
			return Binary(state, spv::OpULessThanEqual, TypeBool(state), record,
			              state.memory_bounds[binding].struct_max_idx);
		}
		const auto available = Binary(state, spv::OpISub, TypeU32(state), bytes, resource.byte_offset);
		const auto last_byte = Unary(state, spv::OpUConvert, TypeU64(state),
		                             Binary(state, spv::OpISub, TypeU32(state), available, ConstantU32(state, 1u)));
		const auto record_bytes = Unary(state, spv::OpUConvert, TypeU64(state), EmitUMax32(state, stride, ConstantU32(state, 1u)));
		return Binary(state, spv::OpULessThanEqual, TypeBool(state),
		              Binary(state, spv::OpIMul, TypeU64(state), Unary(state, spv::OpUConvert, TypeU64(state), record),
		                     record_bytes),
		              last_byte);
	};
	auto index = index_arg;
	auto in_bounds = payload_in_bounds;
	if ((buffer.packed_stride & (1u << 20u)) != 0u ||
	    ((buffer.packed_stride & IR::RuntimeBufferAddressing) != 0u && state.memory_bounds[binding].add_tid != 0u)) {
		const auto original = index;
		const auto lane = (buffer.packed_stride & IR::RuntimeBufferAddressing) != 0u
		    ? RuntimeBufferLane(state, state.memory_bounds[binding]) : BufferLane(state);
		index = EmitAddU32(state, index, lane);
		in_bounds = AndCondition(state, in_bounds,
		                         Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), index, original));
	}
	const auto original_offset = voffset_arg;
	const auto offset = has_dynamic_offset
	    ? Binary(state, spv::OpIAdd, TypeU32(state), original_offset, args.dynamic_offset)
	    : mem.offset == 0u ? original_offset
	    : Binary(state, spv::OpIAdd, TypeU32(state), original_offset,
	             ConstantU32(state, mem.offset));
	if (mem.offset != 0u || has_dynamic_offset)
		in_bounds = AndCondition(state, in_bounds,
		                         Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), offset, original_offset));
	in_bounds = AndCondition(state, in_bounds,
	    AndCondition(state,
	        Binary(state, spv::OpUGreaterThan, TypeBool(state), bytes, resource.byte_offset),
	        record_fits(index)));
	if (!structured && live_bounds == 0u) return bound_raw(in_bounds);
	const auto offset_in_bounds = size.dynamic == 0u && size.bytes == 0u
	    ? Binary(state, spv::OpULessThan, TypeBool(state), offset, stride)
	    : AndCondition(state,
	        Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), stride, payload_bytes),
	        Binary(state, spv::OpULessThanEqual, TypeBool(state), offset,
	               Binary(state, spv::OpISub, TypeU32(state), stride, payload_bytes)));
	in_bounds = AndCondition(state, in_bounds, offset_in_bounds);
	if (live_bounds == 0u) return bound_raw(in_bounds);
	return bound_raw(Select(state, TypeBool(state), live_bounds, in_bounds,
	                        payload_in_bounds != 0u ? payload_in_bounds : ConstantBool(state, true)));
}

uint32_t StorageBufferElementInBounds(EmitterState& state, const IR::MemoryInfo& mem,
                                      const MemoryResourceAccess& resource, uint32_t index) {
	if (mem.kind == IR::ResourceKind::Buffer) {
		const auto& buffer = state.program.info.buffers[mem.resource];
		const auto binding = buffer.descriptor_index;
		if (binding < state.memory_bounds.size() && state.memory_bounds[binding].relaxed != 0u && !resource.physical) {
			auto& bounds = state.memory_bounds[binding];
			if (resource.non_uniform)
				return Binary(state, spv::OpLogicalOr, TypeBool(state), bounds.relaxed, EmitMemoryElementInBounds(state, resource, index));
			const auto shift = std::countr_zero(resource.element_bits / 8u);
			auto& limit = bounds.elements[shift];
			if (limit == 0u) {
				limit = state.builder.InFunctionPrologue([&] {
					const auto length = Binary(state, spv::OpShiftRightLogical, TypeU32(state), state.memory_byte_sizes[binding],
					                           ConstantU32(state, shift));
					if (shift != 0) return Select(state, TypeU32(state), bounds.relaxed, ConstantU32(state, UINT32_MAX), length);
					return Select(state, TypeU64(state), bounds.relaxed, ConstantU64(state, uint64_t{1} << 32u),
					              Unary(state, spv::OpUConvert, TypeU64(state), length));
				});
			}
			const auto element = shift != 0 ? index : Unary(state, spv::OpUConvert, TypeU64(state), index);
			return Binary(state, spv::OpULessThan, TypeBool(state), element, limit);
		}
		if ((buffer.packed_stride & IR::ExactBufferBounds) != 0u)
			return EmitMemoryElementInBounds(state, resource, index);
	}
	return EmitStorageElementInBounds(state, resource, index);
}

static bool CanSpeculateRead(const EmitterState& state, const MemoryResourceAccess& resource) {
	const bool coherent = (resource.memory_access & spv::MemoryAccessVolatileMask) != 0;
	if (coherent || resource.non_uniform || resource.object_pointer == 0u) {
		return false;
	}
	if (resource.physical) {
		return resource.speculative_read && resource.element_bits <= 32u &&
		       (resource.kind == IR::ResourceKind::Buffer || resource.kind == IR::ResourceKind::ScalarBuffer);
	}
	if (resource.kind == IR::ResourceKind::ScalarBuffer && resource.speculative_read && resource.element_bits <= 32u) {
		return true;
	}
	return resource.kind == IR::ResourceKind::Lds && state.lds_storage_class == spv::StorageClassWorkgroup;
}

static GuardStrategy LoadGuardStrategy(const EmitterState& state,
                                       const MemoryResourceAccess& resource) {
	if (CanSpeculateRead(state, resource)) {
		return GuardStrategy::Select;
	}
	const bool robust_kind =
	    resource.kind == IR::ResourceKind::Buffer || resource.kind == IR::ResourceKind::ScalarBuffer;
	const bool coherent = (resource.memory_access & spv::MemoryAccessVolatileMask) != 0;
	return state.profile.select_guarded_loads && state.profile.robust_buffer_access && robust_kind &&
	               resource.speculative_read && resource.object_pointer != 0u && !resource.physical &&
	               !resource.non_uniform && !coherent
	           ? GuardStrategy::Select
	           : GuardStrategy::Branch;
}

static GuardStrategy AccessGuardStrategy(const EmitterState& state, const IR::MemoryInfo& mem) {
	if ((!state.profile.select_guarded_loads && state.profile.robust_buffer_access) ||
	    state.program.table_mode || mem.kind != IR::ResourceKind::Buffer || mem.coherent ||
	    mem.resource >= state.program.info.buffers.size()) {
		return GuardStrategy::Branch;
	}
	const auto& info = state.program.info.buffers[mem.resource];
	return !info.written && !info.atomic && info.indirect_root != mem.resource
	           ? GuardStrategy::Select
	           : GuardStrategy::Branch;
}

constexpr uint32_t SafeSpeculativeElement = 0u;

static uint32_t SpeculativeElementIndex(EmitterState& state, GuardStrategy strategy,
                                        uint32_t in_bounds, uint32_t index) {
	if (strategy != GuardStrategy::Select || in_bounds == ConstantBool(state, true) ||
	    in_bounds == ConstantBool(state, false)) {
		return index;
	}
	return Select(state, TypeU32(state), in_bounds, index,
	              ConstantU32(state, SafeSpeculativeElement));
}

uint32_t LoadWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, BufferAddressArgs args = {}) {
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset, args);
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource,
	                                           StorageBufferElementInBounds(ctx.state, mem, resource, index),
	                                           {.bytes = 4u}, args);
	const auto strategy = LoadGuardStrategy(ctx.state, resource);
	if (strategy == GuardStrategy::Select) {
		const bool robust_ssbo = ctx.state.profile.robust_buffer_access && !resource.physical &&
		                         resource.kind == IR::ResourceKind::Buffer;
		const auto safe = robust_ssbo ? index : SpeculativeElementIndex(ctx.state, strategy, in_bounds, index);
		return EmitGuardedValue(ctx.state, strategy, in_bounds, ValueShape {TypeU32(ctx.state), 1u},
		                        ConstantU32(ctx.state, 0),
		                        [&]() { return LoadWordInBounds(ctx, resource, safe); });
	}
	if (resource.speculative_read &&
	    mem.kind == IR::ResourceKind::Buffer && !resource.physical && !resource.non_uniform &&
	    !mem.coherent && resource.object_pointer != 0u && resource.element_bits <= 32u) {
		if (ctx.state.profile.robust_buffer_access) {
			return Select(ctx.state, TypeU32(ctx.state), in_bounds, LoadWordInBounds(ctx, resource, index),
			              ConstantU32(ctx.state, 0));
		}
		const auto safe = SpeculativeElementIndex(ctx.state, GuardStrategy::Select, in_bounds, index);
		return EmitGuardedValue(ctx.state, GuardStrategy::Select, in_bounds, ValueShape {TypeU32(ctx.state), 1u},
		                        ConstantU32(ctx.state, 0),
		                        [&]() { return LoadWordInBounds(ctx, resource, safe); });
	}
	return EmitValueOrZeroIfCondition(ctx.state, in_bounds, [&]() { return LoadWordInBounds(ctx, resource, index); });
}

inline bool HasPrivateArrays(const EmitterState& state) {
	return state.scratch_storage_class == spv::StorageClassPrivate || state.lds_storage_class == spv::StorageClassPrivate;
}
bool IsPrivateArray(const EmitterState& state, const MemoryResourceAccess& resource);
uint32_t LoadPrivateArray(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                          uint32_t valid);
void StorePrivateArray(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t valid, uint32_t data);

uint32_t LoadWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	if (HasPrivateArrays(ctx.state) && (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Scratch)) {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		if (IsPrivateArray(ctx.state, resource)) {
			const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
			return LoadPrivateArray(ctx, resource, index,
			                        AndCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1),
			                                     EmitMemoryElementInBounds(ctx.state, resource, index)));
		}
	}
	return EmitGuardedValue(ctx.state, AccessGuardStrategy(ctx.state, mem),
	                        ctx.Arg(inst, inst.NumArgs() - 1), ValueShape {TypeU32(ctx.state), 1u},
	                        ConstantU32(ctx.state, 0), [&]() {
		                        const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		                        return LoadWordPrepared(ctx, inst, mem, resource);
	                        });
}

uint32_t LoadSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                             const MemoryResourceAccess& resource, uint32_t bits) {
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource,
	                                           StorageBufferElementInBounds(ctx.state, mem, resource, index),
	                                           {.bytes = bits / 8u});
	const auto strategy    = LoadGuardStrategy(ctx.state, resource);
	const bool robust_ssbo = strategy == GuardStrategy::Select && ctx.state.profile.robust_buffer_access &&
	                         !resource.physical && resource.kind == IR::ResourceKind::Buffer;
	const auto safe        = robust_ssbo ? index : SpeculativeElementIndex(ctx.state, strategy, in_bounds, index);
	return EmitGuardedValue(ctx.state, strategy, in_bounds, ValueShape {TypeU32(ctx.state), 1u},
	                        ConstantU32(ctx.state, 0),
	                        [&]() { return LoadSubwordInBounds(ctx, resource, address, safe, bits); });
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index) {
	return EmitAccessLoad(ctx.state, TypeU32(ctx.state), EmitMemoryElementPointer(ctx.state, resource, index),
	                      resource);
}

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits) {
	uint32_t value;
	if (resource.element_bits < 32u) {
		const auto loaded = EmitAccessLoad(ctx.state, ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type,
		                                   EmitMemoryElementPointer(ctx.state, resource, index), resource);
		value = Unary(ctx.state, spv::OpUConvert, TypeU32(ctx.state), loaded);
	} else {
		const auto word = LoadWordInBounds(ctx, resource, index);
		const auto byte = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
		                         ConstantU32(ctx.state, 3));
		const auto shift = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state), byte,
		                          ConstantU32(ctx.state, 3));
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
		               Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), word, shift),
		               ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu));
	}
	return value;
}

uint32_t LoadSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                     uint32_t bits) {
	return EmitGuardedValue(ctx.state, AccessGuardStrategy(ctx.state, mem),
	                        ctx.Arg(inst, inst.NumArgs() - 1), ValueShape {TypeU32(ctx.state), 1u},
	                        ConstantU32(ctx.state, 0), [&]() {
		                        const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		                        return LoadSubwordPrepared(ctx, inst, mem, resource, bits);
	                        });
}

Prospero::BufferFormat BufferFormat(const ValueEmitContext& ctx, const IR::MemoryInfo& mem) {
	return mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
	                 : StorageBufferFormat(ctx.state, mem);
}

IR::MemoryInfo RebaseRawComponent(IR::MemoryInfo mem, uint32_t component) {
	mem.offset += component * 4u;
	mem.data_dwords     = 1u;
	mem.component_index = component;
	return mem;
}

using Format::FormattedSource;
using Format::FormattedSourceKind;

FormattedSource ResolveFormattedSource(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                       const Format::BufferFormatInfo& info,
                                       uint32_t                        output_component) {
	if (mem.typed) {
		return output_component < info.component_count
		           ? FormattedSource {FormattedSourceKind::Memory, output_component}
		           : FormattedSource {};
	}
	const auto selector = GetDstSel(ctx.state.program.info.buffers[mem.resource].descriptor_swizzle,
	                                output_component);
	const auto source = Format::ResolveFormattedSource(info, selector);
	if (source.kind == FormattedSourceKind::Invalid) {
		ExitDescriptorBindingFailure(ctx.state, IR::DescriptorBindingKind::Buffers, mem.resource,
		                             "buffer descriptor has reserved dst_sel");
	}
	return source;
}

uint32_t FormattedConstant(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                           FormattedSourceKind kind) {
	return ConstantU32(ctx.state, Format::FormattedConstantBits(info, kind));
}

template <typename LoadWordFn, typename LoadSubwordFn>
uint32_t LoadFormattedComponent(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                                FormattedSource source, LoadWordFn&& load_word,
                                LoadSubwordFn&& load_subword) {
	if (source.kind != FormattedSourceKind::Memory) {
		return FormattedConstant(ctx, info, source.kind);
	}
	const auto component = source.component;
	const auto bits      = info.component_bits[component];
	auto raw = info.packed_bitfield || bits == 32u ? load_word(component)
	                                                : load_subword(component, bits);
	if (info.packed_bitfield || (bits < 32u && IsSignedFormatComponent(info.type))) {
		const auto type =
		    IsSignedFormatComponent(info.type) ? TypeI32(ctx.state) : TypeU32(ctx.state);
		const auto source_value =
		    type == TypeI32(ctx.state) ? Unary(ctx.state, spv::OpBitcast, type, raw) : raw;
		const auto extracted = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(IsSignedFormatComponent(info.type) ? spv::OpBitFieldSExtract
		                                                                 : spv::OpBitFieldUExtract,
		                              type, extracted, source_value,
		                              ConstantU32(ctx.state, info.packed_bitfield
		                                                         ? info.component_bit_offset[component]
		                                                         : 0u),
		                              ConstantU32(ctx.state, bits));
		raw = type == TypeI32(ctx.state)
		          ? Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), extracted)
		          : extracted;
	}
	return NormalizeFormatComponent(ctx.state, info, component, raw);
}

void StoreSubwordInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t address, uint32_t index,
                          uint32_t bits, uint32_t data) {
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	if (resource.element_bits < 32u) {
		EmitAccessStore(ctx.state, pointer,
		                Unary(ctx.state, spv::OpUConvert, ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type,
		                      data),
		                resource);
		return;
	}
	const auto shift   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
	                                   ConstantU32(ctx.state, 3)),
	                            ConstantU32(ctx.state, 3));
	const auto mask    = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu), shift);
	const auto value   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), data,
	                                   ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu)),
	                            shift);
	const auto merge   = [&](uint32_t old) {
		return Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), old,
		                     Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), mask)),
		              value);
	};
	if (mem.kind == IR::ResourceKind::Scratch) {
		const auto old = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), old, pointer);
		ctx.state.builder.AddFunction(spv::OpStore, pointer, merge(old));
	} else {
		AtomicUpdate(ctx.state, pointer, mem.kind, merge);
	}
}

void StoreSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t bits, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	const auto in_bounds = resource.element_bits < 32u
	                           ? StorageBufferElementInBounds(ctx.state, mem, resource, index)
	                           : EmitMemoryElementInBounds(ctx.state, resource, index);
	EmitIfCondition(ctx.state, BufferIndexInBounds(ctx, inst, mem, resource, in_bounds,
	                                            {.bytes = bits / 8u}), [&]() {
		StoreSubwordInBounds(ctx, mem, resource, address, index, bits, data);
	});
}

void StoreSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem, uint32_t bits) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreSubwordPrepared(ctx, inst, selected, resource, bits, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

void StoreWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t data) {
	EmitAccessStore(ctx.state, EmitMemoryElementPointer(ctx.state, resource, index), data, resource);
}

bool IsPrivateArray(const EmitterState& state, const MemoryResourceAccess& resource) {
	return (resource.kind == IR::ResourceKind::Scratch && state.scratch_storage_class == spv::StorageClassPrivate) ||
	       (resource.kind == IR::ResourceKind::Lds && state.lds_storage_class == spv::StorageClassPrivate);
}

uint32_t PrivateArraySafeIndex(EmitterState& state, const MemoryResourceAccess& resource, uint32_t index) {
	return EmitUMin32(state, index,
	                  Binary(state, spv::OpISub, TypeU32(state), resource.length, ConstantU32(state, 1u)));
}

uint32_t LoadPrivateArray(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                          uint32_t valid) {
	auto&      state = ctx.state;
	const auto value = LoadWordInBounds(ctx, resource, PrivateArraySafeIndex(state, resource, index));
	return Select(state, TypeU32(state), valid, value, ConstantU32(state, 0));
}

void StorePrivateArray(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t valid, uint32_t data) {
	auto&      state = ctx.state;
	const auto safe  = PrivateArraySafeIndex(state, resource, index);
	const auto old   = LoadWordInBounds(ctx, resource, safe);
	StoreWordInBounds(ctx, resource, safe, Select(state, TypeU32(state), valid, data, old));
}

template <typename Fn>
void ForEachLocalFlatAccess(ValueEmitContext& ctx, const IR::Inst& inst, Fn&& emit) {
	auto& state = ctx.state;
	auto mem = ctx.Memory(inst);
	auto high = ctx.Arg(inst, 2);
	const auto low = AddAddressOffset(state, mem, ctx.Arg(inst, 1), high);
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), low, ConstantU32(state, 2));
	const auto aligned = Binary(state, spv::OpIEqual, TypeBool(state), ConstantU32(state, 0),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 3)));
	for (const auto kind: {IR::ResourceKind::Scratch, IR::ResourceKind::Lds}) {
		mem.kind = kind;
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto aperture = kind == IR::ResourceKind::Scratch ? Decoder::PrivateApertureHigh
		                                                       : Decoder::SharedApertureHigh;
		const auto selected = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, aperture));
		const auto valid = AndCondition(state, aligned,
		    AndCondition(state, selected, EmitMemoryElementInBounds(state, resource, index)));
		emit(resource, index, valid);
	}
}

uint32_t LoadLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto private_array = [&](IR::ResourceKind kind) {
		auto mem = ctx.Memory(inst);
		mem.kind = kind;
		return IsPrivateArray(ctx.state, PrepareMemoryResourceAccess(ctx.state, mem));
	};
	if (HasPrivateArrays(ctx.state) && private_array(IR::ResourceKind::Scratch) && private_array(IR::ResourceKind::Lds)) {
		const auto exec   = ctx.Arg(inst, inst.NumArgs() - 1);
		uint32_t   result = 0;
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			const auto value = LoadPrivateArray(ctx, resource, index, AndCondition(ctx.state, exec, valid));
			result = result == 0 ? value : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), result, value);
		});
		return result;
	}
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		uint32_t result = 0;
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			const auto value = EmitValueOrZeroIfCondition(ctx.state, valid, [&]() {
				return LoadWordInBounds(ctx, resource, index);
			});
			result = result == 0 ? value : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), result, value);
		});
		return result;
	});
}

void StoreLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto private_array = [&](IR::ResourceKind kind) {
		auto mem = ctx.Memory(inst);
		mem.kind = kind;
		return IsPrivateArray(ctx.state, PrepareMemoryResourceAccess(ctx.state, mem));
	};
	if (HasPrivateArrays(ctx.state) && private_array(IR::ResourceKind::Scratch) && private_array(IR::ResourceKind::Lds)) {
		const auto exec = ctx.Arg(inst, inst.NumArgs() - 1);
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			StorePrivateArray(ctx, resource, index, AndCondition(ctx.state, exec, valid),
			                  ctx.Arg(inst, inst.NumArgs() - 2));
		});
		return;
	}
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			EmitIfCondition(ctx.state, valid, [&]() {
				StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, inst.NumArgs() - 2));
			});
		});
	});
}

void EmitLdsStoreLastLane(EmitterState& state, uint32_t pointer, uint32_t index, uint32_t data,
                          const MemoryResourceAccess& resource) {
	const auto scope       = ConstantU32(state, spv::ScopeSubgroup);
	const auto shared      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformAllEqual, TypeBool(state), shared, scope, index);
	const auto shared_blk  = state.builder.AllocateId();
	const auto general_blk = state.builder.AllocateId();
	const auto merge_blk   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_blk, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, shared, shared_blk, general_blk);
	EmitLabel(state, shared_blk);
	const auto ballot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot, scope,
	                          ConstantBool(state, true));
	const auto last = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallotFindMSB, TypeU32(state), last, scope, ballot);
	const auto is_last =
	    Binary(state, spv::OpIEqual, TypeBool(state), EmitSubgroupLocalInvocationId(state), last);
	EmitIfCondition(state, is_last, [&]() { EmitAccessStore(state, pointer, data, resource); });
	state.builder.AddFunction(spv::OpBranch, merge_blk);
	EmitLabel(state, general_blk);
	EmitAccessStore(state, pointer, data, resource);
	state.builder.AddFunction(spv::OpBranch, merge_blk);
	EmitLabel(state, merge_blk);
}

void StoreWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t data, BufferAddressArgs args = {},
                       uint32_t active = 0u) {
	if (resource.object_pointer == 0u) return;
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset, args);
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource,
	    StorageBufferElementInBounds(ctx.state, mem, resource, index), {.bytes = 4u}, args);
	const auto guard = active != 0u ? AndCondition(ctx.state, active, in_bounds) : in_bounds;
	EmitIfCondition(ctx.state, guard, [&]() {
		if (resource.kind == IR::ResourceKind::Lds && ctx.state.lds_last_lane_stores) {
			EmitLdsStoreLastLane(ctx.state, EmitMemoryElementPointer(ctx.state, resource, index), index,
			                     data, resource);
		} else {
			StoreWordInBounds(ctx, resource, index, data);
		}
	});
}

void StoreWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	if (mem.kind == IR::ResourceKind::Lds) {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		if (resource.object_pointer == 0u) return;
		const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
		const auto in_bounds = EmitMemoryElementInBounds(ctx.state, resource, index);
		const auto active = AndCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), in_bounds);
		if (HasPrivateArrays(ctx.state) && IsPrivateArray(ctx.state, resource)) {
			StorePrivateArray(ctx, resource, index, active, ctx.Arg(inst, inst.NumArgs() - 2));
			return;
		}
		const auto safe_index = Select(ctx.state, TypeU32(ctx.state), in_bounds, index, ConstantU32(ctx.state, 0));
		const auto pointer = EmitMemoryElementPointer(ctx.state, resource, safe_index);
		const auto data = ctx.Arg(inst, inst.NumArgs() - 2);
		EmitIfCondition(ctx.state, active, [&]() {
			if (ctx.state.lds_last_lane_stores) {
				EmitLdsStoreLastLane(ctx.state, pointer, index, data, resource);
			} else {
				EmitAccessStore(ctx.state, pointer, data, resource);
			}
		});
		return;
	}
	if (HasPrivateArrays(ctx.state) && mem.kind == IR::ResourceKind::Scratch) {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		if (IsPrivateArray(ctx.state, resource)) {
			const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
			StorePrivateArray(ctx, resource, index,
			                  AndCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1),
			                               EmitMemoryElementInBounds(ctx.state, resource, index)),
			                  ctx.Arg(inst, inst.NumArgs() - 2));
			return;
		}
	}
	const bool direct = mem.kind != IR::ResourceKind::Buffer ||
	                    (mem.resource < ctx.state.program.info.buffers.size() &&
	                     ctx.state.program.info.buffers[mem.resource].indirect_root != mem.resource);
	if (direct) {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreWordPrepared(ctx, inst, selected, resource, ctx.Arg(inst, inst.NumArgs() - 2), {},
			                  ctx.Arg(inst, inst.NumArgs() - 1));
		});
		return;
	}
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreWordPrepared(ctx, inst, selected, resource, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

template <typename Fn>
uint32_t EmitAtomicAccess(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& operation) {
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	auto index = DwordIndex(ctx, inst, mem);
	if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
		index = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), index,
		               ConstantU32(ctx.state, 0x3fffu));
	}
	const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
	const auto in_bounds = BufferIndexInBounds(
	    ctx, inst, mem, resource, EmitMemoryElementInBounds(ctx.state, resource, index), {.bytes = 4u});
	return EmitValueOrZeroIfCondition(ctx.state, AndCondition(ctx.state, active, in_bounds), [&]() {
		const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
		if (ctx.state.split_hints != nullptr && ctx.state.unordered_update && mem.kind == IR::ResourceKind::Lds) {
			ctx.state.split_hints->unordered_updates.emplace_back(pointer, *ctx.state.unordered_update);
		}
		return operation(pointer);
	});
}

template <typename Fn>
uint32_t EmitAtomicUpdate(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& replacement) {
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		return AtomicUpdate(ctx.state, pointer, mem.kind, [&](uint32_t old) {
			return replacement(ctx.state, old, value);
		});
	});
}

uint32_t AtomicIncrement(EmitterState& state, uint32_t old, uint32_t limit) {
	const auto wrap = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), old, limit);
	const auto next = Binary(state, spv::OpIAdd, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, ConstantU32(state, 0), next);
}

uint32_t AtomicDecrement(EmitterState& state, uint32_t old, uint32_t limit) {
	const auto zero  = Binary(state, spv::OpIEqual, TypeBool(state), old, ConstantU32(state, 0));
	const auto above = Binary(state, spv::OpUGreaterThan, TypeBool(state), old, limit);
	const auto wrap  = Binary(state, spv::OpLogicalOr, TypeBool(state), zero, above);
	const auto next  = Binary(state, spv::OpISub, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, limit, next);
}

struct PreparedFormattedMemory {
	Format::BufferFormatInfo info;
	MemoryResourceAccess     resource;
	uint32_t                 base        = 0;
	uint32_t                 in_bounds   = 0;
	bool                     speculative = false;
};

bool ExactVertexFetch(const EmitterState& state, const IR::MemoryInfo& mem) {
	return state.program.stage == ShaderType::Vertex && mem.kind == IR::ResourceKind::Buffer && mem.formatted && mem.idxen;
}

uint32_t FormattedElementAlignment(const Format::BufferFormatInfo& info, bool vertex_fetch) {
	const auto unit = vertex_fetch && !info.packed_bitfield ? info.component_bits[0] / 8u : info.byte_size;
	return std::max(1u, std::min(4u, unit));
}

PreparedFormattedMemory PrepareFormattedMemory(ValueEmitContext& ctx, const IR::Inst& inst,
                                               const IR::MemoryInfo& mem,
                                               const MemoryResourceAccess& resource,
                                               const Format::BufferFormatInfo& info) {
	PreparedFormattedMemory plan;
	plan.info      = info;
	plan.resource  = resource;
	const auto start = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto end = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), start,
	                        ConstantU32(ctx.state, info.byte_size - 1u));
	const auto last_index = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), end,
	                               ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	plan.in_bounds = BufferIndexInBounds(ctx, inst, mem, resource, AndCondition(
	    ctx.state, Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), end, start),
	    EmitMemoryElementInBounds(ctx.state, plan.resource, last_index)),
	    {.bytes = info.byte_size});
	plan.base = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), start,
	                   ConstantU32(ctx.state, ~(FormattedElementAlignment(info, ExactVertexFetch(ctx.state, mem)) - 1u)));
	return plan;
}

std::pair<uint32_t, uint32_t> FormattedComponentAddress(EmitterState& state,
                                                       const PreparedFormattedMemory& plan,
                                                       uint32_t component) {
	const auto offset = Format::GetFormatComponentByteOffset(plan.info, component);
	const auto address = offset == 0u ? plan.base : Binary(
	    state, spv::OpIAdd, TypeU32(state), plan.base, ConstantU32(state, offset));
	const auto element_shift = std::countr_zero(plan.resource.element_bits / 8u);
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                          ConstantU32(state, element_shift));
	if (plan.speculative) {
		return {address, SpeculativeElementIndex(state, GuardStrategy::Select, plan.in_bounds, index)};
	}
	return {address, index};
}

uint32_t LoadFormattedInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                               const PreparedFormattedMemory& plan, uint32_t output_component) {
	return LoadFormattedComponent(
	    ctx, plan.info, ResolveFormattedSource(ctx, mem, plan.info, output_component),
	    [&](uint32_t component) {
		    return LoadWordInBounds(ctx, plan.resource,
		                            FormattedComponentAddress(ctx.state, plan, component).second);
	    },
	    [&](uint32_t component, uint32_t bits) {
		    const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
		    return LoadSubwordInBounds(ctx, plan.resource, address, index, bits);
	    });
}

uint32_t ConstructU32Composite(EmitterState& state, uint32_t components,
                               const std::array<uint32_t, 4>& values) {
	if (components == 1u) return values[0];
	const auto            result = state.builder.AllocateId();
	std::vector<uint32_t> words {spv::OpCompositeConstruct, TypeU32Composite(state, components),
	                             result};
	words.insert(words.end(), values.begin(), values.begin() + components);
	state.builder.AddFunction(words);
	return result;
}

std::array<uint32_t, 4> FormattedOutOfBoundsComponents(ValueEmitContext& ctx,
                                                       const IR::MemoryInfo& mem,
                                                       const PreparedFormattedMemory& plan,
                                                       uint32_t components) {
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; component++) {
		const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
		values[component] = FormattedConstant(ctx, plan.info, source.kind);
	}
	return values;
}

uint32_t FormattedOutOfBoundsValue(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                   const PreparedFormattedMemory& plan, uint32_t components) {
	return ConstructU32Composite(ctx.state, components,
	                             FormattedOutOfBoundsComponents(ctx, mem, plan, components));
}

uint32_t SelectFormattedComponents(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                   const PreparedFormattedMemory& plan, uint32_t count) {
	auto&      state        = ctx.state;
	const auto fallbacks    = FormattedOutOfBoundsComponents(ctx, mem, plan, count);
	auto       speculative  = plan;
	speculative.speculative = true;
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < count; component++) {
		values[component] = EmitGuardedValue(
		    state, GuardStrategy::Select, plan.in_bounds, ValueShape {TypeU32(state), 1u},
		    fallbacks[component],
		    [&]() { return LoadFormattedInBounds(ctx, mem, speculative, component); });
	}
	return ConstructU32Composite(state, count, values);
}

uint32_t GuardFormattedRecord(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                              const PreparedFormattedMemory& plan,
                              const MemoryResourceAccess& resource, uint32_t count) {
	auto& state = ctx.state;
	if (resource.object_pointer == 0u) return FormattedOutOfBoundsValue(ctx, mem, plan, count);
	if (LoadGuardStrategy(state, resource) == GuardStrategy::Select) {
		return SelectFormattedComponents(ctx, mem, plan, count);
	}
	return EmitValueOrDefaultIfCondition(
	    state, plan.in_bounds, TypeU32Composite(state, count),
	    FormattedOutOfBoundsValue(ctx, mem, plan, count), [&]() {
		    std::array<uint32_t, 4> values {};
		    for (uint32_t component = 0; component < count; component++) {
			    values[component] = LoadFormattedInBounds(ctx, mem, plan, component);
		    }
		    return ConstructU32Composite(state, count, values);
	    });
}

uint32_t LoadFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                               const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                               const Format::BufferFormatInfo& info, uint32_t components) {
	auto&      state = ctx.state;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = resource.object_pointer == 0u ? PreparedFormattedMemory{.info = info}
	                                              : PrepareFormattedMemory(ctx, inst, mem, resource, info);
	const auto value = GuardFormattedRecord(ctx, mem, plan, resource, count);
	if (mem.data_bits != 16u) return value;
	const bool integer = info.type == Format::ComponentType::Uint ||
	                     info.type == Format::ComponentType::Sint;
	const auto scalar = [&](uint32_t component) {
		if (component >= count) return integer ? ConstantU32(state, 0u) : ConstantF32(state, 0);
		auto result = value;
		if (count != 1u) {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result, value,
			                          component);
		}
		if (info.type == Format::ComponentType::Uint) {
			return EmitUMin32(state, result, ConstantU32(state, 0xffffu));
		}
		if (info.type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(state, result, ConstantU32(state, 0xffff8000u));
			return EmitSMin32(state, lower, ConstantU32(state, 0x7fffu));
		}
		return EmitBitCastF32U32(state, result);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; word++) {
		const auto low  = scalar(word * 2u);
		const auto high = scalar(word * 2u + 1u);
		if (integer) {
			packed[word] = Binary(
			    state, spv::OpBitwiseOr, TypeU32(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), high, ConstantU32(state, 16u)));
		} else {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
			                          low, high);
			packed[word] = EmitPackHalf2x16(state, pair);
		}
	}
	return ConstructU32Composite(state, components, packed);
}

void StoreFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             const Format::BufferFormatInfo& info, uint32_t data,
                             uint32_t components) {
	if (resource.object_pointer == 0u) return;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = PrepareFormattedMemory(ctx, inst, mem, resource, info);
	EmitIfCondition(ctx.state, plan.in_bounds, [&]() {
		auto packed = ConstantU32(ctx.state, 0);
		for (uint32_t component = 0; component < info.component_count; component++) {
			auto value = ConstantU32(ctx.state, 0);
			if (component < count) {
				const auto word = mem.data_bits == 16u ? component / 2u : component;
				value = data;
				if (components != 1u) {
					value = ctx.state.builder.AllocateId();
					ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
					                              value, data, word);
				}
				if (mem.data_bits == 16u && (component & 1u) != 0u)
					value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
					               ConstantU32(ctx.state, 16u));
			}
			value = EncodeFormattedStoreComponent(ctx.state, info, component, value, mem.data_bits);
			const auto bits = info.component_bits[component];
			if (info.packed_bitfield) {
				packed = EmitBitFieldInsert(
				    ctx.state, packed, value,
				    ConstantU32(ctx.state, info.component_bit_offset[component]),
				    ConstantU32(ctx.state, bits));
			} else {
				const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
				if (bits == 8u || bits == 16u) {
					StoreSubwordInBounds(ctx, mem, plan.resource, address, index, bits, value);
				} else {
					StoreWordInBounds(ctx, plan.resource, index, value);
				}
			}
		}
		if (info.packed_bitfield) {
			StoreWordInBounds(ctx, plan.resource,
			                  FormattedComponentAddress(ctx.state, plan, 0u).second, packed);
		}
	});
}

uint32_t LoadGroupedIndirectScalar(ValueEmitContext& ctx, const BdaGroupPlan& plan, uint32_t base, uint32_t offset,
                                   uint32_t size) {
	auto&      state = ctx.state;
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	const auto dword = ConstantU64(state, sizeof(uint32_t));
	auto       found = ctx.bda_groups.find(plan.leader);
	if (found == ctx.bda_groups.end() || found->second.epoch != state.block_epoch) {
		const auto first_offset =
		    plan.low == plan.delta
		        ? offset
		        : Binary(state, spv::OpIAdd, u64, offset, ConstantU64(state, static_cast<uint64_t>(plan.low - plan.delta)));
		const auto active =
		    Binary(state, spv::OpULessThanEqual, boolean, Binary(state, spv::OpIAdd, u64, first_offset, dword), size);
		const auto room = Binary(state, spv::OpBitwiseAnd, u64,
		                         Binary(state, spv::OpISub, u64, Binary(state, spv::OpISub, u64, size, dword), first_offset),
		                         ConstantU64(state, ~uint64_t {3}));
		const auto span = ConstantU64(state, static_cast<uint64_t>(plan.high - plan.low));
		BdaGroupPointers group {.epoch = state.block_epoch, .delta = plan.delta};
		group.byte       = ConstantU32(state, 0);
		group.unaligned  = ConstantBool(state, false);
		group.last_delta = Unary(state, spv::OpUConvert, u32,
		                         Select(state, u64,
		                                AndCondition(state, active, Binary(state, spv::OpULessThan, boolean, room, span)),
		                                room, Select(state, u64, active, span, ConstantU64(state, 0))));
		found = ctx.bda_groups
		            .insert_or_assign(plan.leader, EmitBdaGroupPointers(state, group, Binary(state, spv::OpIAdd, u64, base, first_offset),
		                                                                active))
		            .first;
	}
	const auto& group = found->second;
	const auto  rel   = static_cast<uint32_t>(plan.delta - plan.low);
	return EmitValueOrDefaultIfCondition(
	    state, Binary(state, spv::OpULessThanEqual, boolean, Binary(state, spv::OpIAdd, u64, offset, dword), size), u32,
	    ConstantU32(state, 0), [&]() {
		    return LoadBdaPointerDword(ctx, BdaGroupDwordPointer(state, group, rel), false, MissingBdaDword(state));
	    });
}

uint32_t LoadIndirectScalarBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state  = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto  word1  = ctx.Arg(handle, 1);
	const auto  stride = EmitBitFieldUExtract(state, word1, ConstantU32(state, 16),
	                                         ConstantU32(state, 14));
	const auto  size   = Binary(state, spv::OpIMul, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  EmitUMax32(state, stride, ConstantU32(state, 1))),
	                            Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(handle, 2)));
	const auto  offset = Binary(state, spv::OpIAdd, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                                         ctx.Arg(inst, 1), ConstantU32(state, ~3u))),
	                            ConstantU64(state, ctx.Memory(inst).offset & ~3u));
	const auto  end =
	    Binary(state, spv::OpIAdd, TypeU64(state), offset, ConstantU64(state, sizeof(uint32_t)));
	const auto scalar_address = [&]() {
		const auto base = PackU64(state,
		                          Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                                 ctx.Arg(handle, 0), ConstantU32(state, ~3u)),
		                          Binary(state, spv::OpBitwiseAnd, TypeU32(state), word1,
		                                 ConstantU32(state, 0xffffu)));
		return Binary(state, spv::OpIAdd, TypeU64(state), base, offset);
	};
	if (const auto* group = FindBdaGroup(state, inst); group != nullptr) {
		const auto base = PackU64(state,
		                          Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(handle, 0), ConstantU32(state, ~3u)),
		                          Binary(state, spv::OpBitwiseAnd, TypeU32(state), word1, ConstantU32(state, 0xffffu)));
		return LoadGroupedIndirectScalar(ctx, *group, base, offset, size);
	}
	return LoadBdaDwordIf(ctx, Binary(state, spv::OpULessThanEqual, TypeBool(state), end, size),
	                      scalar_address());
}

struct IndirectBufferAccess {
	uint32_t address;
	uint32_t offset;
	uint32_t stride;
	uint32_t swizzle;
	uint32_t format;
	uint32_t selector;
	uint32_t mode;
	uint32_t records;
	uint32_t index_in_bounds;
	uint32_t scalar_in_bounds;
	uint32_t raw_records;
	uint32_t raw_index_in_bounds;
	uint32_t index;
	uint32_t logical_offset;
	uint32_t soffset;
	uint32_t index_stride;
	uint32_t base;
	uint32_t linear;
};

void ApplyIndirectTypedFormat(EmitterState& state, const IR::MemoryInfo& mem, std::array<uint32_t, 8>& args) {
	if (!mem.typed) return;
	const auto format = Format::DecodeTBufferFormat(mem.data_format, mem.number_format);
	const auto info   = Format::GetFormatInfo(format);
	uint32_t   fields = static_cast<uint32_t>(format) << 12u;
	for (uint32_t component = 0; component < info.component_count; ++component) fields |= (4u + component) << (component * 3u);
	const auto descriptor = args[3];
	const auto control    = Binary(state, spv::OpBitwiseAnd, TypeU32(state), descriptor, ConstantU32(state, ~0x7ffffu));
	const auto valid      = Binary(state, spv::OpINotEqual, TypeBool(state),
	                               EmitBitFieldUExtract(state, descriptor, ConstantU32(state, 12u), ConstantU32(state, 7u)),
	                               ConstantU32(state, 0u));
	args[3] = Select(state, TypeU32(state), valid,
	                 Binary(state, spv::OpBitwiseOr, TypeU32(state), control, ConstantU32(state, fields)), control);
}

std::array<uint32_t, 8> IndirectBufferArgs(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	auto offset = ctx.Arg(inst, 2);
	if (ctx.Memory(inst).offset != 0u) {
		const auto immediate = ConstantU32(state, ctx.Memory(inst).offset);
		offset = offset == ConstantU32(state, 0) ? immediate
		    : Binary(state, spv::OpIAdd, TypeU32(state), offset, immediate);
	}
	return {ctx.Arg(handle, 0), ctx.Arg(handle, 1), ctx.Arg(handle, 2), ctx.Arg(handle, 3),
	        ctx.Arg(inst, 1), offset, ctx.Arg(inst, 3), BufferLane(state)};
}

IndirectBufferAccess PrepareIndirectBuffer(EmitterState& state,
                                           const std::array<uint32_t, 8>& args, bool formatted) {
	const auto& [word0, word1, records, word3, input_index, offset, soffset, lane] = args;
	const auto field = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first), ConstantU32(state, count));
	};
	const auto nonzero = [&](uint32_t value) {
		return Binary(state, spv::OpINotEqual, TypeBool(state), value, ConstantU32(state, 0));
	};
	const auto stride  = field(word1, 16, 14);
	const auto swizzle = AndCondition(state, nonzero(stride), nonzero(field(word1, 31, 1)));
	const auto index = Binary(
	    state, spv::OpIAdd, TypeU32(state), input_index,
	    Select(state, TypeU32(state), nonzero(field(word3, 23, 1)), lane,
	           ConstantU32(state, 0)));
	const auto index_stride = field(word3, 21, 2);
	const auto address = CalculateBufferAddress(state, index, offset, soffset, 0u, stride, swizzle,
	                                            index_stride);
	const auto base        = PackU64(state, word0, field(word1, 0, 16));
	const auto raw_records = Binary(state, spv::OpISub, TypeU32(state), records, soffset);
	const auto wide        = [&](uint32_t value) { return Unary(state, spv::OpUConvert, TypeU64(state), value); };
	const auto linear      = Binary(state, spv::OpIAdd, TypeU64(state),
	                                Binary(state, spv::OpIMul, TypeU64(state), wide(index), wide(stride)),
	                                wide(address.offset));
	const auto buffer_type = Binary(state, spv::OpIEqual, TypeBool(state), field(word3, 30, 2), ConstantU32(state, 0));
	return {
	    .address          = Binary(state, spv::OpIAdd, TypeU64(state), base,
	                               Unary(state, spv::OpUConvert, TypeU64(state), address.byte)),
	    .offset           = address.offset,
	    .stride           = stride,
	    .swizzle          = swizzle,
	    .format           = Select(state, TypeU32(state), buffer_type, field(word3, 12, 7), ConstantU32(state, 0)),
	    .selector         = formatted ? field(word3, 0, 3) : 0u,
	    .mode             = field(word3, 28, 2),
	    .records          = records,
	    .index_in_bounds  = Binary(state, spv::OpULessThan, TypeBool(state), index, records),
	    .scalar_in_bounds = Binary(state, spv::OpULessThanEqual, TypeBool(state), soffset, records),
	    .raw_records      = raw_records,
	    .raw_index_in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index, raw_records),
	    .index               = index,
	    .logical_offset      = address.offset,
	    .soffset             = soffset,
	    .index_stride        = index_stride,
	    .base                = base,
	    .linear              = linear,
	};
}

uint32_t IndirectBufferAddressAt(EmitterState& state, const IndirectBufferAccess& buffer, uint32_t displacement) {
	const auto offset  = Binary(state, spv::OpIAdd, TypeU32(state), buffer.logical_offset, displacement);
	const auto address = CalculateBufferAddress(state, buffer.index, offset, buffer.soffset, 0u, buffer.stride,
	                                            buffer.swizzle, buffer.index_stride);
	return Binary(state, spv::OpIAdd, TypeU64(state), buffer.base,
	              Unary(state, spv::OpUConvert, TypeU64(state), address.byte));
}

uint32_t IndirectComponentAddress(EmitterState& state, const IndirectBufferAccess& buffer, uint32_t element,
                                  uint32_t displacement, uint32_t alignment) {
	const auto linear   = Binary(state, spv::OpIAdd, TypeU64(state), element,
	                             Unary(state, spv::OpUConvert, TypeU64(state), displacement));
	const auto swizzled = Binary(state, spv::OpBitwiseAnd, TypeU64(state),
	                             IndirectBufferAddressAt(state, buffer, displacement),
	                             Unary(state, spv::OpNot, TypeU64(state), Unary(state, spv::OpUConvert, TypeU64(state), alignment)));
	return Select(state, TypeU64(state), buffer.swizzle, swizzled, linear);
}

uint32_t IndirectBufferInBounds(EmitterState& state, const IndirectBufferAccess& buffer,
                                uint32_t displacement, uint32_t bytes, bool formatted) {
	const auto offset = displacement == 0u ? buffer.offset : Binary(
	    state, spv::OpIAdd, TypeU32(state), buffer.offset, ConstantU32(state, displacement));
	const auto has_payload = [&](uint32_t size) {
		return AndCondition(
		    state, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), size, bytes),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state), offset,
		           Binary(state, spv::OpISub, TypeU32(state), size, bytes)));
	};
	const auto structured = AndCondition(
	    state, buffer.index_in_bounds,
	    formatted ? has_payload(buffer.stride)
	              : Binary(state, spv::OpULessThan, TypeBool(state), offset, buffer.stride));
	const auto wide       = [&](uint32_t value) { return Unary(state, spv::OpUConvert, TypeU64(state), value); };
	const auto linear_end = Binary(state, spv::OpIAdd, TypeU64(state),
	                               Binary(state, spv::OpIAdd, TypeU64(state), buffer.linear,
	                                      ConstantU64(state, displacement)),
	                               wide(bytes));
	const auto raw = AndCondition(
	    state, buffer.scalar_in_bounds,
	    Select(state, TypeBool(state), buffer.swizzle,
	           AndCondition(state, buffer.raw_index_in_bounds, has_payload(buffer.stride)),
	           Binary(state, spv::OpULessThanEqual, TypeBool(state), linear_end, wide(buffer.raw_records))));
	auto in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 0)),
	    structured, buffer.index_in_bounds);
	in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpULessThan, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	    in_bounds,
	    Select(state, TypeBool(state),
	           Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	           Binary(state, spv::OpINotEqual, TypeBool(state), buffer.records, ConstantU32(state, 0)),
	           raw));
	return in_bounds;
}

uint32_t LoadIndirectBuffer(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                            uint32_t bits, uint32_t components, bool coherent) {
	auto& state = ctx.state;
	const auto valid_format = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
	                                  ConstantU32(state, 0));
	const auto base         = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                                 ConstantU64(state, ~uint64_t {3}));
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; ++component) {
		const auto address = component == 0u ? base
		                                     : IndirectComponentAddress(state, buffer, base, ConstantU32(state, component * 4u),
		                                                                ConstantU32(state, 3));
		const auto condition = AndCondition(state, valid_format,
		                                    IndirectBufferInBounds(state, buffer, component * 4u,
		                                                           ConstantU32(state, bits / 8u), false));
		const auto finish = [&](uint32_t value) {
			if (bits == 32u) return value;
			const auto byte = Binary(
			    state, spv::OpBitwiseAnd, TypeU32(state),
			    Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
			    ConstantU32(state, bits == 8u ? 3u : 2u));
			return EmitBitFieldUExtract(
			    state, value,
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3u)),
			    ConstantU32(state, bits));
		};
		values[component] = finish(LoadBdaDwordIf(ctx, condition, address, coherent));
	}
	return ConstructU32Composite(state, components, values);
}

template <typename Write>
void WriteThroughGuest(EmitterState& state, uint32_t aligned, uint32_t bda, Write&& write) {
	const auto u64        = TypeU64(state);
	const auto boolean    = TypeBool(state);
	const auto guest_base = LoadMirrorMetadata64(state, 8);
	const auto size       = LoadMirrorMetadata64(state, 16);
	const auto offset     = Binary(state, spv::OpISub, u64, aligned, guest_base);
	const auto inside     = AndCondition(state, BdaAddressRepresentable(state, aligned),
	                                     AndCondition(state, Binary(state, spv::OpUGreaterThanEqual, boolean, aligned, guest_base),
	                                                  Binary(state, spv::OpULessThan, boolean, offset, size)));
	const auto host = EmitValueOrDefaultIfCondition(state, inside, u64, ConstantU64(state, 0), [&] {
		return EmitGuestHostAddress(state, offset, size, ConstantU32(state, sizeof(uint32_t)), true);
	});
	const auto through = AndCondition(state, Binary(state, spv::OpINotEqual, boolean, host, ConstantU64(state, 0)),
	                                  Binary(state, spv::OpINotEqual, boolean, host, bda));
	EmitIfCondition(state, through, [&]() {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, host);
		write(pointer);
	});
}

void StoreBdaDword(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t value) {
	auto& state = ctx.state;
	if (state.converged_calls) {
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto bda     = GetBdaPointerMasked(state, aligned, active);
		const auto present = Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
		EmitIfCondition(state, present, [&]() {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, bda);
			constexpr uint32_t alignment = sizeof(uint32_t);
			state.builder.AddFunction(spv::OpStore, pointer, value, spv::MemoryAccessAlignedMask, alignment);
			WriteThroughGuest(state, aligned, bda, [&](uint32_t host) {
				state.builder.AddFunction(spv::OpStore, host, value, spv::MemoryAccessAlignedMask, alignment);
			});
			RecordBdaWrite(state, BdaPageIndex(state, aligned));
		});
		return;
	}
	EmitIfCondition(state, active, [&]() {
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto bda     = GetBdaPointer(state, aligned);
		const auto present =
		    Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
		EmitIfCondition(state, present, [&]() {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
			                          bda);
			constexpr uint32_t alignment = sizeof(uint32_t);
			state.builder.AddFunction(spv::OpStore, pointer, value, spv::MemoryAccessAlignedMask,
			                          alignment);
			WriteThroughGuest(state, aligned, bda, [&](uint32_t host) {
				state.builder.AddFunction(spv::OpStore, host, value, spv::MemoryAccessAlignedMask, alignment);
			});
			RecordBdaWrite(state, BdaPageIndex(state, aligned));
		});
	});
}

void StoreIndirectBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto store = [&]() {
		const auto buffer = PrepareIndirectBuffer(state, IndirectBufferArgs(ctx, inst), false);
		auto valid_format = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
		                           ConstantU32(state, 0));
		if (state.converged_calls) valid_format = AndCondition(state, valid_format, ctx.Arg(inst, inst.NumArgs() - 1));
		const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                         ConstantU64(state, ~uint64_t {3}));
		const auto data = ctx.Arg(inst, inst.NumArgs() - 2);
		for (uint32_t component = 0; component < components; component++) {
			auto value = data;
			if (components != 1u) {
				value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, data,
				                          component);
			}
			const auto address = component == 0u ? base
			                                     : IndirectComponentAddress(state, buffer, base, ConstantU32(state, component * 4u),
			                                                                ConstantU32(state, 3));
			StoreBdaDword(ctx, address,
			              AndCondition(state, valid_format,
			                           IndirectBufferInBounds(state, buffer, component * 4u,
			                                                  ConstantU32(state, 4u), false)),
			              value);
		}
	};
	if (state.converged_calls) store();
	else EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), store);
}

static uint32_t ExtractU32(EmitterState& state, uint32_t composite, uint32_t component);

void MergeBdaBits(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t value, uint32_t bits);

void StoreIndirectSubword(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t bits) {
	auto& state = ctx.state;
	const auto store = [&]() {
		const auto buffer = PrepareIndirectBuffer(state, IndirectBufferArgs(ctx, inst), false);
		auto       valid  = AndCondition(state, Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0)),
		                                 IndirectBufferInBounds(state, buffer, 0u, ConstantU32(state, bits / 8u), false));
		if (state.converged_calls) valid = AndCondition(state, valid, ctx.Arg(inst, inst.NumArgs() - 1));
		const auto address = bits == 16u ? Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address, ConstantU64(state, ~uint64_t {1}))
		                                 : buffer.address;
		const auto value = Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(inst, inst.NumArgs() - 2),
		                          ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
		MergeBdaBits(ctx, address, valid, value, ConstantU32(state, bits));
	};
	if (state.converged_calls) store();
	else EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), store);
}

constexpr std::array<Prospero::BufferFormat, 16> RuntimeStoreClasses {
    Prospero::BufferFormat::k8UInt,    Prospero::BufferFormat::k16UInt,    Prospero::BufferFormat::k32UInt,
    Prospero::BufferFormat::k8SInt,    Prospero::BufferFormat::k16SInt,    Prospero::BufferFormat::k32SInt,
    Prospero::BufferFormat::k16Float,  Prospero::BufferFormat::k32Float,   Prospero::BufferFormat::k8UNorm,
    Prospero::BufferFormat::k16UNorm,  Prospero::BufferFormat::k8SNorm,    Prospero::BufferFormat::k16SNorm,
    Prospero::BufferFormat::k8UScaled, Prospero::BufferFormat::k16UScaled, Prospero::BufferFormat::k8SScaled,
    Prospero::BufferFormat::k16SScaled,
};
constexpr auto NoStoreClass = static_cast<uint32_t>(RuntimeStoreClasses.size());

uint32_t FormattedStoreLayout(EmitterState& state, uint32_t format) {
	constexpr auto format_count = static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	const auto     result_type  = TypeU32Composite(state, 4);
	const auto known = Select(state, TypeU32(state),
	                          Binary(state, spv::OpULessThan, TypeBool(state), format, ConstantU32(state, format_count)),
	                          format, ConstantU32(state, 0));
	return EmitIndexSwitch(state, known, format_count, result_type, [&](uint32_t index) {
		const auto info  = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(index));
		auto       found = NoStoreClass;
		bool       same  = info.component_count != 0u && !info.packed_bitfield && info.byte_size != 0u;
		for (uint32_t component = 1; same && component < info.component_count; ++component)
			same = info.component_bits[component] == info.component_bits[0];
		for (uint32_t kind = 0; same && kind < RuntimeStoreClasses.size(); ++kind) {
			const auto representative = Format::GetFormatInfo(RuntimeStoreClasses[kind]);
			if (representative.type == info.type && representative.component_bits[0] == info.component_bits[0]) found = kind;
		}
		return state.builder.Constant(spv::OpConstantComposite, result_type, ConstantU32(state, found),
		                              ConstantU32(state, info.component_bits[0]), ConstantU32(state, info.component_count),
		                              ConstantU32(state, info.byte_size));
	});
}

uint32_t EncodeStoreClass(EmitterState& state, uint32_t store_class, uint32_t value, uint32_t data_bits) {
	return EmitIndexSwitch(state, EmitUMin32(state, store_class, ConstantU32(state, NoStoreClass - 1u)), NoStoreClass,
	                       TypeU32(state), [&](uint32_t index) {
		                       return EncodeFormattedStoreComponent(state, Format::GetFormatInfo(RuntimeStoreClasses[index]), 0u,
		                                                            value, data_bits);
	                       });
}

uint32_t FormattedStoreDataCount(const IR::MemoryInfo& mem, uint32_t components) {
	return mem.data_bits == 16u ? mem.component_count : components;
}

uint32_t FormattedStoreData(EmitterState& state, const IR::MemoryInfo& mem, uint32_t data, uint32_t components,
                            uint32_t component) {
	const auto word  = mem.data_bits == 16u ? component / 2u : component;
	auto       value = components == 1u ? data : ExtractU32(state, data, word);
	if (mem.data_bits == 16u && (component & 1u) != 0u)
		value = Binary(state, spv::OpShiftRightLogical, TypeU32(state), value, ConstantU32(state, 16u));
	return value;
}

void MergeBdaBits(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t value, uint32_t bits) {
	auto&      state   = ctx.state;
	const auto u       = TypeU32(state);
	const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address, ConstantU64(state, ~uint64_t {3}));
	const auto shift   = Binary(state, spv::OpShiftLeftLogical, u,
	                            Binary(state, spv::OpBitwiseAnd, u, Unary(state, spv::OpUConvert, u, address),
	                                   ConstantU32(state, 3)),
	                            ConstantU32(state, 3));
	const auto low  = Binary(state, spv::OpISub, u, Binary(state, spv::OpShiftLeftLogical, u, ConstantU32(state, 1), bits),
	                         ConstantU32(state, 1));
	const auto mask = Binary(state, spv::OpShiftLeftLogical, u, low, shift);
	const auto bits_in_place = Binary(state, spv::OpShiftLeftLogical, u, value, shift);
	const auto write = [&](uint32_t bda) {
		const auto present = Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
		EmitIfCondition(state, present, [&]() {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, bda);
			const auto scope   = ConstantU32(state, spv::ScopeDevice);
			const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
			state.builder.AddFunction(spv::OpAtomicAnd, u, state.builder.AllocateId(), pointer, scope, relaxed,
			                          Unary(state, spv::OpNot, u, mask));
			state.builder.AddFunction(spv::OpAtomicOr, u, state.builder.AllocateId(), pointer, scope, relaxed,
			                          bits_in_place);
			WriteThroughGuest(state, aligned, bda, [&](uint32_t host) {
				state.builder.AddFunction(spv::OpAtomicAnd, u, state.builder.AllocateId(), host, scope, relaxed,
				                          Unary(state, spv::OpNot, u, mask));
				state.builder.AddFunction(spv::OpAtomicOr, u, state.builder.AllocateId(), host, scope, relaxed,
				                          bits_in_place);
			});
			RecordBdaWrite(state, BdaPageIndex(state, aligned));
		});
	};
	if (state.converged_calls) {
		write(GetBdaPointerMasked(state, aligned, active));
		return;
	}
	EmitIfCondition(state, active, [&]() { write(GetBdaPointer(state, aligned)); });
}

void StoreIndirectFormatted(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto store = [&]() {
		const auto u      = TypeU32(state);
		const auto b      = TypeBool(state);
		auto args = IndirectBufferArgs(ctx, inst);
		ApplyIndirectTypedFormat(state, ctx.Memory(inst), args);
		const auto buffer = PrepareIndirectBuffer(state, args, true);
		auto       valid  = Binary(state, spv::OpINotEqual, b, buffer.format, ConstantU32(state, 0));
		if (state.converged_calls) valid = AndCondition(state, valid, ctx.Arg(inst, inst.NumArgs() - 1));
		const auto layout = FormattedStoreLayout(state, buffer.format);
		const auto kind   = ExtractU32(state, layout, 0);
		const auto bits   = ExtractU32(state, layout, 1);
		const auto count  = ExtractU32(state, layout, 2);
		const auto total  = ExtractU32(state, layout, 3);
		const auto bytes  = Binary(state, spv::OpShiftRightLogical, u, bits, ConstantU32(state, 3));
		const auto low    = Select(state, u, Binary(state, spv::OpIEqual, b, bits, ConstantU32(state, 32)),
		                           ConstantU32(state, 0xffffffffu),
		                           Binary(state, spv::OpISub, u, Binary(state, spv::OpShiftLeftLogical, u, ConstantU32(state, 1), bits),
		                                  ConstantU32(state, 1)));
		valid = AndCondition(state, valid, Binary(state, spv::OpULessThan, b, kind, ConstantU32(state, NoStoreClass)));
		valid = AndCondition(state, valid, IndirectBufferInBounds(state, buffer, 0u, total, true));
		const auto element_alignment = Binary(
		    state, spv::OpISub, u,
		    Select(state, u, Binary(state, spv::OpULessThan, b, total, ConstantU32(state, 4)), total, ConstantU32(state, 4)),
		    ConstantU32(state, 1));
		const auto element = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                            Unary(state, spv::OpNot, TypeU64(state),
		                                  Unary(state, spv::OpUConvert, TypeU64(state), element_alignment)));
		const auto component_alignment = Binary(state, spv::OpISub, u,
		                                        Select(state, u, Binary(state, spv::OpIEqual, b, bytes, ConstantU32(state, 0)),
		                                               ConstantU32(state, 1), bytes),
		                                        ConstantU32(state, 1));
		const auto data  = ctx.Arg(inst, inst.NumArgs() - 2);
		const auto whole = Binary(state, spv::OpIEqual, b, bits, ConstantU32(state, 32));
		const auto& mem  = ctx.Memory(inst);
		const auto given = FormattedStoreDataCount(mem, components);
		for (uint32_t component = 0; component < 4u; component++) {
			const auto value = component >= given ? ConstantU32(state, 0) : FormattedStoreData(state, mem, data, components, component);
			const auto present = AndCondition(state, valid,
			                                  Binary(state, spv::OpULessThan, b, ConstantU32(state, component), count));
			const auto displacement = Binary(state, spv::OpIMul, u, bytes, ConstantU32(state, component));
			const auto address      = IndirectComponentAddress(state, buffer, element, displacement, component_alignment);
			const auto converted    = component >= given
			                              ? ConstantU32(state, 0)
			                              : Binary(state, spv::OpBitwiseAnd, u, EncodeStoreClass(state, kind, value, mem.data_bits), low);
			StoreBdaDword(ctx, address, AndCondition(state, present, whole), converted);
			MergeBdaBits(ctx, address, AndCondition(state, present, Unary(state, spv::OpLogicalNot, b, whole)), converted,
			             Select(state, u, whole, ConstantU32(state, 16), bits));
		}
	};
	if (state.converged_calls) store();
	else EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), store);
}

uint32_t AtomicIndirectBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto exec   = ctx.Arg(inst, inst.NumArgs() - 1);
	const auto atomic = [&]() {
		const auto buffer = PrepareIndirectBuffer(state, IndirectBufferArgs(ctx, inst), false);
		const auto valid  = AndCondition(
		    state, Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0)),
		    IndirectBufferInBounds(state, buffer, 0u, ConstantU32(state, 4u), false));
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto run = [&](uint32_t bda) {
			const auto present = Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
			return EmitValueOrZeroIfCondition(state, present, [&]() {
				const auto pointer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, bda);
				const auto old = EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice,
				                                     spv::MemorySemanticsMaskNone);
				WriteThroughGuest(state, aligned, bda, [&](uint32_t host) {
					(void)EmitAtomicOperation(ctx, inst, host, spv::ScopeDevice, spv::MemorySemanticsMaskNone);
				});
				RecordBdaWrite(state, BdaPageIndex(state, aligned));
				return old;
			});
		};
		if (state.converged_calls)
			return run(GetBdaPointerMasked(state, aligned, AndCondition(state, valid, exec)));
		return EmitValueOrZeroIfCondition(state, valid, [&]() { return run(GetBdaPointer(state, aligned)); });
	};
	if (state.converged_calls) return atomic();
	return EmitValueOrZeroIfCondition(state, exec, atomic);
}

struct IndirectFormatField {
	uint32_t offset = 0;
	uint32_t bits   = 0;
};

constexpr IndirectFormatField IndirectFormatWidth {0, 6};
constexpr IndirectFormatField IndirectFormatOffset {6, 5};
constexpr IndirectFormatField IndirectFormatSigned {11, 1};
constexpr IndirectFormatField IndirectFormatConversion {12, 6};
constexpr IndirectFormatField IndirectFormatIntegerOne {18, 1};
constexpr IndirectFormatField IndirectFormatUnknown {19, 1};

uint32_t RuntimeFormatGeometry(EmitterState& state, uint32_t format) {
	const auto geometry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, 4), geometry,
	                          state.indirect_format_geometry_function, format);
	return geometry;
}

uint32_t FormattedComponentIndex(EmitterState& state, uint32_t selector, uint32_t count) {
	const auto u32         = TypeU32(state);
	const auto count_index = EmitAndConstant(state, Binary(state, spv::OpISub, u32, count, ConstantU32(state, 1u)), 3u);
	const auto lane_index  = EmitAndConstant(state, selector, 3u);
	const auto bit_offset  = Binary(state, spv::OpBitwiseOr, u32,
	                                Binary(state, spv::OpShiftLeftLogical, u32, count_index, ConstantU32(state, 3u)),
	                                Binary(state, spv::OpShiftLeftLogical, u32, lane_index, ConstantU32(state, 1u)));
	return EmitBitFieldUExtract(state, ConstantU32(state, 0xe4244400u), bit_offset, ConstantU32(state, 2u));
}

uint32_t LoadIndirectFormattedComponent(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                                        uint32_t geometry, uint32_t selector) {
	auto& state = ctx.state;
	const auto field = [&](uint32_t index) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, geometry, index);
		return value;
	};
	const auto bytes = field(0);
	const auto component = FormattedComponentIndex(state, selector, field(1));
	const auto alignment = Unary(state, spv::OpUConvert, TypeU64(state),
	                             EmitAndConstant(state, field(3), 3u));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                         Unary(state, spv::OpNot, TypeU64(state), alignment));
	const auto component_bytes = field(2);
	const auto component_alignment = Select(
	    state, TypeU32(state), Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), component_bytes, ConstantU32(state, 4)),
	    ConstantU32(state, 3),
	    Select(state, TypeU32(state), Binary(state, spv::OpIEqual, TypeBool(state), component_bytes, ConstantU32(state, 2)),
	           ConstantU32(state, 1), ConstantU32(state, 0)));
	const auto address = IndirectComponentAddress(state, buffer, base,
	                                              Binary(state, spv::OpIMul, TypeU32(state), component, component_bytes),
	                                              component_alignment);
	const auto memory = AndCondition(
	    state, Binary(state, spv::OpINotEqual, TypeBool(state), bytes, ConstantU32(state, 0)),
	    Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector, ConstantU32(state, 4)));
	const auto raw_condition = AndCondition(state, memory, IndirectBufferInBounds(state, buffer, 0u, bytes, true));
	const auto raw_address   = [&]() {
		return Binary(state, spv::OpBitwiseAnd, TypeU64(state), address, ConstantU64(state, ~uint64_t {3}));
	};
	const auto raw_shifted = [&](uint32_t word) {
		const auto byte = Binary(
		    state, spv::OpBitwiseAnd, TypeU32(state),
		    Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
		return Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
		              Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3)));
	};
	const auto raw = raw_shifted(LoadBdaDwordIf(ctx, raw_condition, raw_address()));
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), result,
	                          state.indirect_format_function, buffer.format, selector,
	                          component, raw);
	return result;
}

uint32_t LoadIndirectFormatted(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                               const std::array<uint32_t, 8>& args, uint32_t components) {
	auto&      state = ctx.state;
	const auto valid = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0));
	return EmitValueOrDefaultIfCondition(state, valid, TypeU32Composite(state, components),
	                                     ConstantU32CompositeZero(state, components), [&]() {
		const auto geometry = RuntimeFormatGeometry(state, buffer.format);
		if (components == 1u) {
			return LoadIndirectFormattedComponent(ctx, buffer, geometry, buffer.selector);
		}
		std::array<uint32_t, 4> values {};
		for (uint32_t component = 0; component < components; component++) {
			const auto selector =
			    component == 0u ? buffer.selector
			                    : EmitBitFieldUExtract(state, args[3], ConstantU32(state, component * 3u),
			                                           ConstantU32(state, 3));
			values[component] = LoadIndirectFormattedComponent(ctx, buffer, geometry, selector);
		}
		return ConstructU32Composite(state, components, values);
	});
}

uint32_t LoadRawBuffer(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t components) {
	auto&      state  = ctx.state;
	const auto scalar = [&] {
		std::array<uint32_t, 4> values {};
		for (uint32_t component = 0; component < components; component++) {
			values[component] =
			    LoadWordPrepared(ctx, inst, RebaseRawComponent(mem, component), resource);
		}
		return ConstructU32Composite(state, components, values);
	};
	if (!mem.IsCoherentBufferPairLoad(inst.GetOpcode())) return scalar();

	const auto first  = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto second = ByteAddress(ctx, inst, RebaseRawComponent(mem, 1), resource.byte_offset);
	const auto wide =
	    PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3],
	                                       resource.non_uniform ? resource.descriptor_index : 0u);
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, ConstantU32(state, 3));
	auto atomic =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 7)),
	           ConstantU32(state, 0));
	atomic = AndCondition(state, atomic,
	                      Binary(state, spv::OpIEqual, TypeBool(state), second,
	                             EmitAddU32(state, first, ConstantU32(state, 4))));
	atomic = AndCondition(state, atomic, EmitMemoryElementInBounds(state, wide, index));
	for (uint32_t component = 0; component < 2u; component++) {
		const auto word  = RebaseRawComponent(mem, component);
		const auto dword = DwordIndex(ctx, inst, word, resource.byte_offset);
		atomic = AndCondition(state, atomic,
		                      BufferIndexInBounds(ctx, inst, word, resource,
		                                          StorageBufferElementInBounds(state, word, resource, dword), {.bytes = 4u}));
	}
	const auto atomic_label = state.builder.AllocateId(), scalar_label = state.builder.AllocateId();
	const auto merge = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, atomic, atomic_label, scalar_label);
	EmitLabel(state, atomic_label);
	const auto pointer = EmitStorageBufferElementPointer(
	    state, wide, index, TypeStorageBufferElementPointer(state, 64));
	const auto snapshot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU64(state), snapshot, pointer,
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone));
	const std::array<uint32_t, 4> words {
	    EmitCompositeExtractU64(state, snapshot, IR::Value(0u)),
	    EmitCompositeExtractU64(state, snapshot, IR::Value(1u))};
	const auto pair = ConstructU32Composite(state, 2, words);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, scalar_label);
	const auto fallback    = scalar();
	const auto scalar_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32Composite(state, 2), result, pair, atomic_label,
	                          fallback, scalar_exit);
	return result;
}

bool UsesRuntimeFormat(const EmitterState& state, const IR::MemoryInfo& mem) {
	if (state.program.generic_graphics ||
	    (mem.kind == IR::ResourceKind::Buffer && mem.resource < state.program.info.buffers.size() &&
	     (state.program.info.buffers[mem.resource].packed_stride & IR::RuntimeBufferFormat) != 0u))
		return mem.kind == IR::ResourceKind::Buffer && mem.formatted && !mem.typed;
	return state.program.table_mode && mem.kind == IR::ResourceKind::Buffer && mem.formatted && !mem.typed &&
	       mem.resource < 32u && ((state.program.table_plan.runtime_formats >> mem.resource) & 1u) != 0 &&
	       mem.resource < state.table_buffer_words.size() && state.table_buffer_words[mem.resource] != 0u;
}

bool UsesLiveFormat(const EmitterState& state, const IR::MemoryInfo& mem) {
	constexpr auto live = IR::RuntimeBufferAddressing | IR::RuntimeBufferFormat;
	return mem.kind == IR::ResourceKind::Buffer && mem.formatted && !mem.typed &&
	       mem.resource < state.program.info.buffers.size() &&
	       (state.program.info.buffers[mem.resource].packed_stride & live) == live;
}

MemoryResourceAccess PrepareFormattedAlias(EmitterState& state, IR::MemoryInfo mem, uint32_t bits,
                                           uint32_t array_index = 0u) {
	mem.formatted = false;
	mem.data_bits = bits;
	return PrepareMemoryResourceAccess(state, mem, array_index);
}

uint32_t RuntimeFormatWord(EmitterState& state, const IR::MemoryInfo& mem) {
	if (state.program.table_mode && mem.resource < state.table_buffer_words.size() && state.table_buffer_words[mem.resource] != 0u)
		return state.table_buffer_words[mem.resource];
	const auto binding = state.program.info.buffers[mem.resource].descriptor_index;
	if (UsesLiveFormat(state, mem)) return state.memory_formats[binding];
	return EmitShaderDataDwordLoad(state, state.program.bindings.FormatDword() + binding);
}

uint32_t RuntimeFormattedInBounds(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                                  const MemoryResourceAccess& resource, uint32_t start, uint32_t bytes,
                                  uint32_t last_byte = 0u, BufferAddressArgs args = {}) {
	auto& state = ctx.state;
	const auto u32 = TypeU32(state);
	const auto b = TypeBool(state);
	if (last_byte == 0u)
		last_byte = Binary(state, spv::OpISub, u32, EmitUMax32(state, bytes, ConstantU32(state, 1)), ConstantU32(state, 1));
	const auto end = Binary(state, spv::OpIAdd, u32, start, last_byte);
	const auto fits = UsesLiveFormat(state, mem)
	    ? Binary(state, spv::OpULessThan, b, end, resource.byte_size)
	    : EmitMemoryElementInBounds(state, resource, Binary(state, spv::OpShiftRightLogical, u32, end, ConstantU32(state, 2)));
	return BufferIndexInBounds(ctx, inst, mem, resource,
	    AndCondition(state, Binary(state, spv::OpUGreaterThanEqual, b, end, start), fits), {.dynamic = bytes}, args);
}

constexpr uint32_t LiveFormatCount = static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;

void PopulateLiveFormatOutputs(EmitterState& state, uint32_t binding, EmitterState::LiveFormat& live,
                               uint32_t output_count = 4u) {
	const auto u32 = TypeU32(state);
	const auto f32 = TypeF32(state);
	const auto u4 = TypeU32Vector(state, 4);
	const auto b = TypeBool(state);
	const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
	const auto outputs = std::min(output_count, 4u);
	for (uint32_t output = 0; output < outputs; ++output) {
		const auto selector = EmitBitFieldUExtract(state, state.memory_formats[binding], constant(output * 3u), constant(3u));
		const auto component = FormattedComponentIndex(state, selector, live.count);
		live.offset[output] = Binary(state, spv::OpIMul, u32, component, live.step);
		const auto slot = Select(state, u32, Binary(state, spv::OpULessThan, b, component, constant(4)), component, constant(0));
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u4), pointer,
		                          state.live_format_table,
		                          Binary(state, spv::OpIAdd, u32, Binary(state, spv::OpShiftLeftLogical, u32, live.known_format, constant(2)), slot));
		const auto packed = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u4, packed, pointer);
		const auto meta = ExtractU32(state, packed, 0);
		const auto pre  = ExtractU32(state, packed, 3);
		live.entry[output] = meta;
		live.denom[output] = Unary(state, spv::OpBitcast, f32, ExtractU32(state, packed, 1));
		live.inv[output]   = Unary(state, spv::OpBitcast, f32, ExtractU32(state, packed, 2));
		live.lshift[output]     = EmitBitFieldUExtract(state, pre, constant(0u), constant(6u));
		live.right[output]      = EmitBitFieldUExtract(state, pre, constant(6u), constant(6u));
		live.half_shift[output] = EmitBitFieldUExtract(state, pre, constant(12u), constant(3u));
		const auto pre_flag = [&](uint32_t bit) {
			return Binary(state, spv::OpINotEqual, b, EmitBitFieldUExtract(state, pre, constant(bit), constant(1u)), constant(0u));
		};
		live.is_signed[output]  = pre_flag(16u);
		live.is_norm[output]    = pre_flag(17u);
		live.is_fp16[output]    = pre_flag(18u);
		live.clamp_neg1[output] = pre_flag(19u);
		const auto integer_one  = pre_flag(20u);
		const auto unknown      = pre_flag(21u);
		const auto one = Select(state, u32, integer_one, constant(1), constant(0x3f800000u));
		const auto fixed = Select(state, u32, Binary(state, spv::OpIEqual, b, selector, constant(1)), one, constant(0));
		live.constant[output] = Select(state, u32, unknown, constant(0), fixed);
		live.convert[output] = AndCondition(state, Unary(state, spv::OpLogicalNot, b, unknown),
		                                    Binary(state, spv::OpUGreaterThanEqual, b, selector, constant(4)));
	}
}

EmitterState::LiveFormat LiveFormatFieldsForBinding(EmitterState& state, uint32_t binding,
                                                      uint32_t output_count = 4u) {
	EmitterState::LiveFormat live;
	live.format   = EmitBitFieldUExtract(state, state.memory_formats[binding], ConstantU32(state, 12), ConstantU32(state, 7));
	live.geometry = RuntimeFormatGeometry(state, live.format);
	live.bytes    = ExtractU32(state, live.geometry, 0);
	const auto u32 = TypeU32(state);
	const auto b = TypeBool(state);
	const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
	live.known_format = Select(state, u32, Binary(state, spv::OpULessThan, b, live.format, constant(LiveFormatCount)),
	                           live.format, constant(0));
	live.unknown = Binary(state, spv::OpIEqual, b, live.bytes, constant(0));
	live.last_byte = Binary(state, spv::OpISub, u32, EmitUMax32(state, live.bytes, constant(1)), constant(1));
	live.count = ExtractU32(state, live.geometry, 1);
	live.step = ExtractU32(state, live.geometry, 2);
	const auto shape = ExtractU32(state, live.geometry, 3);
	live.base_mask = Unary(state, spv::OpNot, u32, EmitAndConstant(state, shape, 3u));
	live.store_width = Binary(state, spv::OpISub, u32, live.step,
	    Select(state, u32, Binary(state, spv::OpIEqual, b, live.step, constant(4)), constant(1), constant(0)));
	const auto kind = EmitBitFieldUExtract(state, shape, constant(2u), constant(2u));
	live.is_uint = Binary(state, spv::OpIEqual, b, kind, constant(1u));
	live.is_sint = Binary(state, spv::OpIEqual, b, kind, constant(2u));
	live.integer = Binary(state, spv::OpLogicalOr, b, live.is_uint, live.is_sint);
	if (state.live_format_table != 0u && output_count != 0u) {
		PopulateLiveFormatOutputs(state, binding, live, output_count);
	}
	return live;
}

struct LiveStoreFields {
	std::array<uint32_t, 4> kind {};
	std::array<uint32_t, 4> size {};
	std::array<uint32_t, 4> offset {};
};

LiveStoreFields LiveFormatStoreFields(EmitterState& state, const EmitterState::LiveFormat& live) {
	const auto u32 = TypeU32(state);
	const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
	LiveStoreFields fields;
	for (uint32_t component = 0; component < fields.kind.size(); ++component) {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u32), pointer,
		                          state.formatted_store_fields,
		                          Binary(state, spv::OpIAdd, u32,
		                                 Binary(state, spv::OpShiftLeftLogical, u32, live.known_format, constant(2)),
		                                 constant(component)));
		const auto field = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, field, pointer);
		fields.kind[component]   = EmitBitFieldUExtract(state, field, constant(11), constant(6));
		fields.size[component]   = EmitBitFieldUExtract(state, field, constant(0), constant(6));
		fields.offset[component] = EmitBitFieldUExtract(state, field, constant(6), constant(5));
	}
	return fields;
}

uint32_t LoadLiveFormatted(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                           const MemoryResourceAccess& resource, uint32_t components,
                           BufferAddressArgs args = {}, uint32_t active = 0u) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto b     = TypeBool(state);
	const auto binding = state.program.info.buffers[mem.resource].descriptor_index;
	if (binding < state.live_formats.size() && state.live_formats[binding].format != 0u &&
	    state.live_format_table != 0u && state.live_formats[binding].lshift[0] == 0u &&
	    state.live_formats[binding].vec_lshift == 0u) {
		state.builder.InFunctionPrologue([&] {
			PopulateLiveFormatOutputs(state, binding, state.live_formats[binding], 4u);
			return 0u;
		});
	}
	auto       live  = binding < state.live_formats.size() && state.live_formats[binding].format != 0u
	                       ? state.live_formats[binding]
	                       : LiveFormatFieldsForBinding(state, binding);
	const bool half  = mem.data_bits == 16u;
	const auto count = half ? mem.component_count : components;
	const auto start = ByteAddress(ctx, inst, mem, resource.byte_offset, args);
	const auto& buf_info = state.program.info.buffers[mem.resource];
	const bool speculative_ro =
	    state.profile.select_guarded_loads && state.profile.robust_buffer_access &&
	    !buf_info.written && !buf_info.atomic && buf_info.indirect_root != mem.resource &&
	    !mem.coherent && !resource.physical && !resource.non_uniform;
	const auto zero_u32 = ConstantU32(state, 0u);
	const auto read_raw_at = [&](uint32_t addr, uint32_t cond) {
		const auto dword_idx = Binary(state, spv::OpShiftRightLogical, u32, addr, ConstantU32(state, 2u));
		if (speculative_ro) {
			const auto safe_idx = Select(state, u32, cond, dword_idx, zero_u32);
			const auto dword = LoadWordInBounds(ctx, resource, safe_idx);
			const auto shift = Binary(state, spv::OpShiftLeftLogical, u32,
			                          EmitAndConstant(state, addr, 3u), ConstantU32(state, 3u));
			return Select(state, u32, cond, Binary(state, spv::OpShiftRightLogical, u32, dword, shift), zero_u32);
		}
		return EmitValueOrDefaultIfCondition(state, cond, u32, zero_u32, [&]() {
			const auto dword = LoadWordInBounds(ctx, resource, dword_idx);
			const auto shift = Binary(state, spv::OpShiftLeftLogical, u32,
			                          EmitAndConstant(state, addr, 3u), ConstantU32(state, 3u));
			return Binary(state, spv::OpShiftRightLogical, u32, dword, shift);
		});
	};
	const auto fmt_base = Binary(state, spv::OpBitwiseAnd, u32, start, live.base_mask);
	const auto raw_count = std::max(count, components);
	const bool fast_bounds =
	    mem.kind == IR::ResourceKind::Buffer && binding < state.memory_bounds.size() &&
	    state.memory_bounds[binding].structured != 0u && state.memory_bounds[binding].raw != 0u &&
	    !resource.physical && !resource.non_uniform &&
	    (buf_info.packed_stride & IR::RuntimeBufferAddressing) != 0u;
	const bool hoisted_vec = fast_bounds && !half && components >= 2u && components <= 4u && count == components &&
	                         live.vec_eff_off != 0u && live.bound_ge_fmt != 0u &&
	                         live.vec_eff_disp != 0u && live.vec_zero_lim_ok != 0u &&
	                         live.vec_dwords != 0u && live.vec_check_struct != 0u &&
	                         live.eff_base_mask != 0u && live.check_struct != 0u &&
	                         state.memory_bounds[binding].struct_max_idx != 0u &&
	                         state.live_buffer_vec4_function != 0u;
	if (hoisted_vec) {
		auto& bounds = state.memory_bounds[binding];
		const auto u4 = TypeU32Vector(state, 4u);
		const auto b4 = TypeBoolVector(state, 4u);
		const auto splat_u4 = [&](uint32_t v) {
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, u4, id, v, v, v, v);
			return id;
		};
		const auto splat_b4 = [&](uint32_t v) {
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, b4, id, v, v, v, v);
			return id;
		};
		const auto idx_arg  = args.index != 0u ? args.index : ctx.Arg(inst, 1);
		const auto voff_arg = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
		const auto soff_arg = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
		const bool zero_off = voff_arg == zero_u32 && soff_arg == zero_u32 &&
		                      (args.dynamic_offset == 0u || args.dynamic_offset == zero_u32) && mem.offset == 0u;
		auto idx_lane = idx_arg;
		auto idx_no_wrap = ConstantBool(state, true);
		if (bounds.add_tid != 0u) {
			idx_lane = EmitAddU32(state, idx_arg, RuntimeBufferLane(state, bounds));
			idx_no_wrap = Binary(state, spv::OpUGreaterThanEqual, b, idx_lane, idx_arg);
		}
		const auto record_idx_ok = AndCondition(state, idx_no_wrap,
		                                        Binary(state, spv::OpULessThanEqual, b, idx_lane, bounds.struct_max_idx));
		const auto struct_rec = Select(state, b, live.check_struct, record_idx_ok, ConstantBool(state, true));
		const auto fmt_end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
		const auto fmt_fits = AndCondition(state,
		    Binary(state, spv::OpUGreaterThanEqual, b, fmt_end, start),
		    Binary(state, spv::OpULessThan, b, fmt_end, resource.byte_size));
		const auto base = Binary(state, spv::OpBitwiseAnd, u32, start, live.eff_base_mask);
		const auto v_base = splat_u4(base);
		const auto v_eff_addr = Binary(state, spv::OpIAdd, u4, v_base, live.vec_eff_off);
		const auto v_addr_ok = Binary(state, spv::OpUGreaterThanEqual, b4, v_eff_addr, v_base);
		const auto v_two = state.builder.Constant(spv::OpConstantComposite, u4,
		                                          ConstantU32(state, 2u), ConstantU32(state, 2u),
		                                          ConstantU32(state, 2u), ConstantU32(state, 2u));
		const auto v_three = state.builder.Constant(spv::OpConstantComposite, u4,
		                                            ConstantU32(state, 3u), ConstantU32(state, 3u),
		                                            ConstantU32(state, 3u), ConstantU32(state, 3u));
		const auto v_true = state.builder.Constant(spv::OpConstantComposite, b4,
		                                           ConstantBool(state, true), ConstantBool(state, true),
		                                           ConstantBool(state, true), ConstantBool(state, true));
		const auto v_dword_idx = Binary(state, spv::OpShiftRightLogical, u4, v_eff_addr, v_two);
		const auto v_elem_ok = Binary(state, spv::OpULessThan, b4, v_dword_idx, live.vec_dwords);
		const auto v_raw_fits = Binary(state, spv::OpLogicalAnd, b4, v_addr_ok, v_elem_ok);
		const auto v_fits = Select(state, b4, live.vec_unknown, v_raw_fits, splat_b4(fmt_fits));
		const auto active_struct = active != 0u ? AndCondition(state, active, struct_rec) : struct_rec;
		uint32_t v_payload_ok = 0u;
		if (zero_off) {
			v_payload_ok = Binary(state, spv::OpLogicalAnd, b4, live.vec_zero_lim_ok, splat_b4(active_struct));
		} else {
			const auto off0 = args.dynamic_offset != 0u
			                      ? Binary(state, spv::OpIAdd, u32, voff_arg, args.dynamic_offset)
			                  : mem.offset == 0u ? voff_arg
			                                     : Binary(state, spv::OpIAdd, u32, voff_arg, ConstantU32(state, mem.offset));
			const auto off0_no_wrap = (args.dynamic_offset != 0u || mem.offset != 0u)
			                              ? Binary(state, spv::OpUGreaterThanEqual, b, off0, voff_arg)
			                              : ConstantBool(state, true);
			const auto eff_lim = Select(state, u32, bounds.raw,
			                            Binary(state, spv::OpISub, u32, live.bound_lim_fmt, soff_arg),
			                            live.bound_lim_fmt);
			const auto raw_soff_ok = Select(state, b, bounds.raw,
			                                Binary(state, spv::OpULessThanEqual, b, soff_arg, live.bound_lim_fmt),
			                                ConstantBool(state, true));
			const auto pre_ok = AndCondition(state, live.bound_ge_fmt, AndCondition(state, raw_soff_ok, active_struct));
			const auto check_offset = Binary(state, spv::OpLogicalOr, b, bounds.raw, bounds.structured);
			const auto v_off0 = splat_u4(off0);
			const auto v_off = Binary(state, spv::OpIAdd, u4, v_off0, live.vec_eff_disp);
			const auto v_off_ok = Select(state, b4, splat_b4(check_offset),
			                             Binary(state, spv::OpLogicalAnd, b4,
			                                    splat_b4(off0_no_wrap),
			                                    Binary(state, spv::OpUGreaterThanEqual, b4, v_off, v_off0)),
			                             v_true);
			const auto v_lim_ok = Binary(state, spv::OpULessThanEqual, b4, v_off, splat_u4(eff_lim));
			v_payload_ok = Binary(state, spv::OpLogicalAnd, b4, v_off_ok,
			                      Binary(state, spv::OpLogicalAnd, b4, splat_b4(pre_ok), v_lim_ok));
		}
		const auto v_eff_cond = Binary(state, spv::OpLogicalAnd, b4, v_fits, v_payload_ok);
		const auto v_active = active != 0u ? splat_b4(active) : 0u;
		const auto v_zero = ConstantU32CompositeZero(state, 4u);
		const auto v_safe_idx = speculative_ro ? Select(state, u4, v_eff_cond, v_dword_idx, v_zero) : 0u;
		std::array<uint32_t, 4> dwords_loaded {zero_u32, zero_u32, zero_u32, zero_u32};
		for (uint32_t i = 0; i < components; ++i) {
			if (speculative_ro) {
				dwords_loaded[i] = LoadWordInBounds(ctx, resource, ExtractU32(state, v_safe_idx, i));
			} else {
				const auto cond_i = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeExtract, b, cond_i, v_eff_cond, i);
				const auto idx_i = ExtractU32(state, v_dword_idx, i);
				dwords_loaded[i] = EmitValueOrDefaultIfCondition(
				    state, cond_i, u32, zero_u32, [&]() { return LoadWordInBounds(ctx, resource, idx_i); });
			}
		}
		const auto v_dwords_loaded = ConstructU32Composite(state, 4u, dwords_loaded);
		const auto v_shift = Binary(state, spv::OpShiftLeftLogical, u4,
		                            Binary(state, spv::OpBitwiseAnd, u4, v_eff_addr, v_three), v_three);
		const auto v_raw = Select(state, u4, v_eff_cond,
		                          Binary(state, spv::OpShiftRightLogical, u4, v_dwords_loaded, v_shift), v_zero);
		const auto converted_vec = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, u4, converted_vec, state.live_buffer_vec4_function,
		                          live.vec_lshift, live.vec_right, live.vec_half_shift,
		                          live.vec_is_signed, live.vec_is_norm, live.vec_is_fp16, live.vec_clamp_neg1,
		                          live.vec_denom, live.vec_inv, v_raw);
		const auto vfmt = Select(state, u4, live.vec_convert, converted_vec, live.vec_constant);
		const auto vres = Select(state, u4, live.vec_unknown, v_raw, vfmt);
		const auto out_v4 = v_active != 0u ? Select(state, u4, v_active, vres, v_zero) : vres;
		if (components == 4u) return out_v4;
		if (components == 2u) {
			return ConstructU32Composite(state, 2u,
			                             {ExtractU32(state, out_v4, 0u), ExtractU32(state, out_v4, 1u)});
		}
		const auto narrowed = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpVectorShuffle, TypeU32Vector(state, 3u), narrowed, out_v4, out_v4, 0u, 1u, 2u);
		return narrowed;
	}
	const bool hoisted_one = fast_bounds && raw_count == 1u && !half &&
	                         live.bound_ge_fmt != 0u && live.eff_base_mask != 0u &&
	                         live.check_struct != 0u && live.dwords != 0u &&
	                         state.memory_bounds[binding].struct_max_idx != 0u;
	if (hoisted_one) {
		auto& bounds = state.memory_bounds[binding];
		const auto idx_arg  = args.index != 0u ? args.index : ctx.Arg(inst, 1);
		const auto voff_arg = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
		const auto soff_arg = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
		const bool zero_off = voff_arg == zero_u32 && soff_arg == zero_u32 &&
		                      (args.dynamic_offset == 0u || args.dynamic_offset == zero_u32) && mem.offset == 0u;
		auto idx_lane = idx_arg;
		auto idx_no_wrap = ConstantBool(state, true);
		if (bounds.add_tid != 0u) {
			idx_lane = EmitAddU32(state, idx_arg, RuntimeBufferLane(state, bounds));
			idx_no_wrap = Binary(state, spv::OpUGreaterThanEqual, b, idx_lane, idx_arg);
		}
		const auto record_idx_ok = AndCondition(state, idx_no_wrap,
		                                        Binary(state, spv::OpULessThanEqual, b, idx_lane, bounds.struct_max_idx));
		uint32_t payload_ok = 0u;
		if (zero_off) {
			const auto struct_ok = Select(state, b, live.check_struct, record_idx_ok, ConstantBool(state, true));
			payload_ok = AndCondition(state, live.bound_ge_fmt, struct_ok);
		} else {
			const auto off0 = args.dynamic_offset != 0u
			                      ? Binary(state, spv::OpIAdd, u32, voff_arg, args.dynamic_offset)
			                  : mem.offset == 0u ? voff_arg
			                                     : Binary(state, spv::OpIAdd, u32, voff_arg, ConstantU32(state, mem.offset));
			const auto off0_no_wrap = (args.dynamic_offset != 0u || mem.offset != 0u)
			                              ? Binary(state, spv::OpUGreaterThanEqual, b, off0, voff_arg)
			                              : ConstantBool(state, true);
			const auto eff_lim = Select(state, u32, bounds.raw,
			                            Binary(state, spv::OpISub, u32, live.bound_lim_fmt, soff_arg),
			                            live.bound_lim_fmt);
			const auto raw_soff_ok = Select(state, b, bounds.raw,
			                                Binary(state, spv::OpULessThanEqual, b, soff_arg, live.bound_lim_fmt),
			                                ConstantBool(state, true));
			const auto check_offset = Binary(state, spv::OpLogicalOr, b, bounds.raw, bounds.structured);
			const auto struct_ok = AndCondition(
			    state,
			    Select(state, b, live.check_struct, record_idx_ok, ConstantBool(state, true)),
			    Select(state, b, check_offset, off0_no_wrap, ConstantBool(state, true)));
			payload_ok = AndCondition(state, live.bound_ge_fmt,
			    AndCondition(state, AndCondition(state, raw_soff_ok, struct_ok),
			                 Binary(state, spv::OpULessThanEqual, b, off0, eff_lim)));
		}
		const auto fmt_end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
		const auto fmt_fits = AndCondition(state,
		    Binary(state, spv::OpUGreaterThanEqual, b, fmt_end, start),
		    Binary(state, spv::OpULessThan, b, fmt_end, resource.byte_size));
		const auto raw_elem = Binary(state, spv::OpULessThan, b,
		                             Binary(state, spv::OpShiftRightLogical, u32, start, ConstantU32(state, 2u)),
		                             live.dwords);
		auto eff_cond = AndCondition(state, Select(state, b, live.unknown, raw_elem, fmt_fits), payload_ok);
		if (active != 0u) eff_cond = AndCondition(state, active, eff_cond);
		const auto eff_addr = Binary(state, spv::OpIAdd, u32,
		                             Binary(state, spv::OpBitwiseAnd, u32, start, live.eff_base_mask),
		                             live.eff_offset_0);
		const auto raw_word = read_raw_at(eff_addr, eff_cond);
		const auto converted = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, u32, converted, state.live_buffer_component_function,
		                          live.lshift[0], live.right[0], live.half_shift[0],
		                          live.is_signed[0], live.is_norm[0], live.is_fp16[0], live.clamp_neg1[0],
		                          live.denom[0], live.inv[0], raw_word);
		const auto formatted = Select(state, u32, live.convert[0], converted, live.constant[0]);
		const auto result = Select(state, u32, live.unknown, raw_word, formatted);
		return active != 0u ? Select(state, u32, active, result, zero_u32) : result;
	}
	uint32_t fmt_in_bounds = 0u;
	std::array<uint32_t, 4> raw_starts {};
	std::array<uint32_t, 4> raw_bounds {};
	if (fast_bounds) {
		auto& bounds = state.memory_bounds[binding];
		const auto stride = state.memory_strides[binding];
		const auto bytes = resource.byte_size;
		const bool hoisted_fmt = live.bound_ge_fmt != 0u && bounds.struct_max_idx != 0u && live.dwords != 0u && live.check_struct != 0u;
		const auto available = hoisted_fmt ? 0u : Binary(state, spv::OpISub, u32, bytes, resource.byte_offset);
		const auto bytes_ge_off = hoisted_fmt ? 0u : Binary(state, spv::OpUGreaterThanEqual, b, bytes, resource.byte_offset);
		const auto bytes_gt_off = hoisted_fmt ? 0u : Binary(state, spv::OpUGreaterThan, b, bytes, resource.byte_offset);
		const auto idx_arg = args.index != 0u ? args.index : ctx.Arg(inst, 1);
		const auto voff_arg = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
		const auto soff_arg = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
		const auto off0 = args.dynamic_offset != 0u
		                      ? Binary(state, spv::OpIAdd, u32, voff_arg, args.dynamic_offset)
		                  : mem.offset == 0u ? voff_arg
		                                     : Binary(state, spv::OpIAdd, u32, voff_arg, ConstantU32(state, mem.offset));
		const auto off0_no_wrap = (args.dynamic_offset != 0u || mem.offset != 0u)
		                              ? Binary(state, spv::OpUGreaterThanEqual, b, off0, voff_arg)
		                              : ConstantBool(state, true);
		auto idx_lane = idx_arg;
		auto idx_no_wrap = ConstantBool(state, true);
		if (bounds.add_tid != 0u) {
			idx_lane = EmitAddU32(state, idx_arg, RuntimeBufferLane(state, bounds));
			idx_no_wrap = Binary(state, spv::OpUGreaterThanEqual, b, idx_lane, idx_arg);
		}
		if (bounds.struct_max_idx == 0u) {
			bounds.struct_max_idx = state.builder.InFunctionPrologue([&] {
				const auto avail_p = Binary(state, spv::OpISub, u32, state.memory_byte_sizes[binding],
				                            state.memory_byte_offsets[binding]);
				const auto last = Binary(state, spv::OpISub, u32, avail_p, ConstantU32(state, 1u));
				return Binary(state, spv::OpUDiv, u32, last, EmitUMax32(state, stride, ConstantU32(state, 1u)));
			});
		}
		const auto record_idx_ok = AndCondition(state, idx_no_wrap,
		                                        Binary(state, spv::OpULessThanEqual, b, idx_lane, bounds.struct_max_idx));
		const auto fmt_end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
		const auto fmt_fits = AndCondition(state,
		    Binary(state, spv::OpUGreaterThanEqual, b, fmt_end, start),
		    Binary(state, spv::OpULessThan, b, fmt_end, bytes));
		if (hoisted_fmt) {
			const auto eff_lim = Select(state, u32, bounds.raw,
			                            Binary(state, spv::OpISub, u32, live.bound_lim_fmt, soff_arg),
			                            live.bound_lim_fmt);
			const auto raw_soff_ok = Select(state, b, bounds.raw,
			                                Binary(state, spv::OpULessThanEqual, b, soff_arg, live.bound_lim_fmt),
			                                ConstantBool(state, true));
			const auto check_offset = Binary(state, spv::OpLogicalOr, b, bounds.raw, bounds.structured);
			const auto struct_fmt_ok = AndCondition(
			    state,
			    Select(state, b, live.check_struct, record_idx_ok, ConstantBool(state, true)),
			    Select(state, b, check_offset, off0_no_wrap, ConstantBool(state, true)));
			fmt_in_bounds = AndCondition(state, fmt_fits,
			    AndCondition(state, live.bound_ge_fmt,
			                 AndCondition(state, AndCondition(state, raw_soff_ok, struct_fmt_ok),
			                              Binary(state, spv::OpULessThanEqual, b, off0, eff_lim))));
		} else {
			const auto record_ok = AndCondition(state, bytes_gt_off, record_idx_ok);
			const auto after_soff = Binary(state, spv::OpISub, u32, available, soff_arg);
			const auto soff_ok = AndCondition(state, bytes_ge_off,
			                                  Binary(state, spv::OpULessThanEqual, b, soff_arg, available));
			const auto raw_fmt_ok = AndCondition(state, soff_ok,
			    AndCondition(state, off0_no_wrap,
			                 AndCondition(state, Binary(state, spv::OpULessThanEqual, b, live.bytes, after_soff),
			                              Binary(state, spv::OpULessThanEqual, b, off0,
			                                     Binary(state, spv::OpISub, u32, after_soff, live.bytes)))));
			const auto struct_fmt_ok = AndCondition(state, record_ok,
			    AndCondition(state, off0_no_wrap,
			                 AndCondition(state, Binary(state, spv::OpUGreaterThanEqual, b, stride, live.bytes),
			                              Binary(state, spv::OpULessThanEqual, b, off0,
			                                     Binary(state, spv::OpISub, u32, stride, live.bytes)))));
			fmt_in_bounds = AndCondition(state, fmt_fits,
			    Select(state, b, bounds.raw, raw_fmt_ok,
			           Select(state, b, bounds.structured, struct_fmt_ok, ConstantBool(state, true))));
		}
		uint32_t base_payload_ok = 0u, base_payload_lim = 0u;
		if (hoisted_fmt && live.bound_ge_4 != 0u) {
			const auto eff_lim = Select(state, u32, bounds.raw,
			                            Binary(state, spv::OpISub, u32, live.bound_lim_4, soff_arg),
			                            live.bound_lim_4);
			const auto raw_soff_ok = Select(state, b, bounds.raw,
			                                Binary(state, spv::OpULessThanEqual, b, soff_arg, live.bound_lim_4),
			                                ConstantBool(state, true));
			const auto struct_rec_ok = Select(state, b, live.check_struct, record_idx_ok, ConstantBool(state, true));
			base_payload_ok = AndCondition(state, live.bound_ge_4, AndCondition(state, raw_soff_ok, struct_rec_ok));
			base_payload_lim = eff_lim;
		} else {
			const auto four = ConstantU32(state, 4u);
			const auto avail_use = hoisted_fmt ? Binary(state, spv::OpISub, u32, bytes, resource.byte_offset) : available;
			const auto ge_use = hoisted_fmt ? Binary(state, spv::OpUGreaterThanEqual, b, bytes, resource.byte_offset) : bytes_ge_off;
			const auto gt_use = hoisted_fmt ? Binary(state, spv::OpUGreaterThan, b, bytes, resource.byte_offset) : bytes_gt_off;
			const auto after_soff = Binary(state, spv::OpISub, u32, avail_use, soff_arg);
			const auto soff_ok = AndCondition(state, ge_use, Binary(state, spv::OpULessThanEqual, b, soff_arg, avail_use));
			const auto raw4_ok = AndCondition(state, soff_ok, Binary(state, spv::OpULessThanEqual, b, four, after_soff));
			const auto raw4_lim = Binary(state, spv::OpISub, u32, after_soff, four);
			const auto struct4_ok = AndCondition(state, AndCondition(state, gt_use, record_idx_ok),
			                                     Binary(state, spv::OpUGreaterThanEqual, b, stride, four));
			const auto struct4_lim = Binary(state, spv::OpISub, u32, stride, four);
			base_payload_ok = Select(state, b, bounds.raw, raw4_ok,
			                         Select(state, b, bounds.structured, struct4_ok, ConstantBool(state, true)));
			base_payload_lim = Select(state, u32, bounds.raw, raw4_lim,
			                          Select(state, u32, bounds.structured, struct4_lim, ConstantU32(state, UINT32_MAX)));
		}
		const auto dwords_use = live.dwords != 0u ? live.dwords : Binary(state, spv::OpShiftRightLogical, u32, bytes, ConstantU32(state, 2u));
		const auto shift = bounds.swizzle_shift != 0u ? bounds.swizzle_shift : zero_u32;
		const auto check_offset = Binary(state, spv::OpLogicalOr, b, bounds.raw, bounds.structured);
		const auto off0_guard = Select(state, b, check_offset, off0_no_wrap, ConstantBool(state, true));
		for (uint32_t i = 0; i < raw_count; ++i) {
			if (i == 0u) {
				raw_starts[i] = start;
				const auto raw_elem = Binary(state, spv::OpULessThan, b,
				                             Binary(state, spv::OpShiftRightLogical, u32, start, ConstantU32(state, 2u)),
				                             dwords_use);
				const auto lim_ok = Binary(state, spv::OpULessThanEqual, b, off0, base_payload_lim);
				raw_bounds[i] = AndCondition(state, AndCondition(state, raw_elem, off0_guard),
				                             AndCondition(state, base_payload_ok, lim_ok));
			} else {
				const auto disp = ConstantU32(state, i * 4u);
				const auto step = live.step_4 != 0u
				    ? (i == 1u ? live.step_4 : Binary(state, spv::OpIMul, u32, ConstantU32(state, i), live.step_4))
				    : (shift == zero_u32 ? disp : Binary(state, spv::OpShiftLeftLogical, u32, disp, shift));
				const auto addr = Binary(state, spv::OpIAdd, u32, start, step);
				const auto addr_ok = Binary(state, spv::OpUGreaterThanEqual, b, addr, start);
				const auto off = Binary(state, spv::OpIAdd, u32, off0, disp);
				const auto off_ok = Select(state, b, check_offset,
				                           AndCondition(state, off0_no_wrap,
				                                        Binary(state, spv::OpUGreaterThanEqual, b, off, off0)),
				                           ConstantBool(state, true));
				const auto raw_elem = Binary(state, spv::OpULessThan, b,
				                             Binary(state, spv::OpShiftRightLogical, u32, addr, ConstantU32(state, 2u)),
				                             dwords_use);
				const auto lim_ok = Binary(state, spv::OpULessThanEqual, b, off, base_payload_lim);
				raw_starts[i] = addr;
				raw_bounds[i] = AndCondition(state, AndCondition(state, addr_ok, raw_elem),
				                             AndCondition(state, off_ok, AndCondition(state, base_payload_ok, lim_ok)));
			}
		}
	} else {
		fmt_in_bounds = RuntimeFormattedInBounds(ctx, inst, mem, resource, start, live.bytes, live.last_byte, args);
		for (uint32_t i = 0; i < raw_count; ++i) {
			auto word_args = args;
			uint32_t word_start = start;
			const auto rebased = RebaseRawComponent(mem, i);
			if (i != 0u) {
				if (word_args.index != 0u) {
					word_args.dynamic_offset = Binary(state, spv::OpIAdd, u32, args.dynamic_offset, ConstantU32(state, i * 4u));
				}
				word_start = ByteAddress(ctx, inst, rebased, resource.byte_offset, word_args);
			}
			const auto raw_index = Binary(state, spv::OpShiftRightLogical, u32, word_start, ConstantU32(state, 2u));
			const auto raw_fits = StorageBufferElementInBounds(state, rebased, resource, raw_index);
			raw_starts[i] = word_start;
			raw_bounds[i] = BufferIndexInBounds(ctx, inst, rebased, resource, raw_fits, {.bytes = 4u}, word_args);
		}
	}
	if (raw_count == 1u && !half) {
		auto eff_cond = Select(state, b, live.unknown, raw_bounds[0], fmt_in_bounds);
		if (active != 0u) eff_cond = AndCondition(state, active, eff_cond);
		const auto eff_addr = Select(state, u32, live.unknown, EmitAndConstant(state, raw_starts[0], ~3u),
		                             Binary(state, spv::OpIAdd, u32, fmt_base, live.offset[0]));
		const auto raw_word = read_raw_at(eff_addr, eff_cond);
		const auto converted = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, u32, converted, state.live_buffer_component_function,
		                          live.lshift[0], live.right[0], live.half_shift[0],
		                          live.is_signed[0], live.is_norm[0], live.is_fp16[0], live.clamp_neg1[0],
		                          live.denom[0], live.inv[0], raw_word);
		const auto formatted = Select(state, u32, live.convert[0], converted, live.constant[0]);
		const auto result = Select(state, u32, live.unknown, raw_word, formatted);
		return active != 0u ? Select(state, u32, active, result, zero_u32) : result;
	}
	std::array<uint32_t, 4> raw_words {};
	std::array<uint32_t, 4> raw_fallbacks {};
	for (uint32_t i = 0; i < raw_count; ++i) {
		const auto is_fmt = i < count;
		auto eff_cond = is_fmt ? Select(state, b, live.unknown, raw_bounds[i], fmt_in_bounds)
		                       : AndCondition(state, live.unknown, raw_bounds[i]);
		if (active != 0u) eff_cond = AndCondition(state, active, eff_cond);
		const auto eff_addr = is_fmt ? Select(state, u32, live.unknown, EmitAndConstant(state, raw_starts[i], ~3u),
		                                      Binary(state, spv::OpIAdd, u32, fmt_base, live.offset[i]))
		                             : EmitAndConstant(state, raw_starts[i], ~3u);
		const auto loaded = read_raw_at(eff_addr, eff_cond);
		if (i < count) raw_words[i] = loaded;
		if (i < components) raw_fallbacks[i] = loaded;
	}
	const bool have_vec_packed = !half && components == 4u && count == 4u && live.vec_lshift != 0u;
	if (have_vec_packed && state.live_buffer_vec4_function != 0u) {
		const auto u4 = TypeU32Vector(state, 4u);
		const auto b4 = TypeBoolVector(state, 4u);
		const auto vraw = ConstructU32Composite(state, 4u, raw_words);
		const auto converted_vec = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, u4, converted_vec, state.live_buffer_vec4_function,
		                          live.vec_lshift, live.vec_right, live.vec_half_shift,
		                          live.vec_is_signed, live.vec_is_norm, live.vec_is_fp16, live.vec_clamp_neg1,
		                          live.vec_denom, live.vec_inv, vraw);
		const auto vfmt = Select(state, u4, live.vec_convert, converted_vec, live.vec_constant);
		const auto vres = Select(state, u4, live.vec_unknown, vraw, vfmt);
		if (active != 0u) {
			const auto active4 = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, b4, active4, active, active, active, active);
			return Select(state, u4, active4, vres, ConstantU32CompositeZero(state, 4u));
		}
		return vres;
	}
	std::array<uint32_t, 4> values {};
	if (count > 1u && state.live_buffer_vec4_function != 0u) {
		const auto u4 = TypeU32Vector(state, 4u);
		const auto f4 = TypeF32Vector(state, 4u);
		const auto b4 = TypeBoolVector(state, 4u);
		const auto pack_u4 = [&](const std::array<uint32_t, 4>& arr, uint32_t pad) {
			std::array<uint32_t, 4> padded {arr[0], arr[1], arr[2], arr[3]};
			for (uint32_t i = count; i < 4u; ++i) padded[i] = pad;
			return ConstructU32Composite(state, 4u, padded);
		};
		const auto pack_f4 = [&](const std::array<uint32_t, 4>& arr, uint32_t pad) {
			std::array<uint32_t, 4> padded {arr[0], arr[1], arr[2], arr[3]};
			for (uint32_t i = count; i < 4u; ++i) padded[i] = pad;
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, f4, id, padded[0], padded[1], padded[2], padded[3]);
			return id;
		};
		const auto pack_b4 = [&](const std::array<uint32_t, 4>& arr, uint32_t pad) {
			std::array<uint32_t, 4> padded {arr[0], arr[1], arr[2], arr[3]};
			for (uint32_t i = count; i < 4u; ++i) padded[i] = pad;
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, b4, id, padded[0], padded[1], padded[2], padded[3]);
			return id;
		};
		const auto converted_vec = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpFunctionCall, u4, converted_vec, state.live_buffer_vec4_function,
		    live.vec_lshift != 0u ? live.vec_lshift : pack_u4(live.lshift, live.lshift[0]),
		    live.vec_right != 0u ? live.vec_right : pack_u4(live.right, live.right[0]),
		    live.vec_half_shift != 0u ? live.vec_half_shift : pack_u4(live.half_shift, live.half_shift[0]),
		    live.vec_is_signed != 0u ? live.vec_is_signed : pack_b4(live.is_signed, live.is_signed[0]),
		    live.vec_is_norm != 0u ? live.vec_is_norm : pack_b4(live.is_norm, live.is_norm[0]),
		    live.vec_is_fp16 != 0u ? live.vec_is_fp16 : pack_b4(live.is_fp16, live.is_fp16[0]),
		    live.vec_clamp_neg1 != 0u ? live.vec_clamp_neg1 : pack_b4(live.clamp_neg1, live.clamp_neg1[0]),
		    live.vec_denom != 0u ? live.vec_denom : pack_f4(live.denom, live.denom[0]),
		    live.vec_inv != 0u ? live.vec_inv : pack_f4(live.inv, live.inv[0]),
		    pack_u4(raw_words, zero_u32));
		for (uint32_t output = 0; output < count; ++output) {
			values[output] = Select(state, u32, live.convert[output], ExtractU32(state, converted_vec, output),
			                        live.constant[output]);
		}
	} else {
		for (uint32_t output = 0; output < count; ++output) {
			const auto converted = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionCall, u32, converted, state.live_buffer_component_function,
			                          live.lshift[output], live.right[output], live.half_shift[output],
			                          live.is_signed[output], live.is_norm[output], live.is_fp16[output],
			                          live.clamp_neg1[output], live.denom[output], live.inv[output], raw_words[output]);
			values[output] = Select(state, u32, live.convert[output], converted, live.constant[output]);
		}
	}
	uint32_t decoded_result = 0;
	if (!half) {
		std::array<uint32_t, 4> final_vals {};
		for (uint32_t word = 0; word < components; ++word) {
			const auto val = Select(state, u32, live.unknown, raw_fallbacks[word], values[word]);
			final_vals[word] = active != 0u ? Select(state, u32, active, val, zero_u32) : val;
		}
		decoded_result = ConstructU32Composite(state, components, final_vals);
	} else {
		const auto narrow = [&](uint32_t component) {
			if (component >= count) return ConstantU32(state, 0u);
			const auto value   = values[component];
			const auto as_uint = EmitUMin32(state, value, ConstantU32(state, 0xffffu));
			const auto as_sint = EmitSMin32(state, EmitSMax32(state, value, ConstantU32(state, 0xffff8000u)), ConstantU32(state, 0x7fffu));
			return Select(state, u32, live.is_uint, as_uint, as_sint);
		};
		const auto real = [&](uint32_t component) {
			return component >= count ? ConstantF32(state, 0) : EmitBitCastF32U32(state, values[component]);
		};
		std::array<uint32_t, 4> packed {};
		for (uint32_t word = 0; word < components; word++) {
			const auto integer = Binary(state, spv::OpBitwiseOr, u32,
			                            Binary(state, spv::OpBitwiseAnd, u32, narrow(word * 2u), ConstantU32(state, 0xffffu)),
			                            Binary(state, spv::OpShiftLeftLogical, u32, narrow(word * 2u + 1u), ConstantU32(state, 16u)));
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair, real(word * 2u), real(word * 2u + 1u));
			const auto halves = EmitPackHalf2x16(state, pair);
			const auto val = Select(state, u32, live.unknown, raw_fallbacks[word], Select(state, u32, live.integer, integer, halves));
			packed[word] = active != 0u ? Select(state, u32, active, val, zero_u32) : val;
		}
		decoded_result = ConstructU32Composite(state, components, packed);
	}
	return decoded_result;
}

const EmitterState::RuntimeFormatMeta& RuntimeFormatMetaFor(EmitterState& state, const IR::MemoryInfo& mem) {
	const auto binding = state.program.info.buffers[mem.resource].descriptor_index;
	uint64_t   key     = 0u;
	if (state.program.table_mode && mem.resource < state.table_buffer_words.size() &&
	    state.table_buffer_words[mem.resource] != 0u) {
		key = (uint64_t {0} << 32u) | state.table_buffer_words[mem.resource];
	} else if (UsesLiveFormat(state, mem)) {
		key = (uint64_t {1} << 32u) | state.memory_formats[binding];
	} else {
		key = (uint64_t {2} << 32u) | binding;
	}
	auto [it, inserted] = state.runtime_formats.try_emplace(key);
	if (!inserted) return it->second;
	it->second = state.builder.InFunctionPrologue([&] {
		const auto u32      = TypeU32(state);
		const auto b        = TypeBool(state);
		const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
		EmitterState::RuntimeFormatMeta meta;
		meta.word           = RuntimeFormatWord(state, mem);
		meta.format         = EmitBitFieldUExtract(state, meta.word, constant(12u), constant(7u));
		const auto geometry = RuntimeFormatGeometry(state, meta.format);
		const auto field    = [&](uint32_t index) { return ExtractU32(state, geometry, index); };
		meta.bytes          = field(0u);
		meta.nonzero        = Binary(state, spv::OpINotEqual, b, meta.bytes, constant(0u));
		meta.last_byte      = Binary(state, spv::OpISub, u32, EmitUMax32(state, meta.bytes, constant(1u)), constant(1u));
		meta.count          = field(1u);
		const auto last     = Binary(state, spv::OpISub, u32, meta.count, constant(1u));
		const auto step     = field(2u);
		for (uint32_t component = 1u; component < 4u; ++component) {
			meta.step_offsets[component] =
			    Binary(state, spv::OpIMul, u32, EmitUMin32(state, constant(component), last), step);
		}
		const auto shape   = field(3u);
		meta.base_mask_std = Unary(state, spv::OpNot, u32, EmitAndConstant(state, shape, 3u));
		meta.base_mask_vtx =
		    Unary(state, spv::OpNot, u32, EmitBitFieldUExtract(state, shape, constant(4u), constant(2u)));
		const auto kind = EmitBitFieldUExtract(state, shape, constant(2u), constant(2u));
		meta.is_uint    = Binary(state, spv::OpIEqual, b, kind, constant(1u));
		meta.is_sint    = Binary(state, spv::OpIEqual, b, kind, constant(2u));
		meta.is_int     = Binary(state, spv::OpLogicalOr, b, meta.is_uint, meta.is_sint);
		if (state.formatted_element_table != 0u) {
			const auto u4 = TypeU32Vector(state, 4);
			const auto known = Select(state, u32,
			                          Binary(state, spv::OpULessThan, b, meta.format,
			                                 constant(state.formatted_element_format_count)),
			                          meta.format, constant(0u));
			const auto base_idx = Binary(state, spv::OpIMul, u32, known, constant(3u));
			const auto load_row = [&](uint32_t row) {
				const auto idx = row == 0u ? base_idx : Binary(state, spv::OpIAdd, u32, base_idx, constant(row));
				const auto ptr = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u4), ptr,
				                          state.formatted_element_table, idx);
				const auto val = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpLoad, u4, val, ptr);
				return val;
			};
			meta.lut_entry = load_row(0u);
			meta.lut_denom = load_row(1u);
			meta.lut_inv   = load_row(2u);
		}
		return meta;
	});
	return it->second;
}

uint32_t LoadRuntimeFormatted(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                              const MemoryResourceAccess& resource, uint32_t components) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto u4    = TypeU32Vector(state, 4);
	const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
	const auto& meta    = RuntimeFormatMetaFor(state, mem);
	const auto start    = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto in_bounds =
	    AndCondition(state, meta.nonzero,
	                 RuntimeFormattedInBounds(ctx, inst, mem, resource, start, meta.bytes, meta.last_byte));
	const auto base_mask = ExactVertexFetch(state, mem) ? meta.base_mask_vtx : meta.base_mask_std;
	const auto base      = Binary(state, spv::OpBitwiseAnd, u32, start, base_mask);
	const auto raw = EmitValueOrDefaultIfCondition(state, in_bounds, u4, ConstantU32CompositeZero(state, 4), [&]() {
		std::array<uint32_t, 4> address {base, 0, 0, 0};
		for (uint32_t component = 1; component < 4u; component++) {
			address[component] = Binary(state, spv::OpIAdd, u32, base, meta.step_offsets[component]);
		}
		std::array<uint32_t, 4> words {};
		for (uint32_t component = 0; component < 4u; component++) {
			const auto dword = LoadWordInBounds(ctx, resource,
			                                    Binary(state, spv::OpShiftRightLogical, u32, address[component], constant(2)));
			words[component] = Binary(state, spv::OpShiftRightLogical, u32, dword,
			                          Binary(state, spv::OpShiftLeftLogical, u32,
			                                 EmitAndConstant(state, address[component], 3u), constant(3)));
		}
		return ConstructU32Composite(state, 4, words);
	});
	const auto decoded = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, u4, decoded, state.formatted_element_function, meta.lut_entry,
	                          meta.lut_denom, meta.lut_inv, meta.word, meta.count, raw);
	const bool half  = mem.data_bits == 16u;
	const auto outputs = half ? mem.component_count : components;
	if (!half && outputs == 4u) return decoded;
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < outputs; output++) values[output] = ExtractU32(state, decoded, output);
	if (!half) return ConstructU32Composite(state, components, values);
	const auto narrow  = [&](uint32_t component) {
		if (component >= outputs) return constant(0u);
		const auto value   = values[component];
		const auto as_uint = EmitUMin32(state, value, constant(0xffffu));
		const auto as_sint = EmitSMin32(state, EmitSMax32(state, value, constant(0xffff8000u)), constant(0x7fffu));
		return Select(state, u32, meta.is_uint, as_uint, as_sint);
	};
	const auto real = [&](uint32_t component) {
		return component >= outputs ? ConstantF32(state, 0) : EmitBitCastF32U32(state, values[component]);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t pair = 0; pair < components; pair++) {
		const auto integer = Binary(state, spv::OpBitwiseOr, u32,
		                            Binary(state, spv::OpBitwiseAnd, u32, narrow(pair * 2u), constant(0xffffu)),
		                            Binary(state, spv::OpShiftLeftLogical, u32, narrow(pair * 2u + 1u), constant(16u)));
		const auto floats = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), floats, real(pair * 2u),
		                          real(pair * 2u + 1u));
		const auto halves = EmitPackHalf2x16(state, floats);
		packed[pair] = Select(state, u32, meta.is_int, integer, halves);
	}
	return ConstructU32Composite(state, components, packed);
}

struct LiveFormatBindingShape {
	uint32_t binding        = 0u;
	uint32_t output_count   = 0u;
	uint32_t raw_count      = 0u;
	uint32_t store_given    = 0u;
	uint32_t store_slot     = 1u;
	uint32_t lane_half      = 0u;
	bool     is_store       = false;
	bool     pack_vec       = false;
	bool     fold_unknown   = false;
	bool     has_stride     = false;
	bool     has_bounds     = false;
	bool     has_addressing = false;
	bool     has_add_tid    = false;
	bool     has_relaxed    = false;
	bool     has_half       = false;
};

LiveFormatBindingShape LiveFormatBindingShapeFor(
    const EmitterState& state, const EmitterState::LiveFormatHelperKey& key) {
	const auto& buffer         = state.program.info.buffers[key.resource];
	const bool  has_stride     = IR::HasRuntimeStride(buffer.packed_stride);
	const bool  has_bounds     = has_stride && (buffer.packed_stride & (1u << 14u)) == 0u &&
	                             buffer.source < state.program.descriptor_sources.size() &&
	                             !state.program.descriptor_sources[buffer.source].indirect_descriptor;
	const bool  has_addressing = has_bounds && (buffer.packed_stride & IR::RuntimeBufferAddressing) != 0u;
	const bool  has_half       = !key.is_store && key.data_bits == 16u;
	const auto  output_count   = key.is_store ? 0u : (has_half ? key.component_count : key.components);
	IR::MemoryInfo mem {};
	mem.data_bits       = key.data_bits;
	mem.component_count = key.component_count;
	const uint32_t store_given = key.is_store ? std::min(FormattedStoreDataCount(mem, key.components), 4u) : 0u;
	return {
	    .binding        = buffer.descriptor_index,
	    .output_count   = output_count,
	    .raw_count      = key.is_store ? 0u : std::max(output_count, key.components),
	    .store_given    = store_given,
	    .store_slot     = key.data_bits == 16u ? 0u : 1u,
	    .lane_half      = key.lane_half,
	    .is_store       = key.is_store,
	    .pack_vec       = !key.is_store && !has_half && key.components >= 2u && key.components <= 4u &&
	                      output_count == key.components && has_addressing,
	    .fold_unknown   = key.is_store && key.components == 1u,
	    .has_stride     = has_stride,
	    .has_bounds     = has_bounds,
	    .has_addressing = has_addressing,
	    .has_add_tid    = has_addressing && state.program.stage == ShaderType::Compute,
	    .has_relaxed    = has_bounds && state.profile.robust_buffer_access,
	    .has_half       = has_half,
	};
}

uint32_t LiveFormatBindingType(EmitterState& state, const LiveFormatBindingShape& shape) {
	const auto u32     = TypeU32(state);
	const auto f32     = TypeF32(state);
	const auto boolean = TypeBool(state);
	const auto u4      = TypeU32Vector(state, 4u);
	const auto f4      = TypeF32Vector(state, 4u);
	const auto b4      = TypeBoolVector(state, 4u);
	std::vector<uint32_t> members {u32, u32, u32, u32, u32, boolean};
	if (shape.has_stride) members.push_back(u32);
	if (shape.has_bounds) {
		members.push_back(boolean);
		members.push_back(boolean);
		members.push_back(u32);
		if (shape.has_relaxed) members.push_back(boolean);
		if (shape.has_addressing) {
			members.push_back(u32);
			members.push_back(u32);
			if (shape.has_add_tid) members.push_back(u32);
		}
	}
	if (shape.is_store) {
		members.push_back(u32);
		members.push_back(u32);
		members.push_back(u32);
		members.push_back(u32);
		if (shape.has_bounds) {
			members.push_back(boolean);
			members.push_back(u32);
			members.push_back(boolean);
		}
		for (uint32_t c = 0; c < shape.store_given; ++c) {
			members.push_back(u4);
			members.push_back(u32);
			members.push_back(u32);
		}
	} else {
		members.push_back(u32);
		const bool one_fast = shape.raw_count == 1u && !shape.has_half;
		if (shape.has_bounds) {
			members.push_back(boolean);
			members.push_back(boolean);
			members.push_back(u32);
			if (!one_fast && !shape.pack_vec && shape.raw_count > 0u) {
				members.push_back(boolean);
				members.push_back(u32);
				if (shape.raw_count > 1u && shape.has_addressing) members.push_back(u32);
			}
		}
		if (shape.pack_vec || one_fast) members.push_back(u32);
		if (shape.pack_vec) {
			members.push_back(u4);
			if (shape.has_bounds) {
				members.push_back(u4);
				members.push_back(b4);
			}
			members.push_back(u4);
			members.push_back(b4);
			members.push_back(u4);
			members.push_back(u4);
			members.push_back(u4);
			members.push_back(b4);
			members.push_back(b4);
			members.push_back(b4);
			members.push_back(b4);
			members.push_back(f4);
			members.push_back(f4);
			members.push_back(u4);
			members.push_back(b4);
			members.push_back(b4);
		} else {
			for (uint32_t o = 0; o < shape.output_count; ++o) {
				members.push_back(u32);
				members.push_back(u32);
				members.push_back(u32);
				members.push_back(u32);
				members.push_back(boolean);
				members.push_back(boolean);
				members.push_back(boolean);
				members.push_back(boolean);
				members.push_back(f32);
				members.push_back(f32);
				members.push_back(u32);
				members.push_back(boolean);
			}
		}
		if (shape.has_half) {
			members.push_back(boolean);
			members.push_back(boolean);
		}
	}
	return state.builder.Type(spv::OpTypeStruct, std::span<const uint32_t>(members));
}

uint32_t PackLiveFormatBinding(
    EmitterState& state, const EmitterState::LiveFormatHelperKey& key, uint32_t binding_type) {
	const auto shape = LiveFormatBindingShapeFor(state, key);
	const std::array<uint32_t, 6> cache_key {
	    key.resource, uint32_t(shape.is_store),
	    shape.is_store ? shape.output_count : (shape.pack_vec ? 4u : shape.output_count),
	    shape.is_store ? uint32_t(shape.has_half) : (uint32_t(shape.has_half) | (shape.pack_vec ? 2u : 0u)),
	    shape.is_store ? (shape.store_given | (shape.fold_unknown ? 0x10u : 0u) | (shape.store_slot << 5u))
	                   : (shape.pack_vec ? 4u : shape.raw_count),
	    shape.lane_half};
	if (const auto found = state.live_format_binding_values.find(cache_key);
	    found != state.live_format_binding_values.end()) {
		return found->second;
	}
	const auto packed = state.builder.InFunctionPrologue([&] {
		const auto u32     = TypeU32(state);
		const auto boolean = TypeBool(state);
		const auto u4      = TypeU32Vector(state, 4u);
		const auto b4      = TypeBoolVector(state, 4u);
		const auto b       = shape.binding;
		if (state.memory_byte_offsets[b] == 0u) {
			const auto offset_word =
			    EmitShaderDataDwordLoad(state, state.program.bindings.memory_offset_dword + b / 4u);
			state.memory_byte_offsets[b] = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
			    state, offset_word, ConstantU32(state, (b & 3u) * 8u), ConstantU32(state, 8u));
			state.memory_byte_sizes[b] =
			    EmitShaderDataDwordLoad(state, state.program.bindings.MemorySizeDword() + b);
		}
		if (state.live_formats[b].format == 0u) {
			state.live_formats[b] = LiveFormatFieldsForBinding(state, b, shape.is_store ? 0u : 4u);
		} else if (!shape.is_store && state.live_format_table != 0u && state.live_formats[b].lshift[0] == 0u) {
			PopulateLiveFormatOutputs(state, b, state.live_formats[b], 4u);
		}
		auto& live   = state.live_formats[b];
		auto& bounds = state.memory_bounds[b];
		if (shape.is_store && live.store_kind[0] == 0u) {
			const auto fields = LiveFormatStoreFields(state, live);
			live.store_kind   = fields.kind;
			live.store_size   = fields.size;
			live.store_offset = fields.offset;
		}
		const auto byte_off  = state.memory_byte_offsets[b];
		const auto byte_size = state.memory_byte_sizes[b];
		std::vector<uint32_t> values {
		    byte_off,
		    byte_size,
		    live.bytes,
		    live.last_byte,
		    live.base_mask,
		    live.unknown,
		};
		if (shape.has_stride) values.push_back(state.memory_strides[b]);
		uint32_t sw_shift = 0u;
		if (shape.has_bounds) {
			const auto stride = state.memory_strides[b];
			const auto avail  = Binary(state, spv::OpISub, u32, byte_size, byte_off);
			if (bounds.struct_max_idx == 0u) {
				bounds.struct_max_idx = Binary(state, spv::OpUDiv, u32,
				                               Binary(state, spv::OpISub, u32, avail, ConstantU32(state, 1u)),
				                               EmitUMax32(state, stride, ConstantU32(state, 1u)));
			}
			values.push_back(bounds.structured);
			values.push_back(bounds.raw);
			values.push_back(bounds.struct_max_idx);
			if (shape.has_relaxed) values.push_back(bounds.relaxed);
			if (shape.has_addressing) {
				sw_shift = Select(state, u32, bounds.swizzle,
				                  Binary(state, spv::OpIAdd, u32, bounds.index_stride, ConstantU32(state, 3u)),
				                  ConstantU32(state, 0u));
				const auto sw_mask = Binary(state, spv::OpISub, u32,
				                            Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1u), sw_shift),
				                            ConstantU32(state, 1u));
				values.push_back(sw_shift);
				values.push_back(sw_mask);
				if (shape.has_add_tid) {
					auto& lane = bounds.lane[shape.lane_half];
					if (lane == 0u) {
						const auto saved_half = state.lane_half;
						state.lane_half = shape.lane_half;
						const auto subgroup_size = state.input_info.compute != nullptr ? state.input_info.compute->host_subgroup_size : 0u;
						const auto lane_idx = subgroup_size != 0u && subgroup_size < 32u
						    ? Binary(state, spv::OpBitwiseAnd, u32, EmitLocalInvocationIndex(state),
						             ConstantU32(state, state.program.wave_size - 1u))
						    : BufferLane(state);
						lane = Select(state, u32, bounds.add_tid, lane_idx, ConstantU32(state, 0u));
						state.lane_half = saved_half;
					}
					values.push_back(lane);
				}
			}
		}
		if (shape.is_store) {
			const auto eff_bytes = shape.fold_unknown
			    ? Select(state, u32, live.unknown, ConstantU32(state, 4u), live.bytes)
			    : live.bytes;
			const auto eff_base_mask = shape.fold_unknown
			    ? Select(state, u32, live.unknown, ConstantU32(state, ~3u), live.base_mask)
			    : live.base_mask;
			const auto eff_count = shape.fold_unknown
			    ? Select(state, u32, live.unknown, ConstantU32(state, 1u), live.count)
			    : live.count;
			const auto dwords = Binary(state, spv::OpShiftRightLogical, u32, byte_size, ConstantU32(state, 2u));
			values.push_back(eff_bytes);
			values.push_back(eff_base_mask);
			values.push_back(eff_count);
			values.push_back(dwords);
			if (shape.has_bounds) {
				const auto stride = state.memory_strides[b];
				const auto avail  = Binary(state, spv::OpISub, u32, byte_size, byte_off);
				const auto avail_ge_eff = AndCondition(state,
				    Binary(state, spv::OpUGreaterThanEqual, boolean, byte_size, byte_off),
				    Binary(state, spv::OpULessThanEqual, boolean, eff_bytes, avail));
				const auto avail_minus_eff = Binary(state, spv::OpISub, u32, avail, eff_bytes);
				const auto struct_ge_eff = AndCondition(state,
				    Binary(state, spv::OpUGreaterThan, boolean, byte_size, byte_off),
				    Binary(state, spv::OpUGreaterThanEqual, boolean, stride, eff_bytes));
				const auto struct_max_off_eff = Binary(state, spv::OpISub, u32, stride, eff_bytes);
				const auto bound_ge = Select(state, boolean, bounds.raw, avail_ge_eff,
				                             Select(state, boolean, bounds.structured, struct_ge_eff,
				                                    ConstantBool(state, true)));
				const auto bound_lim = Select(state, u32, bounds.raw, avail_minus_eff,
				                              Select(state, u32, bounds.structured, struct_max_off_eff,
				                                     ConstantU32(state, UINT32_MAX)));
				const auto check_struct = AndCondition(state, Unary(state, spv::OpLogicalNot, boolean, bounds.raw),
				                                       bounds.structured);
				values.push_back(bound_ge);
				values.push_back(bound_lim);
				values.push_back(check_struct);
			}
			for (uint32_t c = 0; c < shape.store_given; ++c) {
				auto& encode_entry = live.store_encode[shape.store_slot][c];
				if (encode_entry == 0u) {
					const auto safe_kind = Select(
					    state, u32,
					    Binary(state, spv::OpULessThan, boolean, live.store_kind[c],
					           ConstantU32(state, state.formatted_store_encode_count)),
					    live.store_kind[c], ConstantU32(state, 0u));
					const auto entry_ptr = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u4),
					                          entry_ptr, state.formatted_store_encode_tables[shape.store_slot],
					                          safe_kind);
					encode_entry = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpLoad, u4, encode_entry, entry_ptr);
				}
				values.push_back(encode_entry);
				values.push_back(live.store_size[c]);
				values.push_back(live.store_offset[c]);
			}
		} else {
			const auto f4 = TypeF32Vector(state, 4u);
			const auto dwords_v = Binary(state, spv::OpShiftRightLogical, u32, byte_size, ConstantU32(state, 2u));
			values.push_back(dwords_v);
			const bool one_fast = shape.raw_count == 1u && !shape.has_half;
			uint32_t check_struct_v = 0u;
			uint32_t step4_v = 0u;
			uint32_t eff_bound_ge_v = 0u;
			uint32_t eff_bound_lim_v = 0u;
			if (shape.has_bounds) {
				const auto stride = state.memory_strides[b];
				const auto avail  = Binary(state, spv::OpISub, u32, byte_size, byte_off);
				const auto eff_fmt_bytes = one_fast
				    ? Select(state, u32, live.unknown, ConstantU32(state, 4u), live.bytes)
				    : live.bytes;
				const auto avail_ge_fmt = AndCondition(state,
				    Binary(state, spv::OpUGreaterThanEqual, boolean, byte_size, byte_off),
				    Binary(state, spv::OpULessThanEqual, boolean, eff_fmt_bytes, avail));
				const auto avail_minus_fmt = Binary(state, spv::OpISub, u32, avail, eff_fmt_bytes);
				const auto struct_ge_fmt = AndCondition(state,
				    Binary(state, spv::OpUGreaterThan, boolean, byte_size, byte_off),
				    Binary(state, spv::OpUGreaterThanEqual, boolean, stride, eff_fmt_bytes));
				const auto struct_max_off_fmt = Binary(state, spv::OpISub, u32, stride, eff_fmt_bytes);
				check_struct_v = AndCondition(state, Unary(state, spv::OpLogicalNot, boolean, bounds.raw),
				                              bounds.structured);
				const auto bound_ge_fmt = Select(state, boolean, bounds.raw, avail_ge_fmt,
				                                 Select(state, boolean, bounds.structured, struct_ge_fmt,
				                                        ConstantBool(state, true)));
				const auto bound_lim_fmt = Select(state, u32, bounds.raw, avail_minus_fmt,
				                                  Select(state, u32, bounds.structured, struct_max_off_fmt,
				                                         ConstantU32(state, UINT32_MAX)));
				values.push_back(check_struct_v);
				if (shape.pack_vec) {
					const auto four = ConstantU32(state, 4u);
					const auto avail_ge_4 = AndCondition(state,
					    Binary(state, spv::OpUGreaterThanEqual, boolean, byte_size, byte_off),
					    Binary(state, spv::OpULessThanEqual, boolean, four, avail));
					const auto avail_minus_4 = Binary(state, spv::OpISub, u32, avail, four);
					const auto struct_ge_4 = AndCondition(state,
					    Binary(state, spv::OpUGreaterThan, boolean, byte_size, byte_off),
					    Binary(state, spv::OpUGreaterThanEqual, boolean, stride, four));
					const auto struct_max_off_4 = Binary(state, spv::OpISub, u32, stride, four);
					const auto bound_ge_4 = Select(state, boolean, bounds.raw, avail_ge_4,
					                               Select(state, boolean, bounds.structured, struct_ge_4,
					                                      ConstantBool(state, true)));
					const auto bound_lim_4 = Select(state, u32, bounds.raw, avail_minus_4,
					                                Select(state, u32, bounds.structured, struct_max_off_4,
					                                       ConstantU32(state, UINT32_MAX)));
					eff_bound_ge_v = Select(state, boolean, live.unknown, bound_ge_4, bound_ge_fmt);
					eff_bound_lim_v = Select(state, u32, live.unknown, bound_lim_4, bound_lim_fmt);
					values.push_back(eff_bound_ge_v);
					values.push_back(eff_bound_lim_v);
					if (shape.raw_count > 1u && shape.has_addressing) {
						step4_v = Binary(state, spv::OpShiftLeftLogical, u32, four, sw_shift);
					}
				} else {
					values.push_back(bound_ge_fmt);
					values.push_back(bound_lim_fmt);
					if (!one_fast && shape.raw_count > 0u) {
						const auto four = ConstantU32(state, 4u);
						const auto avail_ge_4 = AndCondition(state,
						    Binary(state, spv::OpUGreaterThanEqual, boolean, byte_size, byte_off),
						    Binary(state, spv::OpULessThanEqual, boolean, four, avail));
						const auto avail_minus_4 = Binary(state, spv::OpISub, u32, avail, four);
						const auto struct_ge_4 = AndCondition(state,
						    Binary(state, spv::OpUGreaterThan, boolean, byte_size, byte_off),
						    Binary(state, spv::OpUGreaterThanEqual, boolean, stride, four));
						const auto struct_max_off_4 = Binary(state, spv::OpISub, u32, stride, four);
						values.push_back(Select(state, boolean, bounds.raw, avail_ge_4,
						                        Select(state, boolean, bounds.structured, struct_ge_4,
						                               ConstantBool(state, true))));
						values.push_back(Select(state, u32, bounds.raw, avail_minus_4,
						                        Select(state, u32, bounds.structured, struct_max_off_4,
						                               ConstantU32(state, UINT32_MAX))));
						if (shape.raw_count > 1u && shape.has_addressing) {
							step4_v = Binary(state, spv::OpShiftLeftLogical, u32, four, sw_shift);
							values.push_back(step4_v);
						}
					}
				}
			}
			if (shape.pack_vec || one_fast) {
				values.push_back(Select(state, u32, live.unknown, ConstantU32(state, ~3u), live.base_mask));
			}
			if (shape.pack_vec) {
				const auto make_u4 = [&](const std::array<uint32_t, 4>& arr) {
					return ConstructU32Composite(state, 4u, arr);
				};
				const auto make_f4 = [&](const std::array<uint32_t, 4>& arr) {
					const auto id = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeConstruct, f4, id, arr[0], arr[1], arr[2], arr[3]);
					return id;
				};
				const auto make_b4 = [&](const std::array<uint32_t, 4>& arr) {
					const auto id = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeConstruct, b4, id, arr[0], arr[1], arr[2], arr[3]);
					return id;
				};
				const auto vec_off = make_u4(live.offset);
				const auto unk4 = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, b4, unk4,
				                          live.unknown, live.unknown, live.unknown, live.unknown);
				uint32_t v_step = ConstantU32CompositeZero(state, 4u);
				if (step4_v != 0u) {
					v_step = make_u4({ConstantU32(state, 0u), step4_v,
					                  Binary(state, spv::OpIMul, u32, ConstantU32(state, 2u), step4_v),
					                  Binary(state, spv::OpIMul, u32, ConstantU32(state, 3u), step4_v)});
				}
				const auto vec_eff_off = Select(state, u4, unk4, v_step, vec_off);
				const auto vec_dwords = make_u4({dwords_v, dwords_v, dwords_v, dwords_v});
				const auto cs_val = check_struct_v != 0u ? check_struct_v : ConstantBool(state, false);
				const auto vec_cs = make_b4({cs_val, cs_val, cs_val, cs_val});
				values.push_back(vec_eff_off);
				if (shape.has_bounds) {
					const auto v_disp = make_u4({ConstantU32(state, 0u), ConstantU32(state, 4u),
					                             ConstantU32(state, 8u), ConstantU32(state, 12u)});
					const auto vec_eff_disp = Select(state, u4, unk4, v_disp, ConstantU32CompositeZero(state, 4u));
					const auto bge4 = make_b4({eff_bound_ge_v, eff_bound_ge_v, eff_bound_ge_v, eff_bound_ge_v});
					const auto lim4 = make_u4({eff_bound_lim_v, eff_bound_lim_v, eff_bound_lim_v, eff_bound_lim_v});
					const auto vec_zero_lim_ok = Binary(state, spv::OpLogicalAnd, b4, bge4,
					                                    Binary(state, spv::OpULessThanEqual, b4, vec_eff_disp, lim4));
					values.push_back(vec_eff_disp);
					values.push_back(vec_zero_lim_ok);
				}
				values.push_back(vec_dwords);
				values.push_back(vec_cs);
				values.push_back(make_u4(live.lshift));
				values.push_back(make_u4(live.right));
				values.push_back(make_u4(live.half_shift));
				values.push_back(make_b4(live.is_signed));
				values.push_back(make_b4(live.is_norm));
				values.push_back(make_b4(live.is_fp16));
				values.push_back(make_b4(live.clamp_neg1));
				values.push_back(make_f4(live.denom));
				values.push_back(make_f4(live.inv));
				values.push_back(make_u4(live.constant));
				values.push_back(make_b4(live.convert));
				values.push_back(unk4);
			} else {
				for (uint32_t o = 0; o < shape.output_count; ++o) {
					values.push_back(one_fast && o == 0u
					                     ? Select(state, u32, live.unknown, ConstantU32(state, 0u), live.offset[o])
					                     : live.offset[o]);
					values.push_back(live.lshift[o]);
					values.push_back(live.right[o]);
					values.push_back(live.half_shift[o]);
					values.push_back(live.is_signed[o]);
					values.push_back(live.is_norm[o]);
					values.push_back(live.is_fp16[o]);
					values.push_back(live.clamp_neg1[o]);
					values.push_back(live.denom[o]);
					values.push_back(live.inv[o]);
					values.push_back(live.constant[o]);
					values.push_back(live.convert[o]);
				}
			}
			if (shape.has_half) {
				values.push_back(live.is_uint);
				values.push_back(live.integer);
			}
		}
		const auto composite = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, binding_type, composite,
		                          std::span<const uint32_t>(values));
		return composite;
	});
	state.live_format_binding_values.emplace(cache_key, packed);
	return packed;
}

void UnpackLiveFormatBinding(EmitterState& state, const LiveFormatBindingShape& shape, uint32_t packed) {
	const auto u32     = TypeU32(state);
	const auto u4      = TypeU32Vector(state, 4u);
	const auto boolean = TypeBool(state);
	const auto b4      = TypeBoolVector(state, 4u);
	uint32_t   member  = 0u;
	const auto extract = [&](uint32_t type) {
		const auto id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, type, id, packed, member++);
		return id;
	};
	const auto b                  = shape.binding;
	auto&      live               = state.live_formats[b];
	auto&      bounds             = state.memory_bounds[b];
	state.memory_byte_offsets[b]  = extract(u32);
	state.memory_byte_sizes[b]    = extract(u32);
	live.bytes                    = extract(u32);
	live.last_byte                = extract(u32);
	live.base_mask                = extract(u32);
	live.unknown                  = extract(boolean);
	live.format                   = live.bytes;
	if (shape.has_stride) state.memory_strides[b] = extract(u32);
	if (shape.has_bounds) {
		bounds.structured     = extract(boolean);
		bounds.raw            = extract(boolean);
		bounds.struct_max_idx = extract(u32);
		if (shape.has_relaxed) bounds.relaxed = extract(boolean);
		if (shape.has_addressing) {
			bounds.swizzle_shift = extract(u32);
			bounds.swizzle_mask  = extract(u32);
			if (shape.has_add_tid) {
				bounds.lane[state.lane_half] = extract(u32);
				bounds.add_tid               = bounds.lane[state.lane_half];
			}
		}
	}
	if (shape.is_store) {
		live.store_eff_bytes     = extract(u32);
		live.store_eff_base_mask = extract(u32);
		live.store_eff_count     = extract(u32);
		live.count               = live.store_eff_count;
		live.dwords              = extract(u32);
		if (shape.has_bounds) {
			live.store_bound_ge  = extract(boolean);
			live.store_bound_lim = extract(u32);
			live.check_struct    = extract(boolean);
		}
		for (uint32_t c = 0; c < shape.store_given; ++c) {
			live.store_encode[shape.store_slot][c] = extract(u4);
			live.store_size[c]                     = extract(u32);
			live.store_offset[c]                   = extract(u32);
		}
	} else {
		const auto f32 = TypeF32(state);
		const auto f4  = TypeF32Vector(state, 4u);
		const bool one_fast = shape.raw_count == 1u && !shape.has_half;
		live.dwords = extract(u32);
		if (shape.has_bounds) {
			live.check_struct  = extract(boolean);
			live.bound_ge_fmt  = extract(boolean);
			live.bound_lim_fmt = extract(u32);
			if (!one_fast && !shape.pack_vec && shape.raw_count > 0u) {
				live.bound_ge_4  = extract(boolean);
				live.bound_lim_4 = extract(u32);
				if (shape.raw_count > 1u && shape.has_addressing) live.step_4 = extract(u32);
			}
		}
		if (shape.pack_vec || one_fast) {
			live.eff_base_mask = extract(u32);
		}
		if (shape.pack_vec) {
			live.vec_eff_off      = extract(u4);
			if (shape.has_bounds) {
				live.vec_eff_disp    = extract(u4);
				live.vec_zero_lim_ok = extract(b4);
			}
			live.vec_dwords       = extract(u4);
			live.vec_check_struct = extract(b4);
			live.vec_lshift       = extract(u4);
			live.vec_right        = extract(u4);
			live.vec_half_shift   = extract(u4);
			live.vec_is_signed    = extract(b4);
			live.vec_is_norm      = extract(b4);
			live.vec_is_fp16      = extract(b4);
			live.vec_clamp_neg1   = extract(b4);
			live.vec_denom        = extract(f4);
			live.vec_inv          = extract(f4);
			live.vec_constant     = extract(u4);
			live.vec_convert      = extract(b4);
			live.vec_unknown      = extract(b4);
		} else {
			for (uint32_t o = 0; o < shape.output_count; ++o) {
				const auto off = extract(u32);
				live.offset[o] = off;
				if (one_fast && o == 0u) live.eff_offset_0 = off;
				live.lshift[o]     = extract(u32);
				live.right[o]      = extract(u32);
				live.half_shift[o] = extract(u32);
				live.is_signed[o]  = extract(boolean);
				live.is_norm[o]    = extract(boolean);
				live.is_fp16[o]    = extract(boolean);
				live.clamp_neg1[o] = extract(boolean);
				live.denom[o]      = extract(f32);
				live.inv[o]        = extract(f32);
				live.constant[o]   = extract(u32);
				live.convert[o]    = extract(boolean);
			}
		}
		if (shape.has_half) {
			live.is_uint = extract(boolean);
			live.integer = extract(boolean);
		}
	}
}

bool LiveFormatUsesLaneHalf(const EmitterState& state, uint32_t resource) {
	return state.lane_count == 2u && state.program.stage == ShaderType::Compute &&
	       (state.program.info.buffers[resource].packed_stride &
	        (IR::RuntimeBufferAddressing | (1u << 20u))) != 0u;
}

bool IsZeroLiveFormatOffset(const IR::Inst& inst, const IR::MemoryInfo& mem) {
	if (mem.offen || mem.offset != 0u || inst.NumArgs() < 4u) return false;
	const auto voff = inst.Arg(2).Resolve();
	const auto soff = inst.Arg(3).Resolve();
	return voff.IsImmediate() && voff.U32() == 0u && soff.IsImmediate() && soff.U32() == 0u;
}

std::optional<EmitterState::LiveFormatHelperKey> LiveFormatKeyFor(
    const EmitterState& state, const IR::Inst& inst, const IR::MemoryInfo& mem, uint32_t components, bool is_store) {
	if (state.program.table_mode || mem.kind != IR::ResourceKind::Buffer) return std::nullopt;
	if (mem.resource >= state.program.info.buffers.size()) return std::nullopt;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto buffer_count =
	    state.program.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::Buffers)];
	if (buffer.descriptor_index >= buffer_count) return std::nullopt;
	if (buffer.indirect_root == mem.resource) return std::nullopt;
	if (buffer.packed_stride == 0u && buffer.source < state.program.descriptor_sources.size() &&
	    state.program.descriptor_sources[buffer.source].indirect_descriptor) {
		return std::nullopt;
	}
	const auto format = mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
	                              : StorageBufferFormat(state, mem);
	const auto info = Format::GetFormatInfo(mem.formatted ? format : Prospero::BufferFormat::kInvalid);
	if (info.type != Format::ComponentType::Unknown) return std::nullopt;
	if (!UsesLiveFormat(state, mem)) return std::nullopt;
	if (!is_store && ExactVertexFetch(state, mem)) return std::nullopt;
	return EmitterState::LiveFormatHelperKey {
	    .resource        = mem.resource,
	    .components      = components,
	    .data_bits       = mem.data_bits,
	    .component_count = mem.component_count,
	    .lane_half       = LiveFormatUsesLaneHalf(state, mem.resource) ? state.lane_half : 0u,
	    .coherent        = mem.coherent,
	    .idxen           = mem.idxen,
	    .offen           = mem.offen,
	    .is_store        = is_store,
	    .zero_offset     = IsZeroLiveFormatOffset(inst, mem),
	};
}

uint32_t LoadBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto mem = ctx.Memory(inst);
	if (const auto key = LiveFormatKeyFor(state, inst, mem, components, false)) {
		if (const auto found = state.live_format_helpers.find(*key); found != state.live_format_helpers.end()) {
			const auto binding_value = PackLiveFormatBinding(state, *key, found->second.binding_type);
			const auto result        = state.builder.AllocateId();
			if (key->zero_offset) {
				state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, components), result,
				                          found->second.function, ctx.Arg(inst, 1), ctx.Arg(inst, inst.NumArgs() - 1),
				                          binding_value);
			} else {
				state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, components), result,
				                          found->second.function, ctx.Arg(inst, 1), ctx.Arg(inst, 2), ctx.Arg(inst, 3),
				                          ConstantU32(state, mem.offset), ctx.Arg(inst, inst.NumArgs() - 1),
				                          binding_value);
			}
			return result;
		}
	}
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		const auto function = state.indirect_buffer_load_functions.at(
		    {mem.data_bits, components, uint32_t(mem.coherent), uint32_t(mem.formatted)});
		auto args = IndirectBufferArgs(ctx, inst);
		ApplyIndirectTypedFormat(state, mem, args);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, components), result,
		                          function, args, ctx.Arg(inst, inst.NumArgs() - 1));
		return result;
	}
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	const auto access = [&]() {
		return EmitBufferAccess(ctx, inst, mem, components, [&](const auto& selected, const auto& resource) {
			const auto info = Format::GetFormatInfo(
			    selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			if (info.type != Format::ComponentType::Unknown) {
				return LoadFormattedPrepared(ctx, inst, selected, resource, info, components);
			}
			if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, components);
			if (UsesLiveFormat(state, selected) && !ExactVertexFetch(state, selected)) {
				return LoadLiveFormatted(ctx, inst, selected, resource, components);
			}
			if (UsesRuntimeFormat(state, selected)) {
				return LoadRuntimeFormatted(ctx, inst, selected, resource, components);
			}
			return LoadRawBuffer(ctx, inst, selected, resource, components);
		});
	};
	return EmitGuardedValue(state, AccessGuardStrategy(state, mem), active,
	                        ValueShape {TypeU32Composite(state, components), components},
	                        ConstantU32CompositeZero(state, components), access);
}

static uint32_t ExtractU32(EmitterState& state, uint32_t composite, uint32_t component) {
	const auto data = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite, component);
	return data;
}

template <typename Scalar>
static void StoreRawBufferPair(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                               const MemoryResourceAccess& resource, uint32_t composite, Scalar&& scalar) {
	auto&      state  = ctx.state;
	const auto first  = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto second = ByteAddress(ctx, inst, RebaseRawComponent(mem, 1), resource.byte_offset);
	const auto wide   = PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3],
	                                                       resource.non_uniform ? resource.descriptor_index : 0u);
	const auto index  = Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, ConstantU32(state, 3));
	auto       atomic = Binary(state, spv::OpIEqual, TypeBool(state),
	                           Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 7)),
	                           ConstantU32(state, 0));
	atomic = AndCondition(state, atomic,
	                      Binary(state, spv::OpIEqual, TypeBool(state), second,
	                             EmitAddU32(state, first, ConstantU32(state, 4))));
	atomic = AndCondition(state, atomic, EmitMemoryElementInBounds(state, wide, index));
	for (uint32_t component = 0; component < 2u; component++) {
		const auto word  = RebaseRawComponent(mem, component);
		const auto dword = DwordIndex(ctx, inst, word, resource.byte_offset);
		atomic = AndCondition(state, atomic,
		                      BufferIndexInBounds(ctx, inst, word, resource,
		                                          StorageBufferElementInBounds(state, word, resource, dword), {.bytes = 4u}));
	}
	const auto atomic_label = state.builder.AllocateId(), scalar_label = state.builder.AllocateId();
	const auto merge        = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, atomic, atomic_label, scalar_label);
	EmitLabel(state, atomic_label);
	const auto pointer = EmitStorageBufferElementPointer(state, wide, index, TypeStorageBufferElementPointer(state, 64));
	const auto low     = Unary(state, spv::OpUConvert, TypeU64(state), ExtractU32(state, composite, 0u));
	const auto high    = Unary(state, spv::OpUConvert, TypeU64(state), ExtractU32(state, composite, 1u));
	const auto value   = Binary(state, spv::OpBitwiseOr, TypeU64(state), low,
	                            Binary(state, spv::OpShiftLeftLogical, TypeU64(state), high, ConstantU32(state, 32)));
	state.builder.AddFunction(spv::OpAtomicStore, pointer, ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone), value);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, scalar_label);
	scalar();
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
}

static void StoreRuntimeFormatted(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                                  const MemoryResourceAccess& resource, uint32_t composite, uint32_t components) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto b     = TypeBool(state);
	const auto word   = RuntimeFormatWord(state, mem);
	const auto format = EmitBitFieldUExtract(state, word, ConstantU32(state, 12), ConstantU32(state, 7));
	const auto layout = FormattedStoreLayout(state, format);
	const auto kind   = ExtractU32(state, layout, 0);
	const auto bits   = ExtractU32(state, layout, 1);
	const auto count  = ExtractU32(state, layout, 2);
	const auto total  = ExtractU32(state, layout, 3);
	const auto bytes  = Binary(state, spv::OpShiftRightLogical, u32, bits, ConstantU32(state, 3));
	const auto start  = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto end    = Binary(state, spv::OpIAdd, u32, start,
	                           Binary(state, spv::OpISub, u32,
	                                  Select(state, u32, Binary(state, spv::OpIEqual, b, total, ConstantU32(state, 0)),
	                                         ConstantU32(state, 1), total),
	                                  ConstantU32(state, 1)));
	auto valid = BufferIndexInBounds(
	    ctx, inst, mem, resource,
	    AndCondition(state, Binary(state, spv::OpUGreaterThanEqual, b, end, start),
	                 EmitMemoryElementInBounds(state, resource, Binary(state, spv::OpShiftRightLogical, u32, end, ConstantU32(state, 2)))),
	    {.dynamic = total});
	valid = AndCondition(state, valid, Binary(state, spv::OpULessThan, b, kind, ConstantU32(state, NoStoreClass)));
	const auto element_alignment = Binary(
	    state, spv::OpISub, u32,
	    Select(state, u32, Binary(state, spv::OpULessThan, b, total, ConstantU32(state, 4)), total, ConstantU32(state, 4)),
	    ConstantU32(state, 1));
	const auto element = Binary(state, spv::OpBitwiseAnd, u32, start, Unary(state, spv::OpNot, u32, element_alignment));
	const auto given = FormattedStoreDataCount(mem, components);
	for (uint32_t component = 0; component < 4u; component++) {
		const auto value   = component >= given ? ConstantU32(state, 0) : FormattedStoreData(state, mem, composite, components, component);
		const auto present = AndCondition(state, valid, Binary(state, spv::OpULessThan, b, ConstantU32(state, component), count));
		const auto address = Binary(state, spv::OpIAdd, u32, element, Binary(state, spv::OpIMul, u32, bytes, ConstantU32(state, component)));
		const auto index   = Binary(state, spv::OpShiftRightLogical, u32, address, ConstantU32(state, 2));
		const auto converted = component >= given ? ConstantU32(state, 0) : EncodeStoreClass(state, kind, value, mem.data_bits);
		for (const uint32_t width: {32u, 16u, 8u}) {
			const auto take = AndCondition(state, present, Binary(state, spv::OpIEqual, b, bits, ConstantU32(state, width)));
			EmitIfCondition(state, take, [&]() {
				if (width == 32u) {
					StoreWordInBounds(ctx, resource, index, converted);
				} else {
					StoreSubwordInBounds(ctx, mem, resource, address, index, width, converted);
				}
			});
		}
	}
}

void StoreLiveFormatted(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                        const MemoryResourceAccess& resource, uint32_t composite, uint32_t components,
                        BufferAddressArgs args = {}, uint32_t active = 0u) {
	auto& state = ctx.state;
	const auto u32 = TypeU32(state);
	const auto b = TypeBool(state);
	const auto constant = [&](uint32_t value) { return ConstantU32(state, value); };
	const auto& buf_info = state.program.info.buffers[mem.resource];
	const auto binding = buf_info.descriptor_index;
	const auto live = binding < state.live_formats.size() && state.live_formats[binding].format != 0u
	                      ? state.live_formats[binding]
	                      : LiveFormatFieldsForBinding(state, binding);
	const auto start = ByteAddress(ctx, inst, mem, resource.byte_offset, args);
	const bool fold_unknown = components == 1u;
	const auto eff_bytes = live.store_eff_bytes != 0u
	                           ? live.store_eff_bytes
	                           : (fold_unknown ? Select(state, u32, live.unknown, constant(4u), live.bytes) : live.bytes);
	const auto eff_base_mask = live.store_eff_base_mask != 0u
	                               ? live.store_eff_base_mask
	                               : (fold_unknown ? Select(state, u32, live.unknown, constant(~3u), live.base_mask)
	                                               : live.base_mask);
	const auto eff_count = live.store_eff_count != 0u
	                           ? live.store_eff_count
	                           : (fold_unknown ? Select(state, u32, live.unknown, constant(1u), live.count) : live.count);
	const bool fast_bounds =
	    mem.kind == IR::ResourceKind::Buffer && binding < state.memory_bounds.size() &&
	    state.memory_bounds[binding].structured != 0u && state.memory_bounds[binding].raw != 0u &&
	    state.memory_bounds[binding].struct_max_idx != 0u && live.store_bound_ge != 0u &&
	    !resource.physical && !resource.non_uniform &&
	    (buf_info.packed_stride & IR::RuntimeBufferAddressing) != 0u;
	uint32_t valid = 0u;
	if (fast_bounds) {
		const auto& bounds = state.memory_bounds[binding];
		const auto idx_arg = args.index != 0u ? args.index : ctx.Arg(inst, 1);
		const auto voff_arg = args.index != 0u ? args.voffset : ctx.Arg(inst, 2);
		const auto soff_arg = args.index != 0u ? args.soffset : ctx.Arg(inst, 3);
		const auto zero_u32 = constant(0u);
		const bool has_dynamic_offset = args.dynamic_offset != 0u && args.dynamic_offset != zero_u32;
		const auto off0 = has_dynamic_offset
		                      ? Binary(state, spv::OpIAdd, u32, voff_arg, args.dynamic_offset)
		                  : mem.offset == 0u ? voff_arg
		                  : voff_arg == zero_u32 ? constant(mem.offset)
		                                       : Binary(state, spv::OpIAdd, u32, voff_arg, constant(mem.offset));
		const auto off0_no_wrap = (has_dynamic_offset || (mem.offset != 0u && voff_arg != zero_u32))
		                              ? Binary(state, spv::OpUGreaterThanEqual, b, off0, voff_arg)
		                              : ConstantBool(state, true);
		auto idx_lane = idx_arg;
		auto idx_no_wrap = ConstantBool(state, true);
		if (bounds.add_tid != 0u) {
			idx_lane = EmitAddU32(state, idx_arg, RuntimeBufferLane(state, state.memory_bounds[binding]));
			idx_no_wrap = Binary(state, spv::OpUGreaterThanEqual, b, idx_lane, idx_arg);
		}
		const auto record_ok = AndCondition(state, idx_no_wrap,
		                                    Binary(state, spv::OpULessThanEqual, b, idx_lane, bounds.struct_max_idx));
		const auto eff_lim = Select(state, u32, bounds.raw,
		                            Binary(state, spv::OpISub, u32, live.store_bound_lim, soff_arg),
		                            live.store_bound_lim);
		const auto raw_soff_ok = Select(state, b, bounds.raw,
		                                Binary(state, spv::OpULessThanEqual, b, soff_arg, live.store_bound_lim),
		                                ConstantBool(state, true));
		const auto check_offset = Binary(state, spv::OpLogicalOr, b, bounds.raw, bounds.structured);
		const auto struct_idx_ok = AndCondition(
		    state,
		    Select(state, b, live.check_struct, record_ok, ConstantBool(state, true)),
		    Select(state, b, check_offset, off0_no_wrap, ConstantBool(state, true)));
		const auto payload_ok = AndCondition(state, live.store_bound_ge,
		    AndCondition(state, AndCondition(state, raw_soff_ok, struct_idx_ok),
		                 Binary(state, spv::OpULessThanEqual, b, off0, eff_lim)));
		if (fold_unknown) {
			const auto end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
			const auto fmt_fits = AndCondition(state,
			    Binary(state, spv::OpUGreaterThanEqual, b, end, start),
			    Binary(state, spv::OpULessThan, b, end, resource.byte_size));
			const auto raw_fits = Binary(state, spv::OpULessThan, b,
			                             Binary(state, spv::OpShiftRightLogical, u32, start, constant(2u)),
			                             live.dwords);
			valid = AndCondition(state, Select(state, b, live.unknown, raw_fits, fmt_fits), payload_ok);
		} else {
			const auto end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
			const auto fmt_fits = AndCondition(state,
			    Binary(state, spv::OpUGreaterThanEqual, b, end, start),
			    Binary(state, spv::OpULessThan, b, end, resource.byte_size));
			valid = AndCondition(state, Unary(state, spv::OpLogicalNot, b, live.unknown),
			                     AndCondition(state, fmt_fits, payload_ok));
		}
	} else if (fold_unknown) {
		const auto end = Binary(state, spv::OpIAdd, u32, start, live.last_byte);
		const auto fmt_fits = UsesLiveFormat(state, mem)
		    ? Binary(state, spv::OpULessThan, b, end, resource.byte_size)
		    : EmitMemoryElementInBounds(state, resource, Binary(state, spv::OpShiftRightLogical, u32, end, constant(2)));
		const auto raw_index = Binary(state, spv::OpShiftRightLogical, u32, start, constant(2));
		const auto raw_fits = StorageBufferElementInBounds(state, mem, resource, raw_index);
		const auto eff_fits = AndCondition(
		    state, Select(state, b, live.unknown, ConstantBool(state, true), Binary(state, spv::OpUGreaterThanEqual, b, end, start)),
		    Select(state, b, live.unknown, raw_fits, fmt_fits));
		valid = BufferIndexInBounds(ctx, inst, mem, resource, eff_fits, {.dynamic = eff_bytes}, args);
	} else {
		const auto known = Unary(state, spv::OpLogicalNot, b, live.unknown);
		valid = AndCondition(state, known,
		                     RuntimeFormattedInBounds(ctx, inst, mem, resource, start, live.bytes, live.last_byte, args));
	}
	if (active != 0u) valid = AndCondition(state, active, valid);
	EmitIfCondition(state, valid, [&]() {
		const auto fields = live.store_size[0] != 0u
		                        ? LiveStoreFields {live.store_kind, live.store_size, live.store_offset}
		                        : LiveFormatStoreFields(state, live);
		const auto base = Binary(state, spv::OpBitwiseAnd, u32, start, eff_base_mask);
		const auto given = std::min(FormattedStoreDataCount(mem, components), 4u);
		std::array<uint32_t, 4> encoded {};
		for (uint32_t component = 0; component < encoded.size(); ++component) {
			if (component >= given) {
				encoded[component] = constant(0);
				continue;
			}
			const auto slot = mem.data_bits == 16u ? 0u : 1u;
			auto       entry = live.store_encode[slot][component];
			if (entry == 0u) {
				const auto u4        = TypeU32Vector(state, 4);
				const auto safe_kind = Select(
				    state, u32,
				    Binary(state, spv::OpULessThan, b, fields.kind[component],
				           constant(state.formatted_store_encode_count)),
				    fields.kind[component], constant(0u));
				const auto entry_ptr = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u4),
				                          entry_ptr, state.formatted_store_encode_tables[slot], safe_kind);
				entry = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpLoad, u4, entry, entry_ptr);
			}
			encoded[component] = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionCall, u32, encoded[component],
			    state.formatted_store_encode_functions[slot], entry,
			    FormattedStoreData(state, mem, composite, components, component));
		}
		auto w0 = constant(0);
		for (uint32_t component = 0; component < given; ++component) {
			w0 = EmitBitFieldInsert(state, w0, encoded[component], fields.offset[component], fields.size[component]);
		}
		if (fold_unknown) {
			w0 = Select(state, u32, live.unknown, composite, w0);
		}
		const auto dword_index = Binary(state, spv::OpShiftRightLogical, u32, base, constant(2u));
		const auto is_dword_plus = Binary(state, spv::OpUGreaterThanEqual, b, eff_bytes, constant(4u));
		const auto dword_branch = state.builder.AllocateId();
		const auto subword_branch = state.builder.AllocateId();
		const auto width_merge = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelectionMerge, width_merge, spv::SelectionControlMaskNone);
		state.builder.AddFunction(spv::OpBranchConditional, is_dword_plus, dword_branch, subword_branch);
		EmitLabel(state, dword_branch);
		{
			StoreWordInBounds(ctx, resource, dword_index, w0);
			const auto has_more = Binary(state, spv::OpUGreaterThan, b, eff_bytes, constant(4u));
			EmitIfCondition(state, has_more, [&]() {
				uint32_t w1 = constant(0);
				if (given > 1u) {
					const auto is_16x4 = AndCondition(state,
					    Binary(state, spv::OpIEqual, b, eff_bytes, constant(8u)),
					    Binary(state, spv::OpIEqual, b, eff_count, constant(4u)));
					const auto packed_hi = given > 2u
					    ? EmitBitFieldInsert(state, encoded[2], encoded[3], constant(16u), constant(16u))
					    : constant(0);
					w1 = Select(state, u32, is_16x4, packed_hi, encoded[1]);
				}
				StoreWordInBounds(ctx, resource, Binary(state, spv::OpIAdd, u32, dword_index, constant(1u)), w1);
				const auto has_w2 = Binary(state, spv::OpUGreaterThan, b, eff_bytes, constant(8u));
				EmitIfCondition(state, has_w2, [&]() {
					StoreWordInBounds(ctx, resource, Binary(state, spv::OpIAdd, u32, dword_index, constant(2u)),
					                  given > 2u ? encoded[2] : constant(0));
					const auto has_w3 = Binary(state, spv::OpUGreaterThan, b, eff_bytes, constant(12u));
					EmitIfCondition(state, has_w3, [&]() {
						StoreWordInBounds(ctx, resource, Binary(state, spv::OpIAdd, u32, dword_index, constant(3u)),
						                  given > 3u ? encoded[3] : constant(0));
					});
				});
			});
		}
		state.builder.AddFunction(spv::OpBranch, width_merge);
		EmitLabel(state, subword_branch);
		{
			const auto alias_index = resource.non_uniform ? resource.descriptor_index : 0u;
			const auto is_u8 = Binary(state, spv::OpIEqual, b, eff_bytes, constant(1u));
			const auto u8_branch = state.builder.AllocateId();
			const auto u16_branch = state.builder.AllocateId();
			const auto sub_merge = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpSelectionMerge, sub_merge, spv::SelectionControlMaskNone);
			state.builder.AddFunction(spv::OpBranchConditional, is_u8, u8_branch, u16_branch);
			EmitLabel(state, u8_branch);
			{
				const auto target = PrepareFormattedAlias(state, mem, 8u, alias_index);
				StoreSubwordInBounds(ctx, mem, target, base, base, 8u, w0);
			}
			state.builder.AddFunction(spv::OpBranch, sub_merge);
			EmitLabel(state, u16_branch);
			{
				const auto target = PrepareFormattedAlias(state, mem, 16u, alias_index);
				const auto index = Binary(state, spv::OpShiftRightLogical, u32, base, constant(1u));
				StoreSubwordInBounds(ctx, mem, target, base, index, 16u, w0);
			}
			state.builder.AddFunction(spv::OpBranch, sub_merge);
			EmitLabel(state, sub_merge);
		}
		state.builder.AddFunction(spv::OpBranch, width_merge);
		EmitLabel(state, width_merge);
	});
	if (!fold_unknown) {
		const auto fallback = active != 0u ? AndCondition(state, active, live.unknown) : live.unknown;
		EmitIfCondition(state, fallback, [&]() {
			for (uint32_t i = 0; i < components; ++i) {
				auto word_args = args;
				if (word_args.index != 0u && i != 0u) {
					word_args.dynamic_offset = Binary(state, spv::OpIAdd, u32, args.dynamic_offset, ConstantU32(state, i * 4u));
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(mem, i), resource,
				                  components == 1u ? composite : ExtractU32(state, composite, i), word_args);
			}
		});
	}
}

void StoreBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto mem = ctx.Memory(inst);
	if (const auto key = LiveFormatKeyFor(state, inst, mem, components, true)) {
		if (const auto found = state.live_format_helpers.find(*key); found != state.live_format_helpers.end()) {
			const auto binding_value = PackLiveFormatBinding(state, *key, found->second.binding_type);
			if (key->zero_offset) {
				state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
				                          found->second.function, ctx.Arg(inst, 1),
				                          ctx.Arg(inst, inst.NumArgs() - 2), ctx.Arg(inst, inst.NumArgs() - 1),
				                          binding_value);
			} else {
				state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
				                          found->second.function, ctx.Arg(inst, 1), ctx.Arg(inst, 2), ctx.Arg(inst, 3),
				                          ConstantU32(state, mem.offset), ctx.Arg(inst, inst.NumArgs() - 2),
				                          ctx.Arg(inst, inst.NumArgs() - 1), binding_value);
			}
			return;
		}
	}
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	const auto composite = ctx.Arg(inst, inst.NumArgs() - 2);
	const bool direct_raw =
	    (mem.kind != IR::ResourceKind::Buffer ||
	     (mem.resource < state.program.info.buffers.size() &&
	      state.program.info.buffers[mem.resource].indirect_root != mem.resource)) &&
	    (!mem.formatted || Format::GetFormatInfo(BufferFormat(ctx, mem)).type == Format::ComponentType::Unknown) &&
	    !UsesLiveFormat(state, mem) &&
	    !UsesRuntimeFormat(state, mem) &&
	    !mem.IsCoherentBufferPairStore(inst.GetOpcode());
	if (direct_raw) {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			const auto packed         = StorageBufferPackedStride(state, selected);
			const bool static_swizzle = (packed & IR::BufferStrideMask) != 0u && (packed & (1u << 14u)) != 0u;
			const bool runtime_addr   = (packed & IR::RuntimeBufferAddressing) != 0u;
			if (components > 1u && resource.object_pointer != 0u && !selected.idxen &&
			    !selected.typed && !selected.formatted && selected.kind == IR::ResourceKind::Buffer &&
			    !resource.physical && resource.element_bits == 32u && !static_swizzle && !runtime_addr &&
			    selected.offset <= UINT32_MAX - (components - 1u) * 4u) {
				const auto base_mem = RebaseRawComponent(selected, 0u);
				const auto raw_base = BufferByteAddress(ctx, inst, base_mem);
				const auto raw_last = Binary(state, spv::OpIAdd, TypeU32(state), raw_base,
				                             ConstantU32(state, (components - 1u) * 4u));
				auto       no_wrap  = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), raw_last, raw_base);
				auto       base_byte = raw_base;
				const auto prefix =
				    resource.byte_offset != 0u
				        ? resource.byte_offset
				        : (state.program.table_mode
				               ? ConstantU32(state, 0u)
				               : state.memory_byte_offsets[state.program.info.buffers.at(base_mem.resource).descriptor_index]);
				if (prefix != ConstantU32(state, 0u)) {
					base_byte            = Binary(state, spv::OpIAdd, TypeU32(state), raw_base, prefix);
					const auto last_byte = Binary(state, spv::OpIAdd, TypeU32(state), raw_last, prefix);
					no_wrap              = AndCondition(
                        state, no_wrap,
                        AndCondition(state,
                                     Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), base_byte, raw_base),
                                     Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), last_byte, raw_last)));
				}
				const auto base_index =
				    Binary(state, spv::OpShiftRightLogical, TypeU32(state), base_byte, ConstantU32(state, 2u));
				const auto last_index =
				    Binary(state, spv::OpIAdd, TypeU32(state), base_index, ConstantU32(state, components - 1u));
				const auto last_in_bounds = BufferIndexInBounds(
				    ctx, inst, base_mem, resource,
				    StorageBufferElementInBounds(state, base_mem, resource, last_index),
				    {.bytes = components * 4u});
				const auto all_in_bounds =
				    AndCondition(state, active, AndCondition(state, no_wrap, last_in_bounds));
				const auto fast_blk  = state.builder.AllocateId();
				const auto slow_blk  = state.builder.AllocateId();
				const auto merge_blk = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpSelectionMerge, merge_blk, spv::SelectionControlMaskNone);
				state.builder.AddFunction(spv::OpBranchConditional, all_in_bounds, fast_blk, slow_blk);
				EmitLabel(state, fast_blk);
				for (uint32_t component = 0; component < components; component++) {
					const auto data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite, component);
					const auto idx = component == 0u ? base_index
					                                 : Binary(state, spv::OpIAdd, TypeU32(state), base_index,
					                                          ConstantU32(state, component));
					StoreWordInBounds(ctx, resource, idx, data);
				}
				state.builder.AddFunction(spv::OpBranch, merge_blk);
				EmitLabel(state, slow_blk);
				EmitIfCondition(state, active, [&]() {
					for (uint32_t component = 0; component < components; component++) {
						const auto data = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite,
						                          component);
						StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
					}
				});
				state.builder.AddFunction(spv::OpBranch, merge_blk);
				EmitLabel(state, merge_blk);
				return;
			}
			for (uint32_t component = 0; component < components; component++) {
				auto data = composite;
				if (components != 1u) {
					data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite, component);
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data, {}, active);
			}
		});
		return;
	}
	EmitIfCondition(state, active, [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			const auto info = Format::GetFormatInfo(
			    selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			if (info.type != Format::ComponentType::Unknown) {
				StoreFormattedPrepared(ctx, inst, selected, resource, info, composite, components);
				return;
			}
			if (UsesLiveFormat(state, selected)) {
				StoreLiveFormatted(ctx, inst, selected, resource, composite, components);
				return;
			}
			if (UsesRuntimeFormat(state, selected) && (selected.data_bits == 32u || selected.data_bits == 16u) &&
			    resource.object_pointer != 0u &&
			    resource.element_bits == 32u) {
				StoreRuntimeFormatted(ctx, inst, selected, resource, composite, components);
				return;
			}
			if (selected.IsCoherentBufferPairStore(inst.GetOpcode()) && resource.object_pointer != 0u) {
				StoreRawBufferPair(ctx, inst, selected, resource, composite, [&]() {
					for (uint32_t component = 0; component < components; component++) {
						const auto data = ExtractU32(state, composite, component);
						StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
					}
				});
				return;
			}
			for (uint32_t component = 0; component < components; component++) {
				auto data = composite;
				if (components != 1u) {
					data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite,
					                          component);
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
			}
		});
	});
}

uint32_t LoadWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    const auto              mem      = ctx.Memory(inst);
		    const auto              resource = PrepareMemoryResourceAccess(state, mem);
		    const auto              base     = ByteAddress(ctx, inst, mem);
		    std::array<uint32_t, 4> values {};
		    const auto strategy = LoadGuardStrategy(state, resource);
		    for (uint32_t component = 0; component < components; component++) {
			    const auto address   = component == 0u
			                               ? base
			                               : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                        ConstantU32(state, component * 4u));
			    const auto index     = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			                                  address, ConstantU32(state, 2));
			    const auto in_bounds = EmitMemoryElementInBounds(state, resource, index);
			    const auto safe      = SpeculativeElementIndex(state, strategy, in_bounds, index);
			    values[component]    = EmitGuardedValue(
			        state, strategy, in_bounds, ValueShape {TypeU32(state), 1u}, ConstantU32(state, 0),
			        [&]() { return LoadWordInBounds(ctx, resource, safe); });
		    }
		    return ConstructU32Composite(state, components, values);
	    });
}

void StoreWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto active = ctx.Arg(inst, inst.NumArgs() - 1);
	const auto mem      = ctx.Memory(inst);
	const auto resource = PrepareMemoryResourceAccess(state, mem);
	const auto base     = ByteAddress(ctx, inst, mem);
	if (components > 1u) {
		const auto base_index =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), base, ConstantU32(state, 2));
		const auto last_byte =
		    Binary(state, spv::OpIAdd, TypeU32(state), base, ConstantU32(state, (components - 1u) * 4u));
		const auto last_index =
		    Binary(state, spv::OpIAdd, TypeU32(state), base_index, ConstantU32(state, components - 1u));
		const auto no_wrap =
		    Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), last_byte, base);
		const auto all_in_bounds = AndCondition(
		    state, active, AndCondition(state, no_wrap, EmitMemoryElementInBounds(state, resource, last_index)));
		const auto fast_blk  = state.builder.AllocateId();
		const auto slow_blk  = state.builder.AllocateId();
		const auto merge_blk = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelectionMerge, merge_blk, spv::SelectionControlMaskNone);
		state.builder.AddFunction(spv::OpBranchConditional, all_in_bounds, fast_blk, slow_blk);
		EmitLabel(state, fast_blk);
		for (uint32_t component = 0; component < components; component++) {
			const auto index = component == 0u ? base_index
			                                   : Binary(state, spv::OpIAdd, TypeU32(state), base_index,
			                                            ConstantU32(state, component));
			StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
		}
		state.builder.AddFunction(spv::OpBranch, merge_blk);
		EmitLabel(state, slow_blk);
		EmitIfCondition(state, active, [&]() {
			for (uint32_t component = 0; component < components; component++) {
				const auto address = component == 0u ? base
				                                     : Binary(state, spv::OpIAdd, TypeU32(state), base,
				                                              ConstantU32(state, component * 4u));
				const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
				                          ConstantU32(state, 2));
				EmitIfCondition(state, EmitMemoryElementInBounds(state, resource, index), [&]() {
					StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
				});
			}
		});
		state.builder.AddFunction(spv::OpBranch, merge_blk);
		EmitLabel(state, merge_blk);
		return;
	}
	for (uint32_t component = 0; component < components; component++) {
		const auto address = component == 0u ? base
		                                     : Binary(state, spv::OpIAdd, TypeU32(state), base,
		                                              ConstantU32(state, component * 4u));
		const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
		                              ConstantU32(state, 2));
		EmitIfCondition(state, AndCondition(state, active, EmitMemoryElementInBounds(state, resource, index)),
		                [&]() {
			                StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
		                });
	}
}

struct IndirectFormatTable {
	uint32_t                              variable = 0;
	std::vector<Format::BufferFormatInfo> conversions;
};

uint32_t IndirectFormatEntry(const Format::BufferFormatInfo& info, uint32_t component,
                             std::vector<Format::BufferFormatInfo>& conversions) {
	const auto field = [](IndirectFormatField position, uint32_t value) {
		EXIT_IF(value >= (1u << position.bits));
		return value << position.offset;
	};
	if (info.type == Format::ComponentType::Unknown) {
		return field(IndirectFormatUnknown, 1);
	}
	const auto source = info.packed_bitfield && component < info.component_count ? component : 0u;
	const auto bits   = info.component_bits[source];
	const bool sized  = info.type == Format::ComponentType::Unorm || info.type == Format::ComponentType::Snorm ||
	                   info.type == Format::ComponentType::Float;
	Format::BufferFormatInfo conversion;
	conversion.type              = info.type;
	conversion.component_bits[0] = sized ? bits : 0u;
	const auto found = std::find_if(conversions.begin(), conversions.end(), [&](const auto& known) {
		return known.type == conversion.type && known.component_bits[0] == conversion.component_bits[0];
	});
	const auto index = static_cast<uint32_t>(found - conversions.begin());
	if (found == conversions.end()) {
		conversions.push_back(conversion);
	}
	const auto width  = info.packed_bitfield ? bits : bits == 32u ? 32u : bits == 8u ? 8u : 16u;
	const auto offset = info.packed_bitfield ? info.component_bit_offset[source] : 0u;
	return field(IndirectFormatWidth, width) | field(IndirectFormatOffset, offset) |
	       field(IndirectFormatSigned, IsSignedFormatComponent(info.type) ? 1u : 0u) |
	       field(IndirectFormatConversion, index) |
	       field(IndirectFormatIntegerOne, Format::FormattedConstantBits(info, FormattedSourceKind::One) == 1u ? 1u : 0u);
}

IndirectFormatTable DefineIndirectFormatTable(EmitterState& state, uint32_t format_count) {
	IndirectFormatTable   table;
	std::vector<uint32_t> constants;
	for (uint32_t format = 0; format < format_count; format++) {
		const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		for (uint32_t component = 0; component < 4u; component++) {
			constants.push_back(ConstantU32(state, IndirectFormatEntry(info, component, table.conversions)));
		}
	}
	const auto array_type = state.builder.Type(spv::OpTypeArray, TypeU32(state),
	                                           ConstantU32(state, static_cast<uint32_t>(constants.size())));
	table.variable        = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array_type), spv::StorageClassPrivate,
	    state.builder.Constant(spv::OpConstantComposite, array_type, constants));
	return table;
}

enum class IndirectConversionKind { Raw, Uscaled, Sscaled, Unorm, Snorm, Half, UFloat };

IndirectConversionKind IndirectConversionKindOf(const Format::BufferFormatInfo& info) {
	switch (info.type) {
		case Format::ComponentType::Uscaled: return IndirectConversionKind::Uscaled;
		case Format::ComponentType::Sscaled: return IndirectConversionKind::Sscaled;
		case Format::ComponentType::Unorm: return IndirectConversionKind::Unorm;
		case Format::ComponentType::Snorm: return IndirectConversionKind::Snorm;
		case Format::ComponentType::Float:
			return info.component_bits[0] == 32u   ? IndirectConversionKind::Raw
			       : info.component_bits[0] == 16u ? IndirectConversionKind::Half
			                                       : IndirectConversionKind::UFloat;
		default: return IndirectConversionKind::Raw;
	}
}

uint32_t EmitIndirectConversion(EmitterState& state, const std::vector<Format::BufferFormatInfo>& conversions,
                                uint32_t conversion, uint32_t raw) {
	using Kind = IndirectConversionKind;
	const auto u32 = TypeU32(state), f32 = TypeF32(state);
	std::vector<Kind> kinds;
	for (const auto& info: conversions) kinds.push_back(IndirectConversionKindOf(info));
	uint32_t as_unsigned = 0, as_signed = 0;
	if (std::ranges::find(kinds, Kind::Uscaled) != kinds.end()) {
		as_unsigned = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpConvertUToF, f32, as_unsigned, raw);
	}
	if (std::ranges::find(kinds, Kind::Sscaled) != kinds.end()) {
		as_signed = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpConvertSToF, f32, as_signed, Unary(state, spv::OpBitcast, TypeI32(state), raw));
	}
	const auto header = state.current_label;
	const auto merge  = state.builder.AllocateId();
	std::vector<uint32_t> targets(conversions.size(), merge);
	std::vector<uint32_t> blocks;
	uint32_t              ufloat_label = 0, wide_index = UINT32_MAX;
	for (size_t i = 0; i < conversions.size(); i++) {
		if (kinds[i] == Kind::Raw) continue;
		if (kinds[i] == Kind::UFloat) {
			if (conversions[i].component_bits[0] == 11u) wide_index = static_cast<uint32_t>(i);
			if (ufloat_label != 0u) {
				targets[i] = ufloat_label;
				continue;
			}
			ufloat_label = state.builder.AllocateId();
			targets[i]   = ufloat_label;
		} else {
			targets[i] = state.builder.AllocateId();
		}
		blocks.push_back(static_cast<uint32_t>(i));
	}
	std::vector<uint32_t> words {spv::OpSwitch, conversion, merge};
	for (size_t i = 0; i < conversions.size(); i++) {
		words.push_back(static_cast<uint32_t>(i));
		words.push_back(targets[i]);
	}
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(words);
	std::vector<uint32_t> phi {spv::OpPhi, u32, state.builder.AllocateId(), raw, header};
	for (const auto index: blocks) {
		const auto& info = conversions[index];
		EmitLabel(state, targets[index]);
		uint32_t value = 0;
		switch (kinds[index]) {
			case Kind::Uscaled: value = EmitBitcastF32ToU32(state, as_unsigned); break;
			case Kind::Sscaled: value = EmitBitcastF32ToU32(state, as_signed); break;
			case Kind::Unorm:
			case Kind::Snorm: value = NormalizeFormatComponent(state, info, 0u, raw); break;
			case Kind::Half: value = EmitBitcastF32ToU32(state, EmitF16BitsToF32(state, raw)); break;
			case Kind::UFloat:
				value = wide_index == UINT32_MAX
				            ? EmitUFloatToF32Bits(state, raw, false, 0u)
				            : EmitUFloatToF32Bits(state, raw, false,
				                                  Binary(state, spv::OpIEqual, TypeBool(state), conversion, ConstantU32(state, wide_index)));
				break;
			case Kind::Raw: break;
		}
		phi.push_back(value);
		phi.push_back(state.current_label);
		state.builder.AddFunction(spv::OpBranch, merge);
	}
	EmitLabel(state, merge);
	state.builder.AddFunction(phi);
	return phi[2];
}

void DefineFormattedElementDecoder(EmitterState& state, uint32_t format_count) {
	const auto u32 = TypeU32(state), u4 = TypeU32Vector(state, 4), i4 = TypeI32Vector(state, 4);
	const auto f4 = TypeF32Vector(state, 4), b4 = TypeBoolVector(state, 4), f2 = TypeF32Vector(state, 2);
	const auto splat = [&](uint32_t value) {
		const auto scalar = ConstantU32(state, value);
		return state.builder.Constant(spv::OpConstantComposite, u4, scalar, scalar, scalar, scalar);
	};
	const auto splat_f32 = [&](float value) {
		const auto scalar = ConstantF32Value(state, value);
		return state.builder.Constant(spv::OpConstantComposite, f4, scalar, scalar, scalar, scalar);
	};
	const auto op = [&](spv::Op opcode, uint32_t lhs, uint32_t rhs) { return Binary(state, opcode, u4, lhs, rhs); };
	const auto test = [&](spv::Op opcode, uint32_t lhs, uint32_t rhs) { return Binary(state, opcode, b4, lhs, rhs); };
	const auto pick = [&](uint32_t type, uint32_t condition, uint32_t yes, uint32_t no) {
		return Select(state, type, condition, yes, no);
	};
	const auto glsl = [&](uint32_t type, GLSLstd450 opcode, auto... args) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, type, result, GlslStd450(state), opcode, args...);
		return result;
	};
	using Type = Format::ComponentType;
	std::vector<uint32_t> entries;
	entries.reserve(format_count * 3u);
	for (uint32_t format = 0; format < format_count; format++) {
		const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		std::array<uint32_t, 4> metas {};
		std::array<uint32_t, 4> denoms {};
		std::array<uint32_t, 4> invs {};
		const uint32_t integer_one = (info.type == Type::Uint || info.type == Type::Sint) ? 1u : 0u;
		const uint32_t unknown = info.type == Type::Unknown ? 1u : 0u;
		for (uint32_t component = 0; component < 4u; ++component) {
			const auto source = info.packed_bitfield && component < info.component_count ? component : 0u;
			const auto bits = info.component_bits[source];
			const auto offset = info.packed_bitfield ? info.component_bit_offset[source] : 0u;
			const uint32_t is_signed =
			    (info.type == Type::Sint || info.type == Type::Sscaled || info.type == Type::Snorm) ? 1u : 0u;
			uint32_t mode = 0u;
			uint32_t flag = 0u;
			float denom = 1.0f;
			if (info.type == Type::Uscaled || info.type == Type::Sscaled ||
			    info.type == Type::Unorm || info.type == Type::Snorm) {
				mode = 1u;
				if (info.type == Type::Snorm && bits > 1u && bits <= 16u) {
					flag = 1u;
					denom = static_cast<float>((1u << (bits - 1u)) - 1u);
				} else if (info.type == Type::Unorm && bits > 0u && bits <= 16u) {
					denom = static_cast<float>((1u << bits) - 1u);
				}
			} else if (info.type == Type::Float && bits == 16u) {
				mode = 2u;
			} else if (info.type == Type::Float && bits != 32u && bits != 0u) {
				mode = 3u;
				flag = bits == 11u ? 1u : 0u;
			}
			const uint32_t comp_unknown = (unknown != 0u || bits == 0u) ? 1u : 0u;
			const uint32_t safe_bits = comp_unknown != 0u ? 32u : bits;
			const uint32_t safe_offset = comp_unknown != 0u ? 0u : offset;
			const uint32_t lshift = 32u - safe_bits - safe_offset;
			const uint32_t right = 32u - safe_bits;
			const uint32_t half_shift = mode == 3u ? (bits == 11u ? 4u : 5u) : 0u;
			const uint32_t is_norm = mode == 1u ? 1u : 0u;
			const uint32_t is_fp16 = mode >= 2u ? 1u : 0u;
			const uint32_t clamp_neg1 = (mode == 1u && flag != 0u) ? 1u : 0u;
			metas[component] = ConstantU32(
			    state, lshift | (right << 6u) | (half_shift << 12u) | (is_signed << 16u) | (is_norm << 17u) |
			               (is_fp16 << 18u) | (clamp_neg1 << 19u) | (integer_one << 20u) | (unknown << 21u));
			denoms[component] = ConstantU32(state, std::bit_cast<uint32_t>(denom));
			invs[component] = ConstantU32(state, std::bit_cast<uint32_t>(static_cast<float>(1.0 / static_cast<double>(denom))));
		}
		entries.push_back(state.builder.Constant(spv::OpConstantComposite, u4, metas[0], metas[1], metas[2], metas[3]));
		entries.push_back(state.builder.Constant(spv::OpConstantComposite, u4, denoms[0], denoms[1], denoms[2], denoms[3]));
		entries.push_back(state.builder.Constant(spv::OpConstantComposite, u4, invs[0], invs[1], invs[2], invs[3]));
	}
	const auto array_type = state.builder.Type(spv::OpTypeArray, u4, ConstantU32(state, format_count * 3u));
	const auto table      = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array_type), spv::StorageClassPrivate,
	    state.builder.Constant(spv::OpConstantComposite, array_type, entries));
	state.formatted_element_table        = table;
	state.formatted_element_format_count = format_count;

	state.formatted_element_function = state.builder.AllocateId();
	const auto entry = state.builder.AllocateId(), denom_bits = state.builder.AllocateId();
	const auto inv_bits = state.builder.AllocateId(), word = state.builder.AllocateId();
	const auto count = state.builder.AllocateId(), raw = state.builder.AllocateId();
	state.builder.AddName(state.formatted_element_function, "decode_formatted_element");
	state.builder.AddFunction(spv::OpFunction, u4, state.formatted_element_function, SharedHelperControl(state),
	                          state.builder.Type(spv::OpTypeFunction, u4, u4, u4, u4, u32, u32, u4));
	state.builder.AddFunction(spv::OpFunctionParameter, u4, entry);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, denom_bits);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, inv_bits);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, word);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, count);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto lshift     = op(spv::OpBitwiseAnd, entry, splat(63u));
	const auto right      = op(spv::OpBitwiseAnd, op(spv::OpShiftRightLogical, entry, splat(6u)), splat(63u));
	const auto half_shift = op(spv::OpBitwiseAnd, op(spv::OpShiftRightLogical, entry, splat(12u)), splat(15u));
	const auto is_signed  = test(spv::OpINotEqual, op(spv::OpBitwiseAnd, entry, splat(1u << 16u)), splat(0u));
	const auto is_norm    = test(spv::OpINotEqual, op(spv::OpBitwiseAnd, entry, splat(1u << 17u)), splat(0u));
	const auto is_fp16    = test(spv::OpINotEqual, op(spv::OpBitwiseAnd, entry, splat(1u << 18u)), splat(0u));
	const auto clamp_neg1 = test(spv::OpINotEqual, op(spv::OpBitwiseAnd, entry, splat(1u << 19u)), splat(0u));
	const auto head       = ExtractU32(state, entry, 0u);
	const auto scalar_field = [&](uint32_t at, uint32_t bits) {
		return EmitBitFieldUExtract(state, head, ConstantU32(state, at), ConstantU32(state, bits));
	};
	const auto shifted   = op(spv::OpShiftLeftLogical, raw, lshift);
	const auto uval      = op(spv::OpShiftRightLogical, shifted, right);
	const auto sval      = Binary(state, spv::OpShiftRightArithmetic, i4, Unary(state, spv::OpBitcast, i4, shifted), right);
	const auto extracted = pick(u4, is_signed, Unary(state, spv::OpBitcast, u4, sval), uval);
	const auto fu        = Unary(state, spv::OpConvertUToF, f4, uval);
	const auto fs        = Unary(state, spv::OpConvertSToF, f4, sval);
	const auto r         = Select(state, f4, is_signed, fs, fu);
	const auto denom     = Unary(state, spv::OpBitcast, f4, denom_bits);
	const auto inv       = Unary(state, spv::OpBitcast, f4, inv_bits);
	const auto q0        = Binary(state, spv::OpFMul, f4, r, inv);
	state.builder.AddAnnotation(spv::OpDecorate, q0, spv::DecorationNoContraction);
	const auto rem = glsl(f4, GLSLstd450Fma, Unary(state, spv::OpFNegate, f4, q0), denom, r);
	const auto q = glsl(f4, GLSLstd450Fma, rem, inv, q0);
	const auto neg_one = splat_f32(-1.0f);
	const auto clamped = pick(
	    f4, Binary(state, spv::OpLogicalAnd, b4, clamp_neg1, Binary(state, spv::OpFOrdLessThan, b4, q, neg_one)),
	    neg_one, q);
	const auto scale_norm_bits = Unary(state, spv::OpBitcast, u4, clamped);
	const auto half_uval = op(spv::OpShiftLeftLogical, uval, half_shift);
	const auto unpack_pair = [&](uint32_t first) {
		const auto lo = ExtractU32(state, half_uval, first);
		const auto hi = ExtractU32(state, half_uval, first + 1u);
		const auto packed = Binary(state, spv::OpBitwiseOr, u32, lo,
		                           Binary(state, spv::OpShiftLeftLogical, u32, hi, ConstantU32(state, 16u)));
		return glsl(f2, GLSLstd450UnpackHalf2x16, packed);
	};
	const auto low_h = unpack_pair(0u);
	const auto high_h = unpack_pair(2u);
	const auto floats_h = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpVectorShuffle, f4, floats_h, low_h, high_h, 0u, 1u, 2u, 3u);
	const auto half_bits = Unary(state, spv::OpBitcast, u4, floats_h);
	const auto low_res = pick(u4, is_norm, scale_norm_bits, extracted);
	const auto converted = pick(u4, is_fp16, half_bits, low_res);
	const auto one = Select(state, u32, Binary(state, spv::OpINotEqual, TypeBool(state), scalar_field(20, 1), ConstantU32(state, 0)),
	                        ConstantU32(state, 1), ConstantU32(state, 0x3f800000u));
	std::array<uint32_t, 4> outputs {};
	for (uint32_t output = 0; output < 4u; output++) {
		const auto selector = EmitBitFieldUExtract(state, word, ConstantU32(state, output * 3u), ConstantU32(state, 3));
		const auto source   = FormattedComponentIndex(state, selector, count);
		const auto memory   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpVectorExtractDynamic, u32, memory, converted, source);
		const auto fixed = Select(state, u32, Binary(state, spv::OpIEqual, TypeBool(state), selector, ConstantU32(state, 1)), one,
		                          ConstantU32(state, 0));
		outputs[output] = Select(state, u32, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector, ConstantU32(state, 4)),
		                         memory, fixed);
	}
	const auto selected = ConstructU32Composite(state, 4, outputs);
	const auto unknown  = Binary(state, spv::OpINotEqual, TypeBool(state), scalar_field(21, 1), ConstantU32(state, 0));
	const auto unknown4 = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, b4, unknown4, unknown, unknown, unknown, unknown);
	const auto result = Select(state, u4, unknown4, ConstantU32CompositeZero(state, 4), selected);
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineIndirectFormatGeometry(EmitterState& state, uint32_t format_count) {
	if (state.indirect_format_geometry_function != 0u) return;
	const auto type = TypeU32(state);
	const auto result_type = TypeU32Composite(state, 4);
	const auto function_type = state.builder.Type(spv::OpTypeFunction, result_type, type);
	state.indirect_format_geometry_function = state.builder.AllocateId();
	const auto format = state.builder.AllocateId();
	state.builder.AddName(state.indirect_format_geometry_function,
	                      "indirect_buffer_format_geometry");
	state.builder.AddFunction(spv::OpFunction, result_type,
	                          state.indirect_format_geometry_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, format);
	EmitLabel(state, state.builder.AllocateId());
	std::vector<uint32_t> entries;
	for (uint32_t known = 0; known < format_count; known++) {
		const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(known));
		const auto kind = info.type == Format::ComponentType::Uint ? 1u : info.type == Format::ComponentType::Sint ? 2u : 0u;
		const auto alignment = info.byte_size == 0u ? 0u : std::min(4u, info.byte_size) - 1u;
		const auto vertex_alignment = info.byte_size == 0u ? 0u : FormattedElementAlignment(info, true) - 1u;
		entries.push_back(state.builder.Constant(
		    spv::OpConstantComposite, result_type, ConstantU32(state, info.byte_size),
		    ConstantU32(state, std::max(1u, info.component_count)),
		    ConstantU32(state, info.packed_bitfield ? 0u : info.component_bits[0] / 8u),
		    ConstantU32(state, alignment | (kind << 2u) | (vertex_alignment << 4u))));
	}
	const auto array_type = state.builder.Type(spv::OpTypeArray, result_type,
	                                           ConstantU32(state, format_count));
	const auto geometry_table = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array_type), spv::StorageClassPrivate,
	    state.builder.Constant(spv::OpConstantComposite, array_type, entries));
	const auto index = Select(state, type,
	                          Binary(state, spv::OpULessThan, TypeBool(state), format,
	                                 ConstantU32(state, format_count)),
	                          format, ConstantU32(state, 0));
	const auto geometry_pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassPrivate, result_type),
	                          geometry_pointer, geometry_table, index);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, result_type, result, geometry_pointer);
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineLiveBufferFormatDecoder(EmitterState& state) {
	if (state.live_buffer_component_function != 0u) return;
	constexpr auto format_count = LiveFormatCount;
	DefineIndirectFormatGeometry(state, format_count);
	const auto u32 = TypeU32(state), i32 = TypeI32(state), f32 = TypeF32(state), b = TypeBool(state);
	const auto u4 = TypeU32Vector(state, 4);
	using Type = Format::ComponentType;
	std::vector<uint32_t> entries;
	entries.reserve(format_count * 4u);
	for (uint32_t format = 0; format < format_count; ++format) {
		const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		for (uint32_t component = 0; component < 4u; ++component) {
			const auto bits = info.component_bits[component];
			const auto offset = info.packed_bitfield ? info.component_bit_offset[component] : 0u;
			const uint32_t is_signed =
			    (info.type == Type::Sint || info.type == Type::Sscaled || info.type == Type::Snorm) ? 1u : 0u;
			uint32_t mode = 0u;
			uint32_t flag = 0u;
			float denom = 1.0f;
			if (info.type == Type::Uscaled || info.type == Type::Sscaled ||
			    info.type == Type::Unorm || info.type == Type::Snorm) {
				mode = 1u;
				if (info.type == Type::Snorm && bits > 1u && bits <= 16u) {
					flag = 1u;
					denom = static_cast<float>((1u << (bits - 1u)) - 1u);
				} else if (info.type == Type::Unorm && bits > 0u && bits <= 16u) {
					denom = static_cast<float>((1u << bits) - 1u);
				}
			} else if (info.type == Type::Float && bits == 16u) {
				mode = 2u;
			} else if (info.type == Type::Float && bits != 32u && bits != 0u) {
				mode = 3u;
				flag = bits == 11u ? 1u : 0u;
			}
			const uint32_t integer_one = (info.type == Type::Uint || info.type == Type::Sint) ? 1u : 0u;
			const uint32_t unknown = (info.type == Type::Unknown || bits == 0u) ? 1u : 0u;
			const uint32_t safe_bits = unknown != 0u ? 32u : bits;
			const uint32_t lshift = 32u - safe_bits - offset;
			const uint32_t right = 32u - safe_bits;
			const uint32_t half_shift = mode == 3u ? (bits == 11u ? 4u : 5u) : 0u;
			const uint32_t is_norm = mode == 1u ? 1u : 0u;
			const uint32_t is_fp16 = mode >= 2u ? 1u : 0u;
			const uint32_t clamp_neg1 = (mode == 1u && flag != 0u) ? 1u : 0u;
			const uint32_t meta = safe_bits | (offset << 6u) | (is_signed << 11u) | (mode << 12u) |
			                      (flag << 14u) | (integer_one << 15u) | (unknown << 16u);
			const uint32_t pre = lshift | (right << 6u) | (half_shift << 12u) |
			                     (is_signed << 16u) | (is_norm << 17u) | (is_fp16 << 18u) |
			                     (clamp_neg1 << 19u) | (integer_one << 20u) | (unknown << 21u);
			const float inv = static_cast<float>(1.0 / static_cast<double>(denom));
			entries.push_back(state.builder.Constant(
			    spv::OpConstantComposite, u4,
			    ConstantU32(state, meta),
			    ConstantU32(state, std::bit_cast<uint32_t>(denom)),
			    ConstantU32(state, std::bit_cast<uint32_t>(inv)),
			    ConstantU32(state, pre)));
		}
	}
	const auto array_type = state.builder.Type(spv::OpTypeArray, u4, ConstantU32(state, format_count * 4u));
	state.live_format_table = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array_type), spv::StorageClassPrivate,
	    state.builder.Constant(spv::OpConstantComposite, array_type, entries));
	state.live_buffer_component_function = state.builder.AllocateId();
	const auto s_lshift = state.builder.AllocateId();
	const auto s_right = state.builder.AllocateId();
	const auto s_half_shift = state.builder.AllocateId();
	const auto s_is_signed = state.builder.AllocateId();
	const auto s_is_norm = state.builder.AllocateId();
	const auto s_is_fp16 = state.builder.AllocateId();
	const auto s_clamp_neg1 = state.builder.AllocateId();
	const auto denom = state.builder.AllocateId();
	const auto inv = state.builder.AllocateId();
	const auto raw = state.builder.AllocateId();
	state.builder.AddName(state.live_buffer_component_function, "decode_live_buffer_component");
	state.builder.AddFunction(spv::OpFunction, u32, state.live_buffer_component_function, SharedHelperControl(state),
	                          state.builder.Type(spv::OpTypeFunction, u32, u32, u32, u32, b, b, b, b, f32, f32, u32));
	state.builder.AddFunction(spv::OpFunctionParameter, u32, s_lshift);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, s_right);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, s_half_shift);
	state.builder.AddFunction(spv::OpFunctionParameter, b, s_is_signed);
	state.builder.AddFunction(spv::OpFunctionParameter, b, s_is_norm);
	state.builder.AddFunction(spv::OpFunctionParameter, b, s_is_fp16);
	state.builder.AddFunction(spv::OpFunctionParameter, b, s_clamp_neg1);
	state.builder.AddFunction(spv::OpFunctionParameter, f32, denom);
	state.builder.AddFunction(spv::OpFunctionParameter, f32, inv);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto shifted = Binary(state, spv::OpShiftLeftLogical, u32, raw, s_lshift);
	const auto uval = Binary(state, spv::OpShiftRightLogical, u32, shifted, s_right);
	const auto sval = Binary(state, spv::OpShiftRightArithmetic, i32,
	                         Unary(state, spv::OpBitcast, i32, shifted), s_right);
	const auto extracted_i = Select(state, i32, s_is_signed, sval, Unary(state, spv::OpBitcast, i32, uval));
	const auto extracted = Unary(state, spv::OpBitcast, u32, extracted_i);
	const auto r = Unary(state, spv::OpConvertSToF, f32, extracted_i);
	const auto q0 = Binary(state, spv::OpFMul, f32, r, inv);
	state.builder.AddAnnotation(spv::OpDecorate, q0, spv::DecorationNoContraction);
	const auto rem = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, Unary(state, spv::OpFNegate, f32, q0), denom, r);
	const auto q = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, rem, inv, q0);
	const auto neg_one = ConstantF32Value(state, -1.0f);
	const auto clamped = Select(state, f32, AndCondition(state, s_clamp_neg1, Binary(state, spv::OpFOrdLessThan, b, q, neg_one)),
	                            neg_one, q);
	const auto scale_norm_bits = EmitBitcastF32ToU32(state, clamped);
	const auto half_bits = EmitBitcastF32ToU32(state, EmitF16BitsToF32(state,
	                                           Binary(state, spv::OpShiftLeftLogical, u32, uval, s_half_shift)));
	const auto low = Select(state, u32, s_is_norm, scale_norm_bits, extracted);
	const auto result = Select(state, u32, s_is_fp16, half_bits, low);
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);

	const auto i4 = TypeI32Vector(state, 4);
	const auto f4 = TypeF32Vector(state, 4);
	const auto b4 = TypeBoolVector(state, 4);
	const auto f2 = TypeF32Vector(state, 2);
	const auto splat_f = [&](float value) {
		const auto scalar = ConstantF32Value(state, value);
		return state.builder.Constant(spv::OpConstantComposite, f4, scalar, scalar, scalar, scalar);
	};
	const auto glsl4 = [&](uint32_t type, GLSLstd450 opcode, auto... args) {
		const auto id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, type, id, GlslStd450(state), opcode, args...);
		return id;
	};
	state.live_buffer_vec4_function = state.builder.AllocateId();
	const auto v_lshift = state.builder.AllocateId();
	const auto v_right = state.builder.AllocateId();
	const auto v_half_shift = state.builder.AllocateId();
	const auto v_is_signed = state.builder.AllocateId();
	const auto v_is_norm = state.builder.AllocateId();
	const auto v_is_fp16 = state.builder.AllocateId();
	const auto v_clamp_neg1 = state.builder.AllocateId();
	const auto vdenom = state.builder.AllocateId();
	const auto vinv = state.builder.AllocateId();
	const auto vraw = state.builder.AllocateId();
	state.builder.AddName(state.live_buffer_vec4_function, "decode_live_buffer_vec4");
	state.builder.AddFunction(spv::OpFunction, u4, state.live_buffer_vec4_function, SharedHelperControl(state),
	                          state.builder.Type(spv::OpTypeFunction, u4, u4, u4, u4, b4, b4, b4, b4, f4, f4, u4));
	state.builder.AddFunction(spv::OpFunctionParameter, u4, v_lshift);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, v_right);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, v_half_shift);
	state.builder.AddFunction(spv::OpFunctionParameter, b4, v_is_signed);
	state.builder.AddFunction(spv::OpFunctionParameter, b4, v_is_norm);
	state.builder.AddFunction(spv::OpFunctionParameter, b4, v_is_fp16);
	state.builder.AddFunction(spv::OpFunctionParameter, b4, v_clamp_neg1);
	state.builder.AddFunction(spv::OpFunctionParameter, f4, vdenom);
	state.builder.AddFunction(spv::OpFunctionParameter, f4, vinv);
	state.builder.AddFunction(spv::OpFunctionParameter, u4, vraw);
	EmitLabel(state, state.builder.AllocateId());
	const auto vshifted = Binary(state, spv::OpShiftLeftLogical, u4, vraw, v_lshift);
	const auto vuval = Binary(state, spv::OpShiftRightLogical, u4, vshifted, v_right);
	const auto vsval = Binary(state, spv::OpShiftRightArithmetic, i4,
	                          Unary(state, spv::OpBitcast, i4, vshifted), v_right);
	const auto vextracted_i = Select(state, i4, v_is_signed, vsval, Unary(state, spv::OpBitcast, i4, vuval));
	const auto vextracted = Unary(state, spv::OpBitcast, u4, vextracted_i);
	const auto vr = Unary(state, spv::OpConvertSToF, f4, vextracted_i);
	const auto vq0 = Binary(state, spv::OpFMul, f4, vr, vinv);
	state.builder.AddAnnotation(spv::OpDecorate, vq0, spv::DecorationNoContraction);
	const auto vrem = glsl4(f4, GLSLstd450Fma, Unary(state, spv::OpFNegate, f4, vq0), vdenom, vr);
	const auto vq = glsl4(f4, GLSLstd450Fma, vrem, vinv, vq0);
	const auto vneg_one = splat_f(-1.0f);
	const auto vclamped = Select(state, f4,
	                             Binary(state, spv::OpLogicalAnd, b4, v_clamp_neg1,
	                                    Binary(state, spv::OpFOrdLessThan, b4, vq, vneg_one)),
	                             vneg_one, vq);
	const auto vscale_norm_bits = Unary(state, spv::OpBitcast, u4, vclamped);
	const auto vhalf_in = Binary(state, spv::OpShiftLeftLogical, u4, vuval, v_half_shift);
	const auto unpack_pair = [&](uint32_t first) {
		const auto lo = ExtractU32(state, vhalf_in, first);
		const auto hi = ExtractU32(state, vhalf_in, first + 1u);
		const auto packed = Binary(state, spv::OpBitwiseOr, u32, lo,
		                           Binary(state, spv::OpShiftLeftLogical, u32, hi, ConstantU32(state, 16u)));
		return glsl4(f2, GLSLstd450UnpackHalf2x16, packed);
	};
	const auto vlo_h = unpack_pair(0u);
	const auto vhi_h = unpack_pair(2u);
	const auto vhalf_f = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpVectorShuffle, f4, vhalf_f, vlo_h, vhi_h, 0u, 1u, 2u, 3u);
	const auto vhalf_bits = Unary(state, spv::OpBitcast, u4, vhalf_f);
	const auto vlow = Select(state, u4, v_is_norm, vscale_norm_bits, vextracted);
	const auto vresult = Select(state, u4, v_is_fp16, vhalf_bits, vlow);
	state.builder.AddFunction(spv::OpReturnValue, vresult);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineIndirectBufferFormats(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto type = TypeU32(state);
	constexpr auto format_count =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	DefineIndirectFormatGeometry(state, format_count);
	const auto table = DefineIndirectFormatTable(state, format_count);
	state.indirect_format_table = table.variable;
	const auto b = TypeBool(state);
	{
		state.buffer_component_function = state.builder.AllocateId();
		const auto entry = state.builder.AllocateId();
		const auto raw   = state.builder.AllocateId();
		state.builder.AddName(state.buffer_component_function, "convert_buffer_component");
		state.builder.AddFunction(spv::OpFunction, type, state.buffer_component_function, SharedHelperControl(state),
		                          state.builder.Type(spv::OpTypeFunction, type, type, type));
		state.builder.AddFunction(spv::OpFunctionParameter, type, entry);
		state.builder.AddFunction(spv::OpFunctionParameter, type, raw);
		EmitLabel(state, state.builder.AllocateId());
		const auto field = [&](IndirectFormatField position) {
			return EmitBitFieldUExtract(state, entry, ConstantU32(state, position.offset), ConstantU32(state, position.bits));
		};
		const auto width          = field(IndirectFormatWidth);
		const auto offset         = field(IndirectFormatOffset);
		const auto unsigned_value = EmitBitFieldUExtract(state, raw, offset, width);
		const auto signed_value   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitFieldSExtract, TypeI32(state), signed_value,
		                          Unary(state, spv::OpBitcast, TypeI32(state), raw), offset, width);
		const auto extracted = Select(state, type,
		                              Binary(state, spv::OpINotEqual, b, field(IndirectFormatSigned), ConstantU32(state, 0)),
		                              Unary(state, spv::OpBitcast, type, signed_value), unsigned_value);
		state.builder.AddFunction(spv::OpReturnValue,
		                          EmitIndirectConversion(state, table.conversions, field(IndirectFormatConversion), extracted));
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
	const auto function_type = state.builder.Type(spv::OpTypeFunction, type, type, type, type, type);
	state.indirect_format_function = state.builder.AllocateId();
	const auto format = state.builder.AllocateId();
	const auto selector = state.builder.AllocateId();
	const auto component = state.builder.AllocateId();
	const auto raw = state.builder.AllocateId();
	state.builder.AddName(state.indirect_format_function, "convert_indirect_buffer_format");
	state.builder.AddFunction(spv::OpFunction, type, state.indirect_format_function,
	                          SharedHelperControl(state), function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, format);
	state.builder.AddFunction(spv::OpFunctionParameter, type, selector);
	state.builder.AddFunction(spv::OpFunctionParameter, type, component);
	state.builder.AddFunction(spv::OpFunctionParameter, type, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto below = [&](uint32_t value, uint32_t limit) {
		return Binary(state, spv::OpULessThan, b, value, ConstantU32(state, limit));
	};
	const auto known = Select(state, type, below(format, format_count), format, ConstantU32(state, 0));
	const auto slot  = Select(state, type, below(component, 4), component, ConstantU32(state, 0));
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, type), pointer,
	                          table.variable,
	                          Binary(state, spv::OpIAdd, type,
	                                 Binary(state, spv::OpShiftLeftLogical, type, known, ConstantU32(state, 2)), slot));
	const auto entry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, entry, pointer);
	const auto field = [&](IndirectFormatField position) {
		return EmitBitFieldUExtract(state, entry, ConstantU32(state, position.offset), ConstantU32(state, position.bits));
	};
	const auto flag = [&](IndirectFormatField position) {
		return Binary(state, spv::OpINotEqual, b, field(position), ConstantU32(state, 0));
	};
	const auto one      = Select(state, type, flag(IndirectFormatIntegerOne), ConstantU32(state, 1),
	                             ConstantU32(state, 0x3f800000u));
	const auto constant = Select(state, type, Binary(state, spv::OpIEqual, b, selector, ConstantU32(state, 1)), one,
	                             ConstantU32(state, 0));
	const auto read     = Binary(state, spv::OpUGreaterThanEqual, b, selector, ConstantU32(state, 4));
	const auto value    = EmitValueOrDefaultIfCondition(state, read, type, constant, [&]() {
		const auto converted = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, type, converted, state.buffer_component_function, entry, raw);
		return converted;
	});
	const auto result = Select(state, type, flag(IndirectFormatUnknown), ConstantU32(state, 0), value);
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineFormattedStoreFormats(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	std::array<bool, 2> used {};
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			if (IR::BufferAccessOf(inst.GetOpcode()) != IR::BufferAccess::Write) continue;
			const auto& mem = ctx.Memory(inst);
			if (UsesLiveFormat(state, mem)) {
				used[mem.data_bits == 16u ? 0u : 1u] = true;
			} else if (mem.resource < state.program.info.buffers.size()) {
				for (const auto candidate: state.program.info.buffers[mem.resource].indirect_resources) {
					auto child = mem;
					child.resource = candidate;
					if (UsesLiveFormat(state, child)) {
						used[mem.data_bits == 16u ? 0u : 1u] = true;
						break;
					}
				}
			}
		}
	}
	if (!used[0] && !used[1]) return;
	constexpr auto format_count = static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	const auto u32 = TypeU32(state);
	std::vector<std::pair<Format::ComponentType, uint32_t>> classes {{Format::ComponentType::Unknown, 0}};
	std::vector<uint32_t> fields;
	for (uint32_t format = 0; format < format_count; ++format) {
		const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		for (uint32_t component = 0; component < 4u; ++component) {
			const auto bits = info.component_bits[component];
			const auto shape = std::pair {bits == 0u ? Format::ComponentType::Unknown : info.type, bits};
			const auto found = std::ranges::find(classes, shape);
			const auto kind = static_cast<uint32_t>(found - classes.begin());
			if (found == classes.end()) classes.push_back(shape);
			const auto bit_offset = info.component_bit_offset[component];
			const auto w0_bits = bit_offset < 32u ? bits : 0u;
			const auto w0_offset = bit_offset < 32u ? bit_offset : 0u;
			fields.push_back(ConstantU32(state, w0_bits | (w0_offset << 6u) | (kind << 11u)));
		}
	}
	const auto u4 = TypeU32Vector(state, 4);
	const auto f32 = TypeF32(state);
	const auto i32 = TypeI32(state);
	const auto b = TypeBool(state);
	const auto array = state.builder.Type(spv::OpTypeArray, u32, ConstantU32(state, fields.size()));
	state.formatted_store_fields = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array), spv::StorageClassPrivate,
	    state.builder.Constant(spv::OpConstantComposite, array, fields));
	for (uint32_t i = 0; i < used.size(); ++i) {
		if (!used[i]) continue;
		const bool is_d16 = i == 0u;
		std::vector<uint32_t> encode_entries;
		encode_entries.reserve(classes.size());
		for (const auto& [type, bits]: classes) {
			uint32_t mode = 0u;
			uint32_t d16_in = 0u;
			uint32_t is_signed_bit = 0u;
			uint32_t is_norm_bit = 0u;
			uint32_t w1 = 0u;
			uint32_t w2 = 0u;
			uint32_t w3 = 0u;
			if (type == Format::ComponentType::Unknown || bits == 0u) {
				mode = 0u;
			} else if (type == Format::ComponentType::Float && bits < 16u) {
				mode = 5u;
				d16_in = 0u;
				w3 = 15u - bits;
			} else if (is_d16 && type == Format::ComponentType::Float && bits == 16u) {
				mode = 1u;
				d16_in = 0u;
			} else {
				if (type == Format::ComponentType::Uint) {
					d16_in = 0u;
				} else if (type == Format::ComponentType::Sint) {
					d16_in = 1u;
				} else {
					d16_in = 2u;
				}
				const bool normalized = type == Format::ComponentType::Unorm || type == Format::ComponentType::Snorm;
				const bool scaled = type == Format::ComponentType::Uscaled || type == Format::ComponentType::Sscaled;
				if (type == Format::ComponentType::Sint && bits < 32u) {
					mode = 2u;
					w1 = (1u << (bits - 1u)) - 1u;
					w2 = (1u << bits) - 1u;
				} else if (normalized || scaled) {
					const bool is_signed = bits != 2u && (type == Format::ComponentType::Snorm ||
					                                      type == Format::ComponentType::Sscaled);
					const auto max_value = static_cast<float>((1u << (bits - (is_signed ? 1u : 0u))) - 1u);
					const auto lower = normalized ? (is_signed ? -1.0f : 0.0f)
					                              : (is_signed ? -max_value - 1.0f : 0.0f);
					const auto upper = normalized ? 1.0f : max_value;
					mode = 3u;
					is_signed_bit = is_signed ? 1u : 0u;
					is_norm_bit = normalized ? 1u : 0u;
					w1 = std::bit_cast<uint32_t>(lower);
					w2 = std::bit_cast<uint32_t>(upper);
					w3 = std::bit_cast<uint32_t>(max_value);
				} else if (!is_d16 && type == Format::ComponentType::Float && bits == 16u) {
					mode = 4u;
				} else {
					mode = 1u;
				}
			}
			const uint32_t meta = mode | (is_signed_bit << 3u) | (is_norm_bit << 4u) | (d16_in << 5u);
			encode_entries.push_back(state.builder.Constant(
			    spv::OpConstantComposite, u4, ConstantU32(state, meta), ConstantU32(state, w1),
			    ConstantU32(state, w2), ConstantU32(state, w3)));
		}
		const auto encode_array_type = state.builder.Type(
		    spv::OpTypeArray, u4, ConstantU32(state, static_cast<uint32_t>(encode_entries.size())));
		const auto encode_table = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, encode_array_type), spv::StorageClassPrivate,
		    state.builder.Constant(spv::OpConstantComposite, encode_array_type, encode_entries));
		state.formatted_store_encode_tables[i] = encode_table;
		state.formatted_store_encode_count     = static_cast<uint32_t>(classes.size());
		const auto function = state.builder.AllocateId();
		state.formatted_store_encode_functions[i] = function;
		state.builder.AddName(function, is_d16 ? "encode_formatted_buffer_d16" : "encode_formatted_buffer_d32");
		state.builder.AddFunction(spv::OpFunction, u32, function, SharedHelperControl(state),
		                          state.builder.Type(spv::OpTypeFunction, u32, u4, u32));
		const auto entry = state.builder.AllocateId();
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionParameter, u4, entry);
		state.builder.AddFunction(spv::OpFunctionParameter, u32, value);
		EmitLabel(state, state.builder.AllocateId());
		const auto meta = ExtractU32(state, entry, 0u);
		const auto w1 = ExtractU32(state, entry, 1u);
		const auto w2 = ExtractU32(state, entry, 2u);
		const auto w3 = ExtractU32(state, entry, 3u);
		const auto mode = EmitBitFieldUExtract(state, meta, ConstantU32(state, 0u), ConstantU32(state, 3u));
		const auto is_signed = Binary(
		    state, spv::OpINotEqual, b,
		    EmitBitFieldUExtract(state, meta, ConstantU32(state, 3u), ConstantU32(state, 1u)),
		    ConstantU32(state, 0u));
		const auto is_normalized = Binary(
		    state, spv::OpINotEqual, b,
		    EmitBitFieldUExtract(state, meta, ConstantU32(state, 4u), ConstantU32(state, 1u)),
		    ConstantU32(state, 0u));
		uint32_t src = value;
		uint32_t ufloat_half = 0u;
		if (is_d16) {
			const auto d16_in = EmitBitFieldUExtract(state, meta, ConstantU32(state, 5u), ConstantU32(state, 2u));
			const auto u16 = EmitBitFieldUExtract(state, value, ConstantU32(state, 0u), ConstantU32(state, 16u));
			const auto s16 = EmitBitFieldSExtract(state, value, ConstantU32(state, 0u), ConstantU32(state, 16u));
			const auto f16_bits = EmitBitCastU32F32(state, EmitF16BitsToF32(state, value));
			const auto int_src = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, d16_in, 1u), s16, u16);
			src = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, d16_in, 2u), f16_bits, int_src);
			ufloat_half = u16;
		} else {
			ufloat_half = EmitF32BitsToF16RtzBits(state, value);
		}
		const auto neg_max = Unary(state, spv::OpNot, u32, w1);
		const auto sint_clamped = EmitSMin32(state, EmitSMax32(state, src, neg_max), w1);
		const auto sint_res = Binary(state, spv::OpBitwiseAnd, u32, sint_clamped, w2);
		const auto f_in = EmitBitCastF32U32(state, src);
		const auto non_nan = Select(state, f32, EmitClassifyF32Bits(state, src).nan,
		                            ConstantF32Value(state, 0.0f), f_in);
		const auto clamped_f = EmitGlsl<GLSLstd450FClamp, IR::Type::F32>(
		    state, non_nan, EmitBitCastF32U32(state, w1), EmitBitCastF32U32(state, w2));
		const auto rounded_f = EmitFPRoundEven32(state, EmitFPMul32(state, clamped_f, EmitBitCastF32U32(state, w3)));
		const auto final_f = Select(state, f32, is_normalized, rounded_f, clamped_f);
		const auto u_non_neg = EmitGlsl<GLSLstd450FMax, IR::Type::F32>(state, final_f, ConstantF32Value(state, 0.0f));
		const auto u_res = Unary(state, spv::OpConvertFToU, u32, u_non_neg);
		const auto s_val = Unary(state, spv::OpConvertFToS, i32, final_f);
		const auto s_res = Unary(state, spv::OpBitcast, u32, s_val);
		const auto norm_res = Select(state, u32, is_signed, s_res, u_res);
		const auto ufloat_shift = Binary(state, spv::OpBitwiseAnd, u32, w3, ConstantU32(state, 31u));
		const auto ufloat_res = Select(
		    state, u32, EmitCompareU32Constant(state, spv::OpUGreaterThan, ufloat_half, 0x7c00u),
		    ConstantU32(state, 0u), EmitBinaryU32(state, spv::OpShiftRightLogical, ufloat_half, ufloat_shift));
		uint32_t res_4_5 = ufloat_res;
		if (!is_d16) {
			const auto half_res = EmitPackHalf2x16(
			    state, EmitCompositeConstructF32x2(state, f_in, ConstantF32Value(state, 0.0f)));
			res_4_5 = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, mode, 4u), half_res, ufloat_res);
		}
		const auto res_0_1 = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, mode, 1u),
		                            src, ConstantU32(state, 0u));
		const auto res_2_3 = Select(state, u32, EmitCompareU32Constant(state, spv::OpIEqual, mode, 3u),
		                            norm_res, sint_res);
		const auto res_0_3 = Select(state, u32, EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, mode, 2u),
		                            res_2_3, res_0_1);
		const auto encoded = Select(state, u32, EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, mode, 4u),
		                            res_4_5, res_0_3);
		state.builder.AddFunction(spv::OpReturnValue, encoded);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
}

}

uint32_t GetBdaPointer(EmitterState& state, uint32_t address, uint32_t extent) {
	const auto result = state.builder.AllocateId();
	if (extent == sizeof(uint32_t)) {
		if (state.bda_dword_function == 0u) state.bda_dword_function = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result, state.bda_dword_function, address);
		return result;
	}
	if (state.bda_pointer_function == 0u) state.bda_pointer_function = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result,
	                          state.bda_pointer_function, address, ConstantU32(state, extent));
	return result;
}

void PrepareLiveFormatBindings(EmitterState& state) {
	if (state.live_format_table == 0u) return;
	for (uint32_t binding = 0; binding < state.memory_formats.size(); ++binding) {
		if (state.memory_formats[binding] != 0u) {
			state.live_formats[binding] = LiveFormatFieldsForBinding(state, binding);
		}
	}
}

void EmitLiveFormatHelpers(ValueEmitContext& ctx,
                           const std::map<EmitterState::LiveFormatHelperKey, uint32_t>& counts) {
	auto& state = ctx.state;
	const auto u32 = TypeU32(state);
	const auto boolean = TypeBool(state);
	const IR::Inst dummy_inst(IR::ValueOpcode::LoadBufferU32);
	const auto saved_label = state.current_label;
	const auto saved_lane_half = state.lane_half;
	const auto saved_offsets = state.memory_byte_offsets;
	const auto saved_sizes = state.memory_byte_sizes;
	const auto saved_strides = state.memory_strides;
	const auto saved_bounds = state.memory_bounds;
	const auto saved_formats = state.memory_formats;
	const auto saved_live = state.live_formats;
	const auto saved_runtime_formats = state.runtime_formats;
	for (const auto& [key, count]: counts) {
		if (count < 2u) continue;
		state.lane_half = key.lane_half;
		const auto shape = LiveFormatBindingShapeFor(state, key);
		const auto binding_type = LiveFormatBindingType(state, shape);
		const auto binding = shape.binding;
		const auto function = state.builder.AllocateId();
		state.live_format_helpers.emplace(key, EmitterState::LiveFormatHelperEntry {function, binding_type});
		const auto result_type = key.is_store ? TypeVoid(state) : TypeU32Composite(state, key.components);
		const auto data_type = TypeU32Composite(state, key.components);
		const auto signature = key.zero_offset
		    ? (key.is_store
		           ? state.builder.Type(spv::OpTypeFunction, result_type, u32, data_type, boolean, binding_type)
		           : state.builder.Type(spv::OpTypeFunction, result_type, u32, boolean, binding_type))
		    : (key.is_store
		           ? state.builder.Type(spv::OpTypeFunction, result_type, u32, u32, u32, u32, data_type, boolean, binding_type)
		           : state.builder.Type(spv::OpTypeFunction, result_type, u32, u32, u32, u32, boolean, binding_type));
		const auto name = std::string(key.is_store ? "store_live_formatted_b" : "load_live_formatted_b") +
		                  std::to_string(binding) + "_" + std::to_string(key.data_bits) + "x" +
		                  std::to_string(key.components) + (key.lane_half != 0u ? "_h1" : "") +
		                  (key.zero_offset ? "_z0" : "");
		const auto control = spv::FunctionControlMaskNone;
		state.builder.AddName(function, name.c_str());
		state.builder.AddFunction(spv::OpFunction, result_type, function, control, signature);
		const auto index = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionParameter, u32, index);
		uint32_t voffset = 0u;
		uint32_t soffset = 0u;
		uint32_t inst_offset = 0u;
		if (!key.zero_offset) {
			voffset = state.builder.AllocateId();
			soffset = state.builder.AllocateId();
			inst_offset = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionParameter, u32, voffset);
			state.builder.AddFunction(spv::OpFunctionParameter, u32, soffset);
			state.builder.AddFunction(spv::OpFunctionParameter, u32, inst_offset);
		}
		const uint32_t data = key.is_store ? state.builder.AllocateId() : 0u;
		if (key.is_store) state.builder.AddFunction(spv::OpFunctionParameter, data_type, data);
		const auto active = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionParameter, boolean, active);
		const auto binding_param = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionParameter, binding_type, binding_param);
		EmitLabel(state, state.builder.AllocateId());

		const auto size = binding + 1u;
		state.memory_byte_offsets.assign(size, 0u);
		state.memory_byte_sizes.assign(size, 0u);
		state.memory_strides.assign(size, 0u);
		state.memory_bounds.assign(size, {});
		state.memory_formats.assign(size, 0u);
		state.live_formats.assign(size, {});
		state.runtime_formats.clear();

		const auto zero_arg = key.zero_offset ? ConstantU32(state, 0u) : 0u;
		const BufferAddressArgs addr_args = key.zero_offset
		                                        ? BufferAddressArgs {index, zero_arg, zero_arg, zero_arg}
		                                        : BufferAddressArgs {index, voffset, soffset, inst_offset};
		const auto prepare = [&]() {
			UnpackLiveFormatBinding(state, shape, binding_param);
			state.builder.BeginFunctionPrologue();

			IR::MemoryInfo mem {};
			mem.kind            = IR::ResourceKind::Buffer;
			mem.resource        = key.resource;
			mem.formatted       = true;
			mem.typed           = false;
			mem.data_bits       = key.data_bits;
			mem.component_count = key.component_count;
			mem.coherent        = key.coherent;
			mem.idxen           = key.idxen;
			mem.offen           = key.offen;
			mem.offset          = 0u;
			return std::pair {mem, PrepareMemoryResourceAccess(state, mem)};
		};
		if (key.is_store) {
			const auto [mem, resource] = prepare();
			if (resource.object_pointer != 0u) {
				StoreLiveFormatted(ctx, dummy_inst, mem, resource, data, key.components, addr_args, active);
			}
			state.builder.AddFunction(spv::OpReturn);
		} else {
			const auto& buf_info = state.program.info.buffers[key.resource];
			const bool can_speculate =
			    state.profile.select_guarded_loads && state.profile.robust_buffer_access &&
			    !buf_info.written && !buf_info.atomic && buf_info.indirect_root != key.resource && !key.coherent;
			if (can_speculate) {
				const auto [mem, resource] = prepare();
				if (resource.object_pointer == 0u) {
					state.builder.AddFunction(spv::OpReturnValue, ConstantU32CompositeZero(state, key.components));
				} else if (!resource.physical && !resource.non_uniform) {
					const auto result = LoadLiveFormatted(ctx, dummy_inst, mem, resource, key.components, addr_args, active);
					state.builder.AddFunction(spv::OpReturnValue, result);
				} else {
					const auto result = EmitValueOrDefaultIfCondition(
					    state, active, result_type, ConstantU32CompositeZero(state, key.components), [&]() {
						    return LoadLiveFormatted(ctx, dummy_inst, mem, resource, key.components, addr_args);
					    });
					state.builder.AddFunction(spv::OpReturnValue, result);
				}
			} else {
				const auto result = EmitValueOrDefaultIfCondition(
				    state, active, result_type, ConstantU32CompositeZero(state, key.components), [&]() {
					    const auto [mem, resource] = prepare();
					    if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, key.components);
					    return LoadLiveFormatted(ctx, dummy_inst, mem, resource, key.components, addr_args);
				    });
				state.builder.AddFunction(spv::OpReturnValue, result);
			}
		}
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
	state.current_label = saved_label;
	state.lane_half = saved_lane_half;
	state.memory_byte_offsets = saved_offsets;
	state.memory_byte_sizes = saved_sizes;
	state.memory_strides = saved_strides;
	state.memory_bounds = saved_bounds;
	state.memory_formats = saved_formats;
	state.live_formats = saved_live;
	state.runtime_formats = saved_runtime_formats;
}

void DefineIndirectBufferLoads(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	bool need_live_format = false;
	bool need_indirect_format = state.program.info.ray_query;
	bool need_runtime_element = false;
	bool outline_live_format = false;
	std::map<EmitterState::LiveFormatHelperKey, uint32_t> live_format_counts;
	if (state.program.table_mode) {
		const auto& buffers = state.program.info.buffers;
		for (size_t i = 0; i < buffers.size() && i < 32; ++i) {
			if (((state.program.table_plan.runtime_formats >> i) & 1u) != 0 &&
			    buffers[i].descriptor_format == Prospero::BufferFormat::kInvalid) {
				need_indirect_format = true;
				need_runtime_element = true;
				break;
			}
		}
	}
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::RayQueryAlpha) {
				need_indirect_format = true;
			}
			const auto access = IR::BufferAccessOf(inst.GetOpcode());
			const auto components = IR::BufferComponentCount(inst.GetOpcode());
			if (components == 0u || inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = ctx.Memory(inst);
			if (memory.kind == IR::ResourceKind::IndirectBuffer) {
				if (memory.SupportsIndirectBufferLoad(inst.GetOpcode()) && memory.formatted) {
					need_indirect_format = true;
					need_runtime_element = true;
				}
				continue;
			}
			if (memory.kind != IR::ResourceKind::Buffer) continue;
			if (access == IR::BufferAccess::Read || access == IR::BufferAccess::Write) {
				if (auto key = LiveFormatKeyFor(state, inst, memory, components, access == IR::BufferAccess::Write)) {
					if (++live_format_counts[*key] >= 2u) {
						outline_live_format = true;
					}
					if (LiveFormatUsesLaneHalf(state, memory.resource)) {
						key->lane_half = 1u;
						++live_format_counts[*key];
					}
				}
			}
			const auto inspect = [&](const IR::MemoryInfo& selected) {
				if (access == IR::BufferAccess::Write) {
					if (UsesLiveFormat(state, selected)) need_live_format = true;
					return;
				}
				if (access != IR::BufferAccess::Read) return;
				if (UsesLiveFormat(state, selected) && !ExactVertexFetch(state, selected)) {
					need_live_format = true;
				} else if (UsesRuntimeFormat(state, selected)) {
					need_indirect_format = true;
					need_runtime_element = true;
				}
			};
			inspect(memory);
			if (memory.resource < state.program.info.buffers.size()) {
				for (const auto candidate: state.program.info.buffers[memory.resource].indirect_resources) {
					auto child = memory;
					child.resource = candidate;
					inspect(child);
				}
			}
		}
	}
	if (need_live_format) {
		DefineLiveBufferFormatDecoder(state);
	}
	if (need_indirect_format) {
		DefineIndirectBufferFormats(ctx);
	}
	if (state.program.bindings.format_count != 0u) {
		DefineFormattedStoreFormats(ctx);
	}
	if (need_runtime_element || state.indirect_format_function != 0u) {
		DefineFormattedElementDecoder(state, static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u);
	}
	if (outline_live_format) {
		EmitLiveFormatHelpers(ctx, live_format_counts);
	}
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto components = IR::BufferComponentCount(inst.GetOpcode());
			if (components == 0u || inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = ctx.Memory(inst);
			if (memory.kind != IR::ResourceKind::IndirectBuffer ||
			    !memory.SupportsIndirectBufferLoad(inst.GetOpcode())) continue;
			auto [entry, inserted] = state.indirect_buffer_load_functions.try_emplace(
			    std::array {memory.data_bits, components, uint32_t(memory.coherent),
			                uint32_t(memory.formatted)}, 0u);
			if (!inserted) continue;
			if (memory.formatted && state.indirect_format_function == 0u) {
				DefineIndirectBufferFormats(ctx);
			}
			const auto function = entry->second = state.builder.AllocateId();
			const auto type = TypeU32(state);
			const auto result_type = TypeU32Composite(state, components);
			const auto signature = state.builder.Type(
			    spv::OpTypeFunction, result_type, type, type, type, type, type, type, type, type,
			    TypeBool(state));
			const auto name = "load_indirect_buffer_" + std::to_string(memory.data_bits) + "x" +
			                  std::to_string(components) + (memory.coherent ? "_coherent" : "") +
			                  (memory.formatted ? "_formatted" : "");
			state.builder.AddName(function, name.c_str());
			state.builder.AddFunction(spv::OpFunction, result_type, function,
			                          SharedHelperControl(state), signature);
			std::array<uint32_t, 8> args;
			for (auto& arg: args) {
				arg = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFunctionParameter, type, arg);
			}
			const auto active = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionParameter, TypeBool(state), active);
			EmitLabel(state, state.builder.AllocateId());
			args[3] = Select(state, type, active, args[3],
			                 Binary(state, spv::OpBitwiseAnd, type, args[3], ConstantU32(state, ~(0x7fu << 12))));
			const auto buffer = PrepareIndirectBuffer(state, args, memory.formatted);
			const auto result = memory.formatted ? LoadIndirectFormatted(ctx, buffer, args, components)
			    : LoadIndirectBuffer(ctx, buffer, memory.data_bits, components, memory.coherent);
			std::array<uint32_t, 4> values {};
			for (uint32_t component = 0; component < components; component++) {
				values[component] = Select(state, type, active,
				                           components == 1u ? result : ExtractU32(state, result, component),
				                           ConstantU32(state, 0));
			}
			state.builder.AddFunction(spv::OpReturnValue, ConstructU32Composite(state, components, values));
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}
}

void AddDeferredCount(EmitterState& state, uint32_t counter, uint32_t count);

void EmitLoopGuardMark(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.fault_buffer_variable == 0 || (ctx.other_half != nullptr && ctx.half != 0)) return;
	const auto one   = ConstantU32(state, 1);
	const auto zero  = ConstantU32(state, 0);
	auto       left  = ctx.Arg(inst, 0);
	auto       lanes = Select(state, TypeU32(state), left, one, zero);
	if (ctx.other_half != nullptr) {
		const auto other = ctx.other_half->Arg(inst, 0);
		lanes = Binary(state, spv::OpIAdd, TypeU32(state), lanes, Select(state, TypeU32(state), other, one, zero));
		left  = Binary(state, spv::OpLogicalOr, TypeBool(state), left, other);
	}
	if (state.deferred_loop_guards != 0u) {
		AddDeferredCount(state, state.deferred_loop_guards, lanes);
		return;
	}
	EmitIfCondition(state, left, [&] {
		EmitRayMarkCount(state, BufferCache::HACK_MARK_COUNTS + static_cast<uint32_t>(HackMark::LoopGuard), lanes);
	});
}

uint32_t RayStatsEnabled(EmitterState& state) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.fault_buffer_variable, ConstantU32(state, 0),
	                          ConstantU32(state, BufferCache::RT_STATS_OFFSET / sizeof(uint32_t)));
	const auto enabled = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), enabled, pointer);
	return Binary(state, spv::OpINotEqual, TypeBool(state), enabled, ConstantU32(state, 0));
}

void EmitGuestRayCount(EmitterState& state, uint32_t count) {
	EmitIfCondition(state, RayStatsEnabled(state), [&] {
		EmitRayMarkCount(state, BufferCache::HACK_MARK_GUEST_RAYS, count);
	});
}

void EmitRayMarkCount(EmitterState& state, uint32_t counter, uint32_t count) {
	EXIT_IF(state.fault_buffer_variable == 0 || counter < BufferCache::HACK_MARK_COUNTS ||
	        counter >= BufferCache::HACK_MARK_DWORDS);
	const auto hash  = state.program.shader_hash;
	const auto first = BufferCache::HACK_MARKS_OFFSET / sizeof(uint32_t) +
	                   uint64_t {BufferCache::HackMarkEntry(hash)} * BufferCache::HACK_MARK_DWORDS;
	const auto low   = static_cast<uint32_t>(hash);
	const auto high  = static_cast<uint32_t>(hash >> 32u);
	const std::array<std::pair<uint32_t, uint32_t>, 5> updates {{
	    {0, ConstantU32(state, low)},
	    {1, ConstantU32(state, high)},
	    {2, ConstantU32(state, ~low)},
	    {3, ConstantU32(state, ~high)},
	    {counter, count},
	}};
	const auto pointer_type = TypeStorageBufferElementPointer(state);
	const auto scope        = ConstantU32(state, spv::ScopeDevice);
	const auto relaxed      = ConstantU32(state, spv::MemorySemanticsMaskNone);
	for (const auto& [dword, value]: updates) {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, pointer_type, pointer, state.fault_buffer_variable,
		                          ConstantU32(state, 0), ConstantU32(state, static_cast<uint32_t>(first + dword)));
		state.builder.AddFunction(dword < BufferCache::HACK_MARK_COUNTS ? spv::OpAtomicOr : spv::OpAtomicIAdd,
		                          TypeU32(state), state.builder.AllocateId(), pointer, scope, relaxed, value);
	}
}

namespace {

constexpr std::array<uint32_t, 4> MirrorMetadataOffsets {0, 8, 16, static_cast<uint32_t>(BufferCache::HOST_TABLE_OFFSET)};

uint32_t LoadFaultMetadata64(EmitterState& state, uint32_t offset) {
	const auto load = [&](uint32_t index) {
		const auto pointer = FaultElementPointer(state, ConstantU32(state, index));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
		return value;
	};
	return PackU64(state, load(offset / 4), load(offset / 4 + 1));
}

uint32_t LoadPhysicalU64(EmitterState& state, uint32_t address) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpConvertUToPtr,
	                          TypePointer(state, spv::StorageClassPhysicalStorageBuffer, TypeU64(state)), pointer, address);
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU64(state), value, pointer, spv::MemoryAccessAlignedMask,
	                          static_cast<uint32_t>(sizeof(uint64_t)));
	return value;
}

}

void DeclareMirrorMetadata(EmitterState& state) {
	if (state.fault_buffer_variable == 0) return;
	if (state.program.stage == ShaderType::Compute) {
		const auto counter = TypePointer(state, spv::StorageClassPrivate, TypeU32(state));
		if (state.program.info.uses_dma) {
			state.deferred_host_accesses = state.builder.DefineGlobalVariable(counter, spv::StorageClassPrivate);
		}
		if (state.program.loop_guards != 0u) {
			state.deferred_loop_guards = state.builder.DefineGlobalVariable(counter, spv::StorageClassPrivate);
		}
	}
	if (!state.program.info.uses_dma) return;
	for (size_t i = 0; i < MirrorMetadataOffsets.size(); i++) {
		state.mirror_metadata[i] = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, TypeU64(state)), spv::StorageClassPrivate);
	}
}

void StoreMirrorMetadata(EmitterState& state) {
	for (const auto counter: {state.deferred_host_accesses, state.deferred_loop_guards}) {
		if (counter != 0u) state.builder.AddFunction(spv::OpStore, counter, ConstantU32(state, 0));
	}
	for (size_t i = 0; i < MirrorMetadataOffsets.size(); i++) {
		if (state.mirror_metadata[i] == 0) continue;
		state.builder.AddFunction(spv::OpStore, state.mirror_metadata[i],
		                          LoadFaultMetadata64(state, MirrorMetadataOffsets[i]));
	}
}

void AddDeferredCount(EmitterState& state, uint32_t counter, uint32_t count) {
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, counter);
	state.builder.AddFunction(spv::OpStore, counter, Binary(state, spv::OpIAdd, TypeU32(state), value, count));
}

void CountHostAccess(EmitterState& state, uint32_t count) {
	if (state.deferred_host_accesses != 0u) {
		AddDeferredCount(state, state.deferred_host_accesses, count);
		return;
	}
	state.builder.AddFunction(spv::OpAtomicIAdd, TypeU32(state), state.builder.AllocateId(),
	                          FaultElementPointer(state, ConstantU32(state, BufferCache::HOST_ACCESS_OFFSET / 4)),
	                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, spv::MemorySemanticsMaskNone), count);
}

void FlushDeferredCounts(EmitterState& state) {
	const auto pending = [&](uint32_t counter, auto&& flush) {
		if (counter == 0u) return;
		const auto count = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), count, counter);
		EmitIfCondition(state, Binary(state, spv::OpINotEqual, TypeBool(state), count, ConstantU32(state, 0)),
		                [&] { flush(count); });
		state.builder.AddFunction(spv::OpStore, counter, ConstantU32(state, 0));
	};
	pending(state.deferred_loop_guards, [&](uint32_t count) {
		EmitRayMarkCount(state, BufferCache::HACK_MARK_COUNTS + static_cast<uint32_t>(HackMark::LoopGuard), count);
	});
	pending(state.deferred_host_accesses, [&](uint32_t count) {
		state.builder.AddFunction(spv::OpAtomicIAdd, TypeU32(state), state.builder.AllocateId(),
		                          FaultElementPointer(state, ConstantU32(state, BufferCache::HOST_ACCESS_OFFSET / 4)),
		                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, spv::MemorySemanticsMaskNone), count);
	});
}

uint32_t LoadMirrorMetadata64(EmitterState& state, uint32_t offset) {
	for (size_t i = 0; i < MirrorMetadataOffsets.size(); i++) {
		if (MirrorMetadataOffsets[i] != offset || state.mirror_metadata[i] == 0) continue;
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU64(state), value, state.mirror_metadata[i]);
		return value;
	}
	return LoadFaultMetadata64(state, offset);
}

uint32_t EmitGuestHostAddress(EmitterState& state, uint32_t offset, uint32_t size, uint32_t extent, bool in_page) {
	using View = GuestHostView;
	const auto u64 = TypeU64(state), boolean = TypeBool(state);
	const auto zero = ConstantU64(state, 0);
	const auto load = [&](uint32_t pointer) { return LoadPhysicalU64(state, pointer); };
	const auto nonzero = [&](uint32_t value) { return Binary(state, spv::OpINotEqual, boolean, value, zero); };
	const auto slot = [&](uint32_t table, uint32_t index) {
		return Binary(state, spv::OpIAdd, u64, table,
		              Binary(state, spv::OpShiftLeftLogical, u64, index, ConstantU32(state, 3)));
	};
	const auto table = LoadMirrorMetadata64(state, BufferCache::HOST_TABLE_OFFSET);
	const auto entry_of = [&](uint32_t at, uint32_t wanted) {
		const auto present = wanted == ConstantBool(state, true) ? nonzero(table) : AndCondition(state, wanted, nonzero(table));
		const auto chunk = EmitValueOrDefaultIfCondition(state, present, u64, zero, [&] {
			return load(slot(table, Binary(state, spv::OpShiftRightLogical, u64, at, ConstantU32(state, View::ChunkBits))));
		});
		const auto page = Binary(state, spv::OpBitwiseAnd, u64,
		                         Binary(state, spv::OpShiftRightLogical, u64, at, ConstantU32(state, View::PageBits)),
		                         ConstantU64(state, View::EntriesPerChunk - 1));
		return EmitValueOrDefaultIfCondition(state, nonzero(chunk), u64, zero, [&] { return load(slot(chunk, page)); });
	};
	const auto entry = entry_of(offset, ConstantBool(state, true));
	const auto inside = Binary(state, spv::OpBitwiseAnd, u64, offset, ConstantU64(state, View::PageSize - 1));
	if (in_page) {
		return Select(state, u64, nonzero(entry), Binary(state, spv::OpIAdd, u64, entry, inside), zero);
	}
	const auto crosses = Binary(state, spv::OpUGreaterThan, boolean,
	                            Binary(state, spv::OpIAdd, u64, inside, Unary(state, spv::OpUConvert, u64, extent)),
	                            ConstantU64(state, View::PageSize));
	const auto after = Binary(state, spv::OpIAdd, u64, Binary(state, spv::OpISub, u64, offset, inside), ConstantU64(state, View::PageSize));
	const auto next = entry_of(after, AndCondition(state, AndCondition(state, nonzero(entry), crosses),
	                                               Binary(state, spv::OpULessThan, boolean, after, size)));
	const auto follows = Binary(state, spv::OpIEqual, boolean, next,
	                            Binary(state, spv::OpIAdd, u64, entry, ConstantU64(state, View::PageSize)));
	const auto usable = AndCondition(state, nonzero(entry),
	                                 Binary(state, spv::OpLogicalOr, boolean, Unary(state, spv::OpLogicalNot, boolean, crosses), follows));
	return Select(state, u64, usable, Binary(state, spv::OpIAdd, u64, entry, inside), zero);
}

uint32_t EmitGuestPageAddress(EmitterState& state, uint32_t offset) {
	using View = GuestHostView;
	const auto u64 = TypeU64(state), boolean = TypeBool(state);
	const auto zero = ConstantU64(state, 0);
	const auto slot = [&](uint32_t table, uint32_t index) {
		return Binary(state, spv::OpIAdd, u64, table, Binary(state, spv::OpShiftLeftLogical, u64, index, ConstantU32(state, 3)));
	};
	const auto table = LoadMirrorMetadata64(state, BufferCache::HOST_TABLE_OFFSET);
	const auto chunk = LoadPhysicalU64(state,
	                                   slot(table, Binary(state, spv::OpShiftRightLogical, u64, offset, ConstantU32(state, View::ChunkBits))));
	const auto present = Binary(state, spv::OpINotEqual, boolean, chunk, zero);
	const auto page = Binary(state, spv::OpBitwiseAnd, u64,
	                         Binary(state, spv::OpShiftRightLogical, u64, offset, ConstantU32(state, View::PageBits)),
	                         ConstantU64(state, View::EntriesPerChunk - 1));
	const auto entry = LoadPhysicalU64(state, Select(state, u64, present, slot(chunk, page), table));
	return Select(state, u64, AndCondition(state, present, Binary(state, spv::OpINotEqual, boolean, entry, zero)),
	              Binary(state, spv::OpIAdd, u64, entry,
	                     Binary(state, spv::OpBitwiseAnd, u64, offset, ConstantU64(state, View::PageSize - 1))),
	              zero);
}

uint32_t EmitMirrorDwordAddress(EmitterState& state, uint32_t address, uint32_t active) {
	using LibKernel::Memory::kExtendedMemoryBase;
	using LibKernel::Memory::kExtendedMemorySize;
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	const auto zero = ConstantU64(state, 0);
	const auto extended = Binary(state, spv::OpUGreaterThanEqual, boolean, address, ConstantU64(state, kExtendedMemoryBase));
	const auto packed = Select(state, u64, extended,
	                           Binary(state, spv::OpISub, u64, address, ConstantU64(state, kExtendedMemoryBase - LOWER_ADDRESS_SIZE)),
	                           address);
	const auto limit = Select(state, u64, extended, ConstantU64(state, LOWER_ADDRESS_SIZE + kExtendedMemorySize),
	                          ConstantU64(state, LOWER_ADDRESS_SIZE));
	const auto representable = Binary(state, spv::OpULessThan, boolean, packed, limit);
	const auto valid = active == ConstantBool(state, true) ? representable : AndCondition(state, active, representable);
	const auto block = Unary(state, spv::OpUConvert, u32,
	                         Binary(state, spv::OpShiftRightLogical, u64, Select(state, u64, valid, packed, zero),
	                                ConstantU32(state, BufferCache::MIRROR_BLOCK_BITS)));
	const auto entry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, entry, FaultElementPointer(state, Binary(state, spv::OpIAdd, u32,
	    ConstantU32(state, BufferCache::RESIDENCY_OFFSET / 4), Binary(state, spv::OpShiftRightLogical, u32, block, ConstantU32(state, 4)))));
	const auto resident = Binary(state, spv::OpINotEqual, boolean,
	    Binary(state, spv::OpBitwiseAnd, u32, entry, Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1),
	        Binary(state, spv::OpBitwiseAnd, u32, block, ConstantU32(state, BufferCache::RESIDENCY_BLOCKS - 1)))),
	    ConstantU32(state, 0));
	const auto ready = AndCondition(state, valid, resident);
	const auto index = Binary(state, spv::OpShiftRightLogical, u32, block, ConstantU32(state, 5));
	const auto bit = Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1),
	                        Binary(state, spv::OpBitwiseAnd, u32, block, ConstantU32(state, 31)));
	const auto scope   = ConstantU32(state, spv::ScopeDevice);
	const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
	const auto missed  = AndCondition(state, valid, Unary(state, spv::OpLogicalNot, boolean, resident));
	const auto offset  = Binary(state, spv::OpISub, u64, address, LoadMirrorMetadata64(state, 8));
	const auto inside  = Binary(state, spv::OpULessThan, boolean, offset, LoadMirrorMetadata64(state, 16));
	const auto faulted = AndCondition(state, missed, inside);
	const auto bitmap  = Select(state, u32, ready, ConstantU32(state, BufferCache::USE_BITMAP_OFFSET / 4),
	                            ConstantU32(state, BufferCache::FAULT_BITMAP_OFFSET / 4));
	const auto target  = FaultElementPointer(state, Binary(state, spv::OpIAdd, u32, bitmap, index));
	const auto seen    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, seen, target);
	const auto missing =
	    Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, seen, bit), ConstantU32(state, 0));
	const auto should_mark = Select(state, boolean, ready, missing, AndCondition(state, faulted, missing));
	EmitIfCondition(state, should_mark, [&] {
		state.builder.AddFunction(spv::OpAtomicOr, u32, state.builder.AllocateId(), target, scope, relaxed, bit);
	});
	const auto guest_page = EmitValueOrDefaultIfCondition(state, faulted, u64, zero, [&] {
		const auto guest = EmitGuestPageAddress(state, offset);
		CountHostAccess(state, Select(state, u32, Binary(state, spv::OpINotEqual, boolean, guest, zero),
		                              ConstantU32(state, 1), ConstantU32(state, 0)));
		return guest;
	});
	const auto translated = Binary(state, spv::OpBitwiseOr, u64,
	    Binary(state, spv::OpShiftLeftLogical, u64,
	           Unary(state, spv::OpUConvert, u64, Binary(state, spv::OpShiftRightLogical, u32, entry, ConstantU32(state, BufferCache::RESIDENCY_BLOCKS))),
	           ConstantU32(state, GuestMirror::WindowBits)),
	    Binary(state, spv::OpBitwiseAnd, u64, address, ConstantU64(state, GuestMirror::WindowSize - 1)));
	return Select(state, u64, ready, Binary(state, spv::OpIAdd, u64, LoadMirrorMetadata64(state, 0), translated), guest_page);
}

uint32_t EmitMirrorDeviceAddress(EmitterState& state, uint32_t address, uint32_t active, uint32_t extent, bool in_page) {
	if (in_page && extent == ConstantU32(state, sizeof(uint32_t))) return EmitMirrorDwordAddress(state, address, active);
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	const auto mirror_base = LoadMirrorMetadata64(state, 0);
	const auto guest_base = LoadMirrorMetadata64(state, 8);
	const auto size = LoadMirrorMetadata64(state, 16);
	const auto offset = Binary(state, spv::OpISub, u64, address, guest_base);
	const auto valid = AndCondition(state, active, BdaAddressRepresentable(state, address));
	const auto zero = ConstantU64(state, 0);
	const auto span = Unary(state, spv::OpUConvert, u64, extent);
	const auto last_byte = Binary(state, spv::OpIAdd, u64, offset,
	                              Binary(state, spv::OpISub, u64, span, ConstantU64(state, 1)));
	const auto last_address = Binary(state, spv::OpIAdd, u64, guest_base, last_byte);
	const auto end_valid = in_page ? valid : AndCondition(state, valid, BdaAddressRepresentable(state, last_address));
	const auto inside = AndCondition(state, end_valid, AndCondition(state,
	    Binary(state, spv::OpULessThan, boolean, offset, size),
	    Binary(state, spv::OpULessThan, boolean, last_byte, size)));
	const auto block = BdaPageIndex(state, Select(state, u64, inside, address, zero), BufferCache::MIRROR_BLOCK_BITS);
	const auto record = [&](uint32_t page) {
		const auto index = Binary(state, spv::OpShiftRightLogical, u32, page, ConstantU32(state, 4));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, value, FaultElementPointer(state, Binary(state, spv::OpIAdd, u32,
		    ConstantU32(state, BufferCache::RESIDENCY_OFFSET / 4), index)));
		return value;
	};
	const auto resident = [&](uint32_t entry, uint32_t page) {
		const auto bit = Binary(state, spv::OpBitwiseAnd, u32, page, ConstantU32(state, BufferCache::RESIDENCY_BLOCKS - 1));
		const auto mask = Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1), bit);
		return Binary(state, spv::OpINotEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, entry, mask), ConstantU32(state, 0));
	};
	const auto translate = [&](uint32_t entry, uint32_t at) {
		const auto slot = Binary(state, spv::OpShiftRightLogical, u32, entry, ConstantU32(state, BufferCache::RESIDENCY_BLOCKS));
		return Binary(state, spv::OpBitwiseOr, u64,
		    Binary(state, spv::OpShiftLeftLogical, u64, Unary(state, spv::OpUConvert, u64, slot), ConstantU32(state, GuestMirror::WindowBits)),
		    Binary(state, spv::OpBitwiseAnd, u64, at, ConstantU64(state, GuestMirror::WindowSize - 1)));
	};
	const auto entry = record(block);
	const auto translated = translate(entry, offset);
	const auto index = Binary(state, spv::OpShiftRightLogical, u32, block, ConstantU32(state, 5));
	const auto bit = Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1),
	                        Binary(state, spv::OpBitwiseAnd, u32, block, ConstantU32(state, 31)));
	const auto word = [&](uint64_t bitmap) {
		return FaultElementPointer(state, Binary(state, spv::OpIAdd, u32, ConstantU32(state, bitmap / 4), index));
	};
	const auto mark_unchecked = [&](uint32_t pointer) {
		state.builder.AddFunction(spv::OpAtomicOr, u32, state.builder.AllocateId(), pointer,
		                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, spv::MemorySemanticsMaskNone),
		                          bit);
	};
	const auto mark = [&](uint32_t pointer) {
		const auto seen = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, seen, pointer);
		const auto missing = Binary(state, spv::OpIEqual, boolean,
		                            Binary(state, spv::OpBitwiseAnd, u32, seen, bit), ConstantU32(state, 0));
		EmitIfCondition(state, missing, [&] { mark_unchecked(pointer); });
	};
	const auto first_ready = AndCondition(state, inside, resident(entry, block));
	auto ready = first_ready;
	auto has_resident = first_ready;
	if (!in_page) {
		const auto crosses = Binary(state, spv::OpINotEqual, boolean,
		    Binary(state, spv::OpShiftRightLogical, u64, offset, ConstantU32(state, BufferCache::MIRROR_BLOCK_BITS)),
		    Binary(state, spv::OpShiftRightLogical, u64, last_byte, ConstantU32(state, BufferCache::MIRROR_BLOCK_BITS)));
		const auto tail = EmitValueOrDefaultIfCondition(state, AndCondition(state, inside, crosses), u32, ConstantU32(state, 0), [&] {
			const auto last_block = BdaPageIndex(state, last_address, BufferCache::MIRROR_BLOCK_BITS);
			const auto last_entry = record(last_block);
			const auto last_translated = translate(last_entry, last_byte);
			const auto contiguous = Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpISub, u64, last_translated, translated),
			                               Binary(state, spv::OpISub, u64, last_byte, offset));
			const auto last_ready = resident(last_entry, last_block);
			EmitIfCondition(state, AndCondition(state, last_ready, Unary(state, spv::OpLogicalNot, boolean, first_ready)),
			                [&] { mark(word(BufferCache::FAULT_BITMAP_OFFSET)); });
			EmitIfCondition(state, Unary(state, spv::OpLogicalNot, boolean, last_ready),
			                [&] { RecordBdaPageBit(state, last_block, BufferCache::FAULT_BITMAP_OFFSET); });
			EmitIfCondition(state, AndCondition(state, first_ready, AndCondition(state, contiguous, last_ready)),
			                [&] { RecordBdaPageBit(state, last_block, BufferCache::USE_BITMAP_OFFSET); });
			return Select(state, u32, last_ready, Select(state, u32, contiguous, ConstantU32(state, 2), ConstantU32(state, 1)), ConstantU32(state, 0));
		});
		ready = AndCondition(state, ready, Binary(state, spv::OpLogicalOr, boolean,
		    Unary(state, spv::OpLogicalNot, boolean, crosses), Binary(state, spv::OpIEqual, boolean, tail, ConstantU32(state, 2))));
		has_resident = Binary(state, spv::OpLogicalOr, boolean, first_ready, Binary(state, spv::OpINotEqual, boolean, tail, ConstantU32(state, 0)));
	}
	const auto use = word(BufferCache::USE_BITMAP_OFFSET);
	const auto used = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, used, use);
	const auto unused = Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, used, bit), ConstantU32(state, 0));
	EmitIfCondition(state, AndCondition(state, ready, unused), [&] { mark_unchecked(use); });
	const auto missed = AndCondition(state, inside, Unary(state, spv::OpLogicalNot, boolean, has_resident));
	const auto guest_page = EmitValueOrDefaultIfCondition(state, missed, u64, ConstantU64(state, 0), [&] {
		mark(word(BufferCache::FAULT_BITMAP_OFFSET));
		const auto guest = EmitGuestHostAddress(state, offset, size, extent, in_page);
		if (state.deferred_host_accesses != 0u) {
			CountHostAccess(state, Select(state, u32, Binary(state, spv::OpINotEqual, boolean, guest, ConstantU64(state, 0)),
			                              ConstantU32(state, 1), ConstantU32(state, 0)));
		} else {
			EmitIfCondition(state, Binary(state, spv::OpINotEqual, boolean, guest, ConstantU64(state, 0)),
			                [&] { CountHostAccess(state, ConstantU32(state, 1)); });
		}
		return guest;
	});
	return Select(state, u64, ready, Binary(state, spv::OpIAdd, u64, mirror_base, translated), guest_page);
}

void DefineGetBdaPointerMasked(EmitterState& state) {
	if (state.bda_masked_function == 0u) return;
	const auto type          = TypeU64(state);
	const auto function_type = state.builder.Type(spv::OpTypeFunction, type, type, TypeBool(state), TypeU32(state));
	const auto address        = state.builder.AllocateId();
	const auto active         = state.builder.AllocateId();
	const auto extent         = state.builder.AllocateId();
	state.builder.AddName(state.bda_masked_function, "get_bda_pointer_masked");
	state.builder.AddFunction(spv::OpFunction, type, state.bda_masked_function, SharedHelperControl(state),
	                          function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, address);
	state.builder.AddFunction(spv::OpFunctionParameter, TypeBool(state), active);
	state.builder.AddFunction(spv::OpFunctionParameter, TypeU32(state), extent);
	EmitLabel(state, state.builder.AllocateId());
	state.builder.AddFunction(spv::OpReturnValue, EmitMirrorDeviceAddress(state, address, active, extent));
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineBdaDwordPointers(EmitterState& state) {
	if (state.bda_dword_function == 0u && state.bda_dword_masked_function == 0u) return;
	const auto u64 = TypeU64(state), boolean = TypeBool(state);
	const auto define = [&](uint32_t function, bool masked) {
		if (function == 0u) return;
		const auto function_type = masked ? state.builder.Type(spv::OpTypeFunction, u64, u64, boolean)
		                                  : state.builder.Type(spv::OpTypeFunction, u64, u64);
		state.builder.AddName(function, masked ? "get_bda_pointer_dword_masked" : "get_bda_pointer_dword");
		state.builder.AddFunction(spv::OpFunction, u64, function, SharedHelperControl(state), function_type);
		const auto address = state.builder.AllocateId();
		const auto active  = masked ? state.builder.AllocateId() : ConstantBool(state, true);
		state.builder.AddFunction(spv::OpFunctionParameter, u64, address);
		if (masked) state.builder.AddFunction(spv::OpFunctionParameter, boolean, active);
		EmitLabel(state, state.builder.AllocateId());
		state.builder.AddFunction(spv::OpReturnValue, EmitMirrorDeviceAddress(state, address, active,
		                                                                      ConstantU32(state, sizeof(uint32_t)), true));
		state.builder.AddFunction(spv::OpFunctionEnd);
	};
	define(state.bda_dword_function, false);
	define(state.bda_dword_masked_function, true);
}

static void DefineGetBdaPointer(EmitterState& state) {
	if (state.bda_pointer_function == 0u) return;
	const auto type            = TypeU64(state);
	const auto function_type   = state.builder.Type(spv::OpTypeFunction, type, type, TypeU32(state));
	const auto address         = state.builder.AllocateId();
	const auto extent          = state.builder.AllocateId();
	const auto entry_label     = state.builder.AllocateId();
	state.builder.AddName(state.bda_pointer_function, "get_bda_pointer");
	state.builder.AddFunction(spv::OpFunction, type, state.bda_pointer_function,
	                          SharedHelperControl(state), function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, address);
	state.builder.AddFunction(spv::OpFunctionParameter, TypeU32(state), extent);
	EmitLabel(state, entry_label);
	state.builder.AddFunction(spv::OpReturnValue, EmitMirrorDeviceAddress(state, address, ConstantBool(state, true), extent));
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineBdaLoads(EmitterState& state) {
	state.current_block = nullptr;
	DefineGetBdaPointer(state);
	DefineGetBdaPointerMasked(state);
	DefineBdaDwordPointers(state);
	if (state.bda_load_functions.empty()) return;
	const auto u32 = TypeU32(state), u64 = TypeU64(state), boolean = TypeBool(state);
	for (const auto& [key, function]: state.bda_load_functions) {
		const auto [coherent, guarded] = key;
		{
			const auto function_type = guarded != 0u
			    ? state.builder.Type(spv::OpTypeFunction, u32, boolean, u64)
			    : state.builder.Type(spv::OpTypeFunction, u32, u64);
			const auto name = std::string("bda_load_u32") + (coherent != 0u ? "_coherent" : "") +
			                  (guarded != 0u ? "_g" : "");
			state.builder.AddName(function, name.c_str());
			state.builder.AddFunction(spv::OpFunction, u32, function, SharedHelperControl(state),
			                          function_type);
			const auto condition = guarded != 0u ? state.builder.AllocateId() : 0u;
			const auto address   = state.builder.AllocateId();
			if (guarded != 0u) state.builder.AddFunction(spv::OpFunctionParameter, boolean, condition);
			state.builder.AddFunction(spv::OpFunctionParameter, u64, address);
			EmitLabel(state, state.builder.AllocateId());
			const auto missing = MissingBdaDword(state);
			const auto host    = EmitMirrorDeviceAddress(state, address, guarded != 0u ? condition : ConstantBool(state, true),
			                                             ConstantU32(state, sizeof(uint32_t)), true);
			auto result = LoadPresentBdaDword(state, host, coherent != 0u, missing);
			if (guarded != 0u && missing != ConstantU32(state, 0)) {
				result = Select(state, u32, condition, result, ConstantU32(state, 0));
			}
			state.builder.AddFunction(spv::OpReturnValue, result);
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}
}

uint32_t GetBdaPointerMasked(EmitterState& state, uint32_t address, uint32_t active, uint32_t extent) {
	const auto result = state.builder.AllocateId();
	if (extent == sizeof(uint32_t)) {
		if (state.bda_dword_masked_function == 0u) state.bda_dword_masked_function = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result, state.bda_dword_masked_function, address,
		                          active);
		return result;
	}
	if (state.bda_masked_function == 0u) state.bda_masked_function = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result, state.bda_masked_function, address,
	                          active, ConstantU32(state, extent));
	return result;
}

uint32_t EmitGuestDwordLoad(ValueEmitContext& ctx, uint32_t address) {
	return LoadBdaDword(ctx, Binary(ctx.state, spv::OpBitwiseAnd, TypeU64(ctx.state), address,
	                                ConstantU64(ctx.state, ~uint64_t {3})));
}

GuestObject EmitGuestObject(ValueEmitContext& ctx, uint32_t address, uint32_t size) {
	auto&      state  = ctx.state;
	const auto wide   = TypeU64(state);
	const auto inside = Binary(
	    state, spv::OpULessThanEqual, TypeBool(state),
	    Binary(state, spv::OpIAdd, wide,
	           Binary(state, spv::OpBitwiseAnd, wide, address, ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1)),
	           ConstantU64(state, size)),
	    ConstantU64(state, BufferCache::CACHING_PAGESIZE));
	const auto host = EmitValueOrDefaultIfCondition(state, inside, wide, ConstantU64(state, 0),
	                                                [&]() { return GetBdaPointer(state, address, size); });
	return {address, host, inside};
}

uint32_t EmitGuestObjectDword(ValueEmitContext& ctx, const GuestObject& object, uint32_t offset) {
	return EmitGuestObjectDwordAt(ctx, object, ConstantU32(ctx.state, offset & ~3u));
}

uint32_t EmitGuestObjectDwordAt(ValueEmitContext& ctx, const GuestObject& object, uint32_t offset_id) {
	auto&      state = ctx.state;
	const auto wide  = TypeU64(state);
	const auto offset64 = Unary(state, spv::OpUConvert, wide, offset_id);
	const auto fast  = EmitValueOrZeroIfCondition(
	    state,
	    AndCondition(state, object.inside,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), object.host, ConstantU64(state, 0))),
	    [&]() {
		    const auto pointer = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
		                              Binary(state, spv::OpIAdd, wide, object.host, offset64));
		    const auto value = state.builder.AllocateId();
		    state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer, spv::MemoryAccessAlignedMask,
		                              uint32_t {sizeof(uint32_t)});
		    return value;
	    });
	const auto slow = EmitValueOrZeroIfCondition(state, Unary(state, spv::OpLogicalNot, TypeBool(state), object.inside), [&]() {
		return EmitGuestDwordLoad(ctx, Binary(state, spv::OpIAdd, wide, object.address, offset64));
	});
	return Select(state, TypeU32(state), object.inside, fast, slow);
}

void EmitScalarBufferObject(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp, uint32_t offset,
                            uint32_t size, ScalarBufferObject& object) {
	auto&      state  = ctx.state;
	const auto wide   = TypeU64(state);
	const auto stride = EmitBitFieldUExtract(state, vsharp[1], ConstantU32(state, 16), ConstantU32(state, 14));
	object.size = Binary(state, spv::OpIMul, wide,
	                     Unary(state, spv::OpUConvert, wide, EmitUMax32(state, stride, ConstantU32(state, 1))),
	                     Unary(state, spv::OpUConvert, wide, vsharp[2]));
	object.offset = Unary(state, spv::OpUConvert, wide,
	                      Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u)));
	const auto base = PackU64(
	    state, Binary(state, spv::OpBitwiseAnd, TypeU32(state), vsharp[0], ConstantU32(state, ~3u)),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), vsharp[1], ConstantU32(state, 0xffffu)));
	object.object = EmitGuestObject(ctx, Binary(state, spv::OpIAdd, wide, base, object.offset), size);
}

uint32_t EmitScalarBufferObjectDword(ValueEmitContext& ctx, const ScalarBufferObject& object, uint32_t offset) {
	auto&      state = ctx.state;
	const auto wide  = TypeU64(state);
	const auto end   = Binary(state, spv::OpIAdd, wide, object.offset, ConstantU64(state, offset + sizeof(uint32_t)));
	return EmitValueOrZeroIfCondition(state, Binary(state, spv::OpULessThanEqual, TypeBool(state), end, object.size),
	                                  [&]() { return EmitGuestObjectDword(ctx, object.object, offset); });
}

uint32_t EmitScalarBufferDwordLoad(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                   uint32_t offset) {
	auto&      state  = ctx.state;
	const auto wide   = TypeU64(state);
	const auto stride = EmitBitFieldUExtract(state, vsharp[1], ConstantU32(state, 16), ConstantU32(state, 14));
	const auto size   = Binary(state, spv::OpIMul, wide,
	                           Unary(state, spv::OpUConvert, wide, EmitUMax32(state, stride, ConstantU32(state, 1))),
	                           Unary(state, spv::OpUConvert, wide, vsharp[2]));
	const auto byte   = Unary(state, spv::OpUConvert, wide,
	                          Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u)));
	const auto end    = Binary(state, spv::OpIAdd, wide, byte, ConstantU64(state, sizeof(uint32_t)));
	const auto dword_address = [&]() {
		const auto base = PackU64(
		    state, Binary(state, spv::OpBitwiseAnd, TypeU32(state), vsharp[0], ConstantU32(state, ~3u)),
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), vsharp[1], ConstantU32(state, 0xffffu)));
		return Binary(state, spv::OpIAdd, wide, base, byte);
	};
	return LoadBdaDwordIf(ctx, Binary(state, spv::OpULessThanEqual, TypeBool(state), end, size),
	                      dword_address());
}

uint32_t EmitFormattedBufferLoadX(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                  uint32_t index) {
	auto&      state = ctx.state;
	const auto zero  = ConstantU32(state, 0);
	const std::array<uint32_t, 8> args {vsharp[0], vsharp[1], vsharp[2], vsharp[3], index, zero, zero,
	                                    BufferLane(state)};
	return LoadIndirectFormatted(ctx, PrepareIndirectBuffer(state, args, true), args, 1u);
}

std::array<uint32_t, 3> EmitTriangleIndices(ValueEmitContext& ctx, const std::array<uint32_t, 4>& vsharp,
                                            uint32_t first) {
	auto&      state = ctx.state;
	const auto u = TypeU32(state), b = TypeBool(state), wide = TypeU64(state);
	const auto vector = TypeU32Vector(state, 3);
	const auto field = [&](uint32_t word, uint32_t offset, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, offset), ConstantU32(state, count));
	};
	const auto equal = [&](uint32_t value, uint32_t constant) {
		return Binary(state, spv::OpIEqual, b, value, ConstantU32(state, constant));
	};
	const auto format = field(vsharp[3], 12, 7);
	const auto stride = field(vsharp[1], 16, 14);
	const auto narrow = AndCondition(state, equal(format, static_cast<uint32_t>(Prospero::BufferFormat::k16UInt)),
	                                 equal(stride, 2));
	const auto dwords = AndCondition(state, equal(format, static_cast<uint32_t>(Prospero::BufferFormat::k32UInt)),
	                                 equal(stride, 4));
	const auto plain = AndCondition(
	    state,
	    AndCondition(state, AndCondition(state, equal(field(vsharp[1], 31, 1), 0), equal(field(vsharp[3], 23, 1), 0)),
	                 equal(field(vsharp[3], 28, 2), 0)),
	    equal(field(vsharp[3], 0, 3), 4));
	const auto fast = AndCondition(state, plain, Binary(state, spv::OpLogicalOr, b, narrow, dwords));
	const auto zero = ConstantU32CompositeZero(state, 3);
	const auto compose = [&](const std::array<uint32_t, 3>& values) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, vector, result, values[0], values[1], values[2]);
		return result;
	};
	const auto fast_values = EmitValueOrDefaultIfCondition(state, fast, vector, zero, [&]() {
		const auto base    = PackU64(state, vsharp[0], field(vsharp[1], 0, 16));
		const auto start   = Binary(state, spv::OpIAdd, wide, base,
		                            Unary(state, spv::OpUConvert, wide, Binary(state, spv::OpIMul, u, first, stride)));
		const auto aligned = Binary(state, spv::OpBitwiseAnd, wide, start, ConstantU64(state, ~uint64_t {3}));
		const auto object  = EmitGuestObject(ctx, aligned, 16);
		const auto bias    = Unary(state, spv::OpUConvert, u, Binary(state, spv::OpBitwiseAnd, wide, start, ConstantU64(state, 3)));
		std::array<uint32_t, 3> values {};
		for (uint32_t k = 0; k < 3; k++) {
			const auto byte  = Binary(state, spv::OpIAdd, u, bias, Binary(state, spv::OpIMul, u, ConstantU32(state, k), stride));
			const auto value = EmitGuestObjectDwordAt(ctx, object, Binary(state, spv::OpBitwiseAnd, u, byte, ConstantU32(state, ~3u)));
			const auto shift = Binary(state, spv::OpShiftLeftLogical, u,
			                          Binary(state, spv::OpBitwiseAnd, u, byte, ConstantU32(state, 3)), ConstantU32(state, 3));
			const auto element =
			    Select(state, u, narrow,
			           Binary(state, spv::OpBitwiseAnd, u, Binary(state, spv::OpShiftRightLogical, u, value, shift),
			                  ConstantU32(state, 0xffffu)),
			           value);
			const auto in_bounds =
			    Binary(state, spv::OpULessThan, b, Binary(state, spv::OpIAdd, u, first, ConstantU32(state, k)), vsharp[2]);
			values[k] = Select(state, u, in_bounds, element, ConstantU32(state, 0));
		}
		return compose(values);
	});
	const auto slow_values = EmitValueOrDefaultIfCondition(state, Unary(state, spv::OpLogicalNot, b, fast), vector, zero, [&]() {
		const auto entry    = state.current_label;
		const auto header   = state.builder.AllocateId();
		const auto body     = state.builder.AllocateId();
		const auto cont     = state.builder.AllocateId();
		const auto merge    = state.builder.AllocateId();
		const auto index    = state.builder.AllocateId();
		const auto gathered = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBranch, header);
		EmitLabel(state, header);
		const auto index_phi    = state.builder.AddDeferredPhi(u, index, 2);
		const auto gathered_phi = state.builder.AddDeferredPhi(vector, gathered, 2);
		const auto more         = Binary(state, spv::OpULessThan, b, index, ConstantU32(state, 3));
		state.builder.AddFunction(spv::OpLoopMerge, merge, cont, spv::LoopControlDontUnrollMask);
		state.builder.AddFunction(spv::OpBranchConditional, more, body, merge);
		EmitLabel(state, body);
		const auto value = EmitFormattedBufferLoadX(ctx, vsharp, Binary(state, spv::OpIAdd, u, first, index));
		const auto next  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpVectorInsertDynamic, vector, next, gathered, value, index);
		state.builder.AddFunction(spv::OpBranch, cont);
		EmitLabel(state, cont);
		const auto next_index = Binary(state, spv::OpIAdd, u, index, ConstantU32(state, 1));
		state.builder.AddFunction(spv::OpBranch, header);
		state.builder.PatchDeferredPhi(index_phi, 0, ConstantU32(state, 0), entry);
		state.builder.PatchDeferredPhi(index_phi, 1, next_index, cont);
		state.builder.PatchDeferredPhi(gathered_phi, 0, zero, entry);
		state.builder.PatchDeferredPhi(gathered_phi, 1, next, cont);
		EmitLabel(state, merge);
		return gathered;
	});
	const auto fast_components = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeBoolVector(state, 3), fast_components,
	                          fast, fast, fast);
	const auto selected = Select(state, vector, fast_components, fast_values, slow_values);
	std::array<uint32_t, 3> result {};
	for (uint32_t k = 0; k < 3; k++) {
		result[k] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u, result[k], selected, k);
	}
	return result;
}

struct UnorderedUpdateScope {
	UnorderedUpdateScope(EmitterState& state_, std::optional<SplitHints::Update> update): state(state_) {
		state.unordered_update = update;
	}
	~UnorderedUpdateScope() { state.unordered_update.reset(); }
	UnorderedUpdateScope(const UnorderedUpdateScope&)            = delete;
	UnorderedUpdateScope& operator=(const UnorderedUpdateScope&) = delete;
	EmitterState& state;
};

static std::optional<SplitHints::Update> UnorderedSharedUpdate(const IR::Inst& inst) {
	if (inst.HasUses()) return std::nullopt;
	switch (inst.GetOpcode()) {
		case IR::ValueOpcode::SharedAtomicUMin32: return SplitHints::Update::UMin;
		case IR::ValueOpcode::SharedAtomicUMax32: return SplitHints::Update::UMax;
		case IR::ValueOpcode::SharedAtomicSMin32: return SplitHints::Update::SMin;
		case IR::ValueOpcode::SharedAtomicSMax32: return SplitHints::Update::SMax;
		case IR::ValueOpcode::SharedAtomicIAdd32: return SplitHints::Update::Add;
		case IR::ValueOpcode::SharedAtomicISub32: return SplitHints::Update::Sub;
		case IR::ValueOpcode::SharedAtomicAnd32: return SplitHints::Update::And;
		case IR::ValueOpcode::SharedAtomicOr32: return SplitHints::Update::Or;
		case IR::ValueOpcode::SharedAtomicXor32: return SplitHints::Update::Xor;
		default: return std::nullopt;
	}
}

bool PrivateLdsStorage(const EmitterState& state) {
	return state.lds_storage_class != spv::StorageClassWorkgroup &&
	       state.lds_storage_class != spv::StorageClassStorageBuffer;
}

uint32_t EmitPrivateAtomic32Value(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t old) {
	auto&      state = ctx.state;
	const auto type  = TypeU32(state);
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	switch (inst.GetOpcode()) {
		case IR::ValueOpcode::SharedAtomicIAdd32:
			return Binary(state, spv::OpIAdd, type, old, value);
		case IR::ValueOpcode::SharedAtomicISub32:
			return Binary(state, spv::OpISub, type, old, value);
		case IR::ValueOpcode::SharedAtomicSMin32: return EmitSMin32(state, old, value);
		case IR::ValueOpcode::SharedAtomicSMax32: return EmitSMax32(state, old, value);
		case IR::ValueOpcode::SharedAtomicUMin32: return EmitUMin32(state, old, value);
		case IR::ValueOpcode::SharedAtomicUMax32: return EmitUMax32(state, old, value);
		case IR::ValueOpcode::SharedAtomicAnd32:
			return Binary(state, spv::OpBitwiseAnd, type, old, value);
		case IR::ValueOpcode::SharedAtomicOr32:
			return Binary(state, spv::OpBitwiseOr, type, old, value);
		case IR::ValueOpcode::SharedAtomicXor32:
			return Binary(state, spv::OpBitwiseXor, type, old, value);
		case IR::ValueOpcode::SharedAtomicSwap32: return value;
		case IR::ValueOpcode::SharedAtomicCmpSwap32: {
			auto desired    = ctx.Arg(inst, inst.NumArgs() - 3);
			auto comparator = ctx.Arg(inst, inst.NumArgs() - 2);
			std::swap(desired, comparator);
			return Select(state, type,
			              Binary(state, spv::OpIEqual, TypeBool(state), old, comparator), desired,
			              old);
		}
		default:
			EXIT("LDS atomic 0x%08x in a stage without workgroup storage\n",
			     static_cast<uint32_t>(inst.GetOpcode()));
	}
}

uint32_t EmitAtomic32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	EmitLdsLaneSync(ctx.state, mem, true);
	if (mem.kind == IR::ResourceKind::IndirectBuffer) return AtomicIndirectBuffer(ctx, inst);
	const UnorderedUpdateScope unordered(ctx.state, UnorderedSharedUpdate(inst));
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		if (mem.kind == IR::ResourceKind::Lds && PrivateLdsStorage(ctx.state)) {
			const auto old = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), old, pointer);
			ctx.state.builder.AddFunction(
			    spv::OpStore, pointer, EmitPrivateAtomic32Value(ctx, inst, old));
			return old;
		}
		const bool workgroup_lds =
		    mem.kind == IR::ResourceKind::Lds && ctx.state.lds_storage_class == spv::StorageClassWorkgroup;
		const auto scope =
		    mem.kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice;
		const auto semantics =
		    workgroup_lds
		        ? spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask
		        : spv::MemorySemanticsMaskNone;
		return EmitAtomicOperation(ctx, inst, pointer, scope, semantics);
	});
}

uint32_t EmitBufferAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem   = ctx.Memory(inst);
	auto&       state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU64(state), ConstantU64(state, 0), [&]() {
		    auto resource =
		        PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3]);
		    resource.element_bits = 64u;
		    const auto byte_address = ByteAddress(ctx, inst, mem);
		    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), byte_address,
		                              ConstantU32(state, 3u));
		    return EmitValueOrDefaultIfCondition(
		        state, BufferIndexInBounds(ctx, inst, mem, resource,
		            EmitMemoryElementInBounds(state, resource, index), {.bytes = 8u}), TypeU64(state),
		        ConstantU64(state, 0), [&]() {
			        const auto pointer = EmitStorageBufferElementPointer(
			            state, resource, index, TypeStorageBufferElementPointer(state, 64));
			        return EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice,
			                                   spv::MemorySemanticsMaskNone);
		        });
	    });
}

void EmitSharedAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state = ctx.state;
	const auto& mem   = ctx.Memory(inst);
	EmitLdsLaneSync(state, mem, true);
	EnsureLdsStorage(state);
	const auto address = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                            ByteAddress(ctx, inst, mem), ConstantU32(state, 0xfff8u));
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                          ConstantU32(state, 3u));
	const auto in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index,
	                              ConstantU32(state, LdsDwordCount(state) / 2u));
	const auto active = EmitLogicalAndBool(state, ctx.Arg(inst, inst.NumArgs() - 1), in_bounds);
	const auto emit = [&]() {
		auto native_index = index;
		const bool workgroup_lds = state.lds_storage_class == spv::StorageClassWorkgroup;
		if (state.lds_storage_class == spv::StorageClassStorageBuffer) {
			native_index = EmitAddU32(state, index, EmitBinaryU32(
			    state, spv::OpShiftRightLogical, state.lds_base_dwords, ConstantU32(state, 1)));
		}
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpAccessChain, TypePointer(state, state.lds_storage_class, TypeU64(state)),
		    pointer, state.lds_u64_variable, ConstantU32(state, 0), native_index);
		const auto old    = state.builder.AllocateId();
		const auto opcode = SpirvAtomicOpcode(inst.GetOpcode());
		if (PrivateLdsStorage(state)) {
			const auto wide  = TypeU64(state);
			const auto value = ctx.Arg(inst, 1);
			state.builder.AddFunction(spv::OpLoad, wide, old, pointer);
			uint32_t next = 0;
			switch (opcode) {
				case spv::OpAtomicIAdd:
					next = Binary(state, spv::OpIAdd, wide, old, value);
					break;
				case spv::OpAtomicOr:
					next = Binary(state, spv::OpBitwiseOr, wide, old, value);
					break;
				case spv::OpAtomicUMax:
					next = EmitGlsl<GLSLstd450UMax, IR::Type::U64, uint32_t, uint32_t>(
					    state, old, value);
					break;
				case spv::OpAtomicCompareExchange: {
					const auto desired    = ctx.Arg(inst, 2);
					const auto comparator = ctx.Arg(inst, 1);
					next = Select(state, wide,
					              Binary(state, spv::OpIEqual, TypeBool(state), old, comparator),
					              desired, old);
					break;
				}
				default:
					EXIT("LDS 64-bit atomic 0x%08x in a stage without workgroup storage\n",
					     static_cast<uint32_t>(inst.GetOpcode()));
			}
			state.builder.AddFunction(spv::OpStore, pointer, next);
			return old;
		}
		const auto scope = ConstantU32(state, spv::ScopeWorkgroup);
		const auto equal_semantics = ConstantU32(
		    state,
		    workgroup_lds
		        ? spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask
		        : spv::MemorySemanticsMaskNone);
		const auto unequal_semantics = ConstantU32(
		    state,
		    workgroup_lds ? spv::MemorySemanticsAcquireMask | spv::MemorySemanticsWorkgroupMemoryMask
		                  : spv::MemorySemanticsMaskNone);
		if (opcode == spv::OpAtomicCompareExchange) {
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope, equal_semantics,
			                          unequal_semantics, ctx.Arg(inst, 2), ctx.Arg(inst, 1));
		} else {
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope, equal_semantics,
			                          ctx.Arg(inst, 1));
		}
		return old;
	};
	if (inst.HasUses()) {
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		    state, active, TypeU64(state), ConstantU64(state, 0), emit));
	} else {
		EmitIfCondition(state, active, emit);
	}
}

uint32_t EmitBufferFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::BufferAtomicFMax32;
	return EmitAtomicUpdate(ctx, inst, mem,
	                        [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                        return EmitFloatAtomicReplacement(state, old, value, max_value);
	                        });
}

void EmitSharedFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	EmitLdsLaneSync(ctx.state, mem, true);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
	const UnorderedUpdateScope unordered(
	    ctx.state, inst.HasUses() ? std::nullopt
	                              : std::optional {max_value ? SplitHints::Update::FMax : SplitHints::Update::FMin});
	EmitAtomicUpdate(ctx, inst, mem,
	                 [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                 return EmitDsFloatAtomicReplacement(state, old, value, max_value);
	                 });
}

uint32_t EmitAppendConsume(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool append = inst.GetOpcode() == IR::ValueOpcode::DataAppend;
	auto&      state  = ctx.state;
	if (ctx.half == 1) {
		return ctx.other_half->Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	}
	const auto mem           = ctx.Memory(inst);
	EmitLdsLaneSync(state, mem, true);
	const auto offset        = mem.offset & 0xfffcu;
	auto       address       = ConstantU32(state, offset);
	uint32_t   region_bounds = 0;
	if (mem.kind == IR::ResourceKind::Gds) {
		const auto m0 = ctx.Arg(inst, 0);
		const auto base =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), m0, ConstantU32(state, 16));
		const auto size =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), m0, ConstantU32(state, 0xffffu));
		address = Binary(state, spv::OpIAdd, TypeU32(state), base, address);
		region_bounds = AndCondition(
		    state, Binary(state, spv::OpULessThan, TypeBool(state),
		                  ConstantU32(state, offset + 3u), size),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state),
		           Binary(state, spv::OpIAdd, TypeU32(state), base, size),
		           ConstantU32(state, 0xc000u)));
	}
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), address, ConstantU32(state, 2));
	const auto access = PrepareMemoryResourceAccess(state, mem);
	const auto low   = ctx.Arg(inst, 1);
	const auto high  = ctx.Arg(inst, 2);
	const auto count = Binary(state, spv::OpIAdd, TypeU32(state),
	                          Unary(state, spv::OpBitCount, TypeU32(state), low),
	                          Unary(state, spv::OpBitCount, TypeU32(state), high));
	const auto mask  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), mask, low, high,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	const auto first = ctx.FirstLane(mask);
	const auto source_lane =
	    state.lane_count == 2
	        ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 31))
	        : first;
	const auto is_first       = Binary(state, spv::OpIEqual, TypeBool(state),
	                                   EmitSubgroupLocalInvocationId(state), source_lane);
	auto bounds = EmitMemoryElementInBounds(state, access, index);
	if (mem.kind == IR::ResourceKind::Gds) {
		bounds = AndCondition(state, bounds, region_bounds);
	}
	const auto condition = AndCondition(
	    state, is_first,
	    AndCondition(state,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), count, ConstantU32(state, 0)),
	                 bounds));
	const auto atomic = EmitValueOrZeroIfCondition(state, condition, [&]() {
		const auto pointer = EmitMemoryElementPointer(state, access, index);
		const auto value = state.builder.AllocateId();
		if (mem.kind == IR::ResourceKind::Lds && PrivateLdsStorage(state)) {
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
			state.builder.AddFunction(
			    spv::OpStore, pointer,
			    Binary(state, append ? spv::OpIAdd : spv::OpISub, TypeU32(state), value, count));
			return value;
		}
		const bool workgroup_lds =
		    mem.kind == IR::ResourceKind::Lds && state.lds_storage_class == spv::StorageClassWorkgroup;
		const auto semantics =
		    workgroup_lds
		        ? spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask
		        : spv::MemorySemanticsMaskNone;
		state.builder.AddFunction(append ? spv::OpAtomicIAdd : spv::OpAtomicISub, TypeU32(state),
		                          value, pointer,
		                          ConstantU32(state, mem.kind == IR::ResourceKind::Gds
		                                                 ? spv::ScopeDevice
		                                                 : spv::ScopeWorkgroup),
		                          ConstantU32(state, semantics), count);
		return value;
	});
	return EmitSubgroupShuffle(state, TypeU32(state), atomic, source_lane);
}

uint32_t EmitReadConst(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.program.table_mode) {
		const auto slot = inst.Arg(1).Resolve().U32();
		return slot < state.table_slot_values.size() && state.table_slot_values[slot] != 0
		           ? state.table_slot_values[slot]
		           : ConstantU32(state, 0);
	}
	if (state.flattened_srt_variable == 0) {
		ctx.Fail(inst, "requires the flattened SRT descriptor");
	}
	const auto slot = inst.Arg(1).Resolve();
	if (const auto uniform = state.program.bindings.flattened_srt_uniform_index;
	    uniform != UINT32_MAX && slot.IsImmediate() && slot.U32() < IR::FlattenedSrtUniformWords) {
		return LoadUniformBufferWord(state, uniform, ConstantU32(state, slot.U32()));
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, state.flattened_srt_pointer, pointer,
	                          state.flattened_srt_variable, ConstantU32(state, 0),
	                          ctx.Arg(inst, 1));
	return EmitNative<spv::OpLoad, IR::Type::U32>(state, pointer);
}

void PlanScalarUniformGroups(EmitterState& state) {
	state.scalar_uniform_groups_planned = true;
	const auto& program                 = state.program;
	for (const auto* block: program.blocks) {
		std::vector<const IR::Inst*> candidates;
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != IR::ValueOpcode::ReadConstBuffer) continue;
			const auto& mem = program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
			if (mem.planning_only || mem.coherent || mem.kind == IR::ResourceKind::IndirectBuffer ||
			    static_cast<int32_t>(mem.offset) < 0) {
				continue;
			}
			if (inst.Arg(1).Resolve().IsImmediate()) continue;
			if (mem.resource >= program.info.buffers.size() ||
			    program.info.buffers[mem.resource].uniform_index == UINT32_MAX) {
				continue;
			}
			candidates.push_back(&inst);
		}
		std::vector<bool> taken(candidates.size(), false);
		for (size_t i = 0; i < candidates.size(); i++) {
			if (taken[i]) continue;
			const auto& lead     = *candidates[i];
			const auto& lead_mem = program.memory_info.at(lead.Flags<IR::MemoryFlags>().index);
			const auto  lead_arg = lead.Arg(1).Resolve();
			std::vector<const IR::Inst*> members {&lead};
			uint32_t low_word  = lead_mem.offset >> 2u;
			uint32_t high_word = low_word;
			for (size_t j = i + 1; j < candidates.size(); j++) {
				if (taken[j]) continue;
				const auto& other     = *candidates[j];
				const auto& other_mem = program.memory_info.at(other.Flags<IR::MemoryFlags>().index);
				if (other_mem.resource != lead_mem.resource) continue;
				if (!(other.Arg(1).Resolve() == lead_arg)) continue;
				const auto word = other_mem.offset >> 2u;
				low_word        = std::min(low_word, word);
				high_word       = std::max(high_word, word);
				taken[j]        = true;
				members.push_back(&other);
			}
			if (members.size() < 2u) continue;
			for (const auto* member: members) {
				ScalarUniformGroupPlan plan;
				plan.leader = &lead;
				if (member == &lead) {
					plan.members   = members;
					plan.low_word  = low_word;
					plan.high_word = high_word;
				}
				state.scalar_uniform_group_plan[member] = std::move(plan);
			}
		}
	}
}

const ScalarUniformGroupPlan* FindScalarUniformGroup(EmitterState& state, const IR::Inst& inst) {
	if (!state.scalar_uniform_groups_planned) PlanScalarUniformGroups(state);
	const auto found = state.scalar_uniform_group_plan.find(&inst);
	return found == state.scalar_uniform_group_plan.end() ? nullptr : &found->second;
}

void EmitReadConstBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto mem = ctx.Memory(inst);
	if (mem.planning_only) return;
	if (static_cast<int32_t>(mem.offset) < 0) ctx.Fail(inst, "has a negative scalar buffer immediate offset");
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		ctx.Define(inst, LoadIndirectScalarBuffer(ctx, inst));
		return;
	}
	auto& state = ctx.state;
	if (const auto found = ctx.scalar_uniform_results.find(&inst);
	    found != ctx.scalar_uniform_results.end() && found->second.first == state.block_epoch) {
		ctx.Define(inst, found->second.second);
		return;
	}
	mem.kind           = IR::ResourceKind::ScalarBuffer;
	const auto offset = inst.Arg(1).Resolve();
	const auto static_index = offset.IsImmediate()
	                              ? (offset.U32() >> 2u) + (mem.offset >> 2u)
	                              : 0u;
	auto index = offset.IsImmediate()
	                 ? ConstantU32(state, static_index)
	                 : Binary(state, spv::OpShiftRightLogical, TypeU32(state), ctx.Arg(inst, 1),
	                          ConstantU32(state, 2));
	if (!offset.IsImmediate() && mem.offset >= 4u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index,
		               ConstantU32(state, mem.offset >> 2u));
	}
	const auto storage_load = [&]() {
		const auto access  = PrepareMemoryResourceAccess(state, mem);
		auto       element = access.byte_offset == ConstantU32(state, 0)
		                         ? index
		                         : Binary(state, spv::OpIAdd, TypeU32(state), index,
		                                  Binary(state, spv::OpShiftRightLogical, TypeU32(state), access.byte_offset,
		                                         ConstantU32(state, 2)));
		constexpr uint32_t last_element = UINT32_MAX >> 2u;
		if (state.profile.robust_buffer_access &&
		    (!offset.IsImmediate() || static_index > last_element - 63u)) {
			element = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, element, ConstantU32(state, last_element));
		}
		const auto condition = EmitStorageElementInBounds(state, access, element);
		const auto strategy  = LoadGuardStrategy(state, access);
		const auto safe      = SpeculativeElementIndex(state, strategy, condition, element);
		return EmitGuardedValue(state, strategy, condition, ValueShape {TypeU32(state), 1u},
		                        ConstantU32(state, 0), [&]() {
			                        return EmitAccessLoad(state, TypeU32(state),
			                                              EmitMemoryElementPointer(state, access, safe), access);
		                        });
	};
	const auto& resource = state.program.info.buffers.at(mem.resource);
	if (resource.uniform_index == UINT32_MAX || state.memory_byte_offsets[resource.descriptor_index] == 0) {
		ctx.Define(inst, storage_load());
		return;
	}
	const auto element = Binary(
	    state, spv::OpIAdd, TypeU32(state), index,
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), state.memory_byte_offsets[resource.descriptor_index],
	           ConstantU32(state, 2)));
	const auto uniform_load = [&]() { return LoadUniformBufferWord(state, resource.uniform_index, element); };
	if (state.profile.robust_buffer_access && resource.constant_only) {
		ctx.Define(inst, uniform_load());
		return;
	}
	const auto bounded_load = [&]() {
		const auto in_bounds =
		    Binary(state, spv::OpULessThan, TypeBool(state), element,
		           Binary(state, spv::OpShiftRightLogical, TypeU32(state),
		                  state.memory_byte_sizes[resource.descriptor_index], ConstantU32(state, 2)));
		if (state.profile.robust_buffer_access && !state.profile.select_guarded_loads) {
			return Select(state, TypeU32(state), in_bounds, uniform_load(), ConstantU32(state, 0));
		}
		const auto safe = SpeculativeElementIndex(state, GuardStrategy::Select, in_bounds, element);
		return EmitGuardedValue(state, GuardStrategy::Select, in_bounds, ValueShape {TypeU32(state), 1u},
		                        ConstantU32(state, 0),
		                        [&]() { return LoadUniformBufferWord(state, resource.uniform_index, safe); });
	};
	constexpr uint32_t uniform_words = IR::UniformBufferBytes / sizeof(uint32_t);
	constexpr uint32_t base_words    = IR::UniformBufferBaseSlack / sizeof(uint32_t);
	if (offset.IsImmediate() && static_index < uniform_words - base_words) {
		ctx.Define(inst, bounded_load());
		return;
	}
	const auto u32 = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto size_words = Binary(state, spv::OpShiftRightLogical, u32,
	                               state.memory_byte_sizes[resource.descriptor_index], ConstantU32(state, 2));
	const auto size_fits = Binary(state, spv::OpULessThanEqual, boolean, size_words, ConstantU32(state, uniform_words));
	const auto* group = FindScalarUniformGroup(state, inst);
	if (group != nullptr && group->leader == &inst) {
		const auto base_off_words = Binary(state, spv::OpShiftRightLogical, u32,
		                                   state.memory_byte_offsets[resource.descriptor_index], ConstantU32(state, 2));
		const auto base_elem = Binary(state, spv::OpIAdd, u32,
		                              Binary(state, spv::OpShiftRightLogical, u32, ctx.Arg(inst, 1), ConstantU32(state, 2)),
		                              base_off_words);
		const auto storage_access = PrepareMemoryResourceAccess(state, mem);
		const auto min_elem = group->low_word == 0u
		                          ? base_elem
		                          : Binary(state, spv::OpIAdd, u32, base_elem, ConstantU32(state, group->low_word));
		const auto max_elem = group->high_word == 0u
		                          ? base_elem
		                          : Binary(state, spv::OpIAdd, u32, base_elem, ConstantU32(state, group->high_word));
		const auto span_fits = group->low_word == group->high_word
		                           ? Binary(state, spv::OpULessThan, boolean, max_elem, ConstantU32(state, uniform_words))
		                           : AndCondition(state,
		                                          Binary(state, spv::OpULessThan, boolean, max_elem, ConstantU32(state, uniform_words)),
		                                          Binary(state, spv::OpUGreaterThanEqual, boolean, max_elem, min_elem));
		const auto fits = Binary(state, spv::OpLogicalOr, boolean, size_fits, span_fits);
		const size_t count = group->members.size();
		std::vector<uint32_t> elems(count);
		std::vector<uint32_t> in_bounds(count);
		std::vector<uint32_t> safe(count);
		for (size_t k = 0; k < count; k++) {
			const auto& member_mem = ctx.Memory(*group->members[k]);
			const auto word_off = member_mem.offset >> 2u;
			elems[k] = word_off == 0u
			               ? base_elem
			               : Binary(state, spv::OpIAdd, u32, base_elem, ConstantU32(state, word_off));
			in_bounds[k] = Binary(state, spv::OpULessThan, boolean, elems[k], size_words);
			safe[k] = SpeculativeElementIndex(state, GuardStrategy::Select, in_bounds[k], elems[k]);
		}
		const auto then_label  = state.builder.AllocateId();
		const auto else_label  = state.builder.AllocateId();
		const auto merge_label = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
		state.builder.AddFunction(spv::OpBranchConditional, fits, then_label, else_label);
		EmitLabel(state, then_label);
		std::vector<uint32_t> ubo_vals(count);
		for (size_t k = 0; k < count; k++) {
			ubo_vals[k] = LoadUniformBufferWord(state, resource.uniform_index, safe[k]);
		}
		const auto then_end = state.current_label;
		state.builder.AddFunction(spv::OpBranch, merge_label);
		EmitLabel(state, else_label);
		std::vector<uint32_t> ssbo_vals(count);
		const auto strategy = LoadGuardStrategy(state, storage_access);
		constexpr uint32_t last_element = UINT32_MAX >> 2u;
		for (size_t k = 0; k < count; k++) {
			if (strategy == GuardStrategy::Select && !state.profile.robust_buffer_access) {
				ssbo_vals[k] = EmitAccessLoad(state, u32, EmitMemoryElementPointer(state, storage_access, safe[k]),
				                              storage_access);
			} else if (state.profile.robust_buffer_access && !storage_access.physical) {
				const auto elem_s = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, elems[k], ConstantU32(state, last_element));
				ssbo_vals[k] = EmitAccessLoad(state, u32, EmitMemoryElementPointer(state, storage_access, elem_s),
				                              storage_access);
			} else {
				auto elem_s = elems[k];
				if (state.profile.robust_buffer_access) {
					elem_s = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, elem_s, ConstantU32(state, last_element));
				}
				const auto cond_s = EmitStorageElementInBounds(state, storage_access, elem_s);
				const auto safe_s = SpeculativeElementIndex(state, strategy, cond_s, elem_s);
				ssbo_vals[k] = EmitGuardedValue(state, strategy, cond_s, ValueShape {u32, 1u}, ConstantU32(state, 0),
				                                [&]() {
					                                return EmitAccessLoad(state, u32,
					                                                      EmitMemoryElementPointer(state, storage_access, safe_s),
					                                                      storage_access);
				                                });
			}
		}
		const auto else_end = state.current_label;
		state.builder.AddFunction(spv::OpBranch, merge_label);
		EmitLabel(state, merge_label);
		std::vector<uint32_t> phis(count);
		for (size_t k = 0; k < count; k++) {
			const auto phi = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpPhi, u32, phi, ubo_vals[k], then_end, ssbo_vals[k], else_end);
			phis[k] = phi;
		}
		for (size_t k = 0; k < count; k++) {
			const auto final_val = Select(state, u32, in_bounds[k], phis[k], ConstantU32(state, 0));
			if (k == 0u) {
				ctx.Define(inst, final_val);
			} else {
				ctx.scalar_uniform_results[group->members[k]] = {state.block_epoch, final_val};
			}
		}
		return;
	}
	const auto in_bounds = Binary(state, spv::OpULessThan, boolean, element, size_words);
	const auto safe = SpeculativeElementIndex(state, GuardStrategy::Select, in_bounds, element);
	const auto fits = Binary(state, spv::OpLogicalOr, boolean, size_fits,
	                         Binary(state, spv::OpULessThan, boolean, element, ConstantU32(state, uniform_words)));
	const auto raw = EmitValueIfElse(
	    state, fits, u32,
	    [&]() { return LoadUniformBufferWord(state, resource.uniform_index, safe); },
	    [&]() {
		    const auto access = PrepareMemoryResourceAccess(state, mem);
		    const auto strategy = LoadGuardStrategy(state, access);
		    if (strategy == GuardStrategy::Select && !state.profile.robust_buffer_access) {
			    return EmitAccessLoad(state, u32, EmitMemoryElementPointer(state, access, safe), access);
		    }
		    return storage_load();
	    });
	ctx.Define(inst, Select(state, u32, in_bounds, raw, ConstantU32(state, 0)));
}

uint32_t EmitLoadDeviceAddressU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	return EmitValueOrZeroIfCondition(state, ctx.Arg(inst, 3), [&]() {
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), PackU64(state, ctx.Arg(inst, 0), ctx.Arg(inst, 1)),
		    Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(inst, 2)));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpLoad, TypeU32(state), value,
		    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
		    spv::MemoryAccessAlignedMask, 4u);
		return value;
	});
}

uint32_t EmitGetBufferResourceIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& buffer = ctx.state.program.info.buffers.at(inst.Flags<uint32_t>());
	if (buffer.indirect_resources.empty()) return ConstantU32(ctx.state, 0u);
	return EmitIndirectResourceIndex(ctx.state, ctx.Arg(inst, 0), buffer.indirect_mapping_offset,
	                                 buffer.indirect_search_iterations, UINT32_MAX);
}

void EmitLoadMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op  = inst.GetOpcode();
	const auto& mem = ctx.Memory(inst);
	if (op == IR::ValueOpcode::LoadAddressU32 && mem.planning_only) return;
	EmitLdsLaneSync(ctx.state, mem, false);
	const auto buffer_components = IR::BufferComponentCount(op);
	const auto shared_components = IR::SharedComponentCount(op);
	const auto address_info      = IR::AddressOpcodeInfoOf(op);
	uint32_t   value;
	if (mem.kind == IR::ResourceKind::FlatLocal)
		value = LoadLocalFlat(ctx, inst);
	else if (buffer_components > 1u ||
	         (buffer_components == 1u && mem.kind == IR::ResourceKind::IndirectBuffer) ||
	         (op == IR::ValueOpcode::LoadBufferU32 && mem.formatted))
		value = LoadBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		value = LoadWideShared(ctx, inst, shared_components);
	else if (const auto* group = op == IR::ValueOpcode::LoadAddressU32 ? FindBdaGroup(ctx.state, inst) : nullptr;
	         group != nullptr)
		value = LoadGroupedBda(ctx, inst, mem, *group);
	else if (mem.kind == IR::ResourceKind::ScalarAddress)
		value = LoadBdaDword(ctx, GuestAddress(ctx, inst, mem));
	else if (address_info.access == IR::AddressAccess::Read &&
	         mem.kind != IR::ResourceKind::Scratch) {
		const size_t exec_index = inst.NumArgs() - 1u;
		uint32_t     exec       = ctx.Arg(inst, exec_index);
		if (ctx.state.lane_count == 2u && ctx.state.pair_shared.contains(&inst)) {
			const auto exec_val = inst.Arg(exec_index).Resolve();
			if (!exec_val.IsImmediate() && !ctx.state.pair_shared.contains(exec_val.TryInstruction())) {
				exec = Binary(ctx.state, spv::OpLogicalOr, TypeBool(ctx.state), exec,
				              ctx.HalfArg(inst, exec_index, 1u));
			}
		}
		value = LoadBda(ctx, inst, GuestAddress(ctx, inst, mem), exec, address_info.data_bits, mem.coherent);
	}
	else if (inst.GetType() == IR::Type::U8)
		value = LoadSubword(ctx, inst, mem, 8);
	else if (inst.GetType() == IR::Type::U16)
		value = LoadSubword(ctx, inst, mem, 16);
	else
		value = LoadWord(ctx, inst, mem);
	ctx.Define(inst, value);
}

void EmitStoreMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op                = inst.GetOpcode();
	const auto& mem               = ctx.Memory(inst);
	const auto  buffer_components = IR::BufferComponentCount(op);
	const auto  shared_components = IR::SharedComponentCount(op);
	const auto  type              = inst.Arg(inst.NumArgs() - 2).GetType();
	EmitLdsLaneSync(ctx.state, mem, true);
	if (mem.kind == IR::ResourceKind::FlatLocal)
		StoreLocalFlat(ctx, inst);
	else if (mem.kind == IR::ResourceKind::IndirectBuffer && mem.formatted)
		StoreIndirectFormatted(ctx, inst, std::max(buffer_components, 1u));
	else if (mem.kind == IR::ResourceKind::IndirectBuffer && (type == IR::Type::U8 || type == IR::Type::U16))
		StoreIndirectSubword(ctx, inst, type == IR::Type::U8 ? 8u : 16u);
	else if (mem.kind == IR::ResourceKind::IndirectBuffer)
		StoreIndirectBuffer(ctx, inst, std::max(buffer_components, 1u));
	else if (buffer_components > 1u)
		StoreBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		StoreWideShared(ctx, inst, shared_components);
	else if (op == IR::ValueOpcode::StoreBufferU32 && mem.formatted)
		StoreBuffer(ctx, inst, 1u);
	else if (type == IR::Type::U8)
		StoreSubword(ctx, inst, mem, 8);
	else if (type == IR::Type::U16)
		StoreSubword(ctx, inst, mem, 16);
	else
		StoreWord(ctx, inst, mem);
}

uint32_t EmitSharedIncDec(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	EmitLdsLaneSync(ctx.state, mem, true);
	const auto replacement   =
	    inst.GetOpcode() == IR::ValueOpcode::SharedAtomicInc32 ? AtomicIncrement : AtomicDecrement;
	return EmitAtomicUpdate(ctx, inst, mem, replacement);
}

void EmitSharedAtomicMaskedOr32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	EmitLdsLaneSync(ctx.state, mem, true);
	const auto keep = Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), ctx.Arg(inst, 1));
	EmitAtomicUpdate(ctx, inst, mem,
	                 [keep](EmitterState& state, uint32_t old, uint32_t value) {
		                 return Binary(state, spv::OpBitwiseOr, TypeU32(state),
		                               Binary(state, spv::OpBitwiseAnd, TypeU32(state), old, keep), value);
	                 });
}

uint32_t EmitSwizzleU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	state.builder.AddFunction(spv::OpStore, ctx.scratch_u32_variable, ctx.Arg(inst, 0));
	const auto source = EmitNative<spv::OpLoad, IR::Type::U32>(state, ctx.scratch_u32_variable);
	const auto target = EmitDsSwizzleTargetLane(state, EmitSubgroupLocalInvocationId(state),
	                                            inst.Arg(1).IsImmediate() ? inst.Arg(1).U32() : 0);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

namespace {

uint32_t RelativeVgprPointer(ValueEmitContext& ctx, uint32_t index) {
	auto&      state   = ctx.state;
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, state.scratch_storage_class, TypeU32(state)),
	                          pointer, ctx.relative_vgpr_variable, index);
	return pointer;
}

}

uint32_t EmitLoadRelativeVgpr(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitNative<spv::OpLoad, IR::Type::U32>(ctx.state, RelativeVgprPointer(ctx, ctx.Arg(inst, 0)));
}

void EmitStoreRelativeVgpr(ValueEmitContext& ctx, const IR::Inst& inst) {
	ctx.state.builder.AddFunction(spv::OpStore, RelativeVgprPointer(ctx, ctx.Arg(inst, 0)), ctx.Arg(inst, 1));
}

uint32_t EmitPermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state   = ctx.state;
	auto       lane    = EmitSubgroupLocalInvocationId(state);
	if (state.lane_count == 2) {
		lane = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane, ConstantU32(state, 31));
	}
	const auto address = ctx.Arg(inst, 1);
	const auto word    = Binary(state, spv::OpShiftRightLogical, TypeU32(state), lane,
	                            ConstantU32(state, 5));
	const auto ballot_word = [&](uint32_t predicate) {
		const auto ballot = state.builder.AllocateId();
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), predicate);
		state.builder.AddFunction(spv::OpVectorExtractDynamic, TypeU32(state), result, ballot, word);
		return result;
	};
	auto writers = ballot_word(ctx.Arg(inst, 2));
	for (uint32_t bit = 0; bit < 5; ++bit) {
		const auto address_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), address,
		                                ConstantU32(state, 1u << (bit + 2)));
		const auto mask = ballot_word(Binary(state, spv::OpINotEqual, TypeBool(state),
		                                      address_bit, ConstantU32(state, 0)));
		const auto lane_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
		                             ConstantU32(state, 1u << bit));
		const auto selected = Select(
		    state, TypeU32(state),
		    Binary(state, spv::OpINotEqual, TypeBool(state), lane_bit, ConstantU32(state, 0)),
		    mask, Unary(state, spv::OpNot, TypeU32(state), mask));
		writers = Binary(state, spv::OpBitwiseAnd, TypeU32(state), writers, selected);
	}
	const auto active = Binary(state, spv::OpINotEqual, TypeBool(state), writers,
	                           ConstantU32(state, 0));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
	                         ConstantU32(state, ~31u));
	const auto source = Select(state, TypeU32(state), active,
	                           Binary(state, spv::OpBitwiseOr, TypeU32(state), base,
	                                  EmitFindUMsb32(state, writers)), lane);
	const auto result = EmitSubgroupShuffle(state, TypeU32(state), ctx.Arg(inst, 0), source);
	return Select(state, TypeU32(state), active, result, ConstantU32(state, 0));
}

uint32_t EmitBpermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto source = ctx.Arg(inst, 0);
	const auto index  = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                  ctx.Arg(inst, 1), ConstantU32(state, 2)),
	                           ConstantU32(state, 31));
	const auto base   = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           EmitSubgroupLocalInvocationId(state), ConstantU32(state, ~31u));
	const auto target = Binary(state, spv::OpBitwiseOr, TypeU32(state), base, index);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

}
