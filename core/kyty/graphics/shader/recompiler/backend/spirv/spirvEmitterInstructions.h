#pragma once

#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"

#include <bit>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
uint32_t EmitIdentity(ValueEmitContext& ctx, uint32_t value);

#define EMIT_NATIVE(name, opcode, type, ...)                                                       \
	inline constexpr auto Emit##name = EmitNative<spv::opcode, IR::Type::type, __VA_ARGS__>;
#define EMIT_BINARY(name, opcode, type)                                                            \
	inline uint32_t Emit##name(EmitterState& state, uint32_t lhs, uint32_t rhs) {                  \
		return Binary(state, spv::opcode, TypeId(state, IR::Type::type), lhs, rhs);                \
	}
#define EMIT_UNARY(name, opcode, type)                                                             \
	inline uint32_t Emit##name(EmitterState& state, uint32_t value) {                              \
		return Unary(state, spv::opcode, TypeId(state, IR::Type::type), value);                    \
	}
#define EMIT_SELECT(name, type)                                                                    \
	inline uint32_t Emit##name(EmitterState& state, uint32_t cond, uint32_t t, uint32_t f) {       \
		return Select(state, TypeId(state, IR::Type::type), cond, t, f);                           \
	}
uint32_t              EmitBitCastU16F16(EmitterState& state, uint32_t arg0);
uint32_t              EmitBitCastF16U16(EmitterState& state, uint32_t arg0);
inline constexpr auto EmitConvertU32U16 = EmitIdentity;
inline constexpr auto EmitConvertU32U8  = EmitIdentity;
inline uint32_t EmitBitCastU32F32(EmitterState& state, uint32_t value) {
	return EmitTrackedBitcast(state, TypeU32(state), TypeF32(state), value);
}
inline uint32_t EmitBitCastF32U32(EmitterState& state, uint32_t value) {
	return EmitTrackedBitcast(state, TypeF32(state), TypeU32(state), value);
}
EMIT_NATIVE(BitCastU64F64, OpBitcast, U64, uint32_t)
EMIT_NATIVE(BitCastF64U64, OpBitcast, F64, uint32_t)
uint32_t              EmitConvertU16U32(EmitterState& state, uint32_t arg0);
uint32_t              EmitConvertU8U32(EmitterState& state, uint32_t arg0);
uint32_t              EmitConvertF16F32(EmitterState& state, uint32_t arg0);
uint32_t              EmitF32ToF16Bits(EmitterState& state, uint32_t arg0);
uint32_t              EmitConvertF32F16(EmitterState& state, uint32_t arg0);
uint32_t              EmitConvertF32F16Lane(EmitterState& state, uint32_t bits, IR::Value lane);
uint32_t              EmitConvertS32F32(ValueEmitContext& ctx, IR::Value arg0);
uint32_t              EmitConvertU32F32(ValueEmitContext& ctx, IR::Value arg0);
EMIT_NATIVE(ConvertF32S32, OpConvertSToF, F32, uint32_t)
EMIT_NATIVE(ConvertF64S32, OpConvertSToF, F64, uint32_t)
uint32_t              EmitConvertF32F64(EmitterState& state, uint32_t arg0);
uint32_t              EmitConvertF64F32(ValueEmitContext& ctx, const IR::Inst& inst);
EMIT_NATIVE(ConvertF32U32, OpConvertUToF, F32, uint32_t)
EMIT_NATIVE(ConvertF64U32, OpConvertUToF, F64, uint32_t)
uint32_t EmitCompositeConstructU64(ValueEmitContext& ctx, uint32_t arg0, IR::Value arg1);
EMIT_NATIVE(CompositeConstructU32x2, OpCompositeConstruct, U32x2, uint32_t, uint32_t)
EMIT_NATIVE(CompositeConstructU32x3, OpCompositeConstruct, U32x3, uint32_t, uint32_t, uint32_t)
EMIT_NATIVE(CompositeConstructF32x2, OpCompositeConstruct, F32x2, uint32_t, uint32_t)
EMIT_NATIVE(CompositeConstructU32x4, OpCompositeConstruct, U32x4, uint32_t, uint32_t, uint32_t,
            uint32_t)
uint32_t              EmitCompositeExtractU64(EmitterState& state, uint32_t arg0, IR::Value arg1);
uint32_t              EmitCompositeExtractU32x2(EmitterState& state, uint32_t arg0, IR::Value arg1);
inline constexpr auto EmitCompositeExtractU32x3 = EmitCompositeExtractU32x2;
inline constexpr auto EmitCompositeExtractU32x4 = EmitCompositeExtractU32x2;
uint32_t              EmitPackHalf2x16(EmitterState& state, uint32_t arg0);
uint32_t              EmitPackSnorm2x16(EmitterState& state, uint32_t arg0);
inline constexpr auto EmitPackUnorm2x16 =
    EmitGlsl<GLSLstd450PackUnorm2x16, IR::Type::U32, uint32_t>;
uint32_t              EmitPackFloat2x16Rtz(EmitterState& state, uint32_t arg0, uint32_t arg1);
inline constexpr auto EmitFPAbs32 = EmitFAbsValue;
inline constexpr auto EmitFPNeg32 = EmitFNegateValue;
uint32_t              EmitFPSaturate32(EmitterState& state, uint32_t arg0);
EMIT_NATIVE(BitFieldInsert, OpBitFieldInsert, U32, uint32_t, uint32_t, uint32_t, uint32_t)
EMIT_NATIVE(BitFieldUExtract, OpBitFieldUExtract, U32, uint32_t, uint32_t, uint32_t)
EMIT_NATIVE(BitFieldSExtract, OpBitFieldSExtract, U32, uint32_t, uint32_t, uint32_t)
EMIT_SELECT(SelectU1, U1)
inline uint32_t EmitSelectU32(EmitterState& state, uint32_t cond, uint32_t t, uint32_t f) {
	return EmitTrackedSelect(state, TypeU32(state), cond, t, f);
}
inline uint32_t EmitSelectF32(EmitterState& state, uint32_t cond, uint32_t t, uint32_t f) {
	return EmitTrackedSelect(state, TypeF32(state), cond, t, f);
}
EMIT_SELECT(SelectF64, F64)
EMIT_BINARY(IAdd32, OpIAdd, U32)
EMIT_BINARY(ISub32, OpISub, U32)
EMIT_BINARY(IMul32, OpIMul, U32)
EMIT_NATIVE(UDiv32, OpUDiv, U32, uint32_t, uint32_t)
EMIT_BINARY(IAdd64, OpIAdd, U64)
EMIT_BINARY(ISub64, OpISub, U64)
uint32_t EmitSMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitUMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1);
inline constexpr auto EmitIAbs32 = EmitGlsl<GLSLstd450SAbs, IR::Type::U32, uint32_t>;
EMIT_BINARY(ShiftLeftLogical32, OpShiftLeftLogical, U32)
EMIT_BINARY(ShiftRightLogical32, OpShiftRightLogical, U32)
EMIT_BINARY(ShiftRightArithmetic32, OpShiftRightArithmetic, U32)
template <spv::Op opcode>
uint32_t EmitShift64(ValueEmitContext& ctx, uint32_t value, IR::Value shift) {
	shift = shift.Resolve();
	if (shift.IsImmediate()) {
		const auto amount = shift.U32() & 63u;
		return amount == 0u ? value
		                    : Binary(ctx.state, opcode, TypeU64(ctx.state), value,
		                             ConstantU32(ctx.state, amount));
	}
	return Binary(ctx.state, opcode, TypeU64(ctx.state), value,
	              EmitAndConstant(ctx.state, ctx.Def(shift), 63u));
}
inline constexpr auto EmitShiftLeftLogical64     = EmitShift64<spv::OpShiftLeftLogical>;
inline constexpr auto EmitShiftRightLogical64    = EmitShift64<spv::OpShiftRightLogical>;
inline constexpr auto EmitShiftRightArithmetic64 = EmitShift64<spv::OpShiftRightArithmetic>;
EMIT_BINARY(BitwiseAnd32, OpBitwiseAnd, U32)
EMIT_BINARY(BitwiseOr32, OpBitwiseOr, U32)
EMIT_BINARY(BitwiseXor32, OpBitwiseXor, U32)
EMIT_UNARY(BitwiseNot32, OpNot, U32)
EMIT_BINARY(BitwiseAnd64, OpBitwiseAnd, U64)
EMIT_NATIVE(BitReverse32, OpBitReverse, U32, uint32_t)
EMIT_NATIVE(BitCount32, OpBitCount, U32, uint32_t)
inline constexpr auto EmitFindILsb32 = EmitGlsl<GLSLstd450FindILsb, IR::Type::U32, uint32_t>;
inline constexpr auto EmitFindUMsb32 = EmitGlsl<GLSLstd450FindUMsb, IR::Type::U32, uint32_t>;
inline constexpr auto EmitSMin32 = EmitGlsl<GLSLstd450SMin, IR::Type::U32, uint32_t, uint32_t>;
inline constexpr auto EmitSMax32 = EmitGlsl<GLSLstd450SMax, IR::Type::U32, uint32_t, uint32_t>;
inline constexpr auto EmitUMin32 = EmitGlsl<GLSLstd450UMin, IR::Type::U32, uint32_t, uint32_t>;
inline constexpr auto EmitUMax32 = EmitGlsl<GLSLstd450UMax, IR::Type::U32, uint32_t, uint32_t>;
uint32_t EmitSMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitSMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitUMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitUMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitSMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitUMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
EMIT_BINARY(SLessThan32, OpSLessThan, U1)
EMIT_BINARY(ULessThan32, OpULessThan, U1)
EMIT_BINARY(IEqual32, OpIEqual, U1)
EMIT_BINARY(SLessThanEqual32, OpSLessThanEqual, U1)
EMIT_BINARY(ULessThanEqual32, OpULessThanEqual, U1)
EMIT_BINARY(SGreaterThan32, OpSGreaterThan, U1)
EMIT_BINARY(UGreaterThan32, OpUGreaterThan, U1)
EMIT_BINARY(INotEqual32, OpINotEqual, U1)
EMIT_BINARY(SGreaterThanEqual32, OpSGreaterThanEqual, U1)
EMIT_BINARY(UGreaterThanEqual32, OpUGreaterThanEqual, U1)
EMIT_BINARY(IEqual64, OpIEqual, U1)
EMIT_BINARY(INotEqual64, OpINotEqual, U1)
EMIT_BINARY(ULessThan64, OpULessThan, U1)
EMIT_BINARY(SLessThan64, OpSLessThan, U1)
EMIT_BINARY(SLessThanEqual64, OpSLessThanEqual, U1)
EMIT_BINARY(ULessThanEqual64, OpULessThanEqual, U1)
EMIT_BINARY(UGreaterThanEqual64, OpUGreaterThanEqual, U1)
EMIT_BINARY(UGreaterThan64, OpUGreaterThan, U1)
EMIT_BINARY(LogicalOr, OpLogicalOr, U1)
EMIT_BINARY(LogicalAnd, OpLogicalAnd, U1)
EMIT_NATIVE(LogicalXor, OpLogicalNotEqual, U1, uint32_t, uint32_t)
EMIT_UNARY(LogicalNot, OpLogicalNot, U1)
inline constexpr double kMinNormalF32 = static_cast<double>(std::bit_cast<float>(0x00800000u));

inline bool MayBeF32Denorm(IR::Value value, uint32_t depth = 0u) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		const auto magnitude = std::bit_cast<uint32_t>(value.F32Value()) & 0x7fffffffu;
		return magnitude != 0u && magnitude < 0x00800000u;
	}
	double lo = 0.0;
	double hi = 0.0;
	if (TryF32Range(value, lo, hi, depth) && (lo >= kMinNormalF32 || hi <= -kMinNormalF32)) {
		return false;
	}
	if (depth >= 4u) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return true;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::ConvertF32S32:
		case IR::ValueOpcode::ConvertF32U32:
		case IR::ValueOpcode::ConvertF32F16:
		case IR::ValueOpcode::ConvertF32F16Lane:
		case IR::ValueOpcode::ConvertF32F64:
		case IR::ValueOpcode::FPFloor32:
		case IR::ValueOpcode::FPCeil32:
		case IR::ValueOpcode::FPTrunc32:
		case IR::ValueOpcode::FPRoundEven32:
			return false;
		case IR::ValueOpcode::FPAbs32:
		case IR::ValueOpcode::FPNeg32:
		case IR::ValueOpcode::FPSaturate32:
			return MayBeF32Denorm(inst->Arg(0), depth + 1u);
		case IR::ValueOpcode::FPMin32:
		case IR::ValueOpcode::FPMax32:
			return MayBeF32Denorm(inst->Arg(0), depth + 1u) ||
			       MayBeF32Denorm(inst->Arg(1), depth + 1u);
		case IR::ValueOpcode::FPMinTri32:
		case IR::ValueOpcode::FPMaxTri32:
		case IR::ValueOpcode::FPMedTri32:
			return MayBeF32Denorm(inst->Arg(0), depth + 1u) ||
			       MayBeF32Denorm(inst->Arg(1), depth + 1u) ||
			       MayBeF32Denorm(inst->Arg(2), depth + 1u);
		case IR::ValueOpcode::SelectF32:
			return MayBeF32Denorm(inst->Arg(1), depth + 1u) ||
			       MayBeF32Denorm(inst->Arg(2), depth + 1u);
		case IR::ValueOpcode::BitCastF32U32: {
			const auto* inner = inst->Arg(0).Resolve().TryInstruction();
			return inner == nullptr || inner->GetOpcode() != IR::ValueOpcode::BitCastU32F32 ||
			       MayBeF32Denorm(inner->Arg(0), depth + 1u);
		}
		default:
			return true;
	}
}

inline uint32_t EmitFlushedF32Operand(ValueEmitContext& ctx, const IR::Inst& inst, size_t index) {
	const auto value = inst.Arg(index).Resolve();
	if (!ctx.state.profile.relaxed_float && value.IsImmediate()) {
		const auto bits = std::bit_cast<uint32_t>(value.F32Value());
		return ConstantF32(ctx.state, (bits & 0x7fffffffu) < 0x00800000u ? bits & 0x80000000u : bits);
	}
	const auto id = ctx.Arg(inst, index);
	return MayBeF32Denorm(value) ? EmitFlushF32DenormToSignedZero(ctx.state, id) : id;
}

template <spv::Op opcode>
consteval spv::Op SwapFloatCompareOp() {
	if constexpr (opcode == spv::OpFOrdLessThan) return spv::OpFOrdGreaterThan;
	else if constexpr (opcode == spv::OpFOrdLessThanEqual) return spv::OpFOrdGreaterThanEqual;
	else if constexpr (opcode == spv::OpFOrdGreaterThan) return spv::OpFOrdLessThan;
	else if constexpr (opcode == spv::OpFOrdGreaterThanEqual) return spv::OpFOrdLessThanEqual;
	else if constexpr (opcode == spv::OpFUnordLessThan) return spv::OpFUnordGreaterThan;
	else if constexpr (opcode == spv::OpFUnordLessThanEqual) return spv::OpFUnordGreaterThanEqual;
	else if constexpr (opcode == spv::OpFUnordGreaterThan) return spv::OpFUnordLessThan;
	else if constexpr (opcode == spv::OpFUnordGreaterThanEqual) return spv::OpFUnordLessThanEqual;
	else return opcode;
}

template <spv::Op opcode>
uint32_t EmitFloatCompareZero32(EmitterState& state, uint32_t value) {
	constexpr uint32_t PosMinBits = 0x00800000u;
	constexpr uint32_t NegMinBits = 0x80800000u;
	if constexpr (opcode == spv::OpFOrdLessThan) {
		return Binary(state, spv::OpFOrdLessThanEqual, TypeBool(state), value,
		              ConstantF32(state, NegMinBits));
	} else if constexpr (opcode == spv::OpFOrdLessThanEqual) {
		return Binary(state, spv::OpFOrdLessThan, TypeBool(state), value,
		              ConstantF32(state, PosMinBits));
	} else if constexpr (opcode == spv::OpFOrdGreaterThan) {
		return Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state), value,
		              ConstantF32(state, PosMinBits));
	} else if constexpr (opcode == spv::OpFOrdGreaterThanEqual) {
		return Binary(state, spv::OpFOrdGreaterThan, TypeBool(state), value,
		              ConstantF32(state, NegMinBits));
	} else if constexpr (opcode == spv::OpFUnordLessThan) {
		return Binary(state, spv::OpFUnordLessThanEqual, TypeBool(state), value,
		              ConstantF32(state, NegMinBits));
	} else if constexpr (opcode == spv::OpFUnordLessThanEqual) {
		return Binary(state, spv::OpFUnordLessThan, TypeBool(state), value,
		              ConstantF32(state, PosMinBits));
	} else if constexpr (opcode == spv::OpFUnordGreaterThan) {
		return Binary(state, spv::OpFUnordGreaterThanEqual, TypeBool(state),
		              value, ConstantF32(state, PosMinBits));
	} else if constexpr (opcode == spv::OpFUnordGreaterThanEqual) {
		return Binary(state, spv::OpFUnordGreaterThan, TypeBool(state), value,
		              ConstantF32(state, NegMinBits));
	} else {
		const auto magnitude = EmitFAbsValue(state, value);
		if constexpr (opcode == spv::OpFOrdEqual) {
			return Binary(state, spv::OpFOrdLessThan, TypeBool(state), magnitude,
			              ConstantF32(state, PosMinBits));
		} else if constexpr (opcode == spv::OpFUnordEqual) {
			return Binary(state, spv::OpFUnordLessThan, TypeBool(state), magnitude,
			              ConstantF32(state, PosMinBits));
		} else if constexpr (opcode == spv::OpFOrdNotEqual) {
			return Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state),
			              magnitude, ConstantF32(state, PosMinBits));
		} else {
			return Binary(state, spv::OpFUnordGreaterThanEqual, TypeBool(state),
			              magnitude, ConstantF32(state, PosMinBits));
		}
	}
}

template <spv::Op opcode>
uint32_t EmitFloatCompare32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool flush = inst.Flags<IR::FPCompareFlags>().flush_input_denorms;
	const auto lhs   = inst.Arg(0).Resolve();
	const auto rhs   = inst.Arg(1).Resolve();
	const auto is_zero_or_denorm_imm = [](IR::Value value) {
		return value.IsImmediate() &&
		       (std::bit_cast<uint32_t>(value.F32Value()) & 0x7fffffffu) < 0x00800000u;
	};
	if (flush && !ctx.state.profile.relaxed_float) {
		if (!lhs.IsImmediate() && is_zero_or_denorm_imm(rhs) && MayBeF32Denorm(lhs)) {
			return EmitFloatCompareZero32<opcode>(ctx.state, ctx.Arg(inst, 0));
		}
		if (is_zero_or_denorm_imm(lhs) && !rhs.IsImmediate() && MayBeF32Denorm(rhs)) {
			return EmitFloatCompareZero32<SwapFloatCompareOp<opcode>()>(ctx.state,
			                                                            ctx.Arg(inst, 1));
		}
	}
	const auto nonzero_normal = [&](size_t index) {
		const auto value = inst.Arg(index).Resolve();
		if (value.IsImmediate()) {
			return (std::bit_cast<uint32_t>(value.F32Value()) & 0x7fffffffu) >= 0x00800000u;
		}
		double lo = 0.0;
		double hi = 0.0;
		return TryF32Range(value, lo, hi) && (lo >= kMinNormalF32 || hi <= -kMinNormalF32);
	};
	const bool flush_values = flush && !nonzero_normal(0) && !nonzero_normal(1);
	const auto operand = [&](size_t index) {
		const auto value = inst.Arg(index).Resolve();
		if (flush && value.IsImmediate()) {
			const auto bits = std::bit_cast<uint32_t>(value.F32Value());
			return ConstantF32(ctx.state, (bits & 0x7fffffffu) < 0x00800000u
			                                  ? bits & 0x80000000u : bits);
		}
		const auto id = ctx.Arg(inst, index);
		return flush_values && MayBeF32Denorm(value)
		           ? EmitFlushF32DenormToSignedZero(ctx.state, id)
		           : id;
	};
	return Binary(ctx.state, opcode, TypeBool(ctx.state), operand(0), operand(1));
}
inline constexpr auto EmitFPOrdEqual32 = EmitFloatCompare32<spv::OpFOrdEqual>;
EMIT_NATIVE(FPOrdEqual64, OpFOrdEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPOrdLessThanEqual64, OpFOrdLessThanEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPOrdGreaterThanEqual64, OpFOrdGreaterThanEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPOrdNotEqual64, OpFOrdNotEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPOrdLessThan64, OpFOrdLessThan, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPOrdGreaterThan64, OpFOrdGreaterThan, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordEqual64, OpFUnordEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordNotEqual64, OpFUnordNotEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordLessThan64, OpFUnordLessThan, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordGreaterThan64, OpFUnordGreaterThan, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordLessThanEqual64, OpFUnordLessThanEqual, U1, uint32_t, uint32_t)
EMIT_NATIVE(FPUnordGreaterThanEqual64, OpFUnordGreaterThanEqual, U1, uint32_t, uint32_t)
inline constexpr auto EmitFPUnordEqual32 = EmitFloatCompare32<spv::OpFUnordEqual>;
inline constexpr auto EmitFPOrdNotEqual32 = EmitFloatCompare32<spv::OpFOrdNotEqual>;
inline constexpr auto EmitFPUnordNotEqual32 = EmitFloatCompare32<spv::OpFUnordNotEqual>;
inline constexpr auto EmitFPOrdLessThan32 = EmitFloatCompare32<spv::OpFOrdLessThan>;
inline constexpr auto EmitFPUnordLessThan32 = EmitFloatCompare32<spv::OpFUnordLessThan>;
inline constexpr auto EmitFPOrdGreaterThan32 = EmitFloatCompare32<spv::OpFOrdGreaterThan>;
inline constexpr auto EmitFPUnordGreaterThan32 = EmitFloatCompare32<spv::OpFUnordGreaterThan>;
inline constexpr auto EmitFPOrdLessThanEqual32 = EmitFloatCompare32<spv::OpFOrdLessThanEqual>;
inline constexpr auto EmitFPUnordLessThanEqual32 = EmitFloatCompare32<spv::OpFUnordLessThanEqual>;
inline constexpr auto EmitFPOrdGreaterThanEqual32 = EmitFloatCompare32<spv::OpFOrdGreaterThanEqual>;
inline constexpr auto EmitFPUnordGreaterThanEqual32 = EmitFloatCompare32<spv::OpFUnordGreaterThanEqual>;
EMIT_NATIVE(FPIsNan32, OpIsNan, U1, uint32_t)
EMIT_NATIVE(FPIsNan64, OpIsNan, U1, uint32_t)
inline constexpr auto EmitFPCmpClass32 = EmitClassMaskF32;
inline constexpr auto EmitFPCmpClass16 = EmitClassMaskF16;
EMIT_NATIVE(FPAdd32, OpFAdd, F32, uint32_t, uint32_t)
EMIT_NATIVE(FPSub32, OpFSub, F32, uint32_t, uint32_t)
EMIT_NATIVE(FPMul32, OpFMul, F32, uint32_t, uint32_t)
EMIT_NATIVE(FPAdd64, OpFAdd, F64, uint32_t, uint32_t)
EMIT_NATIVE(FPMul64, OpFMul, F64, uint32_t, uint32_t)
inline constexpr auto EmitFPFma64 =
    EmitGlsl<GLSLstd450Fma, IR::Type::F64, uint32_t, uint32_t, uint32_t>;
uint32_t              EmitFPRecip64(EmitterState& state, uint32_t arg0);
inline constexpr auto EmitFPRecipSqrt64 = EmitGlsl<GLSLstd450InverseSqrt, IR::Type::F64, uint32_t>;
uint32_t EmitFPFma32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitFPMad32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitFPMin32(ValueEmitContext& ctx, IR::Value arg0, IR::Value arg1);
uint32_t EmitFPMax32(ValueEmitContext& ctx, IR::Value arg0, IR::Value arg1);
uint32_t EmitPackedFPAdd16x2(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitPackedFPMul16x2(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitPackedFPFma16x2(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitPackedFPMin16x2(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitPackedFPMax16x2(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitExtractF16Lane(EmitterState& state, uint32_t bits, IR::Value lane);
uint32_t EmitInsertF16Lane(EmitterState& state, uint32_t bits, uint32_t value, IR::Value lane);
uint32_t EmitFPAdd16(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPSub16(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPMul16(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPFma16(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2);
uint32_t EmitFPMin16(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPMax16(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPAbs16(EmitterState& state, uint32_t arg0);
uint32_t EmitFPNeg16(EmitterState& state, uint32_t arg0);
uint32_t EmitFPMin64(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPMax64(EmitterState& state, uint32_t arg0, uint32_t arg1);
uint32_t EmitFPMinTri32(ValueEmitContext& ctx, IR::Value arg0, IR::Value arg1, IR::Value arg2);
uint32_t EmitFPMaxTri32(ValueEmitContext& ctx, IR::Value arg0, IR::Value arg1, IR::Value arg2);
uint32_t EmitFPMedTri32(ValueEmitContext& ctx, IR::Value arg0, IR::Value arg1, IR::Value arg2);
uint32_t EmitFPRecip32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t EmitFPRecipIFlag32(EmitterState& state, uint32_t arg0);
uint32_t EmitFPRecipSqrt32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t EmitFPSqrt(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t EmitFPExp2(EmitterState& state, uint32_t arg0);
uint32_t EmitFPLog2(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t EmitFPLdexp(EmitterState& state, uint32_t arg0, uint32_t arg1);
inline constexpr auto EmitFPRoundEven32 = EmitGlsl<GLSLstd450RoundEven, IR::Type::F32, uint32_t>;
inline constexpr auto EmitFPFloor32     = EmitGlsl<GLSLstd450Floor, IR::Type::F32, uint32_t>;
inline constexpr auto EmitFPCeil32      = EmitGlsl<GLSLstd450Ceil, IR::Type::F32, uint32_t>;
inline constexpr auto EmitFPTrunc32     = EmitGlsl<GLSLstd450Trunc, IR::Type::F32, uint32_t>;
inline constexpr auto EmitFPFloor64     = EmitGlsl<GLSLstd450Floor, IR::Type::F64, uint32_t>;
inline constexpr auto EmitFPCeil64      = EmitGlsl<GLSLstd450Ceil, IR::Type::F64, uint32_t>;
inline constexpr auto EmitFPTrunc64     = EmitGlsl<GLSLstd450Trunc, IR::Type::F64, uint32_t>;
inline constexpr auto EmitFPFract32     = EmitGlsl<GLSLstd450Fract, IR::Type::F32, uint32_t>;
inline constexpr auto EmitFPFract64     = EmitGlsl<GLSLstd450Fract, IR::Type::F64, uint32_t>;
uint32_t              EmitFPSin(EmitterState& state, uint32_t arg0);
uint32_t              EmitFPCos(EmitterState& state, uint32_t arg0);
#undef EMIT_NATIVE

void                  EmitVoid(ValueEmitContext&);
inline constexpr auto EmitReference    = EmitVoid;
inline constexpr auto EmitReferenceU32 = EmitVoid;
inline constexpr auto EmitControlNop   = EmitVoid;
inline constexpr auto EmitSendmsg      = EmitVoid;
inline constexpr auto EmitTtraceData   = EmitVoid;
inline constexpr auto EmitInstPrefetch = EmitVoid;
void                  EmitBarrier(EmitterState& state);
void                  EmitStoreCompletion(EmitterState& state);
void                  EmitDataCacheInvalidate(EmitterState& state);
void                  EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitMeshDrawParameter(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetDrawWord(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetTessellationAttribute(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitSetTessellationAttribute(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetUserData(EmitterState& state, IR::ScalarReg reg);
uint32_t              EmitGetDispatchThreadExtent(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetBuiltin(ValueEmitContext& ctx, IR::Value kind, IR::Value index);
uint32_t              EmitUndefU1(EmitterState& state, const IR::Inst& inst);
inline constexpr auto EmitUndefU32 = EmitUndefU1;
uint32_t              EmitDppMoveU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitDppUpdateU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitWqmU64(EmitterState& state, uint32_t value);
uint32_t              EmitLaneId(EmitterState& state);
uint32_t              EmitBallot(ValueEmitContext& ctx, IR::Value predicate);
uint32_t              EmitLiveMask(EmitterState& state);
uint32_t              EmitConditionRef(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitReadFirstLane(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitReadLane(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitSubgroupUMinU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitSubgroupUMaxU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitSubgroupOrU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitWriteLane(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitPermlane16U32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetAttribute(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetAttributeF16(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetInterpolationParameter(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitSetAttribute(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitGetShaderBase(ValueEmitContext& ctx);
uint32_t              EmitReadCallWord(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitReadRealtimeClock(ValueEmitContext& ctx, const IR::Inst& inst);
inline constexpr auto EmitGetSrtResource     = EmitVoid;
inline constexpr auto EmitGetBufferResource  = EmitGetSrtResource;
uint32_t              EmitGetBufferResourceIndex(ValueEmitContext& ctx, const IR::Inst& inst);
inline constexpr auto EmitGetAddressResource = EmitGetSrtResource;
inline constexpr auto EmitGetScratchResource = EmitGetSrtResource;
inline constexpr auto EmitGetImageResource   = EmitGetSrtResource;
inline constexpr auto EmitGetSamplerResource = EmitGetSrtResource;
inline constexpr auto EmitMakeImageAddress   = EmitGetSrtResource;
void                  EmitLoadMemory(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitStoreMemory(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitAtomic32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBufferAtomic64(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitSharedAtomic64(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitSharedAtomicMaskedOr32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBufferFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitSharedFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitSharedIncDec(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitAppendConsume(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitPermuteU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBpermuteU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitReadConst(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitReadConstBuffer(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitLoadDeviceAddressU32(ValueEmitContext& ctx, const IR::Inst& inst);
inline constexpr auto EmitLoadAddressU8         = EmitLoadMemory;
inline constexpr auto EmitLoadAddressU16        = EmitLoadMemory;
inline constexpr auto EmitLoadAddressU32        = EmitLoadMemory;
inline constexpr auto EmitStoreAddressU8        = EmitStoreMemory;
inline constexpr auto EmitStoreAddressU16       = EmitStoreMemory;
inline constexpr auto EmitStoreAddressU32       = EmitStoreMemory;
inline constexpr auto EmitLoadBufferU8          = EmitLoadMemory;
inline constexpr auto EmitLoadBufferU16         = EmitLoadMemory;
inline constexpr auto EmitLoadBufferU32         = EmitLoadMemory;
inline constexpr auto EmitLoadBufferU32x2       = EmitLoadMemory;
inline constexpr auto EmitLoadBufferU32x3       = EmitLoadMemory;
inline constexpr auto EmitLoadBufferU32x4       = EmitLoadMemory;
inline constexpr auto EmitStoreBufferU8         = EmitStoreMemory;
inline constexpr auto EmitStoreBufferU16        = EmitStoreMemory;
inline constexpr auto EmitStoreBufferU32        = EmitStoreMemory;
inline constexpr auto EmitStoreBufferU32x2      = EmitStoreMemory;
inline constexpr auto EmitStoreBufferU32x3      = EmitStoreMemory;
inline constexpr auto EmitStoreBufferU32x4      = EmitStoreMemory;
inline constexpr auto EmitBufferAtomicSwap32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicCmpSwap32 = EmitAtomic32;
inline constexpr auto EmitBufferAtomicSwap64    = EmitBufferAtomic64;
inline constexpr auto EmitBufferAtomicIAdd32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicISub32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicSMin32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicUMin32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicUMin64    = EmitBufferAtomic64;
inline constexpr auto EmitBufferAtomicSMax32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicUMax32    = EmitAtomic32;
inline constexpr auto EmitBufferAtomicAnd32     = EmitAtomic32;
inline constexpr auto EmitBufferAtomicAnd64     = EmitBufferAtomic64;
inline constexpr auto EmitBufferAtomicIAdd64    = EmitBufferAtomic64;
inline constexpr auto EmitBufferAtomicOr32      = EmitAtomic32;
inline constexpr auto EmitBufferAtomicOr64      = EmitBufferAtomic64;
inline constexpr auto EmitBufferAtomicXor32     = EmitAtomic32;
inline constexpr auto EmitBufferAtomicFMin32    = EmitBufferFloatAtomic;
inline constexpr auto EmitBufferAtomicFMax32    = EmitBufferFloatAtomic;
inline constexpr auto EmitLoadSharedU8          = EmitLoadMemory;
inline constexpr auto EmitLoadSharedU16         = EmitLoadMemory;
inline constexpr auto EmitLoadSharedU32         = EmitLoadMemory;
inline constexpr auto EmitLoadSharedU32x2       = EmitLoadMemory;
inline constexpr auto EmitLoadSharedU32x3       = EmitLoadMemory;
inline constexpr auto EmitLoadSharedU32x4       = EmitLoadMemory;
inline constexpr auto EmitWriteSharedU8         = EmitStoreMemory;
inline constexpr auto EmitWriteSharedU16        = EmitStoreMemory;
inline constexpr auto EmitWriteSharedU32        = EmitStoreMemory;
inline constexpr auto EmitWriteSharedU32x2      = EmitStoreMemory;
inline constexpr auto EmitWriteSharedU32x3      = EmitStoreMemory;
inline constexpr auto EmitWriteSharedU32x4      = EmitStoreMemory;
inline constexpr auto EmitSharedAtomicFMin32    = EmitSharedFloatAtomic;
inline constexpr auto EmitSharedAtomicFMax32    = EmitSharedFloatAtomic;
inline constexpr auto EmitSharedAtomicSwap32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicIAdd32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicIAdd64    = EmitSharedAtomic64;
inline constexpr auto EmitSharedAtomicISub32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicInc32     = EmitSharedIncDec;
inline constexpr auto EmitSharedAtomicDec32     = EmitSharedIncDec;
inline constexpr auto EmitSharedAtomicSMin32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicUMin32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicSMax32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicUMax64    = EmitSharedAtomic64;
inline constexpr auto EmitSharedAtomicCmpSwap32 = EmitAtomic32;
inline constexpr auto EmitSharedAtomicCmpSwap64 = EmitSharedAtomic64;
inline constexpr auto EmitSharedAtomicUMax32    = EmitAtomic32;
inline constexpr auto EmitSharedAtomicAnd32     = EmitAtomic32;
inline constexpr auto EmitSharedAtomicOr32      = EmitAtomic32;
inline constexpr auto EmitSharedAtomicOr64      = EmitSharedAtomic64;
inline constexpr auto EmitSharedAtomicXor32     = EmitAtomic32;
inline constexpr auto EmitDataAppend            = EmitAppendConsume;
inline constexpr auto EmitDataConsume           = EmitAppendConsume;
uint32_t              EmitSwizzleU32(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitLoadRelativeVgpr(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitStoreRelativeVgpr(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitImage(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBvhIntersect(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBvhOracle(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBvh8Intersect(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBvh8Extract(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitBvhStack(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryValid(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitRayQueryInitialize(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryProceed(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryCandidate(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryCandidateInstance(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryCandidateFrontFace(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitRayQueryConfirm(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryInit(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryNext(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryMatch(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQuerySelectedLeaf(ValueEmitContext& ctx, const IR::Inst& inst);
uint32_t              EmitRayQueryResult(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitRayQueryMark(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitLoopGuardMark(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitRayQueryAlpha(ValueEmitContext& ctx, const IR::Inst& inst);
void                  EmitRayQueryAlphaDistance(ValueEmitContext& ctx, const IR::Inst& inst);
inline constexpr auto EmitImageQueryDimensions = EmitImage;
inline constexpr auto EmitImageQueryLod        = EmitImage;
inline constexpr auto EmitImageRead            = EmitImage;
inline constexpr auto EmitImageWrite           = EmitImage;
inline constexpr auto EmitImageSampleRaw       = EmitImage;
inline constexpr auto EmitImageGatherRaw       = EmitImage;
inline constexpr auto EmitImageAtomicCompareSwap32 = EmitImage;
inline constexpr auto EmitImageAtomicSwap32    = EmitImage;
inline constexpr auto EmitImageAtomicSwap64    = EmitImage;
inline constexpr auto EmitImageAtomicIAdd32    = EmitImage;
inline constexpr auto EmitImageAtomicIAdd64    = EmitImage;
inline constexpr auto EmitImageAtomicSMin32    = EmitImage;
inline constexpr auto EmitImageAtomicUMin32    = EmitImage;
inline constexpr auto EmitImageAtomicUMin64    = EmitImage;
inline constexpr auto EmitImageAtomicSMax32    = EmitImage;
inline constexpr auto EmitImageAtomicUMax32    = EmitImage;
inline constexpr auto EmitImageAtomicUMax64    = EmitImage;
inline constexpr auto EmitImageAtomicAnd32     = EmitImage;
inline constexpr auto EmitImageAtomicAnd64     = EmitImage;
inline constexpr auto EmitImageAtomicOr32      = EmitImage;
inline constexpr auto EmitImageAtomicOr64      = EmitImage;
inline constexpr auto EmitImageAtomicXor32     = EmitImage;
inline constexpr auto EmitImageAtomicXor64     = EmitImage;
inline constexpr auto EmitImageAtomicFMin32    = EmitImage;
inline constexpr auto EmitImageAtomicFMax32    = EmitImage;
void                  EmitUnreachable(ValueEmitContext& ctx, const IR::Inst& inst);
inline constexpr auto EmitPhi                        = EmitUnreachable;
inline constexpr auto EmitTessellationBase           = EmitUnreachable;
inline constexpr auto EmitGetThreadBitScalarRegister = EmitUnreachable;
inline constexpr auto EmitSetThreadBitScalarRegister = EmitUnreachable;
inline constexpr auto EmitGetScalarMaskTag           = EmitUnreachable;
inline constexpr auto EmitSetScalarMaskTag           = EmitUnreachable;
inline constexpr auto EmitGetScalarRegister          = EmitUnreachable;
inline constexpr auto EmitSetScalarRegister          = EmitUnreachable;
inline constexpr auto EmitGetVectorRegister          = EmitUnreachable;
inline constexpr auto EmitSetVectorRegister          = EmitUnreachable;
inline constexpr auto EmitGetGotoVariable            = EmitUnreachable;
inline constexpr auto EmitSetGotoVariable            = EmitUnreachable;
inline constexpr auto EmitGetScc                     = EmitUnreachable;
inline constexpr auto EmitSetScc                     = EmitUnreachable;
inline constexpr auto EmitGetExec                    = EmitUnreachable;
inline constexpr auto EmitSetExec                    = EmitUnreachable;
inline constexpr auto EmitGetExecLo                  = EmitUnreachable;
inline constexpr auto EmitSetExecLo                  = EmitUnreachable;
inline constexpr auto EmitGetExecHi                  = EmitUnreachable;
inline constexpr auto EmitSetExecHi                  = EmitUnreachable;
inline constexpr auto EmitGetVcc                     = EmitUnreachable;
inline constexpr auto EmitSetVcc                     = EmitUnreachable;
inline constexpr auto EmitGetVccLo                   = EmitUnreachable;
inline constexpr auto EmitSetVccLo                   = EmitUnreachable;
inline constexpr auto EmitGetVccHi                   = EmitUnreachable;
inline constexpr auto EmitSetVccHi                   = EmitUnreachable;
inline constexpr auto EmitGetM0                      = EmitUnreachable;
inline constexpr auto EmitSetM0                      = EmitUnreachable;

}
