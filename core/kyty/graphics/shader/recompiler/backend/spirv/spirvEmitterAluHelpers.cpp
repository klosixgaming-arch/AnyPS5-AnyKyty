#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <array>
#include <bit>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

uint32_t EmitAndConstant(EmitterState& state, uint32_t value, uint32_t mask) {
	const auto ret = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), ret, value,
	                          ConstantU32(state, mask));
	return ret;
}

uint32_t EmitCompareU32Constant(EmitterState& state, spv::Op opcode, uint32_t value,
                                uint32_t constant) {
	const auto ret = state.builder.AllocateId();
	state.builder.AddFunction(opcode, TypeBool(state), ret, value, ConstantU32(state, constant));
	return ret;
}

F32Class EmitClassifyF32Bits(EmitterState& state, uint32_t bits) {
	const auto abs_bits = EmitAndConstant(state, bits, 0x7fffffffu);
	return {EmitCompareU32Constant(state, spv::OpUGreaterThan, abs_bits, 0x7f800000u),
	        EmitCompareU32Constant(state, spv::OpIEqual, abs_bits, 0)};
}

static uint32_t EmitClassMaskBits(EmitterState& state, uint32_t bits, uint32_t mask, bool half) {
	const uint32_t top       = half ? 0x7fffu : 0x7fffffffu;
	const uint32_t inf       = half ? 0x7c00u : 0x7f800000u;
	const uint32_t quiet     = half ? 0x7e00u : 0x7fc00000u;
	const uint32_t normal    = half ? 0x0400u : 0x00800000u;
	const auto     magnitude = EmitAndConstant(state, bits, top);
	const auto     step      = [&](spv::Op opcode, uint32_t limit) {
		return Select(state, TypeU32(state),
		              EmitCompareU32Constant(state, opcode, magnitude, limit),
		              ConstantU32(state, 1), ConstantU32(state, 0));
	};
	const auto kind = EmitAddU32(
	    state, EmitAddU32(state, step(spv::OpINotEqual, 0), step(spv::OpUGreaterThanEqual, normal)),
	    step(spv::OpUGreaterThanEqual, inf));
	const auto negative =
	    EmitCompareU32Constant(state, spv::OpINotEqual, EmitAndConstant(state, bits, top + 1u), 0);
	const auto finite =
	    Select(state, TypeU32(state), negative,
	           Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 5), kind),
	           EmitAddU32(state, kind, ConstantU32(state, 6)));
	const auto nan = EmitCompareU32Constant(state, spv::OpUGreaterThan, magnitude, inf);
	const auto index =
	    Select(state, TypeU32(state), nan, step(spv::OpUGreaterThanEqual, quiet), finite);
	const auto selected = EmitAndConstant(
	    state, Binary(state, spv::OpShiftRightLogical, TypeU32(state), mask, index), 1);
	return EmitCompareU32Constant(state, spv::OpINotEqual, selected, 0);
}

static uint32_t EmitConstantClassMask(EmitterState& state, uint32_t bits, uint32_t mask,
                                      bool half) {
	const uint32_t inf    = half ? 0x7c00u : 0x7f800000u;
	const uint32_t quiet  = half ? 0x7e00u : 0x7fc00000u;
	const uint32_t top    = half ? 0x7fffu : 0x7fffffffu;
	const uint32_t normal = half ? 0x0400u : 0x00800000u;

	const std::array<std::array<uint32_t, 2>, 6> ranges {{{0, 0},
	                                                      {1, normal - 1},
	                                                      {normal, inf - 1},
	                                                      {inf, inf},
	                                                      {inf + 1, quiet - 1},
	                                                      {quiet, top}}};
	static constexpr std::array<uint32_t, 6> negative {5, 4, 3, 2, 0, 1};
	static constexpr std::array<uint32_t, 6> positive {6, 7, 8, 9, 0, 1};

	const auto magnitude = EmitAndConstant(state, bits, top);
	const auto selected  = [&](const std::array<uint32_t, 6>& classes) {
		uint32_t match = 0;
		for (size_t first = 0; first < ranges.size(); first++) {
			if ((mask >> classes[first] & 1u) == 0) continue;
			auto last = first;
			while (last + 1 < ranges.size() && (mask >> classes[last + 1] & 1u) != 0)
				last++;
			const auto lo   = ranges[first][0];
			const auto hi   = ranges[last][1];
			uint32_t   test = ConstantBool(state, true);
			if (lo == hi) {
				test = EmitCompareU32Constant(state, spv::OpIEqual, magnitude, lo);
			} else if (lo != 0 && hi != top) {
				test = EmitLogicalAndBool(
				    state, EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, magnitude, lo),
				    EmitCompareU32Constant(state, spv::OpULessThanEqual, magnitude, hi));
			} else if (lo != 0) {
				test = EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, magnitude, lo);
			} else if (hi != top) {
				test = EmitCompareU32Constant(state, spv::OpULessThanEqual, magnitude, hi);
			}
			match = match == 0 ? test : EmitLogicalOrBool(state, match, test);
			first = last;
		}
		return match == 0 ? ConstantBool(state, false) : match;
	};
	const auto same_for_both_signs = [&] {
		for (size_t i = 0; i < ranges.size(); i++) {
			if ((mask >> negative[i] & 1u) != (mask >> positive[i] & 1u)) return false;
		}
		return true;
	}();
	if (same_for_both_signs) {
		return selected(positive);
	}
	const auto sign =
	    EmitCompareU32Constant(state, spv::OpINotEqual, EmitAndConstant(state, bits, top + 1u), 0);
	return Select(state, TypeBool(state), sign, selected(negative), selected(positive));
}

static uint32_t EmitClassMask(ValueEmitContext& ctx, uint32_t bits, IR::Value mask, bool half) {
	mask = mask.Resolve();
	if (mask.IsImmediate()) {
		return EmitConstantClassMask(ctx.state, bits, mask.U32() & 0x3ffu, half);
	}
	return EmitClassMaskBits(ctx.state, bits, ctx.Def(mask), half);
}

uint32_t EmitClassMaskF32(ValueEmitContext& ctx, uint32_t value, IR::Value mask) {
	return EmitClassMask(ctx, EmitBitcastF32ToU32(ctx.state, value), mask, false);
}

uint32_t EmitClassMaskF16(ValueEmitContext& ctx, uint32_t bits, IR::Value mask) {
	return EmitClassMask(ctx, bits, mask, true);
}

static uint32_t EmitMinMaxF32(EmitterState& state, uint32_t lhs, uint32_t rhs, uint32_t lhs_bits,
                              uint32_t rhs_bits, bool max_value) {
	const auto both_negative =
	    EmitCompareU32Constant(state, spv::OpSLessThan, EmitAndU32(state, lhs_bits, rhs_bits), 0);
	const auto less = Binary(state, spv::OpSLessThan, TypeBool(state),
	                         max_value ? rhs_bits : lhs_bits, max_value ? lhs_bits : rhs_bits);
	const auto keep_lhs =
	    Binary(state, spv::OpLogicalNotEqual, TypeBool(state), less, both_negative);
	const auto ordered = Select(state, TypeF32(state), keep_lhs, lhs, rhs);
	const auto numeric = Select(state, TypeF32(state),
	                            Unary(state, spv::OpIsNan, TypeBool(state), lhs), rhs, ordered);
	return Select(state, TypeF32(state), Unary(state, spv::OpIsNan, TypeBool(state), rhs), lhs,
	              numeric);
}

static bool TryNonNanF32Bits(IR::Value value, uint32_t& bits) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		if (value.GetType() == IR::Type::F32) {
			bits = std::bit_cast<uint32_t>(value.F32Value());
		} else if (value.GetType() == IR::Type::U32) {
			bits = value.U32();
		} else {
			return false;
		}
		return (bits & 0x7fffffffu) <= 0x7f800000u;
	}
	const auto* inst = value.TryInstruction();
	if (inst != nullptr && inst->GetOpcode() == IR::ValueOpcode::BitCastF32U32) {
		const auto inner = inst->Arg(0).Resolve();
		if (inner.IsImmediate() && inner.GetType() == IR::Type::U32) {
			bits = inner.U32();
			return (bits & 0x7fffffffu) <= 0x7f800000u;
		}
	}
	return false;
}

bool IsKnownNonNanF32(IR::Value value, uint32_t depth) {
	uint32_t bits = 0;
	if (TryNonNanF32Bits(value, bits)) return true;
	const auto* inst = value.Resolve().TryInstruction();
	if (inst == nullptr || depth >= 6u) return false;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::ConvertF32S32:
		case IR::ValueOpcode::ConvertF32U32:
		case IR::ValueOpcode::FPSaturate32:
			return true;
		case IR::ValueOpcode::FPAbs32:
		case IR::ValueOpcode::FPNeg32:
			return IsKnownNonNanF32(inst->Arg(0), depth + 1u);
		case IR::ValueOpcode::FPMin32:
		case IR::ValueOpcode::FPMax32:
			return IsKnownNonNanF32(inst->Arg(0), depth + 1u) ||
			       IsKnownNonNanF32(inst->Arg(1), depth + 1u);
		case IR::ValueOpcode::FPMinTri32:
		case IR::ValueOpcode::FPMaxTri32:
		case IR::ValueOpcode::FPMedTri32:
			return IsKnownNonNanF32(inst->Arg(0), depth + 1u) ||
			       IsKnownNonNanF32(inst->Arg(1), depth + 1u) ||
			       IsKnownNonNanF32(inst->Arg(2), depth + 1u);
		case IR::ValueOpcode::SelectF32:
			return IsKnownNonNanF32(inst->Arg(1), depth + 1u) &&
			       IsKnownNonNanF32(inst->Arg(2), depth + 1u);
		case IR::ValueOpcode::BitCastF32U32: {
			const auto* inner = inst->Arg(0).Resolve().TryInstruction();
			return inner != nullptr && inner->GetOpcode() == IR::ValueOpcode::BitCastU32F32 &&
			       IsKnownNonNanF32(inner->Arg(0), depth + 1u);
		}
		default:
			return false;
	}
}

static uint32_t SortableF32Bits(uint32_t bits) {
	return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

uint32_t EmitMinMaxF32Value(EmitterState& state, uint32_t lhs, uint32_t rhs, bool max_value,
                            bool any_non_nan) {
	if (state.profile.float_min_max != FloatMinMax::Cascade || state.profile.relaxed_float) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, TypeF32(state), result, GlslStd450(state),
		                          max_value ? GLSLstd450NMax : GLSLstd450NMin, lhs, rhs);
		if (state.profile.float_min_max == FloatMinMax::OtherNanSelect &&
		    !state.profile.relaxed_float && !any_non_nan) {
			const auto both_nan = EmitLogicalAndBool(state, Unary(state, spv::OpIsNan, TypeBool(state), lhs),
			                                         Unary(state, spv::OpIsNan, TypeBool(state), rhs));
			return Select(state, TypeF32(state), both_nan, lhs, result);
		}
		return result;
	}
	return EmitMinMaxF32(state, lhs, rhs, EmitBitcastF32ToU32(state, lhs),
	                     EmitBitcastF32ToU32(state, rhs), max_value);
}

static constexpr uint32_t OrderKeyBiasF32 = 0x7fffffu;
static constexpr uint32_t InfinityKeyF32  = 0x7f800000u - OrderKeyBiasF32;

static uint32_t EmitOrderKeyF32(EmitterState& state, uint32_t value) {
	const auto bits = EmitBitcastF32ToU32(state, value);
	const auto sign =
	    Binary(state, spv::OpShiftRightArithmetic, TypeU32(state), bits, ConstantU32(state, 31));
	const auto magnitude_flip =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), sign, ConstantU32(state, 1));
	return Binary(state, spv::OpISub, TypeU32(state),
	              Binary(state, spv::OpBitwiseXor, TypeU32(state), bits, magnitude_flip),
	              ConstantU32(state, OrderKeyBiasF32));
}

static uint32_t EmitSignedMinMaxU32(EmitterState& state, uint32_t lhs, uint32_t rhs,
                                    bool max_value) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeU32(state), result, GlslStd450(state),
	                          max_value ? GLSLstd450SMax : GLSLstd450SMin, lhs, rhs);
	return result;
}

uint32_t EmitFPMedTri32(ValueEmitContext& ctx, IR::Value a_val, IR::Value b_val, IR::Value c_val) {
	auto&      state = ctx.state;
	const auto a     = ctx.Def(a_val);
	const auto b     = ctx.Def(b_val);
	const auto c     = ctx.Def(c_val);
	if (state.profile.relaxed_float) {
		const auto ab = EmitMinMaxF32Value(state, a, b, true, true);
		const auto bc = EmitMinMaxF32Value(state, b, c, true, true);
		const auto ac = EmitMinMaxF32Value(state, a, c, true, true);
		return EmitMinMaxF32Value(state, EmitMinMaxF32Value(state, ab, bc, false, true), ac, false, true);
	}
	if (state.profile.float_min_max != FloatMinMax::Cascade) {
		const std::array<IR::Value, 3> vals {a_val, b_val, c_val};
		const std::array<uint32_t, 3>  ids {a, b, c};
		std::array<bool, 3>            is_const {};
		std::array<uint32_t, 3>        cbits {};
		uint32_t                       const_count = 0;
		for (uint32_t i = 0; i < 3u; ++i) {
			is_const[i] = TryNonNanF32Bits(vals[i], cbits[i]);
			if (is_const[i]) ++const_count;
		}
		if (const_count >= 2u) {
			uint32_t x_idx = 0;
			if (!is_const[0]) x_idx = 0;
			else if (!is_const[1]) x_idx = 1;
			else x_idx = 2;
			const uint32_t i0      = (x_idx + 1u) % 3u;
			const uint32_t i1      = (x_idx + 2u) % 3u;
			const bool     ordered = SortableF32Bits(cbits[i0]) <= SortableF32Bits(cbits[i1]);
			const uint32_t lo_id   = ordered ? ids[i0] : ids[i1];
			const uint32_t hi_id   = ordered ? ids[i1] : ids[i0];
			const auto     clamped_lo = EmitMinMaxF32Value(state, ids[x_idx], lo_id, true, true);
			return EmitMinMaxF32Value(state, clamped_lo, hi_id, false, true);
		}
		std::array<bool, 3> non_nan {};
		uint32_t            non_nan_count = 0;
		for (uint32_t i = 0; i < 3u; ++i) {
			non_nan[i] = is_const[i] || IsKnownNonNanF32(vals[i]);
			if (non_nan[i]) ++non_nan_count;
		}
		if (non_nan_count >= 2u) {
			uint32_t x_idx = 0;
			if (!non_nan[0]) x_idx = 0;
			else if (!non_nan[1]) x_idx = 1;
			else x_idx = 2;
			const uint32_t i0         = (x_idx + 1u) % 3u;
			const uint32_t i1         = (x_idx + 2u) % 3u;
			const auto     lo_id      = EmitMinMaxF32Value(state, ids[i0], ids[i1], false, true);
			const auto     hi_id      = EmitMinMaxF32Value(state, ids[i0], ids[i1], true, true);
			const auto     clamped_lo = EmitMinMaxF32Value(state, ids[x_idx], lo_id, true, true);
			return EmitMinMaxF32Value(state, clamped_lo, hi_id, false, true);
		}
	}
	const auto below = [&](uint32_t lhs, uint32_t rhs) {
		return Binary(state, spv::OpSLessThan, TypeBool(state), lhs, rhs);
	};
	const auto same = [&](uint32_t lhs, uint32_t rhs) {
		return Binary(state, spv::OpLogicalEqual, TypeBool(state), lhs, rhs);
	};
	const auto pick = [&](uint32_t condition, uint32_t lhs, uint32_t rhs) {
		return Select(state, TypeF32(state), condition, lhs, rhs);
	};
	const auto nan_key   = ConstantU32(state, InfinityKeyF32 + 1u);
	const auto below_min = [&](uint32_t key, uint32_t other_key) {
		return below(key, EmitSignedMinMaxU32(state, other_key, nan_key, false));
	};
	const auto a_key      = EmitOrderKeyF32(state, a);
	const auto b_key      = EmitOrderKeyF32(state, b);
	const auto c_key      = EmitOrderKeyF32(state, c);
	const auto take_b     = below_min(b_key, a_key);
	const auto min_ab     = pick(take_b, b, a);
	const auto min_ab_key = Select(state, TypeU32(state), take_b, b_key, a_key);
	const auto min3       = pick(below_min(c_key, min_ab_key), c, min_ab);
	const auto max_key =
	    EmitSignedMinMaxU32(state, EmitSignedMinMaxU32(state, a_key, b_key, true), c_key, true);
	const auto any_nan   = Binary(state, spv::OpSGreaterThan, TypeBool(state), max_key,
	                              ConstantU32(state, InfinityKeyF32));
	const auto a_below_b = below(a_key, b_key);
	const auto median    = pick(same(a_below_b, below(b_key, c_key)), b,
	                            pick(same(a_below_b, below(a_key, c_key)), c, a));
	return pick(any_nan, min3, median);
}

uint32_t EmitFlushF32DenormToSignedZero(EmitterState& state, uint32_t value) {
	if (state.profile.relaxed_float) {
		return value;
	}
	const auto magnitude = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), magnitude, GlslStd450(state),
	                          GLSLstd450FAbs, value);
	const auto denormal = Binary(state, spv::OpFOrdLessThan, TypeBool(state), magnitude,
	                             ConstantF32(state, 0x00800000u));
	return Select(state, TypeF32(state), denormal,
	              Binary(state, spv::OpFMul, TypeF32(state), value, ConstantF32(state, 0)), value);
}

uint32_t EmitTrigCycleF32(EmitterState& state, uint32_t src, bool preserve_signed_zero) {
	const auto fract = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32(state), fract, GlslStd450(state),
	                          GLSLstd450Fract, src);
	if (!preserve_signed_zero) {
		return fract;
	}
	const auto abs_bits = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                             Unary(state, spv::OpBitcast, TypeU32(state), src),
	                             ConstantU32(state, 0x7fffffffu));
	return Select(state, TypeF32(state),
	              Binary(state, spv::OpIEqual, TypeBool(state), abs_bits, ConstantU32(state, 0)),
	              src, fract);
}

uint32_t EmitConvertF32F16Lane(EmitterState& state, uint32_t bits, IR::Value lane) {
	if (!state.profile.native_float16) {
		return EmitConvertF32F16(state, EmitExtractF16Lane(state, bits, lane));
	}
	const auto unpacked = state.builder.AllocateId();
	const auto ret      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked, GlslStd450(state),
	                          GLSLstd450UnpackHalf2x16, bits);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), ret, unpacked,
	                          lane.Resolve().U32() != 0u ? 1u : 0u);
	return ret;
}

uint32_t EmitF16BitsToF32(EmitterState& state, uint32_t bits) {
	const auto unpacked = state.builder.AllocateId();
	const auto ret      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked, GlslStd450(state),
	                          GLSLstd450UnpackHalf2x16, bits);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), ret, unpacked, 0);
	return ret;
}

}
