#include "graphics/shader/recompiler/WholeHull.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"

#include <algorithm>
#include <array>
#include <fmt/format.h>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

using Decoder::Family;
using Decoder::Instruction;
using Decoder::Opcode;
using Decoder::Operand;
using Decoder::OperandKind;

constexpr uint32_t Scalars   = 256u;
constexpr uint32_t Vcc       = Scalars + 106u;
constexpr uint32_t Exec      = Scalars + 126u;
constexpr uint32_t Scc       = Scalars + 128u;
constexpr uint32_t Registers = Scc + 1u;

struct Known {
	uint32_t hs_count = 0;
	bool     ls       = false;
	uint32_t ls_count = 0;
};

struct State {
	std::array<Known, Registers> registers {};
	bool                         hs                 = false;
	bool                         ls_branch_diverged = false;
	bool                         ls_exec_narrowed   = false;
	bool                         ls_gate_branch     = false;
};

enum class Edit : uint8_t { Keep, Drop, End, SaveExec, Point, Load, Unreached };

uint32_t LoadOfStore(Opcode opcode) {
	switch (opcode) {
		case Opcode::DS_WRITE_B32: return 0x36u;
		case Opcode::DS_WRITE_B64: return 0x76u;
		case Opcode::DS_WRITE_B96: return 0xfeu;
		case Opcode::DS_WRITE_B128: return 0xffu;
		default: return 0u;
	}
}

bool IsSaveExec(Opcode opcode) {
	return Decoder::SaveExecDwords(opcode) != 0u;
}

bool IsScalarAlu(const Instruction& inst) {
	return inst.family == Family::SOP1 || inst.family == Family::SOP2 || inst.family == Family::SOPK ||
	       inst.family == Family::SOPC;
}

bool ReadsScc(Opcode opcode) {
	return opcode == Opcode::S_CSELECT_B32 || opcode == Opcode::S_CSELECT_B64 ||
	       opcode == Opcode::S_CMOV_B32 || opcode == Opcode::S_CMOV_B64 ||
	       opcode == Opcode::S_CMOVK_I32 || opcode == Opcode::S_ADDC_U32 || opcode == Opcode::S_SUBB_U32;
}

bool WritesScc(const Instruction& inst) {
	if (!IsScalarAlu(inst)) return false;
	switch (inst.opcode) {
		case Opcode::S_MOV_B32:
		case Opcode::S_MOV_B64:
		case Opcode::S_CMOV_B32:
		case Opcode::S_CMOV_B64:
		case Opcode::S_CMOVK_I32:
		case Opcode::S_MOVK_I32:
		case Opcode::S_SEXT_I32_I8:
		case Opcode::S_SEXT_I32_I16:
		case Opcode::S_BREV_B32:
		case Opcode::S_BREV_B64:
		case Opcode::S_FF0_I32_B32:
		case Opcode::S_FF0_I32_B64:
		case Opcode::S_FF1_I32_B32:
		case Opcode::S_FF1_I32_B64:
		case Opcode::S_FLBIT_I32_B32:
		case Opcode::S_FLBIT_I32_B64:
		case Opcode::S_FLBIT_I32:
		case Opcode::S_FLBIT_I32_I64:
		case Opcode::S_BITREPLICATE_B64_B32:
		case Opcode::S_GETPC_B64:
		case Opcode::S_BITSET0_B32:
		case Opcode::S_BITSET1_B32:
		case Opcode::S_BITSET0_B64:
		case Opcode::S_BITSET1_B64:
		case Opcode::S_MUL_I32:
		case Opcode::S_MUL_HI_U32:
		case Opcode::S_MUL_HI_I32:
		case Opcode::S_MULK_I32:
		case Opcode::S_BFM_B32:
		case Opcode::S_BFM_B64:
		case Opcode::S_CSELECT_B32:
		case Opcode::S_CSELECT_B64:
		case Opcode::S_PACK_LL_B32_B16:
		case Opcode::S_PACK_LH_B32_B16:
		case Opcode::S_PACK_HH_B32_B16:
		case Opcode::S_GETREG_B32:
		case Opcode::S_SETREG_B32:
		case Opcode::S_WAITCNT_VSCNT: return false;
		default: return true;
	}
}

bool IsVectorMemory(const Instruction& inst) {
	return inst.family == Family::MUBUF || inst.family == Family::MTBUF || inst.family == Family::FLAT ||
	       inst.family == Family::DS || inst.family == Family::MIMG;
}

bool ReadsData(const Instruction& inst) {
	const auto in = [&](Opcode first, Opcode last) { return inst.opcode >= first && inst.opcode <= last; };
	return in(Opcode::BUFFER_STORE_FORMAT_X, Opcode::BUFFER_STORE_FORMAT_D16_XYZW) ||
	       in(Opcode::BUFFER_STORE_BYTE, Opcode::BUFFER_STORE_DWORDX4) ||
	       in(Opcode::TBUFFER_STORE_FORMAT_X, Opcode::BUFFER_ATOMIC_FMAX) ||
	       in(Opcode::FLAT_STORE_BYTE, Opcode::FLAT_STORE_DWORDX4) ||
	       in(Opcode::IMAGE_STORE, Opcode::IMAGE_ATOMIC_FMAX);
}

bool IsScalar64Read(Opcode opcode) {
	if (Decoder::SaveExecDwords(opcode) == 2u) return true;
	switch (opcode) {
		case Opcode::S_MOV_B64:
		case Opcode::S_CMOV_B64:
		case Opcode::S_AND_B64:
		case Opcode::S_OR_B64:
		case Opcode::S_XOR_B64:
		case Opcode::S_ANDN2_B64:
		case Opcode::S_ORN2_B64:
		case Opcode::S_NAND_B64:
		case Opcode::S_NOR_B64:
		case Opcode::S_XNOR_B64:
		case Opcode::S_NOT_B64:
		case Opcode::S_CSELECT_B64:
		case Opcode::S_CMP_EQ_U64:
		case Opcode::S_CMP_LG_U64:
		case Opcode::S_LSHL_B64:
		case Opcode::S_LSHR_B64:
		case Opcode::S_ASHR_I64:
		case Opcode::S_BCNT1_I32_B64:
		case Opcode::S_FF0_I32_B64:
		case Opcode::S_FF1_I32_B64:
		case Opcode::S_FLBIT_I32_B64:
		case Opcode::S_BREV_B64:
		case Opcode::S_WQM_B64:
		case Opcode::S_QUADMASK_B64: return true;
		default: return false;
	}
}

template <typename Fn>
void ForEachRead(const Instruction& inst, Fn&& fn) {
	const auto read = [&](const Operand& operand, uint32_t count) {
		uint32_t code = 0;
		if (operand.kind == OperandKind::Vgpr) {
			for (uint32_t i = 0; i < count && operand.reg + i < Scalars; i++) fn(operand.reg + i);
		} else if (CFG::ScalarOperandCode(operand, code) && code < Scc - Scalars) {
			for (uint32_t i = 0; i < count && code + i < Scc - Scalars; i++) fn(Scalars + code + i);
		} else if (operand.kind == OperandKind::Scc) {
			fn(Scc);
		} else if (operand.kind == OperandKind::VccZ) {
			fn(Vcc);
		} else if (operand.kind == OperandKind::ExecZ) {
			fn(Exec);
		}
	};
	const bool scalar64 = IsScalar64Read(inst.opcode);
	uint32_t   address  = scalar64 ? 2u : 1u;
	uint32_t   data     = scalar64 ? 2u : 1u;
	uint32_t   extra    = 1u;
	switch (inst.family) {
		case Family::SMEM: address = 4u; break;
		case Family::MUBUF:
		case Family::MTBUF:
			address = uint32_t {inst.idxen} + uint32_t {inst.offen};
			extra   = 4u;
			break;
		case Family::FLAT: {
			uint32_t saddr = 0;
			address = (inst.memory_segment != 0u && CFG::ScalarOperandCode(inst.src2, saddr)) ? 1u : 2u;
			extra   = 2u;
			break;
		}
		case Family::DS: {
			const bool pair = inst.opcode >= Opcode::DS_WRITE2_B32 && inst.opcode <= Opcode::DS_WRITE2ST64_B64;
			data            = std::max(pair ? inst.data_dwords / 2u : inst.data_dwords, 1u);
			extra           = data;
			break;
		}
		case Family::MIMG:
			address = inst.image_nsa_dwords == 0u ? inst.image_address_components : 1u;
			data    = 8u;
			extra   = 4u;
			for (uint32_t i = 0; inst.image_nsa_dwords != 0u && i + 1u < inst.image_address_components &&
			                     i < Decoder::MaxImageNsaAddressComponents;
			     i++) {
				fn(inst.image_nsa_addr[i]);
			}
			break;
		default: break;
	}
	if (inst.opcode == Opcode::V_LSHLREV_B64 || inst.opcode == Opcode::V_LSHRREV_B64 ||
	    inst.opcode == Opcode::V_ASHRREV_I64) {
		data = 2u;
	} else if (inst.opcode == Opcode::V_MAD_U64_U32) {
		extra = 2u;
	}
	read(inst.src0, address);
	if (inst.family != Family::DS || inst.src_count > 1u) read(inst.src1, data);
	if (inst.family != Family::DS || inst.src_count > 2u) read(inst.src2, extra);
	read(inst.src3, 1u);
	if (ReadsData(inst)) read(inst.dst, std::max(inst.data_dwords, 1u));
	switch (inst.opcode) {
		case Opcode::S_CMOV_B32:
		case Opcode::S_CMOVK_I32:
		case Opcode::V_WRITELANE_B32:
		case Opcode::V_MAC_F32:
		case Opcode::V_FMAC_F32:
		case Opcode::V_FMAC_F16:
		case Opcode::V_PK_FMAC_F16:
		case Opcode::V_DOT2C_F32_F16: read(inst.dst, 1u); break;
		case Opcode::S_CMOV_B64: read(inst.dst, 2u); break;
		case Opcode::V_CNDMASK_B32:
		case Opcode::V_ADDC_U32:
		case Opcode::V_SUB_CO_CI_U32:
		case Opcode::V_SUBREV_CO_CI_U32:
			if (inst.family == Family::VOP2) fn(Vcc);
			break;
		default: break;
	}
	if (ReadsScc(inst.opcode)) fn(Scc);
}

template <typename Fn>
void ForEachWritten(const Instruction& inst, uint32_t wave_size, Fn&& fn) {
	if (inst.dst.kind == OperandKind::Vgpr) {
		if (ReadsData(inst)) return;
		uint32_t count = 1u;
		if (IsVectorMemory(inst)) {
			count = Decoder::IsDsWriteOpcode(inst.opcode) ? 0u : std::max(inst.data_dwords, 1u);
		} else if (inst.opcode == Opcode::V_MAD_U64_U32 || inst.opcode == Opcode::V_LSHLREV_B64 ||
		           inst.opcode == Opcode::V_LSHRREV_B64 || inst.opcode == Opcode::V_ASHRREV_I64) {
			count = 2u;
		}
		for (uint32_t i = 0; i < count && inst.dst.reg + i < Scalars; i++) fn(inst.dst.reg + i);
	}
	uint32_t code = 0;
	if (CFG::ScalarOperandCode(inst.dst, code) || CFG::ScalarOperandCode(inst.dst2, code)) {
		for (code = 0; code < Scc - Scalars; code++) {
			if (CFG::MayWriteScalarRegister(inst, code, wave_size)) fn(Scalars + code);
		}
	}
	if (WritesScc(inst)) fn(Scc);
}

template <typename Fn>
void ForEachStored(const Instruction& inst, Fn&& fn) {
	for (uint32_t i = 0; i < inst.data_dwords && inst.src1.reg + i < Scalars; i++) fn(inst.src1.reg + i);
}

std::optional<uint32_t> Constant(const Operand& operand) {
	if (operand.kind == OperandKind::IntegerInlineConstant || operand.kind == OperandKind::LiteralConstant)
		return operand.value;
	return {};
}

uint32_t FieldMask(uint32_t width) { return width >= 32u ? UINT32_MAX : (1u << width) - 1u; }

bool IsFullExecRestore(const Instruction& inst, uint32_t wave_size) {
	if (inst.dst.kind != OperandKind::ExecLo || inst.dst2.kind != OperandKind::Unknown) return false;
	const bool move = inst.opcode == Opcode::S_MOV_B64 ||
	                  (wave_size == 32u && inst.opcode == Opcode::S_MOV_B32);
	return move && Constant(inst.src0) == UINT32_MAX;
}

bool IsLsLaneGate(const Instruction& inst) {
	if (inst.dst.kind != OperandKind::ExecLo || inst.dst2.kind != OperandKind::Unknown || WritesScc(inst)) {
		return false;
	}
	switch (inst.opcode) {
		case Opcode::V_CMPX_LT_U32:
		case Opcode::V_CMPX_LE_U32:
		case Opcode::V_CMPX_GT_U32:
		case Opcode::V_CMPX_GE_U32:
		case Opcode::S_MOV_B32:
		case Opcode::S_MOV_B64: return true;
		default: return false;
	}
}

uint32_t CountBits(const Instruction& inst, const State& state, uint32_t Known::*field) {
	const auto bits = [&](const Operand& operand) {
		uint32_t code = 0, value = 0;
		if (operand.kind == OperandKind::Vgpr) {
			value = state.registers[operand.reg].*field;
		} else if (CFG::ScalarOperandCode(operand, code) && code < Scc - Scalars) {
			value = state.registers[Scalars + code].*field;
		}
		if (operand.sdwa_sel < 4u) return (value >> (operand.sdwa_sel * 8u)) & 0xffu;
		if (operand.sdwa_sel < 6u) return (value >> ((operand.sdwa_sel - 4u) * 16u)) & 0xffffu;
		return value;
	};
	const auto a = bits(inst.src0), b = bits(inst.src1);
	const auto ca = Constant(inst.src0), cb = Constant(inst.src1), cc = Constant(inst.src2);
	switch (inst.opcode) {
		case Opcode::S_MOV_B32:
		case Opcode::S_MOV_B64:
		case Opcode::V_MOV_B32: return a;
		case Opcode::S_AND_B32:
		case Opcode::V_AND_B32:
			if (cb) return a & *cb;
			if (ca) return b & *ca;
			break;
		case Opcode::S_BFE_U32:
			if (cb) return (a >> (*cb & 31u)) & FieldMask((*cb >> 16u) & 0x7fu);
			break;
		case Opcode::V_BFE_U32:
			if (cb && cc) return (a >> (*cb & 31u)) & FieldMask(*cc & 31u);
			break;
		case Opcode::S_LSHR_B32:
			if (cb) return a >> (*cb & 31u);
			break;
		case Opcode::S_LSHL_B32:
			if (cb) return a << (*cb & 31u);
			break;
		case Opcode::V_LSHRREV_B32:
			if (ca) return b >> (*ca & 31u);
			break;
		case Opcode::V_LSHLREV_B32:
			if (ca) return b << (*ca & 31u);
			break;
		case Opcode::S_BITCMP0_B32:
		case Opcode::S_BITCMP1_B32:
			if (cb) return ((a >> (*cb & 31u)) & 1u) != 0u ? UINT32_MAX : 0u;
			break;
		default: break;
	}
	const bool any = (a | b | bits(inst.src2)) != 0u ||
	                 (ReadsScc(inst.opcode) && state.registers[Scc].*field != 0u);
	return any && !IsVectorMemory(inst) && inst.family != Family::SMEM ? UINT32_MAX : 0u;
}

class HullPart {
public:
	HullPart(const Decoder::Program& program, bool control, uint32_t wave_size, uint32_t barrier, bool carry)
	    : m_instructions(program.instructions), m_control(control), m_carry(carry), m_wave_size(wave_size),
	      m_barrier(barrier), m_edits(program.instructions.size()) {}

	void Run() {
		for (m_repeat = true; m_repeat;) {
			m_repeat = false;
			m_border = false;
			m_refusal.clear();
			m_joins.clear();
			bool point                              = m_carry;
			m_state                                   = State {};
			m_state->registers[Scalars + 3u].hs_count = 0xff00u;
			if (!m_control) m_state->registers[Scalars + 3u].ls_count = 0x00ffu;
			for (uint32_t reg = 2; m_control && reg < 6u; reg++) m_state->registers[reg].ls = true;
			for (uint32_t index = 0; index < m_instructions.size(); index++) {
				const auto pc = m_instructions[index].pc;
				if (const auto join = m_joins.find(pc); join != m_joins.end()) Join(join->second, index);
				if (const auto loop = m_loops.find(pc); loop != m_loops.end()) Join(loop->second, index);
				m_edits[index] = m_state ? Step(index) : Edit::Unreached;
				if (Decoder::IsDirectBranch(m_instructions[index].opcode)) point = false;
				if (point && m_edits[index] == Edit::Keep) {
					ForEachWritten(m_instructions[index], m_wave_size, [&](uint32_t reg) {
						if (reg == 1u || reg == 3u) point = false;
					});
				}
				if (point && m_state && !m_state->hs &&
				    (m_edits[index] == Edit::Drop ||
				     m_instructions[index].opcode == Opcode::S_INST_PREFETCH)) {
					m_edits[index]        = Edit::Point;
					m_state->registers[3] = {};
					point                 = false;
				}
			}
		}
	}

	[[nodiscard]] bool               HasBorder() const { return m_border; }
	[[nodiscard]] const std::string& Refusal() const { return m_refusal; }

	void Apply(Decoder::Program& program) const {
		for (uint32_t index = 0; index < program.instructions.size(); index++) {
			auto&    inst = program.instructions[index];
			uint32_t word = 0, second = 0;
			switch (m_edits[index]) {
				case Edit::Keep: continue;
				case Edit::Drop:
				case Edit::Unreached: word = 0xbf800000u; break;
				case Edit::End: word = 0xbf810000u; break;
				case Edit::Point:
					word   = 0xd5480003u;
					second = 0x02151101u;
					break;
				case Edit::Load:
					word   = 0xd8000000u | LoadOfStore(inst.opcode) << 18u | (inst.offset & 0xffffu);
					second = inst.src1.reg << 24u | inst.src0.reg;
					break;
				case Edit::SaveExec: {
					uint32_t code = 0;
					EXIT_IF(!CFG::ScalarOperandCode(inst.dst, code));
					word = 0xbe80007eu | code << 16u | (inst.data_dwords == 2u ? 4u : 3u) << 8u;
					break;
				}
			}
			const auto       pc         = inst.pc;
			const auto       word_count = inst.word_count;
			const std::array code {word, second};
			inst = {};
			Decoder::DecodeInstruction(code, 0, inst);
			inst.pc         = pc;
			inst.word_count = word_count;
		}
		auto end = m_edits.size();
		while (end > 1u && m_edits[end - 1u] == Edit::Unreached) end--;
		program.instructions.resize(end);
	}

private:
	using Joins = std::unordered_map<uint32_t, State>;

	void Refuse(const Instruction& inst, const std::string& why) {
		if (m_refusal.empty()) m_refusal = fmt::format("{} at pc 0x{:04x}", why, inst.pc);
	}

	static bool Merge(State& into, const State& from) {
		bool changed = false;
		if (!into.hs && from.hs) {
			into.hs = true;
			changed = true;
		}
		if (!into.ls_branch_diverged && from.ls_branch_diverged) {
			into.ls_branch_diverged = true;
			changed                 = true;
		}
		if (!into.ls_exec_narrowed && from.ls_exec_narrowed) {
			into.ls_exec_narrowed = true;
			changed               = true;
		}
		if (into.ls_gate_branch && !from.ls_gate_branch) {
			into.ls_gate_branch = false;
			changed             = true;
		}
		for (uint32_t i = 0; i < Registers; i++) {
			auto&      to   = into.registers[i];
			const auto last = to;
			to.hs_count |= from.registers[i].hs_count;
			to.ls_count |= from.registers[i].ls_count;
			to.ls |= from.registers[i].ls;
			changed |= to.hs_count != last.hs_count || to.ls_count != last.ls_count || to.ls != last.ls;
		}
		return changed;
	}

	void Join(const State& other, uint32_t index) {
		if (!m_state) {
			m_state = other;
			return;
		}
		const auto& inst = m_instructions[index];
		if (m_state->hs != other.hs && inst.opcode != Opcode::S_ENDPGM) {
			Refuse(inst, "paths of LS and HS meet");
		}
		m_state->hs |= other.hs;
		Merge(*m_state, other);
	}

	void Propagate(const Instruction& inst, State state) {
		const bool back = inst.branch_target <= inst.pc;
		const auto [join, inserted] = (back ? m_loops : m_joins).try_emplace(inst.branch_target, state);
		if (!inserted && join->second.hs != state.hs) {
			const auto target = std::ranges::find_if(
			    m_instructions, [&](const auto& candidate) { return candidate.pc == inst.branch_target; });
			if (target == m_instructions.end() || target->opcode != Opcode::S_ENDPGM) {
				Refuse(inst, "paths of LS and HS meet");
			}
		}
		const bool changed = !inserted && Merge(join->second, state);
		m_repeat |= back && (inserted || changed);
	}

	Edit Branch(uint32_t index) {
		const auto& inst  = m_instructions[index];
		auto&       known = m_state->registers;
		const bool  back  = inst.branch_target <= inst.pc;
		const bool  exec  = inst.opcode == Opcode::S_CBRANCH_EXECZ || inst.opcode == Opcode::S_CBRANCH_EXECNZ;
		const bool  vcc   = inst.opcode == Opcode::S_CBRANCH_VCCZ || inst.opcode == Opcode::S_CBRANCH_VCCNZ;
		if (!m_control && !m_state->hs && !back && inst.opcode == Opcode::S_CBRANCH_EXECZ &&
		    m_state->ls_gate_branch) {
			m_state->ls_gate_branch = false;
			return Edit::Drop;
		}
		if (m_control && !m_state->hs) {
			if (back) {
				for (uint32_t i = index; i > 0 && m_instructions[i - 1u].pc >= inst.branch_target; i--) {
					ForEachWritten(m_instructions[i - 1u], m_wave_size,
					               [&](uint32_t reg) { known[reg].ls = true; });
				}
				m_state->ls_branch_diverged = true;
				Propagate(inst, *m_state);
				if (inst.opcode == Opcode::S_BRANCH) m_state.reset();
				return Edit::Drop;
			}
			if (inst.opcode != Opcode::S_BRANCH && (exec || known[vcc ? Vcc : Scc].ls)) {
				if (!exec || known[Exec].ls) m_state->ls_branch_diverged = true;
				Propagate(inst, *m_state);
				return Edit::Drop;
			}
		} else if (m_control && inst.opcode != Opcode::S_BRANCH && !exec && known[vcc ? Vcc : Scc].ls) {
			Refuse(inst, "the HS part branches on a result of the LS part");
		}
		Propagate(inst, *m_state);
		if (inst.opcode == Opcode::S_BRANCH) m_state.reset();
		return Edit::Keep;
	}

	Edit Step(uint32_t index) {
		const auto& inst  = m_instructions[index];
		auto&       known = m_state->registers;
		if (Decoder::IsDirectBranch(inst.opcode)) return Branch(index);
		if (inst.opcode == Opcode::S_ENDPGM) {
			m_state.reset();
			return Edit::Keep;
		}

		const bool save_exec   = IsSaveExec(inst.opcode);
		const bool writes_exec = save_exec || CFG::MayWriteScalarRegister(inst, 126u, m_wave_size) ||
		                         (m_wave_size == 64u && CFG::MayWriteScalarRegister(inst, 127u, m_wave_size));
		const auto hs_bits     = CountBits(inst, *m_state, &Known::hs_count);
		const auto ls_bits     = !m_control ? CountBits(inst, *m_state, &Known::ls_count) : 0u;
		uint32_t   ls_register = Registers;
		bool       ls_exec     = false;
		ForEachRead(inst, [&](uint32_t reg) {
			if (!known[reg].ls) return;
			if (reg == Exec || reg == Exec + 1u) {
				ls_exec = true;
			} else if (ls_register == Registers) {
				ls_register = reg;
			}
		});

		if (!m_state->hs && ((writes_exec && hs_bits != 0u) || index == m_barrier)) {
			m_border = true;
			if (!m_control) {
				m_state.reset();
				return Edit::End;
			}
			m_state->hs                 = true;
			m_state->ls_branch_diverged = false;
			known[Exec].ls = known[Exec + 1u].ls = false;
		}

		if (m_state->hs) {
			if (ls_register != Registers) {
				Refuse(inst, fmt::format("the HS part reads {}{}, which the LS part left there",
				                         ls_register < Scalars ? "v" : "scalar register ",
				                         ls_register < Scalars ? ls_register : ls_register - Scalars));
			}
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) { known[reg] = {.hs_count = hs_bits, .ls = false}; });
			if (save_exec) known[Exec].hs_count |= hs_bits;
			return index == m_barrier ? Edit::Drop : Edit::Keep;
		}

		if (inst.family == Family::EXP || (IsVectorMemory(inst) && ReadsData(inst))) {
			Refuse(inst, "a store before the HS part");
		}
		if (inst.opcode == Opcode::S_BARRIER) return Edit::Drop;
		const bool addr_overlaps_data =
		    inst.src0.kind == OperandKind::Vgpr && inst.src1.kind == OperandKind::Vgpr &&
		    inst.src0.reg >= inst.src1.reg && inst.src0.reg < inst.src1.reg + inst.data_dwords;
		if (m_carry && !inst.gds && LoadOfStore(inst.opcode) != 0u && !ls_exec && !known[Exec].ls &&
		    !m_state->ls_branch_diverged && inst.src0.kind == OperandKind::Vgpr &&
		    inst.src1.kind == OperandKind::Vgpr && !addr_overlaps_data && !known[inst.src0.reg].ls) {
			ForEachStored(inst, [&](uint32_t reg) { known[reg] = {}; });
			return Edit::Load;
		}
		if (!m_control) {
			if (writes_exec) {
				if (IsFullExecRestore(inst, m_wave_size)) {
					m_state->ls_exec_narrowed = false;
					m_state->ls_gate_branch   = false;
				} else if (!save_exec && !m_state->ls_exec_narrowed && ls_bits != 0u &&
				           hs_bits == 0u && IsLsLaneGate(inst)) {
					m_state->ls_gate_branch = true;
					return Edit::Drop;
				} else {
					m_state->ls_exec_narrowed = true;
					m_state->ls_gate_branch   = false;
				}
			}
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) {
				known[reg].hs_count = hs_bits;
				known[reg].ls_count = ls_bits;
			});
			return Edit::Keep;
		}

		const bool vector = !IsScalarAlu(inst) && inst.family != Family::SMEM && inst.family != Family::SOPP;
		bool       ls     = ls_register != Registers || ls_exec || IsVectorMemory(inst);
		if (writes_exec) {
			const bool narrowed = known[Exec].ls;
			if ((inst.opcode == Opcode::S_OR_B32 || inst.opcode == Opcode::S_OR_B64) &&
			    (inst.src0.kind == OperandKind::ExecLo || inst.src1.kind == OperandKind::ExecLo)) {
				const auto& other = inst.src0.kind == OperandKind::ExecLo ? inst.src1 : inst.src0;
				uint32_t    code  = 0;
				if (CFG::ScalarOperandCode(other, code) && code < Scc - Scalars) {
					ls = known[Scalars + code].ls;
				} else {
					ls |= narrowed;
				}
			} else if (vector || save_exec) {
				ls |= narrowed;
			}
			known[Exec].ls = known[Exec + 1u].ls = ls;
			known[Scc].ls |= WritesScc(inst);
			if (!save_exec) return Edit::Drop;
			ForEachWritten(inst, m_wave_size, [&](uint32_t reg) {
				if (reg != Scc) known[reg] = {.hs_count = 0u, .ls = narrowed};
			});
			uint32_t dst_code = 0;
			return CFG::ScalarOperandCode(inst.dst, dst_code) ? Edit::SaveExec : Edit::Drop;
		}
		ls |= vector && known[Exec].ls;
		ForEachWritten(inst, m_wave_size,
		               [&](uint32_t reg) { known[reg] = {.hs_count = ls ? 0u : hs_bits, .ls = ls}; });
		return ls ? Edit::Drop : Edit::Keep;
	}

	const std::vector<Instruction>& m_instructions;
	bool                            m_control;
	bool                            m_carry;
	uint32_t                        m_wave_size;
	uint32_t                        m_barrier;
	std::vector<Edit>               m_edits;
	std::optional<State>            m_state;
	Joins                           m_joins, m_loops;
	std::string                     m_refusal;
	bool                            m_border = false;
	bool                            m_repeat = false;
};

uint32_t BarrierBeforeLoads(const Decoder::Program& program) {
	uint32_t barrier = UINT32_MAX;
	bool     stored  = false;
	for (uint32_t index = 0; index < program.instructions.size(); index++) {
		const auto& inst = program.instructions[index];
		if (Decoder::IsDsWriteOpcode(inst.opcode)) {
			stored  = true;
			barrier = UINT32_MAX;
		} else if (inst.family == Family::DS) {
			return barrier;
		} else if (inst.opcode == Opcode::S_BARRIER && stored && barrier == UINT32_MAX) {
			barrier = index;
		}
	}
	return UINT32_MAX;
}

std::optional<HullPart> AnalyzeHullPart(const Decoder::Program& program, bool control,
                                        uint32_t wave_size, bool same_points,
                                        std::string* refusal) {
	const auto fail = [&](std::string reason) -> std::optional<HullPart> {
		if (refusal != nullptr) *refusal = std::move(reason);
		return std::nullopt;
	};
	if (program.has_swap_pc) return fail("it calls functions");
	if (std::ranges::none_of(program.instructions,
	                         [](const auto& inst) { return Decoder::IsDsWriteOpcode(inst.opcode); })) {
		return fail("the LS part stores nothing in LDS, so it passes registers");
	}
	std::optional<HullPart> part;
	uint32_t                barrier = UINT32_MAX;
	part.emplace(program, control, wave_size, barrier, false).Run();
	if (!part->HasBorder()) {
		barrier = BarrierBeforeLoads(program);
		if (barrier == UINT32_MAX) return fail("no border between the LS and the HS part");
		part.emplace(program, control, wave_size, barrier, false).Run();
	}
	if (control && same_points && !part->Refusal().empty()) {
		part.emplace(program, control, wave_size, barrier, true).Run();
	}
	if (!part->HasBorder()) return fail("no path reaches the HS part");
	if (!part->Refusal().empty()) return fail(part->Refusal());
	return part;
}

}

bool IsWholeHullProgram(std::span<const uint32_t> code, ShaderType stage) {
	if (stage != ShaderType::Local && stage != ShaderType::TessellationControl) return false;
	bool     has_ds_write = false;
	bool     has_endpgm   = false;
	uint32_t max_target   = 0u;
	try {
		const Common::SoftExitScope soft;
		for (uint32_t word = 0; word < code.size();) {
			Instruction inst;
			Decoder::DecodeInstruction(code, word, inst);
			if (inst.word_count == 0u || inst.word_count > code.size() - word) return false;
			word += inst.word_count;
			if (Decoder::IsDirectBranch(inst.opcode)) {
				max_target = std::max(max_target, inst.branch_target);
			}
			if (inst.opcode == Opcode::S_SETPC_B64) return false;
			if (!inst.gds && Decoder::IsDsWriteOpcode(inst.opcode)) has_ds_write = true;
			if (inst.opcode == Opcode::S_ENDPGM) {
				has_endpgm = true;
				if (word * sizeof(uint32_t) > max_target) break;
			}
		}
	} catch (const Common::SoftExitError&) {
		return false;
	}
	return has_ds_write && has_endpgm;
}

uint8_t WholeHullSplitMask(std::span<const uint32_t> code) {
	if (!IsWholeHullProgram(code, ShaderType::Local)) return 0u;
	Decoder::Program program;
	try {
		const Common::SoftExitScope soft;
		Decoder::DecodeProgram(code, program);
	} catch (const Common::SoftExitError&) {
		return 0u;
	}
	uint8_t mask = 0u;
	for (uint32_t wave_bit = 0u; wave_bit < 2u; wave_bit++) {
		const uint32_t wave_size = wave_bit == 0u ? 32u : 64u;
		for (uint32_t same_bit = 0u; same_bit < 2u; same_bit++) {
			const bool same_points = same_bit != 0u;
			if (AnalyzeHullPart(program, false, wave_size, same_points, nullptr).has_value() &&
			    AnalyzeHullPart(program, true, wave_size, same_points, nullptr).has_value()) {
				mask |= static_cast<uint8_t>(1u << ((wave_bit << 1u) | same_bit));
			}
		}
	}
	return mask;
}

std::optional<Decoder::Program> TryDecodeHullPart(std::span<const uint32_t> code, ShaderType stage,
                                                  uint32_t wave_size, bool same_points,
                                                  std::string* refusal) {
	Decoder::Program program;
	Decoder::DecodeProgram(code, program);
	const bool control = stage == ShaderType::TessellationControl;
	const auto part    = AnalyzeHullPart(program, control, wave_size, same_points, refusal);
	if (!part) return std::nullopt;
	part->Apply(program);
	return program;
}

Decoder::Program DecodeHullPart(std::span<const uint32_t> code, ShaderType stage,
                                uint32_t wave_size, bool same_points) {
	std::string refusal;
	auto        program = TryDecodeHullPart(code, stage, wave_size, same_points, &refusal);
	if (!program) EXIT("whole hull shader: %s\n", refusal.c_str());
	return std::move(*program);
}

}
