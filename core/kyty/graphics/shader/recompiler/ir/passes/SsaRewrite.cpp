#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"
#include "graphics/shader/recompiler/ir/passes/RelativeVgprLowering.h"

#include <algorithm>
#include <array>
#include <span>
#include <variant>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ThreadBitScalarReg {
	ScalarReg reg {};
	auto      operator<=>(const ThreadBitScalarReg&) const = default;
};
struct ScalarMaskTag {
	ScalarReg reg {};
	auto      operator<=>(const ScalarMaskTag&) const = default;
};
enum class Flag : uint8_t { Scc, Exec, ExecLo, ExecHi, Vcc, VccLo, VccHi, M0, Count };
struct GotoVariable {
	uint32_t index                                  = 0;
	auto     operator<=>(const GotoVariable&) const = default;
};

using Variable =
    std::variant<ScalarReg, ThreadBitScalarReg, ScalarMaskTag, VectorReg, GotoVariable, Flag>;
struct DefTable {
	void Init(size_t blocks) { block_count = blocks; }

	const Value& GetSlot(const std::vector<Value>& values, Block* block) const {
		static const Value empty {};
		if (values.empty()) return empty;
		return values[block->Definition()];
	}
	void SetSlot(std::vector<Value>& values, Block* block, Value value) const {
		if (values.empty()) values.resize(block_count);
		values[block->Definition()] = value;
	}

	const Value& Get(Block* block, ScalarReg reg) const {
		if (RegIndex(reg) >= NumScalarRegs) {
			EXIT("SSA scalar read index is out of range: %u", RegIndex(reg));
		}
		return GetSlot(sreg_values[RegIndex(reg)], block);
	}
	void Set(Block* block, ScalarReg reg, Value value) {
		if (RegIndex(reg) >= NumScalarRegs) {
			EXIT("SSA scalar write index is out of range: %u", RegIndex(reg));
		}
		SetSlot(sreg_values[RegIndex(reg)], block, value);
	}
	const Value& Get(Block* block, ThreadBitScalarReg value) const {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		return GetSlot(thread_bit_sreg_values[RegIndex(value.reg)], block);
	}
	void Set(Block* block, ThreadBitScalarReg value, Value definition) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		SetSlot(thread_bit_sreg_values[RegIndex(value.reg)], block, definition);
	}
	const Value& Get(Block* block, ScalarMaskTag value) const {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		return GetSlot(sreg_mask_tags[RegIndex(value.reg)], block);
	}
	void Set(Block* block, ScalarMaskTag value, Value definition) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		SetSlot(sreg_mask_tags[RegIndex(value.reg)], block, definition);
	}

	const Value& Get(Block* block, VectorReg reg) const {
		EXIT_IF(RegIndex(reg) >= NumVectorRegs);
		return GetSlot(vreg_values[RegIndex(reg)], block);
	}
	void Set(Block* block, VectorReg reg, Value value) {
		EXIT_IF(RegIndex(reg) >= NumVectorRegs);
		SetSlot(vreg_values[RegIndex(reg)], block, value);
	}
	const Value& Get(Block* block, GotoVariable value) const {
		static const Value empty {};
		if (value.index >= goto_variables.size()) return empty;
		return GetSlot(goto_variables[value.index], block);
	}
	void Set(Block* block, GotoVariable value, Value definition) {
		if (value.index >= goto_variables.size()) goto_variables.resize(value.index + 1u);
		SetSlot(goto_variables[value.index], block, definition);
	}

	const Value& Get(Block* block, Flag flag) const {
		return GetSlot(flag_values[static_cast<size_t>(flag)], block);
	}
	void Set(Block* block, Flag flag, Value value) {
		SetSlot(flag_values[static_cast<size_t>(flag)], block, value);
	}

	std::array<std::vector<Value>, NumScalarRegs> sreg_values {};
	std::array<std::vector<Value>, NumScalarRegs> thread_bit_sreg_values {};
	std::array<std::vector<Value>, NumScalarRegs> sreg_mask_tags {};
	std::array<std::vector<Value>, NumVectorRegs> vreg_values {};
	std::array<std::vector<Value>, static_cast<size_t>(Flag::Count)> flag_values {};
	std::vector<std::vector<Value>>               goto_variables;
	size_t                                        block_count = 0u;
};

Value InitialValue(ScalarReg) {
	return Value(0u);
}
Value InitialValue(ThreadBitScalarReg) {
	return Value(false);
}
Value InitialValue(ScalarMaskTag) {
	return Value(false);
}
Value InitialValue(VectorReg) {
	return Value(0u);
}
Value InitialValue(GotoVariable) {
	return Value(false);
}

template <typename T>
uint64_t PhiFlags(T variable) {
	const auto type = static_cast<uint32_t>(InitialValue(variable).GetType());
	if constexpr (std::is_same_v<T, VectorReg>) {
		return RelativeVgprPhiFlags(type, RegIndex(variable));
	} else {
		return type;
	}
}
Value InitialValue(Flag flag) {
	const bool u1 = flag == Flag::Scc || flag == Flag::Exec || flag == Flag::Vcc;
	return u1 ? Value(false) : Value(0u);
}

enum class ReadStep { Start, SetValue, PushPhiArgument, CollectJoin };

struct ReadState {
	Block*   block = nullptr;
	Value    result;
	Inst*    phi       = nullptr;
	size_t   pred      = 0;
	size_t   join_base = 0;
	ReadStep step      = ReadStep::Start;
};

class Pass {
public:
	explicit Pass(size_t block_count)
	    : incomplete_phis(block_count), active_joins(block_count, 0u) {
		definitions.Init(block_count);
		stack.reserve(32u);
	}

	template <typename T>
	void Write(T variable, Block* block, Value value) {
		definitions.Set(block, variable, value);
	}

	template <typename T>
	Value Read(T variable, Block* root) {
		if (const auto& def = definitions.Get(root, variable); !def.IsEmpty()) {
			return def;
		}
		stack.clear();
		stack.emplace_back();
		stack.push_back({.block = root});
		const auto prepare_phi = [&]() {
			auto&      state        = stack.back();
			const auto predecessors = state.block->ImmPredecessors();
			if (state.pred == predecessors.size()) {
				const auto result = TryRemoveTrivialPhi(*state.phi, InitialValue(variable));
				const auto block  = state.block;
				stack.pop_back();
				stack.back().result = result;
				Write(variable, block, result);
				return;
			}
			state.step = ReadStep::PushPhiArgument;
			stack.push_back({.block = predecessors[state.pred]});
		};

		do {
			auto& state = stack.back();
			auto* block = state.block;
			switch (state.step) {
				case ReadStep::Start: {
					if (const auto& def = definitions.Get(block, variable); !def.IsEmpty()) {
						stack.pop_back();
						stack.back().result = def;
						break;
					} else if (!block->IsSsaSealed()) {
						auto& phi = *block->PrependNewInst(block->begin(), ValueOpcode::Phi);
						phi.SetFlags(PhiFlags(variable));
						incomplete_phis[block->Definition()].emplace_back(Variable(variable), &phi);
						state.result = Value(&phi);
					} else if (const auto predecessors = block->ImmPredecessors();
					           predecessors.empty()) {
						state.result = InitialValue(variable);
					} else if (predecessors.size() == 1) {
						state.step = ReadStep::SetValue;
						stack.push_back({.block = predecessors.front()});
						break;
					} else if (join_depth < MaxJoinDepth &&
					           active_joins[block->Definition()] == 0u &&
					           PredecessorsVisitedFirst(block, predecessors)) {
						++join_depth;
						active_joins[block->Definition()] = 1u;
						state.join_base                   = join_values.size();
						state.pred                        = 0;
						state.step                        = ReadStep::CollectJoin;
						stack.push_back({.block = predecessors[0]});
						break;
					} else {
						auto& phi = *block->PrependNewInst(block->begin(), ValueOpcode::Phi);
						phi.SetFlags(PhiFlags(variable));
						Write(variable, block, Value(&phi));
						state.phi = &phi;
						prepare_phi();
						break;
					}
					[[fallthrough]];
				}
				case ReadStep::SetValue: {
					const auto result = state.result;
					Write(variable, block, result);
					stack.pop_back();
					stack.back().result = result;
					break;
				}
				case ReadStep::PushPhiArgument: {
					const auto predecessors = block->ImmPredecessors();
					state.phi->AddPhiOperand(predecessors[state.pred], state.result);
					state.pred++;
					prepare_phi();
					break;
				}
				case ReadStep::CollectJoin: {
					const auto predecessors = block->ImmPredecessors();
					if (const auto& existing = definitions.Get(block, variable);
					    !existing.IsEmpty()) {
						join_values.resize(state.join_base);
						active_joins[block->Definition()] = 0u;
						--join_depth;
						stack.pop_back();
						stack.back().result = existing;
						break;
					}
					join_values.push_back(state.result);
					++state.pred;
					if (state.pred < predecessors.size()) {
						stack.push_back({.block = predecessors[state.pred]});
						break;
					}
					const auto base = state.join_base;
					Value      same;
					bool       trivial = true;
					for (size_t index = base; index < join_values.size(); ++index) {
						const auto value = join_values[index].Resolve();
						if (value == same) {
							continue;
						}
						if (!same.IsEmpty()) {
							trivial = false;
							break;
						}
						same = value;
					}
					Value result = same;
					if (!trivial) {
						auto& phi = *block->PrependNewInst(block->begin(), ValueOpcode::Phi);
						phi.SetFlags(PhiFlags(variable));
						for (size_t index = 0; index < predecessors.size(); ++index) {
							phi.AddPhiOperand(predecessors[index], join_values[base + index]);
						}
						result = Value(&phi);
					}
					join_values.resize(base);
					active_joins[block->Definition()] = 0u;
					--join_depth;
					Write(variable, block, result);
					stack.pop_back();
					stack.back().result = result;
					break;
				}
			}
		} while (stack.size() > 1);
		return stack.back().result;
	}

	void Seal(Block* block) {
		auto& phis = incomplete_phis[block->Definition()];
		if (!phis.empty()) {
			if (phis.size() > 1u) {
				std::ranges::sort(phis, [](const auto& lhs, const auto& rhs) {
					return lhs.first < rhs.first;
				});
			}
			for (auto& [variable, phi]: phis) {
				std::visit([&](auto value) { AddPhiOperands(value, *phi, block); }, variable);
			}
			phis.clear();
		}
		block->SsaSeal();
	}

private:
	template <typename T>
	Value AddPhiOperands(T variable, Inst& phi, Block* block) {
		for (auto* predecessor: block->ImmPredecessors()) {
			phi.AddPhiOperand(predecessor, Read(variable, predecessor));
		}
		return TryRemoveTrivialPhi(phi, InitialValue(variable));
	}

	Value TryRemoveTrivialPhi(Inst& phi, Value initial_value) {
		Value same;
		for (size_t index = 0; index < phi.NumArgs(); index++) {
			const auto operand = phi.Arg(index).Resolve();
			if (operand == same || operand == Value(&phi)) {
				continue;
			}
			if (!same.IsEmpty()) {
				return Value(&phi);
			}
			same = operand;
		}
		if (same.IsEmpty()) {
			same = initial_value;
		}
		std::array<Inst*, 8> inline_phis {};
		size_t               inline_count = 0u;
		std::vector<Inst*>   overflow_phis;
		for (const auto& use: phi.Uses()) {
			if (use.user != &phi && use.user->GetOpcode() == ValueOpcode::Phi) {
				if (inline_count < inline_phis.size()) {
					inline_phis[inline_count++] = use.user;
				} else {
					overflow_phis.push_back(use.user);
				}
			}
		}
		phi.ReplaceUsesWith(same);
		for (size_t i = 0; i < inline_count; ++i) {
			if (inline_phis[i]->GetOpcode() == ValueOpcode::Phi) {
				TryRemoveTrivialPhi(*inline_phis[i], initial_value);
			}
		}
		for (auto* user: overflow_phis) {
			if (user->GetOpcode() == ValueOpcode::Phi) {
				TryRemoveTrivialPhi(*user, initial_value);
			}
		}
		return same;
	}

	static constexpr uint32_t MaxJoinDepth = 64u;

	static bool PredecessorsVisitedFirst(const Block*             block,
	                                     std::span<Block* const> predecessors) {
		const auto own = block->Definition();
		return std::ranges::all_of(predecessors, [own](const Block* predecessor) {
			return predecessor->Definition() < own;
		});
	}

	std::vector<std::vector<std::pair<Variable, Inst*>>> incomplete_phis;
	DefTable                                             definitions;
	std::vector<ReadState>                               stack;
	std::vector<Value>                                   join_values;
	std::vector<uint8_t>                                 active_joins;
	uint32_t                                             join_depth = 0u;
};

void VisitInstruction(Pass& pass, Block* block, Inst& inst) {
	switch (inst.GetOpcode()) {
		case ValueOpcode::SetScalarRegister:
			pass.Write(inst.Arg(0).ScalarRegister(), block, inst.Arg(1));
			break;
		case ValueOpcode::SetThreadBitScalarRegister:
			pass.Write(ThreadBitScalarReg {inst.Arg(0).ScalarRegister()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetScalarMaskTag:
			pass.Write(ScalarMaskTag {inst.Arg(0).ScalarRegister()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetVectorRegister:
			pass.Write(inst.Arg(0).VectorRegister(), block, inst.Arg(1));
			break;
		case ValueOpcode::SetGotoVariable:
			pass.Write(GotoVariable {inst.Arg(0).U32()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetScc: pass.Write(Flag::Scc, block, inst.Arg(0)); break;
		case ValueOpcode::SetExec: pass.Write(Flag::Exec, block, inst.Arg(0)); break;
		case ValueOpcode::SetExecLo: pass.Write(Flag::ExecLo, block, inst.Arg(0)); break;
		case ValueOpcode::SetExecHi: pass.Write(Flag::ExecHi, block, inst.Arg(0)); break;
		case ValueOpcode::SetVcc: pass.Write(Flag::Vcc, block, inst.Arg(0)); break;
		case ValueOpcode::SetVccLo: pass.Write(Flag::VccLo, block, inst.Arg(0)); break;
		case ValueOpcode::SetVccHi: pass.Write(Flag::VccHi, block, inst.Arg(0)); break;
		case ValueOpcode::SetM0: pass.Write(Flag::M0, block, inst.Arg(0)); break;
		case ValueOpcode::GetScalarRegister:
			inst.ReplaceUsesWith(pass.Read(inst.Arg(0).ScalarRegister(), block));
			break;
		case ValueOpcode::GetThreadBitScalarRegister:
			inst.ReplaceUsesWith(
			    pass.Read(ThreadBitScalarReg {inst.Arg(0).ScalarRegister()}, block));
			break;
		case ValueOpcode::GetScalarMaskTag:
			inst.ReplaceUsesWith(pass.Read(ScalarMaskTag {inst.Arg(0).ScalarRegister()}, block));
			break;
		case ValueOpcode::GetVectorRegister:
			inst.ReplaceUsesWith(pass.Read(inst.Arg(0).VectorRegister(), block));
			break;
		case ValueOpcode::GetGotoVariable:
			inst.ReplaceUsesWith(pass.Read(GotoVariable {inst.Arg(0).U32()}, block));
			break;
		case ValueOpcode::GetScc: inst.ReplaceUsesWith(pass.Read(Flag::Scc, block)); break;
		case ValueOpcode::GetExec: inst.ReplaceUsesWith(pass.Read(Flag::Exec, block)); break;
		case ValueOpcode::GetExecLo: inst.ReplaceUsesWith(pass.Read(Flag::ExecLo, block)); break;
		case ValueOpcode::GetExecHi: inst.ReplaceUsesWith(pass.Read(Flag::ExecHi, block)); break;
		case ValueOpcode::GetVcc: inst.ReplaceUsesWith(pass.Read(Flag::Vcc, block)); break;
		case ValueOpcode::GetVccLo: inst.ReplaceUsesWith(pass.Read(Flag::VccLo, block)); break;
		case ValueOpcode::GetVccHi: inst.ReplaceUsesWith(pass.Read(Flag::VccHi, block)); break;
		case ValueOpcode::GetM0: inst.ReplaceUsesWith(pass.Read(Flag::M0, block)); break;
		default: break;
	}
}

}

void RewriteToSsa(const BlockList& blocks) {
	struct DefinitionGuard {
		const BlockList& blocks;
		explicit DefinitionGuard(const BlockList& list): blocks(list) {
			for (uint32_t i = 0; i < blocks.size(); ++i) blocks[i]->SetDefinition(i);
		}
		~DefinitionGuard() {
			for (auto* block: blocks) block->SetDefinition(0u);
		}
	} guard {blocks};

	Pass                pass(blocks.size());
	std::vector<size_t> filled_predecessors(blocks.size(), 0u);
	for (auto* block: blocks) {
		if (block->ImmPredecessors().empty()) {
			pass.Seal(block);
		}
		for (auto& inst: *block) {
			VisitInstruction(pass, block, inst);
		}
		for (auto* successor: block->ImmSuccessors()) {
			if (++filled_predecessors[successor->Definition()] == successor->ImmPredecessors().size()) {
				pass.Seal(successor);
			}
		}
	}
}

}
