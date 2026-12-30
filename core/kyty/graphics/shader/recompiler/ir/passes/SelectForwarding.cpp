#include "graphics/shader/recompiler/ir/passes/SelectForwarding.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

bool IsForwardableLaneLocal(ValueOpcode op) {
	if (op == ValueOpcode::MakeImageAddress) return true;
	return op != ValueOpcode::Identity && op != ValueOpcode::UDiv32 && IsLaneLocal(op);
}

bool IsForwardableInst(const Inst& inst, const Program* program) {
	const auto op = inst.GetOpcode();
	if (IsForwardableLaneLocal(op)) return true;
	if (op == ValueOpcode::ImageGatherRaw) return true;
	if (op == ValueOpcode::ImageSampleRaw && program != nullptr) {
		const auto idx = inst.Flags<MemoryFlags>().index;
		if (idx < program->memory_info.size()) {
			const uint32_t flags = program->memory_info[idx].image_sample_flags;
			return (flags & Decoder::ImageSampleFlagLevelZero) != 0u;
		}
	}
	return false;
}

bool IsU32Immediate(Value value, uint32_t expected) {
	value = value.Resolve();
	return !value.IsEmpty() && value.IsImmediate() && value.GetType() == Type::U32 && value.U32() == expected;
}

Value MatchOtherOperand(const Inst& inst, uint32_t expected_imm) {
	if (inst.NumArgs() < 2u) return {};
	if (IsU32Immediate(inst.Arg(0), expected_imm)) return inst.Arg(1).Resolve();
	if (IsU32Immediate(inst.Arg(1), expected_imm)) return inst.Arg(0).Resolve();
	return {};
}

bool IsLaneId(Value value) {
	const auto* inst = value.Resolve().TryInstruction();
	return inst != nullptr && inst->GetOpcode() == ValueOpcode::LaneId;
}

struct ThreadBitMatch {
	Value mask {};
	bool  wide = false;
};

ThreadBitMatch MatchThreadBitMask(Value value, const Program* program) {
	const auto* read = value.Resolve().TryInstruction();
	if (read == nullptr || read->GetOpcode() != ValueOpcode::INotEqual32) return {};
	const auto* bit = MatchOtherOperand(*read, 0u).TryInstruction();
	if (bit == nullptr || bit->GetOpcode() != ValueOpcode::BitwiseAnd32) return {};
	const auto* shift = MatchOtherOperand(*bit, 1u).TryInstruction();
	if (shift == nullptr || shift->GetOpcode() != ValueOpcode::ShiftRightLogical32 || shift->NumArgs() < 2u) return {};
	const Value shift_amt = shift->Arg(1).Resolve();
	const auto* masked    = shift_amt.TryInstruction();
	const bool  masked_31 = masked != nullptr && masked->GetOpcode() == ValueOpcode::BitwiseAnd32 &&
	                       IsLaneId(MatchOtherOperand(*masked, 31u));
	if (!masked_31 && !IsLaneId(shift_amt)) return {};
	const Value word = shift->Arg(0).Resolve();
	const auto* w_inst = word.TryInstruction();
	if (w_inst == nullptr) return {};
	if (w_inst->GetOpcode() == ValueOpcode::CompositeExtractU64 && w_inst->NumArgs() >= 2u &&
	    IsU32Immediate(w_inst->Arg(1), 0u)) {
		if (program == nullptr || program->wave_size != 32u) return {};
		return {w_inst->Arg(0).Resolve(), false};
	}
	if (w_inst->GetOpcode() == ValueOpcode::SelectU32 && w_inst->NumArgs() >= 3u) {
		if (!masked_31 || program == nullptr || program->wave_size != 64u) return {};
		const auto* cmp = w_inst->Arg(0).Resolve().TryInstruction();
		if (cmp == nullptr || cmp->GetOpcode() != ValueOpcode::ULessThan32 || cmp->NumArgs() < 2u ||
		    !IsLaneId(cmp->Arg(0)) || !IsU32Immediate(cmp->Arg(1), 32u)) {
			return {};
		}
		const auto* lo = w_inst->Arg(1).Resolve().TryInstruction();
		const auto* hi = w_inst->Arg(2).Resolve().TryInstruction();
		if (lo == nullptr || hi == nullptr || lo->GetOpcode() != ValueOpcode::CompositeExtractU64 ||
		    hi->GetOpcode() != ValueOpcode::CompositeExtractU64 || lo->NumArgs() < 2u || hi->NumArgs() < 2u ||
		    !IsU32Immediate(lo->Arg(1), 0u) || !IsU32Immediate(hi->Arg(1), 1u)) {
			return {};
		}
		const Value lo_src = lo->Arg(0).Resolve();
		const Value hi_src = hi->Arg(0).Resolve();
		if (!lo_src.IsEmpty() && lo_src == hi_src) {
			return {lo_src, true};
		}
	}
	return {};
}

std::unordered_set<const Block*> ComputeUniformEntryPrefix(const BlockList& blocks) {
	std::unordered_set<const Block*> uniform;
	if (blocks.empty() || blocks[0] == nullptr || blocks[0]->terminator.loop_header ||
	    !blocks[0]->ImmPredecessors().empty()) {
		return uniform;
	}
	const Block* current = blocks[0];
	while (current != nullptr && uniform.insert(current).second) {
		if (current->terminator.kind != CFG::TerminatorKind::Branch) break;
		const auto succs = current->ImmSuccessors();
		if (succs.size() != 1u || succs[0] == nullptr) break;
		const Block* next = succs[0];
		if (next->terminator.loop_header || next->ImmPredecessors().size() != 1u) break;
		current = next;
	}
	return uniform;
}

bool HasPixelValidMaskExport(const Program& program) {
	if (program.stage != ShaderType::Pixel) return false;
	if (program.info.pixel_valid_mask) return true;
	for (const auto* block: program.blocks) {
		if (block == nullptr) continue;
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::SetAttribute) continue;
			const auto idx = inst.Flags<ExportFlags>().index;
			if (idx < program.export_info.size() && program.export_info[idx].vm) {
				return true;
			}
		}
	}
	return false;
}

bool IsSubgroupUniformMask(Value value, const std::unordered_set<const Block*>& uniform_blocks, uint32_t& budget) {
	value = value.Resolve();
	if (value.IsEmpty() || budget == 0u) return false;
	if (value.IsImmediate()) return true;
	--budget;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return false;
	const auto op = inst->GetOpcode();
	if (op == ValueOpcode::GetUserData) return true;
	if (op == ValueOpcode::WqmU64) {
		return inst->Parent() != nullptr && uniform_blocks.contains(inst->Parent()) &&
		       inst->NumArgs() >= 1u && IsSubgroupUniformMask(inst->Arg(0), uniform_blocks, budget);
	}
	if (op == ValueOpcode::CompositeExtractU64 || op == ValueOpcode::BitwiseNot32) {
		return inst->NumArgs() >= 1u && IsSubgroupUniformMask(inst->Arg(0), uniform_blocks, budget);
	}
	if (op == ValueOpcode::CompositeConstructU64 || op == ValueOpcode::BitwiseAnd32 ||
	    op == ValueOpcode::BitwiseAnd64 || op == ValueOpcode::BitwiseOr32 || op == ValueOpcode::BitwiseXor32) {
		return inst->NumArgs() >= 2u && IsSubgroupUniformMask(inst->Arg(0), uniform_blocks, budget) &&
		       IsSubgroupUniformMask(inst->Arg(1), uniform_blocks, budget);
	}
	return false;
}

ThreadBitMatch MatchWqmThreadSource(Value value, const Program* program,
                                    const std::unordered_set<const Block*>& uniform_blocks, uint32_t& budget) {
	const ThreadBitMatch match = MatchThreadBitMask(value, program);
	if (match.mask.IsEmpty()) return {};
	const auto* wqm = match.mask.TryInstruction();
	if (wqm == nullptr || wqm->GetOpcode() != ValueOpcode::WqmU64 || wqm->NumArgs() < 1u ||
	    wqm->Parent() == nullptr || !uniform_blocks.contains(wqm->Parent())) {
		return {};
	}
	const Value src = wqm->Arg(0).Resolve();
	return IsSubgroupUniformMask(src, uniform_blocks, budget) ? ThreadBitMatch {src, match.wide} : ThreadBitMatch {};
}

bool IsQuadUniformWqm(Value value, const Program* program,
                      const std::unordered_set<const Block*>& uniform_blocks,
                      bool has_pixel_valid_mask, uint32_t& budget) {
	value = value.Resolve();
	if (program == nullptr || value.IsEmpty() || budget == 0u) return false;
	--budget;
	if (!MatchWqmThreadSource(value, program, uniform_blocks, budget).mask.IsEmpty()) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || inst->NumArgs() < 2u) return false;
	if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return IsQuadUniformWqm(inst->Arg(0), program, uniform_blocks, has_pixel_valid_mask, budget) &&
		       IsQuadUniformWqm(inst->Arg(1), program, uniform_blocks, has_pixel_valid_mask, budget);
	}
	if (inst->GetOpcode() == ValueOpcode::LogicalOr) {
		if (IsQuadUniformWqm(inst->Arg(0), program, uniform_blocks, has_pixel_valid_mask, budget) &&
		    IsQuadUniformWqm(inst->Arg(1), program, uniform_blocks, has_pixel_valid_mask, budget)) {
			return true;
		}
		if (has_pixel_valid_mask) {
			return false;
		}
		const ThreadBitMatch wqm_a = MatchWqmThreadSource(inst->Arg(0), program, uniform_blocks, budget);
		if (!wqm_a.mask.IsEmpty()) {
			const ThreadBitMatch other_b = MatchThreadBitMask(inst->Arg(1), program);
			if (other_b.mask == wqm_a.mask && other_b.wide == wqm_a.wide) return true;
		}
		const ThreadBitMatch wqm_b = MatchWqmThreadSource(inst->Arg(1), program, uniform_blocks, budget);
		if (!wqm_b.mask.IsEmpty()) {
			const ThreadBitMatch other_a = MatchThreadBitMask(inst->Arg(0), program);
			if (other_a.mask == wqm_b.mask && other_a.wide == wqm_b.wide) return true;
		}
	}
	return false;
}

bool IsSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectF32 ||
	       op == ValueOpcode::SelectF64 || op == ValueOpcode::SelectU32;
}

constexpr uint32_t MaxConjuncts = 16u;
constexpr uint32_t MaxIterations = 64u;

bool IsFalseImmediate(Value value) {
	value = value.Resolve();
	return !value.IsEmpty() && value.IsImmediate() && value.GetType() == Type::U1 && !value.U1();
}

bool IsTrueImmediate(Value value) {
	value = value.Resolve();
	return !value.IsEmpty() && value.IsImmediate() && value.GetType() == Type::U1 && value.U1();
}

bool CollectConjuncts(Value value, std::array<Value, MaxConjuncts>& out, uint32_t& count, uint32_t& budget) {
	value = value.Resolve();
	if (value.IsEmpty() || budget == 0u) return false;
	--budget;
	if (const auto* inst = value.TryInstruction();
	    inst != nullptr && inst->GetOpcode() == ValueOpcode::LogicalAnd) {
		return CollectConjuncts(inst->Arg(0), out, count, budget) &&
		       CollectConjuncts(inst->Arg(1), out, count, budget);
	}
	for (uint32_t i = 0; i < count; ++i) {
		if (out[i] == value) return true;
	}
	if (count >= MaxConjuncts) return false;
	out[count++] = value;
	return true;
}

bool GuardTargetImplied(const std::array<Value, MaxConjuncts>& g_terms, uint32_t g_count,
                        Value target, uint32_t& budget) {
	target = target.Resolve();
	if (g_count == 0u || target.IsEmpty() || budget == 0u) return false;
	--budget;
	if (IsTrueImmediate(target)) return true;
	for (uint32_t gi = 0; gi < g_count; ++gi) {
		if (g_terms[gi] == target) return true;
	}
	if (const auto* t_inst = target.TryInstruction(); t_inst != nullptr) {
		if (t_inst->GetOpcode() == ValueOpcode::LogicalAnd && t_inst->NumArgs() >= 2u) {
			return GuardTargetImplied(g_terms, g_count, t_inst->Arg(0), budget) &&
			       GuardTargetImplied(g_terms, g_count, t_inst->Arg(1), budget);
		}
		if (t_inst->GetOpcode() == ValueOpcode::LogicalOr && t_inst->NumArgs() >= 2u) {
			return GuardTargetImplied(g_terms, g_count, t_inst->Arg(0), budget) ||
			       GuardTargetImplied(g_terms, g_count, t_inst->Arg(1), budget);
		}
	}
	return false;
}

bool GuardConjunctsImply(const std::array<Value, MaxConjuncts>& g_terms, uint32_t g_count, Value target) {
	if (g_count == 0u) return false;
	for (uint32_t gi = 0; gi < g_count; ++gi) {
		if (IsFalseImmediate(g_terms[gi])) return false;
	}
	uint32_t budget = 32u;
	return GuardTargetImplied(g_terms, g_count, target, budget);
}

bool GuardConjunctsRefute(const std::array<Value, MaxConjuncts>& g_terms, uint32_t g_count, Value target) {
	target = target.Resolve();
	if (g_count == 0u || target.IsEmpty()) return false;
	for (uint32_t gi = 0; gi < g_count; ++gi) {
		if (IsFalseImmediate(g_terms[gi])) return false;
	}
	std::array<Value, MaxConjuncts> t_terms {};
	uint32_t t_count  = 0u;
	uint32_t t_budget = 32u;
	(void)CollectConjuncts(target, t_terms, t_count, t_budget);
	for (uint32_t gi = 0; gi < g_count; ++gi) {
		const auto* g_inst = g_terms[gi].TryInstruction();
		const Value g_not  = g_inst != nullptr && g_inst->GetOpcode() == ValueOpcode::LogicalNot
		                         ? g_inst->Arg(0).Resolve()
		                         : Value {};
		for (uint32_t ti = 0; ti < t_count; ++ti) {
			if (g_terms[gi] == t_terms[ti]) continue;
			if (!g_not.IsEmpty() && g_not == t_terms[ti]) return true;
			const auto* t_inst = t_terms[ti].TryInstruction();
			if (t_inst != nullptr && t_inst->GetOpcode() == ValueOpcode::LogicalNot &&
			    t_inst->Arg(0).Resolve() == g_terms[gi]) {
				return true;
			}
		}
	}
	return false;
}

bool GuardImplies(Value guard, Value target) {
	guard  = guard.Resolve();
	target = target.Resolve();
	if (guard.IsEmpty() || target.IsEmpty() || IsFalseImmediate(guard)) return false;
	if (guard == target) return true;
	std::array<Value, MaxConjuncts> g_terms {};
	uint32_t g_count  = 0u;
	uint32_t g_budget = 32u;
	(void)CollectConjuncts(guard, g_terms, g_count, g_budget);
	return GuardConjunctsImply(g_terms, g_count, target);
}

bool GuardRefutes(Value guard, Value target) {
	guard  = guard.Resolve();
	target = target.Resolve();
	if (guard.IsEmpty() || target.IsEmpty() || guard == target || IsFalseImmediate(guard)) return false;
	std::array<Value, MaxConjuncts> g_terms {};
	uint32_t g_count  = 0u;
	uint32_t g_budget = 32u;
	(void)CollectConjuncts(guard, g_terms, g_count, g_budget);
	return GuardConjunctsRefute(g_terms, g_count, target);
}

struct GuardSet {
	std::array<Value, MaxConjuncts>   terms {};
	std::array<uint8_t, MaxConjuncts> wqm {};
	uint32_t                          count = 0u;

	[[nodiscard]] bool Empty() const { return count == 0u; }

	void Add(Value value, bool from_wqm = false) {
		value = value.Resolve();
		if (value.IsEmpty() || count >= MaxConjuncts) return;
		for (uint32_t i = 0u; i < count; ++i) {
			if (terms[i] == value) {
				if (from_wqm) wqm[i] = 1u;
				return;
			}
		}
		wqm[count]     = from_wqm ? 1u : 0u;
		terms[count++] = value;
	}

	[[nodiscard]] bool Implies(Value target) const {
		return GuardConjunctsImply(terms, count, target);
	}

	[[nodiscard]] bool Refutes(Value target) const {
		return GuardConjunctsRefute(terms, count, target);
	}
};

class BlockDominators {
public:
	explicit BlockDominators(const BlockList& blocks) {
		if (blocks.empty()) return;
		const uint32_t count = static_cast<uint32_t>(blocks.size());
		m_index.reserve(count);
		for (uint32_t i = 0; i < count; ++i) {
			m_index.emplace(blocks[i], i);
		}
		constexpr uint32_t Unvisited = UINT32_MAX;
		std::vector<uint32_t> visited(count, 0u);
		std::vector<uint32_t> postorder;
		postorder.reserve(count);
		std::vector<std::pair<uint32_t, size_t>> stack;
		stack.reserve(count);
		visited[0] = 1u;
		stack.emplace_back(0u, 0u);
		while (!stack.empty()) {
			auto& [node, next_edge] = stack.back();
			const auto succs = blocks[node]->ImmSuccessors();
			if (next_edge < succs.size()) {
				const auto found = m_index.find(succs[next_edge++]);
				if (found != m_index.end() && visited[found->second] == 0u) {
					visited[found->second] = 1u;
					stack.emplace_back(found->second, 0u);
				}
			} else {
				postorder.push_back(node);
				stack.pop_back();
			}
		}
		std::vector<uint32_t> rpo;
		rpo.reserve(postorder.size());
		m_rpo.reserve(postorder.size());
		for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
			rpo.push_back(*it);
			m_rpo.push_back(blocks[*it]);
		}
		std::vector<uint32_t> rpo_num(count, Unvisited);
		for (uint32_t i = 0; i < rpo.size(); ++i) {
			rpo_num[rpo[i]] = i;
		}
		m_idom.assign(count, Unvisited);
		m_idom[0] = 0u;
		const auto intersect = [&](uint32_t a, uint32_t b) {
			while (a != b) {
				while (rpo_num[a] > rpo_num[b]) a = m_idom[a];
				while (rpo_num[b] > rpo_num[a]) b = m_idom[b];
			}
			return a;
		};
		bool changed = true;
		while (changed) {
			changed = false;
			for (size_t i = 1; i < rpo.size(); ++i) {
				const uint32_t b     = rpo[i];
				uint32_t       new_d = Unvisited;
				for (const auto* pred_block: blocks[b]->ImmPredecessors()) {
					const auto found = m_index.find(pred_block);
					if (found == m_index.end()) continue;
					const uint32_t p = found->second;
					if (m_idom[p] == Unvisited) continue;
					new_d = new_d == Unvisited ? p : intersect(p, new_d);
				}
				if (new_d != Unvisited && new_d != m_idom[b]) {
					m_idom[b] = new_d;
					changed   = true;
				}
			}
		}
	}

	[[nodiscard]] bool Dominates(const Block* a, const Block* b) const {
		if (a == nullptr || b == nullptr) return false;
		if (a == b) return true;
		return StrictlyDominates(a, b);
	}

	[[nodiscard]] bool StrictlyDominates(const Block* a, const Block* b) const {
		if (a == nullptr || b == nullptr || a == b) return false;
		const auto fa = m_index.find(a);
		const auto fb = m_index.find(b);
		if (fa == m_index.end() || fb == m_index.end()) return false;
		const uint32_t ia = fa->second;
		uint32_t       ib = fb->second;
		if (m_idom[ib] == UINT32_MAX) return false;
		while (ib != m_idom[ib]) {
			ib = m_idom[ib];
			if (ib == ia) return true;
		}
		return false;
	}

	[[nodiscard]] bool ValueStrictlyDominatesBlock(Value value, const Block* target) const {
		value = value.Resolve();
		if (value.IsEmpty() || target == nullptr) return false;
		if (value.IsImmediate()) return true;
		const auto* inst = value.TryInstruction();
		return inst != nullptr && inst->Parent() != nullptr && StrictlyDominates(inst->Parent(), target);
	}

	[[nodiscard]] const std::vector<Block*>& Rpo() const { return m_rpo; }

private:
	std::unordered_map<const Block*, uint32_t> m_index;
	std::vector<uint32_t>                      m_idom;
	std::vector<Block*>                        m_rpo;
};

Value ExecGuardForConsumer(const Use& use) {
	const auto* user = use.user;
	if (user == nullptr || user->Parent() == nullptr) return {};
	const auto op = user->GetOpcode();
	if (op == ValueOpcode::SetAttribute) {
		return use.operand == 0u && user->NumArgs() >= 2u ? user->Arg(1) : Value {};
	}
	if (op == ValueOpcode::ImageRead) {
		return use.operand == 1u && user->NumArgs() >= 3u ? user->Arg(2) : Value {};
	}
	if (op == ValueOpcode::ImageWrite) {
		return (use.operand == 1u || use.operand == 2u) && user->NumArgs() >= 4u ? user->Arg(3) : Value {};
	}
	if (ImageOpcodeInfoOf(op).access == ImageAccess::Atomic && user->NumArgs() >= 3u) {
		return use.operand >= 1u && use.operand + 1u < user->NumArgs() ? user->Arg(user->NumArgs() - 1u) : Value {};
	}
	return {};
}

class LaneGuards {
public:
	LaneGuards(const BlockList& blocks, const BlockDominators& doms, Program* program,
	           const std::unordered_set<const Block*>& uniform_blocks, bool has_pixel_valid_mask,
	           bool allow_wqm_quad)
	    : m_blocks(blocks), m_doms(doms), m_program(program), m_uniform_blocks(uniform_blocks),
	      m_has_pixel_valid_mask(has_pixel_valid_mask), m_allow_wqm_quad(allow_wqm_quad) {
		size_t inst_count = 0;
		for (auto* block: m_blocks) {
			for (auto& inst: *block) {
				inst.SetDefinition(0, static_cast<uint32_t>(++inst_count));
			}
		}
		m_guards.resize(inst_count);
		m_guard_wqm.assign(inst_count, 0u);
		m_pinned.assign(inst_count, 0u);
	}

	~LaneGuards() {
		for (auto* block: m_blocks) {
			for (auto& inst: *block) {
				inst.SetDefinition(0, 0u);
			}
		}
	}

	LaneGuards(const LaneGuards&)            = delete;
	LaneGuards& operator=(const LaneGuards&) = delete;

	void PinBlockRoots(const BlockList& blocks) {
		for (const auto* block: blocks) {
			for (const auto& root: {block->condition, block->indirect_target}) {
				if (const auto* inst = root.Resolve().TryInstruction(); inst != nullptr) {
					const auto slot = inst->Definition(0);
					if (slot != 0u && slot <= m_pinned.size()) {
						m_pinned[slot - 1u] = 1u;
					}
				}
			}
		}
	}

	void RecordGuardOf(const Inst& inst) {
		const auto slot = inst.Definition(0);
		if (slot == 0u || slot > m_pinned.size() || m_pinned[slot - 1u] != 0u || !inst.HasUses()) {
			return;
		}
		const bool is_phi    = inst.GetOpcode() == ValueOpcode::Phi;
		const bool is_sample = inst.GetOpcode() == ValueOpcode::ImageSampleRaw;
		if (!is_phi && !is_sample && !IsForwardableInst(inst, m_program)) {
			return;
		}
		const auto first_guards = Guards(inst.Uses().front());
		for (uint32_t i = 0u; i < first_guards.count; ++i) {
			const auto& guard = first_guards.terms[i];
			uint32_t budget   = 32u;
			bool     used_wqm = false;
			if (const auto common = FindCommonImpliedGuard(inst, guard, budget, used_wqm); !common.IsEmpty()) {
				if (!is_phi) {
					m_guards[slot - 1u]    = common;
					m_guard_wqm[slot - 1u] = used_wqm ? 1u : 0u;
					return;
				}
				uint32_t phi_budget = 32u;
				if (GuardValidForPhi(common, inst.Parent(), phi_budget)) {
					m_guards[slot - 1u]    = common;
					m_guard_wqm[slot - 1u] = used_wqm ? 1u : 0u;
					return;
				}
			}
		}
	}

	bool ForwardUses(Inst& select) const {
		const auto slot = select.Definition(0);
		if (slot != 0u && slot <= m_pinned.size() && m_pinned[slot - 1u] != 0u) return false;
		const auto condition   = select.Arg(0).Resolve();
		const auto reads_false = [&](const Use& use, bool& used_wqm) {
			if (IsSelect(use.user->GetOpcode()) && use.operand == 2 &&
			    GuardImplies(condition, use.user->Arg(0))) {
				return true;
			}
			return !(IsSelect(use.user->GetOpcode()) && use.operand == 0) &&
			       IsRefutedBy(use, condition, used_wqm);
		};
		const auto reads_true = [&](const Use& use, bool& used_wqm) {
			return !(IsSelect(use.user->GetOpcode()) && use.operand == 0) &&
			       IsGuardedBy(use, condition, used_wqm);
		};
		std::vector<Use> snapshot(select.Uses().begin(), select.Uses().end());
		bool             changed = false;
		for (const auto& use: snapshot) {
			if (use.user == nullptr || use.user->Parent() == nullptr) continue;
			bool used_wqm = false;
			if (reads_false(use, used_wqm)) {
				use.user->SetArg(use.operand, select.Arg(2));
				if (used_wqm && m_program != nullptr && m_program->stage == ShaderType::Pixel) {
					m_program->wqm_quad_lanes = true;
				}
				changed = true;
			} else if (reads_true(use, used_wqm)) {
				use.user->SetArg(use.operand, select.Arg(1));
				if (used_wqm && m_program != nullptr && m_program->stage == ShaderType::Pixel) {
					m_program->wqm_quad_lanes = true;
				}
				changed = true;
			}
		}
		if (!select.HasUses()) {
			select.Invalidate();
		}
		return changed;
	}

private:
	[[nodiscard]] bool GuardValidForPhi(Value value, const Block* phi_block, uint32_t& budget) const {
		value = value.Resolve();
		if (value.IsEmpty() || phi_block == nullptr || budget == 0u) return false;
		--budget;
		if (m_doms.ValueStrictlyDominatesBlock(value, phi_block)) return true;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->Parent() != phi_block) return false;
		if (inst->GetOpcode() == ValueOpcode::Phi) return true;
		if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
			return GuardValidForPhi(inst->Arg(0), phi_block, budget) &&
			       GuardValidForPhi(inst->Arg(1), phi_block, budget);
		}
		return false;
	}

	[[nodiscard]] bool TranslateGuardForPhiEdge(Value value, const Block* phi_block, const Block* pred,
	                                            GuardSet& out, uint32_t& budget) const {
		value = value.Resolve();
		if (value.IsEmpty() || budget == 0u || pred == nullptr) return false;
		--budget;
		if (m_doms.ValueStrictlyDominatesBlock(value, phi_block)) {
			if (IsFalseImmediate(value)) return false;
			uint32_t c_budget = 32u;
			return CollectConjuncts(value, out.terms, out.count, c_budget);
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->Parent() != phi_block) return false;
		if (inst->GetOpcode() == ValueOpcode::Phi) {
			const auto num_blocks = inst->NumPhiBlocks();
			for (size_t i = 0; i < num_blocks && i < inst->NumArgs(); ++i) {
				if (inst->PhiBlock(i) == pred) {
					const auto incoming = inst->Arg(i).Resolve();
					if (incoming.IsEmpty() || IsFalseImmediate(incoming)) return false;
					uint32_t c_budget = 32u;
					return CollectConjuncts(incoming, out.terms, out.count, c_budget);
				}
			}
			return false;
		}
		if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
			return TranslateGuardForPhiEdge(inst->Arg(0), phi_block, pred, out, budget) &&
			       TranslateGuardForPhiEdge(inst->Arg(1), phi_block, pred, out, budget);
		}
		return false;
	}

	[[nodiscard]] Value FindCommonImpliedGuard(const Inst& inst, Value candidate, uint32_t& budget,
	                                           bool& used_wqm) const {
		candidate = candidate.Resolve();
		if (candidate.IsEmpty() || budget == 0u) return {};
		--budget;
		bool any_wqm = false;
		if (std::ranges::all_of(inst.Uses(), [&](const Use& use) {
			    bool use_wqm = false;
			    if (!IsGuardedBy(use, candidate, use_wqm)) return false;
			    any_wqm |= use_wqm;
			    return true;
		    })) {
			used_wqm = any_wqm;
			return candidate;
		}
		const auto* c_inst = candidate.TryInstruction();
		if (c_inst == nullptr || c_inst->GetOpcode() != ValueOpcode::LogicalAnd) return {};
		bool left_wqm = false;
		if (const auto left = FindCommonImpliedGuard(inst, c_inst->Arg(0), budget, left_wqm); !left.IsEmpty()) {
			used_wqm = left_wqm;
			return left;
		}
		bool right_wqm = false;
		if (const auto right = FindCommonImpliedGuard(inst, c_inst->Arg(1), budget, right_wqm); !right.IsEmpty()) {
			used_wqm = right_wqm;
			return right;
		}
		return {};
	}

	[[nodiscard]] GuardSet Guards(const Use& use) const {
		GuardSet    out {};
		const auto* user = use.user;
		if (user == nullptr || user->Parent() == nullptr) return out;
		if (const auto exec_guard = ExecGuardForConsumer(use); !exec_guard.IsEmpty()) {
			out.Add(exec_guard);
			return out;
		}
		if (user->GetOpcode() == ValueOpcode::LogicalAnd && user->NumArgs() >= 2u && use.operand < 2u) {
			const auto  slot      = user->Definition(0);
			const bool  has_known = slot != 0u && slot <= m_guards.size() && m_pinned[slot - 1u] == 0u;
			const Value known     = has_known ? m_guards[slot - 1u] : Value {};
			const bool  known_wqm = has_known && m_guard_wqm[slot - 1u] != 0u;
			out.Add(user->Arg(use.operand == 0u ? 1u : 0u));
			out.Add(known, known_wqm);
			return out;
		}
		if (user->GetOpcode() == ValueOpcode::Phi) {
			const auto slot = user->Definition(0);
			if (slot == 0u || slot > m_guards.size() || use.operand >= user->NumPhiBlocks()) return out;
			const Value known = m_guards[slot - 1u];
			if (known.IsEmpty()) return out;
			if (m_doms.ValueStrictlyDominatesBlock(known, user->Parent())) {
				out.Add(known, m_guard_wqm[slot - 1u] != 0u);
				return out;
			}
			uint32_t budget = 32u;
			if (!TranslateGuardForPhiEdge(known, user->Parent(), user->PhiBlock(use.operand), out, budget)) {
				return {};
			}
			if (m_guard_wqm[slot - 1u] != 0u) {
				for (uint32_t i = 0u; i < out.count; ++i) out.wqm[i] = 1u;
			}
			return out;
		}
		if (user->GetOpcode() == ValueOpcode::ImageSampleRaw) {
			if (use.operand != 2u) return out;
			const auto  slot      = user->Definition(0);
			const bool  has_known = slot != 0u && slot <= m_guards.size();
			const Value known     = has_known ? m_guards[slot - 1u] : Value {};
			const bool  known_wqm = has_known && m_guard_wqm[slot - 1u] != 0u;
			if (IsForwardableInst(*user, m_program)) {
				out.Add(known, known_wqm);
				return out;
			}
			if (m_allow_wqm_quad && m_program != nullptr && m_program->stage == ShaderType::Pixel &&
			    user->NumArgs() >= 4u && !known.IsEmpty()) {
				const Value exec       = user->Arg(3);
				uint32_t    wqm_budget = 16u;
				if (IsQuadUniformWqm(exec, m_program, m_uniform_blocks, m_has_pixel_valid_mask, wqm_budget) &&
				    GuardImplies(known, exec)) {
					out.Add(exec, true);
				}
			}
			return out;
		}
		if (user->GetOpcode() == ValueOpcode::ImageGatherRaw && use.operand != 2u) return out;
		if (!IsForwardableInst(*user, m_program)) return out;
		if (IsSelect(user->GetOpcode())) {
			if (use.operand == 1) {
				out.Add(user->Arg(0));
			} else if (use.operand == 2) {
				if (const auto* c_inst = user->Arg(0).Resolve().TryInstruction();
				    c_inst != nullptr && c_inst->GetOpcode() == ValueOpcode::LogicalNot) {
					out.Add(c_inst->Arg(0));
				}
			}
		}
		const auto  slot      = user->Definition(0);
		const bool  has_known = slot != 0u && slot <= m_guards.size();
		const Value known     = has_known ? m_guards[slot - 1u] : Value {};
		const bool  known_wqm = has_known && m_guard_wqm[slot - 1u] != 0u;
		out.Add(known, known_wqm);
		return out;
	}

	[[nodiscard]] bool IsGuardedBy(const Use& use, const Value& condition, bool& used_wqm) const {
		used_wqm = false;
		const auto* user = use.user;
		if (user == nullptr || user->Parent() == nullptr) return false;
		if (user->GetOpcode() == ValueOpcode::Phi) {
			const auto slot = user->Definition(0);
			if (slot == 0u || slot > m_guards.size() || use.operand >= user->NumPhiBlocks()) return false;
			const Value known = m_guards[slot - 1u];
			if (known.IsEmpty()) return false;
			GuardSet translated;
			uint32_t budget = 32u;
			if (TranslateGuardForPhiEdge(known, user->Parent(), user->PhiBlock(use.operand), translated, budget) &&
			    translated.Implies(condition)) {
				used_wqm = m_guard_wqm[slot - 1u] != 0u;
				return true;
			}
			return false;
		}
		const auto guards = Guards(use);
		for (uint32_t i = 0u; i < guards.count; ++i) {
			if (guards.wqm[i] == 0u && GuardImplies(guards.terms[i], condition)) {
				used_wqm = false;
				return true;
			}
		}
		for (uint32_t i = 0u; i < guards.count; ++i) {
			if (guards.wqm[i] != 0u && GuardImplies(guards.terms[i], condition)) {
				used_wqm = true;
				return true;
			}
		}
		return false;
	}

	[[nodiscard]] bool IsRefutedBy(const Use& use, const Value& condition, bool& used_wqm) const {
		used_wqm = false;
		const auto* user = use.user;
		if (user == nullptr || user->Parent() == nullptr) return false;
		if (user->GetOpcode() == ValueOpcode::Phi) {
			const auto slot = user->Definition(0);
			if (slot == 0u || slot > m_guards.size() || use.operand >= user->NumPhiBlocks()) return false;
			const Value known = m_guards[slot - 1u];
			if (known.IsEmpty()) return false;
			GuardSet translated;
			uint32_t budget = 32u;
			if (TranslateGuardForPhiEdge(known, user->Parent(), user->PhiBlock(use.operand), translated, budget) &&
			    translated.Refutes(condition)) {
				used_wqm = m_guard_wqm[slot - 1u] != 0u;
				return true;
			}
			return false;
		}
		const auto guards = Guards(use);
		for (uint32_t i = 0u; i < guards.count; ++i) {
			if (guards.wqm[i] == 0u && GuardRefutes(guards.terms[i], condition)) {
				used_wqm = false;
				return true;
			}
		}
		for (uint32_t i = 0u; i < guards.count; ++i) {
			if (guards.wqm[i] != 0u && GuardRefutes(guards.terms[i], condition)) {
				used_wqm = true;
				return true;
			}
		}
		return false;
	}

	const BlockList&                        m_blocks;
	const BlockDominators&                  m_doms;
	Program*                                m_program = nullptr;
	const std::unordered_set<const Block*>& m_uniform_blocks;
	bool                                    m_has_pixel_valid_mask = false;
	bool                                    m_allow_wqm_quad       = true;
	std::vector<Value>                      m_guards;
	std::vector<uint8_t>                    m_guard_wqm;
	std::vector<uint8_t>                    m_pinned;
};

uint32_t RunForwardGuardedSelects(const BlockList& blocks, Program* program, bool allow_wqm_quad) {
	bool has_select = false;
	for (const auto* block: blocks) {
		for (const auto& inst: *block) {
			if (IsSelect(inst.GetOpcode())) {
				has_select = true;
				break;
			}
		}
		if (has_select) break;
	}
	if (!has_select) return 0u;
	BlockDominators                        doms(blocks);
	const std::unordered_set<const Block*> uniform_blocks = ComputeUniformEntryPrefix(blocks);
	const bool                             has_pixel_valid_mask =
	    program != nullptr && HasPixelValidMaskExport(*program);
	uint32_t total_forwarded = 0u;
	for (uint32_t iter = 0u; iter < MaxIterations; ++iter) {
		uint32_t pass_forwarded = 0u;
		{
			LaneGuards guards(blocks, doms, program, uniform_blocks, has_pixel_valid_mask, allow_wqm_quad);
			guards.PinBlockRoots(blocks);
			const auto& rpo = doms.Rpo();
			for (auto block = rpo.rbegin(); block != rpo.rend(); ++block) {
				auto& instructions = (*block)->Instructions();
				for (auto inst = instructions.rbegin(); inst != instructions.rend(); ++inst) {
					if (IsSelect(inst->GetOpcode()) && guards.ForwardUses(*inst)) {
						++pass_forwarded;
						continue;
					}
					guards.RecordGuardOf(*inst);
				}
			}
		}
		if (pass_forwarded == 0u) break;
		total_forwarded += pass_forwarded;
		EliminateDeadCode(blocks);
	}
	return total_forwarded;
}

}

uint32_t ForwardGuardedSelects(const BlockList& blocks) {
	return RunForwardGuardedSelects(blocks, nullptr, false);
}

uint32_t ForwardGuardedSelects(Program& program, bool allow_wqm_quad) {
	return RunForwardGuardedSelects(program.blocks, &program, allow_wqm_quad);
}

}
