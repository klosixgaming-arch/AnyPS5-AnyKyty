#include "graphics/shader/recompiler/ir/passes/SelectForwarding.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

bool IsForwardableLaneLocal(ValueOpcode op) {
	return op != ValueOpcode::Identity && op != ValueOpcode::UDiv32 && IsLaneLocal(op);
}

bool IsSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectF32 ||
	       op == ValueOpcode::SelectF64 || op == ValueOpcode::SelectU32;
}

constexpr uint32_t MaxConjuncts = 16u;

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

bool GuardImplies(Value guard, Value target) {
	guard  = guard.Resolve();
	target = target.Resolve();
	if (guard.IsEmpty() || target.IsEmpty()) return false;
	if (guard == target) return true;
	const auto* g_inst = guard.TryInstruction();
	if (g_inst == nullptr || g_inst->GetOpcode() != ValueOpcode::LogicalAnd) return false;
	std::array<Value, MaxConjuncts> g_terms {};
	std::array<Value, MaxConjuncts> t_terms {};
	uint32_t g_count  = 0u;
	uint32_t t_count  = 0u;
	uint32_t g_budget = 32u;
	uint32_t t_budget = 32u;
	(void)CollectConjuncts(guard, g_terms, g_count, g_budget);
	if (!CollectConjuncts(target, t_terms, t_count, t_budget) || t_count == 0u) return false;
	for (uint32_t ti = 0; ti < t_count; ++ti) {
		bool matched = false;
		for (uint32_t gi = 0; gi < g_count; ++gi) {
			if (g_terms[gi] == t_terms[ti]) {
				matched = true;
				break;
			}
		}
		if (!matched) return false;
	}
	return true;
}

bool GuardRefutes(Value guard, Value target) {
	guard  = guard.Resolve();
	target = target.Resolve();
	if (guard.IsEmpty() || target.IsEmpty() || guard == target) return false;
	std::array<Value, MaxConjuncts> g_terms {};
	std::array<Value, MaxConjuncts> t_terms {};
	uint32_t g_count  = 0u;
	uint32_t t_count  = 0u;
	uint32_t g_budget = 32u;
	uint32_t t_budget = 32u;
	(void)CollectConjuncts(guard, g_terms, g_count, g_budget);
	(void)CollectConjuncts(target, t_terms, t_count, t_budget);
	for (uint32_t gi = 0; gi < g_count; ++gi) {
		const auto* g_inst = g_terms[gi].TryInstruction();
		const Value g_not  = g_inst != nullptr && g_inst->GetOpcode() == ValueOpcode::LogicalNot
		                         ? g_inst->Arg(0).Resolve()
		                         : Value {};
		for (uint32_t ti = 0; ti < t_count; ++ti) {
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

class LaneGuards {
public:
	void PinBlockRoots(const BlockList& blocks) {
		for (const auto* block: blocks) {
			for (const auto& root: {block->condition, block->indirect_target}) {
				if (const auto* inst = root.Resolve().TryInstruction(); inst != nullptr) {
					m_pinned.insert(inst);
				}
			}
		}
	}

	void RecordGuardOf(const Inst& inst) {
		if (m_pinned.contains(&inst) || !IsForwardableLaneLocal(inst.GetOpcode()) || !inst.HasUses()) return;
		for (const auto& guard: Guards(inst.Uses().front())) {
			uint32_t budget = 32u;
			if (const auto common = FindCommonImpliedGuard(inst, guard, budget); !common.IsEmpty()) {
				m_guards.emplace(&inst, common);
				return;
			}
		}
	}

	bool ForwardIfEveryUseAllows(Inst& select) const {
		if (m_pinned.contains(&select)) return false;
		const auto condition   = select.Arg(0).Resolve();
		const auto reads_false = [&](const Use& use) {
			if (use.user->Parent() == nullptr) return false;
			if (IsSelect(use.user->GetOpcode()) && use.operand == 2 &&
			    GuardImplies(condition, use.user->Arg(0))) {
				return true;
			}
			return !(IsSelect(use.user->GetOpcode()) && use.operand == 0) &&
			       IsRefutedBy(use, condition);
		};
		const auto reads_true = [&](const Use& use) {
			return !(IsSelect(use.user->GetOpcode()) && use.operand == 0) &&
			       IsGuardedBy(use, condition);
		};
		if (!std::ranges::all_of(select.Uses(), [&](const Use& use) {
			    return reads_false(use) || reads_true(use);
		    })) {
			return false;
		}
		while (select.HasUses()) {
			const auto use = select.Uses().front();
			use.user->SetArg(use.operand, select.Arg(reads_false(use) ? 2 : 1));
		}
		select.Invalidate();
		return true;
	}

private:
	[[nodiscard]] Value FindCommonImpliedGuard(const Inst& inst, Value candidate, uint32_t& budget) const {
		candidate = candidate.Resolve();
		if (candidate.IsEmpty() || budget == 0u) return {};
		--budget;
		if (std::ranges::all_of(inst.Uses(), [&](const Use& use) {
			    return IsGuardedBy(use, candidate);
		    })) {
			return candidate;
		}
		const auto* c_inst = candidate.TryInstruction();
		if (c_inst == nullptr || c_inst->GetOpcode() != ValueOpcode::LogicalAnd) return {};
		if (const auto left = FindCommonImpliedGuard(inst, c_inst->Arg(0), budget); !left.IsEmpty()) {
			return left;
		}
		return FindCommonImpliedGuard(inst, c_inst->Arg(1), budget);
	}

	[[nodiscard]] std::array<Value, 2> Guards(const Use& use) const {
		const auto* user = use.user;
		if (user->Parent() == nullptr || !IsForwardableLaneLocal(user->GetOpcode())) return {};
		const auto found = m_guards.find(user);
		return {IsSelect(user->GetOpcode()) && use.operand == 1 ? user->Arg(0) : Value {},
		        found != m_guards.end() ? found->second : Value {}};
	}

	[[nodiscard]] bool IsGuardedBy(const Use& use, const Value& condition) const {
		const auto guards = Guards(use);
		return GuardImplies(guards[0], condition) || GuardImplies(guards[1], condition);
	}

	[[nodiscard]] bool IsRefutedBy(const Use& use, const Value& condition) const {
		const auto guards = Guards(use);
		return GuardRefutes(guards[0], condition) || GuardRefutes(guards[1], condition);
	}

	std::unordered_map<const Inst*, Value> m_guards;
	std::unordered_set<const Inst*>        m_pinned;
};

}

uint32_t ForwardGuardedSelects(const BlockList& blocks) {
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
	LaneGuards guards;
	guards.PinBlockRoots(blocks);
	uint32_t forwarded = 0u;
	for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
		auto& instructions = (*block)->Instructions();
		for (auto inst = instructions.rbegin(); inst != instructions.rend(); ++inst) {
			if (IsSelect(inst->GetOpcode()) && guards.ForwardIfEveryUseAllows(*inst)) {
				++forwarded;
				continue;
			}
			guards.RecordGuardOf(*inst);
		}
	}
	return forwarded;
}

}
