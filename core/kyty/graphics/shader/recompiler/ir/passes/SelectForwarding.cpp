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
			if (!guard.IsEmpty() && std::ranges::all_of(inst.Uses(), [&](const Use& use) {
				    return IsGuardedBy(use, guard);
			    })) {
				m_guards.emplace(&inst, guard);
				return;
			}
		}
	}

	bool ForwardIfEveryUseAllows(Inst& select) const {
		if (m_pinned.contains(&select)) return false;
		const auto condition   = select.Arg(0);
		const auto reads_false = [&](const Use& use) {
			return use.user->Parent() != nullptr && IsSelect(use.user->GetOpcode()) &&
			       use.operand == 2 && use.user->Arg(0) == condition;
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
	[[nodiscard]] std::array<Value, 2> Guards(const Use& use) const {
		const auto* user = use.user;
		if (user->Parent() == nullptr || !IsForwardableLaneLocal(user->GetOpcode())) return {};
		const auto found = m_guards.find(user);
		return {IsSelect(user->GetOpcode()) && use.operand == 1 ? user->Arg(0) : Value {},
		        found != m_guards.end() ? found->second : Value {}};
	}

	[[nodiscard]] bool IsGuardedBy(const Use& use, const Value& condition) const {
		const auto guards = Guards(use);
		return guards[0] == condition || guards[1] == condition;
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
