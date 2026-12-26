#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

static_assert(alignof(Inst) >= 2u);

uintptr_t MakeLiteral(const Inst* inst, bool negated) {
	return reinterpret_cast<uintptr_t>(inst) | (negated ? uintptr_t {1} : uintptr_t {0});
}

struct ConditionSet {
	static constexpr size_t InlineCapacity = 4;

	size_t size() const { return total; }
	bool   empty() const { return total == 0; }
	void   clear() {
		total = 0;
		overflow.clear();
	}

	const uintptr_t* begin() const {
		return total <= InlineCapacity ? inline_items.data() : overflow.data();
	}
	const uintptr_t* end() const { return begin() + total; }

	void insert_sorted(uintptr_t literal) {
		if (total <= InlineCapacity) {
			for (size_t i = 0; i < total; ++i) {
				if (inline_items[i] == literal) return;
				if (inline_items[i] > literal) {
					if (total < InlineCapacity) {
						for (size_t j = total; j > i; --j) {
							inline_items[j] = inline_items[j - 1];
						}
						inline_items[i] = literal;
						++total;
						return;
					}
					spill_and_insert(i, literal);
					return;
				}
			}
			if (total < InlineCapacity) {
				inline_items[total++] = literal;
				return;
			}
			spill_and_insert(total, literal);
			return;
		}
		const auto found = std::ranges::lower_bound(overflow, literal);
		if (found == overflow.end() || *found != literal) {
			overflow.insert(found, literal);
			total = overflow.size();
		}
	}

	bool contains(uintptr_t literal) const {
		const auto* b = begin();
		const auto* e = end();
		if (total <= InlineCapacity) {
			for (size_t i = 0; i < total; ++i) {
				if (b[i] == literal) return true;
			}
			return false;
		}
		return std::binary_search(b, e, literal);
	}

	bool intersect_with(const ConditionSet& other) {
		if (total == 0) return false;
		const auto before = total;
		if (total <= InlineCapacity) {
			size_t write = 0;
			for (size_t i = 0; i < total; ++i) {
				if (other.contains(inline_items[i])) {
					inline_items[write++] = inline_items[i];
				}
			}
			total = write;
			return total != before;
		}
		std::erase_if(overflow, [&](uintptr_t c) { return !other.contains(c); });
		total = overflow.size();
		if (total <= InlineCapacity) {
			for (size_t i = 0; i < total; ++i) {
				inline_items[i] = overflow[i];
			}
			overflow.clear();
		}
		return total != before;
	}

	bool includes(const ConditionSet& other) const {
		return std::includes(begin(), end(), other.begin(), other.end());
	}

private:
	void spill_and_insert(size_t pos, uintptr_t literal) {
		overflow.reserve(InlineCapacity + 4);
		overflow.assign(inline_items.begin(), inline_items.begin() + pos);
		overflow.push_back(literal);
		overflow.insert(overflow.end(), inline_items.begin() + pos, inline_items.begin() + total);
		total = overflow.size();
	}

	std::array<uintptr_t, InlineCapacity> inline_items {};
	std::vector<uintptr_t>                overflow;
	size_t                                total = 0;
};

struct Demand {
	bool         reached        = false;
	bool         changed        = false;
	uint8_t      external_state = 2u;
	ConditionSet conditions;

	void Reset() {
		reached        = false;
		changed        = false;
		external_state = 2u;
		conditions.clear();
	}
};

struct DceScratch {
	std::vector<std::pair<Block*, Block::iterator>> iters;
	std::vector<Inst*>                              insts;
	std::vector<Inst*>                              pending;
	std::vector<Block*>                             branch_candidates;
	std::vector<Demand>                             demands;
	std::vector<std::pair<const Inst*, Demand>>     external_demands;
};

class DceScratchPool {
public:
	static constexpr size_t Capacity = 64;

	struct Guard {
		DceScratch* ptr   = nullptr;
		bool        owned = false;

		explicit Guard(DceScratchPool& p): pool(p) {
			for (auto& slot: pool.slots) {
				if (auto* taken = slot.exchange(nullptr, std::memory_order_acquire)) {
					ptr = taken;
					return;
				}
			}
			ptr   = new DceScratch();
			owned = true;
		}
		~Guard() {
			if (ptr == nullptr) {
				return;
			}
			for (auto& slot: pool.slots) {
				DceScratch* expected = nullptr;
				if (slot.compare_exchange_strong(expected, ptr, std::memory_order_release,
				                                 std::memory_order_relaxed)) {
					return;
				}
			}
			delete ptr;
		}
		Guard(const Guard&)            = delete;
		Guard& operator=(const Guard&) = delete;

		DceScratchPool& pool;
	};

	~DceScratchPool() {
		for (auto& slot: slots) {
			delete slot.exchange(nullptr, std::memory_order_relaxed);
		}
	}

	Guard Acquire() { return Guard(*this); }

private:
	std::array<std::atomic<DceScratch*>, Capacity> slots {};
};

DceScratchPool g_dce_pool;

}

void RemoveIdentities(Program& program) {
	for (auto& write: program.scalar_writes) {
		const auto value = write.value.Resolve();
		write.value = value.IsImmediate() && value.GetType() == Type::U32 ? value : Value {};
	}
	auto        scratch       = g_dce_pool.Acquire();
	auto&       to_erase      = scratch.ptr->iters;
	auto&       dirty_sources = scratch.ptr->insts;
	to_erase.clear();
	dirty_sources.clear();
	for (auto* block: program.blocks) {
		block->condition       = block->condition.Resolve();
		block->indirect_target = block->indirect_target.Resolve();
		for (auto it = block->begin(); it != block->end(); ++it) {
			if (it->GetOpcode() != ValueOpcode::Identity) {
				continue;
			}
			to_erase.emplace_back(block, it);
			if (auto* direct = it->Arg(0).TryInstruction();
			    direct != nullptr && (direct->Parent() == nullptr || direct->GetOpcode() != ValueOpcode::Identity) &&
			    direct->Definition(0) == 0u) {
				direct->SetDefinition(0, 1u);
				dirty_sources.push_back(direct);
			}
			if (it->uses.empty()) {
				continue;
			}
			const auto replacement = it->Arg(0).Resolve();
			auto*      target      = replacement.TryInstruction();
			const auto old_uses    = std::exchange(it->uses, {});
			for (const auto& use: old_uses) {
				if (use.user->Parent() != nullptr && use.user->GetOpcode() == ValueOpcode::Identity) {
					continue;
				}
				Inst::ArgSlot(*use.user, use.operand) = replacement;
				if (target != nullptr) {
					target->uses.push_back(use);
				}
			}
		}
	}
	if (to_erase.empty()) {
		return;
	}
	const auto is_identity_use = [](const Use& use) {
		return use.user->Parent() != nullptr && use.user->GetOpcode() == ValueOpcode::Identity;
	};
	for (auto* src: dirty_sources) {
		src->SetDefinition(0, 0u);
		if (!src->uses.empty()) {
			src->uses.erase_if(is_identity_use);
		}
	}
	for (const auto& [block, it]: to_erase) {
		it->DropArgs();
		block->Instructions().erase(it);
	}
}

void EliminateDeadCode(const BlockList& blocks) {
	auto  scratch           = g_dce_pool.Acquire();
	auto& pending           = scratch.ptr->pending;
	auto& dead_iters        = scratch.ptr->iters;
	auto& dirty_live        = scratch.ptr->insts;
	auto& branch_candidates = scratch.ptr->branch_candidates;
	branch_candidates.clear();
	for (auto* block: blocks) {
		const auto& term = block->terminator;
		if (term.kind == CFG::TerminatorKind::ConditionalBranch && !term.loop_header &&
		    !block->condition.IsImmediate()) {
			branch_candidates.push_back(block);
		}
	}
	bool changed;
	do {
		pending.clear();
		dead_iters.clear();
		dirty_live.clear();
		size_t total_insts = 0;
		size_t live_count  = 0;
		for (auto* block: blocks) {
			for (auto& inst: *block) {
				++total_insts;
				inst.live = HasSideEffects(inst.GetOpcode());
				if (inst.live) {
					++live_count;
					pending.push_back(&inst);
				}
			}
		}
		const auto drain_pending = [&] {
			while (!pending.empty()) {
				const auto* inst = pending.back();
				pending.pop_back();
				for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
					auto* input = inst->Arg(arg).TryInstruction();
					if (input != nullptr && input->Parent() != nullptr && !input->live) {
						input->live = true;
						++live_count;
						pending.push_back(input);
					}
				}
			}
		};
		drain_pending();
		if (live_count < total_insts) {
			for (auto* block: blocks) {
				for (auto it = block->begin(); it != block->end(); ++it) {
					if (it->live) {
						continue;
					}
					if (std::ranges::any_of(it->Uses(), [](const Use& use) { return use.user->Parent() == nullptr; })) {
						it->live = true;
						++live_count;
						pending.push_back(&*it);
					} else {
						dead_iters.emplace_back(block, it);
					}
				}
			}
			if (!pending.empty()) {
				drain_pending();
				std::erase_if(dead_iters, [](const auto& item) { return item.second->live; });
			}
		}
		if (!dead_iters.empty()) {
			const auto is_dead_use = [](const Use& use) {
				return use.user->Parent() != nullptr && !use.user->live;
			};
			for (const auto& [block, it]: dead_iters) {
				for (size_t arg = 0; arg < it->NumArgs(); ++arg) {
					auto* input = it->Arg(arg).TryInstruction();
					if (input == nullptr) {
						continue;
					}
					if (input->Parent() == nullptr) {
						it->RemoveUse(input, arg);
					} else if (input->live && input->Definition(0) == 0u) {
						input->SetDefinition(0, 1u);
						dirty_live.push_back(input);
					}
				}
			}
			for (auto* input: dirty_live) {
				input->SetDefinition(0, 0u);
				if (!input->uses.empty()) {
					input->uses.erase_if(is_dead_use);
				}
			}
			for (const auto& [block, it]: dead_iters) {
				it->DropArgs();
				block->Instructions().erase(it);
			}
		}

		changed = false;
		for (auto* block: branch_candidates) {
			if (block->condition.IsImmediate()) continue;
			const auto& term = block->terminator;
			for (const bool take_true: {false, true}) {
				const auto* empty = take_true ? term.false_block : term.true_block;
				const auto* merge = take_true ? term.true_block : term.false_block;
				if (empty == nullptr || merge == nullptr || !empty->empty() ||
				    empty->terminator.loop_header || merge->terminator.loop_header ||
				    empty->terminator.kind != CFG::TerminatorKind::Branch ||
				    empty->terminator.true_block != merge ||
				    std::ranges::any_of(*merge, [](const Inst& inst) {
					    return inst.GetOpcode() == ValueOpcode::Phi;
				    })) continue;
				const auto resolved_condition = block->condition.Resolve();
				for (auto& inst: *block) {
					if (inst.GetOpcode() == ValueOpcode::Reference &&
					    inst.Arg(0).Resolve() == resolved_condition)
						inst.SetArg(0, Value(take_true));
				}
				block->condition = Value(take_true);
				changed = true;
				break;
			}
		}
	} while (changed);
}

bool IsLaneLocal(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::Identity:
		case ValueOpcode::BitCastU16F16:
		case ValueOpcode::BitCastF16U16:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::BitCastU64F64:
		case ValueOpcode::BitCastF64U64:
		case ValueOpcode::ConvertU16U32:
		case ValueOpcode::ConvertU32U16:
		case ValueOpcode::ConvertU8U32:
		case ValueOpcode::ConvertU32U8:
		case ValueOpcode::ConvertF32F16:
		case ValueOpcode::ConvertF32F16Lane:
		case ValueOpcode::ConvertF16F32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertF32S32:
		case ValueOpcode::ConvertF64S32:
		case ValueOpcode::ConvertF32F64:
		case ValueOpcode::ConvertF64F32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::ConvertF64U32:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeConstructU32x3:
		case ValueOpcode::CompositeConstructF32x2:
		case ValueOpcode::CompositeConstructU32x4:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::CompositeExtractU32x3:
		case ValueOpcode::CompositeExtractU32x4:
		case ValueOpcode::PackHalf2x16:
		case ValueOpcode::PackSnorm2x16:
		case ValueOpcode::PackUnorm2x16:
		case ValueOpcode::PackFloat2x16Rtz:
		case ValueOpcode::FPAbs32:
		case ValueOpcode::FPNeg32:
		case ValueOpcode::FPSaturate32:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IMul32:
		case ValueOpcode::UDiv32:
		case ValueOpcode::SMulHi:
		case ValueOpcode::UMulHi:
		case ValueOpcode::IAbs32:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::BitReverse32:
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindUMsb32:
		case ValueOpcode::FindILsb32:
		case ValueOpcode::SMin32:
		case ValueOpcode::UMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMinTri32:
		case ValueOpcode::UMinTri32:
		case ValueOpcode::SMaxTri32:
		case ValueOpcode::UMaxTri32:
		case ValueOpcode::SMedTri32:
		case ValueOpcode::UMedTri32:
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThan64:
		case ValueOpcode::SLessThanEqual64:
		case ValueOpcode::ULessThanEqual64:
		case ValueOpcode::UGreaterThanEqual64:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThan64:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThan64:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::UGreaterThanEqual32:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdEqual64:
		case ValueOpcode::FPOrdLessThanEqual64:
		case ValueOpcode::FPOrdGreaterThanEqual64:
		case ValueOpcode::FPOrdNotEqual64:
		case ValueOpcode::FPOrdLessThan64:
		case ValueOpcode::FPOrdGreaterThan64:
		case ValueOpcode::FPUnordEqual64:
		case ValueOpcode::FPUnordNotEqual64:
		case ValueOpcode::FPUnordLessThan64:
		case ValueOpcode::FPUnordGreaterThan64:
		case ValueOpcode::FPUnordLessThanEqual64:
		case ValueOpcode::FPUnordGreaterThanEqual64:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPUnordNotEqual32:
		case ValueOpcode::FPOrdLessThan32:
		case ValueOpcode::FPUnordLessThan32:
		case ValueOpcode::FPOrdGreaterThan32:
		case ValueOpcode::FPUnordGreaterThan32:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPUnordLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPUnordGreaterThanEqual32:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPIsNan64:
		case ValueOpcode::FPCmpClass32:
		case ValueOpcode::FPCmpClass16:
		case ValueOpcode::FPAdd32:
		case ValueOpcode::FPSub32:
		case ValueOpcode::FPFma32:
		case ValueOpcode::FPMad32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPAdd64:
		case ValueOpcode::FPMul64:
		case ValueOpcode::FPFma64:
		case ValueOpcode::FPRecip64:
		case ValueOpcode::FPRecipSqrt64:
		case ValueOpcode::FPMin32:
		case ValueOpcode::FPMax32:
		case ValueOpcode::FPMin64:
		case ValueOpcode::FPMax64:
		case ValueOpcode::PackedFPAdd16x2:
		case ValueOpcode::PackedFPMul16x2:
		case ValueOpcode::PackedFPFma16x2:
		case ValueOpcode::PackedFPMin16x2:
		case ValueOpcode::PackedFPMax16x2:
		case ValueOpcode::FPAdd16:
		case ValueOpcode::FPSub16:
		case ValueOpcode::FPMul16:
		case ValueOpcode::FPFma16:
		case ValueOpcode::FPMin16:
		case ValueOpcode::FPMax16:
		case ValueOpcode::FPAbs16:
		case ValueOpcode::FPNeg16:
		case ValueOpcode::ExtractF16Lane:
		case ValueOpcode::InsertF16Lane:
		case ValueOpcode::FPMinTri32:
		case ValueOpcode::FPMaxTri32:
		case ValueOpcode::FPMedTri32:
		case ValueOpcode::FPRecip32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPRecipSqrt32:
		case ValueOpcode::FPSqrt:
		case ValueOpcode::FPSin:
		case ValueOpcode::FPCos:
		case ValueOpcode::FPExp2:
		case ValueOpcode::FPLog2:
		case ValueOpcode::FPLdexp:
		case ValueOpcode::FPRoundEven32:
		case ValueOpcode::FPFloor32:
		case ValueOpcode::FPCeil32:
		case ValueOpcode::FPTrunc32:
		case ValueOpcode::FPFloor64:
		case ValueOpcode::FPCeil64:
		case ValueOpcode::FPTrunc64:
		case ValueOpcode::FPFract32:
		case ValueOpcode::FPFract64: return true;
		default: return false;
	}
}

namespace {

bool IsPredicatedPerLane(const Inst& inst) {
	const auto op = inst.GetOpcode();
	if (inst.NumArgs() == 0 || inst.Arg(inst.NumArgs() - 1).GetType() != Type::U1) {
		return false;
	}
	switch (SharedAccessOf(op)) {
		case SharedAccess::Append:
		case SharedAccess::Consume: return false;
		case SharedAccess::None: break;
		default: return true;
	}
	switch (op) {
		case ValueOpcode::ImageRead:
		case ValueOpcode::ImageWrite: return true;
		default: break;
	}
	return BufferAccessOf(op) != BufferAccess::None ||
	       AddressOpcodeInfoOf(op).access != AddressAccess::None;
}

bool IsRefutedBy(Value condition, const ConditionSet& known, uint32_t depth = 0);

bool IsImpliedBy(Value condition, const ConditionSet& known, uint32_t depth = 0) {
	condition = condition.Resolve();
	if (condition.IsImmediate()) {
		return condition.GetType() == Type::U1 && condition.U1();
	}
	if (depth >= 16u) {
		return false;
	}
	const auto* inst = condition.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	if (known.contains(MakeLiteral(inst, false))) {
		return true;
	}
	switch (inst->GetOpcode()) {
		case ValueOpcode::LogicalNot: return IsRefutedBy(inst->Arg(0), known, depth + 1u);
		case ValueOpcode::LogicalAnd:
			return IsImpliedBy(inst->Arg(0), known, depth + 1u) &&
			       IsImpliedBy(inst->Arg(1), known, depth + 1u);
		case ValueOpcode::LogicalOr:
			return IsImpliedBy(inst->Arg(0), known, depth + 1u) ||
			       IsImpliedBy(inst->Arg(1), known, depth + 1u);
		default: return false;
	}
}

bool IsRefutedBy(Value condition, const ConditionSet& known, uint32_t depth) {
	condition = condition.Resolve();
	if (condition.IsImmediate()) {
		return condition.GetType() == Type::U1 && !condition.U1();
	}
	if (depth >= 16u) {
		return false;
	}
	const auto* inst = condition.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	if (known.contains(MakeLiteral(inst, true))) {
		return true;
	}
	switch (inst->GetOpcode()) {
		case ValueOpcode::LogicalNot: return IsImpliedBy(inst->Arg(0), known, depth + 1u);
		case ValueOpcode::LogicalAnd:
			return IsRefutedBy(inst->Arg(0), known, depth + 1u) ||
			       IsRefutedBy(inst->Arg(1), known, depth + 1u);
		case ValueOpcode::LogicalOr:
			return IsRefutedBy(inst->Arg(0), known, depth + 1u) &&
			       IsRefutedBy(inst->Arg(1), known, depth + 1u);
		default: return false;
	}
}

void AddConditions(Value condition, bool negated, ConditionSet& conditions,
                   const ConditionSet* known = nullptr, uint32_t depth = 0) {
	if (depth >= 16u) {
		return;
	}
	condition = condition.Resolve();
	if (condition.IsImmediate()) {
		return;
	}
	const auto* inst = condition.TryInstruction();
	if (inst == nullptr) {
		return;
	}
	const auto op = inst->GetOpcode();
	if (op == ValueOpcode::LogicalNot) {
		AddConditions(inst->Arg(0), !negated, conditions, known, depth + 1u);
		return;
	}
	if (!negated && op == ValueOpcode::LogicalAnd) {
		AddConditions(inst->Arg(0), false, conditions, known, depth + 1u);
		AddConditions(inst->Arg(1), false, conditions, known, depth + 1u);
		return;
	}
	if (negated && op == ValueOpcode::LogicalOr) {
		AddConditions(inst->Arg(0), true, conditions, known, depth + 1u);
		AddConditions(inst->Arg(1), true, conditions, known, depth + 1u);
		return;
	}
	if (negated && op == ValueOpcode::LogicalAnd) {
		conditions.insert_sorted(MakeLiteral(inst, true));
		if (known != nullptr) {
			if (IsImpliedBy(inst->Arg(0), *known)) {
				AddConditions(inst->Arg(1), true, conditions, known, depth + 1u);
			}
			if (IsImpliedBy(inst->Arg(1), *known)) {
				AddConditions(inst->Arg(0), true, conditions, known, depth + 1u);
			}
		}
		return;
	}
	if (!negated && op == ValueOpcode::LogicalOr) {
		conditions.insert_sorted(MakeLiteral(inst, false));
		if (known != nullptr) {
			if (IsRefutedBy(inst->Arg(0), *known)) {
				AddConditions(inst->Arg(1), false, conditions, known, depth + 1u);
			}
			if (IsRefutedBy(inst->Arg(1), *known)) {
				AddConditions(inst->Arg(0), false, conditions, known, depth + 1u);
			}
		}
		return;
	}
	conditions.insert_sorted(MakeLiteral(inst, negated));
}

bool IsSelectOpcode(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32 || op == ValueOpcode::SelectF64;
}

}

uint32_t EliminateMaskedSelects(const BlockList& blocks) {
	bool has_select = false;
	for (auto* block: blocks) {
		for (const auto& inst: *block) {
			if (IsSelectOpcode(inst.GetOpcode())) {
				has_select = true;
				break;
			}
		}
		if (has_select) {
			break;
		}
	}
	if (!has_select) {
		return 0;
	}
	struct PassIndexReset {
		const BlockList& blocks;
		~PassIndexReset() {
			for (auto* block: blocks) {
				for (auto& inst: *block) {
					inst.SetDefinition(0, 0u);
				}
			}
		}
	};
	size_t inst_count = 0;
	for (auto* block: blocks) {
		for (auto& inst: *block) {
			inst.SetDefinition(0, static_cast<uint32_t>(++inst_count));
		}
	}
	const PassIndexReset reset {blocks};
	auto                 pool_guard       = g_dce_pool.Acquire();
	auto&                demands          = pool_guard.ptr->demands;
	auto&                external_demands = pool_guard.ptr->external_demands;
	if (demands.size() < inst_count) {
		demands.resize(inst_count);
	}
	for (size_t i = 0; i < inst_count; ++i) {
		demands[i].Reset();
	}
	external_demands.clear();
	const auto demand_for = [&](const Inst* inst) -> Demand& {
		const auto slot = inst->Definition(0);
		if (slot != 0u && slot <= inst_count) {
			return demands[slot - 1u];
		}
		for (auto& [key, val]: external_demands) {
			if (key == inst) {
				return val;
			}
		}
		external_demands.emplace_back(inst, Demand {});
		return external_demands.back().second;
	};
	const auto is_external = [](const Inst& inst, Demand& entry) -> bool {
		if (entry.external_state == 2u) {
			entry.external_state =
			    std::ranges::any_of(inst.Uses(), [](const Use& use) { return use.user->Parent() == nullptr; })
			        ? 1u : 0u;
		}
		return entry.external_state != 0u;
	};
	const auto meet = [&](Value value, const ConditionSet& conditions) {
		value = value.Resolve();
		const auto* inst = value.IsImmediate() ? nullptr : value.TryInstruction();
		if (inst == nullptr) {
			return false;
		}
		auto& demand = demand_for(inst);
		if (!demand.reached) {
			demand.reached    = true;
			demand.changed    = true;
			demand.conditions = conditions;
			return true;
		}
		const bool changed = demand.conditions.intersect_with(conditions);
		demand.changed |= changed;
		return changed;
	};
	const ConditionSet every_lane;
	ConditionSet       scratch;
	ConditionSet       scratch_chosen;
	uint32_t           replaced = 0;
	for (bool changed = true, first = true; changed; first = false) {
		changed = false;
		for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
			for (const auto& value: {(*block)->condition, (*block)->indirect_target}) {
				if (first && !value.IsEmpty()) changed |= meet(value, every_lane);
			}
			auto& instructions = (*block)->Instructions();
			for (auto inst = instructions.rbegin(); inst != instructions.rend(); ++inst) {
				const auto op = inst->GetOpcode();
				if (IsLaneLocal(op)) {
					auto& entry = demand_for(&*inst);
					if (!first) {
						if (!entry.reached || !entry.changed || is_external(*inst, entry)) {
							continue;
						}
					} else if (is_external(*inst, entry)) {
						for (size_t arg = 0; arg < inst->NumArgs(); arg++) {
							changed |= meet(inst->Arg(arg), every_lane);
						}
						continue;
					} else if (!entry.reached || !entry.changed) {
						continue;
					}
					entry.changed = false;
					scratch       = entry.conditions;
					const bool select = IsSelectOpcode(op);
					if (select) {
						const auto cond = inst->Arg(0);
						if (IsImpliedBy(cond, scratch)) {
							changed |= meet(inst->Arg(1), scratch);
						} else if (IsRefutedBy(cond, scratch)) {
							changed |= meet(inst->Arg(2), scratch);
						} else {
							changed |= meet(cond, scratch);
							scratch_chosen = scratch;
							AddConditions(cond, false, scratch_chosen, &scratch);
							changed |= meet(inst->Arg(1), scratch_chosen);
							scratch_chosen = scratch;
							AddConditions(cond, true, scratch_chosen, &scratch);
							changed |= meet(inst->Arg(2), scratch_chosen);
						}
					} else {
						for (size_t arg = 0; arg < inst->NumArgs(); arg++) {
							changed |= meet(inst->Arg(arg), scratch);
						}
					}
				} else if (!first) {
					continue;
				} else if (IsPredicatedPerLane(*inst) && !is_external(*inst, demand_for(&*inst))) {
					const auto predicate = inst->Arg(inst->NumArgs() - 1);
					scratch.clear();
					AddConditions(predicate, false, scratch);
					for (size_t arg = 0; arg + 1 < inst->NumArgs(); arg++) {
						changed |= meet(inst->Arg(arg), scratch);
					}
					changed |= meet(predicate, every_lane);
				} else {
					for (size_t arg = 0; arg < inst->NumArgs(); arg++) {
						changed |= meet(inst->Arg(arg), every_lane);
					}
				}
			}
		}
	}
	for (auto* block: blocks) {
		for (auto& inst: *block) {
			if (!IsSelectOpcode(inst.GetOpcode())) {
				continue;
			}
			auto& entry = demand_for(&inst);
			if (!entry.reached || is_external(inst, entry)) {
				continue;
			}
			if (IsImpliedBy(inst.Arg(0), entry.conditions)) {
				inst.ReplaceUsesWith(inst.Arg(1).Resolve());
				replaced++;
			} else if (IsRefutedBy(inst.Arg(0), entry.conditions)) {
				inst.ReplaceUsesWith(inst.Arg(2).Resolve());
				replaced++;
			}
		}
	}
	return replaced;
}

}
