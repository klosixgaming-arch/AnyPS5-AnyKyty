#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/RelativeVgprLowering.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

class FoldWorklist;
thread_local FoldWorklist* g_active_worklist = nullptr;

Value Arg(const Inst& inst, size_t index) {
	return inst.Arg(index).Resolve();
}

bool IsImmediate(Value value, Type type) {
	return value.IsImmediate() && value.GetType() == type;
}

void Replace(Inst& inst, Value value);

bool HasOneUse(const Inst& inst) {
	size_t count = 0;
	for (const auto& use: inst.Uses()) {
		if (use.user->GetOpcode() != ValueOpcode::Identity && ++count > 1u) return false;
	}
	return count == 1u;
}

class FoldWorklist {
public:
	struct Location {
		Block::iterator instruction;
		bool            queued = false;
	};

	struct Scratch {
		struct CseSlot {
			uint64_t hash = 0;
			uint32_t gen  = 0;
			Inst*    inst = nullptr;
		};
		struct GvnEntry {
			uint64_t hash   = 0;
			Inst*    inst   = nullptr;
			uint32_t prev   = UINT32_MAX;
			uint32_t bucket = 0;
		};
		std::vector<Location>                    locations;
		std::vector<uint32_t>                    pending;
		std::vector<Inst*>                       phis;
		std::vector<Inst*>                       affected;
		std::vector<CseSlot>                     cse_slots;
		std::vector<uint32_t>                    gvn_buckets;
		std::vector<GvnEntry>                    gvn_entries;
		std::vector<const Inst*>                 mask_visited;
		std::array<std::vector<std::pair<const Inst*, Value>>, 2> mask_values;
		std::vector<std::pair<const Block*, const Block*>> reachable_slots;
		std::vector<const Block*>                pending_blocks;
		uint32_t                                 cse_generation = 0;
	};

	explicit FoldWorklist(Scratch& scratch_in)
	    : scratch(scratch_in), locations(scratch_in.locations), pending(scratch_in.pending),
	      phis(scratch_in.phis), affected(scratch_in.affected) {
		locations.clear();
		pending.clear();
		phis.clear();
		affected.clear();
	}
	~FoldWorklist() {
		for (const auto& location: locations) {
			location.instruction->SetDefinition(0, 0u);
		}
		locations.clear();
		pending.clear();
		phis.clear();
		affected.clear();
	}
	FoldWorklist(const FoldWorklist&)            = delete;
	FoldWorklist& operator=(const FoldWorklist&) = delete;

	void Reserve(size_t count) {
		locations.reserve(count);
		pending.reserve(count);
	}

	void RegisterInitial(Block::iterator instruction) {
		auto&          inst  = *instruction;
		const uint32_t index = static_cast<uint32_t>(locations.size());
		locations.push_back({instruction, true});
		inst.SetDefinition(0, index + 1u);
		if (inst.GetOpcode() == ValueOpcode::Phi) {
			phis.push_back(&inst);
		}
		pending.push_back(index);
	}

	void Register(Block::iterator instruction) {
		auto& inst = *instruction;
		if (inst.Definition(0) == 0u) {
			locations.push_back({instruction, false});
			inst.SetDefinition(0, static_cast<uint32_t>(locations.size()));
			if (inst.GetOpcode() == ValueOpcode::Phi) phis.push_back(&inst);
		}
		Queue(inst.Definition(0) - 1u);
	}

	[[nodiscard]] Location& At(const Inst& inst) {
		const auto slot = inst.Definition(0);
		if (slot == 0u || slot > locations.size()) throw std::out_of_range("FoldWorklist::At");
		return locations[slot - 1u];
	}

	void Queue(uint32_t index) {
		auto& location = locations[index];
		if (!location.queued) {
			location.queued = true;
			pending.push_back(index);
		}
	}

	void QueueUsers(std::span<const Use> users) {
		for (const auto& use: users) affected.push_back(use.user);
	}

	void FlushUsers() {
		const size_t first_new = pending.size();
		for (auto* inst: affected) {
			const auto slot = inst->Definition(0);
			if (slot != 0u && !locations[slot - 1u].queued) {
				locations[slot - 1u].queued = true;
				pending.push_back(slot - 1u);
			}
		}
		affected.clear();
		for (size_t i = first_new; i < pending.size(); ++i) {
			const auto* inst = &*locations[pending[i]].instruction;
			for (const auto& use: inst->Uses()) {
				const auto user_slot = use.user->Definition(0);
				if (user_slot != 0u && !locations[user_slot - 1u].queued) {
					locations[user_slot - 1u].queued = true;
					pending.push_back(user_slot - 1u);
				}
			}
		}
	}

	Block::iterator Prepend(Block& block, Block::iterator before, ValueOpcode opcode,
	                        std::initializer_list<Value> args = {}) {
		const auto result = block.PrependNewInst(before, opcode, args);
		Register(result);
		return result;
	}

	Scratch&               scratch;
	std::vector<Location>& locations;
	std::vector<uint32_t>& pending;
	std::vector<Inst*>&    phis;

private:
	std::vector<Inst*>& affected;
};

void Replace(Inst& inst, Value value) {
	if (g_active_worklist != nullptr && inst.HasUses()) {
		g_active_worklist->QueueUsers(inst.Uses());
	}
	inst.ReplaceUsesWith(value.Resolve());
}

class ConstPropScratchPool {
public:
	static constexpr size_t Capacity = 64;

	struct Guard {
		FoldWorklist::Scratch* ptr = nullptr;

		explicit Guard(ConstPropScratchPool& p): pool(p) {
			for (auto& slot: pool.slots) {
				if (auto* taken = slot.exchange(nullptr, std::memory_order_acquire)) {
					ptr = taken;
					return;
				}
			}
			ptr = new FoldWorklist::Scratch();
		}
		~Guard() {
			if (ptr == nullptr) return;
			for (auto& slot: pool.slots) {
				FoldWorklist::Scratch* expected = nullptr;
				if (slot.compare_exchange_strong(expected, ptr, std::memory_order_release,
				                                 std::memory_order_relaxed)) {
					return;
				}
			}
			delete ptr;
		}
		Guard(const Guard&)            = delete;
		Guard& operator=(const Guard&) = delete;

		ConstPropScratchPool& pool;
	};

	~ConstPropScratchPool() {
		for (auto& slot: slots) {
			delete slot.exchange(nullptr, std::memory_order_relaxed);
		}
	}

	Guard Acquire() { return Guard(*this); }

private:
	std::array<std::atomic<FoldWorklist::Scratch*>, Capacity> slots {};
};

ConstPropScratchPool g_constprop_pool;

template <typename T>
bool ReadImmediate(Value value, T& result) {
	if constexpr (std::is_same_v<T, bool>) {
		if (!IsImmediate(value, Type::U1)) return false;
		result = value.U1();
	} else if constexpr (std::is_same_v<T, uint32_t>) {
		if (!IsImmediate(value, Type::U32)) return false;
		result = value.U32();
	} else {
		static_assert(std::is_same_v<T, uint64_t>);
		if (!IsImmediate(value, Type::U64)) return false;
		result = value.U64();
	}
	return true;
}

template <typename Function, typename Result, typename Lhs, typename Rhs>
bool FoldBinary(Inst& inst, Function function, Result (Function::*)(Lhs, Rhs) const) {
	Lhs lhs {};
	Rhs rhs {};
	if (!ReadImmediate(Arg(inst, 0), lhs) || !ReadImmediate(Arg(inst, 1), rhs)) {
		return false;
	}
	Replace(inst, Value(function(lhs, rhs)));
	return true;
}

template <typename Function>
bool FoldBinary(Inst& inst, Function function) {
	return FoldBinary(inst, function, &Function::operator());
}

bool ReplaceBinaryIdentity(Inst& inst, Type type, uint64_t identity) {
	const auto lhs = Arg(inst, 0);
	const auto rhs = Arg(inst, 1);
	if (IsImmediate(lhs, type) &&
	    (type == Type::U32 ? lhs.U32() == identity : lhs.U64() == identity)) {
		Replace(inst, rhs);
		return true;
	}
	if (IsImmediate(rhs, type) &&
	    (type == Type::U32 ? rhs.U32() == identity : rhs.U64() == identity)) {
		Replace(inst, lhs);
		return true;
	}
	return false;
}

bool IsComplementPair(const Inst& inst, ValueOpcode negation) {
	for (uint32_t arg = 0; arg < 2u; ++arg) {
		const auto* negate = Arg(inst, arg).TryInstruction();
		if (negate != nullptr && negate->GetOpcode() == negation &&
		    Arg(*negate, 0) == Arg(inst, arg ^ 1u)) return true;
	}
	return false;
}

bool FoldSelect(Inst& inst, bool* operands_changed = nullptr) {
	const auto set_arg = [&](size_t index, Value value) {
		if (operands_changed != nullptr && inst.Arg(index) != value) *operands_changed = true;
		inst.SetArg(index, value);
	};
	for (uint32_t step = 0; step < 4u; ++step) {
		const auto condition   = Arg(inst, 0);
		const auto true_value  = Arg(inst, 1);
		const auto false_value = Arg(inst, 2);
		if (IsImmediate(condition, Type::U1)) {
			Replace(inst, condition.U1() ? true_value : false_value);
			return true;
		}
		if (true_value == false_value) {
			Replace(inst, true_value);
			return true;
		}
		if (const auto* cond_inst = condition.TryInstruction();
		    cond_inst != nullptr && cond_inst->GetOpcode() == ValueOpcode::LogicalNot) {
			set_arg(0, Arg(*cond_inst, 0));
			set_arg(1, false_value);
			set_arg(2, true_value);
			continue;
		}
		bool narrowed = false;
		if (const auto* true_inst = true_value.TryInstruction();
		    true_inst != nullptr && true_inst != &inst &&
		    true_inst->GetOpcode() == inst.GetOpcode() && Arg(*true_inst, 0) == condition) {
			set_arg(1, Arg(*true_inst, 1));
			narrowed = true;
		}
		if (const auto* false_inst = false_value.TryInstruction();
		    false_inst != nullptr && false_inst != &inst &&
		    false_inst->GetOpcode() == inst.GetOpcode() && Arg(*false_inst, 0) == condition) {
			set_arg(2, Arg(*false_inst, 2));
			narrowed = true;
		}
		if (!narrowed) break;
	}
	return false;
}

template <typename T, ValueOpcode AddOp, ValueOpcode SubOp, typename SetArg>
bool CancelAddSubConst(Inst& inst, SetArg&& set_arg) {
	for (uint32_t arm = 0; arm < 2u; ++arm) {
		T c2 {};
		if (!ReadImmediate(Arg(inst, arm), c2)) continue;
		const auto* src = Arg(inst, arm ^ 1u).TryInstruction();
		if (src == nullptr || src == &inst) continue;
		if (src->GetOpcode() == AddOp) {
			for (uint32_t inner = 0; inner < 2u; ++inner) {
				T c1 {};
				if (!ReadImmediate(Arg(*src, inner), c1)) continue;
				const T combined = static_cast<T>(c1 + c2);
				if (combined == T {0}) {
					Replace(inst, Arg(*src, inner ^ 1u));
				} else {
					set_arg(0, Arg(*src, inner ^ 1u));
					set_arg(1, Value(combined));
				}
				return true;
			}
		} else if (src->GetOpcode() == SubOp) {
			T c1 {};
			if (ReadImmediate(Arg(*src, 1), c1)) {
				const T combined = static_cast<T>(c2 - c1);
				if (combined == T {0}) {
					Replace(inst, Arg(*src, 0));
				} else {
					set_arg(0, Arg(*src, 0));
					set_arg(1, Value(combined));
				}
				return true;
			}
		}
	}
	return false;
}

template <typename T, ValueOpcode AddOp, ValueOpcode SubOp, typename SetArg>
bool CancelSubConst(Inst& inst, SetArg&& set_arg) {
	const auto lhs = Arg(inst, 0);
	const auto rhs = Arg(inst, 1);
	if (lhs == rhs) {
		Replace(inst, Value(T {0}));
		return true;
	}
	if (const auto* src = lhs.TryInstruction(); src != nullptr && src != &inst) {
		if (src->GetOpcode() == AddOp) {
			if (Arg(*src, 0) == rhs) {
				Replace(inst, Arg(*src, 1));
				return true;
			}
			if (Arg(*src, 1) == rhs) {
				Replace(inst, Arg(*src, 0));
				return true;
			}
		}
		T c2 {};
		if (ReadImmediate(rhs, c2)) {
			if (src->GetOpcode() == AddOp) {
				for (uint32_t inner = 0; inner < 2u; ++inner) {
					T c1 {};
					if (!ReadImmediate(Arg(*src, inner), c1)) continue;
					const T combined = static_cast<T>(c2 - c1);
					if (combined == T {0}) {
						Replace(inst, Arg(*src, inner ^ 1u));
					} else {
						set_arg(0, Arg(*src, inner ^ 1u));
						set_arg(1, Value(combined));
					}
					return true;
				}
			} else if (src->GetOpcode() == SubOp) {
				T c1 {};
				if (ReadImmediate(Arg(*src, 1), c1)) {
					const T combined = static_cast<T>(c1 + c2);
					if (combined == T {0}) {
						Replace(inst, Arg(*src, 0));
					} else {
						set_arg(0, Arg(*src, 0));
						set_arg(1, Value(combined));
					}
					return true;
				}
			}
		}
	}
	return false;
}

template <typename T, ValueOpcode Op, typename Combine, typename SetArg>
bool ReassociateBitwiseConst(Inst& inst, Combine&& combine, SetArg&& set_arg) {
	for (uint32_t arm = 0; arm < 2u; ++arm) {
		T c2 {};
		if (!ReadImmediate(Arg(inst, arm), c2)) continue;
		const auto* src = Arg(inst, arm ^ 1u).TryInstruction();
		if (src == nullptr || src == &inst || src->GetOpcode() != Op) continue;
		for (uint32_t inner = 0; inner < 2u; ++inner) {
			T c1 {};
			if (!ReadImmediate(Arg(*src, inner), c1)) continue;
			set_arg(0, Arg(*src, inner ^ 1u));
			set_arg(1, Value(static_cast<T>(combine(c1, c2))));
			return true;
		}
	}
	return false;
}

bool FoldPhi(Inst& inst) {
	Value same;
	for (size_t index = 0; index < inst.NumArgs(); index++) {
		const auto value = Arg(inst, index);
		if (value.TryInstruction() == &inst) {
			continue;
		}
		if (same.IsEmpty()) {
			same = value;
		} else if (same != value) {
			return false;
		}
	}
	if (same.IsEmpty()) {
		return false;
	}
	Replace(inst, same);
	return true;
}

struct PhiConstant {
	Value value;
	bool  varying = false;
	std::vector<PhiConstant*> users;

	bool Merge(Value incoming, bool incoming_varies) {
		if (varying) return false;
		if (incoming_varies || (!value.IsEmpty() && !incoming.IsEmpty() && value != incoming)) {
			varying = true;
			return true;
		}
		if (!value.IsEmpty() || incoming.IsEmpty()) return false;
		value = incoming;
		return true;
	}
};

std::optional<bool> BranchTaken(const Block& block, const Block* successor) {
	const auto& term = block.terminator;
	if (term.kind != CFG::TerminatorKind::ConditionalBranch || term.true_block == term.false_block) return {};
	if (term.true_block == successor) return true;
	if (term.false_block == successor) return false;
	return {};
}

class PhiEdgeValue {
public:
	Value Resolve(Inst& value, const Block& successor, bool taken) {
		path[0] = &successor;
		path[1] = value.Parent();
		condition = path[1]->condition.Resolve();
		outcome = taken;
		return Visit(Value(&value), 2) && !common.IsEmpty() ? common : Value(&value);
	}

private:
	std::optional<bool> Evaluate(Value value, size_t at, size_t end) {
		if (predicate_steps == 0) return {};
		--predicate_steps;
		value = value.Resolve();
		if (IsImmediate(value, Type::U1)) return value.U1();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() == ValueOpcode::UndefU1) return {};
		size_t definition = at;
		while (definition < end && path[definition] != inst->Parent()) ++definition;
		for (size_t i = std::max(at, size_t {2}); i < end && i <= definition; ++i) {
			if (path[i]->condition.Resolve() == value) {
				if (const auto fact = BranchTaken(*path[i], path[i - 1])) return fact;
			}
		}
		if (definition == end) return {};
		switch (inst->GetOpcode()) {
			case ValueOpcode::Phi:
				if (definition + 1 == end) return {};
				for (size_t arg = 0; arg < inst->NumArgs(); ++arg)
					if (inst->PhiBlock(arg) == path[definition + 1])
						return Evaluate(inst->Arg(arg), definition + 1, end);
				return {};
			case ValueOpcode::LogicalNot:
				if (const auto inner = Evaluate(inst->Arg(0), definition, end)) return !*inner;
				return {};
			case ValueOpcode::LogicalAnd:
			case ValueOpcode::LogicalOr: {
				const bool decisive = inst->GetOpcode() == ValueOpcode::LogicalOr;
				const auto lhs = Evaluate(inst->Arg(0), definition, end);
				if (lhs == decisive) return decisive;
				const auto rhs = Evaluate(inst->Arg(1), definition, end);
				if (rhs == decisive) return decisive;
				return lhs && rhs ? std::optional<bool>{!decisive} : std::nullopt;
			}
			default: return {};
		}
	}

	bool Visit(Value value, size_t end) {
		if (paths_left == 0) return false;
		--paths_left;
		if (const auto actual = Evaluate(condition, 1, end); actual && *actual != outcome) return true;
		value = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->Parent() != path[end - 1]) {
			if (value.IsEmpty()) return false;
			if (common.IsEmpty()) common = value;
			return common == value;
		}
		if (end == path.size() || inst->NumArgs() == 0) return false;
		const std::span known(path.data(), end);
		for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
			const auto* predecessor = inst->PhiBlock(arg);
			if (predecessor == nullptr || std::ranges::find(known, predecessor) != known.end()) return false;
			path[end] = predecessor;
			if (!Visit(inst->Arg(arg), end + 1)) return false;
		}
		return true;
	}

	std::array<const Block*, 8> path {};
	Value  condition;
	Value  common;
	bool   outcome = false;
	size_t paths_left = 24;
	size_t predicate_steps = 128;
};

Value IncomingPhiValue(const Inst& phi, size_t arg) {
	const auto value = Arg(phi, arg);
	const auto* predecessor = phi.PhiBlock(arg);
	auto* inst = value.TryInstruction();
	if (predecessor == nullptr || inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi ||
	    inst->Parent() != predecessor) return value;
	const auto taken = BranchTaken(*predecessor, phi.Parent());
	if (!taken) return value;
	const auto* guard = predecessor->condition.Resolve().TryInstruction();
	if (guard == nullptr) return value;
	switch (guard->GetOpcode()) {
		case ValueOpcode::Phi:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr: return PhiEdgeValue{}.Resolve(*inst, *phi.Parent(), *taken);
		default: return value;
	}
}

struct ReachableBlockMap {
	std::vector<std::pair<const Block*, const Block*>>& slots;
	size_t                                              mask = 0;

	static size_t HashPtr(const Block* ptr) {
		const uintptr_t x = reinterpret_cast<uintptr_t>(ptr);
		return static_cast<size_t>((x >> 4u) ^ (x >> 17u));
	}

	ReachableBlockMap(std::vector<std::pair<const Block*, const Block*>>& backing, size_t block_count)
	    : slots(backing) {
		size_t cap = 16;
		while (cap < block_count * 2u) cap *= 2u;
		slots.assign(cap, {nullptr, nullptr});
		mask = cap - 1u;
	}

	std::pair<std::pair<const Block*, const Block*>*, bool> TryEmplace(const Block* key) {
		size_t pos = HashPtr(key) & mask;
		while (slots[pos].first != nullptr) {
			if (slots[pos].first == key) return {&slots[pos], false};
			pos = (pos + 1u) & mask;
		}
		slots[pos] = {key, nullptr};
		return {&slots[pos], true};
	}

	std::pair<const Block*, const Block*>* Find(const Block* key) {
		if (key == nullptr) return nullptr;
		size_t pos = HashPtr(key) & mask;
		while (slots[pos].first != nullptr) {
			if (slots[pos].first == key) return &slots[pos];
			pos = (pos + 1u) & mask;
		}
		return nullptr;
	}
};

bool FoldReachablePhis(const BlockList& blocks, FoldWorklist& worklist) {
	if (worklist.phis.empty()) return false;
	ReachableBlockMap reachable(worklist.scratch.reachable_slots, blocks.size());
	auto&             pending_blocks = worklist.scratch.pending_blocks;
	pending_blocks.clear();
	pending_blocks.push_back(blocks.front());
	while (!pending_blocks.empty()) {
		const auto* block = pending_blocks.back();
		pending_blocks.pop_back();
		const auto [entry, inserted] = reachable.TryEmplace(block);
		if (!inserted) continue;
		const auto& term = block->terminator;
		const auto condition = block->condition.Resolve();
		if (term.kind == CFG::TerminatorKind::ConditionalBranch && IsImmediate(condition, Type::U1)) {
			entry->second = condition.U1() ? term.true_block : term.false_block;
		}
		if (entry->second != nullptr) {
			pending_blocks.push_back(entry->second);
		} else {
			const auto successors = block->ImmSuccessors();
			pending_blocks.insert(pending_blocks.end(), successors.begin(), successors.end());
		}
	}

	std::vector<uint32_t>                const_idx(worklist.locations.size(), UINT32_MAX);
	std::vector<PhiConstant>             constants;
	std::vector<Inst*>                   phis;
	std::vector<std::pair<Inst*, Inst*>> dependencies;
	const auto enabled = [&](const Inst& phi, size_t arg) {
		const auto* edge = reachable.Find(phi.PhiBlock(arg));
		return edge != nullptr && (edge->second == nullptr || edge->second == phi.Parent());
	};
	bool changed = false;
	const auto fold = [&](Inst& phi, Value value) {
		Replace(phi, value);
		changed = true;
	};
	for (auto* phi: worklist.phis) {
		if (phi->GetOpcode() != ValueOpcode::Phi || reachable.Find(phi->Parent()) == nullptr) continue;
		PhiConstant state;
		const auto first_dependency = dependencies.size();
		for (size_t arg = 0; arg < phi->NumArgs() && !state.varying; ++arg) {
			if (!enabled(*phi, arg)) continue;
			const auto source = IncomingPhiValue(*phi, arg);
			auto* inst = source.TryInstruction();
			if (inst != nullptr && inst->GetOpcode() == ValueOpcode::Phi) {
				dependencies.emplace_back(inst, phi);
			} else {
				state.Merge(source, !source.IsImmediate() || source.IsEmpty());
			}
		}
		if (state.varying) {
			dependencies.resize(first_dependency);
		} else if (dependencies.size() != first_dependency) {
			const uint32_t slot = phi->Definition(0);
			if (slot != 0u && slot <= const_idx.size() && const_idx[slot - 1u] == UINT32_MAX) {
				const_idx[slot - 1u] = static_cast<uint32_t>(constants.size());
				constants.push_back(std::move(state));
				phis.push_back(phi);
			}
		} else if (!state.value.IsEmpty()) {
			fold(*phi, state.value);
		}
	}
	for (const auto& [from, to]: dependencies) {
		auto&      state       = constants[const_idx[to->Definition(0) - 1u]];
		const auto source      = Value(from).Resolve();
		auto*      source_inst = source.TryInstruction();
		const auto source_slot = source_inst != nullptr ? source_inst->Definition(0) : 0u;
		if (source_slot != 0u && source_slot <= const_idx.size() && const_idx[source_slot - 1u] != UINT32_MAX) {
			constants[const_idx[source_slot - 1u]].users.push_back(&state);
		} else {
			state.Merge(source, !source.IsImmediate() || source.IsEmpty());
		}
	}
	std::vector<PhiConstant*> pending;
	for (auto* phi: phis) {
		auto& state = constants[const_idx[phi->Definition(0) - 1u]];
		if (state.varying || !state.value.IsEmpty()) pending.push_back(&state);
	}
	const auto propagate = [&] {
		for (size_t i = 0; i < pending.size(); ++i) {
			const auto* source = pending[i];
			for (auto* target: source->users) {
				if (target->Merge(source->value, source->varying)) pending.push_back(target);
			}
		}
		pending.clear();
	};
	propagate();
	for (auto* phi: phis) {
		auto& state = constants[const_idx[phi->Definition(0) - 1u]];
		if (state.value.IsEmpty() && state.Merge({}, true)) pending.push_back(&state);
	}
	propagate();

	for (auto* phi: phis) {
		const auto& state = constants[const_idx[phi->Definition(0) - 1u]];
		if (state.varying) continue;
		fold(*phi, state.value);
	}
	return changed;
}

bool FoldBitCast(Inst& inst, ValueOpcode reverse) {
	const auto value = Arg(inst, 0);
	if (IsImmediate(value, Type::F32) && inst.GetOpcode() == ValueOpcode::BitCastU32F32) {
		Replace(inst, Value(std::bit_cast<uint32_t>(value.F32Value())));
		return true;
	}
	if (IsImmediate(value, Type::U32) && inst.GetOpcode() == ValueOpcode::BitCastF32U32) {
		Replace(inst, Value::F32(std::bit_cast<float>(value.U32())));
		return true;
	}
	if (IsImmediate(value, Type::F16) && inst.GetOpcode() == ValueOpcode::BitCastU16F16) {
		Replace(inst, Value(value.F16Bits()));
		return true;
	}
	if (IsImmediate(value, Type::U16) && inst.GetOpcode() == ValueOpcode::BitCastF16U16) {
		Replace(inst, Value::F16(value.U16()));
		return true;
	}
	if (auto* producer = value.TryInstruction();
	    producer != nullptr && producer->GetOpcode() == reverse) {
		Replace(inst, producer->Arg(0));
		return true;
	}
	return false;
}

bool FoldCompositeExtract(Inst& inst, ValueOpcode construct, size_t components) {
	const auto composite = Arg(inst, 0);
	const auto index     = Arg(inst, 1);
	if (!IsImmediate(index, Type::U32) || index.U32() >= components) {
		return false;
	}
	const auto  component = index.U32();
	const auto* producer  = composite.TryInstruction();
	if (IsImmediate(composite, Type::U64)) {
		Replace(inst, Value(static_cast<uint32_t>(composite.U64() >> (component * 32u))));
		return true;
	}
	if (producer != nullptr && producer->GetOpcode() == construct) {
		Replace(inst, producer->Arg(component));
		return true;
	}
	return false;
}

void FoldZeroComparison(Block& block, Block::iterator instruction, FoldWorklist& worklist) {
	auto& inst = *instruction;
	Value value;
	for (uint32_t arg = 0; arg < 2u; ++arg)
		if (Arg(inst, arg) == Value(0u)) value = Arg(inst, arg ^ 1u);
	const auto* source = value.TryInstruction();
	if (source == nullptr) return;
	const bool equal = inst.GetOpcode() == ValueOpcode::IEqual32;
	const auto boolean_select = [](const Inst* select) {
		return select != nullptr && select->GetOpcode() == ValueOpcode::SelectU32 &&
		       IsImmediate(Arg(*select, 1), Type::U32) &&
		       IsImmediate(Arg(*select, 2), Type::U32);
	};
	if (boolean_select(source)) {
		const bool when_true = (Arg(*source, 1).U32() == 0u) == equal;
		const bool when_false = (Arg(*source, 2).U32() == 0u) == equal;
		if (when_true == when_false) Replace(inst, Value(when_true));
		else if (when_true) Replace(inst, Arg(*source, 0));
		else Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalNot,
		                                          {Arg(*source, 0)})));
	} else if (source->GetOpcode() == ValueOpcode::BitwiseOr32 &&
	           (boolean_select(Arg(*source, 0).TryInstruction()) ||
	            boolean_select(Arg(*source, 1).TryInstruction()))) {
		const auto lhs = worklist.Prepend(block, instruction, inst.GetOpcode(),
		                                 {Arg(*source, 0), Value(0u)});
		const auto rhs = worklist.Prepend(block, instruction, inst.GetOpcode(),
		                                 {Arg(*source, 1), Value(0u)});
		Replace(inst, Value(&*worklist.Prepend(block, instruction,
		    equal ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr, {Value(&*lhs), Value(&*rhs)})));
	}
}

constexpr size_t   MaxPossibleValues   = 64;
constexpr size_t   MaxPossiblePairs    = 1024;
constexpr uint32_t MaxPossibleBitWidth = 6;
constexpr uint32_t PossibleValueDepth  = 8;
constexpr uint32_t PossibleValueBudget = 48;

using PossibleValues = std::optional<std::vector<uint32_t>>;

PossibleValues MakePossibleValues(std::vector<uint32_t> values) {
	std::ranges::sort(values);
	values.erase(std::ranges::unique(values).begin(), values.end());
	if (values.size() > MaxPossibleValues) {
		return std::nullopt;
	}
	return values;
}

PossibleValues EnumerateSubmasks(uint32_t mask) {
	if (std::popcount(mask) > static_cast<int>(MaxPossibleBitWidth)) {
		return std::nullopt;
	}
	std::vector<uint32_t> values;
	for (uint32_t bits = mask;; bits = (bits - 1u) & mask) {
		values.push_back(bits);
		if (bits == 0u) break;
	}
	return MakePossibleValues(std::move(values));
}

template <typename Function>
PossibleValues CombinePossibleValues(const PossibleValues& lhs, const PossibleValues& rhs,
                                     Function function) {
	if (!lhs || !rhs || lhs->size() * rhs->size() > MaxPossiblePairs) {
		return std::nullopt;
	}
	std::vector<uint32_t> values;
	values.reserve(lhs->size() * rhs->size());
	for (const auto a: *lhs) {
		for (const auto b: *rhs) {
			values.push_back(function(a, b));
		}
	}
	return MakePossibleValues(std::move(values));
}

PossibleValues UnitePossibleValues(const PossibleValues& lhs, const PossibleValues& rhs) {
	if (!lhs || !rhs) {
		return std::nullopt;
	}
	auto values = *lhs;
	values.insert(values.end(), rhs->begin(), rhs->end());
	return MakePossibleValues(std::move(values));
}

PossibleValues PossibleU32(Value value, uint32_t depth, uint32_t& budget) {
	value = value.Resolve();
	if (IsImmediate(value, Type::U32)) {
		return std::vector<uint32_t> {value.U32()};
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth == 0u || budget == 0u) {
		return std::nullopt;
	}
	budget--;
	const auto operand = [&](size_t index) {
		return PossibleU32(inst->Arg(index), depth - 1u, budget);
	};
	const auto binary = [&](auto function) {
		const auto lhs = operand(0);
		return lhs ? CombinePossibleValues(lhs, operand(1), function) : std::nullopt;
	};
	switch (inst->GetOpcode()) {
		case ValueOpcode::IAdd32: return binary([](uint32_t a, uint32_t b) { return a + b; });
		case ValueOpcode::ISub32: return binary([](uint32_t a, uint32_t b) { return a - b; });
		case ValueOpcode::IMul32: return binary([](uint32_t a, uint32_t b) { return a * b; });
		case ValueOpcode::ShiftLeftLogical32:
			return binary([](uint32_t a, uint32_t b) { return a << (b & 31u); });
		case ValueOpcode::ShiftRightLogical32:
			return binary([](uint32_t a, uint32_t b) { return a >> (b & 31u); });
		case ValueOpcode::BitwiseOr32: return binary([](uint32_t a, uint32_t b) { return a | b; });
		case ValueOpcode::BitwiseXor32: return binary([](uint32_t a, uint32_t b) { return a ^ b; });
		case ValueOpcode::UMin32:
			return binary([](uint32_t a, uint32_t b) { return std::min(a, b); });
		case ValueOpcode::UMax32:
			return binary([](uint32_t a, uint32_t b) { return std::max(a, b); });
		case ValueOpcode::BitwiseAnd32: {
			const auto lhs = operand(0);
			const auto rhs = operand(1);
			if (lhs && rhs) {
				return CombinePossibleValues(lhs, rhs,
				                             [](uint32_t a, uint32_t b) { return a & b; });
			}
			const auto& known = lhs ? lhs : rhs;
			if (!known) {
				return std::nullopt;
			}
			uint32_t mask = 0;
			for (const auto bits: *known) {
				mask |= bits;
			}
			return EnumerateSubmasks(mask);
		}
		case ValueOpcode::BitFieldUExtract: {
			const auto offset = Arg(*inst, 1);
			const auto count  = Arg(*inst, 2);
			if (!IsImmediate(offset, Type::U32) || !IsImmediate(count, Type::U32) ||
			    offset.U32() > 32u || count.U32() > 32u - offset.U32()) {
				return std::nullopt;
			}
			if (count.U32() == 0u) {
				return std::vector<uint32_t> {0u};
			}
			const auto mask = count.U32() == 32u ? UINT32_MAX : (uint32_t {1} << count.U32()) - 1u;
			if (const auto source = operand(0)) {
				std::vector<uint32_t> values;
				values.reserve(source->size());
				for (const auto bits: *source) {
					values.push_back((bits >> offset.U32()) & mask);
				}
				return MakePossibleValues(std::move(values));
			}
			return EnumerateSubmasks(mask);
		}
		case ValueOpcode::SelectU32: {
			const auto condition = Arg(*inst, 0);
			if (IsImmediate(condition, Type::U1)) {
				return operand(condition.U1() ? 1u : 2u);
			}
			const auto true_values = operand(1);
			return true_values ? UnitePossibleValues(true_values, operand(2)) : std::nullopt;
		}
		case ValueOpcode::Phi: {
			if (inst->GetType() != Type::U32 || inst->NumArgs() == 0u) {
				return std::nullopt;
			}
			PossibleValues values = std::vector<uint32_t> {};
			for (size_t index = 0; index < inst->NumArgs() && values; index++) {
				values = UnitePossibleValues(values, operand(index));
			}
			return values;
		}
		default: return std::nullopt;
	}
}

uint32_t KnownZeroU32(Value value, uint32_t depth, uint32_t& budget) {
	value = value.Resolve();
	if (IsImmediate(value, Type::U32)) {
		return ~value.U32();
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth == 0u || budget == 0u) {
		return 0u;
	}
	budget--;
	const auto operand = [&](size_t index) {
		return KnownZeroU32(inst->Arg(index), depth - 1u, budget);
	};
	const auto low_zeros = [](uint32_t known_zero) {
		return static_cast<uint32_t>(std::countr_one(known_zero));
	};
	const auto low_mask = [](uint32_t bits) {
		return bits >= 32u ? UINT32_MAX : (uint32_t {1} << bits) - 1u;
	};
	const auto shift = [&]() -> std::optional<uint32_t> {
		const auto amount = Arg(*inst, 1);
		if (!IsImmediate(amount, Type::U32)) {
			return std::nullopt;
		}
		return amount.U32() & 31u;
	};
	switch (inst->GetOpcode()) {
		case ValueOpcode::BitwiseAnd32: return operand(0) | operand(1);
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32: return operand(0) & operand(1);
		case ValueOpcode::IAdd32:
		case ValueOpcode::ISub32:
			return low_mask(std::min(low_zeros(operand(0)), low_zeros(operand(1))));
		case ValueOpcode::IMul32: return low_mask(low_zeros(operand(0)) + low_zeros(operand(1)));
		case ValueOpcode::ShiftLeftLogical32: {
			const auto amount = shift();
			return amount ? (operand(0) << *amount) | low_mask(*amount) : 0u;
		}
		case ValueOpcode::ShiftRightLogical32: {
			const auto amount = shift();
			return amount ? (operand(0) >> *amount) | ~(UINT32_MAX >> *amount) : 0u;
		}
		case ValueOpcode::ReadFirstLane: return operand(0);
		case ValueOpcode::ConvertU32U8: return ~0xffu;
		case ValueOpcode::ConvertU32U16: return ~0xffffu;
		case ValueOpcode::BitFieldUExtract: {
			const auto count = Arg(*inst, 2);
			if (!IsImmediate(count, Type::U32) || count.U32() > 32u) {
				return 0u;
			}
			if (count.U32() == 0u) return UINT32_MAX;
			if (count.U32() == 32u) {
				const auto offset = Arg(*inst, 1);
				return IsImmediate(offset, Type::U32) && offset.U32() == 0u ? operand(0) : 0u;
			}
			const uint32_t high_zero = ~((uint32_t {1} << count.U32()) - 1u);
			const auto     offset    = Arg(*inst, 1);
			if (IsImmediate(offset, Type::U32) && offset.U32() < 32u) {
				return high_zero | (operand(0) >> offset.U32());
			}
			return high_zero;
		}
		case ValueOpcode::UMin32: {
			const uint32_t lz = std::max(static_cast<uint32_t>(std::countl_one(operand(0))),
			                             static_cast<uint32_t>(std::countl_one(operand(1))));
			return lz == 0u ? 0u : (lz >= 32u ? UINT32_MAX : ~((uint32_t {1} << (32u - lz)) - 1u));
		}
		case ValueOpcode::SelectU32: return operand(1) & operand(2);
		case ValueOpcode::Phi: {
			if (inst->GetType() != Type::U32 || inst->NumArgs() == 0u) {
				return 0u;
			}
			uint32_t known_zero = UINT32_MAX;
			for (size_t index = 0; index < inst->NumArgs() && known_zero != 0u; index++) {
				known_zero &= operand(index);
			}
			return known_zero;
		}
		default: return 0u;
	}
}

bool FoldUnreachableEquality(Inst& inst, bool equal) {
	auto value     = Arg(inst, 0);
	auto immediate = Arg(inst, 1);
	if (IsImmediate(value, Type::U32)) {
		std::swap(value, immediate);
	}
	if (!IsImmediate(immediate, Type::U32) || value.IsImmediate()) {
		return false;
	}
	uint32_t   budget = PossibleValueBudget;
	const auto values = PossibleU32(value, PossibleValueDepth, budget);
	if (!values) {
		budget = PossibleValueBudget;
		if ((KnownZeroU32(value, PossibleValueDepth, budget) & immediate.U32()) == 0u) {
			return false;
		}
		Replace(inst, Value(!equal));
		return true;
	}
	const bool reachable = std::ranges::binary_search(*values, immediate.U32());
	if (reachable && values->size() != 1u) {
		return false;
	}
	Replace(inst, Value(reachable == equal));
	return true;
}

void FoldInstruction(Block& block, Block::iterator instruction,
	                      FoldWorklist& worklist, bool* operands_changed = nullptr) {
	auto& inst = *instruction;
	const auto set_arg = [&](size_t index, Value value) {
		if (operands_changed != nullptr && inst.Arg(index) != value) *operands_changed = true;
		inst.SetArg(index, value);
	};
	switch (inst.GetOpcode()) {
		case ValueOpcode::StoreBufferU32: {
			const auto data = ResolveActiveU32(Arg(inst, 4), Arg(inst, 5));
			if (!data.IsEmpty() && data != inst.Arg(4)) set_arg(4, data);
			return;
		}
		case ValueOpcode::Phi: FoldPhi(inst); return;
		case ValueOpcode::SelectU1:
			if (!FoldSelect(inst, operands_changed)) {
				const auto cond = Arg(inst, 0);
				const auto tval = Arg(inst, 1);
				const auto fval = Arg(inst, 2);
				if (IsImmediate(tval, Type::U1) && tval.U1() && IsImmediate(fval, Type::U1) && !fval.U1()) {
					Replace(inst, cond);
				} else if (IsImmediate(tval, Type::U1) && !tval.U1() && IsImmediate(fval, Type::U1) &&
				           fval.U1()) {
					Replace(inst,
					        Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalNot, {cond})));
				} else if ((IsImmediate(fval, Type::U1) && !fval.U1()) || fval == cond) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalAnd,
					                                       {cond, tval})));
				} else if ((IsImmediate(tval, Type::U1) && tval.U1()) || tval == cond) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalOr,
					                                       {cond, fval})));
				}
			}
			return;
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64: FoldSelect(inst, operands_changed); return;
		case ValueOpcode::FPCmpClass32: {
			const auto mask = Arg(inst, 1);
			if (!IsImmediate(mask, Type::U32)) {
				return;
			}
			switch (mask.U32() & 0x3ffu) {
				case 0u: Replace(inst, Value(false)); break;
				case 0x3ffu: Replace(inst, Value(true)); break;
				case 3u: {
					const auto result = worklist.Prepend(
					    block, instruction, ValueOpcode::FPIsNan32, {Arg(inst, 0)});
					Replace(inst, Value(&*result));
					break;
				}
				default: break;
			}
			return;
		}
		case ValueOpcode::BitFieldInsert: {
			const auto base   = Arg(inst, 0);
			const auto insert = Arg(inst, 1);
			const auto offset = Arg(inst, 2);
			const auto count  = Arg(inst, 3);
			if (IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    offset.U32() <= 32u && count.U32() <= 32u - offset.U32()) {
				if (count.U32() == 0u) {
					Replace(inst, base);
					return;
				}
				if (offset.U32() == 0u && count.U32() == 32u) {
					Replace(inst, insert);
					return;
				}
				if (IsImmediate(base, Type::U32) && IsImmediate(insert, Type::U32)) {
					const auto mask = count.U32() == 32u
					                      ? UINT32_MAX
					                      : ((uint32_t {1} << count.U32()) - 1u) << offset.U32();
					Replace(inst, Value((base.U32() & ~mask) |
					                    ((insert.U32() << offset.U32()) & mask)));
				}
			}
			return;
		}
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract: {
			const auto value  = Arg(inst, 0);
			const auto offset = Arg(inst, 1);
			const auto count  = Arg(inst, 2);
			if (IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    offset.U32() <= 32u && count.U32() <= 32u - offset.U32()) {
				if (count.U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				if (offset.U32() == 0u && count.U32() == 32u) {
					Replace(inst, value);
					return;
				}
				if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract && offset.U32() == 0u &&
				    count.U32() > 0u && count.U32() < 32u) {
					uint32_t       budget = 32u;
					const uint32_t mask   = (uint32_t {1} << count.U32()) - 1u;
					if (((~mask) & ~KnownZeroU32(value, 6u, budget)) == 0u) {
						Replace(inst, value);
						return;
					}
				}
			}
			auto* source = value.TryInstruction();
			if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract && source != nullptr &&
			    source->GetOpcode() == ValueOpcode::ShiftRightLogical32 &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32)) {
				const auto shift = Arg(*source, 1);
				if (IsImmediate(shift, Type::U32)) {
					const uint32_t s = shift.U32() & 31u;
					if (offset.U32() <= 32u && count.U32() <= 32u - offset.U32() &&
					    s <= 32u - offset.U32() - count.U32()) {
						set_arg(0, Arg(*source, 0));
						set_arg(1, Value(offset.U32() + s));
						return;
					}
				}
			}
			if (source != nullptr && source->GetOpcode() == ValueOpcode::BitFieldInsert &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) &&
			    offset.U32() <= 32u && count.U32() <= 32u - offset.U32()) {
				const auto ins_off = Arg(*source, 2);
				const auto ins_cnt = Arg(*source, 3);
				if (IsImmediate(ins_off, Type::U32) && IsImmediate(ins_cnt, Type::U32) &&
				    ins_off.U32() <= 32u && ins_cnt.U32() <= 32u - ins_off.U32()) {
					const uint32_t off     = offset.U32();
					const uint32_t cnt     = count.U32();
					const uint32_t i_off   = ins_off.U32();
					const uint32_t i_cnt   = ins_cnt.U32();
					if (off >= i_off && off + cnt <= i_off + i_cnt) {
						set_arg(0, Arg(*source, 1));
						set_arg(1, Value(off - i_off));
						return;
					}
					if (off + cnt <= i_off || off >= i_off + i_cnt) {
						set_arg(0, Arg(*source, 0));
						return;
					}
				}
			}
			if (source != nullptr && source->GetOpcode() == ValueOpcode::ShiftLeftLogical32 &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32)) {
				const auto shift = Arg(*source, 1);
				if (IsImmediate(shift, Type::U32) && shift.U32() < 32u &&
				    offset.U32() <= shift.U32() && count.U32() <= shift.U32() - offset.U32()) {
					Replace(inst, Value(0u));
					return;
				}
			}
			if (source != nullptr && source->GetOpcode() == ValueOpcode::GetBuiltin &&
			    source->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::PackedAncillary)) &&
			    IsImmediate(offset, Type::U32) && IsImmediate(count, Type::U32) && count.U32() != 0u) {
				constexpr struct {
					uint32_t       start;
					uint32_t       end;
					StageInputKind kind;
				} fields[] = {{8u, 12u, StageInputKind::SampleId}, {16u, 27u, StageInputKind::Layer}};
				for (const auto& field: fields) {
					if (offset.U32() >= field.start && offset.U32() < field.end &&
					    count.U32() <= field.end - offset.U32()) {
						const auto input = worklist.Prepend(
						    block, instruction, ValueOpcode::GetBuiltin,
						    {Value(static_cast<uint32_t>(field.kind)), Value(0u)});
						set_arg(0, Value(&*input));
						set_arg(1, Value(offset.U32() - field.start));
						return;
					}
				}
			}
			if (!IsImmediate(value, Type::U32) || !IsImmediate(offset, Type::U32) ||
			    !IsImmediate(count, Type::U32) || offset.U32() > 32u ||
			    count.U32() > 32u - offset.U32()) {
				return;
			}
			if (count.U32() == 0u) {
				Replace(inst, Value(0u));
			} else if (inst.GetOpcode() == ValueOpcode::BitFieldUExtract) {
				const auto mask =
				    count.U32() == 32u ? UINT32_MAX : (uint32_t {1} << count.U32()) - 1u;
				Replace(inst, Value((value.U32() >> offset.U32()) & mask));
			} else {
				const auto left = 32u - offset.U32() - count.U32();
				const auto bits = value.U32() << left;
				Replace(inst, Value(static_cast<uint32_t>(std::bit_cast<int32_t>(bits) >>
				                                          (left + offset.U32()))));
			}
			return;
		}
		case ValueOpcode::BitCastU16F16: FoldBitCast(inst, ValueOpcode::BitCastF16U16); return;
		case ValueOpcode::BitCastF16U16: FoldBitCast(inst, ValueOpcode::BitCastU16F16); return;
		case ValueOpcode::BitCastU32F32: FoldBitCast(inst, ValueOpcode::BitCastF32U32); return;
		case ValueOpcode::BitCastF32U32: FoldBitCast(inst, ValueOpcode::BitCastU32F32); return;
		case ValueOpcode::ConvertU16U32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(static_cast<uint16_t>(value.U32())));
			}
			return;
		}
		case ValueOpcode::ConvertU32U16: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U16)) {
				Replace(inst, Value(static_cast<uint32_t>(value.U16())));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::ConvertU16U32) {
				Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::BitwiseAnd32,
				                                       {producer->Arg(0), Value(0xffffu)})));
			}
			return;
		}
		case ValueOpcode::ConvertU8U32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(static_cast<uint8_t>(value.U32())));
			}
			return;
		}
		case ValueOpcode::ConvertU32U8: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U8)) {
				Replace(inst, Value(static_cast<uint32_t>(value.U8())));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::ConvertU8U32) {
				Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::BitwiseAnd32,
				                                       {producer->Arg(0), Value(0xffu)})));
			}
			return;
		}
		case ValueOpcode::CompositeExtractU64:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU64, 2);
			return;
		case ValueOpcode::CompositeExtractU32x2:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x2, 2);
			return;
		case ValueOpcode::CompositeExtractU32x3:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x3, 3);
			return;
		case ValueOpcode::CompositeExtractU32x4:
			FoldCompositeExtract(inst, ValueOpcode::CompositeConstructU32x4, 4);
			return;
		case ValueOpcode::CompositeConstructU64: {
			const auto low  = Arg(inst, 0);
			const auto high = Arg(inst, 1);
			if (IsImmediate(low, Type::U32) && IsImmediate(high, Type::U32)) {
				Replace(inst, Value(static_cast<uint64_t>(low.U32()) |
				                    (static_cast<uint64_t>(high.U32()) << 32u)));
			} else {
				const auto* low_extract  = low.TryInstruction();
				const auto* high_extract = high.TryInstruction();
				if (low_extract != nullptr && high_extract != nullptr &&
				    low_extract->GetOpcode() == ValueOpcode::CompositeExtractU64 &&
				    high_extract->GetOpcode() == ValueOpcode::CompositeExtractU64 &&
				    Arg(*low_extract, 1) == Value(0u) && Arg(*high_extract, 1) == Value(1u) &&
				    Arg(*low_extract, 0) == Arg(*high_extract, 0)) {
					Replace(inst, Arg(*low_extract, 0));
				}
			}
			return;
		}
		case ValueOpcode::IAdd32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a + b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				CancelAddSubConst<uint32_t, ValueOpcode::IAdd32, ValueOpcode::ISub32>(inst, set_arg);
			}
			return;
		case ValueOpcode::IAdd64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a + b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U64, 0u)) {
				CancelAddSubConst<uint64_t, ValueOpcode::IAdd64, ValueOpcode::ISub64>(inst, set_arg);
			}
			return;
		case ValueOpcode::ISub32: {
			if (FoldBinary(inst, [](uint32_t a, uint32_t b) { return a - b; })) {
				return;
			}
			const auto rhs = Arg(inst, 1);
			if (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) {
				Replace(inst, Arg(inst, 0));
				return;
			}
			CancelSubConst<uint32_t, ValueOpcode::IAdd32, ValueOpcode::ISub32>(inst, set_arg);
			return;
		}
		case ValueOpcode::ISub64: {
			if (FoldBinary(inst, [](uint64_t a, uint64_t b) { return a - b; })) {
				return;
			}
			const auto rhs = Arg(inst, 1);
			if (IsImmediate(rhs, Type::U64) && rhs.U64() == 0u) {
				Replace(inst, Arg(inst, 0));
				return;
			}
			CancelSubConst<uint64_t, ValueOpcode::IAdd64, ValueOpcode::ISub64>(inst, set_arg);
			return;
		}
		case ValueOpcode::IMul32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a * b; }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 1u)) {
				for (uint32_t arm = 0; arm < 2u; ++arm) {
					const auto factor = Arg(inst, arm);
					if (!IsImmediate(factor, Type::U32)) continue;
					const uint32_t k = factor.U32();
					if (k == 0u) {
						Replace(inst, Value(0u));
						return;
					}
					if (std::has_single_bit(k)) {
						const uint32_t shift = static_cast<uint32_t>(std::countr_zero(k));
						Replace(inst, Value(&*worklist.Prepend(
						                  block, instruction, ValueOpcode::ShiftLeftLogical32,
						                  {Arg(inst, arm ^ 1u), Value(shift)})));
						return;
					}
				}
				ReassociateBitwiseConst<uint32_t, ValueOpcode::IMul32>(
				    inst, [](uint32_t a, uint32_t b) { return a * b; }, set_arg);
			}
			return;
		case ValueOpcode::WqmU64: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U64)) {
				const auto expand = [](uint32_t word) {
					auto quads = word | (word >> 1u);
					quads |= quads >> 2u;
					return (quads & 0x11111111u) * 0x0fu;
				};
				const auto low  = expand(static_cast<uint32_t>(value.U64()));
				const auto high = expand(static_cast<uint32_t>(value.U64() >> 32u));
				Replace(inst,
				        Value(static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32u)));
			}
			return;
		}
		case ValueOpcode::UDiv32: {
			const auto rhs = Arg(inst, 1);
			if (IsImmediate(rhs, Type::U32) && rhs.U32() == 1u) {
				Replace(inst, Arg(inst, 0));
			} else if (IsImmediate(rhs, Type::U32) && rhs.U32() != 0u) {
				if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a / b; }) &&
				    std::has_single_bit(rhs.U32())) {
					const uint32_t shift = static_cast<uint32_t>(std::countr_zero(rhs.U32()));
					Replace(inst, Value(&*worklist.Prepend(
					                  block, instruction, ValueOpcode::ShiftRightLogical32,
					                  {Arg(inst, 0), Value(shift)})));
				}
			}
			return;
		}
		case ValueOpcode::FPAbs32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::F32)) {
				const uint32_t bits = std::bit_cast<uint32_t>(value.F32Value()) & 0x7fffffffu;
				Replace(inst, Value::F32(std::bit_cast<float>(bits)));
			} else if (const auto* src = value.TryInstruction(); src != nullptr) {
				if (src->GetOpcode() == ValueOpcode::FPAbs32) {
					Replace(inst, value);
				} else if (src->GetOpcode() == ValueOpcode::FPNeg32) {
					set_arg(0, Arg(*src, 0));
				}
			}
			return;
		}
		case ValueOpcode::FPNeg32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::F32)) {
				const uint32_t bits = std::bit_cast<uint32_t>(value.F32Value()) ^ 0x80000000u;
				Replace(inst, Value::F32(std::bit_cast<float>(bits)));
			} else if (const auto* src = value.TryInstruction();
			           src != nullptr && src->GetOpcode() == ValueOpcode::FPNeg32) {
				Replace(inst, Arg(*src, 0));
			}
			return;
		}
		case ValueOpcode::FPSaturate32: {
			const auto value = Arg(inst, 0);
			if (const auto* src = value.TryInstruction();
			    src != nullptr && src->GetOpcode() == ValueOpcode::FPSaturate32) {
				Replace(inst, value);
			}
			return;
		}
		case ValueOpcode::SMulHi:
			FoldBinary(inst, [](uint32_t a, uint32_t b) {
				const auto product = static_cast<int64_t>(std::bit_cast<int32_t>(a)) *
				                     static_cast<int64_t>(std::bit_cast<int32_t>(b));
				return static_cast<uint32_t>(static_cast<uint64_t>(product) >> 32u);
			});
			return;
		case ValueOpcode::UMulHi:
			FoldBinary(inst, [](uint32_t a, uint32_t b) {
				return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32u);
			});
			return;
		case ValueOpcode::IAbs32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst,
				        Value((value.U32() & 0x80000000u) != 0u ? 0u - value.U32() : value.U32()));
			}
			return;
		}
		case ValueOpcode::ShiftLeftLogical32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a << (b & 31u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32)) {
					const uint32_t s2 = shift.U32() & 31u;
					if (s2 == 0u) {
						Replace(inst, Arg(inst, 0));
					} else if (const auto* src = Arg(inst, 0).TryInstruction();
					           src != nullptr && src != &inst &&
					           src->GetOpcode() == ValueOpcode::ShiftLeftLogical32 &&
					           IsImmediate(Arg(*src, 1), Type::U32)) {
						const uint32_t total = (Arg(*src, 1).U32() & 31u) + s2;
						if (total >= 32u) {
							Replace(inst, Value(0u));
						} else {
							set_arg(0, Arg(*src, 0));
							set_arg(1, Value(total));
						}
					}
				}
			}
			return;
		case ValueOpcode::ShiftRightLogical32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a >> (b & 31u); })) {
				if (IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32)) {
					const uint32_t s2 = shift.U32() & 31u;
					if (s2 == 0u) {
						Replace(inst, Arg(inst, 0));
					} else if (const auto* src = Arg(inst, 0).TryInstruction();
					           src != nullptr && src != &inst &&
					           src->GetOpcode() == ValueOpcode::ShiftRightLogical32 &&
					           IsImmediate(Arg(*src, 1), Type::U32)) {
						const uint32_t total = (Arg(*src, 1).U32() & 31u) + s2;
						if (total >= 32u) {
							Replace(inst, Value(0u));
						} else {
							set_arg(0, Arg(*src, 0));
							set_arg(1, Value(total));
						}
					}
				}
			}
			return;
		case ValueOpcode::ShiftRightArithmetic32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) {
				    return static_cast<uint32_t>(std::bit_cast<int32_t>(a) >> (b & 31u));
			    })) {
				if ((IsImmediate(Arg(inst, 1), Type::U32) && (Arg(inst, 1).U32() & 31u) == 0u) ||
				    (IsImmediate(Arg(inst, 0), Type::U32) &&
				     (Arg(inst, 0).U32() == 0u || Arg(inst, 0).U32() == UINT32_MAX))) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftLeftLogical64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) { return a << (b & 63u); })) {
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 63u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightLogical64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) { return a >> (b & 63u); })) {
				const auto shift = Arg(inst, 1);
				if (IsImmediate(shift, Type::U32) && (shift.U32() & 63u) == 0u) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ShiftRightArithmetic64:
			if (!FoldBinary(inst, [](uint64_t a, uint32_t b) {
				    return static_cast<uint64_t>(std::bit_cast<int64_t>(a) >> (b & 63u));
			    })) {
				if ((IsImmediate(Arg(inst, 1), Type::U32) && (Arg(inst, 1).U32() & 63u) == 0u) ||
				    (IsImmediate(Arg(inst, 0), Type::U64) &&
				     (Arg(inst, 0).U64() == 0ull || Arg(inst, 0).U64() == UINT64_MAX))) {
					Replace(inst, Arg(inst, 0));
				}
			}
			return;
		case ValueOpcode::ConvertF32U32:
			if (IsImmediate(Arg(inst, 0), Type::U32)) {
				Replace(inst, Value::F32(static_cast<float>(Arg(inst, 0).U32())));
			}
			return;
		case ValueOpcode::ConvertF32S32:
			if (IsImmediate(Arg(inst, 0), Type::U32)) {
				Replace(inst, Value::F32(static_cast<float>(std::bit_cast<int32_t>(Arg(inst, 0).U32()))));
			}
			return;
		case ValueOpcode::FPFloor32:
		case ValueOpcode::FPCeil32:
		case ValueOpcode::FPTrunc32:
		case ValueOpcode::FPRoundEven32:
			if (const auto* src = Arg(inst, 0).TryInstruction();
			    src != nullptr && src->GetOpcode() == inst.GetOpcode()) {
				Replace(inst, Arg(inst, 0));
			}
			return;
		case ValueOpcode::BitwiseAnd32:
			if (FoldBinary(inst, [](uint32_t a, uint32_t b) { return a & b; }) ||
			    ReplaceBinaryIdentity(inst, Type::U32, UINT32_MAX)) return;
			if (Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Arg(inst, 0));
				return;
			}
			if (IsComplementPair(inst, ValueOpcode::BitwiseNot32)) {
				Replace(inst, Value(0u));
				return;
			}
			if (ReassociateBitwiseConst<uint32_t, ValueOpcode::BitwiseAnd32>(
			        inst, [](uint32_t a, uint32_t b) { return a & b; }, set_arg)) {
				return;
			}
			for (uint32_t arm = 0; arm < 2u; ++arm) {
				const auto mask = Arg(inst, arm);
				if (!IsImmediate(mask, Type::U32)) continue;
				if (mask.U32() == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				{
					uint32_t budget = 32u;
					if (((~mask.U32()) & ~KnownZeroU32(Arg(inst, arm ^ 1u), 6u, budget)) == 0u) {
						Replace(inst, Arg(inst, arm ^ 1u));
						return;
					}
				}
				const auto* shifted = Arg(inst, arm ^ 1u).TryInstruction();
				if (shifted == nullptr || shifted->GetOpcode() != ValueOpcode::ShiftLeftLogical32) continue;
				const auto shift = Arg(*shifted, 1);
				if (!IsImmediate(shift, Type::U32)) continue;
				const auto shifted_mask = mask.U32() >> (shift.U32() & 31u);
				if (shifted_mask == 0u) {
					Replace(inst, Value(0u));
					return;
				}
				if (!HasOneUse(*shifted) || shift.U32() >= 32u) continue;
				const auto masked = worklist.Prepend(block, instruction, ValueOpcode::BitwiseAnd32,
				    {Arg(*shifted, 0), Value(shifted_mask)});
				Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::ShiftLeftLogical32,
				    {Value(&*masked), shift})));
				return;
			}
			return;
		case ValueOpcode::BitwiseAnd64:
			if (FoldBinary(inst, [](uint64_t a, uint64_t b) { return a & b; }) ||
			    ReplaceBinaryIdentity(inst, Type::U64, UINT64_MAX)) return;
			if (Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Arg(inst, 0));
				return;
			}
			if ((IsImmediate(Arg(inst, 0), Type::U64) && Arg(inst, 0).U64() == 0u) ||
			    (IsImmediate(Arg(inst, 1), Type::U64) && Arg(inst, 1).U64() == 0u)) {
				Replace(inst, Value(uint64_t {0}));
				return;
			}
			ReassociateBitwiseConst<uint64_t, ValueOpcode::BitwiseAnd64>(
			    inst, [](uint64_t a, uint64_t b) { return a & b; }, set_arg);
			return;
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32: {
			const bool is_or = inst.GetOpcode() == ValueOpcode::BitwiseOr32;
			if (FoldBinary(inst, [is_or](uint32_t a, uint32_t b) { return is_or ? a | b : a ^ b; }) ||
			    ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				return;
			}
			if (Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, is_or ? Arg(inst, 0) : Value(0u));
				return;
			}
			if (is_or && ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == UINT32_MAX) ||
			              (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == UINT32_MAX))) {
				Replace(inst, Value(UINT32_MAX));
				return;
			}
			if (IsComplementPair(inst, ValueOpcode::BitwiseNot32)) {
				Replace(inst, Value(UINT32_MAX));
				return;
			}
			if (is_or) {
				ReassociateBitwiseConst<uint32_t, ValueOpcode::BitwiseOr32>(
				    inst, [](uint32_t a, uint32_t b) { return a | b; }, set_arg);
			} else {
				ReassociateBitwiseConst<uint32_t, ValueOpcode::BitwiseXor32>(
				    inst, [](uint32_t a, uint32_t b) { return a ^ b; }, set_arg);
			}
			return;
		}
		case ValueOpcode::BitwiseNot32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				Replace(inst, Value(~value.U32()));
			} else if (auto* producer = value.TryInstruction();
			           producer != nullptr && producer->GetOpcode() == ValueOpcode::BitwiseNot32) {
				Replace(inst, producer->Arg(0));
			}
			return;
		}
		case ValueOpcode::BitReverse32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				uint32_t source = value.U32(), reversed = 0;
				for (uint32_t bit = 0; bit < 32u; ++bit, source >>= 1u) {
					reversed = (reversed << 1u) | (source & 1u);
				}
				Replace(inst, Value(reversed));
			}
			return;
		}
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindILsb32: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U32)) {
				const auto bits = value.U32();
				Replace(inst, Value(static_cast<uint32_t>(
				    inst.GetOpcode() == ValueOpcode::BitCount32 ? std::popcount(bits)
				    : bits == 0u                                ? -1
				                                                : std::countr_zero(bits))));
			}
			return;
		}
		case ValueOpcode::SMin32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) {
				    return std::bit_cast<int32_t>(a) < std::bit_cast<int32_t>(b) ? a : b;
			    })) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else {
					ReassociateBitwiseConst<uint32_t, ValueOpcode::SMin32>(
					    inst,
					    [](uint32_t a, uint32_t b) {
						    return std::bit_cast<int32_t>(a) < std::bit_cast<int32_t>(b) ? a : b;
					    },
					    set_arg);
				}
			}
			return;
		case ValueOpcode::SMax32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) {
				    return std::bit_cast<int32_t>(a) > std::bit_cast<int32_t>(b) ? a : b;
			    })) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else {
					ReassociateBitwiseConst<uint32_t, ValueOpcode::SMax32>(
					    inst,
					    [](uint32_t a, uint32_t b) {
						    return std::bit_cast<int32_t>(a) > std::bit_cast<int32_t>(b) ? a : b;
					    },
					    set_arg);
				}
			}
			return;
		case ValueOpcode::UMin32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return std::min(a, b); }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, ~0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else if ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == 0u) ||
				           (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == 0u)) {
					Replace(inst, Value(0u));
				} else {
					ReassociateBitwiseConst<uint32_t, ValueOpcode::UMin32>(
					    inst, [](uint32_t a, uint32_t b) { return std::min(a, b); }, set_arg);
				}
			}
			return;
		case ValueOpcode::UMax32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return std::max(a, b); }) &&
			    !ReplaceBinaryIdentity(inst, Type::U32, 0u)) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Arg(inst, 0));
				} else if ((IsImmediate(Arg(inst, 0), Type::U32) && Arg(inst, 0).U32() == ~0u) ||
				           (IsImmediate(Arg(inst, 1), Type::U32) && Arg(inst, 1).U32() == ~0u)) {
					Replace(inst, Value(~0u));
				} else {
					ReassociateBitwiseConst<uint32_t, ValueOpcode::UMax32>(
					    inst, [](uint32_t a, uint32_t b) { return std::max(a, b); }, set_arg);
				}
			}
			return;
		case ValueOpcode::IEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a == b; })) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Value(true));
					return;
				}
				FoldZeroComparison(block, instruction, worklist);
				if (inst.GetOpcode() == ValueOpcode::IEqual32) {
					FoldUnreachableEquality(inst, true);
				}
			}
			return;
		case ValueOpcode::INotEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a != b; })) {
				if (Arg(inst, 0) == Arg(inst, 1)) {
					Replace(inst, Value(false));
					return;
				}
				FoldZeroComparison(block, instruction, worklist);
				if (inst.GetOpcode() == ValueOpcode::INotEqual32) {
					FoldUnreachableEquality(inst, false);
				}
			}
			return;
		case ValueOpcode::ULessThan32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a < b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs || (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) ||
				    (IsImmediate(lhs, Type::U32) && lhs.U32() == UINT32_MAX)) {
					Replace(inst, Value(false));
				} else if (IsImmediate(lhs, Type::U32) && lhs.U32() == 0u) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::INotEqual32,
					                                       {rhs, Value(0u)})));
				}
			}
			return;
		case ValueOpcode::ULessThanEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a <= b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs || (IsImmediate(rhs, Type::U32) && rhs.U32() == UINT32_MAX) ||
				    (IsImmediate(lhs, Type::U32) && lhs.U32() == 0u)) {
					Replace(inst, Value(true));
				} else if (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::IEqual32,
					                                       {lhs, Value(0u)})));
				}
			}
			return;
		case ValueOpcode::UGreaterThan32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a > b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs || (IsImmediate(rhs, Type::U32) && rhs.U32() == UINT32_MAX) ||
				    (IsImmediate(lhs, Type::U32) && lhs.U32() == 0u)) {
					Replace(inst, Value(false));
				} else if (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::INotEqual32,
					                                       {lhs, Value(0u)})));
				}
			}
			return;
		case ValueOpcode::UGreaterThanEqual32:
			if (!FoldBinary(inst, [](uint32_t a, uint32_t b) { return a >= b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs || (IsImmediate(rhs, Type::U32) && rhs.U32() == 0u) ||
				    (IsImmediate(lhs, Type::U32) && lhs.U32() == UINT32_MAX)) {
					Replace(inst, Value(true));
				} else if (IsImmediate(lhs, Type::U32) && lhs.U32() == 0u) {
					Replace(inst, Value(&*worklist.Prepend(block, instruction, ValueOpcode::IEqual32,
					                                       {rhs, Value(0u)})));
				}
			}
			return;
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
			if (!FoldBinary(inst, [opcode = inst.GetOpcode()](uint32_t a, uint32_t b) {
				    const auto lhs = std::bit_cast<int32_t>(a);
				    const auto rhs = std::bit_cast<int32_t>(b);
				    switch (opcode) {
					    case ValueOpcode::SLessThan32: return lhs < rhs;
					    case ValueOpcode::SLessThanEqual32: return lhs <= rhs;
					    case ValueOpcode::SGreaterThan32: return lhs > rhs;
					    default: return lhs >= rhs;
				    }
			    }) && Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(inst.GetOpcode() == ValueOpcode::SLessThanEqual32 ||
				                    inst.GetOpcode() == ValueOpcode::SGreaterThanEqual32));
			}
			return;
		case ValueOpcode::IEqual64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a == b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(true));
			}
			return;
		case ValueOpcode::INotEqual64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a != b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(false));
			}
			return;
		case ValueOpcode::ULessThan64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a < b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(false));
			}
			return;
		case ValueOpcode::UGreaterThan64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a > b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(false));
			}
			return;
		case ValueOpcode::ULessThanEqual64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a <= b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(true));
			}
			return;
		case ValueOpcode::UGreaterThanEqual64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) { return a >= b; }) &&
			    Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(true));
			}
			return;
		case ValueOpcode::SLessThanEqual64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) {
				    return std::bit_cast<int64_t>(a) <= std::bit_cast<int64_t>(b);
			    }) && Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(true));
			}
			return;
		case ValueOpcode::SLessThan64:
			if (!FoldBinary(inst, [](uint64_t a, uint64_t b) {
				    return std::bit_cast<int64_t>(a) < std::bit_cast<int64_t>(b);
			    }) && Arg(inst, 0) == Arg(inst, 1)) {
				Replace(inst, Value(false));
			}
			return;
		case ValueOpcode::LogicalAnd:
			if (!FoldBinary(inst, [](bool a, bool b) { return a && b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs) {
					Replace(inst, lhs);
					return;
				}
				if (IsComplementPair(inst, ValueOpcode::LogicalNot)) {
					Replace(inst, Value(false));
					return;
				}
				for (uint32_t arm = 0; arm < 2u; ++arm) {
					const auto  a     = Arg(inst, arm);
					const auto  other = Arg(inst, arm ^ 1u);
					const auto* oinst = other.TryInstruction();
					if (oinst == nullptr) continue;
					if (oinst->GetOpcode() == ValueOpcode::LogicalAnd) {
						const auto x = Arg(*oinst, 0);
						const auto y = Arg(*oinst, 1);
						if (x == a || y == a) {
							Replace(inst, other);
							return;
						}
						const auto negates_a = [&](Value v) {
							const auto* n = v.TryInstruction();
							return n != nullptr && n->GetOpcode() == ValueOpcode::LogicalNot &&
							       Arg(*n, 0) == a;
						};
						if (negates_a(x) || negates_a(y)) {
							Replace(inst, Value(false));
							return;
						}
					} else if (oinst->GetOpcode() == ValueOpcode::LogicalOr) {
						if (Arg(*oinst, 0) == a || Arg(*oinst, 1) == a) {
							Replace(inst, a);
							return;
						}
					}
				}
				const auto simplify = [&](Value assumption, Value expression) {
					const auto* test = expression.TryInstruction();
					if (test == nullptr) return false;
					const auto replace = [&](Value value) {
						set_arg(assumption == lhs ? 1u : 0u, value);
						return true;
					};
					const auto negate = [&](Value value) {
						return Value(&*worklist.Prepend(block, instruction, ValueOpcode::LogicalNot, {value}));
					};
					const bool inverse = test->GetOpcode() == ValueOpcode::LogicalNot;
					if (inverse) {
						test = Arg(*test, 0).TryInstruction();
						if (test == nullptr) return false;
						if (test->GetOpcode() == ValueOpcode::LogicalAnd && HasOneUse(*test))
							for (uint32_t arg = 0; arg < 2u; ++arg)
								if (Arg(*test, arg) == assumption)
									return replace(negate(Arg(*test, arg ^ 1u)));
					}
					if (test->GetOpcode() == ValueOpcode::IEqual32 ||
					    test->GetOpcode() == ValueOpcode::INotEqual32) {
						for (uint32_t arg = 0; arg < 2u; ++arg) {
							if (Arg(*test, arg) != Value(0u)) continue;
							const auto original = Arg(*test, arg ^ 1u);
							const auto active = ResolveActiveU32(original, assumption);
							if (!active.IsEmpty() && active != original) {
								const auto comparison = Value(&*worklist.Prepend(block, instruction,
								    test->GetOpcode(), {active, Value(0u)}));
								return replace(inverse ? negate(comparison) : comparison);
							}
						}
					}
					if (inverse || test->GetOpcode() != ValueOpcode::LogicalOr) return false;
					for (uint32_t arg = 0; arg < 2u; ++arg) {
						const auto* negation = Arg(*test, arg).TryInstruction();
						if (negation != nullptr && negation->GetOpcode() == ValueOpcode::LogicalNot &&
						    Arg(*negation, 0) == assumption) return replace(Arg(*test, arg ^ 1u));
					}
					return false;
				};
				if (simplify(lhs, rhs) || simplify(rhs, lhs)) return;
				if (IsImmediate(lhs, Type::U1)) {
					Replace(inst, lhs.U1() ? rhs : lhs);
				} else if (IsImmediate(rhs, Type::U1)) {
					Replace(inst, rhs.U1() ? lhs : rhs);
				}
			}
			return;
		case ValueOpcode::LogicalOr:
			if (!FoldBinary(inst, [](bool a, bool b) { return a || b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs) {
					Replace(inst, lhs);
					return;
				}
				if (IsImmediate(lhs, Type::U1)) {
					Replace(inst, lhs.U1() ? lhs : rhs);
				} else if (IsImmediate(rhs, Type::U1)) {
					Replace(inst, rhs.U1() ? rhs : lhs);
				} else if (IsComplementPair(inst, ValueOpcode::LogicalNot)) {
					Replace(inst, Value(true));
				} else {
					for (uint32_t arm = 0; arm < 2u; ++arm) {
						const auto  a     = Arg(inst, arm);
						const auto  other = Arg(inst, arm ^ 1u);
						const auto* oinst = other.TryInstruction();
						if (oinst == nullptr) continue;
						if (oinst->GetOpcode() == ValueOpcode::LogicalOr) {
							const auto x = Arg(*oinst, 0);
							const auto y = Arg(*oinst, 1);
							if (x == a || y == a) {
								Replace(inst, other);
								return;
							}
							const auto negates_a = [&](Value v) {
								const auto* n = v.TryInstruction();
								return n != nullptr && n->GetOpcode() == ValueOpcode::LogicalNot &&
								       Arg(*n, 0) == a;
							};
							if (negates_a(x) || negates_a(y)) {
								Replace(inst, Value(true));
								return;
							}
						} else if (oinst->GetOpcode() == ValueOpcode::LogicalAnd) {
							if (Arg(*oinst, 0) == a || Arg(*oinst, 1) == a) {
								Replace(inst, a);
								return;
							}
						}
					}
					const auto* left = lhs.TryInstruction();
					const auto* right = rhs.TryInstruction();
					if (left == nullptr || right == nullptr ||
					    left->GetOpcode() != ValueOpcode::LogicalAnd ||
					    right->GetOpcode() != ValueOpcode::LogicalAnd ||
					    (!HasOneUse(*left) && !HasOneUse(*right))) return;
					for (uint32_t a = 0; a < 2u; ++a) {
						for (uint32_t b = 0; b < 2u; ++b) {
							const auto common = Arg(*left, a);
							if (common != Arg(*right, b)) continue;
							const auto either = Value(&*worklist.Prepend(block, instruction,
							    ValueOpcode::LogicalOr, {Arg(*left, a ^ 1u), Arg(*right, b ^ 1u)}));
							Replace(inst, Value(&*worklist.Prepend(block, instruction,
							    ValueOpcode::LogicalAnd, {common, either})));
							return;
						}
					}
				}
			}
			return;
		case ValueOpcode::LogicalXor:
			if (!FoldBinary(inst, [](bool a, bool b) { return a != b; })) {
				const auto lhs = Arg(inst, 0);
				const auto rhs = Arg(inst, 1);
				if (lhs == rhs) {
					Replace(inst, Value(false));
				} else if (IsComplementPair(inst, ValueOpcode::LogicalNot)) {
					Replace(inst, Value(true));
				} else if (IsImmediate(lhs, Type::U1)) {
					Replace(inst, lhs.U1() ? Value(&*worklist.Prepend(block, instruction,
					                                                  ValueOpcode::LogicalNot, {rhs}))
					                       : rhs);
				} else if (IsImmediate(rhs, Type::U1)) {
					Replace(inst, rhs.U1() ? Value(&*worklist.Prepend(block, instruction,
					                                                  ValueOpcode::LogicalNot, {lhs}))
					                       : lhs);
				}
			}
			return;
		case ValueOpcode::ConditionRef: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U1)) Replace(inst, value);
			return;
		}
		case ValueOpcode::LogicalNot: {
			const auto value = Arg(inst, 0);
			if (IsImmediate(value, Type::U1)) {
				Replace(inst, Value(!value.U1()));
			} else if (auto* producer = value.TryInstruction(); producer != nullptr) {
				if (producer->GetOpcode() == ValueOpcode::LogicalNot) {
					Replace(inst, producer->Arg(0));
				} else if (HasOneUse(*producer)) {
					ValueOpcode inverted = ValueOpcode::Void;
					bool        swap     = false;
					switch (producer->GetOpcode()) {
						case ValueOpcode::IEqual32: inverted = ValueOpcode::INotEqual32; break;
						case ValueOpcode::INotEqual32: inverted = ValueOpcode::IEqual32; break;
						case ValueOpcode::IEqual64: inverted = ValueOpcode::INotEqual64; break;
						case ValueOpcode::INotEqual64: inverted = ValueOpcode::IEqual64; break;
						case ValueOpcode::ULessThan32: inverted = ValueOpcode::UGreaterThanEqual32; break;
						case ValueOpcode::UGreaterThanEqual32: inverted = ValueOpcode::ULessThan32; break;
						case ValueOpcode::ULessThanEqual32: inverted = ValueOpcode::UGreaterThan32; break;
						case ValueOpcode::UGreaterThan32: inverted = ValueOpcode::ULessThanEqual32; break;
						case ValueOpcode::ULessThan64: inverted = ValueOpcode::UGreaterThanEqual64; break;
						case ValueOpcode::UGreaterThanEqual64: inverted = ValueOpcode::ULessThan64; break;
						case ValueOpcode::ULessThanEqual64: inverted = ValueOpcode::UGreaterThan64; break;
						case ValueOpcode::UGreaterThan64: inverted = ValueOpcode::ULessThanEqual64; break;
						case ValueOpcode::SLessThan32: inverted = ValueOpcode::SGreaterThanEqual32; break;
						case ValueOpcode::SGreaterThanEqual32: inverted = ValueOpcode::SLessThan32; break;
						case ValueOpcode::SLessThanEqual32: inverted = ValueOpcode::SGreaterThan32; break;
						case ValueOpcode::SGreaterThan32: inverted = ValueOpcode::SLessThanEqual32; break;
						case ValueOpcode::SLessThan64:
							inverted = ValueOpcode::SLessThanEqual64;
							swap     = true;
							break;
						case ValueOpcode::SLessThanEqual64:
							inverted = ValueOpcode::SLessThan64;
							swap     = true;
							break;
						case ValueOpcode::FPOrdEqual32: inverted = ValueOpcode::FPUnordNotEqual32; break;
						case ValueOpcode::FPUnordNotEqual32: inverted = ValueOpcode::FPOrdEqual32; break;
						case ValueOpcode::FPOrdNotEqual32: inverted = ValueOpcode::FPUnordEqual32; break;
						case ValueOpcode::FPUnordEqual32: inverted = ValueOpcode::FPOrdNotEqual32; break;
						case ValueOpcode::FPOrdLessThan32: inverted = ValueOpcode::FPUnordGreaterThanEqual32; break;
						case ValueOpcode::FPUnordGreaterThanEqual32: inverted = ValueOpcode::FPOrdLessThan32; break;
						case ValueOpcode::FPOrdLessThanEqual32: inverted = ValueOpcode::FPUnordGreaterThan32; break;
						case ValueOpcode::FPUnordGreaterThan32: inverted = ValueOpcode::FPOrdLessThanEqual32; break;
						case ValueOpcode::FPOrdGreaterThan32: inverted = ValueOpcode::FPUnordLessThanEqual32; break;
						case ValueOpcode::FPUnordLessThanEqual32: inverted = ValueOpcode::FPOrdGreaterThan32; break;
						case ValueOpcode::FPOrdGreaterThanEqual32: inverted = ValueOpcode::FPUnordLessThan32; break;
						case ValueOpcode::FPUnordLessThan32: inverted = ValueOpcode::FPOrdGreaterThanEqual32; break;
						default: break;
					}
					if (inverted != ValueOpcode::Void) {
						const auto a = Arg(*producer, swap ? 1u : 0u);
						const auto b = Arg(*producer, swap ? 0u : 1u);
						const auto replacement = worklist.Prepend(block, instruction, inverted, {a, b});
						replacement->SetFlags(producer->Flags<uint64_t>());
						Replace(inst, Value(&*replacement));
					}
				}
			}
			return;
		}
		default: return;
	}
}

class LaneMaskProjection {
public:
	explicit LaneMaskProjection(FoldWorklist& worklist)
	    : m_worklist(worklist), m_visited(worklist.scratch.mask_visited), m_values(worklist.scratch.mask_values) {
		m_visited.clear();
		m_values[0].clear();
		m_values[1].clear();
	}

	void Fold(Inst& inst, uint32_t wave_size) {
		if (inst.GetOpcode() != ValueOpcode::INotEqual32 || !Immediate(Arg(inst, 1), 0u)) return;
		const auto* bit = Arg(inst, 0).TryInstruction();
		if (bit == nullptr || bit->GetOpcode() != ValueOpcode::BitwiseAnd32 ||
		    !Immediate(Arg(*bit, 1), 1u)) return;
		const auto* shift = Arg(*bit, 0).TryInstruction();
		if (shift == nullptr || shift->GetOpcode() != ValueOpcode::ShiftRightLogical32) return;
		const auto* index = Arg(*shift, 1).TryInstruction();
		if (index == nullptr || index->GetOpcode() != ValueOpcode::BitwiseAnd32 ||
		    !Immediate(Arg(*index, 1), 31u)) return;
		const auto* lane = Arg(*index, 0).TryInstruction();
		if (lane == nullptr || lane->GetOpcode() != ValueOpcode::LaneId) return;
		const auto mask = Arg(*shift, 0);
		if (Immediate(mask, 0u) || Immediate(mask, UINT32_MAX)) {
			Replace(inst, Value(mask.U32() != 0u));
			return;
		}
		if (wave_size == 32u) {
			if (CanProjectWord(mask, 0)) Replace(inst, ProjectWord(mask, 0));
			return;
		}
		const auto* select = mask.TryInstruction();
		if (select == nullptr || select->GetOpcode() != ValueOpcode::SelectU32) return;
		const auto* low_lanes = Arg(*select, 0).TryInstruction();
		if (low_lanes == nullptr || low_lanes->GetOpcode() != ValueOpcode::ULessThan32 ||
		    !Immediate(Arg(*low_lanes, 1), 32u)) return;
		const auto* select_lane = Arg(*low_lanes, 0).TryInstruction();
		if (select_lane == nullptr || select_lane->GetOpcode() != ValueOpcode::LaneId) return;
		const auto low_word  = Arg(*select, 1);
		const auto high_word = Arg(*select, 2);
		if (!CanProjectWord(low_word, 0)) return;
		bool from_ballot = m_from_ballot;
		if (!CanProjectWord(high_word, 1) || !(from_ballot || m_from_ballot)) return;
		const auto low  = ProjectWord(low_word, 0);
		const auto high = ProjectWord(high_word, 1);
		auto&      block  = *inst.Parent();
		const auto result = m_worklist.Prepend(block, m_worklist.At(inst).instruction,
		                                       ValueOpcode::SelectU1, {Arg(*select, 0), low, high});
		FoldInstruction(block, result, m_worklist);
		Replace(inst, Value(&*result).Resolve());
	}

private:
	static bool Immediate(Value value, uint32_t expected) {
		return IsImmediate(value, Type::U32) && value.U32() == expected;
	}

	const Value* FindValue(uint32_t word, const Inst* key) const {
		for (const auto& [k, v]: m_values[word]) {
			if (k == key) return &v;
		}
		return nullptr;
	}

	bool CanProjectWord(Value value, uint32_t word) {
		m_word = word;
		m_visited.clear();
		m_grounded    = false;
		m_from_ballot = false;
		return CanProject(value) && m_grounded;
	}

	Value ProjectWord(Value value, uint32_t word) {
		m_word = word;
		return Project(value);
	}

	Value BallotPredicate(const Inst& inst) const {
		if (inst.GetOpcode() != ValueOpcode::CompositeExtractU32x4 ||
		    !Immediate(Arg(inst, 1), m_word)) return {};
		const auto* source = Arg(inst, 0).TryInstruction();
		if (source == nullptr) return {};
		if (source->GetOpcode() == ValueOpcode::LiveMask) return Value(true);
		return source->GetOpcode() == ValueOpcode::Ballot ? Arg(*source, 0) : Value {};
	}

	bool CanProject(Value value) {
		if (value.IsImmediate()) {
			const bool supported = Immediate(value, 0u) || Immediate(value, UINT32_MAX);
			m_grounded |= supported;
			return supported;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return false;
		if (FindValue(m_word, inst) != nullptr || !BallotPredicate(*inst).IsEmpty()) {
			m_grounded    = true;
			m_from_ballot = true;
			return true;
		}
		if (std::ranges::find(m_visited, inst) != m_visited.end()) return true;
		m_visited.push_back(inst);
		const auto op = inst->GetOpcode();
		if (op != ValueOpcode::BitwiseAnd32 && op != ValueOpcode::BitwiseOr32 &&
		    op != ValueOpcode::BitwiseNot32 && op != ValueOpcode::SelectU32 && op != ValueOpcode::Phi)
			return false;
		for (size_t arg = op == ValueOpcode::SelectU32 ? 1u : 0u; arg < inst->NumArgs(); ++arg) {
			if (!CanProject(Arg(*inst, arg))) return false;
		}
		return inst->NumArgs() != 0;
	}

	Value Project(Value value) {
		if (value.IsImmediate()) return Value(value.U32() != 0u);
		auto* source = value.TryInstruction();
		if (const auto* found = FindValue(m_word, source); found != nullptr) return found->Resolve();
		if (const auto predicate = BallotPredicate(*source); !predicate.IsEmpty()) return predicate;
		auto* block = source->Parent();
		const auto where = m_worklist.At(*source).instruction;
		const auto op = source->GetOpcode() == ValueOpcode::BitwiseAnd32 ? ValueOpcode::LogicalAnd
		              : source->GetOpcode() == ValueOpcode::BitwiseOr32 ? ValueOpcode::LogicalOr
		              : source->GetOpcode() == ValueOpcode::BitwiseNot32 ? ValueOpcode::LogicalNot
		              : source->GetOpcode() == ValueOpcode::SelectU32 ? ValueOpcode::SelectU1
		                                                               : ValueOpcode::Phi;
		auto result = op == ValueOpcode::Phi ? m_worklist.Prepend(*block, where, op)
		            : op == ValueOpcode::LogicalNot
		                ? m_worklist.Prepend(*block, where, op, {Value(false)})
		            : op == ValueOpcode::SelectU1
		                ? m_worklist.Prepend(*block, where, op, {Arg(*source, 0), Value(false), Value(false)})
		                : m_worklist.Prepend(*block, where, op, {Value(false), Value(false)});
		m_values[m_word].emplace_back(source, Value(&*result));
		if (op == ValueOpcode::Phi) result->SetFlags(Type::U1);
		for (size_t arg = op == ValueOpcode::SelectU1 ? 1u : 0u; arg < source->NumArgs(); ++arg) {
			const auto projected = Project(Arg(*source, arg));
			if (op == ValueOpcode::Phi) result->AddPhiOperand(source->PhiBlock(arg), projected);
			else result->SetArg(arg, projected);
		}
		FoldInstruction(*block, result, m_worklist);
		return Value(&*result).Resolve();
	}

	FoldWorklist&                                              m_worklist;
	std::vector<const Inst*>&                                  m_visited;
	std::array<std::vector<std::pair<const Inst*, Value>>, 2>& m_values;
	uint32_t                                                   m_word = 0;
	bool                                                       m_grounded = false;
	bool                                                       m_from_ballot = false;
};

bool IsCommutativeCse(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::IMul32:
		case ValueOpcode::SMulHi:
		case ValueOpcode::UMulHi:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::SMin32:
		case ValueOpcode::UMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMax32:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPUnordNotEqual32: return true;
		default: return false;
	}
}

bool IsLocalCseEligible(ValueOpcode op) {
	if (IsCommutativeCse(op)) return true;
	switch (op) {
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetBuiltin:
		case ValueOpcode::GetDrawWord:
		case ValueOpcode::GetDispatchThreadExtent:
		case ValueOpcode::GetShaderBase:
		case ValueOpcode::LaneId:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastU16F16:
		case ValueOpcode::BitCastF16U16:
		case ValueOpcode::BitCastU64F64:
		case ValueOpcode::BitCastF64U64:
		case ValueOpcode::ConvertU16U32:
		case ValueOpcode::ConvertU32U16:
		case ValueOpcode::ConvertU8U32:
		case ValueOpcode::ConvertU32U8:
		case ValueOpcode::ConvertF32S32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertF16F32:
		case ValueOpcode::ConvertF32F16:
		case ValueOpcode::ConvertF32F16Lane:
		case ValueOpcode::ConvertF32F64:
		case ValueOpcode::ConvertF64F32:
		case ValueOpcode::ConvertF64S32:
		case ValueOpcode::ConvertF64U32:
		case ValueOpcode::PackHalf2x16:
		case ValueOpcode::PackSnorm2x16:
		case ValueOpcode::PackUnorm2x16:
		case ValueOpcode::PackFloat2x16Rtz:
		case ValueOpcode::ExtractF16Lane:
		case ValueOpcode::InsertF16Lane:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::IAbs32:
		case ValueOpcode::BitReverse32:
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindUMsb32:
		case ValueOpcode::FindILsb32:
		case ValueOpcode::SMinTri32:
		case ValueOpcode::SMaxTri32:
		case ValueOpcode::UMinTri32:
		case ValueOpcode::UMaxTri32:
		case ValueOpcode::SMedTri32:
		case ValueOpcode::UMedTri32:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThan64:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::ULessThanEqual64:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThan64:
		case ValueOpcode::UGreaterThanEqual32:
		case ValueOpcode::UGreaterThanEqual64:
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThan64:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::SLessThanEqual64:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::CompositeExtractU32x3:
		case ValueOpcode::CompositeExtractU32x4:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeConstructF32x2:
		case ValueOpcode::CompositeConstructU32x3:
		case ValueOpcode::CompositeConstructU32x4:
		case ValueOpcode::FPAbs32:
		case ValueOpcode::FPNeg32:
		case ValueOpcode::FPSaturate32:
		case ValueOpcode::FPAbs16:
		case ValueOpcode::FPNeg16:
		case ValueOpcode::FPAdd16:
		case ValueOpcode::FPSub16:
		case ValueOpcode::FPMul16:
		case ValueOpcode::FPFma16:
		case ValueOpcode::FPMin16:
		case ValueOpcode::FPMax16:
		case ValueOpcode::PackedFPAdd16x2:
		case ValueOpcode::PackedFPMul16x2:
		case ValueOpcode::PackedFPFma16x2:
		case ValueOpcode::PackedFPMin16x2:
		case ValueOpcode::PackedFPMax16x2:
		case ValueOpcode::FPAdd32:
		case ValueOpcode::FPSub32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPMin32:
		case ValueOpcode::FPMax32:
		case ValueOpcode::FPFma32:
		case ValueOpcode::FPMad32:
		case ValueOpcode::FPMinTri32:
		case ValueOpcode::FPMaxTri32:
		case ValueOpcode::FPMedTri32:
		case ValueOpcode::FPRecip32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPRecipSqrt32:
		case ValueOpcode::FPSqrt:
		case ValueOpcode::FPExp2:
		case ValueOpcode::FPLog2:
		case ValueOpcode::FPFloor32:
		case ValueOpcode::FPCeil32:
		case ValueOpcode::FPTrunc32:
		case ValueOpcode::FPRoundEven32:
		case ValueOpcode::FPFract32:
		case ValueOpcode::FPSin:
		case ValueOpcode::FPCos:
		case ValueOpcode::FPLdexp:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPIsNan64:
		case ValueOpcode::FPCmpClass32:
		case ValueOpcode::FPCmpClass16:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPOrdLessThan32:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThan32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPUnordNotEqual32:
		case ValueOpcode::FPUnordLessThan32:
		case ValueOpcode::FPUnordLessThanEqual32:
		case ValueOpcode::FPUnordGreaterThan32:
		case ValueOpcode::FPUnordGreaterThanEqual32: return true;
		default: return false;
	}
}

uint64_t HashCseValue(Value value) {
	if (const auto* inst = value.TryInstruction(); inst != nullptr) {
		const uint64_t ptr = reinterpret_cast<uintptr_t>(inst);
		return (ptr >> 4u) ^ (ptr * 0x9e3779b97f4a7c15ull);
	}
	uint64_t payload = 0;
	switch (value.GetType()) {
		case Type::Void: payload = 0; break;
		case Type::ScalarReg: payload = static_cast<uint64_t>(value.ScalarRegister()); break;
		case Type::VectorReg: payload = static_cast<uint64_t>(value.VectorRegister()); break;
		case Type::U1: payload = value.U1() ? 1ull : 0ull; break;
		case Type::U8: payload = value.U8(); break;
		case Type::U16: payload = value.U16(); break;
		case Type::F16: payload = value.F16Bits(); break;
		case Type::U32: payload = value.U32(); break;
		case Type::F32: payload = std::bit_cast<uint32_t>(value.F32Value()); break;
		case Type::U64: payload = value.U64(); break;
		default: payload = 0; break;
	}
	const uint64_t tag = static_cast<uint64_t>(value.GetType()) + 1ull;
	return (tag * 0xbf58476d1ce4e5b9ull) ^ (payload * 0x94d049bb133111ebull);
}

bool SameCseInstruction(const Inst& a, const Inst& b, std::span<const Value> b_args, bool commutative) {
	if (a.GetOpcode() != b.GetOpcode() || a.Flags<uint64_t>() != b.Flags<uint64_t>() ||
	    a.NumArgs() != b_args.size()) {
		return false;
	}
	if (commutative && b_args.size() == 2u) {
		const auto a0 = Arg(a, 0);
		const auto a1 = Arg(a, 1);
		return (a0 == b_args[0] && a1 == b_args[1]) || (a0 == b_args[1] && a1 == b_args[0]);
	}
	for (size_t i = 0; i < b_args.size(); ++i) {
		if (Arg(a, i) != b_args[i]) return false;
	}
	return true;
}

}

void ConstantPropagationPass(const BlockList& blocks, uint32_t wave_size) {
	auto         scratch = g_constprop_pool.Acquire();
	FoldWorklist worklist(*scratch.ptr);
	struct WorklistGuard {
		FoldWorklist* previous = g_active_worklist;
		explicit WorklistGuard(FoldWorklist* active) { g_active_worklist = active; }
		~WorklistGuard() { g_active_worklist = previous; }
	} worklist_guard {&worklist};
	size_t inst_count = 0;
	for (auto* block: blocks) {
		inst_count += block->Instructions().size();
	}
	worklist.Reserve(inst_count + inst_count / 4u);
	LaneMaskProjection mask_projection(worklist);
	for (auto* block: blocks) {
		for (auto inst = block->begin(); inst != block->end(); ++inst) worklist.RegisterInitial(inst);
	}
	const auto drain = [&] {
		do {
			for (size_t i = 0; i < worklist.pending.size(); ++i) {
				const uint32_t index             = worklist.pending[i];
				worklist.locations[index].queued = false;
				const auto instruction           = worklist.locations[index].instruction;
				auto*      inst                  = &*instruction;
				const auto opcode                = inst->GetOpcode();
				if (opcode == ValueOpcode::Identity || opcode == ValueOpcode::Void) continue;
				bool operands_changed = false;
				if (opcode == ValueOpcode::INotEqual32) {
					mask_projection.Fold(*inst, wave_size);
				}
				FoldInstruction(*inst->Parent(), instruction, worklist, &operands_changed);
				if (operands_changed) {
					worklist.QueueUsers(inst->Uses());
					worklist.Queue(index);
				} else if (opcode != inst->GetOpcode()) {
					worklist.Queue(index);
				}
			}
			worklist.pending.clear();
			worklist.FlushUsers();
		} while (!worklist.pending.empty());
	};
	drain();
	bool normalized;
	do {
		normalized = FoldReachablePhis(blocks, worklist);
		drain();
	} while (normalized);
	bool cse_replaced = false;
	const auto compute_cse_key = [](Inst& inst, std::array<Value, 4>& args, size_t& arity,
	                              bool& commutative, uint64_t& h) -> bool {
		const auto op = inst.GetOpcode();
		if (!inst.HasUses() || !IsLocalCseEligible(op)) return false;
		if (op == ValueOpcode::SelectU32 && (inst.Flags<uint64_t>() & RelativeVgprMark) != 0u) return false;
		arity = inst.NumArgs();
		if (arity > 4u) return false;
		for (size_t i = 0; i < arity; ++i) args[i] = Arg(inst, i);
		commutative = IsCommutativeCse(op) && arity == 2u;
		h = (static_cast<uint64_t>(op) * 0x9e3779b97f4a7c15ull) ^
		    (inst.Flags<uint64_t>() * 0xbf58476d1ce4e5b9ull);
		if (commutative) {
			uint64_t h0 = HashCseValue(args[0]);
			uint64_t h1 = HashCseValue(args[1]);
			if (h1 < h0) std::swap(h0, h1);
			h ^= h0 + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
			h ^= h1 + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
		} else {
			for (size_t i = 0; i < arity; ++i) {
				h ^= HashCseValue(args[i]) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
			}
		}
		return true;
	};
	if (blocks.size() == 1u) {
		auto&  cse_slots = scratch.ptr->cse_slots;
		size_t table_cap = 64u;
		while (table_cap < blocks[0]->Instructions().size() * 2u + 16u) table_cap <<= 1u;
		if (cse_slots.size() < table_cap) {
			cse_slots.assign(table_cap, {});
			scratch.ptr->cse_generation = 0u;
		}
		const size_t mask           = cse_slots.size() - 1u;
		uint32_t&    cse_generation = scratch.ptr->cse_generation;
		if (cse_generation == UINT32_MAX) {
			std::fill(cse_slots.begin(), cse_slots.end(), FoldWorklist::Scratch::CseSlot {});
			cse_generation = 0u;
		}
		++cse_generation;
		for (auto& inst: *blocks[0]) {
			std::array<Value, 4> args {};
			size_t               arity       = 0;
			bool                 commutative = false;
			uint64_t             h           = 0;
			if (!compute_cse_key(inst, args, arity, commutative, h)) continue;
			size_t pos   = static_cast<size_t>(h ^ (h >> 32u)) & mask;
			Inst*  found = nullptr;
			while (cse_slots[pos].gen == cse_generation) {
				if (cse_slots[pos].hash == h &&
				    SameCseInstruction(*cse_slots[pos].inst, inst, {args.data(), arity}, commutative)) {
					found = cse_slots[pos].inst;
					break;
				}
				pos = (pos + 1u) & mask;
			}
			if (found != nullptr) {
				Replace(inst, Value(found));
				cse_replaced = true;
			} else {
				cse_slots[pos] = {h, cse_generation, &inst};
			}
		}
	} else if (blocks.size() > 1u) {
		const uint32_t n = static_cast<uint32_t>(blocks.size());
		size_t map_cap = 16u;
		while (map_cap < static_cast<size_t>(n) * 2u) map_cap <<= 1u;
		const size_t map_mask = map_cap - 1u;
		std::vector<std::pair<const Block*, uint32_t>> block_map(map_cap, {nullptr, UINT32_MAX});
		const auto hash_block = [](const Block* ptr) {
			const uintptr_t x = reinterpret_cast<uintptr_t>(ptr);
			return static_cast<size_t>((x >> 4u) ^ (x >> 17u));
		};
		for (uint32_t i = 0; i < n; ++i) {
			size_t pos = hash_block(blocks[i]) & map_mask;
			while (block_map[pos].first != nullptr) pos = (pos + 1u) & map_mask;
			block_map[pos] = {blocks[i], i};
		}
		const auto find_block = [&](const Block* ptr) -> uint32_t {
			if (ptr == nullptr) return UINT32_MAX;
			size_t pos = hash_block(ptr) & map_mask;
			while (block_map[pos].first != nullptr) {
				if (block_map[pos].first == ptr) return block_map[pos].second;
				pos = (pos + 1u) & map_mask;
			}
			return UINT32_MAX;
		};
		std::vector<std::vector<uint32_t>> succ(n);
		std::vector<std::vector<uint32_t>> pred(n);
		for (uint32_t i = 0; i < n; ++i) {
			for (const auto* target_ptr: blocks[i]->ImmSuccessors()) {
				const uint32_t target = find_block(target_ptr);
				if (target == UINT32_MAX) continue;
				succ[i].push_back(target);
				pred[target].push_back(i);
			}
		}
		std::vector<uint32_t>                    post;
		post.reserve(n);
		std::vector<uint8_t>                     seen(n, 0u);
		std::vector<std::pair<uint32_t, size_t>> dfs;
		dfs.reserve(n);
		dfs.emplace_back(0u, 0u);
		seen[0] = 1u;
		while (!dfs.empty()) {
			auto& [node, next] = dfs.back();
			if (next < succ[node].size()) {
				const uint32_t child = succ[node][next++];
				if (seen[child] == 0u) {
					seen[child] = 1u;
					dfs.emplace_back(child, 0u);
				}
			} else {
				post.push_back(node);
				dfs.pop_back();
			}
		}
		std::vector<uint32_t> rpo(post.rbegin(), post.rend());
		std::vector<uint32_t> number(n, UINT32_MAX);
		std::vector<uint32_t> idom(n, UINT32_MAX);
		for (uint32_t i = 0; i < rpo.size(); ++i) number[rpo[i]] = i;
		idom[0] = 0u;
		const auto intersect = [&](uint32_t a, uint32_t b) {
			while (a != b) {
				while (number[a] > number[b]) a = idom[a];
				while (number[b] > number[a]) b = idom[b];
			}
			return a;
		};
		for (bool changed = true; changed;) {
			changed = false;
			for (size_t i = 1; i < rpo.size(); ++i) {
				const uint32_t b    = rpo[i];
				uint32_t       best = UINT32_MAX;
				for (const uint32_t p: pred[b]) {
					if (idom[p] == UINT32_MAX) continue;
					best = best == UINT32_MAX ? p : intersect(p, best);
				}
				if (best != UINT32_MAX && idom[b] != best) {
					idom[b] = best;
					changed = true;
				}
			}
		}
		std::vector<std::vector<uint32_t>> children(n);
		for (size_t i = 1; i < rpo.size(); ++i) {
			const uint32_t b = rpo[i];
			if (idom[b] != UINT32_MAX) children[idom[b]].push_back(b);
		}
		auto&  buckets = scratch.ptr->gvn_buckets;
		auto&  entries = scratch.ptr->gvn_entries;
		size_t cap     = 64u;
		while (cap < inst_count * 2u + 16u) cap <<= 1u;
		buckets.assign(cap, UINT32_MAX);
		entries.clear();
		entries.reserve(std::max(entries.capacity(), inst_count));
		const uint32_t bmask = static_cast<uint32_t>(cap - 1u);
		std::vector<uint32_t>                  marks(n, 0u);
		std::vector<std::pair<uint32_t, bool>> work;
		work.reserve(static_cast<size_t>(n) * 2u);
		work.emplace_back(0u, true);
		while (!work.empty()) {
			const auto [b, enter] = work.back();
			work.pop_back();
			if (!enter) {
				const uint32_t target_size = marks[b];
				while (entries.size() > target_size) {
					const auto& e      = entries.back();
					buckets[e.bucket]  = e.prev;
					entries.pop_back();
				}
				continue;
			}
			marks[b] = static_cast<uint32_t>(entries.size());
			for (auto& inst: *blocks[b]) {
				std::array<Value, 4> args {};
				size_t               arity       = 0;
				bool                 commutative = false;
				uint64_t             h           = 0;
				if (!compute_cse_key(inst, args, arity, commutative, h)) continue;
				const uint32_t bkt   = static_cast<uint32_t>(h ^ (h >> 32u)) & bmask;
				Inst*          found = nullptr;
				for (uint32_t e = buckets[bkt]; e != UINT32_MAX; e = entries[e].prev) {
					if (entries[e].hash == h &&
					    SameCseInstruction(*entries[e].inst, inst, {args.data(), arity}, commutative)) {
						found = entries[e].inst;
						break;
					}
				}
				if (found != nullptr) {
					Replace(inst, Value(found));
					cse_replaced = true;
				} else {
					const uint32_t idx = static_cast<uint32_t>(entries.size());
					entries.push_back({h, &inst, buckets[bkt], bkt});
					buckets[bkt] = idx;
				}
			}
			work.emplace_back(b, false);
			for (auto c = children[b].rbegin(); c != children[b].rend(); ++c) {
				work.emplace_back(*c, true);
			}
		}
	}
	if (cse_replaced) {
		worklist.FlushUsers();
		drain();
	}
}

}
