#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ChainResult {
	Value value;
	Inst* write = nullptr;
};

constexpr uint64_t UndefinedLaneSpillFlag = 0x4c616e655370696cull;

bool IsUndefinedSpill(Value value) {
	const auto* inst = value.Resolve().TryInstruction();
	return inst != nullptr && inst->GetOpcode() == ValueOpcode::UndefU32;
}

ChainResult SearchChain(Value value, uint32_t lane, uint32_t wave_size) {
	for (;;) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::WriteLane) {
			return {value};
		}
		const auto selector = inst->Arg(2).Resolve();
		if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
			return {value};
		}
		if (selector.U32() % wave_size == lane) {
			return {value, inst};
		}
		value = inst->Arg(0);
	}
}

template <typename T>
size_t HashPtr(const T* ptr) {
	const uintptr_t x = reinterpret_cast<uintptr_t>(ptr) >> 4u;
	return static_cast<size_t>((x * 11400714819323198485ull) ^ (x >> 16u));
}

template <typename Key>
class FlatPtrSet {
public:
	void Clear() {
		m_count = 0;
		if (m_keys.empty()) {
			return;
		}
		if (++m_generation == 0) {
			std::fill(m_gens.begin(), m_gens.end(), 0);
			m_generation = 1;
		}
	}

	bool Insert(const Key* key) {
		if (m_keys.empty()) {
			Init(64);
		} else if ((m_count + 1u) * 4u > static_cast<uint32_t>(m_keys.size()) * 3u) {
			Grow();
		}
		for (uint32_t i = static_cast<uint32_t>(HashPtr(key)) & m_mask;; i = (i + 1u) & m_mask) {
			if (m_gens[i] != m_generation) {
				m_keys[i] = key;
				m_gens[i] = m_generation;
				++m_count;
				return true;
			}
			if (m_keys[i] == key) {
				return false;
			}
		}
	}

private:
	void Init(uint32_t cap) {
		m_keys.assign(cap, nullptr);
		m_gens.assign(cap, 0);
		m_mask       = cap - 1u;
		m_generation = 1;
		m_count      = 0;
	}

	void Grow() {
		const uint32_t    new_cap  = static_cast<uint32_t>(m_keys.size()) * 2u;
		const uint32_t    new_mask = new_cap - 1u;
		std::vector<const Key*> new_keys(new_cap, nullptr);
		std::vector<uint32_t>   new_gens(new_cap, 0);
		for (size_t idx = 0; idx < m_keys.size(); idx++) {
			if (m_gens[idx] != m_generation) {
				continue;
			}
			uint32_t pos = static_cast<uint32_t>(HashPtr(m_keys[idx])) & new_mask;
			while (new_gens[pos] != 0) {
				pos = (pos + 1u) & new_mask;
			}
			new_keys[pos] = m_keys[idx];
			new_gens[pos] = 1;
		}
		m_keys       = std::move(new_keys);
		m_gens       = std::move(new_gens);
		m_mask       = new_mask;
		m_generation = 1;
	}

	std::vector<const Key*> m_keys;
	std::vector<uint32_t>   m_gens;
	uint32_t                m_mask       = 0;
	uint32_t                m_generation = 1;
	uint32_t                m_count      = 0;
};

template <typename Key, typename ValueT>
class FlatPtrMap {
public:
	void Clear() {
		m_count = 0;
		if (m_keys.empty()) {
			return;
		}
		if (++m_generation == 0) {
			std::fill(m_gens.begin(), m_gens.end(), 0);
			m_generation = 1;
		}
	}

	[[nodiscard]] ValueT* Find(const Key* key) {
		if (m_count == 0) {
			return nullptr;
		}
		for (uint32_t i = static_cast<uint32_t>(HashPtr(key)) & m_mask;; i = (i + 1u) & m_mask) {
			if (m_gens[i] != m_generation) {
				return nullptr;
			}
			if (m_keys[i] == key) {
				return &m_vals[i];
			}
		}
	}

	void Insert(const Key* key, ValueT value) {
		if (m_keys.empty()) {
			Init(64);
		} else if ((m_count + 1u) * 4u > static_cast<uint32_t>(m_keys.size()) * 3u) {
			Grow();
		}
		for (uint32_t i = static_cast<uint32_t>(HashPtr(key)) & m_mask;; i = (i + 1u) & m_mask) {
			if (m_gens[i] != m_generation) {
				m_keys[i] = key;
				m_vals[i] = std::move(value);
				m_gens[i] = m_generation;
				++m_count;
				return;
			}
			if (m_keys[i] == key) {
				m_vals[i] = std::move(value);
				return;
			}
		}
	}

private:
	void Init(uint32_t cap) {
		m_keys.assign(cap, nullptr);
		m_vals.resize(cap);
		m_gens.assign(cap, 0);
		m_mask       = cap - 1u;
		m_generation = 1;
		m_count      = 0;
	}

	void Grow() {
		const uint32_t          new_cap  = static_cast<uint32_t>(m_keys.size()) * 2u;
		const uint32_t          new_mask = new_cap - 1u;
		std::vector<const Key*> new_keys(new_cap, nullptr);
		std::vector<ValueT>     new_vals(new_cap);
		std::vector<uint32_t>   new_gens(new_cap, 0);
		for (size_t idx = 0; idx < m_keys.size(); idx++) {
			if (m_gens[idx] != m_generation) {
				continue;
			}
			uint32_t pos = static_cast<uint32_t>(HashPtr(m_keys[idx])) & new_mask;
			while (new_gens[pos] != 0) {
				pos = (pos + 1u) & new_mask;
			}
			new_keys[pos] = m_keys[idx];
			new_vals[pos] = std::move(m_vals[idx]);
			new_gens[pos] = 1;
		}
		m_keys       = std::move(new_keys);
		m_vals       = std::move(new_vals);
		m_gens       = std::move(new_gens);
		m_mask       = new_mask;
		m_generation = 1;
	}

	std::vector<const Key*> m_keys;
	std::vector<ValueT>     m_vals;
	std::vector<uint32_t>   m_gens;
	uint32_t                m_mask       = 0;
	uint32_t                m_generation = 1;
	uint32_t                m_count      = 0;
};

class VisitedSet {
public:
	void Clear() {
		m_small_count = 0;
		m_using_table = false;
	}

	bool Insert(Inst* inst) {
		if (!m_using_table) {
			for (uint32_t i = 0; i < m_small_count; i++) {
				if (m_small[i] == inst) {
					return false;
				}
			}
			if (m_small_count < m_small.size()) {
				m_small[m_small_count++] = inst;
				return true;
			}
			m_table.Clear();
			for (auto* item: m_small) {
				m_table.Insert(item);
			}
			m_using_table = true;
		}
		return m_table.Insert(inst);
	}

private:
	std::array<Inst*, 16> m_small {};
	uint32_t              m_small_count = 0;
	bool                  m_using_table = false;
	FlatPtrSet<Inst>      m_table;
};

struct EliminationState {
	std::vector<Value>               queue;
	VisitedSet                       visited;
	FlatPtrMap<Inst, Inst*>          phi_map;
	FlatPtrSet<Block>                indexed_blocks;
	FlatPtrMap<Inst, Block::iterator> phi_iters;

	Block::iterator FindPhiInsertionPoint(Block* block, Inst* inst) {
		if (auto* found = phi_iters.Find(inst); found != nullptr) {
			return *found;
		}
		if (indexed_blocks.Insert(block)) {
			for (auto it = block->begin(); it != block->end(); ++it) {
				if (it->GetOpcode() == ValueOpcode::Phi) {
					phi_iters.Insert(&*it, it);
				}
			}
			if (auto* found = phi_iters.Find(inst); found != nullptr) {
				return *found;
			}
		}
		EXIT_IF(true);
		return block->end();
	}
};

bool IsPossibleToEliminate(Value source, uint32_t lane, uint32_t wave_size, EliminationState& state) {
	state.queue.clear();
	state.visited.Clear();
	state.queue.push_back(source);
	size_t head    = 0;
	bool   written = false;

	while (head < state.queue.size()) {
		const auto chain = SearchChain(state.queue[head++], lane, wave_size);
		if (chain.write != nullptr) {
			written = true;
			continue;
		}
		if (IsUndefinedSpill(chain.value)) {
			continue;
		}
		auto* inst = chain.value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
			return false;
		}
		if (!state.visited.Insert(inst)) {
			continue;
		}
		for (size_t index = inst->NumArgs(); index-- > 0;) {
			state.queue.push_back(inst->Arg(index));
		}
	}
	return written;
}

Value GetRealValue(EliminationState& state, Value source, uint32_t lane, uint32_t wave_size) {
	const auto chain = SearchChain(source, lane, wave_size);
	if (chain.write != nullptr) {
		return chain.write->Arg(1);
	}
	if (IsUndefinedSpill(chain.value)) {
		return chain.value;
	}

	auto* inst = chain.value.ResolveInstruction();
	EXIT_IF(inst->GetOpcode() != ValueOpcode::Phi);
	if (auto* existing = state.phi_map.Find(inst); existing != nullptr) {
		return Value(*existing);
	}

	auto*      block           = inst->Parent();
	const auto insertion_point = state.FindPhiInsertionPoint(block, inst);
	const auto inserted        = block->PrependNewInst(insertion_point, ValueOpcode::Phi);
	inserted->SetFlags(Type::U32);
	auto& phi = *inserted;
	state.phi_iters.Insert(&phi, inserted);
	state.phi_map.Insert(inst, &phi);

	constexpr size_t             StackArgs = 8;
	std::array<Value, StackArgs> stack_args {};
	std::vector<Value>           heap_args;
	const size_t                 num_args = inst->NumArgs();
	Value*                       args     = stack_args.data();
	if (num_args > StackArgs) {
		heap_args.resize(num_args);
		args = heap_args.data();
	}
	for (size_t index = 0; index < num_args; index++) {
		args[index] = GetRealValue(state, inst->Arg(index), lane, wave_size);
	}
	const auto args_span = std::span<const Value>(args, num_args);
	const auto first     = args_span.front().Resolve();
	if (std::ranges::all_of(args_span,
	                        [&](Value argument) { return argument.Resolve() == first; })) {
		phi.ReplaceUsesWith(first);
	} else {
		for (size_t index = 0; index < num_args; index++) {
			phi.AddPhiOperand(inst->PhiBlock(index), args_span[index]);
		}
	}
	return Value(&phi);
}

class WaveReductionMatcher {
public:
	WaveReductionMatcher(const Block* block, ValueOpcode operation)
	    : block(block), operation(operation) {}

	Value Match(const Inst& reduction, uint32_t wave_size) const {
		const auto* low  = Get(reduction.Arg(0), ValueOpcode::ReadLane);
		const auto* high = Get(reduction.Arg(1), ValueOpcode::ReadLane);
		if (low == nullptr || high == nullptr || low->Arg(0).Resolve() != high->Arg(0).Resolve()) {
			return {};
		}
		const auto lane = [&](Value value) {
			value = value.Resolve();
			return value.IsImmediate() && value.GetType() == Type::U32 ? value.U32() % wave_size
			                                                           : wave_size;
		};
		const auto first  = lane(low->Arg(1));
		const auto second = lane(high->Arg(1));
		const auto half   = wave_size / 2u;
		if (first == wave_size || second == wave_size || (first < half) == (second < half)) {
			return {};
		}
		const bool endpoints =
		    std::min(first, second) == half - 1u && std::max(first, second) == wave_size - 1u;
		for (const uint32_t row_control: {RowShr, RowXmask}) {
			if (row_control == RowShr && !endpoints) continue;
			if (const auto seed = MatchHalf(low->Arg(0), row_control, wave_size); !seed.IsEmpty()) {
				return seed;
			}
		}
		return {};
	}

private:
	static constexpr uint32_t RowShr   = 0x110u;
	static constexpr uint32_t RowXmask = 0x160u;

	Value MatchHalf(Value value, uint32_t row_control, uint32_t wave_size) const {
		if (wave_size == 32u) return MatchScan(value, row_control);
		const auto* joined = Get(value, operation);
		if (joined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			const auto* cross = Get(joined->Arg(index), ValueOpcode::Permlane16U32);
			if (cross == nullptr) continue;
			const auto flags  = cross->Flags<PermlaneFlags>();
			const auto prefix = joined->Arg(1 - index).Resolve();
			if (!flags.x16 || flags.fetch_inactive || !flags.bound_control ||
			    cross->Arg(1).Resolve() != Value(UINT32_MAX) ||
			    cross->Arg(2).Resolve() != Value(UINT32_MAX) || !FullExec(cross->Arg(3)) ||
			    cross->Arg(0).Resolve() != prefix) {
				continue;
			}
			if (const auto seed = MatchScan(prefix, row_control); !seed.IsEmpty()) return seed;
		}
		return {};
	}

	Value MatchScan(Value prefix, uint32_t row_control) const {
		for (const uint32_t shift: {8u, 4u, 2u, 1u}) {
			prefix = MatchRow(prefix, row_control + shift);
		}
		return prefix;
	}

	Inst* Get(Value value, ValueOpcode opcode) const {
		auto* inst = value.Resolve().TryInstruction();
		return inst != nullptr && inst->Parent() == block && inst->GetOpcode() == opcode
		           ? inst : nullptr;
	}

	static bool FullExec(Value predicate) { return predicate.Resolve() == Value(true); }

	static bool IsRowStep(const Inst& inst, uint32_t control) {
		const auto flags = inst.Flags<DppMoveFlags>();
		return flags.control == control && flags.row_mask == 0xf && flags.bank_mask == 0xf &&
		       !flags.fetch_inactive && !flags.bound_control && !flags.dpp8;
	}

	Value MatchRow(Value value, uint32_t step) const {
		const auto* update = Get(value, ValueOpcode::DppUpdateU32);
		if (update == nullptr || !IsRowStep(*update, step) || !FullExec(update->Arg(2))) return {};
		const auto* combined = Get(update->Arg(0), operation);
		if (combined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			const auto* move = Get(combined->Arg(index), ValueOpcode::DppMoveU32);
			if (move == nullptr || !IsRowStep(*move, step) || !FullExec(move->Arg(1))) continue;
			const auto previous = combined->Arg(1 - index).Resolve();
			if (move->Arg(0).Resolve() == previous && update->Arg(1).Resolve() == previous) {
				return previous;
			}
		}
		return {};
	}

	const Block* block;
	ValueOpcode  operation;
};

std::optional<ValueOpcode> WaveReduction(ValueOpcode operation) {
	switch (operation) {
		case ValueOpcode::UMin32: return ValueOpcode::SubgroupUMinU32;
		case ValueOpcode::UMax32: return ValueOpcode::SubgroupUMaxU32;
		case ValueOpcode::BitwiseOr32: return ValueOpcode::SubgroupOrU32;
		default: return std::nullopt;
	}
}

}

void MarkUndefinedLaneSpills(Program& program) {
	if (program.blocks.empty() || !program.blocks.front()->ImmPredecessors().empty()) {
		return;
	}
	std::array<uint8_t, NumVectorRegs>     lane_only {};
	std::vector<std::pair<uint32_t, bool>> extra;
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::SetVectorRegister) {
				continue;
			}
			const auto  reg   = inst.Arg(0).VectorRegister();
			const auto* write = inst.Arg(1).Resolve().TryInstruction();
			const auto* read  = write != nullptr && write->GetOpcode() == ValueOpcode::WriteLane
			                        ? write->Arg(0).Resolve().TryInstruction()
			                        : nullptr;
			const bool lane_write = read != nullptr &&
			                        read->GetOpcode() == ValueOpcode::GetVectorRegister &&
			                        read->Arg(0).VectorRegister() == reg;
			const auto idx = static_cast<uint32_t>(reg);
			if (idx < NumVectorRegs) {
				auto& state = lane_only[idx];
				state       = state == 0 ? (lane_write ? 1 : 2) : (state == 1 && lane_write ? 1 : 2);
			} else {
				auto found = std::ranges::find_if(extra, [idx](const auto& entry) { return entry.first == idx; });
				if (found == extra.end()) {
					extra.emplace_back(idx, lane_write);
				} else {
					found->second = found->second && lane_write;
				}
			}
		}
	}
	auto*      entry_block = program.blocks.front();
	const auto start       = entry_block->begin();
	const auto emit_spill  = [&](uint32_t reg) {
		auto& value = *entry_block->PrependNewInst(start, ValueOpcode::UndefU32);
		value.SetFlags(UndefinedLaneSpillFlag);
		entry_block->PrependNewInst(start, ValueOpcode::SetVectorRegister,
		                            {Value(static_cast<VectorReg>(reg)), Value(&value)});
	};
	for (uint32_t idx = 0; idx < NumVectorRegs; idx++) {
		if (lane_only[idx] == 1) emit_spill(idx);
	}
	if (!extra.empty()) {
		std::ranges::sort(extra, [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
		for (const auto& [reg, only_lanes]: extra) {
			if (only_lanes) emit_spill(reg);
		}
	}
}

void ReleaseUndefinedLaneSpills(Program& program) {
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() == ValueOpcode::UndefU32 && inst.Flags<uint64_t>() == UndefinedLaneSpillFlag) {
				inst.ReplaceUsesWith(Value(0u));
			}
		}
	}
}

ReadLaneStats EliminateReadLane(Program& program, uint32_t wave_size) {
	ReadLaneStats stats;
	if (wave_size != 32u && wave_size != 64u) {
		return stats;
	}

	EliminationState state;

	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto opcode = inst.GetOpcode();
			if (const auto reduce = WaveReduction(opcode)) {
				const auto seed = WaveReductionMatcher(block, opcode).Match(inst, wave_size);
				if (!seed.IsEmpty()) {
					auto& reduction = *block->PrependNewInst(it, *reduce, {seed});
					inst.ReplaceUsesWith(Value(&reduction));
					stats.rewritten_reductions++;
				}
				continue;
			}
			if (opcode != ValueOpcode::ReadLane) {
				continue;
			}
			const auto selector = inst.Arg(1).Resolve();
			if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
				continue;
			}

			const auto lane  = selector.U32() % wave_size;
			const auto chain = SearchChain(inst.Arg(0), lane, wave_size);
			if (chain.write != nullptr) {
				inst.ReplaceUsesWith(chain.write->Arg(1));
				stats.rewritten_reads++;
				continue;
			}
			auto* producer = chain.value.TryInstruction();
			if (producer == nullptr || producer->GetOpcode() != ValueOpcode::Phi ||
			    !IsPossibleToEliminate(chain.value, lane, wave_size, state)) {
				continue;
			}

			state.phi_map.Clear();
			inst.ReplaceUsesWith(GetRealValue(state, chain.value, lane, wave_size));
			stats.rewritten_reads++;
		}
	}
	return stats;
}

}
