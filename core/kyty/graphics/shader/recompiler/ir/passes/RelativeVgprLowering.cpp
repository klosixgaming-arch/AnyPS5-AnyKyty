#include "graphics/shader/recompiler/ir/passes/RelativeVgprLowering.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct Match {
	Value    index;
	uint32_t offset = 0;
};

struct Slots {
	std::vector<uint8_t> present;
	std::vector<Value>   values;

	void Init(uint32_t spare) {
		present.assign(spare, 0u);
		values.assign(spare, Value {});
	}

	void Clear() {
		std::fill(present.begin(), present.end(), uint8_t {0});
	}

	void Set(uint32_t slot, Value value) {
		present[slot] = 1u;
		values[slot]  = value;
	}

	void Erase(uint32_t slot) {
		present[slot] = 0u;
	}
};

uint32_t FlagBase(uint64_t flags) {
	return static_cast<uint32_t>((flags >> 24u) & 0xffu);
}

std::optional<Match> IndexMatch(Value condition) {
	const auto* inst = condition.Resolve().TryInstruction();
	if (inst == nullptr || inst->GetOpcode() != ValueOpcode::IEqual32) return std::nullopt;
	const auto offset = inst->Arg(1).Resolve();
	if (!offset.IsImmediate()) return std::nullopt;
	return Match {inst->Arg(0).Resolve(), offset.U32()};
}

bool IsMarked(const Inst* inst, bool write) {
	if (inst == nullptr || inst->GetOpcode() != ValueOpcode::SelectU32) return false;
	const auto flags = inst->Flags<uint64_t>();
	return (flags & RelativeVgprMark) != 0 && ((flags & RelativeVgprWrite) != 0) == write;
}

std::optional<uint32_t> PhiRegister(const Inst& inst) {
	if (inst.GetOpcode() != ValueOpcode::Phi) return std::nullopt;
	const auto flags = inst.Flags<uint64_t>();
	if ((flags & RelativeVgprMark) == 0) return std::nullopt;
	return static_cast<uint32_t>((flags >> 40u) & 0xffu);
}

struct ReadSite {
	uint32_t           base = 0;
	Value              index;
	std::vector<Value> registers;
};

std::optional<ReadSite> MatchRead(Inst& head, std::vector<std::optional<Value>>& present) {
	if (std::ranges::any_of(head.Uses(), [&](const Use& use) { return use.operand == 2 && IsMarked(use.user, false); })) {
		return std::nullopt;
	}
	const auto flags = head.Flags<uint64_t>();
	const auto steps = static_cast<uint32_t>((flags >> 32u) & 0xffffu);
	ReadSite   site {.base = FlagBase(flags)};
	present.assign(steps + 1u, std::nullopt);
	Inst*    select = &head;
	uint32_t below  = steps + 1u;
	Value    bottom;
	while (true) {
		const auto match = IndexMatch(select->Arg(0));
		if (!match || match->offset == 0 || match->offset >= below ||
		    (below != steps + 1u && !(match->index == site.index))) {
			return std::nullopt;
		}
		site.index             = match->index;
		below                  = match->offset;
		present[match->offset] = select->Arg(1).Resolve();
		const auto next        = select->Arg(2).Resolve();
		auto*      next_select = next.TryInstruction();
		if (!IsMarked(next_select, false) || next_select->Uses().size() != 1u ||
		    FlagBase(next_select->Flags<uint64_t>()) != site.base) {
			bottom = next;
			break;
		}
		select = next_select;
	}
	site.registers.assign(steps + 1u, bottom);
	for (uint32_t offset = 1; offset <= steps; offset++) {
		if (present[offset]) site.registers[offset] = *present[offset];
	}
	return site;
}

struct WriteSite {
	uint32_t           base = 0;
	std::vector<Inst*> selects;
	Value              index;
	Value              exec;
	Value              value;
};

struct WriteEntry {
	Inst*    inst;
	uint32_t offset;
	uint32_t write_idx;
};

std::optional<WriteSite> MatchWriteGroup(uint32_t base, uint32_t count, const std::vector<WriteEntry>& entries,
                                         size_t start, std::vector<uint8_t>& consumed) {
	WriteSite write {.base = base, .selects = std::vector<Inst*>(count, nullptr)};
	bool      seen = false;
	for (size_t i = start; i < entries.size(); i++) {
		const auto& entry  = entries[i];
		const auto  offset = entry.offset;
		if (offset >= count || write.selects[offset] != nullptr) return std::nullopt;
		auto        condition = entry.inst->Arg(0).Resolve();
		Value       exec      = Value(true);
		const auto* both      = condition.TryInstruction();
		if (both != nullptr && both->GetOpcode() == ValueOpcode::LogicalAnd) {
			exec      = both->Arg(0).Resolve();
			condition = both->Arg(1).Resolve();
		}
		const auto match = IndexMatch(condition);
		const auto value = entry.inst->Arg(1).Resolve();
		if (!match || match->offset != offset ||
		    (seen && (!(match->index == write.index) || !(exec == write.exec) || !(value == write.value)))) {
			return std::nullopt;
		}
		write.index           = match->index;
		write.exec            = exec;
		write.value           = value;
		write.selects[offset] = entry.inst;
		seen                  = true;
	}
	if (!seen) return std::nullopt;
	for (size_t i = start; i < entries.size(); i++) {
		consumed[entries[i].write_idx] = 1u;
	}
	return write;
}

struct BlockSite {
	Block::iterator at;
	bool            is_write = false;
	ReadSite        read;
	WriteSite       write;
};

struct WriteGroup {
	uint32_t                key = 0;
	std::vector<WriteEntry> entries;
};

struct MarkedNode {
	Block::iterator at;
	bool            is_write   = false;
	uint32_t        write_idx  = 0;
	uint32_t        group_idx  = 0;
	uint32_t        group_pos  = 0;
};

void CollectBlockSites(Block& block, std::vector<BlockSite>& out, std::vector<std::optional<Value>>& present_scratch,
                       std::vector<MarkedNode>& nodes, std::vector<WriteGroup>& groups,
                       std::vector<uint8_t>& consumed) {
	nodes.clear();
	for (auto& group: groups) group.entries.clear();
	size_t   active_groups = 0;
	uint32_t write_count   = 0;

	auto& instructions = block.Instructions();
	for (auto it = instructions.begin(); it != instructions.end(); ++it) {
		if (it->GetOpcode() != ValueOpcode::SelectU32) continue;
		const auto flags = it->Flags<uint64_t>();
		if ((flags & RelativeVgprMark) == 0) continue;
		if ((flags & RelativeVgprWrite) == 0) {
			nodes.push_back(MarkedNode {.at = it, .is_write = false});
			continue;
		}
		const auto site   = static_cast<uint32_t>(flags & 0xffffffu);
		const auto base   = FlagBase(flags);
		const auto offset = static_cast<uint32_t>((flags >> 32u) & 0xffffu);
		const auto key    = (base << 24u) | site;
		uint32_t   gidx   = UINT32_MAX;
		for (size_t g = 0; g < active_groups; g++) {
			if (groups[g].key == key) {
				gidx = static_cast<uint32_t>(g);
				break;
			}
		}
		if (gidx == UINT32_MAX) {
			if (active_groups == groups.size()) groups.emplace_back();
			gidx = static_cast<uint32_t>(active_groups++);
			groups[gidx].key = key;
			groups[gidx].entries.clear();
		}
		const auto widx = write_count++;
		const auto pos  = static_cast<uint32_t>(groups[gidx].entries.size());
		groups[gidx].entries.push_back(WriteEntry {.inst = &*it, .offset = offset, .write_idx = widx});
		nodes.push_back(MarkedNode {.at = it, .is_write = true, .write_idx = widx, .group_idx = gidx, .group_pos = pos});
	}

	consumed.assign(write_count, 0u);
	for (const auto& node: nodes) {
		if (!node.is_write) {
			auto read = MatchRead(*node.at, present_scratch);
			if (!read) continue;
			out.push_back(BlockSite {.at = node.at, .is_write = false, .read = std::move(*read)});
			continue;
		}
		if (consumed[node.write_idx] != 0u) continue;
		const auto flags = node.at->Flags<uint64_t>();
		const auto base  = FlagBase(flags);
		const auto count = static_cast<uint32_t>((flags >> 48u) & 0x3fffu);
		auto       write = MatchWriteGroup(base, count, groups[node.group_idx].entries, node.group_pos, consumed);
		if (!write) continue;
		out.push_back(BlockSite {.at = node.at, .is_write = true, .write = std::move(*write)});
	}
}

struct Window {
	uint32_t             end    = 0;
	bool                 writes = false;
	std::vector<uint8_t> registers;
	std::vector<uint8_t> block_has_marked;
};

Window FindWindow(const Program& program) {
	Window window;
	window.block_has_marked.assign(program.blocks.size(), 0u);
	for (size_t bi = 0; bi < program.blocks.size(); bi++) {
		const auto* block = program.blocks[bi];
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::SelectU32) continue;
			const auto flags = inst.Flags<uint64_t>();
			if ((flags & RelativeVgprMark) == 0) continue;
			window.block_has_marked[bi] = 1u;
			const auto base             = FlagBase(flags);
			const auto count            = (flags & RelativeVgprWrite) != 0
			                                  ? static_cast<uint32_t>((flags >> 48u) & 0x3fffu)
			                                  : static_cast<uint32_t>((flags >> 32u) & 0xffffu) + 1u;
			const auto new_end          = base + count;
			if (new_end > window.end) {
				window.end = new_end;
				window.registers.resize(new_end, 0u);
			}
			for (uint32_t reg = base; reg < new_end; reg++) window.registers[reg] = 1u;
			window.writes = window.writes || (flags & RelativeVgprWrite) != 0;
		}
	}
	return window;
}

class BlockIndex {
public:
	explicit BlockIndex(const Program& program) : listed_count(static_cast<uint32_t>(program.blocks.size())) {
		to_id.reserve(program.blocks.size() * 2u + 16u);
		id_to_block.reserve(program.blocks.size() + 16u);
		for (uint32_t i = 0; i < listed_count; i++) {
			auto* block = program.blocks[i];
			const auto [it, inserted] = to_id.try_emplace(block, static_cast<uint32_t>(id_to_block.size()));
			if (inserted) id_to_block.push_back(block);
		}
	}

	uint32_t Find(const Block* block) const {
		if (block == nullptr) return UINT32_MAX;
		const auto it = to_id.find(block);
		return it == to_id.end() ? UINT32_MAX : it->second;
	}

	uint32_t Ensure(Block* block) {
		const auto [it, inserted] = to_id.try_emplace(block, static_cast<uint32_t>(id_to_block.size()));
		if (inserted) id_to_block.push_back(block);
		return it->second;
	}

	uint32_t EnsureConst(const Block* block) {
		const auto [it, inserted] = to_id.try_emplace(block, static_cast<uint32_t>(id_to_block.size()));
		if (inserted) id_to_block.push_back(nullptr);
		return it->second;
	}

	bool IsListedId(uint32_t id) const {
		return id < listed_count;
	}

	uint32_t TotalIds() const {
		return static_cast<uint32_t>(id_to_block.size());
	}

	uint32_t            listed_count = 0;
	std::vector<Block*> id_to_block;

private:
	std::unordered_map<const Block*, uint32_t> to_id;
};

struct Dominators {
	std::vector<uint32_t> order_ids;
	std::vector<uint32_t> rpo_pos;
	std::vector<uint32_t> parent;

	bool Dominates(uint32_t dom_id, uint32_t blk_id) const {
		if (dom_id >= rpo_pos.size() || blk_id >= rpo_pos.size()) return false;
		const auto top = rpo_pos[dom_id];
		const auto at  = rpo_pos[blk_id];
		if (top == UINT32_MAX || at == UINT32_MAX) return false;
		auto position = at;
		while (position > top) position = parent[position];
		return position == top;
	}
};

Dominators FindDominators(const Program& program, BlockIndex& blocks) {
	Dominators dominators;
	if (program.blocks.empty()) return dominators;

	std::vector<uint8_t>                     visited(blocks.TotalIds() + 8u, 0u);
	std::vector<std::pair<uint32_t, size_t>> stack;
	const auto                               entry_id = blocks.Find(program.blocks.front());
	if (entry_id >= visited.size()) visited.resize(entry_id + 1u, 0u);
	visited[entry_id] = 1u;
	stack.emplace_back(entry_id, 0u);
	while (!stack.empty()) {
		auto [bid, next]      = stack.back();
		const auto* block     = blocks.id_to_block[bid];
		const auto  successors = block->ImmSuccessors();
		if (next == successors.size()) {
			dominators.order_ids.push_back(bid);
			stack.pop_back();
			continue;
		}
		stack.back().second++;
		const auto succ_id = blocks.Ensure(successors[next]);
		if (succ_id >= visited.size()) visited.resize(succ_id + 1u, 0u);
		if (visited[succ_id] == 0u) {
			visited[succ_id] = 1u;
			stack.emplace_back(succ_id, 0u);
		}
	}
	std::ranges::reverse(dominators.order_ids);

	const auto rpo_count = static_cast<uint32_t>(dominators.order_ids.size());
	dominators.rpo_pos.assign(blocks.TotalIds(), UINT32_MAX);
	std::vector<std::vector<uint32_t>> rpo_preds(rpo_count);
	for (uint32_t i = 0; i < rpo_count; i++) {
		dominators.rpo_pos[dominators.order_ids[i]] = i;
	}
	for (uint32_t i = 1; i < rpo_count; i++) {
		const auto* block = blocks.id_to_block[dominators.order_ids[i]];
		for (const auto* pred: block->ImmPredecessors()) {
			const auto pid = blocks.Find(pred);
			if (pid != UINT32_MAX && dominators.rpo_pos[pid] != UINT32_MAX) {
				rpo_preds[i].push_back(dominators.rpo_pos[pid]);
			}
		}
	}

	auto& parent = dominators.parent;
	parent.assign(rpo_count, UINT32_MAX);
	parent[0]            = 0;
	const auto intersect = [&](uint32_t left, uint32_t right) {
		while (left != right) {
			while (left > right) left = parent[left];
			while (right > left) right = parent[right];
		}
		return left;
	};
	for (bool changed = true; changed;) {
		changed = false;
		for (uint32_t i = 1; i < rpo_count; i++) {
			auto dominator = UINT32_MAX;
			for (const auto pred_pos: rpo_preds[i]) {
				if (parent[pred_pos] == UINT32_MAX) continue;
				dominator = dominator == UINT32_MAX ? pred_pos : intersect(pred_pos, dominator);
			}
			if (parent[i] == dominator) continue;
			parent[i] = dominator;
			changed   = true;
		}
	}
	return dominators;
}

struct Loop {
	uint32_t              preheader_id = UINT32_MAX;
	std::vector<uint32_t> block_ids;
};

std::vector<Loop> FindLoops(const Dominators& dominators, BlockIndex& blocks) {
	std::vector<Loop>     loops;
	std::vector<uint32_t> loop_stamp(blocks.TotalIds() + 8u, 0u);
	std::vector<uint32_t> pending;
	uint32_t              current_stamp = 0u;
	const auto mark = [&](uint32_t bid) {
		if (bid >= loop_stamp.size()) loop_stamp.resize(bid + 8u, 0u);
		if (loop_stamp[bid] == current_stamp) return false;
		loop_stamp[bid] = current_stamp;
		return true;
	};
	for (const auto header_id: dominators.order_ids) {
		const auto* header = blocks.id_to_block[header_id];
		pending.clear();
		for (const auto* predecessor: header->ImmPredecessors()) {
			const auto pid = blocks.Find(predecessor);
			if (pid != UINT32_MAX && dominators.Dominates(header_id, pid)) pending.push_back(pid);
		}
		if (pending.empty()) continue;
		current_stamp++;
		mark(header_id);
		Loop loop;
		loop.block_ids.push_back(header_id);
		while (!pending.empty()) {
			const auto bid = pending.back();
			pending.pop_back();
			if (!mark(bid)) continue;
			loop.block_ids.push_back(bid);
			const auto* block = blocks.id_to_block[bid];
			if (block == nullptr) continue;
			for (const auto* predecessor: block->ImmPredecessors()) {
				pending.push_back(blocks.EnsureConst(predecessor));
			}
		}
		for (const auto* predecessor: header->ImmPredecessors()) {
			const auto pid = blocks.Find(predecessor);
			if (pid != UINT32_MAX && pid < loop_stamp.size() && loop_stamp[pid] == current_stamp) continue;
			if (loop.preheader_id != UINT32_MAX || predecessor->ImmSuccessors().size() != 1u) {
				loop.preheader_id = UINT32_MAX;
				break;
			}
			loop.preheader_id = pid != UINT32_MAX ? pid : blocks.EnsureConst(predecessor);
		}
		if (loop.preheader_id != UINT32_MAX) loops.push_back(std::move(loop));
	}
	return loops;
}

}

uint32_t LowerRelativeVgprs(Program& program) {
	if (program.stage == ShaderType::Pixel) return 0;
	const auto window = FindWindow(program);
	if (window.end == 0) return 0;
	const auto spare        = window.end;
	const auto listed_count = static_cast<uint32_t>(program.blocks.size());

	BlockIndex block_index(program);

	std::vector<std::vector<std::pair<uint32_t, Value>>> entry(listed_count);
	std::vector<std::vector<std::pair<uint32_t, Value>>> outgoing(listed_count);
	uint32_t                                             lowered = 0;

	if (window.writes) {
		std::vector<std::pair<uint32_t, Block::iterator>> phis;
		std::vector<Block::iterator>                      bodies(listed_count);
		std::vector<uint32_t>                             edge_row_map;
		std::vector<Slots>                                edge_slots;
		std::vector<uint8_t>                              split_registers(spare, 0u);

		for (uint32_t bi = 0; bi < listed_count; bi++) {
			auto* block        = program.blocks[bi];
			auto& instructions = block->Instructions();
			auto  body         = std::ranges::find_if(instructions, [](const Inst& inst) {
				return inst.GetOpcode() != ValueOpcode::Phi && inst.GetOpcode() != ValueOpcode::Identity;
			});
			bodies[bi] = body;
			for (auto it = instructions.begin(); it != body; ++it) {
				const auto reg = PhiRegister(*it);
				if (!reg || *reg >= spare || window.registers[*reg] == 0u) continue;
				phis.emplace_back(bi, it);
				for (size_t index = 0; index < it->NumArgs(); index++) {
					const auto incoming = it->Arg(index).Resolve();
					const auto pb_id    = block_index.Ensure(it->PhiBlock(index));
					if (pb_id >= edge_row_map.size()) edge_row_map.resize(pb_id + 1u, UINT32_MAX);
					auto row = edge_row_map[pb_id];
					if (row == UINT32_MAX) {
						row                 = static_cast<uint32_t>(edge_slots.size());
						edge_row_map[pb_id] = row;
						edge_slots.emplace_back();
						edge_slots.back().Init(spare);
					}
					auto& es = edge_slots[row];
					if (es.present[*reg] == 0u) {
						es.Set(*reg, incoming);
					} else if (!(es.values[*reg] == incoming)) {
						split_registers[*reg] = 1u;
					}
				}
			}
		}

		for (auto& [bi, it]: phis) {
			const auto reg = *PhiRegister(*it);
			if (split_registers[reg] != 0u) continue;
			for (size_t index = 0; index < it->NumArgs(); index++) {
				const auto pid = block_index.Find(it->PhiBlock(index));
				if (pid < listed_count) {
					outgoing[pid].emplace_back(reg, it->Arg(index));
				}
			}
			auto*      block  = program.blocks[bi];
			const auto loaded = Value(&*block->PrependNewInst(bodies[bi], ValueOpcode::LoadRelativeVgpr, {Value(reg)}));
			bool       found  = false;
			for (auto& [slot, val]: entry[bi]) {
				if (slot == reg) {
					val   = loaded;
					found = true;
					break;
				}
			}
			if (!found) entry[bi].emplace_back(reg, loaded);
			it->SetFlags(it->Flags<Type>());
			it->ReplaceUsesWith(loaded);
			lowered++;
		}
	}

	std::vector<std::vector<BlockSite>> block_sites(listed_count);
	{
		std::vector<std::optional<Value>> present_scratch;
		std::vector<MarkedNode>           nodes;
		std::vector<WriteGroup>           groups;
		std::vector<uint8_t>              consumed;
		for (uint32_t bi = 0; bi < listed_count; bi++) {
			if (window.block_has_marked[bi] == 0u) continue;
			CollectBlockSites(*program.blocks[bi], block_sites[bi], present_scratch, nodes, groups, consumed);
		}
	}

	std::vector<uint8_t>               has_unlisted_pred(listed_count, 0u);
	std::vector<std::vector<uint32_t>> listed_preds(listed_count);
	for (uint32_t bi = 0; bi < listed_count; bi++) {
		const auto preds = program.blocks[bi]->ImmPredecessors();
		listed_preds[bi].reserve(preds.size());
		for (const auto* pred: preds) {
			const auto pid = block_index.Find(pred);
			if (pid >= listed_count) {
				has_unlisted_pred[bi] = 1u;
				break;
			}
			listed_preds[bi].push_back(pid);
		}
	}

	std::unordered_map<const Inst*, Value> replaced;
	std::unordered_map<const Inst*, Value> lowered_as;
	const auto identity = [&](Value value) {
		value = value.Resolve();
		if (!replaced.empty()) {
			if (const auto* inst = value.TryInstruction(); inst != nullptr) {
				if (const auto found = replaced.find(inst); found != replaced.end()) return found->second;
			}
		}
		return value;
	};
	const auto current = [&](Value value) {
		if (!lowered_as.empty()) {
			if (const auto* inst = value.TryInstruction(); inst != nullptr) {
				if (const auto found = lowered_as.find(inst); found != lowered_as.end()) return found->second;
			}
		}
		return value;
	};

	using Touched = std::vector<std::pair<uint32_t, std::optional<Value>>>;
	std::vector<std::vector<std::pair<uint32_t, Value>>> hoisted(listed_count);

	const auto walk = [&](uint32_t bi, Slots& stored, bool apply, Touched* touched) {
		auto*      block = program.blocks[bi];
		const auto sync  = [&](Block::iterator at, uint32_t slot, Value value) {
			const auto known = identity(value);
			if (touched != nullptr) touched->emplace_back(slot, known);
			if (stored.present[slot] != 0u && stored.values[slot] == known) return;
			if (apply) block->PrependNewInst(at, ValueOpcode::StoreRelativeVgpr, {Value(slot), value});
			stored.Set(slot, known);
		};
		const auto emit = [&](Block::iterator at, ValueOpcode opcode, std::initializer_list<Value> args) {
			return Value(&*block->PrependNewInst(at, opcode, args));
		};
		for (const auto& bsite: block_sites[bi]) {
			if (!bsite.is_write) {
				const auto& read  = bsite.read;
				const auto  count = static_cast<uint32_t>(read.registers.size());
				for (uint32_t offset = 0; offset < count; offset++) {
					const auto val = apply ? read.registers[offset].Resolve() : read.registers[offset];
					sync(bsite.at, read.base + offset, val);
				}
				if (!apply) continue;
				const auto index    = read.index.Resolve();
				const auto in_range = emit(bsite.at, ValueOpcode::ULessThan32, {index, Value(count)});
				const auto shifted  = emit(bsite.at, ValueOpcode::IAdd32, {index, Value(read.base)});
				const auto slot     = emit(bsite.at, ValueOpcode::SelectU32, {in_range, shifted, Value(read.base)});
				const auto loaded   = emit(bsite.at, ValueOpcode::LoadRelativeVgpr, {slot});
				replaced.emplace(loaded.TryInstruction(), Value(&*bsite.at));
				lowered_as.emplace(&*bsite.at, loaded);
				bsite.at->SetFlags(uint64_t {0});
				bsite.at->ReplaceUsesWith(loaded);
				lowered++;
				continue;
			}
			const auto& write = bsite.write;
			const auto  count = static_cast<uint32_t>(write.selects.size());
			for (uint32_t offset = 0; offset < count; offset++) {
				if (write.selects[offset] != nullptr) {
					sync(bsite.at, write.base + offset, write.selects[offset]->Arg(2).Resolve());
				}
			}
			if (apply) {
				const auto index    = write.index.Resolve();
				const auto exec     = write.exec.Resolve();
				const auto val      = write.value.Resolve();
				const auto in_range = emit(bsite.at, ValueOpcode::ULessThan32, {index, Value(count)});
				const auto active   = emit(bsite.at, ValueOpcode::LogicalAnd, {exec, in_range});
				const auto shifted  = emit(bsite.at, ValueOpcode::IAdd32, {index, Value(write.base)});
				const auto slot     = emit(bsite.at, ValueOpcode::SelectU32, {active, shifted, Value(spare)});
				block->PrependNewInst(bsite.at, ValueOpcode::StoreRelativeVgpr, {slot, val});
			}
			for (uint32_t offset = 0; offset < count; offset++) {
				const auto reg    = write.base + offset;
				auto*      select = write.selects[offset];
				if (touched != nullptr) touched->emplace_back(reg, std::nullopt);
				if (select == nullptr) {
					stored.Erase(reg);
					continue;
				}
				stored.Set(reg, Value(select));
				if (!apply) continue;
				const auto loaded = emit(bsite.at, ValueOpcode::LoadRelativeVgpr, {Value(reg)});
				replaced.emplace(loaded.TryInstruction(), Value(select));
				lowered_as.emplace(select, loaded);
				select->SetFlags(uint64_t {0});
				select->ReplaceUsesWith(loaded);
			}
			if (apply) lowered++;
		}
		for (const auto& [slot, value]: hoisted[bi]) {
			sync(block->end(), slot, current(value));
		}
		for (const auto& [reg, incoming]: outgoing[bi]) {
			sync(block->end(), reg, incoming.Resolve());
		}
	};

	std::vector<uint8_t> exit_has(listed_count, 0u);
	std::vector<uint8_t> exit_present(static_cast<size_t>(listed_count) * spare, 0u);
	std::vector<Value>   exit_values(static_cast<size_t>(listed_count) * spare);

	const auto known_on_entry = [&](uint32_t bi, Slots& out) {
		out.Clear();
		if (has_unlisted_pred[bi] == 0u) {
			bool first = true;
			for (const auto pid: listed_preds[bi]) {
				if (exit_has[pid] == 0u) continue;
				const size_t base_off = static_cast<size_t>(pid) * spare;
				if (first) {
					std::copy_n(exit_present.data() + base_off, spare, out.present.data());
					std::copy_n(exit_values.data() + base_off, spare, out.values.data());
					first = false;
					continue;
				}
				for (uint32_t s = 0; s < spare; s++) {
					if (out.present[s] != 0u &&
					    (exit_present[base_off + s] == 0u || !(exit_values[base_off + s] == out.values[s]))) {
						out.present[s] = 0u;
					}
				}
			}
		}
		for (const auto& [slot, value]: entry[bi]) {
			out.Set(slot, value);
		}
	};

	Slots scratch_slots;
	scratch_slots.Init(spare);

	std::vector<Touched> touched(listed_count);
	for (uint32_t bi = 0; bi < listed_count; bi++) {
		scratch_slots.Clear();
		walk(bi, scratch_slots, false, &touched[bi]);
	}

	const auto dominators = FindDominators(program, block_index);
	const auto loops      = FindLoops(dominators, block_index);
	if (!loops.empty()) {
		std::vector<uint8_t> slot_state(spare, 0u);
		std::vector<Value>   slot_value(spare);
		for (const auto& loop: loops) {
			if (!block_index.IsListedId(loop.preheader_id)) continue;
			std::fill(slot_state.begin(), slot_state.end(), uint8_t {0});
			for (const auto bid: loop.block_ids) {
				if (bid >= listed_count) continue;
				for (const auto& [slot, value]: touched[bid]) {
					if (slot_state[slot] == 0u) {
						if (value) {
							slot_state[slot] = 1u;
							slot_value[slot] = *value;
						} else {
							slot_state[slot] = 2u;
						}
					} else if (slot_state[slot] == 1u && (!value || !(slot_value[slot] == *value))) {
						slot_state[slot] = 2u;
					}
				}
				for (const auto& item: entry[bid]) {
					slot_state[item.first] = 2u;
				}
			}
			for (uint32_t slot = 0; slot < spare; slot++) {
				if (slot_state[slot] != 1u) continue;
				const auto* inst = slot_value[slot].TryInstruction();
				if (inst != nullptr) {
					const auto parent_id = block_index.Find(inst->Parent());
					if (!dominators.Dominates(parent_id, loop.preheader_id)) continue;
				}
				hoisted[loop.preheader_id].emplace_back(slot, slot_value[slot]);
			}
		}
	}

	for (bool changed = true; changed;) {
		changed = false;
		for (uint32_t bi = 0; bi < listed_count; bi++) {
			known_on_entry(bi, scratch_slots);
			walk(bi, scratch_slots, false, nullptr);
			const size_t base_off = static_cast<size_t>(bi) * spare;
			bool         same     = exit_has[bi] != 0u;
			if (same) {
				for (uint32_t s = 0; s < spare; s++) {
					if (exit_present[base_off + s] != scratch_slots.present[s] ||
					    (scratch_slots.present[s] != 0u && !(exit_values[base_off + s] == scratch_slots.values[s]))) {
						same = false;
						break;
					}
				}
			}
			if (same) continue;
			exit_has[bi] = 1u;
			std::copy_n(scratch_slots.present.data(), spare, exit_present.data() + base_off);
			std::copy_n(scratch_slots.values.data(), spare, exit_values.data() + base_off);
			changed = true;
		}
	}

	size_t approx_sites = 0;
	for (uint32_t bi = 0; bi < listed_count; bi++) approx_sites += block_sites[bi].size();
	if (approx_sites != 0) {
		replaced.reserve(approx_sites * 2u + 8u);
		lowered_as.reserve(approx_sites * 2u + 8u);
	}
	for (uint32_t bi = 0; bi < listed_count; bi++) {
		known_on_entry(bi, scratch_slots);
		walk(bi, scratch_slots, true, nullptr);
	}
	program.relative_vgpr_dwords = spare + 1u;
	return lowered;
}

}
