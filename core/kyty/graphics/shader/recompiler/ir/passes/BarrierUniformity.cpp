#include "graphics/shader/recompiler/ir/passes/BarrierUniformity.h"

#include "common/hackNotice.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

constexpr size_t NoBlock = std::numeric_limits<size_t>::max();

void Include(uint64_t* bits, size_t index) {
	bits[index / 64u] |= uint64_t {1} << (index % 64u);
}

size_t ImmediatePostdominator(const std::vector<uint64_t>& postdom,
                              const std::vector<uint32_t>& postdom_size, size_t count, size_t words,
                              size_t block) {
	const uint64_t* row   = postdom.data() + block * words;
	size_t          best  = NoBlock;
	uint32_t        depth = 0;
	for (size_t w = 0; w < words; w++) {
		uint64_t bits = row[w];
		if (w == block / 64u) bits &= ~(uint64_t {1} << (block % 64u));
		while (bits != 0u) {
			const size_t bit       = static_cast<size_t>(std::countr_zero(bits));
			const size_t candidate = w * 64u + bit;
			bits &= bits - 1u;
			if (candidate >= count) break;
			const uint32_t candidate_depth = postdom_size[candidate];
			if (candidate_depth > depth) {
				best  = candidate;
				depth = candidate_depth;
			}
		}
	}
	if (best == NoBlock) return NoBlock;
	const uint64_t* best_row = postdom.data() + best * words;
	const size_t    rem      = count % 64u;
	for (size_t w = 0; w < words; w++) {
		uint64_t diff = row[w] & ~best_row[w];
		if (w + 1u == words && rem != 0u) diff &= (uint64_t {1} << rem) - 1u;
		if (w == block / 64u) diff &= ~(uint64_t {1} << (block % 64u));
		if (w == best / 64u) diff &= ~(uint64_t {1} << (best % 64u));
		if (diff != 0u) return NoBlock;
	}
	return best;
}

struct BlockIndexMap {
	std::vector<std::pair<const Block*, size_t>> slots;
	size_t                                       mask = 0;

	static size_t HashPtr(const Block* ptr) {
		const uintptr_t x = reinterpret_cast<uintptr_t>(ptr);
		return static_cast<size_t>((x >> 4u) ^ (x >> 17u));
	}

	explicit BlockIndexMap(const BlockList& blocks) {
		size_t cap = 16;
		while (cap < blocks.size() * 2u) cap *= 2u;
		slots.assign(cap, {nullptr, NoBlock});
		mask = cap - 1u;
		for (size_t i = 0; i < blocks.size(); i++) {
			size_t pos = HashPtr(blocks[i]) & mask;
			while (slots[pos].first != nullptr) pos = (pos + 1u) & mask;
			slots[pos] = {blocks[i], i};
		}
	}

	size_t Find(const Block* ptr) const {
		size_t pos = HashPtr(ptr) & mask;
		while (slots[pos].first != nullptr) {
			if (slots[pos].first == ptr) return slots[pos].second;
			pos = (pos + 1u) & mask;
		}
		return NoBlock;
	}
};

}

void DiagnoseBarrierUniformity(const Decoder::Program& decoded, const CFG::Graph& cfg,
                               const Program& program, ShaderStageInputInfo input) {
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input);
	if (program.stage != ShaderType::TessellationControl && workgroup == nullptr) return;
	if (workgroup != nullptr) {
		uint32_t remaining = program.wave_size;
		bool     one_wave  = true;
		for (size_t axis = 0; axis < 3u; axis++) {
			const auto fallback  = axis < 2u ? 2u : 1u;
			const auto dimension = workgroup->threads_num[axis] != 0u ? workgroup->threads_num[axis] : fallback;
			if (dimension > remaining) {
				one_wave = false;
				break;
			}
			remaining /= dimension;
		}
		if (one_wave) return;
	}
	if (std::ranges::none_of(decoded.instructions, [](const Decoder::Instruction& inst) {
		return inst.opcode == Decoder::Opcode::S_BARRIER;
	})) return;

	const size_t block_count = program.blocks.size();
	if (block_count == 0) return;
	const size_t exit = block_count;

	std::vector<std::vector<uint32_t>>                       barrier_pcs(block_count);
	std::vector<std::pair<uint32_t, const CFG::BasicBlock*>> cfg_by_id;
	bool                                                     has_barrier = false;
	for (size_t index = 0; index < block_count; index++) {
		const auto* block = program.blocks[index];
		if (std::ranges::none_of(*block, [](const Inst& inst) {
			return inst.GetOpcode() == ValueOpcode::Barrier;
		})) continue;
		const CFG::BasicBlock* source = nullptr;
		if (index < cfg.blocks.size() && cfg.blocks[index].id == block->id) {
			source = &cfg.blocks[index];
		} else {
			if (cfg_by_id.empty() && !cfg.blocks.empty()) {
				cfg_by_id.reserve(cfg.blocks.size());
				for (const auto& cfg_block: cfg.blocks) {
					cfg_by_id.emplace_back(cfg_block.id, &cfg_block);
				}
				std::stable_sort(cfg_by_id.begin(), cfg_by_id.end(),
				                 [](const auto& a, const auto& b) { return a.first < b.first; });
			}
			const auto it = std::lower_bound(
			    cfg_by_id.begin(), cfg_by_id.end(), block->id,
			    [](const auto& entry, uint32_t id) { return entry.first < id; });
			if (it != cfg_by_id.end() && it->first == block->id) {
				source = it->second;
			}
		}
		if (source == nullptr) continue;
		for (size_t at = source->inst_begin; at < source->inst_end && at < decoded.instructions.size(); at++) {
			const auto& inst = decoded.instructions[at];
			if (inst.opcode == Decoder::Opcode::S_BARRIER) barrier_pcs[index].push_back(inst.pc);
		}
		has_barrier |= !barrier_pcs[index].empty();
	}
	if (!has_barrier) return;

	const BlockIndexMap              block_indices(program.blocks);
	std::vector<std::vector<size_t>> successors(block_count + 1u);
	std::vector<std::vector<size_t>> predecessors(block_count + 1u);
	for (size_t index = 0; index < block_count; index++) {
		for (const auto* successor: program.blocks[index]->ImmSuccessors()) {
			const auto found = block_indices.Find(successor);
			if (found != NoBlock) successors[index].push_back(found);
		}
		if (successors[index].empty()) successors[index].push_back(exit);
		for (const auto successor: successors[index]) predecessors[successor].push_back(index);
	}

	std::vector<uint8_t> reachable(block_count + 1u);
	std::vector<size_t>  work {0};
	while (!work.empty()) {
		const auto block = work.back();
		work.pop_back();
		if (reachable[block] != 0) continue;
		reachable[block] = 1;
		for (const auto successor: successors[block]) work.push_back(successor);
	}

	std::vector<uint8_t> possible(block_count);
	bool dispatcher = program.dispatcher_fallback;
	for (size_t index = 0; index < block_count; index++) {
		if (reachable[index] == 0) continue;
		const auto kind = program.blocks[index]->terminator.kind;
		if (kind == CFG::TerminatorKind::IndirectBranch || kind == CFG::TerminatorKind::Unsupported) dispatcher = true;
	}
	if (!dispatcher) {
		bool uncertain_branch = false;
		for (size_t index = 0; index < block_count; index++) {
			if (reachable[index] == 0 || program.blocks[index]->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
			    successors[index].size() < 2u) continue;
			const auto condition = program.blocks[index]->condition.Resolve();
			uncertain_branch |= !condition.IsImmediate() || condition.GetType() != Type::U1;
		}
		if (!uncertain_branch) return;
		if (block_count > 1024u) dispatcher = true;
	}
	if (dispatcher) {
		for (size_t index = 0; index < block_count; index++) possible[index] = reachable[index];
	} else {
		std::vector<uint8_t> can_exit(block_count + 1u);
		work = {exit};
		while (!work.empty()) {
			const auto block = work.back();
			work.pop_back();
			if (can_exit[block] != 0) continue;
			can_exit[block] = 1;
			for (const auto predecessor: predecessors[block]) work.push_back(predecessor);
		}
		std::vector<uint8_t> can_reach_nonexit(block_count + 1u);
		work.clear();
		for (size_t index = 0; index < block_count; index++) {
			if (can_exit[index] == 0) work.push_back(index);
		}
		while (!work.empty()) {
			const auto block = work.back();
			work.pop_back();
			if (can_reach_nonexit[block] != 0) continue;
			can_reach_nonexit[block] = 1;
			for (const auto predecessor: predecessors[block]) work.push_back(predecessor);
		}

		const size_t         words      = (block_count + 1u + 63u) / 64u;
		const uint64_t       last_mask  = UINT64_MAX >> (words * 64u - block_count - 1u);
		std::vector<uint64_t> postdom((block_count + 1u) * words, UINT64_MAX);
		for (size_t r = 0; r <= block_count; r++) {
			postdom[r * words + words - 1u] = last_mask;
		}
		uint64_t* exit_row = postdom.data() + exit * words;
		std::memset(exit_row, 0, words * sizeof(uint64_t));
		Include(exit_row, exit);
		std::vector<uint64_t> next(words);
		for (bool changed = true; changed;) {
			changed = false;
			for (size_t index = block_count; index-- > 0;) {
				if (can_exit[index] == 0) continue;
				const uint64_t* first_row = postdom.data() + successors[index].front() * words;
				std::memcpy(next.data(), first_row, words * sizeof(uint64_t));
				for (size_t successor = 1; successor < successors[index].size(); successor++) {
					const uint64_t* succ_row = postdom.data() + successors[index][successor] * words;
					for (size_t word = 0; word < words; word++) next[word] &= succ_row[word];
				}
				Include(next.data(), index);
				uint64_t* cur_row = postdom.data() + index * words;
				if (std::memcmp(next.data(), cur_row, words * sizeof(uint64_t)) == 0) continue;
				std::memcpy(cur_row, next.data(), words * sizeof(uint64_t));
				changed = true;
			}
		}

		std::vector<uint32_t> postdom_size(block_count + 1u, 0u);
		for (size_t r = 0; r < block_count + 1u; r++) {
			const uint64_t* r_row = postdom.data() + r * words;
			uint32_t        sz    = 0;
			for (size_t w = 0; w < words; w++) sz += static_cast<uint32_t>(std::popcount(r_row[w]));
			postdom_size[r] = sz;
		}

		std::vector<uint32_t> visited(block_count + 1u, 0u);
		uint32_t              visit_gen = 0u;
		for (size_t index = 0; index < block_count; index++) {
			if (reachable[index] == 0) continue;
			const auto* block = program.blocks[index];
			if (block->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
			    successors[index].size() < 2u) continue;
			const auto condition = block->condition.Resolve();
			if (condition.IsImmediate() && condition.GetType() == Type::U1) continue;
			const auto stop =
			    can_reach_nonexit[index] != 0
			        ? NoBlock
			        : ImmediatePostdominator(postdom, postdom_size, block_count + 1u, words, index);
			if (++visit_gen == 0u) {
				std::fill(visited.begin(), visited.end(), 0u);
				visit_gen = 1u;
			}
			work = successors[index];
			while (!work.empty()) {
				const auto at = work.back();
				work.pop_back();
				if (at == exit || at == stop || visited[at] == visit_gen) continue;
				visited[at]  = visit_gen;
				possible[at] = 1;
				for (const auto successor: successors[at]) work.push_back(successor);
			}
		}
	}

	std::vector<uint32_t> sorted;
	for (size_t index = 0; index < block_count; index++) {
		if (possible[index] == 0) continue;
		for (const auto pc: barrier_pcs[index]) sorted.push_back(pc);
	}
	std::ranges::sort(sorted);
	sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
	for (const auto pc: sorted) {
		Common::HackNotice::Report("possible divergent S_BARRIER", "IR::DiagnoseBarrierUniformity",
		                           program.shader_hash, pc);
	}
}

}
