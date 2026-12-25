#include "common/assert.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace CFG = Libs::Graphics::ShaderRecompiler::CFG;
namespace Decoder = Libs::Graphics::ShaderRecompiler::Decoder;

uint32_t Next(uint32_t& seed) {
	seed ^= seed << 13u;
	seed ^= seed >> 17u;
	seed ^= seed << 5u;
	return seed;
}

Decoder::Program MakeProgram(std::string_view shape, uint32_t count, uint32_t seed) {
	Decoder::Program program;
	program.instructions.resize(count);
	for (uint32_t i = 0; i < count; ++i) {
		auto& inst = program.instructions[i];
		inst.pc = i * 4u;
		inst.family = Decoder::Family::SOPP;
		inst.opcode = i + 1u == count ? Decoder::Opcode::S_ENDPGM : Decoder::Opcode::S_BRANCH;
		inst.branch_target = (i + 1u) * 4u;
		if (i + 1u == count) continue;
		if (shape == "diamonds" && i % 4u == 0u && i + 3u < count) {
			inst.opcode = Decoder::Opcode::S_CBRANCH_SCC0;
			inst.branch_target = (i + 2u) * 4u;
		} else if (shape == "diamonds" && i % 4u == 1u && i + 2u < count) {
			inst.branch_target = (i + 2u) * 4u;
		} else if (shape == "loops" && i % 16u == 14u) {
			inst.opcode = Decoder::Opcode::S_CBRANCH_SCC0;
			inst.branch_target = (i - 14u) * 4u;
		} else if (shape == "random") {
			inst.opcode = Decoder::Opcode::S_CBRANCH_SCC0;
			inst.branch_target = (Next(seed) % count) * 4u;
		} else if (shape == "unreachable" && i == 0u) {
			inst.branch_target = (count - 1u) * 4u;
		}
	}
	return program;
}

bool Check(const CFG::Graph& graph) {
	const auto count = graph.blocks.size();
	std::vector<uint8_t> reachable(count);
	std::vector<uint32_t> pending;
	const auto dump = CFG::GraphToString(graph);
	for (uint32_t removed = 0; removed < count; ++removed) {
		std::ranges::fill(reachable, 0u);
		pending.clear();
		if (graph.entry_block != removed) pending.push_back(graph.entry_block);
		while (!pending.empty()) {
			const auto id = pending.back();
			pending.pop_back();
			if (id == removed || reachable[id] != 0u) continue;
			reachable[id] = 1u;
			for (const auto next: graph.blocks[id].successors) pending.push_back(next);
		}
		for (uint32_t target = 0; target < count; ++target) {
			if (graph.Dominates(removed, target) != (reachable[target] == 0u)) {
				std::fprintf(stderr, "FAILED dominance removed=%u target=%u count=%zu\n", removed, target, count);
				return false;
			}
		}
	}
	for (uint32_t target = 0; target < count; ++target) {
		std::string expected = "  dominators=[";
		bool first = true;
		for (uint32_t dominator = 0; dominator < count; ++dominator) {
			if (!graph.Dominates(dominator, target)) continue;
			if (!first) expected += ",";
			expected += std::to_string(dominator);
			first = false;
		}
		expected += "]\n";
		const auto at = dump.find("block_" + std::to_string(target) + " pc=");
		const auto line = dump.find("  dominators=[", at);
		if (at == std::string::npos || line == std::string::npos || dump.compare(line, expected.size(), expected) != 0) {
			std::fprintf(stderr, "FAILED dominance dump target=%u\n", target);
			return false;
		}
	}
	return !graph.Dominates(UINT32_MAX, 0u) && !graph.Dominates(0u, UINT32_MAX);
}

uint64_t Hash(uint64_t hash, std::string_view text) {
	for (const unsigned char value: text) hash = (hash ^ value) * 1099511628211ull;
	return hash;
}

bool TestStructuredJumpTables() {
	CFG::Graph graph;
	graph.entry_block = 0u;
	graph.blocks.resize(4u);
	for (uint32_t i = 0u; i < 4u; ++i) {
		graph.blocks[i].id         = i;
		graph.blocks[i].start_pc   = i * 4u;
		graph.blocks[i].end_pc     = (i + 1u) * 4u;
		graph.blocks[i].inst_begin = i;
		graph.blocks[i].inst_end   = i + 1u;
	}
	graph.blocks[0].successors = {1u, 2u, 3u};
	auto& term                 = graph.blocks[0].terminator;
	term.kind                      = CFG::TerminatorKind::IndirectBranch;
	term.indirect_selector_code    = 2u;
	term.indirect_targets          = {1u, 2u, 3u};
	term.indirect_selector_values  = {0u, 4u, 8u, 12u};
	term.indirect_selector_targets = {1u, 2u, 1u, 3u};
	for (uint32_t i = 1u; i < 4u; ++i) {
		graph.blocks[i].predecessors    = {0u};
		graph.blocks[i].dominators      = {0u, i};
		graph.blocks[i].terminator.kind = CFG::TerminatorKind::Return;
	}
	graph.blocks[0].dominators = {0u};

	if (!CFG::HasJumpTable(graph)) return false;
	const auto structured = CFG::Structurize(graph);
	if (structured.unsupported || structured.irreducible) return false;
	if (!Check(structured)) return false;
	const auto dump = CFG::GraphToString(structured);
	if (dump.find("selector=2 values=[0,8]") == std::string::npos ||
	    dump.find("selector=2 values=[4]") == std::string::npos ||
	    dump.find("selector=2 values=[12]") == std::string::npos) {
		return false;
	}
	if (std::ranges::any_of(structured.blocks, [](const CFG::BasicBlock& b) {
		    return b.terminator.kind == CFG::TerminatorKind::IndirectBranch;
	    })) {
		return false;
	}

	auto repeated = graph;
	repeated.blocks[0].terminator.indirect_selector_values = {0u, 4u, 4u, 12u};
	if (!CFG::Structurize(repeated).unsupported) return false;

	auto forced = graph;
	CFG::ForceJumpTableDispatcher(forced, "disabled");
	if (!forced.irreducible || forced.failure_block != 0u || !CFG::Structurize(forced).unsupported) {
		return false;
	}
	return true;
}

bool Test() {
	if (!TestStructuredJumpTables()) return false;
	CFG::Graph empty;
	if (empty.Dominates(0u, 0u) || !Check(empty)) return false;
	bool rejected_empty = false;
	try {
		static_cast<void>(CFG::BuildGraph({}));
	} catch (const Common::SoftExitError&) {
		rejected_empty = true;
	}
	if (!rejected_empty) return false;
	uint64_t digest = 14695981039346656037ull;
	for (const auto shape: {"chain", "diamonds", "loops", "random", "unreachable"}) {
		for (uint32_t seed = 1u; seed <= 64u; ++seed) {
			const auto program = MakeProgram(shape, 1u + seed, seed);
			const auto graph = CFG::BuildGraph(program);
			if (!Check(graph)) return false;
			digest = Hash(digest, CFG::GraphToString(graph));
			const auto structured = CFG::Structurize(graph);
			if (!structured.unsupported && !Check(structured)) return false;
			digest = Hash(digest, CFG::GraphToString(structured));
			auto copy = graph;
			std::ranges::reverse(copy.blocks);
			for (uint32_t id = 0; id < graph.blocks.size(); ++id)
				for (uint32_t target = 0; target < graph.blocks.size(); ++target)
					if (graph.Dominates(id, target) != copy.Dominates(id, target)) return false;
		}
	}
	for (const auto shape: {"chain", "diamonds", "loops"}) {
		const auto graph = CFG::BuildGraph(MakeProgram(shape, 1024u, 707u));
		if (!Check(graph)) return false;
		digest = Hash(digest, CFG::GraphToString(graph));
	}
	auto large = MakeProgram("chain", 65536u, 707u);
	for (auto& inst: large.instructions)
		if (inst.opcode == Decoder::Opcode::S_BRANCH) inst.opcode = Decoder::Opcode::S_NOP;
	const auto one_block = CFG::BuildGraph(large);
	if (one_block.blocks.size() != 1u || one_block.blocks.front().inst_end != 65536u || !Check(one_block)) return false;
	bool parallel_ok[4] {};
	{
		std::jthread workers[4];
		for (uint32_t i = 0u; i < 4u; ++i) workers[i] = std::jthread([&, i] {
			const auto graph = CFG::BuildGraph(MakeProgram("random", 128u, 707u + i));
			parallel_ok[i] = Check(graph);
		});
	}
	if (!std::ranges::all_of(parallel_ok, [](bool value) { return value; })) return false;
	std::printf("kyty_shim_cfg_dominance: ok digest=%016llx\n", static_cast<unsigned long long>(digest));
	return true;
}

int Bench(std::string_view shape, uint32_t count, double seconds) {
	if (count == 0u || count > 32768u || !std::isfinite(seconds) || seconds < 1.0 || seconds > 25.0 ||
	    (shape != "chain" && shape != "diamonds" && shape != "loops" && shape != "random")) return 2;
	const auto program = MakeProgram(shape, count, 707u);
	uint64_t iterations = 0;
	uint64_t checksum = 0;
	const auto begin = std::chrono::steady_clock::now();
	double elapsed;
	do {
		{
			const auto graph = CFG::BuildGraph(program);
			checksum += graph.blocks.size() + graph.back_edges.size() + graph.Dominates(0u, graph.blocks.back().id);
		}
		++iterations;
		elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
	} while (elapsed < seconds);
	std::printf("shape=%.*s count=%u seed=707 iterations=%llu elapsed_s=%.9f ns_per_op=%.3f checksum=%llu\n",
	            static_cast<int>(shape.size()), shape.data(), count,
	            static_cast<unsigned long long>(iterations), elapsed, elapsed * 1.0e9 / iterations,
	            static_cast<unsigned long long>(checksum));
	return 0;
}

}

int main(int argc, char** argv) {
	Common::SoftExitScope soft_exit;
	try {
		if (argc == 5 && std::string_view(argv[1]) == "--bench") {
			const auto count = std::stoull(argv[3]);
			if (count > 32768u) return 2;
			return Bench(argv[2], static_cast<uint32_t>(count), std::stod(argv[4]));
		}
		if (argc != 1) return 2;
		return Test() ? 0 : 1;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s\n", error.what());
		return 1;
	}
}
