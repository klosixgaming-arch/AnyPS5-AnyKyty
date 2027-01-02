#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ShaderCalls.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/WholeHull.h"

#include "common/assert.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvWaveSplit.h"
#include "graphics/shader/recompiler/ir/passes/TableMode.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"
#include "graphics/shader/recompiler/ir/RayQuery.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/BarrierUniformity.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/LoopGuard.h"
#include "graphics/shader/recompiler/ir/passes/RayQueryOracle.h"
#include "graphics/shader/recompiler/ir/passes/RayQueryResults.h"
#include "graphics/shader/recompiler/ir/passes/RayQueryTraversal.h"
#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"
#include "graphics/shader/recompiler/ir/passes/RelativeVgprLowering.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/recompiler/ir/passes/SelectForwarding.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"
#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <fmt/format.h>
#include <map>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler {

namespace {

constexpr uint32_t EmptyWalkIterations       = 4096;
constexpr uint32_t EmptyWalkNativeIterations = 65536;
constexpr uint32_t ComputeLoopIterations     = 1u << 20u;

void ApplyReadOnlyGlcLoads(IR::Program& program) {
	if (program.has_address_writes || program.scalar_cache_invalidates || program.dispatcher_fallback ||
	    program.info.uses_gds || IR::HasShaderMemoryWrites(program)) {
		return;
	}
	bool has_coherent = false;
	for (const auto& mem: program.memory_info) {
		if (mem.kind == IR::ResourceKind::Gds) {
			return;
		}
		if (mem.coherent) {
			has_coherent = true;
		}
	}
	if (!has_coherent) return;
	for (const auto& buf: program.info.buffers) {
		if (buf.written || buf.atomic) return;
	}
	for (const auto& img: program.info.images) {
		if (img.written || img.atomic) return;
	}
	for (const auto& ssb: program.info.self_sized_buffers) {
		if (ssb.written) return;
	}
	const size_t block_count = program.blocks.size();
	std::unordered_map<const IR::Block*, uint32_t> block_index;
	block_index.reserve(block_count);
	for (size_t i = 0; i < block_count; ++i) {
		if (program.blocks[i] != nullptr) {
			block_index.emplace(program.blocks[i], static_cast<uint32_t>(i));
		}
	}
	for (const auto* block: program.blocks) {
		if (block == nullptr) continue;
		for (const auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == IR::ValueOpcode::DataCacheInvalidate || op == IR::ValueOpcode::StoreCompletion) {
				return;
			}
		}
	}
	std::vector<uint32_t> disc(block_count, 0u);
	std::vector<uint32_t> low(block_count, 0u);
	std::vector<uint8_t>  on_stack(block_count, 0u);
	std::vector<uint8_t>  in_cycle(block_count, 0u);
	std::vector<uint32_t> tarjan_stack;
	tarjan_stack.reserve(block_count);
	struct Frame {
		uint32_t block = 0;
		size_t   next  = 0;
	};
	std::vector<Frame> dfs;
	uint32_t           timer = 0u;
	for (uint32_t root = 0; root < block_count; ++root) {
		if (program.blocks[root] == nullptr || disc[root] != 0u) continue;
		disc[root] = low[root] = ++timer;
		on_stack[root]         = 1u;
		tarjan_stack.push_back(root);
		dfs.push_back({root, 0u});
		while (!dfs.empty()) {
			auto&       frame = dfs.back();
			const auto  u     = frame.block;
			const auto  succs = program.blocks[u]->ImmSuccessors();
			if (frame.next < succs.size()) {
				const auto* succ_ptr = succs[frame.next++];
				const auto  found    = block_index.find(succ_ptr);
				if (found == block_index.end()) continue;
				const uint32_t v = found->second;
				if (v == u) {
					in_cycle[u] = 1u;
				}
				if (disc[v] == 0u) {
					disc[v] = low[v] = ++timer;
					on_stack[v]      = 1u;
					tarjan_stack.push_back(v);
					dfs.push_back({v, 0u});
				} else if (on_stack[v] != 0u) {
					low[u] = std::min(low[u], disc[v]);
				}
			} else {
				dfs.pop_back();
				if (low[u] == disc[u]) {
					size_t begin = tarjan_stack.size();
					while (begin > 0u) {
						--begin;
						const uint32_t w = tarjan_stack[begin];
						on_stack[w]      = 0u;
						if (w == u) break;
					}
					if (tarjan_stack.size() - begin > 1u) {
						for (size_t k = begin; k < tarjan_stack.size(); ++k) {
							in_cycle[tarjan_stack[k]] = 1u;
						}
					}
					tarjan_stack.resize(begin);
				}
				if (!dfs.empty()) {
					const uint32_t parent = dfs.back().block;
					low[parent]           = std::min(low[parent], low[u]);
				}
			}
		}
	}
	std::vector<uint8_t> keep_coherent(program.memory_info.size(), 0u);
	std::vector<uint8_t> seen_readonly(program.memory_info.size(), 0u);
	for (size_t i = 0; i < block_count; ++i) {
		const auto* block = program.blocks[i];
		if (block == nullptr) continue;
		const bool cyclic = in_cycle[i] != 0u;
		for (const auto& inst: *block) {
			const auto op     = inst.GetOpcode();
			const auto buf    = IR::BufferAccessOf(op);
			const auto addr   = IR::AddressOpcodeInfoOf(op).access;
			const auto img    = IR::ImageOpcodeInfoOf(op).access;
			if (buf == IR::BufferAccess::None && addr == IR::AddressAccess::None && img == IR::ImageAccess::None) {
				continue;
			}
			const uint32_t idx = inst.Flags<IR::MemoryFlags>().index;
			if (idx >= program.memory_info.size()) continue;
			const bool is_read =
			    (buf == IR::BufferAccess::Read || addr == IR::AddressAccess::Read) && img == IR::ImageAccess::None;
			if (cyclic || !is_read) {
				keep_coherent[idx] = 1u;
			} else {
				seen_readonly[idx] = 1u;
			}
		}
	}
	for (size_t idx = 0; idx < program.memory_info.size(); ++idx) {
		if (seen_readonly[idx] != 0u && keep_coherent[idx] == 0u) {
			program.memory_info[idx].coherent = false;
		}
	}
}

std::string MakeIrDump(std::string_view cfg, const IR::Program& ir) {
	std::string dump = "CFG:\n";
	dump += cfg;
	dump += "\nIR:\n";
	dump += fmt::format("mode={} scratch_dwords={}\n",
	                    ir.dispatcher_fallback ? "dispatcher" : "structured", ir.scratch_dwords);
	dump += IR::ProgramToString(ir);
	return dump;
}

void LogJumpTables(const CompileOptions& options, const Decoder::Program& decoded,
                   const CFG::Graph& native, const char* mode) {
	if (!CFG::HasJumpTable(native)) return;
	const bool linked_calls = std::ranges::any_of(decoded.instructions, [](const auto& inst) {
		return inst.opcode == Decoder::Opcode::S_SWAPPC_B64 && inst.branch_target != UINT32_MAX;
	});
	for (const auto& block: native.blocks) {
		const auto& term = block.terminator;
		if (term.kind != CFG::TerminatorKind::IndirectBranch) continue;
		const bool has_jump = block.inst_begin < block.inst_end &&
		                      block.inst_end <= decoded.instructions.size();
		const auto jump_pc  = has_jump ? decoded.instructions[block.inst_end - 1u].pc : UINT32_MAX;
		LOGF("ShaderRecompiler %s jump table: hash=0x%016" PRIx64 " mode=%s block=%" PRIu32
		     " pc=0x%08" PRIx32 " targets=%" PRIu64 " cases=%" PRIu64 " linked_calls=%u\n",
		     StageName(options.stage), options.shader_hash, mode, block.id, jump_pc,
		     static_cast<uint64_t>(term.indirect_targets.size()),
		     static_cast<uint64_t>(term.indirect_selector_values.size()), linked_calls ? 1u : 0u);
	}
}

void LogDispatcherFallback(const CompileOptions& options, const CFG::Graph& cfg, const char* phase) {
	const auto* block        = cfg.FindBlock(cfg.failure_block);
	const auto  start        = block != nullptr ? block->start_pc : UINT32_MAX;
	const auto  end          = block != nullptr ? block->end_pc : UINT32_MAX;
	const auto  predecessors = block != nullptr ? block->predecessors.size() : 0u;
	const auto  successors   = block != nullptr ? block->successors.size() : 0u;
	LOGF("ShaderRecompiler %s CFG dispatcher fallback: hash=0x%016" PRIx64
	     " phase=%s failure=%s block=%" PRIu32 " pc=0x%08" PRIx32 "..0x%08" PRIx32 " preds=%" PRIu64
	     " succs=%" PRIu64 " blocks=%" PRIu64 " loops=%" PRIu64 " back_edges=%" PRIu64
	     " reason=%s\n",
	     StageName(options.stage), options.shader_hash, phase,
	     CFG::FailureKindToString(cfg.failure_kind).c_str(), cfg.failure_block, start, end,
	     static_cast<uint64_t>(predecessors), static_cast<uint64_t>(successors),
	     static_cast<uint64_t>(cfg.blocks.size()), static_cast<uint64_t>(cfg.natural_loops.size()),
	     static_cast<uint64_t>(cfg.back_edges.size()), cfg.unsupported_reason.c_str());
}

Decoder::Program DecodeFusedProgram(std::span<const uint32_t> front, std::span<const uint32_t> back,
                                    std::vector<uint32_t>& joined_code) {
	EXIT_IF(back.empty());
	auto       result      = Decoder::DecodeFrontProgram(front);
	const auto front_words = static_cast<uint32_t>(result.code.size());
	joined_code.assign(result.code.begin(), result.code.end());
	joined_code.insert(joined_code.end(), back.begin(), back.end());
	joined_code[front_words - 1u] = 0xbf820000u;
	result.instructions.back()    = {};
	Decoder::DecodeInstruction(joined_code, front_words - 1u, result.instructions.back());
	Decoder::Program back_program;
	Decoder::DecodeProgram(back, back_program);
	result.has_swap_pc |= back_program.has_swap_pc;
	const auto back_pc = front_words * sizeof(uint32_t);
	for (auto& inst: back_program.instructions) {
		EXIT_NOT_IMPLEMENTED(inst.opcode == Decoder::Opcode::S_GETPC_B64);
		inst.pc += back_pc;
		inst.branch_target += back_pc;
		result.instructions.push_back(std::move(inst));
	}
	result.code = joined_code;
	return result;
}

}

namespace {

bool DispatchBoundOnly(IR::Value value, std::vector<const IR::Inst*>& visiting) {
	value = value.Resolve();
	if (value == IR::Value(true) || IR::IsDispatchBoundTest(value)) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || visiting.size() > 32u) return false;
	const auto op = inst->GetOpcode();
	if (op != IR::ValueOpcode::LogicalAnd && (op != IR::ValueOpcode::Phi || inst->GetType() != IR::Type::U1)) return false;
	if (std::ranges::find(visiting, inst) != visiting.end()) return true;
	visiting.push_back(inst);
	bool bound = true;
	for (size_t index = 0; bound && index < inst->NumArgs(); ++index) bound = DispatchBoundOnly(inst->Arg(index), visiting);
	visiting.pop_back();
	return bound;
}

struct DispatchBoundStripResult {
	IR::Value value;
	bool      changed = false;
};

struct LogicalAndLocation {
	IR::Block*          block {};
	IR::Block::iterator it {};
};

DispatchBoundStripResult StripDispatchBound(
    IR::Value value, std::unordered_map<const IR::Inst*, DispatchBoundStripResult>& cache,
    const std::unordered_map<const IR::Inst*, LogicalAndLocation>& locations, uint32_t depth = 0) {
	value = value.Resolve();
	if (value == IR::Value(true)) return {IR::Value(true), false};
	std::vector<const IR::Inst*> visiting;
	if (DispatchBoundOnly(value, visiting)) return {IR::Value(true), true};
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || inst->GetOpcode() != IR::ValueOpcode::LogicalAnd || depth >= 64u) {
		return {value, false};
	}
	if (const auto found = cache.find(inst); found != cache.end()) {
		return found->second;
	}
	const auto lhs = StripDispatchBound(inst->Arg(0), cache, locations, depth + 1u);
	const auto rhs = StripDispatchBound(inst->Arg(1), cache, locations, depth + 1u);
	DispatchBoundStripResult result {value, false};
	if (lhs.changed || rhs.changed) {
		const auto subsumes = [](IR::Value container, IR::Value needle) {
			const auto* c = container.Resolve().TryInstruction();
			return c != nullptr && c->GetOpcode() == IR::ValueOpcode::LogicalAnd &&
			       (c->Arg(0).Resolve() == needle || c->Arg(1).Resolve() == needle);
		};
		if (lhs.value == IR::Value(true) || lhs.value == rhs.value || subsumes(rhs.value, lhs.value)) {
			result = {rhs.value, true};
		} else if (rhs.value == IR::Value(true) || subsumes(lhs.value, rhs.value)) {
			result = {lhs.value, true};
		} else if (const auto loc = locations.find(inst); loc != locations.end()) {
			auto& inserted = *loc->second.block->PrependNewInst(
			    loc->second.it, IR::ValueOpcode::LogicalAnd, {lhs.value, rhs.value});
			result = {IR::Value(&inserted), true};
		}
	}
	cache.emplace(inst, result);
	return result;
}

bool SelectInsideDispatchBound(IR::Program& program) {
	if (program.stage != ShaderType::Compute) return false;
	bool                                                           changed            = false;
	bool                                                           indexed_and_insts  = false;
	std::unordered_map<const IR::Inst*, LogicalAndLocation>        locations;
	std::unordered_map<const IR::Inst*, DispatchBoundStripResult>  cache;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			constexpr uint64_t RelativeWrite = IR::RelativeVgprMark | IR::RelativeVgprWrite;
			const auto         flags         = it->Flags<uint64_t>();
			if (it->GetOpcode() != IR::ValueOpcode::SelectU32 ||
			    (flags != IR::ExecMaskedWrite && (flags & RelativeWrite) != RelativeWrite))
				continue;
			if (!indexed_and_insts) {
				indexed_and_insts = true;
				for (auto* scan_block: program.blocks) {
					for (auto scan_it = scan_block->begin(); scan_it != scan_block->end(); ++scan_it) {
						if (scan_it->GetOpcode() == IR::ValueOpcode::LogicalAnd) {
							locations.emplace(&*scan_it, LogicalAndLocation {scan_block, scan_it});
						}
					}
				}
			}
			const auto stripped = StripDispatchBound(it->Arg(0), cache, locations);
			if (!stripped.changed) continue;
			it->SetArg(0, stripped.value);
			changed = true;
		}
	}
	return changed;
}

std::mutex                                  g_ray_tracing_programs_mutex;
std::array<std::unordered_set<uint64_t>, static_cast<size_t>(RayTracingProgramKind::Count)> g_ray_tracing_programs;
RayTracingPrograms                          g_ray_tracing_counts;

}

bool MarkedProgram(uint64_t shader_hash) {
	static const std::unordered_set<uint64_t> marked = [] {
		std::unordered_set<uint64_t> hashes;
		const char* value = std::getenv("KYTY_MARK_PROGRAMS");
		if (value == nullptr) return hashes;
		std::string_view rest(value);
		while (!rest.empty()) {
			const auto end  = rest.find_first_of(", ;");
			auto       word = rest.substr(0, end);
			rest            = end == std::string_view::npos ? std::string_view {} : rest.substr(end + 1);
			if (word.starts_with("0x") || word.starts_with("0X")) word.remove_prefix(2);
			uint64_t hash = 0;
			const auto [last, error] = std::from_chars(word.data(), word.data() + word.size(), hash, 16);
			if (!word.empty() && error == std::errc {} && last == word.data() + word.size() && hash != 0) {
				hashes.insert(hash);
			}
		}
		if (!hashes.empty()) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-mark] {} programs write a magenta and green checkerboard instead of their colour outputs "
			    "and image stores (KYTY_MARK_PROGRAMS); their modules are neither read from nor written to the "
			    "shader store\n",
			    hashes.size()));
		}
		return hashes;
	}();
	return !marked.empty() && marked.contains(shader_hash);
}

bool NoteRayTracingProgram(RayTracingProgramKind kind, uint64_t shader_hash) {
	const std::lock_guard lock(g_ray_tracing_programs_mutex);
	if (!g_ray_tracing_programs[static_cast<size_t>(kind)].insert(shader_hash).second) {
		return false;
	}
	switch (kind) {
		case RayTracingProgramKind::Native: g_ray_tracing_counts.native++; break;
		case RayTracingProgramKind::Empty:
			g_ray_tracing_counts.empty++;
			g_ray_tracing_counts.last_empty = shader_hash;
			break;
		case RayTracingProgramKind::AlwaysGuest:
			g_ray_tracing_counts.always_guest++;
			g_ray_tracing_counts.last_always_guest = shader_hash;
			break;
		case RayTracingProgramKind::PixelGuest:
			g_ray_tracing_counts.pixel_guest++;
			g_ray_tracing_counts.last_pixel_guest = shader_hash;
			break;
		case RayTracingProgramKind::Count: break;
	}
	return true;
}

RayTracingPrograms GetRayTracingPrograms() {
	const std::lock_guard lock(g_ray_tracing_programs_mutex);
	return g_ray_tracing_counts;
}

ShaderSource PrepareShaderSource(std::span<const uint32_t> code, const CompileOptions& options) {
	EXIT_IF(code.empty());
	ShaderSource source;
#if defined(ANYPS5_KYTY)
	static constexpr std::array<uint32_t, 1> EndProgram {0xbf810000u};
	const bool merged_hull =
	    (options.stage == ShaderType::Local || options.stage == ShaderType::TessellationControl) &&
	    options.input_info.vertex != nullptr && options.input_info.vertex->tess.merged_hull == 1u;
	if (merged_hull && options.stage == ShaderType::Local) {
		Decoder::DecodeProgram(EndProgram, source.decoded);
	} else if (merged_hull) {
		Decoder::DecodeProgram(code, source.decoded);
		if (source.decoded.has_swap_pc) {
			EXIT("a merged hull program that calls a subroutine is unsupported\n");
		}
	} else
#endif
	if (!options.back_code.empty()) {
		source.decoded = DecodeFusedProgram(code, options.back_code, source.code);
#if defined(ANYPS5_KYTY)
	} else if ((options.stage == ShaderType::Local || options.stage == ShaderType::TessellationControl) &&
	           options.input_info.vertex != nullptr &&
	           options.input_info.vertex->tess.merged_hull == 2u) {
		const bool same = options.input_info.vertex->tess.input_control_points ==
		                  options.input_info.vertex->tess.output_control_points;
		source.decoded = DecodeHullPart(code, options.stage, options.wave_size, same);
#endif
	} else if (options.stage == ShaderType::Local) {
		source.decoded = Decoder::DecodeFrontProgram(code);
		auto& handoff = source.decoded.instructions.back();
		handoff.opcode = Decoder::Opcode::S_ENDPGM;
		handoff.src_count = 0;
	} else {
		Decoder::DecodeProgram(code, source.decoded);
	}
	if (source.decoded.has_swap_pc) {
		PrepareCallTargets(source, options);
		source.code.assign(code.begin(), code.end());
		source.decoded.code = source.code;
	}
	if (options.stage == ShaderType::Compute) {
		(void)Decoder::DeriveRecordReach(source.decoded, options.wave_size, source.decoded.record_reach);
	}
	return source;
}

TranslateResult TranslateProgram(std::span<const uint32_t> code, const CompileOptions& options) {
	auto source = PrepareShaderSource(code, options);
	return TranslateProgram(source.decoded, options);
}

static bool ListedInSkipShaders(uint64_t hash) {
	static const std::vector<uint64_t> listed = [] {
		std::vector<uint64_t> hashes;
		const char* value = std::getenv("KYTY_SKIP_SHADERS");
		std::string_view text = value != nullptr ? value : "";
		while (!text.empty()) {
			const auto comma = text.find(',');
			auto item = text.substr(0, comma);
			text = comma == std::string_view::npos ? std::string_view {} : text.substr(comma + 1);
			if (item.starts_with("0x") || item.starts_with("0X")) {
				item.remove_prefix(2);
			}
			uint64_t hash = 0;
			const auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), hash, 16);
			if (item.empty() || error != std::errc() || end != item.data() + item.size()) {
				std::fprintf(stderr, "KYTY_SKIP_SHADERS: '%.*s' is not a hexadecimal shader hash; ignored\n",
				             static_cast<int>(item.size()), item.data());
				continue;
			}
			hashes.push_back(hash);
		}
		return hashes;
	}();
	return std::find(listed.begin(), listed.end(), hash) != listed.end();
}

TranslateResult TranslateProgram(const Decoder::Program& decoded, const CompileOptions& options) {
	EXIT_IF(decoded.instructions.empty());
	if (ListedInSkipShaders(options.shader_hash)) {
		EXIT("shader 0x%016" PRIx64 " is listed in KYTY_SKIP_SHADERS\n", options.shader_hash);
	}
	if (decoded.has_swap_pc) {
		for (const auto& inst: decoded.instructions) {
			if (inst.opcode == Decoder::Opcode::S_SWAPPC_B64 && inst.branch_target == UINT32_MAX)
				EXIT("shader call at pc 0x%08x must be linked before translation", inst.pc);
		}
	}

	for (const auto& inst: decoded.instructions) {
		const auto mode_bits = Decoder::FloatModeBitsWritten(inst);
		if (mode_bits == 0u) continue;
		Common::HackNotice::Report("S_SETREG_B32 float MODE write ignored", "ShaderRecompiler::TranslateProgram",
		                           options.shader_hash, inst.pc,
		                           fmt::format("round=0x{:x} denorm=0x{:x}", mode_bits & 0xfu, (mode_bits >> 4u) & 0xfu));
	}

	const auto* stage        = StageName(options.stage);
	const auto compile_begin = std::chrono::steady_clock::now();
	const auto phase_ms = [&compile_begin]() {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
		    std::chrono::steady_clock::now() - compile_begin).count());
	};

	std::string decoded_dump;
	if (options.dump_ir) {
		decoded_dump = Decoder::ProgramToString(decoded);
		LOGF("ShaderRecompiler %s decoded RDNA2:\n%s", stage, decoded_dump.c_str());
	}

	LOGF("ShaderRecompiler %s phase begin: hash=0x%016" PRIx64 " CFG BuildGraph\n", stage,
	     options.shader_hash);
	auto native_cfg = CFG::BuildGraph(decoded);
	CFG::Graph structured_cfg;
	auto* selected_cfg = &native_cfg;
	LOGF("ShaderRecompiler %s phase end: hash=0x%016" PRIx64 " CFG BuildGraph blocks=%" PRIu64
	     " loops=%" PRIu64 " back_edges=%" PRIu64 " elapsed_ms=%" PRIu64 "\n",
	     stage, options.shader_hash,
	     static_cast<uint64_t>(native_cfg.blocks.size()),
	     static_cast<uint64_t>(native_cfg.natural_loops.size()),
	     static_cast<uint64_t>(native_cfg.back_edges.size()), phase_ms());
	if (!options.structured_jump_tables && CFG::HasJumpTable(native_cfg) && !native_cfg.irreducible) {
		CFG::ForceJumpTableDispatcher(native_cfg, "structured jump tables are not enabled");
	}
	if (native_cfg.irreducible) {
		LogDispatcherFallback(options, native_cfg, "build");
		LogJumpTables(options, decoded, native_cfg, "dispatcher");
	} else {
		LOGF("ShaderRecompiler %s phase begin: hash=0x%016" PRIx64 " CFG Structurize\n", stage,
		     options.shader_hash);
		structured_cfg = CFG::Structurize(native_cfg);
		if (structured_cfg.unsupported) {
			native_cfg.unsupported = true;
			native_cfg.failure_kind = structured_cfg.failure_kind;
			native_cfg.failure_block = structured_cfg.failure_block;
			native_cfg.unsupported_reason = structured_cfg.unsupported_reason;
			native_cfg.irreducible |= CFG::HasJumpTable(native_cfg);
			LogDispatcherFallback(options, native_cfg, "structurize");
			LogJumpTables(options, decoded, native_cfg, "dispatcher");
		} else {
			selected_cfg = &structured_cfg;
			LOGF("ShaderRecompiler %s structured CFG success: blocks=%" PRIu64 "\n", stage,
			     static_cast<uint64_t>(selected_cfg->blocks.size()));
			LogJumpTables(options, decoded, native_cfg, "structured");
		}
		LOGF("ShaderRecompiler %s phase end: hash=0x%016" PRIx64 " CFG Structurize blocks=%" PRIu64
		     " loops=%" PRIu64 " elapsed_ms=%" PRIu64 "\n",
		     stage, options.shader_hash,
		     static_cast<uint64_t>(selected_cfg->blocks.size()),
		     static_cast<uint64_t>(selected_cfg->natural_loops.size()), phase_ms());
	}

	const auto& cfg = *selected_cfg;
	Frontend::TranslateOptions translate_options {
	    .stage            = options.stage,
	    .wave_size        = options.wave_size,
	    .shader_hash      = options.shader_hash,
	    .user_data_base   = options.user_data_base,
	    .user_data_count  = static_cast<uint32_t>(options.user_data.size()),
	    .input_info       = options.input_info,
	};
	LOGF("ShaderRecompiler %s phase begin: hash=0x%016" PRIx64 " IR TranslateProgram\n", stage,
	     options.shader_hash);
	auto ir = Frontend::TranslateProgram(decoded, cfg, translate_options);
	for (const auto& body: decoded.call_bodies)
		ir.inlined_call_entries.push_back(body.begin);
	LOGF("ShaderRecompiler %s phase end: hash=0x%016" PRIx64 " IR TranslateProgram blocks=%" PRIu64
	     " elapsed_ms=%" PRIu64 "\n",
	     stage, options.shader_hash,
	     static_cast<uint64_t>(ir.blocks.size()), phase_ms());
	IR::MarkUndefinedLaneSpills(ir);
	IR::RewriteToSsa(ir.blocks);
	const auto simplify = [&ir] {
		IR::ConstantPropagationPass(ir.blocks, ir.wave_size);
		IR::RemoveIdentities(ir);
		IR::EliminateDeadCode(ir.blocks);
	};
	simplify();
	if (SelectInsideDispatchBound(ir)) simplify();
	IR::DiagnoseBarrierUniformity(decoded, cfg, ir, options.input_info);
	const auto read_lane_stats = IR::EliminateReadLane(ir, ir.wave_size);
	IR::ReleaseUndefinedLaneSpills(ir);
	if (read_lane_stats.rewritten_reads != 0 || read_lane_stats.rewritten_reductions != 0) {
		LOGF("ShaderRecompiler %s read-lane elimination: reads=%" PRIu32
		     " reductions=%" PRIu32 "\n",
		     stage, read_lane_stats.rewritten_reads, read_lane_stats.rewritten_reductions);
	}
	simplify();
	if (decoded.has_swap_pc) {
		for (const auto* block: ir.blocks)
			for (const auto& inst: *block)
				EXIT_NOT_IMPLEMENTED(inst.GetOpcode() == IR::ValueOpcode::GetShaderBase);
	}
	if (!LowerTessellationMemory(ir, options)) {
		EXIT("ShaderRecompiler %s failed hash=0x%016" PRIx64
		     ": unsupported tessellation memory shape\n",
		     stage, options.shader_hash);
	}
	std::string cfg_dump;
	if (options.dump_ir) {
		cfg_dump = CFG::GraphToString(cfg);
		LOGF("ShaderRecompiler %s native IR before resource tracking:\n%s", stage,
		     MakeIrDump(cfg_dump, ir).c_str());
	}
	const auto*      tracked = &decoded;
	Decoder::Program traced_source;
	std::vector<IR::NativeTraversals>  oracle_sources;
	std::vector<IR::OracleImprovement> oracle_improvements;
	const bool bvh = std::ranges::any_of(decoded.instructions, [](const auto& inst) {
		return inst.opcode == Decoder::Opcode::IMAGE_BVH_INTERSECT_RAY;
	});
	const bool bvh8 = std::ranges::any_of(decoded.instructions, [](const auto& inst) {
		return inst.opcode == Decoder::Opcode::IMAGE_BVH8_INTERSECT_RAY;
	});
	constexpr uint32_t pixel_oracle = IR::OracleRemaining | IR::OraclePixel;
	const uint32_t     rt_oracle    = !options.native_ray_tracing ? 0u
	                                  : options.rt_emulation || (options.rt_oracle & IR::OracleRemaining) == 0
	                                      ? options.rt_oracle
	                                      : options.rt_oracle | IR::OracleResults;
	if (options.stage == ShaderType::Pixel && options.native_ray_tracing && options.rt_emulation && bvh &&
	    (options.rt_oracle & pixel_oracle) != pixel_oracle &&
	    NoteRayTracingProgram(RayTracingProgramKind::PixelGuest, options.shader_hash)) {
		::Log::WriteToConsoleAndLog(fmt::format("[RT] ps 0x{:016x}: pixel walk kept on the guest traversal: pixel oracle "
		                                        "off (KYTY_RT_ORACLE bit 8)\n",
		                                        options.shader_hash));
	}
	if (options.stage == ShaderType::Compute ||
	    (options.stage == ShaderType::Pixel && options.native_ray_tracing && rt_oracle != 0)) {
		const auto traced = IR::TraceNativeTraversals(
		    ir, {.wave_size = options.wave_size,
		         .rewrite   = options.native_ray_tracing,
		         .oracle    = rt_oracle,
		         .emulation = options.rt_emulation,
		         .decoded   = &decoded});
		oracle_sources      = traced.oracle_sources;
		oracle_improvements = traced.oracle_improvements;
		if (traced.source_valid) {
			ir.info.ray_query_user_sgpr      = traced.user_sgpr;
			ir.info.ray_query_header_offset  = traced.header_offset;
			ir.info.ray_query_header_vsharp  = traced.header_vsharp;
			ir.info.ray_query_root           = traced.root;
			ir.info.ray_query_layout         = traced.layout;
			ir.info.ray_query_extra_sources  = traced.extra_sources;
			traced_source                    = decoded;
			traced_source.ray_tracing_source = {.user_sgpr     = traced.user_sgpr,
			                                    .header_offset = traced.header_offset,
			                                    .header_vsharp = traced.header_vsharp,
			                                    .root          = traced.root,
			                                    .layout        = traced.layout,
			                                    .valid         = true};
			if (traced.sites != 0 && !traced.reach.empty()) {
				auto& reach = traced_source.ray_tracing_reach;
				for (const auto& inst: decoded.instructions) {
					if (std::ranges::any_of(traced.reach, [&](const auto& range) {
						    return inst.pc >= range.first && inst.pc < range.second;
					    })) {
						reach.push_back(inst.pc);
					}
				}
				std::ranges::sort(reach);
				reach.erase(std::unique(reach.begin(), reach.end()), reach.end());
			}
			tracked = &traced_source;
		}
		if (traced.sites != 0) {
			LOGF("%s native ray tracing traversals: hash=0x%016" PRIx64 " sites=%u\n", stage,
			     options.shader_hash, traced.sites);
			NoteRayTracingProgram(RayTracingProgramKind::Native, options.shader_hash);
		}
	}
	if (bvh || (bvh8 && !options.rt_emulation)) {
		if (!options.rt_emulation) IR::MarkWalksEmpty(ir);
		size_t intersections = 0, empty = 0;
		for (const auto* block: ir.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() == IR::ValueOpcode::Bvh8Intersect && !options.rt_emulation) {
					++intersections;
					++empty;
					continue;
				}
				if (inst.GetOpcode() != IR::ValueOpcode::BvhIntersect) continue;
				++intersections;
				const auto flags = inst.Flags<uint32_t>();
				empty += (flags & IR::BvhIntersectEmpty) != 0 && (flags & IR::BvhIntersectNative) == 0 ? 1u : 0u;
			}
		}
		if (empty != 0 && NoteRayTracingProgram(RayTracingProgramKind::Empty, options.shader_hash)) {
			::Log::WriteToConsoleAndLog(
			    !options.rt_emulation ? fmt::format("[RT] {} 0x{:016x}: {} of {} BVH intersections run empty: no form serves them "
			                              "and ray tracing emulation is off (KYTY_RT_EMULATION=0), their rays miss\n",
			                              options.stage == ShaderType::Compute ? "cs" : "ps", options.shader_hash, empty,
			                              intersections)
			                : fmt::format("[RT] {} 0x{:016x}: {} of {} BVH intersections run empty: no form "
			                              "and no host query serves them, their rays miss\n",
			                              options.stage == ShaderType::Compute ? "cs" : "ps",
			                              options.shader_hash, empty, intersections));
		}
	}
	IR::TrackResources(ir, *tracked, native_cfg, options.input_info,
	                   options.runtime_buffer_descriptors || options.generic_graphics,
	                   options.runtime_sampler_descriptors);
	TranslateResult result;
	result.bvh = bvh ? ShaderBvh::Bvh4 : bvh8 ? ShaderBvh::Bvh8Only : ShaderBvh::None;
	result.program        = std::move(ir);
	result.oracle_sources      = std::move(oracle_sources);
	result.oracle_improvements = std::move(oracle_improvements);
	if (options.dump_ir) {
		result.decoded_dump = std::move(decoded_dump);
		result.cfg_dump     = std::move(cfg_dump);
	}
	return result;
}

CompileResult CompileProgram(TranslateResult translated, const CompileOptions& options,
                             const IR::ResourceSpecialization& specialization,
                             uint32_t push_data_start_dword) {
	const auto emit_begin = std::chrono::steady_clock::now();
	auto& ir = translated.program;
	const auto* stage = StageName(ir.stage);
	ir.generic_graphics = options.generic_graphics;
	const auto sampler_count = IR::ApplyResourceSpecialization(ir, specialization, options.sampler_limit);
	if (sampler_count > options.sampler_limit) return {.required_samplers = sampler_count};
	if (options.table_mode) {
		CompileResult refused;
		if (!IR::EnterTableMode(ir, refused.table_refusal)) {
			return refused;
		}
	}
	for (auto& inst: ir.value_storage) {
		inst.Invalidate();
	}
	for (auto* block: ir.blocks) {
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			uint32_t first = 0;
			if (op == IR::ValueOpcode::GetBufferResource) {
				if (std::ranges::any_of(inst.Uses(), [&](const IR::Use& use) {
					return ir.memory_info[use.user->Flags<IR::MemoryFlags>().index].kind ==
					       IR::ResourceKind::IndirectBuffer;
				})) {
					continue;
				}
				const auto resource = inst.Flags<uint32_t>();
				first               = resource < ir.info.buffers.size() &&
				                              ir.info.buffers[resource].indirect_root == resource
				                          ? 1u
				                          : 0u;
			} else if (op == IR::ValueOpcode::GetImageResource) {
				const auto resource = inst.Flags<uint32_t>();
				first = resource < ir.info.images.size() &&
				                ((ir.info.images[resource].indirect_root == resource &&
				                  ir.info.images[resource].indirect_mapping_offset != IR::RuntimeImageBank &&
				                  (!ir.generic_graphics || ir.info.images[resource].indirect_search_iterations != 0u ||
				                   ir.info.images[resource].heap)) ||
				                 ir.info.images[resource].table_capacity != 0u) ? 1u : 0u;
				if (first == 1u) {
					const auto source = ir.info.images[resource].source;
					if (source < ir.descriptor_sources.size() &&
					    ir.descriptor_sources[source].indirect_descriptor &&
					    ir.descriptor_sources[source].indirect_descriptor->pointer_table &&
					    ir.descriptor_sources[source].indirect_descriptor->pointer_table->buffer) {
						first = 2u;
					}
				}
			} else if (op == IR::ValueOpcode::GetSamplerResource) {
				const auto resource = inst.Flags<uint32_t>();
				if (resource < ir.info.samplers.size() && ir.info.samplers[resource].runtime_descriptor) continue;
				first = resource < ir.info.samplers.size() &&
				                !ir.info.samplers[resource].indirect_resources.empty() ? 1u : 0u;
				if (first == 1u) {
					const auto source = ir.info.samplers[resource].source;
					if (source < ir.descriptor_sources.size() &&
					    ir.descriptor_sources[source].indirect_descriptor &&
					    ir.descriptor_sources[source].indirect_descriptor->pointer_table &&
					    ir.descriptor_sources[source].indirect_descriptor->pointer_table->buffer) {
						first = 2u;
					}
				}
			} else {
				continue;
			}
			for (size_t index = first; index < inst.NumArgs(); index++) {
				inst.SetArg(index, IR::Value(0u));
			}
		}
	}
	ir.value_storage.clear();
	IR::RemoveIdentities(ir);
	IR::EliminateDeadCode(ir.blocks);
	bool needs_cleanup = false;
	if (options.profile->ray_query) {
		if (const auto traced = IR::TraceTraversalsWithRayQueries(ir); traced != 0) {
			LOGF("ShaderRecompiler %s ray query traversals: hash=0x%016" PRIx64 " loops=%u\n",
			     stage, ir.shader_hash, traced);
			needs_cleanup = true;
		}
	}
	if (const auto selects = IR::EliminateMaskedSelects(ir.blocks); selects != 0) {
		LOGF("ShaderRecompiler %s masked select elimination: selects=%" PRIu32 "\n", stage, selects);
		needs_cleanup = true;
	}
	if (needs_cleanup) {
		IR::RemoveIdentities(ir);
		IR::EliminateDeadCode(ir.blocks);
	}
	if (IR::LowerRelativeVgprs(ir) != 0) {
		IR::RemoveIdentities(ir);
		IR::EliminateDeadCode(ir.blocks);
	}
	const auto stage_bit = 1u << static_cast<uint32_t>(ir.stage);
	const bool allow_wqm_quad = options.profile != nullptr &&
	                            (options.profile->subgroup_stages & stage_bit) != 0 &&
	                            options.profile->subgroup_ballot &&
	                            options.profile->subgroup_shuffle &&
	                            options.profile->subgroup_quad;
	(void)IR::ForwardGuardedSelects(ir, allow_wqm_quad);

	std::vector<IR::Block*> bounded_walks;
	if (!options.rt_emulation) {
		auto bounds = IR::BoundEmptyWalks(ir, EmptyWalkIterations, EmptyWalkNativeIterations);
		if (bounds.empty + bounds.native + bounds.refused != 0) {
			LOGF("ShaderRecompiler %s empty BVH walks bounded: hash=0x%016" PRIx64 " loops=%zu after %u iterations, %zu with "
			     "native work after %u, %zu left unbounded\n",
			     stage, ir.shader_hash, bounds.empty, EmptyWalkIterations, bounds.native, EmptyWalkNativeIterations,
			     bounds.refused);
		}
		bounded_walks = std::move(bounds.headers);
	}
	if (ir.stage == ShaderType::Compute) {
		const auto* group   = options.input_info.compute;
		const auto  threads = group == nullptr ? 0u
		                                       : std::max(group->threads_num[0], 1u) * std::max(group->threads_num[1], 1u) *
		                                            std::max(group->threads_num[2], 1u);
		const auto guards = IR::GuardComputeLoops(ir, ComputeLoopIterations, group == nullptr || threads > ir.wave_size,
		                                          bounded_walks);
		ir.loop_guards    = guards.guarded;
		if (guards.unguarded != 0) {
			LOGF("ShaderRecompiler %s loop guard: hash=0x%016" PRIx64 " %u loops guarded after %u iterations, %u left "
			     "unguarded%s\n",
			     stage, ir.shader_hash, guards.guarded, ComputeLoopIterations, guards.unguarded,
			     ir.dispatcher_fallback ? " (unstructured dispatcher)" : "");
			for (const auto& [block, reason]: guards.refusals) {
				LOGF("ShaderRecompiler %s loop guard: hash=0x%016" PRIx64 " loop at block %u left unguarded: %s\n", stage,
				     ir.shader_hash, block, reason);
			}
		}
	}
	ApplyReadOnlyGlcLoads(ir);
	IR::CollectShaderInfo(ir, options.input_info);
	const auto* workgroup = ShaderWorkgroupInput(options.stage, options.input_info);
	const auto host_subgroup_size = workgroup != nullptr ? workgroup->host_subgroup_size : options.host_subgroup_size;
	if (host_subgroup_size != 0u && host_subgroup_size < 32u &&
	    (ir.info.subgroup_ballot || ir.info.subgroup_barrier || ir.info.subgroup_shuffle ||
	     ir.info.subgroup_arithmetic || ir.info.subgroup_local_invocation_id)) {
		EXIT("ShaderRecompiler %s refused wave%u shader on host subgroup%u: live subgroup operation requires wave32/64 lane semantics\n",
		     stage, ir.wave_size, host_subgroup_size);
	}
	std::string ir_dump;
	if (options.dump_ir) {
		ir_dump = MakeIrDump(translated.cfg_dump, ir);
		LOGF("ShaderRecompiler %s native IR:\n%s", stage, ir_dump.c_str());
	}

	LOGF("ShaderRecompiler %s phase begin: hash=0x%016" PRIx64 " SPIR-V EmitProgram\n", stage,
	     ir.shader_hash);
	std::vector<uint32_t> spirv;
	if (const auto* group = options.stage == ShaderType::Compute ? options.input_info.compute : nullptr;
	    group != nullptr && !options.wave_lane_pairs && ir.wave_size == 64u && group->host_subgroup_size == 32u &&
	    !ir.lane_local && !(ir.info.uses_lds && group->lds_storage) && Spirv::WaveSplitThreads(group->threads_num)) {
		auto wide               = *group;
		wide.host_subgroup_size = 64u;
		auto wide_input         = options.input_info;
		wide_input.compute      = &wide;
		Spirv::SplitHints hints;
		spirv = Spirv::EmitProgram(ir, wide_input, push_data_start_dword, *options.profile, options.emit_debug_info,
		                           true, &hints, options.bvh_paths);
		std::string refusal;
		if (!Spirv::SplitWaveAcrossSubgroups(spirv, refusal, &hints)) {
			LOGF("ShaderRecompiler %s wave64 kept in lane pairs: hash=0x%016" PRIx64 " reason=%s\n", stage,
			     ir.shader_hash, refusal.c_str());
			spirv.clear();
		} else {
			if (!Spirv::Canonicalize(spirv)) {
				LOGF("ShaderRecompiler %s wave64 split kept without canonical form: hash=0x%016" PRIx64 "\n", stage,
				     ir.shader_hash);
			}
			LOGF("ShaderRecompiler %s wave64 split across subgroups: hash=0x%016" PRIx64 " threads=%u\n", stage,
			     ir.shader_hash,
			     std::max(group->threads_num[0], 1u) * std::max(group->threads_num[1], 1u) *
			         std::max(group->threads_num[2], 1u));
		}
	}
	if (spirv.empty()) {
		spirv = Spirv::EmitProgram(ir, options.input_info, push_data_start_dword, *options.profile,
		                           options.emit_debug_info, true, nullptr, options.bvh_paths);
	}
	if (host_subgroup_size != 0u && host_subgroup_size < 32u) {
		if (const auto* reason = Spirv::SubgroupDependency(spirv)) {
			EXIT("ShaderRecompiler %s refused wave%u shader on host subgroup%u: %s requires wave32/64 lane semantics\n",
			     stage, ir.wave_size, host_subgroup_size, reason);
		}
	}
	LOGF("ShaderRecompiler %s phase end: hash=0x%016" PRIx64 " SPIR-V EmitProgram words=%" PRIu64
	     " wave_size=%u elapsed_ms=%" PRIu64 "\n",
	     stage, ir.shader_hash, static_cast<uint64_t>(spirv.size()), ir.wave_size,
	     static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                               std::chrono::steady_clock::now() - emit_begin)
	                               .count()));
	CompileResult result;
	if (options.plain_mip_stats_variant && Spirv::UsesMipStats(ir)) {
		result.spirv_plain =
		    Spirv::EmitProgram(ir, options.input_info, push_data_start_dword, *options.profile,
		                       options.emit_debug_info, false);
		if (host_subgroup_size != 0u && host_subgroup_size < 32u) {
			if (const auto* reason = Spirv::SubgroupDependency(result.spirv_plain)) {
				EXIT("ShaderRecompiler %s refused wave%u shader on host subgroup%u: %s requires wave32/64 lane semantics\n",
				     stage, ir.wave_size, host_subgroup_size, reason);
			}
		}
	}
	result.spirv          = std::move(spirv);
	result.program        = std::move(ir);
	result.oracle_sources      = std::move(translated.oracle_sources);
	result.oracle_improvements = std::move(translated.oracle_improvements);
	if (options.dump_ir) {
		result.decoded_dump = std::move(translated.decoded_dump);
		result.ir_dump      = std::move(ir_dump);
	}
	return result;
}

bool StructuredJumpTablesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_STRUCTURED_JUMP_TABLES");
		const bool  on    = value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
		if (on) {
			Log::WriteToConsoleAndLog("structured jump tables: on\n");
		}
		return on;
	}();
	return enabled;
}

}
