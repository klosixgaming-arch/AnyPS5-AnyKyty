#include "graphics/guest_gpu/scout.h"

#include "common/guardedCopy.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/lodStatsReport.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include <x86intrin.h>
#include <xxhash.h>

namespace Libs::Graphics::Scout {

namespace {

namespace LiveCounters {
enum Id : uint32_t {
	ScoutAbandoned, ScoutStoodDown, ScoutWriteBacks, ScoutWaitsStopped, ScoutWaitsPassed, ScoutWaitOther, ScoutWaitChecks,
	ScoutWaitChanged, ScoutTooBig, ScoutTicketWords, ScoutTickets, ScoutSubmissions, ScoutShort, ScoutRewinds, ScoutRefused,
	ScoutNoViewOther, ScoutNoView, ScoutNotTable, ScoutLeadStalls, ScoutFenced, ScoutFeedFull, ScoutDrawPackets, ScoutConstant,
	ScoutBehind, ScoutBackingTickets, ScoutBackingRanges, Count
};
constexpr const char* Names[Count] = {
	"abandoned", "stood down", "write-backs", "waits stopped", "waits passed", "waits on other words", "waits checked",
	"waits changed", "too big", "ticket words", "tickets", "submissions", "short reads", "rewinds", "refused", "no view (other pair)",
	"no view", "not table", "lead stalls", "fenced", "feed full", "draw packets", "constant", "behind", "backing tickets",
	"backing ranges"};
std::atomic<uint64_t> g_counts[Count];
inline void           Add(Id id, uint64_t n = 1) noexcept { g_counts[id].fetch_add(n, std::memory_order_relaxed); }
}

struct alignas(128) ScoutWritten {
	std::atomic<uint64_t> quiescent {0};
};
struct alignas(128) ReadMostly {
	std::atomic<bool>     running {false};
	std::atomic<uint64_t> retire_clock {0};
};
struct alignas(128) RenderOwn {
	uint64_t render_sequence = 0;
	uint64_t version         = 0;
};
struct alignas(128) AnyWriter {
	std::atomic<uint64_t> write_clock {0};
};
ScoutWritten   g_scout_written;
ReadMostly     g_read_mostly;
RenderOwn      g_render_own;
AnyWriter      g_any_writer;

constexpr auto& g_render_sequence = g_render_own.render_sequence;

struct HostWrite {
	std::atomic<uint64_t>     clock {0};
	std::atomic<uint64_t>     first {0}, last {0};
	static constexpr uint64_t Busy = 1ull << 63u, WriteBack = 1ull << 63u;
};
constexpr uint64_t                  WriteEntries    = 4096;
constexpr uint64_t                  WriteBlockShift = 4u;
constexpr uint64_t                  WriteBlockSize  = uint64_t {1} << WriteBlockShift;
constexpr uint64_t                  WriteBlocks     = WriteEntries >> WriteBlockShift;
std::array<HostWrite, WriteEntries> g_writes;
constexpr auto&                     g_write_clock = g_any_writer.write_clock;

constexpr uint64_t WritePageBit(uint64_t page) noexcept {
	return uint64_t {1} << ((page * 0x9e3779b97f4a7c15ull) >> 58u);
}

struct CachedHostWrite {
	uint64_t clock = 0;
	uint64_t first = 0;
	uint64_t last  = 0;
};

struct WriteBlockSummary {
	uint64_t first_clock = 0;
	uint64_t min_first   = UINT64_MAX;
	uint64_t max_last    = 0;
	uint64_t bloom       = 0;
	bool     valid       = false;
};

struct ThreadWriteCache {
	uint64_t                                   synced = 0;
	std::array<CachedHostWrite, WriteEntries>  entries {};
	std::array<WriteBlockSummary, WriteBlocks> blocks {};
};

ThreadWriteCache& GetThreadWriteCache() {
	thread_local std::unique_ptr<ThreadWriteCache> cache = std::make_unique<ThreadWriteCache>();
	return *cache;
}

constexpr size_t                                 DirectoryEntries = 65536;
std::array<std::atomic<View*>, DirectoryEntries> g_directory {};
constexpr auto&                                  g_retire_clock = g_read_mostly.retire_clock;
constexpr auto&                                  g_quiescent    = g_scout_written.quiescent;
std::vector<View*>                               g_retired;
constexpr auto&                                  g_version = g_render_own.version;

constexpr auto&     g_running = g_read_mostly.running;
RenderContext* g_resources = nullptr;

constexpr std::array<uint32_t, 8> LodStatsMask {0, 0, 0, 0, 0, (0xfffu << 8u) | (1u << 25u), 0xffu, 0};

bool Read(void* out, uint64_t address, uint64_t bytes) {
	if (address == 0) return false;
#if !defined(_WIN32)
	if (Libs::LibKernel::Memory::TryReadBackingToHost(address, out, bytes)) return true;
#endif
	return Common::GuardedCopy(out, reinterpret_cast<const void*>(address), bytes) == 0;
}

void Quiesce() {
	const auto clock = g_retire_clock.load(std::memory_order_seq_cst);
	if (g_quiescent.load(std::memory_order_relaxed) != clock) g_quiescent.store(clock, std::memory_order_seq_cst);
}

void FreeRetired() {
	const auto quiescent = g_quiescent.load(std::memory_order_seq_cst);
	std::erase_if(g_retired, [&](View* view) {
		if (view->retired > quiescent) return false;
		delete view;
		return true;
	});
}

void RetireView(View* view) {
	view->retired = g_retire_clock.fetch_add(1, std::memory_order_seq_cst) + 1;
	g_retired.push_back(view);
}

struct State {
	std::array<uint64_t, 2048> mapped {};
	uint64_t                   mapping_epoch = UINT64_MAX;
	struct BackingPage {
		uint64_t       page = UINT64_MAX;
		const uint8_t* ptr  = nullptr;
	};
	std::array<BackingPage, 256> backing_pages {};
	uint64_t                     backing_epoch = UINT64_MAX;
	uint64_t                  constant      = 0;
	uint64_t                  fence         = 0;
	std::array<std::pair<uint64_t, uint32_t>, 256> draws {};
	std::array<std::vector<uint32_t>, 2>           blocks;
	std::array<std::vector<uint32_t>, 2>           evals;
	std::vector<uint32_t>                          words, lod_stats;
	std::vector<std::array<uint64_t, 3>>           ranges;
	std::vector<uint64_t>                          pages;
	struct Entry {
		std::array<uint32_t, 4> words {};
		uint32_t                index = UINT32_MAX;
	};
	std::array<std::vector<Entry>, 2>    entries;
	std::array<std::vector<uint32_t>, 2> heap_words;
};

enum class Loss { None, Refused, Short, TooBig };

Loss Evaluate(State& state, const View& view, std::span<const uint32_t> gs_user,
              std::span<const uint32_t> ps_user, Ticket& ticket) {
	auto& resources = *g_resources;
	const auto epoch = resources.MappingEpoch();
	if (epoch != state.mapping_epoch) {
		state.mapped.fill(UINT64_MAX);
		state.mapping_epoch = epoch;
	}
#if !defined(_WIN32)
	const auto cur_backing = Libs::LibKernel::Memory::BackingEpoch();
	if (cur_backing != state.backing_epoch) {
		state.backing_pages.fill({});
		state.backing_epoch = cur_backing;
	}
#endif
	const auto read_backing = [&](uint64_t address, void* dst, uint64_t bytes, bool watched) -> bool {
#if !defined(_WIN32)
		if (bytes != 0 && ((address ^ (address + bytes - 1u)) >> 14u) == 0u) {
			const uint64_t page = address >> 14u;
			auto&          bp   = state.backing_pages[page & 255u];
			if (bp.page != page) {
				const auto* ptr =
				    static_cast<const uint8_t*>(Libs::LibKernel::Memory::FindBackingPointer(page << 14u, 16384u));
				if (Libs::LibKernel::Memory::BackingEpoch() != cur_backing) {
					state.backing_pages.fill({});
					state.backing_epoch = UINT64_MAX;
					return false;
				}
				bp.ptr  = ptr;
				bp.page = page;
			}
			if (bp.ptr != nullptr) {
				if (Libs::LibKernel::Memory::BackingEpoch() != cur_backing) {
					state.backing_pages.fill({});
					state.backing_epoch = UINT64_MAX;
					return false;
				}
				std::memcpy(dst, bp.ptr + (address & 0x3fffu), bytes);
				if (Libs::LibKernel::Memory::BackingEpoch() != cur_backing) {
					state.backing_pages.fill({});
					state.backing_epoch = UINT64_MAX;
					return false;
				}
				return true;
			}
		}
#endif
		return watched ? Libs::LibKernel::Memory::TryReadBackingToHost(address, dst, bytes)
		               : Read(dst, address, bytes);
	};
	ticket.mapping_epoch = epoch;
	ticket.written = g_write_clock.load(std::memory_order_acquire);
	ticket.version       = view.version;
	ticket.key           = view.key;
	ticket.stages        = static_cast<uint16_t>(view.stages);
	const std::array<std::span<const uint32_t>, 2> users {gs_user, ps_user};
	for (uint32_t st = 0; st < view.stages; ++st) {
		const uint32_t want = std::min<uint32_t>(view.stage[st].user_words, 32u);
		const size_t   have = std::min<size_t>(users[st].size(), want);
		if (have != 0) std::copy_n(users[st].data(), have, ticket.user_data[st].data());
		if (have < want) std::fill_n(ticket.user_data[st].data() + have, want - have, 0u);
	}
	ticket.user_words    = {view.stage[0].user_words, view.stage[1].user_words};
	ticket.slot_words    = {};
	ticket.buffers       = {};
	ticket.heap_words    = {};
	state.words.clear();
	state.lod_stats.clear();
	state.ranges.clear();
	state.pages.clear();
	uint64_t last_eval_page_entry = UINT64_MAX;
	uint64_t last_mapped_14       = UINT64_MAX;
	uint64_t last_clear_page_12   = UINT64_MAX;
	uint64_t last_clear_granule   = UINT64_MAX;
	const auto* granules = resources.ReadGranules();
	uint32_t    backed   = 0;
	const auto  locate   = [&](uint64_t low, uint64_t high, uint32_t offset, int32_t immediate, uint32_t count,
                            uint64_t& out, bool bounded, uint32_t records, bool& watched) {
        if (bounded) {
            const auto stride = (static_cast<uint32_t>(high) >> 16u) & 0x3fffu;
            const auto size   = stride == 0 ? uint64_t {records} : uint64_t {stride} * records;
            if (immediate < 0 ||
                static_cast<uint64_t>(offset & ~3u) + static_cast<uint64_t>(immediate) + count * 4ull > size)
                return Loss::Refused;
        }
        const auto address = ((low | high << 32u) & 0x0000fffffffffffcull) + (offset & ~3u) +
                             static_cast<uint64_t>(int64_t {immediate});
        const auto end = address + count * 4ull;
        if (count == 0 || end <= address) return Loss::Refused;
        if (((address ^ (end - 1u)) >> 12u) == 0u) [[likely]] {
            const auto page14 = address >> 14u;
            if (page14 != last_mapped_14) {
                auto& seen = state.mapped[page14 & 2047u];
                if (seen != page14) {
                    if (!Libs::LibKernel::Memory::IsFullyMapped(page14 << 14u, 16384)) return Loss::Refused;
                    seen = page14;
                }
                last_mapped_14 = page14;
            }
            watched           = false;
            const auto page12 = address >> 12u;
            if (page12 != last_clear_page_12) {
                const auto granule = page12 >> (PageManager::READ_GRANULE_BITS - 12u);
                if (granule == last_clear_granule) {
                    last_clear_page_12 = page12;
                } else if ((page12 << 12u) < TRACKER_ADDRESS_SIZE &&
                           ((granules[granule / 64u].load(std::memory_order_acquire) >> (granule % 64u)) & 1u) == 0) {
                    last_clear_granule = granule;
                    last_clear_page_12 = page12;
                } else if (resources.HasReadWatchers(page12 << 12u, 4096)) {
                    watched = true;
                } else {
                    last_clear_page_12 = page12;
                }
            }
            out = address;
            return Loss::None;
        }
        for (auto page = address >> 14u; page <= (end - 1) >> 14u; ++page) {
            if (page == last_mapped_14) continue;
            auto& seen = state.mapped[page & 2047u];
            if (seen != page) {
                if (!Libs::LibKernel::Memory::IsFullyMapped(page << 14u, 16384)) return Loss::Refused;
                seen = page;
            }
            last_mapped_14 = page;
        }
        watched = false;
        for (auto page = address >> 12u; page <= (end - 1) >> 12u; ++page) {
            if (page == last_clear_page_12) continue;
            const auto granule = page >> (PageManager::READ_GRANULE_BITS - 12u);
            if (granule == last_clear_granule) {
                last_clear_page_12 = page;
                continue;
            }
            if ((page << 12u) < TRACKER_ADDRESS_SIZE &&
                ((granules[granule / 64u].load(std::memory_order_acquire) >> (granule % 64u)) & 1u) == 0) {
                last_clear_granule = granule;
                last_clear_page_12 = page;
                continue;
            }
            if (resources.HasReadWatchers(page << 12u, 4096)) {
                watched = true;
                break;
            }
            last_clear_page_12 = page;
        }
        out = address;
        return Loss::None;
	};
	for (uint32_t st = 0; st < view.stages; ++st) {
		const auto& stage = view.stage[st];
		auto&       slots = state.blocks[st];
		auto&       evals = state.evals[st];
		slots.resize(stage.block_dwords);
		evals.resize(stage.eval_ops.size());
		const std::array<const uint32_t*, 4> bases {ticket.user_data[st].data(),
		                                            slots.data(), stage.constants.data(), evals.data()};
		const auto get = [&](uint16_t operand) { return bases[operand >> 14u][operand & 0x3fffu]; };
		uint32_t   begin = 0;
		for (const auto end: stage.level_ends) {
			const auto first_range = state.ranges.size();
			for (auto i = begin; i < end; ++i) {
				const auto& run     = stage.runs[i];
				const bool  bounded = run.records != Run::NotBounded;
				uint64_t    address = 0;
				bool        watched = false;
				if (const auto loss = locate(get(run.address[0]), get(run.address[1]), get(run.address[2]), run.immediate,
				                             run.count, address, bounded, bounded ? get(run.records) : 0, watched);
				    loss != Loss::None)
					return loss;
				state.ranges.push_back({address, run.count * 4ull, watched ? 1ull : 0ull});
				backed += watched ? 1u : 0u;
			}
			for (auto i = begin; i < end; ++i) {
				const auto& run   = stage.runs[i];
				const auto& range = state.ranges[first_range + (i - begin)];
				if (!read_backing(range[0], slots.data() + run.first, range[1], range[2] != 0))
					return Loss::Short;
			}
			begin = end;
		}
		const auto eval_count = stage.eval_ops.size();
		for (size_t i = 0; i < eval_count; ++i) {
			using EvalOp = ShaderRecompiler::IR::TablePlan::EvalOp;
			const auto& op     = stage.eval_ops[i];
			const auto  opcode = static_cast<EvalOp::Opcode>(op.opcode);
			switch (opcode) {
				case EvalOp::Opcode::LoadAddressU32:
				case EvalOp::Opcode::ReadConstBuffer: {
					const bool bounded = op.bounded != 0;
					uint64_t   address = 0;
					bool       watched = false;
					if (const auto loss = locate(get(op.args[0]), get(op.args[1]),
					                             bounded ? get(op.args[3]) : get(op.args[2]), op.immediate, 1u, address,
					                             bounded, bounded ? get(op.args[2]) : 0u, watched);
					    loss != Loss::None)
						return loss;
					if (watched) return Loss::Refused;
					const uint64_t p0    = address >> 12u;
					const uint64_t entry = (p0 << 1u) | 1u;
					if (entry != last_eval_page_entry) {
						state.pages.push_back(entry);
						last_eval_page_entry = entry;
					}
					const uint64_t p1 = (address + 3u) >> 12u;
					if (p1 != p0) [[unlikely]] {
						const uint64_t next_entry = (p1 << 1u) | 1u;
						if (next_entry != last_eval_page_entry) {
							state.pages.push_back(next_entry);
							last_eval_page_entry = next_entry;
						}
					}
					if (!read_backing(address, &evals[i], 4ull, false)) return Loss::Short;
					break;
				}
				case EvalOp::Opcode::IAdd32: evals[i] = get(op.args[0]) + get(op.args[1]); break;
				case EvalOp::Opcode::ISub32: evals[i] = get(op.args[0]) - get(op.args[1]); break;
				case EvalOp::Opcode::BitwiseAnd32: evals[i] = get(op.args[0]) & get(op.args[1]); break;
				case EvalOp::Opcode::BitwiseOr32: evals[i] = get(op.args[0]) | get(op.args[1]); break;
				case EvalOp::Opcode::BitwiseXor32: evals[i] = get(op.args[0]) ^ get(op.args[1]); break;
				case EvalOp::Opcode::BitwiseNot32: evals[i] = ~get(op.args[0]); break;
				case EvalOp::Opcode::ShiftLeftLogical32: evals[i] = get(op.args[0]) << (get(op.args[1]) & 31u); break;
				case EvalOp::Opcode::ShiftRightLogical32: evals[i] = get(op.args[0]) >> (get(op.args[1]) & 31u); break;
				case EvalOp::Opcode::ShiftRightArithmetic32:
					evals[i] = static_cast<uint32_t>(static_cast<int32_t>(get(op.args[0])) >> (get(op.args[1]) & 31u));
					break;
				case EvalOp::Opcode::BitFieldUExtract: {
					const uint32_t a = get(op.args[0]);
					const uint32_t b = get(op.args[1]);
					const uint32_t c = get(op.args[2]);
					if (c == 0u || b >= 32u) {
						evals[i] = 0u;
					} else {
						const uint32_t width = c >= 32u - b ? 32u - b : c;
						const uint32_t mask  = width == 32u ? 0xffffffffu : ((1u << width) - 1u);
						evals[i]             = (a >> b) & mask;
					}
					break;
				}
				case EvalOp::Opcode::BitFieldInsert: {
					const uint32_t a = get(op.args[0]);
					const uint32_t b = get(op.args[1]);
					const uint32_t c = get(op.args[2]);
					const uint32_t d = get(op.args[3]);
					if (d == 0u || c >= 32u) {
						evals[i] = a;
					} else {
						const uint32_t width = d >= 32u - c ? 32u - c : d;
						const uint32_t mask  = (width == 32u ? 0xffffffffu : ((1u << width) - 1u)) << c;
						evals[i]             = (a & ~mask) | ((b << c) & mask);
					}
					break;
				}
				case EvalOp::Opcode::UMin32: {
					const uint32_t a = get(op.args[0]);
					const uint32_t b = get(op.args[1]);
					evals[i]         = a < b ? a : b;
					break;
				}
				case EvalOp::Opcode::UMax32: {
					const uint32_t a = get(op.args[0]);
					const uint32_t b = get(op.args[1]);
					evals[i]         = a > b ? a : b;
					break;
				}
				case EvalOp::Opcode::IEqual32: evals[i] = get(op.args[0]) == get(op.args[1]) ? 1u : 0u; break;
				case EvalOp::Opcode::INotEqual32: evals[i] = get(op.args[0]) != get(op.args[1]) ? 1u : 0u; break;
				case EvalOp::Opcode::ULessThan32: evals[i] = get(op.args[0]) < get(op.args[1]) ? 1u : 0u; break;
				case EvalOp::Opcode::SLessThan32:
					evals[i] = static_cast<int32_t>(get(op.args[0])) < static_cast<int32_t>(get(op.args[1])) ? 1u : 0u;
					break;
				case EvalOp::Opcode::SelectU32:
					evals[i] = get(op.args[0]) != 0u ? get(op.args[1]) : get(op.args[2]);
					break;
				case EvalOp::Opcode::ShiftRightLogical64Lo: {
					const uint32_t a     = get(op.args[0]);
					const uint32_t b     = get(op.args[1]);
					const uint32_t shift = get(op.args[2]) & 63u;
					evals[i] = shift == 0u ? a : (shift < 32u ? ((a >> shift) | (b << (32u - shift))) : (b >> (shift - 32u)));
					break;
				}
				case EvalOp::Opcode::ShiftRightLogical64Hi: {
					const uint32_t a     = get(op.args[0]);
					const uint32_t shift = get(op.args[1]) & 63u;
					evals[i]             = shift < 32u ? (a >> shift) : 0u;
					break;
				}
				default: evals[i] = 0u; break;
			}
		}
		const auto first = state.words.size();
		state.words.resize(first + stage.image_words.size());
		auto*  out = state.words.data() + first;
		size_t at  = 0;
		for (size_t i = 0; i < stage.image_counts.size(); ++i) {
			std::array<uint32_t, 8> image {};
			const uint32_t          count = stage.image_counts[i];
			for (uint32_t w = 0; w < count; ++w) {
				image[w]    = get(stage.image_words[at + w]);
				out[at + w] = image[w] & ~LodStatsMask[w];
			}
			at += count;
			if (i < stage.lod_stats_count) {
				state.lod_stats.push_back(count >= 8u ? LodStatsReport::ImageField(image.data()) : LodStatsReport::NoCounterFlag);
			}
		}
		for (; at < stage.image_words.size(); ++at) out[at] = get(stage.image_words[at]);
		auto& entries = state.entries[st];
		entries.resize(stage.buffers);
		for (uint32_t i = 0; i < stage.buffers; ++i) {
			auto&                   entry = entries[i];
			std::array<uint32_t, 4> fresh;
			for (uint32_t w = 0; w < 4; ++w) fresh[w] = get(stage.buffer_words[4 * i + w]);
			if (entry.index == UINT32_MAX || entry.words != fresh) {
				entry.words = fresh;
				entry.index = static_cast<uint32_t>(XXH3_64bits(fresh.data(), sizeof(fresh)) & (ResolvedEntries - 1));
			}
		}
		auto& heap_words = state.heap_words[st];
		heap_words.resize(stage.heap_words.size());
		for (size_t i = 0; i < stage.heap_words.size(); ++i) heap_words[i] = get(stage.heap_words[i]);
	}
	uint64_t last_range_page_entry = last_eval_page_entry;
	for (const auto& [address, bytes, watched]: state.ranges)
		for (auto page = address >> 12u; page <= (address + bytes - 1) >> 12u; ++page) {
			const uint64_t entry = page << 1u | (watched != 0 ? 0u : 1u);
			if (entry != last_range_page_entry) {
				state.pages.push_back(entry);
				last_range_page_entry = entry;
			}
		}
	if (state.pages.size() <= 16) {
		for (size_t i = 1; i < state.pages.size(); ++i) {
			const auto v = state.pages[i];
			size_t     j = i;
			while (j > 0 && state.pages[j - 1] > v) {
				state.pages[j] = state.pages[j - 1];
				--j;
			}
			state.pages[j] = v;
		}
	} else {
		std::sort(state.pages.begin(), state.pages.end());
	}
	size_t kept = 0;
	for (const auto entry: state.pages) {
		if (kept != 0 && (state.pages[kept - 1] >> 1u) == (entry >> 1u)) state.pages[kept - 1] |= entry & 1u;
		else state.pages[kept++] = entry;
	}
	state.pages.resize(kept);
	uint32_t need = static_cast<uint32_t>(state.words.size() + state.lod_stats.size() + 2 * state.pages.size() + 3 * backed);
	for (uint32_t st = 0; st < view.stages; ++st)
		need += view.stage[st].slot_words + 5 * view.stage[st].buffers +
		        static_cast<uint32_t>(view.stage[st].segments.size() + view.stage[st].heap_words.size());
	if (need > Ticket::Capacity || state.pages.empty()) return Loss::TooBig;
	auto* out = ticket.data;
	for (uint32_t st = 0; st < view.stages; ++st) {
		for (const auto& segment: view.stage[st].segments) {
			std::memcpy(out, state.blocks[st].data() + segment.first, segment.count * 4ull);
			out += segment.count;
		}
		ticket.slot_words[st] = static_cast<uint16_t>(view.stage[st].slot_words);
	}
	ticket.segments = {};
	for (uint32_t st = 0; st < view.stages; ++st) {
		for (const auto& segment: view.stage[st].segments) *out++ = segment.first | uint32_t {segment.count} << 16u;
		ticket.segments[st] = static_cast<uint16_t>(view.stage[st].segments.size());
	}
	out = std::copy(state.words.begin(), state.words.end(), out);
	out = std::copy(state.lod_stats.begin(), state.lod_stats.end(), out);
	for (uint32_t st = 0; st < view.stages; ++st) {
		for (const auto& entry: state.entries[st]) {
			out    = std::copy(entry.words.begin(), entry.words.end(), out);
			*out++ = entry.index;
		}
		ticket.buffers[st] = static_cast<uint16_t>(view.stage[st].buffers);
	}
	for (uint32_t st = 0; st < view.stages; ++st) {
		out = std::copy(state.heap_words[st].begin(), state.heap_words[st].end(), out);
		ticket.heap_words[st] = static_cast<uint16_t>(state.heap_words[st].size());
	}
	for (const auto entry: state.pages) {
		const auto page = entry >> 1u;
		*out++          = static_cast<uint32_t>(page);
		*out++          = static_cast<uint32_t>(page >> 32u) | ((entry & 1u) != 0 ? 0u : Ticket::PageBacking);
	}
	uint32_t base  = 0;
	size_t   range = 0;
	for (uint32_t st = 0; st < view.stages; ++st) {
		for (const auto& run: view.stage[st].runs) {
			const auto& [address, bytes, watched] = state.ranges[range++];
			if (watched != 0) {
				*out++ = static_cast<uint32_t>(address);
				*out++ = static_cast<uint32_t>(address >> 32u);
				*out++ = (base + run.at) | static_cast<uint32_t>(bytes / 4u) << 16u;
			}
		}
		base += view.stage[st].slot_words;
	}
	if (backed != 0) {
		LiveCounters::Add(LiveCounters::ScoutBackingRanges, backed);
		LiveCounters::Add(LiveCounters::ScoutBackingTickets);
	}
#if !defined(_WIN32)
	if (Libs::LibKernel::Memory::BackingEpoch() != cur_backing) {
		state.backing_pages.fill({});
		state.backing_epoch = UINT64_MAX;
		return Loss::Short;
	}
#endif
	ticket.backing     = static_cast<uint16_t>(backed);
	ticket.first_page  = state.pages.front() >> 1u;
	ticket.last_page   = state.pages.back() >> 1u;
	ticket.image_words = static_cast<uint16_t>(state.words.size());
	ticket.lod_stats   = static_cast<uint16_t>(state.lod_stats.size());
	ticket.pages       = static_cast<uint16_t>(state.pages.size());
	return Loss::None;
}

}

bool Running() noexcept {
	return g_running.load(std::memory_order_relaxed);
}

void Start(RenderContext& resources) {
	if (Running()) return;
	g_resources = &resources;
	g_running.store(true);
}

void Stop() {
	if (!Running()) return;
	g_running.store(false);
	for (uint32_t i = 0; i < LiveCounters::Count; ++i)
		if (const auto n = LiveCounters::g_counts[i].load(std::memory_order_relaxed); n != 0)
			std::printf("Scout: %s %llu\n", LiveCounters::Names[i], static_cast<unsigned long long>(n));
	for (auto& entry: g_directory) delete entry.exchange(nullptr);
	for (auto* view: g_retired) delete view;
	g_retired.clear();
}

bool EvaluateAhead(const std::array<uint64_t, 3>& key, uint64_t key_hash, std::span<const uint32_t> gs_user,
                   std::span<const uint32_t> ps_user, Ticket& ticket) {
	static auto* const state = new State {};
	bool               made  = false;
	const auto*        view  = g_directory[key_hash & (DirectoryEntries - 1)].load(std::memory_order_seq_cst);
	if (view != nullptr && view->key == key) {
		made = Evaluate(*state, *view, gs_user, ps_user, ticket) == Loss::None;
	}
	Quiesce();
	return made;
}

void EnterSubmission(uint64_t sequence) {
	if (sequence == g_render_sequence) return;
	g_render_sequence = sequence;
	FreeRetired();
}

void NoteWrite(const void* address, uint32_t size) {
	NoteHostWrite(reinterpret_cast<uint64_t>(address), size);
}

void NoteHostWrite(uint64_t address, uint64_t size, bool write_back) {
	if (size == 0 || !Running()) return;
	if (write_back) LiveCounters::Add(LiveCounters::ScoutWriteBacks);
	const auto clock = g_write_clock.fetch_add(1, std::memory_order_acq_rel) + 1;
	auto&      entry = g_writes[clock % WriteEntries];
	for (auto old = entry.clock.load(std::memory_order_relaxed);;) {
		if ((old & HostWrite::Busy) != 0 || old >= clock) return;
		if (entry.clock.compare_exchange_weak(old, clock | HostWrite::Busy, std::memory_order_acquire,
		                                      std::memory_order_relaxed))
			break;
	}
	std::atomic_thread_fence(std::memory_order_release);
	entry.first.store(address >> 12u, std::memory_order_relaxed);
	entry.last.store((address + size - 1) >> 12u | (write_back ? HostWrite::WriteBack : 0), std::memory_order_relaxed);
	entry.clock.store(clock, std::memory_order_release);
}

bool WrittenSince(const Ticket& ticket, bool& write_back) {
	const auto now = g_write_clock.load(std::memory_order_acquire);
	if (now == ticket.written) return false;
	if (now - ticket.written >= WriteEntries) return true;
	auto&      cache = GetThreadWriteCache();
	if (now > cache.synced) {
		const uint64_t start = cache.synced + 1u;
		const uint64_t floor = now >= WriteEntries ? now - WriteEntries + 1u : uint64_t {1};
		uint64_t       c     = std::max(start, floor);
		if (c > start) {
			cache.synced = c - 1u;
		}
		for (; c <= now; ++c) {
			const auto& entry = g_writes[c % WriteEntries];
			const auto  seen  = entry.clock.load(std::memory_order_acquire);
			if (seen != c) {
				if ((seen & HostWrite::Busy) != 0u || seen < c) {
					break;
				}
				cache.entries[c % WriteEntries] = {0u, 0u, 0u};
				cache.blocks[(c >> WriteBlockShift) & (WriteBlocks - 1u)].valid = false;
				cache.synced = c;
				continue;
			}
			const auto first = entry.first.load(std::memory_order_relaxed);
			const auto last  = entry.last.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			const auto recheck = entry.clock.load(std::memory_order_relaxed);
			if (recheck != c) {
				if ((recheck & HostWrite::Busy) != 0u || recheck < c) {
					break;
				}
				cache.entries[c % WriteEntries] = {0u, 0u, 0u};
				cache.blocks[(c >> WriteBlockShift) & (WriteBlocks - 1u)].valid = false;
				cache.synced = c;
				continue;
			}
			cache.entries[c % WriteEntries] = {c, first, last};
			cache.synced = c;
			if ((c & (WriteBlockSize - 1u)) == WriteBlockSize - 1u) {
				const uint64_t block_first = c - (WriteBlockSize - 1u);
				auto&          block       = cache.blocks[(block_first >> WriteBlockShift) & (WriteBlocks - 1u)];
				uint64_t       min_first   = UINT64_MAX;
				uint64_t       max_last    = 0u;
				uint64_t       bloom       = 0u;
				bool           ok          = block_first != 0u;
				if (ok) {
					for (uint64_t k = block_first; k <= c; ++k) {
						const auto& ce = cache.entries[k % WriteEntries];
						if (ce.clock != k) {
							ok = false;
							break;
						}
						const uint64_t lp = ce.last & ~HostWrite::WriteBack;
						min_first         = std::min(min_first, ce.first);
						max_last          = std::max(max_last, lp);
						if (bloom != ~uint64_t {0}) {
							if (lp - ce.first < 16u) {
								for (uint64_t p = ce.first; p <= lp; ++p) {
									bloom |= WritePageBit(p);
								}
							} else {
								bloom = ~uint64_t {0};
							}
						}
					}
				}
				block = {block_first, min_first, max_last, bloom, ok};
			}
		}
	}
	const auto* pages            = Pages(ticket);
	uint64_t    ticket_bloom     = 0u;
	bool        has_ticket_bloom = false;
	const auto  check_entry      = [&](uint64_t first, uint64_t last) noexcept {
		const auto last_page = last & ~HostWrite::WriteBack;
		if (last_page < ticket.first_page || first > ticket.last_page) return false;
		for (uint32_t i = 0; i < ticket.pages; ++i) {
			const auto page = PageAt(pages, i);
			if (page > last_page) break;
			if (page >= first) {
				write_back = (last & HostWrite::WriteBack) != 0;
				return true;
			}
		}
		return false;
	};
	for (auto clock = ticket.written + 1; clock <= now;) {
		if (clock <= cache.synced) {
			if ((clock & (WriteBlockSize - 1u)) == 0u && clock + WriteBlockSize - 1u <= cache.synced &&
			    clock + WriteBlockSize - 1u <= now) {
				const auto& block = cache.blocks[(clock >> WriteBlockShift) & (WriteBlocks - 1u)];
				if (block.valid && block.first_clock == clock) {
					if (block.max_last < ticket.first_page || block.min_first > ticket.last_page) {
						clock += WriteBlockSize;
						continue;
					}
					if (block.bloom != ~uint64_t {0}) {
						if (!has_ticket_bloom) {
							for (uint32_t i = 0; i < ticket.pages; ++i) {
								ticket_bloom |= WritePageBit(PageAt(pages, i));
							}
							has_ticket_bloom = true;
						}
						if ((block.bloom & ticket_bloom) == 0u) {
							clock += WriteBlockSize;
							continue;
						}
					}
				}
			}
			const auto& ce = cache.entries[clock % WriteEntries];
			if (ce.clock != clock) return true;
			if (check_entry(ce.first, ce.last)) return true;
			++clock;
			continue;
		}
		const auto& entry = g_writes[clock % WriteEntries];
		if (entry.clock.load(std::memory_order_acquire) != clock) return true;
		const auto first = entry.first.load(std::memory_order_relaxed);
		const auto last  = entry.last.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		if (entry.clock.load(std::memory_order_relaxed) != clock) return true;
		if (check_entry(first, last)) return true;
		++clock;
	}
	return false;
}

uint64_t NextVersion() {
	return ++g_version;
}

void Publish(View* view, uint64_t key_hash) {
	if (auto* old = g_directory[key_hash & (DirectoryEntries - 1)].exchange(view, std::memory_order_seq_cst)) RetireView(old);
	FreeRetired();
}

void Retire(uint64_t key_hash, uint64_t version) {
	auto& entry = g_directory[key_hash & (DirectoryEntries - 1)];
	auto* view  = entry.load(std::memory_order_acquire);
	if (view != nullptr && view->version == version && entry.compare_exchange_strong(view, nullptr)) RetireView(view);
}

}
