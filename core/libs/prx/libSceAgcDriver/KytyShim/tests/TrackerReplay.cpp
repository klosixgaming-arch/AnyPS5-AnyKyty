#include "TrackerReplay.hpp"

#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/trackerTrace.h"

#include <x86intrin.h>

#if defined(_WIN32)
#include <shellapi.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace Libs::Graphics;
namespace TT = Libs::Graphics::TrackerTrace;

namespace {

constexpr uint8_t EvUpload   = 100;
constexpr uint8_t EvFatal    = 102;

constexpr const char* Implementation = "cpp";

bool g_hot = false;

void SetHotMode(bool enabled) {
	g_hot = enabled;
#if defined(_WIN32)
	if (_putenv_s("KYTY_HOT_PAGE_WRITE_WATCH", enabled ? "1" : "0") != 0) {
		throw std::runtime_error("cannot set hot page replay mode");
	}
#else
	if (setenv("KYTY_HOT_PAGE_WRITE_WATCH", enabled ? "1" : "0", 1) != 0) {
		throw std::runtime_error("cannot set hot page replay mode");
	}
#endif
}

struct Trace {
	const uint64_t* words = nullptr;
	size_t          count = 0;
	uint64_t        start = 0;
	uint64_t        version = 0;
	size_t          mapped_bytes = 0;
	bool            complete = false;

	Trace(const uint64_t* data, size_t word_count, size_t bytes): words(data), count(word_count), mapped_bytes(bytes) {}
	Trace(const Trace&) = delete;
	Trace& operator=(const Trace&) = delete;
	Trace(Trace&& other) noexcept
	    : words(std::exchange(other.words, nullptr)), count(other.count), start(other.start), version(other.version),
	      mapped_bytes(other.mapped_bytes),
	      complete(other.complete) {}
	~Trace() {
		if (words == nullptr) return;
#if defined(_WIN32)
		UnmapViewOfFile(words);
#else
		::munmap(const_cast<uint64_t*>(words), mapped_bytes);
#endif
	}
};

struct View {
	const uint64_t* base = nullptr;
	uint8_t         op   = 0;
	uint8_t         args = 0;
	uint8_t         results = 0;
	size_t          total   = 0;

	[[nodiscard]] uint32_t Tid() const { return static_cast<uint32_t>(base[1]); }
	[[nodiscard]] uint32_t Flags() const { return static_cast<uint32_t>(base[1] >> 32); }
	[[nodiscard]] uint64_t Seq() const { return base[2]; }
	[[nodiscard]] uint64_t Parent() const { return base[3]; }
	[[nodiscard]] uint64_t Start() const { return base[4]; }
	[[nodiscard]] uint64_t Duration() const { return base[5]; }
	[[nodiscard]] uint64_t Arg(size_t index) const { return index < args ? base[TT::RecordFixedWords + index] : 0; }
	[[nodiscard]] const uint64_t* Results() const { return base + TT::RecordFixedWords + args; }
	[[nodiscard]] const uint64_t* Events() const { return base + TT::RecordFixedWords + args + results; }
	[[nodiscard]] size_t EventWords() const { return total - TT::RecordFixedWords - args - results; }

	template <typename Func>
	void ForEachEvent(Func&& func) const {
		const auto* events = Events();
		const auto  size   = EventWords();
		for (size_t at = 0; at < size;) {
			const auto kind  = static_cast<uint8_t>(events[at]);
			const auto count = static_cast<size_t>((events[at] >> 8) & 0xFFu);
			if (at + 1 + count > size) break;
			func(kind, events + at + 1, count);
			at += 1 + count;
		}
	}
};

bool Valid(const uint64_t* record, size_t available) {
	const uint64_t header = record[0];
	if ((header & 0xFFu) != TT::RecordMagic) return false;
	const size_t total = (header >> 24) & 0xFFFFFFu;
	const size_t args = (header >> 16) & 0xFu;
	const size_t results = (header >> 20) & 0xFu;
	if (total < TT::RecordFixedWords + args + results || total > available) return false;
	for (size_t at = TT::RecordFixedWords + args + results; at < total;) {
		const auto event = record[at];
		const auto words = static_cast<size_t>((event >> 8) & 0xFFu);
		if ((event >> 16) != 0 || words > total - at - 1) return false;
		at += 1 + words;
	}
	uint64_t hash = 0x6A09E667F3BCC908ull;
	for (size_t index = 1; index < total; index++) hash = (hash ^ record[index]) * 0x100000001B3ull;
	return ((hash ^ (hash >> 32) ^ (hash >> 16)) & 0xFFFFu) == (header >> 48);
}

View Decode(const uint64_t* record) {
	const uint64_t header = record[0];
	return {.base    = record,
	        .op      = static_cast<uint8_t>(header >> 8),
	        .args    = static_cast<uint8_t>((header >> 16) & 0xFu),
	        .results = static_cast<uint8_t>((header >> 20) & 0xFu),
	        .total   = static_cast<size_t>((header >> 24) & 0xFFFFFFu)};
}

struct Index {
	std::vector<std::pair<uint64_t, uint64_t>>                top;
	std::vector<std::tuple<uint64_t, uint64_t, uint64_t>>     nested;
	uint64_t                                                  stop      = UINT64_MAX;
	uint64_t                                                  records   = 0;
	uint64_t                                                  skipped   = 0;
	uint64_t                                                  threads   = 0;
	uint64_t                                                  loose     = 0;
	uint64_t                                                  max_seq   = 0;
	uint64_t                                                  overflows = 0;
};

Trace MapTrace(const std::filesystem::path& path) {
#if defined(_WIN32)
	const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
	                                FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file == INVALID_HANDLE_VALUE) {
		std::fprintf(stderr, "cannot open tracker trace\n");
		std::exit(2);
	}
	LARGE_INTEGER size {};
	if (!GetFileSizeEx(file, &size) || size.QuadPart < 64 || (size.QuadPart & 7) != 0) {
		std::fprintf(stderr, "invalid tracker trace size\n");
		std::exit(2);
	}
	const HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
	if (mapping == nullptr) {
		std::fprintf(stderr, "cannot map tracker trace\n");
		std::exit(2);
	}
	const void* memory = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
	if (memory == nullptr) {
		std::fprintf(stderr, "cannot view tracker trace\n");
		std::exit(2);
	}
	const size_t bytes = static_cast<size_t>(size.QuadPart);
	CloseHandle(mapping);
	CloseHandle(file);
#else
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		std::fprintf(stderr, "cannot open tracker trace\n");
		std::exit(2);
	}
	struct stat st {};
	::fstat(fd, &st);
	if (st.st_size < 64 || (st.st_size & 7) != 0) {
		std::fprintf(stderr, "invalid tracker trace size\n");
		std::exit(2);
	}
	void* memory = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
	if (memory == MAP_FAILED) {
		std::fprintf(stderr, "cannot map tracker trace\n");
		std::exit(2);
	}
	::madvise(memory, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
	const size_t bytes = static_cast<size_t>(st.st_size);
	::close(fd);
#endif
	Trace trace(static_cast<const uint64_t*>(memory), bytes / 8, bytes);
	if (trace.count < 8 || trace.words[0] != TT::FileMagic ||
	    (trace.words[1] != 1 && trace.words[1] != TT::FileVersion) ||
	    trace.words[2] != TRACKER_PAGE_SIZE || trace.words[3] != TRACKER_REGION_SIZE) {
		std::fprintf(stderr, "invalid tracker trace format\n");
		std::exit(2);
	}
	if (trace.words[6] >= 64 && trace.words[6] <= bytes && (trace.words[6] & 7) == 0) {
		trace.count = static_cast<size_t>(trace.words[6] / 8);
		trace.complete = trace.words[6] == bytes;
	}
	trace.start = trace.words[5];
	trace.version = trace.words[1];
	return trace;
}

Index Scan(const Trace& trace, bool skip_gaps) {
	Index index;
	std::vector<uint64_t> seqs;
	for (size_t at = 8; at < trace.count;) {
		if (!Valid(trace.words + at, trace.count - at)) {
			index.skipped++;
			at++;
			continue;
		}
		const auto view = Decode(trace.words + at);
		index.records++;
		if (view.op == static_cast<uint8_t>(TT::Op::Thread)) {
			index.threads++;
		} else if (view.op == static_cast<uint8_t>(TT::Op::Standalone)) {
			index.loose++;
		} else {
			if ((view.Flags() & 2u) != 0) index.overflows++;
			seqs.push_back(view.Seq());
			if (view.Parent() == 0) {
				index.top.emplace_back(view.Seq(), at);
			} else {
				index.nested.emplace_back(view.Parent(), view.Seq(), at);
			}
		}
		at += view.total;
	}
	std::sort(index.top.begin(), index.top.end());
	std::sort(index.nested.begin(), index.nested.end());
	std::sort(seqs.begin(), seqs.end());
	index.max_seq = seqs.empty() ? 0 : seqs.back();
	if (!skip_gaps) {
		uint64_t expected = 1;
		for (const auto seq: seqs) {
			if (seq != expected) {
				index.stop = expected;
				break;
			}
			expected++;
		}
	}
	return index;
}

struct Frame {
	struct HotWatch {
		uint64_t begin = 0, end = 0;
		bool success = false;
	};
	struct HotCollect {
		uint64_t begin = 0, end = 0;
		bool strict = false, success = false;
		std::vector<uint64_t> pages;
	};
	View                  view;
	std::vector<uint64_t> out;
	std::vector<uint64_t> trace_events;
	std::vector<uint64_t> times;
	std::vector<uint8_t> protect_answers;
	std::vector<HotWatch> hot_watches;
	std::vector<HotCollect> hot_collects;
	std::vector<std::array<uint64_t, 2>> deferred_counts;
	std::vector<std::vector<std::array<uint64_t, 3>>> deferred_retained;
	size_t                time_at        = 0;
	size_t                protect_at     = 0;
	size_t                hot_watch_at   = 0;
	size_t                hot_collect_at = 0;
	size_t                deferred_at    = 0;
	bool                  instrumented   = false;
	bool                  ended          = false;
	bool                  internal       = false;
	uint32_t              ordinals[4]    = {};
};

class Driver {
public:
	Driver(const Trace& trace, const Index& index, FILE* out, bool bench, uint64_t limit, bool strict)
	    : m_trace(trace), m_index(index), m_out(out), m_bench(bench), m_limit(limit), m_strict(strict) {
		s_driver = this;
	}
	~Driver() {
		TT::g_enabled = false;
		s_driver = nullptr;
		MemoryTracker::DeferredProtects().clear();
		m_deferred_by_tid.clear();
		(void)m_tracker.release();
		(void)m_pages.release();
	}

	static Driver* s_driver;
	bool Legacy() const { return m_trace.version == 1; }

	uint64_t Now() {
		if (m_frames.empty()) {
			m_mismatches++;
			return m_trace.start;
		}
		auto& frame = *m_frames.back();
		if (frame.time_at < frame.times.size()) return frame.times[frame.time_at++];
		m_mismatches++;
		return frame.view.Start();
	}

	bool ProtectAnswer() {
		if (m_frames.empty()) {
			m_mismatches++;
			return true;
		}
		auto& frame = *m_frames.back();
		if (frame.protect_answers.empty()) return true;
		if (frame.protect_at == frame.protect_answers.size()) {
			m_mismatches++;
			return true;
		}
		return frame.protect_answers[frame.protect_at++] != 0;
	}

	bool HotWatch(uint64_t begin, uint64_t end) {
		if (m_frames.empty()) {
			m_mismatches++;
			return false;
		}
		auto& frame = *m_frames.back();
		if (frame.hot_watch_at == frame.hot_watches.size()) {
			m_mismatches++;
			return false;
		}
		const auto& answer = frame.hot_watches[frame.hot_watch_at++];
		if (answer.begin != begin || answer.end != end) m_mismatches++;
		return answer.success;
	}

	bool HotCollect(uint64_t begin, uint64_t end, void (*written)(void*, uint64_t, uint64_t), void* context, bool strict) {
		if (m_frames.empty()) {
			m_mismatches++;
			return false;
		}
		auto& frame = *m_frames.back();
		if (frame.hot_collect_at == frame.hot_collects.size()) {
			m_mismatches++;
			return false;
		}
		const auto& answer = frame.hot_collects[frame.hot_collect_at++];
		if (answer.begin != begin || answer.end != end || answer.strict != strict) m_mismatches++;
		for (const auto page: answer.pages) written(context, page, page + TRACKER_PAGE_SIZE);
		return answer.success;
	}

	uint64_t OnBegin(uint8_t op, const uint64_t* args, size_t count) {
		if (m_frames.empty()) OnFatal("tracker call outside replay");
		auto* frame = m_frames.back();
		if (frame->instrumented) {
			const auto parent = frame->view.Seq();
			auto it = std::lower_bound(m_index.nested.begin(), m_index.nested.end(),
			                           std::make_tuple(parent, uint64_t {0}, uint64_t {0}));
			while (it != m_index.nested.end() && std::get<0>(*it) == parent &&
			       m_consumed.contains(std::get<1>(*it))) ++it;
			if (it == m_index.nested.end() || std::get<0>(*it) != parent || std::get<1>(*it) >= m_index.stop) {
				OnFatal("unrecorded nested tracker call");
			}
			const auto seq = std::get<1>(*it);
			m_consumed.insert(seq);
			m_nested_done++;
			auto nested = std::make_unique<Frame>();
			nested->view = Decode(m_trace.words + std::get<2>(*it));
			nested->internal = true;
			PrepareFrame(*nested);
			frame = nested.get();
			m_internal_frames.push_back(std::move(nested));
			m_frames.push_back(frame);
		}
		frame->instrumented = true;
		const auto view = frame->view;
		if (view.Tid() != m_current_tid) m_mismatches++;
		if (view.op != op || view.args != count ||
		    view.Parent() !=
		    (m_frames.size() > 1 ? m_frames[m_frames.size() - 2]->view.Seq() : 0)) {
			m_mismatches++;
		}
		const bool pointer_argument = op == static_cast<uint8_t>(TT::Op::PageManagerCreate) ||
		                              op == static_cast<uint8_t>(TT::Op::PageManagerDestroy) ||
		                              op == static_cast<uint8_t>(TT::Op::TrackerCreate) ||
		                              op == static_cast<uint8_t>(TT::Op::TrackerDestroy);
		for (size_t index = pointer_argument ? 1 : 0; index < count && index < view.args; ++index) {
			if (args[index] != view.Arg(index)) m_mismatches++;
		}
		m_last_seq = view.Seq();
		return view.Seq();
	}

	void OnEnd(uint64_t seq, const uint64_t* results, size_t count) {
		if (m_frames.empty()) OnFatal("tracker call ended outside replay");
		auto& frame = *m_frames.back();
		const auto view = frame.view;
		const bool result_match = count == view.results && std::equal(results, results + count, view.Results());
		if (!frame.instrumented || frame.ended || seq != view.Seq() || !result_match) {
			m_mismatches++;
			std::fprintf(stderr, "[replay cpp] call result mismatch at seq %" PRIu64 " op %u\n", view.Seq(), view.op);
		}
		std::vector<uint64_t> expected;
		uint64_t next_window_ordinal[4] = {};
		view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t words_count) {
			if (kind == static_cast<uint8_t>(TT::Ev::Time)) return;
			if (kind == static_cast<uint8_t>(TT::Ev::Window)) {
				if (words_count != 3) {
					m_mismatches++;
					return;
				}
				const auto slot = words[0] & 0xFFu;
				const auto ordinal = words[0] >> 8;
				if (slot >= std::size(frame.ordinals) || ordinal >= frame.ordinals[slot] ||
				    ordinal < next_window_ordinal[slot] || words[1] == UINT64_MAX || words[2] < words[1]) {
					m_mismatches++;
					return;
				}
				next_window_ordinal[slot] = ordinal + 1;
				return;
			}
			expected.push_back(static_cast<uint64_t>(kind) | (static_cast<uint64_t>(words_count) << 8));
			expected.insert(expected.end(), words, words + words_count);
		});
		if (frame.trace_events != expected) {
			m_mismatches++;
			std::fprintf(stderr, "[replay cpp] call events mismatch at seq %" PRIu64 " op %u\n", view.Seq(), view.op);
		}
		if (frame.time_at != frame.times.size() || frame.protect_at != frame.protect_answers.size() ||
		    frame.hot_watch_at != frame.hot_watches.size() ||
		    frame.hot_collect_at != frame.hot_collects.size() || frame.deferred_at != frame.deferred_counts.size()) {
			m_mismatches++;
			std::fprintf(stderr, "[replay cpp] call inputs not consumed at seq %" PRIu64 " op %u\n", view.Seq(), view.op);
		}
		frame.ended = true;
		if (frame.internal) {
			RunOrphans(view);
			m_frames.pop_back();
			m_internal_frames.pop_back();
		}
	}

	uint64_t CurrentSeq() const { return m_last_seq; }

	void OnEvent(uint8_t kind, const uint64_t* words, size_t count) {
		if (m_frames.empty()) {
			m_loose++;
			return;
		}
		if (kind == static_cast<uint8_t>(TT::Ev::Time) || kind == static_cast<uint8_t>(TT::Ev::Window)) return;
		auto& events = m_frames.back()->trace_events;
		events.push_back(static_cast<uint64_t>(kind) | (static_cast<uint64_t>(count) << 8));
		if (count != 0) events.insert(events.end(), words, words + count);
	}

	void Emit(uint8_t kind, const uint64_t* words, size_t count) {
		if (m_frames.empty()) {
			m_loose++;
			return;
		}
		auto& out = m_frames.back()->out;
		out.push_back(static_cast<uint64_t>(kind) | (static_cast<uint64_t>(count) << 8));
		if (count != 0) out.insert(out.end(), words, words + count);
	}

	[[noreturn]] void OnFatal(std::string_view text) {
		std::vector<uint64_t> words((text.size() + 7) / 8, 0);
		std::memcpy(words.data(), text.data(), text.size());
		const uint64_t seq = m_frames.empty() ? 0 : m_frames.back()->view.Seq();
		std::fprintf(stderr, "[replay %s] fatal at seq %" PRIu64 ": %.*s\n", Implementation, seq, static_cast<int>(text.size()), text.data());
		if (!m_frames.empty()) {
			Emit(EvFatal, words.data(), std::min<size_t>(words.size(), 255));
			for (auto it = m_frames.rbegin(); it != m_frames.rend(); ++it) Write((*it)->view, (*it)->out);
		}
		if (m_out != nullptr) std::fflush(m_out);
		std::_Exit(3);
	}

	int Run() {
		if (Legacy()) {
			if (m_strict) throw std::runtime_error("strict replay of v1 tracker traces is unsupported; record a v2 trace");
			const auto validate_legacy = [&](uint64_t offset) {
				const auto op = Decode(m_trace.words + offset).op;
				if ((op >= 12 && op <= 15) || (op >= 60 && op <= 72)) {
					throw std::runtime_error("v1 tracker trace contains a v2 operation");
				}
			};
			for (const auto& [seq, offset]: m_index.top) validate_legacy(offset);
			for (const auto& [parent, seq, offset]: m_index.nested) validate_legacy(offset);
			std::fprintf(stderr, "[replay cpp] v1 trace uses best-effort replay without strict validation\n");
		}
		bool seen_hot_mode = false;
		bool hot_mode = false;
		const auto inspect_mode = [&](uint64_t offset) {
			const auto view = Decode(m_trace.words + offset);
			if (view.op != static_cast<uint8_t>(TT::Op::PageManagerCreate)) return;
			if (Legacy() ? view.args < 2 : view.results < 1) {
				m_mismatches++;
				return;
			}
			const bool enabled = Legacy() ? view.Arg(1) != 0 : view.Results()[0] != 0;
			if (seen_hot_mode && hot_mode != enabled) {
				throw std::runtime_error("tracker trace changes hot-page mode between PageManager instances");
			}
			hot_mode = enabled;
			seen_hot_mode = true;
		};
		for (const auto& [seq, offset]: m_index.top) inspect_mode(offset);
		for (const auto& [parent, seq, offset]: m_index.nested) inspect_mode(offset);
		if (Legacy() && hot_mode) throw std::runtime_error("v1 hot-page traces lack recorded write-watch decisions");
		SetHotMode(hot_mode);
		TT::g_enabled = !Legacy();
		const auto started = std::chrono::steady_clock::now();
		uint64_t   done    = 0;
		for (const auto& [seq, offset]: m_index.top) {
			if (seq >= m_index.stop || done >= m_limit) break;
			const auto view = Decode(m_trace.words + offset);
			if (m_bench) {
				const auto     t0 = __rdtsc();
				Execute(view);
				const uint64_t t1 = __rdtsc();
				auto&          stat = m_stats[view.op | ((view.Flags() & 1u) << 8)];
				stat.count++;
				stat.cycles += t1 - t0;
				stat.game_ns += view.Duration();
			} else {
				Execute(view);
			}
			done++;
		}
		m_orphans = std::count_if(m_index.nested.begin(), m_index.nested.end(), [&](const auto& entry) {
			return !m_consumed.contains(std::get<1>(entry));
		});
		const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
		Finish();
		if (Legacy()) {
			std::fprintf(stderr,
			             "[replay cpp] v1 best-effort: %" PRIu64 " detected mismatches, %" PRIu64
			             " skipped words, %" PRIu64 " unmatched nested records; results and events were not validated\n",
			             m_mismatches, m_index.skipped, m_orphans);
		}
		std::fprintf(stderr,
		             "[replay %s] %" PRIu64 " top-level calls, %" PRIu64 " nested, %" PRIu64 " children outside a callback window, %" PRIu64
		             " events outside a call, in %.2f s\n",
		             Implementation, done, m_nested_done, m_orphans, m_loose, seconds);
		if (m_bench) Report(seconds);
		return m_strict && (m_mismatches != 0 || m_unknown_regions != 0 || m_unknown_ops != 0 ||
		                    m_orphans != 0 || m_loose != 0 ||
		                    m_index.skipped != 0 || m_index.overflows != 0 || m_index.loose != 0 ||
		                    m_index.stop != UINT64_MAX ||
		                    !m_trace.complete) ? 1 : 0;
	}

private:
	struct Stat {
		uint64_t count = 0, cycles = 0, game_ns = 0;
	};

	void Write(const View& view, const std::vector<uint64_t>& out) {
		if (m_out == nullptr) return;
		const uint64_t header[] = {view.Seq(), static_cast<uint64_t>(view.op) | (static_cast<uint64_t>(out.size()) << 8)};
		std::fwrite(header, sizeof(header), 1, m_out);
		if (!out.empty()) std::fwrite(out.data(), 8, out.size(), m_out);
	}

	static uint64_t RegionIndexOf(RegionManager* region) {
#if defined(ANYPS5_KYTY_RUST_TRACKER)
		return kyty_tr_region_index(region);
#else
		return region->CpuAddress() / TRACKER_REGION_SIZE;
#endif
	}

	void SwitchThread(uint32_t tid) {
		if (tid == m_current_tid) return;
		auto& live = MemoryTracker::DeferredProtects();
		if (m_current_tid == 0 && !live.empty()) {
			m_mismatches++;
			live.clear();
		}
		if (m_current_tid != 0) live.swap(m_deferred_by_tid[m_current_tid]);
		live.swap(m_deferred_by_tid[tid]);
		m_current_tid = tid;
	}

	void RunWindow(Frame& frame, TT::Callback kind) {
		const auto ordinal = frame.ordinals[static_cast<size_t>(kind)]++;
		uint64_t   begin = 0, end = 0;
		bool       found = false;
		frame.view.ForEachEvent([&](uint8_t event, const uint64_t* words, size_t count) {
			if (found || event != static_cast<uint8_t>(TT::Ev::Window) || count != 3) return;
			if ((words[0] & 0xFFu) == static_cast<uint64_t>(kind) && (words[0] >> 8) == ordinal) {
				begin = words[1];
				end   = words[2];
				found = true;
			}
		});
		if (!found) return;
		if (begin == UINT64_MAX || end < begin) {
			m_mismatches++;
			return;
		}
		const auto parent = frame.view.Seq();
		auto       it     = std::lower_bound(m_index.nested.begin(), m_index.nested.end(), std::make_tuple(parent, begin + 1, uint64_t {0}));
		for (; it != m_index.nested.end() && std::get<0>(*it) == parent && std::get<1>(*it) <= end; ++it) {
			if (std::get<1>(*it) >= m_index.stop) break;
			if (!m_consumed.insert(std::get<1>(*it)).second) continue;
			m_nested_done++;
			Execute(Decode(m_trace.words + std::get<2>(*it)));
		}
	}

	void RunOrphans(const View& view) {
		const auto parent = view.Seq();
		auto       it     = std::lower_bound(m_index.nested.begin(), m_index.nested.end(), std::make_tuple(parent, uint64_t {0}, uint64_t {0}));
		for (; it != m_index.nested.end() && std::get<0>(*it) == parent; ++it) {
			if (m_consumed.contains(std::get<1>(*it))) continue;
			if (std::get<1>(*it) >= m_index.stop) break;
			m_orphans++;
		}
	}

	void Range(Frame& frame, uint64_t address, uint64_t size) {
		const uint64_t words[] = {address, size};
		if (!m_bench) Emit(static_cast<uint8_t>(TT::Ev::Range), words, 2);
		RunWindow(frame, TT::Callback::Range);
	}

	void Upload(Frame& frame) {
		if (!m_bench) Emit(EvUpload, nullptr, 0);
		auto& deferred = MemoryTracker::DeferredProtects();
		if (frame.deferred_at == frame.deferred_counts.size()) {
			m_mismatches++;
			return;
		}
		const auto index = frame.deferred_at++;
		const auto counts = frame.deferred_counts[index];
		const auto& retained = frame.deferred_retained[index];
		const auto before = deferred.size();
		if (before != counts[0]) m_mismatches++;
		const auto snapshot = deferred;
		for (const auto& item: deferred) m_regions[RegionIndexOf(item.manager)] = item.manager;
		const auto applied_before = m_applied_deferred.size();
		RunWindow(frame, TT::Callback::Upload);
		for (const auto& item: deferred) m_regions[RegionIndexOf(item.manager)] = item.manager;
		if (!retained.empty()) {
			if (counts[1] == 0 || counts[1] >= counts[0] || retained.size() != counts[1]) {
				m_mismatches++;
			} else {
				auto previous = std::move(deferred);
				deferred.clear();
				std::vector<bool> used(previous.size(), false);
				for (const auto& identity: retained) {
					size_t found = 0;
					while (found < previous.size() &&
					       (used[found] || RegionIndexOf(previous[found].manager) != identity[0] ||
					        previous[found].address != identity[1] || previous[found].size != identity[2])) found++;
					if (found == previous.size()) {
						m_mismatches++;
						continue;
					}
					used[found] = true;
					deferred.push_back(previous[found]);
				}
				std::map<std::array<uint64_t, 3>, size_t> removed;
				for (size_t at = 0; at < previous.size(); ++at) {
					if (used[at]) continue;
					const auto& item = previous[at];
					const auto identity = std::array<uint64_t, 3> {RegionIndexOf(item.manager), item.address, item.size};
					removed[identity]++;
				}
				for (size_t at = applied_before; at < m_applied_deferred.size(); ++at) {
					const auto it = removed.find(m_applied_deferred[at]);
					if (it != removed.end() && --it->second == 0) removed.erase(it);
				}
				for (const auto& [item, count]: removed) m_pending_deferred[item] += count;
			}
		} else if (deferred.size() != counts[1] && counts[1] == 0 && deferred.size() == before &&
		    std::equal(deferred.begin(), deferred.end(), snapshot.begin(), [](const auto& a, const auto& b) {
			    return a.manager == b.manager && a.address == b.address && a.size == b.size;
		    })) {
			std::map<std::array<uint64_t, 3>, size_t> remaining;
			for (const auto& item: snapshot) remaining[{RegionIndexOf(item.manager), item.address, item.size}]++;
			for (size_t index = applied_before; index < m_applied_deferred.size(); ++index) {
				const auto it = remaining.find(m_applied_deferred[index]);
				if (it == remaining.end()) {
					m_mismatches++;
					continue;
				}
				if (--it->second == 0) remaining.erase(it);
			}
			for (const auto& [item, count]: remaining) m_pending_deferred[item] += count;
			deferred.clear();
		}
		if (deferred.size() != counts[1]) {
			m_mismatches++;
			std::fprintf(stderr, "[replay cpp] deferred callback mismatch at seq %" PRIu64 "\n", frame.view.Seq());
		}
	}

	void PrepareFrame(Frame& frame) {
		size_t pending_hot_pages = 0;
		frame.view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
			if (pending_hot_pages != 0 && kind != static_cast<uint8_t>(TT::Ev::HotPage)) {
				m_mismatches++;
				pending_hot_pages = 0;
			}
			if (kind == static_cast<uint8_t>(TT::Ev::Time) && count >= 1) frame.times.push_back(words[0]);
			if (kind == static_cast<uint8_t>(TT::Ev::DeferredTaken)) {
				if (count == 2) {
					frame.deferred_counts.push_back({words[0], words[1]});
					frame.deferred_retained.emplace_back();
				}
				else m_mismatches++;
			}
			if (kind == static_cast<uint8_t>(TT::Ev::DeferredRetained)) {
				if (count == 3 && !frame.deferred_retained.empty()) {
					frame.deferred_retained.back().push_back({words[0], words[1], words[2]});
				} else {
					m_mismatches++;
				}
			}
			if (kind == static_cast<uint8_t>(TT::Ev::ProtectResult)) {
				if (count == 1) frame.protect_answers.push_back(words[0] != 0);
				else m_mismatches++;
			}
			if (kind == static_cast<uint8_t>(TT::Ev::HotWatch)) {
				if (count == 3) frame.hot_watches.push_back({words[0], words[1], words[2] != 0});
				else m_mismatches++;
			}
			if (kind == static_cast<uint8_t>(TT::Ev::HotCollect)) {
				if (count == 5) {
					frame.hot_collects.push_back({words[0], words[1], words[2] != 0, words[3] != 0, {}});
					pending_hot_pages = static_cast<size_t>(words[4]);
				} else {
					m_mismatches++;
				}
			}
			if (kind == static_cast<uint8_t>(TT::Ev::HotPage)) {
				if (count == 1 && pending_hot_pages != 0 && !frame.hot_collects.empty()) {
					const auto& collect = frame.hot_collects.back();
					if ((words[0] & (TRACKER_PAGE_SIZE - 1)) != 0 || words[0] < collect.begin ||
					    words[0] > collect.end || collect.end - words[0] < TRACKER_PAGE_SIZE) {
						m_mismatches++;
					} else {
						frame.hot_collects.back().pages.push_back(words[0]);
					}
					pending_hot_pages--;
				} else {
					m_mismatches++;
				}
			}
		});
		if (pending_hot_pages != 0) m_mismatches++;
	}

	void Execute(const View& view) {
		if (m_frames.empty()) SwitchThread(view.Tid());
		else if (view.Tid() != m_current_tid) m_mismatches++;
		auto frame  = std::make_unique<Frame>();
		frame->view = view;
		PrepareFrame(*frame);
		m_frames.push_back(frame.get());
		auto& f = *frame;
		Dispatch(f);
		if (!Legacy() && (!f.instrumented || !f.ended)) m_mismatches++;
		RunOrphans(view);
		if (f.hot_watch_at != f.hot_watches.size() || f.hot_collect_at != f.hot_collects.size()) m_mismatches++;
		if (f.deferred_at != f.deferred_counts.size()) m_mismatches++;
		if (m_strict && !m_bench) {
			std::vector<std::array<uint64_t, 2>> expected;
			view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
				if (kind == static_cast<uint8_t>(TT::Ev::Range) && count == 2) expected.push_back({words[0], words[1]});
			});
			std::vector<std::array<uint64_t, 2>> actual;
			for (size_t at = f.out.empty() ? 0 : 1 + f.out[0]; at < f.out.size();) {
				const auto kind = static_cast<uint8_t>(f.out[at]);
				const auto count = static_cast<size_t>((f.out[at] >> 8) & 0xFFu);
				if (at + 1 + count > f.out.size()) break;
				if (kind == static_cast<uint8_t>(TT::Ev::Range) && count == 2) actual.push_back({f.out[at + 1], f.out[at + 2]});
				at += 1 + count;
			}
			if (expected != actual) {
				std::fprintf(stderr, "[replay cpp] range callback mismatch at seq %" PRIu64 " op %u\n", view.Seq(), view.op);
				m_mismatches++;
			}
		}
		m_frames.pop_back();
		if (m_frames.empty()) m_applied_deferred.clear();
		if (!m_bench) Write(view, f.out);
	}

	void Dispatch(Frame& f) {
		const auto& v = f.view;
		using Op      = TT::Op;
		std::vector<uint64_t> results;
		switch (static_cast<Op>(v.op)) {
			case Op::PageManagerCreate:
				if (m_pages != nullptr) OnFatal("overlapping PageManager instances cannot be replayed");
				m_page_id = v.Arg(0);
				m_pages = std::make_unique<PageManager>();
				if (!Legacy()) results = {g_hot};
				break;
			case Op::PageManagerDestroy:
				if (m_pages == nullptr || v.Arg(0) != m_page_id) OnFatal("PageManager destroy identity mismatch");
				m_pages.reset();
				m_page_id = 0;
				break;
			case Op::ReadGranules: (void)m_pages->ReadGranules(); break;
			case Op::HotPagesEnabled: results = {PageManager::HotPagesEnabled()}; break;
			case Op::ReapplyProtection: m_pages->ReapplyProtection(v.Arg(0), v.Arg(1)); break;
			case Op::HasReadWatchers: results = {m_pages->HasReadWatchers(v.Arg(0), v.Arg(1))}; break;
			case Op::IsWatched: results = {m_pages->IsWatched(v.Arg(0))}; break;
			case Op::WatchedSpan: {
				uint64_t   first = 0, end = 0;
				const bool any   = m_pages->WatchedSpan(v.Arg(0), v.Arg(1), &first, &end);
				results          = {any, any ? first : 0, any ? end : 0};
				break;
			}
			case Op::AllowExecute: results = {m_pages->AllowExecute(v.Arg(0))}; break;
			case Op::UpdatePageWatchers: {
				const bool track = v.Arg(2) != 0, read = v.Arg(3) != 0;
				if (track && read) m_pages->UpdatePageWatchers<true, true>(v.Arg(0), v.Arg(1));
				if (track && !read) m_pages->UpdatePageWatchers<true, false>(v.Arg(0), v.Arg(1));
				if (!track && read) m_pages->UpdatePageWatchers<false, true>(v.Arg(0), v.Arg(1));
				if (!track && !read) m_pages->UpdatePageWatchers<false, false>(v.Arg(0), v.Arg(1));
				break;
			}
			case Op::UpdatePageWatchersForRegion: {
				constexpr size_t Words = TRACKER_REGION_PAGES / 64;
				std::array<uint64_t, Words> before {};
				std::array<uint64_t, Words> after {};
				uint32_t masks = 0;
				v.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
					if (kind != static_cast<uint8_t>(TT::Ev::Bits) || count != Words) return;
					std::copy_n(words, Words, masks++ == 0 ? before.begin() : after.begin());
				});
				if (masks == 0) {
					m_mismatches++;
					break;
				}
				RegionBits mask;
				for (size_t word = 0; word < Words; ++word) {
					for (size_t bit = 0; bit < 64; ++bit) {
						if ((before[word] & (uint64_t {1} << bit)) != 0) mask.Set(word * 64 + bit);
					}
				}
				std::vector<PageManager::DeferredRange> deferred;
				auto* sink = v.Arg(3) != 0 ? &deferred : nullptr;
				if (v.Arg(1) != 0 && v.Arg(2) != 0) m_pages->UpdatePageWatchersForRegion<true, true>(v.Arg(0), mask, sink);
				if (v.Arg(1) != 0 && v.Arg(2) == 0) m_pages->UpdatePageWatchersForRegion<true, false>(v.Arg(0), mask, sink);
				if (v.Arg(1) == 0 && v.Arg(2) != 0) m_pages->UpdatePageWatchersForRegion<false, true>(v.Arg(0), mask, sink);
				if (v.Arg(1) == 0 && v.Arg(2) == 0) m_pages->UpdatePageWatchersForRegion<false, false>(v.Arg(0), mask, sink);
				if (masks > 1 && m_strict) {
					for (size_t word = 0; word < Words; ++word) {
						uint64_t actual = 0;
						for (size_t bit = 0; bit < 64; ++bit) actual |= uint64_t {mask.Get(word * 64 + bit)} << bit;
						if (actual != after[word]) m_mismatches++;
					}
				}
				break;
			}
			case Op::HasHotPages: results = {m_pages->HasHotPages()}; break;
			case Op::NoteWriteFault: m_pages->NoteWriteFault(v.Arg(0)); break;
			case Op::CollectHotPageWrites:
				m_pages->CollectHotPageWrites(
				    [](void* context, uint64_t begin, uint64_t end) {
					    auto& self = *static_cast<Driver*>(context);
					    self.Range(*self.m_frames.back(), begin, end - begin);
				    },
				    this, v.Arg(0), v.Arg(1));
				break;
			case Op::ForgetHotPages: m_pages->ForgetHotPages(v.Arg(0), v.Arg(1)); break;
			case Op::TrackerCreate:
				if (m_tracker != nullptr || m_pages == nullptr) OnFatal("overlapping MemoryTracker instances cannot be replayed");
				m_tracker_id = v.Arg(0);
				m_regions.clear();
				m_tracker = std::make_unique<MemoryTracker>(*m_pages);
				break;
			case Op::TrackerDestroy:
				if (m_tracker == nullptr || v.Arg(0) != m_tracker_id) OnFatal("MemoryTracker destroy identity mismatch");
				if (!MemoryTracker::DeferredProtects().empty()) m_mismatches++;
				MemoryTracker::DeferredProtects().clear();
				for (auto& [tid, pending]: m_deferred_by_tid) {
					if (!pending.empty()) m_mismatches++;
					pending.clear();
				}
				if (!m_pending_deferred.empty()) m_mismatches++;
				m_pending_deferred.clear();
				m_tracker.reset();
				m_tracker_id = 0;
				m_regions.clear();
				break;
			case Op::IsRegionCpuModified: results = {m_tracker->IsRegionCpuModified(v.Arg(0), v.Arg(1))}; break;
			case Op::IsRegionGpuModified: results = {m_tracker->IsRegionGpuModified(v.Arg(0), v.Arg(1))}; break;
			case Op::MayBeGpuModified: results = {m_tracker->MayBeGpuModified(v.Arg(0), v.Arg(1))}; break;
			case Op::MarkRegionAsCpuModified: m_tracker->MarkRegionAsCpuModified(v.Arg(0), v.Arg(1)); break;
			case Op::UnmarkRegionAsGpuModified: m_tracker->UnmarkRegionAsGpuModified(v.Arg(0), v.Arg(1)); break;
			case Op::InvalidateRegion:
				m_tracker->InvalidateRegion(v.Arg(0), v.Arg(1), [&] {
					if (!m_bench) Emit(static_cast<uint8_t>(TT::Ev::Flush), nullptr, 0);
					RunWindow(f, TT::Callback::Flush);
				});
				break;
			case Op::ForEachDownloadRange: {
				const auto func = [&](uint64_t address, uint64_t bytes) noexcept { Range(f, address, bytes); };
				if (v.Arg(2) != 0) {
					m_tracker->ForEachDownloadRange<true>(v.Arg(0), v.Arg(1), func);
				} else {
					m_tracker->ForEachDownloadRange<false>(v.Arg(0), v.Arg(1), func);
				}
				break;
			}
			case Op::RegionKeptSync: results = {m_tracker->RegionKeptSync(v.Arg(0))}; break;
			case Op::NoteGuestWriteFault: m_tracker->NoteGuestWriteFault(v.Arg(0)); break;
			case Op::OpenWriteBlock: {
				const auto probe = m_tracker->OpenWriteBlock(v.Arg(0), v.Arg(1), v.Arg(2) != 0);
				results          = {probe.opened, probe.gpu, probe.tracked};
				break;
			}
			case Op::FaultWrite: {
				const auto probe = m_tracker->FaultWrite(v.Arg(0), v.Arg(1), v.Arg(2) != 0, v.Arg(3));
				results = {probe.opened, probe.gpu, probe.tracked, probe.done};
				break;
			}
			case Op::FaultWriteSpan: {
				const auto probe =
				    m_tracker->FaultWriteSpan(v.Arg(0), v.Arg(1), v.Arg(2), v.Arg(3), v.Arg(4) != 0, v.Arg(5));
				results = {probe.opened, probe.gpu, probe.tracked, probe.done};
				break;
			}
			case Op::WriteFaultFindsOpen: {
				bool gpu = false;
				const bool found = m_tracker->WriteFaultFindsOpen(v.Arg(0), v.Arg(1), v.Arg(2) != 0, v.Arg(3), &gpu);
				results = {found, gpu};
				break;
			}
			case Op::WriteFaultFindsOpenSpan: {
				bool gpu = false;
				const bool found = m_tracker->WriteFaultFindsOpenSpan(v.Arg(0), v.Arg(1), v.Arg(2), v.Arg(3),
				                                                      v.Arg(4) != 0, v.Arg(5), &gpu);
				results = {found, gpu};
				break;
			}
			case Op::EverGpuWritten: results = {m_tracker->EverGpuWritten(v.Arg(0), v.Arg(1))}; break;
			case Op::TouchesCommandMemory: results = {m_tracker->TouchesCommandMemory(v.Arg(0), v.Arg(1))}; break;
			case Op::MarkCommandBlocks: m_tracker->MarkCommandBlocks(v.Arg(0), v.Arg(1)); break;
			case Op::MarkSegmentBlocks: m_tracker->MarkSegmentBlocks(v.Arg(0), v.Arg(1)); break;
			case Op::ForgetCommandBlocks: m_tracker->ForgetCommandBlocks(v.Arg(0), v.Arg(1)); break;
			case Op::IsCommandBlock: results = {m_tracker->IsCommandBlock(v.Arg(0))}; break;
			case Op::IsSegmentBlock: results = {m_tracker->IsSegmentBlock(v.Arg(0))}; break;
			case Op::MarkRegionAsCpuModifiedUnlessGpuDirty:
				m_tracker->MarkRegionAsCpuModifiedUnlessGpuDirty(v.Arg(0), v.Arg(1));
				break;
			case Op::TakeKeptPages: results = {m_tracker->TakeKeptPages()}; break;
			case Op::RegionCpuDirtyEpoch: results = {m_tracker->RegionCpuDirtyEpoch(v.Arg(0))}; break;
			case Op::CpuModificationEpoch: results = {m_tracker->CpuModificationEpoch(v.Arg(0), v.Arg(1))}; break;
			case Op::DeferredProtectionPending: results = {m_tracker->DeferredProtectionPending(v.Arg(0))}; break;
			case Op::NoteHostWrite: m_tracker->NoteHostWrite(v.Arg(0), v.Arg(1)); break;
			case Op::RegionGpuCleanEpoch: results = {m_tracker->RegionGpuCleanEpoch(v.Arg(0))}; break;
			case Op::ForEachCpuDirtySpan:
				m_tracker->ForEachCpuDirtySpan(v.Arg(0), v.Arg(1), v.Arg(2), [&](uint64_t address, uint64_t bytes) { Range(f, address, bytes); });
				break;
			case Op::CopyRegionCpuDirty: {
				RegionBits pages;
				const bool any = m_tracker->CopyRegionCpuDirty(v.Arg(0), pages);
				results        = {any};
				if (any && !m_bench) {
					uint64_t words[TRACKER_REGION_PAGES / 64];
					for (size_t word = 0; word < TRACKER_REGION_PAGES / 64; word++) {
						words[word] = 0;
						for (size_t bit = 0; bit < 64; bit++) words[word] |= uint64_t {pages.Get(word * 64 + bit)} << bit;
					}
					Emit(static_cast<uint8_t>(TT::Ev::Bits), words, TRACKER_REGION_PAGES / 64);
				}
				break;
			}
			case Op::ConsumeCpuWrites:
				m_tracker->ConsumeCpuWrites(static_cast<CpuWriteConsumer>(v.Arg(0)), v.Arg(1), v.Arg(2),
				                            [&](uint64_t address, uint64_t bytes) { Range(f, address, bytes); });
				break;
			case Op::MarkRegionAsGpuModifiedUnlessCpuDirty:
				m_tracker->MarkRegionAsGpuModifiedUnlessCpuDirty(v.Arg(0), v.Arg(1), [&](uint64_t address, uint64_t bytes) { Range(f, address, bytes); });
				break;
			case Op::ForEachUploadRange: {
				std::unique_ptr<MemoryTracker::UploadScope> scope;
				if (v.Arg(4) != 0) scope = std::make_unique<MemoryTracker::UploadScope>();
				m_tracker->ForEachUploadRange(
				    v.Arg(0), v.Arg(1), v.Arg(2) != 0, [&](uint64_t address, uint64_t bytes) noexcept { Range(f, address, bytes); },
				    [&]() noexcept { Upload(f); }, static_cast<uint32_t>(v.Arg(3)));
				break;
			}
			case Op::ForEachUploadRanges: {
				std::vector<std::pair<uint64_t, uint64_t>> ranges;
				v.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
					if (kind == static_cast<uint8_t>(TT::Ev::ArgRange) && count >= 2) ranges.emplace_back(words[0], words[1]);
				});
				std::unique_ptr<MemoryTracker::UploadScope> scope;
				if (v.Arg(2) != 0) scope = std::make_unique<MemoryTracker::UploadScope>();
				m_tracker->ForEachUploadRanges(
				    ranges,
				    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
					    const uint64_t words[] = {index, address, bytes};
					    if (!m_bench) Emit(static_cast<uint8_t>(TT::Ev::IndexedRange), words, 3);
					    RunWindow(f, TT::Callback::Range);
				    },
				    [&]() noexcept { Upload(f); }, static_cast<uint32_t>(v.Arg(1)));
				break;
			}
			case Op::ApplyDeferredProtection: {
				const std::array<uint64_t, 3> item {v.Arg(0), v.Arg(1), v.Arg(2)};
				const auto& local = MemoryTracker::DeferredProtects();
				const bool local_item = v.Parent() != 0 && std::any_of(local.begin(), local.end(), [&](const auto& candidate) {
					return RegionIndexOf(candidate.manager) == item[0] && candidate.address == item[1] && candidate.size == item[2];
				});
				if (!local_item) {
					const auto pending = m_pending_deferred.find(item);
					if (pending == m_pending_deferred.end()) {
						m_mismatches++;
					} else if (--pending->second == 0) {
						m_pending_deferred.erase(pending);
					}
				}
				const auto it = m_regions.find(v.Arg(0));
				if (it == m_regions.end()) {
					m_unknown_regions++;
					break;
				}
				it->second->ApplyDeferredProtection(v.Arg(1), v.Arg(2));
				if (local_item) m_applied_deferred.push_back(item);
				break;
			}
			case Op::CpuDirtyEpoch: results = {RegionManager::CpuDirtyEpoch()}; break;
			case Op::GpuCleanEpoch: results = {RegionManager::GpuCleanEpoch()}; break;
			case Op::TakeOpenedUploadBytes: results = {RegionManager::TakeOpenedUploadBytes()}; break;
			case Op::TakeWrittenUploadStats: {
				const auto stats = MemoryTracker::TakeWrittenUploadStats();
				results = {stats.uploads, stats.again, stats.locked};
				break;
			}
			default: m_unknown_ops++; break;
		}
		const bool digest_result = v.op == static_cast<uint8_t>(Op::PageManagerDestroy) ||
		                           v.op == static_cast<uint8_t>(Op::TrackerDestroy);
		if (m_strict && !digest_result && (results.size() != v.results ||
		                 !std::equal(results.begin(), results.end(), v.Results(), v.Results() + v.results))) {
			std::fprintf(stderr, "[replay cpp] result mismatch at seq %" PRIu64 " op %u\n", v.Seq(), v.op);
			m_mismatches++;
		}
		if (!m_bench) {
			std::vector<uint64_t> merged;
			merged.reserve(1 + results.size() + f.out.size());
			merged.push_back(results.size());
			merged.insert(merged.end(), results.begin(), results.end());
			merged.insert(merged.end(), f.out.begin(), f.out.end());
			f.out.swap(merged);
		}
	}

	void Finish() {
		if (m_out != nullptr) std::fflush(m_out);
		if (!m_pending_deferred.empty()) m_mismatches++;
		if (m_unknown_regions != 0 || m_unknown_ops != 0) {
			std::fprintf(stderr, "[replay %s] %" PRIu64 " deferred applications to a region never deferred, %" PRIu64 " unknown calls\n",
			             Implementation, m_unknown_regions, m_unknown_ops);
		}
		if (m_strict && (m_mismatches != 0 || m_index.skipped != 0 || m_index.overflows != 0 ||
		                 m_index.loose != 0 || m_orphans != 0 || m_loose != 0 || m_index.stop != UINT64_MAX)) {
			std::fprintf(stderr,
			             "[replay cpp] strict failures: %" PRIu64 " mismatches, %" PRIu64 " skipped words, %" PRIu64
			             " overflows, %" PRIu64 " standalone events, %" PRIu64 " orphaned calls, %" PRIu64
			             " replay events outside calls, first missing sequence %" PRIu64 "\n",
			             m_mismatches, m_index.skipped, m_index.overflows, m_index.loose, m_orphans, m_loose,
			             m_index.stop == UINT64_MAX ? 0 : m_index.stop);
		}
	}

	void Report(double seconds) {
		const auto t0 = std::chrono::steady_clock::now();
		const auto c0 = __rdtsc();
		std::this_thread::sleep_for(std::chrono::milliseconds(200));
		const auto c1 = __rdtsc();
		const auto ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
		const auto ghz = static_cast<double>(c1 - c0) / ns;
		std::printf("{\"implementation\": \"%s\", \"seconds\": %.3f, \"tsc_ghz\": %.4f, \"ops\": [", Implementation, seconds, ghz);
		bool first = true;
		for (const auto& [key, stat]: m_stats) {
			std::printf("%s{\"op\": %u, \"fault\": %u, \"count\": %" PRIu64 ", \"ns\": %.1f, \"game_ns\": %.1f}", first ? "" : ", ", key & 0xFFu,
			            key >> 8, stat.count, static_cast<double>(stat.cycles) / ghz / static_cast<double>(stat.count),
			            static_cast<double>(stat.game_ns) / static_cast<double>(stat.count));
			first = false;
		}
		std::printf("]}\n");
	}

	const Trace&                              m_trace;
	const Index&                              m_index;
	FILE*                                     m_out;
	bool                                      m_bench;
	uint64_t                                  m_limit;
	bool                                      m_strict;
	std::vector<Frame*>                       m_frames;
	std::vector<std::unique_ptr<Frame>>       m_internal_frames;
	std::unordered_set<uint64_t>             m_consumed;
	std::unordered_map<uint32_t, std::vector<MemoryTracker::DeferredProtect>> m_deferred_by_tid;
	uint32_t                                  m_current_tid = 0;
	std::unique_ptr<PageManager>              m_pages;
	std::unique_ptr<MemoryTracker>            m_tracker;
	uint64_t                                  m_page_id = 0;
	uint64_t                                  m_tracker_id = 0;
	std::unordered_map<uint64_t, RegionManager*> m_regions;
	std::vector<std::array<uint64_t, 3>>       m_applied_deferred;
	std::map<std::array<uint64_t, 3>, size_t>   m_pending_deferred;

private:
	std::map<uint32_t, Stat>                  m_stats;
	uint64_t                                  m_nested_done     = 0;
	uint64_t                                  m_orphans         = 0;
	uint64_t                                  m_loose           = 0;
	uint64_t                                  m_unknown_regions = 0;
	uint64_t                                  m_unknown_ops     = 0;
	uint64_t                                  m_mismatches      = 0;
	uint64_t                                  m_last_seq        = 0;
};

Driver* Driver::s_driver = nullptr;

}

namespace Replay {

bool Active() {
	return Driver::s_driver != nullptr;
}

uint64_t OnBegin(uint8_t op, const uint64_t* args, size_t count) {
	return Driver::s_driver->OnBegin(op, args, count);
}

void OnEnd(uint64_t seq, const uint64_t* results, size_t count) {
	Driver::s_driver->OnEnd(seq, results, count);
}

uint64_t CurrentSeq() {
	return Driver::s_driver->CurrentSeq();
}

uint64_t Now() {
	return Driver::s_driver != nullptr ? Driver::s_driver->Now() : 0;
}

bool ProtectAnswer() {
	return Driver::s_driver != nullptr ? Driver::s_driver->ProtectAnswer() : true;
}

void OnEvent(uint8_t kind, const uint64_t* words, size_t count) {
	if (Driver::s_driver != nullptr) Driver::s_driver->OnEvent(kind, words, count);
}

void OnFatal(std::string_view text) {
	if (Driver::s_driver != nullptr) Driver::s_driver->OnFatal(text);
	std::_Exit(3);
}

bool HotAvailable() {
	return g_hot;
}

bool HotWatch(uint64_t begin, uint64_t end) {
	return Driver::s_driver != nullptr ? Driver::s_driver->HotWatch(begin, end) : g_hot;
}

void HotUnwatch(uint64_t, uint64_t) {}

bool HotCollect(uint64_t begin, uint64_t end, void (*written)(void*, uint64_t, uint64_t), void* context, bool strict) {
	if (Driver::s_driver != nullptr) return Driver::s_driver->HotCollect(begin, end, written, context, strict);
	if (!g_hot) return false;
	for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
		written(context, page, page + TRACKER_PAGE_SIZE);
	}
	return true;
}

}

namespace {

constexpr uint64_t FixtureAddress = 0x2'0000'0000ull;

void Require(bool condition, const char* message) {
	if (!condition) throw std::runtime_error(message);
}

void CaptureFixture() {
	PageManager pages;
	MemoryTracker tracker(pages);
	const uint64_t size = TRACKER_PAGE_SIZE;
	Require(tracker.IsRegionCpuModified(FixtureAddress, size), "initial CPU dirty state is wrong");
	Require(!tracker.MayBeGpuModified(FixtureAddress, size), "initial GPU dirty state is wrong");
	tracker.ForEachUploadRange(FixtureAddress, size, false, [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
	Require(!tracker.IsRegionCpuModified(FixtureAddress, size), "upload did not clear CPU dirty state");
	tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(FixtureAddress, size, [](uint64_t, uint64_t) {});
	Require(tracker.IsRegionGpuModified(FixtureAddress, size), "GPU write was not tracked");
	uint64_t downloaded = 0;
	tracker.ForEachDownloadRange<true>(FixtureAddress, size, [&](uint64_t address, uint64_t bytes) noexcept {
		if (address == FixtureAddress && bytes == size) downloaded++;
	});
	Require(downloaded == 1 && !tracker.IsRegionGpuModified(FixtureAddress, size), "GPU download did not clear dirty state");
	tracker.MarkRegionAsCpuModified(FixtureAddress, size);
	Require(tracker.IsRegionCpuModified(FixtureAddress, size), "CPU write was not tracked");
	Require(!tracker.IsRegionGpuModified(FixtureAddress, size), "CPU and GPU dirty state overlap");
	Require(!pages.IsWatched(FixtureAddress) && !pages.HasHotPages() &&
	        !tracker.DeferredProtectionPending(FixtureAddress), "cold fixture final watch or deferred state is wrong");
}

void CaptureHotFixture() {
	PageManager pages;
	MemoryTracker tracker(pages);
	const uint64_t size = TRACKER_PAGE_SIZE;
	pages.UpdatePageWatchers<true, false>(FixtureAddress, size);
	bool promoted = false;
	uint64_t collected = 0;
	tracker.ForEachUploadRange(FixtureAddress, size, false, [](uint64_t, uint64_t) noexcept {}, [&]() noexcept {
		pages.NoteWriteFault(FixtureAddress);
		pages.NoteWriteFault(FixtureAddress);
		promoted = pages.HasHotPages();
		pages.CollectHotPageWrites(
		    [](void* context, uint64_t begin, uint64_t end) {
			    if (begin == FixtureAddress && end == FixtureAddress + TRACKER_PAGE_SIZE) {
				    ++*static_cast<uint64_t*>(context);
			    }
		    },
		    &collected, FixtureAddress, size);
	});
	Require(promoted && collected == 1, "hot page promotion or collection failed");
	pages.ForgetHotPages(FixtureAddress, size);
	Require(!pages.HasHotPages(), "hot page remained after forget");
	for (unsigned attempt = 0; attempt < 4 && pages.IsWatched(FixtureAddress); ++attempt) {
		pages.UpdatePageWatchers<false, false>(FixtureAddress, size);
	}
	Require(!pages.IsWatched(FixtureAddress), "hot fixture left a watched page");
	const bool cpu = tracker.IsRegionCpuModified(FixtureAddress, size);
	const bool gpu = tracker.IsRegionGpuModified(FixtureAddress, size);
	Require(!(cpu && gpu) && !gpu && !tracker.DeferredProtectionPending(FixtureAddress) && !pages.HasHotPages(),
	        "hot fixture final dirty, deferred or hot state is wrong");
}

void CaptureDeferredFixture() {
	PageManager pages;
	MemoryTracker tracker(pages);
	const uint64_t size = TRACKER_PAGE_SIZE;
	uint64_t taken = 0;
	{
		MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRange(FixtureAddress, size, false, [](uint64_t, uint64_t) noexcept {}, [&]() noexcept {
			auto& deferred = MemoryTracker::DeferredProtects();
			taken = deferred.size();
			for (const auto& item: deferred) item.manager->ApplyDeferredProtection(item.address, item.size);
			deferred.clear();
		});
	}
	Require(taken != 0 && !tracker.DeferredProtectionPending(FixtureAddress),
	        "deferred protections were not applied by the callback");
	Require(!tracker.IsRegionCpuModified(FixtureAddress, size) &&
	        !tracker.IsRegionGpuModified(FixtureAddress, size) && !pages.HasHotPages(),
	        "deferred fixture final dirty or hot state is wrong");
	for (unsigned attempt = 0; attempt < 4 && pages.IsWatched(FixtureAddress); ++attempt) {
		pages.UpdatePageWatchers<false, false>(FixtureAddress, size);
	}
	Require(!pages.IsWatched(FixtureAddress), "deferred fixture left a watched page");
}

void CapturePartialDeferredFixture(bool queue_removed) {
	PageManager pages;
	MemoryTracker tracker(pages);
	const std::array<std::pair<uint64_t, uint64_t>, 2> ranges {{
	    {FixtureAddress, TRACKER_PAGE_SIZE},
	    {FixtureAddress + TRACKER_REGION_SIZE, TRACKER_PAGE_SIZE},
	}};
	bool saw_two = false;
	MemoryTracker::DeferredProtect queued;
	{
		MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRanges(ranges, [](size_t, uint64_t, uint64_t) noexcept {}, [&]() noexcept {
			auto& deferred = MemoryTracker::DeferredProtects();
			saw_two = deferred.size() == 2;
			if (!saw_two) return;
			const auto item = deferred.back();
			if (queue_removed) queued = item;
			else item.manager->ApplyDeferredProtection(item.address, item.size);
			deferred.pop_back();
		});
	}
	Require(saw_two, "partial deferred fixture did not create two protections");
	if (queue_removed) {
		Require(tracker.DeferredProtectionPending(ranges[1].first),
		        "partial deferred fixture did not retain the queued protection");
		queued.manager->ApplyDeferredProtection(queued.address, queued.size);
	}
	for (const auto& [address, size]: ranges) {
		Require(!tracker.DeferredProtectionPending(address) && !tracker.IsRegionCpuModified(address, size) &&
		        !tracker.IsRegionGpuModified(address, size) && !pages.HasHotPages(),
		        "partial deferred fixture final state is wrong");
		for (unsigned attempt = 0; attempt < 4 && pages.IsWatched(address); ++attempt) {
			pages.UpdatePageWatchers<false, false>(address, size);
		}
		Require(!pages.IsWatched(address), "partial deferred fixture left a watched page");
	}
}

void CaptureQueuedDeferredFixture(bool apply) {
	PageManager pages;
	MemoryTracker tracker(pages);
	std::vector<MemoryTracker::DeferredProtect> queued;
	{
		MemoryTracker::UploadScope scope;
		tracker.ForEachUploadRange(FixtureAddress, TRACKER_PAGE_SIZE, false,
		                           [](uint64_t, uint64_t) noexcept {}, [&]() noexcept {
			                           auto& deferred = MemoryTracker::DeferredProtects();
			                           queued.insert(queued.end(), deferred.begin(), deferred.end());
			                           deferred.clear();
		                           });
	}
	Require(!queued.empty() && tracker.DeferredProtectionPending(FixtureAddress),
	        "queued fixture did not retain a deferred protection");
	if (apply) {
		std::thread worker([jobs = std::move(queued)] {
			for (const auto& item: jobs) item.manager->ApplyDeferredProtection(item.address, item.size);
		});
		worker.join();
		Require(!tracker.DeferredProtectionPending(FixtureAddress),
		        "queued fixture did not apply its deferred protection");
	}
	for (unsigned attempt = 0; attempt < 4 && pages.IsWatched(FixtureAddress); ++attempt) {
		pages.UpdatePageWatchers<false, false>(FixtureAddress, TRACKER_PAGE_SIZE);
	}
	Require(!pages.IsWatched(FixtureAddress), "queued fixture left a watched page");
}

void CaptureThreadFixture() {
	PageManager pages;
	MemoryTracker tracker(pages);
	std::atomic<int> phase {0};
	bool cpu = false;
	bool gpu = true;
	std::thread first([&] {
		cpu = tracker.IsRegionCpuModified(FixtureAddress, TRACKER_PAGE_SIZE);
		phase.store(1, std::memory_order_release);
		while (phase.load(std::memory_order_acquire) != 2) std::this_thread::yield();
	});
	std::thread second([&] {
		while (phase.load(std::memory_order_acquire) != 1) std::this_thread::yield();
		gpu = tracker.IsRegionGpuModified(FixtureAddress, TRACKER_PAGE_SIZE);
		phase.store(2, std::memory_order_release);
	});
	first.join();
	second.join();
	Require(cpu && !gpu && !pages.IsWatched(FixtureAddress) && !pages.HasHotPages() &&
	        !tracker.DeferredProtectionPending(FixtureAddress), "thread fixture final tracker state is wrong");
}

void CaptureInterleavedWindowFixture() {
	PageManager pages;
	MemoryTracker tracker(pages);
	std::atomic<uint32_t> phase {0};
	std::thread worker([&] {
		while (phase.load(std::memory_order_acquire) == 0) std::this_thread::yield();
		if (phase.load(std::memory_order_acquire) != 1) return;
		(void)pages.IsWatched(FixtureAddress);
		phase.store(2, std::memory_order_release);
	});
	tracker.ForEachUploadRange(FixtureAddress, TRACKER_PAGE_SIZE, false,
	                           [](uint64_t, uint64_t) noexcept {}, [&]() noexcept {
		                           if (phase.load(std::memory_order_acquire) != 0) return;
		                           phase.store(1, std::memory_order_release);
		                           while (phase.load(std::memory_order_acquire) != 2) std::this_thread::yield();
	                           });
	if (phase.load(std::memory_order_acquire) == 0) phase.store(3, std::memory_order_release);
	worker.join();
	Require(phase.load(std::memory_order_acquire) == 2, "interleaved window callback was not reached");
	for (unsigned attempt = 0; attempt < 4 && pages.IsWatched(FixtureAddress); ++attempt) {
		pages.UpdatePageWatchers<false, false>(FixtureAddress, TRACKER_PAGE_SIZE);
	}
	Require(!pages.IsWatched(FixtureAddress), "interleaved fixture left a watched page");
}

void CaptureSpanFaultFixture() {
	PageManager    pages;
	MemoryTracker  tracker(pages);
	const uint64_t block      = FixtureAddress;
	const uint64_t block_size = 16 * TRACKER_PAGE_SIZE;
	const uint64_t span_vaddr = block + 2 * TRACKER_PAGE_SIZE;
	const uint64_t span_size  = 4 * TRACKER_PAGE_SIZE;
	tracker.ForEachUploadRange(block, block_size, false, [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
	const auto probe = tracker.FaultWriteSpan(block + 3 * TRACKER_PAGE_SIZE, block_size, span_vaddr, span_size, true,
	                                          TRACKER_PAGE_SIZE);
	Require(probe.done && probe.tracked && probe.opened == 4, "span fault fixture did not open subspan");
	bool gpu = true;
	Require(tracker.WriteFaultFindsOpenSpan(block + 4 * TRACKER_PAGE_SIZE, block_size, span_vaddr, span_size, true,
	                                        TRACKER_PAGE_SIZE, &gpu) &&
	            !gpu,
	        "span fault fixture did not find open subspan");
	Require(tracker.IsRegionCpuModified(span_vaddr, span_size) &&
	            !tracker.IsRegionCpuModified(block, 2 * TRACKER_PAGE_SIZE) &&
	            !tracker.IsRegionCpuModified(block + 6 * TRACKER_PAGE_SIZE, 10 * TRACKER_PAGE_SIZE),
	        "span fault fixture modified outside subspan");
	tracker.MarkRegionAsCpuModified(block, block_size);
}

void CaptureLiveFixture() {
	auto pages = std::make_unique<PageManager>();
	auto tracker = std::make_unique<MemoryTracker>(*pages);
	pages->UpdatePageWatchers<true, false>(FixtureAddress, TRACKER_PAGE_SIZE);
	Require(pages->IsWatched(FixtureAddress), "live fixture page was not watched");
	TT::Finalize();
	(void)tracker.release();
	(void)pages.release();
}

void CheckSpanFaultFixture(const Trace& trace, const Index& index) {
	uint64_t span_faults = 0;
	uint64_t span_finds  = 0;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::FaultWriteSpan) && view.args == 6 && view.results == 4) {
			if (view.Results()[0] == 4 && view.Results()[3] == 1) span_faults++;
		}
		if (view.op == static_cast<uint8_t>(TT::Op::WriteFaultFindsOpenSpan) && view.args == 6 && view.results == 2) {
			if (view.Results()[0] == 1 && view.Results()[1] == 0) span_finds++;
		}
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX,
	        "span fault fixture trace has gaps, unreadable records or dropped events");
	Require(span_faults == 1 && span_finds == 1, "span fault operations were not recorded with span args");
}

void CheckFixture(const Trace& trace, const Index& index) {
	std::vector<uint64_t> cpu;
	std::vector<uint64_t> gpu;
	uint64_t uploads = 0;
	uint64_t downloads = 0;
	uint64_t gpu_marks = 0;
	uint64_t download_ranges = 0;
	uint64_t final_watched = UINT64_MAX;
	uint64_t final_hot = UINT64_MAX;
	uint64_t final_deferred = UINT64_MAX;
	uint64_t pages = 0;
	uint64_t trackers = 0;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::PageManagerCreate)) pages++;
		if (view.op == static_cast<uint8_t>(TT::Op::TrackerCreate)) trackers++;
		if (view.op == static_cast<uint8_t>(TT::Op::ForEachUploadRange)) uploads++;
		if (view.op == static_cast<uint8_t>(TT::Op::MarkRegionAsGpuModifiedUnlessCpuDirty)) gpu_marks++;
		if (view.op == static_cast<uint8_t>(TT::Op::ForEachDownloadRange)) {
			downloads++;
			view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
				if (kind == static_cast<uint8_t>(TT::Ev::Range) && count == 2 &&
				    words[0] == FixtureAddress && words[1] == TRACKER_PAGE_SIZE) download_ranges++;
			});
		}
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionCpuModified) && view.results == 1) cpu.push_back(view.Results()[0]);
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionGpuModified) && view.results == 1) gpu.push_back(view.Results()[0]);
		if (view.op == static_cast<uint8_t>(TT::Op::IsWatched) && view.results == 1) final_watched = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::HasHotPages) && view.results == 1) final_hot = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1)
			final_deferred = view.Results()[0];
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX,
	        "fixture trace has gaps, unreadable records or dropped events");
	Require(pages == 1 && trackers == 1 && uploads == 1 && gpu_marks == 1 && downloads == 1 && download_ranges == 1,
	        "fixture operations or callback ranges were not recorded");
	Require(cpu == std::vector<uint64_t> {1, 0, 1} && gpu == std::vector<uint64_t> {1, 0, 0},
	        "fixture final state or intermediate transitions were not recorded");
	Require(final_watched == 0 && final_hot == 0 && final_deferred == 0,
	        "fixture final watched, hot or deferred state was not recorded");
}

void CheckHotFixture(const Trace& trace, const Index& index) {
	uint64_t hot_mode = 0;
	uint64_t fault_calls = 0;
	uint64_t hot_watch = 0;
	uint64_t hot_collect = 0;
	uint64_t hot_pages = 0;
	uint64_t clock_events = 0;
	uint64_t callback_children = 0;
	uint64_t forgotten = 0;
	uint64_t final_hot = UINT64_MAX;
	uint64_t final_cpu = UINT64_MAX;
	uint64_t final_gpu = UINT64_MAX;
	uint64_t final_watched = UINT64_MAX;
	uint64_t final_deferred = UINT64_MAX;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::PageManagerCreate) && view.results == 1) hot_mode = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::ForgetHotPages)) forgotten++;
		if (view.op == static_cast<uint8_t>(TT::Op::HasHotPages) && view.results == 1) final_hot = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionCpuModified) && view.results == 1) final_cpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionGpuModified) && view.results == 1) final_gpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsWatched) && view.results == 1) final_watched = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1)
			final_deferred = view.Results()[0];
	}
	for (const auto& [parent, seq, offset]: index.nested) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::NoteWriteFault)) fault_calls++;
		if (view.op == static_cast<uint8_t>(TT::Op::CollectHotPageWrites) ||
		    view.op == static_cast<uint8_t>(TT::Op::HasHotPages)) callback_children++;
		view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
			if (kind == static_cast<uint8_t>(TT::Ev::HotWatch) && count == 3 && words[2] == 1) hot_watch++;
			if (kind == static_cast<uint8_t>(TT::Ev::HotCollect) && count == 5 && words[3] == 1 && words[4] == 1) hot_collect++;
			if (kind == static_cast<uint8_t>(TT::Ev::HotPage) && count == 1 && words[0] == FixtureAddress) hot_pages++;
			if (kind == static_cast<uint8_t>(TT::Ev::Time) && count == 1 && words[0] != 0) clock_events++;
		});
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX,
	        "hot fixture trace has gaps, unreadable records or dropped events");
	Require(hot_mode == 1 && fault_calls == 2 && hot_watch == 1 && hot_collect == 1 && hot_pages == 1 &&
	        clock_events >= 4 && callback_children >= 2 && forgotten == 1 && final_hot == 0 &&
	        final_cpu == 0 && final_gpu == 0 && final_watched == 0 && final_deferred == 0,
	        "nested hot-page transitions, clock, or final state were not recorded");
}

void CheckDeferredFixture(const Trace& trace, const Index& index) {
	uint64_t taken = 0;
	uint64_t applied = 0;
	uint64_t reapplied = 0;
	uint64_t final_deferred = UINT64_MAX;
	uint64_t final_cpu = UINT64_MAX;
	uint64_t final_gpu = UINT64_MAX;
	uint64_t final_watched = UINT64_MAX;
	uint64_t final_hot = UINT64_MAX;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::ForEachUploadRange)) {
			view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
				if (kind == static_cast<uint8_t>(TT::Ev::DeferredTaken) && count == 2 && words[0] != 0 && words[1] == 0) taken++;
			});
		}
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1)
			final_deferred = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionCpuModified) && view.results == 1) final_cpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionGpuModified) && view.results == 1) final_gpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsWatched) && view.results == 1) final_watched = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::HasHotPages) && view.results == 1) final_hot = view.Results()[0];
	}
	for (const auto& [parent, seq, offset]: index.nested) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::ApplyDeferredProtection)) applied++;
		if (view.op == static_cast<uint8_t>(TT::Op::ReapplyProtection)) reapplied++;
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX &&
	        taken == 1 && applied != 0 && reapplied == applied && final_deferred == 0 &&
	        final_cpu == 0 && final_gpu == 0 && final_watched == 0 && final_hot == 0,
	        "deferred callback, nested applications or final state were not recorded");
}

void CheckPartialDeferredFixture(const Trace& trace, const Index& index, bool queue_removed) {
	uint64_t taken = 0;
	uint64_t retained = 0;
	uint64_t nested_applied = 0;
	uint64_t top_applied = 0;
	uint64_t observed_pending = 0;
	uint64_t final_deferred = UINT64_MAX;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::ForEachUploadRanges)) {
			view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
				if (kind == static_cast<uint8_t>(TT::Ev::DeferredTaken) && count == 2 &&
				    words[0] == 2 && words[1] == 1) taken++;
				if (kind == static_cast<uint8_t>(TT::Ev::DeferredRetained) && count == 3 &&
				    words[0] == FixtureAddress / TRACKER_REGION_SIZE && words[1] == FixtureAddress &&
				    words[2] == TRACKER_PAGE_SIZE) retained++;
			});
		}
		if (view.op == static_cast<uint8_t>(TT::Op::ApplyDeferredProtection)) top_applied++;
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1) {
			observed_pending += view.Results()[0];
			final_deferred = view.Results()[0];
		}
	}
	for (const auto& [parent, seq, offset]: index.nested) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::ApplyDeferredProtection)) nested_applied++;
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX &&
	        taken == 1 && retained == 1 && nested_applied == (queue_removed ? 1 : 2) &&
	        top_applied == (queue_removed ? 1 : 0) && observed_pending == (queue_removed ? 1 : 0) &&
	        final_deferred == 0,
	        "partial deferred callback and final state were not recorded");
}

void CheckThreadFixture(const Trace& trace, const Index& index) {
	std::unordered_set<uint32_t> tids;
	uint64_t cpu = UINT64_MAX, gpu = UINT64_MAX;
	uint64_t watched = UINT64_MAX, hot = UINT64_MAX, deferred = UINT64_MAX;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		tids.insert(view.Tid());
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionCpuModified) && view.results == 1) cpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsRegionGpuModified) && view.results == 1) gpu = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::IsWatched) && view.results == 1) watched = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::HasHotPages) && view.results == 1) hot = view.Results()[0];
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1)
			deferred = view.Results()[0];
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX &&
	        index.threads >= 3 && tids.size() >= 3 && cpu == 1 && gpu == 0 &&
	        watched == 0 && hot == 0 && deferred == 0,
	        "thread identities or final tracker state were not recorded");
}

void CheckQueuedDeferredFixture(const Trace& trace, const Index& index, bool apply) {
	uint64_t taken = 0;
	uint64_t applied = 0;
	uint64_t final_deferred = UINT64_MAX;
	uint32_t upload_tid = 0;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::ForEachUploadRange)) {
			upload_tid = view.Tid();
			view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
				if (kind == static_cast<uint8_t>(TT::Ev::DeferredTaken) && count == 2 &&
				    words[0] != 0 && words[1] == 0) taken++;
			});
		}
		if (view.op == static_cast<uint8_t>(TT::Op::ApplyDeferredProtection) &&
		    upload_tid != 0 && view.Tid() != upload_tid) applied++;
		if (view.op == static_cast<uint8_t>(TT::Op::DeferredProtectionPending) && view.results == 1)
			final_deferred = view.Results()[0];
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX &&
	        taken == 1 && (apply ? applied != 0 && final_deferred == 0 : applied == 0 && final_deferred == 1),
	        "queued deferred fixture did not record its thread handoff and final state");
}

void CheckInterleavedWindowFixture(const Trace& trace, const Index& index) {
	bool interleaved = false;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op != static_cast<uint8_t>(TT::Op::ForEachUploadRange)) continue;
		view.ForEachEvent([&](uint8_t kind, const uint64_t* words, size_t count) {
			if (kind != static_cast<uint8_t>(TT::Ev::Window) || count != 3 ||
			    (words[0] & 0xFFu) != static_cast<uint64_t>(TT::Callback::Upload)) return;
			for (const auto& [other_seq, other_offset]: index.top) {
				const auto other = Decode(trace.words + other_offset);
				if (other_seq > words[1] && other_seq <= words[2] && other.Tid() != view.Tid() &&
				    other.op == static_cast<uint8_t>(TT::Op::IsWatched)) interleaved = true;
			}
		});
	}
	Require(index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX && interleaved,
	        "interleaved fixture did not record another thread inside an upload window");
}

void CheckLiveFixture(const Trace& trace, const Index& index) {
	bool pages = false, tracker = false, watched = false, destroyed = false;
	for (const auto& [seq, offset]: index.top) {
		const auto view = Decode(trace.words + offset);
		if (view.op == static_cast<uint8_t>(TT::Op::PageManagerCreate)) pages = true;
		if (view.op == static_cast<uint8_t>(TT::Op::TrackerCreate)) tracker = true;
		if (view.op == static_cast<uint8_t>(TT::Op::IsWatched) && view.results == 1 && view.Results()[0] == 1) watched = true;
		if (view.op == static_cast<uint8_t>(TT::Op::PageManagerDestroy) ||
		    view.op == static_cast<uint8_t>(TT::Op::TrackerDestroy)) destroyed = true;
	}
	Require(trace.complete && index.skipped == 0 && index.overflows == 0 && index.stop == UINT64_MAX &&
	        pages && tracker && watched && !destroyed,
	        "live fixture did not finalize with a watched page and no destroy records");
}

void WriteLegacyFixture(const std::filesystem::path& path) {
	static_assert(std::endian::native == std::endian::little);
	std::vector<uint64_t> words(8, 0);
	const auto add = [&](TT::Op op, uint64_t seq, std::initializer_list<uint64_t> args,
	                     std::initializer_list<uint64_t> results) {
		std::vector<uint64_t> record(TT::RecordFixedWords + args.size() + results.size(), 0);
		record[1] = 1;
		record[2] = seq;
		record[4] = seq;
		std::copy(args.begin(), args.end(), record.begin() + TT::RecordFixedWords);
		std::copy(results.begin(), results.end(), record.begin() + TT::RecordFixedWords + args.size());
		uint64_t hash = 0x6A09E667F3BCC908ull;
		for (size_t index = 1; index < record.size(); ++index) hash = (hash ^ record[index]) * 0x100000001B3ull;
		const auto check = (hash ^ (hash >> 32) ^ (hash >> 16)) & 0xFFFFu;
		record[0] = TT::RecordMagic | (static_cast<uint64_t>(op) << 8) |
		            (static_cast<uint64_t>(args.size()) << 16) | (static_cast<uint64_t>(results.size()) << 20) |
		            (static_cast<uint64_t>(record.size()) << 24) | (check << 48);
		words.insert(words.end(), record.begin(), record.end());
	};
	add(TT::Op::PageManagerCreate, 1, {0x1111, 0}, {});
	add(TT::Op::TrackerCreate, 2, {0x2222}, {});
	add(TT::Op::IsRegionCpuModified, 3, {FixtureAddress, TRACKER_PAGE_SIZE}, {1});
	add(TT::Op::TrackerDestroy, 4, {0x2222}, {});
	add(TT::Op::PageManagerDestroy, 5, {0x1111}, {});
	words[0] = TT::FileMagic;
	words[1] = 1;
	words[2] = TRACKER_PAGE_SIZE;
	words[3] = TRACKER_REGION_SIZE;
	words[5] = 1;
	words[6] = words.size() * sizeof(uint64_t);
	words[7] = words[6];
	std::ofstream file(path, std::ios::binary);
	file.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words[6]));
	Require(file.good(), "cannot write v1 tracker fixture");
}

void WriteTraceWords(const std::filesystem::path& path, const std::vector<uint64_t>& words) {
	std::ofstream file(path, std::ios::binary);
	file.write(reinterpret_cast<const char*>(words.data()),
	           static_cast<std::streamsize>(words.size() * sizeof(uint64_t)));
	file.close();
	Require(file.good(), "cannot write tracker replay integrity fixture");
}

void CheckIntegrityFixtures(const Trace& original, const Index& index, const std::filesystem::path& root) {
	std::vector<uint64_t> words(original.words, original.words + original.count);
	size_t offset = 0;
	for (const auto& [seq, at]: index.top) {
		if (Decode(words.data() + at).op == static_cast<uint8_t>(TT::Op::TrackerDestroy)) {
			offset = at;
			break;
		}
	}
	Require(offset != 0, "tracker fixture has no final-state digest");
	const auto view = Decode(words.data() + offset);
	Require(view.results == 2, "tracker destruction did not record its final state");
	words[offset + TT::RecordFixedWords + view.args] ^= 1;
	auto* record = words.data() + offset;
	uint64_t hash = 0x6A09E667F3BCC908ull;
	for (size_t at = 1; at < view.total; ++at) hash = (hash ^ record[at]) * 0x100000001B3ull;
	const auto check = (hash ^ (hash >> 32) ^ (hash >> 16)) & 0xFFFFu;
	record[0] = (record[0] & 0x0000FFFFFFFFFFFFull) | (check << 48);
	const auto changed_path = root / "changed-final-state.bin";
	WriteTraceWords(changed_path, words);
	{
		const auto changed = MapTrace(changed_path);
		const auto scanned = Scan(changed, false);
		Require(scanned.skipped == 0 && scanned.stop == UINT64_MAX,
		        "changed final-state fixture is not a valid trace");
		Driver driver(changed, scanned, nullptr, false, UINT64_MAX, true);
		Require(driver.Run() != 0, "strict replay accepted a changed final-state digest");
	}
	std::error_code error;
	std::filesystem::remove(changed_path, error);

	words.assign(original.words, original.words + original.count);
	words.resize(words.size() + 8, 0);
	words[6] = words.size() * sizeof(uint64_t);
	const auto tail_path = root / "unpublished-tail.bin";
	WriteTraceWords(tail_path, words);
	{
		const auto tail = MapTrace(tail_path);
		const auto scanned = Scan(tail, false);
		Require(tail.complete && scanned.skipped == 8,
		        "unpublished trace tail was not recognized as a gap");
		Driver driver(tail, scanned, nullptr, false, UINT64_MAX, true);
		Require(driver.Run() != 0, "strict replay accepted an unpublished trace tail");
	}
	std::filesystem::remove(tail_path, error);

	words.assign(original.words, original.words + original.count);
	const auto orphan_at = words.size();
	words.insert(words.end(), original.words + offset, original.words + offset + view.total);
	record = words.data() + orphan_at;
	record[2] = index.max_seq + 1;
	record[3] = index.max_seq + 2;
	uint64_t orphan_hash = 0x6A09E667F3BCC908ull;
	for (size_t at = 1; at < view.total; ++at) orphan_hash = (orphan_hash ^ record[at]) * 0x100000001B3ull;
	const auto orphan_check = (orphan_hash ^ (orphan_hash >> 32) ^ (orphan_hash >> 16)) & 0xFFFFu;
	record[0] = (record[0] & 0x0000FFFFFFFFFFFFull) | (orphan_check << 48);
	words[6] = words.size() * sizeof(uint64_t);
	const auto orphan_path = root / "orphan-nested.bin";
	WriteTraceWords(orphan_path, words);
	{
		const auto orphan = MapTrace(orphan_path);
		const auto scanned = Scan(orphan, false);
		Require(orphan.complete && scanned.skipped == 0 && scanned.stop == UINT64_MAX &&
		        scanned.nested.size() == index.nested.size() + 1,
		        "orphan nested fixture is not a valid contiguous trace");
		Driver driver(orphan, scanned, nullptr, false, UINT64_MAX, true);
		Require(driver.Run() != 0, "strict replay accepted a nested call without its parent");
	}
	std::filesystem::remove(orphan_path, error);
}

void SetTracePath(const std::filesystem::path& value) {
#if defined(_WIN32)
	Require(_wputenv_s(L"KYTY_TRACKER_TRACE", value.c_str()) == 0, "cannot set tracker trace path");
#else
	Require(setenv("KYTY_TRACKER_TRACE", value.c_str(), 1) == 0, "cannot set tracker trace path");
#endif
}

std::filesystem::path CommandTracePath(const char* fallback) {
#if defined(_WIN32)
	int count = 0;
	auto* args = CommandLineToArgvW(GetCommandLineW(), &count);
	Require(args != nullptr && count >= 2, "cannot read tracker trace path");
	std::filesystem::path path(args[1]);
	LocalFree(args);
	return path;
#else
	return fallback;
#endif
}

int SelfTest(const char* executable) {
	const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = std::filesystem::temp_directory_path() / ("kyty-tracker-replay-" + std::to_string(id));
	Require(std::filesystem::create_directory(root), "cannot make tracker replay test directory");
	const auto tool = '"' + std::filesystem::absolute(executable).string() + '"';
	for (const int fixture: {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}) {
#if defined(_WIN32)
		const auto path = root / (fixture == 1 ? L"hot-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 2 ? L"deferred-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 3 ? L"threads-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 4 ? L"queued-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 5 ? L"dropped-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 6 ? L"interleaved-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 7 ? L"live-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 8 ? L"partial-deferred-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 9 ? L"partial-queued-\u8ffd\u8de1-\u03a9.bin" :
		                          fixture == 10 ? L"span-fault-\u8ffd\u8de1-\u03a9.bin" : L"cold-\u8ffd\u8de1-\u03a9.bin");
#else
		const auto path = root / (fixture == 1 ? "hot.bin" : fixture == 2 ? "deferred.bin" :
		                          fixture == 3 ? "threads.bin" : fixture == 4 ? "queued.bin" :
		                          fixture == 5 ? "dropped.bin" : fixture == 6 ? "interleaved.bin" :
		                          fixture == 7 ? "live.bin" : fixture == 8 ? "partial-deferred.bin" :
		                          fixture == 9 ? "partial-queued.bin" :
		                          fixture == 10 ? "span-fault.bin" : "cold.bin");
#endif
		SetTracePath(path);
		const auto capture = tool + (fixture == 1 ? " --capture-hot" : fixture == 2 ? " --capture-deferred" :
		                             fixture == 3 ? " --capture-threads" :
		                             fixture == 4 ? " --capture-queued-deferred" :
		                             fixture == 5 ? " --capture-dropped-deferred" :
		                             fixture == 6 ? " --capture-interleaved-window" :
		                             fixture == 7 ? " --capture-live" :
		                             fixture == 8 ? " --capture-partial-deferred" :
		                             fixture == 9 ? " --capture-partial-queued" :
		                             fixture == 10 ? " --capture-span-fault" : " --capture");
		const auto result = std::system(capture.c_str());
		SetTracePath({});
		Require(result == 0, "enabled tracker recorder fixture failed");
		{
			const auto trace = MapTrace(path);
			Require(trace.version == TT::FileVersion, "enabled recorder did not write the current trace version");
			const auto index = Scan(trace, false);
			if (fixture == 1) CheckHotFixture(trace, index);
			else if (fixture == 2) CheckDeferredFixture(trace, index);
			else if (fixture == 3) CheckThreadFixture(trace, index);
			else if (fixture == 4 || fixture == 5) CheckQueuedDeferredFixture(trace, index, fixture == 4);
			else if (fixture == 6) CheckInterleavedWindowFixture(trace, index);
			else if (fixture == 7) CheckLiveFixture(trace, index);
			else if (fixture == 8 || fixture == 9) CheckPartialDeferredFixture(trace, index, fixture == 9);
			else if (fixture == 10) CheckSpanFaultFixture(trace, index);
			else CheckFixture(trace, index);
			{
				Driver driver(trace, index, nullptr, false, UINT64_MAX, true);
				Require((driver.Run() == 0) == (fixture != 5),
				        "tracker replay accepted a dropped handoff or differed from the recorded results");
			}
			if (fixture == 0) CheckIntegrityFixtures(trace, index, root);
		}
		std::error_code error;
		std::filesystem::remove(path, error);
	}
#if defined(_WIN32)
	const auto legacy_path = root / L"legacy-\u8ffd\u8de1-\u03a9.bin";
#else
	const auto legacy_path = root / "legacy.bin";
#endif
	WriteLegacyFixture(legacy_path);
	{
		const auto trace = MapTrace(legacy_path);
		const auto index = Scan(trace, false);
		Require(trace.version == 1 && trace.complete && index.skipped == 0 && index.stop == UINT64_MAX,
		        "v1 tracker trace format was not read");
		{
			Driver driver(trace, index, nullptr, false, UINT64_MAX, false);
			Require(driver.Run() == 0, "v1 tracker trace could not be replayed");
		}
		bool rejected = false;
		try {
			Driver driver(trace, index, nullptr, false, UINT64_MAX, true);
			(void)driver.Run();
		} catch (const std::runtime_error&) {
			rejected = true;
		}
		Require(rejected, "v1 tracker trace was accepted as strict");
	}
	std::error_code error;
	std::filesystem::remove(legacy_path, error);
	std::filesystem::remove(root, error);
	std::puts("kyty_shim_tracker_replay: ok");
	return 0;
}

}

int main(int argc, char** argv) {
	try {
		if (argc == 2 && std::string_view(argv[1]) == "--capture") {
			SetHotMode(false);
			CaptureFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-hot") {
			SetHotMode(true);
			CaptureHotFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-deferred") {
			SetHotMode(false);
			CaptureDeferredFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-partial-deferred") {
			SetHotMode(false);
			CapturePartialDeferredFixture(false);
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-partial-queued") {
			SetHotMode(false);
			CapturePartialDeferredFixture(true);
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-threads") {
			SetHotMode(false);
			CaptureThreadFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-queued-deferred") {
			SetHotMode(false);
			CaptureQueuedDeferredFixture(true);
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-dropped-deferred") {
			SetHotMode(false);
			CaptureQueuedDeferredFixture(false);
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-interleaved-window") {
			SetHotMode(false);
			CaptureInterleavedWindowFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-live") {
			SetHotMode(false);
			CaptureLiveFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--capture-span-fault") {
			SetHotMode(false);
			CaptureSpanFaultFixture();
			return 0;
		}
		if (argc == 2 && std::string_view(argv[1]) == "--self-test") return SelfTest(argv[0]);
		Require(argc >= 2, "expected a tracker trace path");
		const auto trace = MapTrace(CommandTracePath(argv[1]));
		const bool strict = argc >= 3 && std::string_view(argv[2]) == "--strict";
		Require(!strict || trace.complete, "strict replay requires a finalized tracker trace");
		const auto index = Scan(trace, false);
		Driver driver(trace, index, nullptr, false, UINT64_MAX, strict);
		return driver.Run();
	} catch (const std::exception& error) {
		std::fprintf(stderr, "kyty_shim_tracker_replay: FAILED %s\n", error.what());
		return 1;
	}
}
