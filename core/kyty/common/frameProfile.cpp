#include "common/frameProfile.h"
#include "common/frameProfileReport.h"
#include "common/hostStats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <x86intrin.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

namespace Common::FrameProfile {

namespace Detail {
std::atomic<bool> g_on {false};
std::atomic<bool> g_gpu_ops {false};
}

namespace {

std::atomic<FailureSink> g_failure_sink {nullptr};
thread_local uint64_t t_failure_serial = 0;

constexpr size_t   MaxThreads   = 256;
constexpr size_t   MaxNodes     = 192;
constexpr size_t   MaxSamples   = 8192;
constexpr size_t   RingSize     = 64;
constexpr size_t   TopOps       = 10;
constexpr size_t   EventRing    = 1024;
constexpr size_t   TallySize    = 2048;
constexpr size_t   TallyProbe   = 64;
constexpr size_t   ListCap      = 8;
constexpr uint16_t TrackerBit   = 0x8000u;
constexpr uint64_t RotateBytes  = uint64_t {256} << 20u;
constexpr uint64_t GpuPatience  = 2'000'000'000u;
constexpr uint64_t CpuRefreshNs = 50'000'000u;
constexpr uint64_t ReportEveryNs = 30'000'000'000u;
constexpr double   MinListedMs  = 0.05;

constexpr std::array<std::string_view, StageCount> StageNames {
    "other",       "idle",        "callback",         "urgent",      "dispatch",       "draw",
    "pipeline_lookup", "compile_wait", "prepare_bindings", "tables", "bind_images", "bind_buffers",
    "image_heap",  "commit",      "descriptor_writes", "reset_bindings", "barriers",     "flush",
    "submit",      "replay",      "mirror",           "parse",       "resolve",        "wait_gpu",
    "wait_ops",    "wait_copies", "wait_mirror",      "queue_lock",  "vk_submit",      "wait_label",
    "wait_flip",   "readback",    "label",            "flip",        "sync",           "query",
    "eop",         "writeback",   "fault",            "unmap",       "evict",          "upload",
    "stream",      "guest_flush"};

constexpr std::array<std::string_view, CounterCount> CounterNames {
    "dispatches",   "draws",      "descriptors_written", "table_slots_resolved", "pipelines_missed",
    "waits",        "submits",    "callbacks",           "barriers",             "generic_served",
    "skipped",      "fallbacks",  "null_images",         "unbound_draws",        "compiles",             "compile_us",
    "compile_words", "game_submits", "game_flips",       "game_flip_wait_us",    "mirror_bound_kib",
    "mirror_unbound_kib", "label_gpu_graphics", "label_gpu_compute", "label_gpu_write", "label_gpu_dma", "label_submit_release",
    "label_submit_write",
    "label_submit_pending", "label_submit_compare", "label_submit_host", "label_submit_cpu_dependency",
    "label_submit_cpu_write", "label_deferred_write", "label_decision",
    "cp_wait_instr", "cp_wait_known_true", "cp_wait_known_false", "cp_wait_known_same_queue",
    "cp_wait_known_other_queue", "cp_wait_unknown_value", "cp_wait_shader_bytes", "cp_wait_no_writer",
    "cp_decision_instr", "cp_decision_known", "cp_suspend_us",
    "cp_suspend_wait_reg_mem", "cp_suspend_mem_semaphore", "cp_suspend_rewind",
    "cp_suspend_indirect_register", "cp_suspend_indirect_buffer", "cp_suspend_conditional",
    "cp_suspend_predication", "cp_suspend_write", "cp_suspend_other", "cp_suspend_lt_100_us",
    "cp_suspend_lt_250_us", "cp_suspend_lt_500_us", "cp_suspend_lt_1_ms", "cp_suspend_lt_2_ms",
    "cp_suspend_lt_4_ms", "cp_suspend_lt_8_ms", "cp_suspend_ge_8_ms",
    "cp_wait_point",
    "cp_wait_host_ready", "cp_wait_execution", "cp_wait_release_mem", "cp_wait_write_data", "cp_wait_dma_data", "cp_wait_fallback",
    "cp_rewind_no_drain", "guest_suspend_point_us", "guest_frame_ready_us", "labels_released", "labels_released_data", "labels_released_clock",
    "compute_compile_defects", "graphics_compile_defects",
    "host_import_queries", "host_import_requested_bytes", "host_import_fallbacks", "host_import_fallback_bytes",
    "translations", "translate_us"};

constexpr std::array<std::string_view, GaugeCount> GaugeNames {"vram_mib", "vram_budget_mib", "mirror_mib",
                                                               "pipelines"};

constexpr std::array<std::string_view, static_cast<size_t>(OpKind::Count)> OpNames {"other", "draw", "dispatch",
                                                                                    "callback"};

constexpr std::array<std::string_view, KindCount> KindNames {"other",  "guest",        "execute", "resolve",
                                                             "record", "submit_ahead", "mirror",  "compile"};

constexpr std::array<std::string_view, GpuOpCount> GpuOpNames {"begin",   "end",  "dispatch", "draw",
                                                               "copy",    "barrier", "pass",  "other"};

constexpr std::array<Stage, 9> WaitStages {Stage::CompileWait, Stage::WaitGpu,  Stage::WaitOps,
                                           Stage::WaitCopies,  Stage::WaitMirror, Stage::QueueLock,
                                           Stage::VkSubmit,    Stage::WaitLabel,  Stage::WaitFlip};

constexpr std::array<Stage, 14> ContextStages {Stage::Readback,  Stage::Label,   Stage::Flip,   Stage::Sync,
                                               Stage::Query,     Stage::Eop,     Stage::Writeback, Stage::Fault,
                                               Stage::Unmap,     Stage::Evict,   Stage::Upload, Stage::Stream,
                                               Stage::GuestFlush, Stage::Mirror};

constexpr bool PreciseKind(ThreadKind kind) {
	return kind != ThreadKind::Other && kind != ThreadKind::Compile;
}

uint64_t Tsc() noexcept {
	return __rdtsc();
}

uint64_t SteadyNs() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
	        .count());
}

struct CpuClock {
	mutable std::mutex mutex;
#ifdef _WIN32
	HANDLE handle = nullptr;
#else
	clockid_t id    = 0;
	bool      valid = false;
#endif

	~CpuClock() noexcept {
#ifdef _WIN32
		std::scoped_lock lock(mutex);
		if (handle != nullptr) {
			CloseHandle(handle);
			handle = nullptr;
		}
#endif
	}

	void Bind() noexcept {
		std::scoped_lock lock(mutex);
#ifdef _WIN32
		if (handle != nullptr) CloseHandle(handle);
		handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, GetCurrentThreadId());
#else
		valid = pthread_getcpuclockid(pthread_self(), &id) == 0;
#endif
	}

	bool Read(uint64_t& ns) const noexcept {
		std::scoped_lock lock(mutex);
#ifdef _WIN32
		FILETIME created {}, exited {}, kernel {}, user {};
		if (handle == nullptr || !GetThreadTimes(handle, &created, &exited, &kernel, &user)) return false;
		const auto value = [](const FILETIME& time) {
			return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
		};
		ns = (value(kernel) + value(user)) * 100u;
		return true;
#else
		timespec spec {};
		if (!valid || clock_gettime(id, &spec) != 0) return false;
		ns = static_cast<uint64_t>(spec.tv_sec) * 1'000'000'000u + static_cast<uint64_t>(spec.tv_nsec);
		return true;
#endif
	}
};

struct TopOp {
	uint64_t ticks       = 0;
	uint64_t shader      = 0;
	uint64_t slots       = 0;
	uint64_t descriptors = 0;
	uint64_t barriers    = 0;
	uint8_t  kind        = 0;
};

constexpr size_t OpCounterCount = 3;
constexpr std::array<Counter, OpCounterCount> OpCounters {Counter::TableSlotsResolved, Counter::DescriptorsWritten,
                                                          Counter::Barriers};

struct ThreadState {
	std::atomic<uint64_t> self[MaxNodes];
	std::atomic<uint32_t> enters[MaxNodes];
	std::atomic<uint32_t> submits[MaxNodes];
	std::atomic<uint64_t> counts[CounterCount];
	std::atomic<uint64_t> mark {0};
	std::atomic<uint64_t> cpu_ns {0};
	std::atomic<uint64_t> op_start {0};
	std::atomic<uint64_t> op_shader {0};
	std::atomic<uint32_t> gen {0};
	std::atomic<uint16_t> current {0};
	std::atomic<uint16_t> nodes {0};
	std::atomic<uint8_t>  op_kind {0};
	std::atomic<uint8_t>  kind {0};
	std::atomic<bool>     retired {false};
	uint8_t               stage[MaxNodes] {};
	uint16_t              parent[MaxNodes] {};
	uint16_t              first_child[MaxNodes] {};
	uint16_t              next_sibling[MaxNodes] {};
	uint64_t              op_base[OpCounterCount] {};
	TopOp                 top[TopOps] {};
	uint32_t              top_count = 0;
	std::atomic<uint64_t> cpu_attach {0};
	std::atomic<uint64_t> attach_tsc {0};
	std::atomic<bool>     freed {false};
	CpuClock              clock;
};

struct NodeSample {
	uint64_t self    = 0;
	uint32_t enters  = 0;
	uint32_t submits = 0;
};

struct ThreadSnapshot {
	uint64_t counts[CounterCount];
	uint64_t cpu_ns;
	uint64_t cpu_attach;
	uint64_t attach_tsc;
	uint64_t since;
	uint32_t gen;
	uint32_t first;
	uint16_t nodes;
	uint16_t current;
	uint8_t  kind;
	bool     valid;
	bool     retired;
};

struct OpenOp {
	uint64_t start  = 0;
	uint64_t shader = 0;
	uint8_t  kind   = 0;
};

struct Snapshot {
	uint64_t       frame     = 0;
	uint64_t       tsc       = 0;
	uint64_t       steady_ns = 0;
	uint64_t       event_seq = 0;
	uint64_t       tally_lost = 0;
	int32_t        gpu_slot  = -1;
	int32_t        flipper   = -1;
	uint32_t       threads   = 0;
	uint32_t       samples   = 0;
	uint64_t       dropped   = 0;
	uint32_t       top_count = 0;
	TopOp          top[TopOps];
	OpenOp         open;
	uint64_t       gauges[GaugeCount];
	uint64_t       tally[TallySize];
	ThreadSnapshot thread[MaxThreads];
	NodeSample     sample[MaxSamples];
};

struct EventRecord {
	uint64_t seq     = UINT64_MAX;
	uint64_t shader  = 0;
	uint64_t variant = 0;
	double   ms      = 0;
	uint8_t  kind    = 0;
	uint8_t  op      = 0;
	char     cause[96] {};
};

struct TallyEntry {
	std::atomic<uint64_t> key {0};
	std::atomic<uint64_t> count {0};
	uint64_t              shader = 0;
	uint8_t               kind   = 0;
	uint8_t               op     = 0;
	char                  cause[64] {};
	char                  detail[64] {};
};

struct State {
	std::unique_ptr<ThreadState[]> threads;
	std::atomic<uint32_t>          thread_count {0};
	std::mutex                     free_mutex;
	std::vector<uint32_t>          free_slots;
	std::atomic<uint64_t>          free_epoch {0};
	std::unique_ptr<Snapshot[]>    ring;
	std::atomic<uint64_t>          ring_write {0};
	std::atomic<uint64_t>          ring_read {0};
	std::atomic<uint64_t>          frame {0};
	std::atomic<uint64_t>          dropped {0};
	std::atomic<GpuTimer*>         gpu_timer {nullptr};
	std::atomic<bool>              stopping {false};
	std::atomic<uint64_t>          gauges[GaugeCount] {};
	std::mutex                     event_mutex;
	std::unique_ptr<EventRecord[]> events;
	uint64_t                       event_seq = 0;
	std::unique_ptr<TallyEntry[]>  tally;
	std::mutex                     tally_mutex;
	std::atomic<uint64_t>          tally_lost {0};
	std::FILE*                     file       = nullptr;
	uint64_t                       file_bytes = 0;
	uint32_t                       gpu_every  = 30;
	uint32_t                       partial_ms = 2000;
	uint64_t                       rotate_bytes = RotateBytes;
	uint64_t                       start_tsc  = 0;
	uint64_t                       start_ns   = 0;
	std::filesystem::path          path;
	std::filesystem::path          directory;
	std::string                    meta;
	std::thread                    writer;
};

std::atomic<State*>       g_state {nullptr};
std::once_flag            g_configure_once;
std::mutex                g_start_mutex;
thread_local ThreadKind   t_kind       = ThreadKind::Other;
thread_local ThreadState* t_state      = nullptr;
thread_local uint64_t     t_full_epoch = UINT64_MAX;
thread_local bool         t_dead       = false;

std::FILE* OpenPath(const std::filesystem::path& path, const char* mode) {
#if defined(_WIN32)
	std::wstring wide_mode;
	for (const char* cursor = mode; *cursor != '\0'; ++cursor) {
		wide_mode.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*cursor)));
	}
	return _wfopen(path.c_str(), wide_mode.c_str());
#else
	return std::fopen(path.c_str(), mode);
#endif
}

std::string PathUtf8(const std::filesystem::path& path) {
	const auto utf8 = path.u8string();
	return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

std::filesystem::path PathFromUtf8OrNative(const std::string& text) {
	try {
		return std::filesystem::path(reinterpret_cast<const char8_t*>(text.data()),
		                             reinterpret_cast<const char8_t*>(text.data() + text.size()));
	} catch (const std::filesystem::filesystem_error&) {
		return std::filesystem::path(text);
	}
}

std::optional<std::string> ReadEnvUtf8(const char* name) {
#if defined(_WIN32)
	std::wstring wide_name;
	for (const char* cursor = name; *cursor != ' '; ++cursor) {
		wide_name.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*cursor)));
	}
	const DWORD needed = GetEnvironmentVariableW(wide_name.c_str(), nullptr, 0);
	if (needed == 0) return std::nullopt;
	std::wstring wide_value(needed, L' ');
	const DWORD written = GetEnvironmentVariableW(wide_name.c_str(), wide_value.data(), needed);
	if (written == 0 || written >= needed) return std::nullopt;
	wide_value.resize(written);
	return PathUtf8(std::filesystem::path(wide_value));
#else
	const char* value = std::getenv(name);
	if (value == nullptr) return std::nullopt;
	return std::string(value);
#endif
}

void Bump(std::atomic<uint64_t>& value, uint64_t delta) noexcept {
	value.store(value.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
}

void Bump(std::atomic<uint32_t>& value, uint32_t delta) noexcept {
	value.store(value.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
}

void ReadCpu(ThreadState& state) noexcept {
	uint64_t ns = 0;
	if (state.clock.Read(ns)) state.cpu_ns.store(ns, std::memory_order_relaxed);
}

void Settle(ThreadState& state, uint64_t now) noexcept {
	const auto current = state.current.load(std::memory_order_relaxed);
	Bump(state.self[current], now - state.mark.load(std::memory_order_relaxed));
	state.mark.store(now, std::memory_order_relaxed);
}

void Retire(ThreadState* state) noexcept {
	t_dead  = true;
	t_state = nullptr;
	if (state == nullptr) return;
	Settle(*state, Tsc());
	ReadCpu(*state);
	state->retired.store(true, std::memory_order_release);
}

#ifndef _WIN32
struct Registration {
	ThreadState* state = nullptr;
	~Registration() { Retire(state); }
};

thread_local Registration t_registration;
#endif

void Reset(ThreadState& state) noexcept {
	for (size_t node = 0; node < MaxNodes; ++node) {
		state.self[node].store(0, std::memory_order_relaxed);
		state.enters[node].store(0, std::memory_order_relaxed);
		state.submits[node].store(0, std::memory_order_relaxed);
		state.first_child[node]  = 0;
		state.next_sibling[node] = 0;
	}
	for (auto& count: state.counts) count.store(0, std::memory_order_relaxed);
	state.op_start.store(0, std::memory_order_relaxed);
	state.op_shader.store(0, std::memory_order_relaxed);
	state.op_kind.store(0, std::memory_order_relaxed);
	state.retired.store(false, std::memory_order_relaxed);
	state.top_count = 0;
	state.freed.store(false, std::memory_order_relaxed);
}

ThreadState* Attach() noexcept {
	auto* global = g_state.load(std::memory_order_acquire);
	if (global == nullptr || t_dead) return nullptr;
	if (t_full_epoch == global->free_epoch.load(std::memory_order_acquire)) return nullptr;
	uint32_t index  = UINT32_MAX;
	bool     reused = false;
	{
		std::scoped_lock lock(global->free_mutex);
		if (!global->free_slots.empty()) {
			index = global->free_slots.back();
			global->free_slots.pop_back();
			reused = true;
		} else if (const auto count = global->thread_count.load(std::memory_order_relaxed); count < MaxThreads) {
			index = count;
			global->thread_count.store(count + 1, std::memory_order_release);
		}
		if (index == UINT32_MAX) {
			t_full_epoch = global->free_epoch.load(std::memory_order_relaxed);
			return nullptr;
		}
	}
	auto& state = global->threads[index];
	state.gen.fetch_add(1, std::memory_order_acq_rel);
	std::atomic_thread_fence(std::memory_order_release);
	if (reused) Reset(state);
	state.kind.store(static_cast<uint8_t>(t_kind), std::memory_order_relaxed);
	state.stage[0]  = static_cast<uint8_t>(Stage::Other);
	state.parent[0] = NoNode;
	state.clock.Bind();
	ReadCpu(state);
	const auto attach_tsc = Tsc();
	state.cpu_attach.store(state.cpu_ns.load(std::memory_order_relaxed), std::memory_order_relaxed);
	state.attach_tsc.store(attach_tsc, std::memory_order_relaxed);
	state.mark.store(attach_tsc, std::memory_order_relaxed);
	state.current.store(0, std::memory_order_relaxed);
	state.nodes.store(1, std::memory_order_relaxed);
	state.gen.fetch_add(1, std::memory_order_release);
#ifdef _WIN32
	static const DWORD slot = FlsAlloc(+[](void* value) { Retire(static_cast<ThreadState*>(value)); });
	if (slot == FLS_OUT_OF_INDEXES || !FlsSetValue(slot, &state)) {
		state.retired.store(true, std::memory_order_release);
		global->dropped.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}
#else
	t_registration.state = &state;
#endif
	t_state = &state;
	return &state;
}

ThreadState* Current() noexcept {
	return t_state != nullptr ? t_state : Attach();
}

uint16_t Child(ThreadState& state, uint16_t current, uint8_t stage) noexcept {
	for (auto child = state.first_child[current]; child != 0; child = state.next_sibling[child]) {
		if (state.stage[child] == stage) return child;
	}
	const auto nodes = state.nodes.load(std::memory_order_relaxed);
	if (nodes >= MaxNodes) return current;
	state.stage[nodes]        = stage;
	state.parent[nodes]       = current;
	state.first_child[nodes]  = 0;
	state.next_sibling[nodes] = state.first_child[current];
	state.first_child[current] = nodes;
	state.nodes.store(nodes + 1, std::memory_order_release);
	return nodes;
}

void Capture(State& global, Snapshot& snapshot, uint64_t now, bool precise) noexcept {
	const auto count = std::min<uint32_t>(global.thread_count.load(std::memory_order_acquire), MaxThreads);
	snapshot.threads = count;
	snapshot.samples = 0;
	for (uint32_t index = 0; index < count; ++index) {
		auto& state = global.threads[index];
		auto& out   = snapshot.thread[index];
		out.valid   = false;
		const auto gen = state.gen.load(std::memory_order_acquire);
		if (gen == 0 || (gen & 1u) != 0) continue;
		const auto nodes   = std::min<uint32_t>(state.nodes.load(std::memory_order_acquire), MaxSamples - snapshot.samples);
		const bool retired = state.retired.load(std::memory_order_acquire);
		out.gen            = gen;
		out.kind           = state.kind.load(std::memory_order_relaxed);
		out.retired        = retired;
		out.first          = snapshot.samples;
		out.nodes          = static_cast<uint16_t>(nodes);
		auto* samples      = snapshot.sample + snapshot.samples;
		for (uint32_t node = 0; node < nodes; ++node) {
			samples[node] = {state.self[node].load(std::memory_order_relaxed),
			                 state.enters[node].load(std::memory_order_relaxed),
			                 state.submits[node].load(std::memory_order_relaxed)};
		}
		for (size_t counter = 0; counter < CounterCount; ++counter) {
			out.counts[counter] = state.counts[counter].load(std::memory_order_relaxed);
		}
		const auto current = state.current.load(std::memory_order_relaxed);
		const auto mark    = state.mark.load(std::memory_order_relaxed);
		out.current        = current;
		out.since          = !retired && now > mark ? now - mark : 0;
		if (current < nodes) samples[current].self += out.since;
		if (precise && !retired && PreciseKind(static_cast<ThreadKind>(out.kind))) ReadCpu(state);
		out.cpu_ns     = state.cpu_ns.load(std::memory_order_relaxed);
		out.cpu_attach = state.cpu_attach.load(std::memory_order_relaxed);
		out.attach_tsc = state.attach_tsc.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		if (state.gen.load(std::memory_order_relaxed) != gen) continue;
		snapshot.samples += nodes;
		out.valid = true;
	}
	for (size_t gauge = 0; gauge < GaugeCount; ++gauge) {
		snapshot.gauges[gauge] = global.gauges[gauge].load(std::memory_order_relaxed);
	}
	for (size_t entry = 0; entry < TallySize; ++entry) {
		snapshot.tally[entry] = global.tally[entry].count.load(std::memory_order_relaxed);
	}
	snapshot.tally_lost = global.tally_lost.load(std::memory_order_relaxed);
	std::scoped_lock lock(global.event_mutex);
	snapshot.event_seq = global.event_seq;
}

std::string Quote(std::string_view text) {
	std::string out = "\"";
	for (const char c: text) {
		if (c == '"' || c == '\\') {
			out += '\\';
			out += c;
		} else if (static_cast<unsigned char>(c) < 0x20) {
			out += ' ';
		} else {
			out += c;
		}
	}
	return out + "\"";
}

ProcessMemory ReadFrameMemory() {
#ifdef _WIN32
	return ReadProcessMemory();
#else
	ProcessMemory result {};
	std::FILE* file = std::fopen("/proc/self/statm", "r");
	if (file == nullptr) return result;
	unsigned long long size = 0, resident = 0;
	const bool         read = std::fscanf(file, "%llu %llu", &size, &resident) == 2;
	std::fclose(file);
	if (const auto page_size = sysconf(_SC_PAGESIZE); read && page_size > 0) {
		result.rss = resident * static_cast<uint64_t>(page_size);
	}
	return result;
#endif
}

uint8_t Where(const ThreadState& state, uint16_t node, uint16_t nodes, bool inclusive) {
	uint8_t fallback = static_cast<uint8_t>(Stage::Other);
	auto    at       = inclusive ? node : state.parent[node];
	for (size_t depth = 0; at != NoNode && at != 0 && at < nodes && depth < MaxNodes; ++depth, at = state.parent[at]) {
		const auto stage = static_cast<Stage>(state.stage[at]);
		if (IsContext(stage)) return state.stage[at];
		if (fallback == static_cast<uint8_t>(Stage::Other) && !IsWait(stage)) fallback = state.stage[at];
	}
	return fallback;
}

std::string PathOf(const ThreadState& state, uint8_t kind, uint16_t node, uint16_t nodes) {
	std::array<uint8_t, MaxNodes> stages {};
	size_t                        depth = 0;
	for (auto at = node; at != 0 && at != NoNode && at < nodes && depth < stages.size(); at = state.parent[at]) {
		stages[depth++] = state.stage[at];
	}
	std::string path(KindNames[kind]);
	while (depth > 0) {
		path += ';';
		path += StageNames[stages[--depth]];
	}
	return path;
}

template <typename Map>
std::string MsObject(const Map& values, double ticks_per_ms, size_t cap) {
	std::vector<std::pair<std::string_view, uint64_t>> list;
	for (const auto& [key, ticks]: values) {
		if (static_cast<double>(ticks) / ticks_per_ms >= MinListedMs) list.emplace_back(key, ticks);
	}
	std::ranges::sort(list, [](const auto& a, const auto& b) { return a.second > b.second; });
	std::string out = "{";
	for (size_t index = 0; index < std::min(list.size(), cap); ++index) {
		out += fmt::format("{}\"{}\":{:.3f}", index == 0 ? "" : ",", list[index].first,
		                   static_cast<double>(list[index].second) / ticks_per_ms);
	}
	return out + "}";
}

class Writer {
public:
	explicit Writer(State& state): m_state(state) {}

	void Run() {
		Calibrate();
		m_base            = std::make_unique<Snapshot>();
		m_base->tsc       = m_state.start_tsc;
		m_base->steady_ns = m_state.start_ns;
		m_partial         = std::make_unique<Snapshot>();
		m_last_line_ns    = SteadyNs();
		for (;;) {
			const bool stopping = m_state.stopping.load(std::memory_order_acquire);
			const auto now_ns   = SteadyNs();
			if (now_ns - m_last_cpu_ns >= CpuRefreshNs) {
				RefreshCpu();
				if (auto* timer = m_state.gpu_timer.load(std::memory_order_acquire); timer != nullptr) timer->Collect();
				m_last_cpu_ns = now_ns;
			}
			bool wrote = Drain(stopping);
			if (stopping || now_ns - m_last_report_ns >= ReportEveryNs) WriteReport();
			if (!stopping && Empty() && SteadyNs() - m_last_line_ns >= uint64_t {m_state.partial_ms} * 1'000'000u) {
				WritePartial();
				wrote = true;
			}
			if (wrote) Rotate();
			if (stopping) break;
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	}

private:
	void Calibrate() {
		const auto tsc0 = Tsc();
		const auto ns0  = SteadyNs();
		while (SteadyNs() - ns0 < 20'000'000u) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		const auto tsc1 = Tsc();
		const auto ns1  = SteadyNs();
		m_ticks_per_ms  = static_cast<double>(tsc1 - tsc0) * 1e6 / static_cast<double>(ns1 - ns0);
	}

	void Refine(uint64_t tsc, uint64_t ns) {
		if (ns > m_state.start_ns + 1'000'000'000u && tsc > m_state.start_tsc) {
			m_ticks_per_ms = static_cast<double>(tsc - m_state.start_tsc) * 1e6 / static_cast<double>(ns - m_state.start_ns);
		}
	}

	void RefreshCpu() {
		const auto count = std::min<uint32_t>(m_state.thread_count.load(std::memory_order_acquire), MaxThreads);
		for (uint32_t index = 0; index < count; ++index) {
			auto&      state = m_state.threads[index];
			const auto gen   = state.gen.load(std::memory_order_acquire);
			if (gen == 0 || (gen & 1u) != 0 || state.retired.load(std::memory_order_acquire)) continue;
			if (PreciseKind(static_cast<ThreadKind>(state.kind.load(std::memory_order_relaxed)))) continue;
			ReadCpu(state);
		}
	}

	void WriteReport() {
		m_last_report_ns = SteadyNs();
		const auto revision = m_digest.Revision();
		if (revision == m_reported_frames || m_digest.Empty()) return;
		m_reported_frames = revision;
		m_digest.Write(std::filesystem::path(m_state.directory));
	}

	void WritePartial() {
		m_partial->frame      = m_state.frame.load(std::memory_order_relaxed) + 1;
		m_partial->gpu_slot   = -1;
		m_partial->flipper    = m_flipper;
		m_partial->dropped    = 0;
		m_partial->top_count  = 0;
		const auto tsc        = Tsc();
		m_partial->steady_ns  = SteadyNs();
		m_partial->tsc        = tsc;
		m_partial->open       = {};
		if (m_flipper >= 0) {
			const auto& flipper = m_state.threads[m_flipper];
			m_partial->open     = {flipper.op_start.load(std::memory_order_relaxed),
			                       flipper.op_shader.load(std::memory_order_relaxed),
			                       flipper.op_kind.load(std::memory_order_relaxed)};
		}
		Capture(m_state, *m_partial, tsc, true);
		Write(*m_partial, true, std::nullopt, {});
		m_last_line_ns = SteadyNs();
	}

	[[nodiscard]] bool Empty() const {
		return m_state.ring_read.load(std::memory_order_relaxed) == m_state.ring_write.load(std::memory_order_acquire);
	}

	bool Drain(bool stopping) {
		bool wrote = false;
		for (;;) {
			const auto read  = m_state.ring_read.load(std::memory_order_relaxed);
			const auto write = m_state.ring_write.load(std::memory_order_acquire);
			if (read == write) return wrote;
			auto&                   entry = m_state.ring[read % RingSize];
			std::optional<GpuFrame> gpu;
			std::string_view        missing;
			if (entry.gpu_slot >= 0) {
				auto*      timer  = m_state.gpu_timer.load(std::memory_order_acquire);
				GpuFrame   frame;
				const auto result = timer != nullptr ? timer->Read(entry.gpu_slot, frame) : GpuTimer::Result::Lost;
				if (result == GpuTimer::Result::Pending) {
					const bool patient = !stopping && SteadyNs() - entry.steady_ns < GpuPatience && write - read < RingSize / 2;
					if (patient) return wrote;
					if (timer != nullptr) timer->Abandon(entry.gpu_slot);
					missing = "timeout";
				} else if (result == GpuTimer::Result::Ready) {
					gpu = frame;
				} else {
					missing = "lost";
				}
			}
			if (entry.flipper >= 0) m_flipper = entry.flipper;
			Write(entry, false, gpu, missing);
			Recycle(entry);
			std::swap(*m_base, entry);
			m_state.ring_read.store(read + 1, std::memory_order_release);
			m_last_line_ns = SteadyNs();
			wrote          = true;
		}
	}

	void Recycle(const Snapshot& now) {
		bool freed = false;
		for (uint32_t index = 0; index < now.threads; ++index) {
			const auto& thread = now.thread[index];
			auto&       state  = m_state.threads[index];
			if (!thread.valid || !thread.retired || state.freed.load(std::memory_order_relaxed)) continue;
			if (state.gen.load(std::memory_order_acquire) != thread.gen) continue;
			state.freed.store(true, std::memory_order_relaxed);
			std::scoped_lock lock(m_state.free_mutex);
			m_state.free_slots.push_back(index);
			freed = true;
		}
		if (freed) m_state.free_epoch.fetch_add(1, std::memory_order_release);
	}

	void Rotate() {
		if (m_state.file == nullptr || m_state.file_bytes < m_state.rotate_bytes || SteadyNs() < m_rotate_after_ns) return;
		std::fclose(m_state.file);
		auto            previous = m_state.path;
		previous.replace_extension(".1.jsonl");
		std::error_code error;
		std::filesystem::rename(m_state.path, previous, error);
		if (error) {
			m_state.file      = OpenPath(m_state.path, "ab");
			m_rotate_after_ns = SteadyNs() + 1'000'000'000u;
			if (m_state.file != nullptr) std::setvbuf(m_state.file, nullptr, _IOFBF, 1u << 20u);
			return;
		}
		m_state.file       = OpenPath(m_state.path, "wb");
		m_state.file_bytes = 0;
		if (m_state.file == nullptr) {
			m_state.file = OpenPath(previous, "ab");
			return;
		}
		std::setvbuf(m_state.file, nullptr, _IOFBF, 1u << 20u);
		Put(m_state.meta);
		std::fflush(m_state.file);
	}

	void Put(const std::string& line) {
		if (m_state.file == nullptr) return;
		std::fwrite(line.data(), 1, line.size(), m_state.file);
		m_state.file_bytes += line.size();
		std::fflush(m_state.file);
	}

	[[nodiscard]] double Ms(uint64_t ticks) const {
		return static_cast<double>(ticks) / m_ticks_per_ms;
	}

	std::vector<EventRecord> Events(uint64_t from, uint64_t to, uint64_t& lost) {
		std::vector<EventRecord> events;
		std::scoped_lock         lock(m_state.event_mutex);
		const auto               oldest = m_state.event_seq > EventRing ? m_state.event_seq - EventRing : 0;
		for (auto seq = from; seq < to; ++seq) {
			const auto& event = m_state.events[seq % EventRing];
			if (seq < oldest || event.seq != seq) {
				lost++;
				continue;
			}
			events.push_back(event);
		}
		return events;
	}

	static std::string Stalls(const std::vector<EventRecord>& events) {
		std::vector<const EventRecord*> stalls;
		double                          stall_ms = 0;
		for (const auto& event: events) {
			stalls.push_back(&event);
			stall_ms += event.ms;
		}
		std::ranges::sort(stalls, [](const EventRecord* a, const EventRecord* b) { return a->ms > b->ms; });
		std::string out = ",\"stalls\":[";
		for (size_t index = 0; index < std::min(stalls.size(), ListCap); ++index) {
			const auto& stall = *stalls[index];
			out += fmt::format("{}{{\"op\":\"{}\",\"shader\":\"{:016x}\",\"variant\":\"{:016x}\",\"ms\":{:.3f},\"cause\":{}}}",
			                   index == 0 ? "" : ",", OpNames[stall.op], stall.shader, stall.variant, stall.ms,
			                   Quote(stall.cause));
		}
		out += fmt::format("],\"stalls_more\":{},\"stall_ms\":{:.3f}", stalls.size() > ListCap ? stalls.size() - ListCap : 0,
		                   stall_ms);
		return out;
	}

	std::string Tallies(const Snapshot& base, const Snapshot& now) const {
		struct Item {
			const TallyEntry* entry;
			uint64_t          n;
		};
		std::array<std::vector<Item>, static_cast<size_t>(EventKind::Count)> lists;
		std::array<uint64_t, static_cast<size_t>(EventKind::Count)>          totals {};
		for (size_t index = 0; index < TallySize; ++index) {
			const auto n = now.tally[index] > base.tally[index] ? now.tally[index] - base.tally[index] : 0;
			if (n == 0) continue;
			const auto& entry = m_state.tally[index];
			if (entry.key.load(std::memory_order_acquire) == 0 || entry.kind >= lists.size()) continue;
			lists[entry.kind].push_back({&entry, n});
			totals[entry.kind] += n;
		}
		std::string out;
		const std::array<std::pair<EventKind, std::string_view>, 4> kinds {{
		    {EventKind::Skip, "skipped"}, {EventKind::Fallback, "fallbacks"},
		    {EventKind::NullImage, "null_images"}, {EventKind::Defect, "defects"}}};
		for (const auto& [kind, name]: kinds) {
			auto& list = lists[static_cast<size_t>(kind)];
			std::ranges::sort(list, [](const Item& a, const Item& b) { return a.n > b.n; });
			out += fmt::format(",\"{}\":[", name);
			uint64_t shown = 0;
			const auto limit = kind == EventKind::Fallback ? std::min(list.size(), ListCap) : list.size();
			for (size_t index = 0; index < limit; ++index) {
				const auto& [entry, n] = list[index];
				out += fmt::format("{}{{\"op\":\"{}\",\"shader\":\"{:016x}\",\"cause\":{}", index == 0 ? "" : ",",
				                   OpNames[entry->op < OpNames.size() ? entry->op : 0], entry->shader, Quote(entry->cause));
				if (entry->detail[0] != '\0') out += fmt::format(",\"detail\":{}", Quote(entry->detail));
				if (kind == EventKind::Skip || kind == EventKind::NullImage) {
					out += fmt::format(",\"status\":\"failure\",\"format\":{}",
					                   Quote(entry->detail[0] != '\0' ? entry->detail : "n/a"));
				}
				out += fmt::format(",\"n\":{}}}", n);
				shown += n;
			}
			out += fmt::format("],\"{}_more\":{}", name, totals[static_cast<size_t>(kind)] - shown);
		}
		const auto lost = now.tally_lost > base.tally_lost ? now.tally_lost - base.tally_lost : 0;
		if (lost != 0) out += fmt::format(",\"events_untallied\":{}", lost);
		return out;
	}

	static std::string Gpu(const std::optional<GpuFrame>& gpu, std::string_view missing) {
		std::string out = ",\"gpu_ms\":";
		if (!gpu) {
			out += "null,\"gpu\":null";
			if (!missing.empty()) out += fmt::format(",\"gpu_missing\":\"{}\"", missing);
			return out;
		}
		out += fmt::format("{:.3f},\"gpu\":{{\"busy_ms\":{:.3f},\"span_ms\":{:.3f},\"idle_ms\":{:.3f},\"buffers\":{},"
		                   "\"detailed\":{}",
		                   gpu->busy_ms, gpu->busy_ms, gpu->span_ms, std::max(0.0, gpu->span_ms - gpu->busy_ms), gpu->buffers,
		                   gpu->detailed ? "true" : "false");
		if (gpu->lost != 0) out += fmt::format(",\"stamps_lost\":{}", gpu->lost);
		if (gpu->detailed) {
			out += ",\"by\":{";
			bool first = true;
			for (size_t op = static_cast<size_t>(GpuOp::Dispatch); op < GpuOpCount; ++op) {
				out += fmt::format("{}\"{}\":{:.3f}", first ? "" : ",", GpuOpNames[op], gpu->by[op]);
				first = false;
			}
			out += "},\"top\":[";
			for (uint32_t index = 0; index < gpu->top_count; ++index) {
				const auto& top = gpu->top[index];
				out += fmt::format("{}{{\"op\":\"{}\",\"shader\":\"{:016x}\",\"ms\":{:.3f},\"n\":{}}}", index == 0 ? "" : ",",
				                   GpuOpNames[static_cast<size_t>(top.op)], top.shader, top.ms, top.count);
			}
			out += "]";
		}
		return out + "}";
	}

	void Write(const Snapshot& now, bool partial, const std::optional<GpuFrame>& gpu, std::string_view missing) {
		Refine(now.tsc, now.steady_ns);
		const auto& base    = *m_base;
		const auto  flipper = now.flipper >= 0 && static_cast<uint32_t>(now.flipper) < now.threads &&
		                             now.thread[now.flipper].valid
		                         ? now.flipper
		                         : -1;
		const auto stage_kind = flipper >= 0 ? now.thread[flipper].kind : static_cast<uint8_t>(ThreadKind::Execute);
		struct WaitAgg {
			uint64_t                    ticks = 0;
			uint64_t                    n     = 0;
			std::map<std::string_view, uint64_t> in;
		};
		std::array<double, KindCount>                           cpu {};
		std::array<uint32_t, KindCount>                         present {};
		std::array<std::array<uint64_t, StageCount>, KindCount> stages {};
		std::array<std::map<uint8_t, WaitAgg>, KindCount>       waits {};
		std::array<uint64_t, StageCount>                        flip_stages {};
		std::array<uint64_t, CounterCount>                      counts {};
		std::array<uint64_t, CounterCount>                      totals {};
		std::map<std::string_view, uint64_t>                    submits_by;
		std::map<std::string, uint64_t>                         paths;
		std::array<int32_t, KindCount>                          busiest {};
		std::array<uint64_t, KindCount>                         busiest_cpu {};
		busiest.fill(-1);
		uint64_t compile_wait = 0;
		for (uint32_t index = 0; index < now.threads; ++index) {
			const auto& thread = now.thread[index];
			if (!thread.valid) continue;
			const auto& was  = base.thread[index];
			const bool  had  = index < base.threads && was.valid && was.gen == thread.gen;
			if (had && was.retired) continue;
			const auto& state = m_state.threads[index];
			const bool  tree  = state.gen.load(std::memory_order_acquire) == thread.gen;
			const auto  kind  = thread.kind < KindCount ? thread.kind : 0;
			present[kind]++;
			const auto cpu_was = had ? was.cpu_ns : thread.cpu_attach;
			const auto cpu_ns  = thread.cpu_ns > cpu_was ? thread.cpu_ns - cpu_was : 0;
			cpu[kind] += static_cast<double>(cpu_ns) / 1e6;
			if (busiest[kind] < 0 || cpu_ns > busiest_cpu[kind]) {
				busiest[kind]     = static_cast<int32_t>(index);
				busiest_cpu[kind] = cpu_ns;
			}
			for (size_t counter = 0; counter < CounterCount; ++counter) {
				const auto before = had ? was.counts[counter] : 0;
				counts[counter] += thread.counts[counter] > before ? thread.counts[counter] - before : 0;
				totals[counter] += thread.counts[counter];
			}
			const bool flipping = static_cast<int32_t>(index) == flipper;
			if (flipping && !had && thread.attach_tsc > base.tsc && thread.attach_tsc < now.tsc) {
				flip_stages[0] += thread.attach_tsc - base.tsc;
				stages[kind][0] += thread.attach_tsc - base.tsc;
				paths[std::string(KindNames[kind])] += thread.attach_tsc - base.tsc;
			}
			const auto* samples = now.sample + thread.first;
			const auto* before  = had ? base.sample + was.first : nullptr;
			for (uint16_t node = 0; node < thread.nodes; ++node) {
				const bool  kept    = had && node < was.nodes;
				const auto  delta   = samples[node].self > (kept ? before[node].self : 0) ? samples[node].self - (kept ? before[node].self : 0) : 0;
				const auto  entered = samples[node].enters - (kept ? before[node].enters : 0);
				const auto  sent    = samples[node].submits - (kept ? before[node].submits : 0);
				if (delta == 0 && entered == 0 && sent == 0) continue;
				const auto stage = tree ? state.stage[node] : static_cast<uint8_t>(Stage::Other);
				stages[kind][stage] += delta;
				if (flipping) flip_stages[stage] += delta;
				if (stage == static_cast<uint8_t>(Stage::CompileWait)) compile_wait += delta;
				if (tree && IsWait(static_cast<Stage>(stage))) {
					auto& wait = waits[kind][stage];
					wait.ticks += delta;
					wait.n += entered;
					if (delta != 0) wait.in[StageNames[Where(state, node, thread.nodes, false)]] += delta;
				}
				if (tree && sent != 0) {
					submits_by[StageNames[Where(state, node, thread.nodes, true)]] += sent;
				}
				if (tree && delta != 0 && (node != 0 || flipping)) paths[PathOf(state, kind, node, thread.nodes)] += delta;
			}
		}
		const auto  wall = now.tsc > base.tsc ? now.tsc - base.tsc : 0;
		std::string line;
		line.reserve(8192);
		line += fmt::format("{{\"frame\":{},\"t\":{:.3f},\"wall_ms\":{:.3f}", now.frame,
		                    static_cast<double>(now.steady_ns - m_state.start_ns) / 1e9, Ms(wall));
		if (partial) line += ",\"partial\":true";
		line += fmt::format(",\"stage_thread\":\"{}\"", KindNames[stage_kind]);
		line += ",\"threads\":{";
		for (size_t kind = 0; kind < KindCount; ++kind) {
			if (present[kind] == 0) continue;
			line += fmt::format("\"{}\":{:.3f},", KindNames[kind], cpu[kind]);
		}
		line += fmt::format("\"compile_wait\":{:.3f}}}", Ms(compile_wait));
		const auto& stage_ticks = flipper >= 0 ? flip_stages : stages[stage_kind];
		line += ",\"stages\":{";
		bool first = true;
		for (size_t stage = 0; stage < StageCount; ++stage) {
			if (Ms(stage_ticks[stage]) < 0.0005) continue;
			line += fmt::format("{}\"{}\":{:.3f}", first ? "" : ",", StageNames[stage], Ms(stage_ticks[stage]));
			first = false;
		}
		line += "},\"by_thread\":{";
		first = true;
		for (size_t kind = 0; kind < KindCount; ++kind) {
			if (present[kind] == 0) continue;
			std::map<std::string_view, uint64_t> wall_by;
			for (size_t stage = 0; stage < StageCount; ++stage) {
				if (stage == 0 && !PreciseKind(static_cast<ThreadKind>(kind))) continue;
				if (stages[kind][stage] != 0) wall_by[StageNames[stage]] = stages[kind][stage];
			}
			line += fmt::format("{}\"{}\":{{\"n\":{},\"cpu\":{:.3f},\"wall\":{}}}", first ? "" : ",", KindNames[kind],
			                    present[kind], cpu[kind], MsObject(wall_by, m_ticks_per_ms, StageCount));
			first = false;
		}
		line += "},\"waits\":{";
		first = true;
		for (size_t kind = 0; kind < KindCount; ++kind) {
			std::string inner;
			for (const auto& [stage, wait]: waits[kind]) {
				if (Ms(wait.ticks) < MinListedMs && wait.n == 0) continue;
				inner += fmt::format("{}\"{}\":{{\"ms\":{:.3f},\"n\":{},\"in\":{}}}", inner.empty() ? "" : ",",
				                     StageNames[stage], Ms(wait.ticks), wait.n, MsObject(wait.in, m_ticks_per_ms, 4));
			}
			if (inner.empty()) continue;
			line += fmt::format("{}\"{}\":{{{}}}", first ? "" : ",", KindNames[kind], inner);
			first = false;
		}
		line += "},\"submits_by\":{";
		first = true;
		std::vector<std::pair<std::string_view, uint64_t>> reasons(submits_by.begin(), submits_by.end());
		std::ranges::sort(reasons, [](const auto& a, const auto& b) { return a.second > b.second; });
		for (const auto& [reason, n]: reasons) {
			line += fmt::format("{}\"{}\":{}", first ? "" : ",", reason, n);
			first = false;
		}
		line += "}";
		if (partial) {
			line += ",\"now\":{";
			first = true;
			for (size_t kind = 0; kind < KindCount; ++kind) {
				if (!PreciseKind(static_cast<ThreadKind>(kind)) || busiest[kind] < 0) continue;
				const auto& thread = now.thread[busiest[kind]];
				const auto& state  = m_state.threads[busiest[kind]];
				if (thread.retired || state.gen.load(std::memory_order_acquire) != thread.gen) continue;
				line += fmt::format("{}\"{}\":{{\"at\":\"{}\",\"ms\":{:.3f}}}", first ? "" : ",", KindNames[kind],
				                    PathOf(state, static_cast<uint8_t>(kind), thread.current, thread.nodes), Ms(thread.since));
				first = false;
			}
			line += "}";
		}
		line += ",\"counts\":{";
		for (size_t counter = 0; counter < CounterCount; ++counter) {
			line += fmt::format("{}\"{}\":{}", counter == 0 ? "" : ",", CounterNames[counter], counts[counter]);
		}
		line += "}";
		line += Gpu(gpu, missing);
		if (now.dropped != 0) line += fmt::format(",\"dropped\":{}", now.dropped);
		const auto at = [&](Counter counter) { return counts[static_cast<size_t>(counter)]; };
		line += fmt::format(",\"compiles\":{{\"background\":{},\"driver_ms\":{:.3f},\"words\":{},\"translations\":{},"
		                    "\"translate_ms\":{:.3f}}}",
		                    at(Counter::Compiles), static_cast<double>(at(Counter::CompileUs)) / 1e3, at(Counter::CompileWords),
		                    at(Counter::Translations), static_cast<double>(at(Counter::TranslateUs)) / 1e3);
		const auto presented = partial ? now.frame - 1 : now.frame;
		const auto requested = totals[static_cast<size_t>(Counter::GuestFlips)];
		line += fmt::format(",\"game\":{{\"submits\":{},\"flips\":{},\"flip_wait_ms\":{:.3f},\"flips_behind\":{}}}",
		                    at(Counter::GuestSubmits), at(Counter::GuestFlips),
		                    static_cast<double>(at(Counter::GuestFlipWaitUs)) / 1e3,
		                    requested > presented ? requested - presented : 0);
		line += ",\"memory\":{";
		constexpr uint64_t bytes_per_mib = 1024u * 1024u;
		const auto memory = ReadFrameMemory();
		line += memory.rss ? fmt::format("\"rss_mib\":{}", *memory.rss / bytes_per_mib) : std::string("\"rss_mib\":null");
		if (memory.private_bytes) line += fmt::format(",\"private_commit_mib\":{}", *memory.private_bytes / bytes_per_mib);
		for (size_t gauge = 0; gauge < GaugeCount; ++gauge) {
			line += fmt::format(",\"{}\":{}", GaugeNames[gauge], now.gauges[gauge]);
		}
		line += fmt::format(",\"mirror_bound_mib\":{:.1f},\"mirror_unbound_mib\":{:.1f}}}",
		                    static_cast<double>(at(Counter::MirrorBoundKib)) / 1024.0,
		                    static_cast<double>(at(Counter::MirrorUnboundKib)) / 1024.0);
		uint64_t lost_events = 0;
		line += Stalls(Events(base.event_seq, now.event_seq, lost_events));
		if (lost_events != 0) line += fmt::format(",\"events_lost\":{}", lost_events);
		line += Tallies(base, now);
		if (partial) {
			if (now.open.start != 0 && now.tsc > now.open.start) {
				line += fmt::format(",\"open_op\":{{\"op\":\"{}\",\"shader\":\"{:016x}\",\"ms\":{:.3f}}}", OpNames[now.open.kind],
				                    now.open.shader, Ms(now.tsc - now.open.start));
			}
		} else {
			std::array<TopOp, TopOps> top {};
			std::copy_n(now.top, now.top_count, top.begin());
			std::sort(top.begin(), top.begin() + now.top_count, [](const TopOp& a, const TopOp& b) { return a.ticks > b.ticks; });
			line += ",\"ops\":[";
			for (uint32_t index = 0; index < now.top_count; ++index) {
				const auto& op = top[index];
				line += fmt::format("{}{{\"op\":\"{}\",\"shader\":\"{:016x}\",\"us\":{:.1f},\"slots\":{},\"descriptors\":{},"
				                    "\"barriers\":{}}}",
				                    index == 0 ? "" : ",", OpNames[op.kind], op.shader, Ms(op.ticks) * 1e3, op.slots,
				                    op.descriptors, op.barriers);
			}
			line += "]";
		}
		line += ",\"paths\":{";
		first = true;
		std::map<std::string, double> stacks_ms;
		for (const auto& [path, ticks]: paths) {
			const auto ms = Ms(ticks);
			if (ms < 0.01) continue;
			line += fmt::format("{}\"{}\":{:.3f}", first ? "" : ",", path, ms);
			stacks_ms.emplace(path, ms);
			first = false;
		}
		line += "}}\n";
		Put(line);
		FrameFacts facts;
		facts.number   = now.frame;
		facts.t        = static_cast<double>(now.steady_ns - m_state.start_ns) / 1e9;
		facts.wall_ms  = Ms(wall);
		facts.gpu_ms   = gpu ? gpu->busy_ms : -1.0;
		facts.rss_mib  = memory.rss ? static_cast<double>(*memory.rss / bytes_per_mib) : 0.0;
		facts.vram_mib = static_cast<double>(now.gauges[static_cast<size_t>(Gauge::VramUsageMib)]);
		for (size_t stage = 0; stage < StageCount; ++stage) facts.stage_ms[stage] = Ms(stage_ticks[stage]);
		facts.counts = counts;
		facts.stacks = &stacks_ms;
		m_digest.Add(facts, partial);
	}

	State&                    m_state;
	std::unique_ptr<Snapshot> m_base;
	std::unique_ptr<Snapshot> m_partial;
	double                    m_ticks_per_ms     = 1e6;
	int32_t                   m_flipper          = -1;
	uint64_t                  m_last_line_ns     = 0;
	uint64_t                  m_last_cpu_ns      = 0;
	uint64_t                  m_rotate_after_ns  = 0;
	uint64_t                  m_last_report_ns   = 0;
	uint64_t                  m_reported_frames  = UINT64_MAX;
	Digest                    m_digest;
};

std::string MetaLine(const State& state) {
	const auto list = [](const auto& names) {
		std::string out = "[";
		for (size_t index = 0; index < names.size(); ++index) out += fmt::format("{}\"{}\"", index == 0 ? "" : ",", names[index]);
		return out + "]";
	};
	const auto stage_list = [](const auto& stages) {
		std::string out = "[";
		for (size_t index = 0; index < stages.size(); ++index) {
			out += fmt::format("{}\"{}\"", index == 0 ? "" : ",", StageNames[static_cast<size_t>(stages[index])]);
		}
		return out + "]";
	};
	return fmt::format("{{\"meta\":{{\"version\":3,\"render_failure_accounting\":true,\"gpu_every\":{},\"partial_ms\":{},\"stages\":{},\"waits\":{},"
	                   "\"contexts\":{},\"counts\":{},\"threads\":{},\"gauges\":{},\"ops\":{},\"gpu_ops\":{}}}}}\n",
	                   state.gpu_every, state.partial_ms, list(StageNames), stage_list(WaitStages), stage_list(ContextStages),
	                   list(CounterNames), list(KindNames), list(GaugeNames), list(OpNames),
	                   list(std::span(GpuOpNames).subspan(static_cast<size_t>(GpuOp::Dispatch))));
}

uint64_t Hash(uint64_t value, std::string_view text) {
	for (const char c: text) value = (value ^ static_cast<unsigned char>(c)) * 0x100000001b3ull;
	return value;
}

void Copy(char* out, size_t size, std::string_view text) {
	const auto count = std::min(text.size(), size - 1);
	std::memcpy(out, text.data(), count);
	out[count] = '\0';
}

}

std::string_view StageName(Stage stage) {
	return StageNames[static_cast<size_t>(stage)];
}

std::string_view CounterName(Counter counter) {
	return CounterNames[static_cast<size_t>(counter)];
}

std::string_view KindName(ThreadKind kind) {
	return KindNames[static_cast<size_t>(kind)];
}

std::string_view GpuOpName(GpuOp op) {
	return GpuOpNames[static_cast<size_t>(op)];
}

bool IsWait(Stage stage) {
	return std::ranges::find(WaitStages, stage) != WaitStages.end();
}

bool IsContext(Stage stage) {
	return std::ranges::find(ContextStages, stage) != ContextStages.end();
}

ThreadKind KindOfThreadName(std::string_view name) {
	if (name == "Thread_Gpu") return ThreadKind::Guest;
	if (name == "Thread_GpuExecute") return ThreadKind::Execute;
	if (name == "Thread_GpuResolve") return ThreadKind::Resolve;
	if (name == "Thread_GpuRecord") return ThreadKind::Record;
	if (name == "Thread_GpuSubmitAhead") return ThreadKind::SubmitAhead;
	if (name == "Thread_GuestMirror") return ThreadKind::Mirror;
	if (name.starts_with("Thread_Pipeline") || name == "Thread_ShaderCompile") return ThreadKind::Compile;
	return ThreadKind::Other;
}

void SetFailureSink(FailureSink sink) noexcept {
	g_failure_sink.store(sink, std::memory_order_release);
}

uint64_t FailureSerial() noexcept {
	return t_failure_serial;
}

bool FailureRecording() noexcept {
	return g_failure_sink.load(std::memory_order_relaxed) != nullptr;
}

void RecordFailure(uint8_t kind, uint8_t cause, int32_t format, int32_t view_format) noexcept {
	if (const auto sink = g_failure_sink.load(std::memory_order_acquire)) {
		sink(kind, cause, format, view_format);
	}
}

void Failure(EventKind kind, OpKind op, uint64_t shader, std::string_view cause, std::string_view format) noexcept {
	if (On()) [[unlikely]] {
		++t_failure_serial;
		Detail::Add(kind == EventKind::NullImage ? Counter::NullImages : Counter::Skipped, 1);
		Detail::Tally(kind, op, shader, cause, format);
	}
}

namespace Detail {

uint16_t Enter(Stage stage) noexcept {
	auto* state = Current();
	if (state == nullptr) return NoNode;
	const auto now     = Tsc();
	const auto current = state->current.load(std::memory_order_relaxed);
	Bump(state->self[current], now - state->mark.load(std::memory_order_relaxed));
	state->mark.store(now, std::memory_order_relaxed);
	const auto index = static_cast<uint8_t>(stage);
	const auto node  = state->stage[current] == index ? current : Child(*state, current, index);
	state->current.store(node, std::memory_order_relaxed);
	Bump(state->enters[node], 1u);
	return current;
}

void Leave(uint16_t previous) noexcept {
	auto* state = t_state;
	if (state == nullptr) return;
	Settle(*state, Tsc());
	state->current.store(previous, std::memory_order_relaxed);
}

void Add(Counter counter, uint64_t count) noexcept {
	auto* state = Current();
	if (state != nullptr) Bump(state->counts[static_cast<size_t>(counter)], count);
}

uint16_t BeginOperation(Stage stage, OpKind kind) noexcept {
	const auto previous = Enter(stage);
	auto*      state    = t_state;
	if (previous == NoNode || state == nullptr) return previous;
	if (state->op_start.load(std::memory_order_relaxed) != 0) return previous;
	for (size_t index = 0; index < OpCounterCount; ++index) {
		state->op_base[index] = state->counts[static_cast<size_t>(OpCounters[index])].load(std::memory_order_relaxed);
	}
	state->op_shader.store(0, std::memory_order_relaxed);
	state->op_kind.store(static_cast<uint8_t>(kind), std::memory_order_relaxed);
	state->op_start.store(state->mark.load(std::memory_order_relaxed), std::memory_order_relaxed);
	return static_cast<uint16_t>(previous | TrackerBit);
}

void EndOperation(uint16_t marked) noexcept {
	auto* state = t_state;
	if (state == nullptr) return;
	const auto previous = static_cast<uint16_t>(marked & ~TrackerBit);
	const auto start    = state->op_start.load(std::memory_order_relaxed);
	if ((marked & TrackerBit) != 0 && start != 0) {
		const auto count = [state](Counter counter) {
			return state->counts[static_cast<size_t>(counter)].load(std::memory_order_relaxed);
		};
		TopOp op;
		op.ticks       = Tsc() - start;
		op.shader      = state->op_shader.load(std::memory_order_relaxed);
		op.kind        = state->op_kind.load(std::memory_order_relaxed);
		op.slots       = count(Counter::TableSlotsResolved) - state->op_base[0];
		op.descriptors = count(Counter::DescriptorsWritten) - state->op_base[1];
		op.barriers    = count(Counter::Barriers) - state->op_base[2];
		if (state->top_count < TopOps) {
			state->top[state->top_count++] = op;
		} else {
			auto* smallest = std::min_element(std::begin(state->top), std::end(state->top),
			                                  [](const TopOp& a, const TopOp& b) { return a.ticks < b.ticks; });
			if (smallest->ticks < op.ticks) *smallest = op;
		}
		state->op_start.store(0, std::memory_order_relaxed);
	}
	Leave(previous);
}

void NoteShader(uint64_t hash) noexcept {
	auto* state = t_state;
	if (state != nullptr && state->op_start.load(std::memory_order_relaxed) != 0) {
		state->op_shader.store(hash, std::memory_order_relaxed);
	}
}

void NoteSubmit() noexcept {
	auto* state = Current();
	if (state != nullptr) Bump(state->submits[state->current.load(std::memory_order_relaxed)], 1u);
}

void SetGauge(Gauge gauge, uint64_t value) noexcept {
	auto* global = g_state.load(std::memory_order_acquire);
	if (global != nullptr) global->gauges[static_cast<size_t>(gauge)].store(value, std::memory_order_relaxed);
}

void Event(EventKind kind, OpKind op, uint64_t shader, uint64_t variant, double ms, std::string_view cause) noexcept {
	auto* global = g_state.load(std::memory_order_acquire);
	if (global == nullptr) return;
	std::scoped_lock lock(global->event_mutex);
	const auto       seq   = global->event_seq++;
	auto&            event = global->events[seq % EventRing];
	event.seq              = seq;
	event.kind             = static_cast<uint8_t>(kind);
	event.op               = static_cast<uint8_t>(op);
	event.shader           = shader;
	event.variant          = variant;
	event.ms               = ms;
	Copy(event.cause, sizeof(event.cause), cause);
}

void Tally(EventKind kind, OpKind op, uint64_t shader, std::string_view cause, std::string_view detail) noexcept {
	auto* global = g_state.load(std::memory_order_acquire);
	if (global == nullptr) return;
	cause            = cause.substr(0, sizeof(TallyEntry::cause) - 1);
	detail           = detail.substr(0, sizeof(TallyEntry::detail) - 1);
	const auto key   = Hash(Hash((shader * 0x9e3779b97f4a7c15ull) ^ (uint64_t {static_cast<uint8_t>(kind)} << 8u) ^
	                                 static_cast<uint8_t>(op),
	                             cause),
	                        detail) |
	                 1u;
	const auto home  = static_cast<size_t>(key % TallySize);
	const auto match = [&](const TallyEntry& entry) {
		return entry.shader == shader && entry.kind == static_cast<uint8_t>(kind) && entry.op == static_cast<uint8_t>(op) &&
		       cause == entry.cause && detail == entry.detail;
	};
	for (size_t probe = 0; probe < TallyProbe; ++probe) {
		auto&      entry = global->tally[(home + probe) % TallySize];
		const auto held  = entry.key.load(std::memory_order_acquire);
		if (held == 0) break;
		if (held == key && match(entry)) {
			entry.count.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	std::scoped_lock lock(global->tally_mutex);
	for (size_t probe = 0; probe < TallyProbe; ++probe) {
		auto&      entry = global->tally[(home + probe) % TallySize];
		const auto held  = entry.key.load(std::memory_order_relaxed);
		if (held == key && match(entry)) {
			entry.count.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		if (held != 0) continue;
		entry.shader = shader;
		entry.kind   = static_cast<uint8_t>(kind);
		entry.op     = static_cast<uint8_t>(op);
		Copy(entry.cause, sizeof(entry.cause), cause);
		Copy(entry.detail, sizeof(entry.detail), detail);
		entry.count.store(1, std::memory_order_relaxed);
		entry.key.store(key, std::memory_order_release);
		return;
	}
	global->tally_lost.fetch_add(1, std::memory_order_relaxed);
}

}

uint64_t CurrentShader() noexcept {
	auto* state = t_state;
	return state != nullptr && state->op_start.load(std::memory_order_relaxed) != 0
	           ? state->op_shader.load(std::memory_order_relaxed)
	           : 0;
}

namespace {

bool StartAt(const std::filesystem::path& directory, uint32_t gpu_every, uint32_t partial_ms, uint64_t rotate_bytes) {
	std::scoped_lock lock(g_start_mutex);
	if (g_state.load(std::memory_order_relaxed) != nullptr) return false;
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	const auto path = directory / "frames.jsonl";
	auto       prev = path;
	prev.replace_extension(".1.jsonl");
	std::filesystem::remove(prev, error);
	auto* file = OpenPath(path, "wb");
	if (file == nullptr) {
		std::fprintf(stderr, "[kyty-frame-profile] off: cannot write %s\n", PathUtf8(path).c_str());
		return false;
	}
	std::setvbuf(file, nullptr, _IOFBF, 1u << 20u);
	auto* state       = new State;
	state->threads    = std::make_unique<ThreadState[]>(MaxThreads);
	state->ring       = std::unique_ptr<Snapshot[]>(new Snapshot[RingSize]);
	state->events     = std::make_unique<EventRecord[]>(EventRing);
	state->tally      = std::make_unique<TallyEntry[]>(TallySize);
	state->file       = file;
	state->path       = path;
	state->gpu_every  = gpu_every;
	state->partial_ms = std::max<uint32_t>(partial_ms, 10);
	state->rotate_bytes = rotate_bytes;
	state->directory  = directory;
	state->start_tsc  = Tsc();
	state->start_ns   = SteadyNs();
	state->meta       = MetaLine(*state);
	std::fwrite(state->meta.data(), 1, state->meta.size(), file);
	std::fflush(file);
	state->file_bytes = state->meta.size();
	g_state.store(state, std::memory_order_release);
	state->writer     = std::thread([state] { Writer(*state).Run(); });
	Detail::g_on.store(true, std::memory_order_release);
	std::fprintf(stderr,
	             "[kyty-frame-profile] on: one line per flip in %s, GPU busy time on every frame and per operation on %s, "
	             "partial lines every %u ms; flame.svg and report.md are rewritten in %s every 30 s and at exit\n",
	             PathUtf8(path).c_str(), gpu_every != 0 ? fmt::format("one frame in {}", gpu_every).c_str() : "no frame",
	             state->partial_ms, PathUtf8(directory).c_str());
	return true;
}

uint32_t NumberFrom(const char* name, uint32_t fallback) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == '\0') return fallback;
	return static_cast<uint32_t>(std::strtoul(text, nullptr, 10));
}

}

bool Start(const std::string& directory, uint32_t gpu_every, uint32_t partial_ms) {
	return StartAt(PathFromUtf8OrNative(directory), gpu_every, partial_ms, RotateBytes);
}

void Configure() {
	if (g_state.load(std::memory_order_acquire) != nullptr) {
		return;
	}
	std::call_once(g_configure_once, [] {
		if (g_state.load(std::memory_order_acquire) != nullptr) {
			return;
		}
		const auto env_value = ReadEnvUtf8("KYTY_FRAME_PROFILE");
		const auto target    = ParseTarget(env_value ? env_value->c_str() : nullptr);
		if (!target.on) {
			std::fprintf(stderr, "[kyty-frame-profile] off: KYTY_FRAME_PROFILE=%s\n",
			             env_value ? env_value->c_str() : "");
			return;
		}
		const auto every = NumberFrom("KYTY_FRAME_PROFILE_GPU_EVERY", 30);
		if (!target.automatic) {
			Start(target.folder, every, 2000);
			return;
		}
		std::error_code error;
		const auto      root = std::filesystem::current_path(error) / "_FrameProfile";
		const auto      keep = NumberFrom("KYTY_FRAME_PROFILE_KEEP", DefaultKeepRuns);
		if (keep == 0) {
			PruneRuns(root, UINT32_MAX, 0);
		} else {
			PruneRuns(root, keep - 1, DefaultRunFolderBytes);
		}
		const auto folder = NewRunFolder(root, std::time(nullptr));
		if (folder.empty()) {
			std::fprintf(stderr, "[kyty-frame-profile] off: cannot create a run folder in %s\n", PathUtf8(root).c_str());
			return;
		}
		StartAt(folder, every, 2000, AutomaticRotateBytes);
	});
}

void NameThread(const char* name) noexcept {
	if (name == nullptr) return;
	t_kind = KindOfThreadName(name);
	Configure();
	if (!On()) return;
	if (t_state != nullptr) {
		t_state->kind.store(static_cast<uint8_t>(t_kind), std::memory_order_relaxed);
		return;
	}
	Attach();
}

void Stop() {
	std::scoped_lock lock(g_start_mutex);
	auto* state = g_state.load(std::memory_order_acquire);
	if (state == nullptr || state->stopping.load(std::memory_order_relaxed)) return;
	Detail::g_gpu_ops.store(false, std::memory_order_release);
	Detail::g_on.store(false, std::memory_order_release);
	state->stopping.store(true, std::memory_order_release);
	if (state->writer.joinable()) state->writer.join();
	state->gpu_timer.store(nullptr, std::memory_order_release);
	if (state->file != nullptr) std::fclose(state->file);
	state->file = nullptr;
}

uint32_t GpuEvery() noexcept {
	auto* state = g_state.load(std::memory_order_acquire);
	return state != nullptr && On() ? state->gpu_every : 0;
}

uint64_t OpenFrame() noexcept {
	auto* state = g_state.load(std::memory_order_acquire);
	return state != nullptr ? state->frame.load(std::memory_order_relaxed) + 1 : 0;
}

void SetGpuTimer(GpuTimer* timer) noexcept {
	auto* state = g_state.load(std::memory_order_acquire);
	if (state != nullptr) state->gpu_timer.store(timer, std::memory_order_release);
}

void EndFrame(int32_t gpu_slot) noexcept {
	auto* global = g_state.load(std::memory_order_acquire);
	if (global == nullptr || !On()) return;
	auto*      state = Current();
	const auto now   = Tsc();
	if (state != nullptr) Settle(*state, now);
	const auto frame = global->frame.fetch_add(1, std::memory_order_relaxed) + 1;
	const auto write = global->ring_write.load(std::memory_order_relaxed);
	if (write - global->ring_read.load(std::memory_order_acquire) >= RingSize) {
		global->dropped.fetch_add(1, std::memory_order_relaxed);
		if (state != nullptr) state->top_count = 0;
		if (auto* timer = global->gpu_timer.load(std::memory_order_acquire); timer != nullptr && gpu_slot >= 0) {
			timer->Abandon(gpu_slot);
		}
		return;
	}
	auto& snapshot     = global->ring[write % RingSize];
	snapshot.frame     = frame;
	snapshot.tsc       = now;
	snapshot.steady_ns = SteadyNs();
	snapshot.gpu_slot  = gpu_slot;
	snapshot.flipper   = state != nullptr ? static_cast<int32_t>(state - global->threads.get()) : -1;
	snapshot.dropped   = global->dropped.exchange(0, std::memory_order_relaxed);
	snapshot.open      = {};
	snapshot.top_count = 0;
	if (state != nullptr) {
		snapshot.top_count = state->top_count;
		std::copy_n(state->top, state->top_count, snapshot.top);
		state->top_count = 0;
	}
	Capture(*global, snapshot, now, true);
	global->ring_write.store(write + 1, std::memory_order_release);
}

}
