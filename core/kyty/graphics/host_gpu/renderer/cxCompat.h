#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CX_COMPAT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CX_COMPAT_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string_view>

extern "C++" {
inline volatile std::atomic_uint32_t kyty_local_table_xpr_mode {2};
inline volatile std::atomic_uint32_t kyty_local_table_memo_verify {0};
inline volatile std::atomic_uint32_t kyty_local_speculate_mode {0};
inline volatile std::atomic_uint32_t kyty_local_speculations_live {0};
}

namespace Libs::Graphics {

namespace TableCount {
enum Kind : uint32_t { Event, PairRefused, DrawRefused, Kinds };
struct Slot {
	std::atomic<const char*> what {nullptr};
	std::atomic<uint64_t>    count {0};
};
inline constexpr size_t                            Slots = 256;
inline std::array<std::array<Slot, Slots>, Kinds> g_slots {};
inline std::atomic<uint64_t>* ResolveSlot(const char* what, Kind kind) noexcept {
	auto&  slots = g_slots[kind];
	size_t at    = (reinterpret_cast<uintptr_t>(what) * 0x9e3779b97f4a7c15ull) >> 56u;
	for (size_t probe = 0; probe < Slots; ++probe, at = (at + 1) & (Slots - 1)) {
		auto&       slot = slots[at];
		const char* held = slot.what.load(std::memory_order_acquire);
		if (held == nullptr && slot.what.compare_exchange_strong(held, what, std::memory_order_acq_rel)) held = what;
		if (held == what) return &slot.count;
	}
	return nullptr;
}
struct Batch {
	struct Entry {
		const char*            what    = nullptr;
		std::atomic<uint64_t>* counter = nullptr;
		uint64_t               pending = 0;
		uint8_t                kind    = 0;
	};
	static constexpr size_t                   Sets = 64;
	static constexpr size_t                   Ways = 2;
	std::array<std::array<Entry, Ways>, Sets> sets {};
	std::array<uint8_t, Sets>                 victim {};
	void Flush() noexcept {
		for (auto& set: sets) {
			for (auto& entry: set) {
				if (entry.counter != nullptr && entry.pending != 0) {
					entry.counter->fetch_add(entry.pending, std::memory_order_relaxed);
					entry.pending = 0;
				}
			}
		}
	}
	~Batch() { Flush(); }
};
inline thread_local Batch* g_active_batch = nullptr;
struct UseBatch {
	Batch* previous = nullptr;
	explicit UseBatch(Batch* batch) noexcept: previous(g_active_batch) { g_active_batch = batch; }
	~UseBatch() noexcept { g_active_batch = previous; }
	UseBatch(const UseBatch&)            = delete;
	UseBatch& operator=(const UseBatch&) = delete;
};
inline void FlushCurrent() noexcept {
	if (g_active_batch != nullptr) g_active_batch->Flush();
}
inline void Add(const char* what, Kind kind = Event, uint64_t n = 1) noexcept {
	if (what == nullptr || n == 0) return;
	auto* batch = g_active_batch;
	if (batch == nullptr) {
		if (auto* counter = ResolveSlot(what, kind); counter != nullptr) {
			counter->fetch_add(n, std::memory_order_relaxed);
		}
		return;
	}
	const size_t set_idx =
	    (((reinterpret_cast<uintptr_t>(what) * 0x9e3779b97f4a7c15ull) >> 58u) ^ static_cast<size_t>(kind)) & (Batch::Sets - 1u);
	auto& set = batch->sets[set_idx];
	for (auto& entry: set) {
		if (entry.what == what && entry.kind == static_cast<uint8_t>(kind) && entry.counter != nullptr) {
			entry.pending += n;
			if (entry.pending >= 4096u) {
				entry.counter->fetch_add(entry.pending, std::memory_order_relaxed);
				entry.pending = 0;
			}
			return;
		}
	}
	auto* counter = ResolveSlot(what, kind);
	if (counter == nullptr) return;
	if (n >= 4096u) {
		counter->fetch_add(n, std::memory_order_relaxed);
		return;
	}
	size_t way = batch->victim[set_idx] & 1u;
	for (size_t i = 0; i < Batch::Ways; ++i) {
		if (set[i].counter == nullptr) {
			way = i;
			break;
		}
	}
	batch->victim[set_idx] = static_cast<uint8_t>(way ^ 1u);
	auto& entry            = set[way];
	if (entry.counter != nullptr && entry.pending != 0) {
		entry.counter->fetch_add(entry.pending, std::memory_order_relaxed);
	}
	entry = {what, counter, n, static_cast<uint8_t>(kind)};
}
inline uint64_t TableNow() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline uint64_t TableSampleStart() noexcept {
	static thread_local uint32_t calls = 0;
	return (++calls & 15u) == 0 ? TableNow() : 0;
}
}

namespace Spec {
struct State {
	const char* refused = nullptr;
	void        NoteSet(uint64_t) {}
	void        NoteBufferRange(uint64_t, uint64_t) {}
	void        NoteCleanRead(uint64_t, uint64_t) {}
	bool        JournalIntersects(uint64_t, uint64_t) const { return false; }
};
[[nodiscard]] inline State* Current() noexcept { return nullptr; }
[[nodiscard]] inline bool   On() noexcept { return false; }
inline void Refuse(const char* why) noexcept {
	TableCount::Add(why);
}
}

namespace LiveCounters {
enum Id : uint32_t {
	TableDrawNative, TableStoreDeferred, TableStoreTargets, TableRingSharedBytes, TableRingShared, TableRegistered,
	TableStoreVariant, TableRingCopies, TableRingBytes, TableRefusedSets,
	TableNoSet, TableMemoVerified, TableMemoMismatch, TableMemoHits, TableGatherMemoHits,
	TableEvaluations, TableDraws, TableContinued,
	ScoutUsedBacking, ScoutUsed, ScoutLostWritten, ScoutLostWriteBack, ScoutLostWatched,
	ScoutLostRegisters, ScoutLostPair, ScoutLostNoView, ScoutLostMissing, ScoutLostEpoch,
	ScoutLostDirty, ScoutLostChanged, ScoutChecks,
	Count
};
inline void Add(Id, uint64_t = 1) noexcept {}
}

namespace LiveCensus {
enum Kind : uint32_t { DrawPhase };
struct Scope {
	Scope(Kind, uint32_t, uint32_t) noexcept {}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;
};
}

namespace LiveSwitch {
inline std::atomic<int64_t>& Find(std::string_view, int64_t fallback) {
	static std::atomic<int64_t> value {0};
	value.store(fallback, std::memory_order_relaxed);
	return value;
}
}

namespace SlowLog {
inline double HitchThreshold() noexcept { return 0.0; }
}

namespace FrameGen {
inline bool Enabled() noexcept { return false; }
inline bool WantsCamera() noexcept { return false; }
inline bool IsGbufferVertexShader(uint64_t) noexcept { return false; }
}

}

#endif
