#include "graphics/host_gpu/renderer/cache/settledMetadata.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Libs::Graphics::SettledMetadataTracker;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		++g_failures;
	}
}

void LargeSettledWorkingSetKeepsEpoch() {
	SettledMetadataTracker tracker;
	const auto             initial_epoch = tracker.Epoch();
	constexpr uint64_t     Stride        = 0x2000;
	constexpr uint64_t     Size          = 0x1000;
	constexpr uint32_t     Count         = 1024;
	for (uint32_t i = 0; i < Count; ++i) {
		tracker.Note(0x10000000ull + uint64_t {i} * Stride, Size);
	}
	Check(tracker.Epoch() == initial_epoch, "settling 1024 disjoint ranges bumped epoch");
	Check(tracker.RangeCount() == Count, "settled range count mismatch after 1024 disjoint inserts");
	for (uint32_t i = 0; i < Count; ++i) {
		Check(tracker.MaybeSettled(0x10000000ull + uint64_t {i} * Stride, Size),
		      "settled range missing from MaybeSettled");
	}
	Check(!tracker.MaybeSettled(0x80000000ull, Size), "unsettled outside range reported settled");
}

void CoalescesAdjacentAndOverlapping() {
	SettledMetadataTracker tracker;
	const auto             epoch0 = tracker.Epoch();
	tracker.Note(0x20000000ull, 0x1000);
	tracker.Note(0x20001000ull, 0x1000);
	tracker.Note(0x20001800ull, 0x1800);
	tracker.Note(0x1fffe000ull, 0x2000);
	tracker.Note(0x20000800ull, 0x1000);
	Check(tracker.RangeCount() == 1u, "adjacent and overlapping notes did not coalesce into 1 interval");
	Check(tracker.Epoch() == epoch0, "coalescing Note bumped epoch");
}

void ForgetUnsettledIsNoOpAndHoleSplits() {
	SettledMetadataTracker tracker;
	tracker.Note(0x30000000ull, 0x10000);
	const auto epoch1 = tracker.Epoch();
	Check(!tracker.Forget(0x20000000ull, 0x1000), "forgetting unsettled low range returned true");
	Check(!tracker.Forget(0x30010000ull, 0x1000), "forgetting unsettled adjacent high range returned true");
	Check(tracker.Epoch() == epoch1, "forgetting unsettled range bumped epoch");

	Check(tracker.Forget(0x30004000ull, 0x4000), "forgetting interior hole returned false");
	const auto epoch2 = tracker.Epoch();
	Check(epoch2 > epoch1, "forgetting interior hole did not bump epoch");
	Check(tracker.RangeCount() == 2u, "forgetting interior hole did not split interval into 2 siblings");
	Check(!tracker.Forget(0x30004000ull, 0x4000), "forgetting already punched hole returned true");
	Check(tracker.Epoch() == epoch2, "forgetting already punched hole bumped epoch");

	Check(tracker.Forget(0x30000000ull, 0x4000), "left sibling lost after hole split");
	const auto epoch3 = tracker.Epoch();
	Check(epoch3 > epoch2, "forgetting left sibling did not bump epoch");
	Check(tracker.RangeCount() == 1u, "right sibling missing after forgetting left sibling");

	Check(tracker.Forget(0x30008000ull, 0x8000), "right sibling lost after hole split");
	Check(tracker.Epoch() > epoch3, "forgetting right sibling did not bump epoch");
	Check(tracker.RangeCount() == 0u, "tracker not empty after forgetting both siblings");
	Check(!tracker.MaybeSettled(0x30000000ull, 0x10000), "empty tracker reported settled range");
}

void OverflowClearsAndBumpsEpoch() {
	SettledMetadataTracker tracker(8);
	const auto             epoch0 = tracker.Epoch();
	for (uint32_t i = 0; i < 8; ++i) {
		tracker.Note(0x40000000ull + uint64_t {i} * 0x20000, 0x1000);
	}
	Check(tracker.Epoch() == epoch0, "filling up to MaxRanges bumped epoch prematurely");
	Check(tracker.RangeCount() == 8u, "expected 8 ranges before overflow");

	tracker.Note(0x50000000ull, 0x1000);
	Check(tracker.Epoch() > epoch0, "overflow past MaxRanges did not bump epoch");
	Check(tracker.RangeCount() == 1u, "overflow past MaxRanges did not clear old intervals");
	Check(!tracker.MaybeSettled(0x40000000ull, 0x1000), "cleared range before 0x40000000 still marked settled");
	Check(tracker.MaybeSettled(0x50000000ull, 0x1000), "post-overflow range missing from MaybeSettled");
}

void ForgetHistoryTracksRangesAndOverflow() {
	SettledMetadataTracker tracker(8);
	for (uint32_t i = 0; i < 4; ++i) {
		tracker.Note(0x60000000ull + uint64_t {i} * 0x10000, 0x4000);
	}
	const auto e0 = tracker.Epoch();
	Check(!tracker.Forget(0x70000000ull, 0x1000), "no-op forget modified state");
	std::vector<std::pair<uint64_t, uint64_t>> seen;
	Check(tracker.ForEachForgetSince(e0, [&](uint64_t a, uint64_t s) { seen.emplace_back(a, s); }) && seen.empty(),
	      "no-op forget emitted history entry");

	Check(tracker.Forget(0x60000000ull, 0x2000), "first disjoint forget failed");
	Check(tracker.Forget(0x60020000ull, 0x1000), "second disjoint forget failed");
	Check(tracker.ForEachForgetSince(e0, [&](uint64_t a, uint64_t s) { seen.emplace_back(a, s); }),
	      "ForEachForgetSince failed after two forgets");
	Check(seen.size() == 2u && seen[0] == std::pair<uint64_t, uint64_t> {0x60000000ull, 0x2000} &&
	          seen[1] == std::pair<uint64_t, uint64_t> {0x60020000ull, 0x1000},
	      "ForEachForgetSince order/range mismatch");

	const auto forced_base = tracker.Epoch();
	Check(tracker.Forget(0x71000000ull, 0x3000, true), "forced forget of unsettled range returned false");
	seen.clear();
	Check(tracker.ForEachForgetSince(forced_base, [&](uint64_t a, uint64_t s) { seen.emplace_back(a, s); }) &&
	          seen.size() == 1u && seen[0] == std::pair<uint64_t, uint64_t> {0x71000000ull, 0x3000},
	      "forced forget did not record range in history");

	const auto pre_overflow = tracker.Epoch();
	for (uint32_t i = 0; i < 8; ++i) {
		tracker.Note(0x80000000ull + uint64_t {i} * 0x20000, 0x1000);
	}
	Check(!tracker.ForEachForgetSince(pre_overflow, [](uint64_t, uint64_t) {}),
	      "Note overflow did not invalidate forget history");

	SettledMetadataTracker big(2048);
	for (uint32_t i = 0; i < 1100; ++i) {
		big.Note(0x90000000ull + uint64_t {i} * 0x10000, 0x1000);
	}
	const auto start_big = big.Epoch();
	for (uint32_t i = 0; i < 1050; ++i) {
		Check(big.Forget(0x90000000ull + uint64_t {i} * 0x10000, 0x1000), "big forget failed");
	}
	Check(!big.ForEachForgetSince(start_big, [](uint64_t, uint64_t) {}),
	      "more than ForgetHistory forgets still returned true");
}

void NoteReturnValueAndLockedStateEpoch() {
	SettledMetadataTracker tracker;
	std::atomic<uint64_t>  state_epoch {1};

	Check(!tracker.Note(0xa0000000ull, 0, &state_epoch), "zero-size Note returned true");
	Check(state_epoch.load(std::memory_order_acquire) == 1u, "zero-size Note bumped state_epoch");

	Check(tracker.Note(0xa0000000ull, 0x4000, &state_epoch), "initial Note returned false");
	Check(state_epoch.load(std::memory_order_acquire) == 2u, "initial Note did not bump state_epoch");

	Check(!tracker.Note(0xa0000000ull, 0x4000, &state_epoch), "duplicate Note returned true");
	Check(!tracker.Note(0xa0001000ull, 0x2000, &state_epoch), "subrange Note returned true");
	Check(state_epoch.load(std::memory_order_acquire) == 2u, "redundant Note bumped state_epoch");

	Check(tracker.Note(0xa0002000ull, 0x4000, &state_epoch), "extending Note returned false");
	Check(state_epoch.load(std::memory_order_acquire) == 3u, "extending Note did not bump state_epoch");

	Check(tracker.Forget(0xa0000000ull, 0x6000), "Forget failed before re-Note");
	Check(tracker.Note(0xa0000000ull, 0x4000, &state_epoch), "re-Note after Forget returned false");
	Check(state_epoch.load(std::memory_order_acquire) == 4u, "re-Note after Forget did not bump state_epoch");

	constexpr uint32_t Rounds = 2000;
	std::atomic<bool>  missed_epoch {false};
	for (uint32_t i = 0; i < Rounds && !missed_epoch.load(std::memory_order_relaxed); ++i) {
		const uint64_t addr   = 0xb0000000ull + uint64_t {i} * 0x20000u;
		const uint64_t before = state_epoch.load(std::memory_order_acquire);
		std::atomic<bool> go {false};
		std::thread       worker([&] {
			while (!go.load(std::memory_order_acquire)) {}
			if (!tracker.Note(addr, 0x4000, &state_epoch)) {
				if (state_epoch.load(std::memory_order_acquire) <= before) {
					missed_epoch.store(true, std::memory_order_release);
				}
			}
		});
		go.store(true, std::memory_order_release);
		if (!tracker.Note(addr, 0x4000, &state_epoch)) {
			if (state_epoch.load(std::memory_order_acquire) <= before) {
				missed_epoch.store(true, std::memory_order_release);
			}
		}
		worker.join();
	}
	Check(!missed_epoch.load(std::memory_order_acquire),
	      "concurrent Note returning false observed unincremented state_epoch");
}

void UnchangedSinceAdvancesAndClampsOverflow() {
	SettledMetadataTracker tracker(8);
	tracker.Note(0xc0000000ull, 0x4000);
	tracker.Note(0xc0010000ull, 0x4000);
	uint64_t zero_memo = 0u;
	Check(!tracker.UnchangedSince(zero_memo, 0xc0000000ull, 0x4000), "memo == 0 returned true");
	uint64_t memo = tracker.Epoch();
	Check(!tracker.UnchangedSince(memo, 0xc0000000ull, 0u), "size == 0 returned true");
	Check(tracker.UnchangedSince(memo, 0xc0000000ull, 0x4000), "unchanged at current epoch returned false");

	Check(tracker.Forget(0xc0010000ull, 0x4000), "disjoint forget failed");
	const auto after_disjoint = tracker.Epoch();
	Check(tracker.UnchangedSince(memo, 0xc0000000ull, 0x4000), "disjoint forget invalidated memo");
	Check(memo == after_disjoint, "UnchangedSince did not advance memo");

	Check(tracker.Forget(0xc0002000ull, 0x1000), "overlapping forget failed");
	Check(!tracker.UnchangedSince(memo, 0xc0000000ull, 0x4000), "overlapping forget did not fail UnchangedSince");
	Check(memo == after_disjoint, "failing UnchangedSince mutated memo");

	tracker.Note(0xffffffffffff0000ull, 0x8000);
	uint64_t high_memo = tracker.Epoch();
	Check(tracker.Forget(0xffffffffffff0000ull, UINT64_MAX), "overflowing Forget returned false");
	Check(!tracker.UnchangedSince(high_memo, 0xffffffffffff0000ull, 0x8000),
	      "UnchangedSince missed overflowing Forget range");

	tracker.Note(0xd0000000ull, 0x4000);
	uint64_t query_memo = tracker.Epoch();
	Check(tracker.Forget(0xd0000000ull, 0x1000), "query overflow test forget failed");
	Check(!tracker.UnchangedSince(query_memo, 0xcfff0000ull, UINT64_MAX),
	      "UnchangedSince wrapped query address + size");

	const auto pre_overflow = tracker.Epoch();
	uint64_t   ov_memo      = pre_overflow;
	for (uint32_t i = 0; i < 8; ++i) {
		tracker.Note(0xe0000000ull + uint64_t {i} * 0x20000u, 0x1000);
	}
	Check(!tracker.UnchangedSince(ov_memo, 0xd0000000ull, 0x4000),
	      "Note overflow sentinel did not reject UnchangedSince");
}

}

int main() {
	LargeSettledWorkingSetKeepsEpoch();
	CoalescesAdjacentAndOverlapping();
	ForgetUnsettledIsNoOpAndHoleSplits();
	OverflowClearsAndBumpsEpoch();
	ForgetHistoryTracksRangesAndOverflow();
	NoteReturnValueAndLockedStateEpoch();
	UnchangedSinceAdvancesAndClampsOverflow();
	if (g_failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_settled_metadata: ok");
	return 0;
}
