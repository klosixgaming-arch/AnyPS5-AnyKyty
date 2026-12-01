#include "graphics/host_gpu/renderer/cache/settledMetadata.h"

#include <cstdint>
#include <cstdio>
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

}

int main() {
	LargeSettledWorkingSetKeepsEpoch();
	CoalescesAdjacentAndOverlapping();
	ForgetUnsettledIsNoOpAndHoleSplits();
	OverflowClearsAndBumpsEpoch();
	ForgetHistoryTracksRangesAndOverflow();
	if (g_failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_settled_metadata: ok");
	return 0;
}
