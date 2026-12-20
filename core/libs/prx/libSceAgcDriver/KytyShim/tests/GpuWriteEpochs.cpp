#include "graphics/host_gpu/renderer/cache/gpuWriteEpochs.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace {

using Libs::Graphics::GpuWriteEpochTracker;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		++g_failures;
	}
}

void SameEpochAndDisjointRegionHit() {
	constexpr uint64_t RegionSize = 0x100000;
	GpuWriteEpochTracker tracker(16, RegionSize, 8);
	const uint64_t base = 2 * RegionSize + 0x1000;
	const uint64_t epoch0 = tracker.Generation();
	Check(tracker.UnwrittenSince(epoch0, base, 0x2000), "same epoch returns true");

	for (uint32_t i = 0; i < 32; ++i) {
		tracker.NoteWrite((5 + (i % 8)) * RegionSize + i * 0x100, 0x80);
	}
	Check(tracker.UnwrittenSince(epoch0, base, 0x2000),
	      "disjoint region stays true after exceeding journal capacity");
	Check(!tracker.UnwrittenSince(epoch0, 5 * RegionSize, 0x100),
	      "written region after journal eviction returns false");
}

void SameRegionJournalAndOverlap() {
	constexpr uint64_t RegionSize = 0x100000;
	GpuWriteEpochTracker tracker(16, RegionSize, 8);
	const uint64_t base = RegionSize + 0x1000;
	const uint64_t epoch0 = tracker.Generation();

	tracker.NoteWrite(RegionSize + 0x4000, 0x1000);
	tracker.NoteWrite(RegionSize + 0x8000, 0x1000);
	Check(tracker.UnwrittenSince(epoch0, base, 0x2000),
	      "same-region disjoint write returns true within journal");

	tracker.NoteWrite(base + 0x1000, 0x800);
	Check(!tracker.UnwrittenSince(epoch0, base, 0x2000),
	      "same-region overlapping write returns false");

	const uint64_t epoch1 = tracker.Generation();
	for (uint32_t i = 0; i < 8; ++i) {
		tracker.NoteWrite(RegionSize + 0x20000 + i * 0x100, 0x80);
	}
	Check(tracker.UnwrittenSince(epoch1, base, 0x2000),
	      "journal capacity exact 8 entries still resolves disjoint");
	tracker.NoteWrite(RegionSize + 0x30000, 0x80);
	Check(!tracker.UnwrittenSince(epoch1, base, 0x2000),
	      "exceeding journal capacity in dirty region falls back to false");
}

void GlobalNonGuestAndEdges() {
	constexpr uint64_t RegionSize = 0x100000;
	GpuWriteEpochTracker tracker(8, RegionSize, 8);
	const uint64_t epoch0 = tracker.Generation();
	tracker.NoteNonGuest();
	const uint64_t epoch1 = tracker.Generation();
	Check(epoch1 == epoch0 + 1, "NoteNonGuest increments generation");
	Check(tracker.UnwrittenSince(epoch0, 0x1000, 0x1000), "NoteNonGuest keeps prior epochs valid");

	tracker.NoteWrite(0x2000, 0);
	Check(tracker.UnwrittenSince(epoch0, 0x2000, 0x1000), "zero-size write acts as NoteNonGuest");

	Check(!tracker.UnwrittenSince(epoch0, 0x1000, 0), "zero query size returns false");
	Check(!tracker.UnwrittenSince(epoch0, std::numeric_limits<uint64_t>::max() - 0x10, 0x20),
	      "wrapping query returns false");
	Check(!tracker.UnwrittenSince(epoch0, 10 * RegionSize, 0x100), "out-of-bounds region returns false");
	Check(!tracker.UnwrittenSince(epoch1 + 10, 0x1000, 0x1000), "future epoch returns false");

	tracker.NoteGlobal();
	Check(!tracker.UnwrittenSince(epoch0, 3 * RegionSize, 0x1000), "NoteGlobal invalidates epoch0");
	Check(!tracker.UnwrittenSince(epoch1, 3 * RegionSize, 0x1000), "NoteGlobal invalidates epoch1");
	const uint64_t epoch2 = tracker.Generation();
	Check(tracker.UnwrittenSince(epoch2, 3 * RegionSize, 0x1000), "post-NoteGlobal epoch is valid");

	tracker.NoteWrite(std::numeric_limits<uint64_t>::max() - 0x10, 0x20);
	Check(!tracker.UnwrittenSince(epoch2, 4 * RegionSize, 0x1000), "wrapping write triggers NoteGlobal");
}

void ForEachWriteSinceChecks() {
	constexpr uint64_t RegionSize = 0x100000;
	GpuWriteEpochTracker tracker(16, RegionSize, 8);
	const uint64_t       epoch0 = tracker.Generation();
	std::vector<std::pair<uint64_t, uint64_t>> seen;
	const auto collect = [&](uint64_t begin, uint64_t size) { seen.emplace_back(begin, size); };
	Check(tracker.ForEachWriteSince(epoch0, collect) && seen.empty(), "same epoch yields no writes");

	tracker.NoteWrite(RegionSize + 0x1000, 0x800);
	tracker.NoteNonGuest();
	tracker.NoteWrite(2 * RegionSize + 0x4000, 0x1000);
	tracker.NoteWrite(RegionSize + 0x2000, 0);
	const uint64_t epoch1 = tracker.Generation();
	seen.clear();
	Check(tracker.ForEachWriteSince(epoch0, collect) && seen.size() == 2 &&
	          seen[0] == std::pair<uint64_t, uint64_t> {RegionSize + 0x1000, 0x800} &&
	          seen[1] == std::pair<uint64_t, uint64_t> {2 * RegionSize + 0x4000, 0x1000},
	      "ForEachWriteSince reports exact guest ranges and skips non-guest entries");
	Check(!tracker.ForEachWriteSince(epoch1 + 5, collect), "future epoch returns false");

	for (uint32_t i = 0; i < 9; ++i) {
		tracker.NoteWrite(3 * RegionSize + i * 0x100, 0x80);
	}
	Check(!tracker.ForEachWriteSince(epoch1, collect), "journal overflow returns false");

	const uint64_t epoch2 = tracker.Generation();
	tracker.NoteGlobal();
	Check(!tracker.ForEachWriteSince(epoch2, collect), "NoteGlobal invalidates prior epochs");
	const uint64_t epoch3 = tracker.Generation();
	seen.clear();
	Check(tracker.ForEachWriteSince(epoch3, collect) && seen.empty(), "post-global epoch succeeds");
}

void SuperChunkColdSkipAndEdges() {
	constexpr uint64_t RegionSize = 0x10000;
	GpuWriteEpochTracker tracker(300, RegionSize, 8);
	const uint64_t epoch0 = tracker.Generation();

	tracker.NoteWrite(70 * RegionSize + 0x100, 0x80);
	Check(tracker.UnwrittenSince(epoch0, 0, 64 * RegionSize), "clean super-chunks skip");
	Check(tracker.UnwrittenSince(epoch0, 64 * RegionSize, 6 * RegionSize),
	      "partial head chunk clean before dirty region");
	Check(tracker.UnwrittenSince(epoch0, 71 * RegionSize, 220 * RegionSize),
	      "trailing partial and full super-chunks stay clean");
	Check(!tracker.UnwrittenSince(epoch0, 65 * RegionSize, 6 * RegionSize),
	      "partial chunk containing dirty region overlapping query returns false");
	Check(tracker.UnwrittenSince(epoch0, 65 * RegionSize, 5 * RegionSize + 0x10),
	      "partial chunk write outside query resolves disjoint via journal");

	for (uint32_t i = 0; i < 10; ++i) {
		tracker.NoteWrite((160 + i) * RegionSize, 0x40);
	}
	Check(!tracker.UnwrittenSince(epoch0, 128 * RegionSize, 64 * RegionSize),
	      "full-chunk dirty short-circuit returns false when journal evicted");
	Check(tracker.UnwrittenSince(epoch0, 192 * RegionSize, 64 * RegionSize),
	      "adjacent full clean chunks remain true after journal eviction");

	const uint64_t epoch1 = tracker.Generation();
	tracker.NoteWrite(290 * RegionSize + 0x400, 0x200);
	Check(!tracker.UnwrittenSince(epoch1, 256 * RegionSize, 44 * RegionSize),
	      "short tail chunk detects write near non-chunk-multiple end");
	Check(tracker.UnwrittenSince(epoch1, 256 * RegionSize, 32 * RegionSize),
	      "prefix before short tail chunk stays clean");

	constexpr uint64_t NonPow2Region = 0x30000;
	GpuWriteEpochTracker non_pow2(50, NonPow2Region, 8);
	const uint64_t np_epoch = non_pow2.Generation();
	for (uint32_t i = 0; i < 9; ++i) {
		non_pow2.NoteWrite(40 * NonPow2Region + i * 0x100, 0x40);
	}
	Check(non_pow2.UnwrittenSince(np_epoch, 0, 39 * NonPow2Region),
	      "non-pow2 region size clean across chunk boundary");
	Check(!non_pow2.UnwrittenSince(np_epoch, 32 * NonPow2Region, 18 * NonPow2Region),
	      "non-pow2 partial tail chunk detects evicted write");
}

}

int main() {
	SameEpochAndDisjointRegionHit();
	SameRegionJournalAndOverlap();
	GlobalNonGuestAndEdges();
	ForEachWriteSinceChecks();
	SuperChunkColdSkipAndEdges();
	{
		constexpr size_t FullRegions = 4'194'304;
		constexpr uint64_t RegionSize = 4ull << 20u;
		GpuWriteEpochTracker full(FullRegions, RegionSize);
		const uint64_t epoch0 = full.Generation();
		full.NoteWrite(16ull * RegionSize + 0x100, 0x80);
		Check(full.UnwrittenSince(epoch0, 32ull * RegionSize, 0x1000),
		      "sparse full-range tracker resolves untouched regions cleanly");
		Check(!full.UnwrittenSince(epoch0, 16ull * RegionSize, 0x1000),
		      "sparse full-range tracker detects dirty region");
	}
	if (g_failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_gpu_write_epochs: ok");
	return 0;
}
