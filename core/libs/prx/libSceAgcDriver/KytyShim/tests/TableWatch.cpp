#include "graphics/host_gpu/renderer/pipeline/tableWatch.h"
#include "RenderExecutorTestAccess.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace Libs::Graphics;

int         g_failures = 0;
const char* g_name     = "kyty_shim_table_watch";

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED %s\n", g_name, what.c_str());
	g_failures++;
}

void JournalOrder() {
	auto journal = std::make_unique<ImageChangeJournal>();
	const auto start = journal->Head();
	std::vector<uint32_t> seen;
	Check(journal->ForEach(start, start, [&](uint32_t index) { seen.push_back(index); }) && seen.empty(),
	      "journal: an empty range is known and empty");
	for (const uint32_t index: {7u, 3u, 7u, (1u << 22u) - 1u}) {
		journal->Push(index);
	}
	Check(journal->ForEach(start, journal->Head(), [&](uint32_t index) { seen.push_back(index); }),
	      "journal: published entries are known");
	Check(seen == std::vector<uint32_t> {7u, 3u, 7u, (1u << 22u) - 1u}, "journal: entries come back in order");
	const auto head = journal->Head();
	Check(!journal->ForEach(head, head + 1, [](uint32_t) {}), "journal: a reserved but unpublished place is unknown");
	Check(!journal->ForEach(head, start, [](uint32_t) {}), "journal: a cursor ahead of the range is unknown");
}

void JournalOverflow() {
	auto       journal = std::make_unique<ImageChangeJournal>();
	const auto start   = journal->Head();
	for (uint64_t i = 0; i < ImageChangeJournal::Capacity + 1; i++) {
		journal->Push(static_cast<uint32_t>(i & 0xffffu));
	}
	const auto head = journal->Head();
	Check(!journal->ForEach(start, head, [](uint32_t) {}), "journal: an overwritten range is unknown");
	uint64_t count = 0;
	Check(journal->ForEach(head - ImageChangeJournal::Capacity, head, [&](uint32_t) { count++; }),
	      "journal: the last capacity entries are known");
	Check(count == ImageChangeJournal::Capacity, "journal: the last capacity entries are all read");
}

void JournalThreads() {
	auto                     journal = std::make_unique<ImageChangeJournal>();
	constexpr uint32_t       Writers = 4;
	constexpr uint32_t       Pushes  = 12000;
	std::atomic<uint32_t>    done {0};
	uint64_t                 cursor = journal->Head();
	const uint64_t           first  = cursor;
	std::vector<std::thread> writers;
	for (uint32_t writer = 0; writer < Writers; writer++) {
		writers.emplace_back([&, writer] {
			for (uint32_t i = 0; i < Pushes; i++) {
				journal->Push(writer);
			}
			done.fetch_add(1);
		});
	}
	std::vector<uint64_t> counts(Writers, 0);
	uint64_t              retries = 0;
	for (;;) {
		const bool finished = done.load() == Writers;
		const auto head     = journal->Head();
		std::vector<uint32_t> batch;
		if (journal->ForEach(cursor, head, [&](uint32_t index) { batch.push_back(index); })) {
			for (const auto index: batch) {
				counts[index]++;
			}
			cursor = head;
			if (finished) break;
		} else {
			retries++;
		}
	}
	for (auto& writer: writers) {
		writer.join();
	}
	Check(cursor - first == uint64_t {Writers} * Pushes, "journal threads: every push is read once");
	for (uint32_t writer = 0; writer < Writers; writer++) {
		Check(counts[writer] == Pushes, "journal threads: writer " + std::to_string(writer) + " read " +
		                                    std::to_string(counts[writer]) + " times");
	}
	(void)retries;
}

struct Checked {
	bool     valid         = false;
	bool     null_image    = false;
	uint32_t image         = 0;
	uint32_t image_version = 0;
	uint32_t slot          = 0;
	uint32_t slot_version  = 0;
};

struct World {
	std::unique_ptr<ImageChangeJournal>  images   = std::make_unique<ImageChangeJournal>();
	std::unique_ptr<TableElementJournal> elements = std::make_unique<TableElementJournal>();
	std::vector<uint32_t>                image_versions;
	std::vector<uint32_t>                slot_versions;

	void BumpImage(uint32_t image) {
		images->Push(image);
		image_versions[image]++;
	}
	void BumpSlot(uint32_t slot) {
		elements->Push(slot);
		slot_versions[slot]++;
	}
};

struct Table {
	std::vector<Checked>  checked;
	std::vector<uint32_t> slots;
	std::vector<uint32_t> images;
	TableWatch            watch;
};

void Track(Table& table, uint32_t element) {
	const auto& checked = table.checked[element];
	table.watch.Track(element, checked.valid, !checked.null_image, checked.image, checked.slot);
}

void SharedSlots() {
	auto                    images   = std::make_unique<ImageChangeJournal>();
	auto                    elements = std::make_unique<TableElementJournal>();
	TableWatch              watch;
	constexpr uint32_t      SharedSlot = 11u;
	constexpr uint32_t      OtherSlot  = 22u;
	constexpr uint32_t      MovedSlot  = 33u;
	const auto collect = [&](std::vector<uint32_t>& visited) {
		visited.clear();
		watch.Begin(3u);
		const auto image_head   = images->Head();
		const auto element_head = elements->Head();
		const bool known = watch.Collect(*images, image_head, *elements, element_head, {}, [&](uint32_t element) {
			if (watch.Consider(element)) {
				visited.push_back(element);
			}
		});
		if (known) {
			std::ranges::sort(visited);
		}
		return std::tuple {known, image_head, element_head};
	};

	watch.Begin(3u);
	watch.BeginTracking(true);
	watch.Track(0u, true, true, 100u, SharedSlot);
	watch.Track(1u, true, true, 101u, SharedSlot);
	watch.Track(2u, true, false, 0u, OtherSlot);
	watch.Finish(images->Head(), elements->Head());
	Check(watch.Valid(), "shared slots: duplicate version slots keep the watch valid");

	elements->Push(SharedSlot);
	std::vector<uint32_t> visited;
	auto [known, image_head, element_head] = collect(visited);
	Check(known && visited == std::vector<uint32_t> {0u, 1u},
	      "shared slots: bumping a shared version slot wakes all elements watching it");

	watch.BeginTracking(false);
	watch.Track(0u, true, true, 100u, MovedSlot);
	watch.Finish(image_head, element_head);
	Check(watch.Valid(), "shared slots: moving one element off a shared slot keeps the watch valid");

	elements->Push(SharedSlot);
	std::tie(known, image_head, element_head) = collect(visited);
	Check(known && visited == std::vector<uint32_t> {1u},
	      "shared slots: bumping the old shared slot after move wakes only the remaining element");
	watch.BeginTracking(false);
	watch.Finish(image_head, element_head);

	elements->Push(MovedSlot);
	std::tie(known, image_head, element_head) = collect(visited);
	Check(known && visited == std::vector<uint32_t> {0u},
	      "shared slots: bumping the destination slot wakes the moved element");

	watch.BeginTracking(false);
	watch.Track(1u, false, false, 0u, SharedSlot);
	watch.Finish(image_head, element_head);
	elements->Push(SharedSlot);
	std::tie(known, image_head, element_head) = collect(visited);
	Check(known && visited == std::vector<uint32_t> {1u},
	      "shared slots: unchecking an element moves it from slot watch to pending");

	watch.BeginTracking(false);
	watch.Track(1u, true, true, 101u, OtherSlot);
	watch.Finish(image_head, element_head);
	elements->Push(SharedSlot);
	std::tie(known, image_head, element_head) = collect(visited);
	Check(known && visited.empty(),
	      "shared slots: previous shared slot no longer wakes elements that moved away");
}

void CommittedAndRemap() {
	auto               images   = std::make_unique<ImageChangeJournal>();
	auto               elements = std::make_unique<TableElementJournal>();
	TableWatch         watch;
	constexpr uint32_t Slot0 = 10u;
	constexpr uint32_t Slot1 = 20u;
	const auto collect = [&](uint32_t count, std::vector<uint32_t>& visited) {
		visited.clear();
		watch.Begin(count);
		const auto image_head   = images->Head();
		const auto element_head = elements->Head();
		const bool known = watch.Collect(*images, image_head, *elements, element_head, {}, [&](uint32_t element) {
			if (watch.Consider(element)) {
				visited.push_back(element);
			}
		});
		if (known) {
			std::ranges::sort(visited);
		}
		return std::tuple {known, image_head, element_head};
	};

	watch.Begin(2u);
	watch.BeginTracking(true);
	watch.Track(0u, false, false, 0u, Slot0);
	watch.Track(1u, true, true, 50u, Slot1);
	watch.Finish(images->Head(), elements->Head());
	Check(watch.Pending() == 1u, "committed: unchecked element starts pending");

	watch.TrackCommitted(0u, true, 40u, Slot0);
	Check(watch.Pending() == 0u, "committed: TrackCommitted removes element from pending");

	std::vector<uint32_t> visited;
	auto [known, image_head, element_head] = collect(2u, visited);
	Check(known && visited.empty(), "committed: Collect skips promoted element while unchanged");

	watch.BeginTracking(false);
	watch.Finish(image_head, element_head);
	images->Push(40u);
	std::tie(known, image_head, element_head) = collect(2u, visited);
	Check(known && visited == std::vector<uint32_t> {0u},
	      "committed: image change wakes element promoted via TrackCommitted");

	watch.BeginTracking(false);
	watch.Track(0u, true, true, 40u, Slot0);
	watch.Finish(image_head, element_head);

	images->Push(50u);
	watch.Remap(1u);
	watch.Track(0u, true, true, 50u, Slot1);
	Check(watch.Valid(), "remap: preserves valid watch across compaction");

	std::tie(known, image_head, element_head) = collect(1u, visited);
	Check(known && visited == std::vector<uint32_t> {0u},
	      "remap: journal change before compaction still wakes remapped index without full scan");

	watch.BeginTracking(false);
	watch.Track(0u, true, true, 50u, Slot1);
	watch.Finish(image_head, element_head);
	elements->Push(Slot1);
	std::tie(known, image_head, element_head) = collect(1u, visited);
	Check(known && visited == std::vector<uint32_t> {0u},
	      "remap: subsequent slot change wakes remapped index");
}

void ScratchDeduplicatesJournal() {
	auto                       images   = std::make_unique<ImageChangeJournal>();
	auto                       elements = std::make_unique<TableElementJournal>();
	TableWatch                 watch;
	TableWatch::CollectScratch scratch;
	watch.Begin(2u);
	watch.BeginTracking(true);
	watch.Track(0u, true, true, 42u, 7u);
	watch.Track(1u, true, true, 42u, 7u);
	watch.Finish(images->Head(), elements->Head());

	for (int i = 0; i < 50; ++i) {
		images->Push(42u);
		elements->Push(7u);
	}
	const std::vector<uint32_t> bound {42u, 42u};
	watch.Begin(2u);
	const auto               image_head   = images->Head();
	const auto               element_head = elements->Head();
	TableWatch::CollectStats stats {};
	std::vector<uint32_t>    visited;
	const bool               known = watch.Collect(
	    *images, image_head, *elements, element_head, bound,
	    [&](uint32_t element) {
		    if (watch.Consider(element)) {
			    visited.push_back(element);
		    }
	    },
	    &stats, &scratch);
	std::ranges::sort(visited);
	Check(known && visited == std::vector<uint32_t> {0u, 1u},
	      "scratch: deduplicated journal still visits both watched elements");
	Check(stats.image_journal == 2u && stats.bound == 0u && stats.element_journal == 2u,
	      "scratch: duplicate image and slot pushes only invoke callbacks once per key");

	watch.BeginTracking(false);
	watch.Track(0u, true, true, 42u, 7u);
	watch.Track(1u, true, true, 42u, 7u);
	watch.Finish(image_head, element_head);

	images->Push(42u);
	watch.Begin(2u);
	const auto image_head2   = images->Head();
	const auto element_head2 = elements->Head();
	stats                    = {};
	visited.clear();
	const bool known2 = watch.Collect(
	    *images, image_head2, *elements, element_head2, {},
	    [&](uint32_t element) {
		    if (watch.Consider(element)) {
			    visited.push_back(element);
		    }
	    },
	    &stats, &scratch);
	std::ranges::sort(visited);
	Check(known2 && visited == std::vector<uint32_t> {0u, 1u} && stats.image_journal == 2u,
	      "scratch: subsequent Collect wakes newly pushed changes");
}

uint64_t g_rounds_fast = 0;
uint64_t g_rounds_full = 0;
uint64_t g_considered  = 0;
uint64_t g_elements    = 0;

void Simulate(uint32_t seed, uint32_t images, uint32_t elements, uint32_t rounds, bool overflows,
              bool share_slots = false) {
	std::mt19937 random {seed};
	const auto   pick = [&](uint32_t count) { return static_cast<uint32_t>(random() % count); };
	World        world;
	world.image_versions.assign(images, 0);
	world.slot_versions.assign(elements * 2, 0);
	Table table;
	const auto add_element = [&] {
		table.checked.emplace_back();
		table.slots.push_back(share_slots ? pick(std::max(1u, elements / 4u))
		                                  : static_cast<uint32_t>(table.slots.size()));
		table.images.push_back(pick(images));
	};
	for (uint32_t element = 0; element < elements; element++) {
		add_element();
	}
	const auto seen = [&](uint32_t element) {
		Checked checked {.valid = true, .null_image = table.images[element] == UINT32_MAX};
		checked.image         = checked.null_image ? 0 : table.images[element];
		checked.image_version = checked.null_image ? 0 : world.image_versions[checked.image];
		checked.slot          = table.slots[element];
		checked.slot_version  = world.slot_versions[checked.slot];
		return checked;
	};
	TableWatch::CollectScratch scratch;
	for (uint32_t round = 0; round < rounds; round++) {
		const auto changes = pick(6);
		for (uint32_t change = 0; change < changes; change++) {
			world.BumpImage(pick(images));
		}
		if (pick(4) == 0) {
			world.BumpSlot(table.slots[pick(static_cast<uint32_t>(table.slots.size()))]);
		}
		if (overflows && pick(64) == 0) {
			for (uint64_t i = 0; i <= ImageChangeJournal::Capacity; i++) {
				world.images->Push(pick(images));
			}
		}
		if (pick(50) == 0 && table.slots.size() < elements * 2) {
			add_element();
		}
		if (pick(80) == 0) {
			table.watch.Invalidate();
		}
		std::vector<uint32_t> bound;
		for (uint32_t i = pick(3); i > 0; i--) {
			bound.push_back(pick(images));
		}
		const auto count = static_cast<uint32_t>(table.checked.size());
		std::vector<uint8_t> marked(count, 0);
		for (uint32_t i = pick(3); i > 0; i--) {
			marked[pick(count)] = 1;
		}
		const auto unchanged = [&](uint32_t element) {
			const auto& checked = table.checked[element];
			if (!checked.valid || world.slot_versions[checked.slot] != checked.slot_version) return false;
			if (checked.null_image) return true;
			return std::ranges::find(bound, checked.image) == bound.end() &&
			       world.image_versions[checked.image] == checked.image_version;
		};
		std::vector<uint32_t> reference;
		for (uint32_t element = 0; element < count; element++) {
			if (marked[element] == 0 && !unchanged(element)) reference.push_back(element);
		}
		table.watch.Begin(count);
		const auto            image_head   = world.images->Head();
		const auto            element_head = world.elements->Head();
		std::vector<uint32_t> fast;
		uint64_t              considered = 0;
		const bool            known = table.watch.Collect(
		    *world.images, image_head, *world.elements, element_head, bound,
		    [&](uint32_t element) {
			    if (!table.watch.Consider(element)) return;
			    considered++;
			    if (marked[element] == 0 && !unchanged(element)) fast.push_back(element);
		    },
		    nullptr, (round & 1u) == 0u ? &scratch : nullptr);
		if (known) {
			std::ranges::sort(fast);
			Check(fast == reference, "simulation seed " + std::to_string(seed) + " round " + std::to_string(round) +
			                             ": " + std::to_string(fast.size()) + " checks, " +
			                             std::to_string(reference.size()) + " expected");
			g_rounds_fast++;
			g_considered += considered;
		} else {
			fast = reference;
			g_rounds_full++;
			g_considered += count;
		}
		g_elements += count;
		std::vector<uint32_t> visits;
		for (uint32_t element = 0; element < count; element++) {
			if (marked[element] != 0) visits.push_back(element);
		}
		for (const auto element: fast) {
			if (pick(5) == 0) {
				table.checked[element] = {};
				visits.push_back(element);
				continue;
			}
			if (pick(4) == 0) {
				table.images[element] = pick(8) == 0 ? UINT32_MAX : pick(images);
			}
			table.checked[element] = seen(element);
		}
		for (const auto element: visits) {
			table.checked[element] = {};
		}
		table.watch.BeginTracking(!known);
		if (!known) {
			for (uint32_t element = 0; element < count; element++) Track(table, element);
		} else {
			for (const auto element: fast) Track(table, element);
			for (const auto element: visits) Track(table, element);
		}
		table.watch.Finish(image_head, element_head);
	}
}

}

void StateBytes() {
	using Access              = RenderExecutorTestAccess;
	constexpr size_t Slots    = 4096;
	const auto       empty    = Access::TableStateBytes(0, 0, 0, 0, 0, 0);
	const auto       values   = Access::TableStateBytes(1000, 0, 0, 0, 0, 0);
	const auto       slots    = Access::TableStateBytes(0, Slots, 0, 0, 0, 0);
	const auto       with_set = Access::TableStateBytes(0, Slots, Slots, 0, 0, 0);
	const auto       ring     = Access::TableStateBytes(0, Slots, Slots, 2, Slots, 0);
	const auto       stages   = Access::TableStateBytes(0, Slots, 2 * Slots, 2, 2 * Slots, 0);
	const auto       watched  = Access::TableStateBytes(0, 0, 0, 0, 0, 5000);
	Check(values >= empty + 1000 * sizeof(ShaderRecompiler::IR::DescriptorValue), "state bytes: the slot values count");
	Check(slots >= empty + Slots * sizeof(vk::DescriptorImageInfo), "state bytes: the slot image infos count");
	Check(with_set >= slots + Slots * 40, "state bytes: a persistent set counts 40 bytes per descriptor");
	Check(ring >= with_set + 2 * Slots * 40, "state bytes: each ring set counts 40 bytes per descriptor");
	Check(stages == ring + 3 * Slots * 40,
	      "state bytes: a set counts every descriptor of its layout, the tables of the other stages included");
	Check(watched >= empty + 5000 * (2 * sizeof(uint32_t) + sizeof(uint64_t)), "state bytes: the table watch counts");
	std::printf("%s: state bytes empty %zu, 1000 values %zu, %zu slots %zu, with a persistent set %zu, with 2 ring sets %zu, "
	            "with layouts twice as large %zu\n",
	            g_name, empty, values, Slots, slots, with_set, ring, stages);
}

extern "C" int RunKytyTableWatchTest(int, char**) {
	StateBytes();
	JournalOrder();
	JournalOverflow();
	JournalThreads();
	SharedSlots();
	CommittedAndRemap();
	ScratchDeduplicatesJournal();
	for (uint32_t seed = 1; seed <= 12; seed++) {
		Simulate(seed, 4 + seed * 7, 40 + seed * 50, 3000, seed % 3 == 0);
	}
	Simulate(97, 3, 600, 2000, false);
	Simulate(98, 5000, 3000, 1500, true);
	Simulate(99, 16, 200, 2000, false, true);
	Check(g_rounds_fast > g_rounds_full * 10, "simulation: the journal path serves most rounds (" +
	                                              std::to_string(g_rounds_fast) + " fast, " +
	                                              std::to_string(g_rounds_full) + " full)");
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %d failure(s)\n", g_name, g_failures);
		return 1;
	}
	std::printf("%s: %llu journal rounds, %llu full scans, %llu of %llu elements considered\n", g_name,
	            static_cast<unsigned long long>(g_rounds_fast), static_cast<unsigned long long>(g_rounds_full),
	            static_cast<unsigned long long>(g_considered), static_cast<unsigned long long>(g_elements));
	std::printf("%s: ok\n", g_name);
	return 0;
}
