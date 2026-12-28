#include "graphics/host_gpu/renderer/cache/mirrorEviction.h"
#include "graphics/host_gpu/renderer/cache/usageBitmap.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace {

using Libs::Graphics::MirrorEviction;
using Libs::Graphics::UsageBitmap;

constexpr uint64_t MiB    = uint64_t {1} << 20u;
constexpr int64_t  Ms     = 1'000'000;
constexpr int64_t  Second = 1'000 * Ms;
unsigned           checks = 0;

void Check(bool ok, const char* message) {
	++checks;
	if (ok) return;
	std::fprintf(stderr, "FAILED: %s\n", message);
	std::exit(1);
}

void CheckOver() {
	Check(MirrorEviction::Over(9434103808, 13354860544) == 0, "no eviction while the device is well below its target");
	Check(MirrorEviction::Over(12509577216, 13215727616) == 0, "no eviction while more than the margin is left below the target");
	Check(MirrorEviction::Over(13222608896, 13176406016) == 13222608896 + MirrorEviction::Margin - 13176406016,
	      "the mirror is asked for what goes past the margin below the target");
	Check(MirrorEviction::Over(UINT64_MAX / 2, 0) == 0, "no target means no eviction");
}

void CheckStamps() {
	Check(MirrorEviction::Stamp(0) == 1 && MirrorEviction::Stamp(-5) == 1, "the first stamp is above the never-used stamp");
	Check(MirrorEviction::Stamp(2500 * Ms) == 2501, "stamps count milliseconds");
	Check(MirrorEviction::Stamp(INT64_MAX) == UINT32_MAX, "stamps saturate");
	Check(MirrorEviction::OlderThan(MirrorEviction::Stamp(2 * Second)) == 0, "nothing is old in the first seconds");
	Check(MirrorEviction::OlderThan(MirrorEviction::Stamp(10 * Second)) == 7001, "old means unused for the young window");
}

void CheckFrameFloor() {
	MirrorEviction::Pacer pacer;
	UsageBitmap           used(64);
	Check(pacer.Cutoff(100'000) == 0, "nothing is old before three frames were folded");
	const auto fold = [&](int64_t ns) {
		const auto stamp = pacer.StampAt(ns);
		used.Fold(stamp);
		pacer.Fold(stamp);
	};
	fold(1 * Ms);
	used.Mark(1);
	fold(7'000 * Ms);
	used.Mark(2);
	fold(14'000 * Ms);
	fold(21'000 * Ms);
	fold(28'000 * Ms);
	used.Mark(3);
	const auto cutoff = pacer.Cutoff(pacer.StampAt(28'100 * Ms));
	Check(used.Stamp(0) < cutoff, "a bound block never used can go");
	Check(used.Stamp(1) < cutoff, "a block unused for three slow frames can go");
	Check(used.Stamp(2) >= cutoff, "a block unused for two slow frames stays although fourteen seconds have passed");
	Check(used.Pending(3), "a block used since the last frame is pending");

	MirrorEviction::Pacer fast;
	UsageBitmap           seen(64);
	for (int64_t frame = 0; frame < 300; ++frame) {
		if (frame % 2 == 0) seen.Mark(4);
		if (frame < 150) seen.Mark(5);
		const auto stamp = fast.StampAt(frame * 33 * Ms + 1);
		seen.Fold(stamp);
		fast.Fold(stamp);
	}
	const auto now = fast.Cutoff(fast.StampAt(299 * 33 * Ms + 1));
	Check(now == MirrorEviction::OlderThan(fast.StampAt(299 * 33 * Ms + 1)), "at 30 frames per second, the three seconds decide");
	Check(seen.Stamp(4) >= now, "at 30 frames per second, a block used every other frame stays");
	Check(seen.Stamp(5) < now, "at 30 frames per second, a block unused for five seconds goes");
}

void CheckCadence() {
	MirrorEviction::Pacer pacer;
	unsigned              samples = 0;
	uint64_t              usage   = 10'000 * MiB;
	const auto            sample  = [&] {
        ++samples;
        return MirrorEviction::Memory {usage, 12'000 * MiB};
	};
	const auto none = [](uint64_t, uint32_t) { return 0u; };
	const auto pass = [](unsigned) { return uint64_t {0}; };
	(void)pacer.Run(0, sample, none, pass);
	Check(samples == 1, "the first pass samples the device");
	(void)pacer.Run(500 * Ms, sample, none, pass);
	Check(samples == 1, "no second pass within a second");
	(void)pacer.Run(1'000 * Ms, sample, none, pass);
	Check(samples == 2 && !pacer.Pressured(), "one pass per second of wall time, without any frame");
	usage = 12'000 * MiB;
	(void)pacer.Run(2'000 * Ms, sample, none, pass);
	Check(pacer.Pressured(), "a device past the margin is under pressure");
	pacer.NoteFresh(MirrorEviction::RushBytes);
	(void)pacer.Run(2'050 * Ms, sample, none, pass);
	Check(samples == 3, "fresh blocks do not bring a pass sooner than the rush delay");
	(void)pacer.Run(2'100 * Ms, sample, none, pass);
	Check(samples == 4, "fresh blocks under pressure bring the next pass forward");
	pacer.NoteFresh(MirrorEviction::RushBytes - 1);
	(void)pacer.Run(2'300 * Ms, sample, none, pass);
	Check(samples == 4, "a few fresh blocks wait for the second");
}

void CheckChoose() {
	constexpr uint32_t slots = 8;
	constexpr uint64_t block = 4 * MiB;
	const std::vector<uint32_t> live {8, 6, 2, 0};
	std::vector<MirrorEviction::Candidate> candidates;
	for (uint64_t index = 0; index < 8; index++) candidates.push_back({index, 0, 10, false});
	for (uint64_t index = 8; index < 12; index++) candidates.push_back({index, 1, 1, false});
	candidates.push_back({16, 2, 20, true});
	candidates.push_back({17, 2, 20, true});
	std::vector<uint64_t> out;

	MirrorEviction::Choose(candidates, live, slots, block, 32 * MiB, out);
	Check(out.size() == 8 && out.front() == 0 && out.back() == 7, "a whole chunk goes before older blocks of a shared chunk");

	MirrorEviction::Choose(candidates, live, slots, block, 1 * MiB, out);
	Check(out.size() == 8 && out.front() == 0, "the chunk without device blocks goes first");

	MirrorEviction::Choose(candidates, live, slots, block, 64 * MiB, out);
	Check(out.size() == 10 && std::count(out.begin(), out.end(), 16) == 1,
	      "both whole chunks go when one is not enough, device blocks last");

	MirrorEviction::Choose(candidates, live, slots, block, 64 * MiB + 8 * MiB, out);
	Check(out.size() == 10, "free slots of the remaining chunks absorb what whole chunks did not give back");

	MirrorEviction::Choose(candidates, live, slots, block, 64 * MiB + 16 * MiB, out);
	Check(out.size() == 12 && std::count(out.begin(), out.end(), 8) == 1,
	      "past the free slots, blocks of a shared chunk go too");

	std::vector<MirrorEviction::Candidate> big;
	const std::vector<uint32_t>            full(200, slots);
	for (uint64_t index = 0; index < 200 * slots; index++) big.push_back({index, static_cast<uint32_t>(index / slots), 1, false});
	MirrorEviction::Choose(big, full, slots, block, 4096 * MiB, out);
	Check(out.size() * block <= MirrorEviction::MaxBytes && out.size() * block >= MirrorEviction::MaxBytes - 32 * MiB,
	      "one pass gives back at most its cap");
}

struct Device {
	static constexpr uint64_t Total     = 16'384 * MiB;
	static constexpr uint64_t Reserve   = 1'536 * MiB;
	static constexpr uint64_t Guard     = 15'872 * MiB;
	static constexpr uint64_t Headroom  = 768 * MiB;
	static constexpr uint64_t Textures  = 10'472 * MiB;
	uint64_t                  outside   = 2'317 * MiB;
};

class Mirror {
public:
	static constexpr uint32_t BlockBits = 16;
	static constexpr uint64_t Block     = uint64_t {1} << BlockBits;
	static constexpr uint32_t Slots     = static_cast<uint32_t>((32 * MiB) / Block);
	static constexpr uint64_t Blocks    = (uint64_t {64} << 30u) / Block;

	Mirror() : m_used(Blocks), m_bound((Blocks + 63) / 64, 0), m_host((Blocks + 63) / 64, 0), m_chunk_of(Blocks, MirrorEviction::NoChunk), m_slot_of(Blocks, 0) {}

	void Bind(uint64_t block) {
		if (Bound(block)) return;
		m_bound[block / 64] |= uint64_t {1} << (block % 64);
		uint32_t chunk = 0, index = 0;
		bool     local = true;
		if (m_current != MirrorEviction::NoChunk && m_next[m_current] < Slots) {
			chunk = m_current;
			index = m_next[chunk]++;
		} else if (!m_free.empty()) {
			chunk = m_free.back().first;
			index = m_free.back().second;
			m_free.pop_back();
		} else if (local = !admit || admit(Slots * Block); !local && !m_spill_free.empty()) {
			chunk = m_spill_free.back().first;
			index = m_spill_free.back().second;
			m_spill_free.pop_back();
		} else {
			chunk = static_cast<uint32_t>(m_live.size());
			for (uint32_t free = 0; free < m_live.size(); free++) {
				if (m_live[free] == 0 && !m_present[free]) {
					chunk = free;
					break;
				}
			}
			if (chunk == m_live.size()) {
				m_live.push_back(0);
				m_next.push_back(0);
				m_present.push_back(false);
				m_local.push_back(true);
			}
			m_present[chunk] = true;
			m_local[chunk]   = local;
			m_spilled += m_local[chunk] ? 0u : 1u;
			m_host_now += m_local[chunk] ? 0u : 1u;
			m_next[chunk]    = 1;
			m_current        = chunk;
			index            = 0;
		}
		m_live[chunk]++;
		m_chunk_of[block] = chunk;
		m_slot_of[block]  = index;
		if (!m_local[chunk]) m_host[block / 64] |= uint64_t {1} << (block % 64);
	}

	void Release(uint64_t block) {
		if (!Bound(block)) return;
		m_bound[block / 64] &= ~(uint64_t {1} << (block % 64));
		m_host[block / 64] &= ~(uint64_t {1} << (block % 64));
		const auto chunk = m_chunk_of[block];
		m_chunk_of[block] = MirrorEviction::NoChunk;
		m_live[chunk]--;
		(m_local[chunk] ? m_free : m_spill_free).emplace_back(chunk, m_slot_of[block]);
		if (m_live[chunk] == 0) {
			m_present[chunk] = false;
			std::erase_if(m_free, [chunk](const auto& slot) { return slot.first == chunk; });
			std::erase_if(m_spill_free, [chunk](const auto& slot) { return slot.first == chunk; });
			if (m_current == chunk) m_current = MirrorEviction::NoChunk;
			if (m_local[chunk] && freed) freed(Slots * Block);
			m_host_now -= m_local[chunk] ? 0u : 1u;
		}
	}

	void Use(uint64_t block) { m_used.Mark(block); }
	void Use(uint64_t first, uint64_t last) { m_used.Mark(first, last); }
	void Fold(uint32_t stamp) { m_used.Fold(stamp); }
	[[nodiscard]] bool Bound(uint64_t block) const { return (m_bound[block / 64] >> (block % 64) & 1u) != 0; }

	[[nodiscard]] uint64_t Bytes() const {
		uint64_t chunks = 0;
		for (size_t chunk = 0; chunk < m_present.size(); chunk++) chunks += m_present[chunk] && m_local[chunk] ? 1u : 0u;
		return chunks * Slots * Block;
	}

	[[nodiscard]] uint64_t Spilled() const { return m_spilled; }
	[[nodiscard]] uint64_t HostNow() const { return m_host_now; }
	[[nodiscard]] uint64_t Settles() const { return m_settles; }
	[[nodiscard]] bool     Local(uint64_t block) const { return m_local[m_chunk_of[block]]; }

	const std::vector<uint64_t>& Pick(uint64_t over, uint32_t older_than) {
		return m_picker.Pick(
		    m_bound.size(), [this](uint64_t word) { return m_bound[word]; }, [](uint64_t) { return uint64_t {0}; },
		    [this](uint64_t word) { return m_host[word]; }, m_used, older_than, over, Slots, Block, [this] { ++m_settles; },
		    [this](uint64_t block) { return m_chunk_of[block]; },
		    [this](std::vector<MirrorEviction::ChunkState>& chunks) {
			    for (size_t chunk = 0; chunk < m_live.size(); chunk++) chunks.push_back({m_present[chunk] ? m_live[chunk] : 0u, m_local[chunk]});
		    });
	}

	std::function<bool(uint64_t)> admit;
	std::function<void(uint64_t)> freed;

private:
	UsageBitmap                                  m_used;
	std::vector<uint64_t>                        m_bound;
	std::vector<uint64_t>                        m_host;
	std::vector<uint32_t>                        m_chunk_of;
	std::vector<uint32_t>                        m_slot_of;
	std::vector<uint32_t>                        m_live;
	std::vector<uint32_t>                        m_next;
	std::vector<bool>                            m_present;
	std::vector<bool>                            m_local;
	uint64_t                                     m_spilled  = 0;
	uint64_t                                     m_host_now = 0;
	uint64_t                                     m_settles  = 0;
	std::vector<std::pair<uint32_t, uint32_t>>   m_free;
	std::vector<std::pair<uint32_t, uint32_t>>   m_spill_free;
	uint32_t                                     m_current = MirrorEviction::NoChunk;
	MirrorEviction::Picker                       m_picker;
};

struct Exploration {
	uint64_t highest      = 0;
	uint64_t passes       = 0;
	uint64_t evicted      = 0;
	uint64_t reread_fresh = 0;
	uint64_t spilled      = 0;
	uint64_t host_left    = 0;
	uint64_t host_most    = 0;
};

Exploration Explore(bool evict, bool admit) {
	constexpr int64_t  Tick         = 250 * Ms;
	constexpr int64_t  SlowFrame    = 7'000 * Ms;
	constexpr int64_t  Length       = 150 * Second;
	constexpr uint64_t WorkingBytes = 800 * MiB;
	constexpr uint64_t OldBytes     = 1'200 * MiB;
	constexpr uint64_t FrameBytes   = 320 * MiB;
	constexpr uint64_t PerTick      = FrameBytes / Mirror::Block / (SlowFrame / Tick);

	Device                device;
	Mirror                mirror;
	MirrorEviction::Pacer pacer;
	Exploration           result;
	const uint64_t        working = WorkingBytes / Mirror::Block;
	const uint64_t        old     = OldBytes / Mirror::Block;
	for (uint64_t block = 0; block < working + old; block++) mirror.Bind(block);
	uint64_t next = working + old;

	const auto fold = [&](int64_t now) {
		const auto stamp = pacer.StampAt(now);
		mirror.Fold(stamp);
		pacer.Fold(stamp);
	};
	int64_t now = 1;
	for (int frame = 0; frame < 90; frame++, now += 33 * Ms) {
		mirror.Use(0, working - 1);
		fold(now);
	}
	const auto sample = [&] {
		const auto usage  = Device::Textures + mirror.Bytes();
		const auto avail  = Device::Total - device.outside;
		const auto target = avail - std::min(Device::Reserve, avail);
		return MirrorEviction::Memory {usage, target, now, mirror.HostNow()};
	};
	MirrorEviction::Admission admission;
	if (admit) mirror.admit = [&](uint64_t bytes) { return admission.Local(sample(), bytes, now); };
	mirror.freed = [&](uint64_t bytes) { admission.Freed(bytes, now); };
	const auto pick = [&](uint64_t over, uint32_t older_than) -> const std::vector<uint64_t>& { return mirror.Pick(over, older_than); };
	const auto release = [&](const std::vector<uint64_t>& victims) -> uint64_t {
		if (!evict) return 0;
		for (const auto block: victims) mirror.Release(block);
		result.passes += victims.empty() ? 0 : 1;
		result.evicted += victims.size();
		return victims.size();
	};
	const auto start = now;
	uint64_t   frame_first = next;
	int64_t    frame_end   = start + SlowFrame;
	while (now - start < Length) {
		result.highest = std::max(result.highest, device.outside + Device::Textures + mirror.Bytes());
		if (now - start >= 60 * Second) device.outside = (2'317 + 113) * MiB;
		mirror.Use(0, working - 1);
		uint64_t fresh = 0;
		for (uint64_t index = 0; index < PerTick; index++, next++) {
			if (!mirror.Bound(next)) fresh += Mirror::Block;
			mirror.Use(next);
			mirror.Bind(next);
		}
		pacer.NoteFresh(fresh);
		for (auto block = frame_first; block < next; block++) {
			if (!mirror.Bound(block)) result.reread_fresh++;
			mirror.Use(block);
			mirror.Bind(block);
		}
		(void)pacer.Run(now, sample, pick, release);
		if (now >= frame_end) {
			fold(now);
			(void)pacer.Run(now, sample, pick, release);
			frame_first = next;
			frame_end += SlowFrame;
		}
		result.highest = std::max(result.highest, device.outside + Device::Textures + mirror.Bytes());
		result.host_most = std::max(result.host_most, mirror.HostNow());
		now += Tick;
	}
	result.spilled   = mirror.Spilled();
	result.host_left = mirror.HostNow();
	return result;
}

void CheckExploration() {
	const auto kept = Explore(true, true);
	Check(kept.highest + Device::Headroom <= Device::Guard,
	      "exploring at a few frames per second keeps the card 768 MiB below the session guard");
	Check(kept.passes != 0 && kept.evicted != 0, "the mirror gives blocks back while the title explores");
	Check(kept.reread_fresh == 0, "no block used in the current frame is given back");
	const auto evicted = Explore(true, false);
	Check(evicted.highest + Device::Headroom <= Device::Guard, "the eviction alone keeps the card below the session guard");
	const auto admitted = Explore(false, true);
	Check(admitted.highest + Device::Headroom <= Device::Guard && admitted.spilled != 0,
	      "without the eviction, chunks past the target go to host memory and the card stays below the guard");
	Check(kept.spilled < admitted.spilled, "the eviction keeps most new chunks in device memory");
	Check(kept.host_most != 0 && kept.host_left < kept.host_most, "chunks sent to host memory are given back once their blocks are old");
	Check(admitted.host_left == admitted.spilled, "without the eviction no host chunk is given back");
	const auto unplugged = Explore(false, false);
	Check(unplugged.highest > Device::Guard, "without the eviction or the admission the same exploration goes past the session guard");
	std::printf("exploration: highest %llu MiB with eviction (%llu passes, %llu blocks, %llu chunks in host memory, at most %llu at once, %llu left), %llu MiB with "
	            "the admission alone (%llu chunks in host memory), %llu MiB without either\n",
	            static_cast<unsigned long long>(kept.highest / MiB), static_cast<unsigned long long>(kept.passes),
	            static_cast<unsigned long long>(kept.evicted), static_cast<unsigned long long>(kept.spilled),
	            static_cast<unsigned long long>(kept.host_most), static_cast<unsigned long long>(kept.host_left),
	            static_cast<unsigned long long>(admitted.highest / MiB), static_cast<unsigned long long>(admitted.spilled),
	            static_cast<unsigned long long>(unplugged.highest / MiB));
}

void CheckLocate() {
	std::vector<MirrorEviction::Candidate> candidates;
	unsigned                               settled = 0;
	const auto                             settle  = [&] { ++settled; };
	const auto chunk_of = [](uint64_t block) { return block == 4 ? MirrorEviction::NoChunk : static_cast<uint32_t>(block / 2); };
	MirrorEviction::Locate(candidates, settle, chunk_of);
	Check(settled == 0, "without candidates the binder is not waited for");
	for (uint64_t block = 0; block < 5; block++) candidates.push_back({block, MirrorEviction::NoChunk, 1, false, false});
	MirrorEviction::Locate(candidates, settle, chunk_of);
	Check(settled == 1, "with candidates the binder is waited for once");
	Check(candidates[0].chunk == 0 && candidates[2].chunk == 1 && candidates[4].chunk == MirrorEviction::NoChunk,
	      "candidates learn their chunk after the wait");
	UsageBitmap used(128);
	used.Mark(0, 127);
	used.Fold(5);
	const auto all  = [](uint64_t) { return ~uint64_t {0}; };
	const auto none = [](uint64_t) { return uint64_t {0}; };
	MirrorEviction::Collect(2, all, none, none, used, 5, candidates);
	Check(candidates.empty(), "blocks used at the cutoff are not candidates");
	MirrorEviction::Collect(2, all, none, [](uint64_t word) { return word == 1 ? uint64_t {1} : uint64_t {0}; }, used, 6, candidates);
	Check(candidates.size() == 128 && candidates[64].host && !candidates[63].host, "candidates know whether they sit in host memory");
}

struct FakeMirror {
	static constexpr uint32_t Slots = 4;
	static constexpr uint64_t Block = 8 * MiB;

	UsageBitmap                             used {256};
	std::array<uint64_t, 4>                 bound {};
	std::array<uint64_t, 4>                 host {};
	std::array<uint64_t, 4>                 device {};
	std::vector<uint32_t>                   chunk_of = std::vector<uint32_t>(256, MirrorEviction::NoChunk);
	std::vector<MirrorEviction::ChunkState> chunks;
	MirrorEviction::Picker                  picker;
	unsigned                                settles = 0;

	void Place(uint64_t block, uint32_t chunk) {
		bound[block / 64] |= uint64_t {1} << (block % 64);
		chunk_of[block] = chunk;
		if (chunks.size() <= chunk) chunks.resize(chunk + 1, {0, true});
		chunks[chunk].live++;
		if (!chunks[chunk].local) host[block / 64] |= uint64_t {1} << (block % 64);
	}

	const std::vector<uint64_t>& Pick(uint64_t over, uint32_t older_than) {
		return picker.Pick(
		    bound.size(), [this](uint64_t word) { return bound[word]; }, [this](uint64_t word) { return device[word]; },
		    [this](uint64_t word) { return host[word]; }, used, older_than, over, Slots, Block, [this] { ++settles; },
		    [this](uint64_t block) { return chunk_of[block]; },
		    [this](std::vector<MirrorEviction::ChunkState>& out) { out = chunks; });
	}

	const std::vector<uint64_t>& PickIdle(uint32_t older_than, uint64_t max_bytes = 32 * MiB) {
		return picker.PickIdleLocal(
		    bound.size(), [this](uint64_t word) { return bound[word]; }, [this](uint64_t word) { return device[word]; },
		    [this](uint64_t word) { return host[word]; }, used, older_than, Block, max_bytes, [this] { ++settles; },
		    [this](uint64_t block) { return chunk_of[block]; },
		    [this](std::vector<MirrorEviction::ChunkState>& out) { out = chunks; });
	}
};

void CheckPick() {
	FakeMirror mirror;
	mirror.chunks = {{0, true}, {0, false}, {0, false}, {0, true}};
	for (uint64_t block = 0; block < 4; block++) mirror.Place(block, 0);
	for (uint64_t block = 4; block < 8; block++) mirror.Place(block, 1);
	for (uint64_t block = 8; block < 11; block++) mirror.Place(block, 2);
	mirror.Place(12, 3);
	mirror.used.Mark(0, 12);
	mirror.used.Fold(100);

	Check(mirror.Pick(64 * MiB, 50).empty() && mirror.settles == 0, "without old blocks the binder is not waited for, even under pressure");
	mirror.used.Mark(4, 10);
	mirror.used.Fold(300);
	Check(mirror.Pick(0, 200).empty() && mirror.settles == 0,
	      "without pressure, old blocks of device chunks do not make the pass wait for the binder");

	mirror.used.Mark(10);
	mirror.used.Fold(500);
	const auto& reclaimed = mirror.Pick(0, 400);
	Check(mirror.settles == 1, "old blocks in host memory make the pass wait for the binder once");
	Check(reclaimed.size() == 4 && reclaimed.front() == 4 && reclaimed.back() == 7,
	      "without pressure, a host chunk whose blocks are all old is given back whole");

	const auto& both = mirror.Pick(200 * MiB, 400);
	Check(std::count(both.begin(), both.end(), 4) == 1 && std::count(both.begin(), both.end(), 0) == 1 &&
	          std::count(both.begin(), both.end(), 8) == 0 && std::count(both.begin(), both.end(), 9) == 0,
	      "under pressure, old host chunks go along with device blocks, and host blocks never stand in for device memory");

	mirror.used.Mark(4);
	mirror.used.Fold(600);
	Check(mirror.Pick(0, 450).empty() && mirror.settles == 3, "host chunks with a block in use stay");

	FakeMirror addressed;
	addressed.chunks = {{0, false}, {0, false}};
	for (uint64_t block = 0; block < 4; block++) addressed.Place(block, 0);
	for (uint64_t block = 4; block < 8; block++) addressed.Place(block, 1);
	addressed.device[0] |= uint64_t {1} << 2;
	addressed.used.Fold(100);
	const auto& spared = addressed.Pick(0, 50);
	Check(spared.size() == 4 && spared.front() == 4 && spared.back() == 7,
	      "a host chunk holding a block read by address stays, the others are given back");
	addressed.device[0] = 0;
	Check(addressed.Pick(0, 50).size() == 8, "without a block read by address the same host chunk is given back whole");

	FakeMirror many;
	for (uint32_t chunk = 0; chunk < 40; chunk++) {
		many.chunks.push_back({0, false});
		for (uint32_t slot = 0; slot < FakeMirror::Slots && chunk * FakeMirror::Slots + slot < 256; slot++) many.Place(chunk * FakeMirror::Slots + slot, chunk);
	}
	many.used.Fold(10);
	const auto& capped = many.Pick(0, 20);
	Check(!capped.empty() && capped.size() * FakeMirror::Block <= MirrorEviction::MaxBytes && capped.size() % FakeMirror::Slots == 0,
	      "one pass gives back at most its cap of host chunks, whole");
}

void CheckReclaimCadence() {
	MirrorEviction::Pacer pacer;
	for (int fold = 0; fold < 3; fold++) pacer.Fold(pacer.StampAt(1 + fold * Ms));
	unsigned   picks   = 0;
	uint64_t   spilled = 0;
	const auto sample  = [&] { return MirrorEviction::Memory {1'000 * MiB, 12'000 * MiB, 0, spilled}; };
	const auto pick    = [&](uint64_t over, uint32_t) {
        ++picks;
        return over;
	};
	const auto pass = [](uint64_t) { return uint64_t {0}; };
	(void)pacer.Run(10 * Second, sample, pick, pass);
	Check(picks == 0, "without pressure or host chunks there is nothing to pick");
	spilled = 1;
	(void)pacer.Run(12 * Second, sample, pick, pass);
	Check(picks == 1 && !pacer.Pressured(), "host chunks are looked at once per second without pressure");
}

void CheckAdmission() {
	constexpr uint64_t        chunk = 32 * MiB;
	MirrorEviction::Admission admission;
	unsigned                  local = 0;
	for (int index = 0; index < 20; index++) local += admission.Local({14'000 * MiB, 14'500 * MiB, 10 * Ms}, chunk, 20 * Ms) ? 1u : 0u;
	Check(local == 15, "chunks stay in device memory up to the target, counting those the sample has not seen yet");
	Check(!admission.Local({14'000 * MiB, 14'500 * MiB, 10 * Ms}, chunk, 30 * Ms), "a stale sample keeps refusing");
	admission.Freed(8 * chunk, 40 * Ms);
	local = 0;
	for (int index = 0; index < 10; index++) local += admission.Local({14'000 * MiB, 14'500 * MiB, 10 * Ms}, chunk, 50 * Ms) ? 1u : 0u;
	Check(local == 8, "chunks freed after the sample make room at once, without a burst to host memory");
	Check(!admission.Local({14'500 * MiB, 14'500 * MiB, 110 * Ms}, chunk, 120 * Ms),
	      "a sample taken after the allocations and the frees counts them once");
	Check(admission.Local({14'100 * MiB, 14'500 * MiB, 210 * Ms}, chunk, 220 * Ms), "a new sample starts the count again");
	MirrorEviction::Admission late;
	late.Freed(4 * chunk, 0);
	Check(!late.Local({14'490 * MiB, 14'500 * MiB, 0}, chunk, 2 * Second), "frees older than the horizon are not counted twice");
	Check(!admission.Local({14'490 * MiB, 14'500 * MiB, 3 * Second}, chunk, 3 * Second), "a device at its target sends the chunk to host memory");
	Check(admission.Local({UINT64_MAX / 4, 0, 3 * Second}, chunk, 3 * Second), "without a target every chunk stays in device memory");
}

}

int main() {
	CheckOver();
	CheckStamps();
	CheckFrameFloor();
	CheckCadence();
	CheckChoose();
	CheckLocate();
	CheckPick();
	CheckReclaimCadence();
	CheckAdmission();
	CheckExploration();
	{
		FakeMirror idle;
		idle.chunks = {{0, true}, {0, true}, {0, false}};
		for (uint64_t b = 0; b < 4; b++) idle.Place(b, 0);
		for (uint64_t b = 4; b < 8; b++) idle.Place(b, 1);
		for (uint64_t b = 8; b < 12; b++) idle.Place(b, 2);
		idle.used.Fold(50);
		idle.used.Mark(6);
		idle.used.Fold(200);
		idle.device[0] |= uint64_t {1} << 0;
		const auto& picked = idle.PickIdle(100);
		Check(picked.empty() && idle.settles == 1, "idle local skips addressed, partially busy, and host chunks");
		idle.device[0] = 0;
		const auto& picked2 = idle.PickIdle(100);
		Check(picked2.size() == 4 && picked2.front() == 0 && picked2.back() == 3,
		      "idle local picks whole unaddressed idle local chunks");
		Check(MirrorEviction::ShouldEvictIdleLocal(0, 0), "idle local runs when target is unknown");
		Check(!MirrorEviction::ShouldEvictIdleLocal(18'000 * MiB, 30'000 * MiB),
		      "idle local skips when local VRAM has ample headroom");
		Check(!MirrorEviction::ShouldEvictIdleLocal(22'500 * MiB - 1, 30'000 * MiB),
		      "idle local skips just below 75 percent of target");
		Check(MirrorEviction::ShouldEvictIdleLocal(22'500 * MiB, 30'000 * MiB),
		      "idle local runs at 75 percent of target");
		Check(MirrorEviction::ShouldEvictIdleLocal(31'000 * MiB, 30'000 * MiB),
		      "idle local runs above target");
	}
	{
		UsageBitmap used(256);
		used.Fold(10);
		used.Mark(65);
		used.Fold(200);
		std::array<uint64_t, 4> bound {0u, uint64_t {1} << 1u | uint64_t {1} << 2u, 0u, 0u};
		std::array<uint64_t, 4> dev {0u, uint64_t {1} << 2u, 0u, 0u};
		std::array<uint64_t, 4> hst {0u, 0u, 0u, 0u};
		uint64_t                device_calls = 0;
		uint64_t                host_calls   = 0;
		std::vector<MirrorEviction::Candidate> out;
		MirrorEviction::Collect<MirrorEviction::CollectFilter::HostOnly>(
		    bound.size(),
		    [&](uint64_t w) { return bound[w]; },
		    [&](uint64_t w) { ++device_calls; return dev[w]; },
		    [&](uint64_t w) { ++host_calls; return hst[w]; },
		    used, 100u, out);
		Check(out.empty(), "HostOnly collect yields no candidates when host bitmap is zero");
		Check(host_calls == 1u, "Collect skips host loads on empty bound words");
		Check(device_calls == 0u, "HostOnly collect skips device loads when no host bits match");

		used.Mark(192);
		bound[3] = uint64_t {1} << 0u;
		hst[1]   = uint64_t {1} << 1u;
		bound[1] |= uint64_t {1} << 3u;
		device_calls = 0;
		host_calls   = 0;
		MirrorEviction::Collect<MirrorEviction::CollectFilter::IdleLocalOnly>(
		    bound.size(),
		    [&](uint64_t w) { return bound[w]; },
		    [&](uint64_t w) { ++device_calls; return dev[w]; },
		    [&](uint64_t w) { ++host_calls; return hst[w]; },
		    used, 100u, out);
		Check(out.size() == 1u && out[0].block == 67u && !out[0].device && !out[0].host,
		      "IdleLocalOnly collect keeps only non-host non-device idle local bits");
		Check(host_calls == 1u && device_calls == 1u,
		      "Collect skips host and device loads on empty and all-pending words");
	}
	std::printf("kyty_shim_mirror_eviction: ok (%u checks)\n", checks);
	return 0;
}
