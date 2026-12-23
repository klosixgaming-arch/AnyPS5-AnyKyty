#include "graphics/host_gpu/renderer/cache/mirrorWindowTable.h"

#include <atomic>
#include <utility>

namespace Libs::Graphics {

MirrorWindowTable::MirrorWindowTable(uint64_t span, uint64_t capacity):
    m_span(span), m_capacity(capacity),
    m_windows(span / WindowSize + (span % WindowSize != 0)),
    m_guest_windows(capacity / WindowSize + (capacity % WindowSize != 0)),
    m_pinned(m_windows.size()),
    m_free_slots(static_cast<uint32_t>(m_guest_windows.size())) {}

uint64_t MirrorWindowTable::Offset(uint64_t relative) const noexcept {
	if (relative >= m_span) return UINT64_MAX;
	const auto entry = std::atomic_ref<const uint32_t>(m_windows[relative >> WindowBits]).load(std::memory_order_acquire);
	if (entry == 0) return UINT64_MAX;
	const auto offset = (uint64_t{entry - 1} << WindowBits) + (relative & (WindowSize - 1));
	return offset < m_capacity ? offset : UINT64_MAX;
}

uint64_t MirrorWindowTable::GuestOffset(uint64_t offset) const noexcept {
	if (offset >= m_capacity) return UINT64_MAX;
	const auto entry = std::atomic_ref<const uint32_t>(m_guest_windows[offset >> WindowBits]).load(std::memory_order_acquire);
	if (entry == 0) return UINT64_MAX;
	const auto relative = (uint64_t{entry - 1} << WindowBits) + (offset & (WindowSize - 1));
	return relative < m_span ? relative : UINT64_MAX;
}

bool MirrorWindowTable::Pinned(uint64_t relative) const noexcept {
	return relative < m_span &&
	       std::atomic_ref<const uint8_t>(m_pinned[relative >> WindowBits]).load(std::memory_order_acquire) != 0;
}

void MirrorWindowTable::Free(uint64_t relative) {
	if (relative >= m_span) return;
	std::lock_guard lock(m_mutex);
	auto& window = m_windows[relative >> WindowBits];
	const auto entry = window;
	if (entry == 0) return;
	std::atomic_ref<uint8_t>(m_pinned[relative >> WindowBits]).store(0, std::memory_order_release);
	std::atomic_ref<uint32_t>(window).store(0, std::memory_order_release);
	std::atomic_ref<uint32_t>(m_guest_windows[entry - 1]).store(0, std::memory_order_release);
	++m_free_slots;
	if (entry - 1u < m_first_free_hint) m_first_free_hint = entry - 1u;
}

bool MirrorWindowTable::Map(uint64_t relative, uint64_t size, bool pin, std::vector<Move>* moves) {
	if (size == 0 || relative >= m_span || size > m_span - relative || size > m_capacity) return false;
	const uint32_t first = relative >> WindowBits;
	const uint32_t last = (relative + (size - 1)) >> WindowBits;
	if (first == last && Offset(relative) <= m_capacity - size && (!pin || Pinned(relative))) return true;
	const uint32_t count = last - first + 1;
	if (count > m_guest_windows.size()) return false;
	const uint64_t low = relative & (WindowSize - 1);

	std::lock_guard lock(m_mutex);
	if (!Place(first, count, low, size) && !Relocate(first, count, low, size, moves)) return false;
	for (uint32_t n = 0; pin && n < count; ++n) {
		if (m_pinned[first + n] == 0) std::atomic_ref<uint8_t>(m_pinned[first + n]).store(1, std::memory_order_release);
	}
	return true;
}

bool MirrorWindowTable::Place(uint32_t first, uint32_t count, uint64_t low, uint64_t size) {
	const uint32_t last = first + count - 1;
	const uint32_t slots = m_guest_windows.size();
	const auto blocking_offset = [&](uint32_t slot) -> uint32_t {
		if (slot > slots - count || ((uint64_t{slot} << WindowBits) + low) > m_capacity - size) return count;
		for (uint32_t n = 0; n < count; ++n) {
			if (m_guest_windows[slot + n] != 0 && m_guest_windows[slot + n] != first + n + 1) return n;
		}
		return UINT32_MAX;
	};
	const auto fits = [&](uint32_t slot) { return blocking_offset(slot) == UINT32_MAX; };
	uint32_t slot = first % slots;
	bool anchored = false;
	for (uint32_t n = 0; n < count; ++n) {
		const auto entry = m_windows[first + n];
		if (entry == 0) continue;
		if (entry <= n || (anchored && entry - 1 - n != slot)) return false;
		slot = entry - 1 - n;
		anchored = true;
	}
	if (!anchored) {
		if (first > 0 && m_windows[first - 1] != 0 && fits(m_windows[first - 1])) {
			slot = m_windows[first - 1];
		} else if (last + 1 < m_windows.size() && m_windows[last + 1] > count && fits(m_windows[last + 1] - count - 1)) {
			slot = m_windows[last + 1] - count - 1;
		}
		if (!fits(slot)) {
			if (m_free_slots < count) return false;
			const uint32_t start = m_first_free_hint;
			uint32_t next_free = slots;
			bool found = false;
			uint32_t candidate = start;
			while (candidate <= slots - count) {
				if (((uint64_t{candidate} << WindowBits) + low) > m_capacity - size) break;
				const uint32_t block = blocking_offset(candidate);
				if (block == UINT32_MAX) {
					slot = candidate;
					found = true;
					break;
				}
				if (next_free == slots && m_guest_windows[candidate] == 0) next_free = candidate;
				candidate += block + 1u;
			}
			if (next_free != slots) {
				m_first_free_hint = next_free;
			} else if (found) {
				m_first_free_hint = slot;
			} else if (candidate <= slots) {
				m_first_free_hint = candidate;
			}
			if (!found) return false;
		}
	}
	if (!fits(slot)) return false;
	uint32_t allocated = 0;
	for (uint32_t n = 0; n < count; ++n) {
		if (m_windows[first + n] != 0) continue;
		std::atomic_ref<uint32_t>(m_guest_windows[slot + n]).store(first + n + 1, std::memory_order_release);
		std::atomic_ref<uint32_t>(m_windows[first + n]).store(slot + n + 1, std::memory_order_release);
		++allocated;
	}
	m_free_slots -= allocated;
	return true;
}

bool MirrorWindowTable::Relocate(uint32_t first, uint32_t count, uint64_t low, uint64_t size, std::vector<Move>* moves) {
	const uint32_t last = first + count - 1;
	const uint32_t slots = m_guest_windows.size();
	const auto inside = [&](uint32_t window) { return window - first < count; };

	bool anchored = false;
	uint32_t anchor = 0;
	uint32_t min_inside = slots;
	for (uint32_t n = 0; n < count; ++n) {
		const auto entry = m_windows[first + n];
		if (entry == 0) continue;
		if (entry - 1 < min_inside) min_inside = entry - 1;
		if (m_pinned[first + n] == 0) continue;
		if (entry <= n || (anchored && entry - 1 - n != anchor)) return false;
		anchor = entry - 1 - n;
		anchored = true;
	}

	const uint32_t free_slots = m_free_slots;
	const auto blocking_offset = [&](uint32_t base, bool evict) -> uint32_t {
		if (base > slots - count || (uint64_t{base} << WindowBits) + low > m_capacity - size) return count;
		uint32_t available = free_slots;
		uint32_t evictees = 0;
		for (uint32_t n = 0; n < count; ++n) {
			const auto holder = m_guest_windows[base + n];
			if (holder == 0) {
				--available;
			} else if (!inside(holder - 1)) {
				if (!evict || m_pinned[holder - 1] != 0) return n;
				++evictees;
			}
		}
		for (uint32_t n = 0; evictees != 0 && n < count; ++n) {
			const auto entry = m_windows[first + n];
			if (entry != 0 && entry - 1 - base >= count) ++available;
		}
		return evictees <= available ? UINT32_MAX : count + 1u;
	};
	const auto usable = [&](uint32_t base, bool evict) { return blocking_offset(base, evict) == UINT32_MAX; };

	uint32_t base = 0;
	bool found = false;
	if (anchored) {
		base = anchor;
		found = usable(base, true);
	} else {
		std::vector<uint32_t> candidates;
		candidates.reserve(count + 3u);
		for (uint32_t n = 0; n < count; ++n) {
			if (m_windows[first + n] > n) candidates.push_back(m_windows[first + n] - 1 - n);
		}
		if (first > 0 && m_windows[first - 1] != 0) candidates.push_back(m_windows[first - 1]);
		if (last + 1 < m_windows.size() && m_windows[last + 1] > count) candidates.push_back(m_windows[last + 1] - count - 1);
		candidates.push_back(first % slots);
		for (const bool evict: {false, true}) {
			for (const auto candidate: candidates) {
				if (usable(candidate, evict)) {
					base = candidate;
					found = true;
					break;
				}
			}
			const uint32_t scan_start = evict ? 0u : std::min(m_first_free_hint, min_inside);
			for (uint32_t candidate = scan_start; !found && candidate <= slots - count;) {
				if ((uint64_t{candidate} << WindowBits) + low > m_capacity - size) break;
				const uint32_t block = blocking_offset(candidate, evict);
				if (block == UINT32_MAX) {
					base = candidate;
					found = true;
					break;
				}
				candidate += block < count ? block + 1u : 1u;
			}
			if (found) break;
		}
	}
	if (!found) return false;

	std::vector<std::pair<uint32_t, uint32_t>> evicted;
	evicted.reserve(count);
	for (uint32_t n = 0; n < count; ++n) {
		const auto holder = m_guest_windows[base + n];
		if (holder != 0 && !inside(holder - 1)) evicted.emplace_back(holder - 1, UINT32_MAX);
	}
	std::vector<uint8_t> claimed;
	const bool use_claimed = evicted.size() > 8u;
	if (use_claimed) claimed.assign(slots, 0u);
	const auto open = [&](uint32_t slot) {
		if (slot >= slots || slot - base < count) return false;
		const auto holder = m_guest_windows[slot];
		if (holder != 0 && !inside(holder - 1)) return false;
		if (use_claimed) return claimed[slot] == 0u;
		for (const auto& [window, to]: evicted) {
			if (to == slot) return false;
		}
		return true;
	};
	const auto destination = [&](uint32_t window) {
		if (inside(window)) return base + (window - first);
		for (const auto& [other, to]: evicted) {
			if (other == window) return to;
		}
		return m_windows[window] - 1;
	};
	uint32_t scan_cursor = std::min(m_first_free_hint, min_inside);
	for (auto& [window, to]: evicted) {
		const auto lower = window > 0 ? destination(window - 1) : UINT32_MAX;
		const auto upper = window + 1 < m_windows.size() ? destination(window + 1) : UINT32_MAX;
		if (lower != UINT32_MAX && open(lower + 1)) {
			to = lower + 1;
		} else if (upper != UINT32_MAX && upper != 0 && open(upper - 1)) {
			to = upper - 1;
		} else if (open(window % slots)) {
			to = window % slots;
		} else {
			for (; scan_cursor < slots && !open(scan_cursor); ++scan_cursor) {}
			if (scan_cursor < slots) {
				to = scan_cursor++;
			}
		}
		if (to == UINT32_MAX) return false;
		if (use_claimed) claimed[to] = 1u;
	}

	uint32_t newly_mapped = 0;
	uint32_t min_vacated  = m_first_free_hint;
	for (uint32_t n = 0; n < count; ++n) {
		const auto entry = m_windows[first + n];
		if (entry == 0) {
			++newly_mapped;
		} else if (entry - 1 != base + n) {
			const uint32_t vacated = entry - 1;
			std::atomic_ref<uint32_t>(m_guest_windows[vacated]).store(0, std::memory_order_release);
			if (vacated < min_vacated) min_vacated = vacated;
		}
	}
	for (uint32_t n = 0; n < count; ++n) {
		std::atomic_ref<uint32_t>(m_guest_windows[base + n]).store(first + n + 1, std::memory_order_release);
	}
	for (const auto& [window, to]: evicted) {
		std::atomic_ref<uint32_t>(m_guest_windows[to]).store(window + 1, std::memory_order_release);
	}
	for (uint32_t n = 0; n < count; ++n) {
		const auto entry = m_windows[first + n];
		if (entry == base + n + 1) continue;
		if (entry != 0 && moves != nullptr) moves->push_back({first + n, entry - 1, base + n});
		std::atomic_ref<uint32_t>(m_windows[first + n]).store(base + n + 1, std::memory_order_release);
	}
	for (const auto& [window, to]: evicted) {
		if (moves != nullptr) moves->push_back({window, m_windows[window] - 1, to});
		std::atomic_ref<uint32_t>(m_windows[window]).store(to + 1, std::memory_order_release);
	}
	m_free_slots -= newly_mapped;
	m_first_free_hint = min_vacated;
	return true;
}

}
