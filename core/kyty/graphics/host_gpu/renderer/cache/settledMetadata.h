#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEDMETADATA_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEDMETADATA_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace Libs::Graphics {

class SettledMetadataTracker {
public:
	static constexpr size_t   DefaultMaxRanges = 65536;
	static constexpr uint32_t GranuleBits      = 16;
	static constexpr size_t   GranuleWords     = 256;
	static constexpr size_t   GranuleBitCount  = GranuleWords * 64u;
	static constexpr uint64_t GranuleMask      = GranuleBitCount - 1u;

	explicit SettledMetadataTracker(size_t max_ranges = DefaultMaxRanges) noexcept
	    : m_max_ranges(std::max<size_t>(max_ranges, 1u)) {}

	[[nodiscard]] uint64_t Epoch() const noexcept { return m_epoch.load(std::memory_order_acquire); }

	[[nodiscard]] bool MaybeSettled(uint64_t vaddr, uint64_t size) const noexcept {
		if (size == 0) return false;
		const uint64_t end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
		if (vaddr >= m_end.load(std::memory_order_acquire) || end <= m_begin.load(std::memory_order_acquire)) {
			return false;
		}
		const auto first = vaddr >> GranuleBits;
		const auto last  = (end - 1u) >> GranuleBits;
		if (last - first >= GranuleWords) return true;
		for (auto granule = first; granule <= last; ++granule) {
			const auto bit = granule & GranuleMask;
			if (((m_granules[bit >> 6u].load(std::memory_order_acquire) >> (bit & 63u)) & 1u) != 0) return true;
		}
		return false;
	}

	bool Note(uint64_t address, uint64_t size, std::atomic<uint64_t>* state_epoch = nullptr) {
		if (size == 0) return false;
		const uint64_t begin = address;
		const uint64_t end   = size > UINT64_MAX - address ? UINT64_MAX : address + size;
		if (end <= begin) return false;

		std::scoped_lock lock {m_lock};
		auto             it           = m_ranges.upper_bound(begin);
		uint64_t         merged_begin = begin;
		uint64_t         merged_end   = end;
		if (it != m_ranges.begin()) {
			const auto prev = std::prev(it);
			if (prev->second >= end) return false;
			if (prev->second >= begin) {
				merged_begin = prev->first;
				merged_end   = std::max(prev->second, end);
				it           = prev;
			}
		}
		if (m_ranges.size() >= m_max_ranges) {
			m_ranges.clear();
			m_begin.store(UINT64_MAX, std::memory_order_release);
			m_end.store(0, std::memory_order_release);
			for (auto& word: m_granules) word.store(0, std::memory_order_relaxed);
			const uint64_t next                    = m_epoch.load(std::memory_order_relaxed) + 1u;
			m_forget_history[next % ForgetHistory] = {0u, 0u};
			m_epoch.store(next, std::memory_order_release);
			merged_begin = begin;
			merged_end   = end;
		} else {
			while (it != m_ranges.end() && it->first <= merged_end) {
				merged_end = std::max(merged_end, it->second);
				it         = m_ranges.erase(it);
			}
		}
		m_ranges.emplace(merged_begin, merged_end);

		const auto first_granule = begin >> GranuleBits;
		const auto last_granule  = (end - 1u) >> GranuleBits;
		if (last_granule - first_granule >= GranuleBitCount) {
			for (auto& word: m_granules) word.store(UINT64_MAX, std::memory_order_release);
		} else {
			for (auto granule = first_granule; granule <= last_granule; ++granule) {
				const auto bit = granule & GranuleMask;
				m_granules[bit >> 6u].fetch_or(uint64_t {1} << (bit & 63u), std::memory_order_release);
			}
		}
		m_begin.store(m_ranges.begin()->first, std::memory_order_release);
		m_end.store(m_ranges.rbegin()->second, std::memory_order_release);
		if (state_epoch != nullptr) {
			state_epoch->fetch_add(1, std::memory_order_release);
		}
		return true;
	}

	bool Forget(uint64_t vaddr, uint64_t size, bool force = false) {
		if (size == 0) return false;
		const uint64_t end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;

		std::scoped_lock lock {m_lock};
		auto             it = m_ranges.lower_bound(vaddr);
		if (it != m_ranges.begin() && std::prev(it)->second > vaddr) --it;
		bool changed = false;
		while (it != m_ranges.end() && it->first < end) {
			const uint64_t r_begin = it->first;
			const uint64_t r_end   = it->second;
			it                     = m_ranges.erase(it);
			changed                = true;
			if (r_begin < vaddr) m_ranges.emplace(r_begin, vaddr);
			if (r_end > end) m_ranges.emplace(end, r_end);
		}
		if (!changed && !force) return false;

		if (changed) {
			if (m_ranges.empty()) {
				m_begin.store(UINT64_MAX, std::memory_order_release);
				m_end.store(0, std::memory_order_release);
				for (auto& word: m_granules) word.store(0, std::memory_order_relaxed);
			} else {
				m_begin.store(m_ranges.begin()->first, std::memory_order_release);
				m_end.store(m_ranges.rbegin()->second, std::memory_order_release);
			}
		}
		const uint64_t next                    = m_epoch.load(std::memory_order_relaxed) + 1u;
		m_forget_history[next % ForgetHistory] = {vaddr, size};
		m_epoch.store(next, std::memory_order_release);
		return true;
	}

	[[nodiscard]] bool UnchangedSince(uint64_t& memo, uint64_t address, uint64_t size) const {
		if (memo == 0u || size == 0u) {
			return false;
		}
		if (m_epoch.load(std::memory_order_acquire) == memo) {
			return true;
		}
		std::scoped_lock lock {m_lock};
		const uint64_t   cur = m_epoch.load(std::memory_order_acquire);
		if (memo == cur) {
			return true;
		}
		if (memo > cur || cur - memo > ForgetHistory) {
			return false;
		}
		const uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
		for (uint64_t e = memo + 1u; e <= cur; ++e) {
			const auto [addr, sz] = m_forget_history[e % ForgetHistory];
			const uint64_t f_end  = sz > UINT64_MAX - addr ? UINT64_MAX : addr + sz;
			if (sz == 0u || (addr < end && address < f_end)) {
				return false;
			}
		}
		memo = cur;
		return true;
	}

	template <typename Fn>
	[[nodiscard]] bool ForEachForgetSince(uint64_t since, Fn&& fn) const {
		std::scoped_lock lock {m_lock};
		const uint64_t   cur = m_epoch.load(std::memory_order_acquire);
		if (since > cur || cur - since > ForgetHistory) {
			return false;
		}
		for (uint64_t e = since + 1u; e <= cur; ++e) {
			const auto [addr, sz] = m_forget_history[e % ForgetHistory];
			if (sz == 0u) {
				return false;
			}
			fn(addr, sz);
		}
		return true;
	}

	[[nodiscard]] size_t RangeCount() const {
		std::scoped_lock lock {m_lock};
		return m_ranges.size();
	}

private:
	static constexpr size_t                                 ForgetHistory = 1024;
	size_t                                                  m_max_ranges  = DefaultMaxRanges;
	mutable std::mutex                                      m_lock;
	std::map<uint64_t, uint64_t>                            m_ranges;
	std::array<std::pair<uint64_t, uint64_t>, ForgetHistory> m_forget_history {};
	std::atomic<uint64_t>                           m_begin {UINT64_MAX};
	std::atomic<uint64_t>                           m_end {0};
	std::atomic<uint64_t>                           m_epoch {1};
	std::array<std::atomic<uint64_t>, GranuleWords> m_granules {};
};

} // namespace Libs::Graphics

#endif
