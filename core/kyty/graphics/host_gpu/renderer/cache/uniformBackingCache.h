#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNIFORMBACKINGCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNIFORMBACKINGCACHE_H_

#include "common/alignment.h"
#include "common/common.h"
#include "graphics/host_gpu/guestMappingSpace.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class UniformBackingCache {
public:
	static constexpr uint64_t MinSize = 16 * 1024;

	explicit UniformBackingCache(PageManager& page_manager): m_page_manager(page_manager) {
		m_entries.reserve(MaxEntries);
	}
	~UniformBackingCache() {
		std::scoped_lock lock {m_mutex};
		for (auto& entry: m_entries) {
			if (entry.watched) {
				m_page_manager.UpdatePageWatchers<false>(entry.page_begin, entry.page_end - entry.page_begin);
				entry.watched = false;
			}
		}
		m_entries.clear();
		UpdateBoundsLocked();
	}
	KYTY_CLASS_NO_COPY(UniformBackingCache);

	[[nodiscard]] bool Matches(uint64_t address, uint64_t size, uint32_t value, uint64_t backing_epoch,
	                           uint64_t protection_epoch, uint64_t mapping_epoch) {
		if (size < MinSize || address > UINT64_MAX - size) {
			return false;
		}
		std::atomic_thread_fence(std::memory_order_seq_cst);
		if (address >= m_end.load(std::memory_order_seq_cst) ||
		    address + size <= m_begin.load(std::memory_order_seq_cst)) {
			return false;
		}
		std::scoped_lock lock {m_mutex};
		const bool       byte_repeated = value == static_cast<uint32_t>(static_cast<uint8_t>(value)) * 0x01010101u;
		bool             pruned        = false;
		bool             matched       = false;
		for (auto it = m_entries.begin(); it != m_entries.end();) {
			if (it->ready && (it->backing_epoch != backing_epoch || it->protection_epoch != protection_epoch ||
			                  it->mapping_epoch != mapping_epoch)) {
				if (it->watched) {
					m_page_manager.UpdatePageWatchers<false>(it->page_begin, it->page_end - it->page_begin);
					it->watched = false;
				}
				it     = m_entries.erase(it);
				pruned = true;
				continue;
			}
			if (!matched && it->ready && !it->invalidated && it->value == value &&
			    it->backing_epoch == backing_epoch && it->protection_epoch == protection_epoch &&
			    it->mapping_epoch == mapping_epoch && address >= it->address && address - it->address <= it->size &&
			    size <= it->size - (address - it->address) &&
			    (byte_repeated || ((address - it->address) & 3u) == 0)) {
				it->used = ++m_uses;
				matched  = true;
			}
			++it;
		}
		if (pruned) {
			UpdateBoundsLocked();
		}
		return matched;
	}

	[[nodiscard]] bool ShouldTrackBuffer(uint64_t address, uint64_t size, uint32_t value) {
		if (size < MinSize || address > UINT64_MAX - size) {
			return false;
		}
		const uint64_t end = address + size;
		if (end > UINT64_MAX - (TRACKER_PAGE_SIZE - 1)) {
			return false;
		}
		const uint64_t page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const uint64_t page_end   = Common::AlignUp(end, TRACKER_PAGE_SIZE);
		if (page_end <= page_begin || !GuestRange {page_begin, page_end - page_begin}.Valid()) {
			return false;
		}
		std::scoped_lock lock {m_mutex};
		for (const auto& denied: m_denied) {
			if (denied.end > denied.begin && page_begin < denied.end && denied.begin < page_end) {
				return false;
			}
		}
		for (const auto& candidate: m_candidates) {
			if (candidate.address == address && candidate.size == size && candidate.value == value) {
				return true;
			}
		}
		m_candidates[m_candidate_cursor++ % MaxCandidates] = {address, size, value};
		return false;
	}

	[[nodiscard]] uint64_t BeginFill(uint64_t address, uint64_t size, bool from_image_clear, uint64_t backing_epoch,
	                                 uint64_t protection_epoch, uint64_t mapping_epoch) {
		if (size < MinSize || ((address | size) & 3u) != 0 || address > UINT64_MAX - size) {
			return 0;
		}
		const uint64_t end = address + size;
		if (end > UINT64_MAX - (TRACKER_PAGE_SIZE - 1)) {
			return 0;
		}
		const uint64_t page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const uint64_t page_end   = Common::AlignUp(end, TRACKER_PAGE_SIZE);
		if (page_end <= page_begin || !GuestRange {page_begin, page_end - page_begin}.Valid()) {
			return 0;
		}
		std::scoped_lock lock {m_mutex};
		size_t           reused_index = SIZE_MAX;
		for (size_t i = 0; i < m_entries.size();) {
			auto& entry = m_entries[i];
			if (entry.ready && (entry.backing_epoch != backing_epoch || entry.protection_epoch != protection_epoch ||
			                    entry.mapping_epoch != mapping_epoch)) {
				if (entry.watched) {
					m_page_manager.UpdatePageWatchers<false>(entry.page_begin,
					                                         entry.page_end - entry.page_begin);
					entry.watched = false;
				}
				m_entries.erase(m_entries.begin() + static_cast<std::ptrdiff_t>(i));
				continue;
			}
			if (entry.page_begin == page_begin && entry.page_end == page_end && entry.watched && entry.ready &&
			    reused_index == SIZE_MAX) {
				reused_index = i;
				++i;
				continue;
			}
			if (page_begin < entry.page_end && entry.page_begin < page_end) {
				if (entry.watched) {
					m_page_manager.UpdatePageWatchers<false>(entry.page_begin,
					                                         entry.page_end - entry.page_begin);
					entry.watched = false;
				}
				if (entry.ready) {
					m_entries.erase(m_entries.begin() + static_cast<std::ptrdiff_t>(i));
					continue;
				}
				entry.invalidated = true;
			}
			++i;
		}
		if (reused_index == SIZE_MAX) {
			if (m_entries.size() >= MaxEntries) {
				auto oldest = m_entries.end();
				for (auto it = m_entries.begin(); it != m_entries.end(); ++it) {
					if (it->ready && (oldest == m_entries.end() || it->used < oldest->used)) {
						oldest = it;
					}
				}
				if (oldest == m_entries.end()) {
					UpdateBoundsLocked();
					return 0;
				}
				if (oldest->watched) {
					m_page_manager.UpdatePageWatchers<false>(oldest->page_begin,
					                                         oldest->page_end - oldest->page_begin);
				}
				m_entries.erase(oldest);
			}
			WidenBoundsLocked(page_begin, page_end);
			m_page_manager.UpdatePageWatchers<true>(page_begin, page_end - page_begin);
			reused_index = m_entries.size();
			m_entries.push_back({});
			auto& added      = m_entries[reused_index];
			added.page_begin = page_begin;
			added.page_end   = page_end;
			added.watched    = true;
		} else {
			WidenBoundsLocked(page_begin, page_end);
		}
		auto& reused            = m_entries[reused_index];
		reused.address          = address;
		reused.size             = size;
		reused.value            = 0;
		reused.backing_epoch    = 0;
		reused.protection_epoch = 0;
		reused.mapping_epoch    = 0;
		reused.token            = ++m_next_token;
		reused.used             = ++m_uses;
		reused.owner_thread     = std::this_thread::get_id();
		reused.from_image_clear = from_image_clear;
		reused.ready            = false;
		reused.invalidated      = false;
		reused.self_note        = false;
		UpdateBoundsLocked();
		return reused.token;
	}

	void SetSelfNote(uint64_t token, bool enabled) {
		if (token == 0) {
			return;
		}
		std::scoped_lock lock {m_mutex};
		for (auto& entry: m_entries) {
			if (entry.token == token) {
				entry.self_note = enabled;
				return;
			}
		}
	}

	bool FinishFill(uint64_t token, uint64_t address, uint64_t size, uint32_t value, uint64_t backing_epoch,
	                uint64_t protection_epoch, uint64_t mapping_epoch, bool valid) {
		if (token == 0) {
			return false;
		}
		std::scoped_lock lock {m_mutex};
		for (auto it = m_entries.begin(); it != m_entries.end(); ++it) {
			if (it->token != token) {
				continue;
			}
			it->self_note = false;
			if (!valid || it->invalidated || !it->watched || it->address != address || it->size != size) {
				if (it->watched) {
					m_page_manager.UpdatePageWatchers<false>(it->page_begin, it->page_end - it->page_begin);
					it->watched = false;
				}
				m_entries.erase(it);
				UpdateBoundsLocked();
				return false;
			}
			it->value            = value;
			it->backing_epoch    = backing_epoch;
			it->protection_epoch = protection_epoch;
			it->mapping_epoch    = mapping_epoch;
			it->ready         = true;
			it->used          = ++m_uses;
			UpdateBoundsLocked();
			return true;
		}
		return false;
	}

	void InvalidateMemory(uint64_t address, uint64_t size, bool from_emulator = false) {
		if (size == 0 || address > UINT64_MAX - size) {
			return;
		}
		const uint64_t end = address + size;
		std::atomic_thread_fence(std::memory_order_seq_cst);
		if (address >= m_end.load(std::memory_order_seq_cst) ||
		    end <= m_begin.load(std::memory_order_seq_cst)) {
			return;
		}
		std::scoped_lock lock {m_mutex};
		const auto       self = from_emulator ? std::this_thread::get_id() : std::thread::id {};
		bool             changed = false;
		for (auto it = m_entries.begin(); it != m_entries.end();) {
			if (address >= it->page_end || end <= it->page_begin) {
				++it;
				continue;
			}
			if (from_emulator && it->self_note && it->owner_thread == self && address == it->address &&
			    size == it->size) {
				it->self_note = false;
				++it;
				continue;
			}
			if (!from_emulator && !it->from_image_clear) {
				m_denied[m_denied_cursor++ % MaxDenied] = {it->page_begin, it->page_end};
			}
			if (it->watched) {
				m_page_manager.UpdatePageWatchers<false>(it->page_begin, it->page_end - it->page_begin);
				it->watched = false;
			}
			changed = true;
			if (it->ready) {
				it = m_entries.erase(it);
			} else {
				it->invalidated = true;
				++it;
			}
		}
		if (changed) {
			UpdateBoundsLocked();
		}
	}

	void UnmapMemory(uint64_t address, uint64_t size) {
		if (size == 0 || address > UINT64_MAX - size) {
			return;
		}
		const uint64_t   end = address + size;
		std::scoped_lock lock {m_mutex};
		for (auto& denied: m_denied) {
			if (denied.end > denied.begin && address < denied.end && denied.begin < end) {
				denied = {};
			}
		}
		for (auto& candidate: m_candidates) {
			if (candidate.size != 0 && address < candidate.address + candidate.size && candidate.address < end) {
				candidate = {};
			}
		}
		bool changed = false;
		for (auto it = m_entries.begin(); it != m_entries.end();) {
			if (address >= it->page_end || end <= it->page_begin) {
				++it;
				continue;
			}
			if (it->watched) {
				m_page_manager.UpdatePageWatchers<false>(it->page_begin, it->page_end - it->page_begin);
				it->watched = false;
			}
			changed = true;
			if (it->ready) {
				it = m_entries.erase(it);
			} else {
				it->invalidated = true;
				++it;
			}
		}
		if (changed) {
			UpdateBoundsLocked();
		}
	}

	[[nodiscard]] size_t ActiveCount() {
		std::scoped_lock lock {m_mutex};
		size_t           count = 0;
		for (const auto& entry: m_entries) {
			if (entry.ready && !entry.invalidated && entry.watched) {
				++count;
			}
		}
		return count;
	}

private:
	static constexpr size_t MaxEntries    = 64;
	static constexpr size_t MaxCandidates = 64;
	static constexpr size_t MaxDenied     = 64;

	struct Entry {
		uint64_t        address          = 0;
		uint64_t        size             = 0;
		uint64_t        page_begin       = 0;
		uint64_t        page_end         = 0;
		uint32_t        value            = 0;
		uint64_t        backing_epoch    = 0;
		uint64_t        protection_epoch = 0;
		uint64_t        mapping_epoch    = 0;
		uint64_t        token            = 0;
		uint64_t        used             = 0;
		std::thread::id owner_thread {};
		bool            from_image_clear = false;
		bool            watched          = false;
		bool            ready            = false;
		bool            invalidated      = false;
		bool            self_note        = false;
	};

	struct Candidate {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t value   = 0;
	};

	struct DeniedRange {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};

	void WidenBoundsLocked(uint64_t page_begin, uint64_t page_end) {
		const uint64_t cur_begin = m_begin.load(std::memory_order_relaxed);
		const uint64_t cur_end   = m_end.load(std::memory_order_relaxed);
		if (page_begin < cur_begin) {
			m_begin.store(page_begin, std::memory_order_seq_cst);
		}
		if (page_end > cur_end) {
			m_end.store(page_end, std::memory_order_seq_cst);
		}
	}

	void UpdateBoundsLocked() {
		uint64_t begin = UINT64_MAX;
		uint64_t end   = 0;
		for (const auto& entry: m_entries) {
			if (entry.watched) {
				begin = std::min(begin, entry.page_begin);
				end   = std::max(end, entry.page_end);
			}
		}
		m_begin.store(begin, std::memory_order_seq_cst);
		m_end.store(end, std::memory_order_seq_cst);
	}

	PageManager&                         m_page_manager;
	std::mutex                           m_mutex;
	std::vector<Entry>                   m_entries;
	std::array<Candidate, MaxCandidates> m_candidates {};
	std::array<DeniedRange, MaxDenied>   m_denied {};
	size_t                               m_candidate_cursor = 0;
	size_t                               m_denied_cursor    = 0;
	uint64_t                             m_next_token       = 0;
	uint64_t                             m_uses             = 0;
	std::atomic<uint64_t>                m_begin {UINT64_MAX};
	std::atomic<uint64_t>                m_end {0};
};

}

#endif
