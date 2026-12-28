#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEWATCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEWATCH_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/image/imageChangeJournal.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

using TableElementJournal = ChangeJournal<20>;

class TableWatch final {
public:
	static constexpr uint32_t None = UINT32_MAX;

	[[nodiscard]] bool Valid() const noexcept { return m_valid; }
	void               Invalidate() noexcept { m_valid = false; }

	void Begin(uint32_t count) {
		if (count < m_is_pending.size()) {
			for (size_t e = count; e < m_is_pending.size(); ++e) {
				if (m_is_pending[e] != 0) {
					m_pending_count--;
				}
			}
			std::erase_if(m_pending, [count](uint32_t e) { return e >= count; });
		}
		m_tracked = std::min(m_tracked, count);
		m_images.Resize(count);
		m_slots.Resize(count);
		m_considered.resize(count, 0);
		m_is_pending.resize(count, 0);
		m_count = count;
		m_stamp++;
	}

	[[nodiscard]] bool Consider(uint32_t element) {
		if (element >= m_count || m_considered[element] == m_stamp) {
			return false;
		}
		m_considered[element] = m_stamp;
		return true;
	}

	struct CollectStats final {
		uint64_t pending         = 0;
		uint64_t untracked       = 0;
		uint64_t image_journal   = 0;
		uint64_t element_journal = 0;
		uint64_t bound           = 0;
	};

	struct CollectScratch final {
		std::vector<uint32_t> seen_images;
		std::vector<uint32_t> seen_slots;
		uint32_t              stamp = 0;

		[[nodiscard]] uint32_t NextStamp() {
			if (++stamp == 0u) {
				std::ranges::fill(seen_images, 0u);
				std::ranges::fill(seen_slots, 0u);
				stamp = 1u;
			}
			return stamp;
		}

		[[nodiscard]] bool MarkImage(uint32_t image, uint32_t current) {
			if (image >= seen_images.size()) {
				seen_images.resize(size_t {image} + 1u, 0u);
			}
			if (seen_images[image] == current) {
				return false;
			}
			seen_images[image] = current;
			return true;
		}

		[[nodiscard]] bool MarkSlot(uint32_t slot, uint32_t current) {
			if (slot >= seen_slots.size()) {
				seen_slots.resize(size_t {slot} + 1u, 0u);
			}
			if (seen_slots[slot] == current) {
				return false;
			}
			seen_slots[slot] = current;
			return true;
		}
	};

	template <uint32_t ImageCapacityBits, typename Fn>
	[[nodiscard]] bool Collect(const ChangeJournal<ImageCapacityBits>& images, uint64_t image_head,
	                           const TableElementJournal& elements, uint64_t element_head,
	                           std::span<const uint32_t> bound_images, Fn&& visit, CollectStats* stats = nullptr,
	                           CollectScratch* scratch = nullptr) {
		if (!m_valid) {
			return false;
		}
		for (const auto element: m_pending) {
			if (element < m_is_pending.size() && m_is_pending[element] != 0) {
				if (stats != nullptr) {
					stats->pending++;
				}
				visit(element);
			}
		}
		for (auto element = m_tracked; element < m_count; element++) {
			if (stats != nullptr) {
				stats->untracked++;
			}
			visit(element);
		}
		const uint32_t seen_stamp = scratch != nullptr ? scratch->NextStamp() : 0u;
		if (!images.ForEach(m_image_seq, image_head, [&](uint32_t image) {
			    if (m_images.Empty() || (scratch != nullptr && !scratch->MarkImage(image, seen_stamp))) {
				    return;
			    }
			    m_images.ForEach(image, [&](uint32_t element) {
				    if (stats != nullptr) {
					    stats->image_journal++;
				    }
				    visit(element);
			    });
		    })) {
			return false;
		}
		const bool known = elements.ForEach(m_element_seq, element_head, [&](uint32_t slot) {
			if (m_slots.Empty() || (scratch != nullptr && !scratch->MarkSlot(slot, seen_stamp))) {
				return;
			}
			m_slots.ForEach(slot, [&](uint32_t element) {
				if (stats != nullptr) {
					stats->element_journal++;
				}
				visit(element);
			});
		});
		if (!known) {
			return false;
		}
		if (!m_images.Empty()) {
			for (const auto image: bound_images) {
				if (scratch != nullptr && !scratch->MarkImage(image, seen_stamp)) {
					continue;
				}
				m_images.ForEach(image, [&](uint32_t element) {
					if (stats != nullptr) {
						stats->bound++;
					}
					visit(element);
				});
			}
		}
		return true;
	}

	void BeginTracking(bool rebuild) {
		if (rebuild) {
			m_is_pending.assign(m_count, 0);
			m_images.Reset(m_count);
			m_slots.Reset(m_count);
		} else {
			for (const auto element: m_pending) {
				if (element < m_is_pending.size()) {
					m_is_pending[element] = 0;
				}
			}
		}
		m_pending.clear();
		m_pending_count = 0;
	}

	void Track(uint32_t element, bool checked, bool has_image, uint32_t image, uint32_t slot) {
		if (element >= m_is_pending.size()) {
			const auto next_size = element + 1u;
			m_images.Resize(next_size);
			m_slots.Resize(next_size);
			m_considered.resize(next_size, 0);
			m_is_pending.resize(next_size, 0);
			m_count = std::max(m_count, next_size);
		}
		if (!checked) {
			m_images.Unwatch(element);
			m_slots.Unwatch(element);
			if (m_is_pending[element] == 0) {
				m_is_pending[element] = 1;
				m_pending_count++;
				m_pending.push_back(element);
			}
			return;
		}
		if (m_is_pending[element] != 0) {
			m_is_pending[element] = 0;
			m_pending_count--;
		}
		if (has_image) {
			m_images.Watch(element, image);
		} else {
			m_images.Unwatch(element);
		}
		if (slot != None) {
			m_slots.Watch(element, slot);
		} else {
			m_slots.Unwatch(element);
		}
	}

	void TrackCommitted(uint32_t element, bool has_image, uint32_t image, uint32_t slot) {
		if (!m_valid || element >= m_count) {
			return;
		}
		if (element < m_is_pending.size() && m_is_pending[element] != 0) {
			m_is_pending[element] = 0;
			m_pending_count--;
		}
		if (has_image) {
			m_images.Watch(element, image);
		} else {
			m_images.Unwatch(element);
		}
		if (slot != None) {
			m_slots.Watch(element, slot);
		} else {
			m_slots.Unwatch(element);
		}
	}

	void Remap(uint32_t new_count) {
		if (!m_valid) {
			m_count   = new_count;
			m_tracked = 0;
			return;
		}
		m_images.Reset(new_count);
		m_slots.Reset(new_count);
		m_pending.clear();
		m_pending_count = 0;
		m_is_pending.assign(new_count, 0);
		m_considered.assign(new_count, 0);
		m_count   = new_count;
		m_tracked = new_count;
	}

	void Finish(uint64_t image_head, uint64_t element_head) {
		m_image_seq   = image_head;
		m_element_seq = element_head;
		m_tracked     = m_count;
		m_valid       = true;
	}

	[[nodiscard]] size_t Pending() const noexcept { return m_pending_count; }

	[[nodiscard]] size_t Bytes() const noexcept {
		return m_images.Bytes() + m_slots.Bytes() + m_considered.capacity() * sizeof(uint64_t) +
		       m_pending.capacity() * sizeof(uint32_t) + m_is_pending.capacity() * sizeof(uint8_t);
	}

private:
	struct KeyedElements final {
		struct HeadSlot final {
			uint32_t key  = None;
			uint32_t head = None;
		};

		std::vector<HeadSlot> heads;
		uint32_t              head_count = 0u;
		std::vector<uint32_t> next;
		std::vector<uint32_t> prev;
		std::vector<uint32_t> watched;

		[[nodiscard]] static uint32_t HashKey(uint32_t x) noexcept {
			x ^= x >> 16u;
			x *= 0x7feb352du;
			x ^= x >> 15u;
			x *= 0x846ca68bu;
			x ^= x >> 16u;
			return x;
		}

		[[nodiscard]] size_t FindSlot(uint32_t key) const noexcept {
			if (heads.empty() || key == None) {
				return heads.size();
			}
			const size_t mask = heads.size() - 1u;
			size_t       idx  = HashKey(key) & mask;
			while (heads[idx].key != None) {
				if (heads[idx].key == key) {
					return idx;
				}
				idx = (idx + 1u) & mask;
			}
			return heads.size();
		}

		void Rehash(size_t new_capacity) {
			std::vector<HeadSlot> grown(new_capacity);
			const size_t          mask = new_capacity - 1u;
			for (const auto& entry: heads) {
				if (entry.key == None) {
					continue;
				}
				size_t idx = HashKey(entry.key) & mask;
				while (grown[idx].key != None) {
					idx = (idx + 1u) & mask;
				}
				grown[idx] = entry;
			}
			heads.swap(grown);
		}

		void InsertHead(uint32_t key, uint32_t element) {
			if (heads.empty()) {
				Rehash(16u);
			}
			for (;;) {
				const size_t mask = heads.size() - 1u;
				size_t       idx  = HashKey(key) & mask;
				while (heads[idx].key != None) {
					if (heads[idx].key == key) {
						const uint32_t old_head = heads[idx].head;
						next[element]           = old_head;
						prev[element]           = None;
						if (old_head != None) {
							prev[old_head] = element;
						}
						heads[idx].head = element;
						return;
					}
					idx = (idx + 1u) & mask;
				}
				if ((size_t {head_count} + 1u) * 10u >= heads.size() * 7u) {
					Rehash(heads.size() * 2u);
					continue;
				}
				heads[idx]    = {key, element};
				next[element] = None;
				prev[element] = None;
				++head_count;
				return;
			}
		}

		void EraseSlot(size_t hole) noexcept {
			const size_t mask  = heads.size() - 1u;
			size_t       probe = hole;
			for (;;) {
				probe          = (probe + 1u) & mask;
				const auto key = heads[probe].key;
				if (key == None) {
					heads[hole] = HeadSlot {};
					--head_count;
					return;
				}
				const size_t ideal = HashKey(key) & mask;
				const bool   should_move =
				    (hole <= probe) ? (ideal <= hole || ideal > probe) : (ideal <= hole && ideal > probe);
				if (should_move) {
					heads[hole] = heads[probe];
					hole        = probe;
				}
			}
		}

		[[nodiscard]] bool Empty() const noexcept { return head_count == 0u; }

		void Resize(uint32_t count) {
			for (size_t e = count; e < watched.size(); ++e) {
				Unwatch(static_cast<uint32_t>(e));
			}
			next.resize(count, None);
			prev.resize(count, None);
			watched.resize(count, None);
		}

		void Reset(uint32_t count) {
			if (head_count != 0u) {
				std::ranges::fill(heads, HeadSlot {});
				head_count = 0u;
			}
			next.assign(count, None);
			prev.assign(count, None);
			watched.assign(count, None);
		}

		template <typename Fn>
		void ForEach(uint32_t key, Fn&& visit) const {
			const size_t idx = FindSlot(key);
			for (auto element = idx == heads.size() ? None : heads[idx].head; element != None; element = next[element]) {
				visit(element);
			}
		}

		void Unwatch(uint32_t element) {
			const auto key = watched[element];
			if (key == None) {
				return;
			}
			const auto before = prev[element];
			const auto after  = next[element];
			if (before != None) {
				next[before] = after;
				if (after != None) {
					prev[after] = before;
				}
			} else {
				const size_t idx = FindSlot(key);
				EXIT_IF(idx == heads.size() || heads[idx].head != element);
				if (after == None) {
					EraseSlot(idx);
				} else {
					heads[idx].head = after;
					prev[after]     = None;
				}
			}
			prev[element]    = None;
			next[element]    = None;
			watched[element] = None;
		}

		void Watch(uint32_t element, uint32_t key) {
			EXIT_IF(key == None);
			if (watched[element] == key) {
				return;
			}
			Unwatch(element);
			InsertHead(key, element);
			watched[element] = key;
		}

		[[nodiscard]] size_t Bytes() const noexcept {
			return heads.capacity() * sizeof(HeadSlot) +
			       (next.capacity() + prev.capacity() + watched.capacity()) * sizeof(uint32_t);
		}
	};

	bool                  m_valid       = false;
	uint32_t              m_count       = 0;
	uint32_t              m_tracked     = 0;
	uint64_t              m_image_seq   = 0;
	uint64_t              m_element_seq = 0;
	uint64_t              m_stamp       = 0;
	KeyedElements         m_images;
	KeyedElements         m_slots;
	std::vector<uint64_t> m_considered;
	std::vector<uint32_t> m_pending;
	std::vector<uint8_t>  m_is_pending;
	uint32_t              m_pending_count = 0;
};

}

#endif
