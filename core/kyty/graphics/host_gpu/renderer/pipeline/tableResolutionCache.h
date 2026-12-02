#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLERESOLUTIONCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLERESOLUTIONCACHE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct TableResolutionCounters {
	uint64_t lookups     = 0;
	uint64_t hits        = 0;
	uint64_t created     = 0;
	uint64_t recreated   = 0;
	uint64_t evicted     = 0;
	uint64_t overflowed  = 0;
	uint64_t trimmed     = 0;
	uint64_t generations = 0;
};

template <typename Entry, typename Key, typename Hash>
class TableResolutionCache {
public:
	void Configure(size_t capacity) { m_capacity = std::max<size_t>(capacity, 1); }

	[[nodiscard]] size_t                         Capacity() const { return m_capacity; }
	[[nodiscard]] size_t                         Size() const { return m_entries.size(); }
	[[nodiscard]] size_t                         KnownKeys() const { return m_known_size; }
	[[nodiscard]] const TableResolutionCounters& Counters() const { return m_counters; }
	TableResolutionCounters TakeCounters() { return std::exchange(m_counters, {}); }

	template <typename Retire, typename Oversized>
	Entry& Find(const Key& key, Retire&& retire, Oversized&& oversized) {
		const auto   tick = ++m_tick;
		const size_t hash = Hash {}(key);
		m_counters.lookups++;
		Node* node = FindNode(key, hash);
		if (node != nullptr) {
			m_counters.hits++;
			if (oversized(*node)) {
				retire(*node);
				Renew(*node);
				m_counters.overflowed++;
			}
			MoveToBack(node);
		} else {
			if (m_entries.size() < m_capacity) {
				node = &m_entries.emplace_back();
				LinkBack(node);
			} else {
				node = m_lru_head;
				EraseIndex(node->root, node->root_hash);
				retire(*node);
				m_counters.evicted++;
				MoveToBack(node);
			}
			node->root      = key;
			node->root_hash = hash;
			InsertIndex(node, hash);
			(InsertKnown(hash) ? m_counters.created : m_counters.recreated)++;
			Renew(*node);
		}
		node->last_use = tick;
		return *node;
	}

	template <typename Oversized>
	bool Touch(Entry& entry, uint64_t generation, Oversized&& oversized) {
		if (entry.generation != generation || oversized(entry)) {
			return false;
		}
		entry.last_use = ++m_tick;
		MoveToBack(static_cast<Node*>(&entry));
		return true;
	}

	template <typename Weight, typename Retire>
	bool ClearLeastRecent(Weight&& weight, Retire&& retire) {
		for (Node* node = m_lru_head; node != nullptr; node = node->next) {
			if (weight(*node) != 0) {
				retire(*node);
				Renew(*node);
				m_counters.trimmed++;
				return true;
			}
		}
		return false;
	}

	template <typename Ranges>
	[[nodiscard]] static bool Current(const Ranges& ranges) {
		return std::ranges::all_of(ranges, [](const auto& range) {
			return range.resolution->generation == range.generation;
		});
	}

private:
	struct Node: Entry {
		Node*  prev      = nullptr;
		Node*  next      = nullptr;
		size_t root_hash = 0;
	};

	struct IndexSlot {
		Node*  node = nullptr;
		size_t hash = 0;
	};

	struct KnownSlot {
		size_t hash     = 0;
		bool   occupied = false;
	};

	void Renew(Entry& entry) {
		entry.generation = ++m_generation;
		m_counters.generations++;
	}

	void LinkBack(Node* node) noexcept {
		node->prev = m_lru_tail;
		node->next = nullptr;
		if (m_lru_tail != nullptr) {
			m_lru_tail->next = node;
		} else {
			m_lru_head = node;
		}
		m_lru_tail = node;
	}

	void MoveToBack(Node* node) noexcept {
		if (node == m_lru_tail) {
			return;
		}
		if (node->prev != nullptr) {
			node->prev->next = node->next;
		} else {
			m_lru_head = node->next;
		}
		if (node->next != nullptr) {
			node->next->prev = node->prev;
		}
		node->prev       = m_lru_tail;
		node->next       = nullptr;
		m_lru_tail->next = node;
		m_lru_tail       = node;
	}

	[[nodiscard]] Node* FindNode(const Key& key, size_t hash) const {
		if (m_index.empty()) {
			return nullptr;
		}
		const size_t mask = m_index.size() - 1;
		for (size_t slot = hash & mask;; slot = (slot + 1) & mask) {
			const auto& entry = m_index[slot];
			if (entry.node == nullptr) {
				return nullptr;
			}
			if (entry.hash == hash && entry.node->root == key) {
				return entry.node;
			}
		}
	}

	void GrowIndex(size_t new_capacity) {
		std::vector<IndexSlot> grown(new_capacity);
		const size_t           mask = new_capacity - 1;
		for (const auto& entry: m_index) {
			if (entry.node == nullptr) {
				continue;
			}
			size_t slot = entry.hash & mask;
			while (grown[slot].node != nullptr) {
				slot = (slot + 1) & mask;
			}
			grown[slot] = entry;
		}
		m_index = std::move(grown);
	}

	void InsertIndex(Node* node, size_t hash) {
		if ((m_index_size + 1) * 10 > m_index.size() * 7) {
			GrowIndex(m_index.empty() ? 16 : m_index.size() * 2);
		}
		const size_t mask = m_index.size() - 1;
		size_t       slot = hash & mask;
		while (m_index[slot].node != nullptr) {
			slot = (slot + 1) & mask;
		}
		m_index[slot] = {node, hash};
		m_index_size++;
	}

	void EraseIndex(const Key& key, size_t hash) {
		const size_t mask = m_index.size() - 1;
		size_t       slot = hash & mask;
		while (!(m_index[slot].hash == hash && m_index[slot].node->root == key)) {
			slot = (slot + 1) & mask;
		}
		size_t hole   = slot;
		size_t cursor = (hole + 1) & mask;
		while (m_index[cursor].node != nullptr) {
			const size_t home = m_index[cursor].hash & mask;
			const bool   can_move =
			    (hole <= cursor) ? (home <= hole || home > cursor) : (home <= hole && home > cursor);
			if (can_move) {
				m_index[hole] = m_index[cursor];
				hole          = cursor;
			}
			cursor = (cursor + 1) & mask;
		}
		m_index[hole] = {};
		m_index_size--;
	}

	void GrowKnown(size_t new_capacity) {
		std::vector<KnownSlot> grown(new_capacity);
		const size_t           mask = new_capacity - 1;
		for (const auto& entry: m_known) {
			if (!entry.occupied) {
				continue;
			}
			size_t slot = entry.hash & mask;
			while (grown[slot].occupied) {
				slot = (slot + 1) & mask;
			}
			grown[slot] = entry;
		}
		m_known = std::move(grown);
	}

	bool InsertKnown(size_t hash) {
		if ((m_known_size + 1) * 10 > m_known.size() * 7) {
			GrowKnown(m_known.empty() ? 16 : m_known.size() * 2);
		}
		const size_t mask = m_known.size() - 1;
		for (size_t slot = hash & mask;; slot = (slot + 1) & mask) {
			auto& entry = m_known[slot];
			if (!entry.occupied) {
				entry = {hash, true};
				m_known_size++;
				return true;
			}
			if (entry.hash == hash) {
				return false;
			}
		}
	}

	std::deque<Node>        m_entries;
	Node*                   m_lru_head   = nullptr;
	Node*                   m_lru_tail   = nullptr;
	std::vector<IndexSlot>  m_index;
	size_t                  m_index_size = 0;
	std::vector<KnownSlot>  m_known;
	size_t                  m_known_size = 0;
	TableResolutionCounters m_counters;
	size_t                  m_capacity   = 1;
	uint64_t                m_generation = 0;
	uint64_t                m_tick       = 0;
};

}

#endif
