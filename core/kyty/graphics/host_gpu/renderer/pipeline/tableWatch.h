#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEWATCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEWATCH_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/image/imageChangeJournal.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

using TableElementJournal = ChangeJournal<20>;

class TableWatch final {
public:
	static constexpr uint32_t None = UINT32_MAX;

	[[nodiscard]] bool Valid() const noexcept { return m_valid; }
	void               Invalidate() noexcept { m_valid = false; }

	void Begin(uint32_t count) {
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

	template <typename Fn>
	[[nodiscard]] bool Collect(const ImageChangeJournal& images, uint64_t image_head,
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
			m_is_pending.resize(size_t {element} + 1, 0);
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
		std::unordered_map<uint32_t, uint32_t> heads;
		std::vector<uint32_t>                  next;
		std::vector<uint32_t>                  watched;

		[[nodiscard]] bool Empty() const noexcept { return heads.empty(); }

		void Resize(uint32_t count) {
			next.resize(count, None);
			watched.resize(count, None);
		}

		void Reset(uint32_t count) {
			heads.clear();
			next.assign(count, None);
			watched.assign(count, None);
		}

		template <typename Fn>
		void ForEach(uint32_t key, Fn&& visit) const {
			const auto head = heads.find(key);
			for (auto element = head == heads.end() ? None : head->second; element != None; element = next[element]) {
				visit(element);
			}
		}

		void Unwatch(uint32_t element) {
			const auto key = watched[element];
			if (key == None) {
				return;
			}
			const auto head = heads.find(key);
			EXIT_IF(head == heads.end());
			if (head->second == element) {
				if (next[element] == None) {
					heads.erase(head);
				} else {
					head->second = next[element];
				}
			} else {
				auto at = head->second;
				while (next[at] != element) {
					at = next[at];
					EXIT_IF(at == None);
				}
				next[at] = next[element];
			}
			next[element]    = None;
			watched[element] = None;
		}

		void Watch(uint32_t element, uint32_t key) {
			if (watched[element] == key) {
				return;
			}
			Unwatch(element);
			const auto [head, inserted] = heads.try_emplace(key, element);
			next[element]               = inserted ? None : head->second;
			head->second                = element;
			watched[element]            = key;
		}

		[[nodiscard]] size_t Bytes() const noexcept {
			constexpr size_t MapNodeBytes = sizeof(std::pair<const uint32_t, uint32_t>) + 2 * sizeof(void*);
			return heads.size() * MapNodeBytes + heads.bucket_count() * sizeof(void*) +
			       (next.capacity() + watched.capacity()) * sizeof(uint32_t);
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
