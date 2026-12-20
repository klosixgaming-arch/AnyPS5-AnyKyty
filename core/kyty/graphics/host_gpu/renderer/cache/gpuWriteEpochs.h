#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GPUWRITEEPOCHS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_GPUWRITEEPOCHS_H_

#include "graphics/host_gpu/sparseArray.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class GpuWriteEpochTracker final {
public:
	static constexpr size_t   DefaultJournalCapacity = 4096;
	static constexpr unsigned ChunkShift             = 5;
	static constexpr size_t   ChunkRegions           = size_t {1} << ChunkShift;

	GpuWriteEpochTracker(size_t region_count, uint64_t region_size, size_t journal_capacity = DefaultJournalCapacity)
	    : m_region_count(region_count),
	      m_region_size(region_size),
	      m_region_pow2(std::has_single_bit(region_size)),
	      m_region_shift(m_region_pow2 ? static_cast<unsigned>(std::countr_zero(region_size)) : 0u),
	      m_journal_mask(journal_capacity - 1),
	      m_chunk_count(region_count == 0 ? 0 : ((region_count - 1) >> ChunkShift) + 1),
	      m_region_epochs(region_count),
	      m_chunk_epochs(m_chunk_count),
	      m_journal(journal_capacity) {
		if (region_size == 0 || journal_capacity == 0 || !std::has_single_bit(journal_capacity)) {
			std::abort();
		}
	}

	[[nodiscard]] uint64_t Generation() const noexcept { return m_generation; }

	void NoteGlobal() noexcept {
		const uint64_t gen = ++m_generation;
		m_global_epoch     = gen;
		m_journal[gen & m_journal_mask] = {.generation = gen, .begin = 0, .end = 0, .global = true};
	}

	void NoteNonGuest() noexcept {
		const uint64_t gen              = ++m_generation;
		m_journal[gen & m_journal_mask] = {.generation = gen, .begin = 0, .end = 0, .global = false};
	}

	void NoteWrite(uint64_t vaddr, uint64_t size) noexcept {
		if (size == 0) {
			NoteNonGuest();
			return;
		}
		if (size > std::numeric_limits<uint64_t>::max() - vaddr) {
			NoteGlobal();
			return;
		}
		const uint64_t end   = vaddr + size;
		const uint64_t first = RegionOf(vaddr);
		const uint64_t last  = RegionOf(end - 1);
		if (last >= m_region_count || (last - first) >= m_journal.size()) {
			NoteGlobal();
			return;
		}
		const uint64_t gen              = ++m_generation;
		m_journal[gen & m_journal_mask] = {.generation = gen, .begin = vaddr, .end = end, .global = false};
		for (uint64_t r = first; r <= last; ++r) {
			m_region_epochs.Store(r, gen);
		}
		const uint64_t first_chunk = first >> ChunkShift;
		const uint64_t last_chunk  = last >> ChunkShift;
		for (uint64_t c = first_chunk; c <= last_chunk; ++c) {
			m_chunk_epochs.Store(c, gen);
		}
	}

	[[nodiscard]] bool UnwrittenSince(uint64_t epoch, uint64_t vaddr, uint64_t size) const noexcept {
		if (epoch == m_generation) {
			return true;
		}
		if (epoch > m_generation || epoch < m_global_epoch || size == 0 ||
		    size > std::numeric_limits<uint64_t>::max() - vaddr) {
			return false;
		}
		const uint64_t end   = vaddr + size;
		const uint64_t first = RegionOf(vaddr);
		const uint64_t last  = RegionOf(end - 1);
		if (last >= m_region_count) {
			return false;
		}
		bool region_dirty = false;
		if (first == last) {
			const uint64_t c = first >> ChunkShift;
			region_dirty     = m_chunk_epochs.Load(c) > epoch && m_region_epochs.Load(first) > epoch;
		} else {
			const uint64_t first_chunk = first >> ChunkShift;
			const uint64_t last_chunk  = last >> ChunkShift;
			for (uint64_t c = first_chunk; c <= last_chunk; ++c) {
				if (m_chunk_epochs.Load(c) <= epoch) {
					continue;
				}
				const uint64_t chunk_begin = c << ChunkShift;
				const uint64_t chunk_end   = std::min<uint64_t>(chunk_begin + ChunkRegions - 1,
				                                              static_cast<uint64_t>(m_region_count - 1));
				if (first <= chunk_begin && last >= chunk_end) {
					region_dirty = true;
					break;
				}
				const uint64_t scan_begin = std::max(first, chunk_begin);
				const uint64_t scan_end   = std::min(last, chunk_end);
				for (uint64_t r = scan_begin; r <= scan_end; ++r) {
					if (m_region_epochs.Load(r) > epoch) {
						region_dirty = true;
						break;
					}
				}
				if (region_dirty) {
					break;
				}
			}
		}
		if (!region_dirty) {
			return true;
		}
		if (m_generation - epoch <= m_journal.size()) {
			for (uint64_t g = epoch + 1; g <= m_generation; ++g) {
				const auto& rec = m_journal[g & m_journal_mask];
				if (rec.generation != g || rec.global) {
					return false;
				}
				if (rec.begin < rec.end && rec.begin < end && vaddr < rec.end) {
					return false;
				}
			}
			return true;
		}
		return false;
	}

	template <typename Fn>
	[[nodiscard]] bool ForEachWriteSince(uint64_t epoch, Fn&& fn) const noexcept {
		if (epoch == m_generation) {
			return true;
		}
		if (epoch > m_generation || epoch < m_global_epoch || m_generation - epoch > m_journal.size()) {
			return false;
		}
		for (uint64_t g = epoch + 1; g <= m_generation; ++g) {
			const auto& rec = m_journal[g & m_journal_mask];
			if (rec.generation != g || rec.global) {
				return false;
			}
			if (rec.begin < rec.end) {
				fn(rec.begin, rec.end - rec.begin);
			}
		}
		return true;
	}

private:
	struct Record {
		uint64_t generation = 0;
		uint64_t begin      = 0;
		uint64_t end        = 0;
		bool     global     = false;
	};

	[[nodiscard]] uint64_t RegionOf(uint64_t addr) const noexcept {
		return m_region_pow2 ? (addr >> m_region_shift) : (addr / m_region_size);
	}

	size_t                      m_region_count = 0;
	uint64_t                    m_region_size  = 0;
	bool                         m_region_pow2  = false;
	unsigned                     m_region_shift = 0;
	size_t                       m_journal_mask = 0;
	size_t                       m_chunk_count  = 0;
	SparseDynamicArray<uint64_t> m_region_epochs;
	SparseDynamicArray<uint64_t> m_chunk_epochs;
	std::vector<Record>          m_journal;
	uint64_t                    m_generation   = 0;
	uint64_t                    m_global_epoch = 0;
};

}

#endif
