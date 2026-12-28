#include "graphics/host_gpu/renderer/indirectWriteTables.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstring>
#include <utility>

namespace Libs::Graphics {

GuestRange IndirectWriteTables::TargetRange(const ShaderBufferResource& target) {
	if (target.Type() != 0 || target.RawFormat() == 0) {
		return {};
	}
	const GuestRange range {target.Base48(), target.GetSize()};
	if (!range.Valid()) {
		return {};
	}
	const auto begin = Common::AlignDown(range.address, sizeof(uint32_t));
	const auto end   = Common::AlignUp(range.End(), sizeof(uint32_t));
	const GuestRange aligned {begin, end - begin};
	return aligned.Valid() ? aligned : GuestRange {};
}

namespace {

void CoalesceTargetsInPlace(std::vector<GuestRange>& ranges) {
	if (ranges.empty()) {
		return;
	}
	std::ranges::sort(ranges);
	size_t write = 0;
	for (const auto& range: ranges) {
		const auto begin = Common::AlignDown(range.address, BufferCache::CACHING_PAGESIZE);
		const auto end   = Common::AlignUp(range.End(), BufferCache::CACHING_PAGESIZE);
		if (write != 0 && begin <= ranges[write - 1].End()) {
			ranges[write - 1].size = std::max(ranges[write - 1].End(), end) - ranges[write - 1].address;
		} else {
			ranges[write++] = {begin, end - begin};
		}
	}
	ranges.resize(write);
}

struct VectorTrimGuard {
	std::vector<ShaderBufferResource>* vec = nullptr;
	~VectorTrimGuard() {
		if (vec != nullptr && vec->capacity() > 16384u) {
			vec->clear();
			vec->shrink_to_fit();
		}
	}
};

struct TargetScratchGuard {
	std::vector<GuestRange>* vec    = nullptr;
	bool*                    in_use = nullptr;
	~TargetScratchGuard() {
		if (vec != nullptr) {
			vec->clear();
			if (vec->capacity() > 4096u) {
				vec->shrink_to_fit();
			}
		}
		if (in_use != nullptr) {
			*in_use = false;
		}
	}
};

}

std::vector<GuestRange> IndirectWriteTables::CoalesceTargets(std::vector<GuestRange> ranges) {
	CoalesceTargetsInPlace(ranges);
	return ranges;
}

void IndirectWriteTables::Scan(Table& table, uint64_t first, uint64_t last, bool changed_only,
                               std::vector<GuestRange>& targets) {
	const uint64_t count = last - first;
	if (count == 0) {
		return;
	}
	std::array<ShaderBufferResource, 256>                 stack_entries;
	static thread_local std::vector<ShaderBufferResource> scratch;
	ShaderBufferResource*                                 entries_ptr = stack_entries.data();
	VectorTrimGuard                                       trim_guard;
	if (count > stack_entries.size()) {
		if (scratch.size() < count) {
			scratch.resize(count);
		}
		entries_ptr    = scratch.data();
		trim_guard.vec = &scratch;
	}
	const auto address = table.address + first * sizeof(ShaderBufferResource);
	if (!LibKernel::Memory::TryReadBacking(address, entries_ptr,
	                                       count * sizeof(ShaderBufferResource))) {
		static bool logged = false;
		if (!logged) {
			logged = true;
			LOGF("Compute: V# table 0x%016" PRIx64 " is unreadable at 0x%016" PRIx64 "\n",
			     table.address, address);
		}
		Common::HackNotice::Report("V# table of indirect writes is unreadable and ignored",
		                           "IndirectWriteTables::Scan", 0, table.address,
		                           "stores through it are not prepared");
		return;
	}
	for (uint64_t index = 0; index < count; index++) {
		auto&       cached = table.entries[first + index];
		const auto& entry  = entries_ptr[index];
		if (changed_only && std::memcmp(&cached, &entry, sizeof(entry)) == 0) {
			continue;
		}
		const auto previous = TargetRange(cached);
		const auto range    = TargetRange(entry);
		table.target_count -= previous.size != 0 ? 1 : 0;
		table.target_count += range.size != 0 ? 1 : 0;
		cached = entry;
		if (range.size != 0) {
			targets.push_back(range);
		}
	}
}

void IndirectWriteTables::Cover(Table& table, std::vector<GuestRange>& targets) {
	std::erase_if(targets, [&](const GuestRange& range) {
		if (!m_context.IsMapped(range.address, range.size)) {
			table.unmapped.push_back(range);
			return true;
		}
		m_targets.Add(range.address, range.size);
		return false;
	});
	auto& buffer_cache = m_context.GetBufferCache();
	CoalesceTargetsInPlace(targets);
	for (const auto& group: targets) {
		buffer_cache.RequestDeviceRange(group.address, group.size);
	}
	targets.clear();
}

bool IndirectWriteTables::Prepare(uint64_t address, uint64_t size) {
	constexpr uint64_t EntrySize = sizeof(ShaderBufferResource);
	const auto         count     = size / EntrySize;
	if (count == 0 || !GuestRange {address, count * EntrySize}.Valid()) {
		return false;
	}
	const auto bytes = count * EntrySize;
	auto       table = std::ranges::find_if(m_tables, [&](const Table& candidate) {
        return candidate.address == address && candidate.size == bytes;
    });
	bool       full  = false;
	if (table == m_tables.end()) {
		if (m_tables.size() == MaxTables) {
			m_tables.erase(std::ranges::min_element(m_tables, {}, &Table::last_use));
		}
		auto& created   = m_tables.emplace_back();
		created.address = address;
		created.size    = bytes;
		created.entries.resize(count);
		table = m_tables.end() - 1;
		full  = true;
	} else if (table != m_tables.begin()) {
		std::iter_swap(m_tables.begin(), table);
		table = m_tables.begin();
	}
	table->last_use = ++m_use_count;

	auto& buffer_cache = m_context.GetBufferCache();
	if (buffer_cache.MayBeGpuModified(address, bytes) && buffer_cache.HasGpuDirtyBytes(address, bytes)) {
		buffer_cache.ReadMemory(address, bytes);
		full = true;
	}
	static thread_local std::vector<GuestRange> tls_targets;
	static thread_local bool                    tls_in_use = false;
	std::vector<GuestRange>                     fallback_targets;
	const bool                                  pooled = !tls_in_use;
	if (pooled) {
		tls_in_use = true;
		tls_targets.clear();
	}
	auto&              targets = pooled ? tls_targets : fallback_targets;
	TargetScratchGuard target_guard {pooled ? &tls_targets : nullptr, pooled ? &tls_in_use : nullptr};
	buffer_cache.ConsumeCpuWrites(CpuWriteConsumer::IndirectWriteTables, address, bytes,
	                              [&](uint64_t run, uint64_t run_size) {
		if (!full) {
			const auto first = (run - address) / EntrySize;
			const auto last  = std::min(Common::AlignUp(run + run_size - address, EntrySize) /
			                                EntrySize,
			                            count);
			Scan(*table, first, last, true, targets);
		}
	});
	if (full) {
		Scan(*table, 0, count, true, targets);
	}
	buffer_cache.ConsumeReleasedRanges([&](uint64_t start, uint64_t end) {
		m_targets.ForEachInRange(start, end - start, [&](uint64_t begin, uint64_t finish) {
			targets.push_back({begin, finish - begin});
		});
	});
	if (const auto version = m_context.MappedRangesVersion(); version != table->mapped_version) {
		table->mapped_version = version;
		targets.insert(targets.end(), table->unmapped.begin(), table->unmapped.end());
		table->unmapped.clear();
	}
	if (!targets.empty()) {
		const size_t unmapped_before = table->unmapped.size();
		Cover(*table, targets);
		if (table->unmapped.size() > unmapped_before) {
			std::ranges::sort(table->unmapped);
			table->unmapped.erase(std::unique(table->unmapped.begin(), table->unmapped.end()),
			                      table->unmapped.end());
		}
	}
	if (table->target_count == 0) {
		return false;
	}
	NotePendingWrites();
	return true;
}

void IndirectWriteTables::NotePendingWrites() noexcept {
	m_context.GetBufferCache().NoteHeapShaderWrites();
	TrackWriteBitmap();
}

void IndirectWriteTables::TrackWriteBitmap() noexcept {
	if (!std::exchange(m_pending_writes, true)) {
		m_context.GetBufferCache().BeginIndirectWrites();
	}
}

void IndirectWriteTables::NoteWrites(std::span<const uint64_t> pages) {
	if (pages.empty()) {
		return;
	}
	auto&      buffer_cache  = m_context.GetBufferCache();
	auto&      texture_cache = m_context.GetTextureCache();
	const auto note          = [&](uint64_t begin, uint64_t end) {
		if (!m_context.IsMapped(begin, end - begin)) {
			return;
		}
		buffer_cache.NoteGpuWrites(begin, end - begin);
		texture_cache.InvalidateMemoryFromGPU(begin, end - begin);
	};
	if (pages.size() == 1u) {
		const auto start = pages[0];
		bool       targeted = false;
		m_targets.ForEachInRange(start, BufferCache::CACHING_PAGESIZE,
		                         [&](uint64_t begin, uint64_t finish) {
			targeted = true;
			note(begin, finish);
		});
		if (!targeted) {
			note(start, start + BufferCache::CACHING_PAGESIZE);
		}
		return;
	}
	constexpr uint64_t PageSize = BufferCache::CACHING_PAGESIZE;
	std::array<uint64_t, 64> stack_pages;
	std::vector<uint64_t>    heap_pages;
	uint64_t*                sorted = stack_pages.data();
	if (pages.size() > stack_pages.size()) {
		heap_pages.resize(pages.size());
		sorted = heap_pages.data();
	}
	bool already_sorted = true;
	for (size_t i = 0; i < pages.size(); ++i) {
		sorted[i] = pages[i];
		if (i != 0 && sorted[i] < sorted[i - 1u]) {
			already_sorted = false;
		}
	}
	if (!already_sorted) {
		std::sort(sorted, sorted + pages.size());
	}
	const auto emit_run = [&](uint64_t start, uint64_t end) {
		if (end <= start) {
			return;
		}
		bool targeted = false;
		m_targets.ForEachInRange(start, end - start, [&](uint64_t begin, uint64_t finish) {
			targeted = true;
			note(begin, finish);
		});
		if (!targeted) {
			note(start, end);
		}
	};
	const auto page_end = [](uint64_t page) noexcept {
		return page <= UINT64_MAX - PageSize ? page + PageSize : UINT64_MAX;
	};
	uint64_t run_start = sorted[0];
	uint64_t run_end   = page_end(run_start);
	for (size_t i = 1u; i < pages.size(); ++i) {
		const uint64_t page = sorted[i];
		const uint64_t end  = page_end(page);
		if (page <= run_end) {
			run_end = std::max(run_end, end);
		} else {
			emit_run(run_start, run_end);
			run_start = page;
			run_end   = end;
		}
	}
	emit_run(run_start, run_end);
}

}
