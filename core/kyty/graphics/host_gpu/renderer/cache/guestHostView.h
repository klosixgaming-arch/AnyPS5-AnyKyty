#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GUESTHOSTVIEW_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GUESTHOSTVIEW_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/host_gpu/memoryTelemetry.h"
#include "graphics/host_gpu/rangeSet.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::LibKernel::Memory {
struct PopulatedRunsCursor;
}

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class CommandScheduler;
class StreamBuffer;

[[nodiscard]] bool HostImportAuditEnabled() noexcept;

class GuestHostView {
public:
	static constexpr uint32_t PageBits        = 14;
	static constexpr uint64_t PageSize        = uint64_t {1} << PageBits;
	static constexpr uint32_t ChunkBits       = 30;
	static constexpr uint64_t EntriesPerChunk = uint64_t {1} << (ChunkBits - PageBits);
	static constexpr uint64_t PieceBytes      = uint64_t {64} << 20u;
	static constexpr uint64_t JoinBytes       = uint64_t {1} << 20u;

	struct HoleChecks {
		uint64_t checked      = 0;
		uint64_t kept         = 0;
		uint64_t kept_by_file = 0;
		uint64_t refreshes    = 0;
		uint64_t quiet        = 0;
	};

	struct Stats {
		uint64_t imports  = 0;
		uint64_t bytes    = 0;
		uint64_t refused  = 0;
		uint64_t retired  = 0;
		uint64_t retiring = 0;
		uint64_t waits    = 0;
		uint64_t ordered  = 0;
		uint64_t pending  = 0;
		uint64_t holes    = 0;
	};

	struct TeardownStats {
		uint64_t imports    = 0;
		uint64_t bytes      = 0;
		uint64_t ns         = 0;
		uint64_t longest_ns = 0;
	};

	static constexpr uint64_t RetiredBytesLimit = uint64_t {2} << 30u;
	static constexpr uint64_t HeapMargin        = 4 * PieceBytes;
	static constexpr uint64_t HeapMarginShare         = 8;
	static constexpr uint64_t WindowsCoalesceSlabBytes = uint64_t {4} << 20u;
	static constexpr size_t   TeardownBatch           = 256;
	static constexpr uint64_t TeardownPauseNs         = 1'000'000;

	GuestHostView(GraphicContext& graphics, CommandScheduler& scheduler, StreamBuffer& staging, uint64_t base, uint64_t size);
	~GuestHostView();
	KYTY_CLASS_NO_COPY(GuestHostView);

	[[nodiscard]] bool     Enabled() const noexcept { return m_enabled && !m_closed.load(std::memory_order_acquire); }
	[[nodiscard]] TeardownStats Teardown();
	[[nodiscard]] uint64_t TableAddress() const noexcept;
	[[nodiscard]] uint64_t Lookup(uint64_t vaddr) const;
	[[nodiscard]] Stats    Totals() const;
	[[nodiscard]] bool     Overlaps(uint64_t vaddr, uint64_t size) const;

	void Import(uint64_t vaddr, uint64_t size);
	void Refresh(uint64_t vaddr, uint64_t size);
	void Claim(uint64_t vaddr, uint64_t size);
	void ClaimSpans(std::span<const std::pair<uint64_t, uint64_t>> spans);
	void Publish();
	void Forget(uint64_t vaddr, uint64_t size);
	void Reap();
	void NoteReach() noexcept { m_reached.store(true, std::memory_order_release); }
	void NoteStore(uint64_t tick) noexcept { m_store_tick = tick; }
	[[nodiscard]] uint64_t Generation() const noexcept { return m_generation.load(std::memory_order_acquire); }
	[[nodiscard]] uint64_t GapGeneration() const noexcept { return m_gap_generation.load(std::memory_order_acquire); }
	[[nodiscard]] uint64_t Refused() const noexcept { return m_refused.load(std::memory_order_acquire); }
	[[nodiscard]] bool     HasHoles() const noexcept { return m_has_holes.load(std::memory_order_acquire); }
	[[nodiscard]] bool     HasRefreshableHoles() const noexcept { return m_has_refreshable_holes.load(std::memory_order_acquire); }
	void NoteOrderedCopy(uint64_t bytes) noexcept { m_stats.ordered += bytes; }
	HoleChecks TakeHoleChecks();

	template <typename Func>
	void ForEachSource(uint64_t vaddr, uint64_t size, Func&& func) const {
		auto at = m_imports.upper_bound(vaddr);
		if (at != m_imports.begin() && std::prev(at)->second.guest + std::prev(at)->second.bytes > vaddr) --at;
		for (; at != m_imports.end() && at->first < vaddr + size; ++at) {
			const auto& import = at->second;
			const auto  begin  = std::max(vaddr, import.guest);
			const auto  end    = std::min(vaddr + size, import.guest + import.bytes);
			func(begin, end - begin, import.buffer, import.offset + (begin - import.guest));
		}
	}

	template <typename Func>
	void ForEachGap(uint64_t vaddr, uint64_t size, Func&& func) const {
		if (size == 0) return;
		auto done = vaddr;
		m_covered.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) {
			if (done < begin) func(done, begin);
			done = end;
		});
		if (done < vaddr + size) func(done, vaddr + size);
	}

	template <typename Func>
	void ForEachUnheldGap(uint64_t vaddr, uint64_t size, Func&& func) const {
		std::vector<std::pair<uint64_t, uint64_t>> holes;
		HolesIn(vaddr, size, holes);
		size_t next = 0;
		ForEachGap(vaddr, size, [&](uint64_t from, uint64_t to) {
			auto at = from;
			while (next < holes.size() && holes[next].second <= at) next++;
			for (auto index = next; index < holes.size() && holes[index].first < to; index++) {
				if (at < holes[index].first) func(at, holes[index].first);
				at = std::max(at, holes[index].second);
			}
			if (at < to) func(at, to);
		});
	}

	template <typename Func>
	void ForEachUnheldGapInRanges(const RangeSet& mapped, uint64_t vaddr, uint64_t size, Func&& func) const {
		if (size == 0 || UINT64_MAX - vaddr < size) return;
		std::vector<std::pair<uint64_t, uint64_t>> unheld;
		{
			std::lock_guard lock(m_mutex);
			auto            hole_it = m_holes.end();
			bool            started = false;
			mapped.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) {
				if (begin >= end) return;
				ForEachGap(begin, end - begin, [&](uint64_t from, uint64_t to) {
					if (from >= to) return;
					if (!started || (hole_it != m_holes.end() && hole_it->first > from)) {
						hole_it = m_holes.upper_bound(from);
						if (hole_it != m_holes.begin() && std::prev(hole_it)->second.end > from) --hole_it;
						started = true;
					} else {
						while (hole_it != m_holes.end() && hole_it->second.end <= from) ++hole_it;
					}
					auto at = from;
					for (; hole_it != m_holes.end() && hole_it->first < to; ++hole_it) {
						if (hole_it->second.deferred) continue;
						if (at < hole_it->first) unheld.emplace_back(at, hole_it->first);
						at = std::max(at, hole_it->second.end);
						if (at >= to) break;
					}
					if (at < to) unheld.emplace_back(at, to);
				});
			});
		}
		for (const auto& [from, to]: unheld) func(from, to);
	}

private:
	struct Hole {
		uint64_t end    = 0;
		uint8_t* host   = nullptr;
		uint64_t blocks        = UINT64_MAX;
		uint64_t direct_blocks = UINT64_MAX;
		uint64_t epoch         = UINT64_MAX;
		uint64_t id            = 0;
		bool deferred         = false;
	};

	struct HoleRun {
		uint64_t guest = 0;
		uint64_t end   = 0;
		uint8_t* host  = nullptr;
		bool deferred  = false;
	};

	struct Backing {
		uint64_t owner;
		uint64_t offset;
		bool     populated;
	};

	struct ImportAudit {
		std::atomic<uint64_t> checks {};
		std::atomic<uint64_t> checked_bytes {};
		std::atomic<uint64_t> runs {};
		std::atomic<uint64_t> run_bytes {};
		std::atomic<uint64_t> allocations {};
		std::atomic<uint64_t> allocated_bytes {};
		std::atomic<uint64_t> live_allocations {};
		std::atomic<uint64_t> live_bytes {};
	};

	struct Imported {
		MemoryTelemetry::Allocation charge;
		ImportAudit*     audit   = nullptr;
		vk::Buffer       buffer  = nullptr;
		vk::DeviceMemory memory  = nullptr;
		uint64_t         address = 0;
		uint64_t         offset  = 0;
		uint64_t         guest   = 0;
		uint64_t         bytes   = 0;
		uint8_t*         host    = nullptr;
		void*            alias   = nullptr;
		Backing          backing {};
	};

	struct Hosted {
		Imported allocation;
		uint64_t users = 0;
	};

	struct PendingImport {
		uint64_t guest = 0;
		uint8_t* host  = nullptr;
		uint64_t bytes = 0;
	};

	[[nodiscard]] uint64_t ClampWindowsPiece(const uint8_t* host, uint64_t bytes) const noexcept;
	[[nodiscard]] bool     ImportWindowsSharedSlab(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing,
	                                               Imported& import, ImportAudit* audit);
	void                   ImportWindowsPendingBatch(std::vector<PendingImport>& pending, std::vector<Imported>& arrivals);
	void                   CompactWindowsShareable(std::span<const Imported> added);
	void                   TrackGuestMemoryLocked(const Imported& import);
	void                   UntrackGuestMemoryLocked(const Imported& import);

	void               ImportRun(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
	                             Backing backing = {}, ImportAudit* audit = nullptr);
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	[[nodiscard]] bool ImportWindowsDirect(uint8_t* host, uint64_t guest, uint64_t bytes,
	                                       std::vector<Imported>& made, std::vector<HoleRun>& holes);
#endif
	void               ImportPopulated(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
	                                   std::vector<HoleRun>& holes,
	                                   LibKernel::Memory::PopulatedRunsCursor* cursor_cache = nullptr,
	                                   std::vector<std::pair<uint64_t, uint64_t>>* runs_scratch = nullptr,
	                                   bool skip_share = false);
	void               ReportImportAudit(bool final = false);
	void               UpdateHoleFlagsLocked();
	void               NoteHoleAddedLocked(const Hole& hole) noexcept;
	void               NoteHoleRemovedLocked(const Hole& hole) noexcept;
	void               RecordHoleDeltaLocked(uint64_t guest, const Hole& hole, bool added);
	void               KeepHolesLocked(const std::vector<HoleRun>& holes, uint64_t guest_blocks, uint64_t direct_blocks,
	                                   uint64_t epoch);
	void               DropHolesLocked(uint64_t begin, uint64_t end, bool update_flags = true);
	void               HolesIn(uint64_t vaddr, uint64_t size, std::vector<std::pair<uint64_t, uint64_t>>& holes) const;
	[[nodiscard]] bool ImportPiece(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing, Imported& import, ImportAudit* audit);
	[[nodiscard]] bool FitsHeap(uint32_t type, uint64_t bytes);
	[[nodiscard]] bool UsingSharedHostImports() const noexcept;
	[[nodiscard]] uint64_t ShareLocked(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import,
	                                   bool require_full = false);
	[[nodiscard]] uint64_t Share(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import);
	[[nodiscard]] bool ImportSharedSlab(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing, Imported& import,
	                                    ImportAudit* audit);
	void               Seal(const Imported& import);
	[[nodiscard]] bool Unshare(Imported& import);
	[[nodiscard]] bool ReleaseOwnership(Imported& import);
	void               DestroyResources(Imported& import);
	void               Destroy(Imported& import);
	void               WriteEntries(const Imported& import, bool present);
	void               WriteZeroRange(uint64_t begin, uint64_t end);
	void               WriteEntriesBatch(std::span<const Imported> batch);
	void               PublishArrivals();
	[[nodiscard]] Buffer& Chunk(uint64_t index);
	void               Retire(Imported& import, uint64_t tick, std::vector<Imported>* pending_destroy = nullptr);
	void               EnqueueDestroy(std::span<Imported> imports, uint64_t bytes);
	void               StopReaper();
	void               DrainReaper();
	void               ReaperLoop();
	bool               WaitTick(uint64_t tick);
	void               TrimRetired();
	void               Refuse(uint64_t guest, uint64_t bytes, const char* why);

	GraphicContext&                      m_graphics;
	CommandScheduler&                    m_scheduler;
	StreamBuffer&                        m_staging;
	uint64_t                             m_base       = 0;
	uint64_t                             m_size       = 0;
	uint64_t                             m_alignment  = 0;
#ifdef __linux__
	int                                  m_dma_buf_exporter = -1;
#endif
	std::unique_ptr<Buffer>              m_root;
	bool                                 m_host_pointer_import = false;
	bool                                 m_enabled    = false;
	std::vector<std::unique_ptr<Buffer>> m_chunks;
	std::map<uint64_t, Imported>         m_imports;
	RangeSet                             m_covered;
	std::vector<uint64_t>                m_words;
	std::atomic<uint64_t>                m_generation {0};
	std::atomic<uint64_t>                m_gap_generation {0};
	std::atomic<bool>                    m_reached {false};
	uint64_t                             m_store_tick = 0;
	Stats                                m_stats;

	mutable std::mutex    m_publish_mutex;
	mutable std::mutex    m_mutex;
	std::vector<Imported> m_arrivals;
	std::vector<PendingImport> m_pending_imports;
	RangeSet              m_arrival_ranges;
	RangeSet              m_publishing_ranges;
	std::unordered_map<VkDeviceMemory, std::vector<uint64_t>> m_memory_guests;
	std::deque<std::pair<uint64_t, Imported>> m_retired;
	uint64_t              m_retired_bytes = 0;
	std::atomic<uint64_t> m_retiring {0};
	std::map<uint64_t, Hole> m_holes;
	size_t                m_deferred_hole_count = 0;
	size_t                m_host_hole_count     = 0;
	std::atomic<bool>     m_has_holes {false};
	std::atomic<bool>     m_has_refreshable_holes {false};
	std::atomic<bool>     m_arrived {false};
	std::atomic<bool>     m_publishing {false};
	std::atomic<bool>     m_closed {false};
	std::atomic<uint64_t> m_refused {0};
	std::mutex            m_destroy_mutex;
	std::condition_variable m_destroy_cv;
	std::condition_variable m_destroy_done_cv;
	std::vector<Imported> m_destroy_queue;
	std::atomic<uint64_t> m_destroy_pending_bytes {0};
	bool                  m_reaper_busy = false;
	bool                  m_reaper_stop = false;
	std::thread           m_reaper;
	HoleChecks            m_hole_checks;
	uint64_t              m_holes_version = 0;
	uint64_t              m_next_hole_id  = 1;
	struct QuietRefresh {
		uint64_t begin   = 0;
		uint64_t end     = 0;
		uint64_t guest   = UINT64_MAX;
		uint64_t direct  = UINT64_MAX;
		uint64_t epoch   = UINT64_MAX;
		uint64_t version = UINT64_MAX;
	};
	QuietRefresh          m_quiet;
	struct CachedHole {
		uint64_t guest         = 0;
		uint64_t end           = 0;
		uint8_t* host          = nullptr;
		uint64_t blocks        = UINT64_MAX;
		uint64_t direct_blocks = UINT64_MAX;
		uint64_t epoch         = UINT64_MAX;
		uint64_t id            = 0;
		bool     in_guest      = false;
		bool     in_direct     = false;
		bool     skip_share    = false;
		bool     share_known   = false;
	};
	struct HoleDelta {
		uint64_t guest         = 0;
		uint64_t end           = 0;
		uint8_t* host          = nullptr;
		uint64_t blocks        = UINT64_MAX;
		uint64_t direct_blocks = UINT64_MAX;
		uint64_t epoch         = UINT64_MAX;
		uint64_t id            = 0;
		bool     added         = false;
	};
	static constexpr std::size_t               MaxCachedHoleDeltas        = 256;
	std::vector<HoleDelta>                     m_cached_hole_deltas;
	bool                                       m_cached_hole_deltas_overflow = false;
	bool                                       m_has_deferred_holes          = false;
	std::mutex                                 m_refresh_mutex;
	std::vector<CachedHole>                    m_cached_holes;
	std::vector<CachedHole>                    m_cached_holes_prev;
	std::vector<HoleDelta>                     m_refresh_hole_deltas;
	uint64_t                                   m_cached_holes_version     = UINT64_MAX;
	uint64_t                                   m_cached_shareable_version = UINT64_MAX;
	uint64_t                                   m_cached_max_hole_bytes    = 0;
	uint64_t                                   m_cached_begin             = 0;
	uint64_t                                   m_cached_end               = 0;
	const uint8_t*                             m_cached_view              = nullptr;
	uint64_t                                   m_cached_guest_bytes       = 0;
	uint64_t                                   m_cached_view_bytes        = 0;
	bool                                       m_cached_has_non_file      = false;
	std::vector<std::size_t>                   m_refresh_stale_idx;
	std::vector<std::pair<uint64_t, uint64_t>> m_refresh_deferred;
	std::vector<std::pair<uint64_t, uint64_t>> m_refresh_runs;
	std::vector<Imported>                      m_refresh_made;
	std::vector<HoleRun>                       m_refresh_holes;
	std::vector<std::pair<uint64_t, uint64_t>> m_refresh_written;
	std::vector<std::size_t>                   m_refresh_unchanged_idx;
	bool                  m_refusal_logged = false;
	uint64_t              m_heap_budget_cap = UINT64_MAX;
	std::atomic<bool>     m_heap_full_logged {false};
	ImportAudit   m_fallback_import_audit;
	ImportAudit   m_populated_import_audit;
	ImportAudit   m_unchecked_import_audit;
	std::atomic<int64_t>   m_next_import_audit_ms {};
	struct HeapBudget {
		uint64_t headroom   = 0;
		int64_t  checked_ms = INT64_MIN;
	};
	std::mutex                            m_heap_mutex;
	std::array<HeapBudget, VK_MAX_MEMORY_HEAPS> m_heap_budgets {};
	struct ShareEntry {
		VkDeviceMemory memory = {};
		const uint8_t* end    = nullptr;
	};
	struct ShareDirty {
		uint64_t       version = 0;
		const uint8_t* begin   = nullptr;
		const uint8_t* end     = nullptr;
	};
	std::mutex                            m_hosted_mutex;
	std::atomic<uint64_t>                 m_shareable_version {0};
	std::map<VkDeviceMemory, Hosted>      m_hosted;
	std::multimap<const uint8_t*, const uint8_t*> m_hosted_by_host;
	std::map<const uint8_t*, ShareEntry>  m_shareable;
	std::vector<ShareDirty>               m_shareable_dirty;
	std::vector<std::pair<const uint8_t*, const uint8_t*>> m_refresh_share_dirty;
	void NoteShareableChangeLocked(const uint8_t* begin, const uint8_t* end);
	void TrackHostedHostLocked(const Imported& import);
	void UntrackHostedHostLocked(const Imported& import);
};

}

#endif
