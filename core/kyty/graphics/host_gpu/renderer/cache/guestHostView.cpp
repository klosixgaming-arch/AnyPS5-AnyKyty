#include "graphics/host_gpu/renderer/cache/guestHostView.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "kernel/memory.h"
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#endif

#include <fmt/format.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <thread>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr auto ImportHandle = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
constexpr auto ImportUsage  = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eStorageBuffer |
                             vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto TableUsage   = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;

#ifdef __linux__
constexpr auto DmaBufHandle = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT;

struct ExportedDmaBuf {
	int fd;
	~ExportedDmaBuf() {
		if (fd >= 0) ::close(fd);
	}
};
#endif

uint32_t PickType(const vk::PhysicalDeviceMemoryProperties& memory, uint32_t bits) {
	constexpr auto wanted = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
		if ((bits & (1u << type)) != 0 && (memory.memoryTypes[type].propertyFlags & wanted) == wanted) return type;
	}
	return UINT32_MAX;
}

uint64_t HeapBudgetCap() {
	const char* value = std::getenv("KYTY_HOST_IMPORT_BUDGET_MB");
	if (value == nullptr || value[0] == '\0') return UINT64_MAX;
	const std::string_view text(value);
	uint64_t               mib = 0;
	const auto [end, error]    = std::from_chars(text.data(), text.data() + text.size(), mib, 10);
	if (error != std::errc() || end != text.data() + text.size() || mib == 0 || mib > (UINT64_MAX >> 20u)) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] KYTY_HOST_IMPORT_BUDGET_MB: '{}' is not a positive number of MiB; the driver budget applies\n", value));
		return UINT64_MAX;
	}
	return mib << 20u;
}

bool WindowsViewImports() noexcept {
#ifdef _WIN32
#ifndef ANYPS5_KYTY_DLL
	if (LibKernel::Memory::WindowsSparseDirectShadowEnabled()) return false;
#endif
	return true;
#else
	return false;
#endif
}

#ifdef _WIN32
bool WindowsPageReadable(const MEMORY_BASIC_INFORMATION& memory) noexcept {
	constexpr DWORD Readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
	                           PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
	return memory.State == MEM_COMMIT && (memory.Protect & PAGE_GUARD) == 0 && (memory.Protect & Readable) != 0;
}

uint64_t WindowsCommittedPrefix(const uint8_t* host, uint64_t bytes) noexcept {
	if (host == nullptr || bytes == 0) return 0;
	MEMORY_BASIC_INFORMATION first {};
	if (VirtualQuery(host, &first, sizeof(first)) != sizeof(first) || !WindowsPageReadable(first)) return 0;
	void* const alloc_base = first.AllocationBase;
	auto        cursor     = reinterpret_cast<uintptr_t>(first.BaseAddress) + first.RegionSize;
	const auto  start      = reinterpret_cast<uintptr_t>(host);
	const auto  limit      = start + bytes;
	while (cursor < limit) {
		MEMORY_BASIC_INFORMATION next {};
		if (VirtualQuery(reinterpret_cast<const void*>(cursor), &next, sizeof(next)) != sizeof(next) ||
		    next.AllocationBase != alloc_base || !WindowsPageReadable(next)) {
			break;
		}
		const auto region_end = reinterpret_cast<uintptr_t>(next.BaseAddress) + next.RegionSize;
		if (region_end <= cursor) break;
		cursor = region_end;
	}
	return std::min<uint64_t>(bytes, cursor > start ? static_cast<uint64_t>(cursor - start) : 0u);
}

bool WindowsCommittedRange(const uint8_t* host, uintptr_t win_begin, uintptr_t win_end, uint64_t step,
                           uintptr_t& out_begin, uintptr_t& out_end) noexcept {
	if (host == nullptr || win_begin >= win_end || step == 0) return false;
	MEMORY_BASIC_INFORMATION cur {};
	if (VirtualQuery(host, &cur, sizeof(cur)) != sizeof(cur) || !WindowsPageReadable(cur)) return false;
	void* const alloc_base = cur.AllocationBase;
	auto        run_begin  = std::max(win_begin, reinterpret_cast<uintptr_t>(cur.BaseAddress));
	auto        run_end    = std::min(win_end, reinterpret_cast<uintptr_t>(cur.BaseAddress) + cur.RegionSize);
	while (run_end < win_end) {
		MEMORY_BASIC_INFORMATION next {};
		if (VirtualQuery(reinterpret_cast<const void*>(run_end), &next, sizeof(next)) != sizeof(next) ||
		    next.AllocationBase != alloc_base || !WindowsPageReadable(next)) {
			break;
		}
		const auto next_end = reinterpret_cast<uintptr_t>(next.BaseAddress) + next.RegionSize;
		if (next_end <= run_end) break;
		run_end = std::min(win_end, next_end);
	}
	while (run_begin > win_begin) {
		const auto probe = run_begin > GuestHostView::PageSize ? run_begin - GuestHostView::PageSize : 0u;
		if (probe < win_begin) break;
		MEMORY_BASIC_INFORMATION prev {};
		if (VirtualQuery(reinterpret_cast<const void*>(probe), &prev, sizeof(prev)) != sizeof(prev) ||
		    prev.AllocationBase != alloc_base || !WindowsPageReadable(prev)) {
			break;
		}
		const auto prev_begin = reinterpret_cast<uintptr_t>(prev.BaseAddress);
		if (prev_begin >= run_begin) break;
		run_begin = std::max(win_begin, prev_begin);
	}
	out_begin = Common::AlignUp(run_begin, step);
	out_end   = Common::AlignDown(run_end, step);
	return out_begin < out_end;
}
#endif

}

bool HostImportAuditEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_HOST_IMPORT_AUDIT");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

GuestHostView::GuestHostView(GraphicContext& graphics, CommandScheduler& scheduler, StreamBuffer& staging, uint64_t base,
                             uint64_t size)
    : m_graphics(graphics), m_scheduler(scheduler), m_staging(staging), m_base(base), m_size(size),
      m_alignment(graphics.host_pointer_alignment), m_heap_budget_cap(HeapBudgetCap()) {
	if (size == 0) return;
	m_chunks.resize((size + (uint64_t {1} << ChunkBits) - 1) >> ChunkBits);
	m_root = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, TableUsage,
	                                  m_chunks.size() * sizeof(uint64_t), MemoryTelemetry::Kind::Buffer,
	                                  graphics.IsLowVramDiscreteGpu());
	m_root->Fill(0, m_root->Size(), 0);
	const char* missing = nullptr;
	if (!graphics.external_memory_host_enabled) {
		missing = "the device has no VK_EXT_external_memory_host";
	} else if (m_alignment == 0 || !std::has_single_bit(m_alignment)) {
		missing = "minImportedHostPointerAlignment is not a power of two";
	} else {
		const vk::PhysicalDeviceExternalBufferInfo info {.usage = ImportUsage, .handleType = ImportHandle};
		vk::ExternalBufferProperties               properties {};
		graphics.physical_device.getExternalBufferProperties(&info, &properties);
		const auto features = properties.externalMemoryProperties.externalMemoryFeatures;
		if (!(features & vk::ExternalMemoryFeatureFlagBits::eImportable)) {
			missing = "the device cannot import host memory for a buffer read by device address";
		} else if (features & vk::ExternalMemoryFeatureFlagBits::eDedicatedOnly) {
			missing = "the device only takes such a buffer as a dedicated allocation, which a host pointer cannot be";
		}
	}
	m_host_pointer_import = missing == nullptr;
	m_enabled = m_host_pointer_import;
#ifdef __linux__
	if (graphics.external_memory_dma_buf_enabled) {
		const vk::PhysicalDeviceExternalBufferInfo info {.usage = ImportUsage, .handleType = DmaBufHandle};
		vk::ExternalBufferProperties               properties {};
		graphics.physical_device.getExternalBufferProperties(&info, &properties);
		const auto features = properties.externalMemoryProperties.externalMemoryFeatures;
		const auto page_size = ::sysconf(_SC_PAGESIZE);
		if (page_size > 0 && std::has_single_bit(static_cast<uint64_t>(page_size)) &&
		    (features & vk::ExternalMemoryFeatureFlagBits::eImportable) && !(features & vk::ExternalMemoryFeatureFlagBits::eDedicatedOnly)) {
			m_dma_buf_exporter = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
		}
		if (m_dma_buf_exporter >= 0) {
			m_alignment = std::max(m_host_pointer_import ? m_alignment : PageSize, static_cast<uint64_t>(page_size));
			m_enabled = true;
			::Log::WriteToConsoleAndLog("[kyty-host-view] DMA-BUF imports enabled for populated guest backing\n");
		}
	}
#endif
	if (!m_enabled) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] guest memory is not imported: {}; a dispatch whose reach is not known binds all mapped "
		    "guest memory in the mirror first\n",
		    missing));
	}
}

GuestHostView::~GuestHostView() {
	StopReaper();
	for (auto& [guest, import]: m_imports) Destroy(import);
	for (auto& import: m_arrivals) Destroy(import);
	for (auto& [tick, import]: m_retired) Destroy(import);
	if (HostImportAuditEnabled() && m_enabled) ReportImportAudit(true);
#ifdef __linux__
	if (m_dma_buf_exporter >= 0) ::close(m_dma_buf_exporter);
#endif
}

GuestHostView::TeardownStats GuestHostView::Teardown() {
	TeardownStats         stats;
	std::vector<Imported> doomed;
	{
		std::lock_guard publish_lock(m_publish_mutex);
		std::lock_guard lock(m_mutex);
		if (m_closed.exchange(true, std::memory_order_acq_rel)) return stats;
		doomed = std::move(m_arrivals);
		m_arrivals.clear();
		m_pending_imports.clear();
		m_arrival_ranges.Clear();
		m_publishing_ranges.Clear();
		m_memory_guests.clear();
		m_arrived.store(false, std::memory_order_release);
		m_publishing.store(false, std::memory_order_release);
		m_holes.clear();
		m_deferred_hole_count = 0;
		m_host_hole_count     = 0;
		m_has_holes.store(false, std::memory_order_release);
		m_has_refreshable_holes.store(false, std::memory_order_release);
		doomed.reserve(doomed.size() + m_imports.size());
		for (auto& [guest, import]: m_imports) doomed.push_back(import);
		m_imports.clear();
		m_covered.Clear();
		m_gap_generation.fetch_add(1, std::memory_order_release);
		for (auto& [tick, import]: m_retired) doomed.push_back(import);
		m_retired.clear();
		m_retired_bytes = 0;
		m_retiring.store(0, std::memory_order_relaxed);
		m_stats.bytes = 0;
	}
	StopReaper();
	const auto start = std::chrono::steady_clock::now();
	for (size_t index = 0; index < doomed.size(); index++) {
		if (index != 0 && index % TeardownBatch == 0) std::this_thread::sleep_for(std::chrono::nanoseconds(TeardownPauseNs));
		stats.bytes += doomed[index].bytes;
		const auto one = std::chrono::steady_clock::now();
		Destroy(doomed[index]);
		stats.longest_ns = std::max<uint64_t>(
		    stats.longest_ns, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - one).count());
	}
	stats.imports  = doomed.size();
	stats.ns       = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
	return stats;
}

uint64_t GuestHostView::TableAddress() const noexcept {
	return m_root != nullptr ? m_root->BufferDeviceAddress() : 0;
}

uint64_t GuestHostView::Lookup(uint64_t vaddr) const {
	const auto at = m_imports.upper_bound(vaddr);
	if (at == m_imports.begin()) return 0;
	const auto& import = std::prev(at)->second;
	return vaddr - import.guest < import.bytes ? import.address + (vaddr - import.guest) : 0;
}

GuestHostView::HoleChecks GuestHostView::TakeHoleChecks() {
	std::lock_guard lock(m_mutex);
	const auto      taken = m_hole_checks;
	m_hole_checks         = {};
	return taken;
}

GuestHostView::Stats GuestHostView::Totals() const {
	std::lock_guard lock(m_mutex);
	auto stats     = m_stats;
	stats.imports  = m_imports.size();
	stats.refused  = m_refused.load(std::memory_order_acquire);
	stats.retiring = m_retired.size();
	stats.holes    = m_holes.size();
	for (const auto& [guest, hole]: m_holes) stats.pending += hole.end - guest;
	return stats;
}

bool GuestHostView::Overlaps(uint64_t vaddr, uint64_t size) const {
	if (!Enabled() || size == 0) return false;
	std::lock_guard lock(m_mutex);
	const auto      within = [&](const Imported& import) { return import.guest < vaddr + size && vaddr < import.guest + import.bytes; };
	auto            at     = m_imports.upper_bound(vaddr);
	if (at != m_imports.begin() && within(std::prev(at)->second)) return true;
	if (at != m_imports.end() && within(at->second)) return true;
	auto hole = m_holes.upper_bound(vaddr);
	if (hole != m_holes.begin() && std::prev(hole)->second.end > vaddr) return true;
	if (hole != m_holes.end() && hole->first < vaddr + size) return true;
	const auto      clamped = std::min(size, UINT64_MAX - vaddr);
	return m_arrival_ranges.Intersects(vaddr, clamped) || m_publishing_ranges.Intersects(vaddr, clamped);
}

void GuestHostView::HolesIn(uint64_t vaddr, uint64_t size, std::vector<std::pair<uint64_t, uint64_t>>& holes) const {
	holes.clear();
	if (size == 0 || UINT64_MAX - vaddr < size || !HasHoles()) return;
	const auto      end  = vaddr + size;
	std::lock_guard lock(m_mutex);
	auto            at   = m_holes.upper_bound(vaddr);
	if (at != m_holes.begin() && std::prev(at)->second.end > vaddr) --at;
	for (; at != m_holes.end() && at->first < end; ++at) {
		if (at->second.deferred) continue;
		holes.emplace_back(std::max(vaddr, at->first), std::min(end, at->second.end));
	}
}

void GuestHostView::NoteHoleAddedLocked(const Hole& hole) noexcept {
	if (hole.deferred) m_deferred_hole_count++;
	if (hole.host != nullptr) m_host_hole_count++;
}

void GuestHostView::NoteHoleRemovedLocked(const Hole& hole) noexcept {
	if (hole.deferred && m_deferred_hole_count > 0) m_deferred_hole_count--;
	if (hole.host != nullptr && m_host_hole_count > 0) m_host_hole_count--;
}

void GuestHostView::UpdateHoleFlagsLocked() {
	m_has_holes.store(!m_holes.empty(), std::memory_order_release);
	m_has_deferred_holes = m_deferred_hole_count != 0;
	m_has_refreshable_holes.store(m_deferred_hole_count != 0 || m_host_hole_count != 0, std::memory_order_release);
}

void GuestHostView::RecordHoleDeltaLocked(uint64_t guest, const Hole& hole, bool added) {
	if (hole.host == nullptr || hole.deferred || m_cached_hole_deltas_overflow) return;
	if (m_cached_hole_deltas.size() >= MaxCachedHoleDeltas) {
		m_cached_hole_deltas.clear();
		m_cached_hole_deltas_overflow = true;
		return;
	}
	m_cached_hole_deltas.push_back({.guest         = guest,
	                                .end           = hole.end,
	                                .host          = hole.host,
	                                .blocks        = hole.blocks,
	                                .direct_blocks = hole.direct_blocks,
	                                .epoch         = hole.epoch,
	                                .id            = hole.id,
	                                .added         = added});
}

void GuestHostView::KeepHolesLocked(const std::vector<HoleRun>& holes, uint64_t guest_blocks, uint64_t direct_blocks,
                                    uint64_t epoch) {
	const auto stamp = [](Hole& into, const Hole& other) {
		if (into.blocks != other.blocks || into.direct_blocks != other.direct_blocks || into.epoch != other.epoch) {
			into.blocks        = UINT64_MAX;
			into.direct_blocks = UINT64_MAX;
			into.epoch         = UINT64_MAX;
		}
	};
	for (const auto& run: holes) {
		if (run.guest >= run.end) continue;
		auto guest = run.guest;
		Hole hole {.end = run.end, .host = run.host, .blocks = guest_blocks, .direct_blocks = direct_blocks, .epoch = epoch,
		           .id = m_next_hole_id++, .deferred = run.deferred};
		auto next  = m_holes.lower_bound(guest);
		if (next != m_holes.end() && next->first == guest) {
			RecordHoleDeltaLocked(next->first, next->second, false);
			NoteHoleRemovedLocked(next->second);
			next = m_holes.erase(next);
		}
		if (next != m_holes.begin()) {
			const auto before = std::prev(next);
			const bool same_backing = before->second.host == nullptr
			                              ? hole.host == nullptr
			                              : hole.host != nullptr && before->second.host + (guest - before->first) == hole.host;
			if (before->second.end == guest && same_backing && before->second.deferred == hole.deferred) {
				stamp(hole, before->second);
				hole.host = before->second.host;
				guest     = before->first;
				RecordHoleDeltaLocked(before->first, before->second, false);
				NoteHoleRemovedLocked(before->second);
				m_holes.erase(before);
			}
		}
		if (next != m_holes.end()) {
			const bool same_backing = hole.host == nullptr
			                              ? next->second.host == nullptr
			                              : next->second.host != nullptr && hole.host + (hole.end - guest) == next->second.host;
			if (next->first == hole.end && same_backing && next->second.deferred == hole.deferred) {
				stamp(hole, next->second);
				hole.end = next->second.end;
				RecordHoleDeltaLocked(next->first, next->second, false);
				NoteHoleRemovedLocked(next->second);
				m_holes.erase(next);
			}
		}
		RecordHoleDeltaLocked(guest, hole, true);
		NoteHoleAddedLocked(hole);
		m_holes.emplace(guest, hole);
	}
	UpdateHoleFlagsLocked();
	if (!holes.empty()) {
		m_holes_version++;
		m_generation.fetch_add(1, std::memory_order_release);
	}
}

void GuestHostView::DropHolesLocked(uint64_t begin, uint64_t end, bool update_flags) {
	if (m_holes.empty()) return;
	auto at = m_holes.upper_bound(begin);
	if (at != m_holes.begin() && std::prev(at)->second.end > begin) --at;
	const bool changed = at != m_holes.end() && at->first < end;
	if (!changed) return;
	std::vector<std::pair<uint64_t, Hole>> kept;
	while (at != m_holes.end() && at->first < end) {
		const auto guest = at->first;
		const auto hole  = at->second;
		if (guest < begin) {
			kept.emplace_back(guest, Hole {.end           = begin,
			                                .host          = hole.host,
			                                .blocks        = hole.blocks,
			                                .direct_blocks = hole.direct_blocks,
			                                .epoch         = hole.epoch,
			                                .id            = m_next_hole_id++,
			                                .deferred      = hole.deferred});
		}
		if (hole.end > end) {
			kept.emplace_back(end, Hole {.end           = hole.end,
			                              .host          = hole.host != nullptr ? hole.host + (end - guest) : nullptr,
			                              .blocks        = hole.blocks,
			                              .direct_blocks = hole.direct_blocks,
			                              .epoch         = hole.epoch,
			                              .id            = m_next_hole_id++,
			                              .deferred      = hole.deferred});
		}
		RecordHoleDeltaLocked(guest, hole, false);
		NoteHoleRemovedLocked(hole);
		at = m_holes.erase(at);
	}
	for (const auto& [guest, hole]: kept) {
		RecordHoleDeltaLocked(guest, hole, true);
		NoteHoleAddedLocked(hole);
		m_holes.emplace(guest, hole);
	}
	if (update_flags) UpdateHoleFlagsLocked();
	m_holes_version++;
	m_generation.fetch_add(1, std::memory_order_release);
}

void GuestHostView::Refuse(uint64_t guest, uint64_t bytes, const char* why) {
	m_refused.fetch_add(1, std::memory_order_release);
	m_gap_generation.fetch_add(1, std::memory_order_release);
	std::lock_guard lock(m_mutex);
	if (m_refusal_logged) return;
	m_refusal_logged = true;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-host-view] guest memory 0x{:x} + 0x{:x} is not imported: {}; a dispatch whose reach is not known binds it "
	    "in the mirror first\n",
	    guest, bytes, why));
}

bool GuestHostView::UsingSharedHostImports() const noexcept {
	if (WindowsViewImports()) return true;
#ifdef __linux__
	return m_dma_buf_exporter < 0 && m_host_pointer_import;
#else
	return false;
#endif
}

void GuestHostView::NoteShareableChangeLocked(const uint8_t* begin, const uint8_t* end) {
	const auto version = m_shareable_version.fetch_add(1, std::memory_order_release) + 1;
	constexpr std::size_t MaxDirty = 256;
	if (m_shareable_dirty.size() >= MaxDirty) {
		m_shareable_dirty.erase(m_shareable_dirty.begin(),
		                        m_shareable_dirty.begin() + static_cast<std::ptrdiff_t>(m_shareable_dirty.size() - MaxDirty + 1));
	}
	m_shareable_dirty.push_back({.version = version, .begin = begin, .end = end});
}

uint64_t GuestHostView::ShareLocked(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import,
                                    bool require_full) {
	const auto next = m_shareable.upper_bound(host);
	if (next != m_shareable.begin()) {
		auto&       hosted     = m_hosted.at(std::prev(next)->second.memory);
		const auto& allocation = hosted.allocation;
		if (host < allocation.host + allocation.bytes) {
			const auto offset = static_cast<uint64_t>(host - allocation.host);
			const auto shared = std::min(bytes, allocation.bytes - offset);
			if (require_full && shared < bytes) return 0;
			import.buffer  = allocation.buffer;
			import.memory  = allocation.memory;
			import.address = allocation.address + offset;
			import.offset  = offset;
			import.guest   = guest;
			import.host    = host;
			import.bytes   = shared;
			hosted.users++;
			return import.bytes;
		}
	}
	return next == m_shareable.end() ? bytes : std::min(bytes, static_cast<uint64_t>(next->first - host));
}

uint64_t GuestHostView::Share(uint8_t* host, uint64_t guest, uint64_t bytes, Imported& import) {
	std::lock_guard lock(m_hosted_mutex);
	return ShareLocked(host, guest, bytes, import);
}

void GuestHostView::Seal(const Imported& import) {
	if (!import.memory) return;
	std::lock_guard lock(m_hosted_mutex);
	const auto      found = m_hosted.find(static_cast<VkDeviceMemory>(import.memory));
	if (found == m_hosted.end()) return;
	const auto at = m_shareable.find(found->second.allocation.host);
	if (at != m_shareable.end() && at->second.memory == found->first) {
		const auto* begin = at->first;
		const auto* end   = at->second.end;
		m_shareable.erase(at);
		NoteShareableChangeLocked(begin, end);
	}
}

bool GuestHostView::Unshare(Imported& import) {
	if (!import.memory) return true;
	Seal(import);
	std::lock_guard lock(m_hosted_mutex);
	const auto      found = m_hosted.find(static_cast<VkDeviceMemory>(import.memory));
	if (found == m_hosted.end()) return true;
	if (--found->second.users != 0) return false;
	const auto at = m_shareable.find(found->second.allocation.host);
	if (at != m_shareable.end() && at->second.memory == found->first) {
		const auto* begin = at->first;
		const auto* end   = at->second.end;
		m_shareable.erase(at);
		NoteShareableChangeLocked(begin, end);
	}
	import = found->second.allocation;
	UntrackHostedHostLocked(import);
	m_hosted.erase(found);
	return true;
}

void GuestHostView::TrackHostedHostLocked(const Imported& import) {
	if (import.host == nullptr || import.bytes == 0) return;
	m_hosted_by_host.emplace(import.host, import.host + import.bytes);
}

void GuestHostView::UntrackHostedHostLocked(const Imported& import) {
	if (import.host == nullptr || import.bytes == 0) return;
	const auto* end = import.host + import.bytes;
	const auto  rng = m_hosted_by_host.equal_range(import.host);
	for (auto it = rng.first; it != rng.second; ++it) {
		if (it->second == end) {
			m_hosted_by_host.erase(it);
			return;
		}
	}
}

bool GuestHostView::ReleaseOwnership(Imported& import) {
	if (!Unshare(import)) {
		import = {};
		return false;
	}
	if (import.memory) {
		import.charge.Release();
		MemoryTelemetry::imported.fetch_sub(import.bytes, std::memory_order_relaxed);
		if (import.audit != nullptr) {
			import.audit->live_allocations.fetch_sub(1, std::memory_order_relaxed);
			import.audit->live_bytes.fetch_sub(import.bytes, std::memory_order_relaxed);
			ReportImportAudit();
		}
	}
	if (!import.buffer && !import.memory && import.alias == nullptr) {
		import = {};
		return false;
	}
	return true;
}

void GuestHostView::DestroyResources(Imported& import) {
	if (import.buffer) m_graphics.device.destroyBuffer(import.buffer);
	if (import.memory) m_graphics.device.freeMemory(import.memory);
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (import.alias != nullptr) (void)ReleaseWindowsSparseDirectBackingAlias_nid_no_patch(import.alias);
#endif
	import = {};
}

void GuestHostView::Destroy(Imported& import) {
	if (ReleaseOwnership(import)) DestroyResources(import);
}

bool GuestHostView::ImportPiece(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing, Imported& import, ImportAudit* audit) {
	const auto pointer = reinterpret_cast<uintptr_t>(host);
	auto       first   = pointer;
	auto       last    = pointer + bytes;
	if (m_alignment > PageSize) {
		first = Common::AlignUp(first, m_alignment);
		last  = Common::AlignDown(last, m_alignment);
	}
	if (first >= last || first % m_alignment != 0 || (last - first) % m_alignment != 0 || (first - pointer) % PageSize != 0 ||
	    (last - first) % PageSize != 0 || guest % PageSize != 0) {
		Refuse(guest, bytes, "its host pages do not meet the import alignment");
		return false;
	}
	host += first - pointer;
	guest += first - pointer;
	bytes = last - first;
	if (backing.owner != 0) backing.offset += first - pointer;
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (backing.owner != 0 && !AcquireWindowsSparseDirectBackingAlias_nid_no_patch(host, bytes, backing.offset, backing.owner,
	                                                                             m_alignment, &import.alias)) {
		Refuse(guest, bytes, "the sparse direct backing could not be retained");
		return false;
	}
#endif
	void* const memory_host = import.alias != nullptr ? import.alias : host;
	const auto device = m_graphics.device;
	const vk::ImportMemoryHostPointerInfoEXT imported {.handleType = ImportHandle, .pHostPointer = memory_host};
	const void* import_info = &imported;
	uint32_t memory_type_bits = 0;
	auto handle = ImportHandle;
#ifdef __linux__
	ExportedDmaBuf dma_buf {backing.populated ? LibKernel::Memory::ExportBackingDmaBuf(m_dma_buf_exporter, host, bytes) : -1};
	const vk::ImportMemoryFdInfoKHR dma_import {.handleType = DmaBufHandle, .fd = dma_buf.fd};
	if (dma_buf.fd >= 0) {
		vk::MemoryFdPropertiesKHR properties {};
		if (device.getMemoryFdPropertiesKHR(DmaBufHandle, dma_buf.fd, &properties) == vk::Result::eSuccess) {
			handle = DmaBufHandle;
			import_info = &dma_import;
			memory_type_bits = properties.memoryTypeBits;
		}
	}
#endif
	if (handle == ImportHandle) {
		if (!m_host_pointer_import) {
			Refuse(guest, bytes, "its backing could not be exported as DMA-BUF");
			return false;
		}
		vk::MemoryHostPointerPropertiesEXT properties {};
		if (device.getMemoryHostPointerPropertiesEXT(ImportHandle, memory_host, &properties) != vk::Result::eSuccess) {
			Destroy(import);
			Refuse(guest, bytes, "the driver gives no memory type for its host pages");
			return false;
		}
		memory_type_bits = properties.memoryTypeBits;
	}
	const vk::ExternalMemoryBufferCreateInfo external {.handleTypes = handle};
	const vk::BufferCreateInfo               info {.pNext = &external, .size = bytes, .usage = ImportUsage};
	if (device.createBuffer(&info, nullptr, &import.buffer) != vk::Result::eSuccess) {
		Destroy(import);
		Refuse(guest, bytes, "the driver refused the buffer");
		return false;
	}
	vk::MemoryRequirements requirements {};
	device.getBufferMemoryRequirements(import.buffer, &requirements);
	const auto type = PickType(m_graphics.physical_device_memory_properties, requirements.memoryTypeBits & memory_type_bits);
	if (type == UINT32_MAX || requirements.size > bytes) {
		Destroy(import);
		Refuse(guest, bytes,
		       type == UINT32_MAX ? "no memory type the host can see takes both the buffer and its host pages"
		                          : "the buffer does not fit the size of its host pages");
		return false;
	}
	if (!FitsHeap(type, bytes)) {
		Destroy(import);
		Refuse(guest, bytes, "it would pass the budget of its memory heap");
		return false;
	}
	const vk::MemoryAllocateFlagsInfo flags {.pNext = import_info, .flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
	const vk::MemoryAllocateInfo allocate {.pNext = &flags, .allocationSize = bytes, .memoryTypeIndex = type};
	const auto allocated = device.allocateMemory(&allocate, nullptr, &import.memory);
	if (allocated == vk::Result::eSuccess) {
#ifdef __linux__
		if (handle == DmaBufHandle) dma_buf.fd = -1;
#endif
		import.bytes = bytes;
		import.charge.Add(MemoryTelemetry::Kind::Other, m_graphics.IsLocalMemoryType(type), bytes);
		MemoryTelemetry::imported.fetch_add(bytes, std::memory_order_relaxed);
		if (audit != nullptr) {
			import.audit = audit;
			audit->allocations.fetch_add(1, std::memory_order_relaxed);
			audit->allocated_bytes.fetch_add(bytes, std::memory_order_relaxed);
			audit->live_allocations.fetch_add(1, std::memory_order_relaxed);
			audit->live_bytes.fetch_add(bytes, std::memory_order_relaxed);
			ReportImportAudit();
		}
	}
	if (allocated != vk::Result::eSuccess || device.bindBufferMemory(import.buffer, import.memory, 0) != vk::Result::eSuccess) {
		Destroy(import);
		Refuse(guest, bytes, "the driver refused to import its host pages");
		return false;
	}
	const vk::BufferDeviceAddressInfo address {.buffer = import.buffer};
	import.address = device.getBufferAddress(&address);
	import.guest   = guest;
	import.host    = host;
	import.backing = backing;
	return true;
}

bool GuestHostView::FitsHeap(uint32_t type, uint64_t bytes) {
	if (!m_graphics.memory_budget_ext_enabled) return true;
	const auto heap = m_graphics.physical_device_memory_properties.memoryTypes[type].heapIndex;
	const auto now_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	if (heap < VK_MAX_MEMORY_HEAPS) {
		std::lock_guard lock(m_heap_mutex);
		auto&           cached = m_heap_budgets[heap];
		if (cached.checked_ms != INT64_MIN && now_ms - cached.checked_ms <= 50 && bytes <= cached.headroom) {
			cached.headroom -= bytes;
			return true;
		}
	}
	uint64_t budget = UINT64_MAX;
	uint64_t limit  = 0;
	uint64_t usage  = 0;
	for (int attempt = 0; attempt < 2; ++attempt) {
		vk::PhysicalDeviceMemoryBudgetPropertiesEXT budgets {};
		vk::PhysicalDeviceMemoryProperties2         memory {.pNext = &budgets};
		m_graphics.physical_device.getMemoryProperties2(&memory);
		const uint64_t reported = budgets.heapBudget[heap] != 0 ? budgets.heapBudget[heap] : UINT64_MAX;
		budget                  = std::min(reported, m_heap_budget_cap);
		if (budget == UINT64_MAX) return true;
		const uint64_t margin = std::max(HeapMargin, budget / HeapMarginShare);
		limit                 = budget > margin ? budget - margin : 0;
		usage                 = budgets.heapUsage[heap];
		if (usage <= limit && bytes <= limit - usage) {
			if (heap < VK_MAX_MEMORY_HEAPS) {
				std::lock_guard lock(m_heap_mutex);
				auto&           cached = m_heap_budgets[heap];
				cached.headroom   = limit >= 4 * PieceBytes ? std::min(limit - usage - bytes, PieceBytes) : 0;
				cached.checked_ms = now_ms;
			}
			return true;
		}
		if (attempt == 0 && m_destroy_pending_bytes.load(std::memory_order_acquire) != 0) {
			DrainReaper();
			continue;
		}
		break;
	}
	if (heap < VK_MAX_MEMORY_HEAPS) {
		std::lock_guard lock(m_heap_mutex);
		auto&           cached = m_heap_budgets[heap];
		cached.headroom   = 0;
		cached.checked_ms = now_ms;
	}
	if (!m_heap_full_logged.exchange(true, std::memory_order_relaxed)) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-host-view] memory heap {} uses {} of a {} byte budget; host imports that would take it past {} bytes are "
		    "refused\n",
		    heap, usage, budget, limit));
	}
	return false;
}

bool GuestHostView::ImportSharedSlab(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing, Imported& import,
                                     ImportAudit* audit) {
	const uint8_t* view        = nullptr;
	uint64_t       guest_bytes = 0;
	uint64_t       view_bytes  = 0;
	if (!LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes)) return false;
	const auto view_base  = reinterpret_cast<uintptr_t>(view);
	const auto host_addr  = reinterpret_cast<uintptr_t>(host);
	if (host_addr < view_base || bytes > view_bytes || host_addr - view_base > view_bytes - bytes) return false;
	const auto host_offset = host_addr - view_base;
	const bool in_guest    = host_offset < guest_bytes;
	if (in_guest && host_offset + bytes > guest_bytes) return false;
	const auto step      = std::max(PageSize, m_alignment);
	const auto sub_begin = Common::AlignUp(view_base + (in_guest ? 0 : guest_bytes), step);
	const auto sub_end   = Common::AlignDown(view_base + (in_guest ? guest_bytes : view_bytes), step);
	if (sub_begin >= sub_end || host_addr < sub_begin || host_addr + bytes > sub_end) return false;
	auto win_begin = std::max(sub_begin, Common::AlignDown(host_addr, PieceBytes));
	auto win_end   = std::min(sub_end, win_begin + PieceBytes);
	{
		std::lock_guard lock(m_hosted_mutex);
		const uint64_t  hit = ShareLocked(host, guest, bytes, import, true);
		if (import.memory && hit == bytes) return true;
		const auto next = m_shareable.upper_bound(host);
		if (next != m_shareable.end()) {
			win_end = std::min(win_end, Common::AlignDown(reinterpret_cast<uintptr_t>(next->first), step));
		}
		if (next != m_shareable.begin()) {
			const auto prev_end = reinterpret_cast<uintptr_t>(std::prev(next)->second.end);
			win_begin           = std::max(win_begin, Common::AlignUp(prev_end, step));
		}
		const auto* scan_from = win_begin > PieceBytes ? reinterpret_cast<const uint8_t*>(win_begin - PieceBytes) : nullptr;
		const auto* scan_end  = reinterpret_cast<const uint8_t*>(win_end);
		for (auto it = m_hosted_by_host.lower_bound(scan_from); it != m_hosted_by_host.end() && it->first < scan_end; ++it) {
			const auto h_begin = reinterpret_cast<uintptr_t>(it->first);
			const auto h_end   = reinterpret_cast<uintptr_t>(it->second);
			if (h_end <= win_begin) continue;
			if (h_begin < host_addr + bytes && h_end > host_addr) return false;
			if (h_end <= host_addr) {
				win_begin = std::max(win_begin, Common::AlignUp(h_end, step));
			} else if (h_begin >= host_addr + bytes) {
				win_end = std::min(win_end, Common::AlignDown(h_begin, step));
			}
		}
	}
	if (win_begin > host_addr || win_end < host_addr + bytes || win_end - win_begin <= bytes) return false;
	const uint8_t* span_begin = nullptr;
	uint64_t       span_bytes = 0;
	if (!LibKernel::Memory::TryGetPopulatedSpan(host, bytes, reinterpret_cast<const uint8_t*>(win_begin),
	                                            reinterpret_cast<const uint8_t*>(win_end), span_begin, span_bytes)) {
		return false;
	}
	const auto aligned_begin = Common::AlignUp(reinterpret_cast<uintptr_t>(span_begin), step);
	const auto aligned_end   = Common::AlignDown(reinterpret_cast<uintptr_t>(span_begin) + span_bytes, step);
	if (aligned_begin > host_addr || aligned_end < host_addr + bytes || aligned_end - aligned_begin <= bytes) return false;
	const auto slab_bytes = aligned_end - aligned_begin;
	auto*      slab_host  = reinterpret_cast<uint8_t*>(aligned_begin);
	Imported   slab;
	if (!ImportPiece(slab_host, guest, slab_bytes, backing, slab, audit)) return false;
	bool conflict = false;
	{
		std::lock_guard lock(m_hosted_mutex);
		const uint64_t  hit = ShareLocked(host, guest, bytes, import, true);
		if (import.memory && hit == bytes) {
			conflict = true;
		} else {
			const auto next = m_shareable.upper_bound(slab.host);
			const bool overlaps_next =
			    next != m_shareable.end() && reinterpret_cast<uintptr_t>(next->first) < aligned_end;
			bool overlaps_prev = false;
			if (next != m_shareable.begin()) {
				overlaps_prev = reinterpret_cast<uintptr_t>(std::prev(next)->second.end) > aligned_begin;
			}
			if (overlaps_next || overlaps_prev) {
				conflict = true;
			} else {
				m_hosted[static_cast<VkDeviceMemory>(slab.memory)] = {.allocation = slab, .users = 1};
				TrackHostedHostLocked(slab);
				m_shareable[slab.host]                             = {.memory = static_cast<VkDeviceMemory>(slab.memory),
				                                                      .end    = slab.host + slab.bytes};
				NoteShareableChangeLocked(slab.host, slab.host + slab.bytes);
				const auto off                                     = static_cast<uint64_t>(host - slab.host);
				import.buffer                                      = slab.buffer;
				import.memory                                      = slab.memory;
				import.address                                     = slab.address + off;
				import.offset                                      = off;
				import.guest                                       = guest;
				import.host                                        = host;
				import.bytes                                       = bytes;
				import.backing                                     = backing;
				return true;
			}
		}
	}
	if (conflict) {
		Destroy(slab);
		return static_cast<bool>(import.memory);
	}
	return false;
}

uint64_t GuestHostView::ClampWindowsPiece(const uint8_t* host, uint64_t bytes) const noexcept {
	if (bytes == 0) return 0;
#ifdef _WIN32
	if (WindowsViewImports()) {
		const uint8_t* view        = nullptr;
		uint64_t       guest_bytes = 0;
		uint64_t       view_bytes  = 0;
		if (LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes) && host >= view) {
			const auto off = static_cast<uint64_t>(host - view);
			if (off < view_bytes) {
				const bool     in_guest = off < guest_bytes;
				const uint64_t sub_off  = in_guest ? off : off - guest_bytes;
				const uint64_t sub_end  = in_guest ? guest_bytes - off : view_bytes - off;
				bytes                   = std::min(bytes, sub_end);
				bytes                   = std::min(bytes, PieceBytes - (sub_off & (PieceBytes - 1)));
			}
		}
		const auto step      = std::max(PageSize, m_alignment);
		const auto committed = WindowsCommittedPrefix(host, bytes);
		return Common::AlignDown(committed, step);
	}
#else
	static_cast<void>(host);
#endif
	return bytes;
}

bool GuestHostView::ImportWindowsSharedSlab(uint8_t* host, uint64_t guest, uint64_t bytes, Backing backing,
                                            Imported& import, ImportAudit* audit) {
#ifdef _WIN32
	if (!WindowsViewImports() || backing.owner != 0 || bytes == 0 || bytes >= WindowsCoalesceSlabBytes) return false;
	const uint8_t* view        = nullptr;
	uint64_t       guest_bytes = 0;
	uint64_t       view_bytes  = 0;
	if (!LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes)) return false;
	const auto view_base = reinterpret_cast<uintptr_t>(view);
	const auto host_addr = reinterpret_cast<uintptr_t>(host);
	if (host_addr < view_base || bytes > view_bytes || host_addr - view_base > view_bytes - bytes) return false;
	const auto host_offset = host_addr - view_base;
	const bool in_guest    = host_offset < guest_bytes;
	if (in_guest && host_offset + bytes > guest_bytes) return false;
	const auto step      = std::max(PageSize, m_alignment);
	const auto sub_begin = Common::AlignUp(view_base + (in_guest ? 0 : guest_bytes), step);
	const auto sub_end   = Common::AlignDown(view_base + (in_guest ? guest_bytes : view_bytes), step);
	if (sub_begin >= sub_end || host_addr < sub_begin || host_addr + bytes > sub_end) return false;
	auto win_begin = std::max(sub_begin, Common::AlignDown(host_addr, WindowsCoalesceSlabBytes));
	auto win_end   = std::min(sub_end, win_begin + WindowsCoalesceSlabBytes);
	{
		std::lock_guard lock(m_hosted_mutex);
		const uint64_t  hit = ShareLocked(host, guest, bytes, import, true);
		if (import.memory && hit == bytes) return true;
		const auto next = m_shareable.upper_bound(host);
		if (next != m_shareable.end()) {
			win_end = std::min(win_end, Common::AlignDown(reinterpret_cast<uintptr_t>(next->first), step));
		}
		if (next != m_shareable.begin()) {
			const auto prev_end = reinterpret_cast<uintptr_t>(std::prev(next)->second.end);
			win_begin           = std::max(win_begin, Common::AlignUp(prev_end, step));
		}
		const auto* scan_from = win_begin > PieceBytes ? reinterpret_cast<const uint8_t*>(win_begin - PieceBytes) : nullptr;
		const auto* scan_end  = reinterpret_cast<const uint8_t*>(win_end);
		for (auto it = m_hosted_by_host.lower_bound(scan_from); it != m_hosted_by_host.end() && it->first < scan_end; ++it) {
			const auto h_begin = reinterpret_cast<uintptr_t>(it->first);
			const auto h_end   = reinterpret_cast<uintptr_t>(it->second);
			if (h_end <= win_begin) continue;
			if (h_begin < host_addr + bytes && h_end > host_addr) return false;
			if (h_end <= host_addr) {
				win_begin = std::max(win_begin, Common::AlignUp(h_end, step));
			} else if (h_begin >= host_addr + bytes) {
				win_end = std::min(win_end, Common::AlignDown(h_begin, step));
			}
		}
	}
	if (win_begin > host_addr || win_end < host_addr + bytes || win_end - win_begin <= bytes) return false;
	uintptr_t aligned_begin = 0;
	uintptr_t aligned_end   = 0;
	if (!WindowsCommittedRange(host, win_begin, win_end, step, aligned_begin, aligned_end)) return false;
	if (aligned_begin > host_addr || aligned_end < host_addr + bytes || aligned_end - aligned_begin <= bytes) return false;
	const auto slab_bytes = aligned_end - aligned_begin;
	auto*      slab_host  = reinterpret_cast<uint8_t*>(aligned_begin);
	Imported   slab;
	if (!ImportPiece(slab_host, guest, slab_bytes, backing, slab, audit)) return false;
	bool conflict = false;
	{
		std::lock_guard lock(m_hosted_mutex);
		const uint64_t  hit = ShareLocked(host, guest, bytes, import, true);
		if (import.memory && hit == bytes) {
			conflict = true;
		} else {
			const auto next = m_shareable.upper_bound(slab.host);
			const bool overlaps_next =
			    next != m_shareable.end() && reinterpret_cast<uintptr_t>(next->first) < aligned_end;
			bool overlaps_prev = false;
			if (next != m_shareable.begin()) {
				overlaps_prev = reinterpret_cast<uintptr_t>(std::prev(next)->second.end) > aligned_begin;
			}
			if (overlaps_next || overlaps_prev) {
				conflict = true;
			} else {
				m_hosted[static_cast<VkDeviceMemory>(slab.memory)] = {.allocation = slab, .users = 1};
				TrackHostedHostLocked(slab);
				m_shareable[slab.host]                             = {.memory = static_cast<VkDeviceMemory>(slab.memory),
				                                                      .end    = slab.host + slab.bytes};
				NoteShareableChangeLocked(slab.host, slab.host + slab.bytes);
				const auto off                                     = static_cast<uint64_t>(host - slab.host);
				import.buffer                                      = slab.buffer;
				import.memory                                      = slab.memory;
				import.address                                     = slab.address + off;
				import.offset                                      = off;
				import.guest                                       = guest;
				import.host                                        = host;
				import.bytes                                       = bytes;
				import.backing                                     = backing;
				return true;
			}
		}
	}
	if (conflict) {
		Destroy(slab);
		return static_cast<bool>(import.memory);
	}
	return false;
#else
	static_cast<void>(host);
	static_cast<void>(guest);
	static_cast<void>(bytes);
	static_cast<void>(backing);
	static_cast<void>(import);
	static_cast<void>(audit);
	return false;
#endif
}

void GuestHostView::TrackGuestMemoryLocked(const Imported& import) {
	if (!WindowsViewImports() || !import.memory) return;
	m_memory_guests[static_cast<VkDeviceMemory>(import.memory)].push_back(import.guest);
}

void GuestHostView::UntrackGuestMemoryLocked(const Imported& import) {
	if (!WindowsViewImports() || !import.memory) return;
	const auto found = m_memory_guests.find(static_cast<VkDeviceMemory>(import.memory));
	if (found == m_memory_guests.end()) return;
	auto& guests = found->second;
	for (size_t i = 0; i < guests.size(); ++i) {
		if (guests[i] == import.guest) {
			guests[i] = guests.back();
			guests.pop_back();
			break;
		}
	}
	if (guests.empty()) m_memory_guests.erase(found);
}

void GuestHostView::ImportRun(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
                              Backing backing, ImportAudit* audit) {
	if (audit == nullptr && HostImportAuditEnabled()) {
		audit = &m_unchecked_import_audit;
		audit->runs.fetch_add(1, std::memory_order_relaxed);
		audit->run_bytes.fetch_add(bytes, std::memory_order_relaxed);
		ReportImportAudit();
	}
	const bool shared = backing.owner == 0 && UsingSharedHostImports();
	while (bytes != 0) {
		auto piece = std::min(bytes, PieceBytes - (guest & (PieceBytes - 1)));
		if (shared && WindowsViewImports()) {
			const auto clamped = ClampWindowsPiece(host, piece);
			if (clamped == 0) {
				Refuse(guest, piece, "its host pages are not committed");
				host += piece;
				guest += piece;
				bytes -= piece;
				continue;
			}
			piece = clamped;
		}
		Imported import;
		if (shared) piece = Share(host, guest, piece, import);
		if (!import.memory && shared && !WindowsViewImports() && piece < PieceBytes) {
			if (ImportSharedSlab(host, guest, piece, backing, import, audit)) {
				made.push_back(import);
				host += piece;
				guest += piece;
				bytes -= piece;
				continue;
			}
		}
		if (!import.memory && shared && WindowsViewImports() && piece < WindowsCoalesceSlabBytes) {
			if (ImportWindowsSharedSlab(host, guest, piece, backing, import, audit)) {
				made.push_back(import);
				host += piece;
				guest += piece;
				bytes -= piece;
				continue;
			}
		}
		if (!import.memory && ImportPiece(host, guest, piece, backing, import, audit) && shared) {
			std::lock_guard lock(m_hosted_mutex);
			const auto      next = m_shareable.upper_bound(import.host);
			const bool overlaps_next =
			    next != m_shareable.end() && next->first < import.host + import.bytes;
			bool overlaps_prev = false;
			if (next != m_shareable.begin()) {
				overlaps_prev = std::prev(next)->second.end > import.host;
			}
			if (!overlaps_next && !overlaps_prev) {
				m_hosted[static_cast<VkDeviceMemory>(import.memory)] = {.allocation = import, .users = 1};
				TrackHostedHostLocked(import);
				m_shareable[import.host]                             = {.memory = static_cast<VkDeviceMemory>(import.memory),
				                                                        .end    = import.host + import.bytes};
				NoteShareableChangeLocked(import.host, import.host + import.bytes);
			}
		}
		if (import.memory) made.push_back(import);
		host += piece;
		guest += piece;
		bytes -= piece;
		if (backing.owner != 0) backing.offset += piece;
	}
}

#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
bool GuestHostView::ImportWindowsDirect(uint8_t* host, uint64_t guest, uint64_t bytes,
                                       std::vector<Imported>& made, std::vector<HoleRun>& holes) {
	using namespace LibKernel::Memory;
	if (!WindowsSparseDirectShadowEnabled()) return false;
	const uint8_t* view = nullptr;
	uint64_t guest_bytes = 0;
	uint64_t view_bytes = 0;
	if (!GuestViewRange(&view, &guest_bytes, &view_bytes)) return true;
	const auto base = reinterpret_cast<uintptr_t>(view);
	const auto start = reinterpret_cast<uintptr_t>(host);
	const auto first = made.size();
	WindowsSparseDirectShadow shadow {};
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	uint64_t deferred = 0;
	const bool direct = start < base + view_bytes && bytes > (start < base + guest_bytes ? base + guest_bytes - start : 0);
	const bool known = direct && QueryWindowsSparseDirectShadow(host, bytes, JoinBytes, shadow, &runs);
	if (known && WindowsSparseDirectImportsEnabled()) {
		size_t next = 0;
		for (uint64_t offset = 0; offset < bytes;) {
			const auto address = guest + offset;
			const auto size = std::min(bytes - offset, PieceBytes - (address & (PieceBytes - 1)));
			while (next < runs.size() && runs[next].first + runs[next].second <= offset) ++next;
			if (size == PieceBytes && (next == runs.size() || runs[next].first >= offset + size)) {
				holes.push_back({.guest = address, .end = address + size, .deferred = true});
				deferred += size;
			} else {
				ImportRun(host + offset, address, size, made, {shadow.owner, shadow.offset + offset, false});
			}
			offset += size;
		}
	} else if (!direct || shadow.owner != 0) {
		ImportRun(host, guest, bytes, made, {shadow.owner, shadow.offset, false});
	}
	uint64_t imported = 0;
	for (auto index = first; index < made.size(); ++index) imported += made[index].bytes;
	if (known) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-sparse-direct-shadow] guest=0x{:x} owner={} requested_bytes={} actual_import_bytes={} "
		    "allocated_bytes={} candidate_bytes={} candidate_runs={} deferred_bytes={}\n",
		    guest, shadow.owner, bytes, imported, shadow.allocated_bytes, shadow.candidate_bytes, shadow.candidate_runs, deferred));
	} else {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-sparse-direct-shadow] guest=0x{:x} requested_bytes={} actual_import_bytes={} coverage=unknown\n", guest, bytes, imported));
	}
	return true;
}
#endif

void GuestHostView::ImportPopulated(uint8_t* host, uint64_t guest, uint64_t bytes, std::vector<Imported>& made,
                                    std::vector<HoleRun>& holes,
                                    LibKernel::Memory::PopulatedRunsCursor* cursor_cache,
                                    std::vector<std::pair<uint64_t, uint64_t>>* runs_scratch,
                                    bool skip_share) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
	if (ImportWindowsDirect(host, guest, bytes, made, holes)) return;
#endif
	Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportQueries);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportRequestedBytes, bytes);
	const uint64_t total_bytes  = bytes;
	uint64_t       shared_bytes = 0;
	uint64_t       shared_runs  = 0;
	if (!skip_share && !WindowsViewImports() && UsingSharedHostImports()) {
		std::lock_guard lock(m_hosted_mutex);
		while (bytes != 0) {
			const auto piece = std::min(bytes, PieceBytes - (guest & (PieceBytes - 1)));
			Imported   import;
			const auto hit = ShareLocked(host, guest, piece, import);
			if (!import.memory) break;
			made.push_back(import);
			host += hit;
			guest += hit;
			bytes -= hit;
			shared_bytes += hit;
			shared_runs++;
		}
	}
	if (bytes == 0) {
		if (HostImportAuditEnabled()) {
			auto& audit = m_populated_import_audit;
			audit.checks.fetch_add(1, std::memory_order_relaxed);
			audit.checked_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
			audit.runs.fetch_add(shared_runs, std::memory_order_relaxed);
			audit.run_bytes.fetch_add(shared_bytes, std::memory_order_relaxed);
			ReportImportAudit();
		}
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> local_runs;
	auto&                                      runs = runs_scratch != nullptr ? *runs_scratch : local_runs;
	runs.clear();
	const bool available = cursor_cache != nullptr
	                           ? LibKernel::Memory::TryGetPopulatedRuns(host, bytes, JoinBytes, runs, *cursor_cache)
	                           : LibKernel::Memory::TryGetPopulatedRuns(host, bytes, JoinBytes, runs);
	ImportAudit* audit   = nullptr;
	if (HostImportAuditEnabled()) {
		audit = available ? &m_populated_import_audit : &m_fallback_import_audit;
		audit->checks.fetch_add(1, std::memory_order_relaxed);
		audit->checked_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
		uint64_t run_bytes = shared_bytes + bytes;
		if (available) {
			run_bytes = shared_bytes;
			for (const auto& run: runs) run_bytes += run.second;
		}
		audit->runs.fetch_add(shared_runs + (available ? runs.size() : 1), std::memory_order_relaxed);
		audit->run_bytes.fetch_add(run_bytes, std::memory_order_relaxed);
		ReportImportAudit();
	}
	if (!available) {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportFallbacks);
		Common::FrameProfile::Count(Common::FrameProfile::Counter::HostImportFallbackBytes, bytes);
		ImportRun(host, guest, bytes, made, {}, audit);
		return;
	}
	uint64_t done = 0;
	for (const auto& [offset, run]: runs) {
		if (done < offset) holes.push_back({.guest = guest + done, .end = guest + offset, .host = host + done});
		ImportRun(host + offset, guest + offset, run, made, {0, 0, true}, audit);
		done = offset + run;
	}
	if (done < bytes) holes.push_back({.guest = guest + done, .end = guest + bytes, .host = host + done});
}

void GuestHostView::ReportImportAudit(bool final) {
	using namespace std::chrono;
	if (!final) {
		const auto now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
		auto       next = m_next_import_audit_ms.load(std::memory_order_relaxed);
		if (now < next || !m_next_import_audit_ms.compare_exchange_strong(next, now + 250, std::memory_order_relaxed)) return;
	}
	const auto unix_ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
	const auto fields = [](std::string_view path, const ImportAudit& audit) {
		return fmt::format(" {}_checks={} {}_checked_bytes={} {}_runs={} {}_run_bytes={} {}_allocations={} {}_allocated_bytes={}"
		                   " {}_live_allocations={} {}_live_bytes={}",
		                   path, audit.checks.load(std::memory_order_relaxed),
		                   path, audit.checked_bytes.load(std::memory_order_relaxed),
		                   path, audit.runs.load(std::memory_order_relaxed),
		                   path, audit.run_bytes.load(std::memory_order_relaxed),
		                   path, audit.allocations.load(std::memory_order_relaxed),
		                   path, audit.allocated_bytes.load(std::memory_order_relaxed),
		                   path, audit.live_allocations.load(std::memory_order_relaxed),
		                   path, audit.live_bytes.load(std::memory_order_relaxed));
	};
	::Log::WriteToConsoleAndLog(fmt::format("[kyty-host-import] unix_ms={} final={}{}{}{}\n", unix_ms, final,
	                                      fields("fallback", m_fallback_import_audit),
	                                      fields("populated", m_populated_import_audit),
	                                      fields("unchecked", m_unchecked_import_audit)));
}

void GuestHostView::Import(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || vaddr >= m_base + m_size || UINT64_MAX - vaddr < size || vaddr + size <= m_base) return;
	const auto begin = Common::AlignUp(std::max(vaddr, m_base), PageSize);
	const auto end   = Common::AlignDown(std::min(vaddr + size, m_base + m_size), PageSize);
	if (begin >= end) return;
	if (WindowsViewImports() && !m_reached.load(std::memory_order_acquire)) {
		std::vector<PendingImport>                       pending;
		std::vector<HoleRun>                             holes;
		std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
		if (LibKernel::Memory::TryGetBackingPieces(begin, end - begin, pieces)) {
			auto guest = begin;
			pending.reserve(pieces.size());
			for (const auto& [host, bytes]: pieces) {
				pending.push_back({.guest = guest, .host = const_cast<uint8_t*>(host), .bytes = bytes});
				guest += bytes;
			}
		} else {
			uint8_t* run       = nullptr;
			uint64_t run_guest = 0;
			uint64_t run_bytes = 0;
			for (auto page = begin; page < end; page += PageSize) {
				auto* host =
				    const_cast<uint8_t*>(static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(page, PageSize)));
				if (host != nullptr && run != nullptr && host == run + run_bytes) {
					run_bytes += PageSize;
					continue;
				}
				if (run != nullptr) pending.push_back({.guest = run_guest, .host = run, .bytes = run_bytes});
				run       = host;
				run_guest = page;
				run_bytes = PageSize;
			}
			if (run != nullptr) pending.push_back({.guest = run_guest, .host = run, .bytes = run_bytes});
#ifdef _WIN32
			std::vector<std::pair<uint64_t, uint64_t>> zero_runs;
			if (LibKernel::Memory::TryGetZeroRuns(begin, end - begin, zero_runs)) {
				for (const auto& [zstart, zbytes]: zero_runs) {
					holes.push_back({.guest = zstart, .end = zstart + zbytes, .host = nullptr});
				}
			}
#endif
		}
		if (pending.empty() && holes.empty()) return;
		std::lock_guard lock(m_mutex);
		KeepHolesLocked(holes, UINT64_MAX, UINT64_MAX, UINT64_MAX);
		if (pending.empty()) return;
		for (const auto& item: pending) m_arrival_ranges.Add(item.guest, item.bytes);
		m_pending_imports.insert(m_pending_imports.end(), pending.begin(), pending.end());
		m_arrived.store(true, std::memory_order_release);
		return;
	}
	std::vector<Imported>                            made;
	std::vector<HoleRun>                             holes;
	std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	if (LibKernel::Memory::TryGetBackingPieces(begin, end - begin, pieces)) {
		auto guest = begin;
		for (const auto& [host, bytes]: pieces) {
			ImportPopulated(const_cast<uint8_t*>(host), guest, bytes, made, holes);
			guest += bytes;
		}
	} else {
		uint8_t* run       = nullptr;
		uint64_t run_guest = 0;
		uint64_t run_bytes = 0;
		for (auto page = begin; page < end; page += PageSize) {
			auto* host = const_cast<uint8_t*>(static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(page, PageSize)));
			if (host != nullptr && run != nullptr && host == run + run_bytes) {
				run_bytes += PageSize;
				continue;
			}
			if (run != nullptr) ImportPopulated(run, run_guest, run_bytes, made, holes);
			run       = host;
			run_guest = page;
			run_bytes = PageSize;
		}
		if (run != nullptr) ImportPopulated(run, run_guest, run_bytes, made, holes);
#ifdef _WIN32
		std::vector<std::pair<uint64_t, uint64_t>> zero_runs;
		if (LibKernel::Memory::TryGetZeroRuns(begin, end - begin, zero_runs)) {
			for (const auto& [zstart, zbytes]: zero_runs) {
				holes.push_back({.guest = zstart, .end = zstart + zbytes, .host = nullptr});
			}
		}
#endif
	}
	if (made.empty() && holes.empty()) return;
	std::lock_guard lock(m_mutex);
	KeepHolesLocked(holes, UINT64_MAX, UINT64_MAX, UINT64_MAX);
	if (made.empty()) return;
	for (const auto& item: made) m_arrival_ranges.Add(item.guest, item.bytes);
	m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
	m_arrived.store(true, std::memory_order_release);
}

void GuestHostView::Refresh(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || UINT64_MAX - vaddr < size || !HasRefreshableHoles()) return;
	std::lock_guard refresh_lock(m_refresh_mutex);
	uint64_t        guest_blocks  = 0;
	uint64_t        direct_blocks = 0;
	uint64_t        guest_epoch   = UINT64_MAX;
	const uint8_t*  view          = nullptr;
	uint64_t        guest_bytes   = 0;
	uint64_t        view_bytes    = 0;
	const bool      counted       = LibKernel::Memory::TryGetBackingAllocationCounters(guest_blocks, direct_blocks, guest_epoch) &&
	                      LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes);
	if (!counted) {
		guest_blocks  = UINT64_MAX;
		direct_blocks = UINT64_MAX;
		guest_epoch   = UINT64_MAX;
	}
	const auto epoch       = LibKernel::Memory::BackingEpoch();
	const auto end         = vaddr + size;
	const auto is_fresh    = [&](const CachedHole& hole) {
		if (!counted) return false;
		if (hole.in_guest && (guest_epoch == UINT64_MAX || hole.epoch != guest_epoch || hole.blocks != guest_blocks)) {
			return false;
		}
		if (hole.in_direct && hole.direct_blocks != direct_blocks) return false;
		return hole.in_guest || hole.in_direct || hole.epoch == epoch;
	};
	const auto quiet_epoch = [&]() { return m_cached_has_non_file ? epoch : guest_epoch; };
	const auto is_fresh_hole = [&](uint64_t guest, const Hole& hole) {
		if (!counted || hole.host == nullptr || hole.host < view) return false;
		const auto offset = static_cast<uint64_t>(hole.host - view);
		const auto bytes  = hole.end - guest;
		if (offset > view_bytes || bytes > view_bytes - offset) return false;
		const bool in_guest  = offset < guest_bytes;
		const bool in_direct = offset + bytes > guest_bytes;
		if (in_guest && (guest_epoch == UINT64_MAX || hole.epoch != guest_epoch || hole.blocks != guest_blocks)) {
			return false;
		}
		if (in_direct && hole.direct_blocks != direct_blocks) return false;
		return in_guest || in_direct || hole.epoch == epoch;
	};
	m_refresh_stale_idx.clear();
	uint64_t holes_version_before = 0;
	bool     cache_usable         = false;
	{
		std::lock_guard lock(m_mutex);
		m_hole_checks.refreshes++;
		const auto q_epoch = quiet_epoch();
		if (counted && q_epoch != UINT64_MAX && m_quiet.version == m_holes_version && m_quiet.epoch == q_epoch &&
		    m_quiet.guest == guest_blocks && m_quiet.direct == direct_blocks && m_quiet.begin <= vaddr && end <= m_quiet.end) {
			m_hole_checks.quiet++;
			return;
		}
		if (counted && m_cached_holes_version == m_holes_version && m_cached_begin == vaddr && m_cached_end == end &&
		    m_cached_view == view && m_cached_guest_bytes == guest_bytes && m_cached_view_bytes == view_bytes) {
			cache_usable = true;
			for (std::size_t i = 0; i < m_cached_holes.size(); ++i) {
				const auto& hole = m_cached_holes[i];
				if (is_fresh(hole)) {
					m_hole_checks.kept++;
					if (hole.blocks + hole.direct_blocks != guest_blocks + direct_blocks) {
						m_hole_checks.kept_by_file++;
					}
					continue;
				}
				m_refresh_stale_idx.push_back(i);
			}
			holes_version_before = m_holes_version;
			m_hole_checks.checked += m_refresh_stale_idx.size();
		} else if (counted && m_cached_holes_version != UINT64_MAX && !m_cached_hole_deltas_overflow &&
		           !m_has_deferred_holes && m_cached_begin == vaddr && m_cached_end == end &&
		           m_cached_view == view && m_cached_guest_bytes == guest_bytes &&
		           m_cached_view_bytes == view_bytes) {
			m_refresh_hole_deltas.swap(m_cached_hole_deltas);
			m_cached_hole_deltas.clear();
			bool need_recompute = false;
			for (const auto& delta: m_refresh_hole_deltas) {
				if (delta.guest >= end || delta.end <= vaddr) continue;
				if (!delta.added) {
					auto it = std::ranges::lower_bound(m_cached_holes, delta.host, {},
					                                   [](const CachedHole& h) { return h.host; });
					for (; it != m_cached_holes.end() && it->host == delta.host; ++it) {
						if (it->id == delta.id) {
							if (it->end - it->guest >= m_cached_max_hole_bytes || (!it->in_guest && !it->in_direct)) {
								need_recompute = true;
							}
							m_cached_holes.erase(it);
							break;
						}
					}
					continue;
				}
				const bool in_range = delta.host >= view &&
				                      static_cast<uint64_t>(delta.host - view) <= view_bytes &&
				                      (delta.end - delta.guest) <=
				                          view_bytes - static_cast<uint64_t>(delta.host - view);
				const auto offset    = in_range ? static_cast<uint64_t>(delta.host - view) : 0;
				const auto bytes     = delta.end - delta.guest;
				const bool in_guest  = in_range && offset < guest_bytes;
				const bool in_direct = in_range && offset + bytes > guest_bytes;
				if (bytes > m_cached_max_hole_bytes) m_cached_max_hole_bytes = bytes;
				if (!in_guest && !in_direct) m_cached_has_non_file = true;
				auto pos = std::ranges::lower_bound(m_cached_holes, delta.host, {},
				                                    [](const CachedHole& h) { return h.host; });
				m_cached_holes.insert(pos, {.guest         = delta.guest,
				                            .end           = delta.end,
				                            .host          = delta.host,
				                            .blocks        = delta.blocks,
				                            .direct_blocks = delta.direct_blocks,
				                            .epoch         = delta.epoch,
				                            .id            = delta.id,
				                            .in_guest      = in_guest,
				                            .in_direct     = in_direct,
				                            .skip_share    = false,
				                            .share_known   = false});
			}
			m_refresh_hole_deltas.clear();
			if (need_recompute) {
				uint64_t max_hole_bytes = 0;
				bool     has_non_file   = false;
				for (const auto& hole: m_cached_holes) {
					max_hole_bytes = std::max(max_hole_bytes, hole.end - hole.guest);
					if (!hole.in_guest && !hole.in_direct) has_non_file = true;
				}
				m_cached_max_hole_bytes = max_hole_bytes;
				m_cached_has_non_file   = has_non_file;
			}
			m_cached_holes_version = m_holes_version;
			holes_version_before   = m_holes_version;
			cache_usable           = true;
			for (std::size_t i = 0; i < m_cached_holes.size(); ++i) {
				const auto& hole = m_cached_holes[i];
				if (is_fresh(hole)) {
					m_hole_checks.kept++;
					if (hole.blocks + hole.direct_blocks != guest_blocks + direct_blocks) {
						m_hole_checks.kept_by_file++;
					}
					continue;
				}
				m_refresh_stale_idx.push_back(i);
			}
			m_hole_checks.checked += m_refresh_stale_idx.size();
		} else {
			m_cached_hole_deltas.clear();
			m_cached_hole_deltas_overflow = false;
			const bool can_carry =
			    counted && !m_cached_holes.empty() &&
			    m_cached_view == view && m_cached_guest_bytes == guest_bytes && m_cached_view_bytes == view_bytes;
			m_cached_holes_prev.clear();
			if (can_carry) {
				m_cached_holes_prev.swap(m_cached_holes);
				std::ranges::sort(m_cached_holes_prev, {}, [](const CachedHole& h) { return h.guest; });
			} else {
				m_cached_holes.clear();
			}
			uint64_t max_hole_bytes = 0;
			bool     has_non_file   = false;
			auto     prev_it        = m_cached_holes_prev.begin();
			auto     at             = m_holes.upper_bound(vaddr);
			if (at != m_holes.begin() && std::prev(at)->second.end > vaddr) --at;
			m_refresh_deferred.clear();
			for (; at != m_holes.end() && at->first < end; ++at) {
				if (at->second.deferred) {
					m_refresh_deferred.emplace_back(at->first, at->second.end);
					continue;
				}
				if (at->second.host == nullptr) continue;
				if (!counted) {
					if (is_fresh_hole(at->first, at->second)) {
						m_hole_checks.kept++;
						continue;
					}
					m_cached_holes.push_back({.guest         = at->first,
					                          .end           = at->second.end,
					                          .host          = at->second.host,
					                          .blocks        = at->second.blocks,
					                          .direct_blocks = at->second.direct_blocks,
					                          .epoch         = at->second.epoch,
					                          .id            = at->second.id});
					continue;
				}
				uint64_t h_blocks      = at->second.blocks;
				uint64_t h_direct      = at->second.direct_blocks;
				uint64_t h_epoch       = at->second.epoch;
				bool     h_skip_share  = false;
				bool     h_share_known = false;
				if (can_carry) {
					while (prev_it != m_cached_holes_prev.end() && prev_it->guest < at->first) ++prev_it;
					if (prev_it != m_cached_holes_prev.end() && prev_it->id == at->second.id &&
					    prev_it->guest == at->first && prev_it->end == at->second.end &&
					    prev_it->host == at->second.host) {
						h_blocks      = prev_it->blocks;
						h_direct      = prev_it->direct_blocks;
						h_epoch       = prev_it->epoch;
						h_skip_share  = prev_it->skip_share;
						h_share_known = prev_it->share_known;
					}
				}
				const bool in_range = at->second.host >= view &&
				                      static_cast<uint64_t>(at->second.host - view) <= view_bytes &&
				                      (at->second.end - at->first) <= view_bytes - static_cast<uint64_t>(at->second.host - view);
				const auto offset    = in_range ? static_cast<uint64_t>(at->second.host - view) : 0;
				const auto bytes     = at->second.end - at->first;
				max_hole_bytes       = std::max(max_hole_bytes, bytes);
				const bool in_guest  = in_range && offset < guest_bytes;
				const bool in_direct = in_range && offset + bytes > guest_bytes;
				if (!in_guest && !in_direct) has_non_file = true;
				m_cached_holes.push_back({.guest         = at->first,
				                          .end           = at->second.end,
				                          .host          = at->second.host,
				                          .blocks        = h_blocks,
				                          .direct_blocks = h_direct,
				                          .epoch         = h_epoch,
				                          .id            = at->second.id,
				                          .in_guest      = in_guest,
				                          .in_direct     = in_direct,
				                          .skip_share    = h_skip_share,
				                          .share_known   = h_share_known});
			}
			for (const auto& [from, to]: m_refresh_deferred) DropHolesLocked(from, to, false);
			if (!m_refresh_deferred.empty()) UpdateHoleFlagsLocked();
			holes_version_before = m_holes_version;
			if (counted) {
				std::ranges::sort(m_cached_holes, {}, [](const CachedHole& h) { return h.host; });
				m_cached_holes_version  = m_holes_version;
				m_cached_max_hole_bytes = max_hole_bytes;
				m_cached_has_non_file   = has_non_file;
				if (!can_carry) {
					m_cached_shareable_version = UINT64_MAX;
				}
				m_cached_begin             = vaddr;
				m_cached_end               = end;
				m_cached_view              = view;
				m_cached_guest_bytes       = guest_bytes;
				m_cached_view_bytes        = view_bytes;
				cache_usable               = true;
				for (std::size_t i = 0; i < m_cached_holes.size(); ++i) {
					const auto& hole = m_cached_holes[i];
					if (is_fresh(hole)) {
						m_hole_checks.kept++;
						if (hole.blocks + hole.direct_blocks != guest_blocks + direct_blocks) {
							m_hole_checks.kept_by_file++;
						}
						continue;
					}
					m_refresh_stale_idx.push_back(i);
				}
			} else {
				m_cached_holes_version = UINT64_MAX;
				for (std::size_t i = 0; i < m_cached_holes.size(); ++i) m_refresh_stale_idx.push_back(i);
			}
			m_hole_checks.checked += m_refresh_stale_idx.size();
		}
		const auto q_epoch_store = quiet_epoch();
		if (counted && q_epoch_store != UINT64_MAX && m_refresh_stale_idx.empty()) {
			m_quiet = {.begin   = vaddr,
			           .end     = end,
			           .guest   = guest_blocks,
			           .direct  = direct_blocks,
			           .epoch   = q_epoch_store,
			           .version = m_holes_version};
		}
	}
	if (m_refresh_stale_idx.empty()) return;
	if (counted && cache_usable && !WindowsViewImports() && UsingSharedHostImports()) {
		const auto cur_share_ver = m_shareable_version.load(std::memory_order_acquire);
		bool       need_share    = cur_share_ver != m_cached_shareable_version;
		if (!need_share) {
			for (const auto idx: m_refresh_stale_idx) {
				if (!m_cached_holes[idx].share_known) {
					need_share = true;
					break;
				}
			}
		}
		if (need_share) {
			std::lock_guard lock(m_hosted_mutex);
			const auto      locked_ver = m_shareable_version.load(std::memory_order_relaxed);
			if (locked_ver != m_cached_shareable_version) {
				if (m_cached_shareable_version != UINT64_MAX && !m_shareable_dirty.empty() &&
				    m_shareable_dirty.front().version <= m_cached_shareable_version + 1) {
					m_refresh_share_dirty.clear();
					for (const auto& entry: m_shareable_dirty) {
						if (entry.version > m_cached_shareable_version && entry.version <= locked_ver) {
							m_refresh_share_dirty.emplace_back(entry.begin, entry.end);
						}
					}
					for (const auto& [dirty_begin, dirty_end]: m_refresh_share_dirty) {
						const auto begin_addr = reinterpret_cast<uintptr_t>(dirty_begin);
						const auto lo_addr =
						    begin_addr > m_cached_max_hole_bytes ? begin_addr - m_cached_max_hole_bytes : 0;
						const auto* lo = reinterpret_cast<const uint8_t*>(lo_addr);
						auto        it = std::ranges::lower_bound(m_cached_holes, lo, {},
						                                          [](const CachedHole& h) { return h.host; });
						for (; it != m_cached_holes.end() && it->host < dirty_end; ++it) {
							const auto* hole_end = it->host + (it->end - it->guest);
							if (hole_end > dirty_begin) it->share_known = false;
						}
					}
				} else {
					for (auto& hole: m_cached_holes) hole.share_known = false;
				}
				m_cached_shareable_version = locked_ver;
			}
			std::size_t unknown = 0;
			for (const auto idx: m_refresh_stale_idx) {
				if (!m_cached_holes[idx].share_known) ++unknown;
			}
			if (unknown > 0) {
				const auto overlaps_at = [&](std::map<const uint8_t*, ShareEntry>::iterator it,
				                             const uint8_t* host, const uint8_t* hole_end) {
					if (it != m_shareable.begin() && host < std::prev(it)->second.end) return true;
					return it != m_shareable.end() && it->first < hole_end;
				};
				if (unknown * 16 < m_shareable.size()) {
					for (const auto idx: m_refresh_stale_idx) {
						auto& hole = m_cached_holes[idx];
						if (hole.share_known) continue;
						const auto* host     = hole.host;
						const auto* hole_end = host + (hole.end - hole.guest);
						const auto  it       = m_shareable.upper_bound(host);
						hole.skip_share      = !overlaps_at(it, host, hole_end);
						hole.share_known     = true;
					}
				} else {
					auto it = m_shareable.begin();
					for (const auto idx: m_refresh_stale_idx) {
						auto& hole = m_cached_holes[idx];
						if (hole.share_known) continue;
						const auto* host     = hole.host;
						const auto* hole_end = host + (hole.end - hole.guest);
						while (it != m_shareable.end() && it->first <= host) ++it;
						hole.skip_share  = !overlaps_at(it, host, hole_end);
						hole.share_known = true;
					}
				}
			}
		}
	}
	LibKernel::Memory::PopulatedRunsCursor cursor_cache;
	const bool                             no_share_needed = WindowsViewImports() || !UsingSharedHostImports();
	m_refresh_made.clear();
	m_refresh_holes.clear();
	m_refresh_written.clear();
	m_refresh_unchanged_idx.clear();
	m_refresh_share_dirty.clear();
	uint64_t refresh_share_ver    = m_cached_shareable_version;
	bool     share_dirty_overflow = false;
	const auto sync_new_share_ranges = [&]() {
		if (share_dirty_overflow || no_share_needed || !counted || !cache_usable || refresh_share_ver == UINT64_MAX) {
			return;
		}
		const auto cur_ver = m_shareable_version.load(std::memory_order_acquire);
		if (cur_ver == refresh_share_ver) return;
		std::lock_guard lock(m_hosted_mutex);
		const auto      locked_ver = m_shareable_version.load(std::memory_order_relaxed);
		if (locked_ver == refresh_share_ver) return;
		constexpr std::size_t MaxLoopDirty = 64;
		if (!m_shareable_dirty.empty() && m_shareable_dirty.front().version <= refresh_share_ver + 1) {
			for (const auto& entry: m_shareable_dirty) {
				if (entry.version > refresh_share_ver && entry.version <= locked_ver) {
					if (m_refresh_share_dirty.size() >= MaxLoopDirty) {
						share_dirty_overflow = true;
						break;
					}
					m_refresh_share_dirty.emplace_back(entry.begin, entry.end);
				}
			}
		} else {
			share_dirty_overflow = true;
		}
		refresh_share_ver = locked_ver;
	};
	for (const auto idx: m_refresh_stale_idx) {
		auto& hole           = m_cached_holes[idx];
		bool  can_skip_share = no_share_needed;
		if (!can_skip_share && counted && cache_usable && hole.skip_share) {
			sync_new_share_ranges();
			if (!share_dirty_overflow) {
				bool overlaps_new = false;
				if (!m_refresh_share_dirty.empty()) {
					const auto* h_begin = hole.host;
					const auto* h_end   = h_begin + (hole.end - hole.guest);
					for (const auto& [d_begin, d_end]: m_refresh_share_dirty) {
						if (h_begin < d_end && h_end > d_begin) {
							overlaps_new = true;
							break;
						}
					}
				}
				if (overlaps_new) {
					hole.share_known = false;
				} else {
					can_skip_share = true;
				}
			}
		}
		if (counted && cache_usable && can_skip_share && !HostImportAuditEnabled() && hole.host != nullptr &&
		    hole.host >= view && hole.in_guest != hole.in_direct) {
			const auto h_off   = static_cast<uint64_t>(hole.host - view);
			const auto h_bytes = hole.end - hole.guest;
			const auto h_end   = h_off + h_bytes;
			const bool empty   = hole.in_guest
			                         ? (h_off >= cursor_cache.guest_empty_begin && h_end <= cursor_cache.guest_empty_end)
			                         : (h_off >= cursor_cache.direct_empty_begin && h_end <= cursor_cache.direct_empty_end);
			if (empty) {
				m_refresh_unchanged_idx.push_back(idx);
				continue;
			}
		}
		const auto made_before  = m_refresh_made.size();
		const auto holes_before = m_refresh_holes.size();
		ImportPopulated(hole.host, hole.guest, hole.end - hole.guest, m_refresh_made, m_refresh_holes,
		                counted ? &cursor_cache : nullptr, &m_refresh_runs, can_skip_share);
		if (m_refresh_made.size() == made_before && m_refresh_holes.size() == holes_before + 1 &&
		    m_refresh_holes.back().guest == hole.guest && m_refresh_holes.back().end == hole.end) {
			m_refresh_holes.pop_back();
			if (cache_usable) {
				m_refresh_unchanged_idx.push_back(idx);
			}
		} else {
			m_refresh_written.emplace_back(hole.guest, hole.end);
		}
	}
	{
		std::lock_guard lock(m_mutex);
		const bool no_concurrent_hole_change = m_holes_version == holes_version_before;
		if (counted && cache_usable) {
			for (const auto idx: m_refresh_unchanged_idx) {
				auto& hole         = m_cached_holes[idx];
				hole.blocks        = guest_blocks;
				hole.direct_blocks = direct_blocks;
				hole.epoch         = hole.in_guest ? guest_epoch : epoch;
			}
		}
		if (!m_refresh_written.empty()) {
			for (const auto& [from, to]: m_refresh_written) DropHolesLocked(from, to, false);
			KeepHolesLocked(m_refresh_holes, guest_blocks, direct_blocks, guest_epoch != UINT64_MAX ? guest_epoch : UINT64_MAX);
		}
		const auto q_epoch = quiet_epoch();
		const auto cur_q   = m_cached_has_non_file ? LibKernel::Memory::BackingEpoch() : LibKernel::Memory::GuestUnaccountedDiscardEpoch();
		if (counted && no_concurrent_hole_change && q_epoch != UINT64_MAX && cur_q == q_epoch) {
			m_quiet = {.begin   = vaddr,
			           .end     = end,
			           .guest   = guest_blocks,
			           .direct  = direct_blocks,
			           .epoch   = q_epoch,
			           .version = m_holes_version};
		}
		if (!m_refresh_made.empty()) {
			for (const auto& item: m_refresh_made) m_arrival_ranges.Add(item.guest, item.bytes);
			m_arrivals.insert(m_arrivals.end(), m_refresh_made.begin(), m_refresh_made.end());
			m_arrived.store(true, std::memory_order_release);
		}
	}
	if (!m_refresh_made.empty()) Publish();
}

void GuestHostView::ClaimSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	if (!Enabled() || spans.empty() || !HasHoles()) return;
	std::vector<std::pair<uint64_t, uint64_t>> join_windows;
	join_windows.reserve(spans.size());
	const auto view_end = m_base + m_size;
	for (const auto& [v, e]: spans) {
		if (v >= e) continue;
		const auto aligned_first = Common::AlignDown(v, JoinBytes);
		const auto aligned_last  = e > UINT64_MAX - (JoinBytes - 1) ? UINT64_MAX : Common::AlignUp(e, JoinBytes);
		const auto first         = std::max(aligned_first, m_base);
		const auto last          = std::min(aligned_last, view_end);
		if (first < last) join_windows.emplace_back(first, last);
	}
	if (join_windows.empty()) return;
	if (join_windows.size() > 1) {
		if (!std::ranges::is_sorted(join_windows)) std::ranges::sort(join_windows);
		size_t merged = 0;
		for (const auto& window: join_windows) {
			if (merged != 0 && window.first <= join_windows[merged - 1].second) {
				join_windows[merged - 1].second = std::max(join_windows[merged - 1].second, window.second);
			} else {
				join_windows[merged++] = window;
			}
		}
		join_windows.resize(merged);
	}
#ifdef __linux__
	const bool     use_populated = m_dma_buf_exporter >= 0;
	uint64_t       guest_blocks  = UINT64_MAX;
	uint64_t       direct_blocks = UINT64_MAX;
	const uint8_t* view          = nullptr;
	uint64_t       guest_bytes   = 0;
	uint64_t       view_bytes    = 0;
	uint64_t       epoch         = UINT64_MAX;
	uint64_t       guest_epoch   = UINT64_MAX;
	bool           counted       = false;
	if (use_populated) {
		counted = LibKernel::Memory::TryGetBackingAllocationCounters(guest_blocks, direct_blocks, guest_epoch) &&
		          LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes);
		if (counted) {
			epoch = LibKernel::Memory::BackingEpoch();
		} else {
			guest_blocks  = UINT64_MAX;
			direct_blocks = UINT64_MAX;
			guest_epoch   = UINT64_MAX;
		}
	}
	const auto is_fresh_hole = [&](uint64_t guest, const Hole& hole) {
		if (!counted || hole.host == nullptr || hole.host < view) return false;
		const auto offset = static_cast<uint64_t>(hole.host - view);
		const auto bytes  = hole.end - guest;
		if (offset > view_bytes || bytes > view_bytes - offset) return false;
		const bool in_guest  = offset < guest_bytes;
		const bool in_direct = offset + bytes > guest_bytes;
		if (in_guest && (guest_epoch == UINT64_MAX || hole.epoch != guest_epoch || hole.blocks != guest_blocks)) {
			return false;
		}
		if (in_direct && hole.direct_blocks != direct_blocks) return false;
		return in_guest || in_direct || hole.epoch == epoch;
	};
#endif
	struct ClaimedHole {
		uint64_t                                   guest = 0;
		Hole                                       hole {};
		std::vector<std::pair<uint64_t, uint64_t>> subranges;
	};
	std::vector<ClaimedHole> claimed;
	{
		std::lock_guard lock(m_mutex);
#ifdef __linux__
		if (use_populated && counted && !m_has_deferred_holes) {
			const auto q_epoch = m_cached_has_non_file ? epoch : guest_epoch;
			if (q_epoch != UINT64_MAX && m_quiet.version == m_holes_version && m_quiet.epoch == q_epoch &&
			    m_quiet.guest == guest_blocks && m_quiet.direct == direct_blocks &&
			    m_quiet.begin <= join_windows.front().first && join_windows.back().second <= m_quiet.end) {
				return;
			}
		}
#endif
		for (const auto& [jw_first, jw_last]: join_windows) {
			auto at = m_holes.upper_bound(jw_first);
			if (at != m_holes.begin() && std::prev(at)->second.end > jw_first) --at;
			for (; at != m_holes.end() && at->first < jw_last; ++at) {
				if (at->second.host == nullptr && !at->second.deferred) continue;
#ifdef __linux__
				if (use_populated && !at->second.deferred && is_fresh_hole(at->first, at->second)) continue;
#endif
				const auto raw_begin = at->second.deferred ? Common::AlignDown(jw_first, PieceBytes) : jw_first;
				const auto raw_end =
				    at->second.deferred
				        ? (jw_last > UINT64_MAX - (PieceBytes - 1) ? UINT64_MAX : Common::AlignUp(jw_last, PieceBytes))
				        : jw_last;
				const auto sub_begin = std::max(at->first, raw_begin);
				const auto sub_end   = std::min(at->second.end, raw_end);
				if (sub_begin >= sub_end) continue;
				if (!claimed.empty() && claimed.back().guest == at->first) {
					auto& subs = claimed.back().subranges;
					if (!subs.empty() && sub_begin <= subs.back().second) {
						subs.back().second = std::max(subs.back().second, sub_end);
					} else {
						subs.emplace_back(sub_begin, sub_end);
					}
				} else {
					ClaimedHole item;
					item.guest = at->first;
					item.hole  = at->second;
					item.subranges.emplace_back(sub_begin, sub_end);
					claimed.push_back(std::move(item));
				}
				if (at->second.end > jw_last) break;
			}
		}
	}
	if (claimed.empty()) return;
#ifdef __linux__
	if (use_populated && claimed.size() > 1) {
		std::ranges::sort(claimed, {}, [](const ClaimedHole& c) { return c.hole.host; });
	}
	LibKernel::Memory::PopulatedRunsCursor     cursor_cache;
	std::vector<std::pair<uint64_t, uint64_t>> runs_scratch;
	std::vector<std::pair<uint64_t, Hole>>     unchanged_full;
#endif
	std::vector<Imported>                      made;
	std::vector<HoleRun>                       kept_holes;
	std::vector<std::pair<uint64_t, uint64_t>> written;
	std::vector<HoleRun>                       local_holes;
	for (const auto& item: claimed) {
		local_holes.clear();
		bool     any_changed = item.hole.deferred;
		uint64_t pos         = item.guest;
		for (const auto& [begin, end]: item.subranges) {
			if (pos < begin) {
				local_holes.push_back({.guest    = pos,
				                       .end      = begin,
				                       .host     = item.hole.host != nullptr ? item.hole.host + (pos - item.guest) : nullptr,
				                       .deferred = item.hole.deferred});
			}
			if (item.hole.host != nullptr) {
				auto* host = item.hole.host + (begin - item.guest);
#ifdef __linux__
				if (use_populated) {
					const auto sub_made_before  = made.size();
					const auto sub_holes_before = local_holes.size();
					ImportPopulated(host, begin, end - begin, made, local_holes, counted ? &cursor_cache : nullptr,
					                &runs_scratch);
					if (made.size() != sub_made_before || local_holes.size() != sub_holes_before + 1 ||
					    local_holes.back().guest != begin || local_holes.back().end != end ||
					    local_holes.back().host != host || local_holes.back().deferred) {
						any_changed = true;
					}
				} else
#endif
				{
					ImportRun(host, begin, end - begin, made);
					any_changed = true;
				}
			}
			pos = end;
		}
		if (pos < item.hole.end) {
			local_holes.push_back({.guest    = pos,
			                       .end      = item.hole.end,
			                       .host     = item.hole.host != nullptr ? item.hole.host + (pos - item.guest) : nullptr,
			                       .deferred = item.hole.deferred});
		}
		if (any_changed) {
			written.emplace_back(item.guest, item.hole.end);
			kept_holes.insert(kept_holes.end(), local_holes.begin(), local_holes.end());
		}
#ifdef __linux__
		else if (counted && item.subranges.size() == 1 && item.subranges[0].first == item.guest &&
		         item.subranges[0].second == item.hole.end && item.hole.host != nullptr && item.hole.host >= view) {
			const auto offset = static_cast<uint64_t>(item.hole.host - view);
			const auto bytes  = item.hole.end - item.guest;
			if (offset <= view_bytes && bytes <= view_bytes - offset) {
				const bool in_guest = offset < guest_bytes;
				unchanged_full.emplace_back(item.guest, Hole {.end           = item.hole.end,
				                                              .host          = item.hole.host,
				                                              .blocks        = guest_blocks,
				                                              .direct_blocks = direct_blocks,
				                                              .epoch         = in_guest ? guest_epoch : epoch});
			}
		}
#endif
	}
	bool has_unchanged = false;
#ifdef __linux__
	has_unchanged = !unchanged_full.empty();
#endif
	if (!written.empty() || !made.empty() || has_unchanged) {
		std::lock_guard lock(m_mutex);
#ifdef __linux__
		for (const auto& [guest, hole]: unchanged_full) {
			const auto found = m_holes.find(guest);
			if (found != m_holes.end() && !found->second.deferred && found->second.end == hole.end &&
			    found->second.host == hole.host) {
				found->second.blocks        = hole.blocks;
				found->second.direct_blocks = hole.direct_blocks;
				found->second.epoch         = hole.epoch;
			}
		}
#endif
		if (!written.empty()) {
			for (const auto& [from, to]: written) DropHolesLocked(from, to, false);
			KeepHolesLocked(kept_holes, UINT64_MAX, UINT64_MAX, UINT64_MAX);
		}
		if (!made.empty()) {
			for (const auto& item: made) m_arrival_ranges.Add(item.guest, item.bytes);
			m_arrivals.insert(m_arrivals.end(), made.begin(), made.end());
			m_arrived.store(true, std::memory_order_release);
		}
	}
	if (!made.empty()) Publish();
}

void GuestHostView::Claim(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return;
	const std::array<std::pair<uint64_t, uint64_t>, 1> single {{{vaddr, vaddr + size}}};
	ClaimSpans(single);
}

Buffer& GuestHostView::Chunk(uint64_t index) {
	auto& chunk = m_chunks[index];
	if (!chunk) {
		chunk = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, TableUsage,
		                                 EntriesPerChunk * sizeof(uint64_t), MemoryTelemetry::Kind::Buffer,
		                                 m_graphics.IsLowVramDiscreteGpu());
		chunk->Fill(0, chunk->Size(), 0);
		const uint64_t address = chunk->BufferDeviceAddress();
		const auto     source  = m_staging.Copy(&address, sizeof(address), sizeof(address));
		m_root->CopyFrom(m_scheduler.Current(), m_staging, source, index * sizeof(uint64_t), sizeof(address), false);
	}
	return *chunk;
}

void GuestHostView::WriteZeroRange(uint64_t begin, uint64_t end) {
	for (auto at = begin; at < end;) {
		const auto offset = at - m_base;
		const auto first  = (offset >> PageBits) & (EntriesPerChunk - 1);
		const auto count  = std::min<uint64_t>(EntriesPerChunk - first, (end - at) >> PageBits);
		auto&      chunk  = Chunk(offset >> ChunkBits);
		chunk.Fill(first * sizeof(uint64_t), count * sizeof(uint64_t), 0);
		at += count << PageBits;
	}
}

void GuestHostView::WriteEntries(const Imported& import, bool present) {
	const auto end = import.guest + import.bytes;
	for (auto at = import.guest; at < end;) {
		const auto offset = at - m_base;
		const auto first  = (offset >> PageBits) & (EntriesPerChunk - 1);
		const auto count  = std::min<uint64_t>(EntriesPerChunk - first, (end - at) >> PageBits);
		auto&      chunk  = Chunk(offset >> ChunkBits);
		if (present) {
			m_words.resize(count);
			for (uint64_t index = 0; index < count; index++) {
				m_words[index] = import.address + (at - import.guest) + (index << PageBits);
			}
			const auto source = m_staging.Copy(m_words.data(), count * sizeof(uint64_t), sizeof(uint64_t));
			chunk.CopyFrom(m_scheduler.Current(), m_staging, source, first * sizeof(uint64_t), count * sizeof(uint64_t), false);
		} else {
			chunk.Fill(first * sizeof(uint64_t), count * sizeof(uint64_t), 0);
		}
		at += count << PageBits;
	}
}

void GuestHostView::WriteEntriesBatch(std::span<const Imported> batch) {
	if (batch.empty()) return;
	if (batch.size() == 1) {
		WriteEntries(batch[0], true);
		return;
	}
	struct EntryRun {
		uint64_t chunk_idx   = 0;
		uint64_t first       = 0;
		size_t   word_offset = 0;
		uint64_t word_count  = 0;
	};
	const uint64_t max_batch_words =
	    std::max<uint64_t>(1, m_staging.Size() / (4 * sizeof(uint64_t)));
	std::vector<EntryRun> runs;
	runs.reserve(batch.size());
	m_words.clear();
	uint64_t run_end = 0;
	for (const auto& import: batch) {
		const auto end = import.guest + import.bytes;
		for (auto at = import.guest; at < end;) {
			const auto offset    = at - m_base;
			const auto chunk_idx = offset >> ChunkBits;
			const auto first     = (offset >> PageBits) & (EntriesPerChunk - 1);
			const auto count     = std::min<uint64_t>(EntriesPerChunk - first, (end - at) >> PageBits);
			(void)Chunk(chunk_idx);
			const auto base_words = m_words.size();
			m_words.resize(base_words + count);
			for (uint64_t index = 0; index < count; index++) {
				m_words[base_words + index] = import.address + (at - import.guest) + (index << PageBits);
			}
			if (!runs.empty() && runs.back().chunk_idx == chunk_idx && at == run_end &&
			    runs.back().word_count + count <= max_batch_words) {
				runs.back().word_count += count;
			} else {
				uint64_t done = 0;
				while (done < count) {
					const auto step = std::min<uint64_t>(count - done, max_batch_words);
					runs.push_back({.chunk_idx   = chunk_idx,
					                .first       = first + done,
					                .word_offset = base_words + done,
					                .word_count  = step});
					done += step;
				}
			}
			at += count << PageBits;
			run_end = at;
		}
	}
	if (runs.empty()) return;
	if (runs.size() == 1) {
		auto&      chunk  = Chunk(runs[0].chunk_idx);
		const auto bytes  = runs[0].word_count * sizeof(uint64_t);
		const auto source = m_staging.Copy(m_words.data() + runs[0].word_offset, bytes, sizeof(uint64_t));
		chunk.CopyFrom(m_scheduler.Current(), m_staging, source, runs[0].first * sizeof(uint64_t), bytes, false);
		m_words.clear();
		return;
	}
	std::vector<vk::BufferMemoryBarrier2> barriers;
	std::vector<vk::BufferCopy>           copies;
	for (size_t begin = 0; begin < runs.size();) {
		size_t   end_run     = begin;
		uint64_t batch_words = 0;
		while (end_run < runs.size() && batch_words + runs[end_run].word_count <= max_batch_words) {
			batch_words += runs[end_run].word_count;
			++end_run;
		}
		const auto total_bytes = batch_words * sizeof(uint64_t);
		const auto source =
		    m_staging.Copy(m_words.data() + runs[begin].word_offset, total_bytes, sizeof(uint64_t));
		auto& command = m_scheduler.Current();
		command.EndRendering();
		barriers.clear();
		for (size_t i = begin; i < end_run; ++i) {
			auto&      chunk      = Chunk(runs[i].chunk_idx);
			const auto handle     = chunk.Handle();
			const auto dst_offset = runs[i].first * sizeof(uint64_t);
			const auto copy_bytes = runs[i].word_count * sizeof(uint64_t);
			const auto dst_end    = dst_offset + copy_bytes;
			if (!barriers.empty() && barriers.back().buffer == handle) {
				const auto lo = std::min<uint64_t>(barriers.back().offset, dst_offset);
				const auto hi = std::max<uint64_t>(barriers.back().offset + barriers.back().size, dst_end);
				barriers.back().offset = lo;
				barriers.back().size   = hi - lo;
			} else {
				barriers.push_back({.srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
				                    .srcAccessMask       = vk::AccessFlagBits2::eMemoryWrite,
				                    .dstStageMask        = vk::PipelineStageFlagBits2::eCopy,
				                    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
				                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				                    .buffer              = handle,
				                    .offset              = dst_offset,
				                    .size                = copy_bytes});
			}
		}
		const auto native = command.Handle();
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
		uint64_t src_cursor = source;
		for (size_t i = begin; i < end_run;) {
			const auto chunk_idx = runs[i].chunk_idx;
			auto&      chunk     = Chunk(chunk_idx);
			copies.clear();
			while (i < end_run && runs[i].chunk_idx == chunk_idx) {
				const auto copy_bytes = runs[i].word_count * sizeof(uint64_t);
				copies.push_back({src_cursor, runs[i].first * sizeof(uint64_t), copy_bytes});
				src_cursor += copy_bytes;
				++i;
			}
			native.copyBuffer(m_staging.Handle(), chunk.Handle(), static_cast<uint32_t>(copies.size()),
			                  copies.data());
		}
		for (auto& after: barriers) {
			after.srcStageMask  = vk::PipelineStageFlagBits2::eCopy;
			after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
			after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
			after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		}
		native.pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
		begin = end_run;
	}
	m_words.clear();
}

void GuestHostView::Publish() {
	Reap();
	PublishArrivals();
}

void GuestHostView::ImportWindowsPendingBatch(std::vector<PendingImport>& pending, std::vector<Imported>& arrivals) {
	if (pending.empty()) return;
	const uint8_t* view        = nullptr;
	uint64_t       guest_bytes = 0;
	uint64_t       view_bytes  = 0;
	const bool     has_view    = LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes);
	const auto     host_bucket = [&](const uint8_t* host, uint64_t span_bytes) -> uint64_t {
		if (!has_view || host < view) return UINT64_MAX;
		const auto off = static_cast<uint64_t>(host - view);
		if (off >= view_bytes) return UINT64_MAX;
		const bool     large   = span_bytes >= WindowsCoalesceSlabBytes;
		const uint64_t granule = large ? PieceBytes : WindowsCoalesceSlabBytes;
		const uint64_t region  = off < guest_bytes ? 0u : (uint64_t {1} << 62u);
		const uint64_t kind    = large ? (uint64_t {1} << 61u) : 0u;
		const uint64_t sub_off = off < guest_bytes ? off : off - guest_bytes;
		return region | kind | (sub_off / granule);
	};
	struct HostRun {
		uint8_t* begin = nullptr;
		uint8_t* end   = nullptr;
		uint64_t guest = 0;
		uint64_t bucket = UINT64_MAX;
		uint64_t limit = PieceBytes;
	};
	std::vector<PendingImport> uncovered;
	std::vector<HostRun>       runs;
	uncovered.reserve(pending.size());
	runs.reserve(pending.size());
	ImportAudit* audit = HostImportAuditEnabled() ? &m_fallback_import_audit : nullptr;
	for (const auto& item: pending) {
		if (item.bytes == 0 || item.host == nullptr) continue;
		if (audit != nullptr) {
			audit->checks.fetch_add(1, std::memory_order_relaxed);
			audit->checked_bytes.fetch_add(item.bytes, std::memory_order_relaxed);
			audit->runs.fetch_add(1, std::memory_order_relaxed);
			audit->run_bytes.fetch_add(item.bytes, std::memory_order_relaxed);
		}
		bool held = false;
		ForEachSource(item.guest, item.bytes, [&](uint64_t, uint64_t, vk::Buffer, uint64_t) { held = true; });
		if (held) {
			Refuse(item.guest, item.bytes, "an import of an earlier mapping still holds its range");
			continue;
		}
		auto*    host  = item.host;
		uint64_t guest = item.guest;
		uint64_t bytes = item.bytes;
		while (bytes != 0) {
			auto piece = std::min(bytes, PieceBytes - (guest & (PieceBytes - 1)));
			const auto clamped = ClampWindowsPiece(host, piece);
			if (clamped == 0) {
				Refuse(guest, piece, "its host pages are not committed");
				host += piece;
				guest += piece;
				bytes -= piece;
				continue;
			}
			piece = clamped;
			Imported import;
			const auto step = Share(host, guest, piece, import);
			if (import.memory) {
				arrivals.push_back(import);
				host += step;
				guest += step;
				bytes -= step;
				continue;
			}
			piece = step;
			uncovered.push_back({.guest = guest, .host = host, .bytes = piece});
			const uint64_t run_limit = piece >= WindowsCoalesceSlabBytes ? PieceBytes : WindowsCoalesceSlabBytes;
			runs.push_back({.begin = host,
			                .end = host + piece,
			                .guest = guest,
			                .bucket = host_bucket(host, piece),
			                .limit = run_limit});
			host += piece;
			guest += piece;
			bytes -= piece;
		}
	}
	if (audit != nullptr) ReportImportAudit();
	if (runs.empty()) return;
	std::sort(runs.begin(), runs.end(), [](const HostRun& a, const HostRun& b) {
		if (a.begin != b.begin) return a.begin < b.begin;
		return a.end < b.end;
	});
	std::vector<HostRun> merged;
	merged.reserve(runs.size());
	for (const auto& run: runs) {
		if (!merged.empty()) {
			auto& back = merged.back();
			if (run.begin <= back.end && run.bucket == back.bucket && run.bucket != UINT64_MAX &&
			    static_cast<uint64_t>(std::max(back.end, run.end) - back.begin) <= back.limit) {
				back.end = std::max(back.end, run.end);
				continue;
			}
		}
		merged.push_back(run);
	}
	std::vector<VkDeviceMemory> created_slabs;
	created_slabs.reserve(merged.size());
	for (const auto& run: merged) {
		auto* cursor = run.begin;
		while (cursor < run.end) {
			const auto avail = ClampWindowsPiece(cursor, static_cast<uint64_t>(run.end - cursor));
			if (avail == 0) break;
			Imported slab;
			if (ImportPiece(cursor, run.guest, avail, {}, slab, audit)) {
				bool installed = false;
				{
					std::lock_guard lock(m_hosted_mutex);
					const auto      next = m_shareable.upper_bound(slab.host);
					const bool      overlaps_next =
					    next != m_shareable.end() && next->first < slab.host + slab.bytes;
					bool overlaps_prev = false;
					if (next != m_shareable.begin()) {
						overlaps_prev = std::prev(next)->second.end > slab.host;
					}
					if (!overlaps_next && !overlaps_prev) {
						const auto mem   = static_cast<VkDeviceMemory>(slab.memory);
						m_hosted[mem]    = {.allocation = slab, .users = 0};
						TrackHostedHostLocked(slab);
						m_shareable[slab.host] = {.memory = mem, .end = slab.host + slab.bytes};
						NoteShareableChangeLocked(slab.host, slab.host + slab.bytes);
						created_slabs.push_back(mem);
						installed = true;
					}
				}
				if (!installed) Destroy(slab);
			}
			cursor += avail;
		}
	}
	for (const auto& item: uncovered) {
		auto*    host  = item.host;
		uint64_t guest = item.guest;
		uint64_t bytes = item.bytes;
		while (bytes != 0) {
			Imported import;
			const auto step = Share(host, guest, bytes, import);
			if (!import.memory) break;
			arrivals.push_back(import);
			host += step;
			guest += step;
			bytes -= step;
		}
	}
	std::vector<Imported> unused;
	{
		std::lock_guard lock(m_hosted_mutex);
		for (const auto mem: created_slabs) {
			const auto found = m_hosted.find(mem);
			if (found == m_hosted.end() || found->second.users != 0) continue;
			const auto at = m_shareable.find(found->second.allocation.host);
			if (at != m_shareable.end() && at->second.memory == mem) {
				const auto* sbegin = at->first;
				const auto* send   = at->second.end;
				m_shareable.erase(at);
				NoteShareableChangeLocked(sbegin, send);
			}
			unused.push_back(found->second.allocation);
			UntrackHostedHostLocked(found->second.allocation);
			m_hosted.erase(found);
		}
	}
	for (auto& slab: unused) Destroy(slab);
}

void GuestHostView::CompactWindowsShareable(std::span<const Imported> added) {
	if (!WindowsViewImports() || added.empty()) return;
	constexpr uint64_t MaxCompactPiece = WindowsCoalesceSlabBytes / 2u;
	bool               has_small       = false;
	for (const auto& imp: added) {
		if (imp.offset == 0 && imp.bytes < MaxCompactPiece) {
			has_small = true;
			break;
		}
	}
	if (!has_small) return;
	const uint8_t* view        = nullptr;
	uint64_t       guest_bytes = 0;
	uint64_t       view_bytes  = 0;
	if (!LibKernel::Memory::GuestViewRange(&view, &guest_bytes, &view_bytes)) return;
	std::vector<std::pair<const uint8_t*, const uint8_t*>> buckets;
	buckets.reserve(added.size());
	for (const auto& imp: added) {
		if (imp.offset != 0 || imp.bytes >= MaxCompactPiece || imp.host == nullptr || imp.host < view) continue;
		const auto off = static_cast<uint64_t>(imp.host - view);
		if (off >= view_bytes) continue;
		const bool           in_guest = off < guest_bytes;
		const uint8_t* const sub_base = in_guest ? view : view + guest_bytes;
		const uint8_t* const sub_end  = in_guest ? view + guest_bytes : view + view_bytes;
		const auto           b_off =
		    Common::AlignDown(static_cast<uint64_t>(imp.host - sub_base), WindowsCoalesceSlabBytes);
		const uint8_t* const b_begin = sub_base + b_off;
		const uint8_t* const b_end   = std::min(sub_end, b_begin + WindowsCoalesceSlabBytes);
		buckets.emplace_back(b_begin, b_end);
	}
	if (buckets.empty()) return;
	std::sort(buckets.begin(), buckets.end());
	buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());

	struct ChainMember {
		VkDeviceMemory memory = {};
		const uint8_t* host   = nullptr;
		uint64_t       bytes  = 0;
		uint64_t       users  = 0;
	};
	struct Candidate {
		const uint8_t*           begin = nullptr;
		uint64_t                 bytes = 0;
		std::vector<ChainMember> members;
	};
	std::vector<Candidate> candidates;
	{
		std::lock_guard lock(m_hosted_mutex);
		for (const auto& [b_begin, b_end]: buckets) {
			std::vector<ChainMember> chain;
			const uint8_t*           chain_begin = nullptr;
			const uint8_t*           chain_end   = nullptr;
			uint64_t                 max_piece   = 0;
			const auto               flush_chain = [&] {
				const auto total = chain_begin != nullptr ? static_cast<uint64_t>(chain_end - chain_begin) : 0u;
				if (chain.size() >= 8u && total >= 2u * max_piece && total <= WindowsCoalesceSlabBytes) {
					candidates.push_back({.begin = chain_begin, .bytes = total, .members = std::move(chain)});
				}
				chain.clear();
				chain_begin = nullptr;
				chain_end   = nullptr;
				max_piece   = 0;
			};
			for (auto it = m_shareable.lower_bound(b_begin); it != m_shareable.end() && it->first < b_end; ++it) {
				if (it->second.end > b_end) {
					flush_chain();
					continue;
				}
				const auto piece_bytes = static_cast<uint64_t>(it->second.end - it->first);
				if (piece_bytes >= MaxCompactPiece) {
					flush_chain();
					continue;
				}
				const auto hosted_it = m_hosted.find(it->second.memory);
				if (hosted_it == m_hosted.end() || hosted_it->second.users == 0 ||
				    hosted_it->second.allocation.backing.owner != 0) {
					flush_chain();
					continue;
				}
				if (!chain.empty() &&
				    (it->first != chain_end ||
				     static_cast<uint64_t>(it->second.end - chain_begin) > WindowsCoalesceSlabBytes)) {
					flush_chain();
				}
				if (chain.empty()) chain_begin = it->first;
				chain_end = it->second.end;
				max_piece = std::max(max_piece, piece_bytes);
				chain.push_back({.memory = it->second.memory,
				                 .host   = it->first,
				                 .bytes  = piece_bytes,
				                 .users  = hosted_it->second.users});
			}
			flush_chain();
		}
	}
	if (candidates.empty()) return;
	ImportAudit* audit = HostImportAuditEnabled() ? &m_fallback_import_audit : nullptr;
	for (const auto& cand: candidates) {
		if (ClampWindowsPiece(cand.begin, cand.bytes) != cand.bytes) continue;
		uint64_t first_guest = 0;
		uint64_t total_users = 0;
		bool     matches     = true;
		{
			std::lock_guard lock(m_mutex);
			for (const auto& member: cand.members) {
				const auto found = m_memory_guests.find(member.memory);
				if (found == m_memory_guests.end() || found->second.size() != member.users) {
					matches = false;
					break;
				}
				if (first_guest == 0 && !found->second.empty()) first_guest = found->second.front();
				total_users += member.users;
			}
		}
		if (!matches || first_guest == 0 || total_users == 0) continue;
		Imported merged;
		if (!ImportPiece(const_cast<uint8_t*>(cand.begin), first_guest, cand.bytes, {}, merged, audit)) continue;
		std::vector<Imported> old_allocs;
		bool                  swapped = false;
		{
			std::lock_guard lock(m_hosted_mutex);
			bool            still_valid = true;
			for (const auto& member: cand.members) {
				const auto hit = m_hosted.find(member.memory);
				const auto sit = m_shareable.find(member.host);
				if (hit == m_hosted.end() || hit->second.users != member.users || sit == m_shareable.end() ||
				    sit->second.memory != member.memory) {
					still_valid = false;
					break;
				}
			}
			if (still_valid) {
				old_allocs.reserve(cand.members.size());
				for (const auto& member: cand.members) {
					const auto sit = m_shareable.find(member.host);
					if (sit != m_shareable.end()) {
						m_shareable.erase(sit);
					}
					auto& hosted = m_hosted.at(member.memory);
					old_allocs.push_back(hosted.allocation);
					hosted.users = 1;
				}
				const auto merged_mem          = static_cast<VkDeviceMemory>(merged.memory);
				m_hosted[merged_mem]           = {.allocation = merged, .users = total_users};
				TrackHostedHostLocked(merged);
				m_shareable[merged.host]       = {.memory = merged_mem, .end = merged.host + merged.bytes};
				NoteShareableChangeLocked(merged.host, merged.host + merged.bytes);
				swapped = true;
			}
		}
		if (!swapped) {
			Destroy(merged);
			continue;
		}
		std::vector<Imported> rewritten;
		rewritten.reserve(total_users);
		{
			std::lock_guard lock(m_mutex);
			auto&           merged_guests = m_memory_guests[static_cast<VkDeviceMemory>(merged.memory)];
			merged_guests.reserve(merged_guests.size() + total_users);
			for (const auto& member: cand.members) {
				const auto git = m_memory_guests.find(member.memory);
				if (git == m_memory_guests.end()) continue;
				for (const auto guest: git->second) {
					const auto iit = m_imports.find(guest);
					if (iit == m_imports.end()) continue;
					auto&      imp = iit->second;
					const auto off = static_cast<uint64_t>(imp.host - merged.host);
					imp.buffer     = merged.buffer;
					imp.memory     = merged.memory;
					imp.offset     = off;
					imp.address    = merged.address + off;
					rewritten.push_back(imp);
					merged_guests.push_back(guest);
				}
				m_memory_guests.erase(git);
			}
		}
		std::ranges::sort(rewritten, {}, &Imported::guest);
		WriteEntriesBatch(rewritten);
		m_generation.fetch_add(1, std::memory_order_release);
		const auto            tick = m_scheduler.CurrentTick();
		std::vector<Imported> pending_destroy;
		pending_destroy.reserve(old_allocs.size());
		for (auto& old_alloc: old_allocs) Retire(old_alloc, tick, &pending_destroy);
		if (!pending_destroy.empty()) {
			uint64_t destroy_bytes = 0;
			for (const auto& import: pending_destroy) destroy_bytes += import.bytes;
			EnqueueDestroy(pending_destroy, destroy_bytes);
		}
	}
}

void GuestHostView::PublishArrivals() {
	if ((!m_arrived.load(std::memory_order_acquire) && !m_publishing.load(std::memory_order_acquire)) ||
	    m_closed.load(std::memory_order_acquire)) {
		return;
	}
	std::unique_lock           publish_lock(m_publish_mutex);
	if (m_closed.load(std::memory_order_acquire)) return;
	std::vector<Imported>      arrivals;
	std::vector<PendingImport> pending;
	{
		std::lock_guard lock(m_mutex);
		if (m_arrivals.empty() && m_pending_imports.empty()) return;
		arrivals.swap(m_arrivals);
		pending.swap(m_pending_imports);
		m_arrival_ranges.ForEach([&](uint64_t b, uint64_t e) { m_publishing_ranges.Add(b, e - b); });
		m_arrival_ranges.Clear();
		m_arrived.store(false, std::memory_order_release);
		m_publishing.store(true, std::memory_order_release);
	}
	if (!pending.empty()) {
		ImportWindowsPendingBatch(pending, arrivals);
	}
	std::vector<Imported> taken;
	std::vector<Imported> late;
	{
		std::lock_guard lock(m_mutex);
		for (auto& import: arrivals) {
#if defined(_WIN32) && !defined(ANYPS5_KYTY_DLL)
			if (import.backing.owner != 0 &&
			    (LibKernel::Memory::FindBackingPointer(import.guest, import.bytes) != import.host ||
			     !ValidateWindowsSparseDirectBacking_nid_no_patch(import.host, import.bytes, import.backing.offset, import.backing.owner))) {
				late.push_back(import);
				continue;
			}
#endif
			bool held = false;
			ForEachSource(import.guest, import.bytes, [&](uint64_t, uint64_t, vk::Buffer, uint64_t) { held = true; });
			if (held) {
				late.push_back(import);
			} else {
				if (m_imports.emplace(import.guest, import).second) {
					m_covered.Add(import.guest, import.bytes);
					TrackGuestMemoryLocked(import);
				}
				taken.push_back(import);
			}
		}
		m_publishing_ranges.Clear();
		m_publishing.store(false, std::memory_order_release);
	}
	for (auto& import: late) {
		Refuse(import.guest, import.bytes, "an import of an earlier mapping still holds its range");
		Destroy(import);
	}
	std::ranges::sort(taken, {}, &Imported::guest);
	WriteEntriesBatch(taken);
	for (const auto& import: taken) m_stats.bytes += import.bytes;
	if (!taken.empty()) {
		m_generation.fetch_add(1, std::memory_order_release);
		CompactWindowsShareable(taken);
		publish_lock.unlock();
		TrimRetired();
	}
}

void GuestHostView::Retire(Imported& import, uint64_t tick, std::vector<Imported>* pending_destroy) {
	Seal(import);
	if (!m_reached.load(std::memory_order_acquire)) {
		if (WindowsViewImports() && import.alias == nullptr) {
			Destroy(import);
			return;
		}
		if (ReleaseOwnership(import)) {
			if (pending_destroy != nullptr) {
				pending_destroy->push_back(import);
			} else {
				const uint64_t bytes = import.bytes;
				EnqueueDestroy(std::span<Imported>(&import, 1), bytes);
			}
			import = {};
		}
		return;
	}
	{
		std::lock_guard lock(m_mutex);
		m_retired.emplace_back(tick, import);
		m_retired_bytes += import.bytes;
	}
	m_retiring.fetch_add(1, std::memory_order_release);
	m_stats.retired++;
	import = {};
}

void GuestHostView::ReaperLoop() {
	std::vector<Imported> batch;
	for (;;) {
		uint64_t batch_bytes = 0;
		{
			std::unique_lock lock(m_destroy_mutex);
			m_destroy_cv.wait(lock, [&] { return m_reaper_stop || !m_destroy_queue.empty(); });
			if (m_destroy_queue.empty()) {
				if (m_reaper_stop) return;
				continue;
			}
			batch.swap(m_destroy_queue);
			m_reaper_busy = true;
		}
		for (auto& import: batch) {
			batch_bytes += import.bytes;
			DestroyResources(import);
		}
		batch.clear();
		{
			std::lock_guard lock(m_destroy_mutex);
			m_destroy_pending_bytes.fetch_sub(batch_bytes, std::memory_order_release);
			m_reaper_busy = false;
			if (m_destroy_queue.empty()) m_destroy_done_cv.notify_all();
		}
	}
}

void GuestHostView::DrainReaper() {
	std::unique_lock lock(m_destroy_mutex);
	m_destroy_done_cv.wait(lock, [&] { return m_destroy_queue.empty() && !m_reaper_busy; });
}

void GuestHostView::StopReaper() {
	std::thread thread;
	std::vector<Imported> leftover;
	uint64_t leftover_bytes = 0;
	{
		std::lock_guard lock(m_destroy_mutex);
		m_reaper_stop = true;
		if (m_reaper.joinable()) thread = std::move(m_reaper);
	}
	m_destroy_cv.notify_all();
	if (thread.joinable()) thread.join();
	{
		std::lock_guard lock(m_destroy_mutex);
		leftover.swap(m_destroy_queue);
		for (const auto& import: leftover) leftover_bytes += import.bytes;
		if (leftover_bytes != 0) m_destroy_pending_bytes.fetch_sub(leftover_bytes, std::memory_order_release);
		m_destroy_done_cv.notify_all();
	}
	for (auto& import: leftover) DestroyResources(import);
}

void GuestHostView::EnqueueDestroy(std::span<Imported> imports, uint64_t bytes) {
	if (imports.empty()) return;
	bool inline_destroy = false;
	{
		std::lock_guard lock(m_destroy_mutex);
		if (m_reaper_stop || m_closed.load(std::memory_order_acquire)) {
			inline_destroy = true;
		} else {
			m_destroy_queue.insert(m_destroy_queue.end(), imports.begin(), imports.end());
			m_destroy_pending_bytes.fetch_add(bytes, std::memory_order_release);
			if (!m_reaper.joinable()) {
				m_reaper = std::thread([this] { ReaperLoop(); });
			}
		}
	}
	if (inline_destroy) {
		for (auto& import: imports) DestroyResources(import);
	} else {
		m_destroy_cv.notify_one();
	}
}

void GuestHostView::Reap() {
	if (m_retiring.load(std::memory_order_acquire) == 0) return;
	std::lock_guard publish_lock(m_publish_mutex);
	if (m_closed.load(std::memory_order_acquire)) return;
	std::vector<Imported> done;
	{
		std::lock_guard lock(m_mutex);
		while (!m_retired.empty() && m_scheduler.IsFree(m_retired.front().first)) {
			m_retired_bytes -= m_retired.front().second.bytes;
			done.push_back(m_retired.front().second);
			m_retired.pop_front();
		}
	}
	if (done.empty()) return;
	m_retiring.fetch_sub(done.size(), std::memory_order_release);
	std::vector<Imported> to_destroy;
	to_destroy.reserve(done.size());
	uint64_t destroy_bytes = 0;
	for (auto& import: done) {
		if (ReleaseOwnership(import)) {
			destroy_bytes += import.bytes;
			to_destroy.push_back(import);
		}
	}
	EnqueueDestroy(to_destroy, destroy_bytes);
}

bool GuestHostView::WaitTick(uint64_t tick) {
	if (tick == 0 || m_scheduler.IsFree(tick)) return true;
	if (tick < m_scheduler.CurrentTick() || m_scheduler.Active()) {
		m_scheduler.Wait(tick);
		return true;
	}
	if (const auto submitted = m_scheduler.CurrentTick() - 1; submitted != 0 && !m_scheduler.IsFree(submitted)) {
		m_scheduler.Wait(submitted);
	}
	return m_scheduler.IsFree(tick);
}

void GuestHostView::TrimRetired() {
	for (;;) {
		uint64_t oldest = 0;
		bool     drain  = false;
		{
			std::lock_guard lock(m_mutex);
			const auto pending = m_destroy_pending_bytes.load(std::memory_order_acquire);
			if (m_retired_bytes + pending <= RetiredBytesLimit) return;
			if (m_retired.empty()) {
				drain = pending != 0;
			} else {
				oldest = m_retired.front().first;
			}
		}
		if (drain) {
			DrainReaper();
			return;
		}
		const bool freed = WaitTick(oldest);
		Reap();
		if (!freed) {
			if (m_destroy_pending_bytes.load(std::memory_order_acquire) != 0) DrainReaper();
			return;
		}
	}
}

void GuestHostView::Forget(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0 || vaddr >= m_base + m_size || UINT64_MAX - vaddr < size || vaddr + size <= m_base) return;
	const auto begin = Common::AlignDown(std::max(vaddr, m_base), PageSize);
	const auto end   = Common::AlignUp(std::min(vaddr + size, m_base + m_size), PageSize);
	bool       has_ready_arrivals = false;
	{
		std::lock_guard lock(m_mutex);
		if (!m_pending_imports.empty()) {
			std::vector<PendingImport> kept;
			kept.reserve(m_pending_imports.size());
			bool changed = false;
			for (const auto& item: m_pending_imports) {
				const auto item_end = item.guest + item.bytes;
				if (item_end <= begin || item.guest >= end) {
					kept.push_back(item);
					continue;
				}
				changed = true;
				if (item.guest < begin) {
					kept.push_back({.guest = item.guest, .host = item.host, .bytes = begin - item.guest});
				}
				if (item_end > end) {
					const auto delta = end - item.guest;
					kept.push_back({.guest = end, .host = item.host + delta, .bytes = item_end - end});
				}
			}
			if (changed) {
				m_pending_imports.swap(kept);
				m_arrival_ranges.Subtract(begin, end - begin);
				m_arrived.store(!m_arrivals.empty() || !m_pending_imports.empty(), std::memory_order_release);
			}
		}
		has_ready_arrivals = !m_arrivals.empty() || m_publishing.load(std::memory_order_acquire);
	}
	if (has_ready_arrivals) PublishArrivals();
	std::vector<Imported> doomed;
	{
		std::lock_guard lock(m_mutex);
		DropHolesLocked(begin, end);
		auto at = m_imports.upper_bound(begin);
		if (at != m_imports.begin() && std::prev(at)->second.guest + std::prev(at)->second.bytes > begin) --at;
		while (at != m_imports.end() && at->first < end) {
			doomed.push_back(at->second);
			m_covered.Subtract(at->second.guest, at->second.bytes);
			UntrackGuestMemoryLocked(at->second);
			at = m_imports.erase(at);
		}
	}
	if (doomed.empty()) return;
	std::vector<Imported> split_kept;
	std::vector<Imported> fallback_doomed;
	uint64_t              split_removed_bytes = 0;
	for (auto& import: doomed) {
		const bool has_left  = import.guest < begin;
		const bool has_right = import.guest + import.bytes > end;
		bool       sliced    = false;
		if ((has_left || has_right) && import.backing.owner == 0 && !WindowsViewImports() && import.memory) {
			std::lock_guard lock(m_hosted_mutex);
			const auto      found = m_hosted.find(static_cast<VkDeviceMemory>(import.memory));
			if (found != m_hosted.end()) {
				const auto at = m_shareable.find(found->second.allocation.host);
				if (at != m_shareable.end() && at->second.memory == found->first) {
					const auto* share_begin = at->first;
					const auto* share_end   = at->second.end;
					m_shareable.erase(at);
					NoteShareableChangeLocked(share_begin, share_end);
				}
				if (has_left && has_right) found->second.users++;
				sliced = true;
			}
		}
		if (!sliced) {
			fallback_doomed.push_back(import);
			continue;
		}
		const auto cut_begin = std::max(import.guest, begin);
		const auto cut_end   = std::min(import.guest + import.bytes, end);
		WriteZeroRange(cut_begin, cut_end);
		split_removed_bytes += cut_end - cut_begin;
		if (has_left) {
			Imported left;
			left.buffer  = import.buffer;
			left.memory  = import.memory;
			left.address = import.address;
			left.offset  = import.offset;
			left.guest   = import.guest;
			left.host    = import.host;
			left.bytes   = begin - import.guest;
			split_kept.push_back(left);
		}
		if (has_right) {
			const auto delta = end - import.guest;
			Imported   right;
			right.buffer  = import.buffer;
			right.memory  = import.memory;
			right.address = import.address + delta;
			right.offset  = import.offset + delta;
			right.guest   = end;
			right.host    = import.host + delta;
			right.bytes   = import.guest + import.bytes - end;
			split_kept.push_back(right);
		}
	}
	m_stats.bytes -= split_removed_bytes;
	for (const auto& import: fallback_doomed) {
		WriteEntries(import, false);
		m_stats.bytes -= import.bytes;
	}
	m_generation.fetch_add(1, std::memory_order_release);
	m_gap_generation.fetch_add(1, std::memory_order_release);
	if (m_reached.load(std::memory_order_acquire) && m_store_tick != 0 && !m_scheduler.IsFree(m_store_tick)) {
		(void)WaitTick(m_store_tick);
		m_stats.waits++;
	}
	const auto            tick = m_scheduler.CurrentTick();
	std::vector<Imported> reimported;
	std::vector<Imported> pending_destroy;
	pending_destroy.reserve(fallback_doomed.size());
	for (auto& import: fallback_doomed) {
		auto* const host  = import.host;
		const auto  guest = import.guest;
		const auto  bytes = import.bytes;
		auto backing = import.backing;
		Retire(import, tick, &pending_destroy);
		if (guest < begin) ImportRun(host, guest, begin - guest, reimported, backing);
		if (guest + bytes > end) {
			if (backing.owner != 0) backing.offset += end - guest;
			ImportRun(host + (end - guest), end, guest + bytes - end, reimported, backing);
		}
	}
	if (!pending_destroy.empty()) {
		uint64_t destroy_bytes = 0;
		for (const auto& import: pending_destroy) destroy_bytes += import.bytes;
		EnqueueDestroy(pending_destroy, destroy_bytes);
	}
	{
		std::lock_guard lock(m_mutex);
		for (const auto& import: split_kept) {
			if (m_imports.emplace(import.guest, import).second) {
				m_covered.Add(import.guest, import.bytes);
				TrackGuestMemoryLocked(import);
			}
		}
		for (const auto& import: reimported) {
			if (m_imports.emplace(import.guest, import).second) {
				m_covered.Add(import.guest, import.bytes);
				TrackGuestMemoryLocked(import);
			}
		}
	}
	for (const auto& import: reimported) {
		WriteEntries(import, true);
		m_stats.bytes += import.bytes;
	}
	TrimRetired();
}

}
