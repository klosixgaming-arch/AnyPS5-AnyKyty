#include "kernel/memory.h"

#include "MemoryShim.hpp"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "prx/libc/include/Shutdown.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace Libs::LibKernel::Memory {

static std::atomic<Graphics::RenderContext*> g_gpu_resources {nullptr};

static Graphics::RenderContext* LoadGpuResources() noexcept {
	return g_gpu_resources.load(std::memory_order_acquire);
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

static bool AdmitGpuRange(uint64_t address, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr) return true;
	return Graphics::AdmitGuestMapping(address, size, [resources](uint64_t start, uint64_t bytes) {
		return resources->AdmitMemory(start, bytes);
	});
}

static void CancelGpuAdmission(uint64_t address, uint64_t size) {
	if (auto* resources = LoadGpuResources(); resources != nullptr && IsGpuAddressRange(address, size)) {
		resources->CancelMemoryAdmission(address, size);
	}
}

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, size)) return;
	resources->MapMemory(vaddr, size);
}

static void UnmapGpuRange(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr) return;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	Graphics::ForEachGpuUnmap(vaddr, size, [&](uint64_t start, uint64_t bytes) { ranges.emplace_back(start, bytes); });
	if (!ranges.empty()) resources->UnmapMemoryRanges(ranges);
}

static void UnmapGpuRanges(const std::pair<uint64_t, uint64_t>* raw, std::size_t count) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || raw == nullptr || count == 0) return;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.reserve(count);
	for (std::size_t index = 0; index < count; ++index) {
		Graphics::ForEachGpuUnmap(raw[index].first, raw[index].second,
		                          [&](uint64_t start, uint64_t bytes) { ranges.emplace_back(start, bytes); });
	}
	if (!ranges.empty()) resources->UnmapMemoryRanges(ranges);
}

bool TryPrepareHostWrite(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) && resources->InvalidateMemory(vaddr, size);
}

bool TryPrepareHostOverwrite(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) && resources->InvalidateMemoryForWrite(vaddr, size);
}

bool TryPrepareHostImageWrite(uint64_t vaddr, uint64_t size) {
	return TryPrepareHostWrite(vaddr, size);
}

void NoteGameFree(uint64_t vaddr, uint64_t size) {
	uint64_t first = 0;
	uint64_t end = 0;
	if (auto* resources = LoadGpuResources();
	    resources != nullptr && size != 0 && IsGpuAddressRange(vaddr, size) && resources->WatchedSpan(vaddr, size, &first, &end)) {
		resources->FreedByGame(vaddr, size);
	}
}

void DropHotReadsBacking(uint64_t, uint64_t) {}

void PrepareEmulatorWrite(uint64_t vaddr, uint64_t size) noexcept {
	if (auto* resources = LoadGpuResources(); resources != nullptr) {
		resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
	}
}

void NoteEmulatorWrite(uint64_t vaddr, uint64_t size) {
	if (auto* resources = LoadGpuResources(); resources != nullptr) {
		resources->GetBufferCache().NoteHostWrite(vaddr, size);
		resources->GetTextureCache().NoteMetadataWrite(vaddr, size);
		resources->GetStrictWatch().InvalidateMemory(vaddr, size);
		resources->GetUniformBacking().InvalidateMemory(vaddr, size, true);
	}
	Graphics::Scout::NoteHostWriteIfOn(vaddr, size);
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	PrepareEmulatorWrite(vaddr, size);
	const bool written = Shim::TryWriteBackedRuns(vaddr, data, size);
	if (written) NoteEmulatorWrite(vaddr, size);
	return written;
}

bool TryWriteBackingQwords(uint64_t vaddr, const uint64_t* values, uint32_t count, uint64_t stride) {
	uint64_t span = 0;
	if (count != 0 && !(count > 1u && stride > (UINT64_MAX - sizeof(uint64_t)) / uint64_t {count - 1u})) {
		span = uint64_t {count - 1u} * stride + sizeof(uint64_t);
		PrepareEmulatorWrite(vaddr, span);
	}
	const bool written = Shim::TryWriteBackedQwords(vaddr, values, count, stride);
	if (written && span != 0) NoteEmulatorWrite(vaddr, span);
	return written;
}

static bool IsGpuCleanBacking(uint64_t vaddr, uint64_t size) {
	if (auto* resources = LoadGpuResources(); resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		auto& buffers = resources->GetBufferCache();
		if (!Graphics::GuestGpu::IsGpuThread() || (buffers.MayBeGpuModified(vaddr, size) && buffers.HasGpuDirtyBytes(vaddr, size)) ||
		    resources->GetTextureCache().IsRegionGpuModified(vaddr, size)) {
			return false;
		}
	}
	return true;
}

bool TryReadGpuCleanBacking(uint64_t vaddr, void* data, uint64_t size) {
	return IsGpuCleanBacking(vaddr, size) && TryReadBacking(vaddr, data, size);
}

bool GpuCleanBackingEquals(uint64_t vaddr, const void* expected, uint64_t size, bool (*equal)(const void*, const void*, uint64_t)) {
	if (!IsGpuCleanBacking(vaddr, size)) return false;
	if (const void* backing = FindBackingPointer(vaddr, size); backing != nullptr) {
		return equal != nullptr ? equal(backing, expected, size) : std::memcmp(backing, expected, size) == 0;
	}
	constexpr uint64_t PieceSize = 4096;
	std::array<uint8_t, PieceSize> bytes;
	for (uint64_t offset = 0; offset < size; offset += PieceSize) {
		const auto length = std::min(size - offset, PieceSize);
		if (!TryReadBacking(vaddr + offset, bytes.data(), length) ||
		    std::memcmp(bytes.data(), static_cast<const uint8_t*>(expected) + offset, length) != 0) {
			return false;
		}
	}
	return size != 0;
}

uint64_t WatchStrictRead(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) ? resources->GetStrictWatch().Watch(vaddr, size) : 0;
}

bool GpuCleanBackingEqualsSince(uint64_t vaddr, const void* expected, uint64_t size, uint64_t version, bool (*equal)(const void*, const void*, uint64_t)) {
	auto* resources = LoadGpuResources();
	if (version != 0 && resources != nullptr) {
		if (!IsGpuCleanBacking(vaddr, size)) return false;
		if (resources->GetStrictWatch().UnchangedSince(version)) {
			return true;
		}
	}
	const auto* backing = static_cast<const uint8_t*>(FindBackingPointer(vaddr, size));
	if (version == 0 || backing == nullptr || resources == nullptr) return GpuCleanBackingEquals(vaddr, expected, size, equal);
	if (!IsGpuCleanBacking(vaddr, size)) return false;
	thread_local std::vector<std::pair<uint64_t, uint64_t>> runs;
	resources->GetStrictWatch().Changed(vaddr, size, version, runs);
	const auto* recorded = static_cast<const uint8_t*>(expected);
	for (const auto& [offset, bytes] : runs) {
		if (equal != nullptr ? !equal(backing + offset, recorded + offset, bytes) : std::memcmp(backing + offset, recorded + offset, bytes) != 0) {
			return false;
		}
	}
	return true;
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (auto* resources = LoadGpuResources(); resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) return false;
		auto& buffers = resources->GetBufferCache();
		if (buffers.HasGpuDirtyBytes(vaddr, size)) {
			if (buffers.TryReadMirroredGpuWrites(vaddr, data, size)) return true;
			buffers.ReadMemory(vaddr, size);
		}
	}
	return TryReadBacking(vaddr, data, size);
}

bool GuestRangeWatched(uint64_t vaddr, uint64_t size) {
	uint64_t first = 0;
	uint64_t end = 0;
	auto*    resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) && resources->WatchedSpan(vaddr, size, &first, &end);
}

bool MayBeGpuWritten(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) && resources->GetBufferCache().MayBeGpuModified(vaddr, size);
}

bool HasGpuWrittenBytes(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && IsGpuAddressRange(vaddr, size) && Graphics::GuestGpu::IsGpuThread() &&
	       resources->GetBufferCache().MayBeGpuModified(vaddr, size) && resources->GetBufferCache().HasGpuDirtyBytes(vaddr, size);
}

bool MayFaultOnGpuRead(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, size)) return false;
	auto& buffers = resources->GetBufferCache();
	return buffers.MayBeGpuModified(vaddr, size) && buffers.IsRegionGpuModified(vaddr, size);
}

bool MayHaveGpuBytesAhead(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, size)) return false;
	auto& buffers = resources->GetBufferCache();
	if (!buffers.MayBeGpuModified(vaddr, size) || !buffers.IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	return !buffers.NoGpuBytesNow(vaddr, size) ||
	       resources->GetTextureCache().MayHoldGpuModifiedImages(vaddr, size);
}

bool ReplayableGpuRead(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, size)) return false;
	auto& buffers = resources->GetBufferCache();
	return buffers.MayBeGpuModified(vaddr, size) && buffers.IsRegionGpuModified(vaddr, size) && buffers.NoGpuBytesNow(vaddr, size) &&
	       !resources->GetTextureCache().IsRegionGpuModified(vaddr, size);
}

bool CanRetireReplayedGpuRead(uint64_t vaddr) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, 1)) return true;
	return resources->GetBufferCache().CanRetireReplayPage(vaddr);
}

void NoteReplayedGpuRead() {
	Graphics::BufferCache::NoteReplayedRead();
}

void NoteHotReplayedGpuRead(uint64_t vaddr) {
	if (auto* resources = LoadGpuResources(); resources != nullptr && IsGpuAddressRange(vaddr, 1)) {
		resources->GetBufferCache().NoteHotReplayPage(vaddr);
	}
}

bool ReplayableGpuWrite(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && size != 0 && IsGpuAddressRange(vaddr, size) && resources->PrepareReplayedWrite(vaddr, size);
}

void PublishReplayedGpuWrite(uint64_t vaddr, uint64_t size) {
	if (auto* resources = LoadGpuResources(); resources != nullptr) resources->PublishReplayedWrite(vaddr, size);
}

bool TextureGpuModified(uint64_t vaddr, uint64_t size) {
	auto* resources = LoadGpuResources();
	return resources != nullptr && resources->GetTextureCache().IsRegionGpuModified(vaddr, size);
}

void AllowReplayAfterReadback(uint8_t load_size) {
	Graphics::BufferCache::AllowReplayAfterReadback(load_size);
}

bool TakeReplayAfterReadback(uint64_t* begin, uint64_t* end, const uint8_t** copied) {
	return Graphics::BufferCache::TakeReplayAfterReadback(begin, end, copied);
}

void FinishReplayAfterReadback(bool replayed) {
	Graphics::BufferCache::NoteReplayAfterReadback(replayed);
	if (auto* resources = LoadGpuResources(); !replayed && resources != nullptr) {
		resources->GetBufferCache().WaitReadbackRelease();
	}
}

bool TryReadAroundGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(vaddr, size) || !Graphics::GuestGpu::IsGpuThread()) return false;
	auto& buffers = resources->GetBufferCache();
	if (!buffers.MayBeGpuModified(vaddr, size) || !buffers.IsRegionGpuModified(vaddr, size) || resources->GetTextureCache().IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	if (buffers.HasGpuDirtyBytes(vaddr, size)) return buffers.TryReadMirroredGpuWrites(vaddr, data, size);
	return TryReadBacking(vaddr, data, size);
}

namespace {

struct AheadAroundCounters {
	std::atomic<uint64_t> read {0};
	std::atomic<uint64_t> gpu_bytes {0};
	std::atomic<uint64_t> image_page {0};
};

AheadAroundCounters g_ahead_around;

}

const uint8_t* FindAheadAroundBackingPage(uint64_t vaddr) {
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr & ~(PageSize - 1);
	if (LoadGpuResources() == nullptr || !IsGpuAddressRange(page, PageSize)) return nullptr;
	return static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
}

bool TryReadAroundGpuWritesAhead(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing) {
	auto* resources = LoadGpuResources();
	if (page_backing == nullptr || resources == nullptr || ((vaddr ^ (vaddr + size - 1)) & ~uint64_t {0xfff}) != 0) {
		return false;
	}
	auto& textures = resources->GetTextureCache();
	if (textures.MayHoldGpuModifiedImages(vaddr, size)) {
		const auto modified = textures.TryIsRegionGpuModified(vaddr, size);
		if (!modified.has_value() || *modified) {
			g_ahead_around.image_page.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	auto& buffers = resources->GetBufferCache();
	if (!buffers.NoGpuBytesNow(vaddr, size)) {
		if (buffers.TryReadAheadMirrored(vaddr, data, size)) {
			g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
		g_ahead_around.gpu_bytes.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
	g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
	return true;
}

AheadAroundReads TakeAheadAroundReads() {
	return {.read       = g_ahead_around.read.exchange(0, std::memory_order_relaxed),
	        .gpu_bytes  = g_ahead_around.gpu_bytes.exchange(0, std::memory_order_relaxed),
	        .image_page = g_ahead_around.image_page.exchange(0, std::memory_order_relaxed)};
}

const uint8_t* FindAroundBackingPage(uint64_t vaddr) {
	constexpr uint64_t PageSize = 4096;
	const auto page = vaddr & ~(PageSize - 1);
	auto*      resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(page, PageSize) || !Graphics::GuestGpu::IsGpuThread()) return nullptr;
	auto& buffers = resources->GetBufferCache();
	if (!buffers.MayBeGpuModified(page, PageSize) || !buffers.IsRegionGpuModified(page, PageSize) || resources->GetTextureCache().IsRegionGpuModified(page, PageSize)) {
		return nullptr;
	}
	return static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
}

AroundBackingPage QueryAroundBackingPage(uint64_t vaddr) {
	constexpr uint64_t PageSize = 4096;
	const auto page = vaddr & ~(PageSize - 1);
	auto*      resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(page, PageSize)) return {};
	auto& buffers = resources->GetBufferCache();
	if (!buffers.MayBeGpuModified(page, PageSize) || !buffers.IsRegionGpuModified(page, PageSize)) {
		return {};
	}
	if (!Graphics::GuestGpu::IsGpuThread() || resources->GetTextureCache().IsRegionGpuModified(page, PageSize)) {
		return {.gpu_owned = true, .gpu_clean = false, .backing = nullptr};
	}
	const auto* backing = static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
	const bool  clean   = backing != nullptr && !buffers.HasGpuDirtyBytes(page, PageSize);
	return {.gpu_owned = true, .gpu_clean = clean, .backing = backing};
}

AroundBackingEpoch CurrentAroundBackingEpoch() noexcept {
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !Graphics::GuestGpu::IsGpuThread()) {
		return {};
	}
	return {.backing         = BackingEpoch(),
	        .gpu_write       = resources->GetBufferCache().GpuWriteGeneration(),
	        .gpu_clean       = Graphics::RegionManager::GpuCleanEpoch(),
	        .texture_gpu_mod = resources->GetTextureCache().GpuModifiedEpoch(),
	        .valid           = true};
}

bool TryReadAroundGpuWritesAheadLine(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing,
                                     bool& line_clean) {
	line_clean = false;
	auto* resources = LoadGpuResources();
	if (page_backing == nullptr || resources == nullptr || ((vaddr ^ (vaddr + size - 1)) & ~uint64_t {0xfff}) != 0) {
		return false;
	}
	const uint64_t line_base = vaddr & ~uint64_t {63u};
	const bool     same_line = ((vaddr ^ (vaddr + size - 1)) >> 6u) == 0;
	auto&          textures  = resources->GetTextureCache();
	auto&          buffers   = resources->GetBufferCache();
	if (same_line && !textures.MayHoldGpuModifiedImages(line_base, 64u)) {
		if (buffers.NoGpuBytesNow(line_base, 64u)) {
			line_clean = true;
			std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
			g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
		if (!buffers.NoGpuBytesNow(vaddr, size)) {
			if (buffers.TryReadAheadMirrored(vaddr, data, size)) {
				g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
				return true;
			}
			g_ahead_around.gpu_bytes.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
		g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	return TryReadAroundGpuWritesAhead(vaddr, data, size, page_backing);
}

bool TryReadAroundGpuWritesOnPage(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing) {
	auto* resources = LoadGpuResources();
	if (resources == nullptr) return false;
	auto& buffers = resources->GetBufferCache();
	if (buffers.HasGpuDirtyBytes(vaddr, size)) return buffers.TryReadMirroredGpuWrites(vaddr, data, size);
	std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
	return true;
}

bool TryReadAroundGpuWritesOnPageLine(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing,
                                      bool& line_clean) {
	line_clean = false;
	auto* resources = LoadGpuResources();
	if (resources == nullptr) return false;
	if (size != 0 && ((vaddr ^ (vaddr + size - 1)) >> 6u) == 0) {
		const uint64_t line_base = vaddr & ~uint64_t {63u};
		auto&          buffers   = resources->GetBufferCache();
		if (!buffers.HasGpuDirtyBytes(line_base, 64u)) {
			line_clean = true;
			std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
			return true;
		}
	}
	return TryReadAroundGpuWritesOnPage(vaddr, data, size, page_backing);
}

[[noreturn]] static void RequiredBackingWriteFailed(uint64_t vaddr, uint64_t size) noexcept {
	Shim::Fail("KytyShim memory: required backing write failed, addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr, size);
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) RequiredBackingWriteFailed(vaddr, size);
}

bool WriteDeferredReadbackBacking(uint64_t vaddr, const void* data, uint64_t size,
                                   const std::atomic<bool>& renderer_closing) noexcept {
	if (TryWriteBacking(vaddr, data, size)) return true;
	if (renderer_closing.load(std::memory_order_acquire) || LibcShutdownToken_nid_postfix().stop_requested()) return false;
	RequiredBackingWriteFailed(vaddr, size);
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) return;
	if (auto* resources = LoadGpuResources(); resources != nullptr) {
		(void)resources->InvalidateMemory(vaddr, size);
	}
}

#if defined(ANYPS5_KYTY)
namespace {

Graphics::ShaderRecompiler::IR::SrtWalkerPage WalkerGuestPage(uint64_t address, bool ahead, const uint8_t*& backing) {
	constexpr uint64_t PageSize = 4096;
	backing = nullptr;
	const auto page = address & ~(PageSize - 1);
	if (!ahead && Graphics::PipelineCache::HasExecuteGuestWrite(page, PageSize)) {
		backing = FindAroundBackingPage(address);
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
	}
	auto* resources = LoadGpuResources();
	if (resources == nullptr || !IsGpuAddressRange(page, PageSize)) {
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
	}
	auto& buffers = resources->GetBufferCache();
	if (!buffers.MayBeGpuModified(page, PageSize) || !buffers.IsRegionGpuModified(page, PageSize)) {
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
	}
	if (!Graphics::GuestGpu::IsGpuThread()) {
		if (!ahead) return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
		backing = static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
		if (backing != nullptr &&
		    !resources->GetTextureCache().MayHoldGpuModifiedImages(page, PageSize) &&
		    buffers.NoGpuBytesNow(page, PageSize)) {
			g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
			return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Backing;
		}
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
	}
	if (ahead) {
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
	}
	if (resources->GetTextureCache().IsRegionGpuModified(page, PageSize)) {
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
	}
	backing = static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
	return backing != nullptr && !buffers.HasGpuDirtyBytes(page, PageSize)
	           ? Graphics::ShaderRecompiler::IR::SrtWalkerPage::Backing
	           : Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
}

bool WalkerGuestRead(uint64_t address, uint32_t& value, bool ahead, const uint8_t* backing) {
	if (ahead) return TryReadAroundGpuWritesAhead(address, &value, sizeof(value), backing);
	if (Graphics::PipelineCache::ReadExecuteGuestWord(address, value)) return true;
	if (backing != nullptr) return TryReadAroundGpuWritesOnPage(address, &value, sizeof(value), backing);
	return TryReadAroundGpuWrites(address, &value, sizeof(value));
}

bool WalkerGuestReadLine(uint64_t address, uint32_t& value, bool ahead, const uint8_t* backing, bool& line_clean) {
	line_clean = false;
	if (ahead) return TryReadAroundGpuWritesAheadLine(address, &value, sizeof(value), backing, line_clean);
	if (Graphics::PipelineCache::ReadExecuteGuestWord(address, value)) return true;
	if (backing != nullptr) {
		const uint64_t line_base = address & ~uint64_t {63u};
		if (!Graphics::PipelineCache::HasExecuteGuestWrite(line_base, 64u)) {
			return TryReadAroundGpuWritesOnPageLine(address, &value, sizeof(value), backing, line_clean);
		}
		return TryReadAroundGpuWritesOnPage(address, &value, sizeof(value), backing);
	}
	return TryReadAroundGpuWrites(address, &value, sizeof(value));
}

bool WalkerGuestReadLineNonBlocking(uint64_t address, uint32_t& value, const uint8_t* backing, bool& line_clean) {
	line_clean = false;
	if (Graphics::PipelineCache::ReadExecuteGuestWord(address, value)) return true;
	auto* resources = LoadGpuResources();
	if (backing == nullptr || resources == nullptr) return false;
	if (resources->GetTextureCache().IsRegionGpuModified(address, sizeof(value))) return false;
	auto&          buffers   = resources->GetBufferCache();
	const uint64_t line_base = address & ~uint64_t {63u};
	if (!Graphics::PipelineCache::HasExecuteGuestWrite(line_base, 64u) &&
	    !buffers.HasGpuDirtyBytes(line_base, 64u) &&
	    !resources->GetTextureCache().IsRegionGpuModified(line_base, 64u)) {
		line_clean = true;
		std::memcpy(&value, backing + (address & 0xfffu), sizeof(value));
		return true;
	}
	if (buffers.HasGpuDirtyBytes(address, sizeof(value))) return false;
	std::memcpy(&value, backing + (address & 0xfffu), sizeof(value));
	return true;
}

}
#endif

bool IsGpuResourcesInstalled(const Graphics::RenderContext* resources) noexcept {
	return resources != nullptr && LoadGpuResources() == resources;
}

void InstallGpuResources(Graphics::RenderContext* resources) {
	if (resources != nullptr && LoadGpuResources() != nullptr) Shim::Fail("KytyShim memory: InstallGpuResources called twice\n");
	if (resources == nullptr) Shim::SetGpuRangeHooks(nullptr, nullptr);
	g_gpu_resources.store(resources, std::memory_order_release);
	if (resources != nullptr && !Shim::SetGpuRangeHooks(&MapGpuRange, &UnmapGpuRange, &AdmitGpuRange, &CancelGpuAdmission, &UnmapGpuRanges)) {
		g_gpu_resources.store(nullptr, std::memory_order_release);
		Shim::RefuseGpuMappings();
	}
#if defined(ANYPS5_KYTY)
	if (resources != nullptr) {
		Graphics::ShaderRecompiler::IR::SetSrtWalkerGuestMemory(
		    {&WalkerGuestPage, &WalkerGuestRead, &WalkerGuestReadLine, &WalkerGuestReadLineNonBlocking});
	}
#endif
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	auto* resources = LoadGpuResources();
	return resources != nullptr && resources->HandleFault(access, fault_vaddr);
}

}
