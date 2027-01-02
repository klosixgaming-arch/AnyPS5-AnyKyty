#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/cacheGcHistory.h"
#include "graphics/host_gpu/renderer/cache/gpuBufferInvalidation.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/settledMetadata.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <optional>
#include <array>
#include <atomic>
#include <bitset>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace RunReport {
enum class NullImageCause : uint8_t;
}

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class TextureCache;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, ImageId id);
bool Resolve(TextureCache& cache, ImageId cached, ImageId merged);
}

class GuestPageFilter final {
public:
	static constexpr uint32_t PageBits      = 20u;
	static constexpr uint32_t PageBuckets   = 16384u;
	static constexpr uint64_t MaxRangePages = 256u;

	void Reset() noexcept {
		m_min_addr = UINT64_MAX;
		m_max_end  = 0;
		m_has_wide = false;
		m_pages.fill(0);
	}

	void Expand(GuestRange range) noexcept {
		if (range.size == 0 || range.size > UINT64_MAX - range.address) {
			return;
		}
		m_min_addr                = std::min(m_min_addr, range.address);
		m_max_end                 = std::max(m_max_end, range.address + range.size);
		const uint64_t first_page = range.address >> PageBits;
		const uint64_t last_page  = (range.address + range.size - 1u) >> PageBits;
		if (last_page - first_page >= MaxRangePages) {
			m_has_wide = true;
			return;
		}
		for (uint64_t page = first_page; page <= last_page; ++page) {
			const uint32_t bucket = static_cast<uint32_t>(page & (PageBuckets - 1u));
			m_pages[bucket >> 6u] |= uint64_t {1} << (bucket & 63u);
		}
	}

	[[nodiscard]] bool     Empty() const noexcept { return m_min_addr >= m_max_end; }
	[[nodiscard]] uint64_t MinAddr() const noexcept { return m_min_addr; }
	[[nodiscard]] uint64_t MaxEnd() const noexcept { return m_max_end; }

	[[nodiscard]] bool Overlaps(GuestRange range) const noexcept {
		if (range.size == 0 || m_min_addr >= m_max_end) {
			return false;
		}
		const uint64_t end = range.size > UINT64_MAX - range.address ? UINT64_MAX : range.address + range.size;
		if (end <= m_min_addr || range.address >= m_max_end) {
			return false;
		}
		if (m_has_wide) {
			return true;
		}
		const uint64_t first_page = range.address >> PageBits;
		const uint64_t last_page  = (end - 1u) >> PageBits;
		if (last_page - first_page >= MaxRangePages) {
			return true;
		}
		for (uint64_t page = first_page; page <= last_page; ++page) {
			const uint32_t bucket = static_cast<uint32_t>(page & (PageBuckets - 1u));
			if ((m_pages[bucket >> 6u] & (uint64_t {1} << (bucket & 63u))) != 0u) {
				return true;
			}
		}
		return false;
	}

private:
	uint64_t                                 m_min_addr = UINT64_MAX;
	uint64_t                                 m_max_end  = 0;
	std::array<uint64_t, PageBuckets / 64u> m_pages {};
	bool                                     m_has_wide = false;
};

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false;
		bool candidate = false;

		[[nodiscard]] ImageAllocation Allocation() const {
			if (heap) return ImageAllocation::HeapTexture;
			if (type == BindingType::Texture || type == BindingType::Storage) return ImageAllocation::Texture;
			return ImageAllocation::PreferDevice;
		}
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false, RunReport::NullImageCause* refusal = nullptr);
	[[nodiscard]] ImageId FindImageSpeculative(ImageDesc& desc, bool exact_format = false,
	                                           ImageId* depth_source = nullptr,
	                                           RunReport::NullImageCause* refusal = nullptr);
	[[nodiscard]] ImageId FindDepthCopy(ImageId source_id, const ImageInfo& requested);
	[[nodiscard]] bool DepthCopyStale(const Image& image) const;
	[[nodiscard]] bool DepthCopyCurrent(const Image& image) const;
	void                        UpdateImage(ImageId id);
	void                        UpdateImages(std::span<const ImageId> ids, bool include_stencil = false);
	void                        RefreshImages(std::span<const ImageId> ids);
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	[[nodiscard]] vk::ImageView FindTexture(
	    ImageId id, const ImageDesc& desc,
	    std::source_location caller = std::source_location::current());
	[[nodiscard]] vk::ImageView FindTexture(
	    ImageId id, const ImageDesc& desc, bool discard_contents,
	    std::source_location caller = std::source_location::current());
	[[nodiscard]] bool ConfirmStorageTexture(ImageId id, uint64_t expected_serial, uint32_t expected_version,
	                                         vk::ImageView expected_view);
	[[nodiscard]] ImageId CopyDepthForFeedback(ImageId depth_id, const ImageSubresourceRange& range,
	                                           vk::ImageAspectFlags aspects);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindImageView(ImageId id, const ImageViewInfo& view_info);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc,
	                                            ImageId* stencil = nullptr,
	                                            vk::ClearDepthStencilValue clear = {});
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	bool MarkGpuWritten(ImageId id);
	void CollectHotPagesOf(ImageId id);

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	bool               InvalidateMemory(uint64_t address, uint64_t size);
	void               NoteCompletionWrite(uint64_t address, uint64_t size);
	void               FlushLazyReadback(uint64_t address, uint64_t size, bool mark_consumer = true);
	using BufferWrite = GpuBufferWrite;
	void               InvalidateMemoryFromGPU(uint64_t address, uint64_t size,
	                                           BufferWrite write = BufferWrite::Binding);
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool CopyImageFromBuffer(uint64_t destination, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasGpuWrittenImages(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasActiveOrGpuWrittenImages(uint64_t address, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t address, uint64_t size, bool include_depth_aliases = false);
	[[nodiscard]] bool LockOwnedByCurrentThread() const noexcept {
		return m_lock.OwnedByCurrentThread();
	}
	[[nodiscard]] bool IsRegionGpuModifiedAllowLocked(uint64_t address, uint64_t size,
	                                                  bool include_depth_aliases = false);
	[[nodiscard]] std::optional<bool> TryIsRegionGpuModified(uint64_t address, uint64_t size,
	                                                         bool include_depth_aliases = false);
	[[nodiscard]] bool     MayHoldImages(uint64_t address, uint64_t size) const noexcept;
	[[nodiscard]] bool     MayHoldRegisteredPages(uint64_t address, uint64_t size) const noexcept;
	[[nodiscard]] uint16_t RegisteredBlockPageMask(uint64_t block_address) const noexcept;
	[[nodiscard]] bool     MayHoldGpuModifiedImages(uint64_t address, uint64_t size) const noexcept;
	[[nodiscard]] bool MayHoldLazyReadbackPages(uint64_t address, uint64_t size) const noexcept;

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool OverlapsSurfaceMeta(uint64_t address, uint64_t size);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t first, uint32_t count = 1);
	[[nodiscard]] bool ClearMeta(GuestRange written);
	[[nodiscard]] bool CoversMeta(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasPendingHtileClear(ImageId id, const Image& image) const noexcept;
	[[nodiscard]] bool ConsumeHtileClear(ImageId id, const ImageViewInfo& view);
	void               NoteMetaFill(uint64_t address, uint64_t size, uint32_t value, bool in_memory);
	void               DropPendingMetaClears(uint64_t address, uint64_t size);

	void UnmapMemory(uint64_t address, uint64_t size);
	void MapMemory(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasPartialCandidates() const noexcept {
		return m_partial_candidates.load(std::memory_order_relaxed) != 0;
	}
	void ProcessDownloadImages();
	[[nodiscard]] bool StorageReadbackEnabled() const { return m_readback_storage_images; }
	[[nodiscard]] bool HasDownloadImages() const noexcept {
		return m_has_download_images.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool WriteBackImages();
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	[[nodiscard]] uint64_t ImageSetEpoch() const { return m_image_set_epoch; }
	[[nodiscard]] uint64_t GpuModifiedEpoch() const noexcept {
		return m_gpu_modified_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     Collecting() const noexcept { return m_collecting; }
	[[nodiscard]] uint64_t MemoryBudget() const noexcept { return m_memory_budget; }
	[[nodiscard]] bool     CriticalPressure() const noexcept { return m_critical_pressure; }
	[[nodiscard]] uint64_t ImagesEpoch() const {
		return Image::StateEpoch() + m_image_set_epoch + m_meta_epoch.load(std::memory_order_relaxed) +
		       Image::CpuDirtyEpoch();
	}
	std::atomic<uint64_t> m_meta_epoch {0};
	std::atomic<uint64_t> m_surface_meta_insert_epoch {1};
	void                    ForgetSettledMetadata(uint64_t vaddr, uint64_t size, bool force = false);
	void                    NoteSettledMetadata(GuestRange range);
	SettledMetadataTracker  m_settled;
	[[nodiscard]] uint64_t ResolutionEpoch() const { return m_image_set_epoch; }
	[[nodiscard]] uint64_t StartEpoch() const { return m_image_set_epoch; }
	[[nodiscard]] uint64_t GcTick() const noexcept { return m_gc_tick; }
	[[nodiscard]] uint64_t CurrentFrame() const noexcept { return m_gc_tick; }
	[[nodiscard]] uint64_t SurfaceMetaInsertEpoch() const noexcept {
		return m_surface_meta_insert_epoch.load(std::memory_order_acquire);
	}
	template <typename Function>
	[[nodiscard]] bool ForEachSurfaceMetaInsertSince(uint64_t epoch, Function&& function) {
		Common::ScopedLock lock {m_lock};
		const auto         current = m_surface_meta_insert_epoch.load(std::memory_order_acquire);
		if (epoch > current || current - epoch > SurfaceMetaInsertHistory) {
			return false;
		}
		for (auto change = epoch + 1u; change <= current; ++change) {
			const auto& range = m_surface_meta_inserts[change % SurfaceMetaInsertHistory];
			function(range.first, range.second);
		}
		return true;
	}
	template <typename Function>
	[[nodiscard]] bool ForEachColorClearChangeSince(uint64_t epoch, Function&& function) const {
		return m_settled.ForEachForgetSince(epoch, std::forward<Function>(function));
	}
	[[nodiscard]] bool     RegistrationsSince(uint64_t address, uint64_t size, uint64_t epoch) {
        return ImageEpochInRegion(address, size) > epoch;
	}
	[[nodiscard]] bool RegistrationsOverlapSince(uint64_t address, uint64_t size, uint64_t epoch, bool& known) {
		Common::ScopedLock lock {m_lock};
		if (m_image_set_epoch - epoch > ImageSetChangeHistory) {
			known = false;
			return true;
		}
		known = true;
		const auto end = address + size;
		for (auto change = epoch + 1; change <= m_image_set_epoch; ++change) {
			const auto& [begin, length] = m_image_set_changes[change % ImageSetChangeHistory];
			if (begin < end && address < begin + length) {
				return true;
			}
		}
		return false;
	}
	enum class ColorClearViewError : uint8_t {
		None,
		InvalidBlocks,
		ExceedsSlices,
	};

	struct ColorClearView {
		GuestRange          viewed {};
		uint64_t            slice_size  = 0;
		uint32_t            mip_size    = 0;
		uint32_t            image_first = 0;
		uint32_t            count       = 0;
		ColorClearViewError error       = ColorClearViewError::None;
	};

	[[nodiscard]] static ColorClearView ComputeColorClearView(const ImageDesc& desc,
	                                                          uint32_t         metadata_base_layer);
	[[nodiscard]] bool IsSampledImageCurrent(ImageId id, const ImageDesc& desc, bool storage_dcc);
	[[nodiscard]] uint64_t ColorClearEpoch() const noexcept { return m_settled.Epoch(); }
	[[nodiscard]] bool ColorClearSettled(const ImageDesc&      desc,
	                                     const ColorClearView* precomputed_view = nullptr);
	[[nodiscard]] bool ColorClearMemoHolds(GuestRange range, uint64_t& memo, uint64_t epoch) const {
		if (memo != 0u && memo == epoch) return true;
		return m_settled.UnchangedSince(memo, range.address, range.size);
	}
	[[nodiscard]] bool ColorClearSettled(const ImageDesc& desc, uint64_t& memo,
	                                     const ColorClearView* precomputed_view = nullptr) {
		const auto epoch = m_settled.Epoch();
		if (memo == epoch) return true;
		if (memo != 0 && !desc.info.metadata.range.Empty() &&
		    m_settled.UnchangedSince(memo, desc.info.metadata.range.address, desc.info.metadata.range.size)) {
			return true;
		}
		const bool settled = ColorClearSettled(desc, precomputed_view);
		if (settled && m_settled.Epoch() == epoch) memo = epoch;
		return settled;
	}
	enum class ColorClearFailReason : uint8_t {
		None,
		HotPages,
		GpuOwned,
		KeyMiss,
		NotApplied,
		BufMod,
		NotGpu,
		VerDiff,
		GpuEpoch,
		Backing,
		ReadFail,
		MetaMismatch,
	};
	struct ColorClearWatchAliases {
		static constexpr size_t Max = 8;
		std::array<GuestRange, Max> ranges {};
		uint8_t                     count = 0;
		[[nodiscard]] bool          operator==(const ColorClearWatchAliases& other) const noexcept {
			if (count != other.count) {
				return false;
			}
			for (uint8_t i = 0; i < count; ++i) {
				if (!(ranges[i] == other.ranges[i])) {
					return false;
				}
			}
			return true;
		}
	};
	struct DccWatchDiag {
		uint64_t ok          = 0;
		uint64_t fail_hot    = 0;
		uint64_t fail_share  = 0;
		uint64_t fail_empty  = 0;
		uint64_t fail_stamp  = 0;
		uint64_t fail_maxa   = 0;
		uint64_t fail_gpu    = 0;
		uint64_t fail_read   = 0;
		uint64_t fail_pages  = 0;
		uint64_t fail_cap    = 0;
		uint64_t max_pages   = 0;
		uint64_t watched_pgs = 0;
	};
	[[nodiscard]] DccWatchDiag TakeDccWatchDiag() noexcept;
	[[nodiscard]] bool ColorClearApplied(ImageId id, const ImageDesc& desc, bool* settled_out = nullptr,
	                                     ColorClearFailReason* fail_out = nullptr,
	                                     const ColorClearView* precomputed_view = nullptr,
	                                     const uint64_t*       expected_serial  = nullptr,
	                                     bool*                 fast_cpu_out     = nullptr,
	                                     uint8_t*              fast_fail_out    = nullptr,
	                                     ColorClearWatchAliases* watch_aliases_out = nullptr);
	[[nodiscard]] bool     HasHotPages() const noexcept { return m_page_manager.HasHotPages(); }
	[[nodiscard]] uint64_t HotPromotionCount() const noexcept { return m_page_manager.HotPromotionCount(); }
	[[nodiscard]] uint64_t DccWatchClearEpoch() const noexcept {
		return m_dcc_watch_clear_epoch.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t MetadataStateEpoch() const noexcept {
		return m_metadata_state_epoch.load(std::memory_order_acquire);
	}
	void NoteMetadataWrite(uint64_t vaddr, uint64_t size) {
		DisarmDccMetadataWatch(vaddr, size, true);
		DropPendingMetaClears(vaddr, size);
		if (m_settled.MaybeSettled(vaddr, size)) {
			ForgetSettledMetadata(vaddr, size);
		}
	}
	[[nodiscard]] bool IsSampledDepthCurrent(ImageId, const ImageDesc&, uint64_t) { return false; }
	[[nodiscard]] static bool ViewFitsImage(const ImageDesc&) { return true; }
	void                      NoteMetaUse(uint64_t, uint32_t) {}
	[[nodiscard]] bool IsSampledImageCurrent(ImageId id, const ImageDesc& desc);
	[[nodiscard]] static bool RefreshPending(const Image& image) {
		return image.IsBufferModified() || image.IsCpuDirty();
	}
	[[nodiscard]] bool HasImageStartingAt(uint64_t address);
	[[nodiscard]] bool IsTargetCurrent(ImageId id, const ImageInfo& requested);
	[[nodiscard]] uint64_t ImageEpochInRegion(uint64_t address, uint64_t size);
	static constexpr uint32_t ImagePageBits = 20;
	template <typename Function>
	[[nodiscard]] bool ForEachImageSetChangeSince(uint64_t epoch, Function&& function) {
		Common::ScopedLock lock {m_lock};
		if (m_image_set_epoch - epoch > ImageSetChangeHistory) {
			return false;
		}
		for (auto change = epoch + 1; change <= m_image_set_epoch; ++change) {
			const auto& range = m_image_set_changes[change % ImageSetChangeHistory];
			function(range.first, range.second);
		}
		return true;
	}
	[[nodiscard]] uint32_t ImageVersion(ImageId id) const noexcept {
		return m_image_versions.Load(id.index);
	}
	void PinImage(TableImageRef ref);
	void UnpinImage(TableImageRef ref);
	void EvictUnread(ImageId id, uint64_t serial);
	void RunGarbageCollector();
	[[nodiscard]] uint64_t RetireColdTexturesUnderPressure();

private:
	struct ColorClearKey {
		uint64_t serial;
		GuestRange viewed;
		uint64_t stride;
		uint64_t clear_word;
		uint32_t first, count, level;
		vk::Format format;
		Prospero::BufferFormat guest_format;
		ImageMetadataKind kind;
		BindingType binding;
		bool depth, alpha_msb, register_valid, candidate;
		bool operator==(const ColorClearKey&) const = default;
	};
	struct ColorClearMemo {
		ColorClearKey key {};
		uint64_t clear_epoch = 0, cpu_epoch = 0, gpu_epoch = 0, mapping = 0;
		uint64_t viewed_stamp = 0, image_stamp = 0, content_version = 0, hot_gen = 0;
		bool settled = false, applied_clear = false, sole_backing = false, viewed_sole = false, has_stamps = false;
		bool watched = false;
		std::vector<GuestRange> watch_aliases;
		std::vector<uint8_t> codes;
	};
	using ColorClearMemos = std::array<ColorClearMemo, 65536>;
	[[nodiscard]] bool ColorClearEpochKept(uint64_t memo_clear_epoch, uint64_t clear_epoch,
	                                       GuestRange viewed) const;
	std::unique_ptr<ColorClearMemos> m_clear_memos = std::make_unique<ColorClearMemos>();
	struct DetileCopy {
		uint64_t serial, destination, source, size, cpu_epoch, mapping, image_set, registration, writes;
		uint32_t version;
		bool operator==(const DetileCopy&) const = default;
	};
	using DetileCopies = std::array<DetileCopy, 256>;
	std::unique_ptr<DetileCopies> m_detile_copies = std::make_unique<DetileCopies>();
	struct PendingMetaClear {
		uint64_t size          = 0;
		uint64_t tick          = 0;
		uint32_t value         = 0;
		bool     in_memory     = false;
		uint64_t backing_stamp = 0;
	};
	using PendingMetaClears = std::map<uint64_t, PendingMetaClear>;

	struct MetaDataInfo {
		std::bitset<8192> clear_mask;
		ImageId owner;
		vk::ClearDepthStencilValue clear_value {};
	};

	struct MetaSlices {
		MetaDataInfo* meta = nullptr;
		uint32_t first = 0;
		uint32_t count = 0;
	};

	[[nodiscard]] MetaSlices FindMetaSlices(GuestRange written) KYTY_REQUIRES(m_lock);
	[[nodiscard]] MetaDataInfo* OwnedHtile(ImageId id, const Image& image) KYTY_REQUIRES(m_lock);
	static void SyncPendingHtileClear(Image& image, const MetaDataInfo& meta) noexcept;

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
		bool rejected = false;
		ImageId depth_source;
		bool    bound_depth  = false;
		bool    incompatible = false;
	};

	struct WriteBack;

	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;
	static_assert(ImagePageTable::kPageBits == ImagePageBits);

	class RegisteredPageCounts final {
	public:
		RegisteredPageCounts() = default;
		~RegisteredPageCounts();
		KYTY_CLASS_NO_COPY(RegisteredPageCounts);

		void               Add(size_t page, int32_t delta);
		[[nodiscard]] bool Any(size_t first, size_t last_exclusive) const noexcept;

	private:
		static constexpr size_t kLeafBits = 10;
		static constexpr size_t kLeafSize = size_t {1} << kLeafBits;
		using Leaf                        = std::array<std::atomic<uint32_t>, kLeafSize>;

		std::array<std::atomic<Leaf*>, ImagePageTable::kPageCount / kLeafSize> m_leaves {};
	};

	class AtomicPageCounts final {
	public:
		static constexpr size_t   kPageBits         = 12;
		static constexpr size_t   kAddressSpaceBits = ImagePageTable::kAddressSpaceBits;
		static constexpr uint64_t kAddressSpaceSize = uint64_t {1} << kAddressSpaceBits;
		static constexpr size_t   kLeafBits         = 10;
		static constexpr size_t   kMidBits          = 10;
		static constexpr size_t   kRootBits         = kAddressSpaceBits - kPageBits - kMidBits - kLeafBits;
		static constexpr size_t   kLeafSize         = size_t {1} << kLeafBits;
		static constexpr size_t   kMidSize          = size_t {1} << kMidBits;
		static constexpr size_t   kRootSize         = size_t {1} << kRootBits;
		static constexpr size_t   kMidPages         = size_t {1} << (kMidBits + kLeafBits);

		static_assert(kRootBits + kMidBits + kLeafBits + kPageBits == kAddressSpaceBits);
		static_assert(kRootSize == 4096);

		AtomicPageCounts() = default;
		~AtomicPageCounts();
		KYTY_CLASS_NO_COPY(AtomicPageCounts);

		[[nodiscard]] static constexpr bool TryGetPageRange(uint64_t address, uint64_t size,
		                                                    uint64_t& first,
		                                                    uint64_t& last_exclusive) noexcept {
			if (size == 0 || address >= kAddressSpaceSize || size > kAddressSpaceSize - address) {
				return false;
			}
			const uint64_t end = address + size;
			first              = address >> kPageBits;
			last_exclusive     = ((end - 1) >> kPageBits) + 1;
			return true;
		}

		void                   AddRange(uint64_t address, uint64_t size, int32_t delta);
		[[nodiscard]] bool     Any(uint64_t first, uint64_t last_exclusive) const noexcept;
		[[nodiscard]] uint16_t BlockMask16(uint64_t block_address) const noexcept;

	private:
		struct Leaf {
			static constexpr size_t                      kOccupiedWords = kLeafSize / 64;
			std::atomic<uint32_t>                        active {0};
			std::array<std::atomic<uint64_t>, kOccupiedWords> occupied {};
			std::array<std::atomic<uint32_t>, kLeafSize> pages {};
		};
		using Mid = std::array<std::atomic<Leaf*>, kMidSize>;

		std::array<std::atomic<Mid*>, kRootSize> m_root {};
	};

	class ImageVersions final {
	public:
		ImageVersions() = default;
		~ImageVersions();
		KYTY_CLASS_NO_COPY(ImageVersions);

		[[nodiscard]] std::atomic<uint32_t>& Counter(uint32_t index);
		[[nodiscard]] uint32_t               Load(uint32_t index) const noexcept {
			if ((index >> kChunkBits) >= kMaxChunks) {
				return 0;
			}
			const auto* chunk = m_chunks[index >> kChunkBits].load(std::memory_order_acquire);
			return chunk == nullptr
			           ? 0
			           : (*chunk)[index & (kChunkSize - 1)].load(std::memory_order_acquire);
		}

	private:
		static constexpr size_t kChunkBits = 10;
		static constexpr size_t kChunkSize = size_t {1} << kChunkBits;
		static constexpr size_t kMaxChunks = 4096;
		using Chunk                        = std::array<std::atomic<uint32_t>, kChunkSize>;

		std::array<std::atomic<Chunk*>, kMaxChunks> m_chunks {};
	};
	void AttachImageVersion(ImageId id);

	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) KYTY_REQUIRES(m_lock) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) KYTY_NO_THREAD_SAFETY_ANALYSIS {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info) KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info, ImageAllocation allocation) KYTY_REQUIRES(m_lock);
	void                      RegisterImage(ImageId id) KYTY_REQUIRES(m_lock);
	void                      UnregisterImage(ImageId id) KYTY_REQUIRES(m_lock);
	void                      SyncGpuModifiedPages(Image& image);
	void                      DeleteImage(ImageId id) KYTY_REQUIRES(m_lock);
	void                      ReleaseDepthFeedbackCopy(ImageId depth_id);
	void                      FreeImage(ImageId id) KYTY_REQUIRES(m_lock);
	void                      ApplyPendingMetaClears(const ImageInfo& info, MetaDataInfo& meta) KYTY_REQUIRES(m_lock);
	void                      DropPendingMetaClearsLocked(uint64_t address, uint64_t size)
	    KYTY_REQUIRES(m_pending_meta_lock);
	void                      UpdatePendingMetaBoundsLocked() KYTY_REQUIRES(m_pending_meta_lock);
	void                      UpdateSurfaceMetaBoundsLocked() KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool        MaybeSurfaceMeta(uint64_t address, uint64_t end) const;
	[[nodiscard]] bool        MayOverlapSurfaceMeta(uint64_t address, uint64_t size) const noexcept;
	void                      ErasePendingMetaClearsLocked(PendingMetaClears::iterator first, PendingMetaClears::iterator last)
	    KYTY_REQUIRES(m_pending_meta_lock);
	void HoldPendingMetaPagesLocked(uint64_t address, uint64_t size, bool hold) KYTY_REQUIRES(m_pending_meta_lock);
	void DropPendingMetaClearsAround(uint64_t address, uint64_t size);
	[[nodiscard]] bool        OverlapsSurfaceMetaLocked(uint64_t address, uint64_t size) const KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool        MaybePendingMeta(uint64_t address, uint64_t end) const;
	[[nodiscard]] bool        HasPendingMetaClear(uint64_t address, uint64_t size);
	static void               AddPendingMetaGranules(std::array<uint64_t, 64>& words, uint64_t address, uint64_t size);
	void                      TouchImage(Image& image) KYTY_NO_THREAD_SAFETY_ANALYSIS;
	void                      TrackImage(ImageId id);
	void                      TrackImageHead(ImageId id);
	void                      TrackImageTail(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	[[nodiscard]] static bool PartialDirtyCandidate(const Image& image);
	[[nodiscard]] bool        TryInvalidatePartial(Image& image, uint64_t address, uint64_t size,
	                                                uint64_t granule);
	void                      UntrackImagePages(Image& image, uint64_t begin, uint64_t end);
	void                      RetrackHoles(Image& image);
	[[nodiscard]] bool        UploadImageLayers(ImageId id, uint64_t serial, bool was_registered,
	                                            uint64_t invalidations_before);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image) KYTY_REQUIRES(m_lock);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static bool PromotedR8Serves(const ImageInfo& promoted, const ImageInfo& requested);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, const ImageDesc& desc,
	                                           ImageId cached, ImageId merged,
	                                           bool speculative)
	    KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId       FindImageImpl(ImageDesc& desc, bool exact_format, bool speculative,
	                                          ImageId* depth_source = nullptr,
	                                          RunReport::NullImageCause* refusal = nullptr);
	void TrimToBaseLevel(ImageDesc& desc, std::optional<ImageInfo>& full) KYTY_REQUIRES(m_lock);
	[[nodiscard]] static bool   DepthOverlapNeedsRecreate(const ImageInfo& requested,
	                                                      BindingType binding, const Image& cached);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, const ImageDesc& desc,
	                                                ImageId cached) KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source, ImageAllocation allocation)
	    KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool          NeedsLocalTargetPromotion(const ImageDesc& desc, bool speculative,
	                                                      const Image& image) const noexcept;
	[[nodiscard]] ImageId       PromoteSpilledTarget(ImageId source) KYTY_REQUIRES(m_lock);
	void                        RefreshImage(ImageId id, bool discard_contents = false,
	                                         uint32_t view_base_level = 0, uint32_t view_level_count = 0);
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void                        InitializeImage(ImageId id);
	bool                        SettlePendingGuestWrites(uint64_t address, uint64_t size)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS;
	bool                        QueueRefresh(ImageId id);
	void                        UploadImages(std::vector<ImageId>& ids);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset, uint32_t dirty_mips = UINT32_MAX);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(Image& image, bool preserve_buffer_modified = false);
	bool ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) KYTY_REQUIRES(m_lock);
	bool ClearImageRect(CommandBuffer& command, ImageId id, vk::Format format, uint32_t level,
	                    uint32_t layer, vk::Rect2D rect, const vk::ClearValue& clear) KYTY_REQUIRES(m_lock);
	struct ClearLayers {
		uint32_t first, count;
		vk::ClearValue clear;
	};
	bool ClearImageLayers(CommandBuffer& command, ImageId id, vk::Format format,
	                      const vk::ImageSubresourceRange& range, std::span<const ClearLayers> runs,
	                      bool preserve_clear_content = false) KYTY_REQUIRES(m_lock);
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level,
	                               uint32_t layer, uint32_t layers, const vk::ClearValue* clear,
	                               const CommandRecorder& command, bool from_color_clear = false,
	                               std::optional<vk::Rect2D> render_area = std::nullopt);
	void RefreshCopySource(ImageId id) KYTY_REQUIRES(m_lock);
	void MaterializeHtileClear(ImageId id, uint32_t first = 0, uint32_t count = UINT32_MAX)
	    KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId FindDepthCopyLocked(ImageId source_id, const ImageInfo& requested);
	void RefreshDepthCopy(ImageId copy_id) KYTY_REQUIRES(m_lock);
	void ReleaseDepthCopies(ImageId color_id);
	void                  ParkImage(ImageId id) KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId UnparkImage(const ImageInfo& info) KYTY_REQUIRES(m_lock);
	void                  DiscardParkedImage(ImageId id) KYTY_REQUIRES(m_lock);
	void                  StencilPlanesChanged(const Image& depth);
	void                  DiscardParkedImages(uint64_t address, uint64_t size) KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId FindStencilCopy(ImageId association, const ImageInfo& requested,
	                                      bool retile = false);
	[[nodiscard]] bool    RetileStencilCopy(ImageId copy_id, ImageId association_id, ImageId depth_id,
	                                        bool write_back);
	[[nodiscard]] ImageId FindLiveStencilStorageCopy(ImageId association, const ImageDesc& desc);
	[[nodiscard]] ImageId ReleaseStencil(ImageId association);
	[[nodiscard]] ImageId ReleaseStencilLocked(ImageId association) KYTY_REQUIRES(m_lock);
	void                  RefreshStencilCopy(ImageId copy_id) KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool    WriteBackStencilCopy(ImageId copy_id);
	void                  CopyColorToStencil(Image& color, Image& depth,
	                                         const ImageSubresourceRange& range);
	[[nodiscard]] bool    CarryStencilContent(Image& source, const ImageInfo& plane, Image& depth);
	void                  WriteBackStencilCopies(ImageId depth_id);
	void                  FinishStencilStorageWrite(ImageId copy_id);
	void                  ReleaseStencilCopies(ImageId association);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	[[nodiscard]] bool CopyDepthColor(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source) KYTY_REQUIRES(m_lock);
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil) KYTY_REQUIRES(m_lock);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer) KYTY_REQUIRES(m_lock);
	void FinishReplacementCopy(Image& destination, ImageId source_id) KYTY_REQUIRES(m_lock);
	void ValidateImageViewDesc(const ImageDesc& desc) const;

	[[nodiscard]] bool DownloadImageMemory(ImageId id) KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool DownloadQueuedImages();
	void               ProtectPendingImageWriteBacks(uint64_t address, uint64_t size);
	void               ApplyPartialBufferCopy(uint64_t address, uint64_t size, const Buffer& buffer,
	                                          uint64_t buffer_offset);
	void               ArmLazyReadback(Image& image);
	void               DisarmLazyReadback(Image& image);
	void               DeferDisarmLazyReadback(ImageId id, Image& image) KYTY_REQUIRES(m_lock);
	void               DrainDeferredLazyDisarms() KYTY_REQUIRES(m_lock);
	void               FlushLazyImages(std::span<const std::pair<ImageId, uint64_t>> images, bool mark_consumer);
	[[nodiscard]] static bool ReadbackArmedIn(const Image& image, uint64_t address,
	                                          uint64_t size) noexcept;
	[[nodiscard]] bool        HasArmedReadback(uint64_t address, uint64_t size) KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool        InvalidateLocked(uint64_t address, uint64_t size) KYTY_REQUIRES(m_lock);
	[[nodiscard]] bool        InvalidateFromCompletion(uint64_t address, uint64_t size);
	void                      DeferInvalidation(uint64_t address, uint64_t size);
	[[nodiscard]] static uint64_t ReadbackConsumerKey(const ImageInfo& info) noexcept;
	void                      NoteDiscardedTarget(ImageId id, const Image& image) KYTY_REQUIRES(m_lock);
	[[nodiscard]] static bool IsTargetImage(const Image& image) noexcept;
	[[nodiscard]] bool        WasDiscardedTarget(const Image& image) const;

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock {SpinLockClass::Textures};
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	BufferCache&                                      m_buffer_cache;
	ImageVersions                                     m_image_versions;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	MultiLevelPageTable<uint64_t, ImagePageTable::kPageBits, ImagePageTable::kAddressSpaceBits,
	                    ImagePageTable::kFirstLevelBits>
	    m_image_page_epochs;
	RegisteredPageCounts                              m_registered_pages;
	AtomicPageCounts                                  m_registered_4k_pages;
	AtomicPageCounts                                  m_gpu_modified_pages;
	AtomicPageCounts                                  m_lazy_readback_pages;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache KYTY_GUARDED_BY(m_lock);
	std::unordered_set<ImageId>                       m_download_images KYTY_GUARDED_BY(m_lock);
	std::atomic<bool>                                 m_has_download_images {false};
	struct CompletionWrite {
		uint64_t begin    = 0;
		uint64_t end      = 0;
		uint64_t sequence = 0;
	};
	Common::AnnotatedMutex                            m_write_back_mutex;
	std::vector<std::shared_ptr<WriteBack>>           m_write_backs KYTY_GUARDED_BY(m_write_back_mutex);
	std::atomic<bool>                                 m_has_write_backs {false};
	std::vector<CompletionWrite>                      m_completion_writes KYTY_GUARDED_BY(m_write_back_mutex);
	std::unordered_set<uint64_t>                      m_readback_consumers;
	std::atomic<uint32_t>                             m_lazy_images {0};
	struct DeferredLazyDisarm {
		ImageId  id {};
		uint64_t serial = 0;
	};
	std::vector<DeferredLazyDisarm>                   m_deferred_lazy_disarms KYTY_GUARDED_BY(m_lock);
	struct DiscardedTarget {
		uint64_t begin = 0;
		uint64_t end   = 0;
		uint64_t tick  = 0;
	};
	static constexpr size_t DiscardedTargetCount = 32;
	std::array<DiscardedTarget, DiscardedTargetCount> m_discarded_targets {};
	size_t                                            m_discarded_next = 0;
	std::unordered_map<ImageId, std::vector<ImageId>> m_depth_copies;
	std::unordered_map<ImageId, ImageId>              m_depth_feedback_copies;
	std::unordered_map<ImageId, std::vector<ImageId>> m_stencil_copies;
	struct ParkedImage {
		ImageId  id;
		uint64_t tick;
		uint64_t bytes;
		MemoryTelemetry::ScopedBytes<MemoryTelemetry::parked_local> local_bytes {};
	};
	std::vector<ParkedImage>                          m_parked_images;
	uint64_t                                          m_parked_bytes = 0;
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	std::atomic<uint64_t>                             m_surface_meta_count {0};
	std::atomic<uint64_t>                             m_surface_meta_begin {UINT64_MAX};
	std::atomic<uint64_t>                             m_surface_meta_end {0};
	std::array<std::atomic<uint64_t>, 64>             m_surface_meta_granules {};
	Common::AnnotatedMutex                            m_pending_meta_lock;
	PendingMetaClears                                 m_pending_meta_clears KYTY_GUARDED_BY(m_pending_meta_lock);
	std::map<uint64_t, uint32_t>                      m_pending_meta_pages KYTY_GUARDED_BY(m_pending_meta_lock);
	std::atomic<uint64_t>                             m_pending_meta_count {0};
	std::atomic<uint64_t>                             m_pending_meta_begin {UINT64_MAX};
	std::atomic<uint64_t>                             m_pending_meta_end {0};
	static constexpr uint32_t                         PendingMetaGranuleBits = 16;
	std::array<std::atomic<uint64_t>, 64>             m_pending_meta_granules {};
	static constexpr size_t                           MaxDccWatchedPages = 131072;
	struct DccWatchPage {
		std::vector<GuestRange> targets;
	};
	mutable Common::AnnotatedMutex                    m_dcc_watch_lock;
	std::map<uint64_t, DccWatchPage>                  m_dcc_watched_pages KYTY_GUARDED_BY(m_dcc_watch_lock);
	std::atomic<uint64_t>                             m_dcc_watch_begin {UINT64_MAX};
	std::atomic<uint64_t>                             m_dcc_watch_end {0};
	std::atomic<uint64_t>                             m_dcc_watch_count {0};
	std::atomic<uint64_t>                             m_dcc_watch_clear_epoch {0};
	std::atomic<uint64_t>                             m_metadata_state_epoch {1};
	struct DccWatchDiagCounters {
		std::atomic<uint64_t> ok {0};
		std::atomic<uint64_t> fail_hot {0};
		std::atomic<uint64_t> fail_share {0};
		std::atomic<uint64_t> fail_empty {0};
		std::atomic<uint64_t> fail_stamp {0};
		std::atomic<uint64_t> fail_maxa {0};
		std::atomic<uint64_t> fail_gpu {0};
		std::atomic<uint64_t> fail_read {0};
		std::atomic<uint64_t> fail_pages {0};
		std::atomic<uint64_t> fail_cap {0};
		std::atomic<uint64_t> max_pages {0};
	};
	DccWatchDiagCounters                              m_dcc_watch_diag {};
	bool                                              ArmDccMetadataWatch(GuestRange viewed, uint64_t expected_viewed_stamp,
	                                                                      ColorClearWatchAliases& extra_aliases);
	[[nodiscard]] bool                                IsDccMetadataWatched(GuestRange viewed,
	                                                                       const ColorClearWatchAliases& extra_aliases) const;
	void                                              DisarmDccMetadataWatch(uint64_t address, uint64_t size,
	                                                                         bool forget_settled);
	void                                              ClearDccMetadataWatch();
	uint64_t                                          m_memory_budget      = 0;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t                                          m_stop_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t         m_critical_gc_memory     = 3ull * 1024 * 1024 * 1024;
	bool             m_collecting = false;
	bool             m_critical_pressure = false;
	std::vector<std::pair<ImageId, uint64_t>> m_unread_images KYTY_GUARDED_BY(m_lock);
	void             UpdateMemoryThresholds(uint64_t budget_bytes);
	static bool      CanRetireCleanTexture(const Image& image);
	void             EvictUnreadImages(uint64_t& used) KYTY_REQUIRES(m_lock);
	CacheGcHistory<160> m_gc_history KYTY_GUARDED_BY(m_lock);
	void CollectAt(std::chrono::steady_clock::time_point now);
	std::chrono::steady_clock::time_point m_next_pressure_retirement {};
	uint64_t         m_gc_tick                = 0;
	std::atomic<uint32_t> m_partial_candidates {0};
	static constexpr uint64_t SurfaceMetaInsertHistory = 1024;
	std::array<std::pair<uint64_t, uint64_t>, SurfaceMetaInsertHistory> m_surface_meta_inserts {};
	uint64_t                       m_image_set_epoch = 0;
	alignas(64) std::atomic<uint64_t> m_gpu_modified_epoch {0};
	static constexpr uint64_t ImageSetChangeHistory = 1024;
	std::array<std::pair<uint64_t, uint64_t>, ImageSetChangeHistory> m_image_set_changes {};
	bool             m_readback_storage_images = false;
	struct ExactLookup {
		ImageInfo info;
		ImageId   id;
		uint64_t  epoch        = 0;
		bool      exact_format = false;
		bool      valid        = false;
		BindingType binding    = BindingType::Texture;
	};
	static constexpr size_t                                   ExactLookupWays = 1024;
	std::unique_ptr<std::array<ExactLookup, ExactLookupWays>> m_exact_lookups =
	    std::make_unique<std::array<ExactLookup, ExactLookupWays>>();
	[[nodiscard]] static size_t ExactLookupSlot(const ImageInfo& info) noexcept;
	[[nodiscard]] uint64_t      ImageEpochInRegionUnlocked(uint64_t address, uint64_t size) const;

	friend struct TextureCacheTestAccess;
	friend struct VramBudgetTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend struct ImageHeapReadsTestAccess;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, ImageId);
	friend bool BcAlias::Resolve(TextureCache&, ImageId, ImageId);
};

}

#endif
