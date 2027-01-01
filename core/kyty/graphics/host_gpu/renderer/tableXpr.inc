using HashedKey = NativeXprKeyHash;

static uint64_t TableValidity(const Image& image) {
	return image.version != nullptr ? image.version->load(std::memory_order_acquire) : 0;
}

namespace {
std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
TableDrawExportMapping(const GraphicContext& graphics, const HW::Context& ctx, uint32_t color_output_mask) {
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX> mapping {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& rt = ctx.GetRenderTarget(slot);
		if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
			mapping[slot] =
			    TextureGetRenderTargetFormat(graphics, rt.info.format, rt.info.channel_type, rt.info.channel_order)
			        .export_mapping;
		}
	}
	return mapping;
}

bool TableBufferSpecialized(const ShaderRecompiler::IR::BufferResource&                 resource,
                            const ShaderRecompiler::IR::ResourceSpecialization::Buffer& specialized,
                            const std::array<uint32_t, 4>& words4, bool runtime_format, bool vector_access) {
	runtime_format = runtime_format && specialized.descriptor_format == Prospero::BufferFormat::kInvalid;
	ShaderBufferResource descriptor;
	std::copy_n(words4.begin(), 4, descriptor.fields);
	if (descriptor.Type() != 0) descriptor = {};
	auto       packed_stride = descriptor.PackedStride();
	const auto stride        = packed_stride & 0x3fffu;
	const bool swizzle       = stride != 0u && ((packed_stride >> 14u) & 1u) != 0u;
	if (stride == 0u) {
		packed_stride &= ~((1u << 14u) | (3u << 16u));
	} else if (!swizzle) {
		packed_stride &= ~(3u << 16u);
	}
	if (stride != 0u && descriptor.OutOfBounds() == 0u)
		packed_stride |= ShaderRecompiler::IR::StructuredBufferBounds;
	if (descriptor.OutOfBounds() == 3u)
		packed_stride |= ShaderRecompiler::IR::ExactBufferBounds;
	if (descriptor.ChecksIndex() &&
	    descriptor.GetSize() <= ShaderRecompiler::IR::BufferResource::MaxIndexCheckedSize)
		packed_stride |= ShaderRecompiler::IR::BufferResource::IndexCheckBit;
	if (!vector_access) packed_stride = 0u;
	const bool any_stride = !swizzle && (specialized.packed_stride & (1u << 14u)) == 0u &&
	                        resource.indirect_root == ShaderRecompiler::IR::BufferResource::NoIndirectBuffer &&
	                        resource.indirect_resources.empty();
	const auto stride_bits =
	    any_stride ? ~(ShaderRecompiler::IR::BufferStrideMask | ShaderRecompiler::IR::StructuredBufferBounds |
	                   ShaderRecompiler::IR::BufferResource::IndexCheckBit)
	               : ~0u;
	return (packed_stride & stride_bits) == (specialized.packed_stride & stride_bits) &&
	       (runtime_format ||
	        ((resource.formatted ? descriptor.Format() : Prospero::BufferFormat::kInvalid) == specialized.descriptor_format &&
	         (resource.formatted ? descriptor.DstSelXYZW() : DstSel(4, 5, 6, 7)) == specialized.descriptor_swizzle)) &&
	       (vector_access && descriptor.OutOfBounds() == 0u && stride == 0u) == specialized.zero_stride_oob &&
	       (resource.scalar && descriptor.GetSize() == 0u) == specialized.scalar_empty;
}

const ShaderRecompiler::IR::ResourceSnapshot g_table_no_resources {};

}

static bool TableReadRun(RenderContext& context, uint64_t address, uint32_t count, uint32_t* out) {
	const uint64_t bytes = uint64_t {count} * 4u;
	if ((address & 3u) != 0 || !GuestRange {address, bytes}.Valid()) return false;
	if (Libs::LibKernel::Memory::MayFaultOnGpuRead(address, bytes)) {
		if (context.GetBufferCache().HasGpuDirtyBytes(address, bytes)) return false;
		return Libs::LibKernel::Memory::TryReadAroundGpuWrites(address, out, bytes);
	}
	return Libs::LibKernel::Memory::TryReadBacking(address, out, bytes);
}

static thread_local int32_t g_table_offsets_key = -1;
static int32_t TableStartInstance(const HW::VertexShaderInfo&) {
	return g_table_offsets_key;
}
static uint32_t TableMemoVerifyEvery() {
	return kyty_local_table_memo_verify.load(std::memory_order_relaxed);
}

template <typename T>
struct TableRoleSide {
	std::atomic<T*> block {nullptr};
	TableRoleSide() = default;
	TableRoleSide(TableRoleSide&& other) noexcept: block(other.block.exchange(nullptr)) {}
	TableRoleSide& operator=(TableRoleSide&& other) noexcept {
		delete block.exchange(other.block.exchange(nullptr));
		return *this;
	}
	TableRoleSide(const TableRoleSide&)            = delete;
	TableRoleSide& operator=(const TableRoleSide&) = delete;
	~TableRoleSide() { delete block.load(); }
	[[nodiscard]] T* Peek() const noexcept { return block.load(std::memory_order_acquire); }
	T& Get() {
		return Get([](T&) {});
	}
	template <typename Init>
	T& Get(Init&& init) {
		T* at = block.load(std::memory_order_acquire);
		if (at != nullptr) return *at;
		auto* made = new T;
		init(*made);
		if (block.compare_exchange_strong(at, made, std::memory_order_acq_rel)) return *made;
		delete made;
		return *at;
	}
};

struct RenderExecutor::TableVariant {
	uint64_t                       state          = 0;
	const PipelineCache::Pipeline* pipeline       = nullptr;
	TablePair*                     owner          = nullptr;
	bool                           refused        = false;
	uint32_t                       colors         = 0;
	bool                           has_depth      = false;
	bool                           has_stencil    = false;
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX> mapping {};
	std::array<uint32_t, ShaderDrawWords::Max>                                draw_words {};
};

template <typename T>
struct TableUninitialized: std::allocator<T> {
	using std::allocator<T>::allocator;
	template <typename U>
	struct rebind {
		using other = TableUninitialized<U>;
	};
	template <typename U>
	void construct(U* at) noexcept {
		::new (static_cast<void*>(at)) U;
	}
	template <typename U, typename... Args>
	void construct(U* at, Args&&... args) {
		::new (static_cast<void*>(at)) U(std::forward<Args>(args)...);
	}
};
using TableWords = std::vector<uint32_t, TableUninitialized<uint32_t>>;

struct RenderExecutor::TableImageSet {
	struct Image {
		ImageId                 id;
		uint64_t                serial = 0;
		vk::ImageLayout         layout = vk::ImageLayout::eUndefined;
		ImageSubresourceRange   range;
		TextureCache::ImageDesc desc;
		vk::AccessFlags2        access = vk::AccessFlagBits2::eShaderRead;
		bool                    target  = false;
		bool                    storage = false;
		bool                    whole   = false;
		bool                    proven   = false;
		uint64_t                validity = 0;
		mutable uint64_t        clear_memo = 0;
		uint64_t                materialized_draw = 0;
	};
	TableWords            words;
	vk::DescriptorSet     set  = nullptr;
	vk::DescriptorPool    pool = nullptr;
	vk::DescriptorSet     fragment_set  = nullptr;
	vk::DescriptorPool    fragment_pool = nullptr;
	std::vector<Image>    images;
	uint64_t validated_frame  = UINT64_MAX;
	uint64_t resolution_epoch = 0;
	struct Roles1 {
		std::array<uint64_t, Roles - 1> validated_frame, resolution_epoch {};
		Roles1() { validated_frame.fill(UINT64_MAX); }
	};
	TableRoleSide<Roles1> roles;
	Roles1& Side() {
		return roles.Get([this](Roles1& side) { side.resolution_epoch.fill(RoleZeroEpoch()); });
	}
	[[nodiscard]] uint64_t RoleZeroEpoch() { return std::atomic_ref<uint64_t>(resolution_epoch).load(std::memory_order_relaxed); }
	uint64_t& ValidatedFrame(uint32_t role) { return role == 0 ? validated_frame : Side().validated_frame[role - 1]; }
	uint64_t& ResolutionEpoch(uint32_t role) { return role == 0 ? resolution_epoch : Side().resolution_epoch[role - 1]; }
	std::atomic<uint64_t>       used_frame {0};
	uint64_t                  touched_tick  = 0;
	uint64_t                  touched_frame = 0;
	static constexpr uint64_t TouchTicks    = 8;
	uint64_t                  span_begin = 0, span_end = 0;
	uint64_t                  transit_epoch = UINT64_MAX;
	const NativeXprDrawState* transit_state = nullptr;
	bool                      read_after_write = false;
	std::atomic<bool>         has_unsettled_dcc {false};
	uint64_t                  validated_images_epoch = 0;
	uint64_t                  validated_gpu_gen = 0;
	uint64_t                  validated_clear_epoch = 0;
	uint64_t                  validated_cpu_epoch = 0;
	uint64_t                  validated_backing_epoch = 0;
	bool                  refused = false;
	static constexpr uint64_t RetryFrames = 300;
	std::shared_ptr<const std::atomic<bool>> retry_wait;
	const ShaderRecompiler::IR::CompiledShaderInfo* program  = nullptr;
	const PipelineCache::Pipeline*                  pipeline = nullptr;
};

struct RenderExecutor::TableFlatStage {
	struct Operand {
		uint32_t index = 0;
		uint32_t base  = 2;
	};
	struct Run {
		std::array<Operand, 3> address;
		int32_t                immediate = 0;
		uint32_t               first = 0, count = 0;
		Operand                records;
		bool                   bounded = false;
	};
	struct EvalOp {
		ShaderRecompiler::IR::TablePlan::EvalOp::Opcode opcode =
		    ShaderRecompiler::IR::TablePlan::EvalOp::Opcode::IAdd32;
		std::array<Operand, 4> args {};
		int32_t                immediate = 0;
		bool                   bounded   = false;
	};
	std::vector<Run>      runs;
	std::vector<uint32_t> level_ends;
	std::vector<EvalOp>   eval_ops;
	std::vector<Operand>  image_words;
	std::vector<uint32_t> image_counts;
	std::vector<Operand>  buffer_words;
	std::vector<Operand>  heap_words;
	std::vector<uint32_t> constants;
	uint32_t              user_words = 0;
};

struct RenderExecutor::TablePair {
	struct Run {
		ShaderRecompiler::IR::TablePlan::Slot read;
		uint32_t                              first = 0, count = 0, level = 0;
	};
	uint64_t                                                    vs = 0, ps = 0;
	int32_t                                                     start_instance = -1;
	bool                                                        refused  = false;
	const char*                                                 refusal  = nullptr;
	std::array<const ShaderRecompiler::IR::CompiledShaderInfo*, 2> programs {};
	std::array<const ShaderModule*, 2>                              tables {};
	std::array<const ShaderRecompiler::IR::ResourcePlan*, 2>        plans {};
	uint64_t                                                        static_key = 0;
	bool                                                            has_pixel  = false;
	std::array<uint64_t, 2>                                         code_hashes {};
	bool                                                            pending = false;
	std::array<std::vector<Run>, 2>                             runs;
	struct PackedRun {
		std::array<uint16_t, 3>   address {};
		uint16_t                  records = NotBounded;
		int32_t                   immediate = 0;
		uint16_t                  first = 0, count = 0;
		static constexpr uint16_t NotBounded = 0xffff;
	};
	struct PackedEvalOp {
		std::array<uint16_t, 4> args {};
		int32_t                 immediate = 0;
		uint8_t                 opcode    = 0;
		uint8_t                 bounded   = 0;
	};
	struct PackedStage {
		std::span<const PackedRun>    runs;
		std::span<const PackedEvalOp> eval_ops;
		std::span<const uint16_t>     level_ends, image_words, buffer_words, heap_words;
		std::span<const uint8_t>      image_counts;
		std::span<const uint32_t>     constants;
		uint32_t                      user_words = 0;
		bool                          valid      = false;
	};
	std::array<PackedStage, 2>      packed;
	std::unique_ptr<std::byte[]>    packed_block;
	const std::byte*                packed_at    = nullptr;
	uint32_t                        packed_bytes = 0;
	std::vector<TableVariant>                                   variants;
	std::vector<std::unique_ptr<TablePair>>                     static_siblings;
	uint32_t                                                    variant_hint = 0;
	uint64_t                                                    store_frame = 0, store_state = 0;
	uint64_t                                                    draw_auto_first_frame = UINT64_MAX;
	std::unordered_map<uint64_t, std::unique_ptr<TableImageSet>, HashedKey> sets;
	TableImageSet*                                              last_set = nullptr;
	TableImageSet*                                              previous_set = nullptr;
	uint64_t                                                    generation = UINT64_MAX;
	struct Roles1 {
		std::array<TableImageSet*, Roles - 1> last_set {}, previous_set {};
		std::array<uint64_t, Roles - 1>       generation;
		Roles1() { generation.fill(UINT64_MAX); }
	};
	TableRoleSide<Roles1> roles;
	TableImageSet*& LastSet(uint32_t role) { return role == 0 ? last_set : roles.Get().last_set[role - 1]; }
	TableImageSet*& PreviousSet(uint32_t role) { return role == 0 ? previous_set : roles.Get().previous_set[role - 1]; }
	uint64_t&       Generation(uint32_t role) { return role == 0 ? generation : roles.Get().generation[role - 1]; }
	void ClearSets() noexcept {
		last_set = previous_set = nullptr;
		if (auto* side = roles.Peek()) {
			side->last_set.fill(nullptr);
			side->previous_set.fill(nullptr);
		}
	}
	std::array<uint32_t, 2> portable {};
	bool                    respecialize = false;
	std::shared_ptr<const std::atomic<bool>> waiting;
	TablePair* next = nullptr;
	uint64_t used_frame = 0;
	uint64_t scout_version = 0;
	std::array<std::vector<ShaderRecompiler::IR::ImageResource>, 2> heap_profiles;
	std::array<std::vector<std::vector<uint32_t>>, 2>               heap_fixed_kinds;
	std::array<std::vector<std::vector<uint32_t>>, 2>               heap_samplers;
	std::array<bool, 2>                                             has_written_buffers {};
	bool                                                            uses_image_heap = false;
};

struct RenderExecutor::TableXpr {
	using Pair    = TablePair;
	using Variant = TableVariant;
	std::unordered_map<uint64_t, Pair, HashedKey> pairs;
	static constexpr uint32_t StoreBudget     = 32;
	static constexpr uint64_t PairSweepFrames = 600, PairKeepFrames = 3600;
	static constexpr size_t   PairsKept       = 2048;
	uint64_t                  pairs_swept     = 0;
	static constexpr size_t PairCacheEntries = 4096;
	std::array<std::pair<uint64_t, Pair*>, PairCacheEntries> pair_cache {};
	std::array<uint64_t, 3> found_key {};
	Pair*                   found_pair = nullptr;
	uint64_t collected  = 0;
	uint64_t epoch = 0, seen_epoch = 0;
	Pair*    store       = nullptr;
	uint64_t store_state = 0, store_frame = 0;
	uint32_t store_requests = 0;
	TableWords                           words;
	std::vector<uint32_t>                lod_stats;
	std::vector<uint64_t>                addresses;
	std::array<uint64_t, 2048> mapped {};
	uint64_t                   mapping_epoch = UINT64_MAX;
	struct BlockUploadCache {
		uint64_t              tick   = UINT64_MAX;
		uint64_t              lap    = UINT64_MAX;
		uint64_t              hash   = 0;
		vk::DeviceAddress     device = 0;
		std::vector<uint32_t> words;
	};
	static constexpr size_t                                        BlockUploadEntries = 16;
	std::array<std::array<BlockUploadCache, BlockUploadEntries>, 2> block_upload;
	Pair*                     last_pair    = nullptr;
	size_t                    last_variant = 0;
	const NativeXprDrawState* last_state   = nullptr;
	bool                      last_indexed = true;
	const TableImageSet*      last_set     = nullptr;
	struct Memo {
		const Pair*               pair    = nullptr;
		uint64_t                  key     = 0;
		uint64_t                  epoch   = 0;
		const NativeXprDrawState* state   = nullptr;
		TableImageSet*            set     = nullptr;
		uint32_t                  variant = 0;
	};
	static constexpr size_t     MemoEntries = 4096;
	std::array<Memo, MemoEntries> memo {};
	uint64_t                    memo_epoch  = 1;
	TableImageSet*              memo_set    = nullptr;
	uint64_t                    memo_verify_count = 0;
	bool                        memo_verify       = false;
	[[nodiscard]] Memo& MemoAt(const Pair* pair, uint64_t key) {
		return memo[((reinterpret_cast<uintptr_t>(pair) * 0x9e3779b97f4a7c15ull) ^ (key * 0xc2b2ae3d27d4eb4full)) >> 52u];
	}
	uint64_t                  images_epoch = 0;
	uint64_t                  draw_seq = 0;
	struct HeldBuffer {
		uint64_t begin = 0, end = 0, cpu_epoch = 0, registration = 0, global_cpu_epoch = 0;
		Buffer*  buffer = nullptr;
	};
	HeldBuffer                   args;
	std::array<HeldBuffer, 8192> indices;
	struct alignas(64) ResolvedBuffer {
		std::array<uint32_t, 4> words {};
		uint32_t                dwords = 0, special = 0;
		vk::DeviceAddress       device = 0;
		uint64_t                global_cpu_epoch = 0, size = 0, cpu_epoch = 0, registration = 0;
		[[nodiscard]] uint64_t Address() const noexcept {
			return uint64_t {words[0]} | ((uint64_t {words[1]} & 0xffffu) << 32u);
		}
	};
	static_assert(sizeof(ResolvedBuffer) == 64);
	static constexpr uint64_t RingCopyMark     = uint64_t {1} << 63u;
	static constexpr uint64_t ClampedMark      = uint64_t {1} << 62u;
	static constexpr uint64_t RegistrationMask = ~(RingCopyMark | ClampedMark);
	static constexpr uint64_t RingEpochBits    = 22u;
	static constexpr uint64_t RingEpochMask    = (uint64_t {1} << RingEpochBits) - 1u;
	static constexpr uint64_t RingGenShift     = 22u;
	static constexpr uint64_t RingGenBits      = 24u;
	static constexpr uint64_t RingGenMask      = (uint64_t {1} << RingGenBits) - 1u;
	static constexpr uint64_t RingTickShift    = 46u;
	static constexpr uint64_t RingTickMask     = (uint64_t {1} << 16u) - 1u;
	[[nodiscard]] static constexpr uint64_t PackRingRegistration(uint64_t epoch, uint64_t gen_delta,
	                                                             uint64_t tick_delta, bool clamped) noexcept {
		return RingCopyMark | (clamped ? ClampedMark : 0u) | (epoch & RingEpochMask) |
		       ((gen_delta & RingGenMask) << RingGenShift) | ((tick_delta & RingTickMask) << RingTickShift);
	}
	static constexpr size_t           ResolvedEntries = 65536;
	std::unique_ptr<ResolvedBuffer[]> resolved = std::make_unique<ResolvedBuffer[]>(ResolvedEntries);
	struct RingCopy {
		uint64_t          address = 0, size = 0, observation = 0, tick = 0, lap = 0, cpu_epoch = 0, gpu_gen = 0;
		vk::DeviceAddress device = 0;
	};
	static constexpr size_t           RingCopies = 4096;
	std::unique_ptr<RingCopy[]>       ring_copies = std::make_unique<RingCopy[]>(RingCopies);
	uint32_t                          special_generation = 1;
	uint32_t                          start_generation   = 1;
	uint64_t                          resolved_mapping_epoch = UINT64_MAX;
	bool                              any_clamped            = false;
	std::array<uint64_t, ResolvedEntries / 64u> resolved_live_mask {};
	std::array<uint64_t, ResolvedEntries / 64u> clamped_mask {};
	std::vector<uint32_t>             clamped_slots;
	void MarkResolvedLive(size_t slot, bool clamped) noexcept {
		const size_t   word = slot >> 6u;
		const uint64_t bit  = uint64_t {1} << (slot & 63u);
		resolved_live_mask[word] |= bit;
		if (clamped && (clamped_mask[word] & bit) == 0u) {
			clamped_mask[word] |= bit;
			clamped_slots.push_back(static_cast<uint32_t>(slot));
		}
	}
	void ClearResolvedSlot(size_t slot) noexcept {
		resolved[slot].device = 0u;
		resolved_live_mask[slot >> 6u] &= ~(uint64_t {1} << (slot & 63u));
	}
	static constexpr size_t                           NoImageStartEntries = 4096;
	std::array<std::pair<uint64_t, uint64_t>, NoImageStartEntries> no_image_start {};
	uint64_t                          resolved_start = UINT64_MAX, resolved_mapping = UINT64_MAX;
	std::array<std::vector<std::pair<std::array<uint32_t, 4>, ResolvedBuffer*>>, 2> entries;
	const TablePair*                                                                gathered = nullptr;
	struct WrittenRange {
		std::array<uint32_t, 4> words {};
		uint32_t                special = 0;
		bool                    image_checked = false;
		uint64_t                address = 0, size = 0;
	};
	static constexpr size_t                WrittenEntries = 1024;
	std::array<WrittenRange, WrittenEntries> written;
	struct PassSyncedRange {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	struct PassSyncedSeen {
		uint64_t begin = 0;
		uint64_t end   = 0;
		uint64_t gen   = 0;
	};
	static constexpr size_t                           PassSyncedMaxEntries  = 4096;
	static constexpr size_t                           PassSyncedSeenEntries = 4096;
	std::vector<PassSyncedRange>                      pass_synced;
	std::array<PassSyncedSeen, PassSyncedSeenEntries> pass_synced_seen {};
	uint64_t                                          pass_synced_epoch        = UINT64_MAX;
	uint64_t                                          pass_synced_registration = UINT64_MAX;
	uint64_t                                          pass_synced_gpu_gen      = UINT64_MAX;
	uint64_t                                          pass_synced_mapping      = UINT64_MAX;
	Buffer*                                           pass_synced_owner        = nullptr;
	uint64_t                                          pass_synced_gen          = 1;
	uint64_t                                          pass_synced_min          = UINT64_MAX;
	uint64_t                                          pass_synced_max          = 0;
	static size_t PassSyncedHash(uint64_t begin, uint64_t end) noexcept {
		return static_cast<size_t>(((begin * 0x9e3779b97f4a7c15ull) ^ (end * 0xc2b2ae3d27d4eb4full)) >> 52u);
	}
	[[nodiscard]] bool PassSyncedFull(uint64_t pass_epoch, uint64_t registration, uint64_t gpu_gen,
	                                  uint64_t mapping_epoch, const Buffer* cur_mirror) const noexcept {
		return pass_synced.size() >= PassSyncedMaxEntries && pass_synced_owner == cur_mirror &&
		       pass_synced_epoch == pass_epoch && pass_synced_registration == registration &&
		       pass_synced_gpu_gen == gpu_gen && pass_synced_mapping == mapping_epoch;
	}
	struct PendingPassRange {
		uint64_t begin = 0;
		uint64_t end   = 0;
		Buffer*  owner = nullptr;
	};
	std::vector<PendingPassRange> pending_pass_synced;
	[[nodiscard]] Buffer* FindPassSynced(uint64_t address, uint64_t size, uint64_t pass_epoch, uint64_t registration,
	                                     uint64_t gpu_gen, uint64_t mapping_epoch,
	                                     const Buffer* cur_mirror) noexcept {
		if (pass_synced.empty() || cur_mirror == nullptr || pass_synced_owner != cur_mirror ||
		    pass_synced_epoch != pass_epoch || pass_synced_registration != registration ||
		    pass_synced_gpu_gen != gpu_gen || pass_synced_mapping != mapping_epoch || size == 0) {
			return nullptr;
		}
		const uint64_t end = address + size;
		if (end <= pass_synced_min || address >= pass_synced_max) {
			return nullptr;
		}
		auto& seen = pass_synced_seen[PassSyncedHash(address, end)];
		if (seen.gen == pass_synced_gen && seen.begin == address && seen.end == end) {
			return pass_synced_owner;
		}
		const auto it = std::upper_bound(pass_synced.begin(), pass_synced.end(), address,
		                                 [](uint64_t addr, const PassSyncedRange& r) { return addr < r.begin; });
		if (it != pass_synced.begin() && end <= (it - 1)->end) {
			seen = {address, end, pass_synced_gen};
			return pass_synced_owner;
		}
		return nullptr;
	}
	void RecordPassSynced(uint64_t begin, uint64_t end, uint64_t pass_epoch, uint64_t registration, uint64_t gpu_gen,
	                      uint64_t mapping_epoch, Buffer* owner) {
		if (owner == nullptr || end <= begin) return;
		if (pass_synced_owner != owner || pass_synced_epoch != pass_epoch ||
		    pass_synced_registration != registration || pass_synced_gpu_gen != gpu_gen ||
		    pass_synced_mapping != mapping_epoch) {
			pass_synced_epoch        = pass_epoch;
			pass_synced_registration = registration;
			pass_synced_gpu_gen      = gpu_gen;
			pass_synced_mapping      = mapping_epoch;
			pass_synced_owner        = owner;
			pass_synced.clear();
			pass_synced_min          = UINT64_MAX;
			pass_synced_max          = 0;
			if (++pass_synced_gen == 0u) {
				pass_synced_seen.fill({});
				pass_synced_gen = 1u;
			}
		}
		auto& seen = pass_synced_seen[PassSyncedHash(begin, end)];
		if (seen.gen == pass_synced_gen && seen.begin == begin && seen.end == end) {
			return;
		}
		if (pass_synced.size() >= PassSyncedMaxEntries) {
			return;
		}
		const auto it = std::lower_bound(pass_synced.begin(), pass_synced.end(), begin,
		                                 [](const PassSyncedRange& r, uint64_t addr) { return r.end < addr; });
		if (it != pass_synced.end() && it->begin <= begin && it->end >= end) {
			seen = {begin, end, pass_synced_gen};
			return;
		}
		if (it != pass_synced.end() && it->begin <= end) {
			it->begin          = std::min(it->begin, begin);
			uint64_t merged_end = std::max(it->end, end);
			auto     next       = it + 1;
			while (next != pass_synced.end() && next->begin <= merged_end) {
				merged_end = std::max(merged_end, next->end);
				++next;
			}
			it->end = merged_end;
			if (next != it + 1) {
				pass_synced.erase(it + 1, next);
			}
		} else {
			if (pass_synced.size() >= PassSyncedMaxEntries) {
				return;
			}
			pass_synced.insert(it, {begin, end});
		}
		pass_synced_min = std::min(pass_synced_min, begin);
		pass_synced_max = std::max(pass_synced_max, end);
		seen            = {begin, end, pass_synced_gen};
	}
	std::array<std::vector<uint32_t>, 2> blocks;
	std::array<std::vector<uint32_t>, 2> evals;
	std::array<std::vector<uint32_t>, 2> heap_words;
	std::array<ShaderRecompiler::IR::ResourceSnapshot, 2> snapshots;
	std::array<ShaderStageRuntime, 2>                     runtimes;
	std::array<PreparedBindings, 2>                       prepared;
	ShaderRecompiler::IR::ResourceSpecialization          specialization;
	std::array<const ShaderModule*, 2>                     spec_tables {};
	std::array<const ShaderRecompiler::IR::ResourcePlan*, 2> spec_plans {};
	std::array<uint32_t, 2>                                spec_portable {};
	std::array<uint64_t, 2>                                spec_valid {};
	std::array<std::array<std::array<uint32_t, 3>, 64>, 2> spec_meta {};
	struct RegionClean {
		uint64_t region = UINT64_MAX;
		uint64_t mod_epoch = 0;
		uint64_t last_changed_global = 0;
		uint64_t checked_seq = 0;
	};
	std::array<RegionClean, 256> region_clean {};
	uint64_t                     region_clean_seq = 1;
	uint64_t                     ring_epoch = 1;
	uint64_t                     ring_window = UINT64_MAX;
	uint64_t                     ring_gpu_gen = UINT64_MAX;
	uint64_t                     ring_gpu_gen_base = 0;
	uint64_t                     ring_tick = UINT64_MAX;
	uint64_t                     ring_tick_base = 0;
	uint64_t                     ring_lap = UINT64_MAX;
	TableCount::Batch            count_batch;
};
void RenderExecutor::TableMemoRetired() {
	if (m_table_xpr) ++m_table_xpr->memo_epoch;
}
static void TableMemoChecked(uint32_t differ, uint64_t vs, uint64_t ps, uint64_t key) {
	if (differ == 0) return;
	LiveCounters::Add(LiveCounters::TableMemoMismatch);
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) < 8)
		std::printf("TABLE_MEMO_MISMATCH vs=0x%llx ps=0x%llx key=0x%llx variant=%d state=%d set=%d\n",
		            static_cast<unsigned long long>(vs), static_cast<unsigned long long>(ps),
		            static_cast<unsigned long long>(key), (differ & 1u) != 0 ? 1 : 0, (differ & 2u) != 0 ? 1 : 0,
		            (differ & 4u) != 0 ? 1 : 0);
}

template <typename Pair>
static uint64_t TableScoutHash(const Pair& pair) {
	const std::array<uint64_t, 3> key {pair.vs, pair.ps, static_cast<uint32_t>(pair.start_instance)};
	return XXH3_64bits(key.data(), sizeof(key));
}

void RenderExecutor::TableReset(TablePair& pair) {
	if (pair.scout_version != 0) Scout::Retire(TableScoutHash(pair), pair.scout_version);
	auto& table = *m_table_xpr;
	EXIT_IF(Role() != 0);
	++table.memo_epoch;
	if (table.gathered == &pair) table.gathered = nullptr;
	for (auto& [words, set]: pair.sets) {
		NativeXprRetireSet(set->pool, set->set);
		NativeXprRetireSet(set->fragment_pool, set->fragment_set);
	}
	for (auto& sibling: pair.static_siblings) {
		if (table.gathered == sibling.get()) table.gathered = nullptr;
		for (auto& [words, set]: sibling->sets) {
			NativeXprRetireSet(set->pool, set->set);
			NativeXprRetireSet(set->fragment_pool, set->fragment_set);
		}
	}
	if (table.store == &pair) table.store = nullptr;
	if (table.last_pair == &pair) table.last_pair = nullptr;
	table.last_set = nullptr;
	table.spec_valid = {};
	table.spec_tables = {};
	table.spec_plans = {};
	++table.epoch;
	pair = {.vs = pair.vs, .ps = pair.ps, .start_instance = pair.start_instance, .generation = pair.generation,
	        .roles = std::move(pair.roles), .portable = pair.portable};
	pair.ClearSets();
}

void RenderExecutor::TableForgetStates() {
	auto* table = m_table_xpr.get();
	if (table == nullptr) return;
	++table->memo_epoch;
	table->last_pair  = nullptr;
	table->last_state = nullptr;
	table->last_set   = nullptr;
	table->spec_valid = {};
	table->spec_tables = {};
	table->spec_plans = {};
	++table->epoch;
	const auto clear_sets = [](TablePair& held) {
		for (auto& [words, set]: held.sets)
			if (set->transit_state != nullptr) {
				set->transit_state = nullptr;
				set->transit_epoch = UINT64_MAX;
			}
	};
	for (auto& [key, pair]: table->pairs) {
		clear_sets(pair);
		for (auto& sibling: pair.static_siblings) clear_sets(*sibling);
	}
}

void RenderExecutor::TableSweepPairs() {
	auto* table = m_table_xpr.get();
	if (table == nullptr || Role() != 0) return;
	const auto frame = m_context.FrameNumber();
	if (frame - table->pairs_swept < TableXpr::PairSweepFrames) return;
	if (kyty_local_speculations_live.load(std::memory_order_seq_cst) != 0) return;
	table->pairs_swept = frame;
	if (table->pairs.size() <= TableXpr::PairsKept) return;
	const auto write = CatalogWrite();
	if (kyty_local_speculations_live.load(std::memory_order_seq_cst) != 0) {
		table->pairs_swept = frame - TableXpr::PairSweepFrames;
		return;
	}
	const size_t before = table->pairs.size();
	std::erase_if(table->pairs, [&](auto& item) {
		auto& pair = item.second;
		if (pair.used_frame + TableXpr::PairKeepFrames >= frame || pair.waiting) return false;
		if (pair.scout_version != 0) Scout::Retire(TableScoutHash(pair), pair.scout_version);
		for (auto& [words, set]: pair.sets) {
			NativeXprRetireSet(set->pool, set->set);
			NativeXprRetireSet(set->fragment_pool, set->fragment_set);
		}
		for (auto& sibling: pair.static_siblings) {
			for (auto& [words, set]: sibling->sets) {
				NativeXprRetireSet(set->pool, set->set);
				NativeXprRetireSet(set->fragment_pool, set->fragment_set);
			}
		}
		return true;
	});
	const size_t after = table->pairs.size();
	if (after == before) return;
	++table->memo_epoch;
	table->pair_cache         = {};
	table->found_key          = {};
	table->found_pair         = nullptr;
	table->store              = nullptr;
	table->gathered           = nullptr;
	table->last_pair          = nullptr;
	table->last_state         = nullptr;
	table->last_set           = nullptr;
	++table->epoch;
	for (auto& [key, pair]: table->pairs) pair.next = nullptr;
	if (SlowLog::HitchThreshold() > 0.0)
		std::printf("[tsc %llu] table pairs %zu -> %zu\n", static_cast<unsigned long long>(__rdtsc()), before, after);
}

RenderExecutor::TableXpr& RenderExecutor::OwnTable() {
	if (!m_table_xpr) m_table_xpr = {new TableXpr {}, [](TableXpr* table) { delete table; }};
	return *m_table_xpr;
}

template <typename Pair>
static void TablePrefetchPair(const Pair& pair) {
	for (size_t line = 0; line < sizeof(Pair); line += 64) __builtin_prefetch(reinterpret_cast<const char*>(&pair) + line);
}
template <typename Pair, typename Set>
static void TablePrefetchArrays(const Pair& pair, const Set* set) {
	const auto lines = [](const auto& items) {
		const auto* at    = reinterpret_cast<const char*>(items.data());
		const auto  bytes = std::min<size_t>(items.size() * sizeof(*items.data()), 256);
		for (size_t offset = 0; offset < bytes; offset += 64) __builtin_prefetch(at + offset);
	};
	for (uint32_t offset = 0; offset < std::min<uint32_t>(pair.packed_bytes, 2048); offset += 64)
		__builtin_prefetch(pair.packed_at + offset);
	for (uint32_t st = 0; st < 2 && pair.programs[st] != nullptr; ++st) {
		lines(pair.programs[st]->table_plan.buffers);
		lines(pair.programs[st]->info.buffers);
	}
	if (set != nullptr) {
		__builtin_prefetch(set);
		lines(set->words);
	}
}

RenderExecutor::TableResult RenderExecutor::TableTry(CommandBuffer& buffer, std::span<const uint64_t> commands,
                                                     uint64_t index_base, uint64_t index_bytes,
                                                     vk::IndexType index_type, const NativeXprDirectDraw* direct) {
	auto& table = OwnTable();
	TableSweepPairs();
	LiveCensus::Scope census(LiveCensus::DrawPhase, 0x7ab1e, 0);
	auto*       catalog = CatalogTable();
	auto&       cache   = *m_native_xpr;
	const auto& sh      = buffer.GetShaders();
	const auto& vs      = sh.GetVs();
	if (vs.es_regs.data_addr == 0 ||
	    buffer.GetUserConfig().GetPrimType() == Prospero::PrimitiveType::kPatch)
		return Spec::Refuse("table: stages"), TableResult::Native;
	const auto frame      = m_context.FrameNumber();
	const auto vs_address = vs.es_regs.data_addr, ps_address = sh.GetPs().ps_regs.data_addr;
	const std::array<uint64_t, 3> pair_key {vs_address, ps_address, static_cast<uint32_t>(TableStartInstance(vs))};
	auto* own   = Role() != 0 ? nullptr : &table.pairs;
	auto* known = own != nullptr && table.found_key == pair_key ? table.found_pair : nullptr;
	if (known == nullptr) {
		const auto pair_hash = XXH3_64bits(pair_key.data(), sizeof(pair_key));
		const auto found = catalog == nullptr || Role() == 0 ? decltype(catalog->pairs.end()) {} : catalog->pairs.find(pair_hash);
		if (Role() != 0 && (catalog == nullptr || found == catalog->pairs.end())) return Spec::Refuse("table store"), TableResult::Native;
		auto&      cached  = table.pair_cache[pair_hash & (TableXpr::PairCacheEntries - 1)];
		known        = own != nullptr && cached.first == pair_hash ? cached.second : nullptr;
		if (known == nullptr) {
			auto it = own != nullptr ? own->find(pair_hash) : found;
			if (own != nullptr && it == own->end()) {
				const auto write    = CatalogWrite();
				it                  = own->try_emplace(pair_hash).first;
				Spec::Refuse("pair: created");
				auto& fresh         = it->second;
				fresh.vs            = vs_address;
				fresh.ps            = ps_address;
				fresh.start_instance = TableStartInstance(vs);
			}
			known = &it->second;
			if (own != nullptr) cached = {pair_hash, known};
		}
		if (own != nullptr) {
			table.found_key  = pair_key;
			table.found_pair = known;
		}
	}
	auto& pair = *known;
	TablePrefetchPair(pair);
	if (Role() == 0) pair.used_frame = frame;
	if (pair.vs != vs_address || pair.ps != ps_address || pair.start_instance != TableStartInstance(vs))
		return Spec::Refuse("table: pair key"), TableResult::Native;
	if (const auto generation = ShaderMapGeneration(); generation != pair.Generation(Role())) {
		bool changed = pair.programs[0] != nullptr &&
		               (ShaderHashAt(vs_address) != pair.programs[0]->shader_hash ||
		                (pair.programs[1] != nullptr && ShaderHashAt(ps_address) != pair.programs[1]->shader_hash));
		if (!changed) {
			for (const auto& sibling: pair.static_siblings) {
				if (sibling->programs[1] != nullptr && ShaderHashAt(ps_address) != sibling->programs[1]->shader_hash) {
					changed = true;
					break;
				}
			}
		}
		if (changed) {
			if (Role() != 0) return Spec::Refuse("table: shaders changed"), TableResult::Native;
			const auto write = CatalogWrite();
			pair.portable    = {};
			Spec::Refuse("reset: shader hash changed");
			TableReset(pair);
		}
		pair.Generation(Role()) = generation;
	}
	if (pair.respecialize) {
		if (Role() != 0) return Spec::Refuse("table: shaders changed"), TableResult::Native;
		const auto write = CatalogWrite();
		Spec::Refuse("reset: respecialize");
		TableReset(pair);
	} else {
		for (auto& sibling: pair.static_siblings) {
			if (!sibling->respecialize) continue;
			if (Role() != 0) return Spec::Refuse("table: shaders changed"), TableResult::Native;
			const auto write = CatalogWrite();
			Spec::Refuse("reset: respecialize");
			++table.memo_epoch;
			++table.epoch;
			if (table.last_pair == &pair) table.last_pair = nullptr;
			table.last_set = nullptr;
			if (table.gathered == sibling.get()) table.gathered = nullptr;
			for (auto& [words, set]: sibling->sets) {
				NativeXprRetireSet(set->pool, set->set);
				NativeXprRetireSet(set->fragment_pool, set->fragment_set);
			}
			for (auto& v: pair.variants) {
				if (v.owner == sibling.get()) {
					v.pipeline = nullptr;
					v.refused  = false;
				}
			}
			*sibling = {.vs             = sibling->vs,
			            .ps             = sibling->ps,
			            .start_instance = sibling->start_instance,
			            .static_key     = sibling->static_key,
			            .has_pixel      = sibling->has_pixel,
			            .generation     = sibling->generation,
			            .roles          = std::move(sibling->roles),
			            .portable       = sibling->portable};
			sibling->ClearSets();
		}
	}
	if (pair.refused) {
		m_table_try_refused     = true;
		m_table_try_refused_why = pair.refusal;
		TableCount::Add(pair.refusal, TableCount::DrawRefused);
		return Spec::Refuse("table: pair refused"), TableResult::Native;
	}
	if (FrameGen::Enabled() && pair.programs[0] != nullptr &&
	    FrameGen::IsGbufferVertexShader(pair.programs[0]->shader_hash) && (Role() != 0 || FrameGen::WantsCamera()))
		return Spec::Refuse("table: frame generation camera"), TableResult::Native;
	const auto request_store = [&] {
		if (Spec::Current() != nullptr) return Spec::Refuse("table store"), TableResult::Native;
		if (direct != nullptr && !direct->indexed) {
			if (pair.draw_auto_first_frame == UINT64_MAX) {
				pair.draw_auto_first_frame = frame;
				return Spec::Refuse("deferred: DrawAuto first frame"), TableResult::Native;
			}
			if (pair.draw_auto_first_frame == frame) {
				return Spec::Refuse("deferred: DrawAuto first frame"), TableResult::Native;
			}
		}
		if (pair.waiting) {
			if (!pair.waiting->load(std::memory_order_acquire))
				return Spec::Refuse("deferred: programs compiling"), LiveCounters::Add(LiveCounters::TableStoreDeferred), TableResult::Deferred;
			pair.waiting.reset();
		}
		if (table.store_frame != frame) {
			table.store_frame    = frame;
			table.store_requests = 0;
		}
		if (pair.store_frame == frame && pair.store_state == cache.state_key)
			return Spec::Refuse("deferred: stored this frame"), LiveCounters::Add(LiveCounters::TableStoreDeferred), TableResult::Deferred;
		if (table.store_requests >= TableXpr::StoreBudget)
			return Spec::Refuse("deferred: store budget"), LiveCounters::Add(LiveCounters::TableStoreDeferred), TableResult::Native;
		++table.store_requests;
		Spec::Refuse("store: requested");
		pair.store_frame  = frame;
		pair.store_state  = cache.state_key;
		table.store       = &pair;
		table.store_state = cache.state_key;
		return TableResult::Store;
	};
	const bool memo = Role() == 0;
	if (memo) {
		auto& entry = table.MemoAt(&pair, cache.state_key);
		if (entry.pair == &pair && entry.key == cache.state_key && entry.epoch == table.memo_epoch &&
		    entry.variant < pair.variants.size() && pair.programs[0] != nullptr) {
			auto& memo_variant = pair.variants[entry.variant];
			bool verify = false, differs = false;
			if (const auto every = TableMemoVerifyEvery();
			    every > 0 && memo_variant.state == cache.state_key && memo_variant.pipeline != nullptr &&
			    !memo_variant.refused && ++table.memo_verify_count % static_cast<uint64_t>(every) == 0) {
				verify           = true;
				const bool hinted = pair.variant_hint < pair.variants.size() &&
				                    pair.variants[pair.variant_hint].state == cache.state_key;
				const auto full_variant =
				    hinted ? pair.variant_hint
				           : static_cast<uint32_t>(std::ranges::find(pair.variants, cache.state_key, &TableXpr::Variant::state) -
				                                   pair.variants.begin());
				const NativeXprDrawState* full_state = nullptr;
				if (cache.last_state != nullptr && cache.last_state_key == cache.state_key) {
					full_state = cache.last_state;
				} else {
					const auto& states   = Catalog().NativeXprState().states;
					const auto  state_it = states.find(cache.state_key);
					if (state_it != states.end()) full_state = state_it->second.get();
				}
				LiveCounters::Add(LiveCounters::TableMemoVerified);
				const uint32_t differ = (full_variant != entry.variant ? 1u : 0u) | (full_state != entry.state ? 2u : 0u);
				TableMemoChecked(differ, pair.vs, pair.ps, cache.state_key);
				if (differ != 0) {
					differs     = true;
					entry.epoch = 0;
				}
			}
			if (!differs && memo_variant.state == cache.state_key && memo_variant.pipeline != nullptr &&
			    !memo_variant.refused) {
				const auto& memo_state = *entry.state;
				pair.variant_hint      = entry.variant;
				auto& active = memo_variant.owner != nullptr ? *memo_variant.owner : pair;
				TablePrefetchArrays(active, active.LastSet(Role()));
				if (!NativeXprTargetsCurrent(memo_state))
					return LiveCounters::Add(LiveCounters::TableStoreTargets), request_store();
				LiveCounters::Add(LiveCounters::TableMemoHits);
				table.memo_set     = entry.set;
				table.memo_verify  = verify;
				const auto result  = TableDraw(buffer, pair, memo_variant, memo_state, commands, index_base, index_bytes,
				                               index_type, direct);
				table.memo_set     = nullptr;
				table.memo_verify  = false;
				return result;
			}
		}
	}
	const bool hint    = pair.variant_hint < pair.variants.size() && pair.variants[pair.variant_hint].state == cache.state_key;
	const auto variant = hint ? pair.variants.begin() + pair.variant_hint
	                          : std::ranges::find(pair.variants, cache.state_key, &TableXpr::Variant::state);
	if (variant != pair.variants.end()) pair.variant_hint = static_cast<uint32_t>(variant - pair.variants.begin());
	if (variant != pair.variants.end() && variant->refused) return Spec::Refuse("table: variant refused"), TableResult::Native;
	if (pair.programs[0] == nullptr || variant == pair.variants.end() || variant->pipeline == nullptr) {
		Spec::Refuse(pair.programs[0] == nullptr ? (pair.pending ? "wait: programs pending" : "wait: no programs")
		             : variant == pair.variants.end() ? "wait: no variant" : "wait: pipeline null");
		return LiveCounters::Add(LiveCounters::TableStoreVariant), request_store();
	}
	if (cache.last_state == nullptr || cache.last_state_key != cache.state_key) {
		const auto& states   = Catalog().NativeXprState().states;
		const auto  state_it = states.find(cache.state_key);
		if (state_it == states.end()) return Spec::Refuse("table: no captured state"), request_store();
		cache.last_state_key = cache.state_key;
		cache.last_state     = state_it->second.get();
	}
	const auto& draw_state = *cache.last_state;
	auto& active = variant->owner != nullptr ? *variant->owner : pair;
	TablePrefetchArrays(active, active.LastSet(Role()));
	if (!NativeXprTargetsCurrent(draw_state)) return LiveCounters::Add(LiveCounters::TableStoreTargets), request_store();
	const auto result = TableDraw(buffer, pair, *variant, draw_state, commands, index_base, index_bytes, index_type, direct);
	if (memo && result == TableResult::Drawn)
		table.MemoAt(&pair, cache.state_key) = {&pair, cache.state_key, table.memo_epoch, &draw_state,
		                                        const_cast<TableImageSet*>(table.last_set),
		                                        static_cast<uint32_t>(variant - pair.variants.begin())};
	return result;
}

bool RenderExecutor::TableContinue(CommandBuffer& buffer, std::span<const uint64_t> commands, uint64_t index_base,
                                   uint64_t index_bytes, vk::IndexType index_type, const NativeXprDirectDraw* direct) {
	if (kyty_local_table_xpr_mode.load(std::memory_order_relaxed) < 2 || !m_table_xpr || !m_native_xpr) return false;
	auto& table = OwnTable();
	Spec::Refuse("continue: tried");
	if (table.last_pair == nullptr) return Spec::Refuse("continue: no last pair"), false;
	const bool indexed = direct == nullptr || direct->indexed;
	if (buffer.IsInvalid() || indexed != table.last_indexed ||
	    (indexed && (index_base == 0 || index_bytes == 0)) || commands.size() > 64)
		return Spec::Refuse("continue: draw shape"), false;
	if (table.last_pair->Generation(Role()) != ShaderMapGeneration())
		return Spec::Refuse("continue: shader map generation"), false;
	if (table.last_pair->start_instance != TableStartInstance(buffer.GetShaders().GetVs()))
		return Spec::Refuse(g_table_offsets_key < 0 || table.last_pair->start_instance < 0 ? "continue: direct/indirect switch"
		                                                                                   : "continue: other offsets"), false;
	auto&       variant = table.last_pair->variants[table.last_variant];
	const auto& emit    = m_native_xpr->emit;
	if (emit.generation != m_context.GetCommandScheduler().GetDynamicState().Generation())
		return Spec::Refuse("continue: emit generation"), false;
	if (table.last_state == nullptr || emit.state != table.last_state) return Spec::Refuse("continue: emit state"), false;
	if (emit.pipeline != variant.pipeline) return Spec::Refuse("continue: emit pipeline"), false;
	if (!NativeXprTargetsCurrent(*table.last_state)) return Spec::Refuse("continue: targets"), false;
	if (TableDraw(buffer, *table.last_pair, variant, *table.last_state, commands, index_base, index_bytes, index_type,
	              direct) != TableResult::Drawn)
		return Spec::Refuse("continue: draw refused"), false;
	LiveCounters::Add(LiveCounters::TableContinued, std::max<size_t>(commands.size(), 1));
	return true;
}

static int64_t TableLearnPortable() {
	static auto& value = LiveSwitch::Find("table_learn_portable", 0);
	return Spec::On() ? value.load(std::memory_order_relaxed) : 0;
}

RenderExecutor::TableImageSet* RenderExecutor::TableResolveSet(CommandBuffer& buffer, TablePair& pair,
                                                               const TableVariant*       variant,
                                                               const NativeXprDrawState* draw_state,
                                                               std::span<const uint32_t> words) {
	(void)buffer;
	if (Spec::Current() != nullptr) return Spec::Refuse("table image set"), nullptr;
	auto       set      = std::make_unique<TableImageSet>();
	auto&      table    = OwnTable();
	auto&      textures = m_context.GetTextureCache();
	const auto epoch    = textures.ResolutionEpoch();
	auto&      buffers  = m_context.GetBufferCache();
	const auto stages   = pair.programs[1] != nullptr ? 2u : 1u;
	set->words.assign(words.begin(), words.end());
	set->validated_frame = m_context.FrameNumber();
	const auto publish = [&] {
		const auto write = CatalogWrite();
		auto&      slot  = pair.sets[XXH3_64bits(words.data(), words.size() * sizeof(uint32_t))];
		if (slot) {
			NativeXprRetireSet(slot->pool, slot->set);
			NativeXprRetireSet(slot->fragment_pool, slot->fragment_set);
			pair.ClearSets();
			++m_table_xpr->epoch;
		}
		slot = std::move(set);
		return slot.get();
	};
	const auto refuse = [&](const char* reason) {
		static std::atomic<uint32_t> reports[2] {};
		if (reports[pair.ps != 0 ? 1 : 0].fetch_add(1, std::memory_order_relaxed) < 32)
			std::printf("Table: VS 0x%llx PS 0x%llx image set refused: %s\n", static_cast<unsigned long long>(pair.vs),
			            static_cast<unsigned long long>(pair.ps), reason);
		set->refused = true;
		return publish();
	};
	size_t at = 0;
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& plan     = pair.programs[st]->table_plan;
		auto&       snapshot = table.snapshots[st];
		snapshot.buffers.resize(plan.buffers.size());
		for (size_t i = 0; i < plan.buffers.size(); ++i) {
			snapshot.buffers[i]             = {};
			snapshot.buffers[i].dword_count = 4;
			std::copy_n(table.entries[st][i].first.begin(), 4, snapshot.buffers[i].dwords.begin());
		}
		const auto take = [&](uint32_t count, ShaderRecompiler::IR::DescriptorValue& value) {
			value             = {};
			value.dword_count = count;
			std::copy_n(words.begin() + static_cast<std::ptrdiff_t>(at), count, value.dwords.begin());
			at += count;
		};
		const auto base_images = pair.plans[st]->info.images.size();
		snapshot.images.resize(base_images);
		for (size_t i = 0; i < base_images; ++i) {
			if (plan.images[i].count != 0) take(plan.images[i].count, snapshot.images[i]);
			else snapshot.images[i] = {.dword_count = 8u};
		}
		snapshot.samplers.resize(plan.samplers.size());
		for (size_t i = 0; i < plan.samplers.size(); ++i) take(plan.samplers[i].count, snapshot.samplers[i]);
		snapshot.flattened_srt.clear();
		uint32_t user_words = 0;
		for (const auto reg: pair.programs[st]->info.user_data_registers)
			user_words = std::max<uint32_t>(user_words, reg - pair.programs[st]->user_data_base + 1);
		snapshot.user_data.assign(user_words, 0u);
		snapshot.specialization_reads.clear();
		snapshot.image_tables.clear();
		snapshot.uniform_fill = {};
		auto& specialization = table.specialization;
		if (!m_context.GetPipelineCache().SpecializeDirectResources(
		        *pair.plans[st], snapshot, specialization,
		        pair.uses_image_heap ? &pair.tables[st]->specialization : nullptr))
			return refuse("resources that do not specialize");
		if (specialization.images != pair.tables[st]->specialization.images ||
		    specialization.samplers != pair.tables[st]->specialization.samplers)
			return refuse(st == 0 ? "another specialization (VS)" : "another specialization (PS)");
		table.runtimes[st] = {.module = pair.tables[st], .resources = &snapshot};
	}
	struct Unbind {
		RenderExecutor& executor;
		~Unbind() { executor.ResetBindings(); }
	} unbind {*this};
	for (uint32_t st = 0; st < stages; ++st) PrepareBindings(table.runtimes[st], table.prepared[st]);
	for (uint32_t st = 0; st < stages; ++st) RebindImages(table.prepared[st]);
	std::array<std::vector<TableImageSet::Image>, 2> deps;
	for (uint32_t st = 0; st < stages; ++st) {
		deps[st].reserve(table.prepared[st].images.size());
		for (auto& binding: table.prepared[st].images) {
			if (!binding.image_id) continue;
			auto&       image   = textures.GetImage(binding.image_id);
			const bool  storage = binding.desc.type == TextureCache::BindingType::Storage;
			const auto  found   = std::ranges::find(draw_state->targets, binding.image_id,
			                                        &NativeXprDrawState::Target::id);
			const auto* target  = found == draw_state->targets.end() ? nullptr : &*found;
			const auto& view    = binding.desc.view_info;
			if (image.info.data.Empty()) return refuse("an image without data");
			if (target != nullptr && (storage || !(target->access & vk::AccessFlagBits2::eShaderRead)))
				return refuse("a target the shader reads");
			if (target != nullptr && image.info.IsDepth()) {
				const auto host_view = std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				if (host_view == image.views.end() ||
				    (host_view->info.aspect & ~DepthReadableAspects(target->layout)) != vk::ImageAspectFlags {})
					return refuse("a target the shader reads");
			}
			if ((storage || (image.binding.force_general && image.binding.shader_write)) && !image.info.IsTiled())
				return refuse("a linear image the shader writes");
			auto& dep = deps[st].emplace_back();
			dep       = {.id     = binding.image_id,
			             .serial = image.serial,
			             .layout = vk::ImageLayout::eUndefined,
			             .range  = {view.base_level, view.level_count, view.base_layer, view.layer_count},
			             .desc   = binding.desc};
			if (target != nullptr) {
				dep.layout      = target->layout;
				dep.access      = target->access;
				dep.target      = true;
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				dep.layout  = vk::ImageLayout::eGeneral;
				dep.access  = vk::AccessFlagBits2::eShaderRead |
				              (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlags2 {});
				dep.storage = image.binding.shader_write;
				dep.whole   = true;
			} else if (storage) {
				dep.layout  = vk::ImageLayout::eGeneral;
				dep.access  = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
				dep.storage = true;
			} else {
				dep.layout = image.ReadLayout();
			}
			binding.layout = dep.layout;
		}
	}
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	struct Pending {
		vk::WriteDescriptorSet write;
		size_t                 start    = 0;
		bool                   image    = false;
		bool                   fragment = false;
	};
	std::vector<Pending>                    pending;
	std::array<vk::DescriptorBufferInfo, 4> buffer_infos {};
	size_t                                  buffer_count = 0;
	std::vector<vk::DescriptorImageInfo>    image_infos;
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& program  = *pair.programs[st];
		const auto& prepared = table.prepared[st];
		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto kind_index = std::countr_zero(mask);
			const auto kind       = static_cast<Kind>(kind_index);
			Pending    item;
			item.fragment              = program.stage == ShaderType::Pixel;
			item.write.dstBinding      = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			item.write.descriptorType  = NativeDescriptorType(kind);
			item.write.descriptorCount = program.bindings.descriptor_counts[kind_index];
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) != ShaderRecompiler::IR::ImageResourceClass::None) {
				item.image = true;
				item.start = image_infos.size();
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = item.start;
				image_infos.resize(image_infos.size() + item.write.descriptorCount);
			} else if (kind == Kind::Samplers) {
				item.image = true;
				item.start = image_infos.size();
				if (prepared.samplers.size() != item.write.descriptorCount) return refuse("sampler count");
				for (const auto sampler: prepared.samplers) {
					if (sampler == nullptr) return refuse("a null sampler");
					image_infos.emplace_back(sampler, nullptr, vk::ImageLayout::eUndefined);
				}
			} else if (kind == Kind::MipStats && buffer_count < buffer_infos.size()) {
				const auto& counters         = m_context.GetLodStats().CounterBuffer();
				item.start                   = buffer_count;
				buffer_infos[buffer_count++] = {counters.Handle(), 0, counters.Size()};
			} else if (kind == Kind::FaultBuffer && buffer_count < buffer_infos.size()) {
				const auto* owner = buffers.GetFaultBuffer();
				item.start        = buffer_count;
				buffer_infos[buffer_count++] = {owner->Handle(), 0, owner->Size()};
			} else {
				return refuse("a binding table mode does not have");
			}
			pending.push_back(item);
		}
		if (prepared.images.size() != program.info.images.size()) return refuse("image count");
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			if (resource.heap) continue;
			const auto& texture  = prepared.images[i];
			if (texture.image_id && resource.mip_count != (texture.mip_views.empty() ? 1u : texture.mip_views.size()))
				return refuse("image mips");
			const auto kind  = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] + resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				if (start + mip >= image_infos.size()) return refuse("image slot");
				image_infos[start + mip] = MakeImageInfo(texture, mip);
			}
		}
		if (st == 0) set->images.reserve(deps[0].size() + deps[1].size());
		for (const auto& dep: deps[st])
			if (dep.layout != vk::ImageLayout::eUndefined) {
				set->images.push_back(dep);
				set->read_after_write |= dep.whole && dep.storage;
				if (dep.desc.info.metadata.kind != ImageMetadataKind::None)
					textures.NoteMetaUse(dep.desc.info.metadata.range.address, dep.id.index);
			}
	}
	set->set = NativeXprAllocateSet(variant->pipeline->descriptor_set_layout, set->pool);
	if (!set->set) return refuse("no descriptor set");
	const bool split = variant->pipeline->split_sets;
	if (split && std::ranges::any_of(pending, &Pending::fragment)) {
		set->fragment_set = NativeXprAllocateSet(variant->pipeline->fragment_set_layout, set->fragment_pool);
		if (!set->fragment_set) {
			NativeXprRetireSet(set->pool, set->set);
			set->set  = nullptr;
			set->pool = nullptr;
			return refuse("no fragment descriptor set");
		}
	}
	std::vector<vk::WriteDescriptorSet> writes;
	writes.reserve(pending.size());
	for (auto& item: pending) {
		item.write.dstSet = split && item.fragment ? set->fragment_set : set->set;
		if (item.image) item.write.pImageInfo = image_infos.data() + item.start;
		else item.write.pBufferInfo = buffer_infos.data() + item.start;
		writes.push_back(item.write);
	}
	if (!writes.empty())
		m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(writes.size()), writes.data(), 0,
		                                                    nullptr);
	set->resolution_epoch = epoch;
	LiveCounters::Add(LiveCounters::TableEvaluations);
	return publish();
}

static bool TableRefreshPending(const Image& image, const TextureCache::ImageDesc& desc) {
	(void)desc;
	return TextureCache::RefreshPending(image);
}

bool RenderExecutor::TableValidateSet(TableImageSet& set) {
	if (set.images.empty()) return true;
	auto&      textures   = m_context.GetTextureCache();
	auto&      buffers    = m_context.GetBufferCache();
	const auto frame      = m_context.FrameNumber();
	const auto resolution = textures.ResolutionEpoch();
	if (Role() != 0) {
		auto& mine = set.ResolutionEpoch(Role());
		mine        = std::max(mine, set.RoleZeroEpoch());
	}
	const bool own           = Role() == 0 && Spec::Current() == nullptr;
	const bool unsettled_dcc = set.has_unsettled_dcc.load(std::memory_order_relaxed);
	if (set.ValidatedFrame(Role()) == frame && set.ResolutionEpoch(Role()) == resolution) {
		if (!unsettled_dcc ||
		    (own && set.validated_images_epoch == textures.ImagesEpoch() &&
		     set.validated_gpu_gen == buffers.GpuWriteGeneration() &&
		     set.validated_clear_epoch == textures.ColorClearEpoch() &&
		     set.validated_cpu_epoch == RegionManager::GlobalCpuModificationEpoch() &&
		     set.validated_backing_epoch == Libs::LibKernel::Memory::BackingEpoch())) {
			return true;
		}
	}
	LiveCensus::Scope census(LiveCensus::DrawPhase, 0x7ab1e, 7);
	const bool full  = !own || textures.GcTick() >= set.touched_tick + TableImageSet::TouchTicks ||
	                  textures.CurrentFrame() >= set.touched_frame + TableImageSet::TouchTicks ||
	                  m_context.GetCommandScheduler().Current().IsInvalid();
	bool moved = set.ResolutionEpoch(Role()) != resolution;
	if (moved && own) {
		if (set.span_end == 0) {
			set.span_begin = UINT64_MAX;
			for (const auto& dep: set.images) {
				set.span_begin = std::min(set.span_begin, dep.desc.info.data.address);
				set.span_end   = std::max(set.span_end, dep.desc.info.data.End());
			}
		}
		bool known = false;
		moved      = set.span_end <= set.span_begin ||
		        textures.RegistrationsOverlapSince(set.span_begin, set.span_end - set.span_begin, set.resolution_epoch, known) ||
		        !known;
	}
	bool has_unsettled_dcc = false;
	if (!full)
		for (const auto& dep: set.images) textures.m_slot_images.prefetch(dep.id);
	const uint64_t gc_tick = textures.GcTick();
	if (!full && !set.images.empty()) {
		const auto color_clear_epoch = textures.ColorClearEpoch();
		bool       all_held          = true;
		bool       needs_touch       = false;
		for (auto& dep: set.images) {
			auto* image = textures.m_slot_images.try_get(dep.id);
			if (image == nullptr || image->serial != dep.serial || !image->registered) return false;
			const bool is_depth = dep.desc.info.IsDepth() || image->info.IsDepth();
			const bool meta_ok  = dep.target ||
			                     (is_depth
			                          ? !image->is_depth_copy && !image->is_stencil_copy &&
			                                !image->HasPendingHtileClear() &&
			                                (dep.desc.info.metadata.kind != ImageMetadataKind::Htile ||
			                                 !textures.IsMetaCleared(dep.desc.info.metadata.range.address,
			                                                         dep.desc.view_info.base_layer,
			                                                         dep.desc.view_info.layer_count))
			                          : (dep.desc.info.metadata.kind != ImageMetadataKind::Dcc &&
			                             dep.desc.info.metadata.kind != ImageMetadataKind::Cmask) ||
			                                textures.ColorClearMemoHolds(dep.desc.info.metadata.range, dep.clear_memo,
			                                                             color_clear_epoch));
			if (!dep.proven || !meta_ok || TableValidity(*image) != dep.validity ||
			    (moved && textures.RegistrationsSince(dep.desc.info.data.address, dep.desc.info.data.size,
			                                          set.resolution_epoch))) {
				all_held = false;
				break;
			}
			if (image->lru_tick.load(std::memory_order_acquire) < gc_tick) {
				needs_touch = true;
			}
		}
		if (all_held) {
			if (needs_touch) {
				Common::ScopedLock lock {textures.m_lock};
				for (auto& dep: set.images) {
					auto* live = textures.m_slot_images.try_get(dep.id);
					if (live == nullptr || live->serial != dep.serial || !live->registered) return false;
					dep.materialized_draw = 0;
					textures.TouchImage(*live);
				}
			} else if (unsettled_dcc) {
				for (auto& dep: set.images) {
					dep.materialized_draw = 0;
				}
			}
			set.ValidatedFrame(Role()) = frame;
			if (Role() == 0)
				std::atomic_ref<uint64_t>(set.resolution_epoch).store(resolution, std::memory_order_relaxed);
			else
				set.ResolutionEpoch(Role()) = resolution;
			if (own) {
				set.has_unsettled_dcc.store(false, std::memory_order_relaxed);
				set.touched_tick  = gc_tick;
				set.touched_frame = textures.CurrentFrame();
			}
			return true;
		}
	}
	for (auto& dep: set.images) {
		auto* image = textures.m_slot_images.try_get(dep.id);
		if (image == nullptr || image->serial != dep.serial) return false;
		const bool is_depth = dep.desc.info.IsDepth() || image->info.IsDepth();
		const bool meta_ok  = !full &&
		                     (dep.target ||
		                      (is_depth
		                           ? !image->is_depth_copy && !image->is_stencil_copy &&
		                                 !image->HasPendingHtileClear() &&
		                                 (dep.desc.info.metadata.kind != ImageMetadataKind::Htile ||
		                                  !textures.IsMetaCleared(dep.desc.info.metadata.range.address,
		                                                          dep.desc.view_info.base_layer,
		                                                          dep.desc.view_info.layer_count))
		                           : (dep.desc.info.metadata.kind != ImageMetadataKind::Dcc &&
		                              dep.desc.info.metadata.kind != ImageMetadataKind::Cmask) ||
		                                 textures.ColorClearMemoHolds(dep.desc.info.metadata.range, dep.clear_memo,
		                                                              textures.ColorClearEpoch())));
		const bool held = dep.proven && meta_ok && TableValidity(*image) == dep.validity &&
		                  (!moved || !textures.RegistrationsSince(dep.desc.info.data.address, dep.desc.info.data.size,
		                                                          set.resolution_epoch));
		if (held) {
			if (!image->registered) return false;
			dep.materialized_draw = 0;
			if (image->lru_tick.load(std::memory_order_acquire) < gc_tick) {
				Common::ScopedLock lock {textures.m_lock};
				auto* live = textures.m_slot_images.try_get(dep.id);
				if (live == nullptr || live->serial != dep.serial || !live->registered) return false;
				textures.TouchImage(*live);
			}
			continue;
		}
		if (TableRefreshPending(*image, dep.desc)) {
			if (Spec::Current() != nullptr) return Spec::Refuse("texture upload"), false;
			if (!image->registered || image->depth_id || image->binding.needs_rebind) return false;
			(void)textures.FindTexture(dep.id, dep.desc);
			image = textures.m_slot_images.try_get(dep.id);
			if (image == nullptr || image->serial != dep.serial || TableRefreshPending(*image, dep.desc)) return false;
		}
		if (dep.target) {
			if (!image->registered || image->binding.needs_rebind) return false;
			(void)textures.GetImage(dep.id);
			if (own) {
				dep.proven   = true;
				dep.validity = TableValidity(*image);
			}
			continue;
		}
		auto       clear_epoch = textures.ColorClearEpoch();
		bool       sampled       = textures.IsSampledImageCurrent(dep.id, dep.desc, true);
		bool       dcc_settled   = false;
		bool       depth_settled = false;
		bool       current       = sampled || textures.IsSampledDepthCurrent(dep.id, dep.desc, set.ResolutionEpoch(Role()));
		const bool texture     = dep.desc.type == TextureCache::BindingType::Texture;
		if (!current && own && (texture || dep.desc.type == TextureCache::BindingType::Storage) &&
		    !m_context.GetCommandScheduler().Current().IsInvalid()) {
			auto       desc  = dep.desc;
			if ((desc.info.metadata.kind == ImageMetadataKind::Dcc ||
			     desc.info.metadata.kind == ImageMetadataKind::Cmask) &&
			    !desc.info.metadata.range.Empty() &&
			    !Libs::LibKernel::Memory::IsBackingOrZeroReadable(desc.info.metadata.range.address,
			                                                      desc.info.metadata.range.size)) {
				return false;
			}
			const bool taken = !TextureCache::ViewFitsImage(desc) ||
			                   (textures.FindImage(desc) == dep.id && desc.view_info == dep.desc.view_info);
			image            = textures.m_slot_images.try_get(dep.id);
			if (taken && image != nullptr && image->serial == dep.serial && image->registered && !image->depth_id &&
			    !image->binding.needs_rebind) {
				if (texture && (dep.desc.info.IsDepth() || image->info.IsDepth())) {
					current = textures.IsSampledDepthCurrent(dep.id, dep.desc, textures.ResolutionEpoch());
					if (!current) {
						if (image->IsCpuDirty() &&
						    !Libs::LibKernel::Memory::IsBackingOrZeroReadable(dep.desc.info.data.address,
						                                                      dep.desc.info.data.size)) {
							return false;
						}
						if (image->info.HasStencil() && !image->info.stencil.Empty() &&
						    dep.desc.info.data.address >= image->info.stencil.address &&
						    dep.desc.info.data.End() <= image->info.stencil.End() &&
						    !Libs::LibKernel::Memory::IsBackingOrZeroReadable(image->info.stencil.address,
						                                                      image->info.stencil.size)) {
							return false;
						}
						const auto view = textures.FindTexture(dep.id, dep.desc);
						image           = textures.m_slot_images.try_get(dep.id);
						if (image == nullptr || image->serial != dep.serial || !image->registered ||
						    image->depth_id || image->binding.needs_rebind) {
							return false;
						}
						if (view && !TableRefreshPending(*image, dep.desc) && !image->HasPendingHtileClear() &&
						    (dep.desc.info.metadata.kind != ImageMetadataKind::Htile ||
						     !textures.IsMetaCleared(dep.desc.info.metadata.range.address,
						                             dep.desc.view_info.base_layer,
						                             dep.desc.view_info.layer_count))) {
							current       = true;
							depth_settled = !image->is_depth_copy && !image->is_stencil_copy;
						}
					}
				} else {
					if (image->IsCpuDirty() &&
					    !Libs::LibKernel::Memory::IsBackingOrZeroReadable(dep.desc.info.data.address,
					                                                      dep.desc.info.data.size)) {
						return false;
					}
					const auto view = textures.FindTexture(dep.id, dep.desc);
					image = textures.m_slot_images.try_get(dep.id);
					if (image == nullptr || image->serial != dep.serial || !image->registered ||
					    image->depth_id || image->binding.needs_rebind) {
						return false;
					}
					clear_epoch = textures.ColorClearEpoch();
					sampled     = textures.IsSampledImageCurrent(dep.id, dep.desc, true);
					const auto& want = dep.desc.info.metadata;
					if (!sampled && view &&
					    (want.kind == ImageMetadataKind::Dcc || want.kind == ImageMetadataKind::Cmask) &&
					    image->CoversColorMetadata(dep.desc.info) &&
					    !dep.desc.info.HasStencil() && !image->info.HasStencil() && !image->info.IsDepth() &&
					    !TableRefreshPending(*image, dep.desc) &&
					    textures.ColorClearSettled(dep.desc, dep.clear_memo)) {
						dcc_settled = true;
					}
					const bool dcc_materialized = !sampled && !dcc_settled && view &&
					                              TextureCache::ViewFitsImage(dep.desc) &&
					                              (want.kind == ImageMetadataKind::Dcc || want.kind == ImageMetadataKind::Cmask) &&
					                              !dep.desc.info.HasStencil() && !image->info.HasStencil() && !image->info.IsDepth() &&
					                              !image->info.IsVolume() && !TableRefreshPending(*image, dep.desc) &&
					                              image->CoversColorMetadata(dep.desc.info);
					current = sampled || dcc_settled || dcc_materialized ||
					          (!dep.desc.info.HasMetadata() && !dep.desc.info.HasStencil());
					if (dcc_materialized) {
						dep.materialized_draw = OwnTable().draw_seq;
						has_unsettled_dcc     = true;
					}
				}
			}
		}
		if (!current) {
			return false;
		}
		if (own) {
			if ((sampled || dcc_settled) &&
			    (dep.desc.info.metadata.kind == ImageMetadataKind::Dcc ||
			     dep.desc.info.metadata.kind == ImageMetadataKind::Cmask)) {
				dep.clear_memo = clear_epoch;
			}
			dep.proven   = sampled || dcc_settled || depth_settled;
			dep.validity = TableValidity(*image);
			if (dep.proven) dep.materialized_draw = 0;
		}
	}
	set.ValidatedFrame(Role()) = frame;
	if (Role() == 0)
		std::atomic_ref<uint64_t>(set.resolution_epoch).store(resolution, std::memory_order_relaxed);
	else
		set.ResolutionEpoch(Role()) = resolution;
	if (own) {
		set.has_unsettled_dcc.store(has_unsettled_dcc, std::memory_order_relaxed);
		if (has_unsettled_dcc) {
			set.validated_images_epoch  = textures.ImagesEpoch();
			set.validated_gpu_gen       = buffers.GpuWriteGeneration();
			set.validated_clear_epoch   = textures.ColorClearEpoch();
			set.validated_cpu_epoch     = RegionManager::GlobalCpuModificationEpoch();
			set.validated_backing_epoch = Libs::LibKernel::Memory::BackingEpoch();
		}
		if (full) {
			set.touched_tick  = textures.GcTick();
			set.touched_frame = textures.CurrentFrame();
		}
	}
	return true;
}

static bool TableCodeOperand(const ShaderRecompiler::IR::TablePlan::Operand& operand) {
	using Kind = ShaderRecompiler::IR::TablePlan::Operand::Kind;
	return operand.kind == Kind::ShaderBaseLow || operand.kind == Kind::ShaderBaseHigh;
}
static uint32_t TableCodeWord(const ShaderRecompiler::IR::TablePlan::Operand& operand, uint64_t code) {
	const auto address = code + operand.value;
	return operand.kind == ShaderRecompiler::IR::TablePlan::Operand::Kind::ShaderBaseLow ? static_cast<uint32_t>(address)
	                                                                                    : static_cast<uint32_t>(address >> 32u);
}

bool RenderExecutor::TableEvaluate(TablePair& pair, std::array<std::span<const uint32_t>, 2> user_data) {
	auto&      table     = OwnTable();
	const auto stages    = pair.programs[1] != nullptr ? 2u : 1u;
	if (const auto epoch = m_context.MappedRangesVersion(); epoch != table.mapping_epoch) {
		table.mapped.fill(UINT64_MAX);
		table.mapping_epoch = epoch;
	}
	using Kind  = ShaderRecompiler::IR::TablePlan::Operand::Kind;
	auto& words = table.words;
	words.clear();
	table.lod_stats.clear();
	struct Reader {
		RenderContext&               context;
		const std::atomic<uint64_t>* granules = context.ReadGranules();
		uint64_t                     page     = UINT64_MAX;
		bool                         direct   = false;
		bool                         Read(uint64_t address, uint32_t count, uint32_t* out) {
            const uint64_t bytes = uint64_t {count} * 4u;
            const uint64_t first = address >> 12u;
            if ((address & 3u) == 0 && bytes != 0 && first == (address + bytes - 1u) >> 12u) {
                if (first != page) {
                    page               = first;
                    const auto granule = first >> (PageManager::READ_GRANULE_BITS - 12u);
                    direct             = (address < TRACKER_ADDRESS_SIZE &&
                              ((granules[granule / 64u].load(std::memory_order_acquire) >> (granule % 64u)) & 1u) == 0) ||
                             !context.HasReadWatchers(first << 12u, 4096);
                }
                if (direct) {
                    const auto* from = reinterpret_cast<const volatile uint32_t*>(address);
                    for (uint32_t i = 0; i < count; ++i) out[i] = from[i];
                    return true;
                }
            }
            return TableReadRun(context, address, count, out);
		}
	} reader {m_context};
	const auto locate = [&](uint64_t low, uint64_t high, uint32_t offset, int32_t immediate, uint32_t count,
	                        uint64_t& out, bool bounded = false, uint32_t records = 0) {
		if (bounded) {
			const auto stride = (static_cast<uint32_t>(high) >> 16u) & 0x3fffu;
			const auto size   = stride == 0 ? uint64_t {records} : uint64_t {stride} * records;
			if (immediate < 0 ||
			    static_cast<uint64_t>(offset & ~3u) + static_cast<uint64_t>(immediate) + count * 4ull > size)
				return false;
		}
		const auto address = ((low | high << 32u) & 0x0000fffffffffffcull) + (offset & ~3u) +
		                     static_cast<uint64_t>(int64_t {immediate});
		for (auto page = address >> 14u; page <= (address + count * 4ull - 1) >> 14u; ++page) {
			auto& seen = table.mapped[page & 2047u];
			if (seen == page) continue;
			if (!Libs::LibKernel::Memory::IsFullyMapped(page << 14u, 16384)) return false;
			seen = page;
		}
		for (auto line = address & ~63ull; line < address + count * 4ull; line += 64)
			__builtin_prefetch(reinterpret_cast<const void*>(line));
		out = address;
		return true;
	};
	const auto lod_stats = [&](const std::array<uint32_t, 8>& image, uint32_t count) {
		table.lod_stats.push_back(count >= 8u ? LodStatsReport::ImageField(image.data()) : LodStatsReport::NoCounterFlag);
	};
	const auto eval_op = [&](ShaderRecompiler::IR::TablePlan::EvalOp::Opcode opcode,
	                         uint32_t a, uint32_t b, uint32_t c, uint32_t d,
	                         int32_t immediate, bool bounded, uint32_t& out) {
		using Op = ShaderRecompiler::IR::TablePlan::EvalOp::Opcode;
		if (opcode == Op::LoadAddressU32 || opcode == Op::ReadConstBuffer) {
			uint64_t addr = 0;
			if (!locate(a, b, bounded ? d : c, immediate, 1u, addr, bounded, bounded ? c : 0u)) return false;
			return reader.Read(addr, 1u, &out);
		}
		out = ShaderRecompiler::IR::TablePlan::EvalAlu(opcode, a, b, c, d);
		return true;
	};
	const auto by_operands = [&](uint32_t st) {
		const auto& program = *pair.programs[st];
		const auto& plan    = program.table_plan;
		auto&       slots   = table.blocks[st];
		auto&       evals   = table.evals[st];
		evals.resize(plan.eval_ops.size());
		const auto value = [&](const ShaderRecompiler::IR::TablePlan::Operand& operand) -> uint32_t {
			if (operand.kind == Kind::Immediate) return operand.value;
			if (operand.kind == Kind::Slot) return slots[operand.value];
			if (operand.kind == Kind::Eval) return evals[operand.value];
			if (TableCodeOperand(operand)) return TableCodeWord(operand, st == 0 ? pair.vs : pair.ps);
			const auto index = operand.value - program.user_data_base;
			return index < user_data[st].size() ? user_data[st][index] : 0;
		};
		const auto& runs = pair.runs[st];
		for (size_t begin = 0, end = 0; begin < runs.size(); begin = end) {
			for (end = begin; end < runs.size() && runs[end].level == runs[begin].level; ++end) {
				const auto& run = runs[end];
				if (!locate(value(run.read.low), value(run.read.high), value(run.read.offset), run.read.immediate, run.count,
				            table.addresses[end], run.read.bounded, run.read.bounded ? value(run.read.records) : 0))
					return false;
			}
			for (size_t i = begin; i < end; ++i)
				if (!reader.Read(table.addresses[i], runs[i].count, slots.data() + runs[i].first)) return false;
		}
		for (size_t i = 0; i < plan.eval_ops.size(); ++i) {
			const auto& op = plan.eval_ops[i];
			if (!eval_op(op.opcode, value(op.a), value(op.b), value(op.c), value(op.d), op.immediate, op.bounded,
			             evals[i]))
				return false;
		}
		for (size_t i = 0; i < plan.images.size(); ++i) {
			const auto& descriptor = plan.images[i];
			std::array<uint32_t, 8> image {};
			for (uint32_t w = 0; w < descriptor.count; ++w) {
				image[w] = value(descriptor.words[w]);
				words.push_back(image[w] & ~NativeXprLodStatsMask[w]);
			}
			if (i < program.bindings.mip_stats_count) lod_stats(image, descriptor.count);
		}
		for (const auto& descriptor: plan.samplers)
			for (uint32_t w = 0; w < descriptor.count; ++w) words.push_back(value(descriptor.words[w]));
		return true;
	};
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& program = *pair.programs[st];
		const auto& form    = pair.packed[st];
		auto&       slots   = table.blocks[st];
		auto&       evals   = table.evals[st];
		slots.resize(program.table_plan.BlockDwords());
		if (table.addresses.size() < pair.runs[st].size()) table.addresses.resize(pair.runs[st].size());
		if (!form.valid || form.runs.size() != pair.runs[st].size() || user_data[st].size() < form.user_words ||
		    user_data[st].size() > 64) {
			if (!by_operands(st)) return false;
			continue;
		}
		evals.resize(form.eval_ops.size());
		const std::array<const uint32_t*, 4> bases {user_data[st].data(), slots.data(), form.constants.data(),
		                                            evals.data()};
		const auto get   = [&](uint16_t operand) { return bases[operand >> 14u][operand & 0x3fffu]; };
		uint32_t   begin = 0;
		for (const auto end: form.level_ends) {
			for (auto i = begin; i < end; ++i) {
				const auto& run     = form.runs[i];
				const bool  bounded = run.records != TablePair::PackedRun::NotBounded;
				if (!locate(get(run.address[0]), get(run.address[1]), get(run.address[2]), run.immediate, run.count,
				            table.addresses[i], bounded, bounded ? get(run.records) : 0))
					return false;
			}
			for (auto i = begin; i < end; ++i)
				if (!reader.Read(table.addresses[i], form.runs[i].count, slots.data() + form.runs[i].first)) return false;
			begin = end;
		}
		for (size_t i = 0; i < form.eval_ops.size(); ++i) {
			const auto& op = form.eval_ops[i];
			if (!eval_op(static_cast<ShaderRecompiler::IR::TablePlan::EvalOp::Opcode>(op.opcode),
			             get(op.args[0]), get(op.args[1]), get(op.args[2]), get(op.args[3]),
			             op.immediate, op.bounded != 0, evals[i]))
				return false;
		}
		const auto first = words.size();
		words.resize(first + form.image_words.size());
		auto*  out = words.data() + first;
		size_t at  = 0;
		for (size_t i = 0; i < form.image_counts.size(); ++i) {
			std::array<uint32_t, 8> image {};
			const uint32_t          count = form.image_counts[i];
			for (uint32_t w = 0; w < count; ++w) {
				image[w]    = get(form.image_words[at + w]);
				out[at + w] = image[w] & ~NativeXprLodStatsMask[w];
			}
			at += count;
			if (i < program.bindings.mip_stats_count) lod_stats(image, count);
		}
		for (; at < form.image_words.size(); ++at) out[at] = get(form.image_words[at]);
	}
	return true;
}

RenderExecutor::TableImageSet* RenderExecutor::TableSet(CommandBuffer& buffer, TablePair& pair,
                                                        const TableVariant*       variant,
                                                        const NativeXprDrawState* draw_state) {
	auto&       table = OwnTable();
	const auto& words = table.words;
	const auto  frame = m_context.FrameNumber();
	auto*       set   = pair.LastSet(Role());
	if (set == nullptr || set->words != words) {
		auto* const last     = set;
		auto* const previous = pair.PreviousSet(Role());
		auto* const memo     = std::exchange(table.memo_set, nullptr);
		const bool  verify   = std::exchange(table.memo_verify, false);
		if (memo != nullptr && memo != last && !memo->refused && memo->words == words) {
			set = memo;
			if (verify) {
				const auto found = pair.sets.find(XXH3_64bits(words.data(), words.size() * sizeof(uint32_t)));
				auto* const full = found != pair.sets.end() && found->second->words == words ? found->second.get() : nullptr;
				if (full != memo) {
					TableMemoChecked(4u, pair.vs, pair.ps, 0);
					set = full;
					if (set == nullptr || (set->refused && frame >= set->validated_frame + TableImageSet::RetryFrames))
						set = TableResolveSet(buffer, pair, variant, draw_state, words);
				}
			}
		} else if (previous != nullptr && previous != last &&
		    !previous->refused && previous->words == words) {
			set = previous;
		} else {
			const auto found = pair.sets.find(XXH3_64bits(words.data(), words.size() * sizeof(uint32_t)));
			set              = found != pair.sets.end() && found->second->words == words ? found->second.get() : nullptr;
			const auto retry_due = [&](const TableImageSet& s) {
				if (s.retry_wait != nullptr && TableLearnPortable() == 2) return s.retry_wait->load(std::memory_order_acquire);
				return frame >= s.validated_frame + TableImageSet::RetryFrames;
			};
			if (set == nullptr || (set->refused && retry_due(*set))) {
				auto* const retried = set;
				set                 = TableResolveSet(buffer, pair, variant, draw_state, words);
				(void)retried;
			}
		}
		if (last != nullptr && pair.LastSet(Role()) == last) pair.PreviousSet(Role()) = last;
		pair.LastSet(Role()) = set;
		if (set == nullptr) return Spec::Refuse("set: none resolved"), nullptr;
	}
	set->used_frame.store(frame, std::memory_order_relaxed);
	if (set->refused) return LiveCounters::Add(LiveCounters::TableRefusedSets), Spec::Refuse("table: refused set"), nullptr;
	if (!TableValidateSet(*set)) {
		Spec::Refuse("set: validation failed");
		if (Spec::Current() != nullptr) return Spec::Refuse("table: set validation"), nullptr;
		const auto write = CatalogWrite();
		if (table.last_set == set) table.last_set = nullptr;
		pair.ClearSets();
		++table.epoch;
		const auto found = pair.sets.find(XXH3_64bits(set->words.data(), set->words.size() * sizeof(uint32_t)));
		NativeXprRetireSet(set->pool, set->set);
		NativeXprRetireSet(set->fragment_pool, set->fragment_set);
		if (found != pair.sets.end() && found->second.get() == set) pair.sets.erase(found);
		return nullptr;
	}
	if (Role() == 0 && frame >= table.collected + 60) {
		const auto write = CatalogWrite();
		table.collected  = frame;
		const auto sweep_sets = [&](TablePair& held) {
			std::erase_if(held.sets, [&](auto& item) {
				if (item.second->used_frame.load(std::memory_order_relaxed) + 60 >= frame) return false;
				held.ClearSets();
				if (table.last_set == item.second.get()) table.last_set = nullptr;
				++table.epoch;
				NativeXprRetireSet(item.second->pool, item.second->set);
				NativeXprRetireSet(item.second->fragment_pool, item.second->fragment_set);
				return true;
			});
		};
		for (auto& [key, held]: table.pairs) {
			sweep_sets(held);
			for (auto& sibling: held.static_siblings) sweep_sets(*sibling);
		}
	}
	return set;
}

void RenderExecutor::TableGather(const TablePair& pair, std::array<std::span<const uint32_t>, 2> user_data) {
	using Kind        = ShaderRecompiler::IR::TablePlan::Operand::Kind;
	auto&      table  = OwnTable();
	const auto stages = pair.programs[1] != nullptr ? 2u : 1u;
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& program = *pair.programs[st];
		const auto& plan    = program.table_plan;
		const auto& block   = table.blocks[st];
		auto&       entries = table.entries[st];
		entries.resize(plan.buffers.size());
		const auto& form = pair.packed[st];
		const bool  flat = form.valid && form.buffer_words.size() == 4 * plan.buffers.size() &&
		                  user_data[st].size() >= form.user_words && user_data[st].size() <= 64;
		const std::array<const uint32_t*, 4> bases {user_data[st].data(), block.data(), form.constants.data(),
		                                            table.evals[st].data()};
		uint32_t   memo_hits = 0;
		for (size_t i = 0; i < plan.buffers.size(); ++i) {
			auto& [words4, entry] = entries[i];
			std::array<uint32_t, 4> fresh;
			if (flat) {
				for (uint32_t w = 0; w < 4; ++w) {
					const auto operand = form.buffer_words[4 * i + w];
					fresh[w]           = bases[operand >> 14u][operand & 0x3fffu];
				}
			} else {
				for (uint32_t w = 0; w < 4; ++w) {
					const auto& operand = plan.buffers[i][w];
					fresh[w] = operand.kind == Kind::Immediate ? operand.value
					           : operand.kind == Kind::Slot    ? block[operand.value]
					           : operand.kind == Kind::Eval    ? table.evals[st][operand.value]
					           : TableCodeOperand(operand)     ? TableCodeWord(operand, st == 0 ? pair.vs : pair.ps)
					           : operand.value - program.user_data_base < user_data[st].size()
					               ? user_data[st][operand.value - program.user_data_base]
					               : 0;
				}
			}
			if (entry != nullptr && words4 == fresh) {
				++memo_hits;
			} else {
				words4 = fresh;
				entry  = &table.resolved[XXH3_64bits(words4.data(), sizeof(words4)) & (TableXpr::ResolvedEntries - 1)];
			}
			__builtin_prefetch(entry);
		}
		if (memo_hits != 0) LiveCounters::Add(LiveCounters::TableGatherMemoHits, memo_hits);
		auto& heap_words = table.heap_words[st];
		if (!plan.heap_images.empty()) {
			if (flat && !form.heap_words.empty()) {
				heap_words.resize(form.heap_words.size());
				for (size_t i = 0; i < form.heap_words.size(); ++i) {
					const auto operand = form.heap_words[i];
					heap_words[i]      = bases[operand >> 14u][operand & 0x3fffu];
				}
			} else {
				heap_words.clear();
				for (size_t h = 0; h < plan.heap_images.size(); ++h) {
					const auto& heap = plan.heap_images[h];
					const auto  eval_one = [&](const ShaderRecompiler::IR::TablePlan::Operand& operand) -> uint32_t {
						return operand.kind == Kind::Immediate ? operand.value
						       : operand.kind == Kind::Slot    ? block[operand.value]
						       : operand.kind == Kind::Eval    ? table.evals[st][operand.value]
						       : TableCodeOperand(operand)     ? TableCodeWord(operand, st == 0 ? pair.vs : pair.ps)
						       : operand.value - program.user_data_base < user_data[st].size()
						           ? user_data[st][operand.value - program.user_data_base]
						           : 0u;
					};
					for (uint32_t w = 0; w < heap.table_word_count; ++w)
						heap_words.push_back(eval_one(heap.table_words[w]));
					const auto& root = program.info.images[heap.image_index];
					if (root.paired_view == ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
						for (const uint32_t sampler_index: pair.heap_samplers[st][h])
							heap_words.push_back(eval_one(plan.samplers[sampler_index].words[0]));
					}
				}
			}
		} else {
			heap_words.clear();
		}
	}
	table.gathered = &pair;
}

bool RenderExecutor::TableBlocks(TablePair& pair, std::array<std::span<const uint32_t>, 2> user_data,
                                 std::array<vk::DeviceAddress, 2>& blocks, vk::PipelineStageFlags* write_stages) {
	auto&      table        = OwnTable();
	auto&      buffer_cache = m_context.GetBufferCache();
	auto&      textures     = m_context.GetTextureCache();
	auto&      upload       = buffer_cache.GetTableUploadBuffer();
	const auto stages       = pair.programs[1] != nullptr ? 2u : 1u;
	const auto start_epoch  = textures.StartEpoch();
	const auto image_starts = [&](uint64_t address) {
		auto& known = table.no_image_start[(address * 0x9e3779b97f4a7c15ull) >> 52u];
		if (known.first == address && known.second == start_epoch) return false;
		if (textures.HasImageStartingAt(address)) return true;
		known = {address, start_epoch};
		return false;
	};
	const bool start_changed = table.resolved_start != start_epoch;
	if (start_changed || table.resolved_mapping != table.mapping_epoch) {
		table.resolved_start   = start_epoch;
		table.resolved_mapping = table.mapping_epoch;
		++table.special_generation;
		if (start_changed && ++table.start_generation == 0u) {
			table.start_generation = 1u;
			for (size_t w = 0; w < table.resolved_live_mask.size(); ++w) {
				uint64_t bits = table.resolved_live_mask[w];
				while (bits != 0u) {
					const auto   b    = static_cast<uint32_t>(std::countr_zero(bits));
					const size_t slot = (w << 6u) | b;
					bits &= bits - 1u;
					if (table.resolved[slot].special != 0u) table.ClearResolvedSlot(slot);
				}
			}
		}
	}
	std::array<std::pair<uint64_t, uint64_t>, 4> region_epochs;
	region_epochs.fill({UINT64_MAX, 0});
	const auto cpu_epoch = [&](uint64_t address, uint64_t size) {
		const auto region = address / TRACKER_REGION_SIZE;
		if (region != (address + size - 1) / TRACKER_REGION_SIZE) return buffer_cache.CpuModificationEpoch(address, size);
		auto& known = region_epochs[region & 3u];
		if (known.first != region) known = {region, buffer_cache.CpuModificationEpoch(address, size)};
		return known.second;
	};
	const auto mirror_cpu_epoch = [&](uint64_t address, uint64_t size) {
		if (address / TRACKER_REGION_SIZE == (address + size - 1) / TRACKER_REGION_SIZE) {
			return buffer_cache.RangeWrittenModificationEpoch(address, size);
		}
		return buffer_cache.CpuDirtyEpoch(address, size) | (uint64_t {1} << 63u);
	};
	const auto range_clean = [&](uint64_t address, uint64_t size, bool check_deferred) {
		if (check_deferred) {
			for (auto region = address / TRACKER_REGION_SIZE; region <= (address + size - 1) / TRACKER_REGION_SIZE; ++region)
				if (buffer_cache.DeferredProtectionPending(region * TRACKER_REGION_SIZE)) return false;
		}
		return !buffer_cache.IsRegionCpuModified(address, size);
	};
	const vk::DeviceAddress null_device = upload.BufferDeviceAddress();
	const auto word_of = [](const std::array<uint32_t, 4>& words4) -> std::pair<uint32_t, uint32_t> {
		ShaderBufferResource descriptor;
		std::copy_n(words4.begin(), 4, descriptor.fields);
		if (descriptor.Type() != 0) return {0, 0};
		const uint32_t stride = descriptor.Stride();
		const uint32_t bounds =
		    stride != 0u && descriptor.OutOfBounds() == 0u ? ShaderRecompiler::IR::StructuredBufferBounds : 0u;
		const uint32_t index_check =
		    descriptor.ChecksIndex() &&
		            descriptor.GetSize() <= ShaderRecompiler::IR::BufferResource::MaxIndexCheckedSize
		        ? ShaderRecompiler::IR::BufferResource::IndexCheckBit
		        : 0u;
		return {words4[3], stride | bounds | index_check};
	};
	const auto requested_of = [](const std::array<uint32_t, 4>& words4) -> uint64_t {
		ShaderBufferResource descriptor;
		std::copy_n(words4.begin(), 4, descriptor.fields);
		if (descriptor.Type() != 0 || descriptor.Base48() == 0) return 0;
		return descriptor.Stride() != 0 ? uint64_t {descriptor.Stride()} * descriptor.NumRecords()
		                                : uint64_t {descriptor.NumRecords()};
	};
	const auto range_of = [](const std::array<uint32_t, 4>& words4) -> std::pair<uint64_t, uint64_t> {
		ShaderBufferResource descriptor;
		std::copy_n(words4.begin(), 4, descriptor.fields);
		const auto requested = descriptor.Stride() != 0 ? uint64_t {descriptor.Stride()} * descriptor.NumRecords()
		                                                : uint64_t {descriptor.NumRecords()};
		const auto address   = descriptor.Base48();
		if (descriptor.Type() != 0 || requested == 0 || !GuestRange {address, 1}.Valid()) {
			return {address, 0};
		}
		const uint64_t aperture_end = address < GuestLowerEnd ? GuestLowerEnd : GuestExtendedEnd;
		const uint64_t capped       = std::min(requested, aperture_end - address);
		const uint64_t clamped      = Libs::LibKernel::Memory::ClampRangeSizeOrZero(address, capped);
		return {address, GuestRange {address, clamped}.Valid() ? clamped : 0};
	};
	const auto specialized = [&](uint32_t st, size_t i, const std::array<uint32_t, 4>& words4) {
		const auto& resources = pair.programs[st]->info.buffers;
		const auto& specified = pair.tables[st]->specialization.buffers;
		return i < specified.size() &&
		       TableBufferSpecialized(resources[i], specified[i], words4,
		                              i < 32 && ((pair.programs[st]->table_plan.runtime_formats >> i) & 1u) != 0,
		                              i < pair.plans[st]->buffer_vector_access.size() &&
		                                  pair.plans[st]->buffer_vector_access[i] != 0u);
	};
	if (table.gathered != &pair) TableGather(pair, user_data);
	table.gathered = nullptr;
	auto* const spec = Spec::Current();
	if (pair.uses_image_heap) {
		if (spec != nullptr) return Spec::Refuse("blocks: image heap"), false;
		m_context.GetImageHeap().BeginDraw();
	}
	using Kind = ShaderRecompiler::IR::TablePlan::Operand::Kind;
	auto        registration = buffer_cache.RegistrationEpoch();
	const auto  cur_global_cpu = RegionManager::GlobalCpuModificationEpoch();
	const bool     pass_sync_track = spec == nullptr && Role() == 0;
	const bool     pass_sync_read  = pass_sync_track && m_context.GetCommandScheduler().Current().IsRendering();
	const uint64_t pass_epoch      = m_context.PassSyncEpoch();
	const uint64_t mapping_epoch   = m_context.MappingEpoch();
	if (table.resolved_mapping_epoch != mapping_epoch) {
		const uint64_t prev_mapping_epoch = table.resolved_mapping_epoch;
		table.resolved_mapping_epoch      = mapping_epoch;
		if (prev_mapping_epoch != UINT64_MAX) {
			std::vector<std::pair<uint64_t, uint64_t>> unmaps;
			const bool exact = m_context.ForEachUnmapSince(prev_mapping_epoch, [&](uint64_t vaddr, uint64_t size) {
				unmaps.emplace_back(vaddr, vaddr + size);
			});
			if (!exact) {
				for (size_t w = 0; w < table.resolved_live_mask.size(); ++w) {
					uint64_t bits = table.resolved_live_mask[w];
					if (bits == 0u) continue;
					table.resolved_live_mask[w] = 0u;
					while (bits != 0u) {
						const auto b = static_cast<uint32_t>(std::countr_zero(bits));
						bits &= bits - 1u;
						table.resolved[(w << 6u) | b].device = 0u;
					}
				}
				for (const uint32_t s: table.clamped_slots) table.clamped_mask[s >> 6u] = 0u;
				table.clamped_slots.clear();
				table.any_clamped = false;
			} else if (!unmaps.empty()) {
				for (size_t w = 0; w < table.resolved_live_mask.size(); ++w) {
					uint64_t bits = table.resolved_live_mask[w];
					while (bits != 0u) {
						const auto   b    = static_cast<uint32_t>(std::countr_zero(bits));
						const size_t slot = (w << 6u) | b;
						bits &= bits - 1u;
						auto& entry = table.resolved[slot];
						if (entry.device == 0u) {
							table.ClearResolvedSlot(slot);
							continue;
						}
						if ((entry.registration & TableXpr::ClampedMark) != 0u) {
							table.ClearResolvedSlot(slot);
							continue;
						}
						if (entry.size != 0u) {
							const uint64_t begin = entry.Address();
							const uint64_t end   = begin + entry.size;
							for (const auto& [u_begin, u_end]: unmaps) {
								if (begin < u_end && u_begin < end) {
									table.ClearResolvedSlot(slot);
									break;
								}
							}
						}
					}
				}
				for (const uint32_t s: table.clamped_slots) table.clamped_mask[s >> 6u] = 0u;
				table.clamped_slots.clear();
				table.any_clamped = false;
			} else if (table.any_clamped) {
				for (const uint32_t s: table.clamped_slots) {
					table.clamped_mask[s >> 6u] = 0u;
					if ((table.resolved[s].registration & TableXpr::ClampedMark) != 0u) {
						table.ClearResolvedSlot(s);
					}
				}
				table.clamped_slots.clear();
				table.any_clamped = false;
			}
		}
	}
	if (pass_sync_track) table.pending_pass_synced.clear();
	++table.region_clean_seq;
	const auto sync_ring_epoch = [&]() {
		const auto cur_window  = DrawWindow();
		const auto cur_gpu_gen = buffer_cache.GpuWriteGeneration();
		const auto cur_tick    = m_context.GetCommandScheduler().CurrentTick();
		const auto cur_lap     = upload.Lap();
		const bool base_unset  = table.ring_window == UINT64_MAX;
		const bool gen_overflow =
		    base_unset || cur_gpu_gen < table.ring_gpu_gen_base ||
		    (cur_gpu_gen - table.ring_gpu_gen_base) > TableXpr::RingGenMask;
		const bool tick_overflow =
		    base_unset || cur_tick < table.ring_tick_base ||
		    (cur_tick - table.ring_tick_base) > TableXpr::RingTickMask;
		if (table.ring_window != cur_window || table.ring_lap != cur_lap || gen_overflow || tick_overflow) {
			table.ring_window       = cur_window;
			table.ring_lap          = cur_lap;
			table.ring_gpu_gen_base = cur_gpu_gen;
			table.ring_tick_base    = cur_tick;
			++table.ring_epoch;
			if ((table.ring_epoch & TableXpr::RingEpochMask) == 0u) {
				table.ring_epoch = 1u;
				for (size_t w = 0; w < table.resolved_live_mask.size(); ++w) {
					uint64_t bits = table.resolved_live_mask[w];
					while (bits != 0u) {
						const auto   b    = static_cast<uint32_t>(std::countr_zero(bits));
						const size_t slot = (w << 6u) | b;
						bits &= bits - 1u;
						if ((table.resolved[slot].registration & TableXpr::RingCopyMark) != 0u) {
							table.ClearResolvedSlot(slot);
						}
					}
				}
			}
		}
		table.ring_gpu_gen = cur_gpu_gen;
		table.ring_tick    = cur_tick;
	};
	sync_ring_epoch();
	uint64_t cur_gpu_gen = table.ring_gpu_gen;
	Buffer*  cur_mirror  = buffer_cache.MirrorBuffer();
	const auto region_still_clean = [&](uint64_t address, uint64_t size, uint64_t held_global) -> bool {
		if (held_global == 0u) return false;
		const uint64_t region = address / TRACKER_REGION_SIZE;
		if (region != (address + size - 1) / TRACKER_REGION_SIZE) return false;
		auto& rc = table.region_clean[region & 255u];
		if (rc.region != region) {
			const auto mod = buffer_cache.CpuModificationEpoch(address, 1u);
			rc = {region, mod, cur_global_cpu, table.region_clean_seq};
			return false;
		}
		if (rc.checked_seq != table.region_clean_seq) {
			const auto mod = buffer_cache.CpuModificationEpoch(address, 1u);
			if (mod != rc.mod_epoch || mod == 0u) {
				rc.mod_epoch = mod;
				rc.last_changed_global = cur_global_cpu;
			}
			rc.checked_seq = table.region_clean_seq;
		}
		return rc.mod_epoch != 0u && rc.last_changed_global < held_global;
	};
	auto* const host_copies    = spec == nullptr && upload.IsCoherent() && GuestGpu::IsGpuThread()
	                                 ? m_context.GetCommandScheduler().HostCopies()
	                                 : nullptr;
	const uint64_t atom = m_context.GetGraphics().physical_device_properties.limits.nonCoherentAtomSize;
	const uint64_t upload_align =
	    upload.IsCoherent() || atom == 0u ? uint64_t {16} : std::lcm(uint64_t {16}, atom);
	const auto align_upload_bytes = [&](uint64_t bytes) -> uint64_t {
		return Common::AlignUp(bytes, upload_align);
	};
	uint64_t stage_block_reserve = 0u;
	for (uint32_t s = 0u; s < stages; ++s) {
		const auto dwords = pair.programs[s]->table_plan.BlockDwords();
		if (dwords != 0u) {
			stage_block_reserve += align_upload_bytes(uint64_t {dwords} * sizeof(uint32_t));
		}
	}
	struct ActiveRingRef {
		uint64_t lap    = 0;
		uint64_t offset = 0;
		uint64_t size   = 0;
		uint64_t tick   = 0;
	};
	Common::SmallVector<ActiveRingRef, 16> ring_refs;
	uint64_t                               ring_refs_min_lap  = UINT64_MAX;
	uint64_t                               ring_refs_min_tick = UINT64_MAX;
	const auto push_ring_ref = [&](uint64_t lap, uint64_t offset, uint64_t size, uint64_t tick) {
		ring_refs_min_lap  = std::min(ring_refs_min_lap, lap);
		ring_refs_min_tick = std::min(ring_refs_min_tick, tick);
		ring_refs.push_back({lap, offset, size, tick});
	};
	const auto ring_ref_intact = [](const ActiveRingRef& ref, uint64_t cur_lap, uint64_t cur_offset) noexcept {
		return ref.lap == cur_lap || (ref.lap + 1u == cur_lap && ref.offset >= cur_offset);
	};
	const auto would_clobber_ring_refs = [&](uint64_t alloc_bytes) noexcept {
		if (ring_refs.size() == 0 || alloc_bytes == 0u) return false;
		const uint64_t cur_lap  = upload.Lap();
		const bool     wraps    = upload.WouldWrap(alloc_bytes, 16);
		if (!wraps && ring_refs_min_lap >= cur_lap) return false;
		const uint64_t next_lap = wraps ? cur_lap + 1u : cur_lap;
		const uint64_t next_end =
		    wraps ? align_upload_bytes(alloc_bytes)
		          : Common::AlignUp(upload.Offset(), upload_align) + align_upload_bytes(alloc_bytes);
		for (const auto& ref: ring_refs) {
			if (!ring_ref_intact(ref, next_lap, next_end)) return true;
		}
		return false;
	};
	const auto ring_reuse_safe = [&](uint64_t offset) noexcept {
		return stage_block_reserve == 0u || !upload.WouldWrap(stage_block_reserve, 16) || offset >= stage_block_reserve;
	};
	std::array<bool, 2> stage_has_block {false, false};
	std::array<bool, 2> stage_unique_ring {false, false};
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& program = *pair.programs[st];
		const auto& plan    = program.table_plan;
		auto&       block   = table.blocks[st];
		auto&       entries = table.entries[st];
		if (table.spec_tables[st] != pair.tables[st] || table.spec_plans[st] != pair.plans[st] ||
		    table.spec_portable[st] != pair.portable[st]) {
			table.spec_tables[st] = pair.tables[st];
			table.spec_plans[st] = pair.plans[st];
			table.spec_portable[st] = pair.portable[st];
			table.spec_valid[st] = 0u;
		}
		const bool has_written = pair.has_written_buffers[st];
		const size_t passes = has_written ? 2 * plan.buffers.size() : plan.buffers.size();
		for (size_t n = 0; n < passes; ++n) {
			const auto  i         = has_written ? (n < plan.buffers.size() ? n : n - plan.buffers.size()) : n;
			const auto& words4    = entries[i].first;
			const auto& resource  = program.info.buffers[i];
			if (!resource.live) {
				if (!has_written || n < plan.buffers.size()) {
					block[plan.BufferDword(i)]     = static_cast<uint32_t>(null_device);
					block[plan.BufferDword(i) + 1] = static_cast<uint32_t>(null_device >> 32u);
					block[plan.BufferDword(i) + 2] = 0u;
					block[plan.BufferDword(i) + 3] = 0u;
					block[plan.BufferDword(i) + 4] = 0u;
				}
				continue;
			}
			const bool  formatted = resource.formatted;
			if (has_written && (resource.written || resource.atomic) != (n < plan.buffers.size())) continue;
			const uint32_t w1_hi = words4[1] >> 16u;
			const bool spec_hit = i < 64u && ((table.spec_valid[st] >> i) & 1u) != 0u &&
			                      table.spec_meta[st][i][0] == w1_hi &&
			                      table.spec_meta[st][i][1] == words4[2] &&
			                      table.spec_meta[st][i][2] == words4[3];
			if (!spec_hit) {
				if (!specialized(st, i, words4)) {
					if (Role() == 0 && i < 32 && ((plan.runtime_formats >> i) & 1u) != 0 && ((pair.portable[st] >> i) & 1u) == 0) {
						const auto write = CatalogWrite();
						pair.portable[st] |= 1u << i;
						pair.respecialize = true;
					}
					return Spec::Refuse("blocks: another V# specialization"), false;
				}
				if (i < 64u) {
					table.spec_meta[st][i] = {w1_hi, words4[2], words4[3]};
					table.spec_valid[st] |= uint64_t {1} << i;
				}
			}
			if (resource.written || resource.atomic) {
				if (write_stages != nullptr && resource.written &&
				    (uint64_t {words4[0]} | (words4[1] & 0xffffu)) != 0 && words4[2] != 0)
					*write_stages |= st == 0 ? vk::PipelineStageFlagBits::eVertexShader
					                         : vk::PipelineStageFlagBits::eFragmentShader;
				auto& proof = table.written[XXH3_64bits(words4.data(), sizeof(words4)) & (TableXpr::WrittenEntries - 1)];
				if (proof.special != table.special_generation || proof.words != words4) {
					const auto [clamped_address, clamped_size] = range_of(words4);
					proof = {.words = words4, .special = table.special_generation, .address = clamped_address, .size = clamped_size};
				}
				const auto address = proof.address, size = proof.size;
				vk::DeviceAddress device = null_device;
				if (size != 0) {
					if (address % 4 != 0) return Spec::Refuse("blocks: written unaligned"), false;
					if (formatted && !proof.image_checked) {
						if (image_starts(address)) return Spec::Refuse("blocks: written image start"), false;
						proof.image_checked = true;
					}
					const auto [owner, offset] = buffer_cache.ObtainRange(address, size, true, formatted);
					registration = buffer_cache.RegistrationEpoch();
					region_epochs.fill({UINT64_MAX, 0});
					++table.region_clean_seq;
					sync_ring_epoch();
					cur_gpu_gen = table.ring_gpu_gen;
					cur_mirror  = buffer_cache.MirrorBuffer();
					if (!buffer_cache.InMirror(owner))
						return Spec::Refuse("blocks: written owner"), false;
					if (formatted) textures.InvalidateMemoryFromGPU(address, size);
					device = owner->BufferDeviceAddress() + offset;
				}
				const auto [word, stride]      = word_of(words4);
				block[plan.BufferDword(i)]     = static_cast<uint32_t>(device);
				block[plan.BufferDword(i) + 1] = static_cast<uint32_t>(device >> 32u);
				block[plan.BufferDword(i) + 2] = static_cast<uint32_t>(std::min<uint64_t>(size / 4, UINT32_MAX));
				block[plan.BufferDword(i) + 3] = word;
				block[plan.BufferDword(i) + 4] = stride;
				continue;
			}
			auto&          held         = *entries[i].second;
			const bool     same_words   = held.device != 0u && held.words == words4;
			const uint64_t prev_address = held.Address();
			const uint64_t prev_size    = held.size;
			const uint32_t prev_special = held.special;
			const bool     prev_clamped = (held.registration & TableXpr::ClampedMark) != 0u;
			bool           current      = same_words;
			if (current && formatted && held.special != table.start_generation) {
				if (held.size == 0u || buffer_cache.NoImageStartsAt(held.Address())) {
					held.special = table.start_generation;
				} else {
					current = false;
				}
			}
			if (current && (held.registration & TableXpr::RingCopyMark) != 0u) {
				const uint64_t entry_epoch = held.registration & TableXpr::RingEpochMask;
				const uint64_t entry_gpu_gen =
				    table.ring_gpu_gen_base +
				    ((held.registration >> TableXpr::RingGenShift) & TableXpr::RingGenMask);
				const uint64_t entry_tick_delta =
				    (held.registration >> TableXpr::RingTickShift) & TableXpr::RingTickMask;
				const uint64_t cur_tick_delta = table.ring_tick - table.ring_tick_base;
				if (Role() == 0 && spec == nullptr &&
				    entry_epoch == (table.ring_epoch & TableXpr::RingEpochMask) &&
				    ring_reuse_safe(held.device - null_device) &&
				    (entry_gpu_gen == cur_gpu_gen ||
				     buffer_cache.GpuUnwrittenSince(entry_gpu_gen, held.Address(), held.size)) &&
				    ((held.cpu_epoch != 0 &&
				      (held.global_cpu_epoch == cur_global_cpu ||
				       region_still_clean(held.Address(), held.size, held.global_cpu_epoch))) ||
				     mirror_cpu_epoch(held.Address(), held.size) == held.cpu_epoch)) {
					if (entry_tick_delta != cur_tick_delta) {
						upload.ExtendWatch(upload.Lap(), held.device - null_device, held.size, table.ring_tick);
					}
					push_ring_ref(upload.Lap(), held.device - null_device, held.size, table.ring_tick);
					held.registration = TableXpr::PackRingRegistration(
					    table.ring_epoch, cur_gpu_gen - table.ring_gpu_gen_base, cur_tick_delta,
					    (held.registration & TableXpr::ClampedMark) != 0u);
					if (held.cpu_epoch != 0) held.global_cpu_epoch = cur_global_cpu;
					LiveCounters::Add(LiveCounters::TableRingShared);
					LiveCounters::Add(LiveCounters::TableRingSharedBytes, held.size);
					const auto [word, stride]      = word_of(words4);
					block[plan.BufferDword(i)]     = static_cast<uint32_t>(held.device);
					block[plan.BufferDword(i) + 1] = static_cast<uint32_t>(held.device >> 32u);
					block[plan.BufferDword(i) + 2] = held.dwords;
					block[plan.BufferDword(i) + 3] = word;
					block[plan.BufferDword(i) + 4] = stride;
					continue;
				}
				current = false;
			}
			if (current && held.size != 0 && spec != nullptr && spec->JournalIntersects(held.Address(), held.size))
				current = false;
			const uint64_t held_reg = held.registration & TableXpr::RegistrationMask;
			if (current && held.size != 0 && held_reg != registration) {
				for (auto region = held.Address() / TRACKER_REGION_SIZE, last = (held.Address() + held.size - 1) / TRACKER_REGION_SIZE;
				     current && region <= last; ++region)
					current = buffer_cache.RegionRegistrationEpoch(region * TRACKER_REGION_SIZE) <= held_reg;
				if (current) held.registration = (held.registration & TableXpr::ClampedMark) | registration;
			}
			bool bypassed_pass_sync = false;
			if (current && held.size != 0) {
				if (spec != nullptr || held.cpu_epoch == 0 || held.global_cpu_epoch != cur_global_cpu) {
					if (spec == nullptr && held.cpu_epoch != 0 &&
					    region_still_clean(held.Address(), held.size, held.global_cpu_epoch)) {
						held.global_cpu_epoch = cur_global_cpu;
					} else {
						const auto epoch =
						    spec == nullptr ? mirror_cpu_epoch(held.Address(), held.size) : cpu_epoch(held.Address(), held.size);
						if (epoch == 0 || epoch != held.cpu_epoch) {
							if (pass_sync_read &&
							    table.FindPassSynced(held.Address(), held.size, pass_epoch, registration,
							                         cur_gpu_gen, mapping_epoch,
							                         cur_mirror) != nullptr) {
								bypassed_pass_sync = true;
							} else {
								LiveCensus::Scope reprove(LiveCensus::DrawPhase, 0x7ab1e, 6);
								current = range_clean(held.Address(), held.size, spec != nullptr);
								if (current) held.cpu_epoch = epoch;
							}
						}
						if (current && !bypassed_pass_sync && spec == nullptr && held.cpu_epoch != 0)
							held.global_cpu_epoch = cur_global_cpu;
					}
				}
				if (current && !bypassed_pass_sync && pass_sync_track && held.size > BufferCache::CACHING_PAGESIZE) {
					if (cur_mirror != nullptr &&
					    !table.PassSyncedFull(pass_epoch, registration, cur_gpu_gen, mapping_epoch, cur_mirror) &&
					    table.FindPassSynced(held.Address(), held.size, pass_epoch, registration,
					                         cur_gpu_gen, mapping_epoch,
					                         cur_mirror) == nullptr) {
						table.pending_pass_synced.push_back({held.Address(), held.Address() + held.size, cur_mirror});
					}
				}
			}
			if (!current) {
				LiveCensus::Scope resolve(LiveCensus::DrawPhase, 0x7ab1e, 5);
				const size_t held_slot = static_cast<size_t>(&held - table.resolved.get());
				if (same_words) {
					held = {};
					table.ClearResolvedSlot(held_slot);
				}
				TableXpr::ResolvedBuffer fresh {.words = words4, .device = null_device};
				const auto [address, size] = same_words ? std::pair<uint64_t, uint64_t> {prev_address, prev_size} : range_of(words4);
				const bool clamped = same_words ? prev_clamped : (size < requested_of(words4));
				if (formatted) fresh.special = table.start_generation;
				if (clamped) table.any_clamped = true;
				fresh.registration = clamped ? TableXpr::ClampedMark : 0u;
				if (size != 0) {
					if (address % 4 != 0 || (formatted && !(same_words && prev_special == table.start_generation) && image_starts(address)))
						return Spec::Refuse(address % 4 != 0 ? "blocks: read unaligned" : "blocks: read image start"), false;
					if (auto* const pass_synced_owner =
					        pass_sync_read
					            ? table.FindPassSynced(address, size, pass_epoch, registration,
					                                   cur_gpu_gen, mapping_epoch, cur_mirror)
					            : nullptr;
					    pass_synced_owner != nullptr) {
						fresh.cpu_epoch        = 0u;
						fresh.device           = pass_synced_owner->BufferDeviceAddress() + pass_synced_owner->Offset(address);
						fresh.dwords           = static_cast<uint32_t>(std::min<uint64_t>(size / 4, UINT32_MAX));
						fresh.global_cpu_epoch = 0u;
						fresh.size             = size;
						fresh.registration     = registration | (clamped ? TableXpr::ClampedMark : 0u);
					} else {
						const auto read_state  = buffer_cache.InspectTableReadRange(address, size, spec == nullptr && size <= BufferCache::CACHING_PAGESIZE);
						const bool cpu_written = read_state.cpu_dirty && !read_state.gpu_modified;
						if (cpu_written && size <= BufferCache::CACHING_PAGESIZE &&
						    (spec == nullptr || !spec->JournalIntersects(address, size))) {
							auto* const shared = spec == nullptr && Role() == 0
							                         ? &table.ring_copies[((address ^ (size << 40u)) * 0x9e3779b97f4a7c15ull) >> 52u]
							                         : nullptr;
							const auto observation = DrawWindow();
							const auto tick        = m_context.GetCommandScheduler().CurrentTick();
							const auto lap         = upload.Lap();
							const auto cpu         = spec == nullptr
							                             ? (read_state.has_epoch ? read_state.written_mod_epoch
							                                                     : mirror_cpu_epoch(address, size))
							                             : buffer_cache.CpuModificationEpoch(address, size);
							vk::DeviceAddress device = 0;
							if (shared != nullptr && cpu != 0 && shared->address == address && shared->size == size &&
							    shared->observation == observation && shared->lap == lap &&
							    shared->cpu_epoch == cpu &&
							    ring_reuse_safe(shared->device - null_device) &&
							    (shared->gpu_gen == cur_gpu_gen ||
							     buffer_cache.GpuUnwrittenSince(shared->gpu_gen, address, size))) {
								if (shared->tick != tick) {
									upload.ExtendWatch(lap, shared->device - null_device, size, tick);
									shared->tick = tick;
								}
								shared->gpu_gen = cur_gpu_gen;
								device = shared->device;
								push_ring_ref(lap, shared->device - null_device, size, tick);
								LiveCounters::Add(LiveCounters::TableRingShared);
								LiveCounters::Add(LiveCounters::TableRingSharedBytes, size);
							} else if (!would_clobber_ring_refs(size)) {
								const auto* const backing_src = Libs::LibKernel::Memory::FindBackingPointer(address, size);
								std::array<uint8_t, BufferCache::CACHING_PAGESIZE> fallback_bytes;
								const bool have_src =
								    backing_src != nullptr ||
								    Libs::LibKernel::Memory::TryReadBacking(address, fallback_bytes.data(), size);
								if (have_src) {
									if (auto [mapped, offset] = upload.Map(size, 16, false); mapped != nullptr) {
										const void* const src_ptr =
										    backing_src != nullptr ? static_cast<const void*>(backing_src)
										                           : static_cast<const void*>(fallback_bytes.data());
										if (host_copies != nullptr) {
											if (backing_src != nullptr && size >= 512u && !buffer_cache.StreamInPlace()) {
												host_copies->Copy(mapped, backing_src, size);
											} else {
												host_copies->CopyInline(mapped, src_ptr, size);
											}
										} else {
											std::memcpy(mapped, src_ptr, size);
										}
										upload.Commit();
										sync_ring_epoch();
										cur_gpu_gen = table.ring_gpu_gen;
										if (spec != nullptr) spec->NoteCleanRead(address, size);
										device = upload.BufferDeviceAddress() + offset;
										stage_unique_ring[st] = true;
										push_ring_ref(table.ring_lap, offset, size, table.ring_tick);
										LiveCounters::Add(LiveCounters::TableRingCopies);
										LiveCounters::Add(LiveCounters::TableRingBytes, size);
										if (shared != nullptr && cpu != 0)
											*shared = {.address     = address,
											           .size        = size,
											           .observation = observation,
											           .tick        = table.ring_tick,
											           .lap         = table.ring_lap,
											           .cpu_epoch   = cpu,
											           .gpu_gen     = table.ring_gpu_gen,
											           .device      = device};
									}
								}
							}
							if (device != 0 && shared != nullptr && cpu != 0 &&
							    (held.device == 0u || (held.registration & TableXpr::RingCopyMark) != 0u)) {
								held = {.words            = words4,
								        .dwords           = static_cast<uint32_t>(size / 4),
								        .special          = fresh.special,
								        .device           = device,
								        .global_cpu_epoch = cur_global_cpu,
								        .size             = size,
								        .cpu_epoch        = cpu,
								        .registration     = TableXpr::PackRingRegistration(
								            table.ring_epoch, cur_gpu_gen - table.ring_gpu_gen_base,
								            table.ring_tick - table.ring_tick_base, clamped)};
								table.MarkResolvedLive(held_slot, clamped);
							}
							if (device != 0) {
								const auto [word, stride]      = word_of(words4);
								block[plan.BufferDword(i)]     = static_cast<uint32_t>(device);
								block[plan.BufferDword(i) + 1] = static_cast<uint32_t>(device >> 32u);
								block[plan.BufferDword(i) + 2] = static_cast<uint32_t>(size / 4);
								block[plan.BufferDword(i) + 3] = word;
								block[plan.BufferDword(i) + 4] = stride;
								continue;
							}
						}
						if (cpu_written) buffer_cache.EnsureRangeContents(address, size);
						const uint64_t fast_cpu_epoch =
						    !read_state.cpu_dirty && spec == nullptr ? mirror_cpu_epoch(address, size) : 0u;
						if (Buffer* const fast_owner =
						        !read_state.cpu_dirty && spec == nullptr
						            ? buffer_cache.TryFastMirrorRead(address, size, formatted, false)
						            : nullptr;
						    fast_owner != nullptr) {
							fresh.cpu_epoch        = fast_cpu_epoch;
							fresh.device           = fast_owner->BufferDeviceAddress() + fast_owner->Offset(address);
							fresh.dwords           = static_cast<uint32_t>(std::min<uint64_t>(size / 4, UINT32_MAX));
							fresh.global_cpu_epoch = fresh.cpu_epoch != 0u ? cur_global_cpu : 0u;
							fresh.size             = size;
							fresh.registration     = registration | (clamped ? TableXpr::ClampedMark : 0u);
							if (pass_sync_track) {
								table.pending_pass_synced.push_back({address, address + size, fast_owner});
							}
						} else {
							const auto registration_before = registration;
							const auto [owner, offset] = buffer_cache.ObtainRange(address, size, false, formatted);
							registration = buffer_cache.RegistrationEpoch();
							region_epochs.fill({UINT64_MAX, 0});
							++table.region_clean_seq;
							sync_ring_epoch();
							cur_gpu_gen = table.ring_gpu_gen;
							cur_mirror  = buffer_cache.MirrorBuffer();
							const bool still_cpu_modified = buffer_cache.IsRegionCpuModified(address, size);
							if (!buffer_cache.InMirror(owner) || (spec != nullptr && still_cpu_modified))
								return Spec::Refuse(owner == nullptr ? "blocks: read no owner"
								                    : still_cpu_modified ? "blocks: read still CPU-modified"
								                                         : "blocks: read not from the mirror"),
								       false;
							fresh.cpu_epoch = still_cpu_modified || (spec != nullptr && buffer_cache.IsRegionCpuDirty(address, size))
							                      ? 0u
							                      : (spec == nullptr ? mirror_cpu_epoch(address, size)
							                                         : buffer_cache.CpuModificationEpoch(address, size));
							fresh.device           = owner->BufferDeviceAddress() + offset;
							fresh.dwords           = static_cast<uint32_t>(std::min<uint64_t>(size / 4, UINT32_MAX));
							fresh.global_cpu_epoch = (spec == nullptr && fresh.cpu_epoch != 0u) ? cur_global_cpu : 0u;
							fresh.size             = size;
							fresh.registration     = (spec != nullptr ? registration_before : registration) |
							                         (clamped ? TableXpr::ClampedMark : 0u);
							if (pass_sync_track) {
								table.pending_pass_synced.push_back({address, address + size, owner});
							}
						}
					}
				}
				held = fresh;
				table.MarkResolvedLive(held_slot, clamped);
			}
			if (spec != nullptr && held.size != 0) spec->NoteBufferRange(held.Address(), held.size);
			const auto [word, stride]      = word_of(words4);
			block[plan.BufferDword(i)]     = static_cast<uint32_t>(held.device);
			block[plan.BufferDword(i) + 1] = static_cast<uint32_t>(held.device >> 32u);
			block[plan.BufferDword(i) + 2] = held.dwords;
			block[plan.BufferDword(i) + 3] = word;
			block[plan.BufferDword(i) + 4] = stride;
		}
		size_t heap_word_at = 0;
		for (size_t h = 0; h < plan.heap_images.size(); ++h) {
			const auto& heap = plan.heap_images[h];
			std::array<uint32_t, 4> tw {};
			for (uint32_t w = 0; w < heap.table_word_count; ++w) tw[w] = table.heap_words[st][heap_word_at++];
			const auto& root = program.info.images[heap.image_index];
			bool skip_degamma = root.skip_degamma;
			if (root.paired_view == ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
				skip_degamma = false;
				for (size_t s = 0; s < pair.heap_samplers[st][h].size(); ++s) {
					if ((table.heap_words[st][heap_word_at++] >> 31u) != 0u) skip_degamma = true;
				}
			}
			ShaderRecompiler::IR::ImageResource        local_profile;
			const ShaderRecompiler::IR::ImageResource* profile = &pair.heap_profiles[st][h];
			if (skip_degamma != profile->skip_degamma) {
				local_profile              = heap.table_array
				                                 ? ShaderRecompiler::IR::ImageTableHeapProfile(root, skip_degamma)
				                                 : root;
				local_profile.skip_degamma = skip_degamma;
				profile                    = &local_profile;
			}
			auto& image_heap = m_context.GetImageHeap();
			ShaderRecompiler::IR::ImageHeapView view {};
			bool ok = false;
			if (heap.table_array) {
				ShaderBufferResource tbl;
				std::copy_n(tw.begin(), 4, tbl.fields);
				if (tbl.Type() != 0u) tbl = {};
				const auto base = tbl.Base48();
				const auto size = tbl.GetSize();
				const auto entries =
				    std::min<uint64_t>(size > heap.table_offset ? (size - heap.table_offset) / 32u : 0u,
				                       uint64_t {heap.table_mask >> 5u} + 1u);
				if (entries > ShaderRecompiler::IR::ImageTableEntryLimit)
					return Spec::Refuse("blocks: image heap"), false;
				if (entries == 0u) {
					ok = image_heap.NullSlots(view);
				} else {
					ok = image_heap.Acquire({.base  = base,
					                         .size  = size,
					                         .step  = 32u,
					                         .first = heap.table_offset,
					                         .count = entries,
					                         .root  = profile,
					                         .table = true},
					                        view) &&
					     (view.kinds.empty() ||
					      (view.kinds.size() == 1u &&
					       ShaderRecompiler::IR::ImageTableHeapExemplar(*profile, view.kinds[0])));
				}
			} else {
				uint64_t table_base = 0;
				uint64_t table_size = 0;
				uint64_t step       = 0;
				uint64_t first      = 0;
				bool     use_null   = false;
				if (heap.table_word_count == 2u) {
					if (!heap.has_table_maximum || heap.table_stride == 0u)
						return Spec::Refuse("blocks: image heap"), false;
					table_base = ((uint64_t {tw[1]} << 32u) | tw[0]) + uint64_t {heap.table_offset} +
					             (heap.table_immediate & ~3u);
					table_size = (uint64_t {heap.table_maximum} + 1u) * heap.table_stride;
					step       = heap.table_stride;
					first      = 0u;
				} else {
					ShaderBufferResource tbl;
					std::copy_n(tw.begin(), 4, tbl.fields);
					table_base = tbl.Base48();
					table_size = tbl.GetSize();
					if (!heap.table_scalar && tbl.Format() == Prospero::BufferFormat::kInvalid) {
						use_null = true;
					} else {
						if (heap.table_record_bytes != 0u &&
						    (tbl.Type() != 0u || tbl.SwizzleEnabled() || tbl.AddTid() || tbl.OutOfBounds() != 0u ||
						     (table_base & 3u) != 0u || (tbl.Stride() & 3u) != 0u ||
						     tbl.Stride() < heap.table_record_bytes))
							return Spec::Refuse("blocks: image heap"), false;
						const bool affine = heap.table_stride != 0u;
						step  = heap.has_table_maximum ? heap.table_stride
						      : affine ? std::max(uint64_t {1} << std::countr_zero(heap.table_stride), uint64_t {4})
						               : 4u;
						if (step == 0u) return Spec::Refuse("blocks: image heap"), false;
						first = ((heap.has_table_maximum ? uint64_t {heap.table_offset}
						                                 : uint64_t {heap.table_offset} % step) &
						         ~uint64_t {3}) +
						        (heap.table_immediate & ~3u);
					}
				}
				if (use_null) {
					ok = image_heap.NullSlots(view);
				} else {
					if (table_size > UINT32_MAX) return Spec::Refuse("blocks: image heap"), false;
					uint64_t domain = heap.has_table_maximum ? uint64_t {heap.table_maximum} + 1u : (uint64_t {1} << 32u);
					if (!heap.has_table_maximum) domain /= step;
					const auto count =
					    table_size >= first + 4u ? std::min((table_size - first - 4u) / step + 1u, domain) : 0u;
					if (count == 0u) {
						ok = image_heap.NullSlots(view);
					} else {
						ok = image_heap.Acquire({table_base, table_size, step, first, count,
						                         profile, false, pair.heap_fixed_kinds[st][h],
						                         heap.byte_keys},
						                        view);
					}
				}
			}
			if (!ok) return Spec::Refuse("blocks: image heap"), false;
			const auto at = plan.HeapImageDword(h);
			block[at]     = view.slot_count;
			block[at + 1] = static_cast<uint32_t>(view.slots);
			block[at + 2] = static_cast<uint32_t>(view.slots >> 32u);
		}
		if (!plan.heap_images.empty() && st + 1u < stages) {
			sync_ring_epoch();
			cur_gpu_gen = table.ring_gpu_gen;
			cur_mirror  = buffer_cache.MirrorBuffer();
		}
		stage_has_block[st] = plan.BlockDwords() != 0;
	}
	const bool dedup    = spec == nullptr && Role() == 0;
	const auto cur_tick = dedup ? m_context.GetCommandScheduler().CurrentTick() : 0u;
	const auto cur_lap  = dedup ? upload.Lap() : 0u;
	std::array<bool, 2>     need_upload {false, false};
	std::array<uint64_t, 2> blk_hashes {0u, 0u};
	for (uint32_t s = 0; s < stages; ++s) {
		if (!stage_has_block[s]) continue;
		const auto& stage_block = table.blocks[s];
		const auto  bytes       = stage_block.size() * sizeof(uint32_t);
		if (dedup && !stage_unique_ring[s]) {
			const auto blk_hash = XXH3_64bits(stage_block.data(), bytes);
			blk_hashes[s]       = blk_hash;
			auto& cached        = table.block_upload[s][blk_hash & (TableXpr::BlockUploadEntries - 1u)];
			if (cached.lap == cur_lap && cached.hash == blk_hash && cached.words.size() == stage_block.size() &&
			    ring_reuse_safe(cached.device - null_device) &&
			    (bytes == 0u ||
			     (cached.words[0] == stage_block[0] && cached.words.back() == stage_block.back() &&
			      std::memcmp(cached.words.data(), stage_block.data(), bytes) == 0))) {
				if (cached.tick != cur_tick) {
					upload.ExtendWatch(cur_lap, cached.device - null_device, bytes, cur_tick);
					cached.tick = cur_tick;
				}
				blocks[s] = cached.device;
				push_ring_ref(cur_lap, cached.device - null_device, bytes, cur_tick);
				continue;
			}
		}
		need_upload[s] = true;
	}
	const auto store_cached = [&](uint32_t s, uint64_t tick, uint64_t lap) {
		if (!dedup || stage_unique_ring[s]) return;
		const auto& stage_block = table.blocks[s];
		const auto  bytes       = stage_block.size() * sizeof(uint32_t);
		auto&       cached      = table.block_upload[s][blk_hashes[s] & (TableXpr::BlockUploadEntries - 1u)];
		cached.tick             = tick;
		cached.lap              = lap;
		cached.hash             = blk_hashes[s];
		cached.device           = blocks[s];
		cached.words.resize(stage_block.size());
		if (bytes != 0u) std::memcpy(cached.words.data(), stage_block.data(), bytes);
	};
	if (need_upload[0] && need_upload[1] && host_copies != nullptr) {
		const auto& blk0   = table.blocks[0];
		const auto& blk1   = table.blocks[1];
		const auto  bytes0 = blk0.size() * sizeof(uint32_t);
		const auto  bytes1 = blk1.size() * sizeof(uint32_t);
		const auto  off1   = Common::AlignUp(bytes0, size_t {16});
		const auto  total  = off1 + bytes1;
		if (would_clobber_ring_refs(total)) return Spec::Refuse("table: upload ring busy"), false;
		auto [mapped, offset] = upload.Map(total, 16);
		if (mapped == nullptr) return Spec::Refuse("table: upload ring busy"), false;
		host_copies->CopyInline(mapped, blk0.data(), bytes0);
		host_copies->CopyInline(mapped + off1, blk1.data(), bytes1);
		upload.Commit();
		sync_ring_epoch();
		const auto post_tick = m_context.GetCommandScheduler().CurrentTick();
		const auto post_lap  = upload.Lap();
		blocks[0]            = upload.BufferDeviceAddress() + offset;
		blocks[1]            = upload.BufferDeviceAddress() + offset + off1;
		push_ring_ref(post_lap, offset, total, post_tick);
		if (dedup && (!stage_unique_ring[0] || !stage_unique_ring[1])) {
			store_cached(0u, post_tick, post_lap);
			store_cached(1u, post_tick, post_lap);
		}
	} else {
		for (uint32_t s = 0; s < stages; ++s) {
			if (!need_upload[s]) continue;
			const auto& stage_block = table.blocks[s];
			const auto  bytes       = stage_block.size() * sizeof(uint32_t);
			if (would_clobber_ring_refs(bytes)) return Spec::Refuse("table: upload ring busy"), false;
			std::optional<uint64_t> copied;
			if (host_copies != nullptr) {
				if (auto [mapped, offset] = upload.Map(bytes, 16); mapped != nullptr) {
					host_copies->CopyInline(mapped, stage_block.data(), bytes);
					upload.Commit();
					copied = offset;
				}
			} else {
				copied = spec == nullptr ? std::optional<uint64_t> {upload.Copy(stage_block.data(), bytes, 16)}
				                         : upload.TryCopy(stage_block.data(), bytes, 16);
			}
			if (!copied) return Spec::Refuse("table: upload ring busy"), false;
			sync_ring_epoch();
			const auto post_tick = m_context.GetCommandScheduler().CurrentTick();
			const auto post_lap  = upload.Lap();
			blocks[s]            = upload.BufferDeviceAddress() + *copied;
			push_ring_ref(post_lap, *copied, bytes, post_tick);
			store_cached(s, post_tick, post_lap);
		}
	}
	if (ring_refs.size() != 0) {
		const auto final_lap    = upload.Lap();
		const auto final_tick   = m_context.GetCommandScheduler().CurrentTick();
		if (ring_refs_min_lap < final_lap || ring_refs_min_tick < final_tick) {
			const auto final_offset = upload.Offset();
			for (const auto& ref: ring_refs) {
				if (!ring_ref_intact(ref, final_lap, final_offset)) {
					return Spec::Refuse("table: ring copy overwritten"), false;
				}
				if (ref.tick != final_tick) {
					upload.ExtendWatch(ref.lap, ref.offset, ref.size, final_tick);
				}
			}
		}
	}
	return true;
}

void RenderExecutor::TablePrepareBda(const TablePair& pair, std::array<std::span<const uint32_t>, 2> user_data) {
	auto&                                    table = OwnTable();
	std::array<const ShaderStageRuntime*, 2> stages {};
	uint32_t                                 count = 0;
	for (uint32_t st = 0; st < 2; ++st) {
		const auto* program = pair.programs[st];
		if (program == nullptr || !program->info.uses_dma) continue;
		auto& snapshot = table.snapshots[st];
		snapshot.user_data.assign(user_data[st].begin(), user_data[st].end());
		snapshot.flattened_srt.assign(table.blocks[st].begin(),
		                              table.blocks[st].begin() + static_cast<std::ptrdiff_t>(program->table_plan.slots.size()));
		table.runtimes[st] = {.module = pair.tables[st], .resources = &snapshot};
		if (!program->info.indexed_buffer_reads.empty()) {
			const auto& entries = table.entries[st];
			snapshot.buffers.resize(entries.size());
			for (size_t i = 0; i < entries.size(); ++i) {
				snapshot.buffers[i].dword_count = 4;
				std::ranges::copy(entries[i].first, snapshot.buffers[i].dwords.begin());
			}
			m_context.CacheIndexedBufferReads(table.runtimes[st]);
		}
		m_context.CacheDmaBases(table.runtimes[st]);
		stages[count++] = &table.runtimes[st];
	}
	if (count == 0) return;
	const bool writes = (pair.programs[0] != nullptr && pair.programs[0]->has_address_writes) ||
	                    (pair.programs[1] != nullptr && pair.programs[1]->has_address_writes);
	m_context.PrepareShaderBda(std::span {stages.data(), count}, writes);
}

bool RenderExecutor::TableTransit(const TableImageSet& set, CommandRecorder vk_buffer,
                                  const NativeXprDrawState* draw_state, bool flush) {
	auto& textures = m_context.GetTextureCache();
	for (const auto& dep: set.images) {
		auto* image = textures.m_slot_images.try_get(dep.id);
		if (image == nullptr || image->serial != dep.serial) return false;
		const auto target = std::ranges::find(draw_state->targets, dep.id, &NativeXprDrawState::Target::id);
		const bool is_target = target != draw_state->targets.end();
		if (is_target != dep.target ||
		    (is_target && (target->layout != dep.layout || target->access != dep.access)))
			return false;
		if (is_target) continue;
		if ((dep.storage && !image->SafeToDownload()) || TableRefreshPending(*image, dep.desc)) return false;
		if (dep.desc.info.metadata.kind == ImageMetadataKind::Dcc) {
			if (image->info.IsVolume() &&
			    (!dep.desc.info.IsVolume() || dep.desc.view_info.type != vk::ImageViewType::e3D))
				return false;
			const bool settled = Role() == 0 && Spec::Current() == nullptr
			                         ? textures.ColorClearSettled(dep.desc, dep.clear_memo)
			                         : textures.ColorClearSettled(dep.desc);
			if (!settled) {
				if (image->info.IsVolume()) return false;
				const bool own = Role() == 0 && Spec::Current() == nullptr;
				const bool just_materialized =
				    own && dep.materialized_draw != 0 &&
				    (dep.materialized_draw == OwnTable().draw_seq ||
				     (set.has_unsettled_dcc.load(std::memory_order_relaxed) &&
				      set.validated_frame == m_context.FrameNumber() &&
				      set.validated_images_epoch == textures.ImagesEpoch() &&
				      set.validated_gpu_gen == m_context.GetBufferCache().GpuWriteGeneration() &&
				      set.validated_clear_epoch == textures.ColorClearEpoch() &&
				      set.validated_cpu_epoch == RegionManager::GlobalCpuModificationEpoch() &&
				      set.validated_backing_epoch == Libs::LibKernel::Memory::BackingEpoch()));
				if (!just_materialized) return false;
			}
		}
	}
	for (const auto& dep: set.images)
		if (!dep.target)
			AppendImageTransit(textures.m_slot_images[dep.id], dep.layout, dep.access,
			                   dep.whole ? std::nullopt : std::optional {dep.range}, vk_buffer);
	if (flush) FlushImageTransits(vk_buffer);
	return true;
}

template <typename Pair>
static void TableScoutPublish(Pair& pair) {
	if (!Scout::Running() || pair.programs[0] == nullptr) return;
	auto view    = std::make_unique<Scout::View>();
	view->key    = {pair.vs, pair.ps, static_cast<uint32_t>(pair.start_instance)};
	view->stages = pair.programs[1] != nullptr ? 2u : 1u;
	for (uint32_t st = 0; st < view->stages; ++st) {
		const auto& program = *pair.programs[st];
		const auto& plan    = program.table_plan;
		const auto& form    = pair.packed[st];
		size_t expected_heap_words = 0;
		for (size_t h = 0; h < plan.heap_images.size(); ++h) {
			expected_heap_words += plan.heap_images[h].table_word_count;
			const auto& root = program.info.images[plan.heap_images[h].image_index];
			if (root.paired_view == ShaderRecompiler::IR::ImageResource::NoIndirectImage)
				expected_heap_words += pair.heap_samplers[st][h].size();
		}
		if (!form.valid || form.runs.size() != pair.runs[st].size() || form.user_words > 32 ||
		    form.buffer_words.size() != 4 * plan.buffers.size() ||
		    form.heap_words.size() != expected_heap_words)
			return;
		auto& stage = view->stage[st];
		for (const auto& run: form.runs) {
			stage.runs.push_back({run.address, run.records, run.immediate, run.first, run.count});
			stage.slot_words += run.count;
		}
		if (stage.slot_words > 0xffff) return;
		std::vector<uint16_t> order(stage.runs.size());
		for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint16_t>(i);
		std::ranges::sort(order, {}, [&](uint16_t i) { return stage.runs[i].first; });
		uint16_t at = 0;
		for (const auto i: order) {
			auto& run = stage.runs[i];
			run.at    = at;
			at        = static_cast<uint16_t>(at + run.count);
			if (!stage.segments.empty() && stage.segments.back().first + stage.segments.back().count == run.first)
				stage.segments.back().count = static_cast<uint16_t>(stage.segments.back().count + run.count);
			else
				stage.segments.push_back({run.first, run.count});
		}
		for (const auto& op: form.eval_ops) {
			stage.eval_ops.push_back({op.args, op.immediate, op.opcode, op.bounded});
		}
		stage.level_ends.assign(form.level_ends.begin(), form.level_ends.end());
		stage.image_words.assign(form.image_words.begin(), form.image_words.end());
		stage.buffer_words.assign(form.buffer_words.begin(), form.buffer_words.end());
		stage.heap_words.assign(form.heap_words.begin(), form.heap_words.end());
		stage.image_counts.assign(form.image_counts.begin(), form.image_counts.end());
		stage.constants.assign(form.constants.begin(), form.constants.end());
		stage.user_words      = form.user_words;
		stage.block_dwords    = static_cast<uint32_t>(plan.BlockDwords());
		stage.lod_stats_count = static_cast<uint32_t>(program.bindings.mip_stats_count);
		stage.buffers         = static_cast<uint32_t>(plan.buffers.size());
	}
	view->version = pair.scout_version = Scout::NextVersion();
	Scout::Publish(view.release(), TableScoutHash(pair));
}

template <typename Pair>
static const Scout::Ticket* TableScoutTicket(const Pair& pair, std::array<std::span<const uint32_t>, 2> user_data,
                                             uint32_t stages, RenderContext& resources, const Scout::Ticket* ahead) {
	LiveCounters::Add(LiveCounters::ScoutChecks);
	if (pair.scout_version == 0) return LiveCounters::Add(LiveCounters::ScoutLostNoView), nullptr;
	const auto* ticket    = ahead;
	if (ticket == nullptr) return LiveCounters::Add(LiveCounters::ScoutLostMissing), nullptr;
	if (ticket->version != pair.scout_version || ticket->stages != stages)
		return LiveCounters::Add(LiveCounters::ScoutLostPair), nullptr;
	for (uint32_t st = 0; st < stages; ++st)
		if (ticket->user_words[st] > user_data[st].size() ||
		    std::memcmp(ticket->user_data[st].data(), user_data[st].data(), ticket->user_words[st] * sizeof(uint32_t)) != 0)
			return LiveCounters::Add(LiveCounters::ScoutLostRegisters), nullptr;
	if (ticket->mapping_epoch != resources.MappingEpoch()) return LiveCounters::Add(LiveCounters::ScoutLostEpoch), nullptr;
	if (bool write_back = false; Scout::WrittenSince(*ticket, write_back)) {
		if (write_back) LiveCounters::Add(LiveCounters::ScoutLostWriteBack);
		return LiveCounters::Add(LiveCounters::ScoutLostWritten), nullptr;
	}
	const auto* pages           = Scout::Pages(*ticket);
	const auto* granules        = resources.ReadGranules();
	uint64_t    cached_word_idx = UINT64_MAX;
	uint64_t    cached_word     = 0;
	for (uint32_t i = 0; i < ticket->pages; ++i) {
		const uint32_t hi = pages[2 * i + 1];
		if ((hi & Scout::Ticket::PageBacking) != 0) continue;
		const uint64_t page = pages[2 * i] | (uint64_t {hi} << 32u);
		if ((page << 12u) < TRACKER_ADDRESS_SIZE) {
			const uint64_t granule  = page >> (PageManager::READ_GRANULE_BITS - 12u);
			const uint64_t word_idx = granule >> 6u;
			if (word_idx != cached_word_idx) {
				cached_word_idx = word_idx;
				cached_word     = granules[word_idx].load(std::memory_order_acquire);
			}
			if (((cached_word >> (granule & 63u)) & 1u) == 0u) continue;
		}
		if (resources.HasReadWatchers(page << 12u, 4096)) return LiveCounters::Add(LiveCounters::ScoutLostWatched), nullptr;
	}
	const auto* ranges = pages + 2u * ticket->pages;
	for (uint32_t i = 0; i < ticket->backing; ++i) {
		const auto               address = ranges[3 * i] | uint64_t {ranges[3 * i + 1]} << 32u;
		const auto*              held    = ticket->data + (ranges[3 * i + 2] & 0xffffu);
		const uint32_t           count   = ranges[3 * i + 2] >> 16u;
		std::array<uint32_t, 64> fresh;
		for (uint32_t done = 0; done < count; done += static_cast<uint32_t>(fresh.size())) {
			const auto chunk = std::min<uint32_t>(count - done, static_cast<uint32_t>(fresh.size()));
			if (!Libs::LibKernel::Memory::TryReadGpuCleanBackingToHost(address + 4ull * done, fresh.data(), chunk * 4ull))
				return LiveCounters::Add(LiveCounters::ScoutLostDirty), nullptr;
			if (std::memcmp(fresh.data(), held + done, chunk * 4ull) != 0)
				return LiveCounters::Add(LiveCounters::ScoutLostChanged), nullptr;
		}
	}
	LiveCounters::Add(LiveCounters::ScoutUsed);
	if (ticket->backing != 0) LiveCounters::Add(LiveCounters::ScoutUsedBacking);
	return ticket;
}

static inline void TableCopyWords(uint32_t* to, const uint32_t* from, uint32_t count) {
	for (; count >= 8; count -= 8, to += 8, from += 8) __builtin_memcpy_inline(to, from, 32);
	if ((count & 4u) != 0) {
		__builtin_memcpy_inline(to, from, 16);
		to += 4;
		from += 4;
	}
	if ((count & 2u) != 0) {
		__builtin_memcpy_inline(to, from, 8);
		to += 2;
		from += 2;
	}
	if ((count & 1u) != 0) *to = *from;
}

static void TableScoutSlots(uint32_t* slots, const uint32_t* in, const uint32_t* segments, uint32_t count) {
	for (uint32_t i = 0; i < count; ++i) {
		const uint32_t words = segments[i] >> 16u;
		TableCopyWords(slots + (segments[i] & 0xffffu), in, words);
		in += words;
	}
}

template <typename Table, typename Pair>
static void TableScoutApply(Table& table, const Pair& pair, const Scout::Ticket& ticket, uint32_t stages) {
	const uint32_t* in       = ticket.data;
	const uint32_t* segments = ticket.data + ticket.slot_words[0] + ticket.slot_words[1];
	for (uint32_t st = 0; st < stages; ++st) {
		auto& slots = table.blocks[st];
		slots.resize(pair.programs[st]->table_plan.BlockDwords());
		TableScoutSlots(slots.data(), in, segments, ticket.segments[st]);
		in += ticket.slot_words[st];
		segments += ticket.segments[st];
	}
	in = segments;
	table.words.resize(ticket.image_words);
	if (ticket.image_words != 0) std::memcpy(table.words.data(), in, ticket.image_words * sizeof(uint32_t));
	in += ticket.image_words;
	table.lod_stats.resize(ticket.lod_stats);
	if (ticket.lod_stats != 0) std::memcpy(table.lod_stats.data(), in, ticket.lod_stats * sizeof(uint32_t));
	in += ticket.lod_stats;
	auto* const resolved = table.resolved.get();
	for (uint32_t st = 0; st < stages; ++st) {
		auto&          entries = table.entries[st];
		const uint32_t count   = ticket.buffers[st];
		entries.resize(count);
		auto* dst = entries.data();
		for (uint32_t i = 0; i < count; ++i) {
			std::memcpy(dst[i].first.data(), in, 16);
			dst[i].second = resolved + in[4];
			__builtin_prefetch(dst[i].second);
			in += 5;
		}
	}
	for (uint32_t st = 0; st < stages; ++st) {
		const uint32_t count = ticket.heap_words[st];
		if (count != 0) {
			table.heap_words[st].resize(count);
			std::memcpy(table.heap_words[st].data(), in, count * sizeof(uint32_t));
			in += count;
		} else {
			table.heap_words[st].clear();
		}
	}
	table.gathered = &pair;
}

RenderExecutor::TableResult RenderExecutor::TableDraw(CommandBuffer& buffer, TablePair& pair, TableVariant& variant,
                                                      const NativeXprDrawState& draw_state,
                                                      std::span<const uint64_t> commands, uint64_t index_base,
                                                      uint64_t index_bytes, vk::IndexType index_type,
                                                      const NativeXprDirectDraw* direct) {
	auto&       table  = OwnTable();
	++table.draw_seq;
	Spec::State* const spec_state =
	    ::kyty_local_speculate_mode.load(std::memory_order_relaxed) != 0 ? Spec::Current() : nullptr;
	auto&      texture_cache_early    = m_context.GetTextureCache();
	const auto images_epoch_early     = texture_cache_early.ImagesEpoch();
	const bool own_early              = spec_state == nullptr;
	const bool early_targets_due      = !own_early || draw_state.emitted_epoch != images_epoch_early;
	const auto settled_epoch_early    = early_targets_due ? texture_cache_early.ColorClearEpoch() : 0u;
	bool       early_needs_meta_clear = false;
	if (early_targets_due) {
		for (const auto& target: draw_state.targets) {
			auto* image = texture_cache_early.m_slot_images.try_get(target.id);
			if (image == nullptr || image->serial != target.serial || !image->registered || image->depth_id ||
			    image->binding.needs_rebind)
				return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"), TableResult::Native;
			if (!image->SafeToDownload()) {
				if (!own_early || target.requested.IsDepth() ||
				    (image->IsCpuDirty() &&
				     !Libs::LibKernel::Memory::IsBackingOrZeroReadable(
				         target.requested.data.address, target.requested.data.size)))
					return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
					       TableResult::Native;
				early_needs_meta_clear = true;
			}
			if (target.metadata != 0 && target.requested.IsDepth() &&
			    texture_cache_early.IsMetaCleared(target.metadata, target.slice)) {
				const auto& rc = buffer.GetRegisters().GetRenderControl();
				if (!own_early || !draw_state.rendering.depth_stencil_attachment.has_depth ||
				    rc.depth_clear_enable || rc.stencil_clear_enable)
					return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
					       TableResult::Native;
				early_needs_meta_clear = true;
			}
			if (!target.requested.IsDepth() &&
			    (target.requested.metadata.kind == ImageMetadataKind::Dcc ||
			     target.requested.metadata.kind == ImageMetadataKind::Cmask) &&
			    !texture_cache_early.ColorClearSettled({target.requested, target.view, TextureCache::BindingType::RenderTarget},
			                                           target.clear_memo)) {
				if (!own_early || (!target.requested.metadata.range.Empty() &&
				                   !Libs::LibKernel::Memory::IsBackingOrZeroReadable(
				                       target.requested.metadata.range.address, target.requested.metadata.range.size)))
					return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
					       TableResult::Native;
				early_needs_meta_clear = true;
			}
		}
	}
	auto&       cache  = *m_native_xpr;
	const auto& sh     = buffer.GetShaders();
	auto&       active = variant.owner != nullptr ? *variant.owner : pair;
	const auto  stages = active.programs[1] != nullptr ? 2u : 1u;
	const std::array<std::span<const uint32_t>, 2> user_data {
	    std::span<const uint32_t>(sh.GetVs().gs_user_sgpr.value,
	                              std::min<uint32_t>(sh.GetVs().gs_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)),
	    std::span<const uint32_t>(sh.GetPs().ps_user_sgpr.value,
	                              std::min<uint32_t>(sh.GetPs().ps_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX))};
	if (index_base != 0) {
		const auto* held = &table.indices[(index_base * 0x9e3779b97f4a7c15ull) >> 51u];
		__builtin_prefetch(held);
		__builtin_prefetch(reinterpret_cast<const char*>(held + 1) - 1);
	}
	std::optional<LiveCensus::Scope> phase;
	phase.emplace(LiveCensus::DrawPhase, 0x7ab1e, 1);
	const auto* scout = Scout::Running() && spec_state == nullptr && active.scout_version != 0
	                        ? TableScoutTicket(active, user_data, stages, m_context, static_cast<const Scout::Ticket*>(m_table_ticket))
	                        : nullptr;
	if (spec_state != nullptr && std::ranges::any_of(active.programs, [](const auto* program) {
		    return program != nullptr && !program->info.indexed_buffer_reads.empty();
	    })) {
		return Spec::Refuse("table: indexed buffer reads"), TableResult::Native;
	}
	if (scout != nullptr) {
		TableScoutApply(table, active, *scout, stages);
	} else {
		const bool evaluated = TableEvaluate(active, user_data);
		if (evaluated) TableGather(active, user_data);
		if (!evaluated)
			return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: evaluation"), TableResult::Native;
	}
	phase.reset();
	phase.emplace(LiveCensus::DrawPhase, 0x7ab1e, 2);
	auto* set = TableSet(buffer, active, &variant, &draw_state);
	if (spec_state != nullptr && set != nullptr)
		spec_state->NoteSet(reinterpret_cast<uint64_t>(static_cast<VkDescriptorSet>(set->set)));
	if (set == nullptr) return LiveCounters::Add(LiveCounters::TableNoSet), Spec::Refuse("table: no set"), TableResult::Native;

	phase.reset();
	phase.emplace(LiveCensus::DrawPhase, 0x7ab1e, 3);
	auto& buffer_cache = m_context.GetBufferCache();
	const bool     vertex_arguments = direct != nullptr && direct->indirect;
	const uint64_t stride = vertex_arguments ? sizeof(vk::DrawIndirectCommand) : sizeof(vk::DrawIndexedIndirectCommand);
	std::array<std::pair<uint64_t, uint64_t>, 4> region_epochs;
	region_epochs.fill({UINT64_MAX, 0});
	const auto cpu_epoch = [&](uint64_t address, uint64_t size) {
		const auto region = address / TRACKER_REGION_SIZE;
		if (region != (address + size - 1) / TRACKER_REGION_SIZE) return buffer_cache.CpuModificationEpoch(address, size);
		auto& known = region_epochs[region & 3u];
		if (known.first != region) known = {region, buffer_cache.CpuModificationEpoch(address, size)};
		return known.second;
	};
	const auto mirror_cpu_epoch = [&](uint64_t address, uint64_t size) {
		if (address / TRACKER_REGION_SIZE == (address + size - 1) / TRACKER_REGION_SIZE) {
			return buffer_cache.RangeWrittenModificationEpoch(address, size);
		}
		return cpu_epoch(address, size);
	};
	const uint64_t cur_global_cpu = RegionManager::GlobalCpuModificationEpoch();
	++table.region_clean_seq;
	const auto region_still_clean = [&](uint64_t address, uint64_t size, uint64_t held_global) -> bool {
		if (held_global == 0u) return false;
		const uint64_t region = address / TRACKER_REGION_SIZE;
		if (region != (address + size - 1) / TRACKER_REGION_SIZE) return false;
		auto& rc = table.region_clean[region & 255u];
		if (rc.region != region) {
			const auto mod = buffer_cache.CpuModificationEpoch(address, 1u);
			rc = {region, mod, cur_global_cpu, table.region_clean_seq};
			return false;
		}
		if (rc.checked_seq != table.region_clean_seq) {
			const auto mod = buffer_cache.CpuModificationEpoch(address, 1u);
			if (mod != rc.mod_epoch || mod == 0u) {
				rc.mod_epoch = mod;
				rc.last_changed_global = cur_global_cpu;
			}
			rc.checked_seq = table.region_clean_seq;
		}
		return rc.mod_epoch != 0u && rc.last_changed_global < held_global;
	};
	const auto obtain = [&](TableXpr::HeldBuffer& held, uint64_t address, uint64_t size,
	                        auto&& prepare, bool allow_stream_in_pass = false) -> std::pair<Buffer*, uint64_t> {
		const auto*    spec    = spec_state;
		const uint64_t cur_reg = buffer_cache.RegistrationEpoch();
		bool           reg_ok  = held.registration == cur_reg;
		if (!reg_ok && held.buffer != nullptr && address >= held.begin && address + size <= held.end) {
			reg_ok = buffer_cache.RangeRegistrationUnchanged(held.begin, held.end - held.begin, held.registration);
			if (reg_ok && spec == nullptr) {
				held.registration = cur_reg;
			}
		}
		if (held.buffer != nullptr && address >= held.begin && address + size <= held.end &&
		    reg_ok && held.cpu_epoch != 0 &&
		    ((spec == nullptr &&
		      (held.global_cpu_epoch == cur_global_cpu ||
		       region_still_clean(held.begin, held.end - held.begin, held.global_cpu_epoch))) ||
		     (spec == nullptr ? mirror_cpu_epoch(held.begin, held.end - held.begin)
		                      : cpu_epoch(held.begin, held.end - held.begin)) == held.cpu_epoch) &&
		    (spec == nullptr || !spec->JournalIntersects(address, size))) {
			if (spec == nullptr) held.global_cpu_epoch = cur_global_cpu;
			if (spec != nullptr) spec_state->NoteBufferRange(address, size);
			return {held.buffer, held.buffer->Offset(address)};
		}
		held = {};
		if (spec == nullptr && Role() == 0 && buffer.IsRendering()) {
			if (auto* const synced = table.FindPassSynced(address, size, m_context.PassSyncEpoch(),
			                                              buffer_cache.RegistrationEpoch(),
			                                              buffer_cache.GpuWriteGeneration(), m_context.MappingEpoch(),
			                                              buffer_cache.MirrorBuffer());
			    synced != nullptr) {
				return {synced, synced->Offset(address)};
			}
			if (allow_stream_in_pass && size > 0 && size <= uint64_t {64} * 1024u &&
			    buffer_cache.IsRegionCpuModified(address, size) &&
			    !buffer_cache.IsRegionGpuModified(address, size)) {
				if (const auto streamed = buffer_cache.StreamReadRange(address, size); streamed.first != nullptr) {
					return streamed;
				}
			}
		}
		LiveCensus::Scope miss(LiveCensus::DrawPhase, 0x7ab1e, &held == &table.args ? 10 : 11);
		prepare();
		const auto registration_before = buffer_cache.RegistrationEpoch();
		const auto result = buffer_cache.ObtainRange(address, size, false);
		region_epochs.fill({UINT64_MAX, 0});
		++table.region_clean_seq;
		if (buffer_cache.InMirror(result.first)) {
			if (spec == nullptr && Role() == 0 && size > uint64_t {64} * 1024u) {
				table.pending_pass_synced.push_back({address, address + size, result.first});
			}
			const auto region = address & ~(TRACKER_REGION_SIZE - 1);
			auto [begin, end] = buffer_cache.OwnedRun(address, size, region, region + TRACKER_REGION_SIZE);
			if (address + size <= end) {
				const bool modified = buffer_cache.IsRegionCpuModified(begin, end - begin);
				if (modified) {
					begin = address;
					end   = address + size;
				}
				const auto epoch = spec == nullptr ? mirror_cpu_epoch(begin, end - begin)
				                                   : buffer_cache.CpuModificationEpoch(begin, end - begin);
				if (epoch != 0 && (!modified || !buffer_cache.IsRegionCpuDirty(begin, end - begin)))
					held = {begin,
					        end,
					        epoch,
					        spec_state != nullptr ? registration_before : buffer_cache.RegistrationEpoch(),
					        spec == nullptr ? cur_global_cpu : 0u,
					        result.first};
			}
		}
		return result;
	};
	std::array<vk::DeviceAddress, 2> blocks {};
	vk::PipelineStageFlags           write_stages {};
	std::optional<BufferCache::ScopedUploadBatch> upload_batch;
	if (spec_state == nullptr) {
		upload_batch.emplace(buffer_cache);
	}
	TablePrepareBda(active, user_data);
	auto&          scheduler       = m_context.GetCommandScheduler();
	auto&          dynamic         = scheduler.GetDynamicState();
	const uint64_t start_tick      = scheduler.CurrentTick();
	const uint64_t start_gen       = dynamic.Generation();
	const auto     command_changed = [&]() noexcept {
		return scheduler.CurrentTick() != start_tick || dynamic.Generation() != start_gen;
	};
	const auto registration = buffer_cache.RegistrationEpoch();
	if (!TableBlocks(active, user_data, blocks, &write_stages))
		return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: blocks"), TableResult::Native;
	phase.reset();
	phase.emplace(LiveCensus::DrawPhase, 0x7ab1e, 9);
	std::array<std::pair<Buffer*, uint64_t>, 64> arguments;
	std::array<uint32_t, 64>                     group_sizes;
	uint32_t                                     groups = 0;
	for (size_t first = 0; first < commands.size();) {
		size_t count = 1;
		while (first + count < commands.size() && commands[first + count] == commands[first] + count * stride) ++count;
		const auto arg_bytes = count * stride;
		const bool stream_args =
		    !m_context.GetOcclusionQueries().MayPrepareRead(commands[first], arg_bytes);
		const auto [owner, offset] = obtain(table.args, commands[first], arg_bytes, [] {}, stream_args);
		if (owner == nullptr) return Spec::Refuse("table: arguments buffer"), TableResult::Native;
		arguments[groups]   = {owner, offset};
		group_sizes[groups] = static_cast<uint32_t>(count);
		++groups;
		first += count;
	}
	auto&      emit       = cache.emit;
	const bool indexed    = direct == nullptr || direct->indexed;
	const bool same_index = !indexed || (emit.generation == dynamic.Generation() &&
	                                     emit.index_base == index_base && emit.index_bytes == index_bytes &&
	                                     emit.index_type == index_type);
	std::pair<Buffer*, uint64_t> indices {};
	if (!same_index) {
		indices = obtain(
		    table.indices[(index_base * 0x9e3779b97f4a7c15ull) >> 51u], index_base, index_bytes,
		    [&] {
			    if (index_bytes <= BufferCache::CACHING_PAGESIZE &&
			        buffer_cache.IsRegionCpuModified(index_base, index_bytes) &&
			        !buffer_cache.IsRegionGpuModified(index_base, index_bytes))
				    buffer_cache.EnsureRangeContents(index_base, index_bytes);
		    },
		    true);
		if (indices.first == nullptr) return Spec::Refuse("table: index buffer"), TableResult::Native;
	}
	upload_batch.reset();
	if (command_changed())
		return LiveCounters::Add(LiveCounters::TableDrawNative),
		       Spec::Refuse(scheduler.CurrentTick() != start_tick ? "table: tick flushed"
		                                                          : "table: command state invalidated"),
		       TableResult::Native;
	if (buffer_cache.RegistrationEpoch() != registration)
		return LiveCounters::Add(LiveCounters::TableRegistered), Spec::Refuse("table: buffers registered"), TableResult::Native;
	if (spec_state != nullptr && spec_state->refused != nullptr) return TableResult::Native;
	phase.reset();
	phase.emplace(LiveCensus::DrawPhase, 0x7ab1e, 4);
	if (buffer.IsInvalid()) return Spec::Refuse("table: buffer"), TableResult::Native;
	auto&      texture_cache = m_context.GetTextureCache();
	struct TableTargetGuard {
		TextureCache&           cache;
		std::array<ImageId, 16> ids {};
		uint32_t                count = 0;
		~TableTargetGuard() {
			for (uint32_t i = 0; i < count; ++i) {
				if (auto* image = cache.m_slot_images.try_get(ids[i]); image != nullptr) {
					if (image->heap_refs.load(std::memory_order_relaxed) != 0u) {
						image->binding.is_target = false;
					} else {
						image->binding.is_target.ClearQuietly();
					}
				}
			}
		}
	} target_guard {texture_cache};
	if (variant.pipeline != nullptr && variant.pipeline->uses_image_heap) {
		for (const auto& target: draw_state.targets) {
			auto* image = texture_cache.m_slot_images.try_get(target.id);
			if (image != nullptr && image->serial == target.serial && !image->binding.is_target &&
			    target_guard.count < target_guard.ids.size()) {
				image->binding.is_target               = true;
				target_guard.ids[target_guard.count++] = target.id;
			}
		}
		m_context.GetImageHeap().Rebind(*this);
		if (command_changed())
			return LiveCounters::Add(LiveCounters::TableDrawNative),
			       Spec::Refuse(scheduler.CurrentTick() != start_tick ? "table: tick flushed (rebind)"
			                                                          : "table: command state invalidated (rebind)"),
			       TableResult::Native;
	}
	const bool same_command  = emit.generation == dynamic.Generation();
	const auto images_epoch  = texture_cache.ImagesEpoch();
	const bool own           = spec_state == nullptr;
	const bool read_after_write = set->read_after_write;
	const bool in_place      = same_command && emit.state == &draw_state && table.last_set == set &&
	                      table.images_epoch == images_epoch && own && !read_after_write;
	const NativeXprDrawState::Target* htile_clear_target = nullptr;
	if (!in_place) {
		const bool due_targets = !own || draw_state.emitted_epoch != images_epoch;
		if (due_targets) {
			if (early_targets_due && !early_needs_meta_clear && images_epoch == images_epoch_early &&
			    texture_cache.ColorClearEpoch() == settled_epoch_early) {
				for (const auto& target: draw_state.targets) {
					auto& image = texture_cache.GetImage(target.id);
					AppendImageTransit(image, target.layout, target.access, target.range, buffer.Handle());
				}
			} else if (!own) {
				if (!NativeXprEmitTargets(draw_state, buffer.Handle(), false)) {
					FlushImageTransits(buffer.Handle());
					return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
					       TableResult::Native;
				}
			} else {
				for (const auto& target: draw_state.targets) {
					auto* image = texture_cache.m_slot_images.try_get(target.id);
					if (image == nullptr || image->serial != target.serial || !image->registered || image->depth_id ||
					    image->binding.needs_rebind)
						return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
						       TableResult::Native;
					if (target.requested.IsDepth()) {
						if (!image->SafeToDownload())
							return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
							       TableResult::Native;
						if (target.metadata != 0 && texture_cache.IsMetaCleared(target.metadata, target.slice)) {
							const auto& rc = buffer.GetRegisters().GetRenderControl();
							if (!draw_state.rendering.depth_stencil_attachment.has_depth || rc.depth_clear_enable ||
							    rc.stencil_clear_enable || htile_clear_target != nullptr)
								return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: targets"),
								       TableResult::Native;
							htile_clear_target = &target;
						}
					} else {
						TextureCache::ImageDesc color_desc {target.requested, target.view,
						                                    TextureCache::BindingType::RenderTarget};
						const auto meta_readable = [&] {
							return (color_desc.info.metadata.kind != ImageMetadataKind::Dcc &&
							        color_desc.info.metadata.kind != ImageMetadataKind::Cmask) ||
							       color_desc.info.metadata.range.Empty() ||
							       Libs::LibKernel::Memory::IsBackingOrZeroReadable(
							           color_desc.info.metadata.range.address, color_desc.info.metadata.range.size);
						};
						if (!image->SafeToDownload()) {
							if (image->IsCpuDirty() &&
							    !Libs::LibKernel::Memory::IsBackingOrZeroReadable(
							        color_desc.info.data.address, color_desc.info.data.size))
								return LiveCounters::Add(LiveCounters::TableDrawNative),
								       Spec::Refuse("table: targets"), TableResult::Native;
							(void)texture_cache.FindRenderTarget(target.id, color_desc);
							image = texture_cache.m_slot_images.try_get(target.id);
							if (image == nullptr || image->serial != target.serial || !image->registered ||
							    image->depth_id || image->binding.needs_rebind || !image->SafeToDownload())
								return LiveCounters::Add(LiveCounters::TableDrawNative),
								       Spec::Refuse("table: targets"), TableResult::Native;
						}
						if ((target.requested.metadata.kind == ImageMetadataKind::Dcc ||
						     target.requested.metadata.kind == ImageMetadataKind::Cmask) &&
						    !texture_cache.ColorClearSettled(color_desc, target.clear_memo)) {
							if (!meta_readable())
								return LiveCounters::Add(LiveCounters::TableDrawNative),
								       Spec::Refuse("table: targets"), TableResult::Native;
							const auto found     = texture_cache.FindImage(color_desc);
							auto*      refreshed = texture_cache.m_slot_images.try_get(target.id);
							if (found != target.id || refreshed == nullptr || refreshed->serial != target.serial ||
							    !refreshed->registered || refreshed->depth_id || refreshed->binding.needs_rebind ||
							    !refreshed->SafeToDownload() ||
							    !texture_cache.ColorClearSettled(
							        {target.requested, target.view, TextureCache::BindingType::RenderTarget},
							        target.clear_memo))
								return LiveCounters::Add(LiveCounters::TableDrawNative),
								       Spec::Refuse("table: targets"), TableResult::Native;
						}
					}
				}
				if (command_changed())
					return LiveCounters::Add(LiveCounters::TableDrawNative),
					       Spec::Refuse(scheduler.CurrentTick() != start_tick ? "table: tick flushed (targets)"
					                                                          : "table: command state invalidated (targets)"),
					       TableResult::Native;
				for (const auto& target: draw_state.targets) {
					auto& image = texture_cache.GetImage(target.id);
					AppendImageTransit(image, target.layout, target.access, target.range, buffer.Handle());
				}
			}
		}
		const auto post_images_epoch = texture_cache.ImagesEpoch();
		const bool due_transit = !own || set->transit_epoch != post_images_epoch || set->transit_state != &draw_state ||
		                         read_after_write;
		if (due_transit) {
			if (!TableTransit(*set, buffer.Handle(), &draw_state, false)) {
				FlushImageTransits(buffer.Handle());
				return LiveCounters::Add(LiveCounters::TableDrawNative), Spec::Refuse("table: transit"), TableResult::Native;
			}
		}
		FlushImageTransits(buffer.Handle());
	}
	if (variant.colors != draw_state.rendering.num_color_attachments ||
	    variant.has_depth != draw_state.rendering.depth_stencil_attachment.has_depth ||
	    variant.has_stencil != draw_state.rendering.depth_stencil_attachment.has_stencil) {
		variant.pipeline = nullptr;
		static std::atomic<uint32_t> reports {0};
		if (reports.fetch_add(1, std::memory_order_relaxed) < 16)
			std::printf("Table: VS 0x%llx PS 0x%llx variant made for %u color attachments, its draw state has %u\n",
			            static_cast<unsigned long long>(pair.vs), static_cast<unsigned long long>(pair.ps), variant.colors,
			            draw_state.rendering.num_color_attachments);
		return Spec::Refuse("table: variant colors"), TableResult::Native;
	}
	if (write_stages && !buffer.HasPendingShaderWrites()) {
		buffer.EndRendering();
		ShaderWriteHazardBarrier(buffer.Handle(), write_stages);
	}
	if (variant.pipeline->uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, vk::PipelineBindPoint::eGraphics, variant.pipeline->pipeline_layout);
	}
	if (command_changed())
		return LiveCounters::Add(LiveCounters::TableDrawNative),
		       Spec::Refuse(scheduler.CurrentTick() != start_tick ? "table: tick flushed (commit)"
		                                                          : "table: command state invalidated (commit)"),
		       TableResult::Native;
	const auto vk_buffer = buffer.Handle();
	if (htile_clear_target != nullptr) {
		auto clear_view        = htile_clear_target->view;
		clear_view.layer_count = std::min(clear_view.layer_count, draw_state.rendering.num_layers);
		if (texture_cache.ConsumeHtileClear(htile_clear_target->id, clear_view)) {
			RenderState cleared                          = draw_state.rendering;
			const auto& hw                               = buffer.GetRegisters();
			cleared.depth_stencil_attachment.depth_clear = true;
			if (htile_clear_target->requested.metadata.stencil_compressed) {
				cleared.depth_stencil_attachment.stencil_clear = true;
			}
			cleared.depth_stencil_attachment.clear_value[0] = std::bit_cast<uint32_t>(hw.GetDepthClearValue());
			cleared.depth_stencil_attachment.clear_value[1] = hw.GetStencilClearValue();
			buffer.BeginRendering(cleared);
		} else {
			texture_cache.GetImage(htile_clear_target->id)
			    .Transit(htile_clear_target->layout, htile_clear_target->access, htile_clear_target->range, vk_buffer);
			buffer.BeginRendering(draw_state.rendering);
		}
	} else if (!in_place || !buffer.IsRendering()) {
		buffer.BeginRendering(draw_state.rendering);
	}
	if (!in_place && own) {
		draw_state.emitted_epoch = set->transit_epoch = texture_cache.ImagesEpoch();
		set->transit_state                            = &draw_state;
	}
	const bool query_bias = m_context.GetOcclusionQueries().Counting();
	const bool same_dynamic = same_command && emit.state == &draw_state && emit.query_bias == query_bias &&
	                          m_context_id != 0 && emit.context_id == m_context_id;
	if (!same_dynamic)
		NativeXprEmitDynamic(cache, buffer, vk_buffer, draw_state, same_command, query_bias);
	const auto& pipeline = *variant.pipeline;
	if (!same_command || emit.pipeline != &pipeline)
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.pipeline);
	if (!same_command || emit.pipeline != &pipeline || table.last_set != set) {
		vk_buffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline.pipeline_layout, 0, 1, &set->set, 0,
		                             nullptr);
		if (set->fragment_set) {
			vk_buffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline.pipeline_layout, FragmentDescriptorSet,
			                             1, &set->fragment_set, 0, nullptr);
		}
	}
	ShaderRecompiler::IR::PushData push_data;
	uint32_t                       push_dwords = 0;
	auto draw_words = variant.draw_words;
	if (direct == nullptr || direct->indirect) draw_words[ShaderDrawWords::Flags] |= ShaderDrawWords::Indirect;
	for (uint32_t st = 0; st < stages; ++st) {
		const auto& program  = *active.programs[st];
		const auto& bindings = program.bindings;
		if (!bindings.UsesPushData()) continue;
		push_dwords = std::max(push_dwords, bindings.push_data_start_dword + bindings.ShaderDataDwords());
		for (size_t i = 0; i < program.info.user_data_registers.size(); ++i) {
			const auto index = program.info.user_data_registers[i] - program.user_data_base;
			push_data.dwords[bindings.push_data_start_dword + i] = index < user_data[st].size() ? user_data[st][index] : 0;
		}
		if (program.stage == ShaderType::Pixel)
			for (size_t i = 0; i < table.lod_stats.size(); ++i)
				push_data.dwords[bindings.push_data_start_dword + bindings.MipStatsDword() + i] = table.lod_stats[i];
		push_data.dwords[bindings.push_data_start_dword + bindings.TableBlockDword()]     = static_cast<uint32_t>(blocks[st]);
		push_data.dwords[bindings.push_data_start_dword + bindings.TableBlockDword() + 1] = static_cast<uint32_t>(blocks[st] >> 32u);
		std::copy_n(draw_words.begin(), std::min(bindings.draw_word_count, ShaderDrawWords::Max),
		            push_data.dwords.begin() + bindings.push_data_start_dword + bindings.DrawWordDword());
	}
	if (push_dwords != 0)
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, push_dwords * sizeof(uint32_t),
		                        push_data.dwords.data());
	if (GpuBreadcrumbs::PerOperation()) {
		for (uint32_t st = 0; st < stages; ++st) GpuBreadcrumbs::NoteProgram(*active.tables[st]);
	}
	if (!same_index) vk_buffer.bindIndexBuffer(indices.first->Handle(), indices.second, index_type);
	if (direct != nullptr && !vertex_arguments) {
		const uint32_t vertex_offset = buffer.GetUserConfig().GetIndexOffset();
		if (indexed)
			vk_buffer.drawIndexed(direct->index_count, direct->instance_count, 0,
			                      static_cast<int32_t>(vertex_offset) + direct->base_vertex, 0);
		else
			vk_buffer.draw(direct->index_count, direct->instance_count,
			               vertex_offset + static_cast<uint32_t>(direct->base_vertex), 0);
	}
	for (uint32_t group = 0; group < groups; ++group) {
		if (vertex_arguments)
			vk_buffer.drawIndirect(arguments[group].first->Handle(), arguments[group].second, group_sizes[group],
			                       static_cast<uint32_t>(stride));
		else
			vk_buffer.drawIndexedIndirect(arguments[group].first->Handle(), arguments[group].second, group_sizes[group],
			                              static_cast<uint32_t>(stride));
	}
	if (write_stages) {
		if (own) {
			buffer.DeferShaderWriteBarrier(write_stages);
			m_shader_write_queue    = m_guest_queue;
			m_shader_write_deferred = true;
		} else {
			buffer.EndRendering();
			ShaderWriteBarrier(vk_buffer, write_stages);
		}
	}
	if (own && Role() == 0 && buffer.IsRendering() && !table.pending_pass_synced.empty()) {
		const uint64_t committed_pass_epoch    = m_context.PassSyncEpoch();
		const uint64_t committed_registration  = buffer_cache.RegistrationEpoch();
		const uint64_t committed_gpu_gen       = buffer_cache.GpuWriteGeneration();
		const uint64_t committed_mapping_epoch = m_context.MappingEpoch();
		for (const auto& entry: table.pending_pass_synced) {
			table.RecordPassSynced(entry.begin, entry.end, committed_pass_epoch, committed_registration,
			                       committed_gpu_gen, committed_mapping_epoch, entry.owner);
		}
		table.pending_pass_synced.clear();
	}
	emit.generation  = dynamic.Generation();
	emit.state       = &draw_state;
	emit.pipeline    = &pipeline;
	emit.query_bias  = query_bias;
	emit.context_id  = m_context_id;
	draw_state.Use(m_context.FrameNumber());
	if (indexed) {
		if (same_index || buffer_cache.InMirror(indices.first)) {
			emit.index_base  = index_base;
			emit.index_bytes = index_bytes;
			emit.index_type  = index_type;
		} else {
			emit.index_base  = 0;
			emit.index_bytes = 0;
		}
	}
	table.last_pair    = &pair;
	table.last_variant = static_cast<size_t>(&variant - pair.variants.data());
	table.last_state   = &draw_state;
	table.last_set     = set;
	table.last_indexed = indexed;
	table.images_epoch = texture_cache.ImagesEpoch();
	LiveCounters::Add(LiveCounters::TableDraws, std::max<size_t>(commands.size(), 1));
	return TableResult::Drawn;
}

void RenderExecutor::TableRuns(TablePair& pair) {
	using Kind  = ShaderRecompiler::IR::TablePlan::Operand::Kind;
	auto& table = *m_table_xpr;
	pair.uses_image_heap = false;
	pair.has_written_buffers = {};
	std::array<TableFlatStage, 2> flat_forms;
	for (uint32_t st = 0; st < 2; ++st) {
		pair.heap_profiles[st].clear();
		pair.heap_fixed_kinds[st].clear();
		pair.heap_samplers[st].clear();
		if (pair.programs[st] == nullptr) continue;
		const auto&           program = *pair.programs[st];
		const auto&           plan    = program.table_plan;
		for (size_t i = 0; i < plan.buffers.size(); ++i) {
			const auto& resource = program.info.buffers[i];
			if (resource.live && (resource.written || resource.atomic)) {
				pair.has_written_buffers[st] = true;
				break;
			}
		}
		if (!plan.heap_images.empty()) {
			pair.uses_image_heap = true;
			pair.heap_profiles[st].reserve(plan.heap_images.size());
			pair.heap_fixed_kinds[st].reserve(plan.heap_images.size());
			pair.heap_samplers[st].reserve(plan.heap_images.size());
			for (const auto& heap: plan.heap_images) {
				const auto& root = program.info.images[heap.image_index];
				pair.heap_profiles[st].push_back(
				    heap.table_array ? ShaderRecompiler::IR::ImageTableHeapProfile(root, root.skip_degamma) : root);
				auto& kinds = pair.heap_fixed_kinds[st].emplace_back();
				kinds.reserve(root.indirect_resources.size() > 1 ? root.indirect_resources.size() - 1 : 0);
				for (size_t k = 1; k < root.indirect_resources.size(); ++k) {
					const auto& child = program.info.images[root.indirect_resources[k]];
					kinds.push_back(1u + static_cast<uint32_t>(child.numeric_class) * 2u + (child.cube ? 1u : 0u));
				}
				auto& samplers = pair.heap_samplers[st].emplace_back();
				if (root.paired_view == ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
					for (const auto& sp: program.info.sampled_pairs) {
						if (sp.image == heap.image_index && sp.sampler < plan.samplers.size() &&
						    plan.samplers[sp.sampler].count != 0u &&
						    std::ranges::find(samplers, sp.sampler) == samplers.end()) {
							samplers.push_back(sp.sampler);
						}
					}
				}
			}
		}
		std::vector<uint32_t> levels(plan.slots.size(), 0);
		const auto            same = [](const ShaderRecompiler::IR::TablePlan::Operand& a,
		                     const ShaderRecompiler::IR::TablePlan::Operand& b) {
			return a.kind == b.kind && a.value == b.value;
		};
		pair.runs[st].clear();
		for (uint32_t first = 0; first < plan.slots.size();) {
			if (plan.cpu[first] == 0) {
				++first;
				continue;
			}
			const auto& slot  = plan.slots[first];
			uint32_t    count = 1;
			while (first + count < plan.slots.size() && plan.cpu[first + count] != 0 &&
			       same(plan.slots[first + count].low, slot.low) && same(plan.slots[first + count].high, slot.high) &&
			       same(plan.slots[first + count].offset, slot.offset) &&
			       plan.slots[first + count].bounded == slot.bounded && same(plan.slots[first + count].records, slot.records) &&
			       plan.slots[first + count].immediate == slot.immediate + static_cast<int32_t>(4 * count))
				++count;
			uint32_t level = 0;
			for (const auto* operand: {&slot.low, &slot.high, &slot.offset, &slot.records})
				if (operand->kind == Kind::Slot) level = std::max(level, levels[operand->value] + 1);
			std::fill_n(levels.begin() + first, count, level);
			pair.runs[st].push_back({slot, first, count, level});
			first += count;
		}
		std::ranges::stable_sort(pair.runs[st], {}, &TablePair::Run::level);
		table.addresses.resize(std::max(table.addresses.size(), pair.runs[st].size()));
		auto&       flat    = flat_forms[st];
		flat.constants.push_back(0);
		const auto flat_of = [&](const ShaderRecompiler::IR::TablePlan::Operand& operand) -> TableFlatStage::Operand {
			if (operand.kind == Kind::Slot) return {operand.value, 1};
			if (operand.kind == Kind::Eval) return {operand.value, 3};
			if (TableCodeOperand(operand)) {
				flat.constants.push_back(TableCodeWord(operand, st == 0 ? pair.vs : pair.ps));
				return {static_cast<uint32_t>(flat.constants.size() - 1), 2};
			}
			if (operand.kind == Kind::UserData) {
				const auto index = operand.value - program.user_data_base;
				if (index >= 64) return {0, 2};
				flat.user_words = std::max(flat.user_words, index + 1);
				return {index, 0};
			}
			flat.constants.push_back(operand.value);
			return {static_cast<uint32_t>(flat.constants.size() - 1), 2};
		};
		const auto& runs = pair.runs[st];
		for (size_t i = 0; i < runs.size(); ++i) {
			const auto& run = runs[i];
			flat.runs.push_back({{flat_of(run.read.low), flat_of(run.read.high), flat_of(run.read.offset)},
			                     run.read.immediate, run.first, run.count, flat_of(run.read.records), run.read.bounded});
			if (i + 1 == runs.size() || runs[i + 1].level != run.level) flat.level_ends.push_back(static_cast<uint32_t>(i + 1));
		}
		for (const auto& op: plan.eval_ops) {
			flat.eval_ops.push_back({op.opcode,
			                         {flat_of(op.a), flat_of(op.b), flat_of(op.c), flat_of(op.d)},
			                         op.immediate,
			                         op.bounded});
		}
		for (const auto& descriptor: plan.images) {
			flat.image_counts.push_back(descriptor.count);
			for (uint32_t w = 0; w < descriptor.count; ++w) flat.image_words.push_back(flat_of(descriptor.words[w]));
		}
		for (const auto& descriptor: plan.samplers)
			for (uint32_t w = 0; w < descriptor.count; ++w) flat.image_words.push_back(flat_of(descriptor.words[w]));
		for (const auto& words: plan.buffers)
			for (const auto& word: words) flat.buffer_words.push_back(flat_of(word));
		for (size_t h = 0; h < plan.heap_images.size(); ++h) {
			const auto& heap = plan.heap_images[h];
			for (uint32_t w = 0; w < heap.table_word_count; ++w)
				flat.heap_words.push_back(flat_of(heap.table_words[w]));
			const auto& root = program.info.images[heap.image_index];
			if (root.paired_view == ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
				for (const uint32_t sampler_index: pair.heap_samplers[st][h])
					flat.heap_words.push_back(flat_of(plan.samplers[sampler_index].words[0]));
			}
		}
	}
	TablePack(pair, flat_forms);
}

void RenderExecutor::TablePack(TablePair& pair, const std::array<TableFlatStage, 2>& flat_forms) {
	using Pair = TablePair;
	pair.packed       = {};
	pair.packed_block = nullptr;
	pair.packed_at    = nullptr;
	pair.packed_bytes = 0;
	const auto operand = [](const TableFlatStage::Operand& from, bool& fits) -> uint16_t {
		if (from.base > 3 || from.index >= 0x4000u) fits = false;
		return static_cast<uint16_t>(from.base << 14u | (from.index & 0x3fffu));
	};
	const auto align = [](size_t at, size_t to) { return (at + to - 1) / to * to; };
	std::array<std::array<size_t, 8>, 2> offsets {};
	size_t                               bytes = 0;
	std::array<bool, 2>                  fits {};
	for (uint32_t st = 0; st < 2; ++st) {
		if (pair.programs[st] == nullptr) continue;
		const auto& flat = flat_forms[st];
		fits[st] = flat.runs.size() < 0x10000 && flat.image_words.size() < 0x10000 && flat.eval_ops.size() < 0x4000 &&
		           flat.heap_words.size() < 0x10000;
		for (const auto end: flat.level_ends) fits[st] = fits[st] && end < 0x10000;
		for (const auto count: flat.image_counts) fits[st] = fits[st] && count < 0x100;
		for (const auto& run: flat.runs) fits[st] = fits[st] && run.first < 0x10000 && run.count < 0x10000;
		if (!fits[st]) continue;
		bytes          = align(bytes, 64);
		offsets[st][0] = bytes;
		bytes += flat.runs.size() * sizeof(Pair::PackedRun);
		offsets[st][1] = bytes;
		bytes += flat.constants.size() * sizeof(uint32_t);
		offsets[st][6] = bytes;
		bytes += flat.eval_ops.size() * sizeof(Pair::PackedEvalOp);
		offsets[st][2] = bytes;
		bytes += flat.level_ends.size() * sizeof(uint16_t);
		offsets[st][3] = bytes;
		bytes += flat.image_words.size() * sizeof(uint16_t);
		offsets[st][4] = bytes;
		bytes += flat.buffer_words.size() * sizeof(uint16_t);
		offsets[st][7] = bytes;
		bytes += flat.heap_words.size() * sizeof(uint16_t);
		offsets[st][5] = bytes;
		bytes += flat.image_counts.size();
	}
	if (bytes == 0) return;
	pair.packed_block = std::make_unique<std::byte[]>(bytes + 64);
	auto* base        = reinterpret_cast<std::byte*>(align(reinterpret_cast<uintptr_t>(pair.packed_block.get()), 64));
	pair.packed_at    = base;
	pair.packed_bytes = static_cast<uint32_t>(bytes);
	for (uint32_t st = 0; st < 2; ++st) {
		if (!fits[st]) continue;
		const auto& flat    = flat_forms[st];
		auto&       packed  = pair.packed[st];
		bool        operand_fits = true;
		auto*       runs    = reinterpret_cast<Pair::PackedRun*>(base + offsets[st][0]);
		for (size_t i = 0; i < flat.runs.size(); ++i) {
			const auto& run = flat.runs[i];
			runs[i]         = {.address   = {operand(run.address[0], operand_fits), operand(run.address[1], operand_fits),
			                                 operand(run.address[2], operand_fits)},
			                   .records   = run.bounded ? operand(run.records, operand_fits) : Pair::PackedRun::NotBounded,
			                   .immediate = run.immediate,
			                   .first     = static_cast<uint16_t>(run.first),
			                   .count     = static_cast<uint16_t>(run.count)};
			if (run.bounded && runs[i].records == Pair::PackedRun::NotBounded) operand_fits = false;
		}
		auto* constants = reinterpret_cast<uint32_t*>(base + offsets[st][1]);
		std::copy(flat.constants.begin(), flat.constants.end(), constants);
		auto* eval_ops = reinterpret_cast<Pair::PackedEvalOp*>(base + offsets[st][6]);
		for (size_t i = 0; i < flat.eval_ops.size(); ++i) {
			const auto& op = flat.eval_ops[i];
			eval_ops[i]    = {.args      = {operand(op.args[0], operand_fits), operand(op.args[1], operand_fits),
			                                operand(op.args[2], operand_fits), operand(op.args[3], operand_fits)},
			                  .immediate = op.immediate,
			                  .opcode    = static_cast<uint8_t>(op.opcode),
			                  .bounded   = op.bounded ? uint8_t {1} : uint8_t {0}};
		}
		auto* level_ends = reinterpret_cast<uint16_t*>(base + offsets[st][2]);
		for (size_t i = 0; i < flat.level_ends.size(); ++i) level_ends[i] = static_cast<uint16_t>(flat.level_ends[i]);
		auto* image_words = reinterpret_cast<uint16_t*>(base + offsets[st][3]);
		for (size_t i = 0; i < flat.image_words.size(); ++i) image_words[i] = operand(flat.image_words[i], operand_fits);
		auto* buffer_words = reinterpret_cast<uint16_t*>(base + offsets[st][4]);
		for (size_t i = 0; i < flat.buffer_words.size(); ++i) buffer_words[i] = operand(flat.buffer_words[i], operand_fits);
		auto* heap_words = reinterpret_cast<uint16_t*>(base + offsets[st][7]);
		for (size_t i = 0; i < flat.heap_words.size(); ++i) heap_words[i] = operand(flat.heap_words[i], operand_fits);
		auto* image_counts = reinterpret_cast<uint8_t*>(base + offsets[st][5]);
		for (size_t i = 0; i < flat.image_counts.size(); ++i) image_counts[i] = static_cast<uint8_t>(flat.image_counts[i]);
		packed = {.runs         = {runs, flat.runs.size()},
		          .eval_ops     = {eval_ops, flat.eval_ops.size()},
		          .level_ends   = {level_ends, flat.level_ends.size()},
		          .image_words  = {image_words, flat.image_words.size()},
		          .buffer_words = {buffer_words, flat.buffer_words.size()},
		          .heap_words   = {heap_words, flat.heap_words.size()},
		          .image_counts = {image_counts, flat.image_counts.size()},
		          .constants    = {constants, flat.constants.size()},
		          .user_words   = flat.user_words,
		          .valid        = operand_fits};
	}
}

namespace {
const char* TableIntern(std::string_view text) {
	static std::mutex                               mutex;
	static std::unordered_map<std::string, uint8_t> texts;
	std::lock_guard                                 lock(mutex);
	return texts.try_emplace(std::string(text), uint8_t {0}).first->first.c_str();
}
}

void RenderExecutor::TableStore(CommandBuffer& buffer, const DrawRenderState& state, vk::PrimitiveTopology topology,
                                bool primitive_restart_enable, const RenderState& rendering,
                                const DynamicState& dynamic_state, const char* unstorable) {
	auto& table = OwnTable();
	const TableCount::UseBatch count_scope {&table.count_batch};
	auto* pair  = std::exchange(table.store, nullptr);
	if (pair == nullptr) return;
	Spec::Refuse("store: called");
	const auto& sh = buffer.GetShaders();
	if (sh.GetVs().es_regs.data_addr != pair->vs || sh.GetPs().ps_regs.data_addr != pair->ps)
		return Spec::Refuse("store: other pair"), void();
	const auto refuse = [&](const char* reason, const char* cause) {
		static std::atomic<uint32_t> reports {0};
		if (reports.fetch_add(1, std::memory_order_relaxed) < 64)
			std::printf("Table: VS 0x%llx PS 0x%llx refused: %s\n", static_cast<unsigned long long>(pair->vs),
			            static_cast<unsigned long long>(pair->ps), reason);
		pair->refused = true;
		pair->refusal = cause;
		TableCount::Add(cause, TableCount::PairRefused);
		Spec::Refuse("store: pair refused");
	};
	if (unstorable != nullptr && std::string_view(unstorable) == "unstorable: not indexed") {
		const bool ancillary = state.ps_active && state.ps_input_info.ps_ancillary;
		if (ShaderRecompiler::IR::PushData::GraphicsDrawDwords(
		        false, state.ps_input_info.object_primitive_id, ancillary) != 0)
			return refuse("unstorable: draw data", "unstorable: draw data");
		if (state.vertex_info[0].buffers_num != 0)
			return refuse("unstorable: vertex buffers", "unstorable: vertex buffers");
		unstorable = nullptr;
	}
	if (unstorable != nullptr) return refuse(unstorable, unstorable);
	if (state.VertexStages().size() != 1 || state.vertex_info[0].stage.module == nullptr ||
	    state.vertex_info[0].logical_stage == ShaderType::Mesh || state.vertex_info[0].user_clip_planes != 0 ||
	    (state.ps_active && state.ps_input_info.stage.module == nullptr)) {
		const char* cause = state.VertexStages().size() != 1                      ? "stages: more than one vertex stage"
		                    : state.vertex_info[0].stage.module == nullptr           ? "stages: no vertex module"
		                    : state.vertex_info[0].logical_stage == ShaderType::Mesh ? "stages: mesh vertex stage"
		                    : state.vertex_info[0].user_clip_planes != 0             ? "stages: user clip planes"
		                                                                             : "stages: no pixel module";
		return refuse(cause, cause);
	}
	auto&       pipelines = m_context.GetPipelineCache();
	const auto& ctx       = buffer.GetRegisters();
	std::vector<uint32_t> key;
	BuildStageStaticKey(state.vertex_info[0], key);
	if (state.ps_active) {
		std::vector<uint32_t> pixel_key;
		BuildStageStaticKey(state.ps_input_info, pixel_key);
		key.insert(key.end(), pixel_key.begin(), pixel_key.end());
	}
	const auto static_key = XXH3_64bits_withSeed(
	    key.data(), key.size() * sizeof(uint32_t),
	    state.vertex_info[0].stage.module->info.shader_hash * 31u +
	        (state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0u));
	enum class CompileStatus { Ready, Pending, Refused };
	const auto compile_programs = [&](TablePair& target, bool is_primary, bool published) -> CompileStatus {
		const auto fail = [&](const char* reason, const char* cause) {
			if (is_primary) {
				refuse(reason, cause);
			} else if (published) {
				const auto write = CatalogWrite();
				target.refused   = true;
				target.refusal   = cause;
			} else {
				target.refused = true;
				target.refusal = cause;
			}
			return CompileStatus::Refused;
		};
		ShaderVertexInputInfo vertex_scratch {};
		ShaderPixelInputInfo  pixel_scratch {};
		const auto vertex_params = PrepareProgram(sh.GetVs(), ctx, buffer.GetUserConfig(), vertex_scratch);
		ShaderParams pixel_params;
		if (state.ps_active)
			pixel_params = PrepareProgram(sh.GetPs(), ctx.GetShaderRegisters(),
			                              TableDrawExportMapping(m_context.GetGraphics(), ctx, state.mrt_mask), pixel_scratch);
		const auto [vertex_plan, vertex_specialization] = pipelines.ProgramPlanOf(*state.vertex_info[0].stage.module);
		const auto [pixel_plan, pixel_specialization] =
		    state.ps_active ? pipelines.ProgramPlanOf(*state.ps_input_info.stage.module)
		                    : std::pair<const ShaderRecompiler::IR::ResourcePlan*,
		                                const ShaderRecompiler::IR::ResourceSpecialization*> {nullptr, nullptr};
		if (vertex_plan == nullptr || vertex_specialization == nullptr ||
		    (state.ps_active && (pixel_plan == nullptr || pixel_specialization == nullptr))) {
			char why[160];
			std::snprintf(why, sizeof(why), "no resource plan (VS plan %p id %llx, PS plan %p id %llx)",
			              static_cast<const void*>(vertex_plan),
			              static_cast<unsigned long long>(state.vertex_info[0].stage.module->id),
			              static_cast<const void*>(pixel_plan),
			              static_cast<unsigned long long>(state.ps_active ? state.ps_input_info.stage.module->id : 0));
			return fail(why, "no resource plan");
		}
		const auto has_snapshot = [](const ShaderStageRuntime& stage) {
			return stage.resources != nullptr && stage.module->specialization.buffers.size() == stage.resources->buffers.size();
		};
		if (!has_snapshot(state.vertex_info[0].stage) || (state.ps_active && !has_snapshot(state.ps_input_info.stage)))
			return fail("missing buffer descriptors", "no resource plan");
		const auto portable = [&](const ShaderStageRuntime& stage, const ShaderRecompiler::IR::ResourcePlan& plan,
		                          const ShaderParams& params, uint32_t mask) {
			using namespace ShaderRecompiler::IR;
			ResourceSpecialization result;
			const bool             generic =
			    stage.module->info.bindings.generic_graphics ||
			    std::ranges::any_of(stage.module->specialization.buffers, [](const ResourceSpecialization::Buffer& buffer) {
				    return (buffer.packed_stride & (RuntimeBufferAddressing | RuntimeBufferFormat)) != 0u;
			    });
			if (!generic || !pipelines.SpecializeTableResources(plan, params, stage, result)) {
				result = stage.module->specialization;
				for (size_t i = 0; i < result.buffers.size(); ++i) {
					auto& stride = result.buffers[i].packed_stride;
					if (!HasRuntimeStride(stride) || (stride & (1u << 14u)) != 0u ||
					    result.buffers[i].indirect_root != BufferResource::NoIndirectBuffer) continue;
					ShaderBufferResource descriptor;
					std::copy_n(stage.resources->buffers[i].dwords.begin(), 4, descriptor.fields);
					if (descriptor.Type() != 0) descriptor = {};
					stride = (stride & ~(BufferStrideMask | StructuredBufferBounds | ExactBufferBounds |
					                     BufferResource::IndexCheckBit)) |
					         RuntimeStrideData(descriptor);
					if (descriptor.ChecksIndex() && descriptor.GetSize() <= BufferResource::MaxIndexCheckedSize) {
						stride |= BufferResource::IndexCheckBit;
					}
				}
			}
			for (size_t i = 0; i < result.buffers.size() && i < plan.info.buffers.size(); ++i) {
				auto& buffer = result.buffers[i];
				if ((buffer.packed_stride & (1u << 14u)) == 0u &&
				    buffer.indirect_root == BufferResource::NoIndirectBuffer &&
				    plan.info.buffers[i].indirect_resources.empty()) {
					buffer.packed_stride &= ~(StructuredBufferBounds | BufferResource::IndexCheckBit);
				}
			}
			for (size_t i = 0; i < result.buffers.size() && i < 32; ++i) {
				if (((mask >> i) & 1u) == 0) continue;
				result.buffers[i].descriptor_format  = Prospero::BufferFormat::kInvalid;
				result.buffers[i].descriptor_swizzle = DstSel(4, 5, 6, 7);
			}
			return result;
		};
		const auto vertex_portable = portable(state.vertex_info[0].stage, *vertex_plan, vertex_params, target.portable[0]);
		const auto pixel_portable  = state.ps_active
		                                 ? portable(state.ps_input_info.stage, *pixel_plan, pixel_params, target.portable[1])
		                                 : ShaderRecompiler::IR::ResourceSpecialization {};
		using ShaderRecompiler::IR::PushData;
		auto pixel_cursor = PushData::GraphicsStageCursor(ShaderType::Pixel);
		auto vertex_cursor = PushData::GraphicsStageCursor(ShaderType::Vertex);
		PipelineCache::TableProgram pixel {};
		if (state.ps_active)
			pixel = pipelines.GetPixelProgramTable(pixel_params, state.ps_input_info, pixel_portable, pixel_cursor);
		auto vertex = pipelines.GetVertexProgramTable(vertex_params, state.vertex_info[0], vertex_portable, vertex_cursor);
		using Status = PipelineCache::TableStatus;
		if (vertex.status == Status::Refused || (state.ps_active && pixel.status == Status::Refused)) {
			const auto* why  = vertex.status == Status::Refused ? vertex.refusal : pixel.refusal;
			const auto  text = std::string(vertex.status == Status::Refused ? "program refused (vertex): "
			                                                                : "program refused (pixel): ") +
			                  (why != nullptr ? *why : std::string("table mode cannot serve it"));
			return fail(text.c_str(), TableIntern(text));
		}
		if (vertex.status == Status::Pending || (state.ps_active && pixel.status == Status::Pending)) {
			target.pending = true;
			pair->waiting  = vertex.status == Status::Pending ? vertex.waiting : pixel.waiting;
			Spec::Refuse("store: programs pending");
			return CompileStatus::Pending;
		}
		const uint32_t draw_dwords = PushData::GraphicsDrawDwords(
		    false, state.ps_active && state.ps_input_info.object_primitive_id,
		    state.ps_active && state.ps_input_info.ps_ancillary);
		const auto table_eligible = [](const ShaderModule* module) {
			return module != nullptr && module->info.table_mode && !module->info.has_address_writes &&
			       !module->info.info.uses_gds;
		};
		if (table_eligible(vertex.module) && (!state.ps_active || table_eligible(pixel.module)) &&
		    (!vertex.module->info.bindings.UsesPushData() ||
		     (state.ps_active && !pixel.module->info.bindings.UsesPushData()))) {
			const uint32_t vs_dwords = vertex.module->info.bindings.ShaderDataDwords();
			const uint32_t ps_dwords = state.ps_active ? pixel.module->info.bindings.ShaderDataDwords() : 0u;
			if (vs_dwords != 0u && (!state.ps_active || ps_dwords != 0u) &&
			    vs_dwords <= PushData::DwordCount - draw_dwords &&
			    ps_dwords <= PushData::DwordCount - draw_dwords - vs_dwords) {
				const uint32_t packed_ps_start = state.ps_active ? PushData::DwordCount - ps_dwords : PushData::DwordCount;
				bool           need_vs         = !vertex.module->info.bindings.UsesPushData();
				bool           need_ps         = state.ps_active && !pixel.module->info.bindings.UsesPushData();
				if (!need_vs && vertex.module->info.bindings.push_data_start_dword + vs_dwords <= packed_ps_start) {
					need_vs = false;
				} else if (!need_ps && state.ps_active &&
				           draw_dwords + vs_dwords <= pixel.module->info.bindings.push_data_start_dword) {
					need_ps = false;
				} else {
					need_vs = true;
					need_ps = state.ps_active;
				}
				if (need_ps) {
					auto packed_pixel_cursor = packed_ps_start;
					pixel = pipelines.GetPixelProgramTable(pixel_params, state.ps_input_info, pixel_portable, packed_pixel_cursor);
				}
				if (need_vs) {
					auto packed_vertex_cursor = draw_dwords;
					vertex = pipelines.GetVertexProgramTable(vertex_params, state.vertex_info[0], vertex_portable, packed_vertex_cursor);
				}
				if (vertex.status == Status::Refused || (state.ps_active && pixel.status == Status::Refused)) {
					const auto* why  = vertex.status == Status::Refused ? vertex.refusal : pixel.refusal;
					const auto  text = std::string(vertex.status == Status::Refused ? "program refused (vertex): "
					                                                                : "program refused (pixel): ") +
					                  (why != nullptr ? *why : std::string("table mode cannot serve it"));
					return fail(text.c_str(), TableIntern(text));
				}
				if (vertex.status == Status::Pending || (state.ps_active && pixel.status == Status::Pending)) {
					target.pending = true;
					pair->waiting  = vertex.status == Status::Pending ? vertex.waiting : pixel.waiting;
					Spec::Refuse("store: programs pending");
					return CompileStatus::Pending;
				}
			}
		}
		const auto serves = [](const ShaderModule* module) {
			return module != nullptr && module->info.table_mode && module->info.bindings.UsesPushData() &&
			       !module->info.has_address_writes && !module->info.info.uses_gds;
		};
		const auto push_fits = [&](const ShaderModule* vs_mod, const ShaderModule* ps_mod) {
			const auto&    vb       = vs_mod->info.bindings;
			const uint32_t vs_start = vb.push_data_start_dword;
			const uint32_t vs_end   = vs_start + vb.ShaderDataDwords();
			if (vs_start < draw_dwords || vs_end > PushData::DwordCount) return false;
			if (!state.ps_active) return true;
			const auto&    pb       = ps_mod->info.bindings;
			const uint32_t ps_start = pb.push_data_start_dword;
			const uint32_t ps_end   = ps_start + pb.ShaderDataDwords();
			if (ps_start < draw_dwords || ps_end > PushData::DwordCount) return false;
			return vs_end <= ps_start || ps_end <= vs_start;
		};
		if (!serves(vertex.module) || (state.ps_active && !serves(pixel.module)) ||
		    !push_fits(vertex.module, state.ps_active ? pixel.module : nullptr)) {
			const auto* module = !serves(vertex.module) ? vertex.module
			                     : (state.ps_active && !serves(pixel.module)) ? pixel.module
			                                                                  : nullptr;
			const char* cause  = module == nullptr && serves(vertex.module) && (!state.ps_active || serves(pixel.module))
			                         ? "program cannot draw: no push data"
			                     : module == nullptr                       ? "program cannot draw: no module"
			                     : !module->info.table_mode              ? "program cannot draw: not in table mode"
			                     : !module->info.bindings.UsesPushData() ? "program cannot draw: no push data"
			                     : module->info.has_address_writes       ? "program cannot draw: writes by address"
			                                                             : "program cannot draw: GDS";
			return fail("a program table mode cannot draw", cause);
		}
		const auto commit = [&] {
			target.pending     = false;
			Spec::Refuse("store: programs set");
			target.tables      = {vertex.module, state.ps_active ? pixel.module : nullptr};
			target.programs    = {&vertex.module->info, state.ps_active ? &pixel.module->info : nullptr};
			target.plans       = {vertex_plan, pixel_plan};
			target.static_key  = static_key;
			target.has_pixel   = state.ps_active;
			target.code_hashes = {ShaderHashAt(target.vs), state.ps_active ? ShaderHashAt(target.ps) : 0};
			TableRuns(target);
			if (is_primary) TableScoutPublish(target);
		};
		if (!is_primary && published) {
			const auto write = CatalogWrite();
			commit();
		} else {
			commit();
		}
		return CompileStatus::Ready;
	};
	if (pair->programs[0] == nullptr && compile_programs(*pair, true, true) != CompileStatus::Ready) return;
	auto variant = std::ranges::find(pair->variants, table.store_state, &TableVariant::state);
	if (variant == pair->variants.end()) variant = pair->variants.insert(variant, {.state = table.store_state});
	TablePair* target = pair;
	if (static_key != pair->static_key || state.ps_active != pair->has_pixel) {
		auto found = std::ranges::find_if(pair->static_siblings, [&](const auto& sibling) {
			return sibling->static_key == static_key && sibling->has_pixel == state.ps_active;
		});
		if (found == pair->static_siblings.end()) {
			if (pair->static_siblings.size() >= 16) {
				variant->refused = true;
				Spec::Refuse("store: variant refused (static key)");
				return;
			}
			auto fresh            = std::make_unique<TablePair>();
			fresh->vs             = pair->vs;
			fresh->ps             = pair->ps;
			fresh->start_instance = pair->start_instance;
			fresh->static_key     = static_key;
			fresh->has_pixel      = state.ps_active;
			fresh->generation     = pair->generation;
			const auto status     = compile_programs(*fresh, false, false);
			if (status == CompileStatus::Pending) return;
			{
				const auto write = CatalogWrite();
				pair->static_siblings.push_back(std::move(fresh));
				target = pair->static_siblings.back().get();
			}
			if (status == CompileStatus::Refused) {
				variant->refused = true;
				Spec::Refuse("store: variant refused (static key)");
				return;
			}
		} else {
			target = found->get();
			if (target->refused) {
				variant->refused = true;
				Spec::Refuse("store: variant refused (static key)");
				return;
			}
			if (target->programs[0] == nullptr) {
				const auto status = compile_programs(*target, false, true);
				if (status == CompileStatus::Refused) {
					variant->refused = true;
					Spec::Refuse("store: variant refused (static key)");
					return;
				}
				if (status == CompileStatus::Pending) return;
			}
		}
		variant->owner = target;
	} else {
		variant->owner = nullptr;
	}
	DrawRenderState table_state = state;
	table_state.vertex_info[0].stage = {.module = target->tables[0], .resources = &g_table_no_resources};
	if (state.ps_active) table_state.ps_input_info.stage = {.module = target->tables[1], .resources = &g_table_no_resources};
	const auto* pipeline = pipelines.GetGraphicsPipeline(buffer, table_state, *m_draw_targets, true, true);
	if (pipeline != nullptr && (!pipeline->native_bindings || pipeline->uses_push_descriptors)) {
		variant->refused = true;
		Spec::Refuse("store: variant refused (bindings)");
		return;
	}
	Spec::Refuse(pipeline != nullptr ? "store: pipeline ready" : "store: pipeline null (async)");
	if (pipeline == nullptr) pair->waiting = pipelines.PipelineWaiting();
	variant->pipeline       = pipeline;
	variant->colors         = rendering.num_color_attachments;
	variant->has_depth      = rendering.depth_stencil_attachment.has_depth;
	variant->has_stencil    = rendering.depth_stencil_attachment.has_stencil;
	variant->draw_words =
	    ShaderDrawWords::Of(state.ps_active ? &state.ps_input_info : nullptr, &state.vertex_info[0]);
	variant->draw_words[ShaderDrawWords::Flags] &= ~ShaderDrawWords::Indirect;
	NativeXprCaptureState(state, rendering, table.store_state, dynamic_state);
}

namespace {
void TableLoadSwitches() {
	static const bool loaded = [] {
		const auto load = [](const char* name, volatile std::atomic_uint32_t& value) {
			if (const char* text = std::getenv(name); text != nullptr && text[0] != 0)
				value.store(static_cast<uint32_t>(std::strtoul(text, nullptr, 0)), std::memory_order_relaxed);
		};
		load("KYTY_TABLE_XPR", kyty_local_table_xpr_mode);
		load("KYTY_TABLE_MEMO_VERIFY", kyty_local_table_memo_verify);
		return true;
	}();
	(void)loaded;
}
}

uint32_t TableXprMode() {
	TableLoadSwitches();
	return kyty_local_table_xpr_mode.load(std::memory_order_relaxed);
}

namespace {
struct TableTime {
	std::atomic<uint64_t> nanoseconds {0}, samples {0};
};
enum TableTimeKind : uint32_t { TableTimeDrawn, TableTimeRefused, TableTimeNormal, TableTimeKinds };
std::array<TableTime, TableTimeKinds> g_table_times {};
std::atomic<uint64_t>                 g_table_line {0};
std::atomic<uint64_t>                 g_table_line_frame {0};

using TableCount::TableNow;
using TableCount::TableSampleStart;

uint64_t TableNoteTime(TableTimeKind kind, uint64_t started) noexcept {
	if (started == 0) return 0;
	const auto now = TableNow();
	g_table_times[kind].nanoseconds.fetch_add(now - started, std::memory_order_relaxed);
	g_table_times[kind].samples.fetch_add(1, std::memory_order_relaxed);
	return now;
}

using TableCounts = std::vector<std::pair<std::string_view, uint64_t>>;

TableCounts TableTake(TableCount::Kind kind) {
	TableCounts counts;
	for (auto& slot: TableCount::g_slots[kind]) {
		const char* what = slot.what.load(std::memory_order_acquire);
		if (what == nullptr) continue;
		if (const auto count = slot.count.exchange(0, std::memory_order_relaxed); count != 0) counts.emplace_back(what, count);
	}
	std::ranges::sort(counts);
	TableCounts merged;
	for (const auto& [what, count]: counts) {
		if (!merged.empty() && merged.back().first == what) {
			merged.back().second += count;
		} else {
			merged.emplace_back(what, count);
		}
	}
	return merged;
}

uint64_t TableCountOf(const TableCounts& counts, std::string_view what) {
	const auto at = std::ranges::lower_bound(counts, what, {}, &TableCounts::value_type::first);
	return at != counts.end() && at->first == what ? at->second : 0;
}

std::string TableListOf(TableCounts counts) {
	std::ranges::sort(counts, [](const auto& a, const auto& b) { return a.second > b.second; });
	std::string text;
	for (const auto& [what, count]: counts) text += fmt::format("{}{} = {}", text.empty() ? "" : "; ", what, count);
	return text.empty() ? std::string("none") : text;
}

double TableMicroseconds(TableTimeKind kind) {
	auto&      time    = g_table_times[kind];
	const auto samples = time.samples.exchange(0, std::memory_order_relaxed);
	const auto ns      = time.nanoseconds.exchange(0, std::memory_order_relaxed);
	return samples != 0 ? static_cast<double>(ns) / static_cast<double>(samples) / 1000.0 : 0.0;
}

void TableReportIfDue(uint64_t frame, uint64_t now) {
	auto last = g_table_line.load(std::memory_order_relaxed);
	if (last == 0) {
		if (g_table_line.compare_exchange_strong(last, now, std::memory_order_relaxed))
			g_table_line_frame.store(frame, std::memory_order_relaxed);
		return;
	}
	if (now < last || now - last < 10'000'000'000ull ||
	    !g_table_line.compare_exchange_strong(last, now, std::memory_order_relaxed))
		return;
	const auto frames = frame - g_table_line_frame.exchange(frame, std::memory_order_relaxed);
	TableCount::FlushCurrent();
	const auto events = TableTake(TableCount::Event);
	const auto pairs  = TableTake(TableCount::PairRefused);
	const auto draws  = TableTake(TableCount::DrawRefused);
	const auto at     = [&](std::string_view what) { return TableCountOf(events, what); };
	const auto normal = at("normal: non-indexed") + at("normal: direct") + at("normal: indirect count in memory") +
	                    at("normal: indirect over 64") + at("normal: indirect");
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-table] summary of the last {:.1f} s, {} frames: draws: normal path {} (non-indexed {}, direct {}, indirect "
	    "count in memory {}, indirect over 64 {}, other indirect {}), table tried {} (clean {}), drawn by the table {} "
	    "(continued {}, tried {}, draws served {}), sent to learn {}, deferred {}, refused {}; refused before the table: "
	    "off {}, stages {}, refused pair {}, direct shape {}, no indices {}, not a plain triangle list {}; pairs learnt {}, "
	    "pairs refused {}; us per call: table drawn {:.2f}, table refused {:.2f}, normal path {:.2f}\n",
	    static_cast<double>(now - last) / 1e9, frames, normal, at("normal: non-indexed"), at("normal: direct"),
	    at("normal: indirect count in memory"), at("normal: indirect over 64"), at("normal: indirect"),
	    at("xpr: draw runs tried"), at("xpr: clean draws"), at("xpr: drawn by continue") + at("xpr: drawn by try"),
	    at("xpr: drawn by continue"), at("xpr: drawn by try"), at("xpr: draws served"), at("xpr: sent to learn"),
	    at("xpr: deferred"), at("xpr: refused by the table"), at("xpr: off or invalid"),
	    at("xpr: stages (no ES program)") + at("xpr: stages (tessellation)") + at("xpr: stages (LS or HS registers left set)"),
	    at("xpr: refused pair") + at("table: pair refused"),
	    at("xpr: direct shape (indirect address)") + at("xpr: direct shape (offset source)") +
	        at("xpr: direct shape (no indices)") + at("xpr: direct shape (empty)") +
	        at("xpr: direct shape (first instance)") + at("xpr: direct shape (8-bit indices)"),
	    at("xpr: no indices"), at("xpr: not a plain triangle list"), at("store: programs set"), at("store: pair refused"),
	    TableMicroseconds(TableTimeDrawn), TableMicroseconds(TableTimeRefused), TableMicroseconds(TableTimeNormal)));
	Log::WriteToConsoleAndLog(fmt::format("[kyty-table] draws of refused pairs, by cause: {}\n", TableListOf(draws)));
	Log::WriteToConsoleAndLog(fmt::format("[kyty-table] pairs refused, by cause: {}\n", TableListOf(pairs)));
	Log::WriteToConsoleAndLog(fmt::format("[kyty-table] table events: {}\n", TableListOf(events)));
}
}

void RenderExecutor::TableNoteNormalDraw(const DrawIndirectArgs& indirect, bool indexed, uint64_t started) noexcept {
	const TableCount::UseBatch count_scope {m_table_xpr ? &m_table_xpr->count_batch : nullptr};
	const auto now = TableNoteTime(TableTimeNormal, started);
	Spec::Refuse(!indexed                         ? "normal: non-indexed"
	             : indirect.address == 0          ? "normal: direct"
	             : indirect.count_address != 0    ? "normal: indirect count in memory"
	             : indirect.count > 64            ? "normal: indirect over 64"
	                                              : "normal: indirect");
	if (now != 0) TableReportIfDue(m_context.FrameNumber(), now);
}

namespace {
constexpr uint64_t TableConfidenceMax         = 32;
constexpr uint64_t TableConfidenceThreshold   = 8;
constexpr uint64_t TableConfidenceMissPenalty = 6;

uint64_t TableLikelyTag(const HW::Shader& shaders) noexcept {
	return ((shaders.GetVs().es_regs.data_addr * 0x9e3779b97f4a7c15ull) ^ (shaders.GetPs().ps_regs.data_addr * 0xc2b2ae3d27d4eb4full)) | 1ull;
}
}

uint32_t RenderExecutor::TableHint(const HW::Shader& shaders) const noexcept {
	if (TableXprMode() == 0) return 0;
	const auto tag  = TableLikelyTag(shaders);
	const auto slot = (tag >> 40u) & (m_table_drawn.size() - 1);
	if (m_table_drawn[slot].load(std::memory_order_acquire) != tag) return 0;
	return m_table_mixed_until[slot].load(std::memory_order_relaxed) >= TableConfidenceThreshold ? 1u : 3u;
}

bool RenderExecutor::TableLikely(const HW::Shader& shaders) const noexcept {
	if (TableXprMode() == 0) return false;
	const auto tag  = TableLikelyTag(shaders);
	const auto slot = (tag >> 40u) & (m_table_drawn.size() - 1);
	return m_table_drawn[slot].load(std::memory_order_acquire) == tag &&
	       m_table_mixed_until[slot].load(std::memory_order_relaxed) >= TableConfidenceThreshold;
}

bool TablePlainTrianglePrimitive(Prospero::PrimitiveType type) noexcept {
	return type == Prospero::PrimitiveType::kTriList || type == Prospero::PrimitiveType::kTriStrip;
}

bool TablePrimitiveResetAllowsPlain(Prospero::PrimitiveType type, uint32_t control) noexcept {
	return (control & 0x1u) == 0 || type == Prospero::PrimitiveType::kTriList;
}

bool RenderExecutor::TableXprTry(CommandBuffer& buffer, uint64_t args_addr, uint32_t count, uint32_t stride,
                                 uint64_t index_base, uint64_t index_bytes, vk::IndexType index_type,
                                 const DrawIndexArgs* direct, bool clean, const ShaderIndirectOffsets& offsets,
                                 const uint32_t* run_offsets) {
	const TableCount::UseBatch count_scope {m_table_xpr ? &m_table_xpr->count_batch : nullptr};
	bool drawn = false;
	struct DrawnHint {
		std::atomic<uint64_t>& slot;
		std::atomic<uint64_t>& mixed;
		const uint64_t         tag;
		const bool&            drawn;
		~DrawnHint() {
			const bool was = slot.load(std::memory_order_relaxed) == tag;
			if (was) {
				const auto score = mixed.load(std::memory_order_relaxed);
				if (drawn) {
					if (score < TableConfidenceMax) mixed.store(score + 1u, std::memory_order_relaxed);
				} else {
					mixed.store(score > TableConfidenceMissPenalty ? score - TableConfidenceMissPenalty : 0u,
					            std::memory_order_relaxed);
				}
			} else if (drawn) {
				mixed.store(TableConfidenceThreshold, std::memory_order_relaxed);
				slot.store(tag, std::memory_order_release);
			}
		}
	};
	const auto      likely_tag  = TableLikelyTag(buffer.GetShaders());
	const auto      likely_slot = (likely_tag >> 40u) & (m_table_drawn.size() - 1);
	const DrawnHint hint {m_table_drawn[likely_slot], m_table_mixed_until[likely_slot], likely_tag, drawn};
	struct Timed {
		const uint64_t started;
		const bool&    drawn;
		const uint64_t frame;
		~Timed() {
			if (const auto now = TableNoteTime(drawn ? TableTimeDrawn : TableTimeRefused, started); now != 0)
				TableReportIfDue(frame, now);
		}
	} const timed {TableSampleStart(), drawn, m_context.FrameNumber()};
	struct DrewDraws {
		std::atomic<bool>& flag;
		const bool&        drawn;
		~DrewDraws() {
			if (drawn && !flag.load(std::memory_order_relaxed)) flag.store(true, std::memory_order_relaxed);
		}
	} const drew_draws {m_table_drew_draws, drawn};
	if (m_table_store) Spec::Refuse("store: lost (the draw never reached TableStore)");
	m_table_store = false;
	g_table_offsets_key = direct != nullptr || (offsets.vertex == ShaderIndirectOffsets::None &&
	                                            offsets.instance == ShaderIndirectOffsets::None)
	                          ? -1
	                          : static_cast<int32_t>(uint32_t {offsets.instance} << 8u | offsets.vertex);
	const auto mode = TableXprMode();
	if (mode == 0 || buffer.IsInvalid()) return Spec::Refuse("xpr: off or invalid"), false;
	const auto& try_vs = buffer.GetShaders().GetVs();
	if (try_vs.es_regs.data_addr == 0 ||
	    buffer.GetUserConfig().GetPrimType() == Prospero::PrimitiveType::kPatch)
		return Spec::Refuse(try_vs.es_regs.data_addr == 0 ? "xpr: stages (no ES program)"
		                                                  : "xpr: stages (tessellation)"),
		       false;
	const auto refused_tag =
	    (likely_tag ^ (uint64_t {static_cast<uint32_t>(g_table_offsets_key)} * 0xff51afd7ed558ccdull)) | 1ull;
	const auto refused_slot       = (refused_tag >> 40u) & (m_table_refused.size() - 1);
	const auto refused_generation = ShaderMapGeneration();
	if (m_table_refused[refused_slot] == refused_tag && m_table_refused_generation[refused_slot] == refused_generation) {
		TableCount::Add(m_table_refused_why[refused_slot], TableCount::DrawRefused);
		return Spec::Refuse("xpr: refused pair"), false;
	}
	NativeXprDirectDraw direct_draw;
	if (direct != nullptr) {
		const bool direct_indexed = direct->index_addr != nullptr;
		if (direct->indirect.address != 0 || direct->offset_source != DrawOffsetSource::DrawState ||
		    direct->index_count == 0 || direct->instance_count == 0 || direct->first_instance != 0 ||
		    (direct_indexed && direct->index_type_and_size > 1))
			return Spec::Refuse(direct->indirect.address != 0                         ? "xpr: direct shape (indirect address)"
			                    : direct->offset_source != DrawOffsetSource::DrawState ? "xpr: direct shape (offset source)"
			                    : direct->index_count == 0 || direct->instance_count == 0 ? "xpr: direct shape (empty)"
			                    : direct->first_instance != 0                           ? "xpr: direct shape (first instance)"
			                                                                            : "xpr: direct shape (8-bit indices)"),
			       false;
		if (direct_indexed) {
			index_base  = reinterpret_cast<uint64_t>(direct->index_addr);
			index_bytes = uint64_t {direct->index_count} * (direct->index_type_and_size == 0 ? 2u : 4u);
			index_type  = direct->index_type_and_size == 0 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
		} else {
			index_base  = 0;
			index_bytes = 0;
		}
		direct_draw = {.index_address  = index_base,
		               .index_count    = direct->index_count,
		               .instance_count = direct->instance_count,
		               .base_vertex    = direct->base_vertex,
		               .indexed        = direct_indexed,
		               .indirect       = false};
	}
	if ((direct == nullptr || direct_draw.indexed) && (index_base == 0 || index_bytes == 0))
		return Spec::Refuse("xpr: no indices"), false;
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	(void)NativeXprState();
	NativeXprCollect();
	std::array<uint64_t, 64> run;
	if (direct == nullptr) {
		count = std::min<uint32_t>(std::max<uint32_t>(count, 1u), 64u);
		for (uint32_t i = 0; i < count; ++i)
			run[i] = run_offsets != nullptr ? args_addr - run_offsets[0] + run_offsets[5 * i] : args_addr + uint64_t {i} * stride;
	}
	const std::span<const uint64_t> commands = direct == nullptr ? std::span<const uint64_t> {run.data(), count}
	                                                              : std::span<const uint64_t> {};
	const auto* direct_ptr = direct == nullptr ? nullptr : &direct_draw;
	TableResult result     = TableResult::Native;
	Spec::Refuse("xpr: draw runs tried");
	if (clean) Spec::Refuse("xpr: clean draws");
	bool continued = false;
	if (mode >= 2 && clean && TableContinue(buffer, commands, index_base, index_bytes, index_type, direct_ptr)) {
		result    = TableResult::Drawn;
		continued = true;
	} else {
		const auto& ucfg = buffer.GetUserConfig();
		const auto& ctx  = buffer.GetRegisters();
		bool        depth_control_refused = false;
		if (direct != nullptr && !direct_draw.indexed) {
			const auto& rc = ctx.GetRenderControl();
			const auto& z  = ctx.GetDepthRenderTarget();
			const auto& ov = ctx.GetDepthRenderOverride();
			const bool  depth_stencil_copy =
			    ctx.GetColorControl().mode == 0 &&
			    ((ov.force_z_dirty && ov.force_z_valid && z.z_info.format != Prospero::DepthFormat::kInvalid &&
			      z.z_read_base_addr != 0 && z.z_write_base_addr != 0 && z.z_read_base_addr != z.z_write_base_addr) ||
			     (ov.force_stencil_dirty && ov.force_stencil_valid &&
			      z.stencil_info.format != Prospero::StencilFormat::kInvalid && z.stencil_read_base_addr != 0 &&
			      z.stencil_write_base_addr != 0 && z.stencil_read_base_addr != z.stencil_write_base_addr));
			depth_control_refused =
			    rc.copy_depth_to_color || rc.depth_clear_enable || rc.stencil_clear_enable || depth_stencil_copy;
		}
		if (TablePlainTrianglePrimitive(ucfg.GetPrimType()) && !ctx.HasObjectPrimitiveIdOutput() &&
		    ctx.GetColorControl().mode <= 1u &&
		    TablePrimitiveResetAllowsPlain(ucfg.GetPrimType(), ucfg.GetPrimitiveResetControl()) &&
		    !depth_control_refused) {
			m_native_xpr->state_key = NativeXprStateKeyOf(buffer, &m_state_key_cache, m_context_id, m_user_config_id);
			m_table_try_refused     = false;
			result = TableTry(buffer, commands, index_base, index_bytes, index_type, direct_ptr);
			if (result == TableResult::Native && std::exchange(m_table_try_refused, false)) {
				m_table_refused[refused_slot]            = refused_tag;
				m_table_refused_generation[refused_slot] = refused_generation;
				m_table_refused_why[refused_slot]        = std::exchange(m_table_try_refused_why, nullptr);
			}
		} else {
			Spec::Refuse("xpr: not a plain triangle list");
			Spec::Refuse(!TablePlainTrianglePrimitive(ucfg.GetPrimType()) ? "xpr: plain list (primitive type)"
			             : ctx.HasObjectPrimitiveIdOutput()                     ? "xpr: plain list (primitive id)"
			             : ctx.GetColorControl().mode > 1u                      ? "xpr: plain list (color control mode)"
			             : depth_control_refused                                ? "xpr: plain list (depth control)"
			                                                                    : "xpr: plain list (primitive reset)");
		}
	}
	switch (result) {
		case TableResult::Drawn:
			drawn = true;
			Spec::Refuse(continued ? "xpr: drawn by continue" : "xpr: drawn by try");
			TableCount::Add("xpr: draws served", TableCount::Event, std::max<size_t>(commands.size(), 1));
			return true;
		case TableResult::Store: m_table_store = true; Spec::Refuse("xpr: sent to learn"); break;
		case TableResult::Deferred: Spec::Refuse("xpr: deferred"); break;
		case TableResult::Native: Spec::Refuse("xpr: refused by the table"); break;
	}
	return false;
}
