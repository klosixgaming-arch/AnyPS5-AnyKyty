#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_THINEXECUTE_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_THINEXECUTE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Thin {

enum class Refusal : uint8_t {
	Unresolved,
	Specialized,
	PipelineWait,
	CpuBuffers,
	CpuSrt,
	MemorySync,
	GpuFlatLoads,
	VertexBuffers,
	IndexBuffer,
	CpuImages,
	ImageTables,
	ImageHeap,
	CpuSamplers,
	IndirectArgs,
	SharedMemory,
	Gds,
	RayTracing,
	WriteTargets,
	CpuConsumed,
	OrderedAppend,
	Checks,
	PushLayout,
	Instrumentation,
	Targets,
	MeshDraw,
	SpecializedBehind,
	Count,
};

inline constexpr size_t RefusalCount = static_cast<size_t>(Refusal::Count);
using RefusalMask                    = uint32_t;
static_assert(RefusalCount <= 32);

[[nodiscard]] constexpr RefusalMask Bit(Refusal refusal) {
	return RefusalMask {1} << static_cast<uint32_t>(refusal);
}

enum class Owner : uint8_t { A, B, C, D, E, Count };

[[nodiscard]] constexpr Owner RefusalOwner(Refusal refusal) {
	switch (refusal) {
		case Refusal::Specialized:
		case Refusal::SpecializedBehind:
		case Refusal::PipelineWait: return Owner::B;
		case Refusal::CpuBuffers:
		case Refusal::CpuSrt:
		case Refusal::MemorySync:
		case Refusal::GpuFlatLoads:
		case Refusal::VertexBuffers:
		case Refusal::IndexBuffer: return Owner::A;
		case Refusal::CpuImages:
		case Refusal::ImageTables:
		case Refusal::ImageHeap:
		case Refusal::CpuSamplers: return Owner::E;
		case Refusal::IndirectArgs: return Owner::D;
		default: return Owner::C;
	}
}

[[nodiscard]] constexpr uint32_t OwnerMask(RefusalMask refusals) {
	uint32_t owners = 0;
	for (uint32_t index = 0; index < RefusalCount; ++index) {
		if ((refusals >> index) & 1u) owners |= 1u << static_cast<uint32_t>(RefusalOwner(static_cast<Refusal>(index)));
	}
	return owners;
}

[[nodiscard]] std::string_view RefusalName(Refusal refusal);

enum class OperationKind : uint8_t { Direct, Indirect, Draw, IndirectDraw, Count };

struct DispatchKey {
	uint64_t                data_addr      = 0;
	uint64_t                map_generation = 0;
	std::array<uint32_t, 3> threads {};
	uint32_t                mode   = 0;
	uint32_t                words0 = 0;
	uint32_t                words1 = 0;
	uint32_t                words2 = 0;

	bool operator==(const DispatchKey& other) const = default;
};

[[nodiscard]] DispatchKey MakeDispatchKey(const HW::CsStageRegisters& regs, uint64_t map_generation, uint32_t mode,
                                          bool async_compute, OperationKind kind);

struct DispatchKeyHash {
	size_t operator()(const DispatchKey& key) const noexcept;
};

struct BoundDispatchKey {
	DispatchKey                                       dispatch;
	uint32_t                                          user_sgpr_count = 0;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> user_sgpr;

	bool operator==(const BoundDispatchKey& other) const noexcept {
		return dispatch == other.dispatch && user_sgpr_count == other.user_sgpr_count &&
		       (user_sgpr_count == 0u ||
		        std::memcmp(user_sgpr.data(), other.user_sgpr.data(),
		                    user_sgpr_count * sizeof(uint32_t)) == 0);
	}
};

[[nodiscard]] BoundDispatchKey MakeBoundDispatchKey(const DispatchKey& dispatch, std::span<const uint32_t> user_sgpr);

struct BoundDispatchKeyHash {
	size_t operator()(const BoundDispatchKey& key) const noexcept;
};

struct ResolvedDispatchKey {
	uint64_t resource_key = 0;
	uint32_t mode         = 0;
	uint32_t flags        = 0;

	bool operator==(const ResolvedDispatchKey& other) const = default;
};

[[nodiscard]] ResolvedDispatchKey MakeResolvedDispatchKey(uint64_t resource_key, uint32_t mode, bool async_compute,
                                                          bool indirect);

struct ResolvedDispatchKeyHash {
	size_t operator()(const ResolvedDispatchKey& key) const noexcept;
};

struct BoundDrawKey {
	uint64_t                                          map_generation           = 0;
	uint64_t                                          context_key              = 0;
	uint64_t                                          user_config_key          = 0;
	uint64_t                                          es_data_addr             = 0;
	uint64_t                                          gs_data_addr             = 0;
	uint64_t                                          gs_user_data_addr        = 0;
	uint64_t                                          ps_data_addr             = 0;
	uint32_t                                          gs_rsrc1                 = 0;
	uint32_t                                          gs_rsrc2                 = 0;
	uint32_t                                          ps_rsrc1                 = 0;
	uint32_t                                          ps_rsrc2                 = 0;
	uint32_t                                          flags                    = 0;
	ShaderIndirectOffsets                             indirect_offsets {};
	uint32_t                                          gs_user_sgpr_count       = 0;
	uint32_t                                          ps_user_sgpr_count       = 0;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> gs_user_sgpr;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> ps_user_sgpr;

	bool operator==(const BoundDrawKey& other) const noexcept {
		return map_generation == other.map_generation && context_key == other.context_key &&
		       user_config_key == other.user_config_key && es_data_addr == other.es_data_addr &&
		       gs_data_addr == other.gs_data_addr && gs_user_data_addr == other.gs_user_data_addr &&
		       ps_data_addr == other.ps_data_addr && gs_rsrc1 == other.gs_rsrc1 &&
		       gs_rsrc2 == other.gs_rsrc2 && ps_rsrc1 == other.ps_rsrc1 &&
		       ps_rsrc2 == other.ps_rsrc2 && flags == other.flags &&
		       indirect_offsets == other.indirect_offsets &&
		       gs_user_sgpr_count == other.gs_user_sgpr_count &&
		       ps_user_sgpr_count == other.ps_user_sgpr_count &&
		       (gs_user_sgpr_count == 0u ||
		        std::memcmp(gs_user_sgpr.data(), other.gs_user_sgpr.data(),
		                    gs_user_sgpr_count * sizeof(uint32_t)) == 0) &&
		       (ps_user_sgpr_count == 0u ||
		        std::memcmp(ps_user_sgpr.data(), other.ps_user_sgpr.data(),
		                    ps_user_sgpr_count * sizeof(uint32_t)) == 0);
	}
};

[[nodiscard]] BoundDrawKey MakeBoundDrawKey(const HW::Shader& shaders, uint64_t map_generation, uint64_t context_key,
                                            uint64_t user_config_key, uint32_t prim_type, bool indexed,
                                            uint32_t index_element_size, bool primitive_restart_enable,
                                            uint32_t offset_source, bool indirect = false,
                                            const ShaderIndirectOffsets& indirect_offsets = {});

struct BoundDrawKeyHash {
	size_t operator()(const BoundDrawKey& key) const noexcept;
};

struct ResolvedDrawKey {
	uint64_t              resource_key       = 0;
	uint64_t              context_key        = 0;
	uint64_t              user_config_key    = 0;
	uint64_t              vertex_layout_hash = 0;
	uint32_t              flags              = 0;
	ShaderIndirectOffsets indirect_offsets {};

	bool operator==(const ResolvedDrawKey& other) const = default;
};

[[nodiscard]] ResolvedDrawKey MakeResolvedDrawKey(uint64_t resource_key, uint64_t context_key,
                                                  uint64_t user_config_key, uint64_t vertex_layout_hash,
                                                  uint32_t prim_type, bool indexed, uint32_t index_element_size,
                                                  bool primitive_restart_enable, uint32_t offset_source,
                                                  bool has_ps, bool indirect = false,
                                                  const ShaderIndirectOffsets& indirect_offsets = {});

struct ResolvedDrawKeyHash {
	size_t operator()(const ResolvedDrawKey& key) const noexcept;
};

struct ProgramFacts {
	uint64_t descriptor_mask      = 0;
	bool     buffers              = false;
	bool     images               = false;
	bool     image_tables         = false;
	bool     image_heap           = false;
	bool     samplers             = false;
	bool     flattened_srt        = false;
	bool     specialization_reads = false;
	bool     descriptor_specialization = false;
	bool     gpu_flat_loads       = false;
	bool     uniform_fill         = false;
	bool     memory_access        = false;
	bool     memory_ready         = false;
	bool     indexed_buffer_reads = false;
	bool     gds                  = false;
	bool     ray_tracing          = false;
	bool     lds_storage          = false;
	bool     write_targets        = false;
	bool     ordered_append       = false;
	bool     pipeline_ready       = false;
	bool     push_layout          = false;
	bool     indirect_args_on_cpu = false;
	bool     consumed_on_cpu      = false;
	bool     checked              = false;
};

[[nodiscard]] bool SpecializedOnDescriptors(const ShaderRecompiler::IR::ResourceSpecialization& specialization);

[[nodiscard]] ProgramFacts DescribeProgram(const ShaderRecompiler::IR::CompiledShaderInfo&     program,
                                           const ShaderRecompiler::IR::ResourceSnapshot&      snapshot,
                                           const ShaderRecompiler::IR::ResourceSpecialization& specialization);

void NotePipeline(ProgramFacts& facts, bool pipeline, bool uses_image_heap);

[[nodiscard]] RefusalMask Classify(const ProgramFacts& facts);

[[nodiscard]] bool CanServeBoundDispatch(const ProgramFacts& facts);

[[nodiscard]] bool CanServeBoundDraw(const ProgramFacts& facts);

struct PushPlan {
	uint32_t                                                    start           = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t                                                    dwords          = 0;
	uint32_t                                                    dispatch_thread = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t                                                    count           = 0;
	uint64_t                                                    extent_address  = 0;
	std::array<uint8_t, ShaderRecompiler::IR::PushData::DwordCount> sgprs {};
};

[[nodiscard]] bool MakePushPlan(const ShaderRecompiler::IR::CompiledShaderInfo& program, uint32_t user_sgpr_count,
                                PushPlan& plan);

void PackPushData(const PushPlan& plan, std::span<const uint32_t> user_sgpr, const uint32_t (&dispatch_threads)[3],
                  ShaderRecompiler::IR::PushData& out);

[[nodiscard]] bool SamePushData(const PushPlan& plan, std::span<const uint32_t> shader_data,
                                const ShaderRecompiler::IR::PushData& packed);

struct BoundDrawStagePush {
	uint32_t              start                   = ShaderRecompiler::IR::PushData::NoStart;
	uint32_t              dispatch_thread         = ShaderRecompiler::IR::PushData::NoStart;
	bool                  uses_shader_data_buffer = false;
	uint32_t              clip_plane_dwords       = 0;
	uint32_t              clip_plane_dword        = 0;
	uint32_t              draw_word_count         = 0;
	uint32_t              draw_word_dword         = 0;
	std::vector<uint32_t> shader_data;
};

[[nodiscard]] bool MakeBoundDrawStagePush(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                          std::span<const uint32_t> shader_data, BoundDrawStagePush& out);

struct DispatchPlan {
	vk::Pipeline            pipeline    = nullptr;
	uint32_t*               last_use    = nullptr;
	vk::PipelineLayout      layout      = nullptr;
	vk::ShaderStageFlags    push_stages = {};
	PushPlan                push;
	bool                    thread_dimensions = false;
	bool                    writes            = false;
	union {
		uint64_t            shader_hash = 0;
		const ShaderModule* module;
	};
};

struct DispatchEntry {
	RefusalMask  refusals       = 0;
	bool         bound_eligible = false;
	bool         resolved_only  = false;
	uint64_t     learned        = 0;
	DispatchPlan plan;
};

class DispatchTable {
public:
	static constexpr size_t   MaxEntries     = 1u << 16u;
	static constexpr uint64_t RelearnFrames  = 64;

	DispatchTable()                                = default;
	DispatchTable(const DispatchTable&)            = delete;
	DispatchTable& operator=(const DispatchTable&) = delete;
	DispatchTable(DispatchTable&&)                 = delete;
	DispatchTable& operator=(DispatchTable&&)      = delete;

	[[nodiscard]] const DispatchEntry* Find(const DispatchKey& key, uint64_t frame) const;
	void                               Learn(const DispatchKey& key, const DispatchEntry& entry);
	void                               Clear() {
		m_mru_key   = nullptr;
		m_mru_entry = nullptr;
		m_entries.clear();
	}
	template <typename Predicate>
	void                               EraseIf(Predicate&& predicate) {
		m_mru_key   = nullptr;
		m_mru_entry = nullptr;
		std::erase_if(m_entries, predicate);
	}
	[[nodiscard]] size_t               Size() const { return m_entries.size(); }

private:
	std::unordered_map<DispatchKey, DispatchEntry, DispatchKeyHash> m_entries;
	mutable const DispatchKey*                                      m_mru_key   = nullptr;
	mutable const DispatchEntry*                                    m_mru_entry = nullptr;
};

struct Counters {
	struct Kind {
		uint64_t                           operations = 0;
		uint64_t                           served     = 0;
		std::array<uint64_t, RefusalCount> refused {};
		std::array<uint64_t, RefusalCount> first {};
		uint64_t                           without_c  = 0;
		uint64_t                           without_cd = 0;
		uint64_t                           thin_ns    = 0;
		uint64_t                           thin_timed = 0;
		uint64_t                           full_ns    = 0;
		uint64_t                           full_timed = 0;
	};
	std::array<Kind, static_cast<size_t>(OperationKind::Count)> kinds {};

	void NoteServed(OperationKind kind);
	void NoteRefused(OperationKind kind, RefusalMask refusals);
	void NoteTime(OperationKind kind, bool thin, uint64_t ns);
	[[nodiscard]] std::string Summary(double seconds, uint64_t frames) const;
};

inline constexpr uint32_t TimingPeriod = 64;

inline constexpr uint64_t HintConfidenceMax         = 32;
inline constexpr uint64_t HintConfidenceThreshold   = 8;
inline constexpr uint64_t HintConfidenceMissPenalty = 6;

[[nodiscard]] inline uint64_t DispatchHintTag(uint64_t data_addr, uint32_t mode, bool async_compute,
                                              bool indirect) noexcept {
	const uint64_t flags = uint64_t {mode} | (uint64_t {async_compute} << 32u) | (uint64_t {indirect} << 33u);
	return ((data_addr * 0x9e3779b97f4a7c15ull) ^ (flags * 0xc2b2ae3d27d4eb4full)) | 1ull;
}

[[nodiscard]] inline uint64_t DrawHintTag(uint64_t es_addr, uint64_t ps_addr) noexcept {
	return ((es_addr * 0x9e3779b97f4a7c15ull) ^ (ps_addr * 0xc2b2ae3d27d4eb4full)) | 1ull;
}

template <size_t Slots>
class HintTable {
public:
	static_assert((Slots & (Slots - 1)) == 0 && Slots != 0);

	[[nodiscard]] bool Likely(uint64_t tag) const noexcept {
		const auto slot = (tag >> 40u) & (Slots - 1);
		return m_tags[slot].load(std::memory_order_acquire) == tag &&
		       m_scores[slot].load(std::memory_order_relaxed) >= HintConfidenceThreshold;
	}

	void Note(uint64_t tag, bool hit) noexcept {
		const auto slot = (tag >> 40u) & (Slots - 1);
		if (m_tags[slot].load(std::memory_order_relaxed) == tag) {
			const auto score = m_scores[slot].load(std::memory_order_relaxed);
			if (hit) {
				if (score < HintConfidenceMax) {
					m_scores[slot].store(score + 1u, std::memory_order_relaxed);
				}
			} else {
				m_scores[slot].store(score > HintConfidenceMissPenalty ? score - HintConfidenceMissPenalty : 0u,
				                     std::memory_order_relaxed);
			}
		} else if (hit) {
			m_scores[slot].store(HintConfidenceThreshold, std::memory_order_relaxed);
			m_tags[slot].store(tag, std::memory_order_release);
		}
	}

private:
	std::array<std::atomic<uint64_t>, Slots> m_tags {};
	std::array<std::atomic<uint64_t>, Slots> m_scores {};
};

}

#endif
