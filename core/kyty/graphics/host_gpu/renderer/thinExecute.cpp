#include "graphics/host_gpu/renderer/thinExecute.h"

#include <algorithm>
#include <fmt/format.h>

namespace Libs::Graphics::Thin {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;
using PushData    = ShaderRecompiler::IR::PushData;

constexpr uint64_t KindBit(BindingKind kind) {
	return uint64_t {1} << static_cast<uint32_t>(kind);
}

constexpr uint64_t ImageKinds() {
	uint64_t mask = 0;
	for (uint32_t index = ShaderRecompiler::IR::FirstImageBinding; index < static_cast<uint32_t>(BindingKind::Samplers);
	     ++index) {
		mask |= uint64_t {1} << index;
	}
	return mask;
}

constexpr uint64_t NamedKinds() {
	uint64_t mask = ImageKinds() | KindBit(BindingKind::Buffers) | KindBit(BindingKind::UniformBuffers) |
	                KindBit(BindingKind::FlattenedSrt) | KindBit(BindingKind::Samplers) | KindBit(BindingKind::Gds) |
	                KindBit(BindingKind::SharedMemory) | KindBit(BindingKind::ShaderData) |
	                KindBit(BindingKind::MipStats) | KindBit(BindingKind::FaultBuffer);
#if defined(ANYPS5_KYTY)
	mask |= KindBit(BindingKind::PackedTargets);
#endif
	return mask;
}

constexpr uint64_t BoundDispatchKinds() {
	return ImageKinds() | KindBit(BindingKind::Buffers) | KindBit(BindingKind::UniformBuffers) |
	       KindBit(BindingKind::FlattenedSrt) | KindBit(BindingKind::Samplers) |
	       KindBit(BindingKind::ShaderData) | KindBit(BindingKind::MipStats) | KindBit(BindingKind::FaultBuffer);
}

constexpr uint64_t BoundDrawKinds() {
	return BoundDispatchKinds();
}

uint32_t PackGsRsrc1(const HW::GsShaderResource1& rsrc1) {
	return uint32_t {rsrc1.vgprs} | (uint32_t {rsrc1.priority} << 8u) | (uint32_t {rsrc1.float_mode} << 16u) |
	       (uint32_t {rsrc1.gs_vgpr_component_count} << 24u) | (uint32_t {rsrc1.dx10_clamp} << 27u) |
	       (uint32_t {rsrc1.debug_mode} << 28u) | (uint32_t {rsrc1.ieee_mode} << 29u) |
	       (uint32_t {rsrc1.cu_group_enable} << 30u) | (uint32_t {rsrc1.require_forward_progress} << 31u);
}

uint32_t PackGsRsrc2(const HW::GsShaderResource1& rsrc1, const HW::GsShaderResource2& rsrc2) {
	return uint32_t {rsrc2.user_sgpr} | (uint32_t {rsrc2.es_vgpr_component_count} << 8u) |
	       (uint32_t {rsrc2.lds_size} << 16u) | (uint32_t {rsrc2.shared_vgprs} << 24u) |
	       (uint32_t {rsrc2.scratch_en} << 28u) | (uint32_t {rsrc2.offchip_lds} << 29u) |
	       (uint32_t {rsrc1.threadgroup_configuration} << 30u) | (uint32_t {rsrc1.fp16_overflow} << 31u);
}

uint32_t PackPsRsrc1(const HW::PsShaderResource1& rsrc1) {
	return uint32_t {rsrc1.vgprs} | (uint32_t {rsrc1.priority} << 8u) | (uint32_t {rsrc1.float_mode} << 16u) |
	       (uint32_t {rsrc1.dx10_clamp} << 24u) | (uint32_t {rsrc1.debug_mode} << 25u) |
	       (uint32_t {rsrc1.ieee_mode} << 26u) | (uint32_t {rsrc1.cu_group_disable} << 27u) |
	       (uint32_t {rsrc1.require_forward_progress} << 28u) | (uint32_t {rsrc1.fp16_overflow} << 29u);
}

uint32_t PackPsRsrc2(const HW::PsShaderResource2& rsrc2) {
	return uint32_t {rsrc2.user_sgpr} | (uint32_t {rsrc2.extra_lds_size} << 8u) |
	       (uint32_t {rsrc2.raster_ordered_shading} << 16u) | (uint32_t {rsrc2.shared_vgprs} << 24u) |
	       (uint32_t {rsrc2.scratch_en} << 30u) | (uint32_t {rsrc2.wave_cnt_en} << 31u);
}

constexpr uint64_t Mix(uint64_t hash, uint64_t value) {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	hash ^= hash >> 31u;
	hash *= 0xbf58476d1ce4e5b9ull;
	return hash ^ (hash >> 29u);
}

constexpr std::array<std::string_view, RefusalCount> RefusalNames {
    "unresolved",     "specialized",   "pipeline wait",  "CPU buffers",   "CPU SRT",       "memory sync",
    "GPU flat loads", "vertex buffers", "index buffer",  "CPU images",    "image tables",  "image heap",
    "CPU samplers",   "indirect args", "shared memory",  "GDS",           "ray tracing",   "write targets",
    "CPU consumed",   "ordered append", "checks",        "push layout",   "instrumentation", "targets",
    "mesh draw",      "specialized behind A or E",
};

constexpr std::array<std::string_view, static_cast<size_t>(Owner::Count)> OwnerNames {"A", "B", "C", "D", "E"};

constexpr std::array<std::string_view, static_cast<size_t>(OperationKind::Count)> KindNames {
    "direct dispatches", "indirect dispatches", "draws", "indirect draws"};

}

std::string_view RefusalName(Refusal refusal) {
	const auto index = static_cast<size_t>(refusal);
	return index < RefusalNames.size() ? RefusalNames[index] : std::string_view {"?"};
}

DispatchKey MakeDispatchKey(const HW::CsStageRegisters& regs, uint64_t map_generation, uint32_t mode,
                            bool async_compute, OperationKind kind) {
	DispatchKey key;
	key.data_addr      = regs.data_addr;
	key.map_generation = map_generation;
	key.threads        = {regs.num_thread_x, regs.num_thread_y, regs.num_thread_z};
	key.mode           = mode;
	key.words0 = uint32_t {regs.vgprs} | (uint32_t {regs.priority} << 8u) | (uint32_t {regs.float_mode} << 16u) |
	             (uint32_t {regs.wave_size} << 24u);
	key.words1 = uint32_t {regs.user_sgpr} | (uint32_t {regs.tidig_comp_cnt} << 8u) | (uint32_t {regs.lds_size} << 16u);
	const bool flags[] = {regs.dx10_clamp,    regs.debug_mode,  regs.ieee_mode,
	                      regs.require_forward_progress,       regs.fp16_overflow,
	                      regs.threadgroup_configuration,      regs.scratch_en,
	                      regs.tgid_x_en,     regs.tgid_y_en,   regs.tgid_z_en,
	                      regs.tg_size_en,    async_compute};
	uint32_t packed = 0;
	for (uint32_t index = 0; index < std::size(flags); ++index) {
		packed |= uint32_t {flags[index]} << index;
	}
	key.words2 = uint32_t {regs.shared_vgprs} | (packed << 8u) | (static_cast<uint32_t>(kind) << 24u);
	return key;
}

size_t DispatchKeyHash::operator()(const DispatchKey& key) const noexcept {
	uint64_t hash = Mix(0, key.data_addr);
	hash          = Mix(hash, key.map_generation);
	hash          = Mix(hash, (uint64_t {key.threads[0]} << 32u) | key.threads[1]);
	hash          = Mix(hash, (uint64_t {key.threads[2]} << 32u) | key.mode);
	hash          = Mix(hash, (uint64_t {key.words0} << 32u) | key.words1);
	hash          = Mix(hash, key.words2);
	return static_cast<size_t>(hash);
}

BoundDispatchKey MakeBoundDispatchKey(const DispatchKey& dispatch, std::span<const uint32_t> user_sgpr) {
	BoundDispatchKey key;
	key.dispatch        = dispatch;
	key.user_sgpr_count = static_cast<uint32_t>(std::min(user_sgpr.size(), key.user_sgpr.size()));
	std::copy_n(user_sgpr.begin(), key.user_sgpr_count, key.user_sgpr.begin());
	return key;
}

size_t BoundDispatchKeyHash::operator()(const BoundDispatchKey& key) const noexcept {
	uint64_t hash = Mix(DispatchKeyHash {}(key.dispatch), key.user_sgpr_count);
	for (uint32_t i = 0; i + 1u < key.user_sgpr_count; i += 2u) {
		hash = Mix(hash, uint64_t {key.user_sgpr[i]} | (uint64_t {key.user_sgpr[i + 1u]} << 32u));
	}
	if ((key.user_sgpr_count & 1u) != 0u) {
		hash = Mix(hash, key.user_sgpr[key.user_sgpr_count - 1u]);
	}
	return static_cast<size_t>(hash);
}

ResolvedDispatchKey MakeResolvedDispatchKey(uint64_t resource_key, uint32_t mode, bool async_compute, bool indirect) {
	ResolvedDispatchKey key;
	key.resource_key = resource_key;
	key.mode         = mode;
	key.flags        = uint32_t {async_compute} | (uint32_t {indirect} << 1u);
	return key;
}

size_t ResolvedDispatchKeyHash::operator()(const ResolvedDispatchKey& key) const noexcept {
	uint64_t hash = Mix(0, key.resource_key);
	hash          = Mix(hash, uint64_t {key.mode} | (uint64_t {key.flags} << 32u));
	return static_cast<size_t>(hash);
}

BoundDrawKey MakeBoundDrawKey(const HW::Shader& shaders, uint64_t map_generation, uint64_t context_key,
                              uint64_t user_config_key, uint32_t prim_type, bool indexed,
                              uint32_t index_element_size, bool primitive_restart_enable,
                              uint32_t offset_source, bool indirect, const ShaderIndirectOffsets& indirect_offsets) {
	BoundDrawKey key;
	const auto&  vs        = shaders.GetVs();
	const auto&  ps        = shaders.GetPs();
	const bool   has_ps    = ps.ps_regs.data_addr != 0;
	key.map_generation     = map_generation;
	key.context_key        = context_key;
	key.user_config_key    = user_config_key;
	key.es_data_addr       = vs.es_regs.data_addr;
	key.gs_data_addr       = vs.gs_regs.data_addr;
	key.gs_user_data_addr  = vs.gs_regs.user_data_addr;
	key.ps_data_addr       = ps.ps_regs.data_addr;
	key.gs_rsrc1           = PackGsRsrc1(vs.gs_regs.rsrc1);
	key.gs_rsrc2           = PackGsRsrc2(vs.gs_regs.rsrc1, vs.gs_regs.rsrc2);
	key.ps_rsrc1           = has_ps ? PackPsRsrc1(ps.ps_regs.rsrc1) : 0u;
	key.ps_rsrc2           = has_ps ? PackPsRsrc2(ps.ps_regs.rsrc2) : 0u;
	key.flags              = uint32_t {indexed} | ((index_element_size & 0x7u) << 1u) |
	            (uint32_t {primitive_restart_enable} << 4u) |
	            ((offset_source & 0x1u) << 5u) | (uint32_t {has_ps} << 6u) |
	            ((prim_type & 0xffu) << 8u) | (uint32_t {indirect} << 16u);
	key.indirect_offsets   = indirect_offsets;
	key.gs_user_sgpr_count = std::min<uint32_t>(vs.gs_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX);
	std::copy_n(vs.gs_user_sgpr.value, key.gs_user_sgpr_count, key.gs_user_sgpr.begin());
	key.ps_user_sgpr_count =
	    has_ps ? std::min<uint32_t>(ps.ps_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX) : 0u;
	if (key.ps_user_sgpr_count != 0) {
		std::copy_n(ps.ps_user_sgpr.value, key.ps_user_sgpr_count, key.ps_user_sgpr.begin());
	}
	return key;
}

size_t BoundDrawKeyHash::operator()(const BoundDrawKey& key) const noexcept {
	uint64_t hash = Mix(0, key.map_generation);
	hash          = Mix(hash, key.context_key);
	hash          = Mix(hash, key.user_config_key);
	hash          = Mix(hash, key.es_data_addr);
	hash          = Mix(hash, key.gs_data_addr);
	hash          = Mix(hash, key.gs_user_data_addr);
	hash          = Mix(hash, key.ps_data_addr);
	hash          = Mix(hash, uint64_t {key.gs_rsrc1} | (uint64_t {key.gs_rsrc2} << 32u));
	hash          = Mix(hash, uint64_t {key.ps_rsrc1} | (uint64_t {key.ps_rsrc2} << 32u));
	hash          = Mix(hash, uint64_t {key.flags} |
	                          (uint64_t {key.indirect_offsets.vertex} << 32u) |
	                          (uint64_t {key.indirect_offsets.instance} << 40u));
	hash          = Mix(hash, uint64_t {key.gs_user_sgpr_count} | (uint64_t {key.ps_user_sgpr_count} << 32u));
	const auto mix_sgprs = [&](const auto& values, uint32_t count) {
		for (uint32_t i = 0; i + 1u < count; i += 2u) {
			hash = Mix(hash, uint64_t {values[i]} | (uint64_t {values[i + 1u]} << 32u));
		}
		if ((count & 1u) != 0u) {
			hash = Mix(hash, values[count - 1u]);
		}
	};
	mix_sgprs(key.gs_user_sgpr, key.gs_user_sgpr_count);
	mix_sgprs(key.ps_user_sgpr, key.ps_user_sgpr_count);
	return static_cast<size_t>(hash);
}

ResolvedDrawKey MakeResolvedDrawKey(uint64_t resource_key, uint64_t context_key, uint64_t user_config_key,
                                    uint64_t vertex_layout_hash, uint32_t prim_type, bool indexed,
                                    uint32_t index_element_size, bool primitive_restart_enable,
                                    uint32_t offset_source, bool has_ps, bool indirect,
                                    const ShaderIndirectOffsets& indirect_offsets) {
	ResolvedDrawKey key;
	key.resource_key       = resource_key;
	key.context_key        = context_key;
	key.user_config_key    = user_config_key;
	key.vertex_layout_hash = vertex_layout_hash;
	key.flags              = uint32_t {indexed} | ((index_element_size & 0x7u) << 1u) |
	            (uint32_t {primitive_restart_enable} << 4u) | ((offset_source & 0x1u) << 5u) |
	            (uint32_t {has_ps} << 6u) | ((prim_type & 0xffu) << 8u) | (uint32_t {indirect} << 16u);
	key.indirect_offsets   = indirect_offsets;
	return key;
}

size_t ResolvedDrawKeyHash::operator()(const ResolvedDrawKey& key) const noexcept {
	uint64_t hash = Mix(0, key.resource_key);
	hash          = Mix(hash, key.context_key);
	hash          = Mix(hash, key.user_config_key);
	hash          = Mix(hash, key.vertex_layout_hash);
	hash          = Mix(hash, uint64_t {key.flags} |
	                          (uint64_t {key.indirect_offsets.vertex} << 32u) |
	                          (uint64_t {key.indirect_offsets.instance} << 40u));
	return static_cast<size_t>(hash);
}

bool SpecializedOnDescriptors(const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	return !specialization.buffers.empty() || !specialization.images.empty() || !specialization.samplers.empty();
}

ProgramFacts DescribeProgram(const ShaderRecompiler::IR::CompiledShaderInfo&     program,
                             const ShaderRecompiler::IR::ResourceSnapshot&      snapshot,
                             const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	const auto&  info = program.info;
	ProgramFacts facts;
	facts.descriptor_mask = program.bindings.descriptor_mask;
	facts.buffers         = !info.buffers.empty() || !snapshot.buffers.empty();
	facts.images          = std::ranges::any_of(info.images, [](const auto& image) { return !image.heap; });
	facts.image_tables    = !snapshot.image_tables.empty() ||
	                     std::ranges::any_of(info.images, [](const auto& image) { return image.table_capacity != 0u; });
	facts.image_heap =
	    info.uses_image_heap || std::ranges::any_of(info.images, [](const auto& image) { return image.heap; });
	facts.samplers             = !info.samplers.empty() || !snapshot.samplers.empty();
	facts.flattened_srt        = info.uses_flattened_srt || !snapshot.flattened_srt.empty();
	facts.specialization_reads = !snapshot.specialization_reads.empty();
	facts.descriptor_specialization = SpecializedOnDescriptors(specialization);
	facts.gpu_flat_loads       = !snapshot.gpu_flat_loads.empty();
	facts.uniform_fill         = snapshot.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None;
	facts.memory_access = info.uses_dma || info.uses_device_address || program.has_address_writes ||
	                      !info.dma_base_registers.empty() || !info.vsharp_base_registers.empty() ||
	                      !info.indexed_buffer_reads.empty();
	facts.indexed_buffer_reads = !info.indexed_buffer_reads.empty();
	facts.gds           = info.uses_gds;
	facts.ray_tracing   = info.bvh || info.ray_query;
	facts.write_targets = !info.self_sized_buffers.empty() ||
	                      std::ranges::any_of(info.buffers, [](const auto& buffer) { return buffer.indirect_write_table; });
	return facts;
}

void NotePipeline(ProgramFacts& facts, bool pipeline, bool uses_image_heap) {
	facts.pipeline_ready = pipeline;
	facts.image_heap     = facts.image_heap || uses_image_heap;
}

RefusalMask Classify(const ProgramFacts& facts) {
	const auto  has      = [&](BindingKind kind) { return (facts.descriptor_mask & KindBit(kind)) != 0; };
	RefusalMask refusals = 0;
	const auto  refuse   = [&](bool condition, Refusal refusal) {
		if (condition) refusals |= Bit(refusal);
	};
	const bool memory_bindings = (facts.descriptor_mask & ~NamedKinds()) != 0 ||
	                             (has(BindingKind::FaultBuffer) && facts.memory_access);
	refuse(!facts.pipeline_ready, Refusal::PipelineWait);
	refuse(facts.buffers || has(BindingKind::Buffers) || has(BindingKind::UniformBuffers), Refusal::CpuBuffers);
	refuse(facts.flattened_srt || has(BindingKind::FlattenedSrt), Refusal::CpuSrt);
	refuse(!facts.memory_ready && (facts.memory_access || memory_bindings), Refusal::MemorySync);
	refuse(facts.gpu_flat_loads, Refusal::GpuFlatLoads);
	refuse(facts.images || (facts.descriptor_mask & ImageKinds()) != 0, Refusal::CpuImages);
	refuse(facts.image_tables, Refusal::ImageTables);
	refuse(facts.image_heap, Refusal::ImageHeap);
	refuse(facts.samplers || has(BindingKind::Samplers), Refusal::CpuSamplers);
	refuse(facts.indirect_args_on_cpu, Refusal::IndirectArgs);
	refuse(facts.lds_storage || has(BindingKind::SharedMemory), Refusal::SharedMemory);
	refuse(facts.gds || has(BindingKind::Gds), Refusal::Gds);
	refuse(facts.ray_tracing, Refusal::RayTracing);
	refuse(facts.write_targets, Refusal::WriteTargets);
	refuse(facts.uniform_fill || facts.consumed_on_cpu, Refusal::CpuConsumed);
	refuse(facts.ordered_append, Refusal::OrderedAppend);
	refuse(facts.checked, Refusal::Checks);
	refuse(!facts.push_layout || has(BindingKind::ShaderData), Refusal::PushLayout);
	refuse(has(BindingKind::MipStats) || (has(BindingKind::FaultBuffer) && !facts.memory_access), Refusal::Instrumentation);
#if defined(ANYPS5_KYTY)
	refuse(has(BindingKind::PackedTargets), Refusal::Instrumentation);
#endif
	constexpr RefusalMask CpuDescriptors = Bit(Refusal::CpuBuffers) | Bit(Refusal::CpuSrt) | Bit(Refusal::CpuImages) |
	                                       Bit(Refusal::ImageTables) | Bit(Refusal::ImageHeap) |
	                                       Bit(Refusal::CpuSamplers);
	const bool specialized = facts.specialization_reads || facts.descriptor_specialization;
	const bool behind      = (refusals & CpuDescriptors) != 0;
	refuse(specialized && !behind, Refusal::Specialized);
	refuse(specialized && behind, Refusal::SpecializedBehind);
	return refusals;
}

static bool CanServeBoundOperation(const ProgramFacts& facts, uint64_t allowed_kinds) {
	return facts.pipeline_ready && !facts.indexed_buffer_reads &&
	       (facts.descriptor_mask & ~allowed_kinds) == 0 && !facts.gpu_flat_loads && !facts.image_tables &&
	       !facts.image_heap && !facts.lds_storage && !facts.gds && !facts.ray_tracing &&
	       !facts.write_targets && !facts.uniform_fill && !facts.consumed_on_cpu && !facts.ordered_append &&
	       !facts.checked;
}

bool CanServeBoundDispatch(const ProgramFacts& facts) {
	return CanServeBoundOperation(facts, BoundDispatchKinds());
}

bool CanServeBoundDraw(const ProgramFacts& facts) {
	return CanServeBoundOperation(facts, BoundDrawKinds());
}

bool MakePushPlan(const ShaderRecompiler::IR::CompiledShaderInfo& program, uint32_t user_sgpr_count, PushPlan& plan) {
	plan                  = {};
	const auto& bindings  = program.bindings;
	const auto& registers = program.info.user_data_registers;
	plan.start            = bindings.push_data_start_dword;
	plan.dwords           = bindings.ShaderDataDwords();
	plan.dispatch_thread  = bindings.dispatch_thread_dword;
	plan.count            = static_cast<uint32_t>(registers.size());
	const uint32_t threads = plan.dispatch_thread != PushData::NoStart ? 3u : 0u;
	if (bindings.ray_query_dword != PushData::NoStart || registers.size() > plan.sgprs.size()) {
		return false;
	}
	if (plan.start == PushData::NoStart) {
		return plan.dwords == 0;
	}
	if (!PushData::CanFit(plan.start, plan.dwords) || plan.dwords != plan.count + threads ||
	    (threads != 0 && plan.dispatch_thread != plan.count)) {
		return false;
	}
	for (uint32_t index = 0; index < plan.count; ++index) {
		const auto reg = registers[index];
		if (reg < program.user_data_base || reg - program.user_data_base >= user_sgpr_count) {
			return false;
		}
		plan.sgprs[index] = static_cast<uint8_t>(reg - program.user_data_base);
	}
	return true;
}

void PackPushData(const PushPlan& plan, std::span<const uint32_t> user_sgpr, const uint32_t (&dispatch_threads)[3],
                  PushData& out) {
	out = {};
	if (plan.start == PushData::NoStart) {
		return;
	}
	auto* words = out.dwords.data() + plan.start;
	for (uint32_t index = 0; index < plan.count; ++index) {
		const auto sgpr = plan.sgprs[index];
		words[index]    = sgpr < user_sgpr.size() ? user_sgpr[sgpr] : 0u;
	}
	if (plan.dispatch_thread != PushData::NoStart) {
		std::copy(std::begin(dispatch_threads), std::end(dispatch_threads), words + plan.dispatch_thread);
	}
}

bool SamePushData(const PushPlan& plan, std::span<const uint32_t> shader_data, const PushData& packed) {
	if (shader_data.size() != plan.dwords) {
		return false;
	}
	if (plan.start == PushData::NoStart) {
		return plan.dwords == 0;
	}
	return std::equal(shader_data.begin(), shader_data.end(), packed.dwords.begin() + plan.start);
}

bool MakeBoundPushData(const ShaderRecompiler::IR::CompiledShaderInfo& program, std::span<const uint32_t> shader_data,
                       BoundPushData& out) {
	out                   = {};
	const auto& bindings  = program.bindings;
	out.start             = bindings.push_data_start_dword;
	out.dispatch_thread   = bindings.dispatch_thread_dword;
	if (bindings.ray_query_dword != PushData::NoStart ||
	    (bindings.descriptor_mask & KindBit(BindingKind::ShaderData)) != 0) {
		return false;
	}
	const auto expected = bindings.ShaderDataDwords();
	if (out.start == PushData::NoStart) {
		return expected == 0 && shader_data.empty();
	}
	if (!PushData::CanFit(out.start, static_cast<uint32_t>(shader_data.size())) || shader_data.size() != expected) {
		return false;
	}
	std::copy(shader_data.begin(), shader_data.end(), out.data.dwords.begin() + out.start);
	return true;
}

void PatchBoundPushThreads(const BoundPushData& plan, const uint32_t (&dispatch_threads)[3], PushData& out) {
	out = plan.data;
	if (plan.start != PushData::NoStart && plan.dispatch_thread != PushData::NoStart) {
		std::copy(std::begin(dispatch_threads), std::end(dispatch_threads),
		          out.dwords.begin() + plan.start + plan.dispatch_thread);
	}
}

bool MakeBoundDrawStagePush(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                            std::span<const uint32_t> shader_data, BoundDrawStagePush& out) {
	out                 = {};
	const auto& layout  = program.bindings;
	if (layout.ray_query_dword != PushData::NoStart) {
		return false;
	}
	const bool uses_buffer = (layout.descriptor_mask & KindBit(BindingKind::ShaderData)) != 0;
	const auto expected    = layout.ShaderDataDwords();
	if (shader_data.size() != expected) {
		return false;
	}
	if (layout.dispatch_thread_dword != PushData::NoStart) {
		if (layout.dispatch_thread_dword + 3u > shader_data.size()) {
			return false;
		}
		out.dispatch_thread = layout.dispatch_thread_dword;
	}
	if (layout.clip_plane_dwords != 0) {
		if (layout.ClipPlaneDword() + layout.clip_plane_dwords > shader_data.size()) {
			return false;
		}
		out.clip_plane_dwords = layout.clip_plane_dwords;
		out.clip_plane_dword  = layout.ClipPlaneDword();
	}
	if (uses_buffer) {
		if (shader_data.empty()) {
			return false;
		}
		out.uses_shader_data_buffer = true;
		out.shader_data.assign(shader_data.begin(), shader_data.end());
		return true;
	}
	out.start = layout.push_data_start_dword;
	if (out.start == PushData::NoStart) {
		return expected == 0 && shader_data.empty();
	}
	if (!PushData::CanFit(out.start, static_cast<uint32_t>(shader_data.size()))) {
		return false;
	}
	out.shader_data.assign(shader_data.begin(), shader_data.end());
	return true;
}

const DispatchEntry* DispatchTable::Find(const DispatchKey& key, uint64_t frame) const {
	const auto found = m_entries.find(key);
	if (found == m_entries.end() || frame < found->second.learned || frame - found->second.learned >= RelearnFrames) {
		return nullptr;
	}
	return &found->second;
}

void DispatchTable::Learn(const DispatchKey& key, const DispatchEntry& entry) {
	if (m_entries.size() >= MaxEntries && !m_entries.contains(key)) {
		m_entries.clear();
	}
	m_entries.insert_or_assign(key, entry);
}

void Counters::NoteServed(OperationKind kind) {
	auto& counts = kinds[static_cast<size_t>(kind)];
	counts.operations++;
	counts.served++;
	counts.without_c++;
	counts.without_cd++;
}

void Counters::NoteRefused(OperationKind kind, RefusalMask refusals) {
	auto& counts = kinds[static_cast<size_t>(kind)];
	counts.operations++;
	bool first = true;
	for (uint32_t index = 0; index < RefusalCount; ++index) {
		if (((refusals >> index) & 1u) == 0) continue;
		counts.refused[index]++;
		if (first) counts.first[index]++;
		first = false;
	}
	const auto owners = OwnerMask(refusals);
	const auto c      = 1u << static_cast<uint32_t>(Owner::C);
	const auto d      = 1u << static_cast<uint32_t>(Owner::D);
	if ((owners & c) == 0) counts.without_c++;
	if ((owners & (c | d)) == 0) counts.without_cd++;
}

void Counters::NoteTime(OperationKind kind, bool thin, uint64_t ns) {
	auto& counts = kinds[static_cast<size_t>(kind)];
	(thin ? counts.thin_ns : counts.full_ns) += ns;
	(thin ? counts.thin_timed : counts.full_timed)++;
}

std::string Counters::Summary(double seconds, uint64_t frames) const {
	const auto percent = [](uint64_t part, uint64_t whole) {
		return whole != 0 ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
	};
	const auto micro = [](uint64_t ns, uint64_t count) {
		return count != 0 ? static_cast<double>(ns) / 1e3 / static_cast<double>(count) : 0.0;
	};
	std::string line = fmt::format("[kyty-thin] summary of the last {:.1f} s, {} frames", seconds, frames);
	for (size_t kind = 0; kind < kinds.size(); ++kind) {
		const auto& counts = kinds[kind];
		line += fmt::format("; {}: {} ({:.1f} per frame), thin {} ({:.1f} %), without C refusals {:.1f} %, "
		                    "without C or D refusals {:.1f} %, us per operation thin {:.2f} full {:.2f}",
		                    KindNames[kind], counts.operations,
		                    frames != 0 ? static_cast<double>(counts.operations) / static_cast<double>(frames) : 0.0,
		                    counts.served, percent(counts.served, counts.operations),
		                    percent(counts.without_c, counts.operations), percent(counts.without_cd, counts.operations),
		                    micro(counts.thin_ns, counts.thin_timed), micro(counts.full_ns, counts.full_timed));
		std::string refused;
		for (size_t index = 0; index < RefusalCount; ++index) {
			if (counts.refused[index] == 0) continue;
			const auto owner = RefusalOwner(static_cast<Refusal>(index));
			refused += fmt::format("{}{} ({}) {} (first {})", refused.empty() ? "" : ", ", RefusalNames[index],
			                       OwnerNames[static_cast<size_t>(owner)], counts.refused[index], counts.first[index]);
		}
		if (!refused.empty()) line += fmt::format(", refused: {}", refused);
	}
	return line + "\n";
}

}
