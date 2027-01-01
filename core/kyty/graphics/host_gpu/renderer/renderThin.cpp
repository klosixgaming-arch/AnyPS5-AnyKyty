#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "common/alignment.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawTemplates.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/lodStats.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/thinExecute.h"
#include "graphics/host_gpu/renderer/waveSplitCheck.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

struct RenderExecutor::BoundBufferSpec {
	uint64_t                 address   = 0;
	uint64_t                 size      = 0;
	vk::DeviceSize           alignment = 1;
	uint32_t                 slot      = 0;
	bool                     written   = false;
	bool                     formatted = false;
	vk::DescriptorBufferInfo expected {};
	mutable uint32_t         cache_gen        = 0;
	mutable uint64_t         cpu_epoch        = 0;
	mutable uint64_t         global_cpu_epoch = 0;
	mutable uint64_t         gpu_epoch        = 0;
	mutable uint64_t         registration     = 0;
};

struct RenderExecutor::BoundImageSpec {
	ImageId                 image_id;
	uint64_t                image_serial    = 0;
	uint32_t                image_version   = 0;
	uint64_t                data_addr       = 0;
	uint64_t                data_size       = 0;
	vk::ImageView           image_view      = nullptr;
	vk::ImageLayout         expected_layout = vk::ImageLayout::eGeneral;
	ImageSubresourceRange   range {};
	bool                    storage        = false;
	bool                    has_color_meta = false;
	bool                    is_depth       = false;
	bool                    duplicate      = false;
	uint32_t                overwrite_root = UINT32_MAX;
	bool                    has_overwrite  = false;
	ShaderRecompiler::IR::ProvenImageOverwrite overwrite {};
	uint64_t                clear_memo     = 0;
	TextureCache::ImageDesc desc {};
};

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

struct BoundWriteSpec {
	uint32_t           binding  = 0;
	vk::DescriptorType type     = vk::DescriptorType::eStorageBuffer;
	uint32_t           count    = 0;
	uint32_t           offset   = 0;
	bool               is_image = false;
};

}

struct RenderExecutor::BoundSetSpec {
	uint32_t                              set_index                           = 0;
	bool                                  uses_push_descriptors               = false;
	vk::DescriptorSetLayout               descriptor_set_layout               = nullptr;
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	std::vector<vk::DescriptorImageInfo>  image_infos;
	std::vector<BoundWriteSpec>           writes_spec;
	std::vector<uint32_t>                 stage_srt_words[2];
	bool                                  stage_srt_uniform[2] {};
	uint32_t                              stage_srt_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_srt_uniform_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_shader_data_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_mip_stats_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_fault_buffer_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_buffers_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_buffers_count[2] {};
	uint32_t                              stage_uniforms_info_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_uniforms_count[2] {};
	vk::DescriptorUpdateTemplate          update_template = nullptr;
	std::vector<uint8_t>                  template_data;
	uint32_t                              stage_srt_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_srt_uniform_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_shader_data_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_mip_stats_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_fault_buffer_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_buffers_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
	uint32_t                              stage_uniforms_tpl_offset[2] {UINT32_MAX, UINT32_MAX};
};

struct RenderExecutor::BoundDispatchEntry {
	static constexpr size_t MaxEntries = 8192;

	uint64_t                                     learned           = 0;
	uint64_t                                     args_addr         = 0;
	vk::Pipeline                                 pipeline          = nullptr;
	uint32_t*                                    last_use          = nullptr;
	vk::PipelineLayout                           layout            = nullptr;
	vk::ShaderStageFlags                         push_stages       = {};
	bool                                         thread_dimensions = false;
	bool                                         writes            = false;
	bool                                         uses_dma          = false;
	bool                                         bda_writes        = false;
	bool                                         uses_hack_marks   = false;
	bool                                         uses_image_heap   = false;
	const ShaderModule*                          module            = nullptr;
	Thin::BoundDrawStagePush                     stage_push;
	RenderExecutor::BoundSetSpec                 set;
	GuestReadLog                                 reads;
	std::vector<RenderExecutor::BoundBufferSpec> buffers;
	std::vector<RenderExecutor::BoundImageSpec>  images;
	uint64_t                                     image_set_epoch   = 0;
	uint64_t                                     touched_tick      = 0;
};

struct RenderExecutor::BoundDrawEntry {
	static constexpr size_t MaxEntries = 8192;

	struct BoundVertexRange {
		uint64_t base_address = 0;
		uint64_t size         = 0;
	};

	struct BoundVertexBinding {
		uint32_t range_index  = UINT32_MAX;
		uint64_t offset_delta = 0;
		uint64_t bound_size   = 0;
	};

	uint64_t                                                          learned                  = 0;
	vk::Pipeline                                                      pipeline                 = nullptr;
	uint32_t*                                                         last_use                 = nullptr;
	vk::PipelineLayout                                                layout                   = nullptr;
	vk::ShaderStageFlags                                              push_stages              = {};
	uint32_t                                                          mrt_mask                 = 0;
	bool                                                              ps_active                = false;
	bool                                                              ps_plain                 = false;
	bool                                                              indexed_viewports        = false;
	bool                                                              has_object_id            = false;
	bool                                                              has_ancillary            = false;
	bool                                                              vertex_writes            = false;
	uint32_t                                                          ancillary_prim_type      = 0;
	bool                                                              uses_dma                 = false;
	bool                                                              bda_writes               = false;
	bool                                                              uses_hack_marks          = false;
	bool                                                              uses_image_heap          = false;
	vk::PipelineStageFlags                                            shader_write_stages      = {};
	GuestReadLog                                                      reads;
	std::vector<RenderExecutor::BoundBufferSpec>                      buffers;
	std::vector<RenderExecutor::BoundImageSpec>                       images;
	uint64_t                                                          image_set_epoch          = 0;
	uint64_t                                                          touched_tick             = 0;
	uint32_t                                                          set_count                = 0;
	std::array<RenderExecutor::BoundSetSpec, 2>                       sets {};
	std::array<Thin::BoundDrawStagePush, 2>                           stage_push {};
	uint32_t                                                          stage_count              = 0;
	std::array<const ShaderModule*, 2>                                modules {};
	std::vector<BoundVertexRange>                                     vertex_ranges;
	std::array<BoundVertexBinding, PreparedVertexBuffers::MaxBuffers> vertex_bindings {};
	uint32_t                                                          vertex_count             = 0;
	RenderState                                                       rendering {};
	vk::ImageAspectFlags                                              feedback_aspects {};
	uint32_t                                                          target_count             = 0;
	uint32_t                                                          color_count              = 0;
	std::array<uint32_t, RENDER_COLOR_ATTACHMENTS_MAX + 1>            target_images {};
	std::array<uint64_t, RENDER_COLOR_ATTACHMENTS_MAX + 1>            target_serials {};
	std::array<vk::ImageLayout, RENDER_COLOR_ATTACHMENTS_MAX + 1>     target_layouts {};
	std::array<vk::AccessFlags2, RENDER_COLOR_ATTACHMENTS_MAX + 1>    target_access {};
};

namespace {

struct DrawClassifyEntry {
	const ShaderModule* module          = nullptr;
	uint32_t            flags           = 0;
	uint32_t            user_data_size  = 0;
	bool                needs_push_test = false;
	Thin::RefusalMask   refusals        = 0;
};

constexpr uint64_t DrawShaderBloomHash(uint64_t es_addr, uint64_t ps_addr) noexcept {
	const uint64_t h = (es_addr * 0x9e3779b97f4a7c15ull) ^ (ps_addr * 0xc2b2ae3d27d4eb4full);
	return h ^ (h >> 32u);
}

uint64_t ResolvedDrawModuleBloomHash(const ShaderModule* vs, const ShaderModule* ps) noexcept {
	const uint64_t h = (reinterpret_cast<uintptr_t>(vs) * 0x9e3779b97f4a7c15ull) ^
	                   (reinterpret_cast<uintptr_t>(ps) * 0xc2b2ae3d27d4eb4full);
	return h ^ (h >> 32u);
}

constexpr void BloomSet(std::array<uint64_t, 16>& bits, uint64_t h) noexcept {
	const uint32_t b0 = static_cast<uint32_t>(h & 1023u);
	const uint32_t b1 = static_cast<uint32_t>((h >> 10u) & 1023u);
	bits[b0 >> 6u] |= uint64_t {1} << (b0 & 63u);
	bits[b1 >> 6u] |= uint64_t {1} << (b1 & 63u);
}

constexpr bool BloomMayContain(const std::array<uint64_t, 16>& bits, uint64_t h) noexcept {
	const uint32_t b0 = static_cast<uint32_t>(h & 1023u);
	const uint32_t b1 = static_cast<uint32_t>((h >> 10u) & 1023u);
	return ((bits[b0 >> 6u] >> (b0 & 63u)) & 1u) != 0u && ((bits[b1 >> 6u] >> (b1 & 63u)) & 1u) != 0u;
}

template <typename SetSpec>
void BuildBoundSetTemplate(vk::Device device,
                           std::unordered_map<uint64_t, vk::DescriptorUpdateTemplate>& cache,
                           vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                           SetSpec& set) {
	set.update_template = nullptr;
	set.template_data.clear();
	if (set.writes_spec.empty() || layout == nullptr ||
	    (!set.uses_push_descriptors && set.descriptor_set_layout == nullptr)) {
		return;
	}
	std::vector<vk::DescriptorUpdateTemplateEntry> entries;
	entries.reserve(set.writes_spec.size());
	for (const auto& spec: set.writes_spec) {
		if (spec.count == 0u || spec.count > UINT16_MAX) {
			set.template_data.clear();
			return;
		}
		const size_t stride = spec.is_image ? sizeof(vk::DescriptorImageInfo) : sizeof(vk::DescriptorBufferInfo);
		const size_t offset = (set.template_data.size() + 7u) & ~size_t {7};
		const size_t bytes  = stride * spec.count;
		set.template_data.resize(offset + bytes);
		const void* src = spec.is_image
		                      ? static_cast<const void*>(set.image_infos.data() + spec.offset)
		                      : static_cast<const void*>(set.buffer_infos.data() + spec.offset);
		std::memcpy(set.template_data.data() + offset, src, bytes);
		entries.push_back({spec.binding, 0u, spec.count, spec.type, offset, stride});
	}
	const auto map_buffer_offset = [&](uint32_t info_offset, uint32_t& out_offset) -> bool {
		if (info_offset == UINT32_MAX) {
			out_offset = UINT32_MAX;
			return true;
		}
		for (size_t i = 0; i < set.writes_spec.size(); ++i) {
			const auto& spec = set.writes_spec[i];
			if (!spec.is_image && info_offset >= spec.offset && info_offset < spec.offset + spec.count) {
				out_offset = static_cast<uint32_t>(
				    entries[i].offset +
				    static_cast<size_t>(info_offset - spec.offset) * sizeof(vk::DescriptorBufferInfo));
				return true;
			}
		}
		return false;
	};
	for (uint32_t slot = 0; slot < 2u; ++slot) {
		if (!map_buffer_offset(set.stage_srt_info_offset[slot], set.stage_srt_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_srt_uniform_info_offset[slot], set.stage_srt_uniform_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_shader_data_info_offset[slot], set.stage_shader_data_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_mip_stats_info_offset[slot], set.stage_mip_stats_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_fault_buffer_info_offset[slot], set.stage_fault_buffer_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_buffers_info_offset[slot], set.stage_buffers_tpl_offset[slot]) ||
		    !map_buffer_offset(set.stage_uniforms_info_offset[slot], set.stage_uniforms_tpl_offset[slot])) {
			set.template_data.clear();
			return;
		}
	}
	const std::array<uint64_t, 5> owner {
	    reinterpret_cast<uint64_t>(static_cast<VkPipelineLayout>(layout)),
	    reinterpret_cast<uint64_t>(static_cast<VkDescriptorSetLayout>(set.descriptor_set_layout)),
	    set.set_index,
	    static_cast<uint64_t>(bind_point),
	    set.uses_push_descriptors ? 1u : 0u};
	uint64_t hash = XXH3_64bits(entries.data(), entries.size() * sizeof(vk::DescriptorUpdateTemplateEntry));
	hash          = XXH3_64bits_withSeed(owner.data(), sizeof(owner), hash);
	auto& update_template = cache[hash];
	if (!update_template) {
		vk::DescriptorUpdateTemplateCreateInfo create {};
		create.descriptorUpdateEntryCount = static_cast<uint32_t>(entries.size());
		create.pDescriptorUpdateEntries   = entries.data();
		create.templateType               = set.uses_push_descriptors
		                                        ? vk::DescriptorUpdateTemplateType::ePushDescriptors
		                                        : vk::DescriptorUpdateTemplateType::eDescriptorSet;
		create.descriptorSetLayout        = set.descriptor_set_layout;
		create.pipelineBindPoint          = bind_point;
		create.pipelineLayout             = layout;
		create.set                        = set.set_index;
		if (device.createDescriptorUpdateTemplate(&create, nullptr, &update_template) != vk::Result::eSuccess) {
			update_template = nullptr;
			set.template_data.clear();
			return;
		}
	}
	set.update_template = update_template;
}

}

struct RenderExecutor::ThinDispatches {
	static constexpr size_t DrawClassifyEntries = 1024;
	Thin::DispatchTable table;
	std::unordered_map<Thin::BoundDispatchKey, BoundDispatchEntry, Thin::BoundDispatchKeyHash> bound_table;
	std::unordered_map<Thin::ResolvedDispatchKey, BoundDispatchEntry, Thin::ResolvedDispatchKeyHash>
	                                                                                             resolved_dispatch_table;
	std::unordered_map<Thin::BoundDrawKey, BoundDrawEntry, Thin::BoundDrawKeyHash>               draw_table;
	std::unordered_map<Thin::ResolvedDrawKey, BoundDrawEntry, Thin::ResolvedDrawKeyHash>         resolved_draw_table;
	std::array<uint64_t, 16>                           draw_shader_bloom {};
	std::array<uint64_t, 16>                           resolved_draw_module_bloom {};
	std::array<DrawClassifyEntry, DrawClassifyEntries> draw_classify_cache {};
	const Thin::BoundDispatchKey*    last_bound_key             = nullptr;
	BoundDispatchEntry*              last_bound_entry           = nullptr;
	const Thin::ResolvedDispatchKey* last_resolved_dispatch_key = nullptr;
	BoundDispatchEntry*              last_resolved_dispatch     = nullptr;
	const Thin::BoundDrawKey*        last_draw_key              = nullptr;
	BoundDrawEntry*                  last_draw_entry            = nullptr;
	const Thin::ResolvedDrawKey*     last_resolved_draw_key     = nullptr;
	BoundDrawEntry*                  last_resolved_draw         = nullptr;
	uint64_t            last_context_id      = 0;
	uint64_t            last_context_key     = 0;
	uint64_t            last_user_config_id  = 0;
	uint64_t            last_user_config_key = 0;
	Thin::Counters      counters;
	ThinOperation*      current   = nullptr;
	uint32_t            ticks     = 0;
	uint64_t            log_ns     = 0;
	uint64_t            log_frame  = 0;
	uint64_t            open_ns    = 0;
	uint64_t            open_frame = 0;
	std::array<std::vector<uint32_t>, 2>                 scratch_shader_data;
	std::array<std::vector<vk::DescriptorBufferInfo>, 2> scratch_buffers;
	std::array<std::vector<vk::DescriptorBufferInfo>, 2> scratch_uniforms;
	std::vector<std::pair<uint64_t, uint64_t>>           scratch_written_ranges;

	void ClearMru() noexcept {
		last_bound_key             = nullptr;
		last_bound_entry           = nullptr;
		last_resolved_dispatch_key = nullptr;
		last_resolved_dispatch     = nullptr;
		last_draw_key              = nullptr;
		last_draw_entry            = nullptr;
		last_resolved_draw_key     = nullptr;
		last_resolved_draw         = nullptr;
	}
};

static constexpr uint64_t ThinSummaryNs     = 10'000'000'000ull;
static constexpr uint32_t ThinSummaryPeriod = 1024;

RenderExecutor::ThinDispatches& RenderExecutor::OwnThin() {
	if (!m_thin) {
		m_thin             = {new ThinDispatches, [](ThinDispatches* thin) { delete thin; }};
		m_thin->open_ns    = Common::SteadyNs();
		m_thin->open_frame = m_context.FrameNumber();
	}
	return *m_thin;
}

void RenderExecutor::ReportThin() {
	if (!m_thin || m_thin->current != nullptr) {
		return;
	}
	auto& thin = *m_thin;
	if (std::ranges::none_of(thin.counters.kinds, [](const auto& kind) { return kind.operations != 0; })) {
		return;
	}
	const auto now   = Common::SteadyNs();
	const auto frame = m_context.FrameNumber();
	const auto since = thin.log_ns != 0 ? thin.log_ns : thin.open_ns;
	const auto first = thin.log_ns != 0 ? thin.log_frame : thin.open_frame;
	Log::WriteToConsoleAndLog(thin.counters.Summary(static_cast<double>(now - since) / 1e9, frame - first));
	thin.log_ns    = now;
	thin.log_frame = frame;
	thin.counters  = {};
}

void RenderExecutor::InvalidatePipelines(std::span<const vk::Pipeline> retired, bool invalidate_graphics_pointers) {
	if (invalidate_graphics_pointers) {
		m_prepared_graphics_pipeline = nullptr;
		m_prepared_draw_template_key = 0;
		m_prepared_draw_template     = nullptr;
		if (m_draw_templates != nullptr) {
			m_draw_templates->Clear();
		}
		if (!m_commit_templates.empty()) {
			std::vector<vk::DescriptorUpdateTemplate> retired_templates;
			retired_templates.reserve(m_commit_templates.size());
			for (const auto& [hash, update_template]: m_commit_templates) {
				if (update_template) {
					retired_templates.push_back(update_template);
				}
			}
			m_commit_templates.clear();
			if (m_thin) {
				auto& thin = *m_thin;
				for (auto& [key, entry]: thin.bound_table) {
					entry.set.update_template = nullptr;
				}
				for (auto& [key, entry]: thin.resolved_dispatch_table) {
					entry.set.update_template = nullptr;
				}
				for (auto& [key, entry]: thin.draw_table) {
					for (uint32_t i = 0; i < entry.set_count; ++i) {
						entry.sets[i].update_template = nullptr;
					}
				}
				for (auto& [key, entry]: thin.resolved_draw_table) {
					for (uint32_t i = 0; i < entry.set_count; ++i) {
						entry.sets[i].update_template = nullptr;
					}
				}
			}
			if (!retired_templates.empty()) {
				m_context.GetCommandScheduler().DeferHostOperation(
				    [device = m_context.GetGraphics().device,
				     retired_templates = std::move(retired_templates)]() mutable {
					    for (const auto update_template: retired_templates) {
						    device.destroyDescriptorUpdateTemplate(update_template, nullptr);
					    }
				    });
			}
		}
	}
	if (retired.empty() || !m_thin) {
		return;
	}
	std::vector<VkPipeline> handles;
	handles.reserve(retired.size());
	for (const auto pipeline: retired) {
		if (pipeline) {
			handles.push_back(static_cast<VkPipeline>(pipeline));
		}
	}
	if (handles.empty()) {
		return;
	}
	std::ranges::sort(handles);
	const auto is_retired = [&handles](vk::Pipeline pipeline) {
		return pipeline && std::ranges::binary_search(handles, static_cast<VkPipeline>(pipeline));
	};
	auto& thin = *m_thin;
	thin.table.EraseIf([&](const auto& entry) { return is_retired(entry.second.plan.pipeline); });
	std::erase_if(thin.bound_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.resolved_dispatch_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.draw_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	std::erase_if(thin.resolved_draw_table, [&](const auto& entry) { return is_retired(entry.second.pipeline); });
	thin.draw_shader_bloom.fill(0);
	for (const auto& [key, entry]: thin.draw_table) {
		BloomSet(thin.draw_shader_bloom, DrawShaderBloomHash(key.es_data_addr, key.ps_data_addr));
	}
	thin.resolved_draw_module_bloom.fill(0);
	for (const auto& [key, entry]: thin.resolved_draw_table) {
		BloomSet(thin.resolved_draw_module_bloom,
		         ResolvedDrawModuleBloomHash(entry.modules[0], entry.ps_active ? entry.modules[1] : nullptr));
	}
	thin.draw_classify_cache.fill({});
	thin.ClearMru();
}

void RenderExecutor::BindThinDrawForTest(vk::Pipeline pipeline, uint32_t* last_use) {
	auto&              thin = OwnThin();
	Thin::BoundDrawKey key {};
	BoundDrawEntry     entry {};
	entry.pipeline = pipeline;
	entry.last_use = last_use;
	BloomSet(thin.draw_shader_bloom, DrawShaderBloomHash(key.es_data_addr, key.ps_data_addr));
	thin.draw_table.insert_or_assign(key, std::move(entry));
}

size_t RenderExecutor::ThinDrawEntryCountForTest() const noexcept {
	return m_thin ? m_thin->draw_table.size() : 0u;
}

RenderExecutor::ThinOperation::ThinOperation(RenderExecutor& executor, Thin::OperationKind kind)
    : m_executor(executor), m_kind(kind) {
	auto& thin   = executor.OwnThin();
	m_outer      = std::exchange(thin.current, this);
	if (++thin.ticks % Thin::TimingPeriod == 0) {
		m_begin = Common::SteadyNs();
	}
}

RenderExecutor::ThinOperation::~ThinOperation() {
	auto& thin   = *m_executor.m_thin;
	thin.current = m_outer;
	if (m_served) {
		thin.counters.NoteServed(m_kind);
	} else {
		thin.counters.NoteRefused(m_kind, m_refusals);
	}
	if (m_begin != 0) {
		thin.counters.NoteTime(m_kind, m_served, Common::SteadyNs() - m_begin);
	}
	if (thin.ticks % ThinSummaryPeriod != 0) {
		return;
	}
	const auto now   = Common::SteadyNs();
	const auto frame = m_executor.m_context.FrameNumber();
	if (thin.log_ns == 0) {
		thin.log_ns    = now;
		thin.log_frame = frame;
		thin.counters  = {};
		return;
	}
	if (now - thin.log_ns < ThinSummaryNs) {
		return;
	}
	Log::WriteToConsoleAndLog(
	    thin.counters.Summary(static_cast<double>(now - thin.log_ns) / 1e9, frame - thin.log_frame));
	thin.log_ns    = now;
	thin.log_frame = frame;
	thin.counters  = {};
}

bool RenderExecutor::ThinDispatchLikely(const HW::ComputeShaderInfo& cs_regs, uint32_t mode,
                                        bool async_compute, bool indirect) const noexcept {
	if (cs_regs.cs_regs.data_addr == 0) {
		return false;
	}
	return m_thin_dispatch_hints.Likely(
	    Thin::DispatchHintTag(cs_regs.cs_regs.data_addr, mode, async_compute, indirect));
}

bool RenderExecutor::ThinDrawLikely(const HW::Shader& shaders) const noexcept {
	const auto es = shaders.GetVs().es_regs.data_addr;
	if (es == 0) {
		return false;
	}
	return m_thin_draw_hints.Likely(Thin::DrawHintTag(es, shaders.GetPs().ps_regs.data_addr));
}

bool RenderExecutor::TryThinDispatch(CommandBuffer& buffer, const HW::ComputeShaderInfo& cs_regs,
                                     const uint32_t (&groups)[3], uint32_t mode, bool async_compute,
                                     uint64_t args_addr, bool cpu_args,
                                     const vk::DispatchIndirectCommand& indirect_args) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return false;
	}
	const bool indirect = op->m_kind != Thin::OperationKind::Direct;
	const auto hint_tag = Thin::DispatchHintTag(cs_regs.cs_regs.data_addr, mode, async_compute, indirect);
	bool       hint_hit = false;
	struct HintGuard {
		Thin::HintTable<4096>& table;
		uint64_t               tag;
		bool&                  hit;
		~HintGuard() { table.Note(tag, hit); }
	} const hint_guard {m_thin_dispatch_hints, hint_tag, hint_hit};
	const auto frame  = m_context.FrameNumber();
	op->m_key         = Thin::MakeDispatchKey(cs_regs.cs_regs, ShaderMapGeneration(), mode, async_compute, op->m_kind);
	const auto* entry = thin.table.Find(op->m_key, frame);
	if (entry == nullptr) {
		op->m_learning = true;
		return false;
	}
	if (op->m_kind != Thin::OperationKind::Direct && args_addr == 0) {
		op->m_refusals = entry->refusals != 0 ? entry->refusals : Thin::Bit(Thin::Refusal::IndirectArgs);
		return false;
	}
	const auto user_sgprs = std::span<const uint32_t> {
	    cs_regs.cs_user_sgpr.value, std::min<size_t>(cs_regs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)};
	if (entry->refusals != 0) {
		if (!entry->bound_eligible) {
			op->m_dispatch_bound_ineligible = true;
			op->m_refusals                  = entry->refusals;
			return false;
		}
		if (entry->resolved_only) {
			op->m_refusals = entry->refusals;
			return false;
		}
		op->m_bound_key.emplace(Thin::MakeBoundDispatchKey(op->m_key, user_sgprs));
		BoundDispatchEntry* entry_ptr = nullptr;
		if (thin.last_bound_key != nullptr && *thin.last_bound_key == *op->m_bound_key) {
			entry_ptr = thin.last_bound_entry;
		} else if (const auto found = thin.bound_table.find(*op->m_bound_key); found != thin.bound_table.end()) {
			thin.last_bound_key   = &found->first;
			thin.last_bound_entry = &found->second;
			entry_ptr             = &found->second;
		}
		if (entry_ptr == nullptr || frame < entry_ptr->learned ||
		    frame - entry_ptr->learned >= Thin::DispatchTable::RelearnFrames) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		auto& bound         = *entry_ptr;
		auto& texture_cache = m_context.GetTextureCache();
		if ((args_addr != 0 && bound.args_addr != args_addr) || m_context.GetOcclusionQueries().Counting() ||
		    (args_addr != 0 &&
		     m_context.GetOcclusionQueries().MayPrepareRead(args_addr, sizeof(vk::DispatchIndirectCommand)))) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		for (const auto& buf: bound.buffers) {
			if (buf.written && buf.address != 0 && buf.size != 0 && texture_cache.CoversMeta(buf.address, buf.size)) {
				return false;
			}
		}
		uint32_t group_counts[3] {groups[0], groups[1], groups[2]};
		if (bound.thread_dimensions && args_addr == 0) {
			const uint32_t sizes[] {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
			                        cs_regs.cs_regs.num_thread_z};
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				const auto size    = std::max(sizes[axis], 1u);
				group_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
			}
		}
		const auto& limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
		const bool  can_overwrite_dispatch =
		    args_addr == 0 ||
		    (cpu_args && indirect_args.x <= std::max(limits[0], 1u) && indirect_args.y <= std::max(limits[1], 1u) &&
		     indirect_args.z <= std::max(limits[2], 1u));
		const ShaderRecompiler::IR::ComputeOverwriteDispatch overwrite_dispatch {
		    .groups                = args_addr == 0 ? std::array<uint32_t, 3> {group_counts[0], group_counts[1], group_counts[2]}
		                                            : std::array<uint32_t, 3> {indirect_args.x, indirect_args.y, indirect_args.z},
		    .threads               = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                              cs_regs.cs_regs.num_thread_z},
		    .dispatch_threads      = {groups[0], groups[1], groups[2]},
		    .use_thread_dimensions = args_addr == 0 && bound.thread_dimensions};
		if (!ValidateBoundStageResources(bound.reads, bound.buffers, bound.images, bound.image_set_epoch,
		                                 can_overwrite_dispatch ? &overwrite_dispatch : nullptr)) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		for (const auto& buf: bound.buffers) {
			if (buf.written && buf.address != 0 && buf.size != 0) {
				texture_cache.InvalidateMemoryFromGPU(buf.address, buf.size);
			}
		}
		if (bound.uses_hack_marks) {
			m_context.PrepareHackMarks();
		}
		std::array<uint32_t, 64>  stack_shader_data;
		std::vector<uint32_t>     heap_shader_data;
		std::span<const uint32_t> shader_data_span = bound.stage_push.shader_data;
		if (bound.thread_dimensions && args_addr == 0 &&
		    bound.stage_push.dispatch_thread != ShaderRecompiler::IR::PushData::NoStart) {
			const size_t n = bound.stage_push.shader_data.size();
			uint32_t*    dst;
			if (n <= stack_shader_data.size()) {
				dst = stack_shader_data.data();
			} else {
				heap_shader_data.resize(n);
				dst = heap_shader_data.data();
			}
			std::copy_n(bound.stage_push.shader_data.data(), n, dst);
			ShaderRecompiler::IR::WriteDispatchExtent(dst + bound.stage_push.dispatch_thread, groups,
			                                          m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress());
			shader_data_span = std::span<const uint32_t> {dst, n};
		}
		CommitThinDispatch(buffer, bound, cs_regs, group_counts, args_addr, cpu_args, indirect_args,
		                   shader_data_span, {}, {}, {});
		hint_hit = true;
		return true;
	}
	if (op->m_kind != Thin::OperationKind::Direct) {
		op->m_refusals = Thin::Bit(Thin::Refusal::IndirectArgs);
		return false;
	}
	const auto& plan = entry->plan;
	buffer.EndRendering();
	uint32_t       group_counts[3] {groups[0], groups[1], groups[2]};
	const uint32_t no_threads[3] {};
	if (plan.thread_dimensions) {
		const uint32_t sizes[] {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                        cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size    = std::max(sizes[axis], 1u);
			group_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
		}
	}
	ShaderRecompiler::IR::PushData push;
	Thin::PackPushData(plan.push,
	                   std::span<const uint32_t> {cs_regs.cs_user_sgpr.value,
	                                              std::min<size_t>(cs_regs.cs_regs.user_sgpr,
	                                                               HW::UserSgprInfo::SGPRS_MAX)},
	                   plan.thread_dimensions ? groups : no_threads, push);
	m_context.GetOcclusionQueries().WriteForReaders();
	const auto vk_buffer = buffer.Handle();
	if (plan.push.start != ShaderRecompiler::IR::PushData::NoStart) {
		vk_buffer.pushConstants(plan.layout, plan.push_stages, 0, sizeof(push), push.dwords.data());
	}
	auto& scheduler = m_context.GetCommandScheduler();
#if defined(ANYPS5_KYTY)
	if (GpuBreadcrumbs::PerOperation()) {
		GpuBreadcrumbs::NoteProgram(*plan.module);
		scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), plan.module->info.shader_hash);
	} else {
		scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), plan.shader_hash);
	}
#endif
	const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
	if (plan.writes && !chained) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (plan.last_use != nullptr) *plan.last_use = PipelineCache::UseClock();
	Common::FrameProfile::NoteShader(plan.shader_hash);
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, plan.pipeline);
	m_context.NoteFirstGuestCommand(true);
	vk_buffer.dispatch(group_counts[0], group_counts[1], group_counts[2]);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (plan.writes) {
		m_deferred_barrier       = true;
		m_deferred_barrier_queue = m_guest_queue;
	}
	op->m_served             = true;
	hint_hit                 = true;
	return true;
}

bool RenderExecutor::PrepareThinStageResources(
    const ShaderStageRuntime& runtime, std::span<const uint32_t> clip_planes, uint32_t clip_plane_dwords,
    uint32_t clip_plane_dword, std::span<const uint32_t> draw_words, std::span<const uint32_t> dispatch_threads,
    std::vector<uint32_t>& shader_data_out, std::vector<vk::DescriptorBufferInfo>& buffers_out,
    std::vector<vk::DescriptorBufferInfo>& uniforms_out, std::vector<std::pair<uint64_t, uint64_t>>& written_ranges,
    const ShaderRecompiler::IR::BufferReachDispatch* reach_dispatch) {
	const auto& program   = runtime.module->info;
	const auto& snapshot  = *runtime.resources;
	const auto& layout    = program.bindings;
	const auto  dwords    = layout.ShaderDataDwords();
	shader_data_out.assign(dwords, 0u);
	for (size_t i = 0; i < program.info.user_data_registers.size() && i < shader_data_out.size(); ++i) {
		const auto reg = program.info.user_data_registers[i];
		if (reg >= program.user_data_base) {
			const auto idx = reg - program.user_data_base;
			if (idx < snapshot.user_data.size()) {
				shader_data_out[i] = snapshot.user_data[idx];
			}
		}
	}
	if (layout.memory_offset_dword < layout.ClipPlaneDword() && layout.ClipPlaneDword() <= shader_data_out.size()) {
		std::fill(shader_data_out.begin() + layout.memory_offset_dword,
		          shader_data_out.begin() + layout.ClipPlaneDword(), 0u);
	}
	if (clip_plane_dwords != 0) {
		if (clip_plane_dword + clip_plane_dwords > shader_data_out.size() || clip_planes.size() < clip_plane_dwords) {
			return false;
		}
		std::copy_n(clip_planes.begin(), clip_plane_dwords, shader_data_out.begin() + clip_plane_dword);
	}
	if (layout.draw_word_count != 0) {
		if (layout.DrawWordDword() + layout.draw_word_count > shader_data_out.size() ||
		    draw_words.size() < layout.draw_word_count) {
			return false;
		}
		std::copy_n(draw_words.begin(), layout.draw_word_count, shader_data_out.begin() + layout.DrawWordDword());
	}
	auto& buffer_cache = m_context.GetBufferCache();
	if (layout.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		if (layout.dispatch_thread_dword + ShaderRecompiler::IR::DispatchExtentDwords > shader_data_out.size() ||
		    (!dispatch_threads.empty() && dispatch_threads.size() < 3u)) {
			return false;
		}
		const uint32_t threads[3] {dispatch_threads.empty() ? 0u : dispatch_threads[0],
		                           dispatch_threads.empty() ? 0u : dispatch_threads[1],
		                           dispatch_threads.empty() ? 0u : dispatch_threads[2]};
		ShaderRecompiler::IR::WriteDispatchExtent(&shader_data_out[layout.dispatch_thread_dword], threads,
		                                          buffer_cache.GetNullBuffer().BufferDeviceAddress());
	}

	const auto& graphics      = m_context.GetGraphics();
	const auto& limits        = graphics.GetPhysicalDeviceProperties().limits;
	const auto& occlusion     = m_context.GetOcclusionQueries();
	const auto  stream_handle = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
	const auto  max_range     = Common::AlignDown(vk::DeviceSize {limits.maxStorageBufferRange}, vk::DeviceSize {4});
	const auto  buf_count     = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	const auto  uni_count     = layout.descriptor_counts[static_cast<size_t>(BindingKind::UniformBuffers)];
	buffers_out.assign(buf_count, vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	uniforms_out.assign(uni_count, vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	if (!program.info.buffers.empty()) {
		const auto cur_frame   = m_context.FrameNumber();
		const auto cur_mapping = m_context.MappingEpoch();
		const auto cur_backing = LibKernel::Memory::BackingEpoch();
		if (m_compute_buffer_view_gen == 0u || cur_frame != m_compute_buffer_view_frame ||
		    cur_mapping != m_compute_buffer_view_mapping || cur_backing != m_compute_buffer_view_backing) {
			if (++m_compute_buffer_view_gen == 0u) {
				std::fill(m_compute_buffer_views.begin(), m_compute_buffer_views.end(),
				          std::array<ComputeBufferView, 2> {});
				m_compute_buffer_view_way = {};
				m_compute_buffer_view_gen = 1u;
			}
			m_compute_buffer_view_frame   = cur_frame;
			m_compute_buffer_view_mapping = cur_mapping;
			m_compute_buffer_view_backing = cur_backing;
		}
	}
	const BufferCache::ScopedUploadBatch upload_batch(buffer_cache);
	auto* const                          mirror = buffer_cache.GetGuestMirror();
	for (uint32_t r = 0; r < program.info.buffers.size(); ++r) {
		const auto& resource = program.info.buffers[r];
		const auto  slot     = resource.descriptor_index;
		if (slot == UINT32_MAX) {
			continue;
		}
		if (!resource.proven_writes.empty() || slot >= buffers_out.size()) {
			return false;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[r]);
		const auto address    = descriptor.Base48();
		auto       size       = descriptor.GetSize();
		if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 && !resource.scalar) {
			size = std::max(size, uint64_t {resource.max_byte_extent});
		}
		if (descriptor.NumRecords() == UINT32_MAX) {
			return false;
		}
		uint32_t                 buffer_offset = 0;
		vk::DescriptorBufferInfo view {nullptr, 0, vk::WholeSize};
		if (address != 0 && size != 0) {
			if (address < BufferCache::CACHING_PAGESIZE || size >= (uint64_t {1} << 30u) ||
			    !GuestRange {address, size}.Valid() || occlusion.MayPrepareRead(address, size)) {
				return false;
			}
			const auto alignment =
			    resource.uniform_index == UINT32_MAX
			        ? graphics.StorageMinAlignment()
			        : std::max<vk::DeviceSize>(graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
			std::optional<GuestRange> reach;
			if (reach_dispatch != nullptr && !resource.reach.empty()) {
				reach = ComputeBufferReachRange(program, r, snapshot, {address, size}, *reach_dispatch);
			}
			const uint64_t reach_addr  = reach ? reach->address : 0u;
			const uint64_t reach_size  = reach ? reach->size : 0u;
			const uint64_t lookup_addr = reach ? reach_addr : address;
			const uint64_t lookup_size = reach ? reach_size : size;
			const uint32_t flags       = (resource.uniform_index != UINT32_MAX ? 1u : 0u) |
			                             (resource.formatted ? 2u : 0u);
			const bool use_ro_cache =
			    !resource.written &&
			    (!resource.formatted ||
			     (buffer_cache.NoImageStartsAt(address) && (!reach || buffer_cache.NoImageStartsAt(reach_addr)))) &&
			    GuestRange {lookup_addr, lookup_size}.Valid();
			ComputeBufferView* compute_hit = nullptr;
			size_t             compute_set = 0;
			if (use_ro_cache) {
				const uint64_t hash =
				    (address >> 4) ^ (size >> 4) ^ (reach_addr >> 4) ^ (uint64_t {flags} * 0x9e3779b97f4a7c15ull);
				compute_set = static_cast<size_t>(((hash * 0x9e3779b97f4a7c15ull) >> 54) & (ComputeBufferViewSets - 1));
				for (auto& entry: m_compute_buffer_views[compute_set]) {
					if (entry.generation == m_compute_buffer_view_gen &&
					    entry.address == address && entry.size == size &&
					    entry.reach_address == reach_addr && entry.reach_size == reach_size &&
					    entry.flags == flags) {
						if (buffer_cache.HasWaitLabels()) {
							buffer_cache.MaterializeWaitLabels(lookup_addr, lookup_size);
						}
						if (m_context.HasReplayedWrites()) {
							m_context.ApplyReplayedWrites(lookup_addr, lookup_size);
						}
						auto* const    current_mirror = buffer_cache.MirrorBuffer();
						const uint64_t cur_reg        = buffer_cache.RegistrationEpoch();
						if (mirror != nullptr && current_mirror != nullptr && !mirror->HasSpoiled() &&
						    mirror->Starved() == 0 && entry.view.buffer == current_mirror->Handle() &&
						    (entry.registration == cur_reg ||
						     buffer_cache.RangeRegistrationUnchanged(lookup_addr, lookup_size, entry.registration))) {
							entry.registration            = cur_reg;
							const uint64_t cur_global_cpu = RegionManager::GlobalCpuModificationEpoch();
							bool           cpu_clean      = entry.global_cpu_epoch == cur_global_cpu;
							if (!cpu_clean && !buffer_cache.IsRegionCpuDirty(lookup_addr, lookup_size)) {
								const uint64_t mod_epoch = buffer_cache.CpuModificationEpoch(lookup_addr, lookup_size);
								if (mod_epoch != 0u && entry.cpu_epoch == mod_epoch) {
									entry.global_cpu_epoch = cur_global_cpu;
									cpu_clean              = true;
								}
							}
							if (cpu_clean) {
								const uint64_t gpu_epoch = buffer_cache.GpuWriteGeneration();
								if (entry.gpu_epoch == gpu_epoch ||
								    buffer_cache.GpuUnwrittenSince(entry.gpu_epoch, lookup_addr, lookup_size)) {
									mirror->Use(lookup_addr, lookup_size);
									entry.gpu_epoch = gpu_epoch;
									compute_hit     = &entry;
								}
							}
						}
						break;
					}
				}
			}
			if (compute_hit != nullptr) {
				++m_ro_buffer_cache_hits;
				view          = compute_hit->view;
				buffer_offset = compute_hit->offset;
			} else {
				const auto [obtained, offset] =
				    reach ? buffer_cache.ObtainReach(address, size, *reach, resource.written, resource.formatted, {})
				          : buffer_cache.ObtainRange(address, size, resource.written, resource.formatted,
				                                     ObtainFrom::Any, HeapWriteSource::Shader);
				const auto aligned_offset = Common::AlignDown(offset, alignment);
				const auto adjustment     = offset - aligned_offset;
				if (adjustment >= 256 || size > max_range - adjustment) {
					return false;
				}
				buffer_offset        = static_cast<uint32_t>(adjustment);
				const auto available = std::min<vk::DeviceSize>(max_range, obtained->Size() - aligned_offset);
				const auto range     = std::min(Common::AlignUp(size + adjustment, vk::DeviceSize {4}), available);
				view                 = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset, range};
				const uint64_t insert_registration = buffer_cache.RegistrationEpoch();
				auto* const    current_mirror      = buffer_cache.MirrorBuffer();
				const uint64_t insert_global_cpu  = use_ro_cache ? RegionManager::GlobalCpuModificationEpoch() : 0u;
				const uint64_t insert_cpu_epoch   = use_ro_cache ? buffer_cache.CpuModificationEpoch(lookup_addr, lookup_size) : 0u;
				if (use_ro_cache && mirror != nullptr && current_mirror != nullptr &&
				    view.buffer == current_mirror->Handle() && view.buffer != stream_handle &&
				    insert_cpu_epoch != 0u && !buffer_cache.IsRegionCpuDirty(lookup_addr, lookup_size)) {
					auto&   set = m_compute_buffer_views[compute_set];
					uint8_t way = m_compute_buffer_view_way[compute_set] & 1u;
					if (set[0].generation == m_compute_buffer_view_gen &&
					    set[0].address == address && set[0].size == size &&
					    set[0].reach_address == reach_addr && set[0].reach_size == reach_size &&
					    set[0].flags == flags) {
						way = 0u;
					} else if (set[1].generation == m_compute_buffer_view_gen &&
					           set[1].address == address && set[1].size == size &&
					           set[1].reach_address == reach_addr && set[1].reach_size == reach_size &&
					           set[1].flags == flags) {
						way = 1u;
					} else {
						m_compute_buffer_view_way[compute_set] = static_cast<uint8_t>(way ^ 1u);
					}
					set[way] = {
					    .address          = address,
					    .size             = size,
					    .reach_address    = reach_addr,
					    .reach_size       = reach_size,
					    .gpu_epoch        = buffer_cache.GpuWriteGeneration(),
					    .cpu_epoch        = insert_cpu_epoch,
					    .global_cpu_epoch = insert_global_cpu,
					    .registration     = insert_registration,
					    .generation       = m_compute_buffer_view_gen,
					    .flags            = flags,
					    .offset           = buffer_offset,
					    .view             = view,
					};
				}
			}
			if (resource.written) {
				const auto written = reach.value_or(GuestRange {address, size});
				written_ranges.emplace_back(written.address, written.size);
			}
		}
		buffers_out[slot] = view;
		if (slot / 4u + layout.memory_offset_dword < layout.ClipPlaneDword()) {
			const auto dword = layout.memory_offset_dword + slot / 4u;
			const auto shift = (slot % 4u) * 8u;
			shader_data_out[dword] |= buffer_offset << shift;
		}
		if (layout.MemorySizeDword() + slot < shader_data_out.size()) {
			shader_data_out[layout.MemorySizeDword() + slot] =
			    address != 0 && size != 0 ? static_cast<uint32_t>(size + buffer_offset) : 0u;
		}
		if (resource.uniform_index != UINT32_MAX) {
			if (resource.uniform_index >= uniforms_out.size()) {
				return false;
			}
			auto uniform_view = view;
			if (uniform_view.buffer != nullptr) {
				uniform_view.range = std::min(
				    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
				    vk::DeviceSize {limits.maxUniformBufferRange});
			}
			uniforms_out[resource.uniform_index] = uniform_view;
		}
	}
	if (!ShaderRecompiler::IR::WriteSnapshotWords(layout, program.info.buffers, snapshot, shader_data_out)) {
		return false;
	}
	if (layout.stride_count != 0u) {
		for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
			const auto index = program.info.buffers[i].descriptor_index;
			if (index >= layout.stride_count || i >= snapshot.buffers.size() ||
			    !ShaderRecompiler::IR::HasRuntimeStride(program.info.buffers[i].packed_stride)) {
				continue;
			}
			ShaderBufferResource descriptor;
			std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
			shader_data_out[layout.StrideDword() + index] = ShaderRecompiler::IR::RuntimeStrideData(descriptor);
		}
	}
	for (uint32_t i = 0; i < layout.mip_stats_count; ++i) {
		const auto& resource = program.info.images[i];
		const auto& value    = snapshot.images[i];
		shader_data_out[layout.MipStatsDword() + i] =
		    !resource.heap && resource.table_capacity == 0u && value.dword_count >= 8u
		        ? LodStatsReport::ImageField(value.dwords.data())
		        : LodStatsReport::NoCounterFlag;
	}
	return true;
}

void RenderExecutor::UnbindThinImages() {
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto ref: m_bound_images) {
		auto* image = ref.Get(texture_cache.m_slot_images);
		if (image == nullptr) continue;
		if (image->is_stencil_copy && image->binding.shader_write) {
			texture_cache.FinishStencilStorageWrite(ref.id);
		}
		image->binding = {};
	}
	m_bound_images.clear();
}

void RenderExecutor::CommitThinDispatch(CommandBuffer& buffer, BoundDispatchEntry& bound,
                                        const HW::ComputeShaderInfo& cs_regs, const uint32_t (&groups)[3],
                                        uint64_t args_addr, bool cpu_args,
                                        const vk::DispatchIndirectCommand& indirect_args,
                                        std::span<const uint32_t> shader_data, std::span<const uint32_t> srt_override,
                                        std::span<const vk::DescriptorBufferInfo> buffer_override,
                                        std::span<const vk::DescriptorBufferInfo> uniform_override,
                                        std::span<const ShaderRecompiler::IR::GpuFlatLoad> gpu_flat_loads) {
	(void)cs_regs;
	EmitBoundImagesAndBarriers(buffer, bound.images, bound.touched_tick,
	                           vk::PipelineStageFlagBits2::eComputeShader);
	buffer.EndRendering();
	m_context.GetOcclusionQueries().WriteForReaders();

	const bool will_chain      = m_dispatch_chained && m_deferred_barrier;
	vk::Buffer dispatch_buffer = nullptr;
	uint64_t   dispatch_offset = 0;
	bool       args_synced     = false;
	if (args_addr != 0) {
		args_synced = RecordIndirectDispatchArgs(buffer, args_addr, cpu_args, indirect_args, 0,
		                                         bound.module->info.shader_hash, dispatch_buffer, dispatch_offset,
		                                         bound.writes && !will_chain, will_chain);
	}
	if (bound.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, vk::PipelineBindPoint::eCompute, bound.layout);
	}
	const auto                                                     heap_tick = m_context.GetCommandScheduler().CurrentTick();
	const std::array<std::span<const uint32_t>, 2>                 shader_data_spans {shader_data, {}};
	const std::array<std::span<const uint32_t>, 2>                 srt_overrides {srt_override, {}};
	const std::array<std::span<const vk::DescriptorBufferInfo>, 2> buffer_overrides {buffer_override, {}};
	const std::array<std::span<const vk::DescriptorBufferInfo>, 2>          uniform_overrides {uniform_override, {}};
	const std::array<std::span<const ShaderRecompiler::IR::GpuFlatLoad>, 2> flat_loads {gpu_flat_loads, {}};
	const std::array<vk::PipelineStageFlags, 2>                             flat_stages {
	    vk::PipelineStageFlagBits::eComputeShader, {}};
	CommitBoundSet(buffer, vk::PipelineBindPoint::eCompute, bound.layout, bound.set, shader_data_spans, srt_overrides,
	               buffer_overrides, uniform_overrides, flat_loads, flat_stages);
	if (bound.uses_image_heap && m_context.GetCommandScheduler().CurrentTick() != heap_tick) {
		m_context.GetImageHeap().Commit(buffer, vk::PipelineBindPoint::eCompute, bound.layout);
	}

	const auto vk_buffer = buffer.Handle();
	if (!bound.stage_push.uses_shader_data_buffer &&
	    bound.stage_push.start != ShaderRecompiler::IR::PushData::NoStart) {
		ShaderRecompiler::IR::PushData push;
		std::ranges::copy(shader_data, push.dwords.begin() + bound.stage_push.start);
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, sizeof(push), push.dwords.data());
	}

	auto& scheduler = m_context.GetCommandScheduler();
#if defined(ANYPS5_KYTY)
	scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), bound.module->info.shader_hash);
#endif
	const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
	if (!chained) {
		if (bound.writes && !args_synced) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
		if (args_addr != 0 && !args_synced) {
			const vk::MemoryBarrier2 barrier {
			    .srcStageMask  = vk::PipelineStageFlagBits2::eAllGraphics |
			                     vk::PipelineStageFlagBits2::eComputeShader |
			                     vk::PipelineStageFlagBits2::eTransfer,
			    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite,
			    .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect,
			    .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead};
			vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(barrier));
		}
	}
	if (GpuBreadcrumbs::PerOperation()) {
		GpuBreadcrumbs::NoteProgram(*bound.module);
	}
	if (bound.last_use != nullptr) *bound.last_use = PipelineCache::UseClock();
	Common::FrameProfile::NoteShader(bound.module->info.shader_hash);
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, bound.pipeline);
	m_context.NoteFirstGuestCommand(true);
	if (args_addr != 0) {
		vk_buffer.dispatchIndirect(dispatch_buffer, dispatch_offset);
	} else {
		vk_buffer.dispatch(groups[0], groups[1], groups[2]);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (bound.writes) {
		m_deferred_barrier            = true;
		m_deferred_barrier_queue      = m_guest_queue;
	}
	OwnThin().current->m_served   = true;
	if (!m_bound_images.empty()) {
		UnbindThinImages();
	}
}

bool RenderExecutor::TryThinResolvedDispatch(CommandBuffer& buffer, const HW::ComputeShaderInfo& cs_regs,
                                             const ShaderComputeInputInfo& input_info, const uint32_t (&groups)[3],
                                             uint32_t mode, bool async_compute, uint64_t args_addr, bool cpu_args,
                                             const vk::DispatchIndirectCommand& indirect_args) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr || op->m_dispatch_bound_ineligible || m_dispatch_resource_key == 0 ||
	    m_context.GetOcclusionQueries().Counting() || m_refused_fill.address != 0) {
		return false;
	}
	op->m_resolved_dispatch_key =
	    Thin::MakeResolvedDispatchKey(m_dispatch_resource_key, mode, async_compute, args_addr != 0);
	const auto          frame     = m_context.FrameNumber();
	BoundDispatchEntry* entry_ptr = nullptr;
	if (thin.last_resolved_dispatch_key != nullptr &&
	    *thin.last_resolved_dispatch_key == op->m_resolved_dispatch_key) {
		entry_ptr = thin.last_resolved_dispatch;
	} else if (const auto found = thin.resolved_dispatch_table.find(op->m_resolved_dispatch_key);
	           found != thin.resolved_dispatch_table.end()) {
		thin.last_resolved_dispatch_key = &found->first;
		thin.last_resolved_dispatch     = &found->second;
		entry_ptr                       = &found->second;
	}
	if (entry_ptr == nullptr || frame < entry_ptr->learned ||
	    frame - entry_ptr->learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_resolved_dispatch = true;
		return false;
	}
	auto& bound = *entry_ptr;
	if (bound.module != input_info.stage.module) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	if (args_addr != 0 && occlusion.MayPrepareRead(args_addr, sizeof(vk::DispatchIndirectCommand))) {
		return false;
	}
	auto&    texture_cache    = m_context.GetTextureCache();
	uint64_t images_epoch_pre = 0;
	uint64_t clear_epoch_pre  = 0;
	if (!bound.images.empty()) {
		images_epoch_pre = texture_cache.ImagesEpoch();
		clear_epoch_pre  = texture_cache.ColorClearEpoch();
		if (!ValidateBoundImages(bound.images, bound.image_set_epoch, false)) {
			op->m_learning_resolved_dispatch = true;
			return false;
		}
	}
	const auto& program  = input_info.stage.module->info;
	const auto& snapshot = *input_info.stage.resources;
	const auto& layout   = program.bindings;
	if (input_info.lds_storage || input_info.dispatch_thread_dimensions != bound.thread_dimensions) {
		return false;
	}
	if ((layout.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt))) != 0 &&
	    snapshot.flattened_srt.empty()) {
		return false;
	}

	CacheComputeDmaBases(input_info.stage);
	if (bound.uses_dma) {
		auto& buffer_cache = m_context.GetBufferCache();
		if (const auto* mirror = buffer_cache.GetGuestMirror(); mirror != nullptr) {
			for (uint32_t r = 0; r < program.info.buffers.size(); ++r) {
				const auto& resource = program.info.buffers[r];
				if (resource.descriptor_index == UINT32_MAX || r >= snapshot.buffers.size()) {
					continue;
				}
				const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[r]);
				const auto address    = descriptor.Base48();
				auto       size       = descriptor.GetSize();
				if (size != 0 && descriptor.Stride() == 0 && descriptor.OutOfBounds() == 2 && !resource.scalar) {
					size = std::max(size, uint64_t {resource.max_byte_extent});
				}
				if (address < BufferCache::CACHING_PAGESIZE || size == 0 || size >= (uint64_t {1} << 30u) ||
				    descriptor.NumRecords() == UINT32_MAX || !GuestRange {address, size}.Valid()) {
					continue;
				}
				if (mirror->Holds(address, size) && !mirror->Requested(address, size)) {
					buffer_cache.RequestDeviceRange(address, size);
				}
			}
		}
		m_context.CacheDmaBases(input_info.stage);
		const ShaderStageRuntime* const dma_stage = &input_info.stage;
		m_context.PrepareShaderBda(std::span {&dma_stage, 1}, bound.bda_writes);
	} else if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}

	auto& local_shader_data = thin.scratch_shader_data[0];
	auto& stage_buffers     = thin.scratch_buffers[0];
	auto& stage_uniforms    = thin.scratch_uniforms[0];
	auto& written_ranges    = thin.scratch_written_ranges;
	local_shader_data.clear();
	stage_buffers.clear();
	stage_uniforms.clear();
	written_ranges.clear();
	const std::span<const uint32_t> threads =
	    input_info.dispatch_thread_dimensions ? std::span<const uint32_t> {input_info.dispatch_threads_num}
	                                          : std::span<const uint32_t> {};
	const ShaderRecompiler::IR::BufferReachDispatch reach_dispatch {
	    .groups  = {groups[0], groups[1], groups[2]},
	    .threads = {input_info.threads_num[0], input_info.threads_num[1], input_info.threads_num[2]}};
	if (!PrepareThinStageResources(input_info.stage, {}, 0, 0, {}, threads, local_shader_data, stage_buffers,
	                               stage_uniforms, written_ranges, args_addr == 0 ? &reach_dispatch : nullptr) ||
	    local_shader_data.size() != bound.stage_push.shader_data.size()) {
		return false;
	}
	if (bound.set.stage_buffers_info_offset[0] != UINT32_MAX &&
	    stage_buffers.size() != bound.set.stage_buffers_count[0]) {
		return false;
	}
	if (bound.set.stage_uniforms_info_offset[0] != UINT32_MAX &&
	    stage_uniforms.size() != bound.set.stage_uniforms_count[0]) {
		return false;
	}
	for (const auto& [addr, sz]: written_ranges) {
		if (texture_cache.CoversMeta(addr, sz)) {
			op->m_learning_resolved_dispatch = true;
			return false;
		}
	}
	bool rebind_did_work = false;
	if (bound.uses_image_heap) {
		for (const auto& img: bound.images) {
			if (img.image_id) {
				BindImage(img.image_id, img.storage);
			}
		}
		rebind_did_work = m_context.GetImageHeap().Rebind(*this);
	}
	if (!bound.images.empty()) {
		const auto& limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
		const bool  can_overwrite_dispatch =
		    args_addr == 0 ||
		    (cpu_args && indirect_args.x <= std::max(limits[0], 1u) && indirect_args.y <= std::max(limits[1], 1u) &&
		     indirect_args.z <= std::max(limits[2], 1u));
		const ShaderRecompiler::IR::ComputeOverwriteDispatch overwrite_dispatch {
		    .groups                = args_addr == 0 ? std::array<uint32_t, 3> {groups[0], groups[1], groups[2]}
		                                            : std::array<uint32_t, 3> {indirect_args.x, indirect_args.y, indirect_args.z},
		    .threads               = {input_info.threads_num[0], input_info.threads_num[1], input_info.threads_num[2]},
		    .dispatch_threads      = {input_info.dispatch_threads_num[0], input_info.dispatch_threads_num[1],
		                              input_info.dispatch_threads_num[2]},
		    .use_thread_dimensions = args_addr == 0 && input_info.dispatch_thread_dimensions};
		const bool recheck_metadata = rebind_did_work ||
		                              texture_cache.ImagesEpoch() != images_epoch_pre ||
		                              texture_cache.ColorClearEpoch() != clear_epoch_pre;
		if (!ValidateBoundImages(bound.images, bound.image_set_epoch, true,
		                         can_overwrite_dispatch ? &overwrite_dispatch : nullptr, &snapshot.image_overwrites,
		                         recheck_metadata)) {
			if (!m_bound_images.empty()) {
				UnbindThinImages();
			}
			op->m_learning_resolved_dispatch = true;
			return false;
		}
	} else {
		bound.image_set_epoch = texture_cache.ImageSetEpoch();
	}
	for (const auto& [addr, sz]: written_ranges) {
		texture_cache.InvalidateMemoryFromGPU(addr, sz);
	}
	CommitThinDispatch(buffer, bound, cs_regs, groups, args_addr, cpu_args, indirect_args, local_shader_data,
	                   snapshot.flattened_srt, stage_buffers, stage_uniforms, snapshot.gpu_flat_loads);
	return true;
}

static bool ThinPushLayout(const ShaderRecompiler::IR::CompiledShaderInfo& program, std::span<const uint32_t> user_data,
                           const uint32_t (&dispatch_threads)[3], std::span<const uint32_t> shader_data,
                           uint64_t extent_address, Thin::PushPlan& plan) {
	if (!Thin::MakePushPlan(program, static_cast<uint32_t>(user_data.size()), plan)) {
		return false;
	}
	plan.extent_address = extent_address;
	ShaderRecompiler::IR::PushData packed;
	Thin::PackPushData(plan, user_data, dispatch_threads, packed);
	return Thin::SamePushData(plan, shader_data, packed);
}

void RenderExecutor::LearnThinDispatch(const ShaderComputeInputInfo& input_info, PipelineCache::Pipeline& pipeline,
                                       const PreparedBindings& bindings, const HW::ComputeShaderInfo& cs_regs,
                                       uint32_t mode, bool writes, bool indirect_writes) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	const bool was_learning          = std::exchange(op->m_learning, false);
	const bool was_learning_bound    = std::exchange(op->m_learning_bound, false);
	const bool was_learning_resolved = std::exchange(op->m_learning_resolved_dispatch, false);
	if (!was_learning && !was_learning_bound && !was_learning_resolved) {
		return;
	}
	const auto& program           = input_info.stage.module->info;
	constexpr uint32_t OrderedAppend = 1u << 3u;
	auto facts = Thin::DescribeProgram(program, *input_info.stage.resources, input_info.stage.module->specialization);
	facts.gpu_flat_loads =
	    facts.gpu_flat_loads ||
	    (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
	     !bindings.flattened_srt_known);
	Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
	facts.lds_storage          = input_info.lds_storage || bindings.shared_memory.buffer != nullptr;
	facts.write_targets        = facts.write_targets || indirect_writes;
	facts.ordered_append       = (mode & OrderedAppend) != 0 && program.info.uses_gds;
	facts.indirect_args_on_cpu = op->m_kind != Thin::OperationKind::Direct;
	facts.checked              = Config::WaveSplitCheckPeriod() != 0 && WaveSplitCheck::Candidate(input_info);
	Thin::DispatchEntry entry;
	auto&               plan = entry.plan;
	const auto user_sgprs = std::min<uint32_t>(cs_regs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX);
	facts.push_layout     = ThinPushLayout(program, std::span<const uint32_t> {cs_regs.cs_user_sgpr.value, user_sgprs},
	                                       input_info.dispatch_threads_num, bindings.shader_data,
	                                       m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress(), plan.push);
	entry.refusals         = Thin::Classify(facts);
	entry.bound_eligible   = Thin::CanServeBoundDispatch(facts);
	const bool program_has_reach = std::ranges::any_of(
	    program.info.buffers, [](const auto& buf) { return !buf.reach.empty(); });
	const bool has_color_meta = std::ranges::any_of(bindings.images, [](const auto& binding) {
	    return binding.desc.info.metadata.kind != ImageMetadataKind::None;
	});
	auto&      texture_cache   = m_context.GetTextureCache();
	const bool has_depth_image = std::ranges::any_of(bindings.images, [&](const auto& binding) {
		if (!binding.image_id) return false;
		const auto* img = texture_cache.m_slot_images.try_get(binding.image_id);
		return img != nullptr && img->info.IsDepth();
	});
	const bool gpu_written_reads = m_resolved_reads != nullptr &&
	                               (m_resolved_reads->MayHaveReadGpuWrites() || m_resolved_reads->ReadAroundGpuWrites());
	entry.resolved_only    = facts.image_heap || facts.gpu_flat_loads || program_has_reach || has_color_meta ||
	                         has_depth_image || gpu_written_reads || program.info.uses_dma ||
	                         !program.info.address_bases.empty() || !program.info.user_address_bases.empty();
	entry.learned          = m_context.FrameNumber();
	plan.pipeline          = pipeline.pipeline;
	plan.last_use          = &pipeline.last_use;
	plan.layout            = pipeline.pipeline_layout;
	plan.push_stages       = pipeline.push_stages;
	plan.thread_dimensions = input_info.dispatch_thread_dimensions;
	plan.writes            = writes;
	if (GpuBreadcrumbs::PerOperation()) plan.module = input_info.stage.module;
	else plan.shader_hash = program.shader_hash;
	if (was_learning) {
		thin.table.Learn(op->m_key, entry);
	}
	op->m_refusals = entry.refusals;

	if ((op->m_kind != Thin::OperationKind::Direct && op->m_kind != Thin::OperationKind::Indirect) ||
	    entry.refusals == 0 || !entry.bound_eligible) {
		return;
	}
	const bool reads_valid =
	    m_resolved_reads != nullptr && !m_resolved_reads->Failed() && !m_resolved_reads->HasDescriptorRefresh();
	if (!was_learning_resolved && !reads_valid) {
		return;
	}
	if (pipeline.split_sets || pipeline.uses_runtime_tables || pipeline.native_bindings ||
	    pipeline.pipeline == nullptr || (!pipeline.uses_push_descriptors && pipeline.descriptor_set_layout == nullptr)) {
		return;
	}
	const uint32_t non_heap_images = static_cast<uint32_t>(std::ranges::count_if(
	    program.info.images, [](const auto& image) { return !image.heap; }));
	if (!program.info.indexed_buffer_reads.empty() || bindings.images.size() != program.info.images.size() ||
	    non_heap_images > 64u || !bindings.table_images.empty() || !bindings.runtime_table_images.empty() ||
	    m_context.GetOcclusionQueries().Counting()) {
		return;
	}

	BoundDispatchEntry bound;
	bound.learned            = entry.learned;
	bound.args_addr          = input_info.indirect_args_address;
	bound.pipeline           = pipeline.pipeline;
	bound.last_use           = &pipeline.last_use;
	bound.layout             = pipeline.pipeline_layout;
	bound.push_stages        = pipeline.push_stages;
	bound.thread_dimensions  = input_info.dispatch_thread_dimensions;
	bound.writes             = writes;
	bound.uses_dma           = program.info.uses_dma;
	bound.bda_writes         = program.has_address_writes;
	bound.uses_hack_marks    =
	    !program.info.uses_dma &&
	    (program.bindings.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer))) != 0;
	bound.uses_image_heap    = pipeline.uses_image_heap || program.info.uses_image_heap;
	bound.module             = input_info.stage.module;
	bound.image_set_epoch    = texture_cache.ImageSetEpoch();
	bound.touched_tick       = texture_cache.m_gc_tick;
	bound.set.set_index      = 0u;
	bound.set.uses_push_descriptors = pipeline.uses_push_descriptors;
	bound.set.descriptor_set_layout = pipeline.descriptor_set_layout;

	std::vector<uint32_t>                 resolved_shader_data;
	std::vector<vk::DescriptorBufferInfo> resolved_buffers;
	std::vector<vk::DescriptorBufferInfo> resolved_uniforms;
	bool                                  has_reach = false;
	if (!CaptureStageResources(bindings, bound.buffers, bound.images, resolved_shader_data, resolved_buffers,
	                           resolved_uniforms, true, &has_reach, bound.uses_image_heap, true, true) ||
	    !Thin::MakeBoundDrawStagePush(program, resolved_shader_data, bound.stage_push) ||
	    !AppendStageToSet(bindings, 0u, resolved_buffers, resolved_uniforms, resolved_shader_data, bound.set)) {
		return;
	}
	if (!bound.set.writes_spec.empty() && !bound.set.uses_push_descriptors &&
	    bound.set.descriptor_set_layout == nullptr) {
		return;
	}

	const bool store_resolved = was_learning_resolved && m_dispatch_resource_key != 0 &&
	                            m_dispatch_resource_key == op->m_resolved_dispatch_key.resource_key;
	const bool store_bound = (was_learning || was_learning_bound) && reads_valid && !facts.gpu_flat_loads &&
	                         !bound.uses_dma && !bound.uses_image_heap && !has_reach && !has_color_meta &&
	                         !has_depth_image && !gpu_written_reads && m_resolved_reads->WordCount() <= 1024u &&
	                         program.info.address_bases.empty() && program.info.user_address_bases.empty();
	if ((store_bound || store_resolved) && TemplateCommitsSupported()) {
		BuildBoundSetTemplate(m_context.GetGraphics().device, m_commit_templates, vk::PipelineBindPoint::eCompute,
		                      bound.layout, bound.set);
	}
	if (store_bound) {
		const auto key = Thin::MakeBoundDispatchKey(
		    op->m_key, std::span<const uint32_t> {cs_regs.cs_user_sgpr.value, user_sgprs});
		if (thin.bound_table.size() >= BoundDispatchEntry::MaxEntries && !thin.bound_table.contains(key)) {
			thin.last_bound_key   = nullptr;
			thin.last_bound_entry = nullptr;
			thin.bound_table.clear();
		}
		if (store_resolved) {
			auto bound_copy = bound;
			bound_copy.reads = *m_resolved_reads;
			thin.bound_table.insert_or_assign(key, std::move(bound_copy));
		} else {
			bound.reads = *m_resolved_reads;
			thin.bound_table.insert_or_assign(key, std::move(bound));
		}
	}
	if (store_resolved) {
		if (thin.resolved_dispatch_table.size() >= BoundDispatchEntry::MaxEntries &&
		    !thin.resolved_dispatch_table.contains(op->m_resolved_dispatch_key)) {
			thin.last_resolved_dispatch_key = nullptr;
			thin.last_resolved_dispatch     = nullptr;
			thin.resolved_dispatch_table.clear();
		}
		thin.resolved_dispatch_table.insert_or_assign(op->m_resolved_dispatch_key, std::move(bound));
	}
}

bool RenderExecutor::ValidateBoundImages(
    std::vector<BoundImageSpec>& images, uint64_t& image_set_epoch, bool check_view,
    const ShaderRecompiler::IR::ComputeOverwriteDispatch*           overwrite_dispatch,
    const std::vector<ShaderRecompiler::IR::ProvenImageOverwrite>* live_overwrites,
    bool                                                            recheck_metadata) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto set_epoch     = texture_cache.ImageSetEpoch();
	if (images.empty()) {
		image_set_epoch = set_epoch;
		return true;
	}
	const bool set_moved     = image_set_epoch != set_epoch;
	if (!check_view) {
		for (auto& img: images) {
			if (!img.image_id) {
				if (set_moved && img.data_addr != 0 && img.data_size != 0 &&
				    TemplateRangeEpoch(img.data_addr, img.data_size) > image_set_epoch) {
					return false;
				}
				continue;
			}
			const auto* image = texture_cache.m_slot_images.try_get(img.image_id);
			if (image == nullptr || !image->registered || image->serial != img.image_serial ||
			    image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    (set_moved && TemplateRangeEpoch(img.data_addr, img.data_size) > image_set_epoch)) {
				return false;
			}
			if (img.has_color_meta) {
				const auto& meta_range = img.desc.info.metadata.range;
				if (!image->CoversColorMetadata(img.desc.info) ||
				    (set_moved && meta_range.size != 0 &&
				     TemplateRangeEpoch(meta_range.address, meta_range.size) > image_set_epoch) ||
				    !texture_cache.ColorClearSettled(img.desc, img.clear_memo)) {
					return false;
				}
			}
			if (img.is_depth) {
				const auto& meta_range = img.desc.info.metadata.range;
				if (texture_cache.HasPendingHtileClear(img.image_id, *image) ||
				    (set_moved && img.desc.info.metadata.kind == ImageMetadataKind::Htile && meta_range.size != 0 &&
				     TemplateRangeEpoch(meta_range.address, meta_range.size) > image_set_epoch)) {
					return false;
				}
			}
		}
		return true;
	}
	if (recheck_metadata) {
		for (auto& img: images) {
			if (!img.image_id) {
				continue;
			}
			const auto* image = texture_cache.m_slot_images.try_get(img.image_id);
			if (image == nullptr || !image->registered || image->serial != img.image_serial ||
			    image->binding.needs_rebind || image->binding.is_target || image->binding.force_general ||
			    image->is_depth_copy || image->is_stencil_copy || image->depth_id) {
				return false;
			}
			if (img.has_color_meta &&
			    (!image->CoversColorMetadata(img.desc.info) ||
			     !texture_cache.ColorClearSettled(img.desc, img.clear_memo))) {
				return false;
			}
			if (img.is_depth && texture_cache.HasPendingHtileClear(img.image_id, *image)) {
				return false;
			}
		}
	}
	for (size_t i = 0; i < images.size(); ++i) {
		auto& img = images[i];
		if (!img.image_id) {
			continue;
		}
		if (!img.storage && texture_cache.ImageVersion(img.image_id) == img.image_version) {
			continue;
		}
		if (img.storage &&
		    texture_cache.ConfirmStorageTexture(img.image_id, img.image_serial, img.image_version, img.image_view)) {
			img.image_version = texture_cache.ImageVersion(img.image_id);
			continue;
		}
		bool discard_contents = false;
		if (overwrite_dispatch != nullptr && img.storage && img.overwrite_root != UINT32_MAX) {
			const ShaderRecompiler::IR::ProvenImageOverwrite* matched = nullptr;
			if (live_overwrites != nullptr) {
				for (const auto& ow: *live_overwrites) {
					if (ow.resource == img.overwrite_root) {
						matched = &ow;
						break;
					}
				}
			} else if (img.has_overwrite) {
				matched = &img.overwrite;
			}
			if (matched != nullptr) {
				bool        aliased = false;
				const auto& dst_rng = img.desc.info.data;
				for (size_t j = 0; j < images.size(); ++j) {
					if (j == i || !images[j].image_id) {
						continue;
					}
					const auto& other_rng = images[j].desc.info.data;
					const bool  overlaps  = dst_rng.size != 0u && other_rng.size != 0u &&
					                       (dst_rng.address < other_rng.address
					                            ? other_rng.address - dst_rng.address < dst_rng.size
					                            : dst_rng.address - other_rng.address < other_rng.size);
					if (images[j].image_id == img.image_id || overlaps) {
						aliased = true;
						break;
					}
				}
				if (!aliased) {
					const auto* image = texture_cache.m_slot_images.try_get(img.image_id);
					if (image != nullptr && CanDiscardStorageImage(*image, img.desc, *matched, *overwrite_dispatch)) {
						discard_contents = true;
					}
				}
			}
		}
		const auto view = texture_cache.FindTexture(img.image_id, img.desc, discard_contents);
		if (view != img.image_view) {
			return false;
		}
		img.image_version = texture_cache.ImageVersion(img.image_id);
	}
	image_set_epoch = set_epoch;
	return true;
}

bool RenderExecutor::ValidateBoundStageResources(
    GuestReadLog& reads, const std::vector<BoundBufferSpec>& buffers, std::vector<BoundImageSpec>& images,
    uint64_t& image_set_epoch, const ShaderRecompiler::IR::ComputeOverwriteDispatch* overwrite_dispatch) {
	if (!reads.StillValid() || reads.HasDescriptorRefresh()) {
		return false;
	}
	if (buffers.empty()) {
		return ValidateBoundImages(images, image_set_epoch, true, overwrite_dispatch);
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	for (const auto& buf: buffers) {
		if (buf.address != 0 && buf.size != 0 && occlusion.MayPrepareRead(buf.address, buf.size)) {
			return false;
		}
	}
	if (!ValidateBoundImages(images, image_set_epoch, false)) {
		return false;
	}
	auto&          texture_cache       = m_context.GetTextureCache();
	const uint64_t images_epoch_before = texture_cache.ImagesEpoch();
	const uint64_t clear_epoch_before  = texture_cache.ColorClearEpoch();
	bool           called_obtain_range = false;
	auto&          buffer_cache        = m_context.GetBufferCache();
	const uint64_t gpu_gen_before      = buffer_cache.GpuWriteGeneration();
	const auto max_range          = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	const auto sync_buffer_view_gen = [&] {
		const auto cur_frame   = m_context.FrameNumber();
		const auto cur_mapping = m_context.MappingEpoch();
		const auto cur_backing = LibKernel::Memory::BackingEpoch();
		if (m_compute_buffer_view_gen == 0u || cur_frame != m_compute_buffer_view_frame ||
		    cur_mapping != m_compute_buffer_view_mapping || cur_backing != m_compute_buffer_view_backing) {
			if (++m_compute_buffer_view_gen == 0u) {
				std::fill(m_compute_buffer_views.begin(), m_compute_buffer_views.end(),
				          std::array<ComputeBufferView, 2> {});
				m_compute_buffer_view_way = {};
				m_compute_buffer_view_gen = 1u;
			}
			m_compute_buffer_view_frame   = cur_frame;
			m_compute_buffer_view_mapping = cur_mapping;
			m_compute_buffer_view_backing = cur_backing;
		}
	};
	sync_buffer_view_gen();
	{
		const BufferCache::ScopedUploadBatch upload_batch(buffer_cache);
		auto* const                          mirror     = buffer_cache.GetGuestMirror();
		auto*                                mirror_buf = buffer_cache.MirrorBuffer();
		for (const auto& buf: buffers) {
			vk::DescriptorBufferInfo actual {nullptr, 0, vk::WholeSize};
			if (buf.address != 0 && buf.size != 0) {
				const bool ro_eligible = !buf.written && mirror != nullptr && mirror_buf != nullptr &&
				                         buf.expected.buffer == mirror_buf->Handle() &&
				                         (!buf.formatted || buffer_cache.NoImageStartsAt(buf.address));
				if (ro_eligible && buf.cache_gen != 0u && buf.cache_gen == m_compute_buffer_view_gen) {
					buffer_cache.MaterializeWaitLabels(buf.address, buf.size);
					if (m_context.HasReplayedWrites()) {
						m_context.ApplyReplayedWrites(buf.address, buf.size);
					}
					mirror_buf             = buffer_cache.MirrorBuffer();
					const uint64_t cur_reg = buffer_cache.RegistrationEpoch();
					if (mirror_buf != nullptr && buf.expected.buffer == mirror_buf->Handle() &&
					    !mirror->HasSpoiled() && mirror->Starved() == 0 &&
					    (buf.registration == cur_reg ||
					     buffer_cache.RangeRegistrationUnchanged(buf.address, buf.size, buf.registration))) {
						buf.registration              = cur_reg;
						const uint64_t cur_global_cpu = RegionManager::GlobalCpuModificationEpoch();
						bool           cpu_clean      = buf.global_cpu_epoch == cur_global_cpu;
						if (!cpu_clean && !buffer_cache.IsRegionCpuDirty(buf.address, buf.size)) {
							const uint64_t mod_epoch = buffer_cache.CpuModificationEpoch(buf.address, buf.size);
							if (mod_epoch != 0u && buf.cpu_epoch == mod_epoch) {
								buf.global_cpu_epoch = cur_global_cpu;
								cpu_clean            = true;
							}
						}
						if (cpu_clean) {
							const uint64_t gpu_epoch = buffer_cache.GpuWriteGeneration();
							if (buf.gpu_epoch == gpu_epoch ||
							    buffer_cache.GpuUnwrittenSince(buf.gpu_epoch, buf.address, buf.size)) {
								mirror->Use(buf.address, buf.size);
								buf.gpu_epoch = gpu_epoch;
								++m_ro_buffer_cache_hits;
								continue;
							}
						}
					}
				}
				called_obtain_range = true;
				const auto [obtained, offset] = buffer_cache.ObtainRange(
				    buf.address, buf.size, buf.written, buf.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
				const auto aligned_offset = Common::AlignDown(offset, buf.alignment);
				const auto adjustment     = offset - aligned_offset;
				if (adjustment >= 256 || buf.size > max_range - adjustment) {
					return false;
				}
				actual = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset, buf.size + adjustment};
				if (actual != buf.expected) {
					return false;
				}
				const uint64_t insert_registration = buffer_cache.RegistrationEpoch();
				mirror_buf                         = buffer_cache.MirrorBuffer();
				if (!buf.written && mirror != nullptr && mirror_buf != nullptr &&
				    actual.buffer == mirror_buf->Handle() &&
				    (!buf.formatted || buffer_cache.NoImageStartsAt(buf.address))) {
					const uint64_t insert_global_cpu = RegionManager::GlobalCpuModificationEpoch();
					const uint64_t insert_cpu_epoch  = buffer_cache.CpuModificationEpoch(buf.address, buf.size);
					if (insert_cpu_epoch != 0u && !buffer_cache.IsRegionCpuDirty(buf.address, buf.size)) {
						buf.cache_gen        = m_compute_buffer_view_gen;
						buf.cpu_epoch        = insert_cpu_epoch;
						buf.global_cpu_epoch = insert_global_cpu;
						buf.gpu_epoch        = buffer_cache.GpuWriteGeneration();
						buf.registration     = insert_registration;
					}
				}
			} else if (actual != buf.expected) {
				return false;
			}
		}
	}
	const bool recheck_metadata =
	    called_obtain_range || texture_cache.ImagesEpoch() != images_epoch_before ||
	    texture_cache.ColorClearEpoch() != clear_epoch_before ||
	    buffer_cache.GpuWriteGeneration() != gpu_gen_before;
	return ValidateBoundImages(images, image_set_epoch, true, overwrite_dispatch, nullptr, recheck_metadata);
}

void RenderExecutor::EmitBoundImagesAndBarriers(CommandBuffer& buffer, std::vector<BoundImageSpec>& images,
                                                uint64_t& touched_tick, vk::PipelineStageFlags2 stages) {
	auto&           texture_cache = m_context.GetTextureCache();
	const auto      tick          = texture_cache.m_gc_tick;
	const bool      touch         = touched_tick != tick;
	Image::Barriers pending_barriers;
	const auto flush_barriers = [&] {
		if (!pending_barriers.empty()) {
			buffer.EndRendering();
			vk::DependencyInfo dependency {};
			dependency.setImageMemoryBarriers(pending_barriers);
			buffer.Handle().pipelineBarrier2(dependency);
			pending_barriers.clear();
		}
	};
	for (size_t i = 0; i < images.size(); ++i) {
		auto& img = images[i];
		if (!img.image_id) {
			continue;
		}
		auto* image = texture_cache.m_slot_images.try_get(img.image_id);
		if (!img.duplicate) {
			const auto access = img.storage
			                        ? (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite)
			                        : vk::AccessFlagBits2::eShaderRead;
			if (img.storage || !image->Settled(img.expected_layout, access)) {
				const bool already_queued = std::ranges::any_of(pending_barriers, [&](const auto& barrier) {
					return barrier.image == image->backing.image;
				});
				if (already_queued) {
					flush_barriers();
				}
				const auto transit_stages = img.storage
				                                ? stages
				                                : (vk::PipelineStageFlagBits2::eAllGraphics |
				                                   vk::PipelineStageFlagBits2::eComputeShader);
				const uint32_t ver_before = texture_cache.ImageVersion(img.image_id);
				(void)image->AppendBarriers(pending_barriers, img.expected_layout, access, transit_stages, img.range);
				if (!img.storage) {
					const uint32_t ver_after = texture_cache.ImageVersion(img.image_id);
					if (ver_after != ver_before) {
						for (auto& spec: images) {
							if (!spec.storage && spec.image_id == img.image_id && spec.image_version == ver_before) {
								spec.image_version = ver_after;
							}
						}
					}
				}
			}
		}
		if (touch) {
			image->tick_accessed_last = tick;
			texture_cache.TouchImage(*image);
		}
	}
	flush_barriers();
	touched_tick = tick;
}

bool RenderExecutor::CaptureStageResources(const PreparedBindings& bindings, std::vector<BoundBufferSpec>& buffers_out,
                                           std::vector<BoundImageSpec>& images_out,
                                           std::vector<uint32_t>& shader_data_out,
                                           std::vector<vk::DescriptorBufferInfo>& resolved_buffers_out,
                                           std::vector<vk::DescriptorBufferInfo>& resolved_uniforms_out,
                                           bool allow_stream_remap, bool* has_reach_out, bool allow_image_heap,
                                           bool allow_color_meta, bool allow_depth) {
	const auto& program       = bindings.runtime->module->info;
	const auto& graphics      = m_context.GetGraphics();
	const auto& limits        = graphics.GetPhysicalDeviceProperties().limits;
	auto&       texture_cache = m_context.GetTextureCache();
	auto&       buffer_cache  = m_context.GetBufferCache();
	const auto  stream_handle = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();

	if (bindings.buffer_sources.size() != bindings.buffers.size()) {
		return false;
	}
	shader_data_out.assign(bindings.shader_data.begin(), bindings.shader_data.end());
	resolved_buffers_out.assign(bindings.buffers.begin(), bindings.buffers.end());
	resolved_uniforms_out.assign(bindings.uniform_buffers.begin(), bindings.uniform_buffers.end());

	for (const auto& resource: program.info.buffers) {
		const auto slot = resource.descriptor_index;
		if (slot == UINT32_MAX) {
			continue;
		}
		if (!resource.proven_writes.empty() || slot >= resolved_buffers_out.size()) {
			return false;
		}
		if (program.stage == ShaderType::Compute && !resource.reach.empty()) {
			if (has_reach_out == nullptr) {
				return false;
			}
			*has_reach_out = true;
		}
		const auto& source = bindings.buffer_sources[slot];
		const auto alignment =
		    resource.uniform_index == UINT32_MAX
		        ? graphics.StorageMinAlignment()
		        : std::max<vk::DeviceSize>(graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
		auto expected = resolved_buffers_out[slot];
		if (expected.buffer == stream_handle) {
			if (!allow_stream_remap || resource.written || source.address == 0 || source.size == 0) {
				return false;
			}
			const auto [obtained, offset] = buffer_cache.ObtainRange(
			    source.address, source.size, false, resource.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
			const auto aligned_offset = Common::AlignDown(offset, alignment);
			const auto adjustment     = offset - aligned_offset;
			if (adjustment >= 256 || source.size > limits.maxStorageBufferRange - adjustment) {
				return false;
			}
			expected                   = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset,
			                                                       source.size + adjustment};
			resolved_buffers_out[slot] = expected;
			const auto& layout         = program.bindings;
			if (slot / 4u + layout.memory_offset_dword < layout.ClipPlaneDword()) {
				const auto dword = layout.memory_offset_dword + slot / 4u;
				const auto shift = (slot % 4u) * 8u;
				shader_data_out[dword] =
				    (shader_data_out[dword] & ~(0xffu << shift)) | (static_cast<uint32_t>(adjustment) << shift);
			}
			if (layout.MemorySizeDword() + slot < shader_data_out.size()) {
				shader_data_out[layout.MemorySizeDword() + slot] =
				    static_cast<uint32_t>(source.size + adjustment);
			}
			if (resource.uniform_index != UINT32_MAX) {
				if (resource.uniform_index >= resolved_uniforms_out.size()) {
					return false;
				}
				auto uniform_view  = expected;
				uniform_view.range = std::min(std::min<vk::DeviceSize>(uniform_view.range,
				                                                         ShaderRecompiler::IR::UniformBufferBytes),
				                              vk::DeviceSize {limits.maxUniformBufferRange});
				resolved_uniforms_out[resource.uniform_index] = uniform_view;
			}
		}
		buffers_out.push_back({.address   = source.address,
		                       .size      = source.size,
		                       .alignment = alignment,
		                       .slot      = slot,
		                       .written   = resource.written,
		                       .formatted = resource.formatted,
		                       .expected  = expected});
	}

	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		const auto& binding  = bindings.images[i];
		const auto& desc     = bindings.template_stage != nullptr && i < bindings.template_stage->images.size()
		                           ? bindings.template_stage->images[i].desc
		                           : binding.desc;
		if (resource.heap) {
			if (!allow_image_heap) {
				return false;
			}
			continue;
		}
		const bool color_meta = desc.info.metadata.kind == ImageMetadataKind::Dcc ||
		                        desc.info.metadata.kind == ImageMetadataKind::Cmask;
		const bool htile_meta = desc.info.metadata.kind == ImageMetadataKind::Htile;
		if (resource.table_capacity != 0u ||
		    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic || !binding.mip_views.empty() ||
		    resource.mip_count > 1u || desc.info.HasStencil() ||
		    (desc.info.metadata.kind != ImageMetadataKind::None &&
		     (!binding.image_id || (!(color_meta && allow_color_meta) && !(htile_meta && allow_depth))))) {
			return false;
		}
		const bool storage = resource.written;
		if (binding.image_id) {
			const auto* image = texture_cache.m_slot_images.try_get(binding.image_id);
			if (image == nullptr || !image->registered || image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->is_depth_copy || image->is_stencil_copy || image->depth_id) {
				return false;
			}
			const bool is_depth = image->info.IsDepth();
			if (is_depth) {
				const bool reads_stencil = image->info.HasStencil() &&
				                           desc.info.data.address >= image->info.stencil.address &&
				                           desc.info.data.End() <= image->info.stencil.End();
				if (!allow_depth || storage || reads_stencil || color_meta ||
				    texture_cache.HasPendingHtileClear(binding.image_id, *image) ||
				    (image->info.metadata.kind != ImageMetadataKind::None &&
				     image->info.metadata.kind != ImageMetadataKind::Htile)) {
					return false;
				}
			} else {
				if (image->info.HasStencil() || htile_meta) {
					return false;
				}
				const bool image_meta_ok =
				    color_meta
				        ? ((image->info.metadata.kind == ImageMetadataKind::None ||
				            image->info.metadata.kind == ImageMetadataKind::Dcc ||
				            image->info.metadata.kind == ImageMetadataKind::Cmask) &&
				           desc.info.data.address == image->info.data.address &&
				           image->CoversColorMetadata(desc.info))
				        : image->info.metadata.kind == ImageMetadataKind::None;
				if (!image_meta_ok) {
					return false;
				}
			}
			const bool shared_general = !allow_image_heap && !is_depth && !storage &&
			                            image->binding.force_general && binding.layout == vk::ImageLayout::eGeneral;
			const auto expected_layout =
			    (storage || shared_general) ? vk::ImageLayout::eGeneral : image->ReadLayout();
			if (binding.layout != expected_layout) {
				return false;
			}
			const auto& view = desc.view_info;
			for (const auto& prev: images_out) {
				if (prev.image_id == binding.image_id && prev.storage != storage) {
					if (allow_image_heap || is_depth || prev.expected_layout != vk::ImageLayout::eGeneral ||
					    expected_layout != vk::ImageLayout::eGeneral) {
						return false;
					}
					const bool levels_overlap = prev.range.base_level < view.base_level + view.level_count &&
					                            view.base_level < prev.range.base_level + prev.range.level_count;
					const bool layers_overlap = prev.range.base_layer < view.base_layer + view.layer_count &&
					                            view.base_layer < prev.range.base_layer + prev.range.layer_count;
					if (levels_overlap && layers_overlap) {
						return false;
					}
				}
			}
			uint32_t    overwrite_root = UINT32_MAX;
			bool        has_overwrite  = false;
			ShaderRecompiler::IR::ProvenImageOverwrite overwrite {};
			if (storage && program.stage == ShaderType::Compute &&
			    resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage && !resource.read &&
			    !resource.atomic &&
			    (resource.indirect_root == ShaderRecompiler::IR::ImageResource::NoIndirectImage ||
			     resource.indirect_mapping_offset == ShaderRecompiler::IR::RuntimeImageBank)) {
				overwrite_root = resource.indirect_root == ShaderRecompiler::IR::ImageResource::NoIndirectImage
				                     ? i
				                     : resource.indirect_root;
				if (bindings.runtime->resources != nullptr) {
					for (const auto& ow: bindings.runtime->resources->image_overwrites) {
						if (ow.resource == overwrite_root) {
							has_overwrite = true;
							overwrite     = ow;
							break;
						}
					}
				}
			}
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool duplicate = std::ranges::any_of(images_out, [&](const BoundImageSpec& prev) {
				return prev.image_id == binding.image_id && prev.range == range;
			});
			images_out.push_back({.image_id        = binding.image_id,
			                      .image_serial    = image->serial,
			                      .image_version   = texture_cache.ImageVersion(binding.image_id),
			                      .data_addr       = desc.info.data.address,
			                      .data_size       = desc.info.data.size,
			                      .image_view      = binding.image_view,
			                      .expected_layout = expected_layout,
			                      .range           = range,
			                      .storage         = storage,
			                      .has_color_meta  = color_meta,
			                      .is_depth        = is_depth,
			                      .duplicate       = duplicate,
			                      .overwrite_root  = overwrite_root,
			                      .has_overwrite   = has_overwrite,
			                      .overwrite       = overwrite,
			                      .desc            = desc});
		} else {
			images_out.push_back({.data_addr       = desc.info.data.address,
			                      .data_size       = desc.info.data.size,
			                      .expected_layout = vk::ImageLayout::eGeneral});
		}
	}
	return true;
}

bool RenderExecutor::AppendStageToSet(const PreparedBindings& bindings, uint32_t stage_slot,
                                      std::span<const vk::DescriptorBufferInfo> resolved_buffers,
                                      std::span<const vk::DescriptorBufferInfo> resolved_uniforms,
                                      std::span<const uint32_t> resolved_shader_data, BoundSetSpec& set) {
	const auto& program            = bindings.runtime->module->info;
	const auto& snapshot           = *bindings.runtime->resources;
	const auto& descriptors_layout = program.bindings;
	std::array<uint32_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
	for (auto mask = descriptors_layout.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index       = std::countr_zero(mask);
		const auto kind        = static_cast<BindingKind>(index);
		const auto count       = descriptors_layout.descriptor_counts[index];
		const auto binding_num = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
		const auto vk_type     = NativeDescriptorType(descriptors_layout, kind);
		if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) != ShaderRecompiler::IR::ImageResourceClass::None) {
			const auto start                                            = static_cast<uint32_t>(set.image_infos.size());
			image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = start;
			set.image_infos.resize(start + count);
			set.writes_spec.push_back(
			    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
		} else {
			switch (kind) {
				case BindingKind::Buffers: {
					const auto start = static_cast<uint32_t>(set.buffer_infos.size());
					if (resolved_buffers.size() != count) return false;
					set.stage_buffers_info_offset[stage_slot] = start;
					set.stage_buffers_count[stage_slot]       = count;
					set.buffer_infos.insert(set.buffer_infos.end(), resolved_buffers.begin(), resolved_buffers.end());
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::UniformBuffers: {
					const auto start = static_cast<uint32_t>(set.buffer_infos.size());
					if (resolved_uniforms.size() != count) return false;
					const auto& limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
					std::vector<uint8_t> covered(count, 0u);
					for (const auto& resource: program.info.buffers) {
						if (resource.uniform_index == UINT32_MAX) continue;
						if (resource.descriptor_index == UINT32_MAX ||
						    resource.descriptor_index >= resolved_buffers.size() ||
						    resource.uniform_index >= count) {
							return false;
						}
						auto expected = resolved_buffers[resource.descriptor_index];
						if (expected.buffer != nullptr) {
							expected.range = std::min(
							    std::min<vk::DeviceSize>(expected.range, ShaderRecompiler::IR::UniformBufferBytes),
							    vk::DeviceSize {limits.maxUniformBufferRange});
						}
						if (resolved_uniforms[resource.uniform_index] != expected) {
							return false;
						}
						covered[resource.uniform_index] = 1u;
					}
					if (descriptors_layout.flattened_srt_uniform_index != UINT32_MAX) {
						if (descriptors_layout.flattened_srt_uniform_index >= count) return false;
						set.stage_srt_uniform_info_offset[stage_slot] =
						    start + descriptors_layout.flattened_srt_uniform_index;
						covered[descriptors_layout.flattened_srt_uniform_index] = 1u;
					}
					for (const auto& view: resolved_uniforms) {
						if (view.range == 0) return false;
					}
					for (const uint8_t ok: covered) {
						if (ok == 0u) return false;
					}
					set.stage_uniforms_info_offset[stage_slot] = start;
					set.stage_uniforms_count[stage_slot]       = count;
					set.buffer_infos.insert(set.buffer_infos.end(), resolved_uniforms.begin(), resolved_uniforms.end());
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::FlattenedSrt: {
					if (count != 1u || snapshot.flattened_srt.empty()) return false;
					const auto start                      = static_cast<uint32_t>(set.buffer_infos.size());
					set.stage_srt_words[stage_slot]       = snapshot.flattened_srt;
					set.stage_srt_uniform[stage_slot]     = descriptors_layout.flattened_srt_uniform;
					set.stage_srt_info_offset[stage_slot] = start;
					set.buffer_infos.push_back(bindings.flattened_srt);
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::ShaderData: {
					if (count != 1u || resolved_shader_data.empty()) return false;
					const auto start                              = static_cast<uint32_t>(set.buffer_infos.size());
					set.stage_shader_data_info_offset[stage_slot] = start;
					set.buffer_infos.push_back(bindings.shader_data_buffer);
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::MipStats: {
					if (count != 1u) return false;
					const auto  start                     = static_cast<uint32_t>(set.buffer_infos.size());
					const auto& counters                  = m_context.GetLodStats().CounterBuffer();
					set.stage_mip_stats_info_offset[stage_slot] = start;
					set.buffer_infos.push_back({counters.Handle(), 0, counters.Size()});
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::FaultBuffer: {
					if (count != 1u) return false;
					const auto  start                         = static_cast<uint32_t>(set.buffer_infos.size());
					const auto* fault                         = m_context.GetBufferCache().GetFaultBuffer();
					set.stage_fault_buffer_info_offset[stage_slot] = start;
					set.buffer_infos.push_back({fault->Handle(), 0, fault->Size()});
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::Samplers: {
					const auto start = static_cast<uint32_t>(set.image_infos.size());
					if (bindings.samplers.size() != count) return false;
					for (const auto sampler: bindings.samplers) {
						set.image_infos.push_back({sampler, nullptr, vk::ImageLayout::eUndefined});
					}
					set.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
					break;
				}
				default: return false;
			}
		}
	}
	if (set.stage_srt_uniform_info_offset[stage_slot] != UINT32_MAX && set.stage_srt_words[stage_slot].empty()) {
		return false;
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		if (resource.heap) continue;
		const auto  kind     = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
		const auto  start    = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] + resource.descriptor_index;
		if (start >= set.image_infos.size()) return false;
		set.image_infos[start] = MakeImageInfo(bindings.images[i], 0u);
	}
	return true;
}

void RenderExecutor::CommitBoundSet(
    CommandBuffer& buffer, vk::PipelineBindPoint bind_point, vk::PipelineLayout layout, const BoundSetSpec& set,
    const std::array<std::span<const uint32_t>, 2>&                          stage_shader_data,
    const std::array<std::span<const uint32_t>, 2>&                          stage_srt_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>&          stage_buffer_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>&          stage_uniform_overrides,
    const std::array<std::span<const ShaderRecompiler::IR::GpuFlatLoad>, 2>& stage_gpu_flat_loads,
    const std::array<vk::PipelineStageFlags, 2>&                             stage_gpu_flat_stages) {
	if (set.writes_spec.empty()) {
		return;
	}
	bool needs_buffer_patch = false;
	for (uint32_t slot = 0; slot < 2u; ++slot) {
		const bool has_srt_binding =
		    set.stage_srt_info_offset[slot] != UINT32_MAX ||
		    set.stage_srt_uniform_info_offset[slot] != UINT32_MAX;
		if ((!stage_buffer_overrides[slot].empty() && set.stage_buffers_info_offset[slot] != UINT32_MAX) ||
		    (!stage_uniform_overrides[slot].empty() && set.stage_uniforms_info_offset[slot] != UINT32_MAX) ||
		    (has_srt_binding && (!stage_srt_overrides[slot].empty() || !set.stage_srt_words[slot].empty())) ||
		    set.stage_shader_data_info_offset[slot] != UINT32_MAX ||
		    set.stage_mip_stats_info_offset[slot] != UINT32_MAX ||
		    set.stage_fault_buffer_info_offset[slot] != UINT32_MAX) {
			needs_buffer_patch = true;
			break;
		}
	}
	if (set.update_template != nullptr) {
		alignas(8) std::array<uint8_t, 1024> stack_tpl;
		const size_t                         tpl_size = set.template_data.size();
		const void*                          tpl_ptr  = set.template_data.data();
		if (needs_buffer_patch) {
			uint8_t* local_tpl;
			if (tpl_size <= stack_tpl.size()) {
				local_tpl = stack_tpl.data();
			} else {
				m_commit_data.resize(tpl_size);
				local_tpl = m_commit_data.data();
			}
			std::memcpy(local_tpl, set.template_data.data(), tpl_size);
			auto&       buffer_cache = m_context.GetBufferCache();
			const auto& limits       = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
			const auto  stream       = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
			for (uint32_t slot = 0; slot < 2u; ++slot) {
				if (!stage_buffer_overrides[slot].empty() && set.stage_buffers_tpl_offset[slot] != UINT32_MAX) {
					std::memcpy(local_tpl + set.stage_buffers_tpl_offset[slot],
					            stage_buffer_overrides[slot].data(), stage_buffer_overrides[slot].size_bytes());
				}
				if (!stage_uniform_overrides[slot].empty() && set.stage_uniforms_tpl_offset[slot] != UINT32_MAX) {
					std::memcpy(local_tpl + set.stage_uniforms_tpl_offset[slot],
					            stage_uniform_overrides[slot].data(), stage_uniform_overrides[slot].size_bytes());
				}
				const bool has_srt_binding =
				    set.stage_srt_tpl_offset[slot] != UINT32_MAX ||
				    set.stage_srt_uniform_tpl_offset[slot] != UINT32_MAX;
				if (has_srt_binding) {
					const std::span<const uint32_t> srt_words =
					    !stage_srt_overrides[slot].empty() ? stage_srt_overrides[slot]
					                                       : std::span<const uint32_t> {set.stage_srt_words[slot]};
					if (!srt_words.empty()) {
						const auto bytes  = srt_words.size_bytes();
						const auto offset = buffer_cache.StreamUpload(srt_words.data(), bytes, 256);
						if (!stage_gpu_flat_loads[slot].empty()) {
							CopyGpuFlatLoads(m_context, {stream, offset, bytes}, stage_gpu_flat_loads[slot],
							                 stage_gpu_flat_stages[slot]);
						}
						const vk::DescriptorBufferInfo srt_view {
						    stream, offset,
						    set.stage_srt_uniform[slot] ? std::min<vk::DeviceSize>(bytes, limits.maxUniformBufferRange)
						                                : bytes};
						if (set.stage_srt_tpl_offset[slot] != UINT32_MAX) {
							std::memcpy(local_tpl + set.stage_srt_tpl_offset[slot], &srt_view, sizeof(srt_view));
						}
						if (set.stage_srt_uniform_tpl_offset[slot] != UINT32_MAX) {
							auto uniform_view  = srt_view;
							uniform_view.range = std::min(
							    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
							    vk::DeviceSize {limits.maxUniformBufferRange});
							std::memcpy(local_tpl + set.stage_srt_uniform_tpl_offset[slot], &uniform_view,
							            sizeof(uniform_view));
						}
					}
				}
				if (set.stage_shader_data_tpl_offset[slot] != UINT32_MAX) {
					const auto bytes  = stage_shader_data[slot].size_bytes();
					const auto offset = buffer_cache.StreamUpload(stage_shader_data[slot].data(), bytes, 256);
					const vk::DescriptorBufferInfo view {stream, offset, bytes};
					std::memcpy(local_tpl + set.stage_shader_data_tpl_offset[slot], &view, sizeof(view));
				}
				if (set.stage_mip_stats_tpl_offset[slot] != UINT32_MAX) {
					const auto&                    counters = m_context.GetLodStats().CounterBuffer();
					const vk::DescriptorBufferInfo view {counters.Handle(), 0, counters.Size()};
					std::memcpy(local_tpl + set.stage_mip_stats_tpl_offset[slot], &view, sizeof(view));
				}
				if (set.stage_fault_buffer_tpl_offset[slot] != UINT32_MAX) {
					const auto*                    fault = buffer_cache.GetFaultBuffer();
					const vk::DescriptorBufferInfo view {fault->Handle(), 0, fault->Size()};
					std::memcpy(local_tpl + set.stage_fault_buffer_tpl_offset[slot], &view, sizeof(view));
				}
			}
			tpl_ptr = local_tpl;
		}
		const auto vk_buffer = buffer.Handle();
		if (set.uses_push_descriptors) {
			vk_buffer.pushDescriptorSetWithTemplateKHR(set.update_template, layout, set.set_index, tpl_ptr, tpl_size);
		} else {
			const auto dst_set = m_context.GetDescriptorHeap().Commit(set.descriptor_set_layout);
			vk_buffer.updateWithTemplateAndBindDescriptorSet(m_context.GetGraphics().device, set.update_template,
			                                                 bind_point, layout, set.set_index, dst_set,
			                                                 tpl_ptr, tpl_size);
		}
		return;
	}
	std::array<vk::DescriptorBufferInfo, 32> stack_buffers;
	std::vector<vk::DescriptorBufferInfo>    heap_buffers;
	const vk::DescriptorBufferInfo*          buffer_data = set.buffer_infos.data();
	if (needs_buffer_patch) {
		auto&                     buffer_cache = m_context.GetBufferCache();
		const auto&               limits       = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
		const auto                stream       = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
		const size_t              n = set.buffer_infos.size();
		vk::DescriptorBufferInfo* local_buffers;
		if (n <= stack_buffers.size()) {
			local_buffers = stack_buffers.data();
		} else {
			heap_buffers.resize(n);
			local_buffers = heap_buffers.data();
		}
		std::copy_n(set.buffer_infos.data(), n, local_buffers);
		for (uint32_t slot = 0; slot < 2u; ++slot) {
			if (!stage_buffer_overrides[slot].empty() && set.stage_buffers_info_offset[slot] != UINT32_MAX) {
				std::ranges::copy(stage_buffer_overrides[slot],
				                  local_buffers + set.stage_buffers_info_offset[slot]);
			}
			if (!stage_uniform_overrides[slot].empty() && set.stage_uniforms_info_offset[slot] != UINT32_MAX) {
				std::ranges::copy(stage_uniform_overrides[slot],
				                  local_buffers + set.stage_uniforms_info_offset[slot]);
			}
			const bool has_srt_binding =
			    set.stage_srt_info_offset[slot] != UINT32_MAX ||
			    set.stage_srt_uniform_info_offset[slot] != UINT32_MAX;
			if (has_srt_binding) {
				const std::span<const uint32_t> srt_words =
				    !stage_srt_overrides[slot].empty() ? stage_srt_overrides[slot]
				                                       : std::span<const uint32_t> {set.stage_srt_words[slot]};
				if (!srt_words.empty()) {
					const auto bytes  = srt_words.size_bytes();
					const auto offset = buffer_cache.StreamUpload(srt_words.data(), bytes, 256);
					if (!stage_gpu_flat_loads[slot].empty()) {
						CopyGpuFlatLoads(m_context, {stream, offset, bytes}, stage_gpu_flat_loads[slot],
						                 stage_gpu_flat_stages[slot]);
					}
					const vk::DescriptorBufferInfo srt_view {
					    stream, offset,
					    set.stage_srt_uniform[slot] ? std::min<vk::DeviceSize>(bytes, limits.maxUniformBufferRange) : bytes};
					if (set.stage_srt_info_offset[slot] != UINT32_MAX) {
						local_buffers[set.stage_srt_info_offset[slot]] = srt_view;
					}
					if (set.stage_srt_uniform_info_offset[slot] != UINT32_MAX) {
						auto uniform_view  = srt_view;
						uniform_view.range = std::min(
						    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
						    vk::DeviceSize {limits.maxUniformBufferRange});
						local_buffers[set.stage_srt_uniform_info_offset[slot]] = uniform_view;
					}
				}
			}
			if (set.stage_shader_data_info_offset[slot] != UINT32_MAX) {
				const auto bytes  = stage_shader_data[slot].size_bytes();
				const auto offset = buffer_cache.StreamUpload(stage_shader_data[slot].data(), bytes, 256);
				local_buffers[set.stage_shader_data_info_offset[slot]] = {stream, offset, bytes};
			}
			if (set.stage_mip_stats_info_offset[slot] != UINT32_MAX) {
				const auto& counters                                  = m_context.GetLodStats().CounterBuffer();
				local_buffers[set.stage_mip_stats_info_offset[slot]] = {counters.Handle(), 0, counters.Size()};
			}
			if (set.stage_fault_buffer_info_offset[slot] != UINT32_MAX) {
				const auto* fault                                        = buffer_cache.GetFaultBuffer();
				local_buffers[set.stage_fault_buffer_info_offset[slot]] = {fault->Handle(), 0, fault->Size()};
			}
		}
		buffer_data = local_buffers;
	}
	std::array<vk::WriteDescriptorSet, 16> stack_writes;
	std::vector<vk::WriteDescriptorSet>    heap_writes;
	const size_t                           write_count = set.writes_spec.size();
	vk::WriteDescriptorSet*                writes_data;
	if (write_count <= stack_writes.size()) {
		writes_data = stack_writes.data();
	} else {
		heap_writes.resize(write_count);
		writes_data = heap_writes.data();
	}
	vk::DescriptorSet dst_set = nullptr;
	if (!set.uses_push_descriptors) {
		dst_set = m_context.GetDescriptorHeap().Commit(set.descriptor_set_layout);
	}
	for (size_t i = 0; i < write_count; ++i) {
		const auto& spec           = set.writes_spec[i];
		auto&       write          = writes_data[i];
		write                      = {};
		write.dstSet               = dst_set;
		write.dstBinding           = spec.binding;
		write.descriptorCount      = spec.count;
		write.descriptorType       = spec.type;
		if (spec.is_image) {
			write.pImageInfo = set.image_infos.data() + spec.offset;
		} else {
			write.pBufferInfo = buffer_data + spec.offset;
		}
	}
	const auto vk_buffer = buffer.Handle();
	if (set.uses_push_descriptors) {
		vk_buffer.pushDescriptorSetKHR(bind_point, layout, set.set_index, static_cast<uint32_t>(write_count),
		                               writes_data);
	} else {
		vk_buffer.updateAndBindDescriptorSet(m_context.GetGraphics().device, bind_point, layout, set.set_index,
		                                     dst_set, static_cast<uint32_t>(write_count), writes_data);
	}
}

namespace {

uint64_t CachedContextKey(uint64_t context_id, const HW::Context& hw, uint64_t& last_id, uint64_t& last_key) {
	if (context_id != 0 && context_id == last_id) {
		return last_key;
	}
	const auto key = DrawContextKey(hw);
	last_id        = context_id;
	last_key       = key;
	return key;
}

uint64_t CachedUserConfigKey(uint64_t ucfg_id, const HW::UserConfig& ucfg, uint64_t& last_id, uint64_t& last_key) {
	if (ucfg_id != 0 && ucfg_id == last_id) {
		return last_key;
	}
	const auto key = DrawUserConfigKey(ucfg);
	last_id        = ucfg_id;
	last_key       = key;
	return key;
}

uint64_t ComputeVertexLayoutHash(const ShaderVertexInputInfo& vertex_input) {
	std::array<uint32_t, 2 + 2 * ShaderVertexInputInfo::RES_MAX * 2> layout {};
	size_t                                                           count      = 0;
	const auto buffers    = std::clamp(vertex_input.buffers_num, 0, ShaderVertexInputInfo::RES_MAX);
	const auto attributes = std::clamp(vertex_input.resources_num, 0, ShaderVertexInputInfo::RES_MAX);
	layout[count++]       = static_cast<uint32_t>(buffers);
	layout[count++]       = static_cast<uint32_t>(attributes);
	for (int binding = 0; binding < buffers; binding++) {
		layout[count++] = vertex_input.buffers[binding].stride;
		layout[count++] = vertex_input.buffers[binding].fetch_index;
	}
	for (int attribute = 0; attribute < attributes; attribute++) {
		const auto binding = vertex_input.resources_dst[attribute].buffer_index;
		const auto base    = binding >= 0 && binding < buffers ? vertex_input.buffers[binding].addr : 0;
		layout[count++]    = static_cast<uint32_t>(vertex_input.resources[attribute].Base48() - base);
		layout[count++]    = static_cast<uint32_t>(binding);
	}
	const auto hash = XXH3_64bits(layout.data(), count * sizeof(uint32_t));
	return hash != 0 ? hash : 1u;
}

static void ObtainThinIndirectBuffers(BufferCache& buffer_cache, const DrawIndirectArgs& indirect, bool indexed,
                                      std::pair<Buffer*, uint64_t>& args_buffer,
                                      std::pair<Buffer*, uint64_t>& count_buffer) {
	if (indirect.address == 0) {
		return;
	}
	const auto size = static_cast<uint64_t>(indirect.count - 1u) * indirect.stride +
	                  (indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand));
	args_buffer = buffer_cache.ObtainRange(indirect.address, size, false);
	EXIT_IF((args_buffer.second & 3u) != 0);
	if (indirect.count_address != 0) {
		count_buffer = buffer_cache.ObtainRange(indirect.count_address, sizeof(uint32_t), false);
		EXIT_IF(count_buffer.first == nullptr || (count_buffer.second & 3u) != 0);
	}
}

static bool OcclusionFreeIndirect(const OcclusionQueries& occlusion, const DrawIndirectArgs& indirect, bool indexed) {
	if (indirect.address == 0) {
		return true;
	}
	const auto size = static_cast<uint64_t>(indirect.count - 1u) * indirect.stride +
	                  (indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand));
	if (occlusion.MayPrepareRead(indirect.address, size)) {
		return false;
	}
	return indirect.count_address == 0 || !occlusion.MayPrepareRead(indirect.count_address, sizeof(uint32_t));
}

}

void RenderExecutor::CommitThinDraw(
    CommandBuffer& buffer, BoundDrawEntry& bound, const RenderState& rendering, bool targets_acquired,
    const DrawCallInfo& draw, const PreparedVertexBuffers& vertex_bindings, vk::Buffer index_vk_buffer,
    vk::DeviceSize index_offset, vk::IndexType index_type, std::pair<Buffer*, uint64_t> args_buffer,
    std::pair<Buffer*, uint64_t> count_buffer, const DrawIndirectArgs& indirect,
    const std::array<std::span<const uint32_t>, 2>&                          stage_data_spans,
    const std::array<std::span<const uint32_t>, 2>&                          stage_srt_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>&          stage_buffer_overrides,
    const std::array<std::span<const vk::DescriptorBufferInfo>, 2>&          stage_uniform_overrides,
    int32_t vertex_offset, uint32_t emit_instance,
    const std::array<std::span<const ShaderRecompiler::IR::GpuFlatLoad>, 2>& stage_gpu_flat_loads,
    const std::array<vk::PipelineStageFlags, 2>&                             stage_gpu_flat_stages) {
	const auto& ucfg = buffer.GetUserConfig();

	if (!targets_acquired) {
		CommitThinTargets(rendering, bound.target_count,
		                  std::span {bound.target_layouts.data(), bound.target_count},
		                  std::span {bound.target_access.data(), bound.target_count});
	}
	EmitBoundImagesAndBarriers(buffer, bound.images, bound.touched_tick,
	                           vk::PipelineStageFlagBits2::eAllGraphics);
	if (bound.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, vk::PipelineBindPoint::eGraphics, bound.layout);
	}

	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& stage = bound.stage_push[s];
		if (!stage.uses_shader_data_buffer && stage.start != ShaderRecompiler::IR::PushData::NoStart) {
			std::ranges::copy(stage_data_spans[s], push_data.dwords.begin() + stage.start);
			has_push_data = true;
		}
	}

	m_context.GetOcclusionQueries().WriteForReaders();
	auto&      scheduler = m_context.GetCommandScheduler();
	auto       tick      = scheduler.CurrentTick();
	const auto heap_tick = tick;
	for (uint32_t pass = 0; pass < 2u; ++pass) {
		bool rotated = false;
		for (uint32_t i = 0; i < bound.set_count; ++i) {
			CommitBoundSet(buffer, vk::PipelineBindPoint::eGraphics, bound.layout, bound.sets[i], stage_data_spans,
			               stage_srt_overrides, stage_buffer_overrides, stage_uniform_overrides,
			               stage_gpu_flat_loads, stage_gpu_flat_stages);
			const auto now_tick = scheduler.CurrentTick();
			if (now_tick != tick) {
				tick = now_tick;
				if (i > 0u) {
					rotated = true;
					break;
				}
			}
		}
		if (!rotated) {
			break;
		}
	}
	if (bound.uses_image_heap && scheduler.CurrentTick() != heap_tick) {
		m_context.GetImageHeap().Commit(buffer, vk::PipelineBindPoint::eGraphics, bound.layout);
	}
	const auto vk_buffer = buffer.Handle();
	if (vertex_bindings.count != 0) {
		vk_buffer.bindVertexBuffers2(0, vertex_bindings.count, vertex_bindings.buffers.data(),
		                             vertex_bindings.offsets.data(), vertex_bindings.sizes.data(), nullptr);
	}
	if (index_vk_buffer != nullptr) {
		vk_buffer.bindIndexBuffer(index_vk_buffer, index_offset, index_type);
	}
	if (bound.has_object_id) {
		push_data.dwords[0] = ucfg.GetObjectId();
	}
	if (bound.has_ancillary) {
		push_data.dwords[ShaderRecompiler::IR::PushData::AncillaryDrawDword] = bound.ancillary_prim_type;
	}
	const auto draw_dwords =
	    ShaderRecompiler::IR::PushData::GraphicsDrawDwords(false, bound.has_object_id, bound.has_ancillary);
	if (has_push_data) {
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, sizeof(push_data), push_data.dwords.data());
	} else if (draw_dwords != 0) {
		vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, draw_dwords * sizeof(uint32_t),
		                        push_data.dwords.data());
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	UpdateGraphicsDynamicStateValues(buffer, dynamic_state, bound.indexed_viewports, m_draw_targets->depth,
	                                 rendering);
	dynamic_state.SetAttachmentFeedbackLoopAspects(bound.feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);
	dynamic_state.MoveGeneration();

	if (bound.shader_write_stages && !buffer.HasPendingShaderWrites()) {
		buffer.EndRendering();
		ShaderWriteHazardBarrier(vk_buffer, bound.shader_write_stages);
	}
	if (GpuBreadcrumbs::PerOperation()) {
		for (uint32_t s = 0; s < bound.stage_count; ++s) {
			const auto& module = *bound.modules[s];
			GpuBreadcrumbs::NoteProgram(
			    bound.ps_plain && module.info.stage == ShaderType::Pixel && module.plain ? *module.plain : module);
		}
	}
	buffer.BeginRendering(rendering);
	if (bound.last_use != nullptr) *bound.last_use = PipelineCache::UseClock();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, bound.pipeline);
	m_context.NoteFirstGuestCommand(false);

	if (args_buffer.first == nullptr) {
		EmitDrawPrimitives(ucfg, vk_buffer, draw, vertex_offset, emit_instance);
	} else {
		EmitIndirectDrawPrimitives(vk_buffer, draw.indexed, args_buffer, count_buffer, indirect.count,
		                           indirect.stride);
	}
	if (Common::FrameProfile::On() &&
	    std::any_of(bound.modules.begin(), bound.modules.begin() + bound.stage_count,
	                [](const ShaderModule* module) { return module->info.bindings.generic_graphics; })) {
		Common::FrameProfile::Count(Common::FrameProfile::Counter::GenericServed);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);
	if (bound.shader_write_stages) {
		buffer.DeferShaderWriteBarrier(bound.shader_write_stages);
		m_shader_write_queue    = m_guest_queue;
		m_shader_write_deferred = true;
	}
	OwnThin().current->m_served = true;
}

bool RenderExecutor::TryThinDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawIndexBufferSource& index_source, DrawOffsetSource offset_source,
                                 int32_t base_vertex, bool primitive_restart_enable,
                                 const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return false;
	}
	const auto& ucfg = buffer.GetUserConfig();
	const auto& hw   = buffer.GetRegisters();
	const auto& sh   = buffer.GetShaders();
	const auto& vs   = sh.GetVs();
	const auto  hint_tag = Thin::DrawHintTag(vs.es_regs.data_addr, sh.GetPs().ps_regs.data_addr);
	bool        hint_hit = false;
	struct HintGuard {
		Thin::HintTable<4096>& table;
		uint64_t               tag;
		bool&                  hit;
		~HintGuard() { table.Note(tag, hit); }
	} const hint_guard {m_thin_draw_hints, hint_tag, hint_hit};
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return false;
	}
	op->m_draw_offset_source = static_cast<uint8_t>(offset_source);
	op->m_draw_restart       = primitive_restart_enable;
	if (thin.draw_table.empty() ||
	    !BloomMayContain(thin.draw_shader_bloom, DrawShaderBloomHash(vs.es_regs.data_addr, sh.GetPs().ps_regs.data_addr))) {
		op->m_learning_bound_draw = true;
		return false;
	}
	const auto ctx_key  = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
	const auto ucfg_key = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id, thin.last_user_config_key);
	op->m_draw_key.emplace(Thin::MakeBoundDrawKey(sh, ShaderMapGeneration(), ctx_key, ucfg_key,
	                                              static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed,
	                                              index_source.guest_element_size, primitive_restart_enable,
	                                              static_cast<uint32_t>(offset_source), indirect.address != 0,
	                                              indirect.offsets));
	const auto      frame     = m_context.FrameNumber();
	BoundDrawEntry* entry_ptr = nullptr;
	if (thin.last_draw_key != nullptr && *thin.last_draw_key == *op->m_draw_key) {
		entry_ptr = thin.last_draw_entry;
	} else if (const auto found = thin.draw_table.find(*op->m_draw_key); found != thin.draw_table.end()) {
		thin.last_draw_key   = &found->first;
		thin.last_draw_entry = &found->second;
		entry_ptr            = &found->second;
	}
	if (entry_ptr == nullptr || frame < entry_ptr->learned ||
	    frame - entry_ptr->learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_bound_draw = true;
		return false;
	}
	auto&      bound = *entry_ptr;
	const auto& vp   = hw.GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left || vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    !bound.vertex_writes) {
		op->m_served = true;
		hint_hit     = true;
		return true;
	}
	if (m_context.GetOcclusionQueries().Counting()) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	for (const auto& vr: bound.vertex_ranges) {
		if (occlusion.MayPrepareRead(vr.base_address, vr.size)) {
			return false;
		}
	}
	if (draw.indexed && index_source.size != 0 &&
	    occlusion.MayPrepareRead(index_source.address, index_source.size)) {
		return false;
	}
	if (!OcclusionFreeIndirect(occlusion, indirect, draw.indexed)) {
		return false;
	}
	if (!ValidateBoundStageResources(bound.reads, bound.buffers, bound.images, bound.image_set_epoch)) {
		op->m_learning_bound_draw = true;
		return false;
	}

	auto& buffer_cache = m_context.GetBufferCache();
	std::array<vk::Buffer, 16>     range_buffers {};
	std::array<vk::DeviceSize, 16> range_offsets {};
	if (bound.vertex_ranges.size() > range_buffers.size()) {
		return false;
	}
	PreparedVertexBuffers vertex_bindings {};
	vk::Buffer            index_vk_buffer = nullptr;
	vk::DeviceSize        index_offset    = 0;
	vk::IndexType         index_type      = vk::IndexType::eUint16;
	{
		const BufferCache::ScopedUploadBatch upload_batch(buffer_cache);
		for (size_t i = 0; i < bound.vertex_ranges.size(); ++i) {
			const auto& vr               = bound.vertex_ranges[i];
			const auto [buf_ptr, offset] = buffer_cache.ObtainRange(vr.base_address, vr.size, false);
			range_buffers[i]             = buf_ptr->Handle();
			range_offsets[i]             = offset;
		}
		vertex_bindings.count  = bound.vertex_count;
		vk::Buffer null_buffer = nullptr;
		for (uint32_t i = 0; i < bound.vertex_count; ++i) {
			const auto& vb = bound.vertex_bindings[i];
			if (vb.range_index == UINT32_MAX) {
				if (null_buffer == nullptr) {
					null_buffer = buffer_cache.GetNullBuffer().Handle();
				}
				vertex_bindings.buffers[i] = null_buffer;
				vertex_bindings.offsets[i] = 0;
				vertex_bindings.sizes[i]   = 0;
			} else {
				vertex_bindings.buffers[i] = range_buffers[vb.range_index];
				vertex_bindings.offsets[i] = range_offsets[vb.range_index] + vb.offset_delta;
				vertex_bindings.sizes[i]   = vb.bound_size;
			}
		}
		if (draw.indexed && index_source.size != 0) {
			index_type                   = index_source.guest_element_size == 4 ? vk::IndexType::eUint32
			                                                                    : vk::IndexType::eUint16;
			const auto [buf_ptr, offset] = buffer_cache.ObtainRange(index_source.address, index_source.size, false);
			index_vk_buffer              = buf_ptr->Handle();
			index_offset                 = offset;
		}
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	ObtainThinIndirectBuffers(buffer_cache, indirect, draw.indexed, args_buffer, count_buffer);

	std::array<std::array<uint32_t, 64>, 2>  stack_shader_data;
	std::array<std::vector<uint32_t>, 2>     heap_shader_data;
	std::array<std::span<const uint32_t>, 2> stage_data_spans {};
	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& stage = bound.stage_push[s];
		if (stage.clip_plane_dwords == 0) {
			stage_data_spans[s] = stage.shader_data;
			continue;
		}
		const size_t n = stage.shader_data.size();
		uint32_t*    dst;
		if (n <= stack_shader_data[s].size()) {
			dst = stack_shader_data[s].data();
		} else {
			heap_shader_data[s].resize(n);
			dst = heap_shader_data[s].data();
		}
		std::copy_n(stage.shader_data.data(), n, dst);
		const auto& planes = hw.GetUserClipPlanes();
		std::copy_n(planes.begin(), stage.clip_plane_dwords, dst + stage.clip_plane_dword);
		stage_data_spans[s] = std::span<const uint32_t> {dst, n};
	}

	const int32_t  vertex_offset = offset_source == DrawOffsetSource::IndirectArgs
	                                   ? 0
	                                   : static_cast<int32_t>(ucfg.GetIndexOffset()) + base_vertex;
	const uint32_t emit_instance = 0u;
	std::array<uint32_t, 64> bound_image_ids {};
	uint32_t                 bound_image_count = 0;
	if (bound.images.size() > bound_image_ids.size()) {
		return false;
	}
	for (const auto& img: bound.images) {
		if (img.image_id) {
			bound_image_ids[bound_image_count++] = img.image_id.index;
		}
	}
	if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto& buf: bound.buffers) {
		if (buf.written && buf.address != 0 && buf.size != 0 && texture_cache.CoversMeta(buf.address, buf.size)) {
			op->m_learning_bound_draw = true;
			return false;
		}
	}
	for (const auto& buf: bound.buffers) {
		if (buf.written && buf.address != 0 && buf.size != 0) {
			texture_cache.InvalidateMemoryFromGPU(buf.address, buf.size);
		}
	}
	RenderState live_rendering {};
	bool        targets_acquired = false;
	if (!PrepareThinTargets(buffer, bound.mrt_mask, bound.ps_active, bound.rendering, bound.target_count,
	                        bound.color_count, std::span {bound.target_images.data(), bound.target_count},
	                        std::span {bound.target_serials.data(), bound.target_count},
	                        std::span {bound.target_access.data(), bound.target_count},
	                        std::span {bound_image_ids.data(), bound_image_count}, live_rendering,
	                        targets_acquired)) {
		op->m_learning_bound_draw = true;
		return false;
	}
	CommitThinDraw(buffer, bound, live_rendering, targets_acquired, draw, vertex_bindings, index_vk_buffer,
	               index_offset, index_type, args_buffer, count_buffer, indirect, stage_data_spans, {}, {}, {},
	               vertex_offset, emit_instance);
	hint_hit = true;
	return true;
}

bool RenderExecutor::TryThinResolvedDraw(CommandBuffer& buffer, const DrawCallInfo& draw, const DrawRenderState& state,
                                         const DrawIndexBufferSource& index_source, DrawOffsetSource offset_source,
                                         int32_t base_vertex, bool primitive_restart_enable,
                                         const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr || m_draw_resource_key == 0) {
		return false;
	}
	const auto vertex_stages = state.VertexStages();
	if (vertex_stages.size() != 1u || state.ps_input_info.target_packed_blend_mask != 0u) {
		return false;
	}
	const auto& ucfg = buffer.GetUserConfig();
	const auto& hw   = buffer.GetRegisters();
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return false;
	}
	op->m_draw_offset_source = static_cast<uint8_t>(offset_source);
	op->m_draw_restart       = primitive_restart_enable;
	const auto* vs_mod       = state.vertex_info[0].stage.module;
	const auto* ps_mod       = state.ps_active ? state.ps_input_info.stage.module : nullptr;
	if (thin.resolved_draw_table.empty() ||
	    !BloomMayContain(thin.resolved_draw_module_bloom, ResolvedDrawModuleBloomHash(vs_mod, ps_mod))) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	const auto ctx_key            = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
	const auto ucfg_key           = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id,
	                                                    thin.last_user_config_key);
	const auto vertex_layout_hash = ComputeVertexLayoutHash(state.vertex_info[0]);
	op->m_resolved_draw_key.emplace(Thin::MakeResolvedDrawKey(
	    m_draw_resource_key, ctx_key, ucfg_key, vertex_layout_hash, static_cast<uint32_t>(ucfg.GetPrimType()),
	    draw.indexed, index_source.guest_element_size, primitive_restart_enable,
	    static_cast<uint32_t>(offset_source), state.ps_active, indirect.address != 0, indirect.offsets));
	const auto      frame     = m_context.FrameNumber();
	BoundDrawEntry* entry_ptr = nullptr;
	if (thin.last_resolved_draw_key != nullptr && *thin.last_resolved_draw_key == *op->m_resolved_draw_key) {
		entry_ptr = thin.last_resolved_draw;
	} else if (const auto found = thin.resolved_draw_table.find(*op->m_resolved_draw_key);
	           found != thin.resolved_draw_table.end()) {
		thin.last_resolved_draw_key = &found->first;
		thin.last_resolved_draw     = &found->second;
		entry_ptr                   = &found->second;
	}
	if (entry_ptr == nullptr || frame < entry_ptr->learned ||
	    frame - entry_ptr->learned >= Thin::DispatchTable::RelearnFrames) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	auto&      bound = *entry_ptr;
	if (bound.uses_image_heap && m_resolved_programs == nullptr) {
		return false;
	}
	const auto& vp   = hw.GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left || vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    !bound.vertex_writes) {
		op->m_served = true;
		return true;
	}
	const auto& vs_info = state.vertex_info[0];
	if (m_context.GetOcclusionQueries().Counting() || bound.ps_active != state.ps_active ||
	    bound.stage_count != (state.ps_active ? 2u : 1u) || bound.modules[0] != vs_info.stage.module ||
	    (bound.ps_active && bound.modules[1] != state.ps_input_info.stage.module) ||
	    bound.vertex_count != static_cast<uint32_t>(vs_info.buffers_num) ||
	    (indirect.address != 0 && (!vs_info.indirect_draw || vs_info.indirect_offsets != indirect.offsets))) {
		return false;
	}
	if (!ValidateBoundImages(bound.images, bound.image_set_epoch, false)) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	if (VertexBuffersMayReadOcclusion(vs_info)) {
		return false;
	}
	const auto& occlusion = m_context.GetOcclusionQueries();
	if (draw.indexed && index_source.size != 0 &&
	    occlusion.MayPrepareRead(index_source.address, index_source.size)) {
		return false;
	}
	if (!OcclusionFreeIndirect(occlusion, indirect, draw.indexed)) {
		return false;
	}

	if (bound.uses_dma) {
		std::array<const ShaderStageRuntime*, 2> dma_stages {};
		uint32_t                                 dma_count = 0;
		for (uint32_t s = 0; s < bound.stage_count; ++s) {
			const auto& runtime = s == 0 ? vs_info.stage : state.ps_input_info.stage;
			if (runtime.module->info.info.uses_dma) {
				m_context.CacheDmaBases(runtime);
				dma_stages[dma_count++] = &runtime;
			}
		}
		if (dma_count != 0) {
			m_context.PrepareShaderBda(std::span {dma_stages.data(), dma_count}, bound.bda_writes);
		}
	} else if (bound.uses_hack_marks) {
		m_context.PrepareHackMarks();
	}

	auto&                                                 buffer_cache = m_context.GetBufferCache();
	auto&                                                 local_shader_data = thin.scratch_shader_data;
	std::array<std::span<const uint32_t>, 2>              stage_data_spans {};
	std::array<std::span<const uint32_t>, 2>              stage_srt_overrides {};
	auto&                                                 stage_buffers = thin.scratch_buffers;
	auto&                                                 stage_uniforms = thin.scratch_uniforms;
	std::array<std::span<const vk::DescriptorBufferInfo>, 2>          stage_buffer_overrides {};
	std::array<std::span<const vk::DescriptorBufferInfo>, 2>          stage_uniform_overrides {};
	std::array<std::span<const ShaderRecompiler::IR::GpuFlatLoad>, 2> stage_gpu_flat_loads {};
	std::array<vk::PipelineStageFlags, 2>                             stage_gpu_flat_stages {};
	auto&                                                 written_ranges = thin.scratch_written_ranges;
	written_ranges.clear();
	const auto                                            draw_words =
	    ShaderDrawWords::Of(state.ps_active ? &state.ps_input_info : nullptr, &vs_info);

	for (uint32_t s = 0; s < bound.stage_count; ++s) {
		const auto& runtime  = s == 0 ? vs_info.stage : state.ps_input_info.stage;
		const auto& program  = runtime.module->info;
		const auto& snapshot = *runtime.resources;
		const auto& layout   = program.bindings;
		if ((layout.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt))) != 0 &&
		    snapshot.flattened_srt.empty()) {
			return false;
		}
		stage_srt_overrides[s]   = snapshot.flattened_srt;
		stage_gpu_flat_loads[s]  = snapshot.gpu_flat_loads;
		stage_gpu_flat_stages[s] = program.stage == ShaderType::Pixel ? vk::PipelineStageFlagBits::eFragmentShader
		                                                              : vk::PipelineStageFlagBits::eVertexShader;
		local_shader_data[s].clear();
		stage_buffers[s].clear();
		stage_uniforms[s].clear();
		if (!PrepareThinStageResources(runtime, hw.GetUserClipPlanes(), bound.stage_push[s].clip_plane_dwords,
		                               bound.stage_push[s].clip_plane_dword, draw_words, {}, local_shader_data[s],
		                               stage_buffers[s], stage_uniforms[s], written_ranges) ||
		    local_shader_data[s].size() != bound.stage_push[s].shader_data.size()) {
			return false;
		}
		stage_data_spans[s] = local_shader_data[s];
		const uint32_t target_set =
		    bound.set_count == 2u && program.stage == ShaderType::Pixel ? 1u : 0u;
		const auto& set = bound.sets[target_set];
		if (set.stage_buffers_info_offset[s] != UINT32_MAX &&
		    stage_buffers[s].size() != set.stage_buffers_count[s]) {
			return false;
		}
		if (set.stage_uniforms_info_offset[s] != UINT32_MAX &&
		    stage_uniforms[s].size() != set.stage_uniforms_count[s]) {
			return false;
		}
		stage_buffer_overrides[s]  = stage_buffers[s];
		stage_uniform_overrides[s] = stage_uniforms[s];
	}

	PreparedVertexBuffers vertex_bindings {};
	AcquireDrawVertexBuffers(buffer, vs_info, vertex_bindings);

	vk::Buffer     index_vk_buffer = nullptr;
	vk::DeviceSize index_offset    = 0;
	vk::IndexType  index_type      = vk::IndexType::eUint16;
	if (draw.indexed && index_source.size != 0) {
		index_type                   = index_source.guest_element_size == 4 ? vk::IndexType::eUint32
		                                                                    : vk::IndexType::eUint16;
		const auto [buf_ptr, offset] = buffer_cache.ObtainRange(index_source.address, index_source.size, false);
		index_vk_buffer              = buf_ptr->Handle();
		index_offset                 = offset;
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	ObtainThinIndirectBuffers(buffer_cache, indirect, draw.indexed, args_buffer, count_buffer);

	const int32_t  vertex_offset = offset_source == DrawOffsetSource::IndirectArgs
	                                   ? 0
	                                   : static_cast<int32_t>(ucfg.GetIndexOffset()) + base_vertex;
	const uint32_t emit_instance = 0u;
	std::array<uint32_t, 64> bound_image_ids {};
	uint32_t                 bound_image_count = 0;
	if (bound.images.size() > bound_image_ids.size()) {
		return false;
	}
	for (const auto& img: bound.images) {
		if (img.image_id) {
			bound_image_ids[bound_image_count++] = img.image_id.index;
		}
	}
	auto& texture_cache = m_context.GetTextureCache();
	for (const auto& [addr, sz]: written_ranges) {
		if (texture_cache.CoversMeta(addr, sz)) {
			op->m_learning_resolved_draw = true;
			return false;
		}
	}
	if (bound.uses_image_heap) {
		m_context.GetImageHeap().BeginDraw();
		if (!m_resolved_programs->AcquireDeferredHeap(m_context.GetImageHeap())) {
			return false;
		}
		for (uint32_t s = 0; s < bound.stage_count; ++s) {
			const auto& runtime    = s == 0 ? vs_info.stage : state.ps_input_info.stage;
			stage_srt_overrides[s] = runtime.resources->flattened_srt;
		}
	}
	RenderState live_rendering {};
	bool        targets_acquired = false;
	if (!PrepareThinTargets(buffer, bound.mrt_mask, bound.ps_active, bound.rendering, bound.target_count,
	                        bound.color_count, std::span {bound.target_images.data(), bound.target_count},
	                        std::span {bound.target_serials.data(), bound.target_count},
	                        std::span {bound.target_access.data(), bound.target_count},
	                        std::span {bound_image_ids.data(), bound_image_count}, live_rendering,
	                        targets_acquired)) {
		op->m_learning_resolved_draw = true;
		return false;
	}
	if (bound.uses_image_heap) {
		for (const auto& img: bound.images) {
			if (img.image_id) {
				BindImage(img.image_id, img.storage);
			}
		}
		m_context.GetImageHeap().Rebind(*this);
	}
	if (!ValidateBoundImages(bound.images, bound.image_set_epoch, true)) {
		ResetBindings();
		op->m_learning_resolved_draw = true;
		return false;
	}
	for (const auto& [addr, sz]: written_ranges) {
		texture_cache.InvalidateMemoryFromGPU(addr, sz);
	}
	m_resolved_programs = nullptr;
	CommitThinDraw(buffer, bound, live_rendering, targets_acquired, draw, vertex_bindings, index_vk_buffer,
	               index_offset, index_type, args_buffer, count_buffer, indirect, stage_data_spans,
	               stage_srt_overrides, stage_buffer_overrides, stage_uniform_overrides, vertex_offset, emit_instance,
	               stage_gpu_flat_loads, stage_gpu_flat_stages);
	return true;
}

void RenderExecutor::LearnThinDraw(CommandBuffer& buffer, const DrawCallInfo& draw, const DrawRenderState& state,
                                   const DrawIndexBufferSource& index_source, std::span<PreparedBindings* const> stages,
                                   PipelineCache::Pipeline& pipeline, const PreparedVertexBuffers& vertex_bindings,
                                   const RenderState& rendering, vk::ImageAspectFlags feedback_aspects,
                                   vk::PipelineStageFlags shader_write_stages, Thin::RefusalMask draw_refusals,
                                   const DrawIndirectArgs& indirect) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	const bool learn_bound    = std::exchange(op->m_learning_bound_draw, false);
	const bool learn_resolved = std::exchange(op->m_learning_resolved_draw, false);
	if (!learn_bound && !learn_resolved) {
		return;
	}
	const auto vertex_stages = state.VertexStages();
	if (vertex_stages.size() != 1u || stages.size() > 2u || index_source.host_data != nullptr ||
	    feedback_aspects != vk::ImageAspectFlags {} || state.ps_input_info.target_packed_blend_mask != 0u ||
	    m_context.GetOcclusionQueries().Counting()) {
		return;
	}
	if (pipeline.uses_runtime_tables || pipeline.native_bindings || pipeline.pipeline == nullptr) {
		return;
	}
	const bool reads_valid =
	    m_resolved_reads != nullptr && !m_resolved_reads->Failed() && !m_resolved_reads->HasDescriptorRefresh();
	if (!learn_resolved && !reads_valid) {
		return;
	}
	const auto& ucfg = buffer.GetUserConfig();
	if (ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch ||
	    (indirect.address != 0 &&
	     (indirect.count == 0 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy))) {
		return;
	}
	const Thin::RefusalMask allowed_draw_mask =
	    Thin::Bit(Thin::Refusal::VertexBuffers) | Thin::Bit(Thin::Refusal::IndexBuffer) |
	    Thin::Bit(Thin::Refusal::Targets) | Thin::Bit(Thin::Refusal::IndirectArgs);
	if ((draw_refusals & ~allowed_draw_mask) != 0) {
		return;
	}
	bool uses_dma           = false;
	bool bda_writes         = false;
	bool uses_hack_marks    = false;
	bool uses_image_heap    = pipeline.uses_image_heap;
	bool has_gpu_flat_loads = false;
	for (const auto* prepared: stages) {
		const auto& runtime = *prepared->runtime;
		const auto& program = runtime.module->info;
		auto        facts   = Thin::DescribeProgram(program, *runtime.resources, runtime.module->specialization);
		facts.gpu_flat_loads =
		    facts.gpu_flat_loads ||
		    (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
		     !prepared->flattened_srt_known);
		has_gpu_flat_loads |= facts.gpu_flat_loads;
		Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
		facts.lds_storage = prepared->shared_memory.buffer != nullptr;
		const uint32_t non_heap_images = static_cast<uint32_t>(std::ranges::count_if(
		    program.info.images, [](const auto& image) { return !image.heap; }));
		if (!Thin::CanServeBoundDraw(facts) || !program.info.indexed_buffer_reads.empty() ||
		    prepared->images.size() != program.info.images.size() || non_heap_images > 64u ||
		    !prepared->table_images.empty() || !prepared->runtime_table_images.empty()) {
			return;
		}
		uses_image_heap |= program.info.uses_image_heap;
		uses_dma |= program.info.uses_dma;
		bda_writes |= program.has_address_writes;
		uses_hack_marks |=
		    !program.info.uses_dma &&
		    (program.bindings.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer))) != 0;
	}

	BoundDrawEntry bound;
	bound.uses_dma        = uses_dma;
	bound.bda_writes      = bda_writes;
	bound.uses_hack_marks = uses_hack_marks;
	bound.uses_image_heap = uses_image_heap;
	if (!CaptureThinTargets(rendering, bound.target_count, bound.color_count, bound.target_images,
	                        bound.target_serials, bound.target_layouts, bound.target_access)) {
		return;
	}
	if (bound.target_count > 1u + RENDER_COLOR_ATTACHMENTS_MAX) {
		return;
	}

	const auto& vs_info = state.vertex_info[0];
	if (vertex_bindings.count != static_cast<uint32_t>(vs_info.buffers_num)) {
		return;
	}
	bound.vertex_count = vertex_bindings.count;
	bool can_store_bound = learn_bound && reads_valid && !has_gpu_flat_loads && !bound.uses_dma &&
	                       !bound.uses_image_heap && !m_resolved_reads->MayHaveReadGpuWrites() &&
	                       !m_resolved_reads->ReadAroundGpuWrites() && m_resolved_reads->WordCount() <= 1024u;
	if (can_store_bound) {
		struct RangeWork {
			uint64_t addr;
			uint64_t end;
		};
		std::array<RangeWork, PreparedVertexBuffers::MaxBuffers> work_ranges {};
		uint32_t                                                 work_count = 0;
		for (uint32_t i = 0; i < bound.vertex_count; ++i) {
			if (vertex_bindings.sizes[i] == 0) {
				continue;
			}
			const uint64_t addr = vs_info.buffers[i].addr;
			const uint64_t size = vertex_bindings.sizes[i];
			if (addr == 0 || size > UINT64_MAX - addr) {
				can_store_bound = false;
				break;
			}
			work_ranges[work_count++] = {addr, addr + size};
		}
		if (can_store_bound) {
			std::sort(work_ranges.begin(), work_ranges.begin() + work_count,
			          [](const RangeWork& a, const RangeWork& b) { return a.addr < b.addr; });
			uint32_t merged_count = 0;
			for (uint32_t i = 0; i < work_count; ++i) {
				const auto& r = work_ranges[i];
				if (merged_count != 0 && work_ranges[merged_count - 1].end >= r.addr) {
					work_ranges[merged_count - 1].end = std::max(work_ranges[merged_count - 1].end, r.end);
				} else {
					work_ranges[merged_count++] = r;
				}
			}
			if (merged_count > 16u) {
				can_store_bound = false;
			} else {
				bound.vertex_ranges.reserve(merged_count);
				for (uint32_t i = 0; i < merged_count; ++i) {
					const auto clamped = Libs::LibKernel::Memory::ClampRangeSize(
					    work_ranges[i].addr, work_ranges[i].end - work_ranges[i].addr);
					if (clamped == 0) {
						can_store_bound = false;
						break;
					}
					bound.vertex_ranges.push_back({work_ranges[i].addr, clamped});
				}
			}
		}
		if (can_store_bound) {
			for (uint32_t i = 0; i < bound.vertex_count; ++i) {
				if (vertex_bindings.sizes[i] == 0) {
					bound.vertex_bindings[i] = {};
					continue;
				}
				const uint64_t addr = vs_info.buffers[i].addr;
				uint32_t       idx  = UINT32_MAX;
				for (uint32_t r = 0; r < bound.vertex_ranges.size(); ++r) {
					const auto& vr = bound.vertex_ranges[r];
					if (addr >= vr.base_address && addr < vr.base_address + vr.size) {
						idx = r;
						break;
					}
				}
				if (idx == UINT32_MAX) {
					can_store_bound = false;
					break;
				}
				bound.vertex_bindings[i] = {.range_index  = idx,
				                            .offset_delta = addr - bound.vertex_ranges[idx].base_address,
				                            .bound_size   = vertex_bindings.sizes[i]};
			}
		}
		if (!can_store_bound) {
			bound.vertex_ranges.clear();
			bound.vertex_bindings = {};
		}
	}

	auto&       texture_cache = m_context.GetTextureCache();
	bound.learned             = m_context.FrameNumber();
	bound.pipeline            = pipeline.pipeline;
	bound.last_use            = &pipeline.last_use;
	bound.layout              = pipeline.pipeline_layout;
	bound.push_stages         = pipeline.push_stages;
	bound.mrt_mask            = state.mrt_mask;
	bound.ps_active           = state.ps_active;
	bound.ps_plain            = state.ps_plain;
	const auto& outputs       = vs_info.stage.module->info.info.outputs;
	bound.indexed_viewports   = std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
        return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
    });
	bound.has_object_id = state.ps_active && state.ps_input_info.object_primitive_id;
	bound.has_ancillary = state.ps_active && state.ps_input_info.ps_ancillary;
	if (bound.has_ancillary) {
		bound.ancillary_prim_type = AncillaryPrimitiveType(ucfg, state, false);
	}
	bound.vertex_writes       = HasShaderSideEffects(vs_info.stage);
	bound.shader_write_stages = shader_write_stages;
	bound.image_set_epoch     = texture_cache.ImageSetEpoch();
	bound.touched_tick        = texture_cache.m_gc_tick;
	bound.rendering           = rendering;
	bound.feedback_aspects    = feedback_aspects;
	bound.stage_count         = static_cast<uint32_t>(stages.size());

	if (!pipeline.split_sets) {
		bound.set_count                    = 1u;
		bound.sets[0].set_index            = 0u;
		bound.sets[0].uses_push_descriptors = pipeline.uses_push_descriptors;
		bound.sets[0].descriptor_set_layout = pipeline.descriptor_set_layout;
	} else {
		bound.set_count                    = 2u;
		bound.sets[0].set_index            = PreRasterizationDescriptorSet;
		bound.sets[0].uses_push_descriptors = pipeline.uses_push_descriptors;
		bound.sets[0].descriptor_set_layout = pipeline.descriptor_set_layout;
		bound.sets[1].set_index            = FragmentDescriptorSet;
		bound.sets[1].uses_push_descriptors = false;
		bound.sets[1].descriptor_set_layout = pipeline.fragment_set_layout;
	}

	for (uint32_t s = 0; s < stages.size(); ++s) {
		const auto& prepared = *stages[s];
		const auto& program  = prepared.runtime->module->info;
		bound.modules[s]     = prepared.runtime->module;
		std::vector<uint32_t>                 resolved_shader_data;
		std::vector<vk::DescriptorBufferInfo> resolved_buffers;
		std::vector<vk::DescriptorBufferInfo> resolved_uniforms;
		if (!CaptureStageResources(prepared, bound.buffers, bound.images, resolved_shader_data,
		                           resolved_buffers, resolved_uniforms, true, nullptr, bound.uses_image_heap,
		                           true, true)) {
			return;
		}
		if (!Thin::MakeBoundDrawStagePush(program, resolved_shader_data, bound.stage_push[s])) {
			return;
		}
		const uint32_t target_set =
		    pipeline.split_sets && program.stage == ShaderType::Pixel ? 1u : 0u;
		const uint32_t stage_slot = s;
		if (!AppendStageToSet(prepared, stage_slot, resolved_buffers, resolved_uniforms,
		                      resolved_shader_data, bound.sets[target_set])) {
			return;
		}
	}
	if (bound.images.size() > 64u) {
		return;
	}
	for (uint32_t i = 0; i < bound.set_count; ++i) {
		if (!bound.sets[i].writes_spec.empty() && !bound.sets[i].uses_push_descriptors &&
		    bound.sets[i].descriptor_set_layout == nullptr) {
			return;
		}
	}
	const bool has_special_image = std::ranges::any_of(bound.images, [](const auto& img) {
		return img.has_color_meta || img.is_depth;
	});
	can_store_bound = can_store_bound && !has_special_image;

	if (can_store_bound && !op->m_draw_key.has_value()) {
		const auto& hw       = buffer.GetRegisters();
		const auto& sh       = buffer.GetShaders();
		const auto  ctx_key  = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
		const auto  ucfg_key = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id, thin.last_user_config_key);
		op->m_draw_key.emplace(Thin::MakeBoundDrawKey(
		    sh, ShaderMapGeneration(), ctx_key, ucfg_key, static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed,
		    index_source.guest_element_size, op->m_draw_restart, op->m_draw_offset_source, indirect.address != 0,
		    indirect.offsets));
	}
	if (learn_resolved && m_draw_resource_key != 0 && !op->m_resolved_draw_key.has_value()) {
		const auto& hw       = buffer.GetRegisters();
		const auto  ctx_key  = CachedContextKey(m_context_id, hw, thin.last_context_id, thin.last_context_key);
		const auto  ucfg_key = CachedUserConfigKey(m_user_config_id, ucfg, thin.last_user_config_id, thin.last_user_config_key);
		const auto  vtx_hash = ComputeVertexLayoutHash(vs_info);
		op->m_resolved_draw_key.emplace(Thin::MakeResolvedDrawKey(
		    m_draw_resource_key, ctx_key, ucfg_key, vtx_hash, static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed,
		    index_source.guest_element_size, op->m_draw_restart, op->m_draw_offset_source, state.ps_active,
		    indirect.address != 0, indirect.offsets));
	}
	const bool store_resolved = learn_resolved && m_draw_resource_key != 0 && op->m_resolved_draw_key.has_value() &&
	                            m_draw_resource_key == op->m_resolved_draw_key->resource_key;
	const auto* const vs_mod = bound.modules[0];
	const auto* const ps_mod = bound.ps_active ? bound.modules[1] : nullptr;
	if ((can_store_bound || store_resolved) && TemplateCommitsSupported()) {
		for (uint32_t i = 0; i < bound.set_count; ++i) {
			BuildBoundSetTemplate(m_context.GetGraphics().device, m_commit_templates, vk::PipelineBindPoint::eGraphics,
			                      bound.layout, bound.sets[i]);
		}
	}
	if (can_store_bound) {
		if (thin.draw_table.size() >= BoundDrawEntry::MaxEntries && !thin.draw_table.contains(*op->m_draw_key)) {
			thin.last_draw_key   = nullptr;
			thin.last_draw_entry = nullptr;
			thin.draw_table.clear();
			thin.draw_shader_bloom.fill(0);
		}
		BloomSet(thin.draw_shader_bloom,
		         DrawShaderBloomHash(op->m_draw_key->es_data_addr, op->m_draw_key->ps_data_addr));
		if (store_resolved) {
			auto bound_copy  = bound;
			bound_copy.reads = *m_resolved_reads;
			thin.draw_table.insert_or_assign(*op->m_draw_key, std::move(bound_copy));
		} else {
			bound.reads = *m_resolved_reads;
			thin.draw_table.insert_or_assign(*op->m_draw_key, std::move(bound));
		}
	}
	if (store_resolved) {
		if (thin.resolved_draw_table.size() >= BoundDrawEntry::MaxEntries &&
		    !thin.resolved_draw_table.contains(*op->m_resolved_draw_key)) {
			thin.last_resolved_draw_key = nullptr;
			thin.last_resolved_draw     = nullptr;
			thin.resolved_draw_table.clear();
			thin.resolved_draw_module_bloom.fill(0);
		}
		BloomSet(thin.resolved_draw_module_bloom, ResolvedDrawModuleBloomHash(vs_mod, ps_mod));
		thin.resolved_draw_table.insert_or_assign(*op->m_resolved_draw_key, std::move(bound));
	}
}

void RenderExecutor::NoteThinRefused(Thin::Refusal refusal, bool remember) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	op->m_refusals = Thin::Bit(refusal);
	if (remember && op->m_learning) {
		thin.table.Learn(op->m_key, {.refusals = op->m_refusals, .learned = m_context.FrameNumber()});
	}
	op->m_learning                   = false;
	op->m_learning_bound             = false;
	op->m_learning_resolved_dispatch = false;
	op->m_learning_bound_draw        = false;
	op->m_learning_resolved_draw     = false;
}

void RenderExecutor::ClassifyThinDraw(std::span<PreparedBindings* const> stages, const PipelineCache::Pipeline& pipeline,
                                      Thin::RefusalMask draw_refusals) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return;
	}
	const uint32_t    no_threads[3] {};
	Thin::RefusalMask refusals = draw_refusals;
	for (const auto* prepared: stages) {
		const auto&    runtime        = *prepared->runtime;
		const auto&    program        = runtime.module->info;
		const auto&    snapshot       = *runtime.resources;
		const bool     gpu_flat       = !snapshot.gpu_flat_loads.empty() ||
		                                (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0 &&
		                                 !prepared->flattened_srt_known);
		const bool     lds            = prepared->shared_memory.buffer != nullptr;
		const bool     indirect       = op->m_kind == Thin::OperationKind::IndirectDraw;
		const uint32_t user_data_size = static_cast<uint32_t>(snapshot.user_data.size());
		const uint32_t flags          = (pipeline.pipeline != nullptr ? 1u : 0u) |
		                                (pipeline.uses_image_heap ? 2u : 0u) |
		                                (gpu_flat ? 4u : 0u) |
		                                (lds ? 8u : 0u) |
		                                (indirect ? 16u : 0u) |
		                                (!snapshot.buffers.empty() ? 32u : 0u) |
		                                (!snapshot.samplers.empty() ? 64u : 0u) |
		                                (!snapshot.flattened_srt.empty() ? 128u : 0u) |
		                                (!snapshot.specialization_reads.empty() ? 256u : 0u) |
		                                (!snapshot.image_tables.empty() ? 512u : 0u) |
		                                (snapshot.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None ? 1024u : 0u);
		const size_t slot = ((reinterpret_cast<uintptr_t>(runtime.module) * 0x9e3779b97f4a7c15ull) ^
		                     (uint64_t {flags} * 0xc2b2ae3d27d4eb4full) ^
		                     (uint64_t {user_data_size} * 0x165667b19e3779f9ull)) >>
		                    54u;
		auto& cached = thin.draw_classify_cache[slot];
		if (cached.module == runtime.module && cached.flags == flags && cached.user_data_size == user_data_size) {
			if (cached.needs_push_test) {
				Thin::PushPlan plan;
				if (!ThinPushLayout(program, snapshot.user_data, no_threads, prepared->shader_data, 0u, plan)) {
					refusals |= Thin::Bit(Thin::Refusal::PushLayout);
				}
			}
			refusals |= cached.refusals;
			continue;
		}
		auto facts                 = Thin::DescribeProgram(program, snapshot, runtime.module->specialization);
		facts.gpu_flat_loads       = gpu_flat;
		Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
		facts.lds_storage          = lds;
		facts.indirect_args_on_cpu = indirect;
		const bool     has_shader_data = (program.bindings.descriptor_mask & (uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData))) != 0;
		Thin::PushPlan plan;
		const bool     plan_ok = !has_shader_data && Thin::MakePushPlan(program, user_data_size, plan);
		facts.push_layout      = plan_ok;
		const auto base        = Thin::Classify(facts);
		cached                 = {runtime.module, flags, user_data_size, plan_ok, base};
		if (plan_ok) {
			plan.extent_address = 0u;
			ShaderRecompiler::IR::PushData packed;
			Thin::PackPushData(plan, snapshot.user_data, no_threads, packed);
			if (!Thin::SamePushData(plan, prepared->shader_data, packed)) {
				refusals |= Thin::Bit(Thin::Refusal::PushLayout);
			}
		}
		refusals |= base;
	}
	op->m_refusals = refusals;
}

}
