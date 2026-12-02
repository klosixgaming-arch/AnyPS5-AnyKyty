#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "common/alignment.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/timer.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/thinExecute.h"
#include "graphics/host_gpu/renderer/waveSplitCheck.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

struct BoundBufferSpec {
	uint64_t                 address   = 0;
	uint64_t                 size      = 0;
	vk::DeviceSize           alignment = 1;
	uint32_t                 slot      = 0;
	bool                     written   = false;
	bool                     formatted = false;
	vk::DescriptorBufferInfo expected {};
};

struct BoundImageSpec {
	ImageId               image_id;
	uint32_t              image_version   = 0;
	uint64_t              data_addr       = 0;
	uint64_t              data_size       = 0;
	vk::ImageView         image_view      = nullptr;
	vk::ImageLayout       expected_layout = vk::ImageLayout::eGeneral;
	ImageSubresourceRange range {};
	bool                  storage = false;
	TextureCache::ImageDesc desc {};
};

struct BoundWriteSpec {
	uint32_t           binding  = 0;
	vk::DescriptorType type     = vk::DescriptorType::eStorageBuffer;
	uint32_t           count    = 0;
	uint32_t           offset   = 0;
	bool               is_image = false;
};

struct BoundDispatchEntry {
	static constexpr size_t MaxEntries = 4096;

	uint64_t                         learned                           = 0;
	vk::Pipeline                     pipeline                          = nullptr;
	uint32_t*                        last_use                          = nullptr;
	vk::PipelineLayout               layout                            = nullptr;
	vk::DescriptorSetLayout          descriptor_set_layout             = nullptr;
	vk::ShaderStageFlags             push_stages                       = {};
	bool                             uses_push_descriptors             = false;
	bool                             thread_dimensions                 = false;
	bool                             writes                            = false;
	Thin::BoundPushData              push;
	union {
		uint64_t            shader_hash = 0;
		const ShaderModule* module;
	};
	GuestReadLog                     reads;
	std::vector<BoundBufferSpec>     buffers;
	std::vector<BoundImageSpec>      images;
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	std::vector<vk::DescriptorImageInfo>  image_infos;
	std::vector<BoundWriteSpec>      writes_spec;
	std::vector<uint32_t>            flattened_srt_words;
	bool                             flattened_srt_uniform             = false;
	uint32_t                         flattened_srt_info_offset         = UINT32_MAX;
	uint32_t                         flattened_srt_uniform_info_offset = UINT32_MAX;
	uint64_t                         image_set_epoch                   = 0;
	uint64_t                         touched_tick                      = 0;
};

}

struct RenderExecutor::ThinDispatches {
	Thin::DispatchTable table;
	std::unordered_map<Thin::BoundDispatchKey, BoundDispatchEntry, Thin::BoundDispatchKeyHash> bound_table;
	Thin::Counters      counters;
	ThinOperation*      current   = nullptr;
	uint32_t            ticks     = 0;
	uint64_t            log_ns     = 0;
	uint64_t            log_frame  = 0;
	uint64_t            open_ns    = 0;
	uint64_t            open_frame = 0;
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

bool RenderExecutor::TryThinDispatch(CommandBuffer& buffer, const HW::ComputeShaderInfo& cs_regs,
                                     const uint32_t (&groups)[3], uint32_t mode, bool async_compute) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr) {
		return false;
	}
	const auto frame  = m_context.FrameNumber();
	op->m_key         = Thin::MakeDispatchKey(cs_regs.cs_regs, ShaderMapGeneration(), mode, async_compute, op->m_kind);
	const auto* entry = thin.table.Find(op->m_key, frame);
	if (entry == nullptr) {
		op->m_learning = true;
		return false;
	}
	if (op->m_kind != Thin::OperationKind::Direct) {
		op->m_refusals = entry->refusals != 0 ? entry->refusals : Thin::Bit(Thin::Refusal::IndirectArgs);
		return false;
	}
	const auto user_sgprs = std::span<const uint32_t> {
	    cs_regs.cs_user_sgpr.value, std::min<size_t>(cs_regs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)};
	if (entry->refusals != 0) {
		if (!entry->bound_eligible) {
			op->m_refusals = entry->refusals;
			return false;
		}
		op->m_bound_key = Thin::MakeBoundDispatchKey(op->m_key, user_sgprs);
		const auto found = thin.bound_table.find(op->m_bound_key);
		if (found == thin.bound_table.end() || frame < found->second.learned ||
		    frame - found->second.learned >= Thin::DispatchTable::RelearnFrames) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		auto& bound = found->second;
		if (!bound.reads.StillValid() || bound.reads.HasDescriptorRefresh()) {
			op->m_learning_bound = true;
			op->m_refusals       = entry->refusals;
			return false;
		}
		const auto& occlusion = m_context.GetOcclusionQueries();
		for (const auto& buf: bound.buffers) {
			if (buf.address != 0 && buf.size != 0 && occlusion.MayPrepareRead(buf.address, buf.size)) {
				op->m_learning_bound = true;
				op->m_refusals       = entry->refusals;
				return false;
			}
		}
		auto&      texture_cache = m_context.GetTextureCache();
		const auto set_epoch     = texture_cache.ImageSetEpoch();
		const auto tick          = texture_cache.m_gc_tick;
		const bool set_moved     = bound.image_set_epoch != set_epoch;
		const bool touch         = bound.touched_tick != tick;
		for (const auto& img: bound.images) {
			if (!img.image_id) {
				if (set_moved && img.data_addr != 0 && img.data_size != 0 &&
				    TemplateRangeEpoch(img.data_addr, img.data_size) > bound.image_set_epoch) {
					op->m_learning_bound = true;
					op->m_refusals       = entry->refusals;
					return false;
				}
				continue;
			}
			const auto* image = texture_cache.m_slot_images.try_get(img.image_id);
			if (image == nullptr || !image->registered || image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    texture_cache.ImageVersion(img.image_id) != img.image_version ||
			    (set_moved && TemplateRangeEpoch(img.data_addr, img.data_size) > bound.image_set_epoch)) {
				op->m_learning_bound = true;
				op->m_refusals       = entry->refusals;
				return false;
			}
		}

		auto&      buffer_cache = m_context.GetBufferCache();
		const auto max_range    = m_context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
		for (const auto& buf: bound.buffers) {
			vk::DescriptorBufferInfo actual {nullptr, 0, vk::WholeSize};
			if (buf.address != 0 && buf.size != 0) {
				const auto [obtained, offset] = buffer_cache.ObtainRange(
				    buf.address, buf.size, buf.written, buf.formatted, ObtainFrom::Any, HeapWriteSource::Shader);
				const auto aligned_offset = Common::AlignDown(offset, buf.alignment);
				const auto adjustment     = offset - aligned_offset;
				if (adjustment >= 256 || buf.size > max_range - adjustment) {
					op->m_learning_bound = true;
					op->m_refusals       = entry->refusals;
					return false;
				}
				actual = vk::DescriptorBufferInfo {obtained->Handle(), aligned_offset, buf.size + adjustment};
			}
			if (actual != buf.expected) {
				op->m_learning_bound = true;
				op->m_refusals       = entry->refusals;
				return false;
			}
		}
		for (auto& img: bound.images) {
			if (!img.image_id || !img.storage) {
				continue;
			}
			const auto view = texture_cache.FindTexture(img.image_id, img.desc);
			if (view != img.image_view) {
				op->m_learning_bound = true;
				op->m_refusals       = entry->refusals;
				return false;
			}
			img.image_version = texture_cache.ImageVersion(img.image_id);
		}
		for (const auto& buf: bound.buffers) {
			if (buf.written && buf.address != 0 && buf.size != 0) {
				texture_cache.InvalidateMemoryFromGPU(buf.address, buf.size);
			}
		}

		buffer.EndRendering();
		const auto vk_buffer = buffer.Handle();

		Image::Barriers pending_barriers;
		for (size_t i = 0; i < bound.images.size(); ++i) {
			const auto& img = bound.images[i];
			if (!img.image_id) {
				continue;
			}
			bool seen = false;
			for (size_t j = 0; j < i; ++j) {
				if (bound.images[j].image_id == img.image_id) {
					seen = true;
					break;
				}
			}
			auto* image = texture_cache.m_slot_images.try_get(img.image_id);
			if (!seen) {
				constexpr auto stages = vk::PipelineStageFlagBits2::eAllGraphics |
				                        vk::PipelineStageFlagBits2::eComputeShader;
				const auto access = img.storage
				                        ? (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite)
				                        : vk::AccessFlagBits2::eShaderRead;
				if (img.storage || !image->Settled(img.expected_layout, access)) {
					auto barriers = image->GetBarriers(img.expected_layout, access, stages, img.range);
					pending_barriers.insert(pending_barriers.end(), barriers.begin(), barriers.end());
				}
			}
			if (touch) {
				image->tick_accessed_last = tick;
				texture_cache.TouchImage(*image);
			}
		}
		if (!pending_barriers.empty()) {
			vk::DependencyInfo dependency {};
			dependency.setImageMemoryBarriers(pending_barriers);
			vk_buffer.pipelineBarrier2(dependency);
		}
		bound.image_set_epoch = set_epoch;
		bound.touched_tick    = tick;

		std::vector<vk::DescriptorBufferInfo> local_buffers = bound.buffer_infos;
		if (!bound.flattened_srt_words.empty()) {
			const auto bytes  = std::span<const uint32_t> {bound.flattened_srt_words}.size_bytes();
			const auto offset = buffer_cache.StreamUpload(bound.flattened_srt_words.data(), bytes, 256);
			const auto stream = buffer_cache.GetUtilityBuffer(MemoryUsage::Stream).Handle();
			const auto& limits = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
			const vk::DescriptorBufferInfo srt_view {
			    stream, offset,
			    bound.flattened_srt_uniform ? std::min<vk::DeviceSize>(bytes, limits.maxUniformBufferRange) : bytes};
			if (bound.flattened_srt_info_offset != UINT32_MAX) {
				local_buffers[bound.flattened_srt_info_offset] = srt_view;
			}
			if (bound.flattened_srt_uniform_info_offset != UINT32_MAX) {
				auto uniform_view = srt_view;
				uniform_view.range = std::min(
				    std::min<vk::DeviceSize>(uniform_view.range, ShaderRecompiler::IR::UniformBufferBytes),
				    vk::DeviceSize {limits.maxUniformBufferRange});
				local_buffers[bound.flattened_srt_uniform_info_offset] = uniform_view;
			}
		}

		uint32_t group_counts[3] {groups[0], groups[1], groups[2]};
		if (bound.thread_dimensions) {
			const uint32_t sizes[] {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
			                        cs_regs.cs_regs.num_thread_z};
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				const auto size    = std::max(sizes[axis], 1u);
				group_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
			}
		}
		const uint32_t no_threads[3] {};
		ShaderRecompiler::IR::PushData push;
		Thin::PatchBoundPushThreads(bound.push, bound.thread_dimensions ? groups : no_threads, push);
		m_context.GetOcclusionQueries().WriteForReaders();
		if (bound.push.start != ShaderRecompiler::IR::PushData::NoStart) {
			vk_buffer.pushConstants(bound.layout, bound.push_stages, 0, sizeof(push), push.dwords.data());
		}

		std::vector<vk::WriteDescriptorSet> vk_writes;
		vk_writes.reserve(bound.writes_spec.size());
		vk::DescriptorSet dst_set = nullptr;
		if (!bound.uses_push_descriptors && !bound.writes_spec.empty()) {
			dst_set = m_context.GetDescriptorHeap().Commit(bound.descriptor_set_layout);
		}
		for (const auto& spec: bound.writes_spec) {
			vk::WriteDescriptorSet write {};
			write.dstSet          = dst_set;
			write.dstBinding      = spec.binding;
			write.descriptorCount = spec.count;
			write.descriptorType  = spec.type;
			if (spec.is_image) {
				write.pImageInfo = bound.image_infos.data() + spec.offset;
			} else {
				write.pBufferInfo = local_buffers.data() + spec.offset;
			}
			vk_writes.push_back(write);
		}
		if (!vk_writes.empty()) {
			if (bound.uses_push_descriptors) {
				vk_buffer.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, bound.layout, 0,
				                               static_cast<uint32_t>(vk_writes.size()), vk_writes.data());
			} else {
				m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(vk_writes.size()),
				                                                    vk_writes.data(), 0, nullptr);
				vk_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, bound.layout, 0, 1, &dst_set, 0, nullptr);
			}
		}

		auto& scheduler = m_context.GetCommandScheduler();
#if defined(ANYPS5_KYTY)
		if (GpuBreadcrumbs::PerOperation()) {
			GpuBreadcrumbs::NoteProgram(*bound.module);
			scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), bound.module->info.shader_hash);
		} else {
			scheduler.GetMasterSemaphore().NoteWork(scheduler.CurrentTick(), bound.shader_hash);
		}
#endif
		const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
		if (bound.writes && !chained) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
		if (bound.last_use != nullptr) *bound.last_use = PipelineCache::UseClock();
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, bound.pipeline);
		m_context.NoteFirstGuestCommand(true);
		vk_buffer.dispatch(group_counts[0], group_counts[1], group_counts[2]);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		m_deferred_barrier       = true;
		m_deferred_barrier_queue = m_guest_queue;
		op->m_served             = true;
		return true;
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
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, plan.pipeline);
	m_context.NoteFirstGuestCommand(true);
	vk_buffer.dispatch(group_counts[0], group_counts[1], group_counts[2]);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	m_deferred_barrier       = true;
	m_deferred_barrier_queue = m_guest_queue;
	op->m_served             = true;
	return true;
}

static bool ThinPushLayout(const ShaderRecompiler::IR::CompiledShaderInfo& program, std::span<const uint32_t> user_data,
                           const uint32_t (&dispatch_threads)[3], std::span<const uint32_t> shader_data,
                           Thin::PushPlan& plan) {
	if (!Thin::MakePushPlan(program, static_cast<uint32_t>(user_data.size()), plan)) {
		return false;
	}
	ShaderRecompiler::IR::PushData packed;
	Thin::PackPushData(plan, user_data, dispatch_threads, packed);
	return Thin::SamePushData(plan, shader_data, packed);
}

void RenderExecutor::LearnThinDispatch(const ShaderComputeInputInfo& input_info, PipelineCache::Pipeline& pipeline,
                                       const PreparedBindings& bindings, const HW::ComputeShaderInfo& cs_regs,
                                       uint32_t mode, bool writes, bool indirect_writes) {
	auto& thin = OwnThin();
	auto* op   = thin.current;
	if (op == nullptr || (!op->m_learning && !op->m_learning_bound)) {
		return;
	}
	const bool was_learning       = std::exchange(op->m_learning, false);
	const bool was_learning_bound = std::exchange(op->m_learning_bound, false);
	const auto& program           = input_info.stage.module->info;
	constexpr uint32_t OrderedAppend = 1u << 3u;
	auto facts = Thin::DescribeProgram(program, *input_info.stage.resources, input_info.stage.module->specialization);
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
	                                       input_info.dispatch_threads_num, bindings.shader_data, plan.push);
	entry.refusals         = Thin::Classify(facts);
	entry.bound_eligible   = Thin::CanServeBoundDispatch(facts);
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

	if ((!was_learning && !was_learning_bound) || op->m_kind != Thin::OperationKind::Direct || entry.refusals == 0 ||
	    !entry.bound_eligible) {
		return;
	}
	if (m_resolved_reads == nullptr || m_resolved_reads->Failed() || m_resolved_reads->MayHaveReadGpuWrites() ||
	    m_resolved_reads->ReadAroundGpuWrites() || m_resolved_reads->HasDescriptorRefresh() ||
	    m_resolved_reads->WordCount() > 1024u) {
		return;
	}
	if (pipeline.split_sets || pipeline.uses_image_heap || pipeline.uses_runtime_tables || pipeline.native_bindings ||
	    pipeline.pipeline == nullptr || (!pipeline.uses_push_descriptors && pipeline.descriptor_set_layout == nullptr)) {
		return;
	}
	if (!program.info.indexed_buffer_reads.empty() || bindings.images.size() != program.info.images.size() ||
	    bindings.images.size() > 32u || !bindings.table_images.empty() || !bindings.runtime_table_images.empty()) {
		return;
	}

	BoundDispatchEntry bound;
	if (!Thin::MakeBoundPushData(program, bindings.shader_data, bound.push)) {
		return;
	}
	const auto& graphics      = m_context.GetGraphics();
	const auto& limits        = graphics.GetPhysicalDeviceProperties().limits;
	const auto& snapshot      = *input_info.stage.resources;
	auto&       texture_cache = m_context.GetTextureCache();

	bound.learned               = entry.learned;
	bound.pipeline              = pipeline.pipeline;
	bound.last_use              = &pipeline.last_use;
	bound.layout                = pipeline.pipeline_layout;
	bound.descriptor_set_layout = pipeline.descriptor_set_layout;
	bound.push_stages           = pipeline.push_stages;
	bound.uses_push_descriptors = pipeline.uses_push_descriptors;
	bound.thread_dimensions     = input_info.dispatch_thread_dimensions;
	bound.writes                = writes;
	if (GpuBreadcrumbs::PerOperation()) bound.module = input_info.stage.module;
	else bound.shader_hash = program.shader_hash;
	bound.reads           = *m_resolved_reads;
	bound.image_set_epoch = texture_cache.ImageSetEpoch();
	bound.touched_tick    = texture_cache.m_gc_tick;

	if (bindings.buffer_sources.size() != bindings.buffers.size()) {
		return;
	}
	for (const auto& resource: program.info.buffers) {
		const auto slot = resource.descriptor_index;
		if (slot == UINT32_MAX) {
			continue;
		}
		if (!resource.proven_writes.empty() || slot >= bindings.buffers.size()) {
			return;
		}
		const auto& source = bindings.buffer_sources[slot];
		const auto alignment =
		    resource.uniform_index == UINT32_MAX
		        ? graphics.StorageMinAlignment()
		        : std::max<vk::DeviceSize>(graphics.StorageMinAlignment(), limits.minUniformBufferOffsetAlignment);
		bound.buffers.push_back({.address   = source.address,
		                         .size      = source.size,
		                         .alignment = alignment,
		                         .slot      = slot,
		                         .written   = resource.written,
		                         .formatted = resource.formatted,
		                         .expected  = bindings.buffers[slot]});
	}

	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		const auto& binding  = bindings.images[i];
		if (resource.heap || resource.table_capacity != 0u ||
		    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic || !binding.mip_views.empty() ||
		    resource.mip_count > 1u || binding.desc.info.metadata.kind != ImageMetadataKind::None ||
		    binding.desc.info.HasStencil()) {
			return;
		}
		const bool storage = resource.written;
		if (binding.image_id) {
			const auto* image = texture_cache.m_slot_images.try_get(binding.image_id);
			if (image == nullptr || !image->registered || image->binding.needs_rebind || image->binding.is_target ||
			    image->binding.force_general || image->info.IsDepth() || image->info.HasStencil() ||
			    image->is_depth_copy || image->is_stencil_copy || image->depth_id ||
			    image->info.metadata.kind != ImageMetadataKind::None) {
				return;
			}
			const auto expected_layout = storage ? vk::ImageLayout::eGeneral : image->ReadLayout();
			if (binding.layout != expected_layout) {
				return;
			}
			for (const auto& prev: bound.images) {
				if (prev.image_id == binding.image_id && prev.storage != storage) {
					return;
				}
			}
			const auto& view = binding.desc.view_info;
			bound.images.push_back({.image_id        = binding.image_id,
			                        .image_version   = texture_cache.ImageVersion(binding.image_id),
			                        .data_addr       = binding.desc.info.data.address,
			                        .data_size       = binding.desc.info.data.size,
			                        .image_view      = binding.image_view,
			                        .expected_layout = expected_layout,
			                        .range           = {view.base_level, view.level_count, view.base_layer,
			                                            view.layer_count},
			                        .storage         = storage,
			                        .desc            = binding.desc});
		} else {
			bound.images.push_back({.data_addr       = binding.desc.info.data.address,
			                        .data_size       = binding.desc.info.data.size,
			                        .expected_layout = vk::ImageLayout::eGeneral});
		}
	}

	const auto& descriptors_layout = program.bindings;
	std::array<uint32_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
	for (auto mask = descriptors_layout.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind  = static_cast<BindingKind>(index);
		const auto count = descriptors_layout.descriptor_counts[index];
		const auto binding_num = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
		const auto vk_type     = NativeDescriptorType(descriptors_layout, kind);
		if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) != ShaderRecompiler::IR::ImageResourceClass::None) {
			const auto start = static_cast<uint32_t>(bound.image_infos.size());
			image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = start;
			bound.image_infos.resize(start + count);
			bound.writes_spec.push_back(
			    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
		} else {
			switch (kind) {
				case BindingKind::Buffers: {
					const auto start = static_cast<uint32_t>(bound.buffer_infos.size());
					if (bindings.buffers.size() != count) return;
					bound.buffer_infos.insert(bound.buffer_infos.end(), bindings.buffers.begin(),
					                          bindings.buffers.end());
					bound.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::UniformBuffers: {
					const auto start = static_cast<uint32_t>(bound.buffer_infos.size());
					if (bindings.uniform_buffers.size() != count) return;
					for (const auto& view: bindings.uniform_buffers) {
						if (view.range == 0) return;
					}
					bound.buffer_infos.insert(bound.buffer_infos.end(), bindings.uniform_buffers.begin(),
					                          bindings.uniform_buffers.end());
					if (descriptors_layout.flattened_srt_uniform_index != UINT32_MAX) {
						if (descriptors_layout.flattened_srt_uniform_index >= count) return;
						bound.flattened_srt_uniform_info_offset =
						    start + descriptors_layout.flattened_srt_uniform_index;
					}
					bound.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::FlattenedSrt: {
					if (count != 1u || snapshot.flattened_srt.empty()) return;
					const auto start                = static_cast<uint32_t>(bound.buffer_infos.size());
					bound.flattened_srt_words       = snapshot.flattened_srt;
					bound.flattened_srt_uniform     = descriptors_layout.flattened_srt_uniform;
					bound.flattened_srt_info_offset = start;
					bound.buffer_infos.push_back(bindings.flattened_srt);
					bound.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = 1u, .offset = start, .is_image = false});
					break;
				}
				case BindingKind::Samplers: {
					const auto start = static_cast<uint32_t>(bound.image_infos.size());
					if (bindings.samplers.size() != count) return;
					for (const auto sampler: bindings.samplers) {
						bound.image_infos.push_back({sampler, nullptr, vk::ImageLayout::eUndefined});
					}
					bound.writes_spec.push_back(
					    {.binding = binding_num, .type = vk_type, .count = count, .offset = start, .is_image = true});
					break;
				}
				default: return;
			}
		}
	}
	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& resource = program.info.images[i];
		const auto  kind     = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
		const auto  start    = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] + resource.descriptor_index;
		if (start >= bound.image_infos.size()) return;
		bound.image_infos[start] = MakeImageInfo(bindings.images[i], 0u);
	}

	const auto key = Thin::MakeBoundDispatchKey(
	    op->m_key, std::span<const uint32_t> {cs_regs.cs_user_sgpr.value, user_sgprs});
	if (thin.bound_table.size() >= BoundDispatchEntry::MaxEntries && !thin.bound_table.contains(key)) {
		thin.bound_table.clear();
	}
	thin.bound_table.insert_or_assign(key, std::move(bound));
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
	op->m_learning       = false;
	op->m_learning_bound = false;
}

void RenderExecutor::ClassifyThinDraw(std::span<PreparedBindings* const> stages, const PipelineCache::Pipeline& pipeline,
                                      Thin::RefusalMask draw_refusals) {
	auto* op = OwnThin().current;
	if (op == nullptr) {
		return;
	}
	const uint32_t    no_threads[3] {};
	Thin::RefusalMask refusals = draw_refusals;
	for (const auto* prepared: stages) {
		const auto& runtime  = *prepared->runtime;
		const auto& program  = runtime.module->info;
		auto        facts    = Thin::DescribeProgram(program, *runtime.resources, runtime.module->specialization);
		Thin::NotePipeline(facts, pipeline.pipeline != nullptr, pipeline.uses_image_heap);
		facts.lds_storage    = prepared->shared_memory.buffer != nullptr;
		facts.indirect_args_on_cpu = op->m_kind == Thin::OperationKind::IndirectDraw;
		Thin::PushPlan plan;
		facts.push_layout = ThinPushLayout(program, runtime.resources->user_data, no_threads, prepared->shader_data, plan);
		refusals |= Thin::Classify(facts);
	}
	op->m_refusals = refusals;
}

}
