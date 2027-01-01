#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "gpu_tiler_shaders/indirect_thread_dispatch_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/rayTracingCheck.h"
#include "graphics/host_gpu/renderer/waveSplitCheck.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "common/skipLog.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "loader/demonsSoulsTitle.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {
static void NoteLinkedDispatch(const ShaderModule& module, PipelineCache::Pipeline& pipeline) {
#if defined(ANYPS5_KYTY)
	if (!module.linked_prepared || module.shared_variant || pipeline.linked_dispatch_noted) return;
	pipeline.linked_dispatch_noted = true;
	static const bool trace = [] {
		const char* value = std::getenv("KYTY_SHADER_VARIANT_LOG");
		return value != nullptr && (std::strcmp(value, "1") == 0 || std::strcmp(value, "2") == 0);
	}();
	if (trace) Log::WriteToConsoleAndLog(fmt::format("[kyty-variant] linked-dispatch shader={:016x} module={:016x}\n",
	                                                 module.info.shader_hash, module.id));
#endif
}

static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

static bool MayWriteThroughDeviceAddresses(const ShaderRecompiler::IR::CompiledShaderInfo& program) {
	return program.has_address_writes ||
	       std::ranges::any_of(program.info.self_sized_buffers,
	                           [](const auto& buffer) { return buffer.written; }) ||
	       (program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)] != 0 &&
	        std::ranges::any_of(program.info.buffers, [](const auto& buffer) {
		        return buffer.indirect_write_table;
	        }));
}

static bool PrepareSelfSizedBuffers(RenderContext& context, const ShaderStageRuntime& stage) {
	if (stage.module->info.info.self_sized_buffers.empty() || !context.CacheSelfSizedBuffers(stage)) {
		return false;
	}
	context.GetIndirectWriteTables().TrackWriteBitmap();
	return true;
}

static bool PrepareNativeRayTracing(RenderContext& context, CommandBuffer& buffer,
                                    const HW::ComputeShaderInfo& cs_regs, const PreparedBindings& bindings,
                                    bool count_rays = false, bool note_guest = true) {
	auto& native_rt = *context.GetRayTracing();
	if (!native_rt.Enabled()) {
		return false;
	}
	const auto& module = *bindings.runtime->module;
	const auto& info   = module.info.info;
	if (RayTracing::TlasSource source; RayTracing::FindTlasSource(info, source)) {
		const auto& user     = cs_regs.cs_user_sgpr.value;
		const auto  prepare  = [&](const RayTracing::TlasSource& each, uint32_t index) {
			if (each.user_sgpr + 1 >= HW::UserSgprInfo::SGPRS_MAX) {
				native_rt.InvalidateContext(buffer.Handle(), index);
				return;
			}
			const auto pointer = context.RayQueryUserPointer(each, user);
			native_rt.Prepare(buffer.Handle(), pointer, each, bindings.flattened_srt, context.GetGpu().GetFrameNum(),
			                  module.info.shader_hash, count_rays, false, index);
		};
		prepare(source, 0);
		for (uint32_t index = 0; index < info.ray_query_extra_sources.size(); index++) {
			prepare(RayTracing::ExtraTlasSource(info.ray_query_extra_sources[index]), index + 1);
		}
		return true;
	}
	if (info.bvh && note_guest) {
		RayTracing::NoteGuestDispatch(RayTracing::GuestDispatch::Empty, module.info.shader_hash);
	}
	return false;
}

static bool PrepareIndirectWriteTargets(RenderContext& context, const PreparedBindings& bindings) {
	const auto& program = bindings.runtime->module->info;
	bool        prepared = false;
	for (const auto& resource: program.info.buffers) {
		if (!resource.indirect_write_table || resource.descriptor_index == UINT32_MAX ||
		    resource.descriptor_index >= bindings.buffer_sources.size()) {
			continue;
		}
		const auto& table = bindings.buffer_sources[resource.descriptor_index];
		if (table.address == 0 || table.size <= resource.indirect_table_offset) {
			continue;
		}
		prepared |= context.GetIndirectWriteTables().Prepare(
		    table.address + resource.indirect_table_offset,
		    table.size - resource.indirect_table_offset);
	}
	return prepared;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	if (program.info.has_bitwise_xor || program.info.uses_gds ||
	    MayWriteThroughDeviceAddresses(program)) {
		return false;
	}
	for (const auto& image: program.info.images) {
		if (image.written) {
			return false;
		}
	}
	for (const auto& self_sized: program.info.self_sized_buffers) {
		if (self_sized.written) {
			return false;
		}
	}
	auto& cache  = buffer.GetContext().GetTextureCache();
	bool  clears = false;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (!program.info.buffers[i].written) {
			continue;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (!cache.CoversMeta(descriptor.Base48(), descriptor.GetSize())) {
			return false;
		}
		clears = true;
	}
	if (!clears) {
		return false;
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource = program.info.buffers[i];
		if (!resource.written || resource.read) {
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			if (cache.OverlapsSurfaceMeta(descriptor.Base48(), descriptor.GetSize())) {
				return false;
			}
		}
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (program.info.buffers[i].written) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			(void)cache.ClearMeta({descriptor.Base48(), descriptor.GetSize()});
		}
	}
	return true;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

bool RenderExecutor::ConsumeReplicate(const ShaderBufferResource& destination, const ShaderBufferResource& source,
                                      uint64_t count, uint64_t pattern, uint32_t group_x) {
	const auto plain = [](const ShaderBufferResource& buffer) {
		const auto format = buffer.Format();
		return buffer.Stride() == 4 && !buffer.SwizzleEnabled() && buffer.IndexStride() == 0 &&
		       !buffer.AddTid() && buffer.Base48() != 0 &&
		       (format == Prospero::BufferFormat::k32UInt ||
		        format == Prospero::BufferFormat::k32SInt ||
		        format == Prospero::BufferFormat::k32Float);
	};
	if (count == 0 || pattern == 0 || !plain(destination) || !plain(source) ||
	    destination.Format() != source.Format() ||
	    destination.DstSelX() != source.DstSelX() || uint64_t {group_x} * 64u < count ||
	    count > destination.NumRecords() || pattern > source.NumRecords() ||
	    !m_context.IsMapped(destination.Base48(), count * 4u) ||
	    !m_context.IsMapped(source.Base48(), pattern * 4u) ||
	    m_context.GetTextureCache().IsRegionRegistered(destination.Base48(), count * 4u))
		return false;
	auto& buffers = m_context.GetBufferCache();
	m_context.GetOcclusionQueries().WaitForCounters(source.Base48(), pattern * 4u);
	FlushDeferredDispatchBarrier();
	if (buffers.ReplicateBuffer(destination.Base48(), count, source.Base48(), pattern)) {
		m_replicated = {destination.Base48(), source.Base48(), count, pattern};
		return true;
	}
	const uint64_t bytes = count * 4u;
	if (pattern < count || (destination.Base48() < source.Base48() + bytes &&
	                        source.Base48() < destination.Base48() + bytes))
		return false;
	buffers.CopyBuffer(destination.Base48(), source.Base48(), bytes, false, false);
	buffers.ScheduleCopyFeedback(destination.Base48(), bytes);
	m_replicated = {destination.Base48(), source.Base48(), count, pattern};
	return true;
}

bool RenderExecutor::TryLinearCopy(const HW::ComputeShaderInfo& cs, uint32_t group_x, uint32_t group_y,
                                   uint32_t group_z, uint32_t mode) {
	const auto& regs = cs.cs_regs;
	if (regs.user_sgpr != 12 || mode != 0x41u || regs.wave_size != 64 || regs.num_thread_x != 64 ||
	    regs.num_thread_y != 1 || regs.num_thread_z != 1 || !regs.tgid_x_en || regs.tgid_y_en || regs.tgid_z_en ||
	    regs.tg_size_en || regs.tidig_comp_cnt != 0 || group_y != 1 || group_z != 1)
		return false;
	ShaderBufferResource source, destination, parameters;
	std::memcpy(source.fields, cs.cs_user_sgpr.value, sizeof(source.fields));
	std::memcpy(destination.fields, cs.cs_user_sgpr.value + 4, sizeof(destination.fields));
	std::memcpy(parameters.fields, cs.cs_user_sgpr.value + 8, sizeof(parameters.fields));
	std::array<uint32_t, 2> controls {};
	if (parameters.Base48() == 0 || (parameters.Base48() & 3u) != 0 || parameters.GetSize() < sizeof(controls) ||
	    !LibKernel::Memory::TryReadGpuCleanBacking(parameters.Base48(), controls.data(), sizeof(controls)))
		return false;
	return controls[0] != 0 && ConsumeReplicate(destination, source, controls[0], controls[1], group_x);
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                          CommandBuffer& command, uint32_t group_x,
                                          uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Copy) {
		if (fill.words == 0 || fill.words > 4 || fill.resource >= resources.buffers.size() ||
		    fill.source >= resources.buffers.size() || fill.resource == fill.source) {
			return false;
		}
		if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
		    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
		    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
			return false;
		}
		if (input.dispatch_thread_dimensions &&
		    (input.dispatch_threads_num[0] != group_x || input.dispatch_threads_num[1] != 1 ||
		     input.dispatch_threads_num[2] != 1)) {
			return false;
		}
		const uint64_t invocations = input.dispatch_thread_dimensions
		                                 ? group_x
		                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
		if (invocations == 0 || invocations > uint64_t {UINT32_MAX} + 1) {
			return false;
		}
		const auto destination =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
		const auto source =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.source]);
		const bool raw = fill.pattern_elements != 0u;
		if (destination.Base48() == 0 || source.Base48() == 0 || destination.SwizzleEnabled() ||
		    source.SwizzleEnabled() || destination.IndexStride() != 0 || source.IndexStride() != 0 ||
		    destination.AddTid() || source.AddTid() || destination.OutOfBounds() == 3 ||
		    source.OutOfBounds() == 3) {
			return false;
		}
		uint64_t element_size = static_cast<uint64_t>(fill.words) * sizeof(uint32_t);
		if (raw) {
			if (destination.Stride() != element_size || source.Stride() != element_size) {
				return false;
			}
		} else {
			if (destination.Format() != source.Format() || destination.Stride() != source.Stride()) {
				return false;
			}
			const auto format       = destination.Format();
			const bool valid_format = [&] {
				if (destination.DstSelX() == 4 && source.DstSelX() == 4) {
					if (destination.Stride() == 4 &&
					    (format == Prospero::BufferFormat::k32UInt ||
					     format == Prospero::BufferFormat::k32SInt ||
					     format == Prospero::BufferFormat::k32Float)) {
						element_size = 4;
						return true;
					}
					if (destination.Stride() == 2 &&
					    (format == Prospero::BufferFormat::k16UInt ||
					     format == Prospero::BufferFormat::k16SInt ||
					     format == Prospero::BufferFormat::k16UNorm)) {
						element_size = 2;
						return true;
					}
					if (destination.Stride() == 1 &&
					    (format == Prospero::BufferFormat::k8UInt ||
					     format == Prospero::BufferFormat::k8SInt ||
					     format == Prospero::BufferFormat::k8UNorm)) {
						element_size = 1;
						return true;
					}
				}
				if (fill.words >= 2 && destination.Stride() == 8 &&
				    destination.DstSelXY() == 0x2cu && source.DstSelXY() == 0x2cu &&
				    (format == Prospero::BufferFormat::k32_32UInt ||
				     format == Prospero::BufferFormat::k32_32SInt ||
				     format == Prospero::BufferFormat::k32_32Float)) {
					element_size = 8;
					return true;
				}
				if (fill.words >= 3 && destination.Stride() == 12 &&
				    destination.DstSelXYZ() == 0x1acu && source.DstSelXYZ() == 0x1acu &&
				    (format == Prospero::BufferFormat::k32_32_32UInt ||
				     format == Prospero::BufferFormat::k32_32_32SInt ||
				     format == Prospero::BufferFormat::k32_32_32Float)) {
					element_size = 12;
					return true;
				}
				if (fill.words == 4 && destination.Stride() == 16 &&
				    destination.DstSelXYZW() == 0xfacu && source.DstSelXYZW() == 0xfacu &&
				    (format == Prospero::BufferFormat::k32_32_32_32UInt ||
				     format == Prospero::BufferFormat::k32_32_32_32SInt ||
				     format == Prospero::BufferFormat::k32_32_32_32Float)) {
					element_size = 16;
					return true;
				}
				return false;
			}();
			if (!valid_format) {
				return false;
			}
		}
		const uint64_t elements = std::min<uint64_t>(invocations, destination.NumRecords());
		if (elements == 0 || source.NumRecords() < elements) {
			return false;
		}
		const uint64_t bytes = elements * element_size;
		if (bytes == 0 || bytes > UINT32_MAX || bytes > UINT64_MAX - destination.Base48() ||
		    bytes > UINT64_MAX - source.Base48()) {
			return false;
		}
		if (destination.Base48() < source.Base48() + bytes &&
		    source.Base48() < destination.Base48() + bytes) {
			return false;
		}
		if (!m_context.IsMapped(destination.Base48(), bytes) ||
		    !m_context.IsMapped(source.Base48(), bytes)) {
			return false;
		}
		if (!FillSourcesDisjoint(resources.buffers, {destination.Base48(), bytes}, fill.resource)) {
			return false;
		}
		m_context.GetOcclusionQueries().WaitForCounters(source.Base48(), bytes);
		FlushDeferredDispatchBarrier();
		if (cache.IsRegionRegistered(destination.Base48(), bytes)) {
			return cache.CopyImageFromBuffer(destination.Base48(), source.Base48(), bytes);
		}
		m_context.GetBufferCache().CopyBuffer(destination.Base48(), source.Base48(), bytes, false,
		                                      false);
		return true;
	}
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Replicate) {
		if (!(mode == 0x41u && !input.dispatch_thread_dimensions &&
		      input.threads_num[0] == 64 && input.threads_num[1] == 1 && input.threads_num[2] == 1 &&
		      group_y == 1 && group_z == 1 &&
		      fill.resource < resources.buffers.size() && fill.source < resources.buffers.size() &&
		      fill.resource != fill.source))
			return false;
		const auto destination =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
		const auto source =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.source]);
		return ConsumeReplicate(destination, source, fill.bounded_elements, fill.pattern_elements, group_x);
	}
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::ColorImage2D) {
		if (mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u) ||
		    input.threads_num[0] == 0 || input.threads_num[1] == 0 ||
		    input.threads_num[0] != fill.group_stride[0] ||
		    input.threads_num[1] != fill.group_stride[1] || input.threads_num[2] != 1 ||
		    group_x == 0 || group_y == 0 || group_z != 1 ||
		    fill.resource >= program.info.images.size() ||
		    fill.resource >= resources.images.size()) {
			return false;
		}
		if (input.dispatch_thread_dimensions &&
		    (input.dispatch_threads_num[0] != group_x || input.dispatch_threads_num[1] != group_y ||
		     input.dispatch_threads_num[2] != 1)) {
			return false;
		}
		const uint64_t inv_x = input.dispatch_thread_dimensions
		                           ? group_x
		                           : static_cast<uint64_t>(group_x) * input.threads_num[0];
		const uint64_t inv_y = input.dispatch_thread_dimensions
		                           ? group_y
		                           : static_cast<uint64_t>(group_y) * input.threads_num[1];
		if (inv_x > UINT32_MAX || inv_y > UINT32_MAX) return false;
		uint32_t slot = fill.resource;
		if (program.info.images[fill.resource].indirect_mapping_offset ==
		    ShaderRecompiler::IR::RuntimeImageBank) {
			if (fill.resource >= resources.graphics_image_banks.size()) return false;
			const uint32_t arm = resources.graphics_image_banks[fill.resource] & 0xffu;
			if (arm != 0u) {
				uint32_t seen = 0u;
				slot          = UINT32_MAX;
				for (uint32_t i = 0; i < program.info.images.size(); ++i) {
					if (i == fill.resource) continue;
					if (program.info.images[i].indirect_root == fill.resource && ++seen == arm) {
						slot = i;
						break;
					}
				}
			}
		}
		if (slot >= resources.images.size() || slot >= program.info.images.size()) return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[slot]);
		const auto& resource   = program.info.images[slot];
		const bool  valid_type =
		    descriptor.Type() == Prospero::ImageType::kColor2D ||
		    (descriptor.Type() == Prospero::ImageType::kColor2DArray &&
		     descriptor.BaseArray5() == descriptor.Depth());
		if (descriptor.IsNull() || !valid_type || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip()) {
			return false;
		}
		const auto format = descriptor.Format();
		if (Prospero::BlockCompressedBytesPerBlock(format) != 0 ||
		    Prospero::IsFmaskTextureFormat(format) || Prospero::RemapTextureFormat(format) != format) {
			return false;
		}
		const auto format_info = ShaderRecompiler::Format::GetFormatInfo(format);
		using CT = ShaderRecompiler::Format::ComponentType;
		if (format_info.type != CT::Float && format_info.type != CT::Unorm &&
		    format_info.type != CT::Snorm && format_info.type != CT::Uint &&
		    format_info.type != CT::Sint) {
			return false;
		}
		const uint32_t mip_w = std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel());
		const uint32_t mip_h = std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel());
		const uint32_t off_x = fill.image_offset[0];
		const uint32_t off_y = fill.image_offset[1];
		if (off_x >= mip_w || off_y >= mip_h) return false;
		uint64_t cov_x = inv_x;
		uint64_t cov_y = inv_y;
		if (fill.bounded_elements != 0) {
			cov_x = std::min<uint64_t>(cov_x, fill.bounded_elements);
			cov_y = std::min<uint64_t>(cov_y, fill.pattern_elements);
		}
		const uint32_t clear_w = static_cast<uint32_t>(std::min<uint64_t>(cov_x, mip_w - off_x));
		const uint32_t clear_h = static_cast<uint32_t>(std::min<uint64_t>(cov_y, mip_h - off_y));
		if (clear_w == 0u || clear_h == 0u) return false;
		const bool full_mip =
		    off_x == 0u && off_y == 0u && clear_w == mip_w && clear_h == mip_h;
		const auto binding = ResolveTexture(resource, resources.images[slot]);
		if (!binding.image_id || binding.declined) return false;
		if (!FillSourcesDisjoint(resources.buffers, binding.desc.info.data)) return false;
		const uint32_t          swizzle = descriptor.DstSelXYZW();
		std::array<uint32_t, 4> ordered {};
		for (uint32_t component = 0; component < 4u; ++component) {
			for (uint32_t source = 0; source < 4u; ++source) {
				if (((swizzle >> (source * 3u)) & 7u) == 4u + component) {
					ordered[component] = fill.color_values[source];
					break;
				}
			}
		}
		vk::ClearValue clear {};
		if (format_info.type == CT::Uint) {
			clear.color.uint32 = ordered;
		} else if (format_info.type == CT::Sint) {
			for (uint32_t i = 0; i < 4u; ++i) {
				clear.color.int32[i] = static_cast<int32_t>(ordered[i]);
			}
		} else {
			for (uint32_t i = 0; i < 4u; ++i) {
				float value = 0.0f;
				std::memcpy(&value, &ordered[i], sizeof(value));
				if ((format_info.type == CT::Unorm || format_info.type == CT::Snorm) &&
				    std::isnan(value)) {
					return false;
				}
				clear.color.float32[i] = value;
			}
		}
		cache.CollectHotPagesOf(binding.image_id);
		Common::ScopedLock lock {cache.m_lock};
		auto&              image       = cache.GetImage(binding.image_id);
		const auto&        view        = binding.desc.view_info;
		const bool         same_format = view.format == image.backing.format;
		const bool         mutable_format =
		    !same_format && !image.info.IsBlock() &&
		    static_cast<bool>(image.backing.flags & vk::ImageCreateFlagBits::eMutableFormat) &&
		    vk::planeCount(view.format) == 1u && vk::planeCount(image.backing.format) == 1u &&
		    vk::blockSize(view.format) != 0u &&
		    vk::blockSize(view.format) == vk::blockSize(image.backing.format) &&
		    vk::texelsPerBlock(view.format) == 1u &&
		    vk::texelsPerBlock(image.backing.format) == 1u &&
		    std::string_view(vk::compatibilityClass(view.format)) ==
		        std::string_view(vk::compatibilityClass(image.backing.format)) &&
		    static_cast<bool>(image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
		    static_cast<bool>(m_context.GetGraphics().GetFormatProperties(view.format).optimalTilingFeatures &
		                      vk::FormatFeatureFlagBits::eColorAttachment);
		if (image.backing.image == nullptr || image.info.IsDepth() || image.info.IsVolume() ||
		    image.depth_id || image.is_depth_copy || image.is_stencil_copy ||
		    image.info.samples != 1 || (!same_format && !mutable_format) ||
		    view.base_level >= image.backing.mip_levels || view.base_layer >= image.backing.layers ||
		    view.layer_count != 1 ||
		    std::max(1u, image.info.extent.width >> view.base_level) != mip_w ||
		    std::max(1u, image.info.extent.height >> view.base_level) != mip_h) {
			return false;
		}
		if (full_mip) {
			if (same_format && !(image.backing.usage & vk::ImageUsageFlagBits::eTransferDst)) return false;
			FlushDeferredDispatchBarrier();
			const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, view.base_level, 1,
			                                       view.base_layer, 1};
			if (!cache.ClearImage(command, binding.image_id, view.format, range, clear)) {
				return false;
			}
		} else {
			FlushDeferredDispatchBarrier();
			const vk::Rect2D rect {{static_cast<int32_t>(off_x), static_cast<int32_t>(off_y)},
			                       {clear_w, clear_h}};
			if (!cache.ClearImageRect(command, binding.image_id, view.format,
			                          view.base_level, view.base_layer, rect, clear)) {
				return false;
			}
		}
		cache.TrackImageDownload(binding.image_id, cache.GetImage(binding.image_id));
		return true;
	}
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1 || resources.images.empty() || program.info.images.empty())
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		if (!binding.image_id || binding.declined) return false;
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		Common::ScopedLock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		FlushDeferredDispatchBarrier();
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		return cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	if ((descriptor.Base48() & 3u) != 0 || !m_context.IsMapped(descriptor.Base48(), size)) {
		return false;
	}
	FlushDeferredDispatchBarrier();
	const bool image_clear =
	    cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear);
	if (image_clear) {
		m_context.GetBufferCache().FillClearedImage(descriptor.Base48(), size, packed_clear);
	} else {
		if (cache.IsRegionRegistered(descriptor.Base48(), size)) {
			m_refused_fill = {descriptor.Base48(), size, packed_clear};
			return false;
		}
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

void RenderExecutor::CacheComputeDmaBases(const ShaderStageRuntime& stage) {
	const auto& info = stage.module->info.info;
	if (info.address_bases.empty() && info.user_address_bases.empty()) return;
	const auto back = [this](uint32_t low, uint32_t high) {
		const auto base = low | uint64_t {high} << 32u;
		if (base == 0) return;
		for (uint64_t index = 0; index <= 2; ++index) {
			const auto offset = index * BufferCache::CACHING_PAGESIZE;
			if (base > UINT64_MAX - offset) break;
			const auto page = base + offset;
			if (m_context.IsMapped(page, 1)) m_context.GetBufferCache().RequestDeviceRange(page, 1);
		}
	};
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (const auto [low, high]: info.address_bases) {
		if (low < flat.size() && high < flat.size()) back(flat[low], flat[high]);
	}
	for (const auto [low, high]: info.user_address_bases) {
		if (low < user.size() && high < user.size()) back(user[low], user[high]);
	}
}

static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address =
	    context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u, context.GetGpu().GetFrameNum(), program.shader_hash);
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

static std::array<uint32_t, 3> MaxWorkGroups(const GraphicContext& graphics) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	return {std::max(limits.maxComputeWorkGroupCount[0], 1u), std::max(limits.maxComputeWorkGroupCount[1], 1u),
	        std::max(limits.maxComputeWorkGroupCount[2], 1u)};
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	const auto groups = MaxWorkGroups(context.GetGraphics());
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		input.workgroup_counts[axis] = std::min(input.workgroup_counts[axis], groups[axis]);
	}
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

static uint32_t BindIndirectSharedMemory(RenderContext& context, const ShaderComputeInputInfo& input,
                                         PreparedBindings& bindings) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) return 0;
	auto& storage = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(), context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	const uint64_t bytes = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
	EXIT_IF(bytes == 0 || bytes > limit);
	bindings.shared_memory = {storage.Handle(), 0, limit};
	return static_cast<uint32_t>(limit / bytes);
}

static bool HasStorageWrites(const ShaderComputeInputInfo& input_info,
                             const PreparedBindings&       bindings, bool indirect_writes) {
	const auto& info   = input_info.stage.module->info.info;
	const auto& images = info.images;
	return bindings.shared_memory.buffer != nullptr || info.uses_gds ||
	       HasShaderBufferWrites(input_info.stage) || indirect_writes ||
	       std::ranges::any_of(images, [](const auto& image) {
		       return image.written &&
			          image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
	       });
}

RayTracingCheck& RenderExecutor::RtCheck() {
	if (m_rt_check == nullptr) {
		m_rt_check = std::make_shared<RayTracingCheck>(m_context);
	}
	return *m_rt_check;
}

WaveSplitCheck& RenderExecutor::SplitCheck() {
	if (m_split_check == nullptr) {
		m_split_check = std::make_shared<WaveSplitCheck>(m_context);
	}
	return *m_split_check;
}

static bool GenericComputeCheckEnabled() {
	static const bool enabled = [] {
		const char* setting = std::getenv("KYTY_GENERIC_COMPUTE_CHECK");
		return setting != nullptr && std::string_view(setting) == "1";
	}();
	return enabled;
}

bool RenderExecutor::BeginGenericCheck(const ShaderComputeInputInfo& exact, const CommandBuffer& buffer,
                                       ShaderComputeInputInfo& generic, ShaderRecompiler::IR::ResourceSnapshot& aligned) {
	if (!GenericComputeCheckEnabled()) return false;
	if (!m_generic_check) m_generic_check = std::make_shared<WaveSplitCheck>(m_context, true);
	generic = exact;
	return m_context.GetPipelineCache().GetGenericCheckStage(exact.stage, generic.stage, aligned) &&
	       m_generic_check->Sample(*exact.stage.module, exact, buffer) &&
	       m_generic_check->Begin(*generic.stage.module, *exact.stage.module);
}

void RenderExecutor::DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    bool async_compute) {
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& sh_ctx = buffer.GetShaders();

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch, Common::SkipLog::Cause::MissingComputeProgram, 0);
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	const auto shader_generation = ShaderMapGeneration();
	if (m_linear_copy_shader != 0 && cs_regs.cs_regs.data_addr == m_linear_copy_shader &&
	    shader_generation == m_linear_copy_generation && (++m_linear_copy_uses & 63u) != 0 &&
	    TryLinearCopy(cs_regs, thread_group_x, thread_group_y, thread_group_z, mode)) {
		FlushDeferredDispatchBarrier();
		ResetBindings();
		return;
	}

	const ThinOperation thin_operation(*this, Thin::OperationKind::Direct);
	const uint32_t      thin_groups[] {thread_group_x, thread_group_y, thread_group_z};
	if (TryThinDispatch(buffer, cs_regs, thin_groups, mode, async_compute)) {
		return;
	}

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = thread_group_x;
	input_info.workgroup_counts[1]        = thread_group_y;
	input_info.workgroup_counts[2]        = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	m_context.GetImageHeap().BeginDraw();
	const ShaderComputeInputInfo pristine = input_info;
	const ShaderModule* compute_module = nullptr;
	Common::SkipLog::Request(0);
	if (!TakeResolvedDispatch(input_info, compute_module)) {
		compute_module = ResolveComputeHere(cs_regs, input_info);
	}
	const bool fell_back = compute_module != nullptr && RtCheck().FallsBack(compute_module->info.shader_hash);
	if (fell_back) {
		m_resolved_reads        = nullptr;
		m_dispatch_resource_key = 0;
		input_info              = pristine;
		compute_module          = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, true);
	}
	if (compute_module == nullptr) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
		return;
	}
	const auto thread_dimensions = [&](ShaderComputeInputInfo& info) {
		if (use_thread_dimensions) {
			info.dispatch_threads_num[0] = thread_group_x;
			info.dispatch_threads_num[1] = thread_group_y;
			info.dispatch_threads_num[2] = thread_group_z;
		}
	};
	thread_dimensions(input_info);

	const auto& resources = *input_info.stage.resources;
	m_replicated[2] = 0;
	m_refused_fill  = {};
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer) ||
	     TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y,
	                           thread_group_z, mode))) {
		if (m_replicated[2] != 0 && ::Loader::DemonsSoulsTitle::IsSupportedGame() &&
		    (cs_regs.cs_regs.data_addr != m_linear_copy_shader || shader_generation != m_linear_copy_generation) &&
		    cs_regs.cs_regs.user_sgpr == 12) {
			ShaderBufferResource source, destination, parameters;
			std::memcpy(source.fields, cs_regs.cs_user_sgpr.value, sizeof(source.fields));
			std::memcpy(destination.fields, cs_regs.cs_user_sgpr.value + 4, sizeof(destination.fields));
			std::memcpy(parameters.fields, cs_regs.cs_user_sgpr.value + 8, sizeof(parameters.fields));
			std::array<uint32_t, 2> controls {};
			if (destination.Base48() == m_replicated[0] && source.Base48() == m_replicated[1] &&
			    parameters.Base48() != 0 && (parameters.Base48() & 3u) == 0 &&
			    LibKernel::Memory::TryReadGpuCleanBacking(parameters.Base48(), controls.data(), sizeof(controls)) &&
			    controls[0] == m_replicated[2] && controls[1] == m_replicated[3]) {
				m_linear_copy_shader     = cs_regs.cs_regs.data_addr;
				m_linear_copy_generation = shader_generation;
				m_linear_copy_uses       = 0;
			}
		}
		NoteThinRefused(Thin::Refusal::CpuConsumed, true);
		FlushDeferredDispatchBarrier();
		ResetBindings();
		return;
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}

	const auto record = [&](ShaderComputeInputInfo& input_info, uint32_t rt_pass) {
		const auto& program   = input_info.stage.module->info;
		const auto& resources = *input_info.stage.resources;
		buffer.EndRendering();
		Common::SkipLog::Request(0);
		auto* compiled = m_context.GetPipelineCache().GetComputePipeline(input_info);
		if (!compiled) {
			Common::SkipLog::LostAfterLookup(Common::SkipLog::Kind::Dispatch, input_info.stage.module->info.shader_hash);
			return;
		}
		auto& pipeline = *compiled;
		if (!RuntimeTablesFit(input_info.stage)) {
			Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
			return;
		}
		auto& bindings = ComputeBindings(input_info.stage);
		PrepareBindings(input_info.stage, bindings);
		if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
			ShaderRecompiler::IR::WriteDispatchExtent(&bindings.shader_data[program.bindings.dispatch_thread_dword],
			                                          input_info.dispatch_threads_num,
			                                          m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress());
		}
		PreparedBindings* descriptor_stage = &bindings;
		CacheComputeDmaBases(input_info.stage);
		FindBuffers(std::span {&descriptor_stage, 1u});
		const bool indirect_writes = PrepareIndirectWriteTargets(m_context, bindings) |
		                             PrepareSelfSizedBuffers(m_context, input_info.stage);
		if (!program.info.uses_dma &&
		    program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::FaultBuffer)] != 0) {
			m_context.PrepareHackMarks();
		}
		if (program.info.uses_dma) {
			m_context.CacheDmaBases(input_info.stage);
			const ShaderStageRuntime* const dma_stage = &input_info.stage;
			m_context.PrepareShaderBda(std::span {&dma_stage, 1}, MayWriteThroughDeviceAddresses(program));
		}
		PrepareRayQuery(m_context, input_info.stage, bindings);
		if (program.info.uses_image_heap) {
			m_context.GetImageHeap().Rebind(*this);
		}
		const ShaderRecompiler::IR::ComputeOverwriteDispatch overwrite_dispatch {
		    .groups                = {thread_group_x, thread_group_y, thread_group_z},
		    .threads               = {input_info.threads_num[0], input_info.threads_num[1], input_info.threads_num[2]},
		    .dispatch_threads      = {input_info.dispatch_threads_num[0], input_info.dispatch_threads_num[1],
		                              input_info.dispatch_threads_num[2]},
		    .use_thread_dimensions = use_thread_dimensions};
		RebindImages(bindings, rt_pass == 0 ? &overwrite_dispatch : nullptr);
		BindSharedMemory(m_context, input_info, bindings);
		const uint64_t invocations_x = use_thread_dimensions ? 0u
		    : uint64_t {input_info.threads_num[0]} * thread_group_x;
		const ShaderRecompiler::IR::BufferReachDispatch reach_dispatch {
		    .groups  = {thread_group_x, thread_group_y, thread_group_z},
		    .threads = {input_info.threads_num[0], input_info.threads_num[1], input_info.threads_num[2]}};
		RebindBuffers(bindings, invocations_x, rt_pass == 0 || rt_pass >= 5 ? &reach_dispatch : nullptr);
		m_context.GetOcclusionQueries().WriteForReaders();

		const bool counted =
		    PrepareNativeRayTracing(m_context, buffer, cs_regs, bindings, rt_pass == 1, rt_pass != 2 && !fell_back);
		if (rt_pass == 1) {
			RtCheck().Before(bindings);
		} else if (rt_pass == 5) {
			m_generic_check->Before(bindings);
			if (!m_generic_check->Active()) {
				ResetBindings();
				return;
			}
		} else if (rt_pass == 3) {
			SplitCheck().Before(bindings);
		}
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
		const auto vk_buffer = buffer.Handle();
#if defined(ANYPS5_KYTY)
		m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
		                                                              program.shader_hash);
#endif
		bool has_storage_writes = HasStorageWrites(input_info, bindings, indirect_writes);
		if (rt_pass == 0) {
			LearnThinDispatch(input_info, pipeline, bindings, cs_regs, mode, has_storage_writes, indirect_writes);
		} else {
			NoteThinRefused(Thin::Refusal::Checks, false);
		}
		const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
		if (has_storage_writes && !chained) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
		if (Config::GraphicsDebugDumpEnabled()) {
			const auto sampled_images = std::count_if(
			    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
				    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
			    });
			const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
			LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
			     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
			     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
			     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
			     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
			     m_context.GetCommandScheduler().CurrentTick(),
			     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     input_info.threads_num[0], input_info.threads_num[1],
			     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
			     sampled_images, program.info.images.size() - sampled_images,
			     program.info.samplers.size(),
			     program.bindings.UsesPushData()
			         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
			         : 0u);
			for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
				const auto& buffer = program.info.buffers[i];
				const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
				     " stride=%u records=%u format=%u\n",
				     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
				     r.Stride(), r.NumRecords(), r.RawFormat());
			}
			for (uint32_t i = 0; i < program.info.images.size(); i++) {
				const auto& image = program.info.images[i];
				const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
				const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
				LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
				     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
				     i, image.source, image.written ? "read-write" : "read-only",
				     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
				         ? "true"
				         : "false",
				     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
				     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
				     static_cast<uint32_t>(r.Depth()) + 1u,
				     r.Type() == Prospero::ImageType::kColor2DMsaa ||
				             r.Type() == Prospero::ImageType::kColor2DMsaaArray
				         ? 1u
				         : static_cast<uint32_t>(max_mip) + 1u,
				     static_cast<uint32_t>(r.TileMode()));
			}
			for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
				const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
				    resources.samplers[program.info.samplers[i].snapshot_index]);
				LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
				     "lod=%u-%u bias=%d\n",
				     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
				     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
				     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
				     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
				     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
				     static_cast<int32_t>(r.LodBias()));
			}
		}

		if (rt_pass == 5 || rt_pass == 6) m_generic_check->Timestamp(vk_buffer, rt_pass == 5 ? 0 : 2);
		if (GpuBreadcrumbs::PerOperation()) GpuBreadcrumbs::NoteProgram(*input_info.stage.module);
		pipeline.last_use = PipelineCache::UseClock();
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
		m_context.NoteFirstGuestCommand(true);
		constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
		const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
		                                   std::max(input_info.threads_num[1], 1u) *
		                                   std::max(input_info.threads_num[2], 1u);
		if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
		    group_threads <= input_info.wave_size && !input_info.lds_storage) {
			for (uint32_t z = 0; z < thread_group_z; ++z) {
				for (uint32_t y = 0; y < thread_group_y; ++y) {
					for (uint32_t x = 0; x < thread_group_x; ++x) {
						if ((x | y | z) != 0u) {
							ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
						}
						vk_buffer.dispatchBase(x, y, z, 1, 1, 1);
					}
				}
			}
		} else {
			vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);
		}
		if (rt_pass == 5 || rt_pass == 6) m_generic_check->Timestamp(vk_buffer, rt_pass == 5 ? 1 : 3);
		NoteLinkedDispatch(*input_info.stage.module, pipeline);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		if (rt_pass == 1) {
			RtCheck().AfterOracle(bindings, counted);
		} else if (rt_pass == 2) {
			RtCheck().AfterGuest(bindings);
		} else if (rt_pass == 3) {
			SplitCheck().AfterSplit(bindings);
		} else if (rt_pass == 4) {
			SplitCheck().AfterPairs(bindings);
		} else if (rt_pass == 5) {
			m_generic_check->AfterSplit(bindings);
		} else if (rt_pass == 6) {
			m_generic_check->AfterPairs(bindings);
		}

		if (has_storage_writes) {
			m_deferred_barrier       = true;
			m_deferred_barrier_queue = m_guest_queue;
		}
		ResetBindings();
		if (m_refused_fill.address != 0) {
			m_context.GetTextureCache().NoteMetaFill(m_refused_fill.address, m_refused_fill.size,
			                                         m_refused_fill.value, false);
		}
	};
	if (GenericComputeCheckEnabled()) {
		ShaderComputeInputInfo generic;
		ShaderRecompiler::IR::ResourceSnapshot aligned;
		if (BeginGenericCheck(input_info, buffer, generic, aligned)) {
			record(generic, 5);
			record(input_info, m_generic_check->Active() ? 6 : 0);
			return;
		}
	}
	if (RtCheck().Sample(*compute_module, buffer)) {
		const auto             hash   = compute_module->info.shader_hash;
		ShaderComputeInputInfo guest  = pristine;
		bool                   queued = false;
		const auto* guest_module = m_context.GetPipelineCache().GetGuestComputeProgramQueued(cs_regs, guest, queued);
		if (guest_module != nullptr) {
			thread_dimensions(guest);
		}
		if (guest_module == nullptr || m_context.GetPipelineCache().TryGetComputePipeline(guest) == nullptr) {
			RtCheck().Defer(hash, queued);
		} else if (RtCheck().Begin(hash)) {
			record(input_info, 1);
			if (RtCheck().Active()) {
				record(guest, 2);
			}
			return;
		}
	} else if (SplitCheck().Sample(*compute_module, input_info, buffer)) {
		ShaderComputeInputInfo pairs  = pristine;
		bool                   queued = false;
		const auto* pairs_module = m_context.GetPipelineCache().GetLanePairsComputeProgramQueued(cs_regs, pairs, queued);
		if (pairs_module != nullptr) {
			thread_dimensions(pairs);
		}
		if (pairs_module == nullptr || m_context.GetPipelineCache().TryGetComputePipeline(pairs) == nullptr) {
			SplitCheck().Defer(compute_module->info.shader_hash, queued);
		} else if (SplitCheck().Begin(*compute_module, *pairs_module)) {
			record(SplitCheck().Witness() ? pairs : input_info, 3);
			if (SplitCheck().Active()) {
				record(pairs, 4);
			}
			return;
		}
	}
	const uint32_t dispatch_groups[] {thread_group_x, thread_group_y, thread_group_z};
	if (!Config::GraphicsDebugDumpEnabled() &&
	    TryThinResolvedDispatch(buffer, cs_regs, input_info, dispatch_groups, mode, async_compute)) {
		return;
	}
	record(input_info, 0);
}

struct IndirectThreadClamps {
	static constexpr uint32_t Slots = 4096;
	static_assert((Slots & (Slots - 1u)) == 0u);

	struct PendingEntry {
		uint32_t slot        = 0;
		uint64_t shader_hash = 0;
	};

	IndirectThreadClamps(GraphicContext& graphics, CommandScheduler& scheduler)
	    : stride(std::max<uint64_t>(sizeof(uint32_t), graphics.GetPhysicalDeviceProperties().limits.nonCoherentAtomSize)),
	      buffer(graphics, scheduler, MemoryUsage::Download, 0, AllFlags, Slots * stride, MemoryTelemetry::Kind::Indirect) {}

	uint32_t Acquire(uint64_t tick, uint64_t shader_hash, bool& schedule_drain) {
		Common::LockGuard lock(mutex);
		uint32_t acquired = Slots;
		for (uint32_t tries = 0; tries < Slots; ++tries) {
			const auto slot = next++ & (Slots - 1u);
			if (!pending[slot]) {
				pending[slot] = true;
				acquired      = slot;
				break;
			}
		}
		if (acquired == Slots) {
			schedule_drain = false;
			return Slots;
		}
		if (!batches.empty() && batches.back().first == tick) {
			batches.back().second.push_back({acquired, shader_hash});
			schedule_drain = false;
		} else {
			std::vector<PendingEntry> entries;
			if (!free_batches.empty()) {
				entries = std::move(free_batches.back());
				free_batches.pop_back();
				entries.clear();
			} else {
				entries.reserve(64);
			}
			entries.push_back({acquired, shader_hash});
			batches.emplace_back(tick, std::move(entries));
			schedule_drain = true;
		}
		return acquired;
	}

	void FinishTick(uint64_t tick) {
		std::vector<PendingEntry> entries;
		{
			Common::LockGuard lock(mutex);
			for (auto it = batches.begin(); it != batches.end(); ++it) {
				if (it->first == tick) {
					entries = std::move(it->second);
					batches.erase(it);
					break;
				}
			}
		}
		if (entries.empty()) {
			return;
		}
		for (size_t first = 0; first < entries.size();) {
			size_t end = first + 1;
			while (end < entries.size() && entries[end].slot == entries[end - 1].slot + 1u) {
				++end;
			}
			buffer.Invalidate(entries[first].slot * stride, (end - first) * stride);
			first = end;
		}
		const auto* mapped = buffer.Mapped().data();
		for (const auto& entry: entries) {
			uint32_t clamped = 0;
			std::memcpy(&clamped, mapped + entry.slot * stride, sizeof(clamped));
			EXIT_IF(clamped == 2u);
			if (clamped != 0u) {
				Common::HackNotice::Report(
				    "indirect dispatch group count clamped to maxComputeWorkGroupCount on the GPU",
				    "IndirectThreadPass", entry.shader_hash, 0);
			}
		}
		Common::LockGuard lock(mutex);
		for (const auto& entry: entries) {
			pending[entry.slot] = false;
		}
		entries.clear();
		if (free_batches.size() < 16) {
			free_batches.push_back(std::move(entries));
		}
	}

	uint64_t                                                  stride;
	Buffer                                                    buffer;
	Common::Mutex                                             mutex;
	std::array<bool, Slots>                                   pending {};
	std::deque<std::pair<uint64_t, std::vector<PendingEntry>>> batches;
	std::vector<std::vector<PendingEntry>>                    free_batches;
	uint32_t                                                  next = 0;
};

struct IndirectThreadPass {
	IndirectThreadPass(GraphicContext& graphics, CommandScheduler& scheduler)
	    : graphics(graphics), scheduler(scheduler), max_groups(MaxWorkGroups(graphics)),
	      clamps(std::make_shared<IndirectThreadClamps>(graphics, scheduler)) {
		const vk::DescriptorSetLayoutBinding bindings[] {
		    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		    {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		};
		vk::DescriptorSetLayoutCreateInfo layout_info {};
		layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
		layout_info.bindingCount = static_cast<uint32_t>(std::size(bindings));
		layout_info.pBindings    = bindings;
		RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
		                                                               &descriptor_layout),
		                     "create indirect-thread descriptor layout");
		vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo pipeline_layout_info {};
		pipeline_layout_info.setLayoutCount         = 1;
		pipeline_layout_info.pSetLayouts            = &descriptor_layout;
		pipeline_layout_info.pushConstantRangeCount = 1;
		pipeline_layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
		                                                          &pipeline_layout),
		                     "create indirect-thread pipeline layout");
		const auto module = CompileSPV(INDIRECT_THREAD_DISPATCH_SPV, graphics.device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = pipeline_layout;
		const auto result =
		    MemoryTelemetry::Create(graphics.device, nullptr, pipeline_info, pipeline);
		graphics.device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create indirect-thread pipeline");
	}
	~IndirectThreadPass() {
		MemoryTelemetry::Destroy(graphics.device, pipeline);
		graphics.device.destroyPipelineLayout(pipeline_layout, nullptr);
		graphics.device.destroyDescriptorSetLayout(descriptor_layout, nullptr);
	}
	KYTY_CLASS_NO_COPY(IndirectThreadPass);

	struct Push {
		uint32_t local_size[3];
		uint32_t args_index;
		uint32_t groups_index;
		uint32_t limit_index;
		uint32_t shared_groups;
		uint32_t padding;
		uint32_t max_groups[3];
		uint32_t clamp_slot;
	};

	template <typename Recorder>
	void Record(const Recorder& vk_buffer, const vk::DescriptorBufferInfo (&infos)[3], Push push,
	            uint64_t shader_hash, bool include_write_hazard = false, bool compute_chained = false) {
		const auto tick = scheduler.CurrentTick();
		bool       schedule_drain = false;
		auto       slot = clamps->Acquire(tick, shader_hash, schedule_drain);
		if (slot == IndirectThreadClamps::Slots) {
			clamps = std::make_shared<IndirectThreadClamps>(graphics, scheduler);
			slot   = clamps->Acquire(tick, shader_hash, schedule_drain);
		}
		push.clamp_slot = static_cast<uint32_t>(slot * clamps->stride / sizeof(uint32_t));
		const vk::DescriptorBufferInfo all[] {infos[0], infos[1], infos[2],
		                                      {clamps->buffer.Handle(), 0, clamps->buffer.Size()}};
		std::array<vk::WriteDescriptorSet, 4> writes {};
		for (uint32_t index = 0; index < writes.size(); ++index) {
			writes[index].dstBinding      = index;
			writes[index].descriptorCount = 1;
			writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
			writes[index].pBufferInfo     = &all[index];
		}
		std::copy(max_groups.begin(), max_groups.end(), std::begin(push.max_groups));
		vk::MemoryBarrier2 before {
		    .srcStageMask  = (compute_chained
		                          ? (vk::PipelineStageFlagBits2::eComputeShader |
		                             vk::PipelineStageFlagBits2::eTransfer)
		                          : vk::PipelineStageFlagBits2::eAllCommands) |
		                     vk::PipelineStageFlagBits2::eHost,
		    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite |
		                     vk::AccessFlagBits2::eHostWrite,
		    .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
		    .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
		if (include_write_hazard) {
			before.srcAccessMask |= vk::AccessFlagBits2::eMemoryWrite;
		}
		vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(before));
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
		vk_buffer.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, writes);
		vk_buffer.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		vk_buffer.dispatch(1, 1, 1);
		vk::MemoryBarrier2 after {
		    .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
		    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
		    .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect |
		                     vk::PipelineStageFlagBits2::eComputeShader,
		    .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
		                     vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eUniformRead};
		if (include_write_hazard) {
			after.dstAccessMask |= vk::AccessFlagBits2::eShaderWrite;
		}
		vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(after));
		if (schedule_drain) {
			scheduler.Current().DeferHostReadBarrier(clamps->buffer.Handle(),
			                                         vk::PipelineStageFlagBits::eComputeShader,
			                                         vk::AccessFlagBits::eShaderWrite);
			scheduler.DeferHostOperation([clamps = clamps, tick] { clamps->FinishTick(tick); });
		}
	}

	GraphicContext&                       graphics;
	CommandScheduler&                     scheduler;
	vk::DescriptorSetLayout               descriptor_layout = nullptr;
	vk::PipelineLayout                    pipeline_layout   = nullptr;
	vk::Pipeline                          pipeline          = nullptr;
	std::array<uint32_t, 3>               max_groups {};
	std::shared_ptr<IndirectThreadClamps> clamps;
};

static IndirectThreadPass& ThreadPass(
    std::unique_ptr<IndirectThreadPass, void (*)(IndirectThreadPass*)>& pass, RenderContext& context) {
	if (!pass) {
		pass = {new IndirectThreadPass(context.GetGraphics(), context.GetCommandScheduler()),
		        [](IndirectThreadPass* pass) { delete pass; }};
	}
	return *pass;
}

void RenderExecutor::DispatchIndirectThreads(CommandBuffer& buffer, uint64_t args_addr,
                                             uint32_t mode, bool async_compute) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) == 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch, Common::SkipLog::Cause::MissingComputeProgram, 0);
		return;
	}
	ShaderComputeInputInfo input_info {};
	m_context.GetImageHeap().BeginDraw();
	const ShaderModule*    compute_module = nullptr;
	Common::SkipLog::Request(0);
	if (!TakeResolvedDispatch(input_info, compute_module)) {
		input_info.async_compute              = async_compute;
		input_info.dispatch_thread_dimensions = true;
		input_info.dispatch_indirect_threads  = true;
		compute_module = ResolveComputeHere(cs_regs, input_info);
	}
	if (compute_module == nullptr) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
		return;
	}
	const auto& program = input_info.stage.module->info;
	if (input_info.stage.resources->specialization_reads.empty() &&
	    TryConsumeComputeMetaClear(input_info, buffer)) {
		FlushDeferredDispatchBarrier();
		ResetBindings();
		return;
	}
	buffer.EndRendering();
	Common::SkipLog::Request(0);
	auto* compiled = m_context.GetPipelineCache().GetComputePipeline(input_info);
	if (!compiled) {
		Common::SkipLog::LostAfterLookup(Common::SkipLog::Kind::Dispatch, input_info.stage.module->info.shader_hash);
		return;
	}
	auto& pipeline = *compiled;
	if (!RuntimeTablesFit(input_info.stage)) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
		return;
	}
	auto& bindings = ComputeBindings(input_info.stage);
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	const bool self_sized_writes = PrepareSelfSizedBuffers(m_context, input_info.stage);
	if (!program.info.uses_dma &&
	    program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::FaultBuffer)] != 0) {
		m_context.PrepareHackMarks();
	}
	if (program.info.uses_dma) {
		m_context.CacheDmaBases(input_info.stage);
		const ShaderStageRuntime* const dma_stage = &input_info.stage;
		m_context.PrepareShaderBda(std::span {&dma_stage, 1}, MayWriteThroughDeviceAddresses(program));
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	const bool indirect_writes = PrepareIndirectWriteTargets(m_context, bindings) | self_sized_writes;
	constexpr uint64_t ArgsSize = 3 * sizeof(uint32_t);
	const auto shared_groups = BindIndirectSharedMemory(m_context, input_info, bindings);
	const auto [args_buffer, args_offset] =
	    m_context.GetBufferCache().ObtainRange(args_addr, ArgsSize, false);
	EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
	auto&                         stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const std::array<uint32_t, 8> scratch_init {};
	constexpr uint32_t            LimitIndex = 4;
	RebindBuffers(bindings);
	m_context.GetOcclusionQueries().WriteForReaders();
	const auto                    scratch_offset =
	    m_context.GetBufferCache().StreamUpload(scratch_init.data(), sizeof(scratch_init), 256);
	if (const auto dword = program.bindings.dispatch_thread_dword; dword != ShaderRecompiler::IR::PushData::NoStart) {
		ShaderRecompiler::IR::WriteDispatchExtentAddress(
		    &bindings.shader_data[dword], stream.BufferDeviceAddress() + scratch_offset + LimitIndex * sizeof(uint32_t));
	}
	PrepareNativeRayTracing(m_context, buffer, cs_regs, bindings);

	auto&      pass      = ThreadPass(m_indirect_thread_pass, m_context);
	const auto alignment = m_context.GetGraphics().StorageMinAlignment();
	const auto args_base = Common::AlignDown(args_offset, alignment);
	const vk::DescriptorBufferInfo infos[] {
	    {args_buffer->Handle(), args_base, args_offset - args_base + ArgsSize},
	    {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	    {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	};
	IndirectThreadPass::Push push {};
	push.local_size[0]  = std::max(cs_regs.cs_regs.num_thread_x, 1u);
	push.local_size[1]  = std::max(cs_regs.cs_regs.num_thread_y, 1u);
	push.local_size[2]  = std::max(cs_regs.cs_regs.num_thread_z, 1u);
	push.args_index     = static_cast<uint32_t>((args_offset - args_base) / sizeof(uint32_t));
	push.groups_index   = 0;
	push.limit_index    = LimitIndex;
	push.shared_groups  = shared_groups;
	const bool has_storage_writes = HasStorageWrites(input_info, bindings, indirect_writes);
	const bool chained            = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
	pass.Record(buffer.Handle(), infos, push, program.shader_hash, has_storage_writes && !chained, chained);

	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer = buffer.Handle();
#if defined(ANYPS5_KYTY)
	m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
	                                                              program.shader_hash);
#endif
	if (GpuBreadcrumbs::PerOperation()) GpuBreadcrumbs::NoteProgram(*input_info.stage.module);
	pipeline.last_use = PipelineCache::UseClock();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	m_context.NoteFirstGuestCommand(true);
	vk_buffer.dispatchIndirect(stream.Handle(), scratch_offset);
	NoteLinkedDispatch(*input_info.stage.module, pipeline);
	if (has_storage_writes) {
		m_deferred_barrier       = true;
		m_deferred_barrier_queue = m_guest_queue;
	}
	ResetBindings();
}

bool RenderExecutor::RecordIndirectDispatchArgs(CommandBuffer& buffer, uint64_t args_addr, bool cpu_args,
                                                const vk::DispatchIndirectCommand& args, uint32_t shared_groups,
                                                uint64_t shader_hash, vk::Buffer& dispatch_buffer,
                                                uint64_t& dispatch_offset, bool include_write_hazard,
                                                bool compute_chained) {
	const auto [args_buffer, args_offset] =
	    m_context.GetBufferCache().ObtainRange(args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF((args_offset & 3u) != 0);
	auto& stream    = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	dispatch_buffer = args_buffer->Handle();
	dispatch_offset = args_offset;
	if (cpu_args) {
		const auto limits = MaxWorkGroups(m_context.GetGraphics());
		if (args.x > limits[0] || args.y > limits[1] || args.z > limits[2]) {
			const vk::DispatchIndirectCommand clamped {std::min(args.x, limits[0]), std::min(args.y, limits[1]),
			                                           std::min(args.z, limits[2])};
			dispatch_offset = m_context.GetBufferCache().StreamUpload(&clamped, sizeof(clamped), 16);
			dispatch_buffer = stream.Handle();
			Common::HackNotice::Report("indirect dispatch group count clamped to maxComputeWorkGroupCount",
			                           "RenderExecutor::DispatchIndirect", shader_hash, 0);
		}
		return false;
	}
	const std::array<uint32_t, 8> scratch_init {};
	const auto scratch_offset =
	    m_context.GetBufferCache().StreamUpload(scratch_init.data(), sizeof(scratch_init), 256);
	const auto alignment = m_context.GetGraphics().StorageMinAlignment();
	const auto args_base = Common::AlignDown(args_offset, alignment);
	const vk::DescriptorBufferInfo infos[] {
	    {args_buffer->Handle(), args_base, args_offset - args_base + sizeof(vk::DispatchIndirectCommand)},
	    {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	    {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	};
	IndirectThreadPass::Push push {};
	push.local_size[0] = 1;
	push.local_size[1] = 1;
	push.local_size[2] = 1;
	push.args_index    = static_cast<uint32_t>((args_offset - args_base) / sizeof(uint32_t));
	push.groups_index  = 0;
	push.limit_index   = 4;
	push.shared_groups = shared_groups;
	ThreadPass(m_indirect_thread_pass, m_context)
	    .Record(buffer.Handle(), infos, push, shader_hash, include_write_hazard, compute_chained);
	dispatch_buffer = stream.Handle();
	dispatch_offset = scratch_offset;
	return true;
}

void RenderExecutor::DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
                                      bool async_compute) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	const bool cpu_args = !m_context.GetCommandScheduler().HasPendingGuestOperations(args_addr, sizeof(args)) &&
	                      !m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	                      !m_context.GetTextureCache().IsRegionGpuModified(args_addr, sizeof(args)) &&
	                      LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args));
	if (cpu_args && (args.x == 0 || args.y == 0 || args.z == 0)) {
		return;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch, Common::SkipLog::Cause::MissingComputeProgram, 0);
		return;
	}
	const ThinOperation thin_operation(*this, Thin::OperationKind::Indirect);
	const uint32_t      thin_groups[3] {};
	if (TryThinDispatch(buffer, cs_regs, thin_groups, mode, async_compute, args_addr, cpu_args, args)) {
		return;
	}
	ShaderComputeInputInfo input_info {};
	m_context.GetImageHeap().BeginDraw();
	ShaderComputeInputInfo pristine {};
	pristine.async_compute         = async_compute;
	pristine.indirect_args_address = args_addr;
	const ShaderModule* compute_module = nullptr;
	Common::SkipLog::Request(0);
	if (!TakeResolvedDispatch(input_info, compute_module)) {
		input_info     = pristine;
		compute_module = ResolveComputeHere(cs_regs, input_info);
	}
	const bool fell_back = compute_module != nullptr && RtCheck().FallsBack(compute_module->info.shader_hash);
	if (fell_back) {
		m_resolved_reads        = nullptr;
		m_dispatch_resource_key = 0;
		input_info              = pristine;
		compute_module          = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, true);
	}
	if (compute_module == nullptr) {
		Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
		return;
	}
	const auto record = [&](ShaderComputeInputInfo& input_info, uint32_t rt_pass) {
		buffer.EndRendering();
		Common::SkipLog::Request(0);
		auto* compiled = m_context.GetPipelineCache().GetComputePipeline(input_info);
		if (!compiled) {
			Common::SkipLog::LostAfterLookup(Common::SkipLog::Kind::Dispatch, input_info.stage.module->info.shader_hash);
			return;
		}
		auto& pipeline = *compiled;
		if (!RuntimeTablesFit(input_info.stage)) {
			Common::SkipLog::Lost(Common::SkipLog::Kind::Dispatch);
			return;
		}
		auto& bindings = ComputeBindings(input_info.stage);
		PrepareBindings(input_info.stage, bindings);
		const auto& program = input_info.stage.module->info;
		if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
			ShaderRecompiler::IR::WriteDispatchExtent(&bindings.shader_data[program.bindings.dispatch_thread_dword],
			                                          input_info.dispatch_threads_num,
			                                          m_context.GetBufferCache().GetNullBuffer().BufferDeviceAddress());
		}
		PreparedBindings* descriptor_stage = &bindings;
		CacheComputeDmaBases(input_info.stage);
		FindBuffers(std::span {&descriptor_stage, 1u});
		const bool indirect_writes = PrepareIndirectWriteTargets(m_context, bindings) |
		                             PrepareSelfSizedBuffers(m_context, input_info.stage);
		if (!program.info.uses_dma &&
		    program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::FaultBuffer)] != 0) {
			m_context.PrepareHackMarks();
		}
		if (program.info.uses_dma) {
			m_context.CacheDmaBases(input_info.stage);
			const ShaderStageRuntime* const dma_stage = &input_info.stage;
			m_context.PrepareShaderBda(std::span {&dma_stage, 1}, MayWriteThroughDeviceAddresses(program));
		}
		PrepareRayQuery(m_context, input_info.stage, bindings);
		uint32_t shared_groups = 0;
		if (cpu_args) {
			input_info.workgroup_counts[0] = args.x;
			input_info.workgroup_counts[1] = args.y;
			input_info.workgroup_counts[2] = args.z;
			BindSharedMemory(m_context, input_info, bindings);
		} else {
			shared_groups = BindIndirectSharedMemory(m_context, input_info, bindings);
		}
		if (program.info.uses_image_heap) {
			m_context.GetImageHeap().Rebind(*this);
		}
		const auto                                           limits = MaxWorkGroups(m_context.GetGraphics());
		const bool                                           unclamped_cpu =
		    rt_pass == 0 && cpu_args && args.x <= limits[0] && args.y <= limits[1] && args.z <= limits[2];
		const ShaderRecompiler::IR::ComputeOverwriteDispatch overwrite_dispatch {
		    .groups                = {args.x, args.y, args.z},
		    .threads               = {input_info.threads_num[0], input_info.threads_num[1], input_info.threads_num[2]},
		    .dispatch_threads      = {},
		    .use_thread_dimensions = false};
		RebindImages(bindings, unclamped_cpu ? &overwrite_dispatch : nullptr);
		RebindBuffers(bindings);
		m_context.GetOcclusionQueries().WriteForReaders();
		const bool counted = PrepareNativeRayTracing(m_context, buffer, cs_regs, bindings, rt_pass == 1,
		                                             rt_pass != 2 && !fell_back);
		if (rt_pass == 1) {
			RtCheck().Before(bindings);
		} else if (rt_pass == 5) {
			m_generic_check->Before(bindings);
			if (!m_generic_check->Active()) {
				ResetBindings();
				return;
			}
		}
		const bool has_storage_writes = HasStorageWrites(input_info, bindings, indirect_writes);
		const bool will_chain         = m_dispatch_chained && m_deferred_barrier;
		vk::Buffer dispatch_buffer    = nullptr;
		uint64_t   dispatch_offset    = 0;
		const bool args_synced        = RecordIndirectDispatchArgs(buffer, args_addr, cpu_args, args, shared_groups,
		                                                           program.shader_hash, dispatch_buffer, dispatch_offset,
		                                                           has_storage_writes && !will_chain, will_chain);
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
#if defined(ANYPS5_KYTY)
		m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
		                                                              program.shader_hash);
#endif
		const auto vk_buffer = buffer.Handle();
		if (rt_pass == 0) {
			LearnThinDispatch(input_info, pipeline, bindings, cs_regs, mode, has_storage_writes, indirect_writes);
		} else {
			NoteThinRefused(Thin::Refusal::Checks, false);
		}
		const bool chained = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
		if (!chained && !args_synced) {
			if (has_storage_writes) {
				ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
			}
			const vk::MemoryBarrier2 barrier {
			    .srcStageMask  = vk::PipelineStageFlagBits2::eAllGraphics |
			                     vk::PipelineStageFlagBits2::eComputeShader |
			                     vk::PipelineStageFlagBits2::eTransfer,
			    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite,
			    .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect,
			    .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead};
			vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(barrier));
		}
		if (GpuBreadcrumbs::PerOperation()) GpuBreadcrumbs::NoteProgram(*input_info.stage.module);
		pipeline.last_use = PipelineCache::UseClock();
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
		if (rt_pass == 5 || rt_pass == 6) m_generic_check->Timestamp(vk_buffer, rt_pass == 5 ? 0 : 2);
		m_context.NoteFirstGuestCommand(true);
		vk_buffer.dispatchIndirect(dispatch_buffer, dispatch_offset);
		NoteLinkedDispatch(*input_info.stage.module, pipeline);
		if (rt_pass == 5 || rt_pass == 6) m_generic_check->Timestamp(vk_buffer, rt_pass == 5 ? 1 : 3);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		if (rt_pass == 1) {
			RtCheck().AfterOracle(bindings, counted);
		} else if (rt_pass == 2) {
			RtCheck().AfterGuest(bindings);
		} else if (rt_pass == 5) {
			m_generic_check->AfterSplit(bindings);
		} else if (rt_pass == 6) {
			m_generic_check->AfterPairs(bindings);
		}
		if (has_storage_writes) {
			m_deferred_barrier       = true;
			m_deferred_barrier_queue = m_guest_queue;
		}
		ResetBindings();
	};
	if (GenericComputeCheckEnabled()) {
		ShaderComputeInputInfo generic;
		ShaderRecompiler::IR::ResourceSnapshot aligned;
		if (BeginGenericCheck(input_info, buffer, generic, aligned)) {
			record(generic, 5);
			record(input_info, m_generic_check->Active() ? 6 : 0);
			return;
		}
	}
	if (RtCheck().Sample(*compute_module, buffer)) {
		const auto             hash   = compute_module->info.shader_hash;
		ShaderComputeInputInfo guest  = pristine;
		bool                   queued = false;
		const auto* guest_module = m_context.GetPipelineCache().GetGuestComputeProgramQueued(cs_regs, guest, queued);
		if (guest_module == nullptr || m_context.GetPipelineCache().TryGetComputePipeline(guest) == nullptr) {
			RtCheck().Defer(hash, queued);
		} else if (RtCheck().Begin(hash)) {
			record(input_info, 1);
			if (RtCheck().Active()) {
				record(guest, 2);
			}
			return;
		}
	}
	if (!Config::GraphicsDebugDumpEnabled() &&
	    TryThinResolvedDispatch(buffer, cs_regs, input_info, thin_groups, mode, async_compute, args_addr, cpu_args,
	                            args)) {
		return;
	}
	record(input_info, 0);
}

}
