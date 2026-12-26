#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler, CommandStream* stream)
    : m_scheduler(scheduler), m_context(scheduler.Context()), m_graphics(scheduler.Graphics()),
      m_stream(stream) {}

void CommandBuffer::InvalidateDynamicState() const {
	m_scheduler.GetDynamicState().Invalidate();
}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || m_pending_shader_writes || !m_deferred_host_read_barriers.empty() || IsInvalid());
	m_image_heap_bind.Reset();
	if (m_stream != nullptr) {
		return;
	}
	auto buffer = m_buffer;

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::DeferHostReadBarrier(vk::Buffer buffer, vk::PipelineStageFlags src_stage,
                                         vk::AccessFlags src_access) const {
	if (!buffer) return;
	for (auto& entry: m_deferred_host_read_barriers) {
		if (entry.buffer == buffer) {
			entry.src_stage |= src_stage;
			entry.src_access |= src_access;
			return;
		}
	}
	m_deferred_host_read_barriers.push_back({buffer, src_stage, src_access});
}

void CommandBuffer::FlushDeferredHostReadBarriers() const {
	if (m_deferred_host_read_barriers.empty()) return;
	std::vector<vk::BufferMemoryBarrier2> barriers;
	barriers.reserve(m_deferred_host_read_barriers.size());
	for (const auto& entry: m_deferred_host_read_barriers) {
		barriers.push_back({
		    .srcStageMask        = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(entry.src_stage)},
		    .srcAccessMask       = vk::AccessFlags2 {static_cast<VkAccessFlags>(entry.src_access)},
		    .dstStageMask        = vk::PipelineStageFlagBits2::eHost,
		    .dstAccessMask       = vk::AccessFlagBits2::eHostRead,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = entry.buffer,
		    .offset              = 0,
		    .size                = VK_WHOLE_SIZE,
		});
	}
	m_deferred_host_read_barriers.clear();
	Handle().pipelineBarrier2(vk::DependencyInfo {}.setBufferMemoryBarriers(barriers));
}

void CommandBuffer::End() const {
	EndRendering();
	FlushDeferredHostReadBarriers();
	m_image_heap_bind.Reset();
	if (m_stream != nullptr) {
		return;
	}
	auto buffer = m_buffer;

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	if (m_rendering && m_render_state == state) {
		return;
	}
	EndRendering();

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp       = vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp      = vk::AttachmentStoreOp::eStore;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	const auto recorder = Handle();
	recorder.beginRendering(rendering);
	m_render_state = state;
	m_render_state.depth_stencil_attachment.depth_clear   = false;
	m_render_state.depth_stencil_attachment.stencil_clear = false;
	m_rendering                                           = true;
	m_context.GetOcclusionQueries().OnBeginRendering(recorder);
}

void CommandBuffer::EndRendering() const {
	if (m_rendering) {
		const auto recorder = Handle();
		m_context.GetOcclusionQueries().OnEndRendering(recorder);
		recorder.endRendering();
		m_rendering = false;
		m_context.AdvancePassSyncEpoch();
	}
	if (m_pending_shader_writes) {
		ShaderWriteBarrier(Handle(), std::exchange(m_pending_shader_writes, {}));
	}
}

}
