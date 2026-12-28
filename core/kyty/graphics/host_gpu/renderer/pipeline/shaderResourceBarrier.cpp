#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"

#include "common/assert.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"

#include <cstring>

namespace Libs::Graphics {

vk::PipelineStageFlags ShaderPipelineStages(vk::ShaderStageFlags stages) {
	vk::PipelineStageFlags result = {};
	if (stages & vk::ShaderStageFlagBits::eVertex) {
		result |= vk::PipelineStageFlagBits::eVertexShader;
	}
	if (stages & vk::ShaderStageFlagBits::eMeshEXT) {
		result |= vk::PipelineStageFlagBits::eMeshShaderEXT;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationControl) {
		result |= vk::PipelineStageFlagBits::eTessellationControlShader;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationEvaluation) {
		result |= vk::PipelineStageFlagBits::eTessellationEvaluationShader;
	}
	if (stages & vk::ShaderStageFlagBits::eFragment) {
		result |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (stages & vk::ShaderStageFlagBits::eCompute) {
		result |= vk::PipelineStageFlagBits::eComputeShader;
	}
	return result;
}

vk::MemoryBarrier MakeShaderWriteDependency() {
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
	                        vk::AccessFlagBits::eVertexAttributeRead |
	                        vk::AccessFlagBits::eIndexRead | vk::AccessFlagBits::eUniformRead |
	                        vk::AccessFlagBits::eIndirectCommandRead |
	                        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eColorAttachmentRead |
	                        vk::AccessFlagBits::eColorAttachmentWrite |
	                        vk::AccessFlagBits::eDepthStencilAttachmentRead |
	                        vk::AccessFlagBits::eDepthStencilAttachmentWrite;
	return barrier;
}

vk::BufferMemoryBarrier MakeGdsDependency(vk::Buffer buffer) {
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = buffer;
	barrier.offset              = 0;
	barrier.size                = VK_WHOLE_SIZE;
	return barrier;
}

bool HasShaderBufferWrites(const ShaderStageRuntime& runtime) {
	const auto& program   = runtime.module->info;
	const auto& resources = *runtime.resources;
	EXIT_IF(resources.buffers.size() != program.info.buffers.size());
	if (program.has_address_writes || program.info.uses_gds) {
		return true;
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (!program.info.buffers[i].written) {
			continue;
		}
		const auto&          value = resources.buffers[i];
		ShaderBufferResource descriptor;
		std::memcpy(descriptor.fields, value.dwords.data(), sizeof(descriptor.fields));
		if (descriptor.Base48() != 0 && descriptor.NumRecords() != 0) {
			return true;
		}
	}
	return false;
}

bool HasShaderSideEffects(const ShaderStageRuntime& runtime) {
	if (HasShaderBufferWrites(runtime)) {
		return true;
	}
	const auto& program = runtime.module->info;
	for (const auto& image: program.info.images) {
		if (image.written) {
			return true;
		}
	}
	return false;
}

void ShaderAccessBarrier(CommandRecorder vk_buffer, vk::PipelineStageFlags source_stages) {
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(source_stages)},
	    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
	vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(barrier));
}

void ShaderWriteHazardBarrier(CommandRecorder        vk_buffer,
                              vk::PipelineStageFlags destination_stages) {
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask  = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(destination_stages)},
	    .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
	vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(barrier));
}

void ShaderWriteBarrier(CommandRecorder vk_buffer, vk::PipelineStageFlags source_stages) {
	const auto               legacy = MakeShaderWriteDependency();
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(source_stages)},
	    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader |
	                     vk::PipelineStageFlagBits2::eAllGraphics |
	                     vk::PipelineStageFlagBits2::eTransfer,
	    .dstAccessMask = vk::AccessFlags2 {static_cast<VkAccessFlags>(legacy.dstAccessMask)}};
	vk_buffer.pipelineBarrier2(vk::DependencyInfo {}.setMemoryBarriers(barrier));
}

}
