#include "graphics/host_gpu/renderer/commandRecorder.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Libs::Graphics::CommandRecorder;
using Libs::Graphics::CommandStream;

void Require(bool condition, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_command_stream_coalesce: FAILED: %s\n", what);
	std::exit(1);
}

void CoalescesAcrossStateCommands() {
	CommandStream   stream;
	CommandRecorder recorder(&stream);

	vk::MemoryBarrier first {};
	first.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	first.dstAccessMask = vk::AccessFlagBits::eShaderRead;
	recorder.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                         vk::PipelineStageFlagBits::eComputeShader, {}, 1, &first, 0, nullptr, 0,
	                         nullptr);
	const auto* first_ptr = stream.LastMemoryBarrier();
	Require(first_ptr != nullptr, "first memory barrier is tracked");
	Require(stream.CommandCount() == 1, "first barrier records one command");

	recorder.bindPipeline(vk::PipelineBindPoint::eCompute, vk::Pipeline {});
	vk::DescriptorSet ds {};
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eCompute, vk::PipelineLayout {}, 0, 1, &ds, 0,
	                            nullptr);
	vk::DescriptorBufferInfo buf_info {vk::Buffer {}, 0, 64};
	vk::WriteDescriptorSet   write {};
	write.dstSet          = ds;
	write.dstBinding      = 0;
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &buf_info;
	recorder.updateAndBindDescriptorSet(vk::Device {}, vk::PipelineBindPoint::eCompute,
	                                    vk::PipelineLayout {}, 0, ds, 1, &write);
	const std::array<uint32_t, 4> push_words {1u, 2u, 3u, 4u};
	recorder.pushConstants(vk::PipelineLayout {}, vk::ShaderStageFlagBits::eCompute, 0,
	                       sizeof(push_words), push_words.data());
	vk::Buffer     vb {};
	vk::DeviceSize vb_off  = 0;
	vk::DeviceSize vb_size = 64;
	recorder.bindVertexBuffers2(0, 1, &vb, &vb_off, &vb_size, nullptr);
	recorder.bindIndexBuffer(vk::Buffer {}, 0, vk::IndexType::eUint32);
	vk::Viewport vp {0.f, 0.f, 16.f, 16.f, 0.f, 1.f};
	vk::Rect2D   sc {{0, 0}, {16, 16}};
	recorder.setViewport(0, 1, &vp);
	recorder.setScissor(0, 1, &sc);
	recorder.setCullMode(vk::CullModeFlagBits::eBack);
	recorder.setFrontFace(vk::FrontFace::eClockwise);
	recorder.setDepthTestEnable(VK_TRUE);
	recorder.setStencilTestEnable(VK_FALSE);

	Require(stream.LastMemoryBarrier() == first_ptr, "pure state commands preserve the active memory barrier");
	const auto count_before_second = stream.CommandCount();

	vk::MemoryBarrier2 second {};
	second.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	second.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
	second.dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect;
	second.dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead;
	vk::DependencyInfo dep {};
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers    = &second;
	recorder.pipelineBarrier2(dep);

	Require(stream.CommandCount() == count_before_second,
	        "second memory barrier across pure state commands coalesces into the first");
	Require(stream.LastMemoryBarrier() == first_ptr, "coalesced barrier keeps same entry");
	Require(first_ptr->srcStageMask ==
	            (vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer),
	        "coalesced srcStageMask is the union");
	Require(first_ptr->srcAccessMask ==
	            (vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite),
	        "coalesced srcAccessMask is the union");
	Require(first_ptr->dstStageMask ==
	            (vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eDrawIndirect),
	        "coalesced dstStageMask is the union");
	Require(first_ptr->dstAccessMask ==
	            (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eIndirectCommandRead),
	        "coalesced dstAccessMask is the union");
}

void ActionAndRenderPassBreakCoalescing() {
	const auto check_breaks = [](auto emit_breaker, const char* label) {
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		vk::MemoryBarrier2 b {};
		b.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
		b.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
		b.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
		b.dstAccessMask = vk::AccessFlagBits2::eShaderRead;
		vk::DependencyInfo dep {};
		dep.memoryBarrierCount = 1;
		dep.pMemoryBarriers    = &b;

		recorder.pipelineBarrier2(dep);
		Require(stream.LastMemoryBarrier() != nullptr, label);
		emit_breaker(recorder, stream);
		Require(stream.LastMemoryBarrier() == nullptr, label);
		const auto before = stream.CommandCount();
		recorder.pipelineBarrier2(dep);
		Require(stream.CommandCount() == before + 1, label);
	};

	check_breaks([](CommandRecorder& r, CommandStream&) { r.dispatch(1, 1, 1); }, "dispatch breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) { r.draw(3, 1, 0, 0); }, "draw breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) {
		vk::RenderingInfo info {};
		r.beginRendering(info);
	}, "beginRendering breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) { r.endRendering(); }, "endRendering breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) {
		vk::BufferCopy region {0, 0, 16};
		r.copyBuffer(vk::Buffer {}, vk::Buffer {}, 1, &region);
	}, "copyBuffer breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) { r.fillBuffer(vk::Buffer {}, 0, 16, 0); },
	             "fillBuffer breaks coalescing");
	check_breaks([](CommandRecorder& r, CommandStream&) {
		vk::ImageMemoryBarrier2 img {};
		vk::DependencyInfo      dep {};
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers    = &img;
		r.pipelineBarrier2(dep);
	}, "image barrier breaks coalescing");
	check_breaks([](CommandRecorder&, CommandStream& s) { (void)s.TakeChunks(); }, "TakeChunks breaks coalescing");
}

void ChunkBoundaryBreaksCoalescing() {
	CommandStream   stream;
	CommandRecorder recorder(&stream);
	vk::MemoryBarrier2 b {};
	b.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	b.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	b.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	b.dstAccessMask = vk::AccessFlagBits2::eShaderRead;
	vk::DependencyInfo dep {};
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers    = &b;

	recorder.pipelineBarrier2(dep);
	Require(stream.LastMemoryBarrier() != nullptr, "initial barrier tracked");
	std::vector<uint8_t> big(CommandStream::ChunkCapacity, 0u);
	recorder.pushConstants(vk::PipelineLayout {}, vk::ShaderStageFlagBits::eCompute, 0,
	                       static_cast<uint32_t>(big.size()), big.data());
	Require(stream.LastMemoryBarrier() == nullptr, "chunk roll clears last memory barrier");
	const auto before = stream.CommandCount();
	recorder.pipelineBarrier2(dep);
	Require(stream.CommandCount() == before + 1, "barrier after chunk roll records fresh command");
}

void DeduplicatesImageHeapBinds() {
	CommandStream                       stream;
	CommandRecorder::ImageHeapBindState bind_state;
	CommandRecorder                     recorder(&stream, &bind_state);

	const vk::PipelineLayout layout_a {reinterpret_cast<VkPipelineLayout>(uintptr_t {0x1001})};
	const vk::PipelineLayout layout_b {reinterpret_cast<VkPipelineLayout>(uintptr_t {0x1002})};
	const vk::PipelineLayout layout_c {reinterpret_cast<VkPipelineLayout>(uintptr_t {0x1003})};
	const vk::DescriptorSet  heap_a {reinterpret_cast<VkDescriptorSet>(uintptr_t {0x2001})};
	const vk::DescriptorSet  heap_b {reinterpret_cast<VkDescriptorSet>(uintptr_t {0x2002})};
	const vk::DescriptorSet  set0 {reinterpret_cast<VkDescriptorSet>(uintptr_t {0x2003})};

	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == 1u, "first graphics set-1 bind records");

	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == 1u, "duplicate graphics set-1 bind is skipped");

	const std::array<uint32_t, 4> push_words {1u, 2u, 3u, 4u};
	recorder.pushConstants(layout_a, vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0u,
	                       sizeof(push_words), push_words.data());
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 0u, 1u, &set0, 0u, nullptr);
	vk::DescriptorBufferInfo buf_info {vk::Buffer {}, 0u, 64u};
	vk::WriteDescriptorSet   write {};
	write.dstSet          = set0;
	write.dstBinding      = 0u;
	write.descriptorCount = 1u;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &buf_info;
	recorder.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, layout_a, 0u, 1u, &write);
	const auto after_same_layout = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == after_same_layout,
	        "same-layout set-0 and push-constant updates preserve graphics set-1 bind");

	recorder.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout_c, 1u, 1u, &heap_a, 0u, nullptr);
	recorder.pushConstants(layout_c, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push_words), push_words.data());
	const auto after_compute = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout_c, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == after_compute,
	        "compute bind and compute push constants do not disturb graphics set-1 bind");

	recorder.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, layout_b, 0u, 1u, &write);
	const auto after_other_layout = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == after_other_layout + 1u,
	        "different-layout set-0 push invalidates cached graphics set-1 bind");

	recorder.pushConstants(layout_b, vk::ShaderStageFlagBits::eFragment, 0u, sizeof(push_words), push_words.data());
	const auto after_other_push = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_a, 0u, nullptr);
	Require(stream.CommandCount() == after_other_push + 1u,
	        "different-layout graphics push constants invalidate cached graphics set-1 bind");

	const auto before_new_set = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_b, 0u, nullptr);
	Require(stream.CommandCount() == before_new_set + 1u, "different descriptor set handle rebinds set 1");

	bind_state.Reset();
	const auto before_reset = stream.CommandCount();
	recorder.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout_a, 1u, 1u, &heap_b, 0u, nullptr);
	Require(stream.CommandCount() == before_reset + 1u, "Reset clears cached set-1 bindings");
}

}

int main() {
	CoalescesAcrossStateCommands();
	ActionAndRenderPassBreakCoalescing();
	ChunkBoundaryBreaksCoalescing();
	DeduplicatesImageHeapBinds();
	std::printf("kyty_shim_command_stream_coalesce: ok\n");
	return 0;
}
