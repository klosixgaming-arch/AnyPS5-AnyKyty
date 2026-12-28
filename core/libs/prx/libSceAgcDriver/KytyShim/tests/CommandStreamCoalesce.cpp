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
	check_breaks([](CommandRecorder&, CommandStream& s) { (void)s.TakeChunks(); }, "TakeChunks breaks coalescing");
}

void ChunkBoundaryPreservesPendingBarrier() {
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
	Require(stream.LastMemoryBarrier() != nullptr, "chunk roll preserves pending barrier");
	const auto before = stream.CommandCount();
	recorder.pipelineBarrier2(dep);
	Require(stream.CommandCount() == before, "barrier after chunk roll coalesces into pending barrier");
	recorder.dispatch(1, 1, 1);
	Require(!stream.HasPendingBarrier(), "dispatch flushes pending barrier");
	Require(stream.CommandCount() == before + 1, "flushing pending barrier plus dispatch advances command count by one");
}

void CoalescesImageAndBufferBarriers() {
	CommandStream   stream;
	CommandRecorder recorder(&stream);

	const vk::Image  img_a {reinterpret_cast<VkImage>(uintptr_t {0x3001})};
	const vk::Image  img_b {reinterpret_cast<VkImage>(uintptr_t {0x3002})};
	const vk::Buffer buf_a {reinterpret_cast<VkBuffer>(uintptr_t {0x4001})};

	vk::ImageMemoryBarrier2 ib_a {};
	ib_a.srcStageMask  = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
	ib_a.srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite;
	ib_a.dstStageMask  = vk::PipelineStageFlagBits2::eFragmentShader;
	ib_a.dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead;
	ib_a.oldLayout     = vk::ImageLayout::eColorAttachmentOptimal;
	ib_a.newLayout     = vk::ImageLayout::eShaderReadOnlyOptimal;
	ib_a.image         = img_a;

	vk::ImageMemoryBarrier2 ib_b = ib_a;
	ib_b.image                   = img_b;

	vk::BufferMemoryBarrier bb_a {};
	bb_a.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	bb_a.dstAccessMask       = vk::AccessFlagBits::eShaderRead;
	bb_a.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	bb_a.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	bb_a.buffer              = buf_a;
	bb_a.offset              = 0;
	bb_a.size                = 256;

	vk::DependencyInfo dep_a {};
	dep_a.imageMemoryBarrierCount = 1;
	dep_a.pImageMemoryBarriers    = &ib_a;
	recorder.pipelineBarrier2(dep_a);
	Require(stream.HasPendingBarrier(), "first image barrier stays pending");
	Require(stream.CommandCount() == 1, "pending barrier counts as one command");

	vk::DependencyInfo dep_b {};
	dep_b.dependencyFlags         = vk::DependencyFlagBits::eByRegion;
	dep_b.imageMemoryBarrierCount = 1;
	dep_b.pImageMemoryBarriers    = &ib_b;
	recorder.pipelineBarrier2(dep_b);
	Require(stream.CommandCount() == 1, "non-conflicting image barrier outside render pass coalesces");

	recorder.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                         vk::PipelineStageFlagBits::eComputeShader,
	                         vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &bb_a, 0, nullptr);
	Require(stream.CommandCount() == 1, "sync1 buffer barrier with eByRegion outside render pass coalesces");

	recorder.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                         vk::PipelineStageFlagBits::eFragmentShader,
	                         {}, 0, nullptr, 1, &bb_a, 0, nullptr);
	Require(stream.CommandCount() == 1, "duplicate buffer barrier merges into pending barrier");

	vk::ImageMemoryBarrier2 ib_a_again = ib_a;
	ib_a_again.oldLayout               = vk::ImageLayout::eShaderReadOnlyOptimal;
	ib_a_again.newLayout               = vk::ImageLayout::eGeneral;
	vk::DependencyInfo dep_a_again {};
	dep_a_again.imageMemoryBarrierCount = 1;
	dep_a_again.pImageMemoryBarriers    = &ib_a_again;
	recorder.pipelineBarrier2(dep_a_again);
	Require(stream.CommandCount() == 2, "same-image barrier flushes prior pending barrier first");

	recorder.dispatch(1, 1, 1);
	Require(!stream.HasPendingBarrier(), "dispatch flushes second pending barrier");
	Require(stream.CommandCount() == 3, "two coalesced barriers plus one dispatch total three commands");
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

void CoalescesDisjointBufferedCopies() {
	const vk::Buffer              buf_a {reinterpret_cast<VkBuffer>(uintptr_t {0x5001})};
	const vk::Buffer              buf_b {reinterpret_cast<VkBuffer>(uintptr_t {0x5002})};
	const vk::PipelineStageFlags2 stages =
	    vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eCopy;
	const vk::AccessFlags2 write_access =
	    vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite;
	const vk::AccessFlags2 rw_access = vk::AccessFlagBits2::eShaderRead |
	                                   vk::AccessFlagBits2::eShaderWrite |
	                                   vk::AccessFlagBits2::eTransferRead |
	                                   vk::AccessFlagBits2::eTransferWrite;

	{
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const vk::BufferCopy c0 {0, 1024, 256};
		const vk::BufferCopy c1 {256, 2048, 256};
		const vk::BufferCopy c2 {0, 3072, 256};
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c0, stages, write_access, rw_access, true, true);
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c1, stages, write_access, rw_access, true, true);
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c2, stages, write_access, rw_access, true, true);
		Require(stream.HasPendingCopies(), "disjoint and RAR copies stay queued");
		Require(stream.PendingCopyCount() == 3u, "three disjoint/RAR copies coalesce");
		recorder.dispatch(1, 1, 1);
		Require(!stream.HasPendingCopies(), "dispatch flushes pending copies");
		Require(!stream.HasPendingBarrier(), "dispatch flushes copy after-barrier");
		Require(stream.CommandCount() == 4u,
		        "three coalesced same-pair copies emit 1 before-barrier + 1 copyBuffer + 1 after-barrier + 1 dispatch");
	}

	{
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const vk::BufferCopy c0 {0, 1024, 256};
		const vk::BufferCopy raw {1024, 2048, 256};
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c0, stages, write_access, rw_access, true, true);
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &raw, stages, write_access, rw_access, true, true);
		Require(stream.PendingCopyCount() == 1u, "RAW hazard flushes prior copy before queueing next");
		recorder.dispatch(1, 1, 1);
		Require(stream.CommandCount() == 6u,
		        "RAW pair emits before + copy1 + merged-middle-barrier + copy2 + after + dispatch");
	}

	{
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const vk::BufferCopy c0 {0, 1024, 256};
		const vk::BufferCopy war {2048, 0, 256};
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c0, stages, write_access, rw_access, true, true);
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &war, stages, write_access, rw_access, true, true);
		Require(stream.PendingCopyCount() == 1u, "WAR hazard flushes prior copy before queueing next");
		recorder.dispatch(1, 1, 1);
		Require(stream.CommandCount() == 6u, "WAR pair keeps strict ordering across two copy batches");
	}

	{
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const vk::BufferCopy c0 {0, 1024, 256};
		const vk::BufferCopy waw {512, 1152, 256};
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &c0, stages, write_access, rw_access, true, true);
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &waw, stages, write_access, rw_access, true, true);
		Require(stream.PendingCopyCount() == 1u, "WAW hazard flushes prior copy before queueing next");
		recorder.dispatch(1, 1, 1);
		Require(stream.CommandCount() == 6u, "WAW pair preserves last-writer-wins order");
	}

	{
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const vk::BufferCopy upload {0, 4096, 256};
		const vk::BufferCopy mirror_copy {0, 1024, 256};
		recorder.copyBufferWithBarriers(buf_a, buf_a, 1u, &mirror_copy, stages, write_access, rw_access,
		                                true, true);
		recorder.copyBufferWithBarriers(buf_b, buf_a, 1u, &upload, stages, write_access, rw_access, false,
		                                true);
		Require(stream.PendingCopyCount() == 2u, "disjoint staging upload coalesces with mirror copy");
		(void)stream.TakeChunks();
		Require(!stream.HasPendingCopies(), "TakeChunks flushes pending copies");
		Require(stream.CommandCount() == 4u,
		        "two distinct buffer pairs emit 1 before + 2 copyBuffers + 1 after");
	}
}

void CoalescesContiguousCopyRegions() {
	{
		std::array<vk::BufferCopy, 3> sorted {{
		    {0, 1024, 64},
		    {64, 1088, 128},
		    {192, 1216, 64},
		}};
		const auto merged = CommandStream::CoalesceContiguousBufferCopies(sorted);
		Require(merged == 1u, "sorted contiguous regions collapse to one");
		Require(sorted[0].srcOffset == 0u && sorted[0].dstOffset == 1024u && sorted[0].size == 256u,
		        "sorted merged region has combined size");
	}
	{
		std::array<vk::BufferCopy, 3> reversed {{
		    {192, 1216, 64},
		    {0, 1024, 64},
		    {64, 1088, 128},
		}};
		const auto merged = CommandStream::CoalesceContiguousBufferCopies(reversed);
		Require(merged == 1u, "out-of-order contiguous regions sort and collapse to one");
		Require(reversed[0].srcOffset == 0u && reversed[0].dstOffset == 1024u && reversed[0].size == 256u,
		        "out-of-order merged region has combined size");
	}
	{
		std::array<vk::BufferCopy, 2> src_gap {{
		    {0, 1024, 64},
		    {128, 1088, 64},
		}};
		Require(CommandStream::CoalesceContiguousBufferCopies(src_gap) == 2u,
		        "gap in srcOffset prevents merging");
	}
	{
		std::array<vk::BufferCopy, 2> dst_gap {{
		    {0, 1024, 64},
		    {64, 1152, 64},
		}};
		Require(CommandStream::CoalesceContiguousBufferCopies(dst_gap) == 2u,
		        "gap in dstOffset prevents merging");
	}
	{
		std::array<vk::BufferCopy, 2> src_wrap_guard {{
		    {UINT64_MAX - 15u, 0u, 32u},
		    {16u, 32u, 32u},
		}};
		Require(CommandStream::CoalesceContiguousBufferCopies(src_wrap_guard) == 2u,
		        "overflowing srcOffset+size does not wrap into a false merge");
	}
	{
		std::array<vk::BufferCopy, 2> size_wrap_guard {{
		    {0u, 0u, UINT64_MAX - 16u},
		    {UINT64_MAX - 16u, UINT64_MAX - 16u, 32u},
		}};
		Require(CommandStream::CoalesceContiguousBufferCopies(size_wrap_guard) == 2u,
		        "overflowing merged size does not wrap into a false merge");
	}
	{
		const vk::Buffer              buf_a {reinterpret_cast<VkBuffer>(uintptr_t {0x6001})};
		const vk::Buffer              buf_b {reinterpret_cast<VkBuffer>(uintptr_t {0x6002})};
		const vk::PipelineStageFlags2 stages =
		    vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eCopy;
		const vk::AccessFlags2 write_access =
		    vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite;
		const vk::AccessFlags2 rw_access = vk::AccessFlagBits2::eShaderRead |
		                                   vk::AccessFlagBits2::eShaderWrite |
		                                   vk::AccessFlagBits2::eTransferRead |
		                                   vk::AccessFlagBits2::eTransferWrite;
		CommandStream   stream;
		CommandRecorder recorder(&stream);
		const std::array<vk::BufferCopy, 4> batch {{
		    {256, 4096 + 256, 128},
		    {0, 4096, 256},
		    {512, 8192, 64},
		    {576, 8192 + 64, 64},
		}};
		recorder.copyBufferWithBarriers(buf_a, buf_b, static_cast<uint32_t>(batch.size()), batch.data(),
		                                stages, write_access, rw_access, false, true);
		recorder.dispatch(1, 1, 1);
		Require(stream.LastFlushedCopyRegions() == 2u,
		        "four regions forming two contiguous runs flush as two vk::BufferCopy regions");
	}
}

}

int main() {
	CoalescesAcrossStateCommands();
	ActionAndRenderPassBreakCoalescing();
	ChunkBoundaryPreservesPendingBarrier();
	CoalescesImageAndBufferBarriers();
	DeduplicatesImageHeapBinds();
	CoalescesDisjointBufferedCopies();
	CoalescesContiguousCopyRegions();
	std::printf("kyty_shim_command_stream_coalesce: ok\n");
	return 0;
}
