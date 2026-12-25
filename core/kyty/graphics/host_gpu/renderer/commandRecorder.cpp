#include "graphics/host_gpu/renderer/commandRecorder.h"

#include "common/frameProfile.h"
#include "graphics/host_gpu/renderer/frameGpuTimer.h"

#include <algorithm>
#include <cstdlib>
#include <immintrin.h>

namespace Libs::Graphics {

CommandStream::Chunk::Chunk(size_t capacity): capacity(capacity), arrays(capacity) {
	data = static_cast<std::byte*>(::operator new(capacity, std::align_val_t {Alignment}));
}

CommandStream::Chunk::~Chunk() {
	::operator delete(data, std::align_val_t {Alignment});
}

void CommandStream::NextChunk(size_t bytes) {
	if (m_current != nullptr && m_output != nullptr) {
		m_output->Push(std::move(m_chunks.back()));
		m_chunks.clear();
	}
	std::unique_ptr<Chunk> chunk;
	if (bytes <= ChunkCapacity) {
		if (m_output != nullptr) {
			chunk = m_output->TakeRecycled();
		} else if (!m_free.empty()) {
			chunk = std::move(m_free.back());
			m_free.pop_back();
		}
	}
	if (chunk == nullptr) {
		chunk = std::make_unique<Chunk>(std::max(ChunkCapacity, RoundUp(bytes)));
	}
	chunk->used   = 0;
	chunk->arrays = chunk->capacity;
	m_current     = chunk.get();
	m_chunks.push_back(std::move(chunk));
}

void CommandStream::Publish() {
	EXIT_IF(m_output == nullptr);
	FlushPendingBarrier();
	if (m_current != nullptr) {
		_mm_sfence();
		m_output->Push(std::move(m_chunks.back()));
		m_chunks.clear();
		m_current = nullptr;
	}
}

std::vector<std::unique_ptr<CommandStream::Chunk>> CommandStream::TakeChunks() {
	EXIT_IF(m_output != nullptr);
	FlushPendingBarrier();
	std::vector<std::unique_ptr<Chunk>> chunks;
	chunks.swap(m_chunks);
	m_current = nullptr;
	return chunks;
}

namespace {

constexpr vk::AccessFlags2 ImageSafeAccessMask =
    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite |
    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
    vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eTransferRead |
    vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eColorAttachmentRead |
    vk::AccessFlagBits2::eColorAttachmentWrite |
    vk::AccessFlagBits2::eDepthStencilAttachmentRead |
    vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
    vk::AccessFlagBits2::eInputAttachmentRead | vk::AccessFlagBits2::eHostRead |
    vk::AccessFlagBits2::eHostWrite;

constexpr vk::AccessFlags2 BufferSafeAccessMask =
    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite |
    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
    vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eTransferRead |
    vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eIndexRead |
    vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eUniformRead |
    vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eHostRead |
    vk::AccessFlagBits2::eHostWrite;

void MergeMemoryBarrier2(vk::MemoryBarrier2& target, const vk::MemoryBarrier2& add) noexcept {
	target.srcStageMask |= add.srcStageMask;
	target.srcAccessMask |= add.srcAccessMask;
	target.dstStageMask |= add.dstStageMask;
	target.dstAccessMask |= add.dstAccessMask;
}

}

void CommandStream::FlushPendingBarrier() {
	if (!m_has_pending_barrier) {
		return;
	}
	m_has_pending_barrier    = false;
	const uint32_t mem_count = m_pending_has_memory ? 1u : 0u;
	const uint32_t buf_count = static_cast<uint32_t>(m_pending_buffers.size());
	const uint32_t img_count = static_cast<uint32_t>(m_pending_images.size());
	if (mem_count == 0u && buf_count == 0u && img_count == 0u) {
		m_pending_dependency_flags = {};
		return;
	}
	KYTY_FRAME_STAGE(Barriers);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::Barriers);
	Reserve(RoundUp(sizeof(vk::DependencyInfo)) +
	        RoundUp(sizeof(vk::MemoryBarrier2) * mem_count) +
	        RoundUp(sizeof(vk::BufferMemoryBarrier2) * buf_count) +
	        RoundUp(sizeof(vk::ImageMemoryBarrier2) * img_count) + 128);
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags = m_pending_dependency_flags;
	dependency.memoryBarrierCount = mem_count;
	dependency.pMemoryBarriers = mem_count != 0u ? CopyUnchecked(&m_pending_memory, 1u) : nullptr;
	dependency.bufferMemoryBarrierCount = buf_count;
	dependency.pBufferMemoryBarriers =
	    buf_count != 0u ? CopyUnchecked(m_pending_buffers.data(), buf_count) : nullptr;
	dependency.imageMemoryBarrierCount = img_count;
	dependency.pImageMemoryBarriers =
	    img_count != 0u ? CopyUnchecked(m_pending_images.data(), img_count) : nullptr;
	const vk::DependencyInfo* info = CopyUnchecked(&dependency, 1u);
	RecordUnchecked([=](vk::CommandBuffer c) { c.pipelineBarrier2(info); });
	m_pending_has_memory       = false;
	m_pending_memory           = {};
	m_pending_buffers.clear();
	m_pending_images.clear();
	m_pending_dependency_flags = {};
	if (Common::FrameProfile::GpuOps()) [[unlikely]] {
		FrameGpuTimer::StampActive(CommandRecorder(this), Common::FrameProfile::GpuOp::Barrier);
	}
}

void CommandStream::AddBarrier2(vk::DependencyFlags dependency_flags, uint32_t memory_count,
                                const vk::MemoryBarrier2* memory, uint32_t buffer_count,
                                const vk::BufferMemoryBarrier2* buffers, uint32_t image_count,
                                const vk::ImageMemoryBarrier2* images) {
	if (!m_in_render_pass) {
		dependency_flags &= ~vk::DependencyFlagBits::eByRegion;
	}
	bool has_ownership_transfer = false;
	for (uint32_t i = 0; i < buffer_count; ++i) {
		if (buffers[i].srcQueueFamilyIndex != buffers[i].dstQueueFamilyIndex) {
			has_ownership_transfer = true;
			break;
		}
	}
	for (uint32_t i = 0; !has_ownership_transfer && i < image_count; ++i) {
		if (images[i].srcQueueFamilyIndex != images[i].dstQueueFamilyIndex) {
			has_ownership_transfer = true;
			break;
		}
	}
	if (has_ownership_transfer) {
		FlushPendingBarrier();
	}
	if (m_has_pending_barrier && m_pending_dependency_flags != dependency_flags) {
		FlushPendingBarrier();
	}
	if (m_has_pending_barrier && !m_pending_images.empty() && image_count != 0u) {
		bool image_conflict = false;
		for (uint32_t i = 0; i < image_count && !image_conflict; ++i) {
			for (const auto& existing: m_pending_images) {
				if (existing.image == images[i].image) {
					image_conflict = true;
					break;
				}
			}
		}
		if (image_conflict) {
			FlushPendingBarrier();
		}
	}

	vk::MemoryBarrier2 incoming_mem {};
	const bool         has_incoming_mem = memory_count != 0u;
	for (uint32_t i = 0; i < memory_count; ++i) {
		MergeMemoryBarrier2(incoming_mem, memory[i]);
	}

	if (!m_has_pending_barrier) {
		m_has_pending_barrier      = true;
		m_pending_dependency_flags = dependency_flags;
	}
	if (has_incoming_mem) {
		if (!m_pending_images.empty()) {
			const auto dst_access = incoming_mem.dstAccessMask & ImageSafeAccessMask;
			for (auto& existing: m_pending_images) {
				if (existing.oldLayout != existing.newLayout) {
					existing.dstStageMask |= incoming_mem.dstStageMask;
					existing.dstAccessMask |= dst_access;
				}
			}
		}
		if (!m_pending_buffers.empty()) {
			const auto dst_access = incoming_mem.dstAccessMask & BufferSafeAccessMask;
			for (auto& existing: m_pending_buffers) {
				existing.dstStageMask |= incoming_mem.dstStageMask;
				existing.dstAccessMask |= dst_access;
			}
		}
	}
	const bool               had_pending_mem = m_pending_has_memory;
	const vk::MemoryBarrier2 prior_mem       = m_pending_memory;
	if (has_incoming_mem) {
		MergeMemoryBarrier2(m_pending_memory, incoming_mem);
		m_pending_has_memory = true;
	}
	for (uint32_t i = 0; i < buffer_count; ++i) {
		auto entry = buffers[i];
		if (had_pending_mem) {
			entry.srcStageMask |= prior_mem.srcStageMask;
			entry.srcAccessMask |= prior_mem.srcAccessMask & BufferSafeAccessMask;
		}
		bool merged = false;
		for (auto& existing: m_pending_buffers) {
			if (existing.buffer == entry.buffer && existing.offset == entry.offset &&
			    existing.size == entry.size &&
			    existing.srcQueueFamilyIndex == entry.srcQueueFamilyIndex &&
			    existing.dstQueueFamilyIndex == entry.dstQueueFamilyIndex) {
				existing.srcStageMask |= entry.srcStageMask;
				existing.srcAccessMask |= entry.srcAccessMask;
				existing.dstStageMask |= entry.dstStageMask;
				existing.dstAccessMask |= entry.dstAccessMask;
				merged = true;
				break;
			}
		}
		if (!merged) {
			m_pending_buffers.push_back(entry);
		}
	}
	for (uint32_t i = 0; i < image_count; ++i) {
		auto entry = images[i];
		if (had_pending_mem && entry.oldLayout != entry.newLayout) {
			entry.srcStageMask |= prior_mem.srcStageMask;
			entry.srcAccessMask |= prior_mem.srcAccessMask & ImageSafeAccessMask;
		}
		m_pending_images.push_back(entry);
	}
	if (has_ownership_transfer) {
		FlushPendingBarrier();
	}
}

void CommandStream::Recycle(std::unique_ptr<Chunk> chunk) {
	if (chunk->capacity == ChunkCapacity) {
		m_free.push_back(std::move(chunk));
	}
}

void CommandChunkQueue::Recycle(ChunkPtr chunk) {
	if (chunk->capacity != CommandStream::ChunkCapacity) {
		return;
	}
	(void)m_recycled.TryPush(chunk);
}

namespace {

thread_local uint64_t t_recorded_barriers = 0;
thread_local uint64_t t_recorded_work_ops = 0;

}

uint64_t CommandRecorder::RecordedBarriers() noexcept {
	return t_recorded_barriers;
}

uint64_t CommandRecorder::RecordedWorkOps() noexcept {
	return t_recorded_work_ops;
}

void CommandRecorder::NoteRecordedWorkOp() noexcept {
	++t_recorded_work_ops;
}

void CommandRecorder::StampGpu(Common::FrameProfile::GpuOp op) const {
	FrameGpuTimer::StampActive(*this, op);
}

void CommandRecorder::pipelineBarrier(vk::PipelineStageFlags src_stages,
                                      vk::PipelineStageFlags dst_stages,
                                      vk::DependencyFlags dependency, uint32_t memory_count,
                                      const vk::MemoryBarrier* memory, uint32_t buffer_count,
                                      const vk::BufferMemoryBarrier* buffers,
                                      uint32_t image_count, const vk::ImageMemoryBarrier* images) const {
	if (m_stream != nullptr &&
	    (dependency & ~vk::DependencyFlags {vk::DependencyFlagBits::eByRegion}) == vk::DependencyFlags {}) {
		bool has_pnext = false;
		for (uint32_t i = 0; i < memory_count; ++i) has_pnext |= memory[i].pNext != nullptr;
		for (uint32_t i = 0; i < buffer_count; ++i) has_pnext |= buffers[i].pNext != nullptr;
		for (uint32_t i = 0; i < image_count; ++i) has_pnext |= images[i].pNext != nullptr;
		if (!has_pnext) {
			++t_recorded_barriers;
			const auto src_stages2 = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(src_stages)};
			const auto dst_stages2 = vk::PipelineStageFlags2 {static_cast<VkPipelineStageFlags>(dst_stages)};
			vk::MemoryBarrier2 single_mem {};
			uint32_t           mem2_count = 0u;
			if (memory_count != 0u) {
				for (uint32_t i = 0; i < memory_count; ++i) {
					single_mem.srcStageMask |= src_stages2;
					single_mem.srcAccessMask |=
					    vk::AccessFlags2 {static_cast<VkAccessFlags>(memory[i].srcAccessMask)};
					single_mem.dstStageMask |= dst_stages2;
					single_mem.dstAccessMask |=
					    vk::AccessFlags2 {static_cast<VkAccessFlags>(memory[i].dstAccessMask)};
				}
				mem2_count = 1u;
			} else if (buffer_count == 0u && image_count == 0u) {
				single_mem.srcStageMask = src_stages2;
				single_mem.dstStageMask = dst_stages2;
				mem2_count              = 1u;
			}
			constexpr uint32_t InlineCap = 8u;
			std::array<vk::BufferMemoryBarrier2, InlineCap> buf2_inline {};
			std::vector<vk::BufferMemoryBarrier2>           buf2_heap;
			vk::BufferMemoryBarrier2*                       buf2_ptr = nullptr;
			if (buffer_count != 0u) {
				if (buffer_count <= InlineCap) {
					buf2_ptr = buf2_inline.data();
				} else {
					buf2_heap.resize(buffer_count);
					buf2_ptr = buf2_heap.data();
				}
				for (uint32_t i = 0; i < buffer_count; ++i) {
					const auto& b = buffers[i];
					buf2_ptr[i]   = vk::BufferMemoryBarrier2 {
					    .srcStageMask        = src_stages2,
					    .srcAccessMask       = vk::AccessFlags2 {static_cast<VkAccessFlags>(b.srcAccessMask)},
					    .dstStageMask        = dst_stages2,
					    .dstAccessMask       = vk::AccessFlags2 {static_cast<VkAccessFlags>(b.dstAccessMask)},
					    .srcQueueFamilyIndex = b.srcQueueFamilyIndex,
					    .dstQueueFamilyIndex = b.dstQueueFamilyIndex,
					    .buffer              = b.buffer,
					    .offset              = b.offset,
					    .size                = b.size,
					};
				}
			}
			std::array<vk::ImageMemoryBarrier2, InlineCap> img2_inline {};
			std::vector<vk::ImageMemoryBarrier2>           img2_heap;
			vk::ImageMemoryBarrier2*                       img2_ptr = nullptr;
			if (image_count != 0u) {
				if (image_count <= InlineCap) {
					img2_ptr = img2_inline.data();
				} else {
					img2_heap.resize(image_count);
					img2_ptr = img2_heap.data();
				}
				for (uint32_t i = 0; i < image_count; ++i) {
					const auto& im = images[i];
					img2_ptr[i]    = vk::ImageMemoryBarrier2 {
					    .srcStageMask        = src_stages2,
					    .srcAccessMask       = vk::AccessFlags2 {static_cast<VkAccessFlags>(im.srcAccessMask)},
					    .dstStageMask        = dst_stages2,
					    .dstAccessMask       = vk::AccessFlags2 {static_cast<VkAccessFlags>(im.dstAccessMask)},
					    .oldLayout           = im.oldLayout,
					    .newLayout           = im.newLayout,
					    .srcQueueFamilyIndex = im.srcQueueFamilyIndex,
					    .dstQueueFamilyIndex = im.dstQueueFamilyIndex,
					    .image               = im.image,
					    .subresourceRange    = im.subresourceRange,
					};
				}
			}
			m_stream->AddBarrier2(dependency, mem2_count, mem2_count != 0u ? &single_mem : nullptr,
			                      buffer_count, buf2_ptr, image_count, img2_ptr);
			return;
		}
	}
	if (m_stream != nullptr) {
		m_stream->FlushPendingBarrier();
	}
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Barrier);
	KYTY_FRAME_STAGE(Barriers);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::Barriers);
	++t_recorded_barriers;
	if (m_stream == nullptr) {
		m_direct.pipelineBarrier(src_stages, dst_stages, dependency, memory_count, memory,
		                         buffer_count, buffers, image_count, images);
		return;
	}
	EXIT_IF((memory_count != 0 && memory->pNext != nullptr) ||
	        (buffer_count != 0 && buffers->pNext != nullptr) ||
	        (image_count != 0 && images->pNext != nullptr));
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::MemoryBarrier) * memory_count) +
	                  CommandStream::RoundUp(sizeof(vk::BufferMemoryBarrier) * buffer_count) +
	                  CommandStream::RoundUp(sizeof(vk::ImageMemoryBarrier) * image_count) + 128);
	const auto* memory_copy = m_stream->CopyUnchecked(memory, memory_count);
	const auto* buffer_copy = m_stream->CopyUnchecked(buffers, buffer_count);
	const auto* image_copy  = m_stream->CopyUnchecked(images, image_count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.pipelineBarrier(src_stages, dst_stages, dependency, memory_count, memory_copy,
		                  buffer_count, buffer_copy, image_count, image_copy);
	});
}

void CommandRecorder::pipelineBarrier2(const vk::DependencyInfo& dependency) const {
	if (m_stream != nullptr && dependency.pNext == nullptr &&
	    (dependency.dependencyFlags & ~vk::DependencyFlags {vk::DependencyFlagBits::eByRegion}) ==
	        vk::DependencyFlags {}) {
		bool has_pnext = false;
		for (uint32_t i = 0; i < dependency.memoryBarrierCount; ++i) {
			has_pnext |= dependency.pMemoryBarriers[i].pNext != nullptr;
		}
		for (uint32_t i = 0; i < dependency.bufferMemoryBarrierCount; ++i) {
			has_pnext |= dependency.pBufferMemoryBarriers[i].pNext != nullptr;
		}
		for (uint32_t i = 0; i < dependency.imageMemoryBarrierCount; ++i) {
			has_pnext |= dependency.pImageMemoryBarriers[i].pNext != nullptr;
		}
		if (!has_pnext) {
			++t_recorded_barriers;
			m_stream->AddBarrier2(dependency.dependencyFlags, dependency.memoryBarrierCount,
			                      dependency.pMemoryBarriers, dependency.bufferMemoryBarrierCount,
			                      dependency.pBufferMemoryBarriers, dependency.imageMemoryBarrierCount,
			                      dependency.pImageMemoryBarriers);
			return;
		}
	}
	if (m_stream != nullptr) {
		m_stream->FlushPendingBarrier();
	}
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Barrier);
	KYTY_FRAME_STAGE(Barriers);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::Barriers);
	++t_recorded_barriers;
	if (m_stream == nullptr) {
		m_direct.pipelineBarrier2(dependency);
		return;
	}
	EXIT_IF(dependency.pNext != nullptr);
	m_stream->Reserve(
	    CommandStream::RoundUp(sizeof(vk::DependencyInfo)) +
	    CommandStream::RoundUp(sizeof(vk::MemoryBarrier2) * dependency.memoryBarrierCount) +
	    CommandStream::RoundUp(sizeof(vk::BufferMemoryBarrier2) *
	                           dependency.bufferMemoryBarrierCount) +
	    CommandStream::RoundUp(sizeof(vk::ImageMemoryBarrier2) * dependency.imageMemoryBarrierCount) +
	    128);
	auto* copy                  = m_stream->CopyUnchecked(&dependency, 1);
	copy->pMemoryBarriers       = m_stream->CopyUnchecked(dependency.pMemoryBarriers,
	                                                      dependency.memoryBarrierCount);
	copy->pBufferMemoryBarriers = m_stream->CopyUnchecked(dependency.pBufferMemoryBarriers,
	                                                      dependency.bufferMemoryBarrierCount);
	copy->pImageMemoryBarriers  = m_stream->CopyUnchecked(dependency.pImageMemoryBarriers,
	                                                      dependency.imageMemoryBarrierCount);
	const vk::DependencyInfo* info = copy;
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) { c.pipelineBarrier2(info); });
}

void CommandRecorder::bindDescriptorSets(vk::PipelineBindPoint bind_point,
                                         vk::PipelineLayout layout, uint32_t first_set,
                                         uint32_t set_count, const vk::DescriptorSet* sets,
                                         uint32_t        dynamic_count,
                                         const uint32_t* dynamic_offsets) const {
	if (m_image_heap_bind != nullptr) {
		const int slot_index = ImageHeapBindState::SlotIndex(bind_point);
		if (slot_index < 0) {
			m_image_heap_bind->Reset();
		} else {
			auto& slot = m_image_heap_bind->slots[static_cast<size_t>(slot_index)];
			if (first_set == ImageHeapBindState::SetIndex && set_count == 1u &&
			    dynamic_count == 0u && layout != nullptr && sets != nullptr && sets[0] != nullptr) {
				if (slot.layout == layout && slot.set == sets[0]) {
					return;
				}
				slot = {layout, sets[0]};
			} else if (first_set <= ImageHeapBindState::SetIndex &&
			           first_set + set_count > ImageHeapBindState::SetIndex) {
				if (dynamic_count == 0u && layout != nullptr && sets != nullptr &&
				    sets[ImageHeapBindState::SetIndex - first_set] != nullptr) {
					slot = {layout, sets[ImageHeapBindState::SetIndex - first_set]};
				} else {
					slot = {};
				}
			} else if (slot.layout != layout) {
				slot = {};
			}
		}
	}
	if (m_stream == nullptr) {
		m_direct.bindDescriptorSets(bind_point, layout, first_set, set_count, sets, dynamic_count,
		                            dynamic_offsets);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::DescriptorSet) * set_count) +
	                  CommandStream::RoundUp(sizeof(uint32_t) * dynamic_count) + 128);
	const auto* sets_copy    = m_stream->CopyUnchecked(sets, set_count);
	const auto* offsets_copy = m_stream->CopyUnchecked(dynamic_offsets, dynamic_count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		c.bindDescriptorSets(bind_point, layout, first_set, set_count, sets_copy, dynamic_count,
		                     offsets_copy);
	});
}

static const vk::WriteDescriptorSet* CopyDescriptorWrites(CommandStream& stream, uint32_t write_count,
                                                          const vk::WriteDescriptorSet* writes) {
	size_t bytes = CommandStream::RoundUp(sizeof(vk::WriteDescriptorSet) * write_count) + 128;
	for (uint32_t i = 0; i < write_count; i++) {
		const auto& write = writes[i];
		EXIT_IF(write.pNext != nullptr);
		if (write.pBufferInfo != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::DescriptorBufferInfo) * write.descriptorCount);
		}
		if (write.pImageInfo != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::DescriptorImageInfo) * write.descriptorCount);
		}
		if (write.pTexelBufferView != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::BufferView) * write.descriptorCount);
		}
	}
	stream.Reserve(bytes);
	auto* copy = stream.CopyUnchecked(writes, write_count);
	for (uint32_t i = 0; i < write_count; i++) {
		auto& write = copy[i];
		if (write.pBufferInfo != nullptr) {
			write.pBufferInfo = stream.CopyUnchecked(write.pBufferInfo, write.descriptorCount);
		}
		if (write.pImageInfo != nullptr) {
			write.pImageInfo = stream.CopyUnchecked(write.pImageInfo, write.descriptorCount);
		}
		if (write.pTexelBufferView != nullptr) {
			write.pTexelBufferView =
			    stream.CopyUnchecked(write.pTexelBufferView, write.descriptorCount);
		}
	}
	return copy;
}

void CommandRecorder::updateAndBindDescriptorSet(vk::Device device, vk::PipelineBindPoint bind_point,
                                                 vk::PipelineLayout layout, uint32_t first_set,
                                                 vk::DescriptorSet set, uint32_t write_count,
                                                 const vk::WriteDescriptorSet* writes) const {
	if (m_image_heap_bind != nullptr) {
		const int slot_index = ImageHeapBindState::SlotIndex(bind_point);
		if (slot_index < 0) {
			m_image_heap_bind->Reset();
		} else {
			auto& slot = m_image_heap_bind->slots[static_cast<size_t>(slot_index)];
			if (first_set == ImageHeapBindState::SetIndex) {
				slot = {layout, set};
			} else if (slot.layout != layout) {
				slot = {};
			}
		}
	}
	if (m_stream == nullptr) {
		device.updateDescriptorSets(write_count, writes, 0, nullptr);
		m_direct.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
		return;
	}
	const auto* writes_copy = CopyDescriptorWrites(*m_stream, write_count, writes);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		device.updateDescriptorSets(write_count, writes_copy, 0, nullptr);
		c.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
	});
}

void CommandRecorder::updateWithTemplateAndBindDescriptorSet(vk::Device device,
                                                             vk::DescriptorUpdateTemplate update_template,
                                                             vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                                                             uint32_t first_set, vk::DescriptorSet set, const void* data,
                                                             size_t size) const {
	if (m_image_heap_bind != nullptr) {
		const int slot_index = ImageHeapBindState::SlotIndex(bind_point);
		if (slot_index < 0) {
			m_image_heap_bind->Reset();
		} else {
			auto& slot = m_image_heap_bind->slots[static_cast<size_t>(slot_index)];
			if (first_set == ImageHeapBindState::SetIndex) {
				slot = {layout, set};
			} else if (slot.layout != layout) {
				slot = {};
			}
		}
	}
	if (m_stream == nullptr) {
		device.updateDescriptorSetWithTemplate(set, update_template, data);
		m_direct.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(size) + 128);
	const void* data_copy = m_stream->CopyUnchecked(static_cast<const std::byte*>(data), size);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		device.updateDescriptorSetWithTemplate(set, update_template, data_copy);
		c.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
	});
}

void CommandRecorder::pushDescriptorSetKHR(vk::PipelineBindPoint bind_point,
                                           vk::PipelineLayout layout, uint32_t set,
                                           uint32_t                      write_count,
                                           const vk::WriteDescriptorSet* writes) const {
	if (m_image_heap_bind != nullptr) {
		const int slot_index = ImageHeapBindState::SlotIndex(bind_point);
		if (slot_index < 0) {
			m_image_heap_bind->Reset();
		} else {
			auto& slot = m_image_heap_bind->slots[static_cast<size_t>(slot_index)];
			if (set == ImageHeapBindState::SetIndex || slot.layout != layout) {
				slot = {};
			}
		}
	}
	if (m_stream == nullptr) {
		m_direct.pushDescriptorSetKHR(bind_point, layout, set, write_count, writes);
		return;
	}
	const auto* writes_copy = CopyDescriptorWrites(*m_stream, write_count, writes);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		c.pushDescriptorSetKHR(bind_point, layout, set, write_count, writes_copy);
	});
}

void CommandRecorder::pushDescriptorSetWithTemplateKHR(vk::DescriptorUpdateTemplate update_template,
                                                       vk::PipelineLayout layout, uint32_t set,
                                                       const void* data, size_t size) const {
	if (m_image_heap_bind != nullptr) {
		for (auto& slot: m_image_heap_bind->slots) {
			if (set == ImageHeapBindState::SetIndex || slot.layout != layout) {
				slot = {};
			}
		}
	}
	if (m_stream == nullptr) {
		m_direct.pushDescriptorSetWithTemplateKHR(update_template, layout, set, data);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(size) + 128);
	const void* data_copy = m_stream->CopyUnchecked(static_cast<const std::byte*>(data), size);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		c.pushDescriptorSetWithTemplateKHR(update_template, layout, set, data_copy);
	});
}

void CommandRecorder::pushConstants(vk::PipelineLayout layout, vk::ShaderStageFlags stages,
                                    uint32_t offset, uint32_t size, const void* values) const {
	if (m_image_heap_bind != nullptr) {
		const bool affects_compute  = static_cast<bool>(stages & vk::ShaderStageFlagBits::eCompute);
		const bool affects_graphics = static_cast<bool>(stages & ~vk::ShaderStageFlags {vk::ShaderStageFlagBits::eCompute});
		if (affects_graphics && m_image_heap_bind->slots[0].layout != layout) {
			m_image_heap_bind->slots[0] = {};
		}
		if (affects_compute && m_image_heap_bind->slots[1].layout != layout) {
			m_image_heap_bind->slots[1] = {};
		}
	}
	if (m_stream == nullptr) {
		m_direct.pushConstants(layout, stages, offset, size, values);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(size) + 128);
	const auto* values_copy = m_stream->CopyUnchecked(static_cast<const std::byte*>(values), size);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		c.pushConstants(layout, stages, offset, size, values_copy);
	});
}

void CommandRecorder::beginRendering(const vk::RenderingInfo& rendering) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Pass);
	if (m_stream == nullptr) {
		m_direct.beginRendering(rendering);
		return;
	}
	EXIT_IF(rendering.pNext != nullptr);
	m_stream->FlushPendingBarrier();
	m_stream->SetInRenderPass(true);
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::RenderingInfo)) +
	                  CommandStream::RoundUp(sizeof(vk::RenderingAttachmentInfo) *
	                                         rendering.colorAttachmentCount) +
	                  2 * CommandStream::RoundUp(sizeof(vk::RenderingAttachmentInfo)) + 128);
	auto* copy               = m_stream->CopyUnchecked(&rendering, 1);
	copy->pColorAttachments  = m_stream->CopyUnchecked(rendering.pColorAttachments,
	                                                   rendering.colorAttachmentCount);
	copy->pDepthAttachment   = m_stream->CopyUnchecked(rendering.pDepthAttachment, 1);
	copy->pStencilAttachment = m_stream->CopyUnchecked(rendering.pStencilAttachment, 1);
	const vk::RenderingInfo* info = copy;
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) { c.beginRendering(info); });
}

void CommandRecorder::bindVertexBuffers2(uint32_t first, uint32_t count,
                                         const vk::Buffer* buffers, const vk::DeviceSize* offsets,
                                         const vk::DeviceSize* sizes,
                                         const vk::DeviceSize* strides) const {
	if (m_stream == nullptr) {
		m_direct.bindVertexBuffers2(first, count, buffers, offsets, sizes, strides);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Buffer) * count) +
	                  3 * CommandStream::RoundUp(sizeof(vk::DeviceSize) * count) + 128);
	const auto* buffers_copy = m_stream->CopyUnchecked(buffers, count);
	const auto* offsets_copy = m_stream->CopyUnchecked(offsets, count);
	const auto* sizes_copy   = m_stream->CopyUnchecked(sizes, count);
	const auto* strides_copy = m_stream->CopyUnchecked(strides, count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) {
		c.bindVertexBuffers2(first, count, buffers_copy, offsets_copy, sizes_copy, strides_copy);
	});
}

void CommandRecorder::copyBuffer(vk::Buffer source, vk::Buffer destination, uint32_t count,
                                 const vk::BufferCopy* regions) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.copyBuffer(source, destination, count, regions);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferCopy) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked(
	    [=](vk::CommandBuffer c) { c.copyBuffer(source, destination, count, copy); });
}

void CommandRecorder::copyImage(vk::Image source, vk::ImageLayout source_layout,
                                vk::Image destination, vk::ImageLayout destination_layout,
                                uint32_t count, const vk::ImageCopy* regions) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.copyImage(source, source_layout, destination, destination_layout, count,
		                   regions);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageCopy) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.copyImage(source, source_layout, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::resolveImage(vk::Image source, vk::ImageLayout source_layout,
                                   vk::Image destination, vk::ImageLayout destination_layout,
                                   uint32_t count, const vk::ImageResolve* regions) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.resolveImage(source, source_layout, destination, destination_layout, count,
		                      regions);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageResolve) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.resolveImage(source, source_layout, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::blitImage(vk::Image source, vk::ImageLayout source_layout,
                                vk::Image destination, vk::ImageLayout destination_layout,
                                uint32_t count, const vk::ImageBlit* regions,
                                vk::Filter filter) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.blitImage(source, source_layout, destination, destination_layout, count, regions,
		                   filter);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageBlit) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.blitImage(source, source_layout, destination, destination_layout, count, copy, filter);
	});
}

void CommandRecorder::copyImageToBuffer(vk::Image source, vk::ImageLayout source_layout,
                                        vk::Buffer destination, uint32_t count,
                                        const vk::BufferImageCopy* regions) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.copyImageToBuffer(source, source_layout, destination, count, regions);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferImageCopy) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.copyImageToBuffer(source, source_layout, destination, count, copy);
	});
}

void CommandRecorder::copyBufferToImage(vk::Buffer source, vk::Image destination,
                                        vk::ImageLayout destination_layout, uint32_t count,
                                        const vk::BufferImageCopy* regions) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.copyBufferToImage(source, destination, destination_layout, count, regions);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferImageCopy) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(regions, count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.copyBufferToImage(source, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::clearColorImage(vk::Image image, vk::ImageLayout layout,
                                      const vk::ClearColorValue* color, uint32_t range_count,
                                      const vk::ImageSubresourceRange* ranges) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.clearColorImage(image, layout, color, range_count, ranges);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ClearColorValue)) +
	                  CommandStream::RoundUp(sizeof(vk::ImageSubresourceRange) * range_count) + 128);
	const auto* color_copy  = m_stream->CopyUnchecked(color, 1);
	const auto* ranges_copy = m_stream->CopyUnchecked(ranges, range_count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.clearColorImage(image, layout, color_copy, range_count, ranges_copy);
	});
}

void CommandRecorder::clearDepthStencilImage(vk::Image image, vk::ImageLayout layout,
                                             const vk::ClearDepthStencilValue* value,
                                             uint32_t                          range_count,
                                             const vk::ImageSubresourceRange*  ranges) const {
	const StampAfter stamp_after(*this, Common::FrameProfile::GpuOp::Copy);
	if (m_stream == nullptr) {
		m_direct.clearDepthStencilImage(image, layout, value, range_count, ranges);
		return;
	}
	m_stream->FlushPendingBarrier();
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ClearDepthStencilValue)) +
	                  CommandStream::RoundUp(sizeof(vk::ImageSubresourceRange) * range_count) + 128);
	const auto* value_copy  = m_stream->CopyUnchecked(value, 1);
	const auto* ranges_copy = m_stream->CopyUnchecked(ranges, range_count);
	m_stream->RecordUnchecked([=](vk::CommandBuffer c) {
		c.clearDepthStencilImage(image, layout, value_copy, range_count, ranges_copy);
	});
}

void CommandRecorder::setViewport(uint32_t first, uint32_t count,
                                  const vk::Viewport* viewports) const {
	if (m_stream == nullptr) {
		m_direct.setViewport(first, count, viewports);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Viewport) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(viewports, count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) { c.setViewport(first, count, copy); });
}

void CommandRecorder::setScissor(uint32_t first, uint32_t count, const vk::Rect2D* scissors) const {
	if (m_stream == nullptr) {
		m_direct.setScissor(first, count, scissors);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Rect2D) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(scissors, count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) { c.setScissor(first, count, copy); });
}

void CommandRecorder::setViewportWithCount(uint32_t count, const vk::Viewport* viewports) const {
	if (m_stream == nullptr) {
		m_direct.setViewportWithCount(count, viewports);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Viewport) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(viewports, count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) { c.setViewportWithCount(count, copy); });
}

void CommandRecorder::setScissorWithCount(uint32_t count, const vk::Rect2D* scissors) const {
	if (m_stream == nullptr) {
		m_direct.setScissorWithCount(count, scissors);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Rect2D) * count) + 128);
	const auto* copy = m_stream->CopyUnchecked(scissors, count);
	m_stream->RecordStateUnchecked([=](vk::CommandBuffer c) { c.setScissorWithCount(count, copy); });
}

}
