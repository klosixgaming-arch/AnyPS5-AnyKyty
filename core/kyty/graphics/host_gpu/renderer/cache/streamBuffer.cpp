#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"

#include "common/alignment.h"
#include "common/frameProfile.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

namespace {

constexpr size_t InitialWatchCount = 256;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment <= 1u) {
		result = value;
		return true;
	}
	if ((alignment & (alignment - 1u)) == 0u) [[likely]] {
		const uint64_t mask = alignment - 1u;
		if (value > UINT64_MAX - mask) [[unlikely]] {
			return false;
		}
		result = (value + mask) & ~mask;
		return true;
	}
	const uint64_t rem = value % alignment;
	if (rem == 0u) {
		result = value;
		return true;
	}
	const uint64_t add = alignment - rem;
	if (value > UINT64_MAX - add) {
		return false;
	}
	result = value + add;
	return true;
}

}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, MemoryTelemetry::Kind category,
               bool prefer_host)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	buffer_info.usage       = flags;
	const std::array<uint32_t, 2> families {graphics.queue_family, graphics.readback_family};
	if (graphics.readback_family != static_cast<uint32_t>(-1)) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = 2;
		buffer_info.pQueueFamilyIndices   = families.data();
	}

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	const bool        device_usage = usage == MemoryUsage::DeviceLocal || usage == MemoryUsage::Stream;
	VmaAllocator      primary_allocator =
	    !device_usage && graphics.spill_allocator != nullptr ? graphics.spill_allocator : graphics.allocator;
	VmaAllocator      used_allocator = primary_allocator;
	const uint32_t    non_device_local_types =
	    device_usage && graphics.spill_allocator != nullptr ? graphics.NonDeviceLocalMemoryTypes() : 0;
	bool                 spill_attempted = false;
	bool                 spill_first     = false;
	vk::MemoryRequirements requirements {};
	uint32_t             local_types     = 0;
	const auto           fitting_local   = [&]() -> uint32_t {
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
        vmaGetHeapBudgets(graphics.allocator, budgets.data());
        const auto& memory   = graphics.physical_device_memory_properties;
        uint32_t    fitting  = 0;
        for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
            const auto bit = uint32_t {1} << type;
            if ((local_types & bit) == 0) {
                continue;
            }
            const auto heap = memory.memoryTypes[type].heapIndex;
            if (budgets[heap].usage <= budgets[heap].budget &&
                requirements.size <= budgets[heap].budget - budgets[heap].usage) {
                fitting |= bit;
            }
        }
        return fitting;
	};
	if (non_device_local_types != 0 && graphics.memory_budget_ext_enabled && graphics.maintenance4_enabled) {
		const vk::DeviceBufferMemoryRequirements query {.pCreateInfo = &buffer_info};
		requirements      = graphics.device.getBufferMemoryRequirements(query).memoryRequirements;
		const auto& memory = graphics.physical_device_memory_properties;
		uint32_t spill_types = requirements.memoryTypeBits & non_device_local_types;
		if (usage == MemoryUsage::Stream) {
			for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
				if (!(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible)) {
					spill_types &= ~(uint32_t {1} << type);
				}
			}
		}
		if (spill_types != 0) {
			uint32_t pure_local_types = 0;
			for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
				const auto bit = uint32_t {1} << type;
				if ((requirements.memoryTypeBits & bit) == 0 ||
				    (usage == MemoryUsage::Stream &&
				     !(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible))) {
					continue;
				}
				const auto heap = memory.memoryTypes[type].heapIndex;
				if (memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
					local_types |= bit;
					if (!(memory.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible)) {
						pure_local_types |= bit;
					}
				}
			}
			if (usage == MemoryUsage::DeviceLocal && pure_local_types != 0 && graphics.IsLowVramDiscreteGpu()) {
				local_types = pure_local_types;
			}
			if (prefer_host) {
				spill_first = true;
			} else if (local_types != 0) {
				const uint32_t fitting_local_types = fitting_local();
				spill_first                        = fitting_local_types == 0;
				if (!spill_first) {
					allocation_info.memoryTypeBits = fitting_local_types | spill_types;
				}
			}
		}
	}
	const auto log_spill = [](uint64_t spilled_size) {
		static std::atomic<uint32_t> reported {0};
		if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
			LOGF("Buffer allocation past the heap limit placed by the spill allocator: size=%" PRIu64 "\n",
			     spilled_size);
		}
	};
	const float buffer_priority =
	    (category == MemoryTelemetry::Kind::Stream || category == MemoryTelemetry::Kind::Tiling) ? 1.0f
	    : device_usage                                                                           ? 0.6f
	                                                                                             : 0.2f;
	allocation_info.priority = graphics.memory_priority_ext_enabled ? buffer_priority : 0.0f;
	const auto try_host_spill = [&](VkBuffer* buffer, VmaAllocation* allocation,
	                                VmaAllocationInfo* info) {
		VmaAllocationCreateInfo spill_info = allocation_info;
		spill_info.flags                   = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
		spill_info.usage                   = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		spill_info.memoryTypeBits          = non_device_local_types;
		spill_info.requiredFlags           = 0;
		spill_info.preferredFlags          = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		spill_info.pool                    = VK_NULL_HANDLE;
		spill_info.priority                = graphics.memory_priority_ext_enabled ? 0.2f : 0.0f;
		auto spill_result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
		    buffer, allocation, info));
		if (spill_result == vk::Result::eErrorOutOfDeviceMemory) {
			spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			spill_result = static_cast<vk::Result>(vmaCreateBuffer(
			    graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
			    buffer, allocation, info));
		}
		return spill_result;
	};
	const uint64_t release_epoch = MemoryTelemetry::allocation_releases.load(std::memory_order_acquire);
	auto result = vk::Result::eErrorOutOfDeviceMemory;
	if (spill_first) {
		spill_attempted = true;
		result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
		if (result == vk::Result::eSuccess) {
			used_allocator = graphics.spill_allocator;
			log_spill(size);
		}
	}
	if (result != vk::Result::eSuccess) {
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    primary_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
		    &native_buffer, &m_allocation, &allocation_result));
	}
	if (result == vk::Result::eSuccess && non_device_local_types != 0 &&
	    graphics.memory_budget_ext_enabled) {
		const auto& memory = graphics.physical_device_memory_properties;
		const auto  heap   = memory.memoryTypes[allocation_result.memoryType].heapIndex;
		if (memory.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
			vmaGetHeapBudgets(graphics.allocator, budgets.data());
			if (budgets[heap].usage > budgets[heap].budget) {
				VkBuffer          spill_buffer = VK_NULL_HANDLE;
				VmaAllocation     spill_allocation = nullptr;
				VmaAllocationInfo spill_result {};
				if (try_host_spill(&spill_buffer, &spill_allocation, &spill_result) ==
				    vk::Result::eSuccess) {
					vmaDestroyBuffer(graphics.allocator, native_buffer, m_allocation);
					MemoryTelemetry::allocation_releases.fetch_add(1, std::memory_order_release);
					native_buffer    = spill_buffer;
					m_allocation     = spill_allocation;
					allocation_result = spill_result;
					used_allocator  = graphics.spill_allocator;
					log_spill(size);
				}
			}
		}
	}
	if (result == vk::Result::eErrorOutOfDeviceMemory && !spill_attempted && device_usage &&
	    graphics.spill_allocator != nullptr) {
		if (non_device_local_types != 0) {
			spill_attempted = true;
			result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
			if (result == vk::Result::eSuccess) {
				used_allocator = graphics.spill_allocator;
				log_spill(size);
			}
		}
	}
	if (result == vk::Result::eErrorOutOfDeviceMemory && !spill_attempted) {
		LOGF("Buffer allocation ran out of device memory with budget enforcement: size=%" PRIu64
		     ", memory_usage=%u; retrying without the budget limit\n",
		     size, static_cast<unsigned>(usage));
		graphics.LogMemoryBudget();
		allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(primary_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	}
	m_allocator = used_allocator;
	if (result != vk::Result::eSuccess && graphics.spill_allocator != nullptr &&
	    primary_allocator != graphics.spill_allocator && !spill_attempted) {
		VmaAllocationCreateInfo spill_info = allocation_info;
		spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		spill_info.requiredFlags = 0;
		spill_info.pool          = VK_NULL_HANDLE;
		if (usage == MemoryUsage::DeviceLocal) {
			spill_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		}
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
		                    &native_buffer, &m_allocation, &allocation_result));
		if (result == vk::Result::eSuccess) {
			m_allocator = graphics.spill_allocator;
			log_spill(size);
		}
	}
	if ((result == vk::Result::eErrorOutOfDeviceMemory || result == vk::Result::eErrorOutOfHostMemory) &&
	    (graphics.TrimRecycledImages() ||
	     MemoryTelemetry::allocation_releases.load(std::memory_order_acquire) != release_epoch)) {
		LOGF("Buffer allocation failed with %s: size=%" PRIu64 ", memory_usage=%u; retrying after memory release\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage));
		const bool retry_spill_first =
		    spill_attempted && graphics.spill_allocator != nullptr && local_types != 0 && fitting_local() == 0;
		if (retry_spill_first) {
			result = try_host_spill(&native_buffer, &m_allocation, &allocation_result);
			if (result == vk::Result::eSuccess) {
				m_allocator = graphics.spill_allocator;
				log_spill(size);
			} else {
				result = static_cast<vk::Result>(
				    vmaCreateBuffer(primary_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
				                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
				m_allocator = primary_allocator;
			}
		} else {
			if (!spill_attempted) {
				allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			}
			result = static_cast<vk::Result>(
			    vmaCreateBuffer(primary_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
			                    &native_buffer, &m_allocation, &allocation_result));
			m_allocator = primary_allocator;
			if (result != vk::Result::eSuccess && graphics.spill_allocator != nullptr &&
			    primary_allocator != graphics.spill_allocator) {
				VmaAllocationCreateInfo spill_info = allocation_info;
				spill_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
				spill_info.requiredFlags           = 0;
				spill_info.pool                    = VK_NULL_HANDLE;
				if (usage == MemoryUsage::DeviceLocal) spill_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
				result = static_cast<vk::Result>(
				    vmaCreateBuffer(graphics.spill_allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &spill_info,
				                    &native_buffer, &m_allocation, &allocation_result));
				if (result == vk::Result::eSuccess) {
					m_allocator = graphics.spill_allocator;
					log_spill(size);
				}
			}
		}
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
		EXIT("Buffer allocation failed: %s, size=%" PRIu64 ", memory_usage=%u, flags=0x%x\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage),
		     static_cast<unsigned>(static_cast<VkBufferUsageFlags>(flags)));
	}

	using MemoryTelemetry::Kind;
	if (category == Kind::Buffer) {
		switch (usage) {
			case MemoryUsage::Upload: category = Kind::Upload; break;
			case MemoryUsage::Download: category = Kind::Download; break;
			case MemoryUsage::Stream: category = Kind::Stream; break;
			case MemoryUsage::DeviceLocal: break;
		}
	}
	m_charge.Add(category, graphics.IsLocalMemoryType(allocation_result.memoryType), allocation_result.size);
	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(m_allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
#if defined(ANYPS5_KYTY)
	m_device_local = (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
#endif
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, uint64_t cpu_address, uint64_t size,
               MirrorWindow mirror)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal), m_cpu_address(cpu_address),
      m_handle_offset(cpu_address - mirror.base), m_device_address(mirror.address), m_buffer(mirror.buffer), m_size(size),
      m_mirror(mirror.mirror), m_mirror_base(m_mirror != nullptr ? m_mirror->StorageBase(m_buffer) : 0), m_window(true) {
	EXIT_IF(mirror.buffer == nullptr || size == 0 || mirror.address == 0);
#if defined(ANYPS5_KYTY)
	m_device_local = true;
#endif
}

uint64_t Buffer::Offset(uint64_t address) const noexcept {
	if (m_mirror == nullptr) return address - m_cpu_address + m_handle_offset;
	const auto logical = m_mirror->Offset(address);
	if (logical < m_mirror_base) return UINT64_MAX;
	const auto offset = logical - m_mirror_base;
	return HoldsOffsets(offset, 1) ? offset : UINT64_MAX;
}

uint64_t Buffer::GuestAddress(uint64_t offset) const noexcept {
	if (m_mirror == nullptr) return m_cpu_address - m_handle_offset + offset;
	return HoldsOffsets(offset, 1) ? m_mirror->Address(m_mirror_base + offset) : UINT64_MAX;
}

bool Buffer::IsInBounds(uint64_t address, uint64_t size) const noexcept {
	if (m_mirror != nullptr) return m_mirror->StorageForView(address, size).buffer == m_buffer;
	return address >= m_cpu_address && size <= Size() && address - m_cpu_address <= Size() - size;
}

Buffer::~Buffer() {
	if (m_buffer == nullptr || m_window) {
		return;
	}
	vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
	m_charge.Release();
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier2 Buffer::Barrier2(uint64_t offset, uint64_t size,
                                          vk::PipelineStageFlags2 src_stage,
                                          vk::AccessFlags2        src_access,
                                          vk::PipelineStageFlags2 dst_stage,
                                          vk::AccessFlags2        dst_access) const {
	if (Handle() == nullptr || size == 0 || !HoldsOffsets(offset, size)) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier2 barrier {};
	barrier.srcStageMask        = src_stage;
	barrier.srcAccessMask       = src_access;
	barrier.dstStageMask        = dst_stage;
	barrier.dstAccessMask       = dst_access;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

vk::PipelineStageFlags2 Buffer::AccessStages(const GraphicContext& graphics) noexcept {
	vk::PipelineStageFlags2 stages = vk::PipelineStageFlagBits2::eDrawIndirect |
	                                 vk::PipelineStageFlagBits2::eVertexInput |
	                                 vk::PipelineStageFlagBits2::ePreRasterizationShaders |
	                                 vk::PipelineStageFlagBits2::eFragmentShader |
	                                 vk::PipelineStageFlagBits2::eComputeShader |
	                                 vk::PipelineStageFlagBits2::eAllTransfer;
	if (graphics.conditional_rendering_enabled) {
		stages |= vk::PipelineStageFlagBits2::eConditionalRenderingEXT;
	}
	if (graphics.native_ray_tracing_enabled) {
		stages |= vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR;
	}
	return stages;
}

vk::AccessFlags2 Buffer::WriteAccess(const GraphicContext& graphics) noexcept {
	vk::AccessFlags2 access = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite;
	if (graphics.native_ray_tracing_enabled) {
		access |= vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
	}
	return access;
}

vk::AccessFlags2 Buffer::ReadWriteAccess(const GraphicContext& graphics) noexcept {
	vk::AccessFlags2 access = vk::AccessFlagBits2::eIndirectCommandRead |
	                          vk::AccessFlagBits2::eIndexRead |
	                          vk::AccessFlagBits2::eVertexAttributeRead |
	                          vk::AccessFlagBits2::eUniformRead |
	                          vk::AccessFlagBits2::eShaderRead |
	                          vk::AccessFlagBits2::eShaderWrite |
	                          vk::AccessFlagBits2::eTransferRead |
	                          vk::AccessFlagBits2::eTransferWrite;
	if (graphics.conditional_rendering_enabled) {
		access |= vk::AccessFlagBits2::eConditionalRenderingReadEXT;
	}
	if (graphics.native_ray_tracing_enabled) {
		access |= vk::AccessFlagBits2::eAccelerationStructureReadKHR |
		          vk::AccessFlagBits2::eAccelerationStructureWriteKHR;
	}
	return access;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || !source.HoldsOffsets(source_offset, size) || !HoldsOffsets(destination_offset, size)) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const auto stages       = AccessStages(Graphics());
	const auto write_access = WriteAccess(Graphics());
	const auto rw_access    = ReadWriteAccess(Graphics());
	const std::array<vk::BufferMemoryBarrier2, 2> before {
	    source.Barrier2(source_offset, size, stages, write_access,
	                    vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead),
	    Barrier2(destination_offset, size, stages, write_access,
	             vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite),
	};
	const auto         native = command.Handle();
	vk::DependencyInfo before_dependency {};
	before_dependency.setBufferMemoryBarriers(before);
	native.pipelineBarrier2(before_dependency);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const std::array<vk::BufferMemoryBarrier2, 2> after {
	    source.Barrier2(source_offset, size, vk::PipelineStageFlagBits2::eCopy,
	                    vk::AccessFlagBits2::eNone, stages, vk::AccessFlagBits2::eNone),
	    Barrier2(destination_offset, size, vk::PipelineStageFlagBits2::eCopy,
	             vk::AccessFlagBits2::eTransferWrite, stages, rw_access),
	};
	vk::DependencyInfo after_dependency {};
	after_dependency.setBufferMemoryBarriers(after);
	native.pipelineBarrier2(after_dependency);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto         stages = AccessStages(Graphics());
	const auto         before = Barrier2(offset, size, stages, WriteAccess(Graphics()),
	                                     vk::PipelineStageFlagBits2::eClear,
	                                     vk::AccessFlagBits2::eTransferWrite);
	const auto         native = command.Handle();
	vk::DependencyInfo before_dependency {};
	before_dependency.setBufferMemoryBarriers(before);
	native.pipelineBarrier2(before_dependency);
	native.fillBuffer(Handle(), offset, size, value);
	const auto         after = Barrier2(offset, size, vk::PipelineStageFlagBits2::eClear,
	                                    vk::AccessFlagBits2::eTransferWrite,
	                                    stages, ReadWriteAccess(Graphics()));
	vk::DependencyInfo after_dependency {};
	after_dependency.setBufferMemoryBarriers(after);
	native.pipelineBarrier2(after_dependency);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size, MemoryTelemetry::Kind category)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size, category),
      m_current_watches(InitialWatchCount), m_previous_watches(InitialWatchCount) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	if (alignment == 0u) {
		alignment = atom;
		return true;
	}
	if (atom != 0u && (atom & (atom - 1u)) == 0u && (alignment & (alignment - 1u)) == 0u) [[likely]] {
		alignment = std::max(alignment, atom);
		return true;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) [[unlikely]] {
		return {nullptr, 0};
	}
	uint64_t mapped_size = size;
	if (!IsCoherent()) [[unlikely]] {
		const auto atom = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
		if (!NormalizeReservation(false, atom, mapped_size, alignment)) {
			return {nullptr, 0};
		}
	}
	if (mapped_size > Size()) [[unlikely]] {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) [[unlikely]] {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	if (!wrap && (!m_invalidation_mark.has_value() || aligned_offset + mapped_size <= m_wait_bound))
	    [[likely]] {
		m_offset      = aligned_offset;
		m_mapped_size = mapped_size;
		return {Mapped().data() + m_offset, m_offset};
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		const auto demand = std::max(InitialWatchCount, *invalidation_mark);
		if (m_current_watches.size() / 4 >= demand) {
			std::vector<Watch>(demand).swap(m_current_watches);
		}
		m_lap++;
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (!IsCoherent() && Usage() != MemoryUsage::Download && m_mapped_size != 0) [[unlikely]] {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor == m_current_watches.size()) {
		m_current_watches.resize(2 * m_current_watches.size());
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

bool StreamBuffer::WouldWrap(uint64_t size, uint64_t alignment) const {
	if (Mapped().empty()) {
		return false;
	}
	uint64_t mapped_size = size;
	if (!IsCoherent()) [[unlikely]] {
		const auto atom = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
		if (!NormalizeReservation(false, atom, mapped_size, alignment)) {
			return false;
		}
	}
	if (mapped_size > Size()) {
		return false;
	}
	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return false;
	}
	return aligned_offset > Size() - mapped_size;
}

void StreamBuffer::ExtendWatch(uint64_t lap, uint64_t offset, uint64_t size, uint64_t tick) {
	if (size == 0) {
		return;
	}
	const uint64_t end    = offset > UINT64_MAX - size ? UINT64_MAX : offset + size;
	const auto     extend = [&](std::vector<Watch>& watches, size_t count) {
		size_t   i        = 0;
		uint64_t previous = 0;
		if (count > 16u) {
			const auto it = std::upper_bound(
			    watches.begin(), watches.begin() + static_cast<std::ptrdiff_t>(count), offset,
			    [](uint64_t off, const Watch& w) { return off < w.upper_bound; });
			i        = static_cast<size_t>(it - watches.begin());
			previous = i > 0u ? watches[i - 1u].upper_bound : 0u;
		}
		for (; i < count; ++i) {
			if (previous >= end) {
				break;
			}
			const uint64_t upper = watches[i].upper_bound;
			if (upper > offset && watches[i].tick < tick) {
				watches[i].tick = tick;
			}
			previous = upper;
		}
	};
	if (lap == m_lap) {
		extend(m_current_watches, m_current_watch_cursor);
	} else if (lap + 1u == m_lap && m_invalidation_mark.has_value()) {
		extend(m_previous_watches, *m_invalidation_mark);
	}
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		KYTY_FRAME_STAGE(Stream);
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

}
