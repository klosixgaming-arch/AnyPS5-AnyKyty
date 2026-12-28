#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/guestMirror.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using Libs::Graphics::GraphicContext;
using Libs::Graphics::GuestMirror;
using Libs::Graphics::MirrorWindowTable;

constexpr const char* Name        = "kyty_shim_mirror_shadow";
constexpr int         SkippedExit = 77;
constexpr uint64_t    GiB         = GuestMirror::GiB;

uint32_t g_failures = 0;

void Require(bool value, const std::string& what) {
	if (value) return;
	std::fprintf(stderr, "%s: %s\n", Name, what.c_str());
	std::abort();
}

void Check(bool value, const std::string& what) {
	if (value) return;
	if (g_failures++ < 32) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

bool Contains(const std::string& text, const char* part) {
	return text.find(part) != std::string::npos;
}

struct Device {
	GraphicContext graphics;
	std::string    name;

	~Device() {
		if (graphics.allocator) graphics.DestroyAllocator();
		if (graphics.device) graphics.device.destroy();
		if (graphics.instance) graphics.instance.destroy();
	}
};

bool Open(Device& gpu, bool sparse, std::string& why, bool maintenance4 = false) {
	static const vk::detail::DynamicLoader loader;
	if (!loader.success()) {
		why = "the Vulkan loader is missing";
		return false;
	}
	auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
	dispatch.init(loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));
	vk::ApplicationInfo application;
	application.apiVersion = VK_API_VERSION_1_3;
	vk::InstanceCreateInfo instance_info;
	instance_info.pApplicationInfo = &application;
	const auto created             = vk::createInstance(instance_info);
	if (created.result != vk::Result::eSuccess) {
		why = "no Vulkan 1.3 instance";
		return false;
	}
	auto& graphics    = gpu.graphics;
	graphics.instance = created.value;
	dispatch.init(graphics.instance);
	const auto devices = graphics.instance.enumeratePhysicalDevices();
	Require(devices.result == vk::Result::eSuccess, "device enumeration failed");
	vk::PhysicalDevice chosen;
	for (const auto candidate: devices.value) {
		const auto properties = candidate.getProperties();
		if (properties.apiVersion < VK_API_VERSION_1_3 || properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu) {
			continue;
		}
		const auto features = candidate.getFeatures();
		if (sparse && (!features.sparseBinding || !features.sparseResidencyBuffer)) continue;
		if (chosen && properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) continue;
		chosen = candidate;
	}
	if (!chosen) {
		why = sparse ? "no Vulkan 1.3 device outside integrated GPUs binds sparse buffers"
		             : "no Vulkan 1.3 device outside integrated GPUs";
		return false;
	}
	const auto families = chosen.getQueueFamilyProperties();
	const auto main     = std::ranges::find_if(families, [](const auto& family) {
        return static_cast<bool>(family.queueFlags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute));
    });
	Require(main != families.end(), "no graphics or compute queue");
	graphics.queue_family = static_cast<uint32_t>(main - families.begin());
	graphics.sparse_family = static_cast<uint32_t>(-1);
	if (sparse) {
		for (uint32_t family = 0; family < families.size(); family++) {
			if (family != graphics.queue_family && (families[family].queueFlags & vk::QueueFlagBits::eSparseBinding)) {
				graphics.sparse_family = family;
				break;
			}
		}
		if (graphics.sparse_family == static_cast<uint32_t>(-1)) {
			if (!(families[graphics.queue_family].queueFlags & vk::QueueFlagBits::eSparseBinding)) {
				why = "no queue family binds sparse memory";
				return false;
			}
			graphics.sparse_family = graphics.queue_family;
		}
	}
	const std::array<float, 1>               priorities {1.0f};
	std::array<vk::DeviceQueueCreateInfo, 2> queues {};
	queues[0] = vk::DeviceQueueCreateInfo {
	    .queueFamilyIndex = graphics.queue_family, .queueCount = 1, .pQueuePriorities = priorities.data()};
	uint32_t queue_count = 1;
	if (sparse && graphics.sparse_family != graphics.queue_family) {
		queues[queue_count++] = vk::DeviceQueueCreateInfo {
		    .queueFamilyIndex = graphics.sparse_family, .queueCount = 1, .pQueuePriorities = priorities.data()};
	}
	vk::PhysicalDeviceVulkan13Features features13 {};
	if (maintenance4) {
		vk::PhysicalDeviceVulkan13Features supported {};
		vk::PhysicalDeviceFeatures2        available {.pNext = &supported};
		chosen.getFeatures2(&available);
		if (!supported.maintenance4) {
			why = "the device does not support maintenance4";
			return false;
		}
		features13.maintenance4 = VK_TRUE;
	}
	vk::PhysicalDeviceVulkan12Features features12 {.pNext = maintenance4 ? &features13 : nullptr,
	                                              .timelineSemaphore = VK_TRUE, .bufferDeviceAddress = VK_TRUE};
	vk::PhysicalDeviceFeatures         features {};
	features.sparseBinding         = sparse ? VK_TRUE : VK_FALSE;
	features.sparseResidencyBuffer = sparse ? VK_TRUE : VK_FALSE;
	const vk::DeviceCreateInfo device_info {.pNext                = &features12,
	                                        .queueCreateInfoCount = queue_count,
	                                        .pQueueCreateInfos    = queues.data(),
	                                        .pEnabledFeatures     = &features};
	const auto device = chosen.createDevice(device_info);
	Require(device.result == vk::Result::eSuccess, "device creation failed");
	graphics.device = device.value;
	dispatch.init(graphics.device);
	graphics.physical_device                  = chosen;
	graphics.physical_device_properties       = chosen.getProperties();
	graphics.physical_device_memory_properties = chosen.getMemoryProperties();
	graphics.queue                            = graphics.device.getQueue(graphics.queue_family, 0);
	graphics.sparse_buffers_enabled           = sparse;
	if (sparse) graphics.sparse_queue = graphics.device.getQueue(graphics.sparse_family, 0);
	Require(graphics.CreateAllocator(), "memory allocator");
	gpu.name = graphics.physical_device_properties.deviceName.data();
	return true;
}

void Fallback() {
	Device      gpu;
	std::string why;
	if (!Open(gpu, false, why)) {
		std::printf("%s: fallback not checked, %s\n", Name, why.c_str());
		return;
	}
	Check(Contains(GuestMirror::Unsupported(gpu.graphics), "sparseBinding"),
	      "a device without sparse binding is refused by name: " + GuestMirror::Unsupported(gpu.graphics));
	GuestMirror mirror(gpu.graphics);
	Check(!mirror.Available() && mirror.Size() == 0, "no mirror without sparse binding");
	Check(Contains(mirror.Description(), "no mirror: the device has no sparseBinding"),
	      "a device without a mirror says why: " + mirror.Description());
	mirror.NoteRange(0x10000, 0x10000);
	const auto wait = mirror.Submit();
	mirror.WaitIdle();
	Check(mirror.Totals().calls == 0 && !mirror.IsBound(0x10000) && !wait.semaphore && !mirror.Holds(0x10000, 1),
	      "the fallback binds nothing and holds nothing");
}

struct HostBuffer {
	vk::Device       device;
	vk::Buffer       buffer;
	vk::DeviceMemory memory;
	void*            mapped = nullptr;

	HostBuffer(const GraphicContext& graphics, uint64_t size): device(graphics.device) {
		const vk::BufferCreateInfo info {
		    .size = size, .usage = vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst};
		Require(device.createBuffer(&info, nullptr, &buffer) == vk::Result::eSuccess, "host buffer");
		const auto requirements = device.getBufferMemoryRequirements(buffer);
		const auto& types       = graphics.physical_device_memory_properties;
		uint32_t    type        = UINT32_MAX;
		for (uint32_t index = 0; index < types.memoryTypeCount && type == UINT32_MAX; index++) {
			const auto flags = types.memoryTypes[index].propertyFlags;
			if ((requirements.memoryTypeBits & (1u << index)) && (flags & vk::MemoryPropertyFlagBits::eHostVisible) &&
			    (flags & vk::MemoryPropertyFlagBits::eHostCoherent)) {
				type = index;
			}
		}
		Require(type != UINT32_MAX, "no host-visible coherent memory");
		const vk::MemoryAllocateInfo allocate {.allocationSize = requirements.size, .memoryTypeIndex = type};
		Require(device.allocateMemory(&allocate, nullptr, &memory) == vk::Result::eSuccess, "host memory");
		Require(device.bindBufferMemory(buffer, memory, 0) == vk::Result::eSuccess, "host bind");
		Require(device.mapMemory(memory, 0, size, {}, &mapped) == vk::Result::eSuccess, "host map");
	}
	~HostBuffer() {
		device.unmapMemory(memory);
		device.destroyBuffer(buffer);
		device.freeMemory(memory);
	}
};

struct BufferPiece {
	vk::Buffer buffer;
	uint64_t   offset;
	uint64_t   size;
};

using CopyDirection = GuestMirror::CopyDirection;

void CopyPieces(vk::CommandBuffer command, vk::Buffer host, std::span<const BufferPiece> pieces, CopyDirection direction) {
	const bool download = direction == CopyDirection::Download;
	uint64_t position = 0;
	for (const auto& piece: pieces) {
		const vk::BufferCopy copy {download ? piece.offset : position, download ? position : piece.offset, piece.size};
		command.copyBuffer(download ? piece.buffer : host, download ? host : piece.buffer, 1, &copy);
		position += piece.size;
	}
}

template <typename Record>
bool RoundTrip(const GraphicContext& graphics, uint64_t size, uint32_t seed, const Record& record) {
	HostBuffer source(graphics, size);
	HostBuffer target(graphics, size);
	auto*      words = static_cast<uint32_t*>(source.mapped);
	for (uint64_t index = 0; index < size / 4; index++) words[index] = seed * 2654435761u + static_cast<uint32_t>(index);
	std::memset(target.mapped, 0, size);
	const auto                      device = graphics.device;
	const vk::CommandPoolCreateInfo pool_info {.queueFamilyIndex = graphics.queue_family};
	vk::CommandPool                 pool;
	Require(device.createCommandPool(&pool_info, nullptr, &pool) == vk::Result::eSuccess, "command pool");
	const vk::CommandBufferAllocateInfo allocate {.commandPool = pool, .commandBufferCount = 1};
	vk::CommandBuffer                   command;
	Require(device.allocateCommandBuffers(&allocate, &command) == vk::Result::eSuccess, "command buffer");
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	Require(command.begin(&begin) == vk::Result::eSuccess, "begin");
	record(command, source.buffer, CopyDirection::Upload);
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	record(command, target.buffer, CopyDirection::Download);
	const vk::MemoryBarrier host {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                              .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1, &host, 0, nullptr,
	                        0, nullptr);
	Require(command.end() == vk::Result::eSuccess, "end");
	const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	Require(graphics.queue.submit(1, &submit, nullptr) == vk::Result::eSuccess, "submit");
	Require(graphics.queue.waitIdle() == vk::Result::eSuccess, "wait");
	const bool same = std::memcmp(source.mapped, target.mapped, size) == 0;
	device.destroyCommandPool(pool);
	return same;
}

bool RoundTrip(const GraphicContext& graphics, vk::Buffer mirror, uint64_t offset, uint64_t size, uint32_t seed) {
	const std::array pieces {BufferPiece {mirror, offset, size}};
	return RoundTrip(graphics, size, seed, [&](vk::CommandBuffer command, vk::Buffer host, CopyDirection direction) {
		CopyPieces(command, host, pieces, direction);
	});
}

bool RoutedRoundTrip(const GraphicContext& graphics, const GuestMirror& mirror, std::span<const vk::BufferCopy> uploads,
                     std::span<const BufferPiece> pieces, uint32_t seed, CopyDirection routed) {
	uint64_t bytes = 0;
	for (const auto& piece: pieces) bytes += piece.size;
	std::vector<vk::BufferCopy> downloads(uploads.begin(), uploads.end());
	for (auto& copy: downloads) std::swap(copy.srcOffset, copy.dstOffset);
	return RoundTrip(graphics, bytes, seed, [&](vk::CommandBuffer command, vk::Buffer host, CopyDirection direction) {
		if (direction != routed) {
			CopyPieces(command, host, pieces, direction);
			return;
		}
		const bool download = direction == CopyDirection::Download;
		mirror.ForEachStorageCopy(download ? std::span<const vk::BufferCopy>(downloads) : uploads, direction,
		    [&](vk::Buffer buffer, std::span<const vk::BufferCopy> batch) {
			    command.copyBuffer(download ? buffer : host, download ? host : buffer,
			                       static_cast<uint32_t>(batch.size()), batch.data());
		    });
	});
}

void CheckTexelView(const GraphicContext& graphics, const GuestMirror& mirror, uint64_t address,
                    vk::Buffer expected, uint64_t expected_offset) {
	const auto storage = mirror.StorageForView(address, sizeof(uint32_t));
	Require(storage.buffer == expected && storage.offset == expected_offset && storage.bytes == sizeof(uint32_t),
	        "a typed view selects the expected buffer and local offset");
	const vk::BufferViewCreateInfo info {.buffer = storage.buffer, .format = vk::Format::eR32Uint,
	                                     .offset = storage.offset, .range = storage.bytes};
	vk::BufferView view;
	Require(graphics.device.createBufferView(&info, nullptr, &view) == vk::Result::eSuccess,
	        "Vulkan accepts a typed view at the selected local offset");
	graphics.device.destroyBufferView(view);
}

void CheckThreeStorageBuffers(GraphicContext& graphics) {
	constexpr auto bank = GuestMirror::WindowSize;
	const std::array sizes {3 * bank};
	GuestMirror mirror(graphics, sizes, 0, sizes.front(), bank);
	Require(mirror.Size() == sizes.front() && mirror.MapWindows(0, sizes.front(), true),
	        "a window reservation can span three buffers");
	const auto block = mirror.BlockSize();
	const auto tail = bank - block;
	const auto bytes = bank + 2 * block;
	const auto first = mirror.Storage(mirror.Offset(tail));
	const auto middle = mirror.Storage(mirror.Offset(bank));
	const auto last = mirror.Storage(mirror.Offset(2 * bank));
	Require(first.buffer && middle.buffer && last.buffer && first.buffer != middle.buffer &&
	            first.buffer != last.buffer && middle.buffer != last.buffer,
	        "each window lands in a distinct buffer");
	mirror.NoteRange(tail, bytes);
	mirror.Flush();
	mirror.WaitIdle();
	Require(mirror.Ready(tail, bytes), "the mirror binds the whole intermediate buffer and both edges");
	const std::array uploads {vk::BufferCopy {0, tail, bytes}};
	const std::array pieces {BufferPiece {first.buffer, bank - block, block},
	                         BufferPiece {middle.buffer, 0, bank},
	                         BufferPiece {last.buffer, 0, block}};
	Require(RoutedRoundTrip(graphics, mirror, uploads, pieces, 31, CopyDirection::Upload),
	        "one upload spans all three buffers");
	Require(RoutedRoundTrip(graphics, mirror, uploads, pieces, 37, CopyDirection::Download),
	        "one download spans all three buffers");
	Require(mirror.Teardown().blocks == bytes / block, "teardown unbinds all three buffers");
	std::printf("%s: routed uploads and downloads spanning an entire intermediate buffer\n", Name);
}

PFN_vkCreateBuffer g_create_buffer = nullptr;
VkDeviceSize g_refused_buffer_size = 0;
uint32_t g_refused_buffers = 0;

VkResult VKAPI_CALL RefuseOneBank(VkDevice device, const VkBufferCreateInfo* info,
                                const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
	if (info->size == g_refused_buffer_size && (info->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)) {
		++g_refused_buffers;
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	return g_create_buffer(device, info, allocator, buffer);
}

int SplitBuffers(bool request_base) {
	Device      gpu;
	std::string why;
	if (!Open(gpu, true, why, true)) {
		std::printf("%s: skipped, %s\n", Name, why.c_str());
		return SkippedExit;
	}
	auto&                                graphics = gpu.graphics;
	vk::PhysicalDeviceVulkan13Properties limits {};
	vk::PhysicalDeviceProperties2        properties {.pNext = &limits};
	graphics.physical_device.getProperties2(&properties);
	const uint64_t space = properties.properties.limits.sparseAddressSpaceSize;
	const uint64_t chunk = std::min({4 * GiB, space / 2, limits.maxBufferSize}) & ~(GuestMirror::WindowSize - 1);
	if (chunk < GiB) {
		std::printf("%s: skipped, the device cannot reserve two sparse buffers of at least 1 GiB\n", Name);
		return SkippedExit;
	}
	const uint64_t reservation = chunk + chunk / 2;
	const auto capacity = (reservation + GuestMirror::WindowSize - 1) & ~(GuestMirror::WindowSize - 1);
	const std::array candidates {capacity, capacity - GuestMirror::WindowSize};
	const auto probe = GuestMirror::Probe(graphics, candidates, chunk);
	Require(probe.size == capacity && probe.storage_size == chunk && Contains(probe.trials, "2 storage buffers"),
	        "the sparse probe binds both buffers of the first layout: " + probe.trials);
	auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
	g_create_buffer = dispatch.vkCreateBuffer;
	g_refused_buffer_size = capacity - chunk;
	dispatch.vkCreateBuffer = RefuseOneBank;
	{
		GuestMirror fallback(graphics, candidates, 0, capacity, chunk);
		dispatch.vkCreateBuffer = g_create_buffer;
		Require(g_refused_buffers == 1 && fallback.Size() == candidates[1],
		        "a refusal on the second buffer retries the shorter logical size: " + fallback.Description());
		const auto last = fallback.Storage(candidates[1] - 1);
		Require(last.buffer && last.buffer != fallback.Storage(0).buffer && last.bytes == 1 &&
		            !fallback.Storage(candidates[1]).buffer,
		        "the fallback keeps both buffers and ends at its shorter size");
	}
	const std::array sizes {capacity};
	GuestMirror mirror(graphics, sizes, 0, capacity, chunk);
	Require(mirror.Size() == capacity, "the mirror allocates both compliant sparse buffers");
	if (request_base) {
		static_cast<void>(mirror.DeviceAddress());
		std::fprintf(stderr, "%s: FAILED: a split mirror returned a single device address\n", Name);
		return 1;
	}
	Require(mirror.MapWindows(0, reservation, true), "a window reservation can span two buffers");
	Require(mirror.Offset(chunk - 1) == chunk - 1 && mirror.Offset(chunk) == chunk &&
	            mirror.Offset(reservation - 1) == reservation - 1,
	        "window offsets cover both sides of the boundary and the end of the reservation");
	const auto block = mirror.BlockSize();
	const auto tail = chunk - block;
	const auto end = (reservation - 1) & ~(block - 1);
	const auto left = mirror.Storage(mirror.Offset(tail));
	const auto right = mirror.Storage(mirror.Offset(chunk));
	const auto last = mirror.Storage(mirror.Offset(end));
	Require(left.buffer && right.buffer && left.buffer != right.buffer && last.buffer == right.buffer,
	        "storage lookup selects the buffer for each window");
	Require(left.offset == tail && left.bytes == block && right.offset == 0 && right.bytes == capacity - chunk &&
	            last.offset == end - chunk && !mirror.Storage(capacity).buffer,
	        "each span reports its local bounds, including the shorter second buffer");
	Require(mirror.ContiguousSize(tail, 2 * block) == block &&
	            mirror.ContiguousSize(chunk, block) == block,
	        "a contiguous buffer range ends at the storage boundary");
	Require(!mirror.StorageForView(tail, 2 * block).buffer, "a view cannot cross the storage boundary");
	Require(!mirror.StorageForView(chunk, 0).buffer, "a view cannot be empty");
	Require(!mirror.StorageForView(capacity, sizeof(uint32_t)).buffer, "a view cannot start beyond the mirror");
	CheckTexelView(graphics, mirror, tail, left.buffer, tail);
	CheckTexelView(graphics, mirror, chunk, right.buffer, 0);
	CheckTexelView(graphics, mirror, end, last.buffer, end - chunk);
	const vk::BufferDeviceAddressInfo from_left {.buffer = left.buffer};
	const vk::BufferDeviceAddressInfo from_right {.buffer = right.buffer};
	Require(left.address == graphics.device.getBufferAddress(&from_left) + tail &&
	            right.address == graphics.device.getBufferAddress(&from_right) &&
	            last.address == right.address + end - chunk,
	        "device addresses use the selected buffer base");
	mirror.NoteRange(tail, 2 * block);
	mirror.NoteRange(end, block);
	mirror.Flush();
	mirror.WaitIdle();
	Require(mirror.Ready(tail, 2 * block) && mirror.Ready(end, block),
	        "the same bind command makes both sides and the last block ready");
	const auto half = block / 2;
	const std::array uploads {vk::BufferCopy {0, tail + half, block}, vk::BufferCopy {block, end, block},
	                          vk::BufferCopy {2 * block, tail, half},
	                          vk::BufferCopy {2 * block + half, chunk + half, half}};
	const std::array pieces {BufferPiece {left.buffer, left.offset + half, half},
	                         BufferPiece {right.buffer, right.offset, half},
	                         BufferPiece {last.buffer, last.offset, block},
	                         BufferPiece {left.buffer, left.offset, half},
	                         BufferPiece {right.buffer, right.offset + half, half}};
	const auto validate = [&](uint32_t seed, CopyDirection routed) {
		return RoutedRoundTrip(graphics, mirror, uploads, pieces, seed, routed);
	};
	Require(validate(19, CopyDirection::Upload), "routed uploads match explicit reads from both buffers");
	Require(validate(23, CopyDirection::Download), "routed downloads match explicit writes to both buffers");
	mirror.Release({{tail, chunk + block}});
	mirror.WaitIdle();
	Require(!mirror.IsBound(tail) && !mirror.IsBound(chunk) && mirror.Ready(end, block) &&
	            mirror.BoundBytes() == block,
	        "releasing a boundary range leaves the unrelated block bound");
	mirror.NoteRange(tail, 2 * block);
	mirror.Flush();
	mirror.WaitIdle();
	Require(mirror.Ready(tail, 2 * block) && validate(29, CopyDirection::Upload),
	        "both sides can be rebound and copied again");
	Require(mirror.Teardown().blocks == 3, "teardown unbinds blocks from both storage buffers");
	std::printf("%s: split buffers, %llu MiB reserved across %llu and %llu MiB buffers\n", Name,
	            static_cast<unsigned long long>(reservation >> 20), static_cast<unsigned long long>(chunk >> 20),
	            static_cast<unsigned long long>((capacity - chunk) >> 20));
	CheckThreeStorageBuffers(graphics);
	std::printf("%s: ok\n", Name);
	return 0;
}

bool UpdateOutsideMirror(const GraphicContext& graphics) {
	HostBuffer target(graphics, 16);
	std::memset(target.mapped, 0, 16);
	const auto                      device = graphics.device;
	const vk::CommandPoolCreateInfo pool_info {.queueFamilyIndex = graphics.queue_family};
	vk::CommandPool                 pool;
	Require(device.createCommandPool(&pool_info, nullptr, &pool) == vk::Result::eSuccess, "command pool");
	const vk::CommandBufferAllocateInfo allocate {.commandPool = pool, .commandBufferCount = 1};
	vk::CommandBuffer                   command;
	Require(device.allocateCommandBuffers(&allocate, &command) == vk::Result::eSuccess, "command buffer");
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	Require(command.begin(&begin) == vk::Result::eSuccess, "begin");
	const std::array<uint32_t, 4> words {11, 22, 33, 44};
	command.updateBuffer(target.buffer, 0, sizeof(words), words.data());
	const vk::MemoryBarrier host {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                              .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1, &host, 0, nullptr,
	                        0, nullptr);
	Require(command.end() == vk::Result::eSuccess, "end");
	const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	Require(graphics.queue.submit(1, &submit, nullptr) == vk::Result::eSuccess, "submit");
	Require(graphics.queue.waitIdle() == vk::Result::eSuccess, "wait");
	const bool same = std::memcmp(target.mapped, words.data(), sizeof(words)) == 0;
	device.destroyCommandPool(pool);
	return same;
}

int Sparse() {
	Device      gpu;
	std::string why;
	if (!Open(gpu, true, why)) {
		std::printf("%s: skipped, %s\n", Name, why.c_str());
		return SkippedExit;
	}
	auto&          graphics = gpu.graphics;
	const uint64_t space    = graphics.physical_device_properties.limits.sparseAddressSpaceSize;
	const uint64_t size     = std::min<uint64_t>(4 * GiB, space & ~(GiB - 1));
	Require(size >= GiB, "the device has less than 1 GiB of sparse address space");

	const bool                    above = space <= UINT64_MAX - GiB;
	const std::array<uint64_t, 2> probe_sizes {above ? space + GiB : size, size};
	const auto                    probe = GuestMirror::Probe(graphics, probe_sizes);
	Check(probe.size == size, "the probe binds a page at the end of a " + std::to_string(size >> 30u) +
	                              " GiB buffer: " + probe.trials + " " + probe.refusal);
	Check(!above || Contains(probe.trials, "above the"),
	      "the probe skips a size above the sparse address space: " + probe.trials);

	const auto queue = graphics.sparse_queue;
	graphics.sparse_queue = nullptr;
	Check(Contains(GuestMirror::Unsupported(graphics), "no queue family"), "a device without a sparse queue is refused");
	graphics.sparse_queue = queue;

	const std::array<uint64_t, 1> sizes {size};
	GuestMirror                   mirror(graphics, sizes);
	Require(mirror.Available(), "the mirror exists: " + mirror.Description());
	const auto real_update =
	    reinterpret_cast<PFN_vkCmdUpdateBuffer>(graphics.device.getProcAddr("vkCmdUpdateBuffer"));
	Check(VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdUpdateBuffer != real_update,
	      "vkCmdUpdateBuffer goes through the guard that refuses the mirror");
	Check(UpdateOutsideMirror(graphics), "vkCmdUpdateBuffer into another buffer still writes it");
	Check(mirror.Size() == size && Contains(mirror.Description(), "sparse mirror of"), mirror.Description());
	const uint64_t block = mirror.BlockSize();
	Check(block >= 0x10000 && (block & (block - 1)) == 0, "blocks are a power of two of 64 KiB or more");

	const uint64_t first = size / 2 + 3 * block + 0x1230;
	Check(mirror.Holds(first, 0x100) && !mirror.Holds(size - 0x10, 0x20) && !mirror.Holds(first, 0),
	      "the mirror holds the ranges inside it");
	mirror.NoteRange(first, 0x100);
	Check(mirror.Totals().calls == 0 && mirror.Requested(first, 0x100) && !mirror.Ready(first, 0x100),
	      "a requested block is not bound before the submission");
	mirror.Flush();
	mirror.WaitIdle();
	auto totals = mirror.Totals();
	Check(totals.bound_blocks == 1 && totals.calls == 1 && totals.chunks == 1, "one block bound in one call");
	Check(mirror.Ready(first, 0x100), "a bound block is ready");
	Check(!mirror.Submit().semaphore, "a submission with nothing to bind waits for nothing");
	mirror.NoteRange(first + 2 * block, 0x40);
	const auto wait = mirror.Submit();
	if (mirror.SharedQueue()) {
		Check(!wait.semaphore && mirror.Ready(first + 2 * block, 0x40),
		      "on the work queue, a submission binds its blocks before it goes");
	} else {
		Check(wait.semaphore && wait.value == 2, "a submission waits for the bind of its blocks");
		const vk::SemaphoreWaitInfo info {.semaphoreCount = 1, .pSemaphores = &wait.semaphore, .pValues = &wait.value};
		Check(graphics.device.waitSemaphores(&info, 5'000'000'000) == vk::Result::eSuccess,
		      "the bind signals the value the submission waits for");
	}
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.calls == 2 && totals.bound_blocks == 2 && totals.waits == 1 && mirror.IsBound(first + 2 * block),
	      "a submission binds what it requested at once");
	Check(mirror.IsBound(first) && !mirror.IsBound(first + block), "the residency map holds the block");
	Check(RoundTrip(graphics, mirror.Handle(), first & ~(block - 1), block, 1), "the bound block keeps what is written to it");

	mirror.NoteRange(first + 0x40, 0x40);
	mirror.Flush();
	mirror.WaitIdle();
	Check(mirror.Totals().calls == 2, "a block already bound is not bound again");

	mirror.NoteRange((first & ~(block - 1)) + block - 0x10, 0x20);
	mirror.Flush();
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.bound_blocks == 3 && totals.calls == 3, "a range across two blocks binds the missing one");
	Check(RoundTrip(graphics, mirror.Handle(), first & ~(block - 1), 2 * block, 2), "two neighbouring blocks hold data");

	mirror.NoteRange(size + block, block);
	Check(mirror.OutsideBlocks() == 1, "a range above the mirror is counted outside");

	const auto run_base = size - 64 * (uint64_t {1} << 20u);
	for (uint64_t index = 0; index < 300; index++) mirror.NoteRange(run_base + index * 2 * block, 1);
	mirror.Flush();
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.bound_blocks == 303 && totals.calls == 5,
	      "300 scattered blocks go in calls of 256 ranges at most (calls " + std::to_string(totals.calls) + ")");
	Check(RoundTrip(graphics, mirror.Handle(), run_base + 299 * 2 * block, block, 3), "the last scattered block holds data");

	const uint64_t                             start = first & ~(block - 1);
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	mirror.ForEachRequested(run_base, 6 * block, [&](uint64_t begin, uint64_t end) { runs.emplace_back(begin, end); });
	Check(runs.size() == 3 && runs[0] == std::pair {run_base, run_base + block} &&
	          runs[1] == std::pair {run_base + 2 * block, run_base + 3 * block} && runs[2].first == run_base + 4 * block,
	      "the requested blocks of a range are listed run by run");
	runs.clear();
	mirror.ForEachRequested(run_base + 0x100, block, [&](uint64_t begin, uint64_t end) { runs.emplace_back(begin, end); });
	Check(runs.size() == 1 && runs[0] == std::pair {run_base + 0x100, run_base + block}, "a listed run is cut to the range");
	Check(!mirror.AnyRequested(run_base + block, block) && mirror.AnyRequested(run_base + block, 2 * block),
	      "a range touches a requested block or not");

	const auto covers = [](const GuestMirror::Runs& list, uint64_t address) {
		return std::ranges::any_of(list, [&](const auto& run) { return run.first <= address && address < run.second; });
	};
	mirror.Use(first, 0x100);
	mirror.Age(500);
	mirror.Use(run_base + 2 * block, 1);
	mirror.Age(900);
	mirror.NoteDevice(run_base + 4 * block, 1);
	GuestMirror::Runs victims;
	const auto        slots   = GuestMirror::ChunkBytes / block;
	const auto        settles = mirror.Totals().settles;
	mirror.PickVictims(0, 1000, victims);
	Check(victims.empty() && mirror.Totals().settles == settles,
	      "without pressure and without host chunks, a pick gives nothing back and does not wait for the binder");
	if (slots > 400) {
		const auto spare = (slots - 303) * block;
		mirror.PickVictims(block, 600, victims);
		Check(victims.empty(), "free slots of the chunk absorb a small need, so nothing goes");
		mirror.PickVictims(spare + 2 * block, 600, victims);
		Check(victims.size() == 1 && victims[0] == std::pair {start + block, start + 3 * block},
		      "past the free slots, the oldest blocks go first, the lowest address first among equals, joined in runs");
		mirror.PickVictims(spare + 301 * block, 600, victims);
		Check(!covers(victims, run_base + 4 * block) && covers(victims, first), "a block reached by device address goes last");
		mirror.PickVictims(spare + 400 * block, 600, victims);
		Check(covers(victims, first) && !covers(victims, run_base + 2 * block) && covers(victims, run_base + 4 * block),
		      "no block used since the given frame goes");
		mirror.Use(run_base, 1);
		mirror.PickVictims(spare + 400 * block, 1000, victims);
		Check(!covers(victims, run_base), "a block used in the current frame does not go");
		Check(mirror.Totals().settles == settles + 5, "each pick with old blocks waits for the binder once");
	} else {
		std::printf("mirror blocks of %llu KiB: the pick order is not checked\n", static_cast<unsigned long long>(block >> 10u));
		mirror.Use(run_base, 1);
	}
	mirror.Age(1000);

	const GuestMirror::Runs pair {{start + block, start + 3 * block}};
	mirror.Release(pair);
	Check(!mirror.Requested(start + block, 1) && !mirror.Ready(start + 2 * block, 1) && mirror.Ready(first, 0x100),
	      "a release takes the blocks out of both maps at once");
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.bound_blocks == 301 && totals.unbound_blocks == 2, "a release unbinds its blocks");
	Check(mirror.IsBound(first) && !mirror.IsBound(start + block), "a release keeps the other blocks");
	Check(RoundTrip(graphics, mirror.Handle(), start, block, 4), "a kept block still holds data");

	mirror.NoteRange(run_base, 1);
	mirror.Flush();
	mirror.WaitIdle();
	Check(mirror.Totals().bound_blocks == 301, "a block still requested is not bound again");

	const uint64_t    page = uint64_t {1} << GuestMirror::PageBits;
	GuestMirror::Runs owned;
	mirror.Own(start, page, &owned);
	mirror.Own(start + 2 * page, page, &owned);
	Check(owned.size() == 2 && owned[0] == std::pair {start, start + page} && owned[1] == std::pair {start + 2 * page, start + 3 * page},
	      "an owned range names the pages it adds");
	owned.clear();
	mirror.Own(start, 3 * page, &owned);
	Check(owned.size() == 1 && owned[0] == std::pair {start + page, start + 2 * page}, "a wider owned range adds the missing page only");
	Check(mirror.Owned(start, 3 * page) && !mirror.Owned(start, 4 * page) && mirror.AnyOwned(start + 2 * page, 2 * page) &&
	          !mirror.AnyOwned(start + 3 * page, page) && mirror.IsBound(start + 3 * page),
	      "pages are owned one by one inside a bound block");
	owned.clear();
	mirror.ForEachOwned(start + 0x100, block, [&](uint64_t begin, uint64_t end) { owned.emplace_back(begin, end); });
	Check(owned.size() == 1 && owned[0] == std::pair {start + 0x100, start + 3 * page}, "owned pages are listed run by run, cut to the range");

	GuestMirror::Runs all;
	mirror.ForEachRequested(mirror.Base(), mirror.Size(), [&](uint64_t begin, uint64_t end) { all.emplace_back(begin, end); });
	mirror.Release(all);
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.bound_blocks == 0 && totals.chunks == 0 && !mirror.IsBound(first) && !mirror.IsBound(run_base),
	      "a release of every requested block unbinds everything and frees every chunk");
	Check(!mirror.AnyOwned(start, block), "a released block owns no page");
	GuestMirror::Runs fresh;
	mirror.NoteRange(first, 0x100, &fresh);
	Check(fresh.size() == 1 && fresh[0] == std::pair {start, start + block}, "a new request names the blocks it adds");
	fresh.clear();
	mirror.NoteRange(first, 0x100, &fresh);
	Check(fresh.empty(), "a request of requested blocks adds none");
	mirror.Flush();
	mirror.WaitIdle();
	totals = mirror.Totals();
	Check(totals.bound_blocks == 1 && totals.chunks == 1, "a block is bound again in a new chunk");
	Check(RoundTrip(graphics, mirror.Handle(), start, block, 5), "the block bound again holds data");

	{
		const std::array<uint64_t, 1> window_sizes {GuestMirror::WindowSize * 4};
		GuestMirror windowed(graphics, window_sizes, 0, GuestMirror::WindowSize * 8);
		Require(windowed.Available(), "a windowed mirror exists");
		const uint64_t wblock = windowed.BlockSize();
		const uint64_t waddr  = GuestMirror::WindowSize * 5;
		Check(windowed.MapWindows(waddr, GuestMirror::WindowSize), "a high guest window maps into the windowed mirror");
		windowed.NoteRange(waddr, wblock);
		windowed.Flush();
		windowed.WaitIdle();
		Check(windowed.Ready(waddr, wblock) && windowed.Totals().bound_blocks == 1,
		      "the windowed mirror block is ready before release");
		windowed.Release({{waddr, waddr + wblock}});
		windowed.FreeWindow(waddr);
		Check(windowed.Offset(waddr) == UINT64_MAX && !windowed.Ready(waddr, wblock) &&
		          windowed.Totals().bound_blocks == 0,
		      "FreeWindow drains pending unbind before freeing the window");
		windowed.NoteRange(waddr, wblock);
		windowed.Flush();
		windowed.WaitIdle();
		Check(!windowed.Ready(waddr, wblock) && windowed.Totals().bound_blocks == 0,
		      "Bind skips unmapped windows without marking blocks ready");
		windowed.Release({{waddr, waddr + wblock}});
		windowed.WaitIdle();
		Check(windowed.MapWindows(waddr, GuestMirror::WindowSize), "the freed window maps again cleanly");
		for (int iter = 0; iter < 32; ++iter) {
			windowed.NoteRange(waddr, wblock);
			windowed.Flush();
			windowed.Release({{waddr, waddr + wblock}});
			Check(!windowed.Ready(waddr, wblock), "Release clears ready immediately even while binds race");
			windowed.NoteRange(waddr, wblock);
			Check(!windowed.Ready(waddr, wblock), "NoteRange after Release does not resurrect ready before rebind");
			windowed.Flush();
			windowed.Release({{waddr, waddr + wblock}});
		}
		windowed.WaitIdle();
		Check(!windowed.Ready(waddr, wblock) && windowed.Totals().bound_blocks == 0,
		      "rapid bind-release-rebind churn leaves no stale ready bits or bound blocks");
	}

	const auto stats = mirror.TakeStats();
	Check(stats.calls == mirror.Totals().calls && stats.done_ns >= stats.call_ns, "the first stats cover everything");
	Check(mirror.TakeStats().calls == 0, "stats are taken as differences");
	std::printf("%s: sparse checks on %s (%s)\n", Name, gpu.name.c_str(), mirror.Description().c_str());
	return 0;
}

int DefaultSizes() {
	Device      gpu;
	std::string why;
	if (!Open(gpu, true, why)) {
		std::printf("%s: skipped, %s\n", Name, why.c_str());
		return SkippedExit;
	}
	GuestMirror mirror(gpu.graphics);
	if (!mirror.Available()) {
		Check(Contains(mirror.Description(), "no mirror: no size bound on a probe device"),
		      "a device whose sparse space is too small for every default size has no mirror: " + mirror.Description());
		std::printf("%s: default sizes on %s: %s\n", Name, gpu.name.c_str(), mirror.Description().c_str());
		return 0;
	}
	constexpr uint64_t highest = 0xB4'4582'0000;
	const uint64_t     block   = mirror.BlockSize();
	const uint64_t     address = std::min(highest, mirror.Size() - block) & ~(block - 1);
	mirror.NoteRange(address, block);
	mirror.NoteRange(0x228'0000, 0x2'BE50);
	mirror.Flush();
	mirror.WaitIdle();
	Check(mirror.IsBound(address) && mirror.IsBound(0x228'0000), "blocks bind at both ends of the mirror");
	Check(RoundTrip(gpu.graphics, mirror.Handle(), address, block, 6), "the highest block holds data");
	Check(RoundTrip(gpu.graphics, mirror.Handle(), 0x228'0000 & ~(block - 1), block, 7), "the lowest block holds data");
	std::printf("%s: default sizes on %s: %s\n", Name, gpu.name.c_str(), mirror.Description().c_str());
	return 0;
}

int Teardown() {
	Device      gpu;
	std::string why;
	if (!Open(gpu, true, why)) {
		std::printf("%s: skipped, %s\n", Name, why.c_str());
		return SkippedExit;
	}
	const uint64_t                space = gpu.graphics.physical_device_properties.limits.sparseAddressSpaceSize;
	const std::array<uint64_t, 1> fitted {std::min<uint64_t>(4 * GiB, space & ~(GiB - 1))};
	const bool                    small = space < std::ranges::min(GuestMirror::DefaultSizes);
	GuestMirror mirror(gpu.graphics,
	                   small ? std::span<const uint64_t>(fitted) : std::span<const uint64_t>(GuestMirror::DefaultSizes));
	if (!mirror.Available()) {
		std::printf("%s: teardown skipped, %s\n", Name, mirror.Description().c_str());
		return SkippedExit;
	}
	const uint64_t block  = mirror.BlockSize();
	const uint64_t stride = (mirror.Size() / 3001) & ~(block - 1);
	uint64_t       bound  = 0;
	for (uint64_t index = 0; index < 3000; index++) {
		mirror.NoteRange(index * stride, block);
		bound++;
	}
	mirror.NoteRange(mirror.Size() - 4 * block, 4 * block);
	bound += 4;
	mirror.Flush();
	mirror.WaitIdle();
	Check(mirror.Totals().bound_blocks == bound, "every noted block is bound before the teardown");
	Check(RoundTrip(gpu.graphics, mirror.Handle(), mirror.Size() - block, block, 8), "the last block holds data");
	const auto started = std::chrono::steady_clock::now();
	const auto stats   = mirror.Teardown();
	const auto took    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
	Check(stats.size == mirror.Size(), "the teardown reports the mirror size");
	Check(stats.blocks == bound, "the teardown unbinds every bound block: " + std::to_string(stats.blocks));
	constexpr uint64_t ranges = 3001;
	constexpr uint64_t widest = 256;
	Check(stats.calls >= (ranges + widest - 1) / widest,
	      "the teardown unbinds in calls of at most 256 ranges: " + std::to_string(stats.calls) + " calls");
	Check(stats.longest_ns < 250'000'000ull,
	      "a single unbinding call held the driver for " + std::to_string(stats.longest_ns / 1'000'000) + " ms");
	Check(stats.chunks != 0, "the teardown frees the chunks");
	Check(mirror.Closed() && !mirror.Handle(), "the mirror is closed and its buffer destroyed");
	Check(mirror.Totals().chunks == 0, "no chunk is left after the teardown");
	const auto calls = mirror.Totals().calls;
	mirror.NoteRange(0x10000, block);
	const auto wait = mirror.Submit();
	mirror.WaitBound(UINT64_MAX);
	mirror.WaitIdle();
	Check(!wait.semaphore && mirror.Totals().calls == calls, "a closed mirror binds nothing more and waits for nothing");
	Check(mirror.Teardown().blocks == 0, "a second teardown does nothing");
	std::printf("%s: teardown of %s with %llu blocks in %.1f ms (%llu calls, longest %.2f ms, destroy %.2f ms)\n", Name,
	            mirror.Description().substr(0, mirror.Description().find(" at guest")).c_str(),
	            static_cast<unsigned long long>(bound), took, static_cast<unsigned long long>(stats.calls),
	            static_cast<double>(stats.longest_ns) / 1e6, static_cast<double>(stats.destroy_ns) / 1e6);
	return 0;
}

}

int main(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "split-buffers") == 0) return SplitBuffers(false);
	if (argc > 1 && std::strcmp(argv[1], "split-base-address") == 0) return SplitBuffers(true);
	if (argc > 1 && std::strcmp(argv[1], "teardown") == 0) {
		const int result = Teardown();
		if (g_failures != 0) {
			std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
			return 1;
		}
		if (result == SkippedExit) return SkippedExit;
		std::printf("%s: ok\n", Name);
		return 0;
	}
	if (argc > 1 && std::strcmp(argv[1], "default-sizes") == 0) {
		const int result = DefaultSizes();
		if (g_failures != 0) {
			std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
			return 1;
		}
		if (result == SkippedExit) return SkippedExit;
		std::printf("%s: ok\n", Name);
		return 0;
	}
	Fallback();
	const int sparse = Sparse();
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	if (sparse == SkippedExit) return SkippedExit;
	std::printf("%s: ok\n", Name);
	return 0;
}
