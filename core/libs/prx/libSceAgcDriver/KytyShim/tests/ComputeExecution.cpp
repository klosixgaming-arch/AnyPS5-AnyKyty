#include "SamplerSpillProgram.hpp"
#include "TestVulkanDevice.h"
#include "common/assert.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/pipeline/floatMinMaxProbe.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderBindings.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

bool ReadHostMemory(void*, uint64_t address, std::span<uint32_t> values);

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
using BindingKind    = Recompiler::IR::DescriptorBindingKind;

constexpr const char* Name           = "kyty_shim_compute_execution";
constexpr uint32_t    WaveSize       = 64u;
constexpr uint32_t    HostSubgroup   = 32u;
constexpr int         SkippedExit    = 77;
constexpr uint32_t    UserDataDwords = 16u;

uint32_t g_failures = 0;

void Require(bool value, const std::string& what) {
	if (value) return;
	std::fprintf(stderr, "%s: %s\n", Name, what.c_str());
	std::abort();
}

void Check(bool value, const std::string& what) {
	if (value) return;
	if (g_failures++ < 16) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

template <class T>
T Checked(vk::ResultValue<T> result, const char* what) {
	Require(result.result == vk::Result::eSuccess, std::string(what) + " failed: " + vk::to_string(result.result));
	return std::move(result.value);
}

void Checked(vk::Result result, const char* what) {
	Require(result == vk::Result::eSuccess, std::string(what) + " failed: " + vk::to_string(result));
}

std::string Hex(uint32_t value) {
	char text[16];
	std::snprintf(text, sizeof(text), "0x%08x", value);
	return text;
}

struct Gpu {
	vk::Instance                       instance;
	vk::PhysicalDevice                 physical;
	vk::Device                         device;
	vk::Queue                          queue;
	uint32_t                           family = 0;
	vk::PhysicalDeviceMemoryProperties memory;
	uint32_t                           compute_subgroup = 0;
	uint32_t                           min_subgroup = 0;
	uint32_t                           max_subgroup = 0;
	uint32_t                           max_compute_subgroups = 0;
	bool                               subgroup_control = false;
	bool                               shader_float16 = false;
	bool                               subgroup_extended_types = false;
	bool                               maximal_reconvergence = false;
	std::string                        name;
};

enum class Subgroup32 { Unavailable, Native, Required };

Subgroup32 ComputeSubgroup32(const Gpu& gpu, uint32_t threads) {
	if (gpu.subgroup_control && gpu.min_subgroup <= HostSubgroup && HostSubgroup <= gpu.max_subgroup &&
	    threads <= static_cast<uint64_t>(gpu.max_compute_subgroups) * HostSubgroup) {
		return Subgroup32::Required;
	}
	return gpu.compute_subgroup == HostSubgroup ? Subgroup32::Native : Subgroup32::Unavailable;
}

int NoDevice(const char* why) {
	const char* required = std::getenv("ANYPS5_REQUIRE_VULKAN");
	Require(required == nullptr || std::strcmp(required, "1") != 0, std::string("ANYPS5_REQUIRE_VULKAN=1 and ") + why);
	std::printf("%s: skipped, %s\n", Name, why);
	return SkippedExit;
}

std::optional<Gpu> OpenGpu(const char*& why) {
	static const vk::detail::DynamicLoader loader;
	if (!loader.success()) {
		why = "the Vulkan loader is missing";
		return std::nullopt;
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
		return std::nullopt;
	}
	Gpu gpu;
	gpu.instance = created.value;
	dispatch.init(gpu.instance);

	for (const auto candidate: KytyShimTests::SelectPhysicalDevicesForFixture(
	         Checked(gpu.instance.enumeratePhysicalDevices(), "device enumeration"))) {
		if (candidate.getProperties().apiVersion < VK_API_VERSION_1_3) continue;
		const auto families = candidate.getQueueFamilyProperties();
		const auto compute  = std::ranges::find_if(families, [](const auto& queue) {
			return static_cast<bool>(queue.queueFlags & vk::QueueFlagBits::eCompute);
		});
		if (compute == families.end()) continue;
		const bool software = candidate.getProperties().deviceType == vk::PhysicalDeviceType::eCpu;
		if (gpu.physical && !software) continue;
		gpu.physical = candidate;
		gpu.family   = static_cast<uint32_t>(compute - families.begin());
		if (software) break;
	}
	if (!gpu.physical) {
		gpu.instance.destroy();
		why = "no Vulkan 1.3 device with a compute queue";
		return std::nullopt;
	}

	vk::PhysicalDeviceVulkan13Features features13;
	vk::PhysicalDeviceVulkan12Features features12;
	vk::PhysicalDeviceVulkan11Features features11;
	vk::PhysicalDeviceFeatures2        features;
	features12.pNext = &features13;
	features11.pNext = &features12;
	features.pNext   = &features11;
	gpu.physical.getFeatures2(&features);
	gpu.shader_float16 = features12.shaderFloat16 == VK_TRUE;
	gpu.subgroup_extended_types = features12.shaderSubgroupExtendedTypes == VK_TRUE;
	const auto extensions = Checked(gpu.physical.enumerateDeviceExtensionProperties(), "device extension enumeration");
	const bool reconvergence_listed = std::ranges::any_of(extensions, [](const vk::ExtensionProperties& extension) {
		return std::string_view(extension.extensionName.data()) == VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME;
	});
	vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR reconvergence;
	if (reconvergence_listed) {
		vk::PhysicalDeviceFeatures2 query;
		query.pNext = &reconvergence;
		gpu.physical.getFeatures2(&query);
		reconvergence.pNext = nullptr;
	}
	gpu.maximal_reconvergence = reconvergence.shaderMaximalReconvergence == VK_TRUE;
	if (gpu.maximal_reconvergence) {
		reconvergence.pNext = features.pNext;
		features.pNext      = &reconvergence;
	}
	const std::array<const char*, 1> reconvergence_extension {VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME};
	features13.robustImageAccess = VK_FALSE;
	features.features.robustBufferAccess = VK_FALSE;

	const float               priority = 1.0f;
	vk::DeviceQueueCreateInfo queue_info;
	queue_info.queueFamilyIndex = gpu.family;
	queue_info.queueCount       = 1;
	queue_info.pQueuePriorities = &priority;
	vk::DeviceCreateInfo device_info;
	device_info.pNext                = &features;
	device_info.queueCreateInfoCount = 1;
	device_info.pQueueCreateInfos    = &queue_info;
	if (gpu.maximal_reconvergence) {
		device_info.enabledExtensionCount   = 1;
		device_info.ppEnabledExtensionNames = reconvergence_extension.data();
	}
	gpu.device                       = Checked(gpu.physical.createDevice(device_info), "device creation");
	dispatch.init(gpu.device);
	gpu.queue  = gpu.device.getQueue(gpu.family, 0);
	gpu.memory = gpu.physical.getMemoryProperties();

	vk::PhysicalDeviceVulkan13Properties properties13;
	vk::PhysicalDeviceSubgroupProperties subgroup;
	vk::PhysicalDeviceDriverProperties   driver;
	vk::PhysicalDeviceProperties2        properties;
	subgroup.pNext   = &properties13;
	driver.pNext     = &subgroup;
	properties.pNext = &driver;
	gpu.physical.getProperties2(&properties);
	if (subgroup.supportedStages & vk::ShaderStageFlagBits::eCompute) gpu.compute_subgroup = subgroup.subgroupSize;
	gpu.min_subgroup = properties13.minSubgroupSize;
	gpu.max_subgroup = properties13.maxSubgroupSize;
	gpu.max_compute_subgroups = properties13.maxComputeWorkgroupSubgroups;
	gpu.subgroup_control = features13.subgroupSizeControl == VK_TRUE &&
	                       (properties13.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute);
	gpu.name = std::string(properties.properties.deviceName.data()) + " (" + driver.driverName.data() + ", " +
	           driver.driverInfo.data() + ")";
	return gpu;
}

void CloseGpu(Gpu& gpu) {
	gpu.device.destroy();
	gpu.instance.destroy();
}

struct HostBuffer {
	vk::Buffer       buffer;
	vk::DeviceMemory memory;
	void*            mapped = nullptr;
	uint64_t         bytes  = 0;
};

HostBuffer CreateHostBuffer(const Gpu& gpu, uint64_t bytes,
                            vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer) {
	HostBuffer           result;
	vk::BufferCreateInfo info;
	result.bytes = std::max<uint64_t>((bytes + 15u) & ~uint64_t {15u}, 16u);
	info.size    = result.bytes;
	info.usage   = usage;
	result.buffer = Checked(gpu.device.createBuffer(info), "buffer creation");
	const auto needs = gpu.device.getBufferMemoryRequirements(result.buffer);
	const auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	for (uint32_t type = 0; type < gpu.memory.memoryTypeCount && !result.memory; type++) {
		if ((needs.memoryTypeBits >> type & 1u) == 0u || (gpu.memory.memoryTypes[type].propertyFlags & flags) != flags)
			continue;
		vk::MemoryAllocateFlagsInfo addressable;
		addressable.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
		vk::MemoryAllocateInfo allocate;
		allocate.allocationSize  = needs.size;
		allocate.memoryTypeIndex = type;
		if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) allocate.pNext = &addressable;
		result.memory            = Checked(gpu.device.allocateMemory(allocate), "memory allocation");
	}
	Require(static_cast<bool>(result.memory), "the device has no host-visible memory for a buffer");
	Checked(gpu.device.bindBufferMemory(result.buffer, result.memory, 0), "buffer binding");
	result.mapped = Checked(gpu.device.mapMemory(result.memory, 0, VK_WHOLE_SIZE), "buffer mapping");
	std::memset(result.mapped, 0, result.bytes);
	return result;
}

void DestroyHostBuffer(const Gpu& gpu, HostBuffer& buffer) {
	gpu.device.unmapMemory(buffer.memory);
	gpu.device.destroyBuffer(buffer.buffer);
	gpu.device.freeMemory(buffer.memory);
}

struct SampledTexture {
	vk::Image image;
	vk::DeviceMemory memory;
	vk::ImageView view;
	vk::Sampler sampler;
	HostBuffer upload;
	uint32_t layers = 1;
};

SampledTexture CreateSampledTexture(const Gpu& gpu, vk::Format format = vk::Format::eR8G8B8A8Unorm,
                                    bool cube_array = false) {
	SampledTexture texture;
	vk::ImageCreateInfo image;
	image.imageType   = vk::ImageType::e2D;
	image.format      = format;
	image.extent      = cube_array ? vk::Extent3D(2, 2, 1) : vk::Extent3D(1, 1, 1);
	image.mipLevels   = 1;
	image.arrayLayers = cube_array ? 12u : 1u;
	image.usage       = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
	texture.layers    = image.arrayLayers;
	texture.image    = Checked(gpu.device.createImage(image), "sampled image creation");
	const auto needs = gpu.device.getImageMemoryRequirements(texture.image);
	vk::MemoryAllocateInfo allocate;
	allocate.allocationSize = needs.size;
	allocate.memoryTypeIndex = std::countr_zero(needs.memoryTypeBits);
	texture.memory = Checked(gpu.device.allocateMemory(allocate), "sampled image memory");
	Checked(gpu.device.bindImageMemory(texture.image, texture.memory, 0), "sampled image binding");
	vk::ImageViewCreateInfo view;
	view.image            = texture.image;
	view.viewType         = cube_array ? vk::ImageViewType::e2DArray : vk::ImageViewType::e2D;
	view.format           = image.format;
	view.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, texture.layers};
	texture.view    = Checked(gpu.device.createImageView(view), "sampled image view");
	vk::SamplerCreateInfo sampler;
	if (cube_array) {
		sampler.magFilter = vk::Filter::eNearest;
		sampler.minFilter = vk::Filter::eNearest;
		sampler.addressModeU = vk::SamplerAddressMode::eClampToEdge;
		sampler.addressModeV = vk::SamplerAddressMode::eClampToEdge;
		sampler.addressModeW = vk::SamplerAddressMode::eClampToEdge;
		texture.upload = CreateHostBuffer(gpu, 12u * 2u * 2u * 4u, vk::BufferUsageFlagBits::eTransferSrc);
		auto* pixels = static_cast<uint8_t*>(texture.upload.mapped);
		for (uint32_t layer = 0; layer < texture.layers; ++layer) {
			for (uint32_t row = 0; row < 2u; ++row) {
				for (uint32_t column = 0; column < 2u; ++column) {
					const auto at = ((layer * 2u + row) * 2u + column) * 4u;
					pixels[at] = static_cast<uint8_t>(1u + layer * 4u + row * 2u + column);
					pixels[at + 1u] = 0u;
					pixels[at + 2u] = 0u;
					pixels[at + 3u] = 255u;
				}
			}
		}
	}
	texture.sampler = Checked(gpu.device.createSampler(sampler), "sampler creation");
	return texture;
}

void ClearSampledTexture(vk::CommandBuffer command, const SampledTexture& texture,
                         const vk::ClearColorValue& value = vk::ClearColorValue(std::array<float, 4> {1.0f, 0.0f, 0.0f, 1.0f})) {
	vk::ImageMemoryBarrier barrier;
	barrier.image               = texture.image;
	barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, texture.layers};
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.newLayout           = vk::ImageLayout::eTransferDstOptimal;
	barrier.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer,
	                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
	if (texture.upload.buffer) {
		vk::BufferImageCopy copy;
		copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, texture.layers};
		copy.imageExtent = vk::Extent3D(2u, 2u, 1u);
		command.copyBufferToImage(texture.upload.buffer, texture.image, barrier.newLayout, 1, &copy);
	} else {
		command.clearColorImage(texture.image, barrier.newLayout, &value, 1, &barrier.subresourceRange);
	}
	barrier.oldLayout     = barrier.newLayout;
	barrier.newLayout     = vk::ImageLayout::eShaderReadOnlyOptimal;
	barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
	                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
}

struct StorageTexture {
	vk::Image        image;
	vk::DeviceMemory memory;
	vk::ImageView    view;
	uint32_t         width  = 0;
	uint32_t         height = 0;
};

StorageTexture CreateStorageTexture(const Gpu& gpu, uint32_t width, uint32_t height,
                                    vk::Format format = vk::Format::eR8Uint) {
	StorageTexture texture;
	texture.width  = width;
	texture.height = height;
	vk::ImageCreateInfo image;
	image.imageType   = vk::ImageType::e2D;
	image.format      = format;
	image.extent      = vk::Extent3D(width, height, 1);
	image.mipLevels   = 1;
	image.arrayLayers = 1;
	image.usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eStorage;
	texture.image    = Checked(gpu.device.createImage(image), "storage image creation");
	const auto needs = gpu.device.getImageMemoryRequirements(texture.image);
	vk::MemoryAllocateInfo allocate;
	allocate.allocationSize  = needs.size;
	allocate.memoryTypeIndex = std::countr_zero(needs.memoryTypeBits);
	texture.memory = Checked(gpu.device.allocateMemory(allocate), "storage image memory");
	Checked(gpu.device.bindImageMemory(texture.image, texture.memory, 0), "storage image binding");
	vk::ImageViewCreateInfo view;
	view.image            = texture.image;
	view.viewType         = vk::ImageViewType::e2D;
	view.format           = image.format;
	view.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	texture.view = Checked(gpu.device.createImageView(view), "storage image view");
	return texture;
}

void ClearStorageTexture(vk::CommandBuffer command, const StorageTexture& texture) {
	vk::ImageMemoryBarrier barrier;
	barrier.image               = texture.image;
	barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.newLayout           = vk::ImageLayout::eTransferDstOptimal;
	barrier.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eTransfer,
	                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
	const vk::ClearColorValue zero {};
	command.clearColorImage(texture.image, barrier.newLayout, &zero, 1, &barrier.subresourceRange);
	barrier.oldLayout     = barrier.newLayout;
	barrier.newLayout     = vk::ImageLayout::eGeneral;
	barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
	                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
}

void ReadStorageTexture(vk::CommandBuffer command, const StorageTexture& texture, const HostBuffer& readback) {
	vk::ImageMemoryBarrier barrier;
	barrier.image               = texture.image;
	barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.oldLayout           = vk::ImageLayout::eGeneral;
	barrier.newLayout           = vk::ImageLayout::eTransferSrcOptimal;
	barrier.srcAccessMask       = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
	                        {}, 0, nullptr, 0, nullptr, 1, &barrier);
	vk::BufferImageCopy copy;
	copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	copy.imageExtent      = vk::Extent3D(texture.width, texture.height, 1);
	command.copyImageToBuffer(texture.image, vk::ImageLayout::eTransferSrcOptimal, readback.buffer, 1, &copy);
	vk::MemoryBarrier host;
	host.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	host.dstAccessMask = vk::AccessFlagBits::eHostRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1, &host, 0,
	                        nullptr, 0, nullptr);
}

void RequireValid(const std::vector<uint32_t>& spirv, const std::string& what) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	Require(tools.Validate(spirv), what + ": the program is not valid SPIR-V: " + messages);
}

std::array<uint32_t, 4> BufferDescriptor(const void* data, uint32_t records, uint32_t stride, uint32_t word3) {
	const auto address = reinterpret_cast<uintptr_t>(data);
	return {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), records,
	        word3};
}

struct SharedModule {
	std::vector<uint32_t>                             spirv;
	std::optional<Recompiler::IR::CompiledShaderInfo> info;
	Recompiler::IR::ResourceSpecialization            specialization;
	uint32_t                                          compiles = 0;
};

struct Dispatch {
	const char*                        name = nullptr;
	std::span<const uint32_t>          code;
	std::array<uint32_t, UserDataDwords> user_data {};
	uint32_t                           threads = 0;
	uint32_t                           wave_size = WaveSize;
	std::optional<uint32_t>            sampler_word;
	bool                               cube_array = false;
	std::vector<uint32_t>*             image_texels = nullptr;
	const Recompiler::Spirv::Profile*  profile = nullptr;
	bool                               fallback     = false;
	bool*                              runtime_format = nullptr;
	const std::array<uint32_t, UserDataDwords>* fallback_from = nullptr;
	bool                               class_textures = false;
	bool                               compute_bank   = false;
	uint32_t*                          bank           = nullptr;
	std::vector<std::pair<uint32_t, uint32_t>>* storage_texels = nullptr;
	bool*                              refused        = nullptr;
	bool*                              runtime_read   = nullptr;
	bool                               specialize_buffers = false;
	bool                               thread_dimensions  = false;
	bool                               indirect_threads   = false;
	uint32_t                           extent             = 0;
	std::vector<uint32_t>*             spirv              = nullptr;
	bool                               read_memory        = false;
	bool                               scalar_reads_feed  = false;
	SharedModule*                      shared             = nullptr;
	std::span<const uint32_t>          function_code;
};

struct ClassTexture {
	vk::Format          format;
	vk::ClearColorValue value;
};

ClassTexture TextureForBinding(BindingKind kind) {
	const auto    value = static_cast<uint32_t>(kind);
	ClassTexture texture {.format = vk::Format::eR32Sfloat};
	if (value >= 8u && value < 15u) {
		texture.format = vk::Format::eR32Uint;
		texture.value.setUint32({0x1234u, 0u, 0u, 1u});
	} else if (value >= 15u && value < 22u) {
		texture.format = vk::Format::eR32Sint;
		texture.value.setInt32({-7, 0, 0, 1});
	} else {
		texture.value.setFloat32({0.25f, 0.0f, 0.0f, 1.0f});
	}
	return texture;
}

std::optional<uint32_t> StoredWord(const Recompiler::IR::Program& program) {
	using namespace Recompiler::IR;
	const Inst* store = nullptr;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::StoreBufferU32 ||
			    program.memory_info.at(inst.Flags<MemoryFlags>().index).offset != 0u) continue;
			Require(store == nullptr, "correlated phi: multiple result stores");
			store = &inst;
		}
	}
	Require(store != nullptr, "correlated phi: missing result store");
	const auto value = store->Arg(4).Resolve();
	if (value.IsImmediate()) return value.U32();
	const auto* producer = value.TryInstruction();
	Require(producer && producer->GetOpcode() == ValueOpcode::Phi, "correlated phi: result must come from a constant or a Phi");
	return std::nullopt;
}

bool Run(const Gpu& gpu, const Dispatch& dispatch, std::optional<uint32_t>* stored_word = nullptr) {
	const std::string what = dispatch.name;
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = dispatch.threads;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = dispatch.wave_size;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1;
	compute.dispatch_thread_dimensions = dispatch.thread_dimensions;
	compute.dispatch_indirect_threads  = dispatch.indirect_threads;
	Recompiler::CompileOptions options;
	options.stage                 = ShaderType::Compute;
	options.wave_size             = dispatch.wave_size;
	options.user_data_base        = 0u;
	options.shader_hash           = 0x5ad0u;
	options.dump_ir               = false;
	options.user_data             = dispatch.user_data;
	options.input_info.compute    = &compute;
	if (dispatch.profile != nullptr) options.profile = dispatch.profile;
	auto        source  = Recompiler::PrepareShaderSource(dispatch.code, options);
	const auto* decoded = &source.decoded;
	if (!dispatch.function_code.empty()) {
		Require(Recompiler::LinkShaderSource(source, dispatch.function_code), what + ": the callee code does not link");
		decoded = &source.linked->decoded;
	} else if (source.HasCalls()) {
		const Recompiler::IR::SrtRuntime reader {.user_data = dispatch.user_data, .read_specialization_memory = ReadHostMemory};
		decoded = &Recompiler::RefreshShaderSource(source, reader);
	}
	auto       translated         = Recompiler::TranslateProgram(*decoded, options);
	if (stored_word) *stored_word = StoredWord(translated.program);
	const bool lane_local         = translated.program.lane_local;
	auto       plan               = Recompiler::IR::ExtractResourcePlan(translated.program);
	if (dispatch.scalar_reads_feed) {
		for (const auto& memory: plan.memory_info) {
			if (memory.kind == Recompiler::IR::ResourceKind::ScalarBuffer && memory.resource < plan.buffer_feeds_descriptors.size())
				plan.buffer_feeds_descriptors[memory.resource] = 1u;
		}
		Require(std::ranges::count(plan.buffer_feeds_descriptors, 1u) == 1, what + ": one buffer feeds a descriptor");
	}
	if (!dispatch.compute_bank) {
		for (uint32_t image = 0; image < plan.info.images.size(); ++image) {
			if (Recompiler::IR::ComputeHeapImage(plan, image) || Recompiler::IR::ComputeBankImage(plan, image))
				plan.stage = ShaderType::Pixel;
		}
	}
	const Recompiler::IR::SrtRuntime       runtime {.user_data = dispatch.user_data,
	                                                .read_specialization_memory = dispatch.read_memory ? ReadHostMemory : nullptr,
	                                                .runtime_compute_buffer_addresses = !dispatch.specialize_buffers};
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	if (dispatch.fallback_from != nullptr && plan.stage == ShaderType::Pixel) {
		Require(Recompiler::IR::MaterializeFallbackResources(plan, runtime, snapshot, specialization),
		        what + ": the program's resources were not materialized");
		if (dispatch.refused != nullptr) {
			*dispatch.refused = snapshot.graphics_image_banks.empty();
			if (*dispatch.refused) return false;
		}
	} else if (dispatch.fallback_from != nullptr) {
		const Recompiler::IR::SrtRuntime       first {.user_data = *dispatch.fallback_from,
		                                              .runtime_compute_buffer_addresses = !dispatch.specialize_buffers};
		Recompiler::IR::ResourceSnapshot       first_snapshot;
		Recompiler::IR::ResourceSnapshot       live;
		Recompiler::IR::ResourceSpecialization natural;
		Require(Recompiler::IR::MaterializeFallbackResources(plan, first, first_snapshot, specialization) &&
		            Recompiler::IR::MaterializeResources(plan, runtime, live, natural),
		        what + ": the program's resources were not materialized");
		const bool aligned = Recompiler::IR::AlignResources(plan, live, natural, specialization, &snapshot);
		if (dispatch.refused != nullptr) {
			*dispatch.refused = !aligned;
			if (!aligned) return false;
		}
		Require(aligned, what + ": the fallback variant does not serve the dispatch");
	} else {
		Require(dispatch.fallback ? Recompiler::IR::MaterializeFallbackResources(plan, runtime, snapshot, specialization)
		                          : Recompiler::IR::MaterializeResources(plan, runtime, snapshot, specialization),
		        what + ": the program's resources were not materialized");
	}
	if (dispatch.bank != nullptr) *dispatch.bank = snapshot.graphics_image_banks.empty() ? UINT32_MAX : snapshot.graphics_image_banks[0];
	if (dispatch.runtime_read != nullptr) {
		*dispatch.runtime_read = false;
		for (size_t index = 0; index < plan.info.buffers.size() && index < specialization.buffers.size(); ++index) {
			*dispatch.runtime_read = *dispatch.runtime_read ||
			                         (!plan.info.buffers[index].written &&
			                          (specialization.buffers[index].packed_stride & Recompiler::IR::RuntimeBufferFormat) != 0u);
		}
	}
	if (dispatch.runtime_format != nullptr) {
		*dispatch.runtime_format = false;
		for (size_t index = 0; index < plan.info.buffers.size() && index < specialization.buffers.size(); ++index) {
			*dispatch.runtime_format = *dispatch.runtime_format ||
			                           (plan.info.buffers[index].written &&
			                            (specialization.buffers[index].packed_stride & Recompiler::IR::RuntimeBufferFormat) != 0u);
		}
	}
	if (dispatch.sampler_word) {
		Require(snapshot.samplers.size() == 1 && snapshot.samplers.front().dwords[0] == *dispatch.sampler_word,
		        what + ": sampler dword 0 did not match the saved value");
	}
	SharedModule local;
	auto&        built = dispatch.shared != nullptr ? *dispatch.shared : local;
	if (built.info) {
		Require(specialization == built.specialization, what + ": the dispatch needs another module than the shared one");
	} else {
		auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
		RequireValid(compiled.spirv, what);
		built.info           = std::move(compiled.program).TakeCompiledInfo();
		built.spirv          = std::move(compiled.spirv);
		built.specialization = specialization;
		built.compiles++;
	}
	if (dispatch.spirv != nullptr) *dispatch.spirv = built.spirv;
	const auto& info       = *built.info;
	const auto  subgroup32 = ComputeSubgroup32(gpu, dispatch.threads);
	if (dispatch.cube_array) Require(lane_local, what + ": the shader needs a host subgroup of 32");
	if (!lane_local && subgroup32 == Subgroup32::Unavailable) {
		std::printf("%s: %s: skipped, the program needs a 32-lane compute subgroup\n", Name, dispatch.name);
		return false;
	}
	const auto& layout = info.bindings;
	Require(layout.UsesPushData() || layout.ShaderDataDwords() == 0u,
	        what + ": the shader data does not fit the push constants");
	const auto buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	std::vector<HostBuffer>      buffers(buffer_count);
	std::vector<void*>           targets(buffer_count, nullptr);
	std::vector<bool>            written(buffer_count, false);
	std::vector<uint32_t>        shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = dispatch.user_data[info.info.user_data_registers[i] - info.user_data_base];
	}
	for (uint32_t i = 0; i < info.info.buffers.size(); i++) {
		const auto& resource = info.info.buffers[i];
		const auto  index    = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		Require(index < buffer_count && !buffers[index].buffer, what + ": buffer descriptor " + std::to_string(index) +
		                                                            " is out of range or bound twice");
		ShaderBufferResource descriptor;
		std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
		auto* host        = reinterpret_cast<void*>(static_cast<uintptr_t>(descriptor.Base48()));
		const auto bytes  = descriptor.GetSize();
		buffers[index]    = CreateHostBuffer(gpu, bytes);
		targets[index]    = host;
		written[index]    = resource.written;
		std::memcpy(buffers[index].mapped, host, bytes);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(bytes);
	}
	for (uint32_t index = 0; index < buffer_count; index++) {
		Require(static_cast<bool>(buffers[index].buffer), what + ": buffer descriptor " + std::to_string(index) + " has no resource");
	}
	Require(Recompiler::IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        what + ": the snapshot has no bank word for an image");
	HostBuffer extent_buffer;
	if (layout.dispatch_thread_dword != Recompiler::IR::PushData::NoStart) {
		auto* words   = shader_data.data() + layout.dispatch_thread_dword;
		extent_buffer = CreateHostBuffer(gpu, 16u, vk::BufferUsageFlagBits::eStorageBuffer |
		                                               vk::BufferUsageFlagBits::eShaderDeviceAddress);
		const std::array<uint32_t, 4> extent {dispatch.indirect_threads ? dispatch.extent : 0u, 1u, 1u, 0u};
		std::memcpy(extent_buffer.mapped, extent.data(), sizeof(extent));
		vk::BufferDeviceAddressInfo address_info;
		address_info.buffer    = extent_buffer.buffer;
		const uint64_t address = gpu.device.getBufferAddress(address_info);
		const uint32_t direct[3] {dispatch.thread_dimensions ? dispatch.extent : 0u, dispatch.thread_dimensions ? 1u : 0u,
		                          dispatch.thread_dimensions ? 1u : 0u};
		if (dispatch.indirect_threads) Recompiler::IR::WriteDispatchExtentAddress(words, address);
		else Recompiler::IR::WriteDispatchExtent(words, direct, address);
	}
	Recompiler::IR::PushData push;
	if (layout.UsesPushData()) {
		Require(layout.push_data_start_dword + shader_data.size() <= push.dwords.size(), what + ": the push data overflows");
		std::ranges::copy(shader_data, push.dwords.begin() + layout.push_data_start_dword);
	}

	std::vector<vk::DescriptorSetLayoutBinding> set_bindings;
	if (buffer_count != 0) {
		set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::Buffers),
		                        vk::DescriptorType::eStorageBuffer, buffer_count, vk::ShaderStageFlagBits::eCompute, nullptr});
	}
	const bool fault_buffer = layout.descriptor_counts[static_cast<size_t>(BindingKind::FaultBuffer)] != 0;
	HostBuffer marks;
	if (fault_buffer) {
		marks = CreateHostBuffer(gpu, BufferCache::FAULT_BUFFER_SIZE);
		std::memset(marks.mapped, 0, marks.bytes);
		set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FaultBuffer),
		                        vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute, nullptr});
	}
	std::optional<SampledTexture> texture;
	if (dispatch.sampler_word) texture = CreateSampledTexture(gpu, vk::Format::eR8G8B8A8Unorm, dispatch.cube_array);
	std::vector<std::pair<BindingKind, SampledTexture>> class_textures;
	std::vector<std::tuple<BindingKind, StorageTexture, HostBuffer>> class_storage;
	std::vector<std::pair<BindingKind, vk::Sampler>>                class_samplers;
	std::optional<StorageTexture> storage;
	HostBuffer                    readback;
	if (dispatch.image_texels) {
		Require(snapshot.images.size() == 1u && info.info.images.size() == 1u, what + ": expected one image");
		Require(Recompiler::IR::NarrowImageAtomic(info.info.images.front()),
		        what + ": the image was not specialized as an 8-bit atomic");
		ShaderTextureResource descriptor;
		std::copy_n(snapshot.images.front().dwords.begin(), std::size(descriptor.fields), descriptor.fields);
		storage  = CreateStorageTexture(gpu, descriptor.Width5() + 1u, descriptor.Height5() + 1u, vk::Format::eR32Uint);
		readback = CreateHostBuffer(gpu, uint64_t {storage->width} * storage->height * sizeof(uint32_t),
		                            vk::BufferUsageFlagBits::eTransferDst);
	}
	for (auto mask = layout.descriptor_mask; mask != 0; mask &= mask - 1u) {
		const auto kind = static_cast<BindingKind>(std::countr_zero(mask));
		if (kind == BindingKind::Buffers || kind == BindingKind::FaultBuffer) continue;
		const bool sampler = kind == BindingKind::Samplers;
		const bool storage_kind =
		    !sampler && Recompiler::IR::ImageBindingResourceClass(kind) == Recompiler::IR::ImageResourceClass::Storage;
		if (dispatch.class_textures && sampler) {
			class_samplers.emplace_back(kind, Checked(gpu.device.createSampler(vk::SamplerCreateInfo {}), "sampler creation"));
			set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampler,
			                        layout.descriptor_counts[static_cast<size_t>(kind)], vk::ShaderStageFlagBits::eCompute, nullptr});
			continue;
		}
		if (dispatch.class_textures && storage_kind) {
			Require(layout.descriptor_counts[static_cast<size_t>(kind)] == 1u,
			        what + ": expected one storage image of binding " + std::to_string(static_cast<uint32_t>(kind)));
			const auto value  = static_cast<uint32_t>(kind);
			const auto format = value >= Recompiler::IR::FirstStorageImageBinding + 6u ? vk::Format::eR32Uint : vk::Format::eR32Sfloat;
			class_storage.emplace_back(kind, CreateStorageTexture(gpu, 1u, 1u, format),
			                           CreateHostBuffer(gpu, 4u, vk::BufferUsageFlagBits::eTransferDst));
			set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eStorageImage, 1,
			                        vk::ShaderStageFlagBits::eCompute, nullptr});
			continue;
		}
		if (dispatch.class_textures && !sampler && !storage_kind) {
			Require(layout.descriptor_counts[static_cast<size_t>(kind)] == 1u,
			        what + ": expected one image of binding " + std::to_string(static_cast<uint32_t>(kind)));
			class_textures.emplace_back(kind, CreateSampledTexture(gpu, TextureForBinding(kind).format));
			set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, kind), vk::DescriptorType::eSampledImage, 1,
			                        vk::ShaderStageFlagBits::eCompute, nullptr});
			continue;
		}
		Require(layout.descriptor_counts[static_cast<size_t>(kind)] == 1u &&
		            (storage_kind ? storage.has_value()
		                          : texture && (sampler || Recompiler::IR::ImageBindingResourceClass(kind) ==
		                                                       Recompiler::IR::ImageResourceClass::Sampled)),
		        what + ": unsupported descriptor binding " + std::to_string(static_cast<uint32_t>(kind)));
		set_bindings.push_back({Recompiler::IR::NativeBinding(ShaderType::Compute, kind),
		                        sampler        ? vk::DescriptorType::eSampler
		                        : storage_kind ? vk::DescriptorType::eStorageImage
		                                       : vk::DescriptorType::eSampledImage,
		                        1, vk::ShaderStageFlagBits::eCompute, nullptr});
	}
	if (texture) {
		for (const auto type: {vk::DescriptorType::eSampledImage, vk::DescriptorType::eSampler}) {
			Require(std::ranges::count(set_bindings, type, &vk::DescriptorSetLayoutBinding::descriptorType) == 1,
			        what + ": expected one image and one sampler binding");
		}
	}
	vk::DescriptorSetLayoutCreateInfo set_layout_info;
	set_layout_info.bindingCount = static_cast<uint32_t>(set_bindings.size());
	set_layout_info.pBindings    = set_bindings.data();
	const auto set_layout        = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "set layout creation");
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, Recompiler::IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info;
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &set_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_range;
	const auto pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "pipeline layout creation");
	vk::ShaderModuleCreateInfo module_info;
	module_info.codeSize = built.spirv.size() * sizeof(uint32_t);
	module_info.pCode    = built.spirv.data();
	const auto module    = Checked(gpu.device.createShaderModule(module_info), "module creation");
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
	vk::ComputePipelineCreateInfo                         pipeline_info;
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = module;
	pipeline_info.stage.pName  = "main";
	if (subgroup32 == Subgroup32::Required) {
		subgroup.requiredSubgroupSize = HostSubgroup;
		pipeline_info.stage.pNext     = &subgroup;
	}
	pipeline_info.layout = pipeline_layout;
	vk::Pipeline pipeline;
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline), "pipeline creation");

	std::vector<vk::DescriptorPoolSize> pool_sizes;
	for (const auto& binding: set_bindings) {
		const auto pool_size = std::ranges::find(pool_sizes, binding.descriptorType, &vk::DescriptorPoolSize::type);
		if (pool_size == pool_sizes.end()) {
			pool_sizes.push_back({binding.descriptorType, binding.descriptorCount});
		} else {
			pool_size->descriptorCount += binding.descriptorCount;
		}
	}
	if (pool_sizes.empty()) pool_sizes.push_back({vk::DescriptorType::eStorageBuffer, 1u});
	vk::DescriptorPoolCreateInfo pool_info;
	pool_info.maxSets       = 1;
	pool_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
	pool_info.pPoolSizes    = pool_sizes.data();
	const auto pool         = Checked(gpu.device.createDescriptorPool(pool_info), "descriptor pool creation");
	vk::DescriptorSetAllocateInfo set_info;
	set_info.descriptorPool     = pool;
	set_info.descriptorSetCount = 1;
	set_info.pSetLayouts        = &set_layout;
	vk::DescriptorSet set;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &set), "descriptor set allocation");
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	for (const auto& buffer: buffers) buffer_infos.push_back({buffer.buffer, 0u, VK_WHOLE_SIZE});
	if (buffer_count != 0) {
		vk::WriteDescriptorSet write;
		write.dstSet          = set;
		write.dstBinding      = set_bindings[0].binding;
		write.descriptorCount = buffer_count;
		write.descriptorType  = vk::DescriptorType::eStorageBuffer;
		write.pBufferInfo     = buffer_infos.data();
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	if (fault_buffer) {
		const vk::DescriptorBufferInfo marks_info {marks.buffer, 0u, VK_WHOLE_SIZE};
		vk::WriteDescriptorSet         write;
		write.dstSet          = set;
		write.dstBinding      = Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FaultBuffer);
		write.descriptorCount = 1;
		write.descriptorType  = vk::DescriptorType::eStorageBuffer;
		write.pBufferInfo     = &marks_info;
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	if (texture) {
		const vk::DescriptorImageInfo image {texture->sampler, texture->view, vk::ImageLayout::eShaderReadOnlyOptimal};
		for (const auto& binding: set_bindings) {
			if (binding.descriptorType == vk::DescriptorType::eStorageBuffer ||
			    binding.descriptorType == vk::DescriptorType::eStorageImage) continue;
			vk::WriteDescriptorSet write;
			write.dstSet          = set;
			write.dstBinding      = binding.binding;
			write.descriptorCount = 1;
			write.descriptorType  = binding.descriptorType;
			write.pImageInfo      = &image;
			gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
		}
	}

	for (const auto& [kind, made]: class_samplers) {
		const auto count = layout.descriptor_counts[static_cast<size_t>(kind)];
		const std::vector<vk::DescriptorImageInfo> infos(count, vk::DescriptorImageInfo {made, nullptr, {}});
		vk::WriteDescriptorSet write;
		write.dstSet          = set;
		write.dstBinding      = Recompiler::IR::NativeBinding(ShaderType::Compute, kind);
		write.descriptorCount = count;
		write.descriptorType  = vk::DescriptorType::eSampler;
		write.pImageInfo      = infos.data();
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	for (const auto& [kind, made, readback_buffer]: class_storage) {
		const vk::DescriptorImageInfo image {nullptr, made.view, vk::ImageLayout::eGeneral};
		vk::WriteDescriptorSet        write;
		write.dstSet          = set;
		write.dstBinding      = Recompiler::IR::NativeBinding(ShaderType::Compute, kind);
		write.descriptorCount = 1;
		write.descriptorType  = vk::DescriptorType::eStorageImage;
		write.pImageInfo      = &image;
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	for (const auto& [kind, made]: class_textures) {
		const vk::DescriptorImageInfo image {nullptr, made.view, vk::ImageLayout::eShaderReadOnlyOptimal};
		vk::WriteDescriptorSet        write;
		write.dstSet          = set;
		write.dstBinding      = Recompiler::IR::NativeBinding(ShaderType::Compute, kind);
		write.descriptorCount = 1;
		write.descriptorType  = vk::DescriptorType::eSampledImage;
		write.pImageInfo      = &image;
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	if (storage) {
		const vk::DescriptorImageInfo image {nullptr, storage->view, vk::ImageLayout::eGeneral};
		for (const auto& binding: set_bindings) {
			if (binding.descriptorType != vk::DescriptorType::eStorageImage) continue;
			vk::WriteDescriptorSet write;
			write.dstSet          = set;
			write.dstBinding      = binding.binding;
			write.descriptorCount = 1;
			write.descriptorType  = binding.descriptorType;
			write.pImageInfo      = &image;
			gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
		}
	}

	vk::CommandPoolCreateInfo command_pool_info;
	command_pool_info.queueFamilyIndex = gpu.family;
	const auto command_pool            = Checked(gpu.device.createCommandPool(command_pool_info), "command pool creation");
	vk::CommandBufferAllocateInfo command_info;
	command_info.commandPool        = command_pool;
	command_info.level              = vk::CommandBufferLevel::ePrimary;
	command_info.commandBufferCount = 1;
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer allocation");
	vk::CommandBufferBeginInfo begin;
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	Checked(command.begin(begin), "command buffer begin");
	if (texture) ClearSampledTexture(command, *texture);
	for (const auto& [kind, made]: class_textures) ClearSampledTexture(command, made, TextureForBinding(kind).value);
	for (const auto& [kind, made, readback_buffer]: class_storage) ClearStorageTexture(command, made);
	if (storage) ClearStorageTexture(command, *storage);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &set, 0, nullptr);
	command.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	vk::MemoryBarrier barrier;
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	if (storage) ReadStorageTexture(command, *storage, readback);
	for (const auto& [kind, made, readback_buffer]: class_storage) ReadStorageTexture(command, made, readback_buffer);
	Checked(command.end(), "command buffer end");
	vk::SubmitInfo submit;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	Checked(gpu.queue.submit(1, &submit, nullptr), "submission");
	Checked(gpu.queue.waitIdle(), "queue wait");

	for (uint32_t index = 0; index < buffer_count; index++) {
		if (written[index]) std::memcpy(targets[index], buffers[index].mapped, buffers[index].bytes);
		DestroyHostBuffer(gpu, buffers[index]);
	}
	if (fault_buffer) {
		const auto* words = static_cast<const uint32_t*>(marks.mapped);
		const auto  entry = BufferCache::HACK_MARKS_OFFSET / sizeof(uint32_t) +
		                   uint64_t {BufferCache::HackMarkEntry(info.shader_hash)} * BufferCache::HACK_MARK_DWORDS;
		Require(words[entry + BufferCache::HACK_MARK_COUNTS + static_cast<uint32_t>(HackMark::LoopGuard)] == 0u,
		        what + ": the loop guard stopped a loop that ends on its own");
		DestroyHostBuffer(gpu, marks);
	}
	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyDescriptorPool(pool);
	gpu.device.destroyPipeline(pipeline);
	gpu.device.destroyShaderModule(module);
	gpu.device.destroyPipelineLayout(pipeline_layout);
	gpu.device.destroyDescriptorSetLayout(set_layout);
	if (texture) {
		gpu.device.destroySampler(texture->sampler);
		gpu.device.destroyImageView(texture->view);
		gpu.device.destroyImage(texture->image);
		gpu.device.freeMemory(texture->memory);
		if (texture->upload.buffer) DestroyHostBuffer(gpu, texture->upload);
	}
	for (auto& [kind, made]: class_samplers) gpu.device.destroySampler(made);
	for (auto& [kind, made, readback_buffer]: class_storage) {
		uint32_t texel = 0;
		std::memcpy(&texel, readback_buffer.mapped, sizeof(texel));
		if (dispatch.storage_texels != nullptr) dispatch.storage_texels->emplace_back(static_cast<uint32_t>(kind), texel);
		DestroyHostBuffer(gpu, readback_buffer);
		gpu.device.destroyImageView(made.view);
		gpu.device.destroyImage(made.image);
		gpu.device.freeMemory(made.memory);
	}
	for (auto& [kind, made]: class_textures) {
		gpu.device.destroySampler(made.sampler);
		gpu.device.destroyImageView(made.view);
		gpu.device.destroyImage(made.image);
		gpu.device.freeMemory(made.memory);
	}
	if (extent_buffer.buffer) DestroyHostBuffer(gpu, extent_buffer);
	if (storage) {
		const auto* words = static_cast<const uint32_t*>(readback.mapped);
		dispatch.image_texels->assign(words, words + uint64_t {storage->width} * storage->height);
		DestroyHostBuffer(gpu, readback);
		gpu.device.destroyImageView(storage->view);
		gpu.device.destroyImage(storage->image);
		gpu.device.freeMemory(storage->memory);
	}
	return true;
}

std::array<uint32_t, UserDataDwords> TwoBuffers(const std::array<uint32_t, 4>& input, const std::array<uint32_t, 4>& output) {
	std::array<uint32_t, UserDataDwords> user {};
	std::ranges::copy(input, user.begin());
	std::ranges::copy(output, user.begin() + 4);
	return user;
}

constexpr uint32_t Threads = 64u;
constexpr uint32_t Inputs  = 4u;
constexpr uint32_t Results = 16u;
constexpr uint32_t StrideWord3 = 0x11016facu;

alignas(256) std::array<uint32_t, Threads * Inputs>  g_input {};
alignas(256) std::array<uint32_t, Threads * Results> g_output {};

void FillInput(uint64_t state, std::span<const std::array<uint32_t, 4>> edges, bool mask_odd) {
	g_input.fill(0u);
	for (uint32_t tid = 0; tid < Threads; ++tid) {
		auto* words = &g_input[tid * Inputs];
		for (uint32_t j = 0; j < 3u; ++j) {
			state    = state * 6364136223846793005ull + 1442695040888963407ull;
			words[j] = tid < edges.size() ? edges[tid][j] : static_cast<uint32_t>(state >> 32u);
		}
		if (mask_odd && tid >= edges.size() && (tid & 1u) != 0u) {
			words[1] &= (tid & 2u) != 0u ? 0x00ffff00u : 0xff0000ffu;
		}
	}
}

bool RunInputOutput(const Gpu& gpu, const char* name, std::span<const uint32_t> code, uint32_t threads,
                    const Recompiler::Spirv::Profile* profile = nullptr) {
	g_output.fill(0xdeadbeefu);
	Dispatch dispatch;
	dispatch.profile   = profile;
	dispatch.name      = name;
	dispatch.code      = code;
	dispatch.threads   = threads;
	dispatch.user_data = TwoBuffers(BufferDescriptor(g_input.data(), threads * Inputs, 4u, StrideWord3),
	                                BufferDescriptor(g_output.data(), threads * Results, 4u, StrideWord3));
	return Run(gpu, dispatch);
}

void CheckResult(const char* test, const char* what, uint32_t tid, const uint32_t* in, uint32_t actual, uint32_t expected) {
	Check(actual == expected, std::string(test) + ": " + what + ": thread " + std::to_string(tid) + " (" + Hex(in[0]) + ", " +
	                              Hex(in[1]) + ", " + Hex(in[2]) + ") is " + Hex(actual) + ", expected " + Hex(expected));
}

constexpr uint32_t SadLiteral = 0x8000ffffu;
alignas(256) constexpr std::array<uint32_t, 51> SadCode {
    0x34020082, 0x34060084, 0xe0302000, 0x80000401, 0xe0302004, 0x80000501, 0xe0302008, 0x80000601,
    0xbf8c3f70, 0xd55a000a, 0x041a0b04, 0xd55b000b, 0x041a0b04, 0xd55c000c, 0x041a0b04, 0xd571000d,
    0x041a0b04, 0xd55d000e, 0x041a0b04, 0xd55a000f, 0x04190104, 0xd55a0010, 0x041a0ac1, 0xd55b0011,
    0x042a0905, 0xd55c0012, 0x0419ff04, SadLiteral, 0xd5710013, 0x041a0905, 0xe0702000, 0x80010a03,
    0xe0702004, 0x80010b03, 0xe0702008, 0x80010c03, 0xe070200c, 0x80010d03, 0xe0702010, 0x80010e03,
    0xe0702014, 0x80010f03, 0xe0702018, 0x80011003, 0xe070201c, 0x80011103, 0xe0702020, 0x80011203,
    0xe0702024, 0x80011303, 0xbf810000,
};

constexpr std::array<std::array<uint32_t, 4>, 12> SadEdges {{
    {0xffffffffu, 0u, 0u, 0u}, {0u, 0xffffffffu, 0xffffffffu, 0u}, {0xff00ff00u, 0x00ff00ffu, 0xfffffc04u, 0u},
    {0x80000000u, 0x7fffffffu, 1u, 0u}, {0x7f80ff00u, 0x807f00ffu, 0xffff0000u, 0u}, {0x01020304u, 0x04030201u, 0x10u, 0u},
    {0x12345678u, 0x12345678u, 0x9abcdef0u, 0u}, {0x80808080u, 0x7f7f7f7fu, 0u, 0u}, {0x8000ffffu, 0x7fff0000u, 0xfffe0002u, 0u},
    {0x00ff0001u, 0x000000ffu, 0x7fffffffu, 0u}, {0xffffffffu, 0x00ff0000u, 0x03fcu, 0u}, {0u, 0u, 0u, 0u},
}};

uint32_t Sad(uint32_t lhs, uint32_t rhs, uint32_t field_bits, bool masked) {
	const uint32_t field_mask = (1u << field_bits) - 1u;
	uint32_t       sum        = 0u;
	for (uint32_t offset = 0; offset < 32u; offset += field_bits) {
		const uint32_t left  = (lhs >> offset) & field_mask;
		const uint32_t right = (rhs >> offset) & field_mask;
		if (masked && right == 0u) continue;
		sum += left > right ? left - right : right - left;
	}
	return sum;
}

void SumOfAbsoluteDifferences(const Gpu& gpu) {
	constexpr const char* Test = "sum of absolute differences";
	FillInput(0x9e3779b97f4a7c15ull, SadEdges, true);
	if (!RunInputOutput(gpu, Test, SadCode, Threads)) return;
	constexpr std::array<const char*, 10> Names {
	    "v_sad_u8", "v_sad_hi_u8", "v_sad_u16", "v_msad_u8", "v_sad_u32", "v_sad_u8 with a zero reference",
	    "v_sad_u8 with an inline constant", "v_sad_hi_u8 accumulating into a v_sad_u8 result", "v_sad_u16 with a literal",
	    "v_msad_u8 with swapped sources",
	};
	for (uint32_t tid = 0; tid < Threads; ++tid) {
		const auto*    in    = &g_input[tid * Inputs];
		const uint32_t a     = in[0];
		const uint32_t b     = in[1];
		const uint32_t c     = in[2];
		const uint32_t bytes = Sad(a, b, 8u, false) + c;
		const std::array<uint32_t, 10> expected {
		    bytes,
		    (Sad(a, b, 8u, false) << 16u) + c,
		    Sad(a, b, 16u, false) + c,
		    Sad(a, b, 8u, true) + c,
		    (a > b ? a - b : b - a) + c,
		    Sad(a, 0u, 8u, false) + c,
		    Sad(0xffffffffu, b, 8u, false) + c,
		    (Sad(b, a, 8u, false) << 16u) + bytes,
		    Sad(a, SadLiteral, 16u, false) + c,
		    Sad(b, a, 8u, true) + c,
		};
		for (uint32_t j = 0; j < expected.size(); ++j) {
			CheckResult(Test, Names[j], tid, in, g_output[tid * Results + j], expected[j]);
		}
	}
}

void DispatchModesShareOneModule(const Gpu& gpu) {
	constexpr const char* Test = "dispatch modes";
	struct Mode {
		const char* name;
		bool        dimensions;
		bool        indirect;
		uint32_t    extent;
	};
	constexpr std::array modes {Mode {"direct", false, false, Threads}, Mode {"thread dimensions", true, false, 37u},
	                            Mode {"indirect thread dimensions", true, true, 21u}};
	std::array<std::vector<uint32_t>, modes.size()> spirv;
	FillInput(0x9e3779b97f4a7c15ull, SadEdges, true);
	for (size_t index = 0; index < modes.size(); ++index) {
		const auto& mode = modes[index];
		g_output.fill(0xdeadbeefu);
		Dispatch dispatch;
		dispatch.name              = mode.name;
		dispatch.code              = SadCode;
		dispatch.threads           = Threads;
		dispatch.user_data         = TwoBuffers(BufferDescriptor(g_input.data(), Threads * Inputs, 4u, StrideWord3),
		                                        BufferDescriptor(g_output.data(), Threads * Results, 4u, StrideWord3));
		dispatch.thread_dimensions = mode.dimensions;
		dispatch.indirect_threads  = mode.indirect;
		dispatch.extent            = mode.extent;
		dispatch.spirv             = &spirv[index];
		if (!Run(gpu, dispatch)) return;
		for (uint32_t tid = 0; tid < Threads; ++tid) {
			const auto*    in       = &g_input[tid * Inputs];
			const uint32_t expected = tid < mode.extent ? Sad(in[0], in[1], 8u, false) + in[2] : 0xdeadbeefu;
			CheckResult(Test, mode.name, tid, in, g_output[tid * Results], expected);
		}
	}
	Check(spirv[0] == spirv[1] && spirv[0] == spirv[2], std::string(Test) + ": the three modes compile to different modules");
	uint32_t marker_constant = 0u;
	uint32_t marker_compares = 0u;
	for (size_t offset = 5u; offset < spirv[0].size();) {
		const uint32_t word  = spirv[0][offset];
		const auto     op    = static_cast<spv::Op>(word & 0xffffu);
		const uint32_t count = word >> 16u;
		Require(count > 0u && offset + count <= spirv[0].size(), std::string(Test) + ": malformed SPIR-V word stream");
		if (op == spv::OpConstant && count == 4u && spirv[0][offset + 3u] == Recompiler::IR::DispatchExtentAddressMarker) {
			marker_constant = spirv[0][offset + 2u];
		} else if (op == spv::OpIEqual && count == 5u && marker_constant != 0u &&
		           (spirv[0][offset + 3u] == marker_constant || spirv[0][offset + 4u] == marker_constant)) {
			++marker_compares;
		}
		offset += count;
	}
	Check(marker_compares == 1u,
	      std::string(Test) + ": expected 1 dispatch-extent marker compare, got " + std::to_string(marker_compares));
	std::printf("%s: one module of %zu words ran %u, %u and %u threads (%u marker compare)\n", Test, spirv[0].size(),
	            modes[0].extent, modes[1].extent, modes[2].extent, marker_compares);
}

constexpr uint32_t LerpLiteral = 0x01fe01feu;
alignas(256) constexpr std::array<uint32_t, 44> LerpCode {
    0x34020082, 0x34060084, 0xe0302000, 0x80000401, 0xe0302004, 0x80000501, 0xe0302008, 0x80000601,
    0xbf8c3f70, 0xd54d000a, 0x041a0b04, 0xd54d000b, 0x041a0905, 0xd54d000c, 0x02020b04, 0xd54d000d,
    0x03060b04, 0xd54d000e, 0x03fe0b04, LerpLiteral, 0xd54d000f, 0x041a0ac1, 0xd54d0010, 0x041a0904,
    0x7e220304, 0xd54d0011, 0x041a0b11, 0xe0702000, 0x80010a03, 0xe0702004, 0x80010b03, 0xe0702008,
    0x80010c03, 0xe070200c, 0x80010d03, 0xe0702010, 0x80010e03, 0xe0702014, 0x80010f03, 0xe0702018,
    0x80011003, 0xe070201c, 0x80011103, 0xbf810000,
};

constexpr std::array<std::array<uint32_t, 4>, 12> LerpEdges {{
    {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, {0xffffffffu, 0u, 0x01010101u, 0x80808080u},
    {0xffffffffu, 0u, 0u, 0x7f7f7f7fu}, {0u, 0u, 0xffffffffu, 0u}, {0x01010101u, 0u, 0x01010101u, 0x01010101u},
    {0x01010101u, 0u, 0xfefefefeu, 0u}, {0xff00ff00u, 0x00ff00ffu, 0x01000100u, 0x807f807fu},
    {0x80808080u, 0x7f7f7f7fu, 0x00010001u, 0x7f807f80u}, {0x000000ffu, 0x0000ff00u, 0x00010000u, 0x00007f7fu},
    {0x12345678u, 0x9abcdef0u, 0xffffffffu, 0x56789ab4u}, {0xfe01fe01u, 0x01fe01feu, 0x80808080u, 0x7f7f7f7fu},
    {0u, 0u, 0u, 0u},
}};

uint32_t Lerp(uint32_t lhs, uint32_t rhs, uint32_t rounding) {
	uint32_t result = 0u;
	for (uint32_t offset = 0; offset < 32u; offset += 8u) {
		const uint32_t sum = ((lhs >> offset) & 0xffu) + ((rhs >> offset) & 0xffu) + ((rounding >> offset) & 1u);
		result |= (sum >> 1u) << offset;
	}
	return result;
}

void ByteAverage(const Gpu& gpu) {
	constexpr const char* Test = "byte average";
	FillInput(0xd1b54a32d192ed03ull, LerpEdges, false);
	if (!RunInputOutput(gpu, Test, LerpCode, Threads)) return;
	constexpr std::array<const char*, 8> Names {
	    "v_lerp_u8", "v_lerp_u8 with swapped sources", "v_lerp_u8 truncating", "v_lerp_u8 rounding every byte",
	    "v_lerp_u8 with a literal round mode", "v_lerp_u8 with an inline constant", "v_lerp_u8 of a value with itself",
	    "v_lerp_u8 into its first source",
	};
	for (uint32_t tid = 0; tid < Threads; ++tid) {
		const auto*    in = &g_input[tid * Inputs];
		const uint32_t a  = in[0];
		const uint32_t b  = in[1];
		const uint32_t c  = in[2];
		const std::array<uint32_t, 8> expected {
		    tid < LerpEdges.size() ? LerpEdges[tid][3] : Lerp(a, b, c),
		    Lerp(a, b, c),
		    Lerp(a, b, 0u),
		    Lerp(a, b, 0xffffffffu),
		    Lerp(a, b, LerpLiteral),
		    Lerp(0xffffffffu, b, c),
		    a,
		    Lerp(a, b, c),
		};
		for (uint32_t j = 0; j < expected.size(); ++j) {
			CheckResult(Test, Names[j], tid, in, g_output[tid * Results + j], expected[j]);
		}
	}
}

constexpr uint32_t QuadThreads = 32u;
alignas(256) constexpr std::array<uint32_t, 50> QuadSadCode {
    0x34020084, 0x34060086, 0xe0381000, 0x80000401, 0xbf8c3f70, 0xd572000a, 0x041a0d04, 0xd573000c,
    0x041a0d04, 0xd575000e, 0x04120d04, 0xd5720012, 0x02020906, 0xd5750014, 0x04120b06, 0xd5730018,
    0x04120b06, 0xe0701000, 0x80010a03, 0xe0701004, 0x80010b03, 0xe0701008, 0x80010c03, 0xe070100c,
    0x80010d03, 0xe0701010, 0x80010e03, 0xe0701014, 0x80010f03, 0xe0701018, 0x80011003, 0xe070101c,
    0x80011103, 0xe0701020, 0x80011203, 0xe0701024, 0x80011303, 0xe0701028, 0x80011403, 0xe070102c,
    0x80011503, 0xe0701030, 0x80011603, 0xe0701034, 0x80011703, 0xe0701038, 0x80011803, 0xe070103c,
    0x80011903, 0xbf810000,
};

constexpr uint32_t QuadSadRows[QuadThreads][4] = {
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu},
    {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
    {0x01020304u, 0x05060708u, 0x00ff00ffu, 0xfffefffdu},
    {0xff00ff00u, 0x00ff00ffu, 0x00000000u, 0xffffffffu},
    {0x12345678u, 0x9abcdef0u, 0x00010203u, 0xffff0000u},
    {0xffffffffu, 0x00000000u, 0x00ff0000u, 0xfffffff0u},
    {0x80808080u, 0x7f7f7f7fu, 0x01000001u, 0x00010000u},
    {0xfffffff0u, 0xfffffff0u, 0xffffffffu, 0xffff0001u},
    {0xecc3f80cu, 0xc7859faeu, 0xf2d7d40fu, 0x4a37fa2du},
    {0xe47682e6u, 0xd46375dcu, 0x156393d8u, 0x045f21dau},
    {0x978f18a7u, 0x4e86c4fau, 0x6c7ab5c9u, 0x611244c0u},
    {0x87b3d90eu, 0x5bab1eecu, 0x215b8892u, 0xb9d8249eu},
    {0x3126b9c3u, 0x44732494u, 0x71cf92e3u, 0x039a7b88u},
    {0x389605feu, 0x9ec2d776u, 0x747d0a2bu, 0xe6d30f0au},
    {0x065720ceu, 0x1b1c3f27u, 0x15f54a5cu, 0xfb34ccc5u},
    {0xb5c318e9u, 0x7f8cb6d1u, 0x6bd6eed6u, 0x05032a7eu},
    {0x833bfa03u, 0xa0aeb4e5u, 0xbbf5204au, 0x6e6944d3u},
    {0x5be72f6eu, 0xc55176d5u, 0x0ebbe4d0u, 0x34a3f451u},
    {0xc8796571u, 0x090a0e01u, 0x96d0cbffu, 0x5e7db530u},
    {0xa86cf7b4u, 0x2c03a513u, 0x9ef94bdau, 0x374ebe5au},
    {0xf8821a96u, 0xbc36c297u, 0x5cdff86du, 0x90c68e93u},
    {0xc2816017u, 0xdc3260fdu, 0x5e620fe9u, 0xf7f3a683u},
    {0x9271a86fu, 0x4801920eu, 0xa918a1dcu, 0xf9810e12u},
    {0x507bef95u, 0x92af2f03u, 0x15f2cd71u, 0xd0745cc1u},
    {0x795c6ad3u, 0x2d794610u, 0xb7c93640u, 0x7bab67bcu},
    {0x97323268u, 0xca9f211eu, 0x728c2f7bu, 0xacfc4403u},
    {0xa472ea5fu, 0x29e0b1f5u, 0x2e99777fu, 0xcc8ba3e3u},
    {0x2db4cb47u, 0x8899230bu, 0x52cb26d8u, 0xac61e3a6u},
    {0xd0dd15d6u, 0x85232575u, 0x32135b34u, 0x951179a0u},
    {0x1d42d810u, 0x15136429u, 0x193e1ff7u, 0x6d17abfbu}
};

constexpr uint32_t QuadSadExpected[QuadThreads][16] = {
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x03fc03fcu, 0x03fc03fcu, 0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u, 0x03fc03fcu, 0x03fc03fcu, 0x000003fbu, 0x000003fbu, 0x000003fcu, 0x000003fcu, 0x03fb03fbu, 0x03fb03fbu},
    {0x03fb03fbu, 0x03fb03fbu, 0x03fb03fbu, 0x03fb03fbu, 0x000003fcu, 0x000003fcu, 0x000003fbu, 0x000003fbu, 0x03fc03fcu, 0x03fc03fcu, 0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
    {0x030302fbu, 0x020201f9u, 0x02f902f7u, 0x01f401f1u, 0x010204fcu, 0x05060902u, 0x00ff02f3u, 0xffff01f3u, 0x01fe01fcu, 0x02f802f7u, 0x01020500u, 0x05060906u, 0x00ff03eeu, 0xffff02edu, 0x03000500u, 0x07f609f7u},
    {0x02fd01feu, 0x02fc01fdu, 0x00000000u, 0xffffffffu, 0xff00ff00u, 0x00ff00ffu, 0x00000000u, 0xffffffffu, 0x00ff01feu, 0x00ff01feu, 0xff0100feu, 0x00ff02fdu, 0x000000ffu, 0x000000feu, 0x00fe00feu, 0x01fe01feu},
    {0x01870311u, 0x0295020eu, 0x009702ffu, 0x01d90130u, 0x12345774u, 0x9abcdf86u, 0x00010333u, 0xffff01dau, 0x0111010eu, 0x01ef0113u, 0x12345996u, 0x9abce211u, 0x00010526u, 0xffff02efu, 0x15555996u, 0x9dabe213u},
    {0x02fd02fdu, 0x01fd02edu, 0x00ff0000u, 0x00fe00efu, 0xffffffffu, 0x00000000u, 0x00ff00ffu, 0x000000efu, 0x020d02fdu, 0x010e010eu, 0xffffffffu, 0x00000000u, 0x00ff0000u, 0xfffffff0u, 0xffffffffu, 0x00000000u},
    {0x02fd01ffu, 0x01fc01fcu, 0x01fd00ffu, 0x00fe00fdu, 0x8080817eu, 0x7f7f807cu, 0x010000feu, 0x000100fdu, 0x01ff01feu, 0x01fe01ffu, 0x8080827au, 0x7f7f817au, 0x010001fcu, 0x000101fau, 0x827b827au, 0x8179817au},
    {0x000e000eu, 0x000e0010u, 0x000e000eu, 0x000e0010u, 0xffffffffu, 0xffffffffu, 0x0000000eu, 0xffff0010u, 0x010d000fu, 0x020c020cu, 0xffffffffu, 0x000000fdu, 0x0000020bu, 0xffff020du, 0x010cffffu, 0x020b01fcu},
    {0xf42ad450u, 0x4bdffb75u, 0xf42ad450u, 0x4bdffb75u, 0xecc3f84du, 0xc785a101u, 0xf2d7d557u, 0x4a37fbd5u, 0x01d70041u, 0x029d0175u, 0xecc3f95du, 0xc785a113u, 0xf2d7d516u, 0x4a37fbe8u, 0xee28f95du, 0xc940a0b5u},
    {0x171e94d9u, 0x05142366u, 0x171e94d9u, 0x05142366u, 0xe47683e7u, 0xd4637797u, 0x15639564u, 0x045f228fu, 0x00dd0101u, 0x02030217u, 0xe47683c7u, 0xd463768bu, 0x156395dbu, 0x045f23bdu, 0xe52583c7u, 0xd64677dfu},
    {0x6dfcb6c8u, 0x61ed45f0u, 0x6dfcb6c8u, 0x61ed45f0u, 0x978f19a6u, 0x4e86c67cu, 0x6c7ab6f9u, 0x6112459bu, 0x00bc00ffu, 0x01b30105u, 0x978f1911u, 0x4e86c615u, 0x6c7ab6e5u, 0x611245d0u, 0x98aa1911u, 0x4f96c616u},
    {0x22c48a25u, 0xbb0e2554u, 0x22c48a25u, 0xbb0e2554u, 0x87b3daa1u, 0x5bab2055u, 0x215b8948u, 0xb9d825d4u, 0x01a10193u, 0x012e017du, 0x87b3da5cu, 0x5bab205au, 0x215b896au, 0xb9d826edu, 0x8921da5cu, 0x5dfa1fc4u},
    {0x73269413u, 0x04fb7d2eu, 0x73269413u, 0x04fb7d2eu, 0x3126baf3u, 0x447325ebu, 0x71cf9489u, 0x039a7ce9u, 0x00e90130u, 0x01410100u, 0x3126bb09u, 0x44732587u, 0x71cf93b7u, 0x039a7c6du, 0x3219bb09u, 0x45582568u},
    {0x75760b58u, 0xe7f4100du, 0x75760b58u, 0xe7f4100du, 0x3896072bu, 0x9ec2d86fu, 0x747d0b2eu, 0xe6d3102bu, 0x01bc012du, 0x01b101a5u, 0x38960785u, 0x9ec2d91eu, 0x747d0bdcu, 0xe6d310c1u, 0x3a3e0785u, 0xa079d927u},
    {0x173f4ba5u, 0xfc6ace06u, 0x173f4ba5u, 0xfc6ace06u, 0x06572217u, 0x1b1c4071u, 0x15f54b9du, 0xfb34cdfbu, 0x025a0149u, 0x02010166u, 0x065721edu, 0x1b1c40b1u, 0x15f54caeu, 0xfb34ce26u, 0x07e121edu, 0x1c7d4179u},
    {0x6d46f01cu, 0x05822b1au, 0x6d46f01cu, 0x05822b1au, 0xb5c31a2fu, 0x7f8cb841u, 0x6bd6ef72u, 0x05032afdu, 0x01520146u, 0x022f0136u, 0xb5c31984u, 0x7f8cb730u, 0x6bd6ef89u, 0x05032bfau, 0xb6221984u, 0x8108b784u},
    {0xbd5c225du, 0x6fb5455cu, 0xbd5c225du, 0x6fb5455cu, 0x833bfc16u, 0xa0aeb64cu, 0xbbf520d3u, 0x6e69461fu, 0x00f20213u, 0x01020208u, 0x833bfb94u, 0xa0aeb62bu, 0xbbf520e2u, 0x6e6945bdu, 0x8481fb94u, 0xa198b57du},
    {0x1086e660u, 0x35aff573u, 0x1086e660u, 0x35aff573u, 0x5be730feu, 0xc55178a0u, 0x0ebbe5f2u, 0x34a3f55du, 0x01e50190u, 0x00d7019du, 0x5be73102u, 0xc55177e0u, 0x0ebbe581u, 0x34a3f602u, 0x5cf23102u, 0xc7027786u},
    {0x9859cd7cu, 0x60ccb710u, 0x9859cd7cu, 0x60ccb710u, 0xc87966eeu, 0x090a0f8au, 0x96d0cddfu, 0x5e7db77fu, 0x017a017du, 0x00e100ecu, 0xc879687fu, 0x090a1040u, 0x96d0ce28u, 0x5e7db706u, 0xcab8687fu, 0x0ae0102au},
    {0xa0134d43u, 0x38a7c012u, 0xa0134d43u, 0x38a7c012u, 0xa86cf91du, 0x2c03a62du, 0x9ef94d92u, 0x374ebfb3u, 0x00eb0169u, 0x015f00c6u, 0xa86cfa3du, 0x2c03a668u, 0x9ef94db0u, 0x374ec00du, 0xa9c1fa3du, 0x2db6a6e9u},
    {0x5dfcfa6du, 0x91f58f56u, 0x5dfcfa6du, 0x91f58f56u, 0xf8821c96u, 0xbc36c3b4u, 0x5cdff930u, 0x90c68fc2u, 0x01b20200u, 0x00f10106u, 0xf8821bffu, 0xbc36c364u, 0x5cdff9a6u, 0x90c68f5fu, 0xf94f1bffu, 0xbd02c3d0u},
    {0x605c118fu, 0xf936a83bu, 0x605c118fu, 0xf936a83bu, 0xc28161bdu, 0xdc3262f7u, 0x5e6211a1u, 0xf7f3a7c6u, 0x006c01a6u, 0x00c0006bu, 0xc281612au, 0xdc326272u, 0x5e62110du, 0xf7f3a7d0u, 0xc3f6612au, 0xdd7f6221u},
    {0xaa91a2c0u, 0xfb800eadu, 0xaa91a2c0u, 0xfb800eadu, 0x9271a953u, 0x48019387u, 0xa918a277u, 0xf9811011u, 0x017a00e4u, 0x0144013bu, 0x9271a9c4u, 0x480193f9u, 0xa918a248u, 0xf9810f73u, 0x945ca9c4u, 0x4962927au},
    {0x1776ce69u, 0xd2bc5e51u, 0x1776ce69u, 0xd2bc5e51u, 0x507bf08du, 0x92af3087u, 0x15f2cf01u, 0xd0745f09u, 0x011200f8u, 0x00f10189u, 0x507bf161u, 0x92af3159u, 0x15f2cec2u, 0xd0745dd6u, 0x52d1f161u, 0x93c43054u},
    {0xb91037b2u, 0x7ccb6945u, 0xb91037b2u, 0x7ccb6945u, 0x795c6c45u, 0x2d794757u, 0xb7c937c9u, 0x7bab68dcu, 0x019a0172u, 0x00ab00c9u, 0x795c6bedu, 0x2d794786u, 0xb7c937e7u, 0x7bab6969u, 0x7ad26bedu, 0x2f2647b7u},
    {0x73373010u, 0xadc14573u, 0x73373010u, 0xadc14573u, 0x973232fdu, 0xca9f21c9u, 0x728c30ebu, 0xacfc44c8u, 0x01670095u, 0x00b000e6u, 0x9732333eu, 0xca9f228eu, 0x728c315cu, 0xacfc4502u, 0x98a2333eu, 0xcb9e22ffu},
    {0x2fdb78afu, 0xcdf8a4fcu, 0x2fdb78afu, 0xcdf8a4fcu, 0xa472eb8fu, 0x29e0b337u, 0x2e997898u, 0xcc8ba550u, 0x00ec0130u, 0x00820168u, 0xa472eb5bu, 0x29e0b3f7u, 0x2e9978dbu, 0xcc8ba57bu, 0xa674eb5bu, 0x2b78b351u},
    {0x544b284au, 0xae16e4c0u, 0x544b284au, 0xae16e4c0u, 0x2db4ccb9u, 0x8899248bu, 0x52cb27f2u, 0xac61e55bu, 0x00fc0172u, 0x009301c1u, 0x2db4cc7fu, 0x88992433u, 0x52cb282fu, 0xac61e4e1u, 0x2edccc7fu, 0x89d42462u},
    {0x33b45d84u, 0x95e87b2du, 0x33b45d84u, 0x95e87b2du, 0xd0dd1826u, 0x85232716u, 0x32135cc1u, 0x95117a77u, 0x01580250u, 0x02520174u, 0xd0dd16b0u, 0x852325cbu, 0x32135c2cu, 0x95117b28u, 0xd13316b0u, 0x86ab266du},
    {0x19b1219fu, 0x6e27ad12u, 0x19b1219fu, 0x6e27ad12u, 0x1d42d9b8u, 0x1513649cu, 0x193e210eu, 0x6d17ad0bu, 0x01b001a8u, 0x009b0234u, 0x1d42d952u, 0x15136545u, 0x193e21d5u, 0x6d17ad3cu, 0x1e5ed952u, 0x16546607u}
};

using TableRows     = uint32_t[QuadThreads][4];
using TableExpected = uint32_t[QuadThreads][16];
using TableNames    = std::array<const char*, 16>;

void RunTable(const Gpu& gpu, const char* test, std::span<const uint32_t> code, const TableRows& rows,
              const TableExpected& expected, const TableNames& names) {
	g_input.fill(0u);
	for (uint32_t tid = 0; tid < QuadThreads; ++tid) std::ranges::copy(rows[tid], &g_input[tid * Inputs]);
	g_output.fill(0xdeadbeefu);
	Dispatch dispatch;
	dispatch.name      = test;
	dispatch.code      = code;
	dispatch.threads   = QuadThreads;
	dispatch.user_data = TwoBuffers(BufferDescriptor(g_input.data(), QuadThreads * Inputs * 4u, 0u, 0x31016facu),
	                                BufferDescriptor(g_output.data(), QuadThreads * Results * 4u, 0u, 0x31016facu));
	if (!Run(gpu, dispatch)) return;
	for (uint32_t tid = 0; tid < QuadThreads; ++tid) {
		const auto* in = &g_input[tid * Inputs];
		for (uint32_t j = 0; j < names.size(); ++j) {
			if (names[j] == nullptr) continue;
			CheckResult(test, names[j], tid, in, g_output[tid * Results + j], expected[tid][j]);
		}
	}
}

void QuadSumOfAbsoluteDifferences(const Gpu& gpu) {
	RunTable(gpu, "quad sum of absolute differences", QuadSadCode, QuadSadRows, QuadSadExpected,
	         {"v_qsad_pk_u16_u8 low", "v_qsad_pk_u16_u8 high", "v_mqsad_pk_u16_u8 low", "v_mqsad_pk_u16_u8 high",
	          "v_mqsad_u32_u8 0", "v_mqsad_u32_u8 1", "v_mqsad_u32_u8 2", "v_mqsad_u32_u8 3",
	          "v_qsad_pk_u16_u8 with a constant low", "v_qsad_pk_u16_u8 with a constant high", "v_mqsad_u32_u8 b0",
	          "v_mqsad_u32_u8 b1", "v_mqsad_u32_u8 b2", "v_mqsad_u32_u8 b3", "v_mqsad_pk_u16_u8 b low",
	          "v_mqsad_pk_u16_u8 b high"});
}


alignas(256) constexpr std::array<uint32_t, 30> SadClampCode {
    0x34020084, 0x34060086, 0xe0381000, 0x80000401, 0xbf8c3f70, 0xd572800a, 0x041a0d04, 0xd573800c,
    0x041a0d04, 0xd575800e, 0x04120d04, 0xd55a8012, 0x041a0b04, 0xd55b8013, 0x041a0b04, 0xd55c8014,
    0x041a0b04, 0xd55d8015, 0x041a0b04, 0xd5718016, 0x041a0b04, 0xe0781000, 0x80010a03, 0xe0781010,
    0x80010e03, 0xe0781020, 0x80011203, 0xe0781030, 0x80011603, 0xbf810000,
};

constexpr uint32_t SadClampRows[QuadThreads][4] = {
    {0x00000000u, 0x00000000u, 0x00000001u, 0x0000ffffu},
    {0x00000000u, 0x00007fffu, 0xffffffffu, 0x0000fff0u},
    {0x01010101u, 0x01010101u, 0xffffffffu, 0xff00ff00u},
    {0x00000001u, 0xff00ff00u, 0x80000000u, 0x7fffffffu},
    {0x00000000u, 0x00000000u, 0x506377feu, 0x09418c53u},
    {0x00000000u, 0x00000000u, 0xad078efau, 0x00000002u},
    {0x00000000u, 0x00000001u, 0x00000002u, 0x293b6032u},
    {0x00000000u, 0x00000001u, 0x0000fff0u, 0x00ff00ffu},
    {0x00000000u, 0x00000001u, 0x00ff00ffu, 0xdbd16e44u},
    {0x00000000u, 0x00000001u, 0x671b91d7u, 0xb1836b5au},
    {0x00000000u, 0x00000001u, 0xb51b0523u, 0x54b074b8u},
    {0x00000000u, 0x00000001u, 0xff0ec345u, 0x00007fffu},
    {0x00000000u, 0x00000002u, 0x00000000u, 0xfefefefeu},
    {0x00000000u, 0x0000007fu, 0x00000002u, 0xcee69ed0u},
    {0x00000000u, 0x0000007fu, 0x12345678u, 0x40778188u},
    {0x00000000u, 0x0000007fu, 0x1bf35776u, 0x12345678u},
    {0x00000000u, 0x0000007fu, 0x29c0ba3bu, 0x48e98a0au},
    {0x00000000u, 0x0000007fu, 0x9d299c7bu, 0x39cdd549u},
    {0x00000000u, 0x0000007fu, 0x9ff9949eu, 0x00ffffffu},
    {0x00000000u, 0x00000080u, 0x000000ffu, 0x12345678u},
    {0x00000000u, 0x00000080u, 0x00008000u, 0x80000001u},
    {0x00000000u, 0x00000080u, 0x0000fff0u, 0xae15989du},
    {0x00000000u, 0x00000080u, 0x0000ffffu, 0x00000080u},
    {0x00000000u, 0x00000080u, 0x80000001u, 0x0000007fu},
    {0x00000000u, 0x00000080u, 0xaf4a9e38u, 0xd42344f4u},
    {0x00000000u, 0x00000080u, 0xea4d8c45u, 0x00625618u},
    {0x00000000u, 0x00000080u, 0xfd4fb563u, 0xff00ff00u},
    {0x00000000u, 0x000000ffu, 0x00000001u, 0x310733d9u},
    {0x00000000u, 0x000000ffu, 0x2f3bacc0u, 0xffff0000u},
    {0x00000000u, 0x000000ffu, 0x85f55b11u, 0xffff0000u},
    {0x00000000u, 0x000000ffu, 0xff00ff00u, 0x9fc408e0u},
    {0x00000000u, 0x000000ffu, 0xffff0000u, 0xffff0000u},
};

constexpr uint32_t SadClampExpected[QuadThreads][16] = {
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x800001ffu, 0x81ff0000u, 0x8001fdffu, 0xffffffffu, 0x800001feu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x506377feu, 0x506377feu, 0x506377feu, 0x506377feu, 0x506377feu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xad078efau, 0xad078efau, 0xad078efau, 0xad078efau, 0xad078efau, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000003u, 0x00010002u, 0x00000003u, 0x00000003u, 0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x0000fff1u, 0x0001fff0u, 0x0000fff1u, 0x0000fff1u, 0x0000fff1u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00ff0100u, 0x010000ffu, 0x00ff0100u, 0x00ff0100u, 0x00ff0100u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x671b91d8u, 0x671c91d7u, 0x671b91d8u, 0x671b91d8u, 0x671b91d8u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xb51b0524u, 0xb51c0523u, 0xb51b0524u, 0xb51b0524u, 0xb51b0524u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xff0ec346u, 0xff0fc345u, 0xff0ec346u, 0xff0ec346u, 0xff0ec346u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000002u, 0x00020000u, 0x00000002u, 0x00000002u, 0x00000002u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000081u, 0x007f0002u, 0x00000081u, 0x00000081u, 0x00000081u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x123456f7u, 0x12b35678u, 0x123456f7u, 0x123456f7u, 0x123456f7u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x1bf357f5u, 0x1c725776u, 0x1bf357f5u, 0x1bf357f5u, 0x1bf357f5u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x29c0babau, 0x2a3fba3bu, 0x29c0babau, 0x29c0babau, 0x29c0babau, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x9d299cfau, 0x9da89c7bu, 0x9d299cfau, 0x9d299cfau, 0x9d299cfau, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x9ff9951du, 0xa078949eu, 0x9ff9951du, 0x9ff9951du, 0x9ff9951du, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x0000017fu, 0x008000ffu, 0x0000017fu, 0x0000017fu, 0x0000017fu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00008080u, 0x00808000u, 0x00008080u, 0x00008080u, 0x00008080u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00010070u, 0x0080fff0u, 0x00010070u, 0x00010070u, 0x00010070u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x0001007fu, 0x0080ffffu, 0x0001007fu, 0x0001007fu, 0x0001007fu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x80000081u, 0x80800001u, 0x80000081u, 0x80000081u, 0x80000081u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xaf4a9eb8u, 0xafca9e38u, 0xaf4a9eb8u, 0xaf4a9eb8u, 0xaf4a9eb8u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xea4d8cc5u, 0xeacd8c45u, 0xea4d8cc5u, 0xea4d8cc5u, 0xea4d8cc5u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xfd4fb5e3u, 0xfdcfb563u, 0xfd4fb5e3u, 0xfd4fb5e3u, 0xfd4fb5e3u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000100u, 0x00ff0001u, 0x00000100u, 0x00000100u, 0x00000100u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x2f3badbfu, 0x303aacc0u, 0x2f3badbfu, 0x2f3badbfu, 0x2f3badbfu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x85f55c10u, 0x86f45b11u, 0x85f55c10u, 0x85f55c10u, 0x85f55c10u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xff00ffffu, 0xffffff00u, 0xff00ffffu, 0xff00ffffu, 0xff00ffffu, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0xffff00ffu, 0xffffffffu, 0xffff00ffu, 0xffff00ffu, 0xffff00ffu, 0x00000000u, 0x00000000u, 0x00000000u},
};

constexpr uint32_t QuadSadClampRows[QuadThreads][4] = {
    {0x00000000u, 0x00000000u, 0x00800000u, 0x0000ffffu},
    {0x0000007fu, 0xe3718038u, 0xfffffffeu, 0xfd7c84feu},
    {0x0000007fu, 0xfffffffeu, 0x0000007fu, 0xfffffffeu},
    {0xfffffffeu, 0x00000002u, 0xb93201bfu, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x3ff51543u, 0x8ca197b1u},
    {0x00000000u, 0x00000001u, 0x007fffffu, 0x29813b74u},
    {0x00000000u, 0x00000001u, 0x00ff00ffu, 0x00007fffu},
    {0x00000000u, 0x00000001u, 0x01010101u, 0xa48d7f36u},
    {0x00000000u, 0x00000001u, 0x1ef5acc3u, 0x5d780492u},
    {0x00000000u, 0x00000001u, 0x41f8bfb7u, 0x3f57a9d3u},
    {0x00000000u, 0x00000001u, 0xfefefefeu, 0x0000007fu},
    {0x00000000u, 0x00000002u, 0x00ffffffu, 0x80000000u},
    {0x00000000u, 0x00000002u, 0x7351a059u, 0x00007fffu},
    {0x00000000u, 0x00000002u, 0xcb50b50fu, 0x7fffffffu},
    {0x00000000u, 0x0000007fu, 0x0000ffffu, 0x01010101u},
    {0x00000000u, 0x0000007fu, 0x0ac13011u, 0xffff0000u},
    {0x00000000u, 0x0000007fu, 0x4b88f735u, 0x000000ffu},
    {0x00000000u, 0x0000007fu, 0xffffffffu, 0x0000fff0u},
    {0x00000000u, 0x00000080u, 0x00000000u, 0x00ffffffu},
    {0x00000000u, 0x00000080u, 0xffffffffu, 0xde945808u},
    {0x00000000u, 0x000000ffu, 0x000000ffu, 0x00000080u},
    {0x00000000u, 0x000000ffu, 0x7fffffffu, 0xca9c52c9u},
    {0x00000000u, 0x000000ffu, 0x80000001u, 0x0000007fu},
    {0x00000000u, 0x000000ffu, 0xffff0000u, 0x00007fffu},
    {0x00000000u, 0x000000ffu, 0xffffffffu, 0xffffffffu},
    {0x00000000u, 0x00007fffu, 0x01010101u, 0xcff6ab04u},
    {0x00000000u, 0x00007fffu, 0x44e9da39u, 0x63548e6fu},
    {0x00000000u, 0x00007fffu, 0x4944fa2au, 0xf5524d50u},
    {0x00000000u, 0x00007fffu, 0xa1dfdb1eu, 0xa9e05a10u},
    {0x00000000u, 0x00007fffu, 0xffff0000u, 0x01010101u},
    {0x00000000u, 0x00007fffu, 0xffffffffu, 0x0000007fu},
    {0x00000000u, 0x0000fff0u, 0x00000080u, 0x01010101u},
};

constexpr uint32_t QuadSadClampExpected[QuadThreads][16] = {
    {0x01000080u, 0x0080ffffu, 0x01000080u, 0x0080ffffu, 0x00000080u, 0x00000080u, 0x00800080u, 0x0001007fu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0xffff8841u, 0xffffffffu, 0xffff8841u, 0x000003fbu, 0xe37183fbu, 0xffffffffu, 0xfd7c87d0u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x017d007fu, 0xffffffffu, 0x007f007fu, 0xffffffffu, 0x0000007fu, 0xffffffffu, 0x000000feu, 0xffffffffu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xbbf4040fu, 0x012c0227u, 0xbbf4040fu, 0x012c0227u, 0xffffffffu, 0x000002c4u, 0xb93203e6u, 0x0000012cu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x418116cfu, 0x8e2d993du, 0x418116cfu, 0x8e2d993du, 0x0000018cu, 0x0000018cu, 0x3ff516cfu, 0x8ca1993du, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x02fdffffu, 0x2bfd3df0u, 0x02fcffffu, 0x2bfd3df0u, 0x0000027du, 0x0000027eu, 0x0080027bu, 0x29813df0u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x02fe02fdu, 0x01ff81fcu, 0x02fd02fdu, 0x01fe81fcu, 0x000001feu, 0x000001ffu, 0x00ff02fcu, 0x000081fdu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x01040105u, 0xa4907f39u, 0x01040105u, 0xa4907f39u, 0x00000004u, 0x00000004u, 0x01010104u, 0xa48d7f39u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x2176af45u, 0x5ff90713u, 0x2176af45u, 0x5ff90713u, 0x00000282u, 0x00000282u, 0x1ef5af44u, 0x5d780713u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x44a6c266u, 0x4205ac81u, 0x44a6c266u, 0x4205ac81u, 0x000002afu, 0x000002afu, 0x41f8c265u, 0x3f57ac81u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0x03f70476u, 0xffffffffu, 0x03f70476u, 0x000003f8u, 0x000003f8u, 0xfeff02f5u, 0x00000476u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x03feffffu, 0x82fb02fbu, 0x03fcffffu, 0x82fb02fbu, 0x000002fdu, 0x000002ffu, 0x010002fau, 0x800002fbu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x750ca216u, 0x01bb81bau, 0x750ca216u, 0x01bb81bau, 0x000001bdu, 0x000001bdu, 0x7351a214u, 0x000081bau, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xcd2db6eeu, 0x81dcffffu, 0xcd2db6eeu, 0x81dcffffu, 0x000001dfu, 0x000001dfu, 0xcb50b6ecu, 0x800001dcu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x027dffffu, 0x0280037eu, 0x01feffffu, 0x028002ffu, 0x000001feu, 0x0000027du, 0x000101fdu, 0x01010280u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x0c38311du, 0xffff008du, 0x0c38311du, 0xffff008du, 0x0000010cu, 0x000001f6u, 0x0ac1309eu, 0xffff012bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x4d70f934u, 0x0180027fu, 0x4d70f934u, 0x0180027fu, 0x000001ffu, 0x00000267u, 0x4b88f8b5u, 0x0000027fu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0x037dffffu, 0xffffffffu, 0x037dffffu, 0x000003fcu, 0x000003fcu, 0xffffffffu, 0x0001036du, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00800000u, 0x017fffffu, 0x00000000u, 0x00ffffffu, 0x00000000u, 0x00000080u, 0x00000000u, 0x00ffffffu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0xe2105b84u, 0xffffffffu, 0xe2105b84u, 0x000003fcu, 0x000003fcu, 0xffffffffu, 0xde945b84u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x01fe01feu, 0x01fe027eu, 0x00ff01feu, 0x00ff017fu, 0x000000ffu, 0x000001feu, 0x000001feu, 0x0000017fu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x837cffffu, 0xcd195546u, 0x837cffffu, 0xcd195546u, 0x0000037cu, 0x0000047cu, 0x8000027cu, 0xca9c5546u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x80800082u, 0x018001ffu, 0x80800082u, 0x00810100u, 0x00000081u, 0x0000017fu, 0x80000082u, 0x00000100u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffff01feu, 0x02fd80feu, 0xffff01feu, 0x01fe80feu, 0x000001feu, 0x000001feu, 0xffff00ffu, 0x000081fdu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x000003fcu, 0x000003fcu, 0xffffffffu, 0xffffffffu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x02020105u, 0xd174ac82u, 0x02020105u, 0xd174ac82u, 0x00000004u, 0x00008100u, 0x0101027fu, 0xcff6ac82u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x47a0dc79u, 0x64608fd3u, 0x47a0dc79u, 0x64608fd3u, 0x00000240u, 0x000082b6u, 0x44e9db9du, 0x63548f7bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x4b62fbdbu, 0xf6054f65u, 0x4b62fbdbu, 0xf6054f65u, 0x000001b1u, 0x0000821du, 0x4944fc3fu, 0xf5524e03u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xa415dd97u, 0xab235b4bu, 0xa415dd97u, 0xab235b4bu, 0x00000279u, 0x00008235u, 0xa1dfdc59u, 0xa9e05b53u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffff01feu, 0x037f0181u, 0xffff01feu, 0x02800181u, 0x000001feu, 0x000080feu, 0xffff0080u, 0x01010280u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0xffffffffu, 0x027e02fdu, 0xffffffffu, 0x027e02fdu, 0x000003fcu, 0x000082fcu, 0xffffffffu, 0x000002fdu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x01700100u, 0x03700370u, 0x00800100u, 0x01810181u, 0x00000080u, 0x00010070u, 0x00000100u, 0x01010181u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
};

void SumOfAbsoluteDifferencesClamp(const Gpu& gpu) {
	RunTable(gpu, "clamped sum of absolute differences", SadClampCode, SadClampRows, SadClampExpected,
	         {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "v_sad_u8", "v_sad_hi_u8", "v_sad_u16", "v_sad_u32", "v_msad_u8", nullptr, nullptr, nullptr});
	RunTable(gpu, "clamped quad sum of absolute differences", SadClampCode, QuadSadClampRows, QuadSadClampExpected,
	         {"v_qsad_pk_u16_u8 low", "v_qsad_pk_u16_u8 high", "v_mqsad_pk_u16_u8 low", "v_mqsad_pk_u16_u8 high", "v_mqsad_u32_u8 0", "v_mqsad_u32_u8 1", "v_mqsad_u32_u8 2", "v_mqsad_u32_u8 3", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr});
}

alignas(256) constexpr std::array<uint32_t, 15> ProductRoundingCode {
    0x34020084, 0x34060086, 0xe0381000, 0x80000401, 0xbf8c3f70, 0x10100b04, 0x08140d08, 0x10120b07,
    0xd503000b, 0x20020d09, 0xe0701000, 0x80010a03, 0xe0701004, 0x80010b03, 0xbf810000,
};

struct ProductRoundingTable {
	uint32_t rows[QuadThreads][4]      = {};
	uint32_t expected[QuadThreads][16] = {};
};

constexpr ProductRoundingTable MakeProductRoundingTable() {
	constexpr uint32_t Edges[4][6] = {
	    {0x3f800001u, 0x3f7ffffeu, 0x3f800000u, 0x3f800001u, 0x00000000u, 0x00000000u},
	    {0x3f800001u, 0x3f800002u, 0x3f800000u, 0x3f800001u, 0x34c00000u, 0xb4c00000u},
	    {0x40000000u, 0x40400000u, 0x40c00000u, 0x40000000u, 0x00000000u, 0x00000000u},
	    {0x3fc00000u, 0x40000000u, 0x3f800000u, 0x3fc00000u, 0x40000000u, 0xc0000000u},
	};
	ProductRoundingTable table;
	for (uint32_t tid = 0; tid < QuadThreads; ++tid) {
		const auto& edge = Edges[tid % 4u];
		for (uint32_t j = 0; j < 4u; ++j) table.rows[tid][j] = edge[j];
		table.expected[tid][0] = edge[4];
		table.expected[tid][1] = edge[5];
	}
	return table;
}

constexpr ProductRoundingTable ProductRounding = MakeProductRoundingTable();

void MultiplyThenAddRoundsProduct(const Gpu& gpu) {
	RunTable(gpu, "f32 multiply then add", ProductRoundingCode, ProductRounding.rows, ProductRounding.expected,
	         {"v_mul_f32 then v_sub_f32", "v_mul_f32 then v_add_f32 of the negated product", nullptr, nullptr, nullptr,
	          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr});
}

alignas(256) constexpr std::array<uint32_t, 38> InlineF16Code {
    0x34020082u, 0x34060084u, 0xe0302000u, 0x80000401u, 0xe0302004u, 0x80000501u, 0xbf8c3f70u,
    0x641408f2u, 0x6a1608f5u, 0x64180af8u, 0x7e1a16f0u, 0x7e1c16f8u, 0x7e1e16f3u,
    0x7e2016f1u, 0x7e2216f4u, 0x7e2416f6u, 0x7e2616f7u,
    0xe0702000u, 0x80010a03u, 0xe0702004u, 0x80010b03u, 0xe0702008u, 0x80010c03u,
    0xe070200cu, 0x80010d03u, 0xe0702010u, 0x80010e03u, 0xe0702014u, 0x80010f03u,
    0xe0702018u, 0x80011003u, 0xe070201cu, 0x80011103u, 0xe0702020u, 0x80011203u,
    0xe0702024u, 0x80011303u, 0xbf810000u,
};

void InlineF16Constants(const Gpu& gpu) {
	constexpr std::array<uint32_t, 4> Input {0x3400u, 0x3800u, 0x3c00u, 0x4000u};
	constexpr std::array<uint32_t, 4> Added {0x3d00u, 0x3e00u, 0x4000u, 0x4200u};
	constexpr std::array<uint32_t, 4> Multiplied {0xb800u, 0xbc00u, 0xc000u, 0xc400u};
	g_input.fill(0u);
	for (uint32_t tid = 0; tid < Threads; ++tid) g_input[tid * Inputs] = Input[tid % Input.size()];
	for (const bool native: {false, true}) {
		if (native && !gpu.shader_float16) continue;
		const auto* mode = native ? "inline f16 constants native" : "inline f16 constants software";
		auto profile = Recompiler::Spirv::DefaultProfile;
		profile.native_float16 = native;
		Require(RunInputOutput(gpu, mode, InlineF16Code, Threads, &profile),
		        std::string(mode) + " dispatch did not run");
		for (uint32_t tid = 0; tid < Threads; ++tid) {
			const auto* in = &g_input[tid * Inputs];
			const auto* out = &g_output[tid * Results];
			const auto row = tid % Input.size();
			CheckResult(mode, "v_add_f16 +1.0", tid, in, out[0] & 0xffffu, Added[row]);
			CheckResult(mode, "v_mul_f16 -2.0", tid, in, out[1] & 0xffffu, Multiplied[row]);
			CheckResult(mode, "v_add_f16 reciprocal", tid, in, out[2] & 0xffffu, 0x3118u);
			CheckResult(mode, "v_cvt_f32_f16 +0.5", tid, in, out[3], 0x3f000000u);
			CheckResult(mode, "v_cvt_f32_f16 reciprocal", tid, in, out[4], 0x3e230000u);
			CheckResult(mode, "v_cvt_f32_f16 -1.0", tid, in, out[5], 0xbf800000u);
			CheckResult(mode, "v_cvt_f32_f16 -0.5", tid, in, out[6], 0xbf000000u);
			CheckResult(mode, "v_cvt_f32_f16 +2.0", tid, in, out[7], 0x40000000u);
			CheckResult(mode, "v_cvt_f32_f16 +4.0", tid, in, out[8], 0x40800000u);
			CheckResult(mode, "v_cvt_f32_f16 -4.0", tid, in, out[9], 0xc0800000u);
		}
		std::printf("inline f16 constants: %s half path checked\n", native ? "native" : "software");
	}
	std::printf("inline f16 constants: %u/%u lanes checked\n", Threads, Threads);
}

void SamplerSpill(const Gpu& gpu) {
	constexpr uint32_t Threads = HostSubgroup;
	alignas(256) std::array<uint32_t, Threads> output;
	alignas(256) const std::array<uint32_t, 64> texture {};
	output.fill(0xdeadbeefu);
	Dispatch dispatch;
	dispatch.name         = "sampler spill";
	dispatch.code         = SamplerSpillProgram::Words;
	dispatch.threads      = Threads;
	dispatch.wave_size    = 32;
	dispatch.sampler_word = 18;
	const auto buffer = BufferDescriptor(output.data(), sizeof(output), 0, 0x30014000u | 0xfacu);
	std::ranges::copy(buffer, dispatch.user_data.begin() + 4);
	const auto base = reinterpret_cast<uint64_t>(texture.data()) >> 8u;
	const std::array<uint32_t, 8> image {
	    static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffu) | (56u << 20u) | (3u << 30u),
	    15u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u,
	};
	std::ranges::copy(image, dispatch.user_data.begin() + 8);
	Require(Run(gpu, dispatch), "sampler spill dispatch did not run");
	const auto sampled = std::ranges::count(output, 0x3f800000u);
	Check(sampled == Threads, "sampler spill: every lane must sample 1.0");
	std::printf("sampler spill: %td/%u lanes sampled 1.0\n", sampled, Threads);
}

void CubeArrayCoordinates(const Gpu& gpu) {
	constexpr std::array<uint32_t, 13> Code {
	    0xbe980392u, 0xbe990380u, 0xbe9a0480u,
	    0x7e100200u, 0x7e120201u, 0x7e140202u,
	    0xf09c0118u, 0x00c20408u, 0xbf8c3f70u,
	    0x34160082u, 0xe0701000u, 0x8001040bu, 0xbf810000u,
	};
	Recompiler::Decoder::Instruction sample;
	Recompiler::Decoder::DecodeInstruction(Code, 6u, sample);
	Require(sample.family == Recompiler::Decoder::Family::MIMG &&
	            sample.opcode == Recompiler::Decoder::Opcode::IMAGE_SAMPLE && sample.opcode_id == 0x27u &&
	            sample.image_cube && sample.image_dimension == Recompiler::Decoder::ImageDimension::Dim2DArray &&
	            sample.image_sample_flags == Recompiler::Decoder::ImageSampleFlagLevelZero &&
	            sample.image_address_components == 3u && sample.dmask == 1u &&
	            sample.dst.kind == Recompiler::Decoder::OperandKind::Vgpr && sample.dst.reg == 4u &&
	            sample.src0.kind == Recompiler::Decoder::OperandKind::Vgpr && sample.src0.reg == 8u &&
	            sample.src1.kind == Recompiler::Decoder::OperandKind::Sgpr && sample.src1.reg == 8u &&
	            sample.src2.kind == Recompiler::Decoder::OperandKind::Sgpr && sample.src2.reg == 24u,
	        "cube array sample encoding changed");
	Recompiler::Decoder::Instruction store;
	Recompiler::Decoder::DecodeInstruction(Code, 10u, store);
	Require(store.opcode == Recompiler::Decoder::Opcode::BUFFER_STORE_DWORD && store.offen &&
	            store.dst.kind == Recompiler::Decoder::OperandKind::Vgpr && store.dst.reg == 4u &&
	            store.src0.kind == Recompiler::Decoder::OperandKind::Vgpr && store.src0.reg == 11u,
	        "cube array result store encoding changed");
	struct Case {
		const char* name;
		float s;
		float t;
		float face;
		uint32_t layer;
		uint32_t row;
		uint32_t column;
	};
	constexpr std::array Cases {
	    Case {"slice 0 face 0", 1.25f, 1.25f, 0.0f, 0u, 0u, 0u},
	    Case {"slice 0 face 1", 1.25f, 1.25f, 1.0f, 1u, 0u, 0u},
	    Case {"slice 0 face 2", 1.25f, 1.25f, 2.0f, 2u, 0u, 0u},
	    Case {"slice 0 face 3", 1.25f, 1.25f, 3.0f, 3u, 0u, 0u},
	    Case {"slice 0 face 4", 1.25f, 1.25f, 4.0f, 4u, 0u, 0u},
	    Case {"slice 0 face 5", 1.25f, 1.25f, 5.0f, 5u, 0u, 0u},
	    Case {"slice 1 face 0", 1.25f, 1.25f, 8.0f, 6u, 0u, 0u},
	    Case {"slice 1 face 1", 1.25f, 1.25f, 9.0f, 7u, 0u, 0u},
	    Case {"slice 1 face 2", 1.25f, 1.25f, 10.0f, 8u, 0u, 0u},
	    Case {"slice 1 face 3", 1.25f, 1.25f, 11.0f, 9u, 0u, 0u},
	    Case {"slice 1 face 4", 1.25f, 1.25f, 12.0f, 10u, 0u, 0u},
	    Case {"slice 1 face 5", 1.25f, 1.25f, 13.0f, 11u, 0u, 0u},
	    Case {"near positive face edge", 1.99f, 1.25f, 12.0f, 10u, 0u, 1u},
	    Case {"near negative face edge", 1.01f, 1.75f, 13.0f, 11u, 1u, 0u},
	};
	alignas(256) std::array<uint32_t, WaveSize> output;
	alignas(256) const std::array<uint32_t, 64> texture {};
	Dispatch dispatch;
	dispatch.name = "cube array coordinates";
	dispatch.code = Code;
	dispatch.threads = WaveSize;
	dispatch.wave_size = WaveSize;
	dispatch.sampler_word = 18u;
	dispatch.cube_array = true;
	const auto buffer = BufferDescriptor(output.data(), sizeof(output), 0u, 0x30014000u | 0xfacu);
	std::ranges::copy(buffer, dispatch.user_data.begin() + 4);
	const auto base = reinterpret_cast<uint64_t>(texture.data()) >> 8u;
	const std::array<uint32_t, 8> image {
	    static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffu) | (56u << 20u) | (1u << 30u),
	    1u << 14u, 0xfacu | (11u << 28u), 11u, 0u, 0u, 0u,
	};
	std::ranges::copy(image, dispatch.user_data.begin() + 8);
	for (const auto& test: Cases) {
		output.fill(0xdeadbeefu);
		dispatch.user_data[0] = std::bit_cast<uint32_t>(test.s);
		dispatch.user_data[1] = std::bit_cast<uint32_t>(test.t);
		dispatch.user_data[2] = std::bit_cast<uint32_t>(test.face);
		Require(Run(gpu, dispatch), std::string(test.name) + " dispatch did not run");
		const auto expected = 1u + test.layer * 4u + test.row * 2u + test.column;
		for (uint32_t lane = 0; lane < WaveSize; ++lane) {
			const auto sampled = std::bit_cast<float>(output[lane]);
			Check(std::isfinite(sampled) && std::lround(sampled * 255.0f) == expected,
			      std::string(test.name) + " lane " + std::to_string(lane) + " sampled " +
			          std::to_string(sampled) + " instead of " + std::to_string(expected) + "/255");
		}
		std::printf("cube array coordinates: %s checked on %u lanes\n", test.name, WaveSize);
	}
	std::printf("cube array coordinates: %zu cases checked\n", Cases.size());
}

alignas(256) constexpr std::array<uint32_t, 63> DivergentWaterfallCode {
    0x36020087u, 0x360e008fu, 0x4a0e0e81u, 0x7e100280u, 0x7e120280u, 0x340c0083u, 0x341c0082u, 0x7e200300u,
    0x4a22008bu, 0x4a240096u, 0x4a2600a1u, 0x4a2800acu, 0x4a2a00b7u, 0x4a2c00ffu, 0x00000042u, 0x4a2e00ffu,
    0x0000004du, 0xbe8e0380u, 0xbe88037eu, 0x4a041300u, 0x36040481u, 0x7d8a0480u, 0xbe893c6au, 0xbf88000eu,
    0x16180085u, 0x4a18130cu, 0x36181887u, 0xbe8f037eu, 0x7d8a1880u, 0x877e6a7eu, 0xbf880006u, 0xe0301000u,
    0x80000d0eu, 0xbf8c3f70u, 0x4a101b08u, 0x4e181881u, 0xbf82fff7u, 0xbefe030fu, 0x887e097eu, 0x4a141301u,
    0x36141487u, 0xbe8d037eu, 0x7e16050au, 0xbefc030bu, 0x7d84140bu, 0xbe8c3c6au, 0x7e1e8710u, 0x4a101f08u,
    0x800e810eu, 0x897e0c7eu, 0xbf89fff7u, 0xbefe030du, 0x4a121281u, 0x7d820f09u, 0x877e6a7eu, 0xbf89ffdbu,
    0xbefe0308u, 0x7e16020eu, 0xe0701000u, 0x80010806u, 0xe0701004u, 0x80010b06u, 0xbf810000u,
};

bool ModuleDeclares(const std::vector<uint32_t>& spirv, uint32_t opcode, uint32_t operand_index, uint32_t operand) {
	for (size_t at = 5; at < spirv.size();) {
		const auto count = spirv[at] >> spv::WordCountShift;
		if (count == 0u) break;
		if ((spirv[at] & spv::OpCodeMask) == opcode && operand_index < count && spirv[at + operand_index] == operand) return true;
		at += count;
	}
	return false;
}

void DivergentWaterfall(const Gpu& gpu) {
	constexpr uint32_t Waves = 32u;
	constexpr uint32_t Lanes = Waves * HostSubgroup;
	alignas(256) std::array<uint32_t, Lanes> input;
	for (uint32_t lane = 0; lane < Lanes; ++lane) input[lane] = lane * 3u + 1u;
	std::array<uint32_t, Lanes> sums {};
	std::array<uint32_t, Waves> rounds {};
	for (uint32_t lane = 0; lane < Lanes; ++lane) {
		for (uint32_t i = 0; i <= (lane & 15u); ++i) {
			sums[lane] += (((lane & 7u) + i) & 7u) * 11u + lane;
			if (((lane + i) & 1u) != 0u) sums[lane] += input[lane] * ((lane * 5u + i) & 7u);
		}
	}
	for (uint32_t wave = 0; wave < Waves; ++wave) {
		for (uint32_t i = 0; i < 16u; ++i) {
			uint32_t keys = 0;
			for (uint32_t lane = wave * HostSubgroup; lane < (wave + 1u) * HostSubgroup; ++lane) {
				if ((lane & 15u) >= i) keys |= 1u << (((lane & 7u) + i) & 7u);
			}
			rounds[wave] += static_cast<uint32_t>(std::popcount(keys));
		}
	}
	struct Variant {
		const char* name;
		bool        single_op;
		bool        reconverge;
	};
	constexpr std::array Variants {Variant {"two subgroup operations", false, false},
	                               Variant {"two subgroup operations, maximal reconvergence", false, true},
	                               Variant {"one subgroup operation", true, false},
	                               Variant {"one subgroup operation, maximal reconvergence", true, true}};
	alignas(256) std::array<uint32_t, 2 * Lanes> output;
	uint32_t checked = 0;
	for (const auto& variant: Variants) {
		if ((variant.single_op && !gpu.subgroup_extended_types) || (variant.reconverge && !gpu.maximal_reconvergence)) {
			std::printf("divergent waterfall: %s: skipped, the device lacks the feature\n", variant.name);
			continue;
		}
		Recompiler::Spirv::Profile profile;
		profile.subgroup_extended_types = variant.single_op;
		profile.maximal_reconvergence   = variant.reconverge;
		std::vector<uint32_t> spirv;
		Dispatch dispatch;
		dispatch.name      = variant.name;
		dispatch.code      = DivergentWaterfallCode;
		dispatch.threads   = Lanes;
		dispatch.wave_size = HostSubgroup;
		dispatch.profile   = &profile;
		dispatch.spirv     = &spirv;
		dispatch.user_data = TwoBuffers(BufferDescriptor(input.data(), sizeof(input), 0, 0x30014000u | 0xfacu),
		                                BufferDescriptor(output.data(), sizeof(output), 0, 0x30014000u | 0xfacu));
		output.fill(0xdeadbeefu);
		Require(Run(gpu, dispatch), std::string(variant.name) + ": dispatch did not run");
		Check(ModuleDeclares(spirv, spv::OpExecutionMode, 2, spv::ExecutionModeMaximallyReconvergesKHR) == variant.reconverge,
		      std::string(variant.name) + ": maximal reconvergence declared " + (variant.reconverge ? "nowhere" : "anyway"));
		Check(ModuleDeclares(spirv, spv::OpGroupNonUniformBitwiseOr, 4, spv::GroupOperationReduce) != variant.single_op,
		      std::string(variant.name) + ": the first lane is not read by the expected subgroup operations");
		Check(ModuleDeclares(spirv, spv::OpGroupNonUniformUMin, 4, spv::GroupOperationReduce) == variant.single_op,
		      std::string(variant.name) + ": the first lane is not read by one 64-bit minimum");
		for (uint32_t lane = 0; lane < Lanes; ++lane) {
			Check(output[2 * lane] == sums[lane], std::string(variant.name) + ": lane " + std::to_string(lane) + " summed " +
			                                          std::to_string(output[2 * lane]) + " instead of " + std::to_string(sums[lane]));
			Check(output[2 * lane + 1] == rounds[lane / HostSubgroup],
			      std::string(variant.name) + ": lane " + std::to_string(lane) + " saw " + std::to_string(output[2 * lane + 1]) +
			          " waterfall rounds instead of " + std::to_string(rounds[lane / HostSubgroup]));
		}
		checked++;
		std::printf("divergent waterfall: %s: %u lanes checked\n", variant.name, Lanes);
	}
	std::printf("divergent waterfall: %u variants, all lane outputs checked\n", checked);
}

void CorrelatedPhiExecution(const Gpu& gpu) {
	constexpr uint32_t Saved = 17u;
	constexpr size_t BypassValueWord = 8;
	constexpr uint32_t ReadRuntimeWord = 0xbe8c030au;
	constexpr std::array<uint32_t, 20> Code {
	    0xbe8d0380u, 0xbe8c0391u, 0xbf068008u, 0xbf840006u,
	    0xbf068009u, 0xbf850002u,
	    ReadRuntimeWord, 0xbf820002u,
	    0xbe8c0391u, 0xbf820002u,
	    0xbe8c0391u, 0xbe8d0381u,
	    0x7e08020cu, 0x7e0a020du, 0x34020083u,
	    0xe0701000u, 0x80010401u, 0xe0701004u, 0x80010501u, 0xbf810000u,
	};
	alignas(256) std::array<uint32_t, 2 * HostSubgroup> output;
	Dispatch dispatch;
	dispatch.name      = "correlated phi";
	dispatch.threads   = HostSubgroup;
	dispatch.wave_size = HostSubgroup;
	const auto buffer = BufferDescriptor(output.data(), sizeof(output), 0, 0x30014000u | 0xfacu);
	std::ranges::copy(buffer, dispatch.user_data.begin() + 4);
	bool folded = true;
	for (const bool conflict: {false, true}) {
		auto code = Code;
		if (conflict) code[BypassValueWord] = ReadRuntimeWord;
		dispatch.code = code;
		for (uint32_t input = 0; input < 4; ++input) {
			const uint32_t a = input >> 1u;
			const uint32_t b = input & 1u;
			const uint32_t restored = a | b;
			for (const uint32_t runtime: {47u, 93u}) {
				output.fill(0xdeadbeefu);
				dispatch.user_data[8] = a;
				dispatch.user_data[9] = b;
				dispatch.user_data[10] = runtime;
				std::optional<uint32_t> stored_word;
				Require(Run(gpu, dispatch, &stored_word), "correlated phi dispatch did not run");
				if (conflict) {
					Check(!stored_word, "correlated phi: a reachable runtime value was folded");
				} else {
					Check(!stored_word || *stored_word == Saved, "correlated phi: result folded to the wrong value");
					folded &= stored_word.has_value();
				}
				const uint32_t expected = conflict && restored == 0u ? runtime : Saved;
				const std::array inputs {a, b, runtime};
				for (uint32_t lane = 0; lane < HostSubgroup; ++lane) {
					CheckResult(dispatch.name, "stored value", lane, inputs.data(), output[2 * lane], expected);
					CheckResult(dispatch.name, "restore taken", lane, inputs.data(), output[2 * lane + 1], restored);
				}
				std::printf("correlated phi readback: %s a=%u b=%u runtime=%u value=%u restored=%u (%u lanes)\n",
				            conflict ? "conflicting" : "correlated", a, b, runtime, output[0], output[1], HostSubgroup);
			}
		}
	}
	std::printf("correlated phi execution: %s, all lane outputs checked\n", folded ? "folded" : "unfolded");
}

alignas(256) constexpr std::array<uint32_t, 8> NarrowAtomicCode {
    0x2c020083u, 0x7e040280u, 0x36060087u, 0xd51a0003u, 0x00010303u, 0xf0640108u, 0x00000301u, 0xbf810000u};

void NarrowImageAtomic(const Gpu& gpu) {
	for (const uint32_t wave: {32u, 64u}) {
		const std::string    test = "8-bit image atomic or, wave" + std::to_string(wave);
		std::vector<uint32_t> texels;
		Dispatch             dispatch;
		dispatch.name      = test.c_str();
		dispatch.code      = NarrowAtomicCode;
		dispatch.threads   = Threads;
		dispatch.wave_size = wave;
		const std::array<uint32_t, 8> descriptor {0x1000u, (5u << 20u) | (3u << 30u), 1u, 0xfacu | (9u << 28u),
		                                          0u,      0u,                         0u, 0u};
		std::ranges::copy(descriptor, dispatch.user_data.begin());
		dispatch.image_texels = &texels;
		if (!Run(gpu, dispatch)) continue;
		Check(texels.size() == Threads / 8u, test + ": " + std::to_string(texels.size()) + " texels read back");
		uint32_t complete = 0;
		for (uint32_t x = 0; x < texels.size(); x++) {
			Check(texels[x] == 0xffu, test + ": texel " + std::to_string(x) + " holds " + Hex(texels[x]) +
			                              ", not the or of its 8 lanes (0xff)");
			complete += texels[x] == 0xffu;
		}
		std::printf("%s: %u/%zu texels hold the or of their 8 lanes\n", test.c_str(), complete, texels.size());
	}
}

alignas(256) constexpr std::array<uint32_t, 7> NarrowAtomicAddCode {
    0x2c020083u, 0x7e040280u, 0x36060087u, 0x34060685u, 0xf0440108u, 0x00000301u, 0xbf810000u};
alignas(256) constexpr std::array<uint32_t, 7> NarrowAtomicSMinCode {
    0x2c020083u, 0x7e040280u, 0x36060087u, 0x34060685u, 0xf0500108u, 0x00000301u, 0xbf810000u};
alignas(256) constexpr std::array<uint32_t, 7> NarrowAtomicSMaxCode {
    0x2c020083u, 0x7e040280u, 0x36060087u, 0x34060685u, 0xf0580108u, 0x00000301u, 0xbf810000u};
alignas(256) constexpr std::array<uint32_t, 9> NarrowAtomicUMaxCode {
    0x2c020083u, 0x7e040280u, 0x36060087u, 0x34060685u, 0x380606ffu, 0x00000100u, 0xf05c0108u, 0x00000301u, 0xbf810000u};

struct NarrowAtomicOp {
	const char*               name;
	std::span<const uint32_t> code;
	uint32_t                  expected;
};

void NarrowImageAtomicOps(const Gpu& gpu) {
	const std::array<NarrowAtomicOp, 4> ops {{{"add", NarrowAtomicAddCode, 0x80u},
	                                          {"smin", NarrowAtomicSMinCode, 0x80u},
	                                          {"smax", NarrowAtomicSMaxCode, 0x60u},
	                                          {"umax", NarrowAtomicUMaxCode, 0xe0u}}};
	for (const auto& op: ops) {
		for (const uint32_t wave: {32u, 64u}) {
			const std::string     test = std::string("8-bit image atomic ") + op.name + ", wave" + std::to_string(wave);
			std::vector<uint32_t> texels;
			Dispatch              dispatch;
			dispatch.name      = test.c_str();
			dispatch.code      = op.code;
			dispatch.threads   = Threads;
			dispatch.wave_size = wave;
			const std::array<uint32_t, 8> descriptor {0x1000u, (5u << 20u) | (3u << 30u), 1u, 0xfacu | (9u << 28u),
			                                          0u,      0u,                         0u, 0u};
			std::ranges::copy(descriptor, dispatch.user_data.begin());
			dispatch.image_texels = &texels;
			if (!Run(gpu, dispatch)) continue;
			Check(texels.size() == Threads / 8u, test + ": " + std::to_string(texels.size()) + " texels read back");
			uint32_t exact = 0;
			for (uint32_t x = 0; x < texels.size(); x++) {
				Check(texels[x] == op.expected, test + ": texel " + std::to_string(x) + " holds " + Hex(texels[x]) +
				                                    ", not the 8-bit result " + Hex(op.expected));
				exact += texels[x] == op.expected;
			}
			std::printf("%s: %u/%zu texels hold the 8-bit result\n", test.c_str(), exact, texels.size());
		}
	}
}

alignas(256) constexpr std::array<uint32_t, 9> NarrowAtomicSharedCode {
    0x36020087u, 0x7e040280u, 0x2c060083u, 0x36060687u, 0xd51a0003u, 0x00010303u, 0xf0640108u, 0x00000301u, 0xbf810000u};

void NarrowImageAtomicAcrossSubgroups(const Gpu& gpu) {
	constexpr uint32_t Lanes  = 1024u;
	constexpr uint32_t Rounds = 16u;
	for (const uint32_t wave: {32u, 64u}) {
		const std::string test = "8-bit image atomic or across subgroups, wave" + std::to_string(wave);
		uint32_t          complete_rounds = 0;
		uint32_t          ran             = 0;
		for (uint32_t round = 0; round < Rounds; round++) {
			std::vector<uint32_t> texels;
			Dispatch             dispatch;
			dispatch.name      = test.c_str();
			dispatch.code      = NarrowAtomicSharedCode;
			dispatch.threads   = Lanes;
			dispatch.wave_size = wave;
			const std::array<uint32_t, 8> descriptor {0x1000u, (5u << 20u) | (3u << 30u), 1u, 0xfacu | (9u << 28u),
			                                          0u,      0u,                         0u, 0u};
			std::ranges::copy(descriptor, dispatch.user_data.begin());
			dispatch.image_texels = &texels;
			if (!Run(gpu, dispatch)) break;
			ran++;
			bool complete = texels.size() == 8u;
			for (uint32_t x = 0; x < texels.size(); x++) complete &= texels[x] == 0xffu;
			complete_rounds += complete ? 1u : 0u;
			if (!complete) {
				std::string held;
				for (const auto texel: texels) held += " " + Hex(texel);
				Check(false, test + ": round " + std::to_string(round) + " lost bits:" + held);
			}
		}
		std::printf("%s: %u/%u rounds kept every bit of %u lanes in 8 texels\n", test.c_str(), complete_rounds, ran,
		            Lanes);
	}
}

alignas(256) constexpr std::array<uint32_t, 14> MinMaxProgram {
    0x34020082, 0x34060084, 0xe0302000, 0x80000401, 0xe0302004, 0x80000501, 0xbf8c3f70, 0x1e140b04,
    0x20160b04, 0xe0702000, 0x80010a03, 0xe0702004, 0x80010b03, 0xbf810000,
};

constexpr std::array<std::array<uint32_t, 2>, 16> MinMaxPairs {{
    {0x00000000u, 0x80000000u}, {0x80000000u, 0x00000000u}, {0x40000000u, 0xc0400000u}, {0xc0400000u, 0x40000000u},
    {0x7fc00000u, 0x40a00000u}, {0x40a00000u, 0x7fc00000u}, {0x7fc00000u, 0x7fc00000u}, {0x7f800000u, 0xff800000u},
    {0xff800000u, 0x7f800000u}, {0x7fc00000u, 0xff800000u}, {0xff800000u, 0x7fc00000u}, {0xffc00000u, 0x40a00000u},
    {0x7fc00000u, 0x7fc00001u}, {0x7f800001u, 0x40a00000u}, {0x40a00000u, 0xff800001u}, {0x7fa00000u, 0x7f800001u},
}};

bool IsNanBits(uint32_t bits) {
	return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

std::array<uint32_t, 2> GuestMinMax(uint32_t lhs, uint32_t rhs) {
	if (IsNanBits(lhs) || IsNanBits(rhs)) {
		const uint32_t source = IsNanBits(rhs) ? lhs : rhs;
		return {source, source};
	}
	const float left  = std::bit_cast<float>(lhs);
	const float right = std::bit_cast<float>(rhs);
	if (left < right) return {lhs, rhs};
	if (left > right) return {rhs, lhs};
	const bool negative = (lhs & 0x80000000u) != 0u;
	return {negative ? lhs : rhs, negative ? rhs : lhs};
}

std::optional<bool> MinMaxMatchesGuest(const Gpu& gpu, Recompiler::Spirv::FloatMinMax level,
                                       std::array<uint32_t, 2 * MinMaxPairs.size()>* results = nullptr) {
	constexpr std::array<const char*, 3> Levels {"compare and select", "NMin/NMax with a NaN-pair select", "NMin/NMax"};
	Recompiler::Spirv::Profile profile = Recompiler::Spirv::DefaultProfile;
	profile.float_min_max              = level;
	g_input.fill(0u);
	for (uint32_t tid = 0; tid < Threads; ++tid) {
		const auto& pair         = MinMaxPairs[tid % MinMaxPairs.size()];
		g_input[tid * Inputs]      = pair[0];
		g_input[tid * Inputs + 1u] = pair[1];
	}
	const std::string name = std::string("v_min_f32 and v_max_f32, ") + Levels[static_cast<size_t>(level)];
	if (!RunInputOutput(gpu, name.c_str(), MinMaxProgram, Threads, &profile)) return std::nullopt;
	bool matches = true;
	for (uint32_t tid = 0; tid < Threads; ++tid) {
		const auto& pair     = MinMaxPairs[tid % MinMaxPairs.size()];
		const auto  expected = GuestMinMax(pair[0], pair[1]);
		const auto  min      = g_output[tid * Results];
		const auto  max      = g_output[tid * Results + 1u];
		matches &= min == expected[0] && max == expected[1];
		if (results != nullptr && tid < MinMaxPairs.size()) {
			(*results)[2u * tid]      = min;
			(*results)[2u * tid + 1u] = max;
		}
	}
	return matches;
}

void FloatMinMaxLowering(const Gpu& gpu) {
	using Recompiler::Spirv::FloatMinMax;
	constexpr const char* Test = "float min/max lowering";
	const auto cascade = MinMaxMatchesGuest(gpu, FloatMinMax::Cascade);
	if (!cascade) return;
	Check(*cascade, std::string(Test) + ": the compare and select lowering does not give the guest results");
	std::array<uint32_t, 2 * MinMaxPairs.size()> native {};
	const auto exact = MinMaxMatchesGuest(gpu, FloatMinMax::Exact, &native);
	if (!exact) return;
	std::array<uint32_t, 2 * MinMaxPairs.size()> pairs {};
	for (size_t i = 0; i < MinMaxPairs.size(); ++i) {
		pairs[2u * i]      = MinMaxPairs[i][0];
		pairs[2u * i + 1u] = MinMaxPairs[i][1];
	}
	const auto level = FloatMinMaxLevel(pairs.data(), native.data(), static_cast<uint32_t>(MinMaxPairs.size()));
	const auto chosen = MinMaxMatchesGuest(gpu, level);
	if (!chosen) return;
	Check(*chosen, std::string(Test) + ": the level the probe rule picks does not give the guest results");
	constexpr std::array<const char*, 3> Levels {"compare and select", "NMin/NMax with a NaN-pair select", "NMin/NMax"};
	std::printf("%s: translated NMin/NMax %s the guest results; the probe rule picks %s\n", Test,
	            *exact ? "give" : "do not give", Levels[static_cast<size_t>(level)]);
}

alignas(256) constexpr std::array<uint32_t, 13> CallerCode {
    0x7e020300u, 0xbe8e0308u, 0xbe8f0309u, 0xbe8e210eu, 0xbe8e030au, 0xbe8f030bu, 0xbe8e210eu,
    0xbe8e0308u, 0xbe8f0309u, 0xbe8e210eu, 0xe0702000u, 0x80010100u, 0xbf810000u};
alignas(16) constexpr std::array<uint32_t, 3> AddFiveLeaf {0x4a020285u, 0xbefd210eu, 0xbf9f0000u};
alignas(16) constexpr std::array<uint32_t, 4> DoubleAddSevenLeaf {0x4a020301u, 0x4a020287u, 0xbe80200eu, 0xbf9f0000u};
alignas(16) constexpr std::array<uint32_t, 2> AddNineLeaf {0x4a020289u, 0xbe80200eu};
alignas(16) constexpr std::array<uint32_t, 2> OtherReturnLeaf {0x4a020289u, 0xbe802006u};
alignas(16) constexpr std::array<uint32_t, 2> EndingProgram {0x4a020282u, 0xbf810000u};

void CallProgramLinkedOffline(const Gpu& gpu) {
	const std::string test = "call program";
	auto user = TwoBuffers(BufferDescriptor(g_input.data(), Threads * Inputs, 4u, StrideWord3),
	                       BufferDescriptor(g_output.data(), Threads * Results, 4u, StrideWord3));
	const auto target = [&](uint32_t at, const uint32_t* code) {
		const auto address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(code));
		user[at]           = static_cast<uint32_t>(address);
		user[at + 1u]      = static_cast<uint32_t>(address >> 32u);
	};
	target(8u, AddFiveLeaf.data());
	target(10u, DoubleAddSevenLeaf.data());
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = Threads;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = WaveSize;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1;
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = WaveSize;
	options.shader_hash        = 0x5ad0u;
	options.dump_ir            = false;
	options.user_data          = user;
	options.input_info.compute = &compute;
	auto source = Recompiler::PrepareShaderSource(CallerCode, options);
	Require(source.calls.size() == 3u && !source.expand_calls, test + ": the caller has three user data call sites");
	Check(Recompiler::LeafFunctionWords(AddFiveLeaf) == 2u && Recompiler::LeafFunctionWords(EndingProgram) == 0u,
	      test + ": a leaf ends at its return and a program that ends is no leaf");
	const std::array<std::span<const uint32_t>, 5> pool {AddFiveLeaf, DoubleAddSevenLeaf, AddNineLeaf, OtherReturnLeaf,
	                                                     EndingProgram};
	std::vector<std::vector<uint32_t>> codes;
	Check(!Recompiler::CallFunctionCodes(source, pool, 8u, codes), test + ": more combinations than the limit are refused");
	Require(Recompiler::CallFunctionCodes(source, pool, 256u, codes), test + ": the callee combinations fit the limit");
	Check(codes.size() == 9u, test + ": two targets with three fitting leaves give 9 callee codes, not " +
	                              std::to_string(codes.size()));
	for (const auto& code: codes) {
		const auto first = Recompiler::LeafFunctionWords(code);
		Check(first != 0u && 2u * first < code.size() &&
		          std::equal(code.begin(), code.begin() + first, code.end() - first),
		      test + ": the first and third calls share their target and their leaf");
	}
	const Recompiler::IR::SrtRuntime reader {.user_data = user, .read_specialization_memory = ReadHostMemory};
	(void)Recompiler::RefreshShaderSource(source, reader);
	const std::vector<uint32_t> observed(source.linked->code.begin() + static_cast<std::ptrdiff_t>(source.code.size()),
	                                     source.linked->code.end());
	Check(std::ranges::count(codes, observed) == 1, test + ": the callees read at run time are one of the offline codes");
	std::array<std::vector<uint32_t>, 2> spirv;
	for (const bool offline: {true, false}) {
		g_output.fill(0xdeadbeefu);
		Dispatch dispatch;
		dispatch.name          = offline ? "call program linked offline" : "call program linked from memory";
		dispatch.code          = CallerCode;
		dispatch.threads       = Threads;
		dispatch.user_data     = user;
		dispatch.spirv         = &spirv[offline ? 0u : 1u];
		dispatch.function_code = offline ? std::span<const uint32_t>(observed) : std::span<const uint32_t> {};
		if (!Run(gpu, dispatch)) return;
		for (uint32_t tid = 0; tid < Threads; ++tid) {
			Check(g_output[tid] == 2u * tid + 22u, std::string(dispatch.name) + ": thread " + std::to_string(tid) + " is " +
			                                           Hex(g_output[tid]) + ", expected " + Hex(2u * tid + 22u));
		}
	}
	Check(spirv[0] == spirv[1], test + ": the module linked offline differs from the one linked from memory");
}

namespace PortedOpcodeCases {

struct OpcodeProgram {
	const char* name;
	std::vector<uint32_t> code;
	std::vector<uint32_t> initial;
	std::vector<uint32_t> expected;
	uint32_t threads = 1;
	uint32_t wave_size = HostSubgroup;
};

constexpr uint32_t InlineU32(uint32_t value) { return 128u + value; }
constexpr uint32_t Vgpr(uint32_t reg) { return 256u + reg; }

constexpr uint32_t EncodeSop1(uint32_t opcode, uint32_t dst, uint32_t source) {
	return 0xbe800000u | (dst << 16u) | (opcode << 8u) | source;
}

constexpr uint32_t EncodeSMovB32(uint32_t dst, uint32_t source) {
	return EncodeSop1(0x03u, dst, source);
}

constexpr uint32_t EncodeSop2(uint32_t opcode, uint32_t dst, uint32_t left, uint32_t right) {
	return 0x80000000u | (opcode << 23u) | (dst << 16u) | (right << 8u) | left;
}

constexpr uint32_t EncodeSopc(uint32_t opcode, uint32_t left, uint32_t right) {
	return 0xbf000000u | (opcode << 16u) | (right << 8u) | left;
}

constexpr uint32_t EncodeSopk(uint32_t opcode, uint32_t dst, uint32_t immediate) {
	return 0xb0000000u | (opcode << 23u) | (dst << 16u) | immediate;
}

constexpr uint32_t EncodeVop1(uint32_t opcode, uint32_t dst, uint32_t source) {
	return 0x7e000000u | (dst << 17u) | (opcode << 9u) | source;
}

constexpr uint32_t EncodeVop1Sdwa(uint32_t source, uint32_t src_sel, uint32_t sign = 0) {
	return source | (6u << 8u) | (src_sel << 16u) | (sign << 19u);
}

constexpr uint32_t EncodeVop2(uint32_t opcode, uint32_t dst, uint32_t left, uint32_t right) {
	return (opcode << 25u) | (dst << 17u) | (right << 9u) | left;
}

constexpr uint32_t EncodeVop2Sdwa(uint32_t source, uint32_t sel, uint32_t negate_left = 0,
                                  uint32_t negate_right = 0) {
	return source | (sel << 8u) | (2u << 11u) | (sel << 16u) | (negate_left << 20u) |
	       (sel << 24u) | (negate_right << 28u);
}

constexpr uint32_t EncodeVopc(uint32_t opcode, uint32_t left, uint32_t right) {
	return 0x7c000000u | (opcode << 17u) | (right << 9u) | left;
}

constexpr uint32_t EncodeVopcSdwa(uint32_t source) { return 0x06060000u | source; }

void AppendVop3(std::vector<uint32_t>& code, uint32_t opcode, uint32_t dst,
                uint32_t left, uint32_t right) {
	code.push_back(0xd4000000u | (opcode << 16u) | dst);
	code.push_back((right << 9u) | left);
}

void AppendSMovLiteral(std::vector<uint32_t>& code, uint32_t dst, uint32_t literal) {
	code.push_back(EncodeSMovB32(dst, 255u));
	code.push_back(literal);
}

void AppendVMovLiteral(std::vector<uint32_t>& code, uint32_t dst, uint32_t literal) {
	code.push_back(EncodeVop1(0x01u, dst, 255u));
	code.push_back(literal);
}

void AppendBufferLoadDword(std::vector<uint32_t>& code, uint32_t dst, uint32_t word) {
	code.push_back(0xe0300000u | (word * sizeof(uint32_t)));
	code.push_back(0x80030000u | (dst << 8u));
}

void AppendStoreVgpr(std::vector<uint32_t>& code, uint32_t source, uint32_t word) {
	code.push_back(0xe0700000u | (word * sizeof(uint32_t)));
	code.push_back(0x80030000u | (source << 8u));
}

void AppendStoreSgpr(std::vector<uint32_t>& code, uint32_t source, uint32_t word) {
	code.push_back(EncodeVop1(0x01u, 30u, source));
	AppendStoreVgpr(code, 30u, word);
}

void AppendStoreSgprPair(std::vector<uint32_t>& code, uint32_t source, uint32_t word) {
	AppendStoreSgpr(code, source, word);
	AppendStoreSgpr(code, source + 1u, word + 1u);
}

OpcodeProgram ScalarSaveExecRemainingTwins() {
	struct SaveExecCase {
		uint32_t opcode;
		bool is64;
		uint32_t src_lo;
		uint32_t src_hi;
		uint32_t expected_lo;
		uint32_t expected_hi;
		uint32_t expected_scc;
	};
	constexpr uint32_t init_lo = 0x0000000cu;
	constexpr uint32_t init_hi = 0x80000000u;
	constexpr uint32_t src_lo = 0x00000005u;
	constexpr uint32_t src_hi = 0x80000001u;
	const std::array<SaveExecCase, 15> cases{{
			{0x25u, true, src_lo, src_hi, 0x0000000du, 0x80000001u, 1u},
			{0x26u, true, src_lo, src_hi, 0x00000009u, 0x00000001u, 1u},
			{0x27u, true, src_lo, src_hi, 0x00000001u, 0x00000001u, 1u},
			{0x29u, true, src_lo, src_hi, 0xfffffffbu, 0x7fffffffu, 1u},
			{0x2au, true, src_lo, src_hi, 0xfffffff2u, 0x7ffffffeu, 1u},
			{0x2bu, true, src_lo, src_hi, 0xfffffff6u, 0xfffffffeu, 1u},
			{0x38u, true, src_lo, src_hi, 0xfffffffeu, 0xfffffffeu, 1u},
			{0x3du, false, src_lo, 0u, 0x0000000du, init_hi, 1u},
			{0x3eu, false, src_lo, 0u, 0x00000009u, init_hi, 1u},
			{0x3fu, false, src_lo, 0u, 0x00000001u, init_hi, 1u},
			{0x3fu, false, init_lo, 0u, 0x00000000u, init_hi, 0u},
			{0x41u, false, src_lo, 0u, 0xfffffffbu, init_hi, 1u},
			{0x42u, false, src_lo, 0u, 0xfffffff2u, init_hi, 1u},
			{0x43u, false, src_lo, 0u, 0xfffffff6u, init_hi, 1u},
			{0x45u, false, src_lo, 0u, 0xfffffffeu, init_hi, 1u},
	}};

	OpcodeProgram test {.name = "ScalarSaveExecRemainingTwins"};
	auto& code = test.code;
	uint32_t out = 0;
	for (const auto& entry: cases) {
		AppendSMovLiteral(code, 126, init_lo);
		AppendSMovLiteral(code, 127, init_hi);
		AppendSMovLiteral(code, 0, entry.src_lo);
		AppendSMovLiteral(code, 1, entry.src_hi);
		code.push_back(EncodeSop1(entry.opcode, 2, 0));
		code.push_back(EncodeSop1(0x04, 4, 126));
		code.push_back(EncodeSMovB32(126, InlineU32(1)));
		code.push_back(EncodeSMovB32(127, InlineU32(0)));
		if (entry.is64) {
			AppendStoreSgprPair(code, 2, out);
			AppendStoreSgprPair(code, 4, out + 2u);
			AppendStoreSgpr(code, 253, out + 4u);
			test.expected.insert(test.expected.end(),
													{init_lo, init_hi, entry.expected_lo,
														entry.expected_hi, entry.expected_scc});
			out += 5u;
		} else {
			AppendStoreSgpr(code, 2, out);
			AppendStoreSgprPair(code, 4, out + 1u);
			AppendStoreSgpr(code, 253, out + 3u);
			test.expected.insert(test.expected.end(),
													{init_lo, entry.expected_lo, entry.expected_hi,
														entry.expected_scc});
			out += 4u;
		}
	}
		test.threads = 64;
	return test;
}

OpcodeProgram ScalarBfeI64() {
	struct BfeCase {
		uint64_t source;
		uint32_t field;
		uint64_t expected;
		uint32_t scc;
	};
	constexpr std::array<BfeCase, 7> cases{{
			{0x0123456789abcdefull, 0x000c0004u, 0xfffffffffffffcdeuLL, 1u},
			{0x0123456789abcdefull, 0x00040000u, 0xffffffffffffffffull, 1u},
			{0x0123456789abcdefull, 0x0008001cu, 0x0000000000000078ull, 1u},
			{0x8000000000000000ull, 0x0001003fu, 0xffffffffffffffffull, 1u},
			{0x8000000000000000ull, 0x00400000u, 0x8000000000000000ull, 1u},
			{0x8000000000000000ull, 0x00400020u, 0xffffffff80000000ull, 1u},
			{0xffffffffffffffffull, 0x00000004u, 0x0000000000000000ull, 0u},
	}};
	OpcodeProgram test {.name = "ScalarBfeI64"};
	for (const auto& entry: cases) {
		test.initial.insert(test.initial.end(),
												{uint32_t(entry.source), uint32_t(entry.source >> 32), entry.field});
	}
	test.expected = test.initial;
	auto& code = test.code;
	for (uint32_t i = 0; i < cases.size(); ++i) {
		const auto& entry = cases[i];
		for (uint32_t word = 0; word < 3u; ++word) {
			AppendBufferLoadDword(code, 1, i * 3u + word);
			code.push_back(EncodeVop1(0x02, 8u + word, Vgpr(1)));
		}
		code.push_back(EncodeSop2(0x2a, 24, 8, 10));
		code.push_back(EncodeSMovB32(26, 253));
		const uint32_t out = static_cast<uint32_t>(test.expected.size());
		AppendStoreSgprPair(code, 24, out);
		AppendStoreSgpr(code, 26, out + 2u);
		test.expected.insert(test.expected.end(),
												{uint32_t(entry.expected), uint32_t(entry.expected >> 32), entry.scc});
	}
	AppendSMovLiteral(code, 10, 0x00080020u);
	code.push_back(EncodeSop2(0x2a, 24, 255u, 10));
	code.push_back(0x80000001u);
	code.push_back(EncodeSMovB32(26, 253));
	const uint32_t lit_out = static_cast<uint32_t>(test.expected.size());
	AppendStoreSgprPair(code, 24, lit_out);
	AppendStoreSgpr(code, 26, lit_out + 2u);
	test.expected.insert(test.expected.end(), {0xffffffffu, 0xffffffffu, 1u});

		return test;
}

OpcodeProgram ScalarConditionalMoveB32() {
	OpcodeProgram test {.name = "ScalarConditionalMoveB32"};
	auto& code = test.code;
	for (uint32_t scc : {0u, 1u}) {
		AppendSMovLiteral(code, 0, 0x13579bdfu);
		AppendSMovLiteral(code, 2, 0xabcdef01u);
		code.push_back(EncodeSopc(0x06, InlineU32(scc), InlineU32(1)));
		code.push_back(EncodeSop1(0x05, 0, 2));
		code.push_back(EncodeSop2(0x0a, 4, InlineU32(1), InlineU32(0)));
		AppendStoreSgpr(code, 0, scc * 2);
		AppendStoreSgpr(code, 4, scc * 2 + 1);
	}
		test.expected = {0x13579bdfu, 0, 0xabcdef01u, 1};
	return test;
}

OpcodeProgram ScalarConditionalMoveImm32() {
	struct Case {
		uint32_t scc;
		uint32_t imm;
		uint32_t expected;
	};
	constexpr std::array<Case, 4> cases{{
			{0u, 0x1234u, 0x13579bdfu},
			{1u, 0x1234u, 0x00001234u},
			{0u, 0x8001u, 0x13579bdfu},
			{1u, 0x8001u, 0xffff8001u},
	}};
	OpcodeProgram test {.name = "ScalarConditionalMoveImm32"};
	auto& code = test.code;
	for (uint32_t i = 0; i < cases.size(); ++i) {
		const auto& entry = cases[i];
		AppendSMovLiteral(code, 0, 0x13579bdfu);
		code.push_back(EncodeSopc(0x06, InlineU32(entry.scc), InlineU32(1)));
		code.push_back(EncodeSopk(0x02, 0, entry.imm));
		code.push_back(EncodeSop2(0x0a, 4, InlineU32(1), InlineU32(0)));
		AppendStoreSgpr(code, 0, i * 2u);
		AppendStoreSgpr(code, 4, i * 2u + 1u);
		test.expected.insert(test.expected.end(), {entry.expected, entry.scc});
	}
		return test;
}

OpcodeProgram VectorVopcCmpxConstAndU16RemainingTwins() {
	enum Encoding { Compact, Sdwa, Vop3 };
	struct CompareCase {
		uint32_t opcode;
		Encoding encoding;
		uint32_t lhs;
		uint32_t rhs;
		uint32_t expected;
		uint32_t exec = 1;
	};
	const std::array<CompareCase, 18> cases{{
			{0x10u, Compact, 0x3f800000u, 0x3f800000u, 0},
			{0x10u, Sdwa, 0x3f800000u, 0x3f800000u, 0},
			{0x1fu, Compact, 0x7fc00000u, 0x7fc00000u, 1},
			{0x1fu, Vop3, 0x3f800000u, 0x3f800000u, 0, 0},
			{0x90u, Compact, 1u, 1u, 0},
			{0x97u, Compact, 1u, 1u, 1},
			{0x97u, Sdwa, 1u, 1u, 0, 0},
			{0xd0u, Compact, 1u, 1u, 0},
			{0xd7u, Compact, 1u, 1u, 1},
			{0xd7u, Vop3, 1u, 1u, 0, 0},
			{0xbbu, Compact, 0xffff0005u, 0x00000005u, 1},
			{0xbbu, Compact, 0x00000006u, 0x00000005u, 0},
			{0xbbu, Sdwa, 0x0000ffffu, 0x00008000u, 0},
			{0xbbu, Vop3, 0x00000001u, 0x0000ffffu, 0, 0},
			{0xbeu, Compact, 0x00000005u, 0xffff0005u, 1},
			{0xbeu, Compact, 0x00000004u, 0x00000005u, 0},
			{0xbeu, Sdwa, 0x0000ffffu, 0x00000001u, 1},
			{0xbeu, Vop3, 0x0000ffffu, 0x00000001u, 0, 0},
	}};
	constexpr uint32_t vcc_sentinel = 0x89abcdefu;
	OpcodeProgram test {.name = "VectorVopcCmpxConstAndU16RemainingTwins"};
	for (const auto& entry: cases) {
		test.initial.insert(test.initial.end(), {entry.lhs, entry.rhs});
	}
	test.expected = test.initial;
	auto& code = test.code;
	for (uint32_t i = 0; i < cases.size(); ++i) {
		const auto& entry = cases[i];
		AppendBufferLoadDword(code, 15, i * 2u);
		AppendBufferLoadDword(code, 1, i * 2u + 1u);
		AppendSMovLiteral(code, 106, vcc_sentinel);
		AppendSMovLiteral(code, 107, vcc_sentinel);
		code.push_back(EncodeSMovB32(126, InlineU32(entry.exec)));
		switch (entry.encoding) {
		case Compact:
			code.push_back(EncodeVopc(entry.opcode, Vgpr(15), 1u));
			break;
		case Sdwa:
			code.push_back(EncodeVopc(entry.opcode, 249u, 1u));
			code.push_back(EncodeVopcSdwa(15u));
			break;
		case Vop3:
			AppendVop3(code, entry.opcode, 126u, Vgpr(15), Vgpr(1));
			break;
		}
		code.push_back(EncodeSMovB32(20, 126));
		code.push_back(EncodeSMovB32(21, 106));
		code.push_back(EncodeSMovB32(126, InlineU32(1)));
		const uint32_t out = static_cast<uint32_t>(test.initial.size()) + i * 3u;
		AppendStoreSgprPair(code, 20, out);
		AppendStoreSgpr(code, 107, out + 2u);
		test.expected.insert(test.expected.end(),
												{entry.expected, vcc_sentinel, vcc_sentinel});
	}
		test.wave_size = 32;
	return test;
}

OpcodeProgram VectorVop1SdwaRemainingTwins() {
	std::vector<uint32_t> code;
	AppendVMovLiteral(code, 0, 0x11223344u);
	AppendVMovLiteral(code, 1, 0x80000000u);
	AppendVMovLiteral(code, 2, 0x000000f0u);

	code.push_back(EncodeVop1(0x12, 10, 249));
	code.push_back(EncodeVop1Sdwa(0, 5));
	code.push_back(EncodeVop1(0x13, 11, 249));
	code.push_back(EncodeVop1Sdwa(1, 5, 1));
	code.push_back(EncodeVop1(0x14, 12, 249));
	code.push_back(EncodeVop1Sdwa(1, 5, 1));
	code.push_back(EncodeVop1(0x3b, 13, 249));
	code.push_back(EncodeVop1Sdwa(2, 0, 1));
	code.push_back(EncodeVop1(0x3b, 14, 249));
	code.push_back(EncodeVop1Sdwa(2, 0));

	for (uint32_t i = 0; i < 5u; ++i) {
		AppendStoreVgpr(code, 10u + i, i);
	}

	return {"VectorVop1SdwaRemainingTwins", std::move(code), {},
					{0x41880000u, 0x437f0000u, 0x437f0000u, 28u, 24u}};
}

OpcodeProgram VectorVop2SdwaRemainingTwins() {
	std::vector<uint32_t> code;
	AppendVMovLiteral(code, 0, 0x3fc00000u);
	AppendVMovLiteral(code, 1, 0x40800000u);
	AppendVMovLiteral(code, 2, 0x12340010u);
	AppendVMovLiteral(code, 3, 0x56780003u);
	AppendVMovLiteral(code, 13, 0xaaaa0000u);
	AppendVMovLiteral(code, 14, 0xbbbb0000u);

	code.push_back(EncodeVop2(0x05, 10, 249, 1));
	code.push_back(EncodeVop2Sdwa(0, 6, 0, 1));
	code.push_back(EncodeVop2(0x0f, 11, 249, 1));
	code.push_back(EncodeVop2Sdwa(0, 6, 1, 0));
	code.push_back(EncodeVop2(0x10, 12, 249, 1));
	code.push_back(EncodeVop2Sdwa(0, 6, 0, 1));

	code.push_back(EncodeVopc(0xc2, Vgpr(2), 2));
	code.push_back(EncodeVop2(0x29, 13, 249, 3));
	code.push_back(EncodeVop2Sdwa(2, 4));
	code.push_back(EncodeSMovB32(20, 106));

	code.push_back(EncodeVopc(0xc2, Vgpr(2), 2));
	code.push_back(EncodeVop2(0x2a, 14, 249, 3));
	code.push_back(EncodeVop2Sdwa(2, 4));
	code.push_back(EncodeSMovB32(21, 106));

	for (uint32_t i = 0; i < 5u; ++i) {
		AppendStoreVgpr(code, 10u + i, i);
	}
	AppendStoreSgprPair(code, 20, 5);

	OpcodeProgram test {.name = "VectorVop2SdwaRemainingTwins"};
	test.code = std::move(code);
	test.expected = {0xc0b00000u, 0xbfc00000u, 0x3fc00000u, 0xaaaa000cu,
									0xbbbbfff2u, 0u,          1u};
	test.wave_size = 32;
	return test;
}

}

void PortedOpcodeValues(const Gpu& gpu) {
	using namespace PortedOpcodeCases;
	for (const auto make: {ScalarSaveExecRemainingTwins, ScalarBfeI64, ScalarConditionalMoveB32,
	                       ScalarConditionalMoveImm32, VectorVopcCmpxConstAndU16RemainingTwins,
	                       VectorVop1SdwaRemainingTwins, VectorVop2SdwaRemainingTwins}) {
		auto test = make();
		test.code.push_back(0xbf810000u);
		alignas(256) std::array<uint32_t, 128> output;
		output.fill(0xdeadbeefu);
		Require(test.expected.size() <= output.size(), std::string(test.name) + ": output buffer is too small");
		std::ranges::copy(test.initial, output.begin());
		Dispatch dispatch {.name = test.name, .code = test.code, .threads = test.threads, .wave_size = test.wave_size};
		const auto descriptor = BufferDescriptor(output.data(), sizeof(output), 0, 0x30014000u | 0xfacu);
		std::ranges::copy(descriptor, dispatch.user_data.begin() + 12);
		Require(Run(gpu, dispatch), std::string(test.name) + ": dispatch did not run");
		for (size_t i = 0; i < test.expected.size(); ++i) {
			Check(output[i] == test.expected[i], std::string(test.name) + ": dword " +
			      std::to_string(i) + " is " + Hex(output[i]) + ", expected " + Hex(test.expected[i]));
		}
	}
}

}

uint32_t FloatBits(float value) {
	return std::bit_cast<uint32_t>(value);
}

uint32_t HalfBits(float value) {
	const auto bits = std::bit_cast<uint32_t>(value);
	const auto sign = (bits >> 16u) & 0x8000u;
	if (std::isnan(value)) return sign | 0x7e00u;
	const auto magnitude = std::fabs(value);
	if (magnitude >= 65520.0f) return sign | 0x7c00u;
	if (magnitude < 0.00006103515625f) {
		const auto scaled = std::nearbyint(magnitude * 16777216.0f);
		return sign | static_cast<uint32_t>(scaled);
	}
	int        exponent = 0;
	const auto fraction = std::frexp(magnitude, &exponent);
	auto       mantissa = static_cast<uint32_t>(std::nearbyint((fraction * 2.0f - 1.0f) * 1024.0f));
	auto       biased   = static_cast<uint32_t>(exponent - 1 + 15);
	if (mantissa == 1024u) {
		mantissa = 0u;
		++biased;
	}
	if (biased >= 31u) return sign | 0x7c00u;
	return sign | (biased << 10u) | mantissa;
}

float HalfToFloat(uint32_t half) {
	const auto sign     = (half & 0x8000u) != 0u ? -1.0f : 1.0f;
	const auto exponent = (half >> 10u) & 0x1fu;
	const auto mantissa = half & 0x3ffu;
	if (exponent == 31u) return mantissa != 0u ? std::numeric_limits<float>::quiet_NaN() : sign * std::numeric_limits<float>::infinity();
	if (exponent == 0u) return sign * std::ldexp(static_cast<float>(mantissa), -24);
	return sign * std::ldexp(static_cast<float>(mantissa + 1024u), static_cast<int>(exponent) - 25);
}

bool HalfIsNan(uint32_t half) {
	return (half & 0x7c00u) == 0x7c00u && (half & 0x3ffu) != 0u;
}

uint32_t ExpectedStoredComponent(const Recompiler::Format::BufferFormatInfo& info, uint32_t data, uint32_t data_bits) {
	using T          = Recompiler::Format::ComponentType;
	if (data_bits == 16u && info.type == T::Float && info.component_bits[0] == 16u) return data & 0xffffu;
	if (data_bits == 16u) {
		if (info.type == T::Uint) data &= 0xffffu;
		else if (info.type == T::Sint) data = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(data & 0xffffu)));
		else data = FloatBits(HalfToFloat(data & 0xffffu));
	}
	const auto bits  = info.component_bits[0];
	const auto mask  = bits == 32u ? 0xffffffffu : (1u << bits) - 1u;
	const auto real  = std::bit_cast<float>(data);
	const auto value = std::isnan(real) ? 0.0f : real;
	const auto upper = static_cast<float>((1u << (bits - ((info.type == T::Snorm || info.type == T::Sscaled) ? 1u : 0u))) - 1u);
	switch (info.type) {
		case T::Uint: return data & mask;
		case T::Sint: {
			if (bits == 32u) return data;
			const auto limit = (int64_t {1} << (bits - 1u)) - 1;
			return static_cast<uint32_t>(std::clamp<int64_t>(static_cast<int32_t>(data), -limit - 1, limit)) & mask;
		}
		case T::Float: return bits == 32u ? data : HalfBits(real);
		case T::Unorm: return static_cast<uint32_t>(std::nearbyint(std::clamp(value, 0.0f, 1.0f) * upper)) & mask;
		case T::Snorm:
			return static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(std::clamp(value, -1.0f, 1.0f) * upper))) & mask;
		case T::Uscaled: return static_cast<uint32_t>(std::clamp(value, 0.0f, upper)) & mask;
		case T::Sscaled: return static_cast<uint32_t>(static_cast<int32_t>(std::clamp(value, -upper - 1.0f, upper))) & mask;
		default: return 0u;
	}
}

std::vector<uint32_t> RoundingTies16(const Recompiler::Format::BufferFormatInfo& info) {
	using T = Recompiler::Format::ComponentType;
	std::vector<uint32_t> ties;
	if (info.type != T::Unorm && info.type != T::Snorm) return ties;
	const auto bits  = info.component_bits[0];
	const auto upper = static_cast<float>((1u << (bits - (info.type == T::Snorm ? 1u : 0u))) - 1u);
	for (uint32_t half = 0; half < 0x3c00u && ties.size() < 4u; ++half) {
		const auto product = HalfToFloat(half) * upper;
		const auto whole   = std::floor(product);
		if (product - whole == 0.5f && std::fmod(whole, 2.0f) == 0.0f && whole >= 2.0f)
			ties.push_back(info.type == T::Snorm && ties.size() % 2u == 1u ? half | 0x8000u : half);
	}
	return ties;
}

std::vector<uint32_t> RoundingTies(const Recompiler::Format::BufferFormatInfo& info) {
	using T = Recompiler::Format::ComponentType;
	std::vector<uint32_t> ties;
	if (info.type != T::Unorm && info.type != T::Snorm) return ties;
	const auto bits  = info.component_bits[0];
	const auto upper = static_cast<float>((1u << (bits - (info.type == T::Snorm ? 1u : 0u))) - 1u);
	for (uint32_t k = 2; k + 1u < static_cast<uint32_t>(upper) && ties.size() < 4u; k += 2u) {
		for (const float sign: {1.0f, -1.0f}) {
			if (sign < 0.0f && info.type == T::Unorm) continue;
			const auto value = sign * static_cast<float>((2.0 * k + 1.0) / (2.0 * upper));
			if (std::fabs(value * upper) == static_cast<float>(k) + 0.5f) ties.push_back(FloatBits(value));
		}
	}
	return ties;
}

void RuntimeFormatStores(const Gpu& gpu) {
	using F = Prospero::BufferFormat;
	constexpr std::array<std::array<uint32_t, 7>, 4> codes {{
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe0101000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe0141000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe0181000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe01c1000u, 0x80010201u, 0xbf810000u},
	}};
	constexpr std::array<uint32_t, 24> values {
	    0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u, 0x501502f9u, 0xd01502f9u, 0x3f000000u, 0xbf000000u,
	    0x3fc00000u, 0x43960000u, 0xc3960000u, 0x471c4000u, 40000u,       0xffff63c0u, 300u,        0xfffffed4u,
	    0x7fffffffu, 0x80000000u, 255u,        256u,        65535u,       65536u,      0xffffffffu, 0x00000001u};
	constexpr std::array formats {F::k8UInt,    F::k16UInt,    F::k32UInt,   F::k8SInt,     F::k16SInt,
	                              F::k32SInt,   F::k16Float,   F::k32Float,  F::k8UNorm,    F::k16UNorm,
	                              F::k8SNorm,   F::k16SNorm,   F::k8UScaled, F::k16UScaled, F::k8SScaled,
	                              F::k16SScaled, F::k16_16Float, F::k8_8_8_8UNorm, F::k32_32UInt, F::k8_8SNorm,
	                              F::k16_16_16_16SInt, F::k8_8_8_8UScaled, F::k11_11_10UInt, F::k10_10_10_2UInt};
	constexpr std::array<std::array<uint32_t, 7>, 4> codes16 {{
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe2101000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe2141000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe2181000u, 0x80010201u, 0xbf810000u},
	    {0x34020084u, 0xe0381000u, 0x80000201u, 0xbf8c3f70u, 0xe21c1000u, 0x80010201u, 0xbf810000u},
	}};
	constexpr uint32_t Lane = 16u;
	alignas(256) static std::array<uint32_t, Threads * 4u> input {};
	alignas(256) static std::array<uint8_t, Threads * Lane> natural_output {};
	alignas(256) static std::array<uint8_t, Threads * Lane> fallback_output {};
	alignas(256) static std::array<uint8_t, Threads * Lane> expected {};
	uint32_t ties_checked = 0;
	for (const auto format: formats) {
		for (const uint32_t data_bits: {32u, 16u}) {
		const auto info  = Recompiler::Format::GetFormatInfo(format);
		auto       pool  = std::vector<uint32_t>(values.begin(), values.end());
		auto       ties  = data_bits == 16u ? RoundingTies16(info) : RoundingTies(info);
		if (data_bits == 16u)
			for (auto& tie: ties) tie |= tie << 16u;
		pool.insert(pool.begin(), ties.begin(), ties.end());
		ties_checked += static_cast<uint32_t>(ties.size());
		for (uint32_t word = 0; word < input.size(); ++word) input[word] = pool[(word * 7u + word / pool.size()) % pool.size()];
		for (uint32_t word = 0; word < ties.size() && word < input.size(); ++word) {
			input[word * 4u]      = ties[word];
			input[word * 4u + 1u] = ties[word];
		}
		const auto word3 = 0xfacu | (static_cast<uint32_t>(format) << 12u) | (1u << 24u) | (3u << 28u);
		for (uint32_t components = 1; components <= 4u; ++components) {
			const auto name = std::string("runtime format store ") + std::to_string(static_cast<uint32_t>(format)) + " with " +
			                  std::to_string(components) + " component(s)" + (data_bits == 16u ? " of 16 bits" : "");
			expected.fill(0xa5u);
			const auto bytes = info.packed_bitfield ? 4u : info.component_bits[0] / 8u;
			const auto data_of = [&](uint32_t tid, uint32_t component) {
				if (component >= components) return std::pair<uint32_t, bool> {0u, false};
				if (data_bits == 32u) {
					const auto word = input[tid * 4u + component];
					return std::pair<uint32_t, bool> {word, std::isnan(std::bit_cast<float>(word))};
				}
				const auto word = input[tid * 4u + component / 2u];
				const auto half = (component & 1u) != 0u ? word >> 16u : word & 0xffffu;
				return std::pair<uint32_t, bool> {half, HalfIsNan(half)};
			};
			for (uint32_t tid = 0; tid < Threads; ++tid) {
				uint32_t packed = 0;
				for (uint32_t component = 0; component < info.component_count; ++component) {
					auto component_info = info;
					component_info.component_bits[0] = info.component_bits[component];
					const auto stored = ExpectedStoredComponent(component_info, data_of(tid, component).first, data_bits);
					if (info.packed_bitfield) {
						packed |= stored << info.component_bit_offset[component];
					} else {
						for (uint32_t byte = 0; byte < bytes; ++byte)
							expected[tid * Lane + component * bytes + byte] = static_cast<uint8_t>(stored >> (byte * 8u));
					}
				}
				if (info.packed_bitfield) {
					std::memcpy(expected.data() + tid * Lane, &packed, sizeof(packed));
				}
			}
			bool runtime_format = false;
			for (const bool fallback: {false, true}) {
				auto& output = fallback ? fallback_output : natural_output;
				output.fill(0xa5u);
				Dispatch dispatch;
				dispatch.name           = name.c_str();
				dispatch.code           = data_bits == 16u ? codes16[components - 1u] : codes[components - 1u];
				dispatch.threads        = Threads;
				dispatch.specialize_buffers = !fallback;
				dispatch.runtime_format = fallback ? &runtime_format : nullptr;
				dispatch.user_data =
				    TwoBuffers(BufferDescriptor(input.data(), Threads * 16u, 0u, 0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u)),
				               BufferDescriptor(output.data(), Threads * Lane, 0u, word3));
				Require(Run(gpu, dispatch), name + ": the dispatch did not run");
			}
			Check(runtime_format, name + ": the store reads the format at run time");
			uint32_t mismatches = 0;
			for (uint32_t byte = 0; byte < expected.size() && mismatches < 4u; ++byte) {
				const auto tid       = byte / Lane;
				const auto component = (byte % Lane) / std::max(bytes, 1u);
				const bool raw_half  = data_bits == 16u && component < info.component_count &&
				                      info.component_bits[component] == 16u;
				const bool nan_float = info.type == Recompiler::Format::ComponentType::Float && !raw_half &&
				                       component < info.component_count && data_of(tid, component).second;
				const bool same_paths     = natural_output[byte] == fallback_output[byte];
				const bool expected_value = nan_float || natural_output[byte] == expected[byte];
				if (same_paths && expected_value) continue;
				++mismatches;
				Check(false, name + ": byte " + std::to_string(byte) + " lane " + std::to_string(tid) + " input " +
				                 Hex(input[tid * 4u + std::min(component, 3u)]) + " natural " + Hex(natural_output[byte]) +
				                 " fallback " + Hex(fallback_output[byte]) + " expected " + Hex(expected[byte]));
			}
		}
		}
	}
	Check(ties_checked >= 16u, "rounding ties were found for the normalized formats");
}

void RuntimeFormatLoads16(const Gpu& gpu) {
	using F = Prospero::BufferFormat;
	constexpr std::array<uint32_t, 4> loads {0xe2001000u, 0xe2041000u, 0xe2081000u, 0xe20c1000u};
	constexpr std::array<uint32_t, 24> values {
	    0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u, 0x501502f9u, 0xd01502f9u, 0x3f000000u, 0xbf000000u,
	    0x3fc00000u, 0x43960000u, 0xc3960000u, 0x471c4000u, 40000u,       0xffff63c0u, 300u,        0xfffffed4u,
	    0x7fffffffu, 0x80000000u, 255u,        256u,        65535u,       65536u,      0xffffffffu, 0x00000001u};
	constexpr std::array formats {F::k8UInt,    F::k16UInt,    F::k32UInt,   F::k8SInt,     F::k16SInt,
	                              F::k32SInt,   F::k16Float,   F::k32Float,  F::k8UNorm,    F::k16UNorm,
	                              F::k8SNorm,   F::k16SNorm,   F::k8UScaled, F::k16UScaled, F::k8SScaled,
	                              F::k16SScaled, F::k16_16Float, F::k8_8_8_8UNorm, F::k32_32UInt, F::k8_8SNorm,
	                              F::k16_16_16_16SInt, F::k8_8_8_8UScaled, F::k32_32_32_32Float};
	alignas(256) static std::array<uint32_t, Threads * 4u> input {};
	alignas(256) static std::array<uint32_t, Threads * 4u> natural_output {};
	alignas(256) static std::array<uint32_t, Threads * 4u> fallback_output {};
	for (uint32_t word = 0; word < input.size(); ++word) input[word] = values[(word * 7u + word / values.size()) % values.size()];
	for (const auto format: formats) {
		const auto word3 = 0xfacu | (static_cast<uint32_t>(format) << 12u) | (1u << 24u) | (3u << 28u);
		for (uint32_t components = 1; components <= 4u; ++components) {
			const auto name = std::string("runtime format load ") + std::to_string(static_cast<uint32_t>(format)) + " of " +
			                  std::to_string(components) + " 16-bit component(s)";
			const std::array<uint32_t, 8> code {0x34020084u, 0x7e060280u, loads[components - 1u], 0x80000201u,
			                                    0xbf8c3f70u, 0xe0741000u, 0x80010201u, 0xbf810000u};
			bool runtime_read = false;
			for (const bool fallback: {false, true}) {
				auto& output = fallback ? fallback_output : natural_output;
				output.fill(0xdeadbeefu);
				Dispatch dispatch;
				dispatch.name         = name.c_str();
				dispatch.code         = code;
				dispatch.threads      = Threads;
				dispatch.specialize_buffers = !fallback;
				dispatch.runtime_read = fallback ? &runtime_read : nullptr;
				dispatch.user_data    = TwoBuffers(BufferDescriptor(input.data(), Threads * 16u, 0u, word3),
				                                   BufferDescriptor(output.data(), Threads * 16u, 0u,
				                                                    0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u)));
				Require(Run(gpu, dispatch), name + ": the dispatch did not run");
			}
			Check(runtime_read, name + ": the load reads the format at run time");
			uint32_t mismatches = 0;
			for (uint32_t word = 0; word < natural_output.size() && mismatches < 4u; ++word) {
				if (natural_output[word] == fallback_output[word]) continue;
				++mismatches;
				Check(false, name + ": word " + std::to_string(word) + " natural " + Hex(natural_output[word]) + " fallback " +
				                 Hex(fallback_output[word]));
			}
		}
	}
}

void RuntimeSwizzledAddressing(const Gpu& gpu) {
	using F = Prospero::BufferFormat;
	constexpr std::array<uint32_t, 10> raw_load {0x34040082u, 0x3604048cu, 0x7e020300u, 0xe0303004u, 0x80000301u,
	                                             0x34080082u, 0xbf8c3f70u, 0xe0701000u, 0x80010304u, 0xbf810000u};
	constexpr std::array<uint32_t, 10> format_load {0x34040082u, 0x3604048cu, 0x7e020300u, 0xe0043004u, 0x80000301u,
	                                                0x340a0083u, 0xbf8c3f70u, 0xe0741000u, 0x80010305u, 0xbf810000u};
	constexpr std::array<uint32_t, 10> format_store {0x34040082u, 0x3604048cu, 0x7e020300u, 0x340a0083u, 0xe0341000u,
	                                                 0x80000305u, 0xbf8c3f70u, 0xe0143004u, 0x80010301u, 0xbf810000u};
	struct Shape {
		uint32_t stride;
		bool     swizzle;
		uint32_t index_stride;
		bool     add_tid;
		uint32_t oob;
		uint32_t records;
	};
	constexpr std::array shapes {
	    Shape {16u, false, 0u, false, 0u, 4096u}, Shape {16u, true, 0u, false, 0u, 4096u},
	    Shape {16u, true, 1u, false, 0u, 4096u},  Shape {16u, true, 2u, false, 0u, 4096u},
	    Shape {16u, true, 3u, false, 0u, 4096u},  Shape {12u, true, 1u, false, 3u, 4096u},
	    Shape {16u, true, 2u, true, 0u, 4096u},   Shape {16u, false, 0u, true, 1u, 4096u},
	    Shape {16u, true, 1u, false, 0u, 40u},    Shape {8u, false, 0u, false, 0u, 40u},
	    Shape {20u, true, 3u, true, 3u, 100u},    Shape {4u, true, 2u, false, 1u, 4096u},
	};
	alignas(256) static std::array<uint32_t, 32768> memory {};
	alignas(256) static std::array<uint32_t, 32768> natural_output {};
	alignas(256) static std::array<uint32_t, 32768> runtime_output {};
	const auto sharp = [](const void* data, const Shape& shape, F format) {
		auto words = BufferDescriptor(data, shape.records, shape.stride,
		                              0xfacu | (static_cast<uint32_t>(format) << 12u) | (shape.index_stride << 21u) |
		                                  (shape.add_tid ? 1u << 23u : 0u) | (1u << 24u) | (shape.oob << 28u));
		if (shape.swizzle) words[1] |= 1u << 31u;
		return words;
	};
	const auto linear = [](const void* data) {
		return BufferDescriptor(data, static_cast<uint32_t>(memory.size() * 4u), 0u,
		                        0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u));
	};
	for (uint32_t kind = 0; kind < 3u; ++kind) {
		for (uint32_t index = 0; index < shapes.size(); ++index) {
			const auto& shape = shapes[index];
			const auto  name  = std::string(kind == 0u ? "run-time swizzled raw load" : kind == 1u ? "run-time swizzled format load"
			                                                                                       : "run-time swizzled format store") +
			                  " shape " + std::to_string(index);
			for (const bool runtime: {false, true}) {
				for (uint32_t word = 0; word < memory.size(); ++word) memory[word] = word * 0x9e3779b1u ^ (word << 7u);
				auto& output = runtime ? runtime_output : natural_output;
				output.fill(0xdeadbeefu);
				Dispatch dispatch;
				dispatch.name               = name.c_str();
				dispatch.code               = kind == 0u ? std::span<const uint32_t>(raw_load)
				                              : kind == 1u ? std::span<const uint32_t>(format_load)
				                                           : std::span<const uint32_t>(format_store);
				dispatch.threads            = Threads;
				dispatch.specialize_buffers = !runtime;
				const auto format = kind == 0u ? F::k32UInt : F::k16_16UNorm;
				dispatch.user_data = kind == 2u ? TwoBuffers(linear(memory.data()), sharp(output.data(), shape, format))
				                                : TwoBuffers(sharp(memory.data(), shape, format), linear(output.data()));
				Require(Run(gpu, dispatch), name + ": the dispatch did not run");
			}
			uint32_t mismatches = 0;
			for (uint32_t word = 0; word < natural_output.size() && mismatches < 4u; ++word) {
				if (natural_output[word] == runtime_output[word]) continue;
				++mismatches;
				Check(false, name + ": word " + std::to_string(word) + " specialized " + Hex(natural_output[word]) +
				                 " run-time " + Hex(runtime_output[word]));
			}
		}
	}
}

void RuntimeFeedingStrides(const Gpu& gpu) {
	constexpr std::array<uint32_t, 12> code {0xf4280400u, 0xfa000000u, 0x34080083u, 0xbf8cc07fu, 0xe0302010u, 0x80000100u,
	                                         0xe0302000u, 0x80040200u, 0xbf8c3f70u, 0xe0741000u, 0x80010104u, 0xbf810000u};
	struct Shape {
		uint32_t stride;
		bool     swizzle;
		uint32_t index_stride;
		bool     add_tid;
		uint32_t oob;
		uint32_t records;
	};
	constexpr std::array table {
	    Shape {20u, false, 0u, false, 0u, 40u},  Shape {24u, false, 0u, false, 0u, 50u},
	    Shape {0u, false, 0u, false, 0u, 4096u}, Shape {0u, false, 0u, false, 3u, 64u},
	    Shape {32u, true, 1u, false, 0u, 64u},   Shape {16u, false, 0u, true, 1u, 4096u},
	    Shape {28u, false, 0u, false, 3u, 30u},  Shape {12u, true, 3u, true, 3u, 100u},
	};
	constexpr std::array<std::array<uint32_t, 3>, 3> elements {{{4u, 0u, 64u}, {8u, 0u, 30u}, {12u, 0u, 64u}}};
	alignas(256) static std::array<uint32_t, 32768> feeding {};
	alignas(256) static std::array<uint32_t, 4096>  element_words {};
	alignas(256) static std::array<uint32_t, Threads * 2u> natural_output {};
	alignas(256) static std::array<uint32_t, Threads * 2u> runtime_output {};
	const auto word3 = [](uint32_t oob, uint32_t index_stride, bool add_tid) {
		return 0xfacu | (20u << 12u) | (index_stride << 21u) | (add_tid ? 1u << 23u : 0u) | (1u << 24u) | (oob << 28u);
	};
	for (uint32_t word = 0; word < element_words.size(); ++word) element_words[word] = 0x51ed0000u ^ (word * 0x2545f491u);
	SharedModule shared;
	for (uint32_t index = 0; index < table.size(); ++index) {
		const auto& shape   = table[index];
		const auto& element = elements[index % elements.size()];
		const auto  name    = "run-time strides of a buffer that feeds a descriptor, shape " + std::to_string(index);
		for (uint32_t word = 0; word < feeding.size(); ++word) feeding[word] = word * 0x9e3779b1u ^ (word << 9u) ^ index;
		const auto child = BufferDescriptor(element_words.data(), element[2], element[0], word3(element[1], 0u, false));
		std::ranges::copy(child, feeding.begin());
		auto root =
		    BufferDescriptor(feeding.data(), shape.records, shape.stride, word3(shape.oob, shape.index_stride, shape.add_tid));
		if (shape.swizzle) root[1] |= 1u << 31u;
		std::array<uint32_t, UserDataDwords> user {};
		std::ranges::copy(root, user.begin());
		for (auto* output: {&natural_output, &runtime_output}) {
			output->fill(0xdeadbeefu);
			const bool runtime = output == &runtime_output;
			std::ranges::copy(BufferDescriptor(output->data(), static_cast<uint32_t>(output->size() * 4u), 0u, word3(3u, 0u, false)),
			                  user.begin() + 4);
			Dispatch dispatch;
			dispatch.name               = name.c_str();
			dispatch.code               = code;
			dispatch.threads            = Threads;
			dispatch.user_data          = user;
			dispatch.read_memory        = true;
			dispatch.scalar_reads_feed  = true;
			dispatch.specialize_buffers = !runtime;
			dispatch.shared             = runtime ? &shared : nullptr;
			Require(Run(gpu, dispatch), name + ": the dispatch did not run");
		}
		uint32_t mismatches = 0;
		for (uint32_t word = 0; word < natural_output.size() && mismatches < 4u; ++word) {
			if (natural_output[word] == runtime_output[word]) continue;
			++mismatches;
			Check(false, name + ": word " + std::to_string(word) + " specialized " + Hex(natural_output[word]) + " run-time " +
			                 Hex(runtime_output[word]));
		}
		for (uint32_t tid = 0; tid < Threads; ++tid) {
			const auto* lane = &runtime_output[tid * 2u];
			const bool linear = !shape.swizzle && !shape.add_tid && shape.oob == 0u && shape.stride >= 20u;
			if (linear) {
				const auto expected = tid < shape.records ? feeding[(tid * shape.stride + 16u) / 4u] : 0u;
				Check(lane[0] == expected, name + ": thread " + std::to_string(tid) + " read " + Hex(lane[0]) +
				                               " from the feeding buffer, expected " + Hex(expected));
			}
			const auto element_word = tid < element[2] ? element_words[tid * element[0] / 4u] : 0u;
			Check(lane[1] == element_word, name + ": thread " + std::to_string(tid) + " read " + Hex(lane[1]) +
			                                   " through the fed descriptor, expected " + Hex(element_word));
		}
	}
	Check(!shared.specialization.buffers.empty() &&
	          std::ranges::all_of(shared.specialization.buffers,
	                              [](const auto& buffer) {
		                              return (buffer.packed_stride & Recompiler::IR::RuntimeBufferAddressing) != 0u;
	                              }),
	      "run-time strides of a buffer that feeds a descriptor: a buffer of the shared module keeps its stride in the key");
	Check(shared.compiles == 1u, "run-time strides of a buffer that feeds a descriptor: " + std::to_string(shared.compiles) +
	                                 " modules for " + std::to_string(table.size()) + " shapes");
	std::printf("%s: one module served %zu buffer shapes that feed a descriptor\n", Name, table.size());
}

void DirectImageBanks(const Gpu& gpu) {
	using F = Prospero::BufferFormat;
	constexpr std::array<uint32_t, 8> load {0x7e000280u, 0x7e020280u, 0xf0001f08u, 0x00000200u,
	                                        0xbf8c3f70u, 0xe0780000u, 0x80020200u, 0xbf810000u};
	constexpr std::array<uint32_t, 8> sample {0x7e0002f0u, 0x7e0202f0u, 0xf0800f08u, 0x00600200u,
	                                          0xbf8c3f70u, 0xe0780000u, 0x80020200u, 0xbf810000u};
	alignas(256) static std::array<uint32_t, 4> natural_output {};
	alignas(256) static std::array<uint32_t, 4> fallback_output {};
	const auto texture = [](F format, uint32_t type = 9u, uint32_t swizzle = Recompiler::IR::ShaderImageIdentitySwizzle) {
		std::array<uint32_t, 8> words {0x100u, (static_cast<uint32_t>(format) << 20u) | (3u << 30u), 15u,
		                               (swizzle & 0xfffu) | (type << 28u)};
		return words;
	};
	const auto user_data = [&](F format, std::array<uint32_t, 4>& output, uint32_t type = 9u) {
		std::array<uint32_t, UserDataDwords> words {};
		const auto image  = texture(format, type);
		const auto buffer = BufferDescriptor(output.data(), 16u, 0u, 0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u));
		std::copy(image.begin(), image.end(), words.begin());
		std::copy(buffer.begin(), buffer.end(), words.begin() + 8);
		return words;
	};
	struct Case {
		const char* access;
		std::span<const uint32_t> code;
		F first;
		F live;
		uint32_t arm;
		uint32_t bits;
	};
	const std::array<Case, 14> cases {{
	    {"load", load, F::k32Float, F::k32Float, 0u, 0u},
	    {"load", load, F::k32Float, F::k32UInt, 1u, 0u},
	    {"load", load, F::k32Float, F::k32SInt, 2u, 0u},
	    {"load", load, F::k32UInt, F::k32Float, 0u, 0u},
	    {"load", load, F::k32UInt, F::k32SInt, 2u, 0u},
	    {"load", load, F::k32SInt, F::k32UInt, 1u, 0u},
	    {"load", load, F::k32SInt, F::k32Float, 0u, 0u},
	    {"sample", sample, F::k32Float, F::k32Float, 0u, 0u},
	    {"sample", sample, F::k32Float, F::k32UInt, 1u, 0u},
	    {"sample", sample, F::k32UInt, F::k32Float, 0u, 0u},
	    {"sample", sample, F::k32SInt, F::k32UInt, 1u, 0u},
	    {"sample", sample, F::k32Float, F::k8Srgb, 0u, Recompiler::IR::ImageBankSrgb8},
	    {"sample", sample, F::k8Srgb, F::k32Float, 0u, 0u},
	    {"sample", sample, F::k8Srgb, F::k8Srgb, 0u, Recompiler::IR::ImageBankSrgb8},
	}};
	for (const auto& entry: cases) {
		const auto name = std::string("direct image bank, ") + entry.access + " " +
		                  std::to_string(static_cast<uint32_t>(entry.live)) + " on a fallback built from " +
		                  std::to_string(static_cast<uint32_t>(entry.first));
		natural_output.fill(0xdeadbeefu);
		fallback_output.fill(0xdeadbeefu);
		const auto first = user_data(entry.first, fallback_output);
		Dispatch natural;
		natural.name           = name.c_str();
		natural.code           = entry.code;
		natural.threads        = WaveSize;
		natural.class_textures = true;
		natural.user_data      = user_data(entry.live, natural_output);
		Require(Run(gpu, natural), name + ": the natural variant did not run");
		uint32_t bank     = UINT32_MAX;
		auto     fallback = natural;
		fallback.user_data     = user_data(entry.live, fallback_output);
		fallback.fallback_from = &first;
		fallback.bank          = &bank;
		Require(Run(gpu, fallback), name + ": the fallback variant did not run");
		const auto word = entry.arm | entry.bits | (Recompiler::IR::ShaderImageIdentitySwizzle << Recompiler::IR::ImageBankSwizzleShift);
		Check(bank == word, name + ": the dispatch takes bank word " + Hex(word) + ", not " + Hex(bank));
		Check(natural_output == fallback_output && natural_output[0] != 0xdeadbeefu,
		      name + ": natural " + Hex(natural_output[0]) + " " + Hex(natural_output[3]) + " fallback " +
		          Hex(fallback_output[0]) + " " + Hex(fallback_output[3]));
	}
	{
		const auto name  = std::string("direct image bank, a cube descriptor on a 2D instruction");
		const auto first = user_data(F::k32Float, fallback_output);
		Dispatch   fallback;
		fallback.name           = name.c_str();
		fallback.code           = load;
		fallback.threads        = WaveSize;
		fallback.class_textures = true;
		fallback.user_data      = user_data(F::k32Float, fallback_output, 11u);
		fallback.fallback_from  = &first;
		bool refused            = false;
		fallback.refused        = &refused;
		Run(gpu, fallback);
		Check(refused, name + ": the fallback refuses a kind it has no arm for");
	}
	constexpr std::array<uint32_t, 8> copy {0x7e000280u, 0x7e020280u, 0xf0001f08u, 0x00000200u,
	                                        0xbf8c3f70u, 0xf0201f08u, 0x00020200u, 0xbf810000u};
	const auto two_roots = [&](F source, F target) {
		std::array<uint32_t, UserDataDwords> words {};
		const auto a = texture(source);
		const auto b = texture(target);
		std::copy(a.begin(), a.end(), words.begin());
		std::copy(b.begin(), b.end(), words.begin() + 8);
		return words;
	};
	const auto first_pair = two_roots(F::k32Float, F::k32Float);
	const std::array<std::pair<F, F>, 4> pairs {{{F::k32Float, F::k32UInt}, {F::k32UInt, F::k32UInt},
	                                             {F::k32SInt, F::k32UInt}, {F::k32Float, F::k32Float}}};
	for (const auto& [source, target]: pairs) {
		const auto name = std::string("two direct image banks, ") + std::to_string(static_cast<uint32_t>(source)) + " into " +
		                  std::to_string(static_cast<uint32_t>(target));
		std::vector<std::pair<uint32_t, uint32_t>> natural_texels;
		std::vector<std::pair<uint32_t, uint32_t>> fallback_texels;
		Dispatch natural;
		natural.name           = name.c_str();
		natural.code           = copy;
		natural.threads        = WaveSize;
		natural.class_textures = true;
		natural.user_data      = two_roots(source, target);
		natural.storage_texels = &natural_texels;
		Require(Run(gpu, natural), name + ": the natural variant did not run");
		auto fallback           = natural;
		fallback.fallback_from  = &first_pair;
		fallback.storage_texels = &fallback_texels;
		Require(Run(gpu, fallback), name + ": the fallback variant did not run");
		Check(natural_texels.size() == 1u && fallback_texels.size() == 2u, name + ": one storage image per class");
		if (natural_texels.size() != 1u) continue;
		uint32_t written = 0;
		for (const auto& [kind, texel]: fallback_texels) {
			if (kind == natural_texels.front().first) {
				Check(texel == natural_texels.front().second && texel != 0u,
				      name + ": natural " + Hex(natural_texels.front().second) + " fallback " + Hex(texel));
				++written;
			} else {
				Check(texel == 0u, name + ": the arm of the other class was written: " + Hex(texel));
			}
		}
		Check(written == 1u, name + ": the fallback wrote the image of the dispatch's class");
	}
	constexpr std::array<uint32_t, 10> store {0x7e000280u, 0x7e020280u, 0x7e0402ffu, 0x40490fdbu, 0x7e060280u,
	                                          0x7e080280u, 0x7e0a02f2u, 0xf0201f08u, 0x00000200u, 0xbf810000u};
	const auto storage_data = [&](F format, uint32_t swizzle = Recompiler::IR::ShaderImageIdentitySwizzle) {
		std::array<uint32_t, UserDataDwords> words {};
		const auto image = texture(format, 9u, swizzle);
		std::copy(image.begin(), image.end(), words.begin());
		return words;
	};
	constexpr uint32_t SwapAlphaToRedSwizzle = 7u | (5u << 3u) | (6u << 6u) | (4u << 9u);
	bool               checked_storage_spirv = false;
	for (const auto first_format: {F::k32Float, F::k32UInt}) {
		const auto first_storage = storage_data(first_format);
		for (const auto& [swizzle, expected_texel]:
		     std::array<std::pair<uint32_t, uint32_t>, 2> {{{Recompiler::IR::ShaderImageIdentitySwizzle, 0x40490fdbu},
		                                                    {SwapAlphaToRedSwizzle, 0x3f800000u}}}) {
			for (const auto& [format, arm]: std::array<std::pair<F, uint32_t>, 2> {{{F::k32Float, 0u}, {F::k32UInt, 1u}}}) {
				const auto name = std::string("direct storage image bank, format ") +
				                  std::to_string(static_cast<uint32_t>(format)) + " swizzle " + Hex(swizzle) +
				                  " on a fallback built from " + std::to_string(static_cast<uint32_t>(first_format));
				std::vector<std::pair<uint32_t, uint32_t>> natural_texels;
				std::vector<std::pair<uint32_t, uint32_t>> fallback_texels;
				std::vector<uint32_t>                      fallback_spirv;
				Dispatch natural;
				natural.name           = name.c_str();
				natural.code           = store;
				natural.threads        = WaveSize;
				natural.class_textures = true;
				natural.user_data      = storage_data(format, swizzle);
				natural.storage_texels = &natural_texels;
				Require(Run(gpu, natural), name + ": the natural variant did not run");
				uint32_t bank     = UINT32_MAX;
				auto     fallback = natural;
				if (swizzle == Recompiler::IR::ShaderImageIdentitySwizzle) {
					fallback.fallback_from = &first_storage;
				} else {
					fallback.compute_bank = true;
				}
				fallback.bank           = &bank;
				fallback.storage_texels = &fallback_texels;
				fallback.spirv          = &fallback_spirv;
				Require(Run(gpu, fallback), name + ": the fallback variant did not run");
				if (!checked_storage_spirv) {
					checked_storage_spirv = true;
					constexpr uint32_t IdentityShifted =
					    Recompiler::IR::ShaderImageIdentitySwizzle << Recompiler::IR::ImageBankSwizzleShift;
					uint32_t identity_const_id = 0u;
					uint32_t identity_compares = 0u;
					uint32_t bitfield_extracts = 0u;
					for (size_t offset = 5u; offset < fallback_spirv.size();) {
						const uint32_t word  = fallback_spirv[offset];
						const auto     op    = static_cast<spv::Op>(word & 0xffffu);
						const uint32_t count = word >> 16u;
						Require(count > 0u && offset + count <= fallback_spirv.size(),
						        name + ": malformed SPIR-V word stream");
						if (op == spv::OpConstant && count == 4u && fallback_spirv[offset + 3u] == IdentityShifted) {
							identity_const_id = fallback_spirv[offset + 2u];
						} else if (op == spv::OpIEqual && count == 5u && identity_const_id != 0u &&
						           (fallback_spirv[offset + 3u] == identity_const_id ||
						            fallback_spirv[offset + 4u] == identity_const_id)) {
							++identity_compares;
						} else if (op == spv::OpBitFieldUExtract) {
							++bitfield_extracts;
						}
						offset += count;
					}
					Check(identity_compares == 2u,
					      name + ": expected 2 identity-swizzle fast-path checks, got " +
					          std::to_string(identity_compares));
					Check(bitfield_extracts <= 8u,
					      name + ": expected hoisted banked swizzle extracts (<= 8), got " +
					          std::to_string(bitfield_extracts));
				}
				const auto word = arm | (swizzle << Recompiler::IR::ImageBankSwizzleShift);
				Check(bank == word, name + ": the dispatch takes bank word " + std::to_string(word) + ", not " + std::to_string(bank));
				Check(natural_texels.size() == 1u && fallback_texels.size() == 2u, name + ": one storage image per class");
				if (natural_texels.size() != 1u) continue;
				uint32_t written = 0;
				for (const auto& [kind, texel]: fallback_texels) {
					if (kind == natural_texels.front().first) {
						Check(texel == natural_texels.front().second && texel == expected_texel,
						      name + ": natural " + Hex(natural_texels.front().second) + " fallback " + Hex(texel));
						++written;
					} else {
						Check(texel == 0u, name + ": the arm of the other class was written: " + Hex(texel));
					}
				}
				Check(written == 1u, name + ": the fallback wrote the image of the dispatch's class");
			}
		}
	}
}

alignas(256) constexpr std::array<uint32_t, 31> TableLoopCode {
    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
};

constexpr uint32_t TableLanes      = 64u;
constexpr uint32_t TableTextures   = 3u;
constexpr uint32_t TableFormat8888 = 56u;
constexpr uint32_t TableLimit      = 4096u;

alignas(256) std::array<uint8_t, TableTextures * 0x100u> g_table_texels {};
alignas(256) std::array<uint32_t, 0x80u>                  g_tables {};
alignas(256) std::array<uint32_t, TableLanes * 4u>        g_table_output {};

constexpr uint32_t WideTableEntries = 131072u;
constexpr std::array<std::pair<uint32_t, uint32_t>, 3> WideTableTextures {{{7u, 0u}, {65541u, 1u}, {131071u, 2u}}};
alignas(256) std::array<uint32_t, WideTableEntries * 8u> g_wide_table {};

struct RefusingImageHeap final: Recompiler::IR::ImageHeapSource {
	bool Acquire(const Recompiler::IR::ImageHeapRequest&, Recompiler::IR::ImageHeapView&) override { return false; }
};

struct FixedKindHeap final: Recompiler::IR::ImageHeapSource {
	bool     fixed = true;
	uint64_t count = 0;
	bool Acquire(const Recompiler::IR::ImageHeapRequest& request, Recompiler::IR::ImageHeapView& view) override {
		fixed = fixed && !request.table && request.fixed_kinds.size() == 3u;
		count = std::max(count, request.count);
		view  = {.slots = 0x1000u, .slot_count = static_cast<uint32_t>(request.size / 4u)};
		return true;
	}
};

bool ComputeTableOnHeap(Recompiler::IR::ResourcePlan& plan, std::span<const uint32_t> user, uint64_t* count = nullptr) {
	FixedKindHeap                          heap;
	const Recompiler::IR::SrtRuntime       runtime {.user_data = user, .read_specialization_memory = ReadHostMemory,
	                                                .image_heap = &heap};
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	const bool built = Recompiler::IR::MaterializeResources(plan, runtime, snapshot, specialization);
	if (count != nullptr) *count = heap.count;
	return built && heap.fixed &&
	       snapshot.image_tables.empty() && !specialization.images.empty() &&
	       std::ranges::all_of(specialization.images, [](const auto& image) { return image.heap && image.table_capacity == 0u; });
}

bool ReadHostMemory(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0u) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(static_cast<uintptr_t>(address)), values.size_bytes());
	return true;
}

std::array<uint32_t, 8> TableTexture(uint32_t texture) {
	const auto base = reinterpret_cast<uintptr_t>(g_table_texels.data() + texture * 0x100u) >> 8u;
	return {static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffu) | (TableFormat8888 << 20u) | (3u << 30u),
	        15u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
}

std::array<uint32_t, UserDataDwords> TableUserData(std::span<const uint32_t> entries) {
	std::fill(g_tables.begin(), g_tables.end(), 0u);
	g_tables[0x40u] = 0x12u;
	std::fill(g_table_output.begin(), g_table_output.end(), 0u);
	for (uint32_t entry = 0; entry < entries.size(); ++entry) {
		const auto descriptor = TableTexture(entries[entry]);
		std::copy(descriptor.begin(), descriptor.end(), g_table_output.begin() + entry * 8u);
	}
	const auto address = reinterpret_cast<uintptr_t>(g_tables.data());
	std::array<uint32_t, UserDataDwords> user {};
	user[0] = static_cast<uint32_t>(address);
	user[1] = static_cast<uint32_t>(address >> 32u);
	user[2] = static_cast<uint32_t>(entries.size());
	const auto output = BufferDescriptor(g_table_output.data(), TableLanes * 16u, 0u,
	                                     0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u));
	std::copy(output.begin(), output.end(), user.begin() + 4);
	return user;
}

std::array<uint32_t, UserDataDwords> WideTableUserData() {
	auto user = TableUserData({});
	std::fill(g_wide_table.begin(), g_wide_table.end(), 0u);
	for (const auto [entry, texture]: WideTableTextures) {
		const auto descriptor = TableTexture(texture);
		std::copy(descriptor.begin(), descriptor.end(), g_wide_table.begin() + entry * 8u);
	}
	user[2] = WideTableEntries;
	const auto table = BufferDescriptor(g_wide_table.data(), WideTableEntries * 32u, 0u,
	                                    0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u));
	std::copy(table.begin(), table.end(), user.begin() + 4);
	return user;
}

HostBuffer PrepareDispatchExtent(const Gpu& gpu, const Recompiler::IR::Bindings& layout,
                                 std::vector<uint32_t>& shader_data) {
	HostBuffer extent_buffer;
	if (layout.dispatch_thread_dword == Recompiler::IR::PushData::NoStart) return extent_buffer;
	extent_buffer = CreateHostBuffer(gpu, 16u, vk::BufferUsageFlagBits::eStorageBuffer |
	                                               vk::BufferUsageFlagBits::eShaderDeviceAddress);
	const std::array<uint32_t, 4> extent {0u, 1u, 1u, 0u};
	std::memcpy(extent_buffer.mapped, extent.data(), sizeof(extent));
	vk::BufferDeviceAddressInfo address_info;
	address_info.buffer      = extent_buffer.buffer;
	const uint64_t address   = gpu.device.getBufferAddress(address_info);
	const uint32_t direct[3] = {0u, 0u, 0u};
	Recompiler::IR::WriteDispatchExtent(shader_data.data() + layout.dispatch_thread_dword, direct, address);
	return extent_buffer;
}

void RuntimeImageTables(const Gpu& gpu, bool wide = false) {
	const std::string label = wide ? "run-time image table of 131072 entries" : "run-time image tables";
	vk::PhysicalDeviceVulkan12Features supported12;
	vk::PhysicalDeviceFeatures2        supported;
	supported.pNext = &supported12;
	gpu.physical.getFeatures2(&supported);
	if (!supported12.runtimeDescriptorArray || !supported12.descriptorBindingVariableDescriptorCount ||
	    !supported12.descriptorBindingPartiallyBound) {
		std::printf("%s: %s: skipped, %s has no variable count descriptor arrays\n", Name, label.c_str(), gpu.name.c_str());
		return;
	}
	constexpr std::array<uint32_t, 2> first_entries {0u, 1u};
	constexpr std::array<uint32_t, 4> entries {2u, 0u, 1u, 1u};
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = TableLanes;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = WaveSize;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1;
	const auto first_user = wide ? WideTableUserData() : TableUserData(first_entries);
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = WaveSize;
	options.user_data_base     = 0u;
	options.shader_hash        = 0x7ab1eu;
	options.dump_ir            = false;
	options.user_data          = first_user;
	options.input_info.compute = &compute;
	const auto source     = Recompiler::PrepareShaderSource(TableLoopCode, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const bool lane_local = translated.program.lane_local;
	auto       plan       = Recompiler::IR::ExtractResourcePlan(translated.program);
	Require(plan.info.images.size() == 1u && !plan.info.buffers.empty() &&
	            plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor.has_value(),
	        label + ": the program reads one image through a descriptor table");
	auto& indirect        = *plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect.table_source = plan.info.buffers.front().source;
	indirect.table_array  = true;
	indirect.table_mask   = wide ? WideTableEntries * 32u - 1u : 0x7fu;
	indirect.table_offset = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;
	uint64_t heap_entries = 0;
	Require(ComputeTableOnHeap(plan, first_user, &heap_entries), label + ": a compute table reads the image heap");
	Require(!wide || heap_entries == WideTableEntries,
	        label + ": the image heap is asked for every entry of the table, not " + std::to_string(heap_entries));
	plan.stage = ShaderType::Pixel;
	Recompiler::IR::SetRuntimeImageTableLimit(TableLimit);
	Recompiler::IR::ConfigureRecompiler();
	RefusingImageHeap                      heap;
	const Recompiler::IR::SrtRuntime       first {.user_data = first_user, .read_specialization_memory = ReadHostMemory,
	                                              .image_heap = &heap};
	Recompiler::IR::ResourceSnapshot       first_snapshot, snapshot;
	Recompiler::IR::ResourceSpecialization fallback, natural;
	const bool first_built = Recompiler::IR::MaterializeFallbackResources(plan, first, first_snapshot, fallback);
	const auto user        = wide ? first_user : TableUserData(entries);
	const Recompiler::IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadHostMemory, .image_heap = &heap};
	const bool built = first_built && Recompiler::IR::MaterializeFallbackResources(plan, runtime, snapshot, natural);
	Recompiler::IR::SetRuntimeImageTableLimit(0u);
	plan.stage = ShaderType::Compute;
	Require(built && fallback.images.size() == 1u && fallback.images[0].table_capacity == Recompiler::IR::RuntimeTableCapacity,
	        label + ": the graphics fallback reads its table from a run-time sized array");
	Require(natural == fallback, label + ": a longer table keeps the run-time sized variant");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, fallback, 0u);
	RequireValid(compiled.spirv, label);
	const auto info   = std::move(compiled.program).TakeCompiledInfo();
	const auto& layout = info.bindings;
	Require(layout.UsesRuntimeTables() && layout.UsesPushData(), label + ": the module reads base words");
	const auto subgroup32 = ComputeSubgroup32(gpu, TableLanes);
	if (!lane_local && subgroup32 == Subgroup32::Unavailable) {
		std::printf("%s: %s: skipped, the program needs a 32-lane compute subgroup\n", Name, label.c_str());
		return;
	}
	std::vector<Recompiler::IR::RuntimeTableRange> ranges;
	const auto live_slots = Recompiler::IR::RuntimeTableRanges(info.info.images, snapshot, ranges);
	Require(live_slots == TableTextures + 1u && ranges.size() == 1u, label + ": one range of the live slots");

	auto* output = wide ? g_wide_table.data() : g_table_output.data();
	std::fill_n(output, TableLanes * 4u, 0xdeadbeefu);
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = user[info.info.user_data_registers[i] - info.user_data_base];
	}
	const auto buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	std::vector<HostBuffer> buffers(buffer_count);
	std::vector<void*>      targets(buffer_count, nullptr);
	for (uint32_t i = 0; i < info.info.buffers.size(); i++) {
		const auto index = info.info.buffers[i].descriptor_index;
		if (index == UINT32_MAX) continue;
		ShaderBufferResource descriptor;
		std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
		auto*      host  = reinterpret_cast<void*>(static_cast<uintptr_t>(descriptor.Base48()));
		const auto bytes = descriptor.GetSize();
		buffers[index]   = CreateHostBuffer(gpu, bytes);
		targets[index]   = host;
		std::memcpy(buffers[index].mapped, host, bytes);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(bytes);
	}
	Require(Recompiler::IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        label + ": the snapshot gives the table positions");
	for (const auto& range: ranges) shader_data[layout.RuntimeTableDword() + range.root] = range.base;
	HostBuffer extent_buffer = PrepareDispatchExtent(gpu, layout, shader_data);
	Recompiler::IR::PushData push;
	std::ranges::copy(shader_data, push.dwords.begin() + layout.push_data_start_dword);

	std::vector<vk::DescriptorSetLayoutBinding> set_bindings;
	HostBuffer                                  srt;
	HostBuffer                                  marks;
	const vk::Sampler sampler = Checked(gpu.device.createSampler(vk::SamplerCreateInfo {}), "sampler creation");
	for (auto mask = layout.descriptor_mask; mask != 0; mask &= mask - 1u) {
		const auto kind  = static_cast<BindingKind>(std::countr_zero(mask));
		const auto count = layout.descriptor_counts[static_cast<size_t>(kind)];
		const auto binding = Recompiler::IR::NativeBinding(ShaderType::Compute, kind);
		if (kind == BindingKind::Buffers) {
			set_bindings.push_back({binding, vk::DescriptorType::eStorageBuffer, count, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::FaultBuffer) {
			marks = CreateHostBuffer(gpu, BufferCache::FAULT_BUFFER_SIZE);
			std::memset(marks.mapped, 0, marks.bytes);
			set_bindings.push_back({binding, vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::FlattenedSrt) {
			srt = CreateHostBuffer(gpu, std::max<uint64_t>(4u, snapshot.flattened_srt.size() * 4u),
			                       layout.flattened_srt_uniform ? vk::BufferUsageFlagBits::eUniformBuffer
			                                                    : vk::BufferUsageFlagBits::eStorageBuffer);
			std::memcpy(srt.mapped, snapshot.flattened_srt.data(), snapshot.flattened_srt.size() * 4u);
			set_bindings.push_back({binding,
			                        layout.flattened_srt_uniform ? vk::DescriptorType::eUniformBuffer
			                                                     : vk::DescriptorType::eStorageBuffer,
			                        1u, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::Samplers) {
			set_bindings.push_back({binding, vk::DescriptorType::eSampler, count, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else {
			Require(Recompiler::IR::ImageBindingResourceClass(kind) == Recompiler::IR::ImageResourceClass::Sampled,
			        label + ": unexpected binding " + std::to_string(static_cast<uint32_t>(kind)));
			set_bindings.push_back({binding, vk::DescriptorType::eSampledImage, count, vk::ShaderStageFlagBits::eCompute, nullptr});
		}
	}
	vk::DescriptorSetLayoutCreateInfo set_layout_info;
	set_layout_info.bindingCount = static_cast<uint32_t>(set_bindings.size());
	set_layout_info.pBindings    = set_bindings.data();
	const auto set_layout   = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "set layout creation");
	const auto empty_layout = Checked(gpu.device.createDescriptorSetLayout(vk::DescriptorSetLayoutCreateInfo {}), "empty layout");
	const vk::DescriptorBindingFlags table_flags =
	    vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eVariableDescriptorCount;
	vk::DescriptorSetLayoutBindingFlagsCreateInfo table_flags_info;
	table_flags_info.bindingCount  = 1;
	table_flags_info.pBindingFlags = &table_flags;
	const vk::DescriptorSetLayoutBinding table_binding {Recompiler::IR::RuntimeTableBinding, vk::DescriptorType::eSampledImage,
	                                                    TableLimit, vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo table_layout_info;
	table_layout_info.pNext        = &table_flags_info;
	table_layout_info.bindingCount = 1;
	table_layout_info.pBindings    = &table_binding;
	const auto table_layout = Checked(gpu.device.createDescriptorSetLayout(table_layout_info), "table layout creation");
	const std::array set_layouts {set_layout, empty_layout, table_layout};
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, Recompiler::IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info;
	pipeline_layout_info.setLayoutCount         = static_cast<uint32_t>(set_layouts.size());
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_range;
	const auto pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "pipeline layout creation");
	vk::ShaderModuleCreateInfo module_info;
	module_info.codeSize = compiled.spirv.size() * sizeof(uint32_t);
	module_info.pCode    = compiled.spirv.data();
	const auto module    = Checked(gpu.device.createShaderModule(module_info), "module creation");
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
	vk::ComputePipelineCreateInfo                         pipeline_info;
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = module;
	pipeline_info.stage.pName  = "main";
	if (subgroup32 == Subgroup32::Required) {
		subgroup.requiredSubgroupSize = HostSubgroup;
		pipeline_info.stage.pNext     = &subgroup;
	}
	pipeline_info.layout = pipeline_layout;
	vk::Pipeline pipeline;
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline), "pipeline creation");

	const std::array<vk::DescriptorPoolSize, 4> pool_sizes {
	    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 16u}, vk::DescriptorPoolSize {vk::DescriptorType::eUniformBuffer, 4u},
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 16u},
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, TableLimit + 64u}};
	vk::DescriptorPoolCreateInfo pool_info;
	pool_info.maxSets       = 2;
	pool_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
	pool_info.pPoolSizes    = pool_sizes.data();
	const auto pool         = Checked(gpu.device.createDescriptorPool(pool_info), "descriptor pool creation");
	vk::DescriptorSetAllocateInfo set_info;
	set_info.descriptorPool     = pool;
	set_info.descriptorSetCount = 1;
	set_info.pSetLayouts        = &set_layout;
	vk::DescriptorSet set;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &set), "descriptor set allocation");
	vk::DescriptorSetVariableDescriptorCountAllocateInfo variable;
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts  = &live_slots;
	vk::DescriptorSetAllocateInfo table_set_info;
	table_set_info.pNext              = &variable;
	table_set_info.descriptorPool     = pool;
	table_set_info.descriptorSetCount = 1;
	table_set_info.pSetLayouts        = &table_layout;
	vk::DescriptorSet table_set;
	Checked(gpu.device.allocateDescriptorSets(&table_set_info, &table_set), "table set allocation");

	std::array<SampledTexture, TableTextures + 1u> textures;
	for (auto& texture: textures) texture = CreateSampledTexture(gpu);
	const auto& table = *snapshot.image_tables.at(info.info.images.front().table);
	std::vector<vk::DescriptorImageInfo> slot_infos;
	slot_infos.push_back({nullptr, textures[TableTextures].view, vk::ImageLayout::eShaderReadOnlyOptimal});
	for (size_t slot = 1; slot < table.slots.size(); ++slot) {
		uint32_t texture = TableTextures;
		for (uint32_t candidate = 0; candidate < TableTextures; ++candidate) {
			if (table.slots[slot].dwords[0] == TableTexture(candidate)[0]) texture = candidate;
		}
		Require(texture != TableTextures, label + ": a live slot holds one of the test textures");
		slot_infos.push_back({nullptr, textures[texture].view, vk::ImageLayout::eShaderReadOnlyOptimal});
	}
	vk::WriteDescriptorSet table_write;
	table_write.dstSet          = table_set;
	table_write.dstBinding      = Recompiler::IR::RuntimeTableBinding;
	table_write.descriptorCount = static_cast<uint32_t>(slot_infos.size());
	table_write.descriptorType  = vk::DescriptorType::eSampledImage;
	table_write.pImageInfo      = slot_infos.data();
	gpu.device.updateDescriptorSets(1, &table_write, 0, nullptr);
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	for (const auto& buffer: buffers) buffer_infos.push_back({buffer.buffer, 0u, VK_WHOLE_SIZE});
	const vk::DescriptorBufferInfo srt_info {srt.buffer, 0u, VK_WHOLE_SIZE};
	const vk::DescriptorBufferInfo marks_info {marks.buffer, 0u, VK_WHOLE_SIZE};
	uint32_t recorded = TableTextures;
	for (uint32_t candidate = 0; candidate < TableTextures; ++candidate) {
		if (!snapshot.images.empty() && snapshot.images[0].dwords[0] == TableTexture(candidate)[0]) recorded = candidate;
	}
	const vk::DescriptorImageInfo direct_info {nullptr, textures[recorded].view, vk::ImageLayout::eShaderReadOnlyOptimal};
	const vk::DescriptorImageInfo  sampler_info {sampler, nullptr, {}};
	for (const auto& binding: set_bindings) {
		vk::WriteDescriptorSet write;
		write.dstSet          = set;
		write.dstBinding      = binding.binding;
		write.descriptorType  = binding.descriptorType;
		write.descriptorCount = binding.descriptorCount;
		std::vector<vk::DescriptorImageInfo> images(binding.descriptorCount,
		                                            binding.descriptorType == vk::DescriptorType::eSampler ? sampler_info : direct_info);
		if (binding.binding == Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FaultBuffer) && marks.buffer) {
			write.pBufferInfo = &marks_info;
		} else if (binding.descriptorType == vk::DescriptorType::eStorageBuffer && srt.buffer &&
		           binding.binding == Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FlattenedSrt)) {
			write.pBufferInfo = &srt_info;
		} else if (binding.descriptorType == vk::DescriptorType::eStorageBuffer) {
			write.pBufferInfo = buffer_infos.data();
		} else if (binding.descriptorType == vk::DescriptorType::eUniformBuffer) {
			write.pBufferInfo = &srt_info;
		} else {
			write.pImageInfo = images.data();
		}
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}

	vk::CommandPoolCreateInfo command_pool_info;
	command_pool_info.queueFamilyIndex = gpu.family;
	const auto command_pool            = Checked(gpu.device.createCommandPool(command_pool_info), "command pool creation");
	vk::CommandBufferAllocateInfo command_info;
	command_info.commandPool        = command_pool;
	command_info.level              = vk::CommandBufferLevel::ePrimary;
	command_info.commandBufferCount = 1;
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer allocation");
	vk::CommandBufferBeginInfo begin;
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	Checked(command.begin(begin), "command buffer begin");
	for (uint32_t texture = 0; texture <= TableTextures; ++texture) {
		std::array<float, 4> color {};
		if (texture < TableTextures) color[texture] = 1.0f;
		ClearSampledTexture(command, textures[texture], vk::ClearColorValue(color));
	}
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	const std::array sets {set, table_set};
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &sets[0], 0, nullptr);
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, Recompiler::IR::RuntimeTableSet, 1, &sets[1], 0,
	                           nullptr);
	command.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	vk::MemoryBarrier barrier;
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	Checked(command.end(), "command buffer end");
	vk::SubmitInfo submit;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	Checked(gpu.queue.submit(1, &submit, nullptr), "submission");
	Checked(gpu.queue.waitIdle(), "queue wait");
	for (uint32_t index = 0; index < buffer_count; index++) {
		if (info.info.buffers.size() > index) std::memcpy(targets[index], buffers[index].mapped, buffers[index].bytes);
	}
	std::array<uint32_t, 4> expected {};
	if (wide) {
		for (const auto [entry, texture]: WideTableTextures) expected[texture] ^= std::bit_cast<uint32_t>(1.0f);
	} else {
		for (const auto entry: entries) expected[entry] ^= std::bit_cast<uint32_t>(1.0f);
	}
	uint32_t wrong = 0;
	for (uint32_t lane = 0; lane < TableLanes; ++lane) {
		for (uint32_t c = 0; c < 4u; ++c) {
			const auto value = output[lane * 4u + c];
			if (value != expected[c] && wrong++ < 4u) {
				std::fprintf(stderr, "FAILED: %s: lane %u component %u read %08x, expected %08x\n", label.c_str(), lane, c,
				             value, expected[c]);
			}
		}
	}
	Check(wrong == 0u, label + ": every lane combines the textures its table entries select");

	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyDescriptorPool(pool);
	gpu.device.destroyPipeline(pipeline);
	gpu.device.destroyShaderModule(module);
	gpu.device.destroyPipelineLayout(pipeline_layout);
	gpu.device.destroyDescriptorSetLayout(table_layout);
	gpu.device.destroyDescriptorSetLayout(empty_layout);
	gpu.device.destroyDescriptorSetLayout(set_layout);
	gpu.device.destroySampler(sampler);
	for (auto& texture: textures) {
		gpu.device.destroySampler(texture.sampler);
		gpu.device.destroyImageView(texture.view);
		gpu.device.destroyImage(texture.image);
		gpu.device.freeMemory(texture.memory);
	}
	for (auto& buffer: buffers) DestroyHostBuffer(gpu, buffer);
	if (srt.buffer) DestroyHostBuffer(gpu, srt);
	if (marks.buffer) DestroyHostBuffer(gpu, marks);
	if (extent_buffer.buffer) DestroyHostBuffer(gpu, extent_buffer);
}

struct TableCostSetup {
	vk::DescriptorSetLayout set_layout     = nullptr;
	vk::DescriptorSetLayout empty_layout   = nullptr;
	vk::DescriptorSetLayout table_layout   = nullptr;
	vk::PipelineLayout      pipeline_layout = nullptr;
	vk::ShaderModule        module         = nullptr;
	vk::Pipeline            pipeline       = nullptr;
	vk::DescriptorPool      pool           = nullptr;
	vk::DescriptorSet       set            = nullptr;
	vk::DescriptorSet       table_set      = nullptr;
	Recompiler::IR::PushData push {};
	std::vector<HostBuffer> buffers;
	HostBuffer              srt;
	HostBuffer              marks;
	HostBuffer              extent_buffer;
	uint32_t                table_slots = 0;
};

constexpr uint32_t TableCostLimit = 262144u;

TableCostSetup BuildTableCost(const Gpu& gpu, const Recompiler::IR::CompiledShaderInfo& info, std::span<const uint32_t> spirv,
                              const Recompiler::IR::ResourceSnapshot&     snapshot,
                              const std::array<uint32_t, UserDataDwords>& user, Subgroup32 subgroup32, vk::Sampler sampler,
                              const std::function<vk::ImageView(const Recompiler::IR::DescriptorValue&)>& view_of) {
	TableCostSetup setup;
	const auto&    layout = info.bindings;
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = user[info.info.user_data_registers[i] - info.user_data_base];
	}
	const auto buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	setup.buffers.resize(buffer_count);
	for (uint32_t i = 0; i < info.info.buffers.size(); i++) {
		const auto index = info.info.buffers[i].descriptor_index;
		if (index == UINT32_MAX) continue;
		ShaderBufferResource descriptor;
		std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(descriptor.fields), descriptor.fields);
		auto*      host  = reinterpret_cast<void*>(static_cast<uintptr_t>(descriptor.Base48()));
		const auto bytes = descriptor.GetSize();
		setup.buffers[index] = CreateHostBuffer(gpu, bytes);
		std::memcpy(setup.buffers[index].mapped, host, bytes);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(bytes);
	}
	Require(Recompiler::IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        "table cost: the snapshot gives the table positions");
	std::vector<Recompiler::IR::RuntimeTableRange> ranges;
	if (layout.UsesRuntimeTables()) {
		setup.table_slots = Recompiler::IR::RuntimeTableRanges(info.info.images, snapshot, ranges);
		for (const auto& range: ranges) shader_data[layout.RuntimeTableDword() + range.root] = range.base;
	}
	setup.extent_buffer = PrepareDispatchExtent(gpu, layout, shader_data);
	std::ranges::copy(shader_data, setup.push.dwords.begin() + layout.push_data_start_dword);

	std::vector<vk::DescriptorSetLayoutBinding> set_bindings;
	uint32_t                                    sampled = 0;
	for (auto mask = layout.descriptor_mask; mask != 0; mask &= mask - 1u) {
		const auto kind    = static_cast<BindingKind>(std::countr_zero(mask));
		const auto count   = layout.descriptor_counts[static_cast<size_t>(kind)];
		const auto binding = Recompiler::IR::NativeBinding(ShaderType::Compute, kind);
		if (kind == BindingKind::Buffers) {
			set_bindings.push_back({binding, vk::DescriptorType::eStorageBuffer, count, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::FaultBuffer) {
			setup.marks = CreateHostBuffer(gpu, BufferCache::FAULT_BUFFER_SIZE);
			set_bindings.push_back({binding, vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::FlattenedSrt) {
			setup.srt = CreateHostBuffer(gpu, std::max<uint64_t>(4u, snapshot.flattened_srt.size() * 4u),
			                             layout.flattened_srt_uniform ? vk::BufferUsageFlagBits::eUniformBuffer
			                                                          : vk::BufferUsageFlagBits::eStorageBuffer);
			std::memcpy(setup.srt.mapped, snapshot.flattened_srt.data(), snapshot.flattened_srt.size() * 4u);
			set_bindings.push_back({binding,
			                        layout.flattened_srt_uniform ? vk::DescriptorType::eUniformBuffer : vk::DescriptorType::eStorageBuffer,
			                        1u, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else if (kind == BindingKind::Samplers) {
			set_bindings.push_back({binding, vk::DescriptorType::eSampler, count, vk::ShaderStageFlagBits::eCompute, nullptr});
		} else {
			Require(Recompiler::IR::ImageBindingResourceClass(kind) == Recompiler::IR::ImageResourceClass::Sampled,
			        "table cost: unexpected binding " + std::to_string(static_cast<uint32_t>(kind)));
			set_bindings.push_back({binding, vk::DescriptorType::eSampledImage, count, vk::ShaderStageFlagBits::eCompute, nullptr});
			sampled += count;
		}
	}
	vk::DescriptorSetLayoutCreateInfo set_layout_info;
	set_layout_info.bindingCount = static_cast<uint32_t>(set_bindings.size());
	set_layout_info.pBindings    = set_bindings.data();
	setup.set_layout   = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "table cost: set layout");
	setup.empty_layout = Checked(gpu.device.createDescriptorSetLayout(vk::DescriptorSetLayoutCreateInfo {}), "table cost: empty layout");
	std::vector<vk::DescriptorSetLayout> set_layouts {setup.set_layout};
	if (layout.UsesRuntimeTables()) {
		const vk::DescriptorBindingFlags flags =
		    vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eVariableDescriptorCount;
		vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info;
		flags_info.bindingCount  = 1;
		flags_info.pBindingFlags = &flags;
		const vk::DescriptorSetLayoutBinding table_binding {Recompiler::IR::RuntimeTableBinding, vk::DescriptorType::eSampledImage,
		                                                    TableCostLimit, vk::ShaderStageFlagBits::eCompute, nullptr};
		vk::DescriptorSetLayoutCreateInfo table_info;
		table_info.pNext        = &flags_info;
		table_info.bindingCount = 1;
		table_info.pBindings    = &table_binding;
		setup.table_layout      = Checked(gpu.device.createDescriptorSetLayout(table_info), "table cost: table layout");
		set_layouts.push_back(setup.empty_layout);
		set_layouts.push_back(setup.table_layout);
	}
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, Recompiler::IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info;
	pipeline_layout_info.setLayoutCount         = static_cast<uint32_t>(set_layouts.size());
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_range;
	setup.pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "table cost: pipeline layout");
	vk::ShaderModuleCreateInfo module_info;
	module_info.codeSize = spirv.size() * sizeof(uint32_t);
	module_info.pCode    = spirv.data();
	setup.module         = Checked(gpu.device.createShaderModule(module_info), "table cost: module");
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
	vk::ComputePipelineCreateInfo                         pipeline_info;
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = setup.module;
	pipeline_info.stage.pName  = "main";
	if (subgroup32 == Subgroup32::Required) {
		subgroup.requiredSubgroupSize = HostSubgroup;
		pipeline_info.stage.pNext     = &subgroup;
	}
	pipeline_info.layout = setup.pipeline_layout;
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &setup.pipeline), "table cost: pipeline");

	const std::array<vk::DescriptorPoolSize, 4> pool_sizes {
	    vk::DescriptorPoolSize {vk::DescriptorType::eStorageBuffer, 16u}, vk::DescriptorPoolSize {vk::DescriptorType::eUniformBuffer, 4u},
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampler, 16u},
	    vk::DescriptorPoolSize {vk::DescriptorType::eSampledImage, sampled + setup.table_slots + 64u}};
	vk::DescriptorPoolCreateInfo pool_info;
	pool_info.maxSets       = 2;
	pool_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
	pool_info.pPoolSizes    = pool_sizes.data();
	setup.pool              = Checked(gpu.device.createDescriptorPool(pool_info), "table cost: pool");
	vk::DescriptorSetAllocateInfo set_info;
	set_info.descriptorPool     = setup.pool;
	set_info.descriptorSetCount = 1;
	set_info.pSetLayouts        = &setup.set_layout;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &setup.set), "table cost: set");
	const auto dummy = view_of(Recompiler::IR::DescriptorValue {.dword_count = 8u});
	std::vector<vk::DescriptorImageInfo> table_images(sampled, {nullptr, dummy, vk::ImageLayout::eShaderReadOnlyOptimal});
	for (uint32_t i = 0; i < info.info.images.size(); ++i) {
		const auto& image = info.info.images[i];
		if (image.table_capacity != 0u && image.table_capacity != Recompiler::IR::RuntimeTableCapacity) {
			const auto& table = *snapshot.image_tables.at(image.table);
			for (uint32_t slot = 1; slot < table.slots.size() && image.table_descriptor_base + slot < table_images.size(); ++slot) {
				table_images[image.table_descriptor_base + slot].imageView = view_of(table.slots[slot]);
			}
		} else if (image.descriptor_index < table_images.size() && i < snapshot.images.size()) {
			table_images[image.descriptor_index].imageView = view_of(snapshot.images[i]);
		}
	}
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	for (const auto& buffer: setup.buffers) buffer_infos.push_back({buffer.buffer, 0u, VK_WHOLE_SIZE});
	const vk::DescriptorBufferInfo srt_info {setup.srt.buffer, 0u, VK_WHOLE_SIZE};
	const vk::DescriptorBufferInfo marks_info {setup.marks.buffer, 0u, VK_WHOLE_SIZE};
	const vk::DescriptorImageInfo  sampler_info {sampler, nullptr, {}};
	for (const auto& binding: set_bindings) {
		vk::WriteDescriptorSet write;
		write.dstSet          = setup.set;
		write.dstBinding      = binding.binding;
		write.descriptorType  = binding.descriptorType;
		write.descriptorCount = binding.descriptorCount;
		std::vector<vk::DescriptorImageInfo> samplers(binding.descriptorCount, sampler_info);
		if (binding.binding == Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FaultBuffer) && setup.marks.buffer) {
			write.pBufferInfo = &marks_info;
		} else if (binding.descriptorType == vk::DescriptorType::eStorageBuffer && setup.srt.buffer &&
		           binding.binding == Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::FlattenedSrt)) {
			write.pBufferInfo = &srt_info;
		} else if (binding.descriptorType == vk::DescriptorType::eStorageBuffer) {
			write.pBufferInfo = buffer_infos.data();
		} else if (binding.descriptorType == vk::DescriptorType::eUniformBuffer) {
			write.pBufferInfo = &srt_info;
		} else if (binding.descriptorType == vk::DescriptorType::eSampler) {
			write.pImageInfo = samplers.data();
		} else {
			write.pImageInfo = table_images.data();
		}
		gpu.device.updateDescriptorSets(1, &write, 0, nullptr);
	}
	if (layout.UsesRuntimeTables()) {
		vk::DescriptorSetVariableDescriptorCountAllocateInfo variable;
		variable.descriptorSetCount = 1;
		variable.pDescriptorCounts  = &setup.table_slots;
		vk::DescriptorSetAllocateInfo table_set_info;
		table_set_info.pNext              = &variable;
		table_set_info.descriptorPool     = setup.pool;
		table_set_info.descriptorSetCount = 1;
		table_set_info.pSetLayouts        = &setup.table_layout;
		Checked(gpu.device.allocateDescriptorSets(&table_set_info, &setup.table_set), "table cost: table set");
		std::vector<vk::DescriptorImageInfo> slots(setup.table_slots, {nullptr, dummy, vk::ImageLayout::eShaderReadOnlyOptimal});
		for (const auto& range: ranges) {
			if (!range.first) continue;
			const auto& table = *snapshot.image_tables.at(range.table);
			for (uint32_t slot = 1; slot < range.count && slot < table.slots.size(); ++slot) {
				slots[range.base + slot].imageView = view_of(table.slots[slot]);
			}
		}
		vk::WriteDescriptorSet table_write;
		table_write.dstSet          = setup.table_set;
		table_write.dstBinding      = Recompiler::IR::RuntimeTableBinding;
		table_write.descriptorCount = setup.table_slots;
		table_write.descriptorType  = vk::DescriptorType::eSampledImage;
		table_write.pImageInfo      = slots.data();
		gpu.device.updateDescriptorSets(1, &table_write, 0, nullptr);
	}
	return setup;
}

void DestroyTableCost(const Gpu& gpu, TableCostSetup& setup) {
	gpu.device.destroyDescriptorPool(setup.pool);
	gpu.device.destroyPipeline(setup.pipeline);
	gpu.device.destroyShaderModule(setup.module);
	gpu.device.destroyPipelineLayout(setup.pipeline_layout);
	if (setup.table_layout) gpu.device.destroyDescriptorSetLayout(setup.table_layout);
	gpu.device.destroyDescriptorSetLayout(setup.empty_layout);
	gpu.device.destroyDescriptorSetLayout(setup.set_layout);
	for (auto& buffer: setup.buffers) {
		if (buffer.buffer) DestroyHostBuffer(gpu, buffer);
	}
	if (setup.srt.buffer) DestroyHostBuffer(gpu, setup.srt);
	if (setup.marks.buffer) DestroyHostBuffer(gpu, setup.marks);
	if (setup.extent_buffer.buffer) DestroyHostBuffer(gpu, setup.extent_buffer);
}

void RuntimeImageTablesCost(const Gpu& gpu, uint32_t entries, uint32_t samples, uint32_t groups, uint32_t texture_count,
                            uint32_t rounds) {
	entries       = std::clamp(entries, 2u, Recompiler::IR::MaxIndirectDescriptorProbes - 1u);
	samples       = std::clamp(samples, 1u, entries);
	texture_count = std::max(texture_count, 1u);
	const auto texel_bytes = size_t {entries} * 0x100u;
	const auto table_bytes = std::max<size_t>(size_t {entries} * 32u, TableLanes * 16u);
	auto* texels = static_cast<uint8_t*>(::operator new(texel_bytes, std::align_val_t {256}));
	auto* table  = static_cast<uint32_t*>(::operator new((table_bytes + 255u) & ~size_t {255u}, std::align_val_t {256}));
	std::memset(texels, 0, texel_bytes);
	const auto texture_descriptor = [&](uint32_t texture) {
		const auto base = reinterpret_cast<uintptr_t>(texels + size_t {texture} * 0x100u) >> 8u;
		return std::array<uint32_t, 8> {static_cast<uint32_t>(base),
		                                static_cast<uint32_t>((base >> 32u) & 0xffu) | (TableFormat8888 << 20u) | (3u << 30u), 15u,
		                                0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
	};
	const auto user_for = [&](uint32_t count) {
		std::fill(g_tables.begin(), g_tables.end(), 0u);
		g_tables[0x40u] = 0x12u;
		std::memset(table, 0, table_bytes);
		for (uint32_t entry = 0; entry < count; ++entry) {
			const auto descriptor = texture_descriptor(entry);
			std::copy(descriptor.begin(), descriptor.end(), table + size_t {entry} * 8u);
		}
		const auto address = reinterpret_cast<uintptr_t>(g_tables.data());
		std::array<uint32_t, UserDataDwords> user {};
		user[0]           = static_cast<uint32_t>(address);
		user[1]           = static_cast<uint32_t>(address >> 32u);
		user[2]           = samples;
		const auto output = BufferDescriptor(table, static_cast<uint32_t>(table_bytes), 0u, 0xfacu | (20u << 12u) | (1u << 24u) | (3u << 28u));
		std::copy(output.begin(), output.end(), user.begin() + 4);
		return user;
	};
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = TableLanes;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = WaveSize;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1;
	const auto first_user = user_for(2u);
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = WaveSize;
	options.user_data_base     = 0u;
	options.shader_hash        = 0x7ab1cu;
	options.dump_ir            = false;
	options.user_data          = first_user;
	options.input_info.compute = &compute;
	const auto source = Recompiler::PrepareShaderSource(TableLoopCode, options);
	const auto translate = [&] {
		auto  translated = Recompiler::TranslateProgram(source.decoded, options);
		auto  plan       = Recompiler::IR::ExtractResourcePlan(translated.program);
		auto& indirect   = *plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
		indirect.table_source = plan.info.buffers.front().source;
		indirect.table_array  = true;
		indirect.table_mask   = std::bit_ceil(entries) * 32u - 1u;
		indirect.table_offset = 0;
		translated.program.descriptor_sources = plan.descriptor_sources;
		return std::pair {std::move(translated), std::move(plan)};
	};
	auto [fallback_program, plan] = translate();
	auto natural_program          = std::move(translate().first);
	const bool lane_local = fallback_program.program.lane_local;
	Require(ComputeTableOnHeap(plan, first_user), "table cost: a compute table reads the image heap");
	plan.stage = ShaderType::Pixel;
	Recompiler::IR::SetRuntimeImageTableLimit(TableCostLimit);
	Recompiler::IR::ConfigureRecompiler();
	RefusingImageHeap                      heap;
	const Recompiler::IR::SrtRuntime       first {.user_data = first_user, .read_specialization_memory = ReadHostMemory,
	                                              .image_heap = &heap};
	Recompiler::IR::ResourceSnapshot       first_snapshot, live, snapshot;
	Recompiler::IR::ResourceSpecialization fallback, natural;
	const bool first_built = Recompiler::IR::MaterializeFallbackResources(plan, first, first_snapshot, fallback);
	const auto user        = user_for(entries);
	const Recompiler::IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadHostMemory, .image_heap = &heap};
	Recompiler::IR::ResourceSpecialization live_fallback;
	const bool built   = first_built && Recompiler::IR::MaterializeResources(plan, runtime, live, natural);
	const bool aligned = built && Recompiler::IR::MaterializeFallbackResources(plan, runtime, snapshot, live_fallback) &&
	                     live_fallback == fallback;
	Recompiler::IR::SetRuntimeImageTableLimit(0u);
	plan.stage = ShaderType::Compute;
	Require(built && aligned && fallback.images.size() == 1u &&
	            fallback.images[0].table_capacity == Recompiler::IR::RuntimeTableCapacity,
	        "table cost: the fallback reads its table from a run-time sized array and serves the dispatch");
	auto fallback_compiled = Recompiler::CompileProgram(std::move(fallback_program), options, fallback, 0u);
	auto natural_compiled  = Recompiler::CompileProgram(std::move(natural_program), options, natural, 0u);
	RequireValid(fallback_compiled.spirv, "table cost fallback");
	RequireValid(natural_compiled.spirv, "table cost natural");
	const auto fallback_info = std::move(fallback_compiled.program).TakeCompiledInfo();
	const auto natural_info  = std::move(natural_compiled.program).TakeCompiledInfo();
	const auto subgroup32    = ComputeSubgroup32(gpu, TableLanes);
	if (!lane_local && subgroup32 == Subgroup32::Unavailable) {
		std::printf("%s: table cost: skipped, the program needs a 32-lane compute subgroup\n", Name);
		::operator delete(texels, std::align_val_t {256});
		::operator delete(table, std::align_val_t {256});
		return;
	}
	std::vector<SampledTexture> textures(texture_count);
	for (auto& texture: textures) texture = CreateSampledTexture(gpu);
	const auto texels_base = reinterpret_cast<uintptr_t>(texels);
	const auto view_of     = [&](const Recompiler::IR::DescriptorValue& value) {
		const auto address = (uint64_t {value.dwords[0]} | (uint64_t {value.dwords[1] & 0xffu} << 32u)) << 8u;
		const auto index   = address >= texels_base ? (address - texels_base) / 0x100u : 0u;
		return textures[index % texture_count].view;
	};
	const vk::Sampler sampler = Checked(gpu.device.createSampler(vk::SamplerCreateInfo {}), "sampler creation");
	auto fallback_setup = BuildTableCost(gpu, fallback_info, fallback_compiled.spirv, snapshot, user, subgroup32, sampler, view_of);
	auto natural_setup  = BuildTableCost(gpu, natural_info, natural_compiled.spirv, live, user, subgroup32, sampler, view_of);
	const auto natural_capacity = natural_info.info.images.front().table_capacity;
	vk::QueryPoolCreateInfo query_info;
	query_info.queryType  = vk::QueryType::eTimestamp;
	query_info.queryCount = rounds * 4u;
	const auto queries    = Checked(gpu.device.createQueryPool(query_info), "query pool");
	vk::CommandPoolCreateInfo command_pool_info;
	command_pool_info.queueFamilyIndex = gpu.family;
	const auto command_pool            = Checked(gpu.device.createCommandPool(command_pool_info), "command pool");
	vk::CommandBufferAllocateInfo command_info;
	command_info.commandPool        = command_pool;
	command_info.level              = vk::CommandBufferLevel::ePrimary;
	command_info.commandBufferCount = 1;
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer");
	vk::CommandBufferBeginInfo begin;
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	Checked(command.begin(begin), "command buffer begin");
	command.resetQueryPool(queries, 0, rounds * 4u);
	for (uint32_t texture = 0; texture < texture_count; ++texture) {
		ClearSampledTexture(command, textures[texture],
		                    vk::ClearColorValue(std::array<float, 4> {float(texture & 1u), float(texture & 2u), 0.0f, 1.0f}));
	}
	vk::MemoryBarrier serial;
	serial.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead;
	serial.dstAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead;
	const auto run = [&](const TableCostSetup& setup, uint32_t query) {
		command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands, {}, 1, &serial, 0,
		                        nullptr, 0, nullptr);
		command.bindPipeline(vk::PipelineBindPoint::eCompute, setup.pipeline);
		command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, setup.pipeline_layout, 0, 1, &setup.set, 0, nullptr);
		if (setup.table_set) {
			command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, setup.pipeline_layout, Recompiler::IR::RuntimeTableSet, 1,
			                           &setup.table_set, 0, nullptr);
		}
		command.pushConstants(setup.pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(setup.push), &setup.push);
		command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, queries, query);
		command.dispatch(groups, 1, 1);
		command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, queries, query + 1u);
	};
	for (uint32_t round = 0; round < rounds; ++round) {
		run(natural_setup, round * 4u);
		run(fallback_setup, round * 4u + 2u);
	}
	Checked(command.end(), "command buffer end");
	vk::SubmitInfo submit;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	Checked(gpu.queue.submit(1, &submit, nullptr), "submission");
	Checked(gpu.queue.waitIdle(), "queue wait");
	std::vector<uint64_t> stamps(rounds * 4u);
	Checked(gpu.device.getQueryPoolResults(queries, 0, rounds * 4u, stamps.size() * sizeof(uint64_t), stamps.data(), sizeof(uint64_t),
	                                       vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait),
	        "timestamps");
	const double period = gpu.physical.getProperties().limits.timestampPeriod;
	const auto   median = [&](uint32_t offset) {
        std::vector<double> ms;
        for (uint32_t round = 1; round < rounds; ++round) {
            ms.push_back(static_cast<double>(stamps[round * 4u + offset + 1u] - stamps[round * 4u + offset]) * period / 1e6);
        }
        std::ranges::sort(ms);
        return ms.empty() ? 0.0 : ms[ms.size() / 2];
	};
	const auto natural_ms  = median(0u);
	const auto fallback_ms = median(2u);
	const auto lookups     = double(groups) * TableLanes * samples;
	std::printf("%s: table cost: %u table entries (%u live run-time slots, natural fixed table of %u), %u textures, %u groups of "
	            "%u lanes, %u samples per lane through the table, %u rounds\n",
	            Name, entries, fallback_setup.table_slots, natural_capacity, texture_count, groups, TableLanes, samples, rounds);
	std::printf("%s: table cost: GPU per dispatch, median: natural %.3f ms, run-time table fallback %.3f ms (x%.2f); %.2f and %.2f ns "
	            "per table sample\n",
	            Name, natural_ms, fallback_ms, natural_ms > 0.0 ? fallback_ms / natural_ms : 0.0, natural_ms * 1e6 / lookups,
	            fallback_ms * 1e6 / lookups);
	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyQueryPool(queries);
	DestroyTableCost(gpu, fallback_setup);
	DestroyTableCost(gpu, natural_setup);
	gpu.device.destroySampler(sampler);
	for (auto& texture: textures) {
		gpu.device.destroySampler(texture.sampler);
		gpu.device.destroyImageView(texture.view);
		gpu.device.destroyImage(texture.image);
		gpu.device.freeMemory(texture.memory);
	}
	::operator delete(texels, std::align_val_t {256});
	::operator delete(table, std::align_val_t {256});
}

int main(int argc, char** argv) {
	const char* why = nullptr;
	auto        gpu = OpenGpu(why);
	if (!gpu) return NoDevice(why);
	const std::string_view test = argc >= 2 ? argv[1] : "";
	if (test == "inline-f16") {
		InlineF16Constants(*gpu);
	} else if (test == "cube-array") {
		CubeArrayCoordinates(*gpu);
	} else if (test == "ported-opcodes") {
		if (ComputeSubgroup32(*gpu, HostSubgroup) == Subgroup32::Unavailable) {
			std::printf("%s: ported opcodes: skipped, %s has no 32-lane compute subgroup\n", Name, gpu->name.c_str());
			CloseGpu(*gpu);
			return SkippedExit;
		}
		PortedOpcodeValues(*gpu);
	} else if (test == "narrow-image-atomic") {
		NarrowImageAtomic(*gpu);
	} else if (test == "narrow-image-atomic-subgroups") {
		NarrowImageAtomicAcrossSubgroups(*gpu);
	} else if (test == "narrow-image-atomic-ops") {
		NarrowImageAtomicOps(*gpu);
	} else if (test == "runtime-format-stores") {
		RuntimeFormatStores(*gpu);
		RuntimeFormatLoads16(*gpu);
		RuntimeSwizzledAddressing(*gpu);
		RuntimeFeedingStrides(*gpu);
	} else if (test == "dispatch-modes") {
		DispatchModesShareOneModule(*gpu);
	} else if (test == "call-program") {
		CallProgramLinkedOffline(*gpu);
	} else if (test == "direct-image-banks") {
		DirectImageBanks(*gpu);
	} else if (test == "runtime-image-tables") {
		RuntimeImageTables(*gpu);
	} else if (test == "runtime-image-table-wide") {
		RuntimeImageTables(*gpu, true);
	} else if (test == "runtime-image-tables-cost") {
		const auto arg = [&](int index, uint32_t fallback) {
			return argc > index ? static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 10)) : fallback;
		};
		RuntimeImageTablesCost(*gpu, arg(2, 60000u), arg(3, 64u), arg(4, 4096u), arg(5, 256u), arg(6, 12u));
	} else if (test == "sampler-spill" || test == "correlated-phi" || test == "divergent-waterfall") {
		const auto* name = test == "sampler-spill" ? "sampler spill" : test == "correlated-phi" ? "correlated phi" : "divergent waterfall";
		const auto subgroup32 = ComputeSubgroup32(*gpu, HostSubgroup);
		if (subgroup32 == Subgroup32::Unavailable) {
			std::printf("%s: %s: skipped, %s has no 32-lane compute subgroup\n", Name, name, gpu->name.c_str());
			CloseGpu(*gpu);
			return SkippedExit;
		}
		std::printf("%s: %s compute subgroup size %u (native compute size %u, supported size range %u-%u)\n",
		            name, subgroup32 == Subgroup32::Required ? "requesting" : "using native", HostSubgroup,
		            gpu->compute_subgroup, gpu->min_subgroup, gpu->max_subgroup);
		if (test == "sampler-spill") SamplerSpill(*gpu);
		else if (test == "correlated-phi") CorrelatedPhiExecution(*gpu);
		else DivergentWaterfall(*gpu);
	} else {
		SumOfAbsoluteDifferences(*gpu);
		ByteAverage(*gpu);
		QuadSumOfAbsoluteDifferences(*gpu);
		SumOfAbsoluteDifferencesClamp(*gpu);
		MultiplyThenAddRoundsProduct(*gpu);
		FloatMinMaxLowering(*gpu);
	}
	const auto name = gpu->name;
	CloseGpu(*gpu);
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u checks failed on %s\n", Name, g_failures, name.c_str());
		return 1;
	}
	std::printf("%s: ok on %s\n", Name, name.c_str());
	return 0;
}
