#ifndef KYTY_SHIM_TESTS_TEST_VULKAN_DEVICE_H_
#define KYTY_SHIM_TESTS_TEST_VULKAN_DEVICE_H_

#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#if defined(ANYPS5_ENABLE_ASAN) && defined(__x86_64__)
#include "prx/libc/include/GuestArena.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace KytyShimTests {

inline std::vector<vk::PhysicalDevice> SelectPhysicalDevicesForFixture(std::vector<vk::PhysicalDevice> devices) {
	const char* requested = std::getenv("ANYPS5_GPU");
	const std::string filter = Common::ToLower(requested != nullptr ? requested : "");
	if (filter.empty()) return devices;
	std::vector<vk::PhysicalDevice> selected;
	std::string names;
	for (const auto device: devices) {
		const std::string name = device.getProperties().deviceName.data();
		names += names.empty() ? "" : ", ";
		names += name;
		if (Common::ToLower(name).find(filter) != std::string::npos) selected.push_back(device);
	}
	if (selected.empty()) {
		std::fprintf(stderr, "Kyty shim test: FAILED: ANYPS5_GPU=\"%s\" matches no Vulkan device; devices: %s\n",
		             requested, names.empty() ? "(none)" : names.c_str());
		std::exit(1);
	}
	return selected;
}

struct TestVulkanDevice {
	vk::detail::DynamicLoader loader;
	Libs::Graphics::GraphicContext graphics;
	bool acceleration_storage = false;
	bool host_pointer_import = true;

	const char* Initialize(bool require_tiling = false, bool sparse = false, bool report_budget = false, bool measure_acceleration_storage = false, bool markers = false) {
		if (!loader.success()) {
			return "Vulkan loader unavailable";
		}
		const auto get_instance = loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
		if (get_instance == nullptr) {
			return "Vulkan loader unavailable";
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.init(get_instance);
		const vk::ApplicationInfo app {.pApplicationName = "Kyty shim test",
		                               .apiVersion = Libs::Graphics::VULKAN_TARGET_API_VERSION};
		const vk::InstanceCreateInfo instance_info {.pApplicationInfo = &app};
		if (vk::createInstance(&instance_info, nullptr, &graphics.instance) != vk::Result::eSuccess) {
			return "could not create a Vulkan 1.3 instance";
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.instance);
		const auto devices = graphics.instance.enumeratePhysicalDevices();
		if (devices.result != vk::Result::eSuccess) {
			return "Vulkan device enumeration failed";
		}
		const char* requested = std::getenv("ANYPS5_GPU");
		for (const auto device : SelectPhysicalDevicesForFixture(devices.value)) {
			if (InitializeDevice(device, require_tiling, sparse, report_budget, measure_acceleration_storage, markers)) {
				std::fprintf(stderr, "Kyty shim test: selected Vulkan device %s\n",
				             graphics.physical_device_properties.deviceName.data());
				return nullptr;
			}
		}
		return requested == nullptr || *requested == '\0' ? "no Vulkan device supports the fixture"
		                      : "matching Vulkan device does not support the fixture";
	}

	const char* InitializeForDriverCache() {
		driverCacheProbe = true;
		return Initialize();
	}

	const char* InitializeWithUniformBufferStandardLayout(bool require_tiling, bool sparse) {
		requireUniformBufferStandardLayout = true;
		return Initialize(require_tiling, sparse);
	}

	const char* InitializeWithGraphicsPipelineLibrary(bool require_tiling, bool sparse) {
		enableGraphicsPipelineLibrary = true;
		driverCacheProbe = true;
		return Initialize(require_tiling, sparse);
	}

	~TestVulkanDevice() {
		if (graphics.allocator != nullptr) {
			graphics.DestroyAllocator();
		}
		if (graphics.device != nullptr) {
			graphics.device.destroy();
		}
		if (graphics.instance != nullptr) {
			graphics.instance.destroy();
		}
	}

private:
	bool driverCacheProbe = false;
	bool requireUniformBufferStandardLayout = false;
	bool enableGraphicsPipelineLibrary = false;

	bool InitializeDevice(vk::PhysicalDevice physical, bool require_tiling, bool sparse, bool report_budget, bool measure_acceleration_storage, bool markers) {
		vk::PhysicalDeviceVulkan12Properties limits {};
		vk::PhysicalDeviceVulkan11Properties properties11 {.pNext = &limits};
		vk::PhysicalDeviceProperties2 properties {.pNext = &properties11};
		physical.getProperties2(&properties);
		const uint32_t pool_limit =
		    limits.maxUpdateAfterBindDescriptorsInAllPools > 1u ? limits.maxUpdateAfterBindDescriptorsInAllPools - 1u : 0u;
		const uint32_t stage_limit =
		    limits.maxPerStageUpdateAfterBindResources > 1u ? limits.maxPerStageUpdateAfterBindResources - 1u : 0u;
		if (properties.properties.apiVersion < Libs::Graphics::VULKAN_TARGET_API_VERSION ||
		    std::min({limits.maxDescriptorSetUpdateAfterBindSampledImages,
		              limits.maxPerStageDescriptorUpdateAfterBindSampledImages, stage_limit, pool_limit}) <
		        Libs::Graphics::ShaderRecompiler::IR::MinImageHeapCapacity) {
			return false;
		}
		const auto families = physical.getQueueFamilyProperties();
		const auto queue_flags = vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute;
		const auto family = std::ranges::find_if(families, [queue_flags](const auto& properties) {
			return (properties.queueFlags & queue_flags) == queue_flags;
		});
		if (family == families.end()) {
			return false;
		}
		const auto extensions = physical.enumerateDeviceExtensionProperties(nullptr);
		const std::array required_extensions {
		    VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME};
		if (extensions.result != vk::Result::eSuccess ||
		    !std::ranges::all_of(required_extensions, [&extensions](const char* extension) {
			    return std::ranges::any_of(extensions.value, [extension](const auto& properties) {
				    return std::string_view(properties.extensionName.data()) == extension;
			    });
		    })) {
			return false;
		}
		const auto has_extension = [&](const char* name) {
			return std::ranges::any_of(extensions.value, [name](const auto& e) {
				return std::string_view(e.extensionName.data()) == name;
			});
		};
		vk::PhysicalDeviceRayQueryFeaturesKHR              ray_query {};
		vk::PhysicalDeviceAccelerationStructureFeaturesKHR structures {.pNext = &ray_query};
		const bool query_structures = measure_acceleration_storage &&
		                              has_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
		                              has_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
		                              has_extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
		vk::PhysicalDeviceRobustness2FeaturesEXT supported_robustness {.pNext = query_structures ? &structures : nullptr};
		vk::PhysicalDeviceVulkan12Features supported12 {.pNext = &supported_robustness};
		vk::PhysicalDeviceVulkan11Features supported11 {.pNext = &supported12};
		vk::PhysicalDeviceVulkan13Features supported13 {.pNext = &supported11};
		vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR layouts {};
		if (has_extension(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)) {
			layouts.pNext = supported_robustness.pNext;
			supported_robustness.pNext = &layouts;
		}
		vk::PhysicalDeviceFeatures2 supported {.pNext = &supported13};
		physical.getFeatures2(&supported);
		if (sparse && (!supported.features.sparseBinding || !supported.features.sparseResidencyBuffer)) {
			return false;
		}
		if (!supported.features.shaderInt64 || !supported.features.sampleRateShading ||
		    !supported_robustness.nullDescriptor ||
		    (require_tiling && (!supported11.storageBuffer16BitAccess ||
		                        !supported12.storageBuffer8BitAccess)) ||
		    !supported12.descriptorBindingSampledImageUpdateAfterBind ||
		    !supported12.descriptorBindingUpdateUnusedWhilePending ||
		    !supported12.descriptorBindingPartiallyBound || !supported12.hostQueryReset ||
		    (requireUniformBufferStandardLayout && !supported12.uniformBufferStandardLayout) ||
		    !supported12.timelineSemaphore || !supported12.bufferDeviceAddress ||
		    !supported13.synchronization2 || !supported13.dynamicRendering) {
			return false;
		}
		vk::PhysicalDeviceRobustness2FeaturesEXT robustness {.nullDescriptor = VK_TRUE};
		vk::PhysicalDeviceVulkan12Features features12 {
		    .pNext = &robustness,
		    .storageBuffer8BitAccess = supported12.storageBuffer8BitAccess,
		    .shaderSampledImageArrayNonUniformIndexing = supported12.shaderSampledImageArrayNonUniformIndexing,
		    .shaderStorageBufferArrayNonUniformIndexing = supported12.shaderStorageBufferArrayNonUniformIndexing,
		    .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
		    .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
		    .descriptorBindingPartiallyBound = VK_TRUE,
		    .descriptorBindingVariableDescriptorCount = supported12.descriptorBindingVariableDescriptorCount,
		    .runtimeDescriptorArray = supported12.runtimeDescriptorArray,
		    .uniformBufferStandardLayout = requireUniformBufferStandardLayout,
		    .hostQueryReset = VK_TRUE,
		    .timelineSemaphore = VK_TRUE,
		    .bufferDeviceAddress = VK_TRUE};
		vk::PhysicalDeviceVulkan11Features features11 {
		    .pNext = &features12,
		    .storageBuffer16BitAccess = supported11.storageBuffer16BitAccess,
		    .shaderDrawParameters = supported11.shaderDrawParameters};
		const vk::PhysicalDeviceVulkan13Features features13 {
		    .pNext = &features11,
		    .pipelineCreationCacheControl = driverCacheProbe ? supported13.pipelineCreationCacheControl : VK_FALSE,
		    .synchronization2 = VK_TRUE, .dynamicRendering = VK_TRUE, .maintenance4 = supported13.maintenance4};
		vk::PhysicalDeviceFeatures core_features {
		    .sampleRateShading = VK_TRUE,
		    .textureCompressionBC = supported.features.textureCompressionBC,
		    .shaderStorageImageMultisample = supported.features.shaderStorageImageMultisample,
		    .shaderClipDistance = supported.features.shaderClipDistance,
		    .shaderInt64 = VK_TRUE};
		core_features.depthClamp = enableGraphicsPipelineLibrary ? supported.features.depthClamp : VK_FALSE;
		core_features.sparseBinding         = sparse ? VK_TRUE : VK_FALSE;
		core_features.shaderSampledImageArrayDynamicIndexing = supported.features.shaderSampledImageArrayDynamicIndexing;
		core_features.sparseResidencyBuffer = sparse ? VK_TRUE : VK_FALSE;
		const std::array<float, 2> priorities {1.0f, 1.0f};
		const auto main_family = static_cast<uint32_t>(family - families.begin());
		std::array<vk::DeviceQueueCreateInfo, 3> queue_infos {};
		queue_infos[0] = vk::DeviceQueueCreateInfo {.queueFamilyIndex = main_family, .queueCount = 1, .pQueuePriorities = priorities.data()};
		uint32_t queue_count = 1;
		uint32_t readback_family = static_cast<uint32_t>(-1);
		uint32_t sparse_family = static_cast<uint32_t>(-1);
		uint32_t sparse_index = 0;
		if (sparse) {
			for (uint32_t index = 0; index < families.size(); index++) {
				const auto flags = families[index].queueFlags;
				if (index != main_family && families[index].queueCount != 0 && (flags & vk::QueueFlagBits::eTransfer) &&
				    !(flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute))) {
					readback_family = index;
					queue_infos[queue_count++] = vk::DeviceQueueCreateInfo {
					    .queueFamilyIndex = index, .queueCount = 1, .pQueuePriorities = priorities.data()};
					break;
				}
			}
			for (uint32_t index = 0; index < families.size(); index++) {
				if (index != main_family && index != readback_family && families[index].queueCount != 0 &&
				    (families[index].queueFlags & vk::QueueFlagBits::eSparseBinding)) {
					sparse_family = index;
					queue_infos[queue_count++] = vk::DeviceQueueCreateInfo {
					    .queueFamilyIndex = index, .queueCount = 1, .pQueuePriorities = priorities.data()};
					break;
				}
			}
			if (sparse_family == static_cast<uint32_t>(-1)) {
				if (!(families[main_family].queueFlags & vk::QueueFlagBits::eSparseBinding)) {
					return false;
				}
				sparse_family = main_family;
				if (families[main_family].queueCount >= 2) {
					queue_infos[0].queueCount = 2;
					sparse_index = 1;
				}
			}
		}
		std::vector<const char*> enabled_extensions(required_extensions.begin(), required_extensions.end());
		if (markers) {
			graphics.buffer_marker_enabled = has_extension(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
			graphics.checkpoints_enabled = has_extension(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
			if (graphics.buffer_marker_enabled) enabled_extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
			if (graphics.checkpoints_enabled) enabled_extensions.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
		}
		const bool host_memory = host_pointer_import && has_extension(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
		const bool budget = (report_budget || measure_acceleration_storage) && has_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
		if (budget) enabled_extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
		acceleration_storage = structures.accelerationStructure && ray_query.rayQuery;
		if (acceleration_storage) {
			enabled_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
			enabled_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
			enabled_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
			ray_query  = vk::PhysicalDeviceRayQueryFeaturesKHR {.rayQuery = VK_TRUE};
			structures = vk::PhysicalDeviceAccelerationStructureFeaturesKHR {.pNext = &ray_query, .accelerationStructure = VK_TRUE};
			robustness.pNext = &structures;
		}
		if (layouts.unifiedImageLayouts) {
			enabled_extensions.push_back(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
			layouts.unifiedImageLayoutsVideo = VK_FALSE;
			layouts.pNext = robustness.pNext;
			robustness.pNext = &layouts;
		}
		if (host_memory) enabled_extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
		bool gpl_enabled = false;
		vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_features {};
		if (enableGraphicsPipelineLibrary && has_extension(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) &&
		    has_extension(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME)) {
			vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT> queried;
			physical.getFeatures2(&queried.get<vk::PhysicalDeviceFeatures2>());
			if (queried.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>().graphicsPipelineLibrary) {
				enabled_extensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
				enabled_extensions.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
				gpl_features.graphicsPipelineLibrary = VK_TRUE;
				gpl_features.pNext = robustness.pNext;
				robustness.pNext = &gpl_features;
				gpl_enabled = true;
			}
		}
#ifdef __linux__
		if (const char* value = std::getenv("KYTY_HOST_IMPORT_DMA_BUF"); sparse && value != nullptr && std::string_view(value) == "1" &&
		    has_extension(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) && has_extension(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
			enabled_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
			enabled_extensions.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
			graphics.external_memory_dma_buf_enabled = true;
		}
#endif
		bool disable_internal_cache = false;
		if (features13.pipelineCreationCacheControl && has_extension(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) &&
		    has_extension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
			vk::StructureChain<vk::PhysicalDeviceProperties2, vk::PhysicalDevicePipelineBinaryPropertiesKHR> binary_properties;
			physical.getProperties2(&binary_properties.get<vk::PhysicalDeviceProperties2>());
			vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceMaintenance5FeaturesKHR,
			                   vk::PhysicalDevicePipelineBinaryFeaturesKHR> binary_features;
			physical.getFeatures2(&binary_features.get<vk::PhysicalDeviceFeatures2>());
			disable_internal_cache =
			    binary_properties.get<vk::PhysicalDevicePipelineBinaryPropertiesKHR>().pipelineBinaryInternalCacheControl &&
			    binary_features.get<vk::PhysicalDeviceMaintenance5FeaturesKHR>().maintenance5 &&
			    binary_features.get<vk::PhysicalDevicePipelineBinaryFeaturesKHR>().pipelineBinaries;
			if (disable_internal_cache) {
				enabled_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
				enabled_extensions.push_back(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
			}
		}
		vk::DevicePipelineBinaryInternalCacheControlKHR internal_cache_control {
		    .pNext = &features13, .disableInternalCache = VK_TRUE};
		vk::PhysicalDevicePipelineBinaryFeaturesKHR pipeline_binary {
		    .pNext = &internal_cache_control, .pipelineBinaries = VK_TRUE};
		const vk::PhysicalDeviceMaintenance5FeaturesKHR maintenance5 {.pNext = &pipeline_binary, .maintenance5 = VK_TRUE};
		const void* enabled_features = disable_internal_cache ? static_cast<const void*>(&maintenance5) : &features13;
		const vk::DeviceCreateInfo device_info {
		    .pNext = enabled_features, .queueCreateInfoCount = queue_count, .pQueueCreateInfos = queue_infos.data(),
		    .enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size()),
		    .ppEnabledExtensionNames = enabled_extensions.data(),
		    .pEnabledFeatures = &core_features};
		if (physical.createDevice(&device_info, nullptr, &graphics.device) != vk::Result::eSuccess) {
			return false;
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.device);
		graphics.physical_device = physical;
		graphics.runtime_descriptor_arrays = features12.runtimeDescriptorArray && features12.descriptorBindingVariableDescriptorCount &&
		                                     core_features.shaderSampledImageArrayDynamicIndexing;
		graphics.image_heap_descriptor_indexing = features12.runtimeDescriptorArray == VK_TRUE &&
		                                          features12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
		                                          features12.descriptorBindingPartiallyBound == VK_TRUE &&
		                                          features12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE;
		graphics.memory_budget_ext_enabled = budget;
		graphics.maintenance4_enabled = features13.maintenance4 == VK_TRUE;
		graphics.pipeline_cache_lookup_enabled = features13.pipelineCreationCacheControl == VK_TRUE;
		graphics.pipeline_library_enabled = gpl_enabled;
		graphics.pipeline_binary_internal_cache_disabled = disable_internal_cache;
		graphics.unified_image_layouts_enabled = layouts.unifiedImageLayouts;
		graphics.physical_device_properties = properties.properties;
		graphics.subgroup_supported_stages = properties11.subgroupSupportedStages;
		graphics.subgroup_supported_operations = properties11.subgroupSupportedOperations;
		if (!core_features.shaderStorageImageMultisample) {
			graphics.physical_device_properties.limits.storageImageSampleCounts = vk::SampleCountFlagBits::e1;
		}
		graphics.physical_device_memory_properties = physical.getMemoryProperties();
		if (host_memory) {
			vk::PhysicalDeviceExternalMemoryHostPropertiesEXT host_properties {};
			vk::PhysicalDeviceProperties2                     with_host {.pNext = &host_properties};
			physical.getProperties2(&with_host);
			graphics.external_memory_host_enabled = true;
			graphics.host_pointer_alignment       = host_properties.minImportedHostPointerAlignment;
		}
		graphics.queue_family = main_family;
		graphics.device.getQueue(graphics.queue_family, 0, &graphics.queue);
		graphics.readback_family = readback_family;
		if (readback_family != static_cast<uint32_t>(-1)) {
			graphics.device.getQueue(readback_family, 0, &graphics.readback_queue);
		}
		graphics.sparse_buffers_enabled = sparse;
		graphics.sparse_family = sparse_family;
		graphics.sparse_queue_index = sparse_index;
		if (sparse) {
			graphics.device.getQueue(sparse_family, sparse_index, &graphics.sparse_queue);
			constexpr uint64_t GiB   = uint64_t {1} << 30u;
			const uint64_t     space = graphics.physical_device_properties.limits.sparseAddressSpaceSize;
			if (space < 64 * GiB) {
				graphics.mirror_base = 8 * GiB;
#if defined(ANYPS5_ENABLE_ASAN) && defined(__x86_64__)
				graphics.mirror_base += GuestArena::GuestAddressOffset;
#endif
				graphics.mirror_size = std::min<uint64_t>(4 * GiB, space & ~(GiB - 1));
			}
		}
		graphics.occlusion_queries_enabled = true;
		return true;
	}
};

}

#endif
