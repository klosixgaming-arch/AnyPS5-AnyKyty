#include "TestVulkanDevice.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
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
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
using BindingKind    = Recompiler::IR::DescriptorBindingKind;

constexpr const char* Name           = "kyty_shim_rdna2_alu_parity";
constexpr int         SkippedExit    = 77;
constexpr uint32_t    UserDataDwords = 16u;
constexpr uint32_t    StrideWord3    = 0x11016facu;
constexpr uint32_t    HostSubgroup   = 32u;

uint32_t g_failures = 0;

void Require(bool value, const std::string& what) {
	if (value) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
	std::abort();
}

void Check(bool value, const std::string& what) {
	if (value) return;
	if (g_failures++ < 24) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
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

std::string Hex64(uint64_t value) {
	char text[24];
	std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(value));
	return text;
}

constexpr uint32_t Vgpr(uint32_t reg) {
	return 256u + reg;
}

constexpr uint32_t InlineZero = 0x80u;

void AppendVop1(std::vector<uint32_t>& code, uint32_t op, uint32_t dst, uint32_t src0) {
	code.push_back(0x7e000000u | ((dst & 0xffu) << 17u) | ((op & 0xffu) << 9u) | (src0 & 0x1ffu));
}

void AppendVop2(std::vector<uint32_t>& code, uint32_t op, uint32_t dst, uint32_t src0, uint32_t vsrc1) {
	code.push_back(((op & 0x3fu) << 25u) | ((dst & 0xffu) << 17u) | ((vsrc1 & 0xffu) << 9u) | (src0 & 0x1ffu));
}

void AppendVMovLit(std::vector<uint32_t>& code, uint32_t dst, uint32_t imm) {
	AppendVop1(code, 0x01u, dst, 0xffu);
	code.push_back(imm);
}

void AppendVop3(std::vector<uint32_t>& code, uint32_t op, uint32_t dst, uint32_t src0, uint32_t src1,
                uint32_t src2 = 0x80u, uint32_t abs_mask = 0u, uint32_t neg_mask = 0u) {
	code.push_back(0xd4000000u | ((op & 0x3ffu) << 16u) | ((abs_mask & 0x7u) << 8u) | (dst & 0xffu));
	code.push_back(((neg_mask & 0x7u) << 29u) | ((src2 & 0x1ffu) << 18u) | ((src1 & 0x1ffu) << 9u) | (src0 & 0x1ffu));
}

void AppendSop1(std::vector<uint32_t>& code, uint32_t op, uint32_t dst, uint32_t src0) {
	code.push_back(0xbe800000u | ((dst & 0x7fu) << 16u) | ((op & 0xffu) << 8u) | (src0 & 0xffu));
}

void AppendMubuf(std::vector<uint32_t>& code, uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc,
                 uint32_t offset) {
	code.push_back(0xe0002000u | ((op & 0x7fu) << 18u) | (offset & 0xfffu));
	code.push_back(0x80000000u | (((srsrc >> 2u) & 0x1fu) << 16u) | ((vdata & 0xffu) << 8u) | (vaddr & 0xffu));
}

void AppendWait(std::vector<uint32_t>& code) {
	code.push_back(0xbf8c0000u);
}

void AppendEnd(std::vector<uint32_t>& code) {
	code.push_back(0xbf810000u);
}

struct Gpu {
	vk::Instance                       instance;
	vk::PhysicalDevice                 physical;
	vk::Device                         device;
	vk::Queue                          queue;
	uint32_t                           family = 0;
	vk::PhysicalDeviceMemoryProperties memory;
	uint32_t                           compute_subgroup = 0;
	uint32_t                           min_subgroup     = 0;
	uint32_t                           max_subgroup     = 0;
	bool                               subgroup_control = false;
	std::string                        name;
};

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
		vk::PhysicalDeviceFeatures2 supported;
		candidate.getFeatures2(&supported);
		if (supported.features.shaderFloat64 != VK_TRUE) continue;
		const auto families = candidate.getQueueFamilyProperties();
		const auto compute  = std::ranges::find_if(families, [](const auto& queue) {
			return static_cast<bool>(queue.queueFlags & vk::QueueFlagBits::eCompute);
		});
		if (compute == families.end()) continue;
		const bool software = candidate.getProperties().deviceType == vk::PhysicalDeviceType::eCpu;
		if (gpu.physical && software) continue;
		gpu.physical = candidate;
		gpu.family   = static_cast<uint32_t>(compute - families.begin());
		if (!software) break;
	}
	if (!gpu.physical) {
		gpu.instance.destroy();
		why = "no matching Vulkan 1.3 device with shaderFloat64 and compute queue";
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
	features13.robustImageAccess         = VK_FALSE;
	features.features.robustBufferAccess = VK_FALSE;
	features.features.shaderFloat64      = VK_TRUE;

	const float               priority = 1.0f;
	vk::DeviceQueueCreateInfo queue_info;
	queue_info.queueFamilyIndex = gpu.family;
	queue_info.queueCount       = 1;
	queue_info.pQueuePriorities = &priority;
	vk::DeviceCreateInfo device_info;
	device_info.pNext                = &features;
	device_info.queueCreateInfoCount = 1;
	device_info.pQueueCreateInfos    = &queue_info;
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
	gpu.min_subgroup     = properties13.minSubgroupSize;
	gpu.max_subgroup     = properties13.maxSubgroupSize;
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
	result.bytes  = std::max<uint64_t>((bytes + 15u) & ~uint64_t {15u}, 16u);
	info.size     = result.bytes;
	info.usage    = usage;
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
	Require(static_cast<bool>(result.memory), "no host-visible memory");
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

void RequireValidSpirv(const std::vector<uint32_t>& spirv, const std::string& what) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	Require(tools.Validate(spirv), what + ": invalid SPIR-V: " + messages);
}

std::string DisassembleSpirv(const std::vector<uint32_t>& spirv) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          text;
	Require(tools.Disassemble(spirv, &text, SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES), "disassembly failed");
	return text;
}

std::array<uint32_t, 4> BufferDescriptor(const void* data, uint32_t records) {
	const auto address = reinterpret_cast<uintptr_t>(data);
	return {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), records,
	        StrideWord3};
}

std::vector<uint32_t> CompileAndRun(const Gpu& gpu, const char* name, std::span<const uint32_t> code,
                                    std::span<const uint32_t> input, std::vector<uint32_t>& output,
                                    uint32_t threads_per_group, uint32_t wave_size) {
	std::array<uint32_t, UserDataDwords> user_data {};
	const auto in_desc  = BufferDescriptor(input.data(), static_cast<uint32_t>(input.size()));
	const auto out_desc = BufferDescriptor(output.data(), static_cast<uint32_t>(output.size()));
	std::ranges::copy(in_desc, user_data.begin());
	std::ranges::copy(out_desc, user_data.begin() + 4u);

	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = threads_per_group;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = wave_size;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1u;
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = wave_size;
	options.user_data_base     = 0u;
	options.shader_hash        = 0xaa0001u;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	const auto source          = Recompiler::PrepareShaderSource(code, options);
	auto       translated      = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan            = Recompiler::IR::ExtractResourcePlan(translated.program);
	const Recompiler::IR::SrtRuntime       runtime {.user_data = user_data};
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	Require(Recompiler::IR::MaterializeResources(plan, runtime, snapshot, specialization),
	        std::string(name) + ": failed to materialize resources");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	RequireValidSpirv(compiled.spirv, name);

	const auto  info         = std::move(compiled.program).TakeCompiledInfo();
	const auto& layout       = info.bindings;
	const auto  buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	Require(buffer_count == 2u, std::string(name) + ": expected 2 buffers");
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = user_data[info.info.user_data_registers[i] - info.user_data_base];
	}
	std::vector<HostBuffer> buffers(buffer_count);
	std::vector<void*>      targets(buffer_count, nullptr);
	std::vector<bool>       written(buffer_count, false);
	for (uint32_t i = 0; i < info.info.buffers.size(); i++) {
		const auto&          resource = info.info.buffers[i];
		const auto           index    = resource.descriptor_index;
		ShaderBufferResource desc;
		std::copy_n(snapshot.buffers[i].dwords.begin(), std::size(desc.fields), desc.fields);
		auto*      host  = reinterpret_cast<void*>(static_cast<uintptr_t>(desc.Base48()));
		const auto bytes = desc.GetSize();
		buffers[index]   = CreateHostBuffer(gpu, bytes);
		targets[index]   = host;
		written[index]   = resource.written;
		std::memcpy(buffers[index].mapped, host, bytes);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(bytes);
	}
	Require(Recompiler::IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        std::string(name) + ": WriteSnapshotWords failed");
	HostBuffer extent_buffer;
	if (layout.dispatch_thread_dword != Recompiler::IR::PushData::NoStart) {
		auto* words   = shader_data.data() + layout.dispatch_thread_dword;
		extent_buffer = CreateHostBuffer(gpu, 16u, vk::BufferUsageFlagBits::eStorageBuffer |
		                                               vk::BufferUsageFlagBits::eShaderDeviceAddress);
		vk::BufferDeviceAddressInfo address_info;
		address_info.buffer = extent_buffer.buffer;
		const uint32_t direct[3] {0u, 0u, 0u};
		Recompiler::IR::WriteDispatchExtent(words, direct, gpu.device.getBufferAddress(address_info));
	}
	Recompiler::IR::PushData push;
	std::ranges::copy(shader_data, push.dwords.begin() + layout.push_data_start_dword);

	const vk::DescriptorSetLayoutBinding binding {
	    Recompiler::IR::NativeBinding(ShaderType::Compute, BindingKind::Buffers), vk::DescriptorType::eStorageBuffer,
	    buffer_count, vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo set_layout_info {.bindingCount = 1, .pBindings = &binding};
	const auto set_layout = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "set layout creation");
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, Recompiler::IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {
	    .setLayoutCount = 1, .pSetLayouts = &set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range};
	const auto pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "pipeline layout creation");
	vk::ShaderModuleCreateInfo module_info {
	    .codeSize = compiled.spirv.size() * sizeof(uint32_t), .pCode = compiled.spirv.data()};
	const auto module = Checked(gpu.device.createShaderModule(module_info), "module creation");

	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup;
	vk::ComputePipelineCreateInfo                         pipeline_info;
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = module;
	pipeline_info.stage.pName  = "main";
	if (gpu.subgroup_control && gpu.min_subgroup <= HostSubgroup && HostSubgroup <= gpu.max_subgroup) {
		subgroup.requiredSubgroupSize = HostSubgroup;
		pipeline_info.stage.pNext     = &subgroup;
	}
	pipeline_info.layout = pipeline_layout;
	vk::Pipeline pipeline;
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline), "pipeline creation");

	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eStorageBuffer, buffer_count};
	vk::DescriptorPoolCreateInfo pool_info {.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size};
	const auto pool = Checked(gpu.device.createDescriptorPool(pool_info), "descriptor pool creation");
	vk::DescriptorSetAllocateInfo set_info {.descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout};
	vk::DescriptorSet set;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &set), "descriptor set allocation");
	std::vector<vk::DescriptorBufferInfo> buffer_infos;
	for (const auto& buffer: buffers) buffer_infos.push_back({buffer.buffer, 0u, VK_WHOLE_SIZE});
	vk::WriteDescriptorSet write {.dstSet          = set,
	                              .dstBinding      = binding.binding,
	                              .descriptorCount = buffer_count,
	                              .descriptorType  = vk::DescriptorType::eStorageBuffer,
	                              .pBufferInfo     = buffer_infos.data()};
	gpu.device.updateDescriptorSets(1, &write, 0, nullptr);

	vk::CommandPoolCreateInfo command_pool_info {.queueFamilyIndex = gpu.family};
	const auto command_pool = Checked(gpu.device.createCommandPool(command_pool_info), "command pool creation");
	vk::CommandBufferAllocateInfo command_info {
	    .commandPool = command_pool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer allocation");
	vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	Checked(command.begin(begin), "command buffer begin");
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &set, 0, nullptr);
	command.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1u, 1u, 1u);
	vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	                           .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	Checked(command.end(), "command buffer end");
	vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	Checked(gpu.queue.submit(1, &submit, nullptr), "submission");
	Checked(gpu.queue.waitIdle(), "queue wait");

	for (uint32_t index = 0; index < buffer_count; index++) {
		if (written[index]) std::memcpy(targets[index], buffers[index].mapped, buffers[index].bytes);
		DestroyHostBuffer(gpu, buffers[index]);
	}
	if (extent_buffer.buffer) DestroyHostBuffer(gpu, extent_buffer);
	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyDescriptorPool(pool);
	gpu.device.destroyPipeline(pipeline);
	gpu.device.destroyShaderModule(module);
	gpu.device.destroyPipelineLayout(pipeline_layout);
	gpu.device.destroyDescriptorSetLayout(set_layout);
	return compiled.spirv;
}

void TestPackedNormNan(const Gpu& gpu, uint32_t wave_size) {
	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10, 0x82u, 0);
	AppendMubuf(code, 0x0cu, 1, 10, 0, 0);
	AppendMubuf(code, 0x0cu, 2, 10, 0, 4);
	AppendWait(code);
	AppendVop3(code, 0x368u, 3, Vgpr(1), Vgpr(2));
	AppendVop3(code, 0x369u, 4, Vgpr(1), Vgpr(2));
	AppendMubuf(code, 0x1cu, 3, 10, 4, 0);
	AppendMubuf(code, 0x1cu, 4, 10, 4, 4);
	AppendEnd(code);

	constexpr uint32_t count = 512u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);

	struct Pair {
		uint32_t a;
		uint32_t b;
		uint32_t expected_snorm;
		uint32_t expected_unorm;
	};
	constexpr uint32_t one = 0x3f800000u, minus_one = 0xbf800000u, zero = 0x00000000u, minus_zero = 0x80000000u,
	                   qnan = 0x7fc12345u, snan = 0x7fa00000u, neg_nan = 0xffc00001u,
	                   pos_inf = 0x7f800000u, neg_inf = 0xff800000u, denorm = 0x00000001u;
	constexpr std::array edges {
	    Pair {qnan, one, 0x7fff0000u, 0xffff0000u},
	    Pair {minus_one, qnan, 0x00008001u, 0x00000000u},
	    Pair {snan, one, 0x7fff0000u, 0xffff0000u},
	    Pair {neg_nan, qnan, 0x00000000u, 0x00000000u},
	    Pair {pos_inf, neg_inf, 0x80017fffu, 0x0000ffffu},
	    Pair {zero, minus_zero, 0x00000000u, 0x00000000u},
	    Pair {denorm, qnan, 0x00000000u, 0x00000000u},
	    Pair {0x40200000u, 0xc0200000u, 0x80017fffu, 0x0000ffffu},
	};
	for (uint32_t i = 0; i < count; i++) {
		if (i < edges.size()) {
			input[i * 4u + 0u] = edges[i].a;
			input[i * 4u + 1u] = edges[i].b;
		} else {
			input[i * 4u + 0u] = (i & 1u) != 0u ? qnan : one;
			input[i * 4u + 1u] = (i & 2u) != 0u ? neg_nan : minus_one;
		}
	}

	CompileAndRun(gpu, "PackedNormNan", code, input, output, count, wave_size);
	for (uint32_t i = 0; i < edges.size(); i++) {
		Check(output[i * 4u + 0u] == edges[i].expected_snorm,
		      "pknorm_i16 row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
		          Hex(output[i * 4u + 0u]) + ", expected " + Hex(edges[i].expected_snorm));
		Check(output[i * 4u + 1u] == edges[i].expected_unorm,
		      "pknorm_u16 row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
		          Hex(output[i * 4u + 1u]) + ", expected " + Hex(edges[i].expected_unorm));
	}
	for (uint32_t i = static_cast<uint32_t>(edges.size()); i < count; i++) {
		const uint32_t lo = (i & 1u) != 0u ? 0x0000u : 0x7fffu;
		const uint32_t hi = (i & 2u) != 0u ? 0x0000u : 0x8001u;
		const uint32_t ex = lo | (hi << 16u);
		Check(output[i * 4u + 0u] == ex,
		      "pknorm_i16 stress idx " + std::to_string(i) + ": got " + Hex(output[i * 4u + 0u]) +
		          ", expected " + Hex(ex));
	}
}

void TestMed3TiesAndNans(const Gpu& gpu, uint32_t wave_size) {
	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10, 0x82u, 0);
	AppendMubuf(code, 0x0cu, 1, 10, 0, 0);
	AppendMubuf(code, 0x0cu, 2, 10, 0, 4);
	AppendMubuf(code, 0x0cu, 3, 10, 0, 8);
	AppendWait(code);
	AppendVop3(code, 0x157u, 4, Vgpr(1), Vgpr(2), Vgpr(3));
	AppendVop3(code, 0x357u, 5, Vgpr(1), Vgpr(2), Vgpr(3));
	AppendMubuf(code, 0x1cu, 4, 10, 4, 0);
	AppendMubuf(code, 0x1cu, 5, 10, 4, 4);
	AppendEnd(code);

	struct Row {
		uint32_t a;
		uint32_t b;
		uint32_t c;
		uint32_t expected_f32;
	};
	constexpr std::array rows {
	    Row {0x7fc01234u, 0x3f800000u, 0x40000000u, 0x3f800000u},
	    Row {0x3f800000u, 0x7fc01234u, 0x40000000u, 0x3f800000u},
	    Row {0x3f800000u, 0x40000000u, 0x7fc01234u, 0x3f800000u},
	    Row {0x40400000u, 0x40000000u, 0x7fc01234u, 0x40000000u},
	    Row {0x40400000u, 0x7fc01234u, 0x40000000u, 0x40000000u},
	    Row {0x80000000u, 0x00000000u, 0x3f800000u, 0x00000000u},
	    Row {0x00000000u, 0x80000000u, 0xbf800000u, 0x80000000u},
	    Row {0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u},
	    Row {0x00000000u, 0x00000000u, 0x80000000u, 0x00000000u},
	    Row {0x80000000u, 0x00000000u, 0x80000000u, 0x80000000u},
	    Row {0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u},
	    Row {0xbf800000u, 0x80000000u, 0x00000000u, 0x80000000u},
	    Row {0xbf800000u, 0x00000000u, 0x80000000u, 0x80000000u},
	    Row {0x80000000u, 0xbf800000u, 0x00000000u, 0x80000000u},
	    Row {0x00000000u, 0xbf800000u, 0x80000000u, 0x80000000u},
	    Row {0x80000000u, 0x00000000u, 0xbf800000u, 0x80000000u},
	    Row {0x7fc01234u, 0x80000000u, 0x00000000u, 0x80000000u},
	    Row {0x3f800000u, 0x40400000u, 0x40000000u, 0x40000000u},
	    Row {0xc0400000u, 0xbf800000u, 0xc0000000u, 0xc0000000u},
	    Row {0xff800000u, 0x7f800000u, 0x3f800000u, 0x3f800000u},
	    Row {0x00000001u, 0x7f800000u, 0x7fc01234u, 0x00000001u},
	    Row {0x80000001u, 0x80000001u, 0x00000000u, 0x80000001u},
	    Row {0x7fc01234u, 0x7fa00001u, 0xffc05678u, 0x7fc01234u},
	    Row {0x7fa00001u, 0xffc05678u, 0x40000000u, 0x40000000u},
	    Row {0x00000001u, 0x00000002u, 0x00000000u, 0x00000001u},
	    Row {0x80000001u, 0x80000002u, 0x80000000u, 0x80000001u},
	    Row {0xff800001u, 0xff800000u, 0x7f7fffffu, 0xff800000u},
	    Row {0xff800000u, 0x80000001u, 0x00000001u, 0x80000001u},
	    Row {0xff800001u, 0x00000001u, 0x80000001u, 0x80000001u},
	};
	constexpr uint32_t count = 256u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);
	for (uint32_t i = 0; i < count; i++) {
		if (i < rows.size()) {
			input[i * 4u + 0u] = rows[i].a;
			input[i * 4u + 1u] = rows[i].b;
			input[i * 4u + 2u] = rows[i].c;
		} else {
			input[i * 4u + 0u] = 0x80008000u;
			input[i * 4u + 1u] = 0x00000000u;
			input[i * 4u + 2u] = 0x80008000u;
		}
	}
	const auto spirv = CompileAndRun(gpu, "Med3TiesAndNans", code, input, output, count, wave_size);
	const auto asm_text = DisassembleSpirv(spirv);
	Check(asm_text.find("OpFOrdEqual") == std::string::npos,
	      "EmitFPMedTri32 still emits OpFOrdEqual against max3");

	for (uint32_t i = 0; i < rows.size(); i++) {
		Check(output[i * 4u + 0u] == rows[i].expected_f32,
		      "med3_f32 row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
		          Hex(output[i * 4u + 0u]) + ", expected " + Hex(rows[i].expected_f32));
	}
	for (uint32_t i = static_cast<uint32_t>(rows.size()); i < count; i++) {
		Check((output[i * 4u + 1u] & 0xffffu) == 0x8000u,
		      "med3_f16(-0, +0, -0) row " + std::to_string(i) + ": got " + Hex(output[i * 4u + 1u] & 0xffffu));
	}
}

void TestRsqF64(const Gpu& gpu, uint32_t wave_size) {
	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10, 0x82u, 0);
	AppendMubuf(code, 0x0cu, 3, 10, 0, 0);
	AppendMubuf(code, 0x0cu, 4, 10, 0, 4);
	AppendWait(code);
	code.push_back(0x7e0c6303u);
	AppendVop3(code, 0x1b1u, 8, Vgpr(3), 0x80u, 0x80u, 1u, 0u);
	AppendVMovLit(code, 12, 0x11111111u);
	AppendVMovLit(code, 13, 0x22222222u);
	AppendSop1(code, 0x04u, 20u, 126u);
	AppendSop1(code, 0x04u, 126u, InlineZero);
	code.push_back(0x7e186303u);
	AppendSop1(code, 0x04u, 126u, 20u);
	AppendMubuf(code, 0x1cu, 6, 10, 4, 0);
	AppendMubuf(code, 0x1cu, 7, 10, 4, 4);
	AppendMubuf(code, 0x1cu, 8, 10, 4, 8);
	AppendMubuf(code, 0x1cu, 12, 10, 4, 12);
	AppendEnd(code);

	constexpr uint64_t one = 0x3ff0000000000000ull, four = 0x4010000000000000ull,
	                   quarter = 0x3fd0000000000000ull, half_bits = 0x3fe0000000000000ull,
	                   two_bits = 0x4000000000000000ull, neg_four = 0xc010000000000000ull,
	                   sign = 0x8000000000000000ull, inf = 0x7ff0000000000000ull,
	                   qnan = 0x7ff8123456789abcull;
	struct Case {
		uint64_t input;
		uint64_t expected_vop1;
		uint32_t expected_vop3_lo;
		bool     vop1_nan;
		bool     vop3_nan;
	};
	constexpr std::array cases {
	    Case {one, one, static_cast<uint32_t>(one), false, false},
	    Case {four, half_bits, static_cast<uint32_t>(half_bits), false, false},
	    Case {quarter, two_bits, static_cast<uint32_t>(two_bits), false, false},
	    Case {0ull, inf, static_cast<uint32_t>(inf), false, false},
	    Case {sign, inf | sign, static_cast<uint32_t>(inf | sign), false, false},
	    Case {inf, 0ull, 0u, false, false},
	    Case {neg_four, 0ull, static_cast<uint32_t>(half_bits), true, false},
	    Case {qnan, 0ull, 0u, true, true},
	};
	constexpr uint32_t count = 64u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);
	for (uint32_t i = 0; i < count; i++) {
		const auto& c = cases[i % cases.size()];
		input[i * 4u + 0u] = static_cast<uint32_t>(c.input);
		input[i * 4u + 1u] = static_cast<uint32_t>(c.input >> 32u);
	}
	const auto spirv = CompileAndRun(gpu, "RsqF64", code, input, output, count, wave_size);
	const auto asm_text = DisassembleSpirv(spirv);
	Check(asm_text.find("OpCapability Float64") != std::string::npos &&
	          asm_text.find("InverseSqrt") != std::string::npos,
	      "V_RSQ_F64 SPIR-V missing Float64 capability or InverseSqrt");

	for (uint32_t i = 0; i < count; i++) {
		const auto&    c   = cases[i % cases.size()];
		const uint64_t got = static_cast<uint64_t>(output[i * 4u + 0u]) |
		                     (static_cast<uint64_t>(output[i * 4u + 1u]) << 32u);
		if (c.vop1_nan) {
			Check(std::isnan(std::bit_cast<double>(got)),
			      "rsq_f64 vop1 case " + std::to_string(i) + " expected NaN, got " + Hex64(got));
		} else {
			Check(got == c.expected_vop1,
			      "rsq_f64 vop1 case " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
			          Hex64(got) + ", expected " + Hex64(c.expected_vop1));
		}
		if (!c.vop3_nan) {
			Check(output[i * 4u + 2u] == c.expected_vop3_lo,
			      "rsq_f64 vop3 abs case " + std::to_string(i) + ": got " + Hex(output[i * 4u + 2u]) +
			          ", expected " + Hex(c.expected_vop3_lo));
		}
		Check(output[i * 4u + 3u] == 0x11111111u,
		      "rsq_f64 under zero EXEC modified destination: got " + Hex(output[i * 4u + 3u]));
	}
}

void TestVop2DppReversedSource1(const Gpu& gpu, uint32_t wave_size) {
	constexpr uint32_t threads         = 8u;
	constexpr uint32_t swap_quads      = 0x164u;
	constexpr uint32_t dpp16           = 250u;
	constexpr uint32_t dpp8            = 233u;
	constexpr uint32_t swap_quads_dpp8 = 0x688facu;
	const auto         dpp16_ctrl      = [](uint32_t vsrc0, uint32_t ctrl) {
        return (0xfu << 28u) | (0xfu << 24u) | ((ctrl & 0x1ffu) << 8u) | (vsrc0 & 0xffu);
    };

	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10u, 0x83u, 0u);
	AppendMubuf(code, 0x0cu, 9u, 10u, 0u, 0u);
	AppendWait(code);
	AppendVop2(code, 0x25u, 1u, Vgpr(0u), 9u);
	AppendVop1(code, 0x37u, 2u, Vgpr(1u));
	AppendSop1(code, 0x04u, 106u, 193u);
	AppendVop2(code, 0x27u, 3u, dpp16, 1u);
	code.push_back(dpp16_ctrl(0u, swap_quads));
	AppendVop2(code, 0x2au, 4u, dpp16, 1u);
	code.push_back(dpp16_ctrl(0u, swap_quads));
	AppendVop2(code, 0x1au, 5u, dpp16, 1u);
	code.push_back(dpp16_ctrl(0u, swap_quads));
	AppendVop2(code, 0x16u, 6u, dpp16, 1u);
	code.push_back(dpp16_ctrl(0u, swap_quads));
	AppendVop2(code, 0x18u, 7u, dpp16, 2u);
	code.push_back(dpp16_ctrl(0u, swap_quads));
	AppendVop2(code, 0x1au, 8u, dpp8, 1u);
	code.push_back(swap_quads_dpp8 << 8u);
	AppendWait(code);
	for (uint32_t r = 0; r < 6u; ++r) {
		AppendMubuf(code, 0x1cu, 3u + r, 10u, 4u, r * 4u);
	}
	AppendEnd(code);

	std::vector<uint32_t> input(threads * 8u, 0u);
	for (uint32_t lane = 0; lane < threads; ++lane) {
		input[lane * 8u] = 100u;
	}
	std::vector<uint32_t> output(threads * 8u, 0xdeadbeefu);
	CompileAndRun(gpu, "Vop2DppReversedSource1", code, input, output, threads, wave_size);
	for (uint32_t lane = 0; lane < threads; ++lane) {
		const uint32_t selected = 100u + (lane ^ 4u);
		const std::array<uint32_t, 6> expected {
		    selected - lane,
		    selected - lane - 1u,
		    selected << lane,
		    selected >> lane,
		    static_cast<uint32_t>(static_cast<int32_t>(~selected) >> lane),
		    selected << lane,
		};
		for (uint32_t r = 0; r < expected.size(); ++r) {
			Check(output[lane * 8u + r] == expected[r],
			      "dpp_rev_src1 wave=" + std::to_string(wave_size) + " lane=" + std::to_string(lane) +
			          " op=" + std::to_string(r) + ": got " + Hex(output[lane * 8u + r]) +
			          ", expected " + Hex(expected[r]));
		}
	}
}

void TestMinMaxAndCmpClassF32F16(const Gpu& gpu, uint32_t wave_size) {
	constexpr std::array<uint32_t, 10> f32_values {
	    0x7f800001u, 0x7fc00000u, 0xff800000u, 0xbf800000u, 0x80000001u,
	    0x80000000u, 0x00000000u, 0x00000001u, 0x3f800000u, 0x7f800000u,
	};
	constexpr std::array<uint32_t, 10> f16_values {
	    0x7c01u, 0x7e00u, 0xfc00u, 0xbc00u, 0x8001u,
	    0x8000u, 0x0000u, 0x0001u, 0x3c00u, 0x7c00u,
	};
	constexpr std::array<uint32_t, 10> masks {
	    0u, 0x3ffu, 1u, 2u, 3u, 7u, 0x2aau, 0x3c3u, 0xfffffc03u, 0xfffffc07u,
	};
	constexpr std::array<uint32_t, 16> minmax_pool {
	    0x00000000u, 0x80000000u, 0x00000001u, 0x00000002u,
	    0x80000001u, 0x80000002u, 0x3f800000u, 0xbf800000u,
	    0x40000000u, 0xc0000000u, 0x7f7fffffu, 0x7f800000u,
	    0xff800000u, 0x7fa00001u, 0x7fc01234u, 0xffc05678u,
	};

	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10u, 0x82u, 0u);
	AppendMubuf(code, 0x0cu, 1u, 10u, 0u, 0u);
	AppendMubuf(code, 0x0cu, 2u, 10u, 0u, 4u);
	AppendMubuf(code, 0x0cu, 3u, 10u, 0u, 8u);
	AppendMubuf(code, 0x0cu, 12u, 10u, 0u, 12u);
	AppendWait(code);
	AppendVop1(code, 0x01u, 11u, 0x81u);
	AppendVop2(code, 0x0fu, 4u, Vgpr(1u), 12u);
	AppendVop2(code, 0x10u, 5u, Vgpr(1u), 12u);
	AppendVop3(code, 0x088u, 106u, Vgpr(1u), Vgpr(3u));
	AppendVop2(code, 0x01u, 6u, InlineZero, 11u);
	AppendVop3(code, 0x08fu, 106u, Vgpr(2u), Vgpr(3u));
	AppendVop2(code, 0x01u, 7u, InlineZero, 11u);
	AppendVop3(code, 0x088u, 106u, Vgpr(1u), 0x83u);
	AppendVop2(code, 0x01u, 8u, InlineZero, 11u);
	AppendVop3(code, 0x08fu, 106u, Vgpr(2u), 0x87u);
	AppendVop2(code, 0x01u, 9u, InlineZero, 11u);
	AppendVop2(code, 0x1au, 7u, 0x81u, 7u);
	AppendVop2(code, 0x1au, 8u, 0x82u, 8u);
	AppendVop2(code, 0x1au, 9u, 0x83u, 9u);
	AppendVop2(code, 0x1cu, 6u, Vgpr(6u), 7u);
	AppendVop2(code, 0x1cu, 8u, Vgpr(8u), 9u);
	AppendVop2(code, 0x1cu, 6u, Vgpr(6u), 8u);
	AppendMubuf(code, 0x1cu, 4u, 10u, 4u, 0u);
	AppendMubuf(code, 0x1cu, 5u, 10u, 4u, 4u);
	AppendMubuf(code, 0x1cu, 6u, 10u, 4u, 8u);
	AppendEnd(code);

	constexpr uint32_t count = 256u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t cls  = i % 10u;
		const uint32_t m_id = (i / 10u) % 10u;
		input[i * 4u + 0u]  = i < 100u ? f32_values[cls] : minmax_pool[i & 15u];
		input[i * 4u + 1u]  = f16_values[cls] | ((i & 1u) != 0u ? 0x80000000u : 0x00000000u);
		input[i * 4u + 2u]  = masks[m_id];
		input[i * 4u + 3u]  = minmax_pool[(i >> 4u) & 15u];
	}
	CompileAndRun(gpu, "MinMaxAndCmpClassF32F16", code, input, output, count, wave_size);
	const auto is_nan = [](uint32_t v) { return (v & 0x7fffffffu) > 0x7f800000u; };
	const auto order  = [](uint32_t v) { return (v & 0x80000000u) != 0u ? ~v : (v | 0x80000000u); };
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t a       = input[i * 4u + 0u];
		const uint32_t b       = input[i * 4u + 3u];
		const uint32_t mask    = input[i * 4u + 2u];
		const uint32_t cls     = i % 10u;
		const uint32_t exp_min = is_nan(b) ? a : is_nan(a) ? b : (order(a) < order(b) ? a : b);
		const uint32_t exp_max = is_nan(b) ? a : is_nan(a) ? b : (order(a) >= order(b) ? a : b);
		Check(output[i * 4u + 0u] == exp_min,
		      "min_f32 row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
		          Hex(output[i * 4u + 0u]) + ", expected " + Hex(exp_min));
		Check(output[i * 4u + 1u] == exp_max,
		      "max_f32 row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
		          Hex(output[i * 4u + 1u]) + ", expected " + Hex(exp_max));
		if (i < 100u) {
			const uint32_t bit = 1u << cls;
			const uint32_t exp_cls = ((mask & bit) != 0u ? 1u : 0u) |
			                         ((mask & bit) != 0u ? 2u : 0u) |
			                         ((3u & bit) != 0u ? 4u : 0u) |
			                         ((7u & bit) != 0u ? 8u : 0u);
			Check(output[i * 4u + 2u] == exp_cls,
			      "cmp_class row " + std::to_string(i) + " wave=" + std::to_string(wave_size) + ": got " +
			          Hex(output[i * 4u + 2u]) + ", expected " + Hex(exp_cls));
		}
	}
}

void TestFloatCompare32ZeroDenorm(const Gpu& gpu, uint32_t wave_size) {
	constexpr std::array<uint32_t, 12> ops {
	    0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u,
	    0x09u, 0x0au, 0x0bu, 0x0cu, 0x0du, 0x0eu,
	};
	constexpr std::array<uint32_t, 20> pool {
	    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00400000u,
	    0x80400000u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
	    0x00800001u, 0x80800001u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu,
	    0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7f800001u, 0xffc00000u,
	};

	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10u, 0x82u, 0u);
	AppendMubuf(code, 0x0cu, 1u, 10u, 0u, 0u);
	AppendWait(code);
	AppendVop1(code, 0x01u, 4u, InlineZero);
	AppendVop1(code, 0x01u, 5u, InlineZero);
	for (uint32_t bit = 0; bit < ops.size(); ++bit) {
		AppendVMovLit(code, 11u, 1u << bit);
		AppendVop3(code, ops[bit], 106u, Vgpr(1u), InlineZero);
		AppendVop2(code, 0x01u, 6u, InlineZero, 11u);
		AppendVop2(code, 0x1cu, 4u, Vgpr(4u), 6u);
		AppendVop3(code, ops[bit], 106u, InlineZero, Vgpr(1u));
		AppendVop2(code, 0x01u, 7u, InlineZero, 11u);
		AppendVop2(code, 0x1cu, 5u, Vgpr(5u), 7u);
	}
	AppendMubuf(code, 0x1cu, 4u, 10u, 4u, 0u);
	AppendMubuf(code, 0x1cu, 5u, 10u, 4u, 4u);
	AppendEnd(code);

	constexpr uint32_t count = 32u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);
	for (uint32_t i = 0; i < count; ++i) {
		input[i * 4u] = pool[i % pool.size()];
	}
	CompileAndRun(gpu, "FloatCompare32ZeroDenorm", code, input, output, count, wave_size);

	const auto flush_f32 = [](uint32_t bits) -> float {
		if ((bits & 0x7fffffffu) < 0x00800000u) bits &= 0x80000000u;
		return std::bit_cast<float>(bits);
	};
	const auto eval_op = [](uint32_t op, float a, float b) -> bool {
		const bool nan = std::isnan(a) || std::isnan(b);
		switch (op) {
			case 0x01u: return !nan && a < b;
			case 0x02u: return !nan && a == b;
			case 0x03u: return !nan && a <= b;
			case 0x04u: return !nan && a > b;
			case 0x05u: return !nan && a != b;
			case 0x06u: return !nan && a >= b;
			case 0x09u: return nan || a < b;
			case 0x0au: return nan || a == b;
			case 0x0bu: return nan || a <= b;
			case 0x0cu: return nan || a > b;
			case 0x0du: return nan || a != b;
			case 0x0eu: return nan || a >= b;
			default: return false;
		}
	};
	for (uint32_t i = 0; i < count; ++i) {
		const float x       = flush_f32(input[i * 4u]);
		uint32_t    exp_rhs = 0u;
		uint32_t    exp_lhs = 0u;
		for (uint32_t bit = 0; bit < ops.size(); ++bit) {
			if (eval_op(ops[bit], x, 0.0f)) exp_rhs |= 1u << bit;
			if (eval_op(ops[bit], 0.0f, x)) exp_lhs |= 1u << bit;
		}
		Check(output[i * 4u + 0u] == exp_rhs,
		      "fcmp_zero_rhs row " + std::to_string(i) + " bits=" + Hex(input[i * 4u]) +
		          " wave=" + std::to_string(wave_size) + ": got " + Hex(output[i * 4u + 0u]) +
		          ", expected " + Hex(exp_rhs));
		Check(output[i * 4u + 1u] == exp_lhs,
		      "fcmp_zero_lhs row " + std::to_string(i) + " bits=" + Hex(input[i * 4u]) +
		          " wave=" + std::to_string(wave_size) + ": got " + Hex(output[i * 4u + 1u]) +
		          ", expected " + Hex(exp_lhs));
	}
}

void TestConvertF32ToIntFastPaths(Gpu& gpu, uint32_t wave_size) {
	const std::array<uint32_t, 16> pool {
	    0x00000000u, 0x80000000u, 0x3f000000u, 0x3f7fffffu,
	    0x3f800000u, 0x3fc00000u, 0x40000000u, 0xbf800000u,
	    0x4effffffu, 0x4f000000u, 0x4f7fffffu, 0x4f800000u,
	    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc01234u,
	};
	std::vector<uint32_t> code;
	AppendVop2(code, 0x1au, 10u, 0x82u, 0u);
	AppendMubuf(code, 0x0cu, 1u, 10u, 0u, 0u);
	AppendWait(code);
	code.push_back(0xd5038002u);
	code.push_back(0x00010101u);
	AppendVop1(code, 0x07u, 4u, Vgpr(2u));
	AppendVop1(code, 0x08u, 5u, Vgpr(2u));
	AppendVop2(code, 0x10u, 3u, InlineZero, 1u);
	AppendVop1(code, 0x07u, 6u, Vgpr(3u));
	AppendVop1(code, 0x08u, 7u, Vgpr(3u));
	AppendMubuf(code, 0x1cu, 4u, 10u, 4u, 0u);
	AppendMubuf(code, 0x1cu, 5u, 10u, 4u, 4u);
	AppendMubuf(code, 0x1cu, 6u, 10u, 4u, 8u);
	AppendMubuf(code, 0x1cu, 7u, 10u, 4u, 12u);
	AppendEnd(code);

	constexpr uint32_t count = 16u;
	std::vector<uint32_t> input(count * 4u, 0u);
	std::vector<uint32_t> output(count * 4u, 0xdeadbeefu);
	for (uint32_t i = 0; i < count; ++i) input[i * 4u] = pool[i];
	CompileAndRun(gpu, "ConvertF32ToIntFastPaths", code, input, output, count, wave_size);

	const auto cvt_u32 = [](float v) -> uint32_t {
		if (std::isnan(v) || v <= 0.0f) return 0u;
		if (v >= 4294967296.0f) return 0xffffffffu;
		return static_cast<uint32_t>(v);
	};
	const auto cvt_s32 = [](float v) -> uint32_t {
		if (std::isnan(v)) return 0u;
		if (v <= -2147483648.0f) return 0x80000000u;
		if (v >= 2147483648.0f) return 0x7fffffffu;
		return static_cast<uint32_t>(static_cast<int32_t>(v));
	};
	for (uint32_t i = 0; i < count; ++i) {
		const float x   = std::bit_cast<float>(pool[i]);
		const float sat = std::isnan(x) ? 0.0f : std::clamp(x, 0.0f, 1.0f);
		const float mx  = std::isnan(x) ? 0.0f : std::max(x, 0.0f);
		Check(output[i * 4u + 0u] == cvt_u32(sat),
		      "cvt_sat_u32 row " + std::to_string(i) + " bits=" + Hex(pool[i]) +
		          " got=" + Hex(output[i * 4u + 0u]) + " exp=" + Hex(cvt_u32(sat)));
		Check(output[i * 4u + 1u] == cvt_s32(sat),
		      "cvt_sat_s32 row " + std::to_string(i) + " bits=" + Hex(pool[i]) +
		          " got=" + Hex(output[i * 4u + 1u]) + " exp=" + Hex(cvt_s32(sat)));
		Check(output[i * 4u + 2u] == cvt_u32(mx),
		      "cvt_max_u32 row " + std::to_string(i) + " bits=" + Hex(pool[i]) +
		          " got=" + Hex(output[i * 4u + 2u]) + " exp=" + Hex(cvt_u32(mx)));
		Check(output[i * 4u + 3u] == cvt_s32(mx),
		      "cvt_max_s32 row " + std::to_string(i) + " bits=" + Hex(pool[i]) +
		          " got=" + Hex(output[i * 4u + 3u]) + " exp=" + Hex(cvt_s32(mx)));
	}
}

}

int main() {
	const char* why = nullptr;
	auto opened = OpenGpu(why);
	if (!opened) return NoDevice(why);
	auto& gpu = *opened;
	std::printf("%s: %s\n", Name, gpu.name.c_str());
	for (const uint32_t wave: {32u, 64u}) {
		TestPackedNormNan(gpu, wave);
		TestMed3TiesAndNans(gpu, wave);
		TestMinMaxAndCmpClassF32F16(gpu, wave);
		TestRsqF64(gpu, wave);
		TestVop2DppReversedSource1(gpu, wave);
		TestFloatCompare32ZeroDenorm(gpu, wave);
		TestConvertF32ToIntFastPaths(gpu, wave);
	}
	CloseGpu(gpu);
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
