#include "TestVulkanDevice.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/shaderBindings.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;
namespace Decoder    = Recompiler::Decoder;
namespace CFG        = Recompiler::CFG;
using BindingKind    = IR::DescriptorBindingKind;

constexpr const char* Name           = "kyty_shim_buffer_oob_and_srt";
constexpr int         SkippedExit    = 77;
constexpr uint32_t    UserDataDwords = 16u;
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

void AppendVop1(std::vector<uint32_t>& code, uint32_t op, uint32_t dst, uint32_t src0) {
	code.push_back(0x7e000000u | ((dst & 0xffu) << 17u) | ((op & 0xffu) << 9u) | (src0 & 0x1ffu));
}

void AppendVMovLit(std::vector<uint32_t>& code, uint32_t dst, uint32_t imm) {
	AppendVop1(code, 0x01u, dst, 0xffu);
	code.push_back(imm);
}

void AppendVMovU32(std::vector<uint32_t>& code, uint32_t dst, uint32_t imm) {
	AppendVMovLit(code, dst, imm);
}

void AppendSMovLit(std::vector<uint32_t>& code, uint32_t dst, uint32_t imm) {
	code.push_back(0xbe8003ffu | ((dst & 0x7fu) << 16u));
	code.push_back(imm);
}

void AppendMubuf(std::vector<uint32_t>& code, uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc,
                 uint32_t offset, bool idxen, bool glc = false, uint32_t soffset = 0x80u) {
	code.push_back(0xe0000000u | ((op & 0x7fu) << 18u) | (glc ? 0x4000u : 0u) | (idxen ? 0x2000u : 0u) |
	               (offset & 0xfffu));
	code.push_back(((soffset & 0xffu) << 24u) | (((srsrc >> 2u) & 0x1fu) << 16u) | ((vdata & 0xffu) << 8u) |
	               (vaddr & 0xffu));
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
		why = "no matching Vulkan 1.3 device with compute queue";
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
	vk::PhysicalDeviceDriverProperties   driver;
	vk::PhysicalDeviceProperties2        properties;
	driver.pNext     = &properties13;
	properties.pNext = &driver;
	gpu.physical.getProperties2(&properties);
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

std::array<uint32_t, 4> MakeStructuredBufferDesc(const void* data, uint32_t stride, uint32_t records,
                                                 uint32_t oob_select) {
	const auto address = reinterpret_cast<uintptr_t>(data);
	return {static_cast<uint32_t>(address),
	        static_cast<uint32_t>((address >> 32u) & 0xffffu) | ((stride & 0x3fffu) << 16u),
	        records,
	        DstSel(4, 5, 6, 7) | (1u << 24u) | ((oob_select & 3u) << 28u)};
}

void RunSingleBufferShader(const Gpu& gpu, const char* label, std::span<const uint32_t> code,
                           std::vector<uint32_t>& words, uint32_t records, uint32_t oob_select,
                           uint32_t wave_size, const Recompiler::Spirv::Profile* profile = nullptr,
                           uint32_t format_bits = 0u, uint32_t* branch_count = nullptr,
                           uint32_t* phi_count = nullptr) {
	std::array<uint32_t, UserDataDwords> user_data {};
	auto                                 desc = MakeStructuredBufferDesc(words.data(), 16u, records, oob_select);
	desc[3] |= (format_bits & 0x7fu) << 12u;
	std::ranges::copy(desc, user_data.begin());

	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = 1u;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = wave_size;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1u;
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = wave_size;
	options.user_data_base     = 0u;
	options.shader_hash        = 0x28220001u;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	if (profile != nullptr) {
		options.profile = profile;
	}

	const auto                       source     = Recompiler::PrepareShaderSource(code, options);
	auto                             translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto                       plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime             runtime {.user_data = user_data};
	IR::ResourceSnapshot             snapshot;
	IR::ResourceSpecialization       specialization;
	Require(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	        std::string(label) + ": failed to materialize resources");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	RequireValidSpirv(compiled.spirv, label);
	if (branch_count != nullptr || phi_count != nullptr) {
		uint32_t branches = 0u;
		uint32_t phis     = 0u;
		for (size_t i = 5u; i < compiled.spirv.size();) {
			const uint32_t word_count = compiled.spirv[i] >> 16u;
			const uint32_t opcode     = compiled.spirv[i] & 0xffffu;
			Require(word_count != 0u && i + word_count <= compiled.spirv.size(), "truncated SPIR-V");
			if (opcode == static_cast<uint32_t>(spv::OpBranchConditional)) ++branches;
			if (opcode == static_cast<uint32_t>(spv::OpPhi)) ++phis;
			i += word_count;
		}
		if (branch_count != nullptr) *branch_count = branches;
		if (phi_count != nullptr) *phi_count = phis;
	}

	const auto  info         = std::move(compiled.program).TakeCompiledInfo();
	const auto& layout       = info.bindings;
	const auto  buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	Require(buffer_count == 1u, std::string(label) + ": expected 1 buffer");
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = user_data[info.info.user_data_registers[i] - info.user_data_base];
	}
	const uint64_t backing_bytes = words.size() * sizeof(uint32_t);
	HostBuffer     gpu_buf       = CreateHostBuffer(gpu, backing_bytes);
	std::memcpy(gpu_buf.mapped, words.data(), backing_bytes);
	shader_data[layout.MemorySizeDword()] = static_cast<uint32_t>(backing_bytes);
	Require(IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        std::string(label) + ": WriteSnapshotWords failed");
	HostBuffer extent_buffer;
	if (layout.dispatch_thread_dword != IR::PushData::NoStart) {
		auto* words   = shader_data.data() + layout.dispatch_thread_dword;
		extent_buffer = CreateHostBuffer(gpu, 16u, vk::BufferUsageFlagBits::eStorageBuffer |
		                                               vk::BufferUsageFlagBits::eShaderDeviceAddress);
		vk::BufferDeviceAddressInfo address_info;
		address_info.buffer = extent_buffer.buffer;
		const uint32_t direct[3] {0u, 0u, 0u};
		IR::WriteDispatchExtent(words, direct, gpu.device.getBufferAddress(address_info));
	}
	IR::PushData push;
	std::ranges::copy(shader_data, push.dwords.begin() + layout.push_data_start_dword);

	const vk::DescriptorSetLayoutBinding binding {
	    IR::NativeBinding(ShaderType::Compute, BindingKind::Buffers), vk::DescriptorType::eStorageBuffer,
	    buffer_count, vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo set_layout_info {.bindingCount = 1, .pBindings = &binding};
	const auto set_layout = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "set layout");
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {
	    .setLayoutCount = 1, .pSetLayouts = &set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range};
	const auto pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "pipeline layout");
	vk::ShaderModuleCreateInfo module_info {
	    .codeSize = compiled.spirv.size() * sizeof(uint32_t), .pCode = compiled.spirv.data()};
	const auto module = Checked(gpu.device.createShaderModule(module_info), "shader module");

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
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline), "compute pipeline");

	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eStorageBuffer, buffer_count};
	vk::DescriptorPoolCreateInfo pool_info {.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size};
	const auto pool = Checked(gpu.device.createDescriptorPool(pool_info), "descriptor pool");
	vk::DescriptorSetAllocateInfo set_info {.descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout};
	vk::DescriptorSet set;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &set), "descriptor set");
	vk::DescriptorBufferInfo buf_info {gpu_buf.buffer, 0u, VK_WHOLE_SIZE};
	vk::WriteDescriptorSet   write {.dstSet          = set,
	                                .dstBinding      = binding.binding,
	                                .descriptorCount = 1u,
	                                .descriptorType  = vk::DescriptorType::eStorageBuffer,
	                                .pBufferInfo     = &buf_info};
	gpu.device.updateDescriptorSets(1, &write, 0, nullptr);

	vk::CommandPoolCreateInfo command_pool_info {.queueFamilyIndex = gpu.family};
	const auto command_pool = Checked(gpu.device.createCommandPool(command_pool_info), "command pool");
	vk::CommandBufferAllocateInfo command_info {
	    .commandPool = command_pool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer");
	vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	Checked(command.begin(begin), "command begin");
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &set, 0, nullptr);
	command.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1u, 1u, 1u);
	vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	                           .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	Checked(command.end(), "command end");
	vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	Checked(gpu.queue.submit(1, &submit, nullptr), "queue submit");
	Checked(gpu.queue.waitIdle(), "queue waitIdle");

	std::memcpy(words.data(), gpu_buf.mapped, backing_bytes);
	DestroyHostBuffer(gpu, gpu_buf);
	if (extent_buffer.buffer) DestroyHostBuffer(gpu, extent_buffer);
	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyDescriptorPool(pool);
	gpu.device.destroyPipeline(pipeline);
	gpu.device.destroyShaderModule(module);
	gpu.device.destroyPipelineLayout(pipeline_layout);
	gpu.device.destroyDescriptorSetLayout(set_layout);
}

void RunTwoBufferShader(const Gpu& gpu, const char* label, std::span<const uint32_t> code,
                        const std::vector<uint32_t>& input_words, uint32_t input_records,
                        std::vector<uint32_t>& output_words, uint32_t output_records,
                        uint32_t wave_size, const Recompiler::Spirv::Profile* profile = nullptr,
                        uint32_t format_bits = 0u, uint32_t* branch_count = nullptr,
                        uint32_t* phi_count = nullptr) {
	std::array<uint32_t, UserDataDwords> user_data {};
	auto in_desc = MakeStructuredBufferDesc(input_words.data(), 16u, input_records, 0u);
	in_desc[3] |= (format_bits & 0x7fu) << 12u;
	auto out_desc = MakeStructuredBufferDesc(output_words.data(), 16u, output_records, 0u);
	std::ranges::copy(in_desc, user_data.begin());
	std::ranges::copy(out_desc, user_data.begin() + 4u);

	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = 1u;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.wave_size          = wave_size;
	compute.host_subgroup_size = HostSubgroup;
	compute.thread_ids_num     = 1u;
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = wave_size;
	options.user_data_base     = 0u;
	options.shader_hash        = 0x28220002u;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	if (profile != nullptr) {
		options.profile = profile;
	}

	const auto                 source     = Recompiler::PrepareShaderSource(code, options);
	auto                       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto                 plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {.user_data = user_data};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Require(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	        std::string(label) + ": failed to materialize resources");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	RequireValidSpirv(compiled.spirv, label);
	if (branch_count != nullptr || phi_count != nullptr) {
		uint32_t branches = 0u;
		uint32_t phis     = 0u;
		for (size_t i = 5u; i < compiled.spirv.size();) {
			const uint32_t word_count = compiled.spirv[i] >> 16u;
			const uint32_t opcode     = compiled.spirv[i] & 0xffffu;
			Require(word_count != 0u && i + word_count <= compiled.spirv.size(), "truncated SPIR-V");
			if (opcode == static_cast<uint32_t>(spv::OpBranchConditional)) ++branches;
			if (opcode == static_cast<uint32_t>(spv::OpPhi)) ++phis;
			i += word_count;
		}
		if (branch_count != nullptr) *branch_count = branches;
		if (phi_count != nullptr) *phi_count = phis;
	}

	const auto  info         = std::move(compiled.program).TakeCompiledInfo();
	const auto& layout       = info.bindings;
	const auto  buffer_count = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	Require(buffer_count == 2u, std::string(label) + ": expected 2 buffers");
	std::vector<uint32_t> shader_data(layout.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < info.info.user_data_registers.size(); i++) {
		shader_data[i] = user_data[info.info.user_data_registers[i] - info.user_data_base];
	}
	std::vector<HostBuffer>               buffers(buffer_count);
	std::vector<vk::DescriptorBufferInfo> buf_infos(buffer_count);
	std::vector<bool>                     written(buffer_count, false);
	for (const auto& resource: info.info.buffers) {
		const auto index = resource.descriptor_index;
		Require(index < buffer_count && !buffers[index].buffer,
		        std::string(label) + ": invalid buffer descriptor index");
		const auto& src_words     = resource.written ? output_words : input_words;
		const uint64_t bytes      = src_words.size() * sizeof(uint32_t);
		buffers[index]            = CreateHostBuffer(gpu, bytes);
		written[index]            = resource.written;
		std::memcpy(buffers[index].mapped, src_words.data(), bytes);
		shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(bytes);
		buf_infos[index] = vk::DescriptorBufferInfo {buffers[index].buffer, 0u, VK_WHOLE_SIZE};
	}
	Require(IR::WriteSnapshotWords(layout, info.info.buffers, snapshot, shader_data),
	        std::string(label) + ": WriteSnapshotWords failed");
	HostBuffer extent_buffer;
	if (layout.dispatch_thread_dword != IR::PushData::NoStart) {
		auto* words   = shader_data.data() + layout.dispatch_thread_dword;
		extent_buffer = CreateHostBuffer(gpu, 16u, vk::BufferUsageFlagBits::eStorageBuffer |
		                                               vk::BufferUsageFlagBits::eShaderDeviceAddress);
		vk::BufferDeviceAddressInfo address_info;
		address_info.buffer = extent_buffer.buffer;
		const uint32_t direct[3] {0u, 0u, 0u};
		IR::WriteDispatchExtent(words, direct, gpu.device.getBufferAddress(address_info));
	}
	IR::PushData push;
	std::ranges::copy(shader_data, push.dwords.begin() + layout.push_data_start_dword);

	const vk::DescriptorSetLayoutBinding binding {
	    IR::NativeBinding(ShaderType::Compute, BindingKind::Buffers), vk::DescriptorType::eStorageBuffer,
	    buffer_count, vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo set_layout_info {.bindingCount = 1, .pBindings = &binding};
	const auto set_layout = Checked(gpu.device.createDescriptorSetLayout(set_layout_info), "set layout");
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eCompute, 0u, IR::NativePushConstantSize};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {
	    .setLayoutCount = 1, .pSetLayouts = &set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range};
	const auto pipeline_layout = Checked(gpu.device.createPipelineLayout(pipeline_layout_info), "pipeline layout");
	vk::ShaderModuleCreateInfo module_info {
	    .codeSize = compiled.spirv.size() * sizeof(uint32_t), .pCode = compiled.spirv.data()};
	const auto module = Checked(gpu.device.createShaderModule(module_info), "shader module");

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
	Checked(gpu.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline), "compute pipeline");

	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eStorageBuffer, buffer_count};
	vk::DescriptorPoolCreateInfo pool_info {.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size};
	const auto pool = Checked(gpu.device.createDescriptorPool(pool_info), "descriptor pool");
	vk::DescriptorSetAllocateInfo set_info {.descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout};
	vk::DescriptorSet set;
	Checked(gpu.device.allocateDescriptorSets(&set_info, &set), "descriptor set");
	vk::WriteDescriptorSet write {.dstSet          = set,
	                              .dstBinding      = binding.binding,
	                              .descriptorCount = buffer_count,
	                              .descriptorType  = vk::DescriptorType::eStorageBuffer,
	                              .pBufferInfo     = buf_infos.data()};
	gpu.device.updateDescriptorSets(1, &write, 0, nullptr);

	vk::CommandPoolCreateInfo command_pool_info {.queueFamilyIndex = gpu.family};
	const auto command_pool = Checked(gpu.device.createCommandPool(command_pool_info), "command pool");
	vk::CommandBufferAllocateInfo command_info {
	    .commandPool = command_pool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
	vk::CommandBuffer command;
	Checked(gpu.device.allocateCommandBuffers(&command_info, &command), "command buffer");
	vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	Checked(command.begin(begin), "command begin");
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout, 0, 1, &set, 0, nullptr);
	command.pushConstants(pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1u, 1u, 1u);
	vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	                           .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
	Checked(command.end(), "command end");
	vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	Checked(gpu.queue.submit(1, &submit, nullptr), "queue submit");
	Checked(gpu.queue.waitIdle(), "queue waitIdle");

	for (uint32_t index = 0; index < buffer_count; index++) {
		if (written[index]) {
			std::memcpy(output_words.data(), buffers[index].mapped, output_words.size() * sizeof(uint32_t));
		}
		DestroyHostBuffer(gpu, buffers[index]);
	}
	if (extent_buffer.buffer) DestroyHostBuffer(gpu, extent_buffer);
	gpu.device.destroyCommandPool(command_pool);
	gpu.device.destroyDescriptorPool(pool);
	gpu.device.destroyPipeline(pipeline);
	gpu.device.destroyShaderModule(module);
	gpu.device.destroyPipelineLayout(pipeline_layout);
	gpu.device.destroyDescriptorSetLayout(set_layout);
}

struct IrFixture {
	IR::Program      program;
	Decoder::Program decoded;
	CFG::Graph       cfg;

	explicit IrFixture(uint32_t user_data_count = 8u) {
		program.stage           = ShaderType::Compute;
		program.wave_size       = 64u;
		program.user_data_base  = 0u;
		program.user_data_count = user_data_count;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto* entry = program.block_storage.back().get();
		entry->id   = 0u;
		entry->terminator.kind = CFG::TerminatorKind::Return;
		program.blocks.push_back(entry);

		CFG::BasicBlock basic;
		cfg.blocks.push_back(basic);
		cfg.entry_block = 0u;
	}

	IR::Value Emit(IR::ValueOpcode op, std::initializer_list<IR::Value> args = {}, uint64_t flags = 0u) {
		return IR::Value(&program.blocks[0]->AppendNewInst(op, args, flags));
	}

	IR::Value UserData(uint32_t reg) {
		return Emit(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(reg))});
	}

	IR::Value Buffer(std::array<IR::Value, 4> dwords) {
		return Emit(IR::ValueOpcode::GetBufferResource, {dwords[0], dwords[1], dwords[2], dwords[3]});
	}

	uint64_t AddMemory(IR::MemoryInfo info, uint32_t pc) {
		const uint32_t index = static_cast<uint32_t>(program.memory_info.size());
		program.memory_info.push_back(info);
		return std::bit_cast<uint64_t>(IR::MemoryFlags {.index = index, .pc = pc});
	}

	void Track() {
		ShaderComputeInputInfo compute {};
		compute.threads_num[0]     = 64u;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		compute.wave_size          = 64u;
		compute.host_subgroup_size = HostSubgroup;
		IR::TrackResources(program, decoded, cfg, {.compute = &compute});
		IR::CollectShaderInfo(program, {.compute = &compute});
	}
};

void TestBufferIndexCheckSpecialization() {
	IrFixture f(5u);
	const auto handle = f.Buffer({f.UserData(0), f.UserData(1), f.UserData(2), f.UserData(3)});
	IR::MemoryInfo memory;
	memory.kind       = IR::ResourceKind::Buffer;
	memory.data_dwords = 1u;
	memory.data_bits  = 32u;
	const auto loaded = f.Emit(IR::ValueOpcode::LoadBufferU32,
	                           {handle, f.UserData(4), IR::Value(0u), IR::Value(0u), IR::Value(true)},
	                           f.AddMemory(memory, 4u));
	f.Emit(IR::ValueOpcode::StoreBufferU32,
	       {handle, f.UserData(4), IR::Value(0u), IR::Value(0u), loaded, IR::Value(true)},
	       f.AddMemory(memory, 8u));
	f.Track();
	const auto plan = IR::ExtractResourcePlan(f.program);
	Require(plan.info.buffers.size() == 1u, "TestBufferIndexCheckSpecialization expected 1 tracked buffer");

	struct Case {
		uint32_t oob_select;
		bool     swizzle;
		uint32_t stride;
		uint32_t records;
		bool     checked;
	};
	constexpr uint32_t max_records = IR::BufferResource::MaxIndexCheckedSize / 16u;
	for (const auto [oob_select, swizzle, stride, records, checked]: {
	         Case {0u, false, 16u, 1u, true},
	         Case {1u, false, 16u, 1u, true},
	         Case {2u, false, 16u, 1u, false},
	         Case {3u, false, 16u, 1u, false},
	         Case {3u, true, 16u, 1u, true},
	         Case {0u, false, 0u, 1u, false},
	         Case {0u, false, 16u, max_records, true},
	         Case {0u, false, 16u, max_records + 1u, false},
	         Case {0u, false, 16u, UINT32_MAX, false},
	     }) {
		const std::array<uint32_t, 5> user_data {
		    0x1000u, (stride << 16u) | (uint32_t {swizzle} << 31u), records,
		    DstSel(4, 5, 6, 7) | (1u << 24u) | (oob_select << 28u), 0u};
		const IR::SrtRuntime       runtime {.user_data = user_data};
		IR::ResourceSnapshot       snapshot;
		IR::ResourceSpecialization specialization;
		const bool ok = IR::MaterializeResources(plan, runtime, snapshot, specialization);
		Require(ok && !specialization.buffers.empty(), "strided buffer did not materialize");
		if (ok && !specialization.buffers.empty()) {
			Check(((specialization.buffers[0].packed_stride & IR::BufferResource::IndexCheckBit) != 0u) == checked,
			      "IndexCheckBit mismatch for oob=" + std::to_string(oob_select));
			Check((specialization.buffers[0].packed_stride & IR::StructuredBufferBounds) ==
			          (stride != 0u && oob_select == 0u ? IR::StructuredBufferBounds : 0u),
			      "StructuredBufferBounds collided with IndexCheckBit");
		}
	}
}

void TestWrappedIndexGpuExecution(const Gpu& gpu) {
	for (const uint32_t wave: {32u, 64u}) {
		{
			std::vector<uint32_t> code;
			AppendVMovLit(code, 20u, 0x10000000u);
			AppendMubuf(code, 0x0cu, 0u, 20u, 0u, 0u, true);
			AppendWait(code);
			AppendVMovU32(code, 21u, 0u);
			AppendMubuf(code, 0x1cu, 0u, 21u, 0u, 4u, false);
			AppendEnd(code);

			std::vector<uint32_t> blocked {0xdeadbeefu, 0x77777777u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferLoadWrappedBlocked", code, blocked, 1u, 0u, wave);
			Check(blocked[1] == 0u, "wrapped OOB_SELECT=0 load returned " + std::to_string(blocked[1]));

			std::vector<uint32_t> oob1 {0xdeadbeefu, 0x77777777u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferLoadWrappedOob1Blocked", code, oob1, 1u, 1u, wave);
			Check(oob1[1] == 0u, "wrapped OOB_SELECT=1 load returned non-zero");

			std::vector<uint32_t> oob2 {0xdeadbeefu, 0x77777777u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferLoadWrappedOob2Wraps", code, oob2, 1u, 2u, wave);
			Check(oob2[1] == 0xdeadbeefu, "wrapped OOB_SELECT=2 load did not wrap");

			std::vector<uint32_t> oob3 {0xdeadbeefu, 0x77777777u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferLoadWrappedOob3RawWraps", code, oob3, 16u, 3u, wave);
			Check(oob3[1] == 0xdeadbeefu, "wrapped OOB_SELECT=3 raw load did not wrap");

			std::vector<uint32_t> unlim {0xdeadbeefu, 0x77777777u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferLoadWrappedUnlimited", code, unlim, UINT32_MAX, 1u, wave);
			Check(unlim[1] == 0xdeadbeefu, "wrapped UINT32_MAX-record load did not wrap");
		}
		for (const uint32_t soffset: {0u, 0x10000000u}) {
			std::vector<uint32_t> code;
			AppendSMovLit(code, 8u, soffset);
			AppendVMovLit(code, 0u, 0xabcdef01u);
			AppendVMovLit(code, 20u, 0x10000000u);
			AppendMubuf(code, 0x1cu, 0u, 20u, 0u, 0u, true, false, 8u);
			AppendEnd(code);
			const std::vector<uint32_t> initial {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
			auto                        words = initial;
			RunSingleBufferShader(gpu, "BufferStoreWrapped", code, words, 1u, 0u, wave);
			Check(words == initial, "wrapped OOB store overwrote buffer");
		}
		{
			std::vector<uint32_t> code;
			AppendVMovU32(code, 0u, 1u);
			AppendVMovLit(code, 20u, 0x10000000u);
			AppendMubuf(code, 0x32u, 0u, 20u, 0u, 0u, true, true);
			AppendWait(code);
			AppendVMovU32(code, 21u, 0u);
			AppendMubuf(code, 0x1cu, 0u, 21u, 0u, 4u, false);
			AppendEnd(code);
			std::vector<uint32_t> words {5u, 0x11111111u, 0x22222222u, 0x33333333u};
			RunSingleBufferShader(gpu, "BufferAtomicWrapped", code, words, 1u, 0u, wave);
			Check(words[0] == 5u && words[1] == 0u, "wrapped atomic modified element or returned non-zero");
		}
		{
			std::vector<uint32_t> code;
			AppendVMovU32(code, 0u, 1u);
			AppendVMovU32(code, 20u, 1u);
			AppendMubuf(code, 0x32u, 0u, 20u, 0u, 0u, true, true);
			AppendWait(code);
			AppendVMovU32(code, 21u, 0u);
			AppendMubuf(code, 0x1cu, 0u, 21u, 0u, 4u, false);
			AppendEnd(code);
			std::vector<uint32_t> words {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u, 10u, 0u, 0u, 0u};
			RunSingleBufferShader(gpu, "BufferAtomicStride", code, words, 2u, 0u, wave);
			Check(words[1] == 10u && words[4] == 11u, "in-bounds strided atomic produced wrong result");
		}
	}
}

void TestUnprovenBufferTableKey() {
	std::array<uint32_t, 64> table {};
	const uintptr_t          table_ptr = reinterpret_cast<uintptr_t>(table.data()) & 0xFFFFFFFFFFFFull;
	struct Context {
		std::array<uint32_t, 64>* words;
		uintptr_t                 base;
	} ctx {&table, table_ptr};
	const auto reader = +[](void* userdata, uint64_t address, std::span<uint32_t> values) -> bool {
		const auto* c = static_cast<const Context*>(userdata);
		if (address < c->base || address + values.size() * 4u > c->base + c->words->size() * 4u) return false;
		const size_t base = (address - c->base) / 4u;
		std::copy_n(c->words->begin() + base, values.size(), values.begin());
		return true;
	};

	IR::ResourcePlan plan;
	plan.stage                        = ShaderType::Compute;
	plan.shader_hash                  = 0x28360001u;
	plan.user_data_base               = 0u;
	plan.user_data_count              = 4u;
	plan.srt_plan_complete            = true;
	plan.resource_tracking_complete   = true;
	plan.capture_specialization_reads = true;

	IR::DescriptorSource table_src;
	table_src.dword_count = 4u;
	for (uint32_t i = 0; i < 4u; i++) {
		auto& ud            = plan.value_storage.emplace_back(IR::ValueOpcode::GetUserData);
		ud.SetArg(0, IR::Value(static_cast<IR::ScalarReg>(i)));
		table_src.dwords[i] = IR::Value(&ud);
	}
	IR::DescriptorSource indirect_src;
	indirect_src.dword_count         = 4u;
	indirect_src.indirect_descriptor = IR::DescriptorSource::IndirectDescriptor {
	    .table_source    = 0u,
	    .table_offset    = 0u,
	    .table_immediate = 0u,
	    .table_stride    = 16u,
	    .table_scalar    = true,
	    .indexed         = true,
	};
	plan.descriptor_sources.push_back(std::move(table_src));
	plan.descriptor_sources.push_back(std::move(indirect_src));
	plan.selector_groups.assign(plan.descriptor_sources.size(), UINT32_MAX);
	plan.buffer_vector_access.push_back(1u);
	plan.buffer_feeds_descriptors.push_back(0u);

	IR::BufferResource buf;
	buf.source          = 1u;
	buf.read            = true;
	buf.formatted       = false;
	buf.max_byte_extent = 4u;
	plan.info.buffers.push_back(buf);
	plan.info.inputs.push_back({.kind = IR::StageInputKind::GlobalInvocationId, .component_count = 3u});
	IR::CompileSrtWalker(plan);

	const std::array<uint32_t, 4> table_desc {
	    static_cast<uint32_t>(table_ptr),
	    static_cast<uint32_t>((table_ptr >> 32u) & 0xffffu) | (16u << 16u),
	    2u,
	    DstSel(4, 5, 6, 7) | (4u << 12u) | (1u << 24u),
	};
	const IR::SrtRuntime runtime {.user_data                  = table_desc,
	                              .userdata                   = &ctx,
	                              .read_specialization_memory = reader};

	const std::array<uint32_t, 4> unusable_desc {
	    0x200000u, 8u << 16u, 4u, DstSel(4, 5, 6, 7) | (4u << 12u) | (1u << 24u) | (1u << 28u)};
	const std::array<uint32_t, 4> usable_desc {
	    0x200000u, 4u << 16u, 4u, DstSel(4, 5, 6, 7) | (4u << 12u) | (1u << 24u)};
	std::ranges::copy(unusable_desc, table.begin());
	std::ranges::copy(usable_desc, table.begin() + 4u);

	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "unproven buffer table key aborted on unusable descriptor");
	const bool kept_usable = std::ranges::any_of(snapshot.buffers, [&](const IR::DescriptorValue& value) {
		return std::equal(usable_desc.begin(), usable_desc.end(), value.dwords.begin());
	});
	const bool kept_unusable = std::ranges::any_of(snapshot.buffers, [&](const IR::DescriptorValue& value) {
		return std::equal(unusable_desc.begin(), unusable_desc.end(), value.dwords.begin());
	});
	Check(kept_usable, "usable descriptor in unproven table was dropped");
	Check(!kept_unusable, "unusable descriptor in unproven table became a candidate");
}

void TestOffsetLoadRecordCount() {
	struct Memory {
		std::array<uint32_t, 128> words {};
		uintptr_t                 base    = 0;
		uint64_t                  watched = 0;
		uint32_t                  reads   = 0;
	};
	const auto reader = +[](void* userdata, uint64_t address, std::span<uint32_t> values) -> bool {
		auto* mem = static_cast<Memory*>(userdata);
		if (address < mem->base || address + values.size() * 4u > mem->base + mem->words.size() * 4u) return false;
		const size_t base = (address - mem->base) / 4u;
		for (size_t i = 0; i < values.size(); i++) {
			values[i] = mem->words[base + i];
			if (address + i * 4u == mem->watched) mem->reads++;
		}
		return true;
	};

	const auto build = [&](bool same_word_overwrite) {
		auto f = std::make_unique<IrFixture>(8u);
		const auto base   = f->UserData(0);
		const auto stride = f->UserData(1);
		const auto rows   = f->UserData(6);
		const auto header = f->Buffer({base, stride, rows, IR::Value(0x16204u)});
		const auto lane   = f->Emit(IR::ValueOpcode::LaneId);
		const auto count  = f->Emit(
            IR::ValueOpcode::LoadBufferU32,
            {header, IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(true)},
            f->AddMemory({.kind = IR::ResourceKind::Buffer, .offset = 108u, .data_dwords = 1u, .data_bits = 32u}, 0x10u));
		f->Emit(IR::ValueOpcode::StoreBufferU32,
		        {header, IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(7u), IR::Value(true)},
		        f->AddMemory({.kind = IR::ResourceKind::Buffer,
		                      .offset = same_word_overwrite ? 108u : 112u,
		                      .data_dwords = 1u,
		                      .data_bits = 32u},
		                     0x20u));
		const auto shifted = f->Emit(IR::ValueOpcode::IAdd32, {base, IR::Value(256u)});
		const auto low     = f->Emit(IR::ValueOpcode::ReadFirstLane, {shifted, IR::Value(true)});
		const auto records = f->Emit(IR::ValueOpcode::ReadFirstLane, {count, IR::Value(true)});
		const auto target  = f->Buffer({low, f->UserData(3), records, IR::Value(0x16204u)});
		f->Emit(IR::ValueOpcode::StoreBufferU32,
		        {target, lane, IR::Value(0u), IR::Value(0u), IR::Value(7u), IR::Value(true)},
		        f->AddMemory({.kind = IR::ResourceKind::Buffer, .offset = 0u, .data_dwords = 1u, .data_bits = 32u, .idxen = true},
		                     0x30u));
		f->Track();
		return std::pair {std::move(f), count};
	};

	auto [clean, clean_count] = build(false);
	const bool tracked_clean  = clean->program.info.buffers.size() == 2u && clean->program.info.buffers[1].written;
	Check(tracked_clean, "store with offset-loaded record count was not tracked as a direct Buffer");
	if (!tracked_clean) return;
	const auto plan = IR::ExtractResourcePlan(clean->program);
	Check(!IR::ValidateRuntimeValue(plan, clean_count) &&
	          !IR::ValidateRuntimeValue(plan, clean_count, IR::RuntimeValueType::Integer),
	      "offset load leaked into generic ValidateRuntimeValue");

	struct Case {
		uint32_t stride;
		uint32_t rows;
		uint32_t expected;
	};
	for (const auto [stride, rows, expected]: {Case {256u, 1u, 72u}, Case {112u, 1u, 72u}, Case {108u, 1u, 0u},
	                                           Case {64u, 4u, 0u}, Case {256u, 0u, 0u}}) {
		Memory memory;
		memory.base             = reinterpret_cast<uintptr_t>(memory.words.data()) & 0xFFFFFFFFFFFFull;
		memory.words[108u / 4u] = 72u;
		memory.watched          = memory.base + 108u;
		const std::array<uint32_t, 8> user_data {
		    static_cast<uint32_t>(memory.base),
		    static_cast<uint32_t>((memory.base >> 32u) & 0xffffu) | (stride << 16u),
		    0u,
		    32u << 16u,
		    0u,
		    0u,
		    rows,
		    0u};
		const IR::SrtRuntime runtime {.user_data                  = user_data,
		                              .userdata                   = &memory,
		                              .read_specialization_memory = reader};
		IR::ResourceSnapshot       snapshot;
		IR::ResourceSpecialization specialization;
		Check(IR::MaterializeResources(plan, runtime, snapshot, specialization) &&
		          snapshot.buffers[1].dwords[0] == static_cast<uint32_t>(memory.base + 256u) &&
		          snapshot.buffers[1].dwords[2] == expected,
		      "offset-load record count mismatch for stride=" + std::to_string(stride) +
		          " rows=" + std::to_string(rows));
		if (stride == 256u && expected == 72u) {
			memory.words[108u / 4u] = 99u;
			IR::ResourceSnapshot       updated_snap;
			IR::ResourceSpecialization updated_spec;
			Check(IR::MaterializeResources(plan, runtime, updated_snap, updated_spec) &&
			          updated_snap.buffers[1].dwords[2] == 99u,
			      "offset-load did not re-read mutated word at offset 108");
		}
	}

	auto [overwritten, ignored] = build(true);
	Check(overwritten->program.memory_info[2].kind == IR::ResourceKind::IndirectBuffer,
	      "same-word overwrite did not block host offset load");
}

void TestExtractResourcePlanMemoizationStress() {
	IrFixture f(4u);
	IR::Value cur = f.UserData(2);
	for (uint32_t step = 0; step < 12u; step++) {
		const auto a = f.Emit(IR::ValueOpcode::IAdd32, {cur, cur});
		const auto b = f.Emit(IR::ValueOpcode::ReadFirstLane, {a, IR::Value(true)});
		cur          = b;
	}
	for (uint32_t step = 0; step < 48u; step++) {
		const auto a = f.Emit(IR::ValueOpcode::IAdd32, {cur, IR::Value(1u)});
		const auto b = f.Emit(IR::ValueOpcode::ReadFirstLane, {a, IR::Value(true)});
		cur          = b;
	}
	const auto buf = f.Buffer({f.UserData(0), f.UserData(1), cur, f.UserData(3)});
	const auto loaded = f.Emit(IR::ValueOpcode::LoadBufferU32,
	                           {buf, IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(true)},
	                           f.AddMemory({.kind = IR::ResourceKind::Buffer, .data_dwords = 1u, .data_bits = 32u}, 0x10u));
	f.Emit(IR::ValueOpcode::StoreBufferU32,
	       {buf, IR::Value(0u), IR::Value(0u), IR::Value(0u), loaded, IR::Value(true)},
	       f.AddMemory({.kind = IR::ResourceKind::Buffer, .data_dwords = 1u, .data_bits = 32u}, 0x20u));
	f.Track();
	Require(f.program.info.buffers.size() == 1u, "TestExtractResourcePlanMemoizationStress expected 1 tracked buffer");

	const auto t0   = std::chrono::steady_clock::now();
	const auto plan = IR::ExtractResourcePlan(f.program);
	const auto dt   = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
	Check(dt.count() < 1000, "ExtractResourcePlan exceeded 1s without forwarded memoization");

	const std::array<uint32_t, 4> user_data {0x200000u, 4u << 16u, 1u, DstSel(4, 5, 6, 7) | (4u << 12u) | (1u << 24u)};
	const IR::SrtRuntime          runtime {.user_data = user_data};
	IR::ResourceSnapshot          snapshot;
	IR::ResourceSpecialization    specialization;
	const bool                    mat_ok = IR::MaterializeResources(plan, runtime, snapshot, specialization);
	Check(mat_ok && !snapshot.buffers.empty() && snapshot.buffers[0].dwords[2] == 4144u,
	      "memoized DAG materialization mismatch");
}

void TestSelectGuardedLoadsGpuExecution(const Gpu& gpu) {
	Recompiler::Spirv::Profile branch_profile {};
	branch_profile.robust_buffer_access = true;
	branch_profile.select_guarded_loads = false;

	Recompiler::Spirv::Profile select_profile = branch_profile;
	select_profile.select_guarded_loads       = true;

	std::vector<uint32_t> load_code;
	AppendVMovU32(load_code, 0u, 0u);
	AppendVMovU32(load_code, 1u, 1u);
	AppendVMovU32(load_code, 2u, 5u);
	AppendVMovU32(load_code, 20u, 2u);
	AppendVMovU32(load_code, 21u, 3u);
	AppendMubuf(load_code, 0x08u, 4u, 0u, 0u, 0u, true);
	AppendMubuf(load_code, 0x08u, 5u, 2u, 0u, 0u, true);
	AppendMubuf(load_code, 0x0du, 6u, 0u, 0u, 0u, true);
	AppendMubuf(load_code, 0x0du, 8u, 2u, 0u, 0u, true);
	AppendMubuf(load_code, 0x03u, 12u, 0u, 0u, 0u, true);
	AppendMubuf(load_code, 0x03u, 16u, 2u, 0u, 0u, true);
	AppendWait(load_code);
	AppendMubuf(load_code, 0x1cu, 4u, 1u, 4u, 0u, true);
	AppendMubuf(load_code, 0x1cu, 5u, 1u, 4u, 4u, true);
	AppendMubuf(load_code, 0x1cu, 6u, 1u, 4u, 8u, true);
	AppendMubuf(load_code, 0x1cu, 7u, 1u, 4u, 12u, true);
	AppendMubuf(load_code, 0x1cu, 8u, 20u, 4u, 0u, true);
	AppendMubuf(load_code, 0x1cu, 9u, 20u, 4u, 4u, true);
	AppendMubuf(load_code, 0x1cu, 12u, 20u, 4u, 8u, true);
	AppendMubuf(load_code, 0x1cu, 15u, 20u, 4u, 12u, true);
	AppendMubuf(load_code, 0x1cu, 16u, 21u, 4u, 0u, true);
	AppendMubuf(load_code, 0x1cu, 19u, 21u, 4u, 4u, true);
	AppendWait(load_code);
	AppendEnd(load_code);

	constexpr uint32_t Format32x4Float = 77u;
	std::vector<uint32_t> seed(16u, 0xdeadbeefu);
	seed[0] = 0x3f80005au;
	seed[1] = 0x40000000u;
	seed[2] = 0x40400000u;
	seed[3] = 0x40800000u;

	std::vector<uint32_t> branch_words = seed;
	std::vector<uint32_t> select_words = seed;
	uint32_t              branch_br    = 0u;
	uint32_t              branch_phi   = 0u;
	uint32_t              select_br    = 0u;
	uint32_t              select_phi   = 0u;
	RunTwoBufferShader(gpu, "select_guarded_loads_branch", load_code, seed, 4u, branch_words, 4u, 32u,
	                   &branch_profile, Format32x4Float, &branch_br, &branch_phi);
	RunTwoBufferShader(gpu, "select_guarded_loads_select", load_code, seed, 4u, select_words, 4u, 32u,
	                   &select_profile, Format32x4Float, &select_br, &select_phi);
	Check(select_br < branch_br && select_phi < branch_phi,
	      "select_guarded_loads did not reduce conditional branches and phis (" +
	          std::to_string(branch_br) + "/" + std::to_string(branch_phi) + " -> " +
	          std::to_string(select_br) + "/" + std::to_string(select_phi) + ")");
	Check(branch_words == select_words, "select_guarded_loads diverged from branch results");
	Check(select_words[4] == 0x5au && select_words[5] == 0u, "subword in-bounds/OOB mismatch");
	Check(select_words[6] == seed[0] && select_words[7] == seed[1] && select_words[8] == 0u &&
	          select_words[9] == 0u,
	      "dwordx2 in-bounds/OOB mismatch");
	Check(select_words[10] == seed[0] && select_words[11] == seed[3] && select_words[12] == 0u &&
	          select_words[13] == 0u,
	      "formatted xyzw in-bounds/OOB fallback mismatch");

	std::vector<uint32_t> rw_code;
	AppendVMovU32(rw_code, 0u, 0u);
	AppendMubuf(rw_code, 0x0cu, 4u, 0u, 0u, 0u, true);
	AppendWait(rw_code);
	AppendMubuf(rw_code, 0x1cu, 4u, 0u, 0u, 4u, true);
	AppendWait(rw_code);
	AppendEnd(rw_code);
	std::vector<uint32_t> rw_branch = seed;
	std::vector<uint32_t> rw_select = seed;
	uint32_t              rw_cb = 0u, rw_cp = 0u, rw_sb = 0u, rw_sp = 0u;
	RunSingleBufferShader(gpu, "select_guarded_rw_branch", rw_code, rw_branch, 2u, 0u, 32u,
	                      &branch_profile, 0u, &rw_cb, &rw_cp);
	RunSingleBufferShader(gpu, "select_guarded_rw_select", rw_code, rw_select, 2u, 0u, 32u,
	                      &select_profile, 0u, &rw_sb, &rw_sp);
	Check(rw_sb == rw_cb && rw_sp == rw_cp && rw_branch == rw_select,
	      "writable buffer load must keep branch guard");

	std::vector<uint32_t> coherent_code;
	AppendVMovU32(coherent_code, 0u, 0u);
	AppendMubuf(coherent_code, 0x0cu, 4u, 0u, 0u, 0u, true, true);
	AppendWait(coherent_code);
	AppendMubuf(coherent_code, 0x1cu, 4u, 0u, 0u, 4u, true);
	AppendWait(coherent_code);
	AppendEnd(coherent_code);
	std::vector<uint32_t> coh_branch = seed;
	std::vector<uint32_t> coh_select = seed;
	uint32_t              cb = 0u, cp = 0u, sb = 0u, sp = 0u;
	RunSingleBufferShader(gpu, "select_guarded_coherent_branch", coherent_code, coh_branch, 2u, 0u, 32u,
	                      &branch_profile, 0u, &cb, &cp);
	RunSingleBufferShader(gpu, "select_guarded_coherent_select", coherent_code, coh_select, 2u, 0u, 32u,
	                      &select_profile, 0u, &sb, &sp);
	Check(sb == cb && sp == cp && coh_branch == coh_select,
	      "coherent buffer load must keep branch guard");
}

}

int main() {
	TestBufferIndexCheckSpecialization();
	TestUnprovenBufferTableKey();
	TestOffsetLoadRecordCount();
	TestExtractResourcePlanMemoizationStress();

	const char* why = nullptr;
	auto        gpu = OpenGpu(why);
	if (!gpu) return NoDevice(why);
	std::printf("%s: GPU=%s\n", Name, gpu->name.c_str());
	TestWrappedIndexGpuExecution(*gpu);
	TestSelectGuardedLoadsGpuExecution(*gpu);
	CloseGpu(*gpu);

	if (g_failures != 0u) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
