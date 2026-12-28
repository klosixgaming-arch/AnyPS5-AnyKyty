#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"
#include "TestVulkanDevice.h"

#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/binaryCaptureGate.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/window.h"

#include <spirv-tools/libspirv.hpp>
#include <xxhash.h>
#include <zstd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace fs = std::filesystem;

constexpr const char* Name       = "kyty_shim_compute_pipeline_binaries";
constexpr uint32_t    BigSteps   = 10'500;
constexpr uint32_t    SmallSteps = 64;
constexpr uint32_t    Constants  = 61;
constexpr size_t      HeaderSize = 84;
constexpr size_t      KeySize    = 36;
constexpr size_t      EntrySize  = 48;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

void Require(bool condition, const std::string& what) {
	if (!condition) throw std::runtime_error(what);
}

uint32_t Constant(uint32_t step) {
	return (0x9e3779b9u * (step % Constants + 1u)) | 1u;
}

uint32_t Expected(uint32_t seed, uint32_t steps) {
	uint32_t value = seed;
	for (uint32_t step = 0; step < steps; step++) {
		const auto k = Constant(step);
		switch (step % 3u) {
			case 0: value *= k; break;
			case 1: value += k; break;
			default: value ^= k; break;
		}
	}
	return value;
}

std::vector<uint32_t> ChainShader(uint32_t steps) {
	std::string text = R"(
               OpCapability Shader
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %push
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %Push Block
               OpMemberDecorate %Push 0 Offset 0
               OpMemberDecorate %Push 1 Offset 8
               OpDecorate %Out Block
               OpMemberDecorate %Out 0 Offset 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
        %Out = OpTypeStruct %uint
     %outptr = OpTypePointer PhysicalStorageBuffer %Out
       %Push = OpTypeStruct %outptr %uint
    %pushptr = OpTypePointer PushConstant %Push
       %push = OpVariable %pushptr PushConstant
   %push_out = OpTypePointer PushConstant %outptr
  %push_uint = OpTypePointer PushConstant %uint
   %out_uint = OpTypePointer PhysicalStorageBuffer %uint
       %int0 = OpConstant %int 0
       %int1 = OpConstant %int 1
)";
	for (uint32_t i = 0; i < Constants; i++) {
		text += "%k" + std::to_string(i) + " = OpConstant %uint " + std::to_string(Constant(i)) + "\n";
	}
	text += R"(
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %pout = OpAccessChain %push_out %push %int0
        %out = OpLoad %outptr %pout
      %pseed = OpAccessChain %push_uint %push %int1
         %v0 = OpLoad %uint %pseed
)";
	static constexpr const char* Ops[] = {"OpIMul", "OpIAdd", "OpBitwiseXor"};
	for (uint32_t step = 0; step < steps; step++) {
		text += "%v" + std::to_string(step + 1) + " = " + Ops[step % 3u] + " %uint %v" + std::to_string(step) + " %k" +
		        std::to_string(step % Constants) + "\n";
	}
	text += "%dst = OpAccessChain %out_uint %out %int0\nOpStore %dst %v" + std::to_string(steps) +
	        " Aligned 4\nOpReturn\nOpFunctionEnd\n";
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(text, &spirv), "the compute chain does not assemble");
	Require(tools.Validate(spirv), "the compute chain is not valid SPIR-V");
	return spirv;
}

void MakeModule(GraphicContext& graphics, ShaderModule& module, const std::vector<uint32_t>& code, uint64_t id) {
	module.info.stage  = ShaderType::Compute;
	module.spirv_words = static_cast<uint32_t>(code.size());
	module.id          = id;
	const vk::ShaderModuleCreateInfo info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
	Require(graphics.device.createShaderModule(&info, nullptr, &module.module) == vk::Result::eSuccess,
	        "could not create the shader module");
}

void Destroy(GraphicContext& graphics, PipelineCache::Pipeline& pipeline) {
	graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
	graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	pipeline = {};
}

struct Dispatcher {
	GraphicContext&   graphics;
	vk::Buffer        buffer;
	vk::DeviceMemory  memory;
	void*             mapped  = nullptr;
	vk::DeviceAddress address = 0;
	vk::CommandPool   pool;
	vk::CommandBuffer command;
	vk::Fence         fence;
	vk::Queue         queue;

	explicit Dispatcher(GraphicContext& context): graphics(context) {
		const auto device = graphics.device;
		const vk::BufferCreateInfo buffer_info {
		    .size  = 64,
		    .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress};
		Require(device.createBuffer(&buffer_info, nullptr, &buffer) == vk::Result::eSuccess, "createBuffer failed");
		const auto requirements = device.getBufferMemoryRequirements(buffer);
		const auto& types       = graphics.physical_device_memory_properties;
		const auto  wanted = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
		uint32_t    type   = UINT32_MAX;
		for (uint32_t i = 0; i < types.memoryTypeCount && type == UINT32_MAX; i++) {
			if ((requirements.memoryTypeBits & (1u << i)) && (types.memoryTypes[i].propertyFlags & wanted) == wanted) {
				type = i;
			}
		}
		Require(type != UINT32_MAX, "no host-visible coherent memory type");
		const vk::MemoryAllocateFlagsInfo flags {.flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
		const vk::MemoryAllocateInfo      allocate {
		         .pNext = &flags, .allocationSize = requirements.size, .memoryTypeIndex = type};
		Require(device.allocateMemory(&allocate, nullptr, &memory) == vk::Result::eSuccess, "allocateMemory failed");
		Require(device.bindBufferMemory(buffer, memory, 0) == vk::Result::eSuccess, "bindBufferMemory failed");
		Require(device.mapMemory(memory, 0, VK_WHOLE_SIZE, {}, &mapped) == vk::Result::eSuccess, "mapMemory failed");
		const vk::BufferDeviceAddressInfo address_info {.buffer = buffer};
		address = device.getBufferAddress(&address_info);
		const vk::CommandPoolCreateInfo pool_info {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
		                                           .queueFamilyIndex = graphics.queue_family};
		Require(device.createCommandPool(&pool_info, nullptr, &pool) == vk::Result::eSuccess,
		        "createCommandPool failed");
		const vk::CommandBufferAllocateInfo command_info {
		    .commandPool = pool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
		Require(device.allocateCommandBuffers(&command_info, &command) == vk::Result::eSuccess,
		        "allocateCommandBuffers failed");
		const vk::FenceCreateInfo fence_info {};
		Require(device.createFence(&fence_info, nullptr, &fence) == vk::Result::eSuccess, "createFence failed");
		device.getQueue(graphics.queue_family, 0, &queue);
	}

	~Dispatcher() {
		const auto device = graphics.device;
		device.destroyFence(fence, nullptr);
		device.destroyCommandPool(pool, nullptr);
		device.destroyBuffer(buffer, nullptr);
		device.freeMemory(memory, nullptr);
	}

	Dispatcher(const Dispatcher&)            = delete;
	Dispatcher& operator=(const Dispatcher&) = delete;

	uint32_t Run(const PipelineCache::Pipeline& pipeline, uint32_t seed) {
		struct Push {
			uint64_t address;
			uint32_t seed;
			uint32_t pad;
		} push {address, seed, 0};
		*static_cast<volatile uint32_t*>(mapped) = 0;
		const auto device = graphics.device;
		Require(device.resetFences(1, &fence) == vk::Result::eSuccess, "resetFences failed");
		Require(command.reset({}) == vk::Result::eSuccess, "command buffer reset failed");
		const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		Require(command.begin(&begin) == vk::Result::eSuccess, "command buffer begin failed");
		command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
		command.pushConstants(pipeline.pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		command.dispatch(1, 1, 1);
		Require(command.end() == vk::Result::eSuccess, "command buffer end failed");
		const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
		Require(queue.submit(1, &submit, fence) == vk::Result::eSuccess, "queue submit failed");
		Require(device.waitForFences(1, &fence, VK_TRUE, 10'000'000'000ull) == vk::Result::eSuccess,
		        "the dispatch did not finish");
		return *static_cast<volatile uint32_t*>(mapped);
	}
};

struct Files {
	size_t binaries  = 0;
	size_t records   = 0;
	size_t temporary = 0;
	fs::path last;
	std::vector<fs::path> indexes;
};

Files ListFiles(const fs::path& directory) {
	Files           files;
	std::error_code error;
	for (fs::directory_iterator entry(directory, error), end; !error && entry != end; entry.increment(error)) {
		const auto extension = entry->path().extension();
		if (extension == ".bin") {
			files.binaries++;
			files.last = entry->path();
			files.indexes.push_back(entry->path());
		} else if (extension == ".rec") {
			files.records++;
		} else if (extension == ".tmp") {
			files.temporary++;
		}
	}
	return files;
}

std::vector<char> ReadFile(const fs::path& path) {
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void WriteFile(const fs::path& path, const std::vector<char>& bytes) {
	std::ofstream file(path, std::ios::binary | std::ios::trunc);
	file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	Require(static_cast<bool>(file), "could not rewrite the binary file");
}

std::vector<fs::path> RecordPaths(const fs::path& index) {
	const auto bytes = ReadFile(index);
	Require(bytes.size() >= HeaderSize && std::string(bytes.data(), 8) == std::string("KYTYCB2", 8),
	        "the binary file is not an index of shared records");
	uint32_t count = 0;
	std::memcpy(&count, bytes.data() + HeaderSize - sizeof(count), sizeof(count));
	Require(bytes.size() == HeaderSize + count * EntrySize, "the index holds more than its record table");
	std::vector<fs::path> paths;
	for (uint32_t i = 0; i < count; i++) {
		uint64_t checksum = 0;
		std::memcpy(&checksum, bytes.data() + HeaderSize + i * EntrySize + 40, sizeof(checksum));
		char name[32];
		std::snprintf(name, sizeof(name), "-%016llx.rec", static_cast<unsigned long long>(checksum));
		paths.push_back(index.parent_path() / (index.filename().string().substr(0, 16) + name));
	}
	return paths;
}

uintmax_t RecordBytes(const fs::path& index) {
	uintmax_t total = 0;
	for (const auto& record: RecordPaths(index)) total += fs::file_size(record);
	return total;
}

double Milliseconds(std::chrono::steady_clock::duration elapsed) {
	return std::chrono::duration<double, std::milli>(elapsed).count();
}

bool Restore(GraphicContext& graphics, PipelineCache::Pipeline& pipeline, const ShaderModule& module) {
	return FindComputePipeline(graphics, pipeline, module, nullptr);
}

vk::Result Create(GraphicContext& graphics, PipelineCache::Pipeline& pipeline, const ShaderModule& module,
                  ComputePipelineCacheMode mode) {
	return CreateComputePipeline(graphics, pipeline, module, nullptr, mode);
}

struct ApplicationCacheCreateProbe {
	inline static ApplicationCacheCreateProbe* active = nullptr;
	PFN_vkCreateComputePipelines               previous = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	vk::PipelineCache                          expected;
	uint32_t                                   calls = 0;
	bool                                       direct = true;

	explicit ApplicationCacheCreateProbe(vk::PipelineCache cache): expected(cache) {
		active = this;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = Observe;
	}
	~ApplicationCacheCreateProbe() {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = previous;
		active = nullptr;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL Observe(VkDevice device, VkPipelineCache cache, uint32_t count,
	                                             const VkComputePipelineCreateInfo* infos,
	                                             const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
		auto& probe = *active;
		probe.calls += count;
		probe.direct &= cache == static_cast<VkPipelineCache>(probe.expected);
		for (uint32_t i = 0; i < count; ++i) {
			VkPipelineCreateFlags2KHR flags = infos[i].flags;
			for (auto* next = static_cast<const VkBaseInStructure*>(infos[i].pNext); next; next = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
					flags = reinterpret_cast<const VkPipelineCreateFlags2CreateInfoKHR*>(next)->flags;
				}
				probe.direct &= next->sType != VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR;
			}
			probe.direct &= (flags & (VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR |
			                          VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR)) == 0;
		}
		return probe.previous(device, cache, count, infos, allocator, pipelines);
	}
};

void RebuildApplicationCache(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& module,
                             const fs::path& existing_binary) {
	const auto saved_binary = ReadFile(existing_binary);
	const auto saved_time = fs::last_write_time(existing_binary);
	const vk::PipelineCacheCreateInfo empty {};
	vk::PipelineCache application_cache;
	Require(graphics.device.createPipelineCache(&empty, nullptr, &application_cache) == vk::Result::eSuccess,
	        "could not create the application pipeline cache");

	graphics.precache_rebuild_vulkan = true;
	PipelineCache::Pipeline pipeline;
	{
		ApplicationCacheCreateProbe probe(application_cache);
		Check(!FindComputePipeline(graphics, pipeline, module, application_cache),
		      "rebuild mode accepted a lookup while a compute sidecar was present");
		Destroy(graphics, pipeline);
		Check(probe.calls == 0, "rebuild mode probed Vulkan instead of taking the application-cache fill path");
		Require(CreateComputePipeline(graphics, pipeline, module, application_cache, ComputePipelineCacheMode::Full) ==
		            vk::Result::eSuccess,
		        "the large pipeline did not build into the application cache");
		Check(probe.calls == 1 && probe.direct, "the rebuild did not issue exactly one direct application-cache create");
	}
	Check(dispatcher.Run(pipeline, 43u) == Expected(43u, BigSteps), "the rebuilt pipeline computes a wrong value");
	Destroy(graphics, pipeline);
	graphics.precache_rebuild_vulkan = false;
	Check(ReadFile(existing_binary) == saved_binary && fs::last_write_time(existing_binary) == saved_time,
	      "the application-cache rebuild rewrote the compute sidecar");

	if (graphics.pipeline_cache_lookup_enabled && graphics.pipeline_binary_internal_cache_disabled) {
		size_t size = 0;
		Require(graphics.device.getPipelineCacheData(application_cache, &size, nullptr) == vk::Result::eSuccess && size != 0,
		        "could not size the rebuilt application cache");
		std::vector<uint8_t> data(size);
		Require(graphics.device.getPipelineCacheData(application_cache, &size, data.data()) == vk::Result::eSuccess,
		        "could not serialize the rebuilt application cache");
		vk::PipelineCache restored;
		const vk::PipelineCacheCreateInfo populated {.initialDataSize = size, .pInitialData = data.data()};
		Require(graphics.device.createPipelineCache(&populated, nullptr, &restored) == vk::Result::eSuccess,
		        "could not reload the rebuilt application cache");
		graphics.compute_pipeline_binaries = false;
		Check(FindComputePipeline(graphics, pipeline, module, restored),
		      "the serialized application cache could not restore the exact compute pipeline without compilation");
		Destroy(graphics, pipeline);
		graphics.compute_pipeline_binaries = true;
		graphics.device.destroyPipelineCache(restored, nullptr);
	}
	graphics.device.destroyPipelineCache(application_cache, nullptr);
}

void RefusedFile(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& module, const fs::path& path,
                 const std::vector<char>& bytes, const std::string& what, uint32_t seed) {
	WriteFile(path, bytes);
	if (!what.starts_with("corrupted")) Check(!ComputePipelineOnDisk(graphics, module), "a " + what + " file was found on disk");
	PipelineCache::Pipeline pipeline;
	Check(!Restore(graphics, pipeline, module), "a " + what + " file was restored");
	Check(!pipeline.pipeline, "a refused " + what + " file left a pipeline behind");
	Destroy(graphics, pipeline);
	Check(Create(graphics, pipeline, module, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	      "the pipeline was not compiled again after a " + what + " file");
	Check(dispatcher.Run(pipeline, seed) == Expected(seed, BigSteps), "the pipeline compiled after a " + what +
	                                                                        " file computes a wrong value");
	Destroy(graphics, pipeline);
	Check(Restore(graphics, pipeline, module), "the file written again after a " + what + " file is not restored");
	Destroy(graphics, pipeline);
}

void CheckSiblingDeviceUuidReuse(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& module,
                                 const fs::path& parent_directory) {
	if (graphics.driver_id != vk::DriverId::eNvidiaProprietary) return;
	const auto saved_dir = graphics.compute_pipeline_binary_directory;
	const auto sibling_dir = parent_directory / "sibling-uuid";
	std::error_code ec;
	fs::remove_all(sibling_dir, ec);
	fs::create_directories(sibling_dir, ec);
	graphics.compute_pipeline_binary_directory = sibling_dir;

	PipelineCache::Pipeline pipeline;
	Require(Create(graphics, pipeline, module, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	        "sibling UUID test could not create initial compute pipeline");
	Destroy(graphics, pipeline);

	fs::path active_bin;
	for (const auto& entry: fs::directory_iterator(sibling_dir)) {
		if (entry.path().extension() == ".bin") active_bin = entry.path();
	}
	Require(!active_bin.empty(), "sibling UUID test did not find saved .bin file");
	const auto active_name   = active_bin.filename().string();
	const auto pipeline_part = active_name.substr(17);
	const auto orig_records  = RecordPaths(active_bin);
	auto       bytes         = ReadFile(active_bin);
	Require(bytes.size() >= HeaderSize, "sibling UUID test binary header truncated");
	bytes[28] = static_cast<char>(static_cast<uint8_t>(bytes[28]) ^ 0xffu);
	uint32_t dev_size = 0;
	std::memcpy(&dev_size, bytes.data() + 8, sizeof(dev_size));
	Require(dev_size == 32u, "sibling UUID test unexpected device key size");
	const uint64_t sibling_hash = XXH3_64bits(bytes.data() + 12, dev_size);
	char           sibling_prefix[20];
	std::snprintf(sibling_prefix, sizeof(sibling_prefix), "%016llx", static_cast<unsigned long long>(sibling_hash));
	const auto sibling_bin = sibling_dir / (std::string(sibling_prefix) + "-" + pipeline_part);
	for (const auto& rec: orig_records) {
		const auto rec_name = rec.filename().string();
		const auto dst_rec  = sibling_dir / (std::string(sibling_prefix) + rec_name.substr(16));
		fs::rename(rec, dst_rec);
	}
	WriteFile(sibling_bin, bytes);
	fs::remove(active_bin);
	Require(!fs::exists(active_bin), "sibling UUID test could not remove active .bin");

	Check(ComputePipelineOnDisk(graphics, module),
	      "NVIDIA sibling pipelineCacheUUID binary was not detected by Probe");
	const uint64_t before_compiles = DriverPipelineCompileCount();
	const auto     status          = Create(graphics, pipeline, module, ComputePipelineCacheMode::Full);
	Check(status == vk::Result::eSuccess && pipeline.pipeline != nullptr,
	      "NVIDIA sibling pipelineCacheUUID binary was not reused");
	Check(DriverPipelineCompileCount() == before_compiles,
	      "NVIDIA sibling pipelineCacheUUID reuse triggered a driver compile");
	if (status == vk::Result::eSuccess && pipeline.pipeline != nullptr) {
		Check(dispatcher.Run(pipeline, 71u) == Expected(71u, BigSteps),
		      "NVIDIA sibling-reused pipeline computes a wrong value");
	}
	Destroy(graphics, pipeline);
	Check(fs::exists(active_bin), "NVIDIA sibling-reused binary was not promoted to the active device key");

	graphics.compute_pipeline_binary_directory = saved_dir;
	fs::remove_all(sibling_dir, ec);

	const auto neg_dir = parent_directory / "sibling-neg-cache";
	fs::remove_all(neg_dir, ec);
	fs::create_directories(neg_dir, ec);
	const auto saved_cwd = fs::current_path();
	fs::current_path(neg_dir);
	graphics.compute_pipeline_binary_directory = "./.";

	Require(Create(graphics, pipeline, module, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	        "negative cache test could not create initial compute pipeline");
	Destroy(graphics, pipeline);
	fs::path base_bin;
	for (const auto& entry: fs::directory_iterator(neg_dir)) {
		if (entry.path().extension() == ".bin") base_bin = entry.path();
	}
	Require(!base_bin.empty(), "negative cache test did not find saved .bin file");
	const auto base_name      = base_bin.filename().string();
	const auto base_dev_pref  = base_name.substr(0, 16);
	const auto base_pipe_part = base_name.substr(17);
	const auto base_recs      = RecordPaths(base_bin);
	auto       base_bytes     = ReadFile(base_bin);
	for (size_t i = 0; i < 65u; ++i) {
		char dummy_name[64];
		std::snprintf(dummy_name, sizeof(dummy_name), "%s-%016zx.bin", base_dev_pref.c_str(), 0xdead0000u + i);
		WriteFile(neg_dir / dummy_name, base_bytes);
	}
	ShaderModule small_mod;
	MakeModule(graphics, small_mod, ChainShader(SmallSteps), 0x5199);
	Check(!ComputePipelineOnDisk(graphics, small_mod),
	      "negative cache test expected uncached module to miss before sibling exists");

	auto sibling_bytes = base_bytes;
	sibling_bytes[28] = static_cast<char>(static_cast<uint8_t>(sibling_bytes[28]) ^ 0xffu);
	uint32_t dev_sz = 0;
	std::memcpy(&dev_sz, sibling_bytes.data() + 8, sizeof(dev_sz));
	const uint64_t sib_hash = XXH3_64bits(sibling_bytes.data() + 12, dev_sz);
	char sib_prefix[20];
	std::snprintf(sib_prefix, sizeof(sib_prefix), "%016llx", static_cast<unsigned long long>(sib_hash));
	const auto sib_bin = neg_dir / (std::string(sib_prefix) + "-" + base_pipe_part);
	for (const auto& rec: base_recs) {
		const auto rec_name = rec.filename().string();
		fs::copy_file(rec, neg_dir / (std::string(sib_prefix) + rec_name.substr(16)), fs::copy_options::overwrite_existing);
	}
	WriteFile(sib_bin, sibling_bytes);
	fs::remove(base_bin);

	PipelineCache::Pipeline small_pipe;
	Require(Create(graphics, small_pipe, small_mod, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	        "negative cache test could not create second own pipeline to trigger NoteOwnComputeBinaryDirWrite");
	Destroy(graphics, small_pipe);
	graphics.device.destroyShaderModule(small_mod.module, nullptr);

	Check(ComputePipelineOnDisk(graphics, module),
	      "NoteOwnComputeBinaryDirWrite poisoned negative SiblingDeviceKeys cache");
	const uint64_t compiles_before = DriverPipelineCompileCount();
	const auto     reused          = Create(graphics, pipeline, module, ComputePipelineCacheMode::Full);
	Check(reused == vk::Result::eSuccess && pipeline.pipeline != nullptr,
	      "sibling binary after own write was not reused");
	Check(DriverPipelineCompileCount() == compiles_before,
	      "sibling binary after own write triggered a driver compile");
	Destroy(graphics, pipeline);

	fs::current_path(saved_cwd);
	graphics.compute_pipeline_binary_directory = saved_dir;
	fs::remove_all(neg_dir, ec);
}

void RefusedRecord(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& module, const fs::path& path,
                   const std::string& what, uint32_t seed) {
	PipelineCache::Pipeline pipeline;
	Check(!Restore(graphics, pipeline, module), "a pipeline with a " + what + " record was restored");
	Check(!pipeline.pipeline, "a refused " + what + " record left a pipeline behind");
	Destroy(graphics, pipeline);
	Check(Create(graphics, pipeline, module, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	      "the pipeline was not compiled again after a " + what + " record");
	Check(dispatcher.Run(pipeline, seed) == Expected(seed, BigSteps),
	      "the pipeline compiled after a " + what + " record computes a wrong value");
	Destroy(graphics, pipeline);
	Check(ComputePipelineOnDisk(graphics, module), "the records written again after a " + what + " record are not on disk");
	for (const auto& record: RecordPaths(path)) Check(fs::is_regular_file(record), "a record named by the index is missing");
	Check(Restore(graphics, pipeline, module), "the pipeline is not restored after a " + what + " record");
	Destroy(graphics, pipeline);
}

void TestSharedRecords(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& module, const fs::path& path) {
	PipelineCache::Pipeline pipeline;
	auto records = RecordPaths(path);
	Require(!records.empty(), "the index of the large pipeline names no record");
	for (const auto& record: records) Check(fs::is_regular_file(record), "a record named by the index is missing");

	const auto blob = ReadFile(records.back());
	auto       flipped = blob;
	flipped[flipped.size() / 2] = static_cast<char>(flipped[flipped.size() / 2] ^ 0x5a);
	WriteFile(records.back(), flipped);
	RefusedRecord(graphics, dispatcher, module, path, "corrupted", 59u);

	records = RecordPaths(path);
	fs::remove(records.front());
	Check(!ComputePipelineOnDisk(graphics, module), "a pipeline was found on disk without one of its records");
	RefusedRecord(graphics, dispatcher, module, path, "missing", 61u);

	records = RecordPaths(path);
	auto inline_file = ReadFile(path);
	inline_file[6] = '1';
	for (const auto& record: records) {
		const auto bytes = ReadFile(record);
		inline_file.insert(inline_file.end(), bytes.begin(), bytes.end());
	}
	for (const auto& record: records) fs::remove(record);
	WriteFile(path, inline_file);
	fs::last_write_time(path, fs::file_time_type::clock::now() - std::chrono::hours(1));
	const auto inline_time = fs::last_write_time(path);
	Check(ComputePipelineOnDisk(graphics, module), "a binary file with inline records was not found on disk");
	Check(Restore(graphics, pipeline, module), "a binary file with inline records was not restored");
	if (pipeline.pipeline) {
		Check(dispatcher.Run(pipeline, 67u) == Expected(67u, BigSteps),
		      "the pipeline restored from inline records computes a wrong value");
	}
	Destroy(graphics, pipeline);
	Check(Create(graphics, pipeline, module, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	      "a full creation with a valid inline binary failed");
	Destroy(graphics, pipeline);
	Check(fs::last_write_time(path) == inline_time, "a full creation compiled although a valid inline binary exists");
	for (const auto& record: records) Check(!fs::exists(record), "restoring inline records wrote a shared record");
	auto inline_flipped = inline_file;
	inline_flipped.back() = static_cast<char>(inline_flipped.back() ^ 0x5a);
	RefusedFile(graphics, dispatcher, module, path, inline_flipped, "corrupted-inline", 71u);
	auto inline_truncated = inline_file;
	inline_truncated.pop_back();
	RefusedFile(graphics, dispatcher, module, path, inline_truncated, "truncated-inline", 73u);
	Check(!RecordPaths(path).empty(), "the binary written again after an inline file does not share its records");
}

void CheckSharedRecords(const fs::path& directory) {
	const auto            files = ListFiles(directory);
	std::set<fs::path>    named;
	size_t                references = 0;
	for (const auto& index: files.indexes) {
		for (const auto& record: RecordPaths(index)) {
			Check(fs::is_regular_file(record), "an index names a missing record");
			named.insert(record);
			references++;
		}
	}
	Check(files.records >= named.size(), "fewer record files than distinct records");
	Check(named.size() <= references, "more distinct records than references");
	std::printf("%s: %zu indexes name %zu records, %zu distinct, %zu record files\n", Name, files.binaries, references,
	            named.size(), files.records);
}

int RunFallbackOnly(GraphicContext& graphics, Dispatcher& dispatcher, const ShaderModule& big, const fs::path& directory) {
	PipelineCache::Pipeline pipeline;
	Check(!Restore(graphics, pipeline, big), "a lookup without binaries or a Vulkan pipeline cache succeeded");
	Check(!ComputePipelineOnDisk(graphics, big), "a binary was found on disk without the extensions");
	Destroy(graphics, pipeline);
	Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
	      "the large pipeline was not created without binaries");
	Check(dispatcher.Run(pipeline, 7u) == Expected(7u, BigSteps), "the large pipeline computes a wrong value");
	Destroy(graphics, pipeline);
	Check(ListFiles(directory).binaries == 0, "a binary file was written without the extensions");
	if (g_failures != 0) return 1;
	std::printf("%s: ok (compute pipeline binaries unavailable on %s: fallback path only)\n", Name,
	            graphics.physical_device_properties.deviceName.data());
	return 0;
}

void TestBinaryCaptureGate() {
	BinaryCaptureGate<1> gate;
	const fs::path       first  = "a.bin";
	const fs::path       second = "b.bin";
	const fs::path       third  = "c.bin";

	{
		auto lease_first = gate.AcquireCapture(first);
		Check(lease_first.Generation() == 0, "fresh capture generation is not 0");
		Check(!lease_first.WaitedPublished(), "uncontended capture reported waited_published");

		std::atomic<bool>     other_finished {false};
		std::atomic<uint64_t> first_generation {UINT64_MAX};
		std::atomic<uint64_t> second_generation {UINT64_MAX};
		std::thread           lookup_thread([&] {
			first_generation.store(gate.Generation(first), std::memory_order_relaxed);
			second_generation.store(gate.Generation(second), std::memory_order_relaxed);
			auto lease_second = gate.AcquireCapture(second);
			Check(lease_second.Generation() == 0, "unrelated path saw wrong initial generation");
			Check(!lease_second.WaitedPublished(), "unrelated path blocked on collided stripe");
			lease_second.Finish(true);
			other_finished.store(true, std::memory_order_release);
		});
		lookup_thread.join();
		Check(other_finished.load(std::memory_order_acquire),
		      "unrelated path in the same stripe blocked during active capture");
		Check(first_generation.load(std::memory_order_relaxed) == 0, "in-flight generation lookup changed prematurely");
		Check(second_generation.load(std::memory_order_relaxed) == 0, "unrelated path lookup returned nonzero generation");
		Check(gate.Generation(second) == 1, "published unrelated path did not advance generation");

		std::atomic<bool>     same_entered {false};
		std::atomic<bool>     same_finished {false};
		std::atomic<uint64_t> same_generation {0};
		std::atomic<bool>     same_waited_published {false};
		std::thread           same_path_thread([&] {
			same_entered.store(true, std::memory_order_release);
			auto waited_lease = gate.AcquireCapture(first);
			same_generation.store(waited_lease.Generation(), std::memory_order_relaxed);
			same_waited_published.store(waited_lease.WaitedPublished(), std::memory_order_relaxed);
			waited_lease.Finish(false);
			same_finished.store(true, std::memory_order_release);
		});
		while (!same_entered.load(std::memory_order_acquire)) {
			std::this_thread::yield();
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		Check(!same_finished.load(std::memory_order_acquire), "same path capture did not wait for active owner");
		lease_first.Finish(true);
		same_path_thread.join();
		Check(same_finished.load(std::memory_order_acquire), "same path capture did not finish after owner released");
		Check(same_waited_published.load(std::memory_order_relaxed), "same path waiter missed published update");
		Check(same_generation.load(std::memory_order_relaxed) == 1, "same path waiter saw wrong generation");
	}

	{
		auto                  lease_third = gate.AcquireCapture(third);
		std::atomic<bool>     failed_entered {false};
		std::atomic<bool>     failed_finished {false};
		std::atomic<uint64_t> failed_generation {UINT64_MAX};
		std::atomic<bool>     failed_waited_published {true};
		std::thread           failed_waiter([&] {
			failed_entered.store(true, std::memory_order_release);
			auto next_lease = gate.AcquireCapture(third);
			failed_generation.store(next_lease.Generation(), std::memory_order_relaxed);
			failed_waited_published.store(next_lease.WaitedPublished(), std::memory_order_relaxed);
			failed_finished.store(true, std::memory_order_release);
		});
		while (!failed_entered.load(std::memory_order_acquire)) {
			std::this_thread::yield();
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		Check(!failed_finished.load(std::memory_order_acquire), "same path waiter did not block on failed capture owner");
		lease_third.Finish(false);
		failed_waiter.join();
		Check(failed_finished.load(std::memory_order_acquire), "waiter stayed blocked after failed capture");
		Check(!failed_waited_published.load(std::memory_order_relaxed),
		      "failed capture falsely reported waited_published");
		Check(failed_generation.load(std::memory_order_relaxed) == 0, "failed capture advanced generation");
		Check(gate.Generation(third) == 0, "generation changed after failed capture");
	}
}

struct Device {
	GraphicContext graphics;

	~Device() {
		if (graphics.device) graphics.device.destroy(nullptr);
		if (graphics.instance) graphics.instance.destroy(nullptr);
	}
};

std::optional<fs::path> FindDictionaryRecord(const fs::path& index) {
	const auto bytes = ReadFile(index);
	if (bytes.size() < HeaderSize || std::string(bytes.data(), 8) != std::string("KYTYCB2", 8)) return std::nullopt;
	uint32_t count = 0;
	std::memcpy(&count, bytes.data() + HeaderSize - sizeof(count), sizeof(count));
	if (bytes.size() != HeaderSize + count * EntrySize) return std::nullopt;
	for (uint32_t i = 0; i < count; i++) {
		const size_t base = HeaderSize + i * EntrySize;
		uint32_t     key_size = 0;
		std::memcpy(&key_size, bytes.data() + base, sizeof(key_size));
		if (key_size == 0 || key_size > 32) continue;
		const std::string_view key_view(bytes.data() + base + 4, key_size);
		if (key_view.find("_NVDICT_") == std::string_view::npos) continue;
		uint64_t checksum = 0;
		std::memcpy(&checksum, bytes.data() + base + 40, sizeof(checksum));
		char name[32];
		std::snprintf(name, sizeof(name), "-%016llx.rec", static_cast<unsigned long long>(checksum));
		return index.parent_path() / (index.filename().string().substr(0, 16) + name);
	}
	return std::nullopt;
}

std::vector<uint8_t> BuildTestZstdDict(uint32_t dict_id, uint8_t seed) {
	constexpr uint32_t magic = 0xec30a437u;
	constexpr uint8_t  tables[8] = {0x80u, 0x10u, 0x10u, 0x3fu, 0x10u, 0x3fu, 0x10u, 0x3fu};
	constexpr uint32_t reps[3]   = {1u, 4u, 8u};
	constexpr size_t   content_size = 16384u;
	std::vector<uint8_t> dict(8u + sizeof(tables) + sizeof(reps) + content_size);
	std::memcpy(dict.data(), &magic, sizeof(magic));
	std::memcpy(dict.data() + 4u, &dict_id, sizeof(dict_id));
	std::memcpy(dict.data() + 8u, tables, sizeof(tables));
	std::memcpy(dict.data() + 16u, reps, sizeof(reps));
	uint8_t* content = dict.data() + 28u;
	for (size_t i = 0; i < content_size; ++i) {
		content[i] = static_cast<uint8_t>(((i * 37u + seed * 13u) ^ (i >> 3u)) & 0xffu);
	}
	Require(ZSTD_getDictID_fromDict(dict.data(), dict.size()) == dict_id,
	        "could not build synthetic Zstd dictionary");
	return dict;
}

std::vector<uint8_t> CompressWithPrefix(const std::vector<uint8_t>& raw, const std::vector<uint8_t>& dict) {
	ZSTD_CDict* cdict = ZSTD_createCDict(dict.data(), dict.size(), 3);
	ZSTD_CCtx*  cctx  = ZSTD_createCCtx();
	Require(cdict != nullptr && cctx != nullptr, "could not create Zstd compression context");
	const size_t         bound = ZSTD_compressBound(raw.size());
	std::vector<uint8_t> out(4 + bound);
	const uint32_t       uncompressed = static_cast<uint32_t>(raw.size());
	std::memcpy(out.data(), &uncompressed, sizeof(uncompressed));
	const size_t written = ZSTD_compress_usingCDict(cctx, out.data() + 4, bound, raw.data(), raw.size(), cdict);
	ZSTD_freeCCtx(cctx);
	ZSTD_freeCDict(cdict);
	Require(!ZSTD_isError(written), "could not compress synthetic pipeline payload");
	out.resize(4 + written);
	return out;
}

struct MockNvDictDriver {
	inline static MockNvDictDriver* active = nullptr;

	struct StoredBinary {
		std::vector<uint8_t> key;
		std::vector<uint8_t> data;
	};

	struct DeviceState {
		uint32_t             active_dict_id = 0;
		std::vector<uint8_t> active_dict_bytes;
		uint32_t             seeded_calls  = 0;
		uint32_t             refused_calls = 0;
		uint32_t             restore_calls = 0;
		uint32_t             capture_calls = 0;
		bool                 saw_seed_before_capture = false;
	};

	PFN_vkCreateDescriptorSetLayout       prev_create_dsl  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateDescriptorSetLayout;
	PFN_vkDestroyDescriptorSetLayout      prev_destroy_dsl = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyDescriptorSetLayout;
	PFN_vkCreatePipelineLayout            prev_create_pl   = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineLayout;
	PFN_vkDestroyPipelineLayout           prev_destroy_pl  = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineLayout;
	PFN_vkCreateComputePipelines          prev_create_cp   = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	PFN_vkDestroyPipeline                 prev_destroy_cp  = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipeline;
	PFN_vkGetPipelineKeyKHR               prev_get_key     = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineKeyKHR;
	PFN_vkCreatePipelineBinariesKHR       prev_create_bin  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineBinariesKHR;
	PFN_vkDestroyPipelineBinaryKHR        prev_destroy_bin = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineBinaryKHR;
	PFN_vkGetPipelineBinaryDataKHR        prev_get_data    = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineBinaryDataKHR;
	PFN_vkReleaseCapturedPipelineDataKHR  prev_release     = VULKAN_HPP_DEFAULT_DISPATCHER.vkReleaseCapturedPipelineDataKHR;

	std::vector<uint8_t>                dict_key;
	std::map<VkDevice, DeviceState>     devices;
	std::map<uint64_t, std::vector<uint8_t>> expected_raw_by_module;
	std::map<uint64_t, std::vector<uint8_t>> capture_dict_by_device;
	std::map<uint64_t, StoredBinary>    binaries;
	std::map<uint64_t, uint64_t>        pipeline_module;
	uint64_t                            next_handle = 0x10000;

	MockNvDictDriver() {
		const char raw_key[20] = {'\x51', '\xa3', '\x38', '\x8a', '\x12', '\x6e', '\xa8', '\xd9',
		                          '_',    'N',    'V',    'D',    'I',    'C',    'T',    '_',
		                          '\xff', '\xff', '\xff', '\xff'};
		dict_key.assign(raw_key, raw_key + sizeof(raw_key));
		active                                                     = this;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateDescriptorSetLayout  = CreateDsl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyDescriptorSetLayout = DestroyDsl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineLayout       = CreatePl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineLayout      = DestroyPl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines     = CreateCp;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipeline            = DestroyCp;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineKeyKHR          = GetKey;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineBinariesKHR  = CreateBin;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineBinaryKHR   = DestroyBin;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineBinaryDataKHR   = GetData;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkReleaseCapturedPipelineDataKHR = Release;
	}

	~MockNvDictDriver() {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateDescriptorSetLayout      = prev_create_dsl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyDescriptorSetLayout     = prev_destroy_dsl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineLayout           = prev_create_pl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineLayout          = prev_destroy_pl;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines         = prev_create_cp;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipeline                = prev_destroy_cp;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineKeyKHR              = prev_get_key;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreatePipelineBinariesKHR      = prev_create_bin;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyPipelineBinaryKHR       = prev_destroy_bin;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPipelineBinaryDataKHR       = prev_get_data;
		VULKAN_HPP_DEFAULT_DISPATCHER.vkReleaseCapturedPipelineDataKHR = prev_release;
		active                                                         = nullptr;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreateDsl(VkDevice, const VkDescriptorSetLayoutCreateInfo*,
	                                                const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
		*out = reinterpret_cast<VkDescriptorSetLayout>(++active->next_handle);
		return VK_SUCCESS;
	}
	static VKAPI_ATTR void VKAPI_CALL DestroyDsl(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*) {}
	static VKAPI_ATTR VkResult VKAPI_CALL CreatePl(VkDevice, const VkPipelineLayoutCreateInfo*,
	                                               const VkAllocationCallbacks*, VkPipelineLayout* out) {
		*out = reinterpret_cast<VkPipelineLayout>(++active->next_handle);
		return VK_SUCCESS;
	}
	static VKAPI_ATTR void VKAPI_CALL DestroyPl(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {}
	static VKAPI_ATTR void VKAPI_CALL DestroyCp(VkDevice, VkPipeline, const VkAllocationCallbacks*) {}
	static VKAPI_ATTR VkResult VKAPI_CALL Release(VkDevice, const VkReleaseCapturedPipelineDataInfoKHR*,
	                                              const VkAllocationCallbacks*) {
		return VK_SUCCESS;
	}
	static VKAPI_ATTR VkResult VKAPI_CALL GetKey(VkDevice, const VkPipelineCreateInfoKHR* info,
	                                             VkPipelineBinaryKeyKHR* out) {
		const auto* cp  = static_cast<const VkComputePipelineCreateInfo*>(info->pNext);
		const auto  mod = reinterpret_cast<uint64_t>(cp->stage.module);
		out->keySize    = 16;
		std::memset(out->key, 0, sizeof(out->key));
		std::memcpy(out->key, &mod, sizeof(mod));
		return VK_SUCCESS;
	}
	static VKAPI_ATTR VkResult VKAPI_CALL CreateBin(VkDevice device, const VkPipelineBinaryCreateInfoKHR* info,
	                                                const VkAllocationCallbacks*, VkPipelineBinaryHandlesInfoKHR* out) {
		auto& self = *active;
		auto& dev  = self.devices[device];
		if (info->pKeysAndDataInfo != nullptr) {
			const auto& kd = *info->pKeysAndDataInfo;
			out->pipelineBinaryCount = kd.binaryCount;
			for (uint32_t i = 0; i < kd.binaryCount; ++i) {
				const auto& k = kd.pPipelineBinaryKeys[i];
				const auto& d = kd.pPipelineBinaryData[i];
				StoredBinary stored;
				stored.key.assign(k.key, k.key + k.keySize);
				const auto* bytes = static_cast<const uint8_t*>(d.pData);
				stored.data.assign(bytes, bytes + d.dataSize);
				if (kd.binaryCount == 1 && stored.key == self.dict_key) {
					dev.seeded_calls++;
					if (dev.active_dict_id == 0) {
						dev.active_dict_id    = ZSTD_getDictID_fromDict(stored.data.data(), stored.data.size());
						dev.active_dict_bytes = stored.data;
					}
				}
				const uint64_t h = ++self.next_handle;
				self.binaries[h] = std::move(stored);
				if (out->pPipelineBinaries != nullptr) {
					out->pPipelineBinaries[i] = reinterpret_cast<VkPipelineBinaryKHR>(h);
				}
			}
			return VK_SUCCESS;
		}
		if (out->pPipelineBinaries == nullptr) {
			out->pipelineBinaryCount = 2;
			return VK_SUCCESS;
		}
		const auto pipe_h = reinterpret_cast<uint64_t>(info->pipeline);
		const auto mod    = self.pipeline_module[pipe_h];
		const auto& dict  = dev.active_dict_bytes;
		const auto& raw   = self.expected_raw_by_module[mod];
		const auto  blob  = CompressWithPrefix(raw, dict);
		std::vector<uint8_t> data_key(20, 0);
		std::memcpy(data_key.data(), &mod, sizeof(mod));
		const uint64_t h_dict = ++self.next_handle;
		const uint64_t h_blob = ++self.next_handle;
		self.binaries[h_dict] = {self.dict_key, dict};
		self.binaries[h_blob] = {data_key, blob};
		out->pipelineBinaryCount  = 2;
		out->pPipelineBinaries[0] = reinterpret_cast<VkPipelineBinaryKHR>(h_dict);
		out->pPipelineBinaries[1] = reinterpret_cast<VkPipelineBinaryKHR>(h_blob);
		return VK_SUCCESS;
	}
	static VKAPI_ATTR void VKAPI_CALL DestroyBin(VkDevice, VkPipelineBinaryKHR bin, const VkAllocationCallbacks*) {
		active->binaries.erase(reinterpret_cast<uint64_t>(bin));
	}
	static VKAPI_ATTR VkResult VKAPI_CALL GetData(VkDevice, const VkPipelineBinaryDataInfoKHR* info,
	                                              VkPipelineBinaryKeyKHR* key, size_t* size, void* data) {
		const auto& stored = active->binaries.at(reinterpret_cast<uint64_t>(info->pipelineBinary));
		key->keySize       = static_cast<uint32_t>(stored.key.size());
		std::memcpy(key->key, stored.key.data(), stored.key.size());
		if (data == nullptr) {
			*size = stored.data.size();
			return VK_SUCCESS;
		}
		std::memcpy(data, stored.data.data(), stored.data.size());
		*size = stored.data.size();
		return VK_SUCCESS;
	}
	static VKAPI_ATTR VkResult VKAPI_CALL CreateCp(VkDevice device, VkPipelineCache, uint32_t count,
	                                               const VkComputePipelineCreateInfo* infos,
	                                               const VkAllocationCallbacks*, VkPipeline* out) {
		auto& self = *active;
		auto& dev  = self.devices[device];
		for (uint32_t i = 0; i < count; ++i) {
			const auto mod = reinterpret_cast<uint64_t>(infos[i].stage.module);
			const VkPipelineBinaryInfoKHR* bin_info = nullptr;
			for (const auto* next = static_cast<const VkBaseInStructure*>(infos[i].pNext); next != nullptr;
			     next             = next->pNext) {
				if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR) {
					bin_info = reinterpret_cast<const VkPipelineBinaryInfoKHR*>(next);
				}
			}
			if (bin_info != nullptr) {
				dev.restore_calls++;
				const StoredBinary* payload = nullptr;
				for (uint32_t b = 0; b < bin_info->binaryCount; ++b) {
					const auto& stored = self.binaries.at(reinterpret_cast<uint64_t>(bin_info->pPipelineBinaries[b]));
					if (stored.key == self.dict_key) {
						if (dev.active_dict_id == 0) {
							dev.active_dict_id    = ZSTD_getDictID_fromDict(stored.data.data(), stored.data.size());
							dev.active_dict_bytes = stored.data;
						}
					} else {
						payload = &stored;
					}
				}
				if (payload == nullptr || dev.active_dict_id == 0 || payload->data.size() < 8) {
					dev.refused_calls++;
					return VK_PIPELINE_COMPILE_REQUIRED;
				}
				const uint32_t frame_dict_id =
				    ZSTD_getDictID_fromFrame(payload->data.data() + 4, payload->data.size() - 4);
				if (frame_dict_id != dev.active_dict_id) {
					dev.refused_calls++;
					return VK_PIPELINE_COMPILE_REQUIRED;
				}
				uint32_t raw_size = 0;
				std::memcpy(&raw_size, payload->data.data(), sizeof(raw_size));
				std::vector<uint8_t> decoded(raw_size);
				ZSTD_DDict* ddict = ZSTD_createDDict(dev.active_dict_bytes.data(), dev.active_dict_bytes.size());
				ZSTD_DCtx*  dctx  = ZSTD_createDCtx();
				const size_t got  = ZSTD_decompress_usingDDict(dctx, decoded.data(), decoded.size(),
				                                               payload->data.data() + 4, payload->data.size() - 4, ddict);
				ZSTD_freeDCtx(dctx);
				ZSTD_freeDDict(ddict);
				if (ZSTD_isError(got) || got != raw_size || decoded != self.expected_raw_by_module[mod]) {
					dev.refused_calls++;
					return VK_PIPELINE_COMPILE_REQUIRED;
				}
				const uint64_t h    = ++self.next_handle;
				self.pipeline_module[h] = mod;
				out[i]              = reinterpret_cast<VkPipeline>(h);
			} else {
				dev.capture_calls++;
				if (dev.seeded_calls != 0) dev.saw_seed_before_capture = true;
				if (dev.active_dict_id == 0) {
					const auto& preset    = self.capture_dict_by_device.at(reinterpret_cast<uint64_t>(device));
					dev.active_dict_bytes = preset;
					dev.active_dict_id    = ZSTD_getDictID_fromDict(preset.data(), preset.size());
				}
				const uint64_t h        = ++self.next_handle;
				self.pipeline_module[h] = mod;
				out[i]                  = reinterpret_cast<VkPipeline>(h);
			}
		}
		return VK_SUCCESS;
	}
};

void TestDriverDictionaryReconciliationUnit(const GraphicContext& host) {
	const auto directory =
	    fs::temp_directory_path() /
	    ("kyty-nvdict-reconcile-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	std::error_code error;
	fs::remove_all(directory, error);
	fs::create_directories(directory, error);

	const auto dict_a = BuildTestZstdDict(0x11223344u, 1u);
	const auto dict_b = BuildTestZstdDict(0x55667788u, 2u);
	auto make_raw = [](uint8_t tag) {
		std::vector<uint8_t> raw(2048);
		for (size_t i = 0; i < raw.size(); ++i) {
			raw[i] = static_cast<uint8_t>((i * 29u + tag * 71u) & 0xffu);
		}
		return raw;
	};

	const auto init_context = [&](GraphicContext& ctx, uint64_t dev_id) {
		ctx.instance                          = host.instance;
		ctx.physical_device                   = host.physical_device;
		ctx.device                            = vk::Device(reinterpret_cast<VkDevice>(static_cast<uintptr_t>(dev_id)));
		ctx.driver_id                         = vk::DriverId::eNvidiaProprietary;
		ctx.compute_pipeline_binaries         = true;
		ctx.compute_pipeline_binary_directory = directory;
		ctx.physical_device_properties.vendorID      = 0x10de;
		ctx.physical_device_properties.deviceID      = 0x2b85;
		ctx.physical_device_properties.driverVersion = 0x12345678;
	};

	const auto make_mod = [](uint64_t id) {
		ShaderModule mod;
		mod.info.stage  = ShaderType::Compute;
		mod.spirv_words = 1024;
		mod.id          = id;
		mod.module      = vk::ShaderModule(reinterpret_cast<VkShaderModule>(static_cast<uintptr_t>(id)));
		return mod;
	};

	{
		MockNvDictDriver mock;
		GraphicContext   ctx_a;
		GraphicContext   ctx_b;
		GraphicContext   ctx_c;
		init_context(ctx_a, 0x9001);
		init_context(ctx_b, 0x9002);
		init_context(ctx_c, 0x9003);
		const auto       mod_a = make_mod(0xa001);
		const auto       mod_b = make_mod(0xa002);
		const auto       mod_c = make_mod(0xa003);
		mock.expected_raw_by_module[0xa001] = make_raw(1u);
		mock.expected_raw_by_module[0xa002] = make_raw(2u);
		mock.expected_raw_by_module[0xa003] = make_raw(3u);
		mock.capture_dict_by_device[0x9001] = dict_a;
		mock.capture_dict_by_device[0x9002] = dict_b;
		mock.capture_dict_by_device[0x9003] = dict_b;

		PipelineCache::Pipeline pipeline;
		Check(Create(ctx_a, pipeline, mod_a, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
		      "mock device A failed to capture pipeline with dictionary A");
		pipeline = {};
		const auto dir_b = directory / "session-b";
		fs::create_directories(dir_b, error);
		ctx_b.compute_pipeline_binary_directory = dir_b;
		Check(Create(ctx_b, pipeline, mod_b, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
		      "mock device B failed to capture pipeline with dictionary B");
		pipeline = {};

		const auto files_b = ListFiles(dir_b);
		Require(files_b.binaries == 1, "mock device B did not write one binary index");
		const auto imported_b = directory / files_b.last.filename();
		fs::copy_file(files_b.last, imported_b, fs::copy_options::overwrite_existing);
		for (const auto& rec: RecordPaths(files_b.last)) {
			fs::copy_file(rec, directory / rec.filename(), fs::copy_options::overwrite_existing);
		}
		fs::remove_all(dir_b, error);

		const auto dict_a_rec = FindDictionaryRecord(ListFiles(directory).indexes.front() == imported_b
		                                                 ? ListFiles(directory).indexes.back()
		                                                 : ListFiles(directory).indexes.front());
		const auto dict_b_rec_before = FindDictionaryRecord(imported_b);
		Check(dict_a_rec && dict_b_rec_before && dict_a_rec->filename() != dict_b_rec_before->filename(),
		      "synthetic session A and B did not record distinct driver dictionaries");

		Check(Restore(ctx_a, pipeline, mod_b),
		      "cross-dictionary binary was not reconciled to active driver dictionary");
		pipeline = {};
		const auto& state_a = mock.devices[static_cast<VkDevice>(ctx_a.device)];
		Check(state_a.refused_calls == 1, "expected exactly one PipelineCompileRequired refusal before reconciliation");
		const auto dict_b_rec_after = FindDictionaryRecord(imported_b);
		Check(dict_b_rec_after && dict_a_rec && dict_b_rec_after->filename() == dict_a_rec->filename(),
		      "reconciled binary index was not persisted with active driver dictionary");

		Check(Restore(ctx_a, pipeline, mod_b), "persisted reconciled binary failed on second restore");
		pipeline = {};
		Check(state_a.refused_calls == 1, "second restore of persisted reconciled binary still triggered a refusal");

		Check(Create(ctx_c, pipeline, mod_c, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
		      "fresh device C failed to capture a new pipeline with seeded dictionary");
		pipeline = {};
		const auto& state_c = mock.devices[static_cast<VkDevice>(ctx_c.device)];
		Check(state_c.saw_seed_before_capture && state_c.active_dict_id == 0x11223344u,
		      "fresh device C did not seed the existing on-disk driver dictionary before first capture");

		const auto dir_sib = directory / "sibling-seed";
		fs::create_directories(dir_sib, error);
		GraphicContext ctx_s1;
		GraphicContext ctx_s2;
		init_context(ctx_s1, 0x9004);
		init_context(ctx_s2, 0x9005);
		ctx_s1.compute_pipeline_binary_directory = dir_sib;
		ctx_s2.compute_pipeline_binary_directory = dir_sib;
		const auto mod_s1 = make_mod(0xa004);
		const auto mod_s2 = make_mod(0xa005);
		mock.expected_raw_by_module[0xa004] = make_raw(4u);
		mock.expected_raw_by_module[0xa005] = make_raw(5u);
		mock.capture_dict_by_device[0x9004] = dict_a;
		mock.capture_dict_by_device[0x9005] = dict_b;
		Check(Create(ctx_s1, pipeline, mod_s1, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
		      "sibling seed source device failed to capture pipeline");
		pipeline = {};
		fs::path s1_bin;
		for (const auto& entry: fs::directory_iterator(dir_sib)) {
			if (entry.path().extension() == ".bin") s1_bin = entry.path();
		}
		Require(!s1_bin.empty(), "sibling seed test did not find saved .bin file");
		auto s1_bytes = ReadFile(s1_bin);
		s1_bytes[28] = static_cast<char>(static_cast<uint8_t>(s1_bytes[28]) ^ 0xffu);
		uint32_t s1_dev_sz = 0;
		std::memcpy(&s1_dev_sz, s1_bytes.data() + 8, sizeof(s1_dev_sz));
		const uint64_t sib_seed_hash = XXH3_64bits(s1_bytes.data() + 12, s1_dev_sz);
		char sib_seed_prefix[20];
		std::snprintf(sib_seed_prefix, sizeof(sib_seed_prefix), "%016llx", static_cast<unsigned long long>(sib_seed_hash));
		const auto s1_name = s1_bin.filename().string();
		for (const auto& rec: RecordPaths(s1_bin)) {
			const auto rec_name = rec.filename().string();
			fs::rename(rec, dir_sib / (std::string(sib_seed_prefix) + rec_name.substr(16)));
		}
		WriteFile(dir_sib / (std::string(sib_seed_prefix) + "-" + s1_name.substr(17)), s1_bytes);
		fs::remove(s1_bin);
		Check(Create(ctx_s2, pipeline, mod_s2, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
		      "fresh device with only sibling dictionary failed to capture");
		pipeline = {};
		const auto& state_s2 = mock.devices[static_cast<VkDevice>(ctx_s2.device)];
		Check(state_s2.saw_seed_before_capture && state_s2.active_dict_id == 0x11223344u,
		      "fresh device did not seed driver dictionary from sibling device prefix");
	}
	fs::remove_all(directory, error);
}

int Run(GraphicContext& graphics) {
	TestBinaryCaptureGate();
	TestDriverDictionaryReconciliationUnit(graphics);
	const auto directory = fs::temp_directory_path() / ("kyty-compute-binaries-" + std::to_string(
	                                                        std::chrono::steady_clock::now().time_since_epoch().count()));
	std::error_code error;
	fs::remove_all(directory, error);
	const bool binaries = graphics.compute_pipeline_binaries;
	graphics.compute_pipeline_binary_directory = directory;

	const auto  big_code   = ChainShader(BigSteps);
	const auto  small_code = ChainShader(SmallSteps);
	ShaderModule big;
	ShaderModule small;
	MakeModule(graphics, big, big_code, 0x5100);
	MakeModule(graphics, small, small_code, 0x5101);
	Require(big.spirv_words >= 50'000 && small.spirv_words < 50'000, "the test modules have the wrong sizes");
	int result = 0;
	{
		Dispatcher dispatcher(graphics);
		if (!binaries) {
			result = RunFallbackOnly(graphics, dispatcher, big, directory);
		} else {
			vk::StructureChain<vk::PhysicalDeviceProperties2, vk::PhysicalDevicePipelineBinaryPropertiesKHR> binary_props;
			graphics.physical_device.getProperties2(&binary_props.get<vk::PhysicalDeviceProperties2>());
			const auto& bp = binary_props.get<vk::PhysicalDevicePipelineBinaryPropertiesKHR>();
			const bool expected_disable = bp.pipelineBinaryInternalCache == VK_TRUE &&
			                              bp.pipelineBinaryInternalCacheControl == VK_TRUE &&
			                              bp.pipelineBinaryPrefersInternalCache == VK_FALSE;
			Check(graphics.pipeline_binary_internal_cache_disabled == expected_disable,
			      "pipeline_binary_internal_cache_disabled does not match physical device properties");

			PipelineCache::Pipeline pipeline;
			const auto              compile_started = std::chrono::steady_clock::now();
			Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
			      "the large pipeline was not created");
			const auto compile_ms = Milliseconds(std::chrono::steady_clock::now() - compile_started);
			Check(dispatcher.Run(pipeline, 3u) == Expected(3u, BigSteps), "the captured pipeline computes a wrong value");
			Destroy(graphics, pipeline);
			const auto files = ListFiles(directory);
			Require(files.binaries == 1 && files.temporary == 0,
			        "the capture wrote " + std::to_string(files.binaries) + " binary files and left " +
			            std::to_string(files.temporary) + " temporary files");
			const auto path         = files.last;
			const auto file_size    = fs::file_size(path);
			const auto record_bytes = RecordBytes(path);
			const auto captured     = fs::last_write_time(path);
			Check(files.records != 0 && files.records <= RecordPaths(path).size(),
			      "the capture wrote " + std::to_string(files.records) + " record files");
			Check(ComputePipelineOnDisk(graphics, big), "the binary of the large pipeline was not found on disk");
			Check(!ComputePipelineOnDisk(graphics, small), "a binary was found on disk for a pipeline never created");
			Check(ListFiles(directory).binaries == 1 && fs::last_write_time(path) == captured,
			      "a probe of the binaries wrote a file");

			const auto restore_started = std::chrono::steady_clock::now();
			Check(Restore(graphics, pipeline, big), "the large pipeline was not restored from its binary");
			const auto restore_ms = Milliseconds(std::chrono::steady_clock::now() - restore_started);
			Check(dispatcher.Run(pipeline, 11u) == Expected(11u, BigSteps),
			      "the restored pipeline computes a wrong value");
			Destroy(graphics, pipeline);
			RebuildApplicationCache(graphics, dispatcher, big, path);

			const auto old_time = fs::file_time_type::clock::now() - std::chrono::hours(1);
			fs::last_write_time(path, old_time);
			const auto stored_time = fs::last_write_time(path);
			Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
			      "a full creation with a valid binary failed");
			Destroy(graphics, pipeline);
			Check(fs::last_write_time(path) == stored_time, "a full creation compiled although a valid binary exists");
			{
				PipelineCache::Pipeline cross_pipeline;
				vk::Result              cross_result = vk::Result::eErrorUnknown;
				std::thread             worker([&] {
					cross_result = Create(graphics, cross_pipeline, big, ComputePipelineCacheMode::Full);
				});
				worker.join();
				Check(cross_result == vk::Result::eSuccess, "cross-thread full creation with a valid binary failed");
				if (cross_result == vk::Result::eSuccess) {
					Check(dispatcher.Run(cross_pipeline, 19u) == Expected(19u, BigSteps),
					      "the cross-thread restored pipeline computes a wrong value");
				}
				Destroy(graphics, cross_pipeline);
				Check(fs::last_write_time(path) == stored_time,
				      "cross-thread full creation compiled although a valid binary exists");
			}
			Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::KnownMiss) == vk::Result::eSuccess,
			      "a creation for a known miss failed");
			Destroy(graphics, pipeline);
			Check(fs::last_write_time(path) != stored_time, "a creation for a known miss read the binary instead of compiling");

			const auto valid = ReadFile(path);
			Require(valid.size() > HeaderSize, "the binary file written again is empty or truncated");
			Require(Restore(graphics, pipeline, big), "the binary file written again was not restored");
			Check(dispatcher.Run(pipeline, 11u) == Expected(11u, BigSteps), "the pipeline written again computes a wrong value");
			Destroy(graphics, pipeline);
			auto flipped = valid;
			flipped.back() = static_cast<char>(flipped.back() ^ 0x5a);
			RefusedFile(graphics, dispatcher, big, path, flipped, "corrupted", 13u);
			RefusedFile(graphics, dispatcher, big, path, {valid.begin(), valid.end() - 1}, "truncated", 17u);
			RefusedFile(graphics, dispatcher, big, path, {valid.begin(), valid.begin() + HeaderSize}, "header-only", 19u);
			RefusedFile(graphics, dispatcher, big, path, {}, "empty", 23u);
			auto other_key = valid;
			other_key[8 + KeySize + 4] = static_cast<char>(other_key[8 + KeySize + 4] ^ 0x01);
			RefusedFile(graphics, dispatcher, big, path, other_key, "foreign-key", 29u);
			auto bad_magic = valid;
			bad_magic[0] = 'X';
			RefusedFile(graphics, dispatcher, big, path, bad_magic, "foreign-magic", 31u);
			auto oversized_key = valid;
			for (size_t i = 0; i < sizeof(uint32_t); i++) {
				oversized_key[HeaderSize + i] = static_cast<char>(0xff);
			}
			RefusedFile(graphics, dispatcher, big, path, oversized_key, "oversized-key", 41u);
			TestSharedRecords(graphics, dispatcher, big, path);

			Check(Create(graphics, pipeline, small, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
			      "the small pipeline was not created");
			Check(!ConsumeDriverCacheWritten(), "a null driver cache reported a cache write");
			Check(dispatcher.Run(pipeline, 5u) == Expected(5u, SmallSteps), "the small pipeline computes a wrong value");
			Destroy(graphics, pipeline);
			Check(ListFiles(directory).binaries == 2, "a module below 50,000 words did not produce its own binary");
			Check(Restore(graphics, pipeline, small), "the small pipeline was not restored from its binary");
			Check(dispatcher.Run(pipeline, 31u) == Expected(31u, SmallSteps),
			      "the restored small pipeline computes a wrong value");
			Destroy(graphics, pipeline);

			graphics.compute_pipeline_binaries = false;
			Check(!ComputePipelineOnDisk(graphics, big), "a binary was found on disk while the extensions are off");
			Check(!Restore(graphics, pipeline, big), "a binary was restored while the extensions are off");
			Destroy(graphics, pipeline);
			Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
			      "the large pipeline was not created without binaries");
			Check(dispatcher.Run(pipeline, 37u) == Expected(37u, BigSteps),
			      "the pipeline created without binaries computes a wrong value");
			Destroy(graphics, pipeline);
			{
				const vk::PipelineCacheCreateInfo cache_info {};
				vk::PipelineCache                 driver_cache;
				Require(graphics.device.createPipelineCache(&cache_info, nullptr, &driver_cache) == vk::Result::eSuccess,
				        "could not create a test driver pipeline cache");
				NoteDriverCacheWritten(false);
				Check(CreateComputePipeline(graphics, pipeline, small, driver_cache, ComputePipelineCacheMode::Full) ==
				          vk::Result::eSuccess,
				      "the small pipeline did not compile into a driver cache");
				Check(ConsumeDriverCacheWritten(), "compiling into a driver cache did not mark it written");
				Check(!ConsumeDriverCacheWritten(), "consuming the driver cache write flag did not reset it");
				Destroy(graphics, pipeline);
				graphics.device.destroyPipelineCache(driver_cache, nullptr);
			}
			graphics.compute_pipeline_binaries = true;

			fs::remove(path);
			constexpr uint32_t                     Writers = 4;
			std::vector<PipelineCache::Pipeline>   created(Writers);
			std::vector<vk::Result>                results(Writers, vk::Result::eErrorUnknown);
			std::vector<std::thread>               threads;
			for (uint32_t i = 0; i < Writers; i++) {
				threads.emplace_back([&, i] {
					results[i] = Create(graphics, created[i], big, ComputePipelineCacheMode::KnownMiss);
				});
			}
			for (auto& thread: threads) thread.join();
			for (uint32_t i = 0; i < Writers; i++) {
				Check(results[i] == vk::Result::eSuccess, "a concurrent creation failed");
				Destroy(graphics, created[i]);
			}
			const auto concurrent = ListFiles(directory);
			Check(concurrent.binaries == 2 && concurrent.temporary == 0,
			      "concurrent captures left " + std::to_string(concurrent.binaries) + " binary files and " +
			          std::to_string(concurrent.temporary) + " temporary files");
			Check(Restore(graphics, pipeline, big), "the binary written by concurrent captures is not restored");
			Check(dispatcher.Run(pipeline, 41u) == Expected(41u, BigSteps),
			      "the pipeline restored after concurrent captures computes a wrong value");
			Destroy(graphics, pipeline);

			constexpr uint32_t BigStepsOther = BigSteps + 1;
			const auto         other_code    = ChainShader(BigStepsOther);
			ShaderModule       big2;
			MakeModule(graphics, big2, other_code, 0x5102);
			PipelineCache::Pipeline writer_pipeline;
			vk::Result              writer_result = vk::Result::eErrorUnknown;
			std::atomic<bool>       writer_done {false};
			std::thread             writer([&] {
				writer_result = Create(graphics, writer_pipeline, big2, ComputePipelineCacheMode::KnownMiss);
				writer_done.store(true, std::memory_order_release);
			});
			size_t lookup_iterations = 0;
			do {
				PipelineCache::Pipeline restored_big;
				const bool              restored = Restore(graphics, restored_big, big);
				Check(restored, "cached lookup failed while another compute pipeline was capturing");
				if (restored) {
					Check(dispatcher.Run(restored_big, 47u) == Expected(47u, BigSteps),
					      "cached lookup during concurrent capture computed a wrong value");
					Destroy(graphics, restored_big);
				}
				if (++lookup_iterations >= 8u) {
					std::this_thread::yield();
				}
			} while (!writer_done.load(std::memory_order_acquire) && lookup_iterations < 128u);
			writer.join();
			Check(writer_result == vk::Result::eSuccess,
			      "uncached capture failed during concurrent cached lookups");
			if (writer_result == vk::Result::eSuccess) {
				Check(dispatcher.Run(writer_pipeline, 53u) == Expected(53u, BigStepsOther),
				      "uncached pipeline captured during concurrent lookups computes a wrong value");
			}
			Destroy(graphics, writer_pipeline);
			Check(Restore(graphics, pipeline, big2),
			      "uncached pipeline captured during concurrent lookups is not restored");
			Destroy(graphics, pipeline);
			graphics.device.destroyShaderModule(big2.module, nullptr);
			const auto after_concurrent_lookup = ListFiles(directory);
			Check(after_concurrent_lookup.binaries == 3 && after_concurrent_lookup.temporary == 0,
			      "concurrent lookup during capture left " +
			          std::to_string(after_concurrent_lookup.binaries) + " binary files and " +
			          std::to_string(after_concurrent_lookup.temporary) + " temporary files");

#if defined(_WIN32)
			constexpr size_t CacheDirectoryLength = 220;
			Require(directory.native().size() + 1 < CacheDirectoryLength, "the temporary root is too long for the path test");
			const auto long_directory =
			    directory / std::string(CacheDirectoryLength - directory.native().size() - 1, 'a');
			fs::create_directories(long_directory);
			graphics.compute_pipeline_binary_directory = fs::proximate(long_directory, fs::current_path());
			Check(Create(graphics, pipeline, big, ComputePipelineCacheMode::Full) == vk::Result::eSuccess,
			      "creating a compute pipeline in the long cache directory failed");
			Destroy(graphics, pipeline);
			const auto long_files = ListFiles(long_directory);
			Check(long_files.binaries == 1 && long_files.temporary == 0,
			      "the long cache directory did not save exactly one binary with no temporary files");
			const bool restored = Restore(graphics, pipeline, big);
			Check(restored, "the compute pipeline binary in the long cache directory was not restored");
			if (restored) {
				Check(dispatcher.Run(pipeline, 43u) == Expected(43u, BigSteps),
				      "the compute pipeline restored from the long cache directory computes a wrong value");
			}
			Destroy(graphics, pipeline);
#endif

			CheckSiblingDeviceUuidReuse(graphics, dispatcher, big, directory);
			CheckSharedRecords(directory);
			if (g_failures == 0) {
				std::printf("%s: ok (%s, %u words, index %ju bytes, records %ju bytes, compile %.1f ms, restore %.1f ms)\n",
				            Name, graphics.physical_device_properties.deviceName.data(), big.spirv_words,
				            static_cast<uintmax_t>(file_size), static_cast<uintmax_t>(record_bytes), compile_ms,
				            restore_ms);
			}
			result = g_failures == 0 ? 0 : 1;
		}
	}
	graphics.device.destroyShaderModule(big.module, nullptr);
	graphics.device.destroyShaderModule(small.module, nullptr);
	fs::remove_all(directory, error);
	return result;
}

}

extern "C" int RunKytyComputePipelineBinariesTest() {
	try {
		const Common::SoftExitScope soft_exit;
		KytyShim::StartRuntime();
		std::string error;
		{
			Device device;
			bool   created = false;
			try {
				created = CreateHeadlessVulkan(device.graphics, nullptr, error);
			} catch (const Common::SoftExitError& stop) {
				error = stop.what();
			}
			if (created) return Run(device.graphics);
		}
		KytyShimTests::TestVulkanDevice plain;
		if (const auto* unavailable = plain.Initialize()) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s; %s)\n", Name, required ? "FAILED" : "skipped",
			             error.c_str(), unavailable);
			return required ? 1 : 77;
		}
		std::fprintf(stderr, "%s: the emulator's device is unavailable (%s), testing the fallback on a plain device\n",
		             Name, error.c_str());
		return Run(plain.graphics);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", Name, error.what());
		return 1;
	}
}
