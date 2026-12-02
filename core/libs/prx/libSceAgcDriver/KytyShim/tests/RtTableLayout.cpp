#include "TestVulkanDevice.h"
#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <spirv-tools/libspirv.hpp>

#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace IR = Libs::Graphics::ShaderRecompiler::IR;
using Kind   = IR::DescriptorBindingKind;

constexpr uint32_t TableCapacity   = 65536;
constexpr uint32_t DenseCandidates = 4141;
constexpr uint64_t TableImages     = 331821;
constexpr uint32_t SetsPerLargePool = 4;

void Require(bool value, const std::string& what) {
	if (!value) {
		throw std::runtime_error(what);
	}
}

std::vector<uint32_t> EmptyComputeShader() {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_1);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)",
	                       &spirv),
	        "the compute shader does not assemble");
	return spirv;
}

IR::ImageResource TableView(Prospero::TextureNumericClass numeric, ShaderRecompiler::Decoder::ImageDimension dimension,
                            bool skip_degamma) {
	IR::ImageResource image;
	image.resource_class = IR::ImageResourceClass::Sampled;
	image.numeric_class  = numeric;
	image.dimension      = dimension;
	image.skip_degamma   = skip_degamma;
	image.table          = 0;
	image.table_capacity = TableCapacity;
	return image;
}

void Bind(ShaderModule& module, Kind kind, uint32_t count) {
	module.info.bindings.descriptor_counts[static_cast<size_t>(kind)] += count;
	module.info.bindings.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(kind);
}

ShaderModule TraversalProgram() {
	using Numeric = Prospero::TextureNumericClass;
	using Dim     = ShaderRecompiler::Decoder::ImageDimension;
	ShaderModule module;
	module.info.stage                = ShaderType::Compute;
	module.info.shader_hash          = 0x5102du;
	module.info.info.uses_image_heap = true;
	const std::vector<IR::ImageResource> images {
	    TableView(Numeric::Float, Dim::Dim2D, false), TableView(Numeric::Float, Dim::Dim2D, true),
	    TableView(Numeric::Float, Dim::Dim2DArray, false), TableView(Numeric::Float, Dim::Dim3D, false),
	    TableView(Numeric::Uint, Dim::Dim2D, false)};
	std::array<uint32_t, static_cast<size_t>(Kind::Count)> counts {};
	(void)IR::AllocateImageTableDescriptors(images, counts);
	for (size_t kind = 0; kind < counts.size(); kind++) {
		if (counts[kind] != 0) Bind(module, static_cast<Kind>(kind), counts[kind]);
	}
	Bind(module, *IR::DescriptorBindingForImage(images[0]), DenseCandidates);
	Bind(module, Kind::Buffers, 24);
	Bind(module, Kind::Samplers, 16);
	return module;
}

uint64_t ResidentBytes() {
	std::ifstream statm("/proc/self/statm");
	uint64_t      size = 0, resident = 0;
	if (!(statm >> size >> resident)) return 0;
	return resident * 4096u;
}

uint64_t DeviceUsage(const GraphicContext& graphics) {
	if (!graphics.memory_budget_ext_enabled) return 0;
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
	vk::PhysicalDeviceMemoryProperties2         properties {.pNext = &budget};
	graphics.physical_device.getMemoryProperties2(&properties);
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < properties.memoryProperties.memoryHeapCount; heap++) usage += budget.heapUsage[heap];
	return usage;
}

struct SignalOnExit {
	GraphicContext&  graphics;
	MasterSemaphore& semaphore;
	~SignalOnExit() {
		const vk::SemaphoreSignalInfo info {.semaphore = semaphore.Handle(), .value = semaphore.CurrentTick()};
		if (graphics.device.signalSemaphore(&info) != vk::Result::eSuccess) {
			std::fprintf(stderr, "kyty_shim_rt_table_layout: FAILED: could not signal the semaphore\n");
			std::_Exit(1);
		}
	}
};

int64_t Delta(uint64_t after, uint64_t before) { return static_cast<int64_t>(after) - static_cast<int64_t>(before); }

int Run(GraphicContext& graphics) {
	auto module = TraversalProgram();
	uint64_t sampled = 0;
	uint32_t table_regions = 0;
	for (uint32_t kind = 0; kind < static_cast<uint32_t>(Kind::Count); kind++) {
		if (IR::ImageBindingResourceClass(static_cast<Kind>(kind)) != IR::ImageResourceClass::Sampled) continue;
		const auto count = module.info.bindings.descriptor_counts[kind];
		sampled += count;
		table_regions += count / TableCapacity;
	}
	Require(sampled == TableImages && table_regions == 5,
	        "the traversal program does not declare five 65536-image table regions and its dense candidates: " +
	            std::to_string(sampled) + " images, " + std::to_string(table_regions) + " regions");

	const auto limits = ReadSampledDescriptorLimits(graphics);
	const std::array<const ShaderModule*, 1> stages {&module};
	if (const auto overrun = SampledDescriptorsOverrun(stages, limits)) {
		std::printf("kyty_shim_rt_table_layout: skipped, the device allows %" PRIu64 " %s, the program needs %" PRIu64 "\n",
		            overrun->allowed, overrun->limit, overrun->total);
		return 77;
	}

	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics.device);
	const auto code            = EmptyComputeShader();
	module.spirv_words         = static_cast<uint32_t>(code.size());
	const vk::ShaderModuleCreateInfo shader_info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
	Require(graphics.device.createShaderModule(&shader_info, nullptr, &module.module) == vk::Result::eSuccess,
	        "could not create the shader module");

	PipelineCache::Pipeline pipeline;
	std::string             failure;
	try {
		const Common::SoftExitScope soft_exit;
		const auto result = CreateComputePipeline(graphics, pipeline, module, nullptr, ComputePipelineCacheMode::Full);
		if (result != vk::Result::eSuccess) failure = vk::to_string(result);
	} catch (const Common::SoftExitError& error) {
		failure = error.what();
	}
	Require(failure.empty(), "the pipeline with five 65536-image table regions next to the image heap was not created: " + failure);
	Require(pipeline.pipeline && pipeline.uses_image_heap && !pipeline.uses_push_descriptors,
	        "the pipeline does not read the image heap through a pooled set");

	auto& pools = MemoryTelemetry::live_objects<vk::DescriptorPool>;
	{
		MasterSemaphore master_semaphore(graphics);
		DescriptorHeap  heap(graphics, master_semaphore);
		const SignalOnExit signal {graphics, master_semaphore};
		Require(heap.LayoutDescriptors(pipeline.descriptor_set_layout) == TableImages + 24u + 16u,
		        "the registered layout does not hold the program's descriptors");

		const auto pools_before    = pools.load();
		const auto resident_before = ResidentBytes();
		const auto device_before   = DeviceUsage(graphics);
		std::vector<vk::DescriptorSet> sets;
		for (uint32_t index = 0; index < SetsPerLargePool; index++) {
			sets.push_back(heap.Commit(pipeline.descriptor_set_layout));
			Require(static_cast<bool>(sets.back()), "Commit returned no set");
		}
		const auto exact_pools     = pools.load() - pools_before;
		const auto resident_after  = ResidentBytes();
		const auto device_after    = DeviceUsage(graphics);
		Require(exact_pools == SetsPerLargePool,
		        "four sets of the layout took " + std::to_string(exact_pools) + " exact transient pools instead of " +
		            std::to_string(SetsPerLargePool));
		sets.push_back(heap.Commit(pipeline.descriptor_set_layout));
		Require(static_cast<bool>(sets.back()), "Commit returned no fifth set");
		Require(pools.load() - pools_before == SetsPerLargePool + 1,
		        "the fifth set did not open one more exact transient pool");
		const auto                 tick = master_semaphore.CurrentTick();
		(void)master_semaphore.NextTick();
		const vk::SemaphoreSignalInfo reclaim_signal {.semaphore = master_semaphore.Handle(), .value = tick};
		Require(graphics.device.signalSemaphore(&reclaim_signal) == vk::Result::eSuccess,
		        "could not signal the semaphore to reclaim transient pools");
		heap.TrimCompletedPools();
		Require(pools.load() == pools_before, "completed exact transient pools were not reclaimed on trim");

		const auto persistent = heap.CommitPersistent(pipeline.descriptor_set_layout);
		Require(static_cast<bool>(persistent), "CommitPersistent returned no set");
		heap.ReleasePersistent(persistent);

		const uint64_t pool_images = TableImages * SetsPerLargePool;
		std::printf("kyty_shim_rt_table_layout: %u exact transient pools of %" PRIu64
		            " sampled images total: host %+" PRId64 " B, device %+" PRId64 " B\n",
		            SetsPerLargePool, pool_images, Delta(resident_after, resident_before),
		            Delta(device_after, device_before));
	}

	graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
	graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	graphics.device.destroyShaderModule(module.module, nullptr);
	graphics.device.destroyDescriptorSetLayout(graphics.image_heap_layout, nullptr);
	graphics.image_heap_layout = nullptr;
	std::printf("kyty_shim_rt_table_layout: ok\n");
	return 0;
}

}

extern "C" int RunKytyRtTableLayoutTest() {
	try {
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "kyty_shim_rt_table_layout: %s, no usable Vulkan device (%s)\n",
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		return Run(gpu.graphics);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "kyty_shim_rt_table_layout: FAILED: %s\n", error.what());
		return 1;
	}
}
