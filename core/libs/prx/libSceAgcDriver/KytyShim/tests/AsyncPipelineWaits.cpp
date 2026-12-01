#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "prx/libc/include/Shutdown.hpp"
#if defined(__linux__)
#include "prx/libkernel/include/Api.hpp"
#endif

#include <spirv-tools/libspirv.hpp>
#include <xxhash.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <csignal>
#include <time.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

struct PipelineCacheTestAccess {
	using Clock = std::chrono::steady_clock;

	static auto HoldCompilationSlot(PipelineCache& cache) { return cache.AdmitWorker({}, 0, false); }
	static bool WaitForOptimization(PipelineCache& cache, std::stop_token stop) {
		return static_cast<bool>(cache.AdmitOptimization(stop, 100'000));
	}
	static vk::PipelineCache CheckpointTo(PipelineCache& cache, const std::filesystem::path& path) {
		if (!cache.m_driver_cache &&
		    MemoryTelemetry::Create(cache.m_graphics.device, vk::PipelineCacheCreateInfo {}, cache.m_driver_cache) != vk::Result::eSuccess) {
			return {};
		}
		cache.m_driver_cache_path = path;
		cache.CheckpointDriverCache();
		return cache.m_driver_cache;
	}
	static bool AsyncWorkersRunning(const PipelineCache& cache) { return !cache.m_async_threads.empty(); }
	static void QueueComputeAhead(PipelineCache& cache, const ShaderModule& module) {
		cache.CreateComputePipelineAhead(module);
	}
	static void MarkGraphicsPending(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		cache.m_async_pending_graphics.insert(key);
	}
	static void FinishGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
		{
			std::lock_guard lock(cache.m_async_mutex);
			cache.m_async_failed_graphics.insert(key);
			cache.m_async_pending_graphics.erase(key);
		}
		cache.m_async_finished.notify_all();
	}
	static bool WaitGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                         std::optional<Clock::time_point> until) {
		std::unique_lock lock(cache.m_async_mutex);
		return cache.WaitGraphicsPipeline(lock, key, until);
	}
	static void StopAsync(PipelineCache& cache) { cache.StopAsyncPipelines(); }
	struct FallbackAfterWait {
		bool waited    = false;
		bool pending   = false;
		bool known     = false;
		bool in_flight = false;
	};
	static FallbackAfterWait WaitForFallback(PipelineCache& cache, uint64_t hash, bool started, bool with_module)
	    KYTY_NO_THREAD_SAFETY_ANALYSIS {
		PipelineCache::ProgramKey key {.stage = ShaderType::Compute, .hash = hash};
		ShaderRecompiler::IR::ResourceSpecialization shape;
		shape.images.emplace_back();
		cache.LockPrograms();
		auto& program            = cache.m_program_cache[key];
		program.fallback_known   = true;
		program.fallback_pending = shape;
		if (with_module) program.modules.emplace_back();
		cache.m_in_flight.emplace(key, started ? std::nullopt : std::optional<std::stop_source>(std::in_place));
		FallbackAfterWait after;
		after.waited    = cache.WaitForCompile(key);
		after.pending   = program.fallback_pending.has_value();
		after.known     = program.fallback_known;
		after.in_flight = cache.m_in_flight.contains(key);
		cache.m_in_flight.erase(key);
		cache.m_program_cache.erase(key);
		cache.UnlockPrograms();
		return after;
	}
	static bool CompileGraphics(PipelineCache& cache, PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const std::array<const ShaderModule*, 4>& stages) {
		return cache.CompileGraphicsPipeline(pipeline, key, stages);
	}
	static bool FindGraphics(PipelineCache& cache, PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
	                         const std::array<const ShaderModule*, 4>& stages) {
		return cache.CreateGraphicsPipelineNow(pipeline, key, stages, PipelineCache::GraphicsProbe::Whole);
	}
	static bool WarmGraphicsShaderLibraries(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                        const PipelineLibraries::Stages& stages) {
		return cache.m_libraries->PrepareRecorded(key, stages, true) && cache.m_libraries->Linkable(key, stages);
	}
	static void QueueAwaitedGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                 const PipelineLibraries::Stages& stages) {
		MarkGraphicsPending(cache, key);
		cache.QueueAsyncPipeline({.key = key, .stages = stages, .awaited = true});
	}
	static std::shared_ptr<void> HoldBackgroundSlots(PipelineCache& cache, uint32_t count, std::stop_token stop) {
		auto held = std::make_shared<std::vector<std::unique_ptr<PipelineCache::CompilationTicket>>>();
		for (uint32_t i = 0; i < count; ++i) {
			held->emplace_back(new PipelineCache::CompilationTicket(cache.AdmitOptimization(stop, 1)));
			if (!*held->back()) return nullptr;
		}
		return held;
	}
	static void QueueStartupCompute(PipelineCache& cache, const ShaderModule& module) {
		cache.m_restore_jobs.push_back({.compute = true, .module = &module});
	}
	static void QueueStartupGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                 const std::array<const ShaderModule*, 4>& stages) {
		cache.m_restore_jobs.push_back({.key = key, .stages = stages});
	}
	static void StartStartupJobs(PipelineCache& cache) {
		cache.m_manifest_warm = true;
		cache.m_async_handoff = true;
		cache.StartManifestWorkers();
	}
	static void CloseManifest(PipelineCache& cache) { cache.CloseManifest(); }
	static bool ComputePending(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_pending_compute.contains(id);
	}
	static bool GraphicsPending(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_pending_graphics.contains(key);
	}
	static bool GraphicsReady(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready.contains(key);
	}
	static bool WantGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.WantManifestGraphics(key);
	}
	static PipelineCache::ManifestBacklog Backlog(const PipelineCache& cache) { return cache.GetManifestBacklog(); }
	static bool UseDriverCache(PipelineCache& cache) {
		if (!cache.m_graphics.pipeline_cache_lookup_enabled) return false;
		return cache.m_driver_cache || MemoryTelemetry::Create(cache.m_graphics.device, vk::PipelineCacheCreateInfo {},
		                                                       cache.m_driver_cache) == vk::Result::eSuccess;
	}
	static void WarmDriverCache(PipelineCache& cache, const ShaderModule& module) {
		PipelineCache::Pipeline pipeline;
		CreatePipelineInternal(cache.m_graphics, pipeline, module, cache.m_driver_cache, ComputePipelineCacheMode::Full);
		cache.DestroyPreparedPipeline(pipeline);
	}
	static bool ComputeReady(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready_compute.contains(id) || cache.m_released_compute.contains(id);
	}
	static bool ReadyAtFirstUse(PipelineCache& cache, const ShaderModule& module) {
		return cache.ComputePipelineReady(module);
	}
	static std::pair<uint32_t, uint32_t> StartupJobs(const PipelineCache& cache) {
		const auto backlog = cache.GetManifestBacklog();
		return {backlog.startup_done, backlog.startup_total};
	}
	static bool ContainsRuntimeStride(const PipelineCache& cache, uint64_t hash) {
		return cache.RuntimeStride(ShaderType::Compute, hash);
	}
	static void ApplyDecideRuntimeStrides(PipelineCache& cache, std::span<PipelineManifest*> manifests) {
		cache.DecideRuntimeStrides(manifests);
	}
	static bool RuntimeTableSpecializationCovers(const ShaderRecompiler::IR::ResourceSpecialization& candidate,
	                                             const ShaderRecompiler::IR::ResourceSpecialization& fallback) {
		return PipelineCache::RuntimeTableSpecializationCovers(candidate, fallback);
	}
	static std::vector<uint64_t> PrioritizeRestoredCompute(std::span<const ShaderModule* const> modules,
	                                                       bool runtime_tables_enabled) {
		std::deque<PipelineCache::AsyncPipelineJob> jobs;
		for (const auto* module: modules) jobs.push_back({.compute = true, .module = module});
		PipelineCache::PrioritizeRestoredComputeJobs(jobs, runtime_tables_enabled);
		std::vector<uint64_t> ids;
		for (const auto& job: jobs) ids.push_back(job.module != nullptr ? job.module->id : 0u);
		return ids;
	}
	static std::pair<uint32_t, uint32_t> AddManifestRecords(PipelineCache& cache, PipelineManifest& loaded) {
		return cache.AddManifestRecords(loaded);
	}
};

}

namespace {

using namespace Libs::Graphics;
using Access = PipelineCacheTestAccess;
using namespace std::chrono_literals;

constexpr const char* Name = "kyty_shim_async_pipeline_waits";

constexpr auto Asleep  = 300ms;
constexpr auto Woken   = 10s;
constexpr double MaxCpuMs = 60.0;

int g_failures = 0;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

void Require(bool condition, const std::string& what) {
	if (!condition) throw std::runtime_error(what);
}

double ThreadCpuMs() {
#if defined(_WIN32)
	FILETIME created {}, exited {}, kernel {}, user {};
	if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return 0.0;
	const auto ticks = [](const FILETIME& time) {
		return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
	};
	return static_cast<double>(ticks(kernel) + ticks(user)) / 1e4;
#else
	timespec now {};
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
	return static_cast<double>(now.tv_sec) * 1e3 + static_cast<double>(now.tv_nsec) / 1e6;
#endif
}

struct Gate {
	PFN_vkCreateComputePipelines   real = nullptr;
	std::mutex                     mutex;
	std::condition_variable        changed;
	bool                           open    = true;
	uint32_t                       entered = 0;
	std::vector<std::thread::id>   creators;
};

Gate g_gate;

struct DriverGate {
	std::mutex              mutex;
	std::condition_variable changed;
	bool                    open    = true;
	uint32_t                entered = 0;

	void Pass() {
		std::unique_lock lock(mutex);
		if (open) return;
		entered++;
		changed.notify_all();
		changed.wait(lock, [this] { return open; });
	}
	void Set(bool value) {
		{
			std::lock_guard lock(mutex);
			open = value;
		}
		changed.notify_all();
	}
	uint32_t Entered() {
		std::lock_guard lock(mutex);
		return entered;
	}
	bool WaitEntered(uint32_t from) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return entered > from; });
	}
};

DriverGate                       g_graphics_gate;
DriverGate                       g_module_gate;
PFN_vkCreateGraphicsPipelines    g_create_graphics_pipelines = nullptr;
thread_local bool                t_module_pass = false;

VKAPI_ATTR VkResult VKAPI_CALL GatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                           const VkComputePipelineCreateInfo* infos,
                                                           const VkAllocationCallbacks*       allocator,
                                                           VkPipeline*                        pipelines) {
	{
		std::unique_lock lock(g_gate.mutex);
		g_gate.entered++;
		g_gate.creators.push_back(std::this_thread::get_id());
		g_gate.changed.notify_all();
		g_gate.changed.wait(lock, [] { return g_gate.open; });
	}
	return g_gate.real(device, cache, count, infos, allocator, pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL GatedCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                            const VkGraphicsPipelineCreateInfo* infos,
                                                            const VkAllocationCallbacks*        allocator,
                                                            VkPipeline*                         pipelines) {
	g_graphics_gate.Pass();
	return g_create_graphics_pipelines(device, cache, count, infos, allocator, pipelines);
}

struct StartupGate {
	enum class GraphicsProbe { Native, LibraryHit, LibraryMiss };

	std::mutex                                           mutex;
	std::condition_variable                              changed;
	std::unordered_set<VkShaderModule>                   created;
	bool                                                 graphics_open    = true;
	uint32_t                                             graphics_entered = 0;
	uint32_t                                             graphics_created = 0;
	uint32_t                                             graphics_lookups = 0;
	uint32_t                                             graphics_link_lookups = 0;
	GraphicsProbe                                        graphics_probe = GraphicsProbe::Native;
	VkPipelineCache                                      graphics_cache   = VK_NULL_HANDLE;

	void Reset() {
		std::lock_guard lock(mutex);
		created.clear();
		graphics_open    = true;
		graphics_entered = 0;
		graphics_created = 0;
		graphics_lookups = 0;
		graphics_link_lookups = 0;
		graphics_probe = GraphicsProbe::Native;
		graphics_cache   = VK_NULL_HANDLE;
	}
	void SetGraphics(bool open) {
		{
			std::lock_guard lock(mutex);
			graphics_open = open;
		}
		changed.notify_all();
	}
	bool Created(VkShaderModule module) {
		std::lock_guard lock(mutex);
		return created.contains(module);
	}
	bool WaitGraphicsEntered(uint32_t count) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return graphics_entered >= count; });
	}
	uint32_t GraphicsCreated() {
		std::lock_guard lock(mutex);
		return graphics_created;
	}
};

StartupGate g_startup_gate;

VKAPI_ATTR VkResult VKAPI_CALL StartupGatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                  const VkComputePipelineCreateInfo* infos,
                                                                  const VkAllocationCallbacks*       allocator,
                                                                  VkPipeline*                        pipelines) {
	{
		std::lock_guard lock(g_startup_gate.mutex);
		for (uint32_t i = 0; i < count; ++i) g_startup_gate.created.insert(infos[i].stage.module);
	}
	g_startup_gate.changed.notify_all();
	return g_gate.real(device, cache, count, infos, allocator, pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL StartupGatedCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                   const VkGraphicsPipelineCreateInfo* infos,
                                                                   const VkAllocationCallbacks*        allocator,
                                                                   VkPipeline*                         pipelines) {
	StartupGate::GraphicsProbe probe;
	{
		std::unique_lock lock(g_startup_gate.mutex);
		++g_startup_gate.graphics_entered;
		g_startup_gate.changed.notify_all();
		g_startup_gate.changed.wait(lock, [] { return g_startup_gate.graphics_open; });
		g_startup_gate.graphics_created += count;
		g_startup_gate.graphics_cache = cache;
		probe = g_startup_gate.graphics_probe;
		for (uint32_t i = 0; i < count; ++i) {
			if (!(infos[i].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)) continue;
			++g_startup_gate.graphics_lookups;
			const auto* chain = static_cast<const VkBaseInStructure*>(infos[i].pNext);
			if (chain != nullptr && chain->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR)
				++g_startup_gate.graphics_link_lookups;
		}
	}
	g_startup_gate.changed.notify_all();
	if (probe != StartupGate::GraphicsProbe::Native && count == 1 &&
	    (infos[0].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)) {
		const auto* chain = static_cast<const VkBaseInStructure*>(infos[0].pNext);
		const bool library_or_link = chain != nullptr &&
		    (chain->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT ||
		     chain->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR);
		if (!library_or_link || probe == StartupGate::GraphicsProbe::LibraryMiss) {
			pipelines[0] = VK_NULL_HANDLE;
			return VK_PIPELINE_COMPILE_REQUIRED;
		}
		auto info = infos[0];
		info.flags &= ~VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
		return g_create_graphics_pipelines(device, cache, count, &info, allocator, pipelines);
	}
	return g_create_graphics_pipelines(device, cache, count, infos, allocator, pipelines);
}

struct LoadGate {
	std::mutex                         mutex;
	std::condition_variable            changed;
	std::unordered_set<VkShaderModule> misses;
	std::unordered_set<VkShaderModule> held_lookups;
	std::unordered_set<VkShaderModule> passed;
	std::unordered_set<VkShaderModule> entered;
	std::unordered_set<VkShaderModule> compiled;
	bool                               open           = true;
	uint32_t                           compiling      = 0;
	uint32_t                           most_compiling = 0;

	void Reset() {
		std::lock_guard lock(mutex);
		misses.clear();
		held_lookups.clear();
		passed.clear();
		entered.clear();
		compiled.clear();
		open           = false;
		compiling      = 0;
		most_compiling = 0;
	}
	void Open() {
		{
			std::lock_guard lock(mutex);
			open = true;
		}
		changed.notify_all();
	}
	void Pass(VkShaderModule module) {
		{
			std::lock_guard lock(mutex);
			passed.insert(module);
		}
		changed.notify_all();
	}
	bool WaitEntered(VkShaderModule module) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return entered.contains(module); });
	}
	bool WaitCompiling(uint32_t count) {
		std::unique_lock lock(mutex);
		return changed.wait_for(lock, Woken, [&] { return compiling >= count; });
	}
};

LoadGate g_load_gate;

VKAPI_ATTR VkResult VKAPI_CALL LoadGatedCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                               const VkComputePipelineCreateInfo* infos,
                                                               const VkAllocationCallbacks*       allocator,
                                                               VkPipeline*                        pipelines) {
	const auto module    = infos[0].stage.module;
	const bool lookup    = (infos[0].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
	bool       compiling = false;
	{
		std::unique_lock lock(g_load_gate.mutex);
		const bool miss = g_load_gate.misses.contains(module);
		if (lookup && miss) {
			for (uint32_t i = 0; i < count; ++i) pipelines[i] = VK_NULL_HANDLE;
			return VK_PIPELINE_COMPILE_REQUIRED;
		}
		if ((lookup && g_load_gate.held_lookups.contains(module)) || (!lookup && miss)) {
			compiling = !lookup;
			if (compiling) g_load_gate.most_compiling = std::max(g_load_gate.most_compiling, ++g_load_gate.compiling);
			g_load_gate.entered.insert(module);
			g_load_gate.changed.notify_all();
			g_load_gate.changed.wait(lock, [&] { return g_load_gate.open || g_load_gate.passed.contains(module); });
		}
	}
	const auto result = g_gate.real(device, cache, count, infos, allocator, pipelines);
	{
		std::lock_guard lock(g_load_gate.mutex);
		if (compiling) {
			--g_load_gate.compiling;
			g_load_gate.compiled.insert(module);
		}
	}
	g_load_gate.changed.notify_all();
	return result;
}

struct LoadGateScope {
	PFN_vkCreateComputePipelines previous = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	LoadGateScope(const LoadGateScope&)            = delete;
	LoadGateScope& operator=(const LoadGateScope&) = delete;
	LoadGateScope() {
		g_load_gate.Reset();
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = LoadGatedCreateComputePipelines;
	}
	~LoadGateScope() {
		g_load_gate.Open();
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = previous;
	}
};

void SetGate(bool open) {
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.open = open;
	}
	g_gate.changed.notify_all();
}

uint32_t ComputeEntered() {
	std::lock_guard lock(g_gate.mutex);
	return g_gate.entered;
}

bool WaitComputeEntered(uint32_t from) {
	std::unique_lock lock(g_gate.mutex);
	return g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > from; });
}

struct OpenGates {
	OpenGates(const OpenGates&)            = delete;
	OpenGates& operator=(const OpenGates&) = delete;
	OpenGates()                            = default;
	~OpenGates() {
		SetGate(true);
		g_graphics_gate.Set(true);
		g_module_gate.Set(true);
	}
};

bool Created(std::thread::id thread) {
	std::lock_guard lock(g_gate.mutex);
	return std::ranges::find(g_gate.creators, thread) != g_gate.creators.end();
}

std::vector<uint32_t> Assemble(const char* source, const char* what) {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(source, &spirv), std::string(what) + " does not assemble");
	return spirv;
}

std::vector<uint32_t> EmptyComputeShader() {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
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

std::vector<uint32_t> SizedComputeShader(uint32_t width) {
	const auto source = std::string(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize )") +
	                    std::to_string(width) + R"( 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)";
	return Assemble(source.c_str(), "a sized compute shader");
}

struct Module {
	GraphicContext&        graphics;
	ShaderModule           module;
	ShaderComputeInputInfo input;

	Module(GraphicContext& context, const std::vector<uint32_t>& code, uint64_t id): graphics(context) {
		module.info.stage  = ShaderType::Compute;
		module.spirv_words = static_cast<uint32_t>(code.size());
		module.id          = id;
		const vk::ShaderModuleCreateInfo info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
		Require(graphics.device.createShaderModule(&info, nullptr, &module.module) == vk::Result::eSuccess,
		        "could not create the shader module");
		input.stage.module = &module;
	}
	~Module() { graphics.device.destroyShaderModule(module.module, nullptr); }
	Module(const Module&)            = delete;
	Module& operator=(const Module&) = delete;
};

struct ComputeWait {
	const PipelineCache::Pipeline* pipeline = nullptr;
	std::thread::id                thread;
	double                         cpu_ms = 0.0;
};

std::future<ComputeWait> WaitCompute(PipelineCache& cache, const Module& module) {
	return std::async(std::launch::async, [&cache, &module] {
		ComputeWait wait;
		wait.thread      = std::this_thread::get_id();
		const auto start = ThreadCpuMs();
		wait.pipeline    = cache.GetComputePipeline(module.input);
		wait.cpu_ms      = ThreadCpuMs() - start;
		return wait;
	});
}

struct GraphicsWait {
	bool   finished = false;
	double cpu_ms   = 0.0;
};

std::future<GraphicsWait> WaitGraphics(PipelineCache& cache, const GraphicsPipelineKey& key) {
	return std::async(std::launch::async, [&cache, key] {
		GraphicsWait wait;
		const auto   start = ThreadCpuMs();
		wait.finished      = Access::WaitGraphics(cache, key, std::nullopt);
		wait.cpu_ms        = ThreadCpuMs() - start;
		return wait;
	});
}

void ComputeWaitWokenByWorker(PipelineCache& cache, GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const Module module(graphics, code, 0xa5c0001u);
	SetGate(false);
	uint32_t entered = 0;
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.creators.clear();
		entered = g_gate.entered;
	}
	auto held = Access::HoldCompilationSlot(cache);
	Require(static_cast<bool>(held), "could not reserve the compilation slot");
	Access::QueueComputeAhead(cache, module.module);
	{
		std::unique_lock lock(g_gate.mutex);
		Check(!g_gate.changed.wait_for(lock, Asleep, [&] { return g_gate.entered > entered; }),
		      "a queued compute pipeline bypassed the occupied compilation slot");
	}
	held.Reset();
	{
		std::unique_lock lock(g_gate.mutex);
		Require(g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > entered; }),
		        "the async worker did not start the queued compute pipeline");
	}
	auto waiter = WaitCompute(cache, module);
	Check(waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the compute wait returned while the worker was still creating the pipeline");
	SetGate(true);
	Require(waiter.wait_for(Woken) == std::future_status::ready,
	        "the compute wait did not wake when the worker finished");
	const auto wait = waiter.get();
	Check(wait.pipeline != nullptr && wait.pipeline->pipeline, "the compute wait returned no pipeline");
	Check(!Created(wait.thread), "the waiting dispatch created the pipeline itself instead of taking the worker's");
	Check(wait.cpu_ms < MaxCpuMs, "the compute wait used " + std::to_string(wait.cpu_ms) + " ms of CPU: it spins");
}

PFN_vkCreateShaderModule g_create_shader_module = nullptr;
thread_local StallSnapshot::CompileWait* t_translation = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL ObserveShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                    const VkAllocationCallbacks* allocator, VkShaderModule* module) {
	if (t_translation != nullptr) *t_translation = StallSnapshot::LongestCompileWait();
	if (!t_module_pass) g_module_gate.Pass();
	return g_create_shader_module(device, info, allocator, module);
}

void TranslateBeforeWorkerAdmission(PipelineCache& cache) {
	static constexpr uint32_t code[] = {0xbf810000u};
	HW::ComputeShaderInfo regs {};
	regs.cs_regs.data_addr = reinterpret_cast<uintptr_t>(code);
	regs.cs_regs.wave_size = 32;
	regs.cs_regs.num_thread_x = regs.cs_regs.num_thread_y = regs.cs_regs.num_thread_z = 1;
	ShaderMapUserData(regs.cs_regs.data_addr, {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(code)});
	auto held = Access::HoldCompilationSlot(cache);
	Require(static_cast<bool>(held), "could not reserve the translation slot");
	ShaderComputeInputInfo input {};
	ProgramResolution ahead;
	Require(cache.GetComputeProgramAhead(regs, input, ahead) == nullptr && ahead.reads.Refusal() == AheadRefusal::Compiling,
	        "the program was not queued for translation");
	StallSnapshot::CompileWait translation;
	auto waiter = std::async(std::launch::async, [&] {
		t_translation = &translation;
		const auto* module = cache.GetComputeProgram(regs, input);
		t_translation = nullptr;
		return module;
	});
	const bool ready = waiter.wait_for(2s) == std::future_status::ready;
	held.Reset();
	Check(ready, "foreground translation waited for an unstarted worker");
	const auto* module = waiter.get();
	Require(module != nullptr, "foreground translation returned no module");
	Check(translation.count == 1 && translation.hash == ShaderHashAt(regs.cs_regs.data_addr) &&
	          translation.what != nullptr && std::string_view(translation.what) == "shader-translation" &&
	          !StallSnapshot::Stuck(StallSnapshot::Holder::NotIssued, StallSnapshot::StuckPeriods, translation),
	      "the watchdog did not recognize the foreground translation");
	Check(StallSnapshot::LongestCompileWait().count == 0, "the completed translation remained in the watchdog");
	Check(cache.GetComputeProgram(regs, input) == module, "the translated module was not reused");
}

void GraphicsWaitWokenAtTheEnd(PipelineCache& cache) {
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9a0001u, 0, 0, 0x9a0002u};
	Access::MarkGraphicsPending(cache, key);
	const auto timed_from = std::chrono::steady_clock::now();
	Check(!Access::WaitGraphics(cache, key, timed_from + 50ms), "a timed graphics wait reported a pipeline it never got");
	Check(std::chrono::steady_clock::now() - timed_from >= 45ms, "a timed graphics wait returned before its deadline");
	auto waiter = WaitGraphics(cache, key);
	Check(waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the graphics wait returned while its pipeline was still pending");
	Access::FinishGraphics(cache, key);
	Require(waiter.wait_for(Woken) == std::future_status::ready,
	        "the graphics wait did not wake when its pipeline left the pending set");
	const auto wait = waiter.get();
	Check(wait.finished, "the graphics wait did not report its pipeline as finished");
	Check(wait.cpu_ms < MaxCpuMs, "the graphics wait used " + std::to_string(wait.cpu_ms) + " ms of CPU: it spins");
	const auto ready_from = std::chrono::steady_clock::now();
	Check(Access::WaitGraphics(cache, key, ready_from + Woken) && std::chrono::steady_clock::now() - ready_from < 1s,
	      "a timed graphics wait on a finished pipeline slept");
}

void BackgroundFallbackNeverWaited(PipelineCache& cache) {
	const auto cancelled = Access::WaitForFallback(cache, 0xfa11b0001u, false, false);
	Check(!cancelled.waited && !cancelled.in_flight, "the queued fallback of a program without module was not cancelled");
	Check(!cancelled.pending && !cancelled.known,
	      "a cancelled fallback was still recorded as queued, so it would never be queued again");
	auto running = std::async(std::launch::async, [&] { return Access::WaitForFallback(cache, 0xfa11b0002u, true, true); });
	Require(running.wait_for(Woken) == std::future_status::ready,
	        "a dispatch of a program with a module waited for its fallback compiled in the background");
	const auto served = running.get();
	Check(!served.waited && served.in_flight && served.pending && served.known,
	      "a dispatch served by its natural variant cancelled or waited for the background fallback");
	const auto queued = Access::WaitForFallback(cache, 0xfa11b0003u, false, true);
	Check(!queued.waited && queued.in_flight && queued.pending,
	      "a dispatch served by its natural variant cancelled the queued fallback");
}

void StopWakesEveryWait(PipelineCache& cache, GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const Module        module(graphics, code, 0xa5c0002u);
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9b0001u, 0, 0, 0x9b0002u};
	Access::MarkGraphicsPending(cache, key);
	auto held = Access::HoldCompilationSlot(cache);
	std::stop_source optimization_stop;
	auto optimizer = std::async(std::launch::async, [&] {
		return Access::WaitForOptimization(cache, optimization_stop.get_token());
	});
	Check(optimizer.wait_for(Asleep) == std::future_status::timeout, "the optimizer bypassed the occupied compilation slot");
	optimization_stop.request_stop();
	Require(optimizer.wait_for(Woken) == std::future_status::ready, "the stopped optimizer did not wake");
	Check(!optimizer.get(), "the stopped optimizer acquired a ticket");
	Access::QueueComputeAhead(cache, module.module);
	auto graphics_waiter = WaitGraphics(cache, key);
	auto compute_waiter  = WaitCompute(cache, module);
	Check(graphics_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the graphics wait returned before the stop");
	Check(compute_waiter.wait_for(0ms) == std::future_status::timeout, "the compute wait returned before the stop");
	Access::StopAsync(cache);
	Require(graphics_waiter.wait_for(Woken) == std::future_status::ready, "the stop did not wake the graphics wait");
	Require(compute_waiter.wait_for(Woken) == std::future_status::ready, "the stop did not wake the compute wait");
	Check(graphics_waiter.get().finished, "the graphics wait woken by the stop reported a timeout");
	const auto compute = compute_waiter.get();
	Check(compute.pipeline != nullptr && compute.pipeline->pipeline,
	      "the compute wait woken by the stop did not create its pipeline");
	Check(compute.cpu_ms < MaxCpuMs + 200.0,
	      "the compute wait woken by the stop used " + std::to_string(compute.cpu_ms) + " ms of CPU");
}

void CancelForegroundCompile(PipelineCache& cache, const Module& module) {
	std::unique_lock lock(g_gate.mutex);
	g_gate.open = false;
	const auto entered = g_gate.entered;
	auto waiter = WaitCompute(cache, module);
	Require(g_gate.changed.wait_for(lock, Woken, [&] { return g_gate.entered > entered; }),
	        "the foreground compile did not enter the driver");
	lock.unlock();
	cache.CancelCompileWaits();
	Require(waiter.wait_for(Woken) == std::future_status::ready, "shutdown waited for the driver compile");
	Check(waiter.get().pipeline == nullptr, "the cancelled dispatch received a pipeline");
	SetGate(true);
}

struct GraphicsModules {
	GraphicContext&                    graphics;
	ShaderModule                       vertex;
	ShaderModule                       pixel;
	std::array<const ShaderModule*, 4> stages {&vertex, nullptr, nullptr, &pixel};
	GraphicsPipelineKey                key {};

	explicit GraphicsModules(GraphicContext& context): graphics(context) {
		const auto vs = Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %position
               OpDecorate %position BuiltIn Position
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
         %v4 = OpTypeVector %float 4
        %out = OpTypePointer Output %v4
   %position = OpVariable %out Output
       %zero = OpConstant %float 0
        %one = OpConstant %float 1
     %origin = OpConstantComposite %v4 %zero %zero %zero %one
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpStore %position %origin
               OpReturn
               OpFunctionEnd
)", "the vertex shader");
		const auto ps = Assemble(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %color
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %color Location 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
         %v4 = OpTypeVector %float 4
        %out = OpTypePointer Output %v4
      %color = OpVariable %out Output
        %one = OpConstant %float 1
      %white = OpConstantComposite %v4 %one %one %one %one
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpStore %color %white
               OpReturn
               OpFunctionEnd
)", "the pixel shader");
		Create(vertex, vs, ShaderType::Vertex, 0x7665727400000001ull);
		Create(pixel, ps, ShaderType::Pixel, 0x7069786500000001ull);
		key.stage_ids                        = {0x9d0001u, 0, 0, 0x9d0002u};
		key.rendering.color_count            = 1u;
		key.rendering.color_formats[0]       = vk::Format::eR8G8B8A8Unorm;
		key.rendering.depth_format           = vk::Format::eUndefined;
		key.rendering.stencil_format         = vk::Format::eUndefined;
		key.static_params.samples            = 1u;
		key.static_params.polygon_mode       = vk::PolygonMode::eFill;
		key.static_params.depth_clip_enable  = true;
		key.static_params.color_mask[0]      = 0x0fu;
		key.static_params.color_srcblend[0]  = static_cast<uint32_t>(Prospero::BlendFactor::kOne);
		key.static_params.color_destblend[0] = static_cast<uint32_t>(Prospero::BlendFactor::kZero);
		key.static_params.color_comb_fcn[0]  = static_cast<uint32_t>(Prospero::BlendOp::kAdd);
	}
	~GraphicsModules() {
		graphics.device.destroyShaderModule(vertex.module, nullptr);
		graphics.device.destroyShaderModule(pixel.module, nullptr);
	}
	GraphicsModules(const GraphicsModules&)            = delete;
	GraphicsModules& operator=(const GraphicsModules&) = delete;

	void Destroy(PipelineCache::Pipeline& pipeline) const {
		if (pipeline.pipeline) graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
		if (pipeline.pipeline_layout) graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
		if (pipeline.descriptor_set_layout) graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		if (pipeline.fragment_set_layout) graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
		pipeline = {};
	}

private:
	void Create(ShaderModule& module, const std::vector<uint32_t>& code, ShaderType stage, uint64_t hash) {
		module.info.stage       = stage;
		module.info.shader_hash = hash;
		module.spirv_words      = static_cast<uint32_t>(code.size());
		module.id               = hash;
		const vk::ShaderModuleCreateInfo info {.codeSize = code.size() * sizeof(uint32_t), .pCode = code.data()};
		Require(graphics.device.createShaderModule(&info, nullptr, &module.module) == vk::Result::eSuccess,
		        "could not create a graphics shader module");
	}
};

struct NoImageHeap final: ShaderRecompiler::IR::ImageHeapSource {
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest&, ShaderRecompiler::IR::ImageHeapView&) override {
		return false;
	}
};

struct Device {
	GraphicContext graphics;

	~Device() {
		if (graphics.image_heap_layout) graphics.device.destroyDescriptorSetLayout(graphics.image_heap_layout, nullptr);
		if (graphics.device) graphics.device.destroy(nullptr);
		if (graphics.instance) graphics.instance.destroy(nullptr);
	}
};

void CancelWakesWorkerWaits(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	NoImageHeap   heap;
	const Module  ahead(graphics, code, 0xa5c0004u);
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	Require(Access::AsyncWorkersRunning(cache), "the pipeline cache started no async workers");
	OpenGates opened;
	{
		std::lock_guard lock(g_gate.mutex);
		g_gate.creators.clear();
	}
	const auto creations = ComputeEntered();
	SetGate(false);
	Access::QueueComputeAhead(cache, ahead.module);
	Require(WaitComputeEntered(creations), "the async worker did not start the queued compute pipeline");
	GraphicsPipelineKey key {};
	key.stage_ids = {0x9c0001u, 0, 0, 0x9c0002u};
	Access::MarkGraphicsPending(cache, key);
	auto compute_waiter  = WaitCompute(cache, ahead);
	auto graphics_waiter = WaitGraphics(cache, key);
	Check(compute_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the compute wait returned while the worker was still creating the pipeline");
	Check(graphics_waiter.wait_for(0ms) == std::future_status::timeout,
	      "the graphics wait returned while its pipeline was still pending");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool compute_woken  = compute_waiter.wait_for(2s) == std::future_status::ready;
	const bool graphics_woken = graphics_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(compute_woken, "the cancellation did not wake the compute wait while the worker was in the driver");
	Check(graphics_woken, "the cancellation did not wake the graphics wait");
	if (!compute_woken || !graphics_woken) {
		SetGate(true);
		return;
	}
	const auto compute = compute_waiter.get();
	Check(compute.pipeline == nullptr, "the cancelled compute wait received a pipeline");
	Check(!Created(compute.thread), "the cancelled compute wait started a compile of its own");
	(void)graphics_waiter.get();
	std::printf("%s: cancellation woke the compute and graphics waits on the worker in %.1f ms\n", Name, woken_ms);
}

void CancelWakesTranslationWait(GraphicContext& graphics) {
	static constexpr uint32_t program[] = {0xbf800000u, 0xbf810000u};
	NoImageHeap   heap;
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	OpenGates     opened;
	HW::ComputeShaderInfo regs {};
	regs.cs_regs.data_addr = reinterpret_cast<uintptr_t>(program);
	regs.cs_regs.wave_size = 32;
	regs.cs_regs.num_thread_x = regs.cs_regs.num_thread_y = regs.cs_regs.num_thread_z = 1;
	ShaderMapUserData(regs.cs_regs.data_addr, {.type = Prospero::ShaderBinaryType::kCs, .code_size_bytes = sizeof(program)});
	const auto translations = g_module_gate.Entered();
	g_module_gate.Set(false);
	ShaderComputeInputInfo queued {};
	ProgramResolution      resolution;
	Require(cache.GetComputeProgramAhead(regs, queued, resolution) == nullptr &&
	            resolution.reads.Refusal() == AheadRefusal::Compiling,
	        "the program was not queued for translation");
	Require(g_module_gate.WaitEntered(translations), "the worker did not reach the end of the translation");
	auto program_waiter = std::async(std::launch::async, [&] {
		t_module_pass = true;
		ShaderComputeInputInfo input {};
		return cache.GetComputeProgram(regs, input);
	});
	Check(program_waiter.wait_for(Asleep) == std::future_status::timeout,
	      "the program wait returned while the worker was still translating");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool woken    = program_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(woken, "the cancellation did not wake the wait for a translation in progress");
	if (!woken) {
		g_module_gate.Set(true);
		return;
	}
	Check(program_waiter.get() == nullptr, "the cancelled program wait received a module");
	std::printf("%s: cancellation woke the wait for a worker translation in %.1f ms\n", Name, woken_ms);
}

struct WholePipelines {
	GraphicContext& graphics;
	bool            libraries;

	explicit WholePipelines(GraphicContext& context)
	    : graphics(context), libraries(std::exchange(context.pipeline_library_enabled, false)) {}
	~WholePipelines() { graphics.pipeline_library_enabled = libraries; }
	WholePipelines(const WholePipelines&)            = delete;
	WholePipelines& operator=(const WholePipelines&) = delete;
};

void SyncCompilesRunTogether(GraphicContext& graphics, const std::vector<uint32_t>& code) {
	const WholePipelines  whole(graphics);
	NoImageHeap           heap;
	const Module          compute(graphics, code, 0xa5c0005u);
	const GraphicsModules draw(graphics);
	PipelineCache         cache(graphics, &heap, {}, true, 1, 1);
	OpenGates             opened;
	{
		PipelineCache::Pipeline pipeline;
		pipeline.native_bindings = true;
		Require(Access::CompileGraphics(cache, pipeline, draw.key, draw.stages) && pipeline.pipeline,
		        "the synchronous graphics compile produced no pipeline");
		draw.Destroy(pipeline);
	}
	const auto graphics_from = g_graphics_gate.Entered();
	const auto compute_from  = ComputeEntered();
	g_graphics_gate.Set(false);
	SetGate(false);
	auto graphics_waiter = std::async(std::launch::async, [&] {
		PipelineCache::Pipeline pipeline;
		pipeline.native_bindings = true;
		const bool compiled      = Access::CompileGraphics(cache, pipeline, draw.key, draw.stages);
		return std::pair {compiled, std::move(pipeline)};
	});
	Require(g_graphics_gate.WaitEntered(graphics_from), "the synchronous graphics compile did not reach the driver");
	auto compute_waiter = WaitCompute(cache, compute);
	Check(WaitComputeEntered(compute_from),
	      "a synchronous compute compile waited for the synchronous graphics compile in the driver");
	const auto cancelled = std::chrono::steady_clock::now();
	cache.CancelCompileWaits();
	const bool graphics_woken = graphics_waiter.wait_for(2s) == std::future_status::ready;
	const bool compute_woken  = compute_waiter.wait_for(2s) == std::future_status::ready;
	const auto woken_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
	Check(graphics_woken, "the cancellation did not wake the synchronous graphics compile");
	Check(compute_woken, "the cancellation did not wake the synchronous compute compile");
	if (!graphics_woken || !compute_woken) {
		SetGate(true);
		g_graphics_gate.Set(true);
		return;
	}
	auto [compiled, pipeline] = graphics_waiter.get();
	Check(!compiled && !pipeline.pipeline, "the cancelled graphics compile returned a pipeline");
	Check(compute_waiter.get().pipeline == nullptr, "the cancelled compute compile returned a pipeline");
	std::printf("%s: graphics and compute compiled together; cancellation woke both in %.1f ms\n", Name, woken_ms);
}

void StartupJobsYieldToTheTitle(GraphicContext& graphics, const std::vector<uint32_t>& code, uint32_t later) {
	constexpr uint32_t    Workers = 4;
	const WholePipelines  whole(graphics);
	NoImageHeap           heap;
	const Module          wanted(graphics, code, 0xa5c0010u);
	const Module          first(graphics, code, 0xa5c0011u);
	const Module          second(graphics, code, 0xa5c0012u);
	const Module          queued(graphics, code, 0xa5c0013u);
	const GraphicsModules draw(graphics);
	std::vector<std::unique_ptr<Module>> behind;
	for (uint32_t i = 0; i < later; ++i) behind.push_back(std::make_unique<Module>(graphics, code, 0xa5c1000u + i));
	const auto handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	struct Restore {
		PFN_vkCreateComputePipelines  compute  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
		PFN_vkCreateGraphicsPipelines graphics = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		Restore(const Restore&)            = delete;
		Restore& operator=(const Restore&) = delete;
		Restore() {
			g_startup_gate.Reset();
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines  = StartupGatedCreateComputePipelines;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
		}
		~Restore() {
			g_startup_gate.SetGraphics(true);
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines  = compute;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = graphics;
		}
	};
	const Restore restore;
	PipelineCache cache(graphics, &heap, {}, true, Workers, Workers);
	std::stop_source give_up;
	auto holding = std::async(std::launch::async, [&] {
		return Access::HoldBackgroundSlots(cache, ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs,
		                                   give_up.get_token());
	});
	if (holding.wait_for(Woken) != std::future_status::ready) give_up.request_stop();
	auto held = holding.get();
	Require(held != nullptr, "the test could not hold the background driver slots");

	Access::QueueStartupCompute(cache, wanted.module);
	Access::QueueStartupGraphics(cache, draw.key, draw.stages);
	Access::QueueStartupCompute(cache, first.module);
	Access::QueueStartupCompute(cache, second.module);
	Access::QueueStartupCompute(cache, queued.module);
	for (const auto& module: behind) Access::QueueStartupCompute(cache, module->module);
	const auto count = 5 + later;
	Access::StartStartupJobs(cache);
	Check(Access::Backlog(cache).background, "the startup jobs did not run as background work while the title starts at once");
	const auto claimed_until = std::chrono::steady_clock::now() + Woken;
	const auto claimed       = [&] {
		return Access::ComputePending(cache, wanted.module.id) && Access::GraphicsPending(cache, draw.key) &&
		       Access::ComputePending(cache, first.module.id) && Access::ComputePending(cache, second.module.id) &&
		       Access::ComputePending(cache, queued.module.id);
	};
	while (!claimed() && std::chrono::steady_clock::now() < claimed_until) std::this_thread::sleep_for(1ms);
	Require(claimed(), "the startup workers did not take the first five jobs");
	std::this_thread::sleep_for(Asleep);
	Check(!g_startup_gate.Created(handle(wanted)) && !g_startup_gate.Created(handle(first)) &&
	          !g_startup_gate.Created(handle(second)) && g_startup_gate.GraphicsCreated() == 0,
	      "a startup job entered the driver beside the background driver compilations before the title was released");

	uint32_t   done = 0, total = 0;
	bool       paused   = false;
	const auto released = std::chrono::steady_clock::now();
	Check(cache.WaitForStartupManifest(250ms, done, total, paused), "the title waited for the startup jobs");
	const auto release_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - released).count();
	Check(release_ms < 100.0, "the title waited " + std::to_string(release_ms) + " ms for the startup jobs");
	Check(total == count && done == 0, "the startup jobs were not all pending when the title started");

	const auto asked        = std::chrono::steady_clock::now();
	auto       queued_wait  = WaitCompute(cache, queued);
	const bool queued_ready = queued_wait.wait_for(Woken) == std::future_status::ready;
	const auto queued_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(queued_ready, "a dispatch waited for the startup jobs ahead of its pipeline");
	if (!queued_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(queued_wait.get().pipeline != nullptr, "the dispatch received no pipeline for its queued job");
	Check(Access::Backlog(cache).startup_promoted == 1,
	      "the startup job waiting for a compile place was not compiled ahead of the others for the dispatch");

	const auto promoted       = std::chrono::steady_clock::now();
	auto       wanted_wait    = WaitCompute(cache, wanted);
	const bool wanted_ready   = wanted_wait.wait_for(Woken) == std::future_status::ready;
	const auto wanted_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - promoted).count();
	Check(wanted_ready, "a dispatch waited behind unrelated startup jobs for the pipeline its startup job was creating");
	if (!wanted_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(wanted_wait.get().pipeline != nullptr, "the dispatch received no pipeline for the promoted job");
	Check(g_startup_gate.Created(handle(wanted)) && Access::Backlog(cache).startup_promoted == 2,
	      "the startup worker did not compile the pipeline the dispatch needed ahead of the other startup jobs");

	g_startup_gate.SetGraphics(false);
	const auto drawn      = std::chrono::steady_clock::now();
	auto       draw_wait  = WaitGraphics(cache, draw.key);
	Check(Access::WantGraphics(cache, draw.key), "the startup worker did not hold the graphics pipeline the draw needs");
	Check(g_startup_gate.WaitGraphicsEntered(1), "the promoted graphics pipeline did not reach the driver");
	g_startup_gate.SetGraphics(true);
	const bool draw_ready = draw_wait.wait_for(Woken) == std::future_status::ready;
	const auto draw_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - drawn).count();
	Check(draw_ready, "a draw waited behind unrelated startup jobs for its startup graphics pipeline");
	if (!draw_ready) {
		Access::StopAsync(cache);
		return;
	}
	Check(draw_wait.get().finished, "the draw wait reported no pipeline");
	Check(Access::GraphicsReady(cache, draw.key), "the promoted graphics pipeline is not ready for the draw");
	Check(Access::Backlog(cache).startup_promoted == 3, "the graphics startup job was not promoted");

	Check(Access::ComputePending(cache, first.module.id) && Access::ComputePending(cache, second.module.id) &&
	          !g_startup_gate.Created(handle(first)) && !g_startup_gate.Created(handle(second)),
	      "the unrelated startup jobs did not keep waiting while the title's pipelines were served");
	Check(Access::StartupJobs(cache).first < count, "the startup jobs finished before the title's pipelines were served");

	held.reset();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != count) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == count,
	      "the startup jobs did not all finish in the background (" + std::to_string(progress.first) + " of " +
	          std::to_string(count) + " done)");
	Check(g_startup_gate.Created(handle(first)) && g_startup_gate.Created(handle(second)),
	      "the unrelated startup pipelines were not created in the background");
	std::printf("%s: the title started after %.1f ms with %u of %u startup jobs done; a pipeline waiting for a compile "
	            "place came in %.1f ms, "
	            "a promoted compute pipeline in %.1f ms and a promoted graphics pipeline in %.1f ms while the "
	            "background driver slots stayed full\n",
	            Name, release_ms, done, total, queued_ms, wanted_ms, draw_ms);
}

void StartupLoadsPassTheCompiles(GraphicContext& graphics) {
	constexpr uint32_t   Workers = 6;
	constexpr uint32_t   Misses  = 10;
	constexpr uint32_t   Hits    = 400;
	const WholePipelines whole(graphics);
	NoImageHeap          heap;
	std::vector<std::unique_ptr<Module>> misses;
	std::vector<std::unique_ptr<Module>> hits;
	for (uint32_t i = 0; i < Misses; ++i) {
		misses.push_back(std::make_unique<Module>(graphics, SizedComputeShader(1 + i), 0xa5d0000u + i));
	}
	for (uint32_t i = 0; i < Hits; ++i) {
		hits.push_back(std::make_unique<Module>(graphics, SizedComputeShader(1 + Misses + i), 0xa5e0000u + i));
	}
	const auto          handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	const LoadGateScope gate;
	PipelineCache       cache(graphics, &heap, {}, true, Workers, Workers);
	if (!Access::UseDriverCache(cache)) {
		std::printf("%s: skipped the driver cache loads, the device has no pipeline cache lookup\n", Name);
		return;
	}
	for (const auto& module: hits) Access::WarmDriverCache(cache, module->module);
	{
		std::lock_guard lock(g_load_gate.mutex);
		for (const auto& module: misses) g_load_gate.misses.insert(handle(*module));
	}
	for (const auto& module: misses) Access::QueueStartupCompute(cache, module->module);
	for (const auto& module: hits) Access::QueueStartupCompute(cache, module->module);
	const auto count   = Misses + Hits;
	const auto started = std::chrono::steady_clock::now();
	Access::StartStartupJobs(cache);
	uint32_t done = 0, total = 0;
	bool     paused = false;
	Check(cache.WaitForStartupManifest(250ms, done, total, paused) && total == count,
	      "the title waited for the startup jobs");
	const auto loaded = [&] {
		return static_cast<uint32_t>(std::ranges::count_if(hits, [&](const auto& module) {
			return Access::ComputeReady(cache, module->module.id);
		}));
	};
	const auto until = started + Woken;
	auto       ready = loaded();
	while (ready < Hits && std::chrono::steady_clock::now() < until) {
		std::this_thread::sleep_for(1ms);
		ready = loaded();
	}
	const auto load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
	const auto rate    = static_cast<double>(ready) * 1000.0 / load_ms;
	std::printf("%s: %u of %u driver cache loads done in %.1f ms (%.0f pipelines/s) with %u startup compilations "
	            "held in the driver\n",
	            Name, ready, Hits, load_ms, rate, Misses);
	Check(ready == Hits, "the driver cache loads waited behind the startup compilations");
	const auto places = ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs;
	Check(g_load_gate.WaitCompiling(places), "the startup compilations did not take their driver places");
	std::this_thread::sleep_for(Asleep);
	{
		std::lock_guard lock(g_load_gate.mutex);
		Check(g_load_gate.compiling == places && g_load_gate.most_compiling == places,
		      "the startup compilations did not keep to their driver places while the title runs (" +
		          std::to_string(g_load_gate.most_compiling) + " at most)");
	}
	const auto waiting = Access::Backlog(cache);
	Check(waiting.deferred_running == places && waiting.deferred_waiting == Misses - places,
	      "the compilations beyond their places did not wait in the compile queue");
	const Module* target = nullptr;
	{
		std::lock_guard lock(g_load_gate.mutex);
		for (const auto& module: misses) {
			if (!g_load_gate.entered.contains(handle(*module))) target = module.get();
		}
	}
	Require(target != nullptr, "every startup compilation entered the driver");
	g_load_gate.Pass(handle(*target));
	const auto asked     = std::chrono::steady_clock::now();
	auto       wait      = WaitCompute(cache, *target);
	const bool served    = wait.wait_for(Woken) == std::future_status::ready;
	const auto served_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(served, "a dispatch waited behind unrelated startup compilations for its own");
	if (!served) {
		g_load_gate.Open();
		(void)wait.get();
		Access::StopAsync(cache);
		return;
	}
	Check(wait.get().pipeline != nullptr, "the dispatch received no pipeline for its startup compilation");
	{
		std::lock_guard lock(g_load_gate.mutex);
		Check(g_load_gate.compiled.size() == 1 && g_load_gate.compiled.contains(handle(*target)) &&
		          g_load_gate.most_compiling == places + ManifestAdmission::PromotedDriverJobs,
		      "the promoted compilation did not take the place kept for the title while the others waited");
	}
	Check(Access::Backlog(cache).startup_promoted == 1, "the dispatch's startup compilation was not promoted");
	g_load_gate.Open();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != count) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == count,
	      "the startup jobs did not all finish in the background (" + std::to_string(progress.first) + " of " +
	          std::to_string(count) + " done)");
	const auto finished = Access::Backlog(cache);
	Check(finished.startup_deferred == Misses && finished.deferred_waiting == 0 && finished.deferred_running == 0,
	      "the compile queue did not count and finish every startup compilation");
	std::printf("%s: the promoted compilation came in %.1f ms beside %u held ones; %u of %u startup jobs done\n", Name,
	            served_ms, places, progress.first, count);
}

void FirstUseSkipsTheQueue(GraphicContext& graphics) {
	constexpr uint32_t   Workers = 2;
	const WholePipelines whole(graphics);
	NoImageHeap          heap;
	const Module         first(graphics, SizedComputeShader(600), 0xa5f0001u);
	const Module         second(graphics, SizedComputeShader(601), 0xa5f0002u);
	const Module         needed(graphics, SizedComputeShader(602), 0xa5f0003u);
	const Module         later(graphics, SizedComputeShader(603), 0xa5f0004u);
	const auto           handle = [](const Module& module) { return static_cast<VkShaderModule>(module.module.module); };
	const LoadGateScope  gate;
	PipelineCache        cache(graphics, &heap, {}, true, Workers, Workers);
	if (!Access::UseDriverCache(cache)) {
		std::printf("%s: skipped the first use from the driver cache, the device has no pipeline cache lookup\n", Name);
		return;
	}
	for (const auto* module: {&first, &second, &needed, &later}) Access::WarmDriverCache(cache, module->module);
	{
		std::lock_guard lock(g_load_gate.mutex);
		g_load_gate.held_lookups = {handle(first), handle(second)};
	}
	for (const auto* module: {&first, &second, &needed, &later}) Access::QueueStartupCompute(cache, module->module);
	Access::StartStartupJobs(cache);
	Require(g_load_gate.WaitEntered(handle(first)) && g_load_gate.WaitEntered(handle(second)),
	        "the startup workers did not start their driver cache loads");
	const auto asked = std::chrono::steady_clock::now();
	const bool ready = Access::ReadyAtFirstUse(cache, needed.module);
	const auto ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
	Check(ready, "a dispatch did not get its startup pipeline from the driver cache while every worker was busy");
	Check(!Access::ComputeReady(cache, first.module.id) && !Access::ComputeReady(cache, second.module.id) &&
	          !Access::ComputeReady(cache, later.module.id),
	      "the unrelated startup jobs finished before the dispatch was served");
	auto       wait   = WaitCompute(cache, needed);
	const bool served = wait.wait_for(Woken) == std::future_status::ready;
	Check(served && wait.get().pipeline != nullptr, "the dispatch did not take the pipeline loaded at its first use");
	Check(Access::Backlog(cache).startup_first_use == 1, "the first use from the driver cache was not counted");
	g_load_gate.Open();
	const auto finish_until = std::chrono::steady_clock::now() + Woken;
	auto       progress     = Access::StartupJobs(cache);
	while ((progress.second != 0 || progress.first != 4) && std::chrono::steady_clock::now() < finish_until) {
		std::this_thread::sleep_for(1ms);
		progress = Access::StartupJobs(cache);
	}
	Check(progress.second == 0 && progress.first == 4, "the startup jobs did not all finish after the first use");
	Check(Access::ComputeReady(cache, later.module.id), "the startup job behind the busy workers was not loaded");
	std::printf("%s: a startup pipeline needed while both workers were busy came from the driver cache in %.1f ms\n", Name,
	            ready_ms);
}

void SaveDriverCache(PipelineCache& cache, GraphicContext& graphics) {
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = std::filesystem::temp_directory_path() / ("kyty_driver_cache_" + std::to_string(stamp));
	Require(std::filesystem::create_directory(root), "could not create the checkpoint fixture directory");
	const auto path = root / "driver.bin";
	const auto handle = Access::CheckpointTo(cache, path);
	Require(static_cast<bool>(handle), "could not initialize the driver cache");
	size_t size = 0;
	Require(graphics.device.getPipelineCacheData(handle, &size, nullptr) == vk::Result::eSuccess && size != 0,
	        "the driver returned no cache data");
	std::vector<uint8_t> expected(size);
	Require(graphics.device.getPipelineCacheData(handle, &size, expected.data()) == vk::Result::eSuccess,
	        "the driver could not read its cache");
	expected.resize(size);
	cache.Save();
	std::ifstream saved(path, std::ios::binary);
	std::string signature;
	std::getline(saved, signature);
	uint64_t hash = 0;
	saved.read(reinterpret_cast<char*>(&hash), sizeof(hash));
	std::vector<uint8_t> payload(size);
	saved.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(size));
	Check(signature.starts_with("KytyPC2:") && saved && payload == expected && hash == XXH3_64bits(payload.data(), size) &&
	      saved.peek() == std::ifstream::traits_type::eof(),
	      "the checkpoint must contain the complete driver payload after its signature and hash");
	saved.close();
	std::filesystem::remove_all(root);
}

void RebuildGraphicsApplicationCache(GraphicContext& graphics) {
	if (!graphics.pipeline_cache_lookup_enabled) return;
	const WholePipelines  whole(graphics);
	const GraphicsModules draw(graphics);
	auto                  key = draw.key;
	key.static_params.topology = vk::PrimitiveTopology::eTriangleList;
	NoImageHeap           heap;
	struct Restore {
		GraphicContext& graphics;
		const bool rebuild = graphics.precache_rebuild_vulkan;
		const PFN_vkCreateGraphicsPipelines create = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		~Restore() {
			graphics.precache_rebuild_vulkan = rebuild;
			VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create;
		}
	} restore {graphics};
	g_startup_gate.Reset();
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
	graphics.precache_rebuild_vulkan = true;
	PipelineCache cache(graphics, &heap, {}, true, 1, 1);
	Require(Access::UseDriverCache(cache), "could not initialize the graphics application cache");
	Access::QueueStartupGraphics(cache, key, draw.stages);
	Access::StartStartupJobs(cache);
	const auto deadline = std::chrono::steady_clock::now() + Woken;
	while (!Access::GraphicsReady(cache, key) && std::chrono::steady_clock::now() < deadline)
		std::this_thread::sleep_for(1ms);
	const bool ready = Access::GraphicsReady(cache, key);
	Access::CloseManifest(cache);
	Check(ready, "the graphics rebuild did not prepare its application-cache pipeline");
	{
		std::lock_guard lock(g_startup_gate.mutex);
		Check(g_startup_gate.graphics_created == 1 && g_startup_gate.graphics_lookups == 0 &&
		          g_startup_gate.graphics_cache != VK_NULL_HANDLE,
		      "the graphics rebuild did not issue exactly one direct application-cache create");
	}
	graphics.precache_rebuild_vulkan = false;
	PipelineCache::Pipeline pipeline;
	Check(Access::FindGraphics(cache, pipeline, key, draw.stages),
	      "the rebuilt graphics pipeline did not pass a protected warm lookup");
	draw.Destroy(pipeline);
	std::lock_guard lock(g_startup_gate.mutex);
	Check(g_startup_gate.graphics_created == 2 && g_startup_gate.graphics_lookups == 1,
	      "the warm graphics replay did not issue exactly one protected lookup");
}

void CacheOnlyGraphicsLinksSkipAdmission(GraphicContext& graphics) {
	if (!graphics.pipeline_library_enabled || !graphics.pipeline_cache_lookup_enabled) return;
	const GraphicsModules draw(graphics);
	auto key = draw.key;
	key.static_params.topology = vk::PrimitiveTopology::eTriangleList;
	NoImageHeap heap;
	struct Restore {
		const PFN_vkCreateGraphicsPipelines create = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
		~Restore() { VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = create; }
	} restore;
	for (const auto probe: {StartupGate::GraphicsProbe::LibraryHit, StartupGate::GraphicsProbe::LibraryMiss}) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = restore.create;
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		Require(Access::UseDriverCache(cache), "could not initialize the graphics application cache");
		Require(Access::WarmGraphicsShaderLibraries(cache, key, draw.stages),
		        "could not prepare the test's graphics shader libraries");
		g_startup_gate.Reset();
		{
			std::lock_guard lock(g_startup_gate.mutex);
			g_startup_gate.graphics_probe = probe;
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = StartupGatedCreateGraphicsPipelines;
		auto held = Access::HoldCompilationSlot(cache);
		Require(static_cast<bool>(held), "could not reserve the compilation slot");
		Access::QueueAwaitedGraphics(cache, key, draw.stages);
		const bool hit = probe == StartupGate::GraphicsProbe::LibraryHit;
		const bool seen = g_startup_gate.WaitGraphicsEntered(2);
		const auto deadline = std::chrono::steady_clock::now() + (hit ? Woken : Asleep);
		const bool finished = seen && Access::WaitGraphics(cache, key, deadline);
		{
			std::lock_guard lock(g_startup_gate.mutex);
			Check(g_startup_gate.graphics_link_lookups == uint32_t {hit} &&
			          g_startup_gate.graphics_lookups == (hit ? 4u : 2u) &&
			          g_startup_gate.graphics_created == g_startup_gate.graphics_lookups,
			      "probing warm graphics libraries must not compile a pipeline");
		}
		held.Reset();
		Check(seen && finished == hit, "only the protected graphics link hit should bypass compilation admission");
		Check(Access::WaitGraphics(cache, key, std::chrono::steady_clock::now() + Woken) &&
		          Access::GraphicsReady(cache, key), "the graphics worker did not publish the linked pipeline");
	}
}

int Run(GraphicContext& graphics) {
	Require(Config::AsyncPipelinesEnabled(), "the test needs KYTY_ASYNC_PIPELINES on");
	const auto code = EmptyComputeShader();
	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics.device);
	g_create_shader_module = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule = ObserveShaderModule;
	g_gate.real = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = GatedCreateComputePipelines;
	g_create_graphics_pipelines = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = GatedCreateGraphicsPipelines;
	{
		NoImageHeap   heap;
		const Module foreground(graphics, code, 0xa5c0003u);
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		Require(Access::AsyncWorkersRunning(cache), "the pipeline cache started no async workers");
		TranslateBeforeWorkerAdmission(cache);
		ComputeWaitWokenByWorker(cache, graphics, code);
		GraphicsWaitWokenAtTheEnd(cache);
		BackgroundFallbackNeverWaited(cache);
		StopWakesEveryWait(cache, graphics, code);
		SaveDriverCache(cache, graphics);
		CancelForegroundCompile(cache, foreground);
	}
	CancelWakesWorkerWaits(graphics, code);
	CancelWakesTranslationWait(graphics);
	SyncCompilesRunTogether(graphics, code);
	StartupJobsYieldToTheTitle(graphics, code, 0);
	StartupJobsYieldToTheTitle(graphics, code, 64);
	StartupLoadsPassTheCompiles(graphics);
	FirstUseSkipsTheQueue(graphics);
	RebuildGraphicsApplicationCache(graphics);
	{
		NoImageHeap   heap;
		PipelineCache cache(graphics, &heap, {}, true, 1, 1);
		PipelineManifest manifest;
		ManifestModule   empty_only {};
		empty_only.stage     = ShaderType::Compute;
		empty_only.code_hash = 0x1111000011110001ull;
		empty_only.specialization.buffers.push_back({.packed_stride = 0u, .zero_stride_oob = true, .scalar_empty = true});
		ManifestModule baked_direct {};
		baked_direct.stage     = ShaderType::Compute;
		baked_direct.code_hash = 0x1111000011110002ull;
		baked_direct.specialization.buffers.push_back(
		    {.packed_stride = 16u | ShaderRecompiler::IR::StructuredBufferBounds});
		manifest.modules.push_back(empty_only);
		manifest.modules.push_back(baked_direct);
		std::array<PipelineManifest*, 1> manifests {&manifest};
		Access::ApplyDecideRuntimeStrides(cache, manifests);
		Check(Access::ContainsRuntimeStride(cache, empty_only.ProgramHash()),
		      "empty-only compute manifest keeps runtime stride enabled");
		Check(!Access::ContainsRuntimeStride(cache, baked_direct.ProgramHash()),
		      "baked direct compute manifest disables runtime stride");
	}
	CacheOnlyGraphicsLinksSkipAdmission(graphics);
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines = g_create_graphics_pipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = g_gate.real;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule = g_create_shader_module;
	const auto make_fallback_shape = [] {
		ShaderRecompiler::IR::ResourceSpecialization spec;
		spec.samplers.push_back({});
		spec.buffers.push_back({
		    .packed_stride = ShaderRecompiler::IR::RuntimeStrideKey(0u) | ShaderRecompiler::IR::RuntimeBufferFormat,
		});
		spec.buffers.push_back({.packed_stride = 16u | ShaderRecompiler::IR::RuntimeBufferStride});
		spec.buffers.push_back({.packed_stride = 32u});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .indirect_root           = 0u,
		    .indirect_mapping_offset = ShaderRecompiler::IR::RuntimeImageBank,
		});
		spec.images.push_back({
		    .numeric_class        = Prospero::TextureNumericClass::Float,
		    .dimension            = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .table                = 0u,
		    .table_capacity       = ShaderRecompiler::IR::RuntimeTableCapacity,
		    .table_mapping_offset = ShaderRecompiler::IR::RuntimeTableMapping,
		    .table_entry_mask     = 0x7ffffffu,
		    .skip_degamma         = true,
		});
		spec.images.push_back({
		    .numeric_class        = Prospero::TextureNumericClass::Float,
		    .dimension            = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray,
		    .table                = 1u,
		    .table_capacity       = ShaderRecompiler::IR::RuntimeTableCapacity,
		    .table_mapping_offset = ShaderRecompiler::IR::RuntimeTableMapping,
		    .table_entry_mask     = 0x7ffffffu,
		    .cube                 = true,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim1D,
		    .indirect_root           = 3u,
		    .indirect_mapping_offset = 100u,
		    .heap                    = true,
		});
		spec.images.push_back({
		    .numeric_class = Prospero::TextureNumericClass::Float,
		    .dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim1D,
		    .indirect_root           = 3u,
		    .indirect_mapping_offset = 100u,
		    .heap                    = true,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Uint,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .indirect_root           = 0u,
		    .indirect_mapping_offset = ShaderRecompiler::IR::RuntimeImageBank,
		});
		return spec;
	};
	const auto make_covered_candidate = [] {
		ShaderRecompiler::IR::ResourceSpecialization spec;
		spec.samplers.push_back({});
		spec.buffers.push_back({
		    .packed_stride      = 0u,
		    .descriptor_format  = Prospero::BufferFormat::k32UInt,
		    .descriptor_swizzle = DstSel(0u, 1u, 2u, 3u),
		    .zero_stride_oob    = true,
		    .scalar_empty       = true,
		});
		spec.buffers.push_back({.packed_stride = 4u | ShaderRecompiler::IR::ExactBufferBounds});
		spec.buffers.push_back({.packed_stride = 32u});
		spec.images.push_back({
		    .numeric_class = Prospero::TextureNumericClass::Float,
		    .dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .srgb_decode   = Prospero::BufferFormat::k8Srgb,
		    .skip_degamma  = true,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .indirect_root           = 1u,
		    .indirect_mapping_offset = 24u,
		    .heap                    = true,
		});
		spec.images.push_back({
		    .numeric_class        = Prospero::TextureNumericClass::Float,
		    .dimension            = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray,
		    .table                = 1u,
		    .table_capacity       = 32768u,
		    .table_mapping_offset = 64u,
		    .table_entry_mask     = 0x7ffffffu,
		    .cube                 = true,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim1D,
		    .indirect_root           = 3u,
		    .indirect_mapping_offset = 200u,
		    .heap                    = true,
		});
		spec.images.push_back({
		    .numeric_class = Prospero::TextureNumericClass::Float,
		    .dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim2D,
		    .indirect_root           = 1u,
		    .indirect_mapping_offset = 24u,
		    .heap                    = true,
		});
		spec.images.push_back({
		    .numeric_class           = Prospero::TextureNumericClass::Float,
		    .dimension               = ShaderRecompiler::Decoder::ImageDimension::Dim1D,
		    .indirect_root           = 3u,
		    .indirect_mapping_offset = 200u,
		    .heap                    = true,
		});
		return spec;
	};
	{
		const auto fallback  = make_fallback_shape();
		const auto candidate = make_covered_candidate();
		Check(Access::RuntimeTableSpecializationCovers(candidate, fallback),
		      "runtime table fallback covers mixed heap, bounded table, bank arm, shifted heap, and runtime buffers");
		auto bank_arm = candidate;
		bank_arm.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
		bank_arm.images[0].srgb_decode   = Prospero::BufferFormat::kInvalid;
		bank_arm.images[0].skip_degamma  = false;
		Check(Access::RuntimeTableSpecializationCovers(bank_arm, fallback),
		      "runtime table fallback covers alternate image bank arm");

		auto bad_sampler = candidate;
		bad_sampler.samplers[0].indirect_mapping_offset = 4u;
		Check(!Access::RuntimeTableSpecializationCovers(bad_sampler, fallback),
		      "mismatched sampler prevents runtime table coverage");

		auto bad_buffer = candidate;
		bad_buffer.buffers[2].packed_stride = 64u;
		Check(!Access::RuntimeTableSpecializationCovers(bad_buffer, fallback),
		      "mismatched non-runtime buffer prevents runtime table coverage");

		auto bad_swizzle = candidate;
		bad_swizzle.buffers[0].packed_stride = 1u << 14u;
		Check(!Access::RuntimeTableSpecializationCovers(bad_swizzle, fallback),
		      "swizzled buffer prevents runtime buffer format coverage");

		auto bad_scalar_empty = candidate;
		bad_scalar_empty.buffers[1].scalar_empty = true;
		Check(!Access::RuntimeTableSpecializationCovers(bad_scalar_empty, fallback),
		      "scalar empty mismatch prevents runtime stride only coverage");

		auto bad_mask = candidate;
		bad_mask.images[2].table_entry_mask ^= 1u;
		Check(!Access::RuntimeTableSpecializationCovers(bad_mask, fallback),
		      "mismatched table entry mask prevents runtime table coverage");

		auto multi_kind = candidate;
		auto extra_child = candidate.images[5];
		extra_child.numeric_class = Prospero::TextureNumericClass::Uint;
		multi_kind.images.push_back(extra_child);
		Check(!Access::RuntimeTableSpecializationCovers(multi_kind, fallback),
		      "multi-kind heap child prevents runtime table heap conversion");

		auto missing_arm = candidate;
		missing_arm.images[0].numeric_class = Prospero::TextureNumericClass::Sint;
		missing_arm.images[0].srgb_decode   = Prospero::BufferFormat::kInvalid;
		Check(!Access::RuntimeTableSpecializationCovers(missing_arm, fallback),
		      "missing bank arm prevents runtime table coverage");

		auto banked_candidate = candidate;
		banked_candidate.images[0].indirect_root           = 0u;
		banked_candidate.images[0].indirect_mapping_offset = ShaderRecompiler::IR::RuntimeImageBank;
		Check(!Access::RuntimeTableSpecializationCovers(banked_candidate, fallback),
		      "already-banked candidate is not lifted again by runtime table fallback");

		Check(!Access::RuntimeTableSpecializationCovers(fallback, fallback),
		      "runtime table fallback does not treat another runtime table variant as redundant");
	}
	{
		ShaderRecompiler::IR::ResourcePlan plan;
		Module                             covered(graphics, code, 10u);
		Module                             trun(graphics, code, 20u);
		Module                             uncovered(graphics, code, 30u);
		covered.module.plan   = &plan;
		trun.module.plan      = &plan;
		uncovered.module.plan = &plan;
		covered.module.specialization   = make_covered_candidate();
		trun.module.specialization      = make_fallback_shape();
		uncovered.module.specialization = make_covered_candidate();
		uncovered.module.specialization.buffers[2].packed_stride = 64u;
		const std::array<const ShaderModule*, 3> jobs {&covered.module, &trun.module, &uncovered.module};
		const auto kept = Access::PrioritizeRestoredCompute(jobs, true);
		Check(kept == std::vector<uint64_t> {20u, 30u},
		      "restored compute prioritization drops runtime-table covered variant and puts fallback first");
		const auto preserved = Access::PrioritizeRestoredCompute(jobs, false);
		Check(preserved == std::vector<uint64_t> {10u, 20u, 30u},
		      "restored compute prioritization preserves all variants when runtime tables are disabled");
	}
	{
		const auto saved_limit = graphics.runtime_table_limit;
		NoImageHeap heap;
		{
			graphics.runtime_table_limit = 4096u;
			PipelineCache cache(graphics, &heap, {}, false, 1, 1);
			ManifestModule covered {};
			covered.stage          = ShaderType::Compute;
			covered.code_hash      = 0x5501ull;
			covered.specialization = make_covered_candidate();
			ManifestModule trun {};
			trun.stage             = ShaderType::Compute;
			trun.code_hash         = 0x5501ull;
			trun.specialization    = make_fallback_shape();
			ManifestModule uncovered = covered;
			uncovered.specialization.buffers[2].packed_stride = 64u;
			PipelineManifest first;
			first.modules = {covered, trun, uncovered};
			const auto added1 = Access::AddManifestRecords(cache, first);
			Check(added1.first == 2u,
			      "manifest admission skips compute variant covered by later runtime table fallback");
			ManifestModule table_variant = covered;
			table_variant.specialization.images[1].table                = 0u;
			table_variant.specialization.images[1].table_capacity       = 32768u;
			table_variant.specialization.images[1].table_mapping_offset = 16u;
			table_variant.specialization.images[1].table_entry_mask     = 0x7ffffffu;
			table_variant.specialization.images[1].skip_degamma         = true;
			table_variant.specialization.images[1].heap                 = false;
			table_variant.specialization.images[1].indirect_root        = ShaderRecompiler::IR::ImageResource::NoIndirectImage;
			table_variant.specialization.images[1].indirect_mapping_offset = 0u;
			table_variant.specialization.images.erase(table_variant.specialization.images.begin() + 5);
			PipelineManifest second;
			second.modules.push_back(table_variant);
			const auto added2 = Access::AddManifestRecords(cache, second);
			Check(added2.first == 0u,
			      "manifest admission skips later compute variant covered by already-warmed runtime table fallback");
		}
		{
			graphics.runtime_table_limit = 0u;
			PipelineCache cache(graphics, &heap, {}, false, 1, 1);
			ManifestModule covered {};
			covered.stage          = ShaderType::Compute;
			covered.code_hash      = 0x5501ull;
			covered.specialization = make_covered_candidate();
			ManifestModule trun {};
			trun.stage             = ShaderType::Compute;
			trun.code_hash         = 0x5501ull;
			trun.specialization    = make_fallback_shape();
			ManifestModule uncovered = covered;
			uncovered.specialization.buffers[2].packed_stride = 64u;
			PipelineManifest manifest;
			manifest.modules = {covered, trun, uncovered};
			const auto added = Access::AddManifestRecords(cache, manifest);
			Check(added.first == 3u,
			      "manifest admission keeps all compute variants when runtime tables are disabled");
		}
		graphics.runtime_table_limit = saved_limit;
	}
	if (g_failures != 0) return 1;
	std::printf("%s: ok\n", Name);
	return 0;
}

#if defined(__linux__)
constexpr const char* SigtermName = "kyty_shim_async_pipeline_sigterm";
std::future<ComputeWait>* g_sigterm_wait = nullptr;
std::chrono::steady_clock::time_point g_sigterm_sent;

void CheckSigterm() {
	const bool woken = g_sigterm_wait->wait_for(5s) == std::future_status::ready;
	const auto woken_ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_sigterm_sent).count();
	SetGate(true);
	if (!woken) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM did not end the compile wait\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	if (g_sigterm_wait->get().pipeline != nullptr) {
		std::fprintf(stderr, "FAILED: %s: the dispatch cancelled by SIGTERM received a pipeline\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	std::printf("%s: SIGTERM ended the compile wait in %.1f ms\n%s: ok\n", SigtermName, woken_ms, SigtermName);
	std::fflush(stdout);
}

int RunSigterm(GraphicContext& graphics) {
	Require(Config::AsyncPipelinesEnabled(), "the test needs KYTY_ASYNC_PIPELINES on");
	const auto code = EmptyComputeShader();
	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics.device);
	g_gate.real = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines = GatedCreateComputePipelines;
	auto* heap   = new NoImageHeap;
	auto* module = new Module(graphics, code, 0xa5c0006u);
	auto* cache  = new PipelineCache(graphics, heap, {}, true, 1, 1);
	KernelEnableHostTermination_nid_no_patch();
	cache->CancelCompileWaitsOn(LibcShutdownToken_nid_postfix());
	LibcRegisterShutdown_nid_postfix(CheckSigterm);
	const auto entered = ComputeEntered();
	SetGate(false);
	g_sigterm_wait = new std::future<ComputeWait>(WaitCompute(*cache, *module));
	Require(WaitComputeEntered(entered), "the compile did not reach the driver");
	g_sigterm_sent = std::chrono::steady_clock::now();
	Require(kill(getpid(), SIGTERM) == 0, "could not send SIGTERM");
	if (g_sigterm_wait->wait_for(5s) != std::future_status::ready) {
		std::fprintf(stderr, "FAILED: %s: SIGTERM did not end the compile wait\n", SigtermName);
		std::fflush(stderr);
		std::_Exit(1);
	}
	LibcAwaitExit_nid_postfix();
}
#endif

}

extern "C" int RunKytyAsyncPipelineSigtermTest() {
#if defined(__linux__)
	try {
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		auto*       device = new Device;
		std::string error;
		if (!CreateHeadlessVulkan(device->graphics, nullptr, error)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr &&
			                      !error.starts_with("missing required Vulkan device extension ");
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", SigtermName, required ? "FAILED" : "skipped",
			             error.c_str());
			return required ? 1 : 77;
		}
		return RunSigterm(device->graphics);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", SigtermName, error.what());
		return 1;
	}
#else
	std::puts("kyty_shim_async_pipeline_sigterm: skipped, SIGTERM is a Linux signal");
	return 77;
#endif
}

extern "C" int RunKytyAsyncPipelineWaitsTest() {
	try {
		const Common::SoftExitScope soft_exit;
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		Device      device;
		std::string error;
		if (!CreateHeadlessVulkan(device.graphics, nullptr, error)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr &&
			                      !error.starts_with("missing required Vulkan device extension ");
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", Name, required ? "FAILED" : "skipped",
			             error.c_str());
			return required ? 1 : 77;
		}
		return Run(device.graphics);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", Name, error.what());
		return 1;
	}
}
