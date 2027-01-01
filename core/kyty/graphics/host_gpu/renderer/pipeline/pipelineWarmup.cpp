#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLinkedStore.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/host_gpu/renderer/renderDraw.h"

#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fmt/format.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <ranges>
#include <string_view>

namespace Libs::Graphics {

#if defined(ANYPS5_KYTY)
namespace {

size_t WarmUpThreads(size_t jobs) {
	return std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), jobs));
}

bool WarmUpSharedCache(const GraphicContext& graphics) {
	constexpr uint32_t NvidiaVendor = 0x10deu;
	if (const char* value = std::getenv("KYTY_SHADER_CACHE_SHARED"); value != nullptr) {
		return std::string_view(value) == "1";
	}
	return graphics.GetPhysicalDeviceProperties().vendorID != NvidiaVendor;
}

bool WarmUpRelease() {
	const char* value = std::getenv("KYTY_PIPELINE_WARMUP_RELEASE");
	return value == nullptr || std::string_view(value) != "0";
}

}
#endif

void PipelineCache::CollectDeferredWalkers() {
	m_deferred_walkers.clear();
	for (const auto& program: m_program_cache | std::views::values) {
		if (program.resource_plan->srt_deferred == nullptr) continue;
		auto& walker = m_deferred_walkers.emplace_back();
		walker.plan  = program.resource_plan.get();
		walker.hashes.push_back(program.resource_plan->shader_hash);
		for (const auto& module: program.modules) walker.hashes.push_back(module.info.shader_hash);
	}
}

void PipelineCache::WarmSrtWalkers() {
	std::vector<std::pair<uint32_t, const ShaderRecompiler::IR::ResourcePlan*>> ranked;
	for (const auto& walker: m_deferred_walkers) {
		uint32_t rank = NoRank;
		for (const auto hash: walker.hashes) rank = std::min(rank, UseRank(hash));
		if (rank < MappedRank) ranked.emplace_back(rank, walker.plan);
	}
	const auto deferred = m_deferred_walkers.size();
	m_deferred_walkers  = {};
	if (deferred == 0) return;
	std::ranges::stable_sort(ranked, std::ranges::less {}, &decltype(ranked)::value_type::first);
	std::vector<const ShaderRecompiler::IR::ResourcePlan*> plans;
	plans.reserve(ranked.size());
	for (const auto* plan: ranked | std::views::values) plans.push_back(plan);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} SRT walkers wait for their first use, {} of them used in earlier sessions compile ahead\n",
	    deferred, plans.size()));
	m_walker_warmer = std::make_unique<ShaderRecompiler::IR::SrtWalkerWarmer>(
	    std::move(plans), std::max<size_t>(1, Common::ParallelThreads() / 2), [] { PlaceBackgroundCompileThread(true); });
}

void PipelineCache::LogSrtWalkers(std::string_view when) const {
	const auto counts = ShaderRecompiler::IR::ReadSrtWalkerCounts();
	if (counts.queued == 0 && counts.first_use == 0) return;
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: SRT walkers {}: {} of {} compiled ahead{}, {} compiled at their first use ({:.1f} ms)\n", when,
	    counts.ahead, counts.queued,
	    counts.ahead_ns != 0 ? fmt::format(" in {:.1f} s", static_cast<double>(counts.ahead_ns) / 1e9) : std::string(),
	    counts.first_use, static_cast<double>(counts.first_use_ns) / 1e6));
}

void PipelineCache::WarmUp(const std::filesystem::path& path,
                           [[maybe_unused]] bool driver_cache_restored) {
	AssumeProgramsConfined();
	if (path.empty()) {
		return;
	}
	const auto stamp  = ShaderStoreBuildStamp();
	const auto header = StoreHeader(m_graphics, stamp);
	if (header.empty()) {
		return;
	}
#if defined(ANYPS5_KYTY)
	auto linked_path = path;
	std::ifstream linked(linked_path.replace_extension(".linked"), std::ios::binary);
	if (linked) {
		auto store = std::make_unique<LinkedComputeStore>();
		if (store->Read(linked, header)) m_linked_store = std::move(store);
	}
#endif
	const auto start      = std::chrono::steady_clock::now();
	const auto store_path = SelectShaderStorePath(path, header, stamp);
	if (store_path != path) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: preserving {} (different build or profile); using {}\n", Common::PathToString(path),
		    Common::PathToString(store_path)));
	}
	if (const auto pruned = PruneOldShaderStores(path, store_path); pruned != 0) {
		Log::WriteToConsoleAndLog(fmt::format("Shader cache: removed {} older shader store(s)\n", pruned));
	}
	const bool existed = Common::File::IsFileExisting(store_path);
	uint64_t   store_bytes = 0;
	if (Common::File file; existed && file.Open(store_path, Common::File::Mode::Read)) {
		store_bytes = file.Size();
		file.Close();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loading shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(store_path), static_cast<double>(store_bytes) / 1'000'000.0,
	    Common::ParallelThreads()));

	bool        used_index      = false;
	bool        read_failed     = false;
	std::string mismatch_reason;
	const auto  kept = RestoreShaderStore(store_path, header, stamp, used_index, read_failed, mismatch_reason);
	CollectDeferredWalkers();
	if (kept == 0) m_store_file.reset();
	if (kept == 0 && existed) {
		if (read_failed) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "Shader cache: could not read {}; leaving existing store untouched\n",
			    Common::PathToString(store_path)));
		} else {
			Log::WriteToConsoleAndLog(fmt::format("Shader cache: replacing {}: {}\n",
			                                     Common::PathToString(store_path), mismatch_reason));
		}
	}
	if (!read_failed) {
		m_store.Open(store_path, header, kept);
		if (kept > 0) m_store.SeedSeenPrograms(RestoredProgramKeys());
	}
	WarmUpNativePipelines();
	const auto modules = MapModules();
#if defined(ANYPS5_KYTY)
	if (Config::PipelineManifestEnabled() && !PipelineCacheTitleId().empty()) {
		for (const auto& key: m_graphics_pipelines | std::views::keys) {
			AsyncPipelineJob job {.key = key};
			bool found = true;
			for (size_t i = 0; i < job.stages.size(); i++) {
				const auto stage = modules.find(key.stage_ids[i]);
				if (stage == modules.end()) {
					found = false;
					break;
				}
				job.stages[i] = stage->second;
			}
			if (found && SampledDescriptorBudgetFits(job.stages)) m_restore_jobs.push_back(job);
		}
		m_graphics_pipelines.clear();
		if (m_compile_compute_pipelines) {
			for (const auto* module: modules | std::views::values) {
				if (module != nullptr && module->info.stage == ShaderType::Compute &&
				    SampledDescriptorBudgetFits(std::span(&module, 1))) {
					m_restore_jobs.push_back({.compute = true, .module = module, .from_store = true});
				}
			}
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: restored {} modules, {} pipeline handles to resolve in {} ms ({})\n",
		    modules.size() - 1, m_restore_jobs.size(),
		    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count(),
		    used_index ? "from index" : "from store"));
		return;
	}
	const bool shared = m_graphics.precache_rebuild_vulkan || WarmUpSharedCache(m_graphics);
	const bool lookup = driver_cache_restored && !shared && m_graphics.pipeline_cache_lookup_enabled;
	const bool release = WarmUpRelease();
	std::vector<const ShaderModule*> dropped;
	std::mutex dropped_mutex;
	const auto drop = [this, release, &dropped, &dropped_mutex](Pipeline& pipeline, const ShaderModule* module) {
		if (!release || !pipeline.pipeline || !pipeline.pipeline_layout) return;
		DestroyPreparedPipeline(pipeline);
		std::scoped_lock lock(dropped_mutex);
		dropped.push_back(module);
	};
	std::vector<std::function<void(vk::PipelineCache)>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node](vk::PipelineCache cache) {
			std::array<const ShaderModule*, 4> stages {};
			for (size_t i = 0; i < stages.size(); i++) {
				const auto found = modules.find(node.first.stage_ids[i]);
				if (found == modules.end()) {
					return;
				}
				stages[i] = found->second;
			}
			if (SampledDescriptorBudgetFits(stages)) {
				CreatePipelineInternal(m_graphics, node.second, node.first, stages, cache);
				if (node.second.pipeline != nullptr) {
					NoteExactGraphicsPipeline(stages);
				}
			}
		});
	}
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			module->pipeline_requested = true;
			auto& pipeline = m_compute_pipelines[module->id];
			if (!lookup || !FindComputePipeline(m_graphics, pipeline, *module, m_driver_cache)) {
				jobs.emplace_back([this, module, &pipeline, &drop](vk::PipelineCache cache) {
					CreatePipelineInternal(m_graphics, pipeline, *module, cache, ComputePipelineCacheMode::Full);
					drop(pipeline, module);
				});
			} else {
				drop(pipeline, module);
			}
		}
	}
	const auto                     threads = WarmUpThreads(jobs.size());
	std::vector<vk::PipelineCache> caches(threads);
	for (auto& cache: caches) {
		const vk::PipelineCacheCreateInfo create {};
		if (shared || MemoryTelemetry::Create(m_graphics.device, create, cache) != vk::Result::eSuccess) {
			cache = m_driver_cache;
		}
	}
	std::atomic_size_t next = 0;
	const auto         work = [&](size_t thread) {
		for (auto i = next++; i < jobs.size(); i = next++) {
			jobs[i](caches[thread]);
		}
	};
	{
		std::optional<GuestClockHold> clock_hold;
		if (!jobs.empty()) {
			clock_hold.emplace();
		}
		std::vector<std::jthread> helpers;
		for (size_t thread = 1; thread < threads; thread++) {
			helpers.emplace_back(work, thread);
		}
		work(0);
	}
	std::vector<vk::PipelineCache> merged;
	for (const auto cache: caches) {
		if (cache != m_driver_cache && cache != nullptr) {
			merged.push_back(cache);
		}
	}
	if (m_driver_cache != nullptr && !merged.empty() &&
	    m_graphics.device.mergePipelineCaches(m_driver_cache, static_cast<uint32_t>(merged.size()),
	                                          merged.data()) != vk::Result::eSuccess) {
		Log::WriteToConsoleAndLog("Shader cache: the per-thread pipeline caches could not be merged\n");
	}
	for (const auto cache: merged) {
		MemoryTelemetry::Destroy(m_graphics.device, cache);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} pipelines created on {} threads, {}, stamp {:016x}\n", jobs.size(), threads,
	    shared ? "one shared pipeline cache" : "one pipeline cache per thread", stamp));
	if (!dropped.empty()) {
		std::scoped_lock lock(m_async_mutex);
		for (const auto* module: dropped) {
			m_compute_pipelines.erase(module->id);
			m_released_compute.insert(module->id);
			m_released_compute_modules[module->id] = module;
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: {} compute pipelines released after filling the driver cache; each is created again from "
		    "the cache at its first dispatch\n",
		    dropped.size()));
	}
#else
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node] {
			CreateGraphicsPipeline(node.second, node.first, modules);
		});
	}
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, &pipeline = m_compute_pipelines[module->id]] {
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_cache);
			});
		}
	}
	{
		std::optional<GuestClockHold> clock_hold;
		if (!jobs.empty()) {
			clock_hold.emplace();
		}
		Common::ParallelFor(jobs.size(), [&](size_t i) { jobs[i](); });
	}
#endif
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines in {} ms\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

void PipelineCache::WarmUpNativePipelines() {
	if (m_native_graphics_pipelines.empty()) return;
	if (TableXprMode() == 0) {
		m_native_graphics_pipelines.clear();
		return;
	}
	ModuleMap modules {{0, nullptr}};
	for (const auto& variants: m_table_programs | std::views::values) {
		for (const auto& variant: variants) {
			if (!variant.module) continue;
			modules.try_emplace(variant.module->id, &*variant.module);
			if (variant.module->plain) modules.try_emplace(variant.module->plain->id, variant.module->plain.get());
		}
	}
	struct NativeWarmJob {
		const GraphicsPipelineKey*         key    = nullptr;
		Pipeline*                          cached = nullptr;
		std::array<const ShaderModule*, 4> stages {};
		size_t                             words  = 0;
	};
	std::vector<NativeWarmJob> jobs;
	jobs.reserve(m_native_graphics_pipelines.size());
	for (auto& [key, cached]: m_native_graphics_pipelines) {
		std::array<const ShaderModule*, 4> stages {};
		size_t                             words = 0;
		for (size_t i = 0; i < stages.size(); ++i) {
			const auto found = modules.find(key.stage_ids[i]);
			if (found != modules.end()) {
				stages[i] = found->second;
				if (stages[i] != nullptr) words += stages[i]->spirv_words;
			}
		}
		if (!ValidNativeGraphicsStages(key, stages) || !SampledDescriptorBudgetFits(stages)) continue;
		jobs.push_back({.key = &key, .cached = &cached, .stages = stages, .words = words});
	}
	std::ranges::stable_sort(jobs, [](const NativeWarmJob& a, const NativeWarmJob& b) { return a.words > b.words; });
	const auto count = m_native_graphics_pipelines.size();
	const GuestClockHold clock_hold;
	const auto run = [&](const NativeWarmJob& job) {
		Pipeline pipeline;
		pipeline.native_bindings = true;
		const auto started = std::chrono::steady_clock::now();
#if defined(ANYPS5_KYTY)
		CreateGraphicsPipelineLayout(m_graphics, pipeline, *job.key, job.stages);
		const auto result =
		    CreateGraphicsPipelineWhole(m_graphics, pipeline, *job.key, job.stages, m_driver_cache, {}, pipeline.pipeline);
		if (result != vk::Result::eSuccess || pipeline.pipeline == nullptr || pipeline.pipeline_layout == nullptr) {
			DestroyPreparedPipeline(pipeline);
			return;
		}
#else
		CreatePipelineInternal(m_graphics, pipeline, *job.key, job.stages, m_driver_cache);
#endif
		*job.cached = pipeline;
		NoteCreatedPipeline(started);
	};
#if defined(ANYPS5_KYTY)
	const auto         threads = WarmUpThreads(jobs.size());
	std::atomic_size_t next    = 0;
	const auto         work    = [&] {
		for (auto i = next.fetch_add(1, std::memory_order_relaxed); i < jobs.size();
		     i = next.fetch_add(1, std::memory_order_relaxed)) {
			run(jobs[i]);
		}
	};
	std::vector<std::jthread> helpers;
	for (size_t thread = 1; thread < threads; ++thread) {
		helpers.emplace_back(work);
	}
	work();
	helpers.clear();
#else
	Common::ParallelFor(jobs.size(), [&](size_t i) { run(jobs[i]); });
#endif
	std::erase_if(m_native_graphics_pipelines, [](const auto& entry) { return entry.second.pipeline == nullptr; });
	Log::WriteToConsoleAndLog(fmt::format("Shader cache: restored {} of {} native graphics pipelines\n",
	                                     m_native_graphics_pipelines.size(), count));
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
			if (module.plain != nullptr) {
				modules.emplace(module.plain->id, module.plain.get());
			}
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	if (pipeline.pipeline != nullptr) {
		NoteExactGraphicsPipeline(stages);
	}
	return true;
}

}
