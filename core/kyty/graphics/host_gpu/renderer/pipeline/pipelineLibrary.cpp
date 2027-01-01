#if defined(ANYPS5_KYTY)

#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"

#include "common/cacheTopology.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <tuple>
#include <fmt/format.h>
#include <ranges>
#include <string_view>
#include <type_traits>
#include <utility>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr uint32_t LibraryWorkers   = 4;
constexpr uint32_t OptimizedWorkers = 2;
constexpr auto     AheadWindow      = std::chrono::seconds(5);

void DestroyLibrary(vk::Device device, const BuiltGraphicsPipelineLibrary& library) {
	MemoryTelemetry::Destroy(device, library.pipeline);
	for (const auto module: library.owned_modules) {
		device.destroyShaderModule(module, nullptr);
	}
	for (const auto& spirv: library.acquired_spirv) {
		if (spirv != nullptr) {
			spirv->Release(device);
		}
	}
}

bool EnvironmentSwitch(const char* name) {
	const char* value = std::getenv(name);
	return value == nullptr || std::string_view(value) != "0";
}

uint64_t Elapsed(std::chrono::steady_clock::time_point started) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - started)
	                                 .count());
}

}

bool PipelineLibrariesWanted() {
	static const bool wanted = EnvironmentSwitch("KYTY_PIPELINE_LIBRARIES");
	return wanted;
}

const char*& PipelineRouteNote() {
	thread_local const char* note = nullptr;
	return note;
}

void PlaceBackgroundCompileThread(bool low_priority) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#if defined(ANYPS5_KYTY)
	Common::Thread::KeepCurrentOffLargestCache();
#endif
	if (low_priority) {
		Common::Thread::LowerCurrentPriority();
	}
#else
	static const std::vector<int> cache_cpus = Common::LargestCacheCpus("/sys/devices/system/cpu");
	static const std::vector<int> e_cpus     = Common::EfficiencyCpus("/sys/devices");
	cpu_set_t                     allowed;
	CPU_ZERO(&allowed);
	if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
		cpu_set_t set;
		CPU_ZERO(&set);
		if (!cache_cpus.empty()) {
			set = allowed;
			for (const int cpu: cache_cpus) {
				if (cpu < CPU_SETSIZE) {
					CPU_CLR(cpu, &set);
				}
			}
		}
		if (CPU_COUNT(&set) == 0 && !e_cpus.empty()) {
			for (const int cpu: e_cpus) {
				if (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed)) {
					CPU_SET(cpu, &set);
				}
			}
		}
		if (CPU_COUNT(&set) != 0 && !CPU_EQUAL(&set, &allowed)) {
			(void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
		}
	}
	if (low_priority) {
		(void)setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
	}
#endif
}

struct PipelineLibraries::Library {
	enum class State : uint8_t { Queued, Building, Ready, Failed };

	PipelineLibraryPart                   part = PipelineLibraryPart::VertexInput;
	GraphicsPipelineKey                   key {};
	Stages                                stages {};
	bool                                  native       = false;
	vk::PipelineLayout                    layout       = nullptr;
	State                                 state        = State::Queued;
	bool                                  ahead        = false;
	bool                                  recorded     = false;
	bool                                  background   = false;
	bool                                  cache_missed = false;
	bool                                  restoring    = false;
	bool                                  kept         = false;
	bool                                  linked       = false;
	std::chrono::steady_clock::time_point built {};
	std::chrono::steady_clock::time_point last_used {};
	BuiltGraphicsPipelineLibrary          result;
	uint64_t                              binary_hash = 0;
};

PipelineLibraries::PipelineLibraries(PipelineCache& cache): m_cache(cache), m_graphics(cache.m_graphics) {
	{
		std::lock_guard lock(m_mutex);
		for (uint32_t i = 0; i < LibraryWorkers; i++) {
			m_workers.emplace_back([this] { Worker(); });
			++m_workers_active;
		}
	}
	{
		std::lock_guard lock(m_optimized_mutex);
		for (uint32_t i = 0; i < OptimizedWorkers; i++) {
			m_optimized_workers.emplace_back([this](const std::stop_token& stop) { OptimizedWorker(stop); });
			++m_optimized_active;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpl] graphics pipeline libraries on: {} library threads, {} background threads for the "
	    "whole pipelines (KYTY_PIPELINE_LIBRARIES=0 to turn off)\n",
	    LibraryWorkers, OptimizedWorkers));
}

PipelineLibraries::~PipelineLibraries() {
	Stop();
	for (const auto& optimized: m_optimized) {
		MemoryTelemetry::Destroy(m_graphics.device, optimized.pipeline);
	}
	for (auto& part: m_parts) {
		for (const auto& library: part | std::views::values) {
			DestroyLibrary(m_graphics.device, library->result);
		}
	}
	for (const auto& layout: m_layouts | std::views::values) {
		m_graphics.device.destroyPipelineLayout(layout.pipeline_layout, nullptr);
		DescriptorHeap::UnregisterLayout(layout.descriptor_set_layout);
		m_graphics.device.destroyDescriptorSetLayout(layout.descriptor_set_layout, nullptr);
		DescriptorHeap::UnregisterLayout(layout.fragment_set_layout);
		m_graphics.device.destroyDescriptorSetLayout(layout.fragment_set_layout, nullptr);
	}
}

void PipelineLibraries::RequestStop() {
	{
		std::lock_guard lock(m_mutex);
		m_stopping = true;
	}
	m_available.notify_all();
	{
		std::lock_guard lock(m_optimized_mutex);
		m_optimized_stopping = true;
		for (const auto& job: m_optimized_jobs) {
			if (const auto it = m_optimized_in_flight.find(job.key); it != m_optimized_in_flight.end()) {
				if (--it->second == 0) {
					m_optimized_in_flight.erase(it);
				}
			}
		}
		m_optimized_jobs.clear();
		for (auto& thread: m_optimized_workers) {
			thread.request_stop();
		}
	}
	m_optimized_available.notify_all();
}

bool PipelineLibraries::StopUntil(std::chrono::steady_clock::time_point deadline) {
	RequestStop();
	{
		std::unique_lock lock(m_mutex);
		if (!m_workers_done.wait_until(lock, deadline, [this] { return m_workers_active == 0; })) {
			return false;
		}
	}
	{
		std::unique_lock lock(m_optimized_mutex);
		if (!m_optimized_done.wait_until(lock, deadline, [this] { return m_optimized_active == 0; })) {
			return false;
		}
	}
	Stop();
	return true;
}

void PipelineLibraries::Stop() {
	RequestStop();
	m_workers.clear();
	m_optimized_workers.clear();
}

bool PipelineLibraries::Eligible(const Stages& stages) {
	return stages[0] != nullptr;
}

bool PipelineLibraries::SpeculationCovered(const GraphicsPipelineKey& key, const Stages& stages, bool native,
                                           const PartLayouts& layouts) {
	if (native) return false;
	std::lock_guard lock(m_mutex);
	if (!LibraryStateRequested(m_parts[static_cast<uint32_t>(PipelineLibraryPart::PreRasterization)],
	                           m_parts[static_cast<uint32_t>(PipelineLibraryPart::FragmentShader)], key, stages,
	                           layouts.pre_rasterization, layouts.fragment))
		return false;
	m_ahead_covered.fetch_add(1, std::memory_order_relaxed);
	return true;
}

vk::PipelineLayout PipelineLibraries::LibraryLayout(PipelineLibraryPart part, const Stages& stages, bool native,
                                                    bool existing_only) {
	auto            key = GraphicsLibraryLayoutKey(stages, native, part);
	std::lock_guard lock(m_mutex);
	if (existing_only) {
		const auto found = m_layouts.find(key);
		return found == m_layouts.end() ? vk::PipelineLayout {} : found->second.pipeline_layout;
	}
	auto [layout, inserted] = m_layouts.try_emplace(std::move(key));
	if (inserted) {
		layout->second.native_bindings = native;
		CreateGraphicsLibraryLayout(m_graphics, layout->second, stages, part);
	}
	return layout->second.pipeline_layout;
}

PipelineLibraries::PartLayouts PipelineLibraries::Layouts(const Stages& stages, bool native, bool existing_only) {
	return {.pre_rasterization = LibraryLayout(PipelineLibraryPart::PreRasterization, stages, native, existing_only),
	        .fragment          = LibraryLayout(PipelineLibraryPart::FragmentShader, stages, native, existing_only)};
}

std::shared_ptr<PipelineLibraries::Library> PipelineLibraries::Request(
    PipelineLibraryPart part, std::string&& key, const GraphicsPipelineKey& pipeline_key, const Stages& stages,
    bool native, vk::PipelineLayout layout, bool urgent, Origin origin) {
	const bool ahead  = origin == Origin::Ahead;
	const bool queued = (origin == Origin::Ahead || origin == Origin::Link) &&
	                    (part == PipelineLibraryPart::PreRasterization || part == PipelineLibraryPart::FragmentShader);
	std::unique_lock lock(m_mutex);
	auto& slot = m_parts[static_cast<uint32_t>(part)][std::move(key)];
	std::shared_ptr<Library> result = slot;
	if (result == nullptr) {
		result           = std::make_shared<Library>();
		result->part     = part;
		result->key      = pipeline_key;
		result->stages   = stages;
		result->native   = native;
		result->layout   = layout;
		result->ahead    = ahead;
		result->recorded = origin == Origin::Recorded;
		slot             = result;
		if (ahead) {
			m_ahead_requested.fetch_add(1, std::memory_order_relaxed);
		}
		if (queued && !m_stopping) {
			result->background = true;
			if (urgent) {
				m_queue.push_front(result);
			} else {
				m_queue.push_back(result);
			}
			lock.unlock();
			m_available.notify_one();
			lock.lock();
		}
	} else if (origin == Origin::Link && result->recorded) {
		result->recorded = false;
		m_recorded_used.fetch_add(1, std::memory_order_relaxed);
		if (queued && !result->background && result->state == Library::State::Queued && !m_stopping) {
			result->background = true;
			if (urgent) {
				m_queue.push_front(result);
			} else {
				m_queue.push_back(result);
			}
			lock.unlock();
			m_available.notify_one();
			lock.lock();
		}
	} else if (origin == Origin::Link && result->ahead) {
		result->ahead = false;
		m_ahead_used.fetch_add(1, std::memory_order_relaxed);
		if (urgent && result->state == Library::State::Queued) {
			if (const auto queued = std::ranges::find(m_queue, result); queued != m_queue.end()) {
				m_queue.erase(queued);
				m_queue.push_front(result);
			}
		}
	}
	return result;
}

bool PipelineLibraries::Build(const std::shared_ptr<Library>& library, BuildMode mode) {
	struct Settle {
		PipelineLibraries&              owner;
		const std::shared_ptr<Library>& library;
		bool                            settled = false;
		~Settle() {
			if (settled) return;
			{
				std::lock_guard lock(owner.m_mutex);
				library->state     = Library::State::Failed;
				library->restoring = false;
			}
			owner.m_done.notify_all();
		}
	} settle {*this, library};
	const bool cached = mode == BuildMode::Cached || mode == BuildMode::RecordedCached;
	const auto cache  = m_cache.m_driver_cache;
	const auto index  = static_cast<uint32_t>(library->part);
	const auto slot   = library->part == PipelineLibraryPart::FragmentShader ? 0u : 1u;
	const auto started = std::chrono::steady_clock::now();
	BuiltGraphicsPipelineLibrary built;
	if (!cached || PipelineBinariesUsable(m_graphics) || (cache != nullptr && m_graphics.pipeline_cache_lookup_enabled)) {
		built = CreateGraphicsPipelineLibrary(
		    m_graphics, library->layout, library->native, library->key, library->stages, library->part, cache,
		    cached ? vk::PipelineCreateFlags(vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired)
		           : vk::PipelineCreateFlags {});
	}
	if (cached && !built.pipeline) {
		settle.settled = true;
		bool requeued = false;
		{
			std::lock_guard lock(m_mutex);
			library->state        = Library::State::Queued;
			library->cache_missed = true;
			library->restoring    = false;
			if (library->background && !m_stopping && std::ranges::find(m_queue, library) == m_queue.end()) {
				m_queue.push_back(library);
				requeued = true;
			}
		}
		if (requeued) {
			m_available.notify_one();
		}
		m_done.notify_all();
		return false;
	}
	const auto elapsed  = Elapsed(started);
	const bool compiled = !cached && !built.restored;
	if (compiled && built.pipeline &&
	    (library->part == PipelineLibraryPart::PreRasterization || library->part == PipelineLibraryPart::FragmentShader)) {
		const bool fragment = library->part == PipelineLibraryPart::FragmentShader;
		const auto* stage   = library->stages[fragment ? 3 : 0];
		std::array<uint64_t, 4> modules {};
		if (fragment) {
			modules[3] = library->stages[3] != nullptr ? library->stages[3]->id : 0u;
		} else {
			for (size_t i = 0; i < 3; ++i) modules[i] = library->stages[i] != nullptr ? library->stages[i]->id : 0u;
		}
		GraphicsDefects::Note(fragment ? GraphicsDefects::Kind::FragmentShader : GraphicsDefects::Kind::PreRasterization,
		                      mode == BuildMode::RecordedCompile ? "recorded"
		                      : library->ahead                   ? "ahead"
		                                                         : "link",
		                      std::chrono::nanoseconds(elapsed), stage != nullptr ? stage->info.shader_hash : 0u, modules);
	}
	const auto counted = !built.restored                      ? mode
	                     : mode == BuildMode::RecordedCompile ? BuildMode::RecordedCached
	                                                          : BuildMode::Cached;
	switch (counted) {
		case BuildMode::Compile:
			m_build_ns[index].fetch_add(elapsed, std::memory_order_relaxed);
			m_built[index].fetch_add(1, std::memory_order_relaxed);
			break;
		case BuildMode::Cached:
			m_from_cache_ns.fetch_add(elapsed, std::memory_order_relaxed);
			m_from_cache.fetch_add(1, std::memory_order_relaxed);
			break;
		case BuildMode::RecordedCompile:
			m_recorded_compile_ns[slot].fetch_add(elapsed, std::memory_order_relaxed);
			m_recorded_compiled[slot].fetch_add(1, std::memory_order_relaxed);
			break;
		case BuildMode::RecordedCached:
			m_recorded_cache_ns.fetch_add(elapsed, std::memory_order_relaxed);
			m_recorded_cached[slot].fetch_add(1, std::memory_order_relaxed);
			break;
	}
	{
		std::lock_guard lock(m_mutex);
		library->result      = built;
		if (built.binary_hash != 0) library->binary_hash = built.binary_hash;
		library->built       = std::chrono::steady_clock::now();
		library->last_used   = library->built;
		library->state       = built.pipeline ? Library::State::Ready : Library::State::Failed;
		library->restoring   = false;
	}
	settle.settled = true;
	m_done.notify_all();
	if (compiled && built.pipeline) {
		m_cache.CheckpointDriverCache();
	}
	return built.pipeline != nullptr;
}

bool PipelineLibraries::ReadyFromCache(const std::shared_ptr<Library>& library, bool claim_background) {
	{
		std::unique_lock lock(m_mutex);
		m_done.wait(lock, [&] { return library->state != Library::State::Building || !library->restoring; });
		if (library->state == Library::State::Ready) return true;
		if (library->state != Library::State::Queued || library->cache_missed ||
		    (!claim_background && library->background)) return false;
		library->state     = Library::State::Building;
		library->restoring = true;
	}
	return Build(library, BuildMode::Cached);
}

bool PipelineLibraries::Restorable() const {
	return PipelineBinariesUsable(m_graphics) ||
	       (m_cache.m_driver_cache != nullptr && m_graphics.pipeline_cache_lookup_enabled);
}

bool PipelineLibraries::Claim(const std::shared_ptr<Library>& library) {
	if (library->state != Library::State::Queued) return false;
	library->state     = Library::State::Building;
	library->restoring = !library->cache_missed && Restorable();
	return true;
}

void PipelineLibraries::BuildClaimed(const std::shared_ptr<Library>& library, bool restore) {
	if (restore) {
		if (Build(library, BuildMode::Cached)) return;
		std::lock_guard lock(m_mutex);
		if (library->state != Library::State::Queued) return;
		if (const auto queued = std::ranges::find(m_queue, library); queued != m_queue.end()) m_queue.erase(queued);
		library->state = Library::State::Building;
	}
	Build(library);
}

vk::Pipeline PipelineLibraries::Await(const std::shared_ptr<Library>& library) {
	std::unique_lock lock(m_mutex);
	for (;;) {
		if (library->state == Library::State::Queued) {
			library->state = Library::State::Building;
			lock.unlock();
			if (library->part == PipelineLibraryPart::PreRasterization ||
			    library->part == PipelineLibraryPart::FragmentShader) {
				m_claimed.fetch_add(1, std::memory_order_relaxed);
			}
			Build(library);
			lock.lock();
			continue;
		}
		if (library->state == Library::State::Ready || library->state == Library::State::Failed) {
			return library->result.pipeline;
		}
		const auto started = std::chrono::steady_clock::now();
		m_done.wait(lock);
		m_wait_ns.fetch_add(Elapsed(started), std::memory_order_relaxed);
	}
}

void PipelineLibraries::Worker() {
	struct ActiveGuard {
		PipelineLibraries& owner;
		~ActiveGuard() {
			{
				std::lock_guard lock(owner.m_mutex);
				--owner.m_workers_active;
			}
			owner.m_workers_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_PipelineLibrary");
	PlaceBackgroundCompileThread(false);
	for (;;) {
		std::shared_ptr<Library> library;
		bool                     restore = false;
		{
			std::unique_lock lock(m_mutex);
			m_available.wait(lock, [&] { return m_stopping || !m_queue.empty(); });
			if (m_stopping) {
				return;
			}
			library = std::move(m_queue.front());
			m_queue.pop_front();
			if (library->part == PipelineLibraryPart::PreRasterization && MeshLinkBlocked(library->stages)) {
				library->background = false;
				continue;
			}
			if (!Claim(library)) {
				continue;
			}
			restore = library->restoring;
		}
		BuildClaimed(library, restore);
	}
}

bool PipelineLibraries::MeshLinkBlocked(const Stages& stages) const {
	return stages[0] != nullptr && stages[0]->info.stage == ShaderType::Mesh &&
	       m_mesh_link_unsupported.load(std::memory_order_relaxed);
}

bool PipelineLibraries::Link(PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key, const Stages& stages,
                             LinkMode mode) {
	if (!Eligible(stages) || MeshLinkBlocked(stages) || pipeline.pipeline_layout == nullptr) {
		return false;
	}
	const bool mesh = stages[0]->info.stage == ShaderType::Mesh;
	const bool cache_only = mode == LinkMode::CacheOnly;
	if (cache_only && !Restorable()) return false;
	const bool native  = pipeline.native_bindings;
	const auto layouts = Layouts(stages, native, false);
	if (!layouts.Valid()) {
		return false;
	}
	if (!cache_only) {
		m_last_link.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
		m_active.store(true, std::memory_order_relaxed);
	}
	struct LinkActiveGuard {
		PipelineLibraries* owner = nullptr;
		explicit LinkActiveGuard(PipelineLibraries* libraries): owner(libraries) {
			if (owner != nullptr) owner->m_link_active.fetch_add(1, std::memory_order_acq_rel);
		}
		~LinkActiveGuard() {
			if (owner != nullptr && owner->m_link_active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
				std::lock_guard lock(owner->m_optimized_mutex);
				owner->m_optimized_available.notify_all();
			}
		}
	};
	const LinkActiveGuard link_guard {cache_only ? nullptr : this};
	const auto request = [&](PipelineLibraryPart part) {
		return Request(part, LibraryPartKey(part, key, stages, layouts.Of(part)), key, stages, native, layouts.Of(part), true,
		               cache_only ? Origin::CacheOnly : Origin::Link);
	};
	const auto pre_rasterization = request(PipelineLibraryPart::PreRasterization);
	const auto fragment_shader   = request(PipelineLibraryPart::FragmentShader);
	const auto vertex_input      = mesh ? nullptr : request(PipelineLibraryPart::VertexInput);
	const auto fragment_output   = request(PipelineLibraryPart::FragmentOutput);
	if (mode != LinkMode::Build) {
		const bool fragment_ready          = ReadyFromCache(fragment_shader, true);
		const bool pre_rasterization_ready = ReadyFromCache(pre_rasterization, true);
		if (!fragment_ready || !pre_rasterization_ready) {
			return false;
		}
	}
	if (cache_only && ((vertex_input != nullptr && !ReadyFromCache(vertex_input, false)) ||
	                   !ReadyFromCache(fragment_output, false))) return false;
	const char* link_note = nullptr;
	{
		static constexpr const char* Notes[3][3] = {
		    {"linked fs=queued pr=queued", "linked fs=queued pr=building", "linked fs=queued pr=ready"},
		    {"linked fs=building pr=queued", "linked fs=building pr=building", "linked fs=building pr=ready"},
		    {"linked fs=ready pr=queued", "linked fs=ready pr=building", "linked fs=ready pr=ready"},
		};
		const auto state = [](const Library& library) {
			switch (library.state) {
				case Library::State::Queued: return 0;
				case Library::State::Building: return 1;
				default: return 2;
			}
		};
		std::lock_guard lock(m_mutex);
		link_note = Notes[state(*fragment_shader)][state(*pre_rasterization)];
	}
	std::array<vk::Pipeline, 4> libraries {};
	uint32_t                    count = 0;
	const auto handle = [&](const std::shared_ptr<Library>& library) {
		if (!cache_only) return Await(library);
		std::lock_guard lock(m_mutex);
		return library->result.pipeline;
	};
	if (vertex_input != nullptr) {
		libraries[count++] = handle(vertex_input);
	}
	libraries[count++] = handle(fragment_output);
	libraries[count++] = handle(fragment_shader);
	libraries[count++] = handle(pre_rasterization);
	const auto linked  = std::span(libraries).first(count);
	if (std::ranges::any_of(linked, [](vk::Pipeline library) { return !library; })) {
		m_failed.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	const auto started = std::chrono::steady_clock::now();
	const vk::PipelineCreateFlags flags =
	    (cache_only || m_graphics.pipeline_cache_lookup_enabled)
	        ? vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired
	        : vk::PipelineCreateFlags {};
	vk::Result link_result = vk::Result::eSuccess;
	pipeline.pipeline = LinkGraphicsPipeline(m_graphics, pipeline.pipeline_layout, key, linked, flags, &link_result);
	m_link_ns.fetch_add(Elapsed(started), std::memory_order_relaxed);
	if (!pipeline.pipeline && mesh && !cache_only &&
	    static_cast<bool>(flags & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired) &&
	    link_result == vk::Result::ePipelineCompileRequired) {
		if (!m_mesh_link_unsupported.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog("[kyty-gpl] mesh fast-link returned ePipelineCompileRequired; using whole pipelines for this session\n");
		}
	}
	if (m_graphics.fn_get_shader_info && mesh && stages[3] != nullptr && pipeline.pipeline &&
	    QueryMeshLdsWgpPadDwords(m_graphics, pipeline.pipeline, *stages[0]) != 0) {
		MemoryTelemetry::Destroy(m_graphics.device, pipeline.pipeline);
		pipeline.pipeline = nullptr;
	}
	if (!pipeline.pipeline) {
		m_failed.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (cache_only) {
		m_last_link.store(started.time_since_epoch().count(), std::memory_order_relaxed);
		m_active.store(true, std::memory_order_relaxed);
	}
	m_linked.fetch_add(1, std::memory_order_relaxed);
	{
		const auto      linked_at = std::chrono::steady_clock::now();
		std::lock_guard lock(m_mutex);
		for (auto* library: {vertex_input.get(), fragment_output.get(), fragment_shader.get(), pre_rasterization.get()}) {
			if (library != nullptr) {
				library->linked    = true;
				library->last_used = linked_at;
			}
		}
	}
	PipelineRouteNote() = link_note;
	return true;
}

bool PipelineLibraries::Linkable(const GraphicsPipelineKey& key, const Stages& stages) {
	if (!Eligible(stages) || MeshLinkBlocked(stages)) {
		return false;
	}
	const auto layouts = Layouts(stages, false);
	if (!layouts.Valid()) {
		return false;
	}
	const auto request = [&](PipelineLibraryPart part) {
		return Request(part, LibraryPartKey(part, key, stages, layouts.Of(part)), key, stages, false, layouts.Of(part), false,
		               Origin::Link);
	};
	const auto fragment_shader         = request(PipelineLibraryPart::FragmentShader);
	const auto pre_rasterization       = request(PipelineLibraryPart::PreRasterization);
	const bool fragment_ready          = ReadyFromCache(fragment_shader);
	const bool pre_rasterization_ready = ReadyFromCache(pre_rasterization);
	return fragment_ready && pre_rasterization_ready;
}

void PipelineLibraries::ReleaseRecorded(const std::shared_ptr<Library>& library, const std::string& key) {
	BuiltGraphicsPipelineLibrary released;
	const bool                   release_saved = m_cache.m_retention == PipelineRetention::ReleaseSaved;
	const bool                   vram_pressure = !release_saved && m_graphics.CanReportMemoryUsage() && [&] {
		const auto local = m_graphics.GetLocalMemoryUsage();
		return local.target != 0 && local.usage > local.target;
	}();
	{
		std::lock_guard lock(m_mutex);
		if (!library->recorded || library->kept || library->linked || library->state != Library::State::Ready) {
			return;
		}
		if (!release_saved && !vram_pressure && m_recorded_kept < RecordedKept) {
			library->kept = true;
			m_recorded_kept++;
			return;
		}
		auto&      part  = m_parts[static_cast<uint32_t>(library->part)];
		const auto found = part.find(key);
		if (found == part.end() || found->second != library || library.use_count() > 2) {
			return;
		}
		released       = std::exchange(library->result, {});
		library->state = Library::State::Failed;
		part.erase(found);
	}
	DestroyLibrary(m_graphics.device, released);
	if (release_saved) {
		m_released.fetch_add(1, std::memory_order_relaxed);
	} else {
		m_recorded_over.fetch_add(1, std::memory_order_relaxed);
	}
}

bool PipelineLibraries::BuildRecorded(const std::shared_ptr<Library>& library, const std::string& key, bool compile,
                                      bool* built, bool release_now) {
	if (built != nullptr) {
		*built = false;
	}
	bool ready = false;
	{
		std::unique_lock lock(m_mutex);
		m_done.wait(lock, [&] { return library->state != Library::State::Building; });
		if (library->state != Library::State::Queued) {
			ready = (library->state == Library::State::Ready);
			if (built != nullptr) {
				*built = ready;
			}
			if (!ready || !release_now || m_cache.m_retention != PipelineRetention::ReleaseSaved) {
				return true;
			}
		} else {
			if (!compile && library->cache_missed) {
				return false;
			}
			library->state     = Library::State::Building;
			library->restoring = !compile;
		}
	}
	if (!ready) {
		if (!Build(library, compile ? BuildMode::RecordedCompile : BuildMode::RecordedCached)) {
			if (built != nullptr) {
				*built = false;
			}
			return compile;
		}
		if (built != nullptr) {
			*built = true;
		}
	}
	if (!release_now && m_cache.m_retention == PipelineRetention::ReleaseSaved) {
		return true;
	}
	ReleaseRecorded(library, key);
	return true;
}

bool PipelineLibraries::PrepareRecorded(const GraphicsPipelineKey& key, const Stages& stages, bool compile) {
	if (!Eligible(stages) || MeshLinkBlocked(stages)) {
		return true;
	}
	const auto layouts = Layouts(stages, false);
	if (!layouts.Valid()) {
		return true;
	}
	const bool                                                    defer_release =
	    !compile && m_cache.m_retention == PipelineRetention::ReleaseSaved;
	bool                                                          done = true;
	std::vector<std::pair<std::shared_ptr<Library>, std::string>> deferred;
	const auto                                                    prepare = [&](PipelineLibraryPart part) {
		auto       part_key = LibraryPartKey(part, key, stages, layouts.Of(part));
		const auto library =
		    Request(part, std::string(part_key), key, stages, false, layouts.Of(part), false, Origin::Recorded);
		bool       built = false;
		const bool ok    = BuildRecorded(library, part_key, compile, &built, !defer_release);
		if (defer_release && ok && built) {
			deferred.emplace_back(library, std::move(part_key));
		}
		done = ok && done;
	};
	prepare(PipelineLibraryPart::FragmentShader);
	prepare(PipelineLibraryPart::PreRasterization);
	if (m_cache.m_retention == PipelineRetention::ReleaseSaved && PipelineBinariesUsable(m_graphics)) {
		if (stages[0]->info.stage != ShaderType::Mesh) prepare(PipelineLibraryPart::VertexInput);
		prepare(PipelineLibraryPart::FragmentOutput);
	}
	if (done && !deferred.empty()) {
		for (const auto& [library, part_key]: deferred) {
			ReleaseRecorded(library, part_key);
		}
	}
	return done;
}

bool PipelineLibraries::LibrariesOnDisk(const GraphicsPipelineKey& key, const Stages& stages, bool native,
                                        uint64_t* pre_hash, uint64_t* frag_hash) {
	if (pre_hash != nullptr) *pre_hash = 0;
	if (frag_hash != nullptr) *frag_hash = 0;
	if (!PipelineBinariesUsable(m_graphics) || !Eligible(stages) || MeshLinkBlocked(stages)) return false;
	const auto layouts = Layouts(stages, native, false);
	if (!layouts.Valid()) return false;
	const auto on_disk = [&](PipelineLibraryPart part, uint64_t* out_hash) {
		ClearLastPipelineBinaryHash();
		const bool ok = GraphicsPipelineLibraryOnDisk(m_graphics, layouts.Of(part), key, stages, part);
		if (ok && out_hash != nullptr) *out_hash = LastPipelineBinaryHash();
		return ok;
	};
	return on_disk(PipelineLibraryPart::PreRasterization, pre_hash) &&
	       on_disk(PipelineLibraryPart::FragmentShader, frag_hash);
}

bool PipelineLibraries::ReadyBinaryHashes(const GraphicsPipelineKey& key, const Stages& stages, bool native,
                                          uint64_t& pre_hash, uint64_t& frag_hash) {
	pre_hash  = 0;
	frag_hash = 0;
	if (!PipelineBinariesUsable(m_graphics) || !Eligible(stages) || MeshLinkBlocked(stages)) return false;
	const auto layouts = Layouts(stages, native, true);
	if (!layouts.Valid()) return false;
	const auto pre_key  = LibraryPartKey(PipelineLibraryPart::PreRasterization, key, stages,
	                                     layouts.Of(PipelineLibraryPart::PreRasterization));
	const auto frag_key = LibraryPartKey(PipelineLibraryPart::FragmentShader, key, stages,
	                                     layouts.Of(PipelineLibraryPart::FragmentShader));
	std::lock_guard lock(m_mutex);
	const auto&     pre_map  = m_parts[static_cast<uint32_t>(PipelineLibraryPart::PreRasterization)];
	const auto&     frag_map = m_parts[static_cast<uint32_t>(PipelineLibraryPart::FragmentShader)];
	const auto      pre_it   = pre_map.find(pre_key);
	const auto      frag_it  = frag_map.find(frag_key);
	if (pre_it == pre_map.end() || frag_it == frag_map.end()) return false;
	pre_hash  = pre_it->second->binary_hash;
	frag_hash = frag_it->second->binary_hash;
	return pre_hash != 0 && frag_hash != 0;
}

bool PipelineLibraries::PrepareStage(const GraphicsPipelineKey& key, const Stages& stages, bool native, bool compile,
                                     uint64_t* binary_hash, bool* built) {
	if (binary_hash != nullptr) *binary_hash = 0;
	if (built != nullptr) *built = false;
	if (!StagePart(key, stages) || MeshLinkBlocked(stages)) {
		return true;
	}
	const bool fragment = stages[0] == nullptr;
	const auto part   = fragment ? PipelineLibraryPart::FragmentShader : PipelineLibraryPart::PreRasterization;
	const auto layout = LibraryLayout(part, stages, native);
	if (layout == nullptr) {
		return true;
	}
	if (!compile) {
		m_stage_requested[fragment ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
	}
	auto       part_key  = LibraryPartKey(part, key, stages, layout);
	const auto library   = Request(part, std::string(part_key), key, stages, native, layout, false, Origin::Recorded);
	bool       was_built = false;
	const bool ok        = BuildRecorded(library, part_key, compile, &was_built);
	if (built != nullptr) *built = was_built;
	if (ok && was_built && binary_hash != nullptr) {
		std::lock_guard lock(m_mutex);
		*binary_hash = library->binary_hash;
	}
	return ok;
}

bool PipelineLibraries::StageOnDisk(const GraphicsPipelineKey& key, const Stages& stages, bool native,
                                    uint64_t* binary_hash, bool record_stats) {
	if (binary_hash != nullptr) *binary_hash = 0;
	if (!StagePart(key, stages) || MeshLinkBlocked(stages) || !PipelineBinariesUsable(m_graphics)) {
		return false;
	}
	const bool fragment = stages[0] == nullptr;
	const auto part   = fragment ? PipelineLibraryPart::FragmentShader : PipelineLibraryPart::PreRasterization;
	const auto layout = LibraryLayout(part, stages, native);
	ClearLastPipelineBinaryHash();
	if (layout == nullptr || !GraphicsPipelineLibraryOnDisk(m_graphics, layout, key, stages, part)) return false;
	if (binary_hash != nullptr) *binary_hash = LastPipelineBinaryHash();
	if (record_stats) {
		m_stage_requested[fragment ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
		m_stage_on_disk[fragment ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
	}
	return true;
}

void PipelineLibraries::NoteStageOnDiskSkip(bool fragment) {
	m_stage_requested[fragment ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
	m_stage_on_disk[fragment ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
}

size_t PipelineLibraries::ReleaseUnused(std::chrono::steady_clock::duration unused, bool include_linked) {
	const auto                                now              = std::chrono::steady_clock::now();
	const bool                                linked_evictable = include_linked && Restorable();
	std::vector<BuiltGraphicsPipelineLibrary> released;
	{
		std::lock_guard lock(m_mutex);
		for (auto& part: m_parts) {
			std::erase_if(part, [&](const auto& entry) {
				const auto& library = entry.second;
				if (library->state != Library::State::Ready || (library->linked && !linked_evictable) ||
				    library.use_count() != 1) {
					return false;
				}
				const auto last =
				    library->last_used != std::chrono::steady_clock::time_point {} ? library->last_used : library->built;
				if (now - last < unused) {
					return false;
				}
				released.push_back(library->result);
				library->result = {};
				if (library->kept) {
					m_recorded_kept--;
				}
				return true;
			});
		}
	}
	for (const auto& library: released) {
		DestroyLibrary(m_graphics.device, library);
	}
	m_released.fetch_add(released.size(), std::memory_order_relaxed);
	return released.size();
}

bool PipelineLibraries::HasPendingOptimized(const GraphicsPipelineKey& key) {
	std::lock_guard lock(m_optimized_mutex);
	return m_optimized_in_flight.contains(key);
}

void PipelineLibraries::Prepare(const GraphicsPipelineKey& key, const Stages& stages, bool native) {
	if (!Eligible(stages) || MeshLinkBlocked(stages)) {
		return;
	}
	constexpr uint64_t AheadPipelineByteCap = 280ull << 20u;
	if (m_graphics.DriverPipelineBytes() >= AheadPipelineByteCap) {
		return;
	}
	if (m_graphics.CanReportMemoryUsage()) {
		const auto local = m_graphics.GetLocalMemoryUsage();
		if (local.target != 0 && local.usage > local.target) {
			return;
		}
	}
	const auto layouts = Layouts(stages, native);
	if (!layouts.Valid() || SpeculationCovered(key, stages, native, layouts)) {
		return;
	}
	for (const auto part: {PipelineLibraryPart::FragmentShader, PipelineLibraryPart::PreRasterization}) {
		(void)Request(part, LibraryPartKey(part, key, stages, layouts.Of(part)), key, stages, native, layouts.Of(part), false,
		              Origin::Ahead);
	}
}

void PipelineLibraries::BuildIfQueued(const std::shared_ptr<Library>& library) {
	bool restore = false;
	{
		std::lock_guard lock(m_mutex);
		if (!Claim(library)) {
			return;
		}
		restore = library->restoring;
	}
	m_built_ahead.fetch_add(1, std::memory_order_relaxed);
	BuildClaimed(library, restore);
}

void PipelineLibraries::PrepareNow(const GraphicsPipelineKey& key, const Stages& stages, bool native) {
	if (!Eligible(stages) || MeshLinkBlocked(stages)) {
		return;
	}
	constexpr uint64_t AheadPipelineByteCap = 280ull << 20u;
	if (m_graphics.DriverPipelineBytes() >= AheadPipelineByteCap) {
		return;
	}
	if (m_graphics.CanReportMemoryUsage()) {
		const auto local = m_graphics.GetLocalMemoryUsage();
		if (local.target != 0 && local.usage > local.target) {
			return;
		}
	}
	const auto layouts = Layouts(stages, native);
	if (!layouts.Valid() || SpeculationCovered(key, stages, native, layouts)) {
		return;
	}
	const auto fragment_shader = Request(PipelineLibraryPart::FragmentShader,
	                                     LibraryPartKey(PipelineLibraryPart::FragmentShader, key, stages, layouts.fragment), key,
	                                     stages, native, layouts.fragment, false, Origin::Ahead);
	const auto pre_rasterization = Request(
	    PipelineLibraryPart::PreRasterization,
	    LibraryPartKey(PipelineLibraryPart::PreRasterization, key, stages, layouts.pre_rasterization), key, stages, native,
	    layouts.pre_rasterization, false, Origin::Ahead);
	BuildIfQueued(fragment_shader);
	BuildIfQueued(pre_rasterization);
}

void PipelineLibraries::QueueOptimized(const PipelineCache::Pipeline& linked, const GraphicsPipelineKey& key,
                                       const Stages& stages) {
	{
		std::lock_guard lock(m_optimized_mutex);
		if (m_optimized_stopping) {
			return;
		}
		m_optimized_in_flight[key]++;
		m_optimized_jobs.push_back(
		    {.key = key, .stages = stages, .native = linked.native_bindings, .layout = linked.pipeline_layout});
	}
	m_optimized_available.notify_one();
}

void PipelineLibraries::OptimizedWorker(const std::stop_token& stop) {
	struct ActiveGuard {
		PipelineLibraries& owner;
		~ActiveGuard() {
			{
				std::lock_guard lock(owner.m_optimized_mutex);
				--owner.m_optimized_active;
			}
			owner.m_optimized_done.notify_all();
		}
	};
	const ActiveGuard active_guard {*this};
	KYTY_PROFILER_THREAD("Thread_PipelineOptimized");
	PlaceBackgroundCompileThread(true);
	for (;;) {
		OptimizedJob job;
		{
			std::unique_lock lock(m_optimized_mutex);
			m_optimized_available.wait(lock, [&] {
				return m_optimized_stopping ||
				       (!m_optimized_jobs.empty() && m_link_active.load(std::memory_order_acquire) == 0);
			});
			if (m_optimized_stopping) {
				return;
			}
			job = m_optimized_jobs.front();
			m_optimized_jobs.pop_front();
		}
		struct InFlightGuard {
			PipelineLibraries&         owner;
			const GraphicsPipelineKey& key;
			~InFlightGuard() {
				std::lock_guard lock(owner.m_optimized_mutex);
				if (const auto it = owner.m_optimized_in_flight.find(key); it != owner.m_optimized_in_flight.end()) {
					if (--it->second == 0) {
						owner.m_optimized_in_flight.erase(it);
					}
				}
			}
		} in_flight_guard {*this, job.key};
		size_t words = 0;
		for (const auto* stage: job.stages) {
			if (stage != nullptr) words += stage->spirv_words;
		}
		const auto ticket = m_cache.AdmitOptimization(stop, words);
		if (!ticket) return;
		PipelineCache::Pipeline layout;
		layout.native_bindings = job.native;
		layout.pipeline_layout = job.layout;
		vk::Pipeline handle    = nullptr;
		const auto   started   = std::chrono::steady_clock::now();
		bool         restored  = false;
		const auto   result    = CreateGraphicsPipelineWhole(m_graphics, layout, job.key, job.stages, m_cache.m_driver_cache,
		                                                     {}, handle, &restored);
		if (result != vk::Result::eSuccess || !handle) {
			continue;
		}
		const bool binary_saved   = ConsumePipelineBinarySaved();
		const bool driver_written = ConsumeDriverCacheWritten();
		const bool restorable     = restored || binary_saved ||
		                        (driver_written && m_cache.m_driver_cache != nullptr &&
		                         m_graphics.pipeline_cache_lookup_enabled);
		m_optimized_ns.fetch_add(Elapsed(started), std::memory_order_relaxed);
		m_optimized_built.fetch_add(1, std::memory_order_relaxed);
		m_cache.NoteCreatedPipeline(started);
		{
			std::lock_guard lock(m_optimized_mutex);
			m_optimized.push_back(
			    {.key = job.key, .native = job.native, .cache_restorable = restorable, .pipeline = handle});
		}
		m_optimized_ready.fetch_add(1, std::memory_order_release);
	}
}

void PipelineLibraries::Tick() {
	const auto last = std::chrono::steady_clock::time_point(
	    std::chrono::steady_clock::duration(m_last_link.load(std::memory_order_relaxed)));
	m_active.store(std::chrono::steady_clock::now() - last < AheadWindow, std::memory_order_relaxed);
}

std::vector<PipelineLibraries::Optimized> PipelineLibraries::TakeOptimized() {
	std::lock_guard lock(m_optimized_mutex);
	return std::exchange(m_optimized, {});
}

void PipelineLibraries::LogStats() {
	const auto avg_ms = [](uint64_t ns, uint64_t count) {
		return count != 0 ? static_cast<double>(ns) / 1e6 / static_cast<double>(count) : 0.0;
	};
	uint64_t built[4];
	uint64_t build_ns[4];
	for (uint32_t i = 0; i < 4; i++) {
		built[i]    = m_built[i].load(std::memory_order_relaxed);
		build_ns[i] = m_build_ns[i].load(std::memory_order_relaxed);
	}
	const auto linked    = m_linked.load(std::memory_order_relaxed);
	const auto optimized = m_optimized_built.load(std::memory_order_relaxed);
	const auto load      = [](const std::atomic<uint64_t>& value) { return value.load(std::memory_order_relaxed); };
	const auto cached    = load(m_recorded_cached[0]) + load(m_recorded_cached[1]);
	size_t     kept      = 0;
	{
		std::lock_guard lock(m_mutex);
		kept = m_recorded_kept;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpl] stage libraries requested: fs {} pr {}; on disk, created at their first use: fs {} pr {}\n",
	    load(m_stage_requested[0]), load(m_stage_requested[1]), load(m_stage_on_disk[0]), load(m_stage_on_disk[1])));
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpl] recorded libraries: fs {} pr {} from the driver cache ({:.1f} ms avg); compiled fs {} ({:.1f} ms "
	    "avg) pr {} ({:.1f} ms avg); kept {} of {}; over the cap {}; linked later {}; from the driver cache at a "
	    "draw {} ({:.1f} ms avg); released unlinked {}\n",
	    load(m_recorded_cached[0]), load(m_recorded_cached[1]), avg_ms(load(m_recorded_cache_ns), cached),
	    load(m_recorded_compiled[0]), avg_ms(load(m_recorded_compile_ns[0]), load(m_recorded_compiled[0])),
	    load(m_recorded_compiled[1]), avg_ms(load(m_recorded_compile_ns[1]), load(m_recorded_compiled[1])), kept,
	    RecordedKept, load(m_recorded_over), load(m_recorded_used), load(m_from_cache),
	    avg_ms(load(m_from_cache_ns), load(m_from_cache)), load(m_released)));
	Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpl] libraries built vi {} ({:.2f} ms avg) fo {} ({:.2f} ms avg) pr {} ({:.1f} ms avg) fs {} ({:.1f} ms "
	    "avg); linked {} "
	    "({:.3f} ms avg); waited {:.3f} s; ahead requested {} used {}; claimed {}; failed {}; whole in "
	    "background {} ({:.1f} ms avg); built ahead {}; ahead covered by prepared pipeline {}\n",
	    built[0], avg_ms(build_ns[0], built[0]), built[3], avg_ms(build_ns[3], built[3]), built[1],
	    avg_ms(build_ns[1], built[1]), built[2], avg_ms(build_ns[2], built[2]),
	    linked, avg_ms(m_link_ns.load(std::memory_order_relaxed), linked),
	    static_cast<double>(m_wait_ns.load(std::memory_order_relaxed)) / 1e9,
	    m_ahead_requested.load(std::memory_order_relaxed), m_ahead_used.load(std::memory_order_relaxed),
	    m_claimed.load(std::memory_order_relaxed), m_failed.load(std::memory_order_relaxed), optimized,
	    avg_ms(m_optimized_ns.load(std::memory_order_relaxed), optimized),
	    m_built_ahead.load(std::memory_order_relaxed), m_ahead_covered.load(std::memory_order_relaxed)));
	Log::WriteToConsoleAndLog(fmt::format("[kyty-gpl] defects: {}\n", GraphicsDefects::Summary()));
}

}

#endif
