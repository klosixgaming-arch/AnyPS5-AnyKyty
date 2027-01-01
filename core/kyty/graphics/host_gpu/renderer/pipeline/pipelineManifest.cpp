#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/autoPrecook.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#if defined(ANYPS5_KYTY)
#include "common/fallback.h"
#endif
#include "common/file.h"
#include "common/hackNotice.h"
#include "common/hostStats.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/cache/linkedComputeCache.h"
#endif
#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/pipeline/warmManifest.h"
#include "graphics/host_gpu/renderer/renderDraw.h"
#endif
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderFunctions.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/fileSystem.h"
#include "loader/guestOodle.h"
#include "loader/systemContent.h"

#include <SDL3/SDL.h>
#include <stb_image.h>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <cstring>
#include <deque>
#include <exception>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <stop_token>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#if defined(__linux__)
#include <pthread.h>
#endif
#include <xxhash.h>
#include <zstd.h>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

namespace {

using ManifestText::ParseNumber;
using ManifestText::Split;

constexpr size_t LargeSpirvWords = 50'000;
constexpr auto   FirstUseLoadWait = std::chrono::seconds(2);

struct ManifestWorkResult {
	bool     deferred_unwinding = false;
	bool     stage_library_done = false;
	uint32_t graphics_created           = 0;
	uint32_t graphics_known             = 0;
	uint32_t graphics_failed            = 0;
	uint32_t pre_rasterization_requests = 0;
	uint32_t graphics_other             = 0;
	uint32_t compute_created    = 0;
	uint32_t compute_cached     = 0;
	uint32_t compute_failed     = 0;
	uint32_t compute_skipped    = 0;
	uint32_t compute_other      = 0;
	uint64_t pipeline_ns        = 0;
};

thread_local bool                t_manifest_worker      = false;
thread_local bool                t_manifest_compiling   = false;
thread_local bool                t_manifest_deferred    = false;
thread_local ManifestWorkResult* t_manifest_work_result = nullptr;

bool* Deferrable(bool* deferred) {
	return t_manifest_worker && !t_manifest_compiling ? deferred : nullptr;
}

void SpillShaderModules(vk::Device device, SpirvSpill& spill, bool split, ShaderModule& module,
                        std::span<const uint32_t> spirv, std::span<const uint32_t> plain_spirv) {
	auto stored = spill.Keep(spirv, split);
	if (stored == nullptr) return;
	std::shared_ptr<ShaderModule> plain;
	if (module.plain != nullptr) {
		auto plain_stored = spill.Keep(plain_spirv, split);
		if (plain_stored == nullptr) return;
		plain         = std::make_shared<ShaderModule>(*module.plain);
		plain->module = nullptr;
		plain->stored = std::move(plain_stored);
		device.destroyShaderModule(module.plain->module, nullptr);
		module.plain = std::move(plain);
	}
	device.destroyShaderModule(module.module, nullptr);
	module.module = nullptr;
	module.stored = std::move(stored);
}

struct ManifestCpuCounters {
	std::vector<std::pair<uint64_t, uint64_t>> last;
	uint64_t                                   last_busy  = 0;
	uint64_t                                   last_total = 0;
	std::chrono::steady_clock::time_point      read;
	double                                     busy = 0.0;
	uint32_t                                   cpus = 0;
};

#if defined(__linux__)
void ReadCpuBusy(ManifestCpuCounters& counters, std::chrono::steady_clock::time_point now) {
	if (!counters.last.empty() && now - counters.read < std::chrono::seconds(1)) return;
	cpu_set_t usable;
	CPU_ZERO(&usable);
	if (sched_getaffinity(0, sizeof(usable), &usable) != 0) return;
	std::ifstream                              stat("/proc/stat");
	std::vector<std::pair<uint64_t, uint64_t>> current;
	std::string                                line;
	while (std::getline(stat, line)) {
		if (line.size() < 4 || !line.starts_with("cpu") || std::isdigit(static_cast<unsigned char>(line[3])) == 0) continue;
		std::istringstream fields(line.substr(3));
		size_t             cpu   = 0;
		uint64_t           value = 0;
		uint64_t           total = 0;
		uint64_t           idle  = 0;
		fields >> cpu;
		for (int field = 0; field < 8 && fields >> value; ++field) {
			total += value;
			if (field == 3 || field == 4) idle += value;
		}
		if (cpu >= current.size()) current.resize(cpu + 1);
		current[cpu] = {total - idle, total};
	}
	double   busy = 0.0;
	uint32_t cpus = 0;
	for (size_t cpu = 0; cpu < current.size() && cpu < CPU_SETSIZE; ++cpu) {
		if (!CPU_ISSET(cpu, &usable)) continue;
		++cpus;
		if (cpu >= counters.last.size() || current[cpu].second <= counters.last[cpu].second) continue;
		busy += static_cast<double>(current[cpu].first - std::min(current[cpu].first, counters.last[cpu].first)) /
		        static_cast<double>(current[cpu].second - counters.last[cpu].second);
	}
	if (!counters.last.empty()) counters.busy = busy;
	counters.cpus = cpus;
	counters.last = std::move(current);
	counters.read = now;
}

uint64_t ProcessResidentBytes() {
	std::ifstream statm("/proc/self/statm");
	uint64_t      size     = 0;
	uint64_t      resident = 0;
	statm >> size >> resident;
	return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
}
#endif

std::optional<ManifestAdmissionSample> ReadAdmissionSample(ManifestCpuCounters& counters, std::chrono::steady_clock::time_point now) {
	const auto memory = Common::ReadSystemMemory();
	if (!memory) return std::nullopt;
	ManifestAdmissionSample sample {.total = memory->total, .available = memory->available};
#if defined(__linux__)
	sample.process = ProcessResidentBytes();
	ReadCpuBusy(counters, now);
	sample.busy_cpus = counters.busy;
	sample.cpus      = counters.cpus;
#else
	sample.process = Common::ReadProcessMemory().rss.value_or(0);
	if (counters.last_total == 0 || now - counters.read >= std::chrono::seconds(1)) {
		if (const auto cpu = Common::ReadSystemCpuTimes()) {
			if (counters.last_total != 0 && cpu->total > counters.last_total) {
				const auto busy_delta  = cpu->busy > counters.last_busy ? cpu->busy - counters.last_busy : uint64_t {0};
				const auto total_delta = cpu->total - counters.last_total;
				counters.busy          = static_cast<double>(busy_delta) / static_cast<double>(total_delta) *
				                         static_cast<double>(cpu->cpus);
			}
			counters.cpus       = cpu->cpus;
			counters.last_busy  = cpu->busy;
			counters.last_total = cpu->total;
			counters.read       = now;
		}
	}
	sample.busy_cpus = counters.busy;
	sample.cpus      = counters.cpus;
#endif
	return sample;
}

std::string SafeFileName(std::string name) {
	for (auto& c: name) {
		if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '-' && c != '_' && c != '.') {
			c = '_';
		}
	}
	return name;
}

template <typename... Args>
void ManifestLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

template <class Body>
bool RunDroppable(std::atomic<uint32_t>& dropped, bool from_assets, uint64_t shader_hash,
                  uint64_t where, std::string_view what, Body&& body, bool optional = false) {
#if defined(ANYPS5_KYTY)
	if (!from_assets || !Config::PipelineManifestStrict()) {
		if (Common::Fallback::Run("pipeline manifest record dropped after a fatal error", "RunDroppable",
		                          shader_hash, where, optional, body)) {
			return true;
		}
		ManifestLog("Pipeline manifest: dropping {}", what);
		dropped.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	body();
	return true;
#elif defined(__cpp_exceptions)
	(void)optional;
	if (from_assets && Config::PipelineManifestStrict()) {
		try {
			body();
		} catch (const std::exception& error) {
			EXIT("Pipeline manifest: %s failed: %s\n", std::string(what).c_str(), error.what());
		} catch (...) {
			EXIT("Pipeline manifest: %s failed: unknown exception\n", std::string(what).c_str());
		}
		return true;
	}
	std::string error_text;
	try {
		Common::SoftExitScope soft;
		body();
		return true;
	} catch (const std::exception& error) {
		error_text = error.what();
	} catch (...) {
		error_text = "unknown exception";
	}
	ManifestLog("Pipeline manifest: dropping {}: {}", what, error_text);
	Common::HackNotice::Report("pipeline manifest record dropped after a fatal error",
	                           "RunDroppable", shader_hash, where,
	                           fmt::format("{}: {}", what, error_text));
	dropped.fetch_add(1, std::memory_order_relaxed);
	return false;
#else
	(void)optional;
	body();
	return true;
#endif
}

double Seconds(std::chrono::steady_clock::duration duration) {
	return std::chrono::duration<double>(duration).count();
}

double Milliseconds(uint64_t nanoseconds) {
	return static_cast<double>(nanoseconds) / 1'000'000.0;
}

std::vector<uint8_t> ReadFile(const std::filesystem::path& path) {
	std::vector<uint8_t> bytes;
	Common::File         file;
	if (!Common::File::IsFileExisting(path) || !file.Open(path, Common::File::Mode::Read)) {
		return bytes;
	}
	bytes.resize(file.Size());
	uint32_t read = 0;
	file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
	bytes.resize(read);
	return bytes;
}

std::vector<uint32_t> StaticKey(const ManifestModule& module) {
	std::vector<uint32_t> key;
	std::visit([&](const auto& input) { BuildStageStaticKey(input, key); }, module.input);
	return key;
}

struct FloatModeMerge {
	bool changed = false;
	bool mixed   = false;
};

FloatModeMerge MergeFloatModes(ManifestFloatModes& known, const ManifestFloatModes& seen) {
	FloatModeMerge merge;
	for (size_t i = 0; i < known.size(); i++) {
		if (!seen[i].recorded) {
			continue;
		}
		if (!known[i].recorded) {
			known[i]      = seen[i];
			merge.changed = true;
		} else if (known[i] != seen[i]) {
			merge.mixed = true;
		}
	}
	return merge;
}

}

struct PipelineCache::ManifestState {
	std::filesystem::path record_path;
	std::filesystem::path shared_path;
	std::jthread          watcher;
	uintmax_t                             shared_size = 0;
	std::filesystem::file_time_type       shared_time {};
	std::unordered_map<uint64_t, uint32_t> warm_index;
	std::unordered_set<uint64_t>          warm_pipeline_ids;
	std::unordered_map<uint64_t, uint32_t> warm_pipeline_slots;
	std::unordered_set<uint64_t>          warm_layout_keys;

	std::mutex mutex;
	std::mutex add_records_mutex;
	std::deque<ManifestModule>   warm_modules;
	std::deque<ManifestPipeline> warm_pipelines;
	PipelineManifest                       recorded;
	std::unordered_map<uint64_t, uint32_t> module_index;
	std::unordered_map<uint64_t, uint32_t> pipeline_index;
	std::unordered_set<uint32_t>           mixed_float_modes;
	std::unordered_set<size_t>             unlinked_pipelines;
	GraphicsPipelineKey                    last_missing_key {};
	Pipeline                               last_missing_pipeline {};
	std::atomic<uint64_t>                  module_generation {1};
	std::unordered_set<uint64_t>           layout_keys;
	std::unordered_map<uint64_t, std::pair<uint32_t, bool>> module_records;
	bool                                                    dirty           = false;
	uint32_t                                                added_modules   = 0;
	uint32_t                                                added_pipelines = 0;
	std::unordered_set<uint64_t>                            stale_module_identities;
	std::filesystem::path                                   stale_path;
	size_t                                                  persisted_stale_count = 0;
	std::atomic<bool>                                       auto_precook_needed {false};
	std::string                                             auto_precook_stem;
	std::filesystem::path                                   auto_precook_dir;
	std::condition_variable_any                             save_available;
	bool                                                    save_urgent   = false;
	bool                                                    save_deferred = false;
#if defined(ANYPS5_KYTY)
	WarmManifest                                            warm_manifest;
#endif

	struct Code {
		std::shared_ptr<const std::vector<uint32_t>> words;
		std::vector<uint32_t>                        waiting;
		std::vector<uint32_t>                        early;
		uint32_t                                     readers = 0;
		bool                                         mapped  = false;
	};
	std::unordered_map<uint64_t, Code> code;
	std::vector<uint8_t>               missing_code;
	std::vector<const ShaderModule*>   modules;
	std::vector<uint8_t>               module_failed;
	std::vector<std::string>           module_failure;
	std::unordered_map<uint64_t, std::string> refused_generics;
	std::unordered_map<uint64_t, std::string> refused_recipes;
	uint32_t                                  adding_records = 0;
	std::vector<std::pair<ManifestModule, std::vector<uint32_t>>> deferred_sampler_forms;
	std::unordered_multimap<uint64_t, uint32_t> sampler_plan_modules;
	std::unordered_set<uint64_t>       known_code;
	bool                               known_code_read = false;
	std::vector<uint8_t>               module_refused;
	enum class Hold : uint8_t { None, Held, Superseded, Released };
	std::vector<uint32_t>              module_generic;
	std::vector<Hold>                  module_hold;
	std::vector<uint32_t>              held_open;
	std::vector<uint8_t>               held_wanted;
	std::vector<std::vector<uint32_t>> generic_pipelines;
	std::vector<std::vector<uint32_t>> generic_exacts;
	std::vector<uint8_t>               pipeline_open;
	std::vector<uint8_t>               pipeline_decisions;
	enum class Outcome : uint8_t { Unknown, Created, Absent };
	static constexpr uint32_t          RestoredPipeline = ManifestNoStage - 1;
	std::vector<Outcome>               pipeline_outcome;
	std::vector<std::vector<uint32_t>> upgrade_waiters;
	std::vector<uint8_t>               upgrade_deferred;
	uint32_t                           superseded_modules   = 0;
	uint32_t                           superseded_pipelines = 0;
	std::vector<std::vector<uint32_t>> module_pipelines;
	std::vector<uint8_t>               missing_modules;
	std::vector<uint32_t>              module_rank;
	std::vector<size_t>                module_words;
	std::deque<uint32_t>               module_jobs;
	std::deque<uint32_t>               pipeline_jobs;
	struct ComputeJob {
		const ShaderModule* module;
		bool from_assets;
		bool defer_unbinaried = false;
	};
	std::deque<ComputeJob>             large_compute;
	struct RegistrationJob {
		uint64_t               hash = 0;
		std::vector<uint32_t>  code;
		ShaderRegistrationInfo registration {};
	};
	static constexpr size_t   MaxRegistrationWords          = 512;
	static constexpr size_t   MaxRegistrationQueue          = 512;
	static constexpr uint32_t MaxRegistrationCompiled       = 256;
	static constexpr size_t   MaxPendingRegStoreBytes       = 16u * 1024u * 1024u;
	static constexpr int64_t  MinRegistrationRoomBytes      = 512 * ManifestAdmission::MiB;
	static constexpr uint32_t MaxRegistrationFailureLogs    = 32;
	static constexpr auto     RegistrationForegroundCooldown = std::chrono::milliseconds(500);
	struct PendingRegStore {
		ProgramKey            key;
		std::vector<uint32_t> spirv;
		std::vector<uint32_t> plain_spirv;
	};
	std::deque<RegistrationJob>                        reg_jobs;
	std::unordered_set<uint64_t>                       reg_seen;
	std::unordered_map<uint64_t, PendingRegStore>      reg_pending_store;
	size_t                                             reg_pending_store_bytes = 0;
	std::atomic<bool>                                  has_reg_pending_store {false};
	std::chrono::steady_clock::time_point              last_foreground_activity {};
	std::condition_variable_any                        reg_done;
	uint32_t                                           reg_running        = 0;
	uint32_t                                           reg_queued         = 0;
	uint32_t                                           reg_compiled       = 0;
	uint32_t                                           reg_persisted      = 0;
	uint32_t                                           reg_skipped_cached = 0;
	uint32_t                                           reg_skipped_large  = 0;
	uint32_t                                           reg_skipped_budget = 0;
	uint32_t                                           reg_yielded        = 0;
	uint32_t                                           reg_failed         = 0;
	uint32_t                                           reg_failure_logs   = 0;
	uint32_t                                           reg_dropped_full   = 0;
	std::condition_variable_any        available;
	uint32_t                           running = 0;

	std::chrono::steady_clock::time_point start;
	std::chrono::steady_clock::time_point last_log;
	bool                                  logged_idle      = true;
	uint32_t                              built            = 0;
	uint32_t                              found            = 0;
	uint32_t                              failed           = 0;
	uint32_t                              pipelines        = 0;
	uint32_t                              pipelines_known  = 0;
	uint32_t                              pipelines_failed = 0;
	uint32_t                              generic_refused  = 0;
	uint32_t                              pipelines_skipped = 0;
	uint32_t                              pre_rasterization_requests = 0;
	uint32_t                              graphics_resolved_other = 0;
	uint32_t                              promoted_jobs     = 0;
	size_t                                restored_graphics        = 0;
	size_t                                restored_compute         = 0;
	size_t                                large_compute_enqueued   = 0;
	size_t                                restored_stage_libraries = 0;
	uint32_t                              stage_libraries_done     = 0;
	uint32_t                              compute          = 0;
	uint32_t                              compute_cached   = 0;
	uint32_t                              compute_failed   = 0;
	uint32_t                              compute_resolved_other = 0;
	uint32_t                              unsupported     = 0;
	uint32_t                              unreadable      = 0;
	uint32_t                              small_built      = 0;
	std::chrono::steady_clock::time_point last_small;
	std::atomic<uint32_t>                 dropped {0};
	uint64_t                              build_ns         = 0;
	uint64_t                              pipeline_ns      = 0;
	PrecompileMean                        module_time;
	PrecompileMean                        pipeline_time;

	std::condition_variable   workers_done;
	size_t                    workers_active     = 0;
	bool                      code_thread_active = false;
	bool                      watcher_active     = false;
	bool                      saver_active       = false;
	std::vector<std::jthread> threads;
	std::jthread              saver;

	std::filesystem::path                                   code_path;
	std::mutex                                              code_mutex;
	std::unordered_set<uint64_t>                            code_seen;
	std::deque<std::pair<uint64_t, std::vector<uint32_t>>> code_queue;
	std::condition_variable_any                             code_available;
	std::jthread                                            code_thread;
	std::atomic<bool>                                       scanning {false};

	std::condition_variable_any startup_finished;
	uint32_t startup_total = 0;
	uint32_t startup_done  = 0;
	bool startup = false;
	bool guest_released = false;
	std::string_view startup_result = "ready";
	bool checkpoint_scope = false;
	std::unordered_set<uint64_t> checkpoint_predictions;
	uint32_t checkpoint_compute_skipped = 0;
	uint32_t unbinaried_compute_deferred = 0;
	std::unordered_set<uint64_t> exact_compute_hashes;
	ManifestPromotion<GraphicsPipelineKey, GraphicsPipelineKeyHash> graphics_promotion;
	ManifestPromotion<uint64_t>                                      compute_promotion;
	uint32_t                                                         driver_waiting = 0;

	struct DeferredCompile {
		std::function<void(const std::stop_token&)> run;
		std::function<bool()>                       wanted;
		uint64_t                                    compute_module_id = 0;
		uint64_t                                    words             = 0;
		uint32_t                                    rank              = UINT32_MAX;
		bool                                        counted           = false;
		bool                                        follow_up         = false;
	};
	ManifestCompileQueue<DeferredCompile> compile_queue {
	    ManifestAdmission::PlayingDriverJobsLimit() - ManifestAdmission::PromotedDriverJobs,
	    ManifestAdmission::PromotedDriverJobs};
	uint32_t                            deferred_compiles    = 0;
	uint32_t                            deferred_unwinding   = 0;
	uint32_t                            first_use_loads      = 0;
	mutable std::mutex                  archive_tiers_mutex;
	std::unordered_map<uint64_t, uint8_t> archive_tiers;
	std::unordered_set<uint64_t>        uncached_compute;
	const std::deque<AsyncPipelineJob>* restore_jobs         = nullptr;
	bool                                defer_before_lookups = false;
	uint32_t                            active_lookups       = 0;

	struct ScopedLookup {
		ManifestState* state = nullptr;

		explicit ScopedLookup(ManifestState& target, bool already_locked = false) : state(&target) {
			if (already_locked) {
				++state->active_lookups;
			} else {
				std::scoped_lock lock(state->mutex);
				++state->active_lookups;
			}
		}

		~ScopedLookup() {
			if (state == nullptr) return;
			std::scoped_lock lock(state->mutex);
			if (state->active_lookups != 0 && --state->active_lookups == 0 && !state->compile_queue.Empty()) {
				state->available.notify_all();
			}
		}

		ScopedLookup(const ScopedLookup&)            = delete;
		ScopedLookup& operator=(const ScopedLookup&) = delete;
	};

	[[nodiscard]] bool HasPendingLookups() const {
		return defer_before_lookups &&
		       ((restore_jobs != nullptr && !restore_jobs->empty()) || !large_compute.empty() ||
		        !pipeline_jobs.empty() || active_lookups != 0);
	}

	struct TranslatingShape {
		uint32_t                                     owner = 0;
		bool                                         guest_traversal = false;
		ProgramKey                                   key;
		uint32_t                                     push_data_cursor = 0;
		std::vector<uint32_t>                        function_code;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
	};
	std::unordered_set<ProgramKey, ProgramKeyHash> translating_programs;
	std::unordered_map<ProgramKey, std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan>, ProgramKeyHash>
	                              translated_plans;
	std::unordered_map<ProgramKey, std::shared_ptr<const ShaderRecompiler::IR::ResourcePlan>, ProgramKeyHash>
	                              failed_plans;
	std::vector<TranslatingShape> translating_shapes;

	void Defer(DeferredCompile job) {
		std::scoped_lock lock(mutex);
		if (job.follow_up) {
			job.counted = false;
			++restored_stage_libraries;
		} else {
			job.counted = !std::exchange(t_manifest_deferred, true);
			if (job.counted && t_manifest_work_result != nullptr && !t_manifest_work_result->deferred_unwinding) {
				++deferred_unwinding;
				t_manifest_work_result->deferred_unwinding = true;
			}
		}
		++deferred_compiles;
		compile_queue.Push(std::move(job));
		available.notify_all();
	}

	[[nodiscard]] std::optional<size_t> NextWantedCompile() const {
		const bool any_wanted = graphics_promotion.WantedCount() + compute_promotion.WantedCount() != 0;
		return compile_queue.NextWanted(any_wanted, [](const DeferredCompile& job) { return job.wanted && job.wanted(); });
	}

	[[nodiscard]] std::optional<size_t> NextBackgroundCompile() const {
		if (admission.Playing()) {
			return compile_queue.NextBackground(false, [](const DeferredCompile& a, const DeferredCompile& b) {
				return a.rank != b.rank ? a.rank < b.rank : a.words < b.words;
			});
		}
		if (HasPendingLookups()) return std::nullopt;
		return compile_queue.NextBackground(true, [](const DeferredCompile& a, const DeferredCompile& b) {
			return a.rank != b.rank ? a.rank < b.rank : a.words > b.words;
		});
	}

	std::optional<ManifestStartupWait> startup_wait;
	ManifestAdmission                     admission;
	std::condition_variable_any           admission_changed;
	uint64_t                              admission_epoch = 0;
	bool                                  admission_closed = false;
	bool                                  memory_blocked   = false;
	bool                                  memory_refused   = false;
	std::chrono::steady_clock::time_point next_admission_sample;
	std::chrono::steady_clock::time_point next_admission_log;
	std::chrono::steady_clock::time_point next_file_reclaim;
	ManifestCpuCounters                   cpu_counters;
	uint32_t                              logged_modules   = 0;
	uint32_t                              logged_pipelines = 0;

	bool BulkWarmupActive() const {
		return startup || !known_code_read || scanning.load(std::memory_order_acquire) || !module_jobs.empty() ||
		       !pipeline_jobs.empty() || !large_compute.empty() || !compile_queue.Empty() || running > 1;
	}

	void FinishStartup(std::string_view result) {
		startup        = false;
		startup_result = result;
		startup_finished.notify_all();
		available.notify_all();
		const auto now = std::chrono::steady_clock::now();
		const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
		ManifestLog("[kyty-startup] manifest_release monotonic_ns={} result={} elapsed_s={:.2f} jobs_finished={} jobs_total={}",
		            timestamp, result, Seconds(now - start), startup_done, startup_total);
	}

	void PlayInBackground() {
		if (admission.Playing()) return;
		admission.SetPlaying(true);
		++admission_epoch;
		admission_changed.notify_all();
		available.notify_all();
	}

	void ReleaseGuest(std::string_view reason) {
		if (guest_released) return;
		guest_released = true;
		PlayInBackground();
		startup_finished.notify_all();
		const auto now = std::chrono::steady_clock::now();
		const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
		ManifestLog("[kyty-startup] guest_released monotonic_ns={} reason={} elapsed_s={:.2f} jobs_finished={} jobs_total={}",
		            timestamp, reason, Seconds(now - start), startup_done, startup_total);
	}

	void SampleAdmission(std::chrono::steady_clock::time_point now) {
		if (now < next_admission_sample) return;
		next_admission_sample = now + std::chrono::milliseconds(250);
		if (const auto sample = ReadAdmissionSample(cpu_counters, now)) admission.Sample(now, *sample);
		const bool blocked = std::exchange(memory_refused, false);
		if (blocked != memory_blocked) {
			memory_blocked = blocked;
			startup_finished.notify_all();
		}
		++admission_epoch;
		admission_changed.notify_all();
		LogAdmission(now);
	}

	void LogAdmission(std::chrono::steady_clock::time_point now) {
		if (now < next_admission_log) return;
		next_admission_log    = now + std::chrono::minutes(1);
		const auto finished   = admission.TakeFinished();
		const auto modules    = std::exchange(logged_modules, built);
		const auto created    = pipelines + compute;
		const auto previous   = std::exchange(logged_pipelines, created);
		if (admission.Running() == 0 && finished.driver == 0 && finished.light == 0) return;
		const auto& sample = admission.LastSample();
		const auto  gib    = [](uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(ManifestAdmission::GiB); };
		ManifestLog("Pipeline manifest: concurrency {} of {} (CPU cap {}, {:.1f} of {} CPUs busy elsewhere), {:.1f} GiB available "
		            "of {:.1f}, reserve {:.1f}, committed {:.1f}, in use by compilations {:.1f}, {:.1f} KiB per SPIR-V word{}{}; "
		            "last minute: {} driver compilations, {} translations, {} modules, {} pipelines",
		            admission.Running(), admission.Limit(), admission.CpuCap(), admission.OtherBusyCpus(), sample.cpus,
		            gib(sample.available), gib(sample.total), gib(admission.Reserve()), gib(admission.Committed()),
		            gib(admission.Usage()), admission.BytesPerWord() / 1024.0, memory_blocked ? ", waiting for memory" : "",
		            admission.Playing() ? fmt::format(", driver compilations at most {} ({} for startup jobs nobody waits for) and "
		                                              "{} SPIR-V words while the title runs",
		                                              ManifestAdmission::PlayingDriverJobsLimit(),
		                                              ManifestAdmission::PlayingDriverJobsLimit() -
		                                                  ManifestAdmission::PromotedDriverJobs,
		                                              ManifestAdmission::PlayingDriverWordsLimit())
		                                : std::string {},
		            finished.driver, finished.light, built - modules, created - previous);
	}

	enum class Source { Manifest, Runtime, AwaitedRuntime, Optimization };

	CompilationTicket Admit(const std::stop_token& stop, size_t words, bool driver, Source source = Source::Manifest,
	                        const std::function<bool()>& wanted = {}, bool* deferred = nullptr) {
		std::unique_lock lock(mutex);
		const auto since      = std::chrono::steady_clock::now();
		const auto caller     = std::this_thread::get_id();
		const bool awaited    = source == Source::AwaitedRuntime;
		const bool foreground = awaited || source == Source::Runtime;
		bool       urgent     = false;
		bool       parked     = false;
		if (foreground) {
			last_foreground_activity = since;
			admission.NoteForegroundWaiting(true);
		}
		const auto unpark = [&] {
			if (!std::exchange(parked, false)) return;
			--driver_waiting;
			available.notify_all();
		};
		const auto leave = [&] {
			if (foreground) {
				last_foreground_activity = std::chrono::steady_clock::now();
				admission.NoteForegroundWaiting(false);
				if (!reg_jobs.empty() && reg_running == 0) available.notify_one();
			}
			if (urgent) admission.NotePromotedWaiting(false);
			unpark();
			admission.Withdraw(caller);
			++admission_epoch;
			admission_changed.notify_all();
		};
		while (!stop.stop_requested() && (source != Source::Manifest || !admission_closed)) {
			if (!urgent && wanted && wanted()) {
				urgent = true;
				admission.NotePromotedWaiting(true);
				admission.Withdraw(caller);
				unpark();
			}
			if (deferred != nullptr && !urgent && (admission.Playing() || (driver && HasPendingLookups()))) {
				*deferred = true;
				leave();
				return {};
			}
			const auto now = std::chrono::steady_clock::now();
			SampleAdmission(now);
			const auto ticket = source == Source::Optimization ? admission.AdmitOptimization(now, words)
			                    : awaited    ? admission.AdmitAwaitedForeground(now, words, caller, since)
			                    : foreground ? admission.AdmitForeground(now, words, driver, caller, since)
			                    : urgent     ? admission.AdmitPromoted(now, words, driver, caller, since)
			                                 : admission.Admit(now, words, driver, caller, since);
			if (ticket) {
				leave();
				if (urgent) {
					++promoted_jobs;
#if defined(ANYPS5_KYTY)
					SetPipelineWorkSource(PipelineWorkSource::Promoted);
#endif
				}
				return {this, *ticket};
			}
			const auto refusal = admission.LastRefusal();
			if (refusal == ManifestAdmission::Refusal::Closed) break;
			if (refusal == ManifestAdmission::Refusal::Driver && !parked && !urgent) {
				parked = true;
				++driver_waiting;
			}
			if (refusal == ManifestAdmission::Refusal::Memory && source != Source::Optimization) {
				memory_refused = true;
				const auto needed = admission.Estimate(words, driver) + ManifestAdmission::LoneMargin;
				if (admission.Running() == 0 && admission.LastSample().available < needed && now >= next_file_reclaim) {
					next_file_reclaim = now + std::chrono::seconds(5);
					lock.unlock();
					Common::ReclaimColdGroupFiles(needed);
					lock.lock();
					continue;
				}
			}
			const auto epoch = admission_epoch;
			admission_changed.wait_until(lock, stop, next_admission_sample, [&] { return admission_epoch != epoch; });
		}
		leave();
		return {};
	}

	[[nodiscard]] bool ForegroundRecentlyActive(std::chrono::steady_clock::time_point now) const {
		return admission.Playing() && last_foreground_activity != std::chrono::steady_clock::time_point {} &&
		       now < last_foreground_activity + RegistrationForegroundCooldown;
	}

	[[nodiscard]] bool ForegroundBusyLocked(std::chrono::steady_clock::time_point now) const {
		return admission.ForegroundWaiting() != 0 || admission.ForegroundRunning() != 0 ||
		       admission.PromotedWaiting() != 0 || HasPendingLookups() || ForegroundRecentlyActive(now);
	}

	CompilationTicket AdmitRegistration(const std::stop_token& stop, size_t words, bool driver) {
		std::unique_lock lock(mutex);
		if (stop.stop_requested() || admission_closed) return {};
		const auto now = std::chrono::steady_clock::now();
		SampleAdmission(now);
		if (ForegroundBusyLocked(now)) {
			return {};
		}
		if (admission.LastSample().total != 0 &&
		    admission.Room() < static_cast<int64_t>(admission.Estimate(words, driver) + MinRegistrationRoomBytes)) {
			return {};
		}
		const auto caller = std::this_thread::get_id();
		const auto ticket = driver ? admission.AdmitOptimization(now, words)
		                           : admission.Admit(now, words, false, caller, now);
		if (!ticket) {
			return {};
		}
		return {this, *ticket};
	}

	void Release(uint64_t ticket) {
		std::scoped_lock lock(mutex);
		const bool       had_fg = admission.ForegroundRunning() != 0;
		admission.Finish(ticket);
		if (had_fg && admission.ForegroundRunning() == 0) {
			last_foreground_activity = std::chrono::steady_clock::now();
		}
		++admission_epoch;
		admission_changed.notify_all();
		if (!reg_jobs.empty() && reg_running == 0) {
			available.notify_one();
		}
	}

	void CloseAdmission() {
		std::scoped_lock lock(mutex);
		admission_closed = true;
		++admission_epoch;
		admission_changed.notify_all();
		available.notify_all();
		reg_done.notify_all();
	}

	std::array<const ShaderModule*, 4> PipelineStages(const ManifestPipeline& pipeline) const {
		std::array<const ShaderModule*, 4> stages {};
		for (size_t i = 0; i < stages.size(); ++i) {
			if (pipeline.stages[i] != ManifestPipeline::NoStage) stages[i] = modules[pipeline.stages[i]];
		}
		if (pipeline.plain_pixel && stages[3] != nullptr && stages[3]->plain != nullptr) stages[3] = stages[3]->plain.get();
		return stages;
	}

	std::optional<AsyncPipelineJob> GraphicsJob(const ManifestPipeline& pipeline) const {
		AsyncPipelineJob job {.key = pipeline.key, .stages = PipelineStages(pipeline)};
		if (job.stages[0] == nullptr) return std::nullopt;
		for (size_t i = 0; i < job.stages.size(); ++i) {
			const auto* stage = job.stages[i];
			if (pipeline.stages[i] != ManifestPipeline::NoStage && stage == nullptr) return std::nullopt;
			job.key.stage_ids[i] = stage != nullptr ? stage->id : 0;
		}
		return job;
	}

#if defined(ANYPS5_KYTY)
	static void PrioritizeRestoredCompute(std::deque<AsyncPipelineJob>& jobs) {
		if (!ShaderRecompiler::IR::GenericComputeVariants() || !ShaderRecompiler::IR::SharesEmptyBuffers()) return;
		std::unordered_map<const ShaderRecompiler::IR::ResourcePlan*, std::vector<AsyncPipelineJob*>> programs;
		for (auto& job: jobs) {
			if (job.compute && job.module->plan != nullptr) programs[job.module->plan].push_back(&job);
		}
		for (const auto& group: programs | std::views::values) {
			if (group.size() < 2) continue;
			std::vector<const ShaderModule*> order;
			order.reserve(group.size());
			std::ranges::transform(group, std::back_inserter(order),
			                       [](const AsyncPipelineJob* job) { return job->module; });
			std::ranges::stable_partition(order, [&](const ShaderModule* module) {
				return std::ranges::none_of(group, [&](const AsyncPipelineJob* candidate) {
					return CanCoverEmptyComputePipeline(*module, *candidate->module);
				});
			});
			for (size_t i = 0; i < group.size(); i++) group[i]->module = order[i];
		}
	}
#endif

	void TakeModuleCode(uint32_t index, std::shared_ptr<const std::vector<uint32_t>>& front,
	                    std::shared_ptr<const std::vector<uint32_t>>& back) {
		const auto& module = warm_modules[index];
		for (auto [hash, words]: {std::pair {module.code_hash, &front}, std::pair {module.back_hash, &back}}) {
			if (hash == 0) continue;
			auto& entry = code.at(hash);
			*words      = entry.words;
			if (--entry.readers == 0) entry.words = nullptr;
		}
	}

	void QueueModule(uint32_t index) {
		const auto& module = warm_modules[index];
		const auto words = [this](uint64_t hash) {
			return hash != 0 ? code.at(hash).words->size() : size_t {0};
		};
		module_words[index] = words(module.code_hash) + words(module.back_hash);
		const auto priority = [this](uint32_t i) { return std::pair {module_rank[i], module_words[i]}; };
		module_jobs.insert(std::upper_bound(module_jobs.begin(), module_jobs.end(), priority(index),
		                                    [&](const auto& value, uint32_t job) { return value < priority(job); }),
		                   index);
	}

	[[nodiscard]] uint32_t PipelineRank(uint32_t index) const {
		uint32_t rank = 0;
		for (const auto stage: warm_pipelines[index].stages) {
			if (stage != ManifestPipeline::NoStage) {
				rank = std::max(rank, module_rank[stage]);
			}
		}
		return rank;
	}

	void QueuePipeline(uint32_t index) {
		const auto words = [this](uint32_t pipeline) {
			uint64_t total = 0;
			for (const auto stage: warm_pipelines[pipeline].stages) {
				if (stage != ManifestPipeline::NoStage && modules[stage] != nullptr) {
					total += modules[stage]->spirv_words;
				}
			}
			return total;
		};
		const auto key = std::pair {PipelineRank(index), words(index)};
		pipeline_jobs.insert(
		    std::upper_bound(pipeline_jobs.begin(), pipeline_jobs.end(), key,
		                     [&](const std::pair<uint32_t, uint64_t>& value, uint32_t job) {
			                     const auto rank = PipelineRank(job);
			                     return value.first != rank ? value.first < rank
			                                                : value.second > words(job);
		                     }),
		    index);
	}

	[[nodiscard]] uint32_t ModulesDone() const { return built + found + failed + generic_refused + superseded_modules; }

	[[nodiscard]] uint32_t PipelinesDone() const {
		return pipelines + pipelines_known + pipelines_failed + pipelines_skipped + superseded_pipelines +
		       pre_rasterization_requests + graphics_resolved_other;
	}

	[[nodiscard]] bool Runnable(uint32_t index) const {
		return module_hold[index] != Hold::Held && module_hold[index] != Hold::Superseded;
	}

	[[nodiscard]] bool GenericDecided(uint32_t generic) const {
		return modules[generic] != nullptr || module_failed[generic] != 0 || module_refused[generic] != 0;
	}

	struct Upgrade {
		bool     superseded = false;
		uint32_t pending    = ManifestNoStage;
	};

	[[nodiscard]] std::array<uint32_t, 4> UpgradedStages(const ManifestPipeline& pipeline) const {
		return GenericStageUpgrade(pipeline.stages, module_generic,
		                           [&](uint32_t generic) { return modules[generic] != nullptr; });
	}

	[[nodiscard]] Upgrade UpgradeOf(const ManifestPipeline& pipeline) const {
		const auto upgraded = UpgradedStages(pipeline);
		if (upgraded == pipeline.stages) return {};
		auto replaced   = pipeline;
		replaced.stages = upgraded;
		const auto slot = warm_pipeline_slots.find(ManifestPipelineIdentity(replaced));
		if (slot == warm_pipeline_slots.end()) return {};
		if (slot->second == RestoredPipeline) return {.superseded = true};
		switch (pipeline_outcome[slot->second]) {
			case Outcome::Created: return {.superseded = true};
			case Outcome::Unknown: return {.pending = slot->second};
			case Outcome::Absent: break;
		}
		return {};
	}

	void ResolvePipeline(uint32_t index, bool created) {
		if (index >= pipeline_outcome.size() || pipeline_outcome[index] != Outcome::Unknown) return;
		pipeline_outcome[index] = created ? Outcome::Created : Outcome::Absent;
		const auto waiters      = std::exchange(upgrade_waiters[index], {});
		for (const auto waiting: waiters) {
			if (--pipeline_open[waiting] == 0) SettleDecidedPipeline(waiting);
		}
		if (!waiters.empty()) available.notify_all();
	}

	void ResolveIfSettled(uint32_t index) {
		const auto missing = missing_modules[index];
		if (missing == ManifestPipelineSkipped || missing == ManifestPipelineFailed) ResolvePipeline(index, false);
	}

	void ReviveExact(uint32_t exact) {
		module_hold[exact] = Hold::Held;
		--superseded_modules;
		if (startup && startup_done != 0) --startup_done;
		const auto& module = warm_modules[exact];
		for (const auto hash: {module.code_hash, module.back_hash}) {
			if (hash == 0) continue;
			auto& entry = code[hash];
			++entry.readers;
			if ((entry.mapped && entry.words != nullptr) || std::ranges::find(entry.waiting, exact) != entry.waiting.end()) {
				continue;
			}
			entry.mapped = false;
			entry.waiting.push_back(exact);
			++missing_code[exact];
		}
	}

	void DecideExact(uint32_t exact) {
		if (module_hold[exact] != Hold::Held || held_open[exact] != 0) return;
		const auto generic = module_generic[exact];
		if (!GenericDecided(generic)) return;
		if (modules[generic] == nullptr || held_wanted[exact] != 0) {
			module_hold[exact] = Hold::Released;
			if (missing_code[exact] == 0) QueueModule(exact);
			return;
		}
		module_hold[exact] = Hold::Superseded;
		++superseded_modules;
		if (startup) ++startup_done;
		const auto& module = warm_modules[exact];
		for (const auto hash: {module.code_hash, module.back_hash}) {
			if (hash == 0) continue;
			auto& entry = code.at(hash);
			if (entry.readers != 0 && --entry.readers == 0) entry.words = nullptr;
		}
	}

	void WaitForUpgrade(uint32_t index, uint32_t upgrade) {
		++pipeline_open[index];
		upgrade_waiters[upgrade].push_back(index);
		if (std::exchange(upgrade_deferred[index], 1) != 0) return;
		const auto& pipeline = warm_pipelines[index];
		const auto  upgraded = UpgradedStages(pipeline);
		for (size_t slot = 0; slot < pipeline.stages.size(); ++slot) {
			const auto stage = pipeline.stages[slot];
			if (stage == ManifestPipeline::NoStage || module_hold[stage] != Hold::Held || upgraded[slot] != stage) continue;
			--held_open[stage];
			held_wanted[stage] = 1;
			DecideExact(stage);
		}
	}

	void SettleDecidedPipeline(uint32_t index) {
		const auto& pipeline = warm_pipelines[index];
		const auto  upgrade  = UpgradeOf(pipeline);
		if (upgrade.pending != ManifestNoStage) {
			WaitForUpgrade(index, upgrade.pending);
			return;
		}
		const bool superseded = upgrade.superseded;
		const auto upgraded   = UpgradedStages(pipeline);
		for (size_t slot = 0; slot < pipeline.stages.size(); ++slot) {
			const auto stage = pipeline.stages[slot];
			if (stage == ManifestPipeline::NoStage || module_hold[stage] != Hold::Held) continue;
			if (upgrade_deferred[index] != 0 && upgraded[slot] == stage) continue;
			--held_open[stage];
			if (!superseded) held_wanted[stage] = 1;
			DecideExact(stage);
		}
		auto& missing = missing_modules[index];
		if (superseded) {
			if (SettleManifestStage(missing, ManifestStage::Refused).skipped > 0) {
				++superseded_pipelines;
				if (startup) ++startup_done;
			}
			ResolvePipeline(index, false);
			return;
		}
		for (uint8_t i = 0; i < pipeline_decisions[index]; ++i) {
			if (SettleManifestStage(missing, ManifestStage::Built).queue) QueuePipeline(index);
		}
		ResolveIfSettled(index);
	}

	void DecideGeneric(uint32_t generic) {
		for (const auto index: std::exchange(generic_pipelines[generic], {})) {
			if (--pipeline_open[index] == 0) SettleDecidedPipeline(index);
		}
		for (const auto exact: std::exchange(generic_exacts[generic], {})) DecideExact(exact);
	}
};

PipelineCache::CompilationTicket::~CompilationTicket() {
	Reset();
}

void PipelineCache::CompilationTicket::Reset() {
	if (m_state != nullptr) std::exchange(m_state, nullptr)->Release(m_ticket);
}

PipelineCache::CompilationTicket PipelineCache::AdmitWorker(const std::stop_token& stop, size_t words, bool driver,
                                                           bool awaited) {
	return m_manifest->Admit(stop, words, driver, awaited ? ManifestState::Source::AwaitedRuntime
	                                                      : ManifestState::Source::Runtime);
}

PipelineCache::CompilationTicket PipelineCache::AdmitOptimization(const std::stop_token& stop, size_t words) {
	return m_manifest->Admit(stop, words, true, ManifestState::Source::Optimization);
}

void PipelineCache::ManifestStateDeleter::operator()(ManifestState* state) const {
	delete state;
}

struct PipelineCache::UseOrder {
	static constexpr std::string_view Header  = "# kyty shader use order v1";
	static constexpr uintmax_t        MaxSize = 4u << 20u;
	static constexpr auto             StartupWindow = std::chrono::seconds(60);

	std::unordered_map<uint64_t, uint32_t> rank;
	uint32_t                               startup = 0;
	bool                                   valid = false;
	std::optional<std::chrono::steady_clock::time_point> first_use;
	bool                                                 window_written = false;

	std::filesystem::path        path;
	std::mutex                   mutex;
	std::unordered_set<uint64_t> noted;
	std::string                  pending;
	bool                         session_started = false;
	std::mutex                   mapped_mutex;
	std::unordered_set<uint64_t> mapped;
	std::jthread                 writer;

	void Write() {
		std::string lines;
		{
			std::scoped_lock lock(mutex);
			lines.swap(pending);
			if (!window_written && first_use && std::chrono::steady_clock::now() - *first_use >= StartupWindow) {
				lines += "W\n";
				window_written = true;
			}
		}
		if (lines.empty()) {
			return;
		}
		Common::File::CreateDirectories(path.parent_path());
		std::ofstream file(path, std::ios::binary | std::ios::app);
		if (!session_started) {
			if (file.tellp() == std::streampos(0)) {
				file << Header << '\n';
			}
			file << "S\nT\n";
			session_started = true;
		}
		file << lines;
	}
};

void PipelineCache::UseOrderDeleter::operator()(UseOrder* order) const {
	order->writer = {};
	delete order;
}

void PipelineCache::OpenUseOrder(const std::filesystem::path& path, bool read_only) {
	m_use_order.reset(new UseOrder());
	auto& order = *m_use_order;
	order.path  = path;
	std::vector<std::vector<uint64_t>> sessions;
	std::vector<size_t>                windows;
	std::vector<bool>                  timed;
	const auto                         bytes = ReadFile(path);
	const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	const bool has_header = text.size() > UseOrder::Header.size() && text.starts_with(UseOrder::Header) &&
	                        text[UseOrder::Header.size()] == '\n';
	order.valid = has_header;
	if (has_header) {
		for (const auto line: Split(text, '\n')) {
			if (line == "S") {
				sessions.emplace_back();
				windows.push_back(SIZE_MAX);
				timed.push_back(false);
			} else if (line == "T") {
				if (!sessions.empty()) timed.back() = true;
			} else if (line == "W") {
				if (!sessions.empty() && windows.back() == SIZE_MAX) windows.back() = sessions.back().size();
			} else if (uint64_t hash = 0;
			           !sessions.empty() && line.size() == 16 && ParseNumber(line, hash, 16)) {
				sessions.back().push_back(hash);
			} else if (!line.empty() && line != UseOrder::Header) {
				order.valid = false;
			}
		}
	}
	for (size_t i = sessions.size(); i-- > 0;) {
		if (!sessions[i].empty()) {
			order.startup = timed[i] ? static_cast<uint32_t>(std::min(windows[i], sessions[i].size())) : 0u;
			break;
		}
	}
	std::vector<uint64_t> programs;
	for (const auto& session: sessions | std::views::reverse) {
		for (const auto hash: session) {
			if (order.rank.try_emplace(hash, static_cast<uint32_t>(programs.size())).second) {
				programs.push_back(hash);
			}
		}
	}
	if (!read_only && bytes.size() > UseOrder::MaxSize) {
		std::string out = fmt::format("{}\nS\nT\n", UseOrder::Header);
		for (size_t i = 0; i < programs.size(); i++) {
			if (i == order.startup) out += "W\n";
			out += fmt::format("{:016x}\n", programs[i]);
		}
		auto temporary = path;
		temporary += ".tmp";
		{
			std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
			file << out;
		}
		std::error_code error;
		std::filesystem::rename(temporary, path, error);
	}
	if (!programs.empty()) {
		ManifestLog("Pipeline manifest: the {} shaders used in {} earlier sessions go first, {} of them in the "
		            "first minute of the last one ({})",
		            programs.size(), sessions.size(), order.startup, Common::PathToString(path));
	}
	if (read_only) return;
	order.writer = std::jthread([&order](const std::stop_token& stop) {
		constexpr auto Period = std::chrono::seconds(2);
		auto           next   = std::chrono::steady_clock::now() + Period;
		while (!stop.stop_requested()) {
			std::this_thread::sleep_for(std::chrono::milliseconds(250));
			if (std::chrono::steady_clock::now() >= next) {
				order.Write();
				next = std::chrono::steady_clock::now() + Period;
			}
		}
		order.Write();
	});
}

void PipelineCache::NoteUse(Pipeline& pipeline, std::span<const ShaderModule* const> stages) {
	pipeline.use_noted = true;
	FlushRegistrationStore(stages);
	if (m_use_order == nullptr) {
		return;
	}
	auto&            order = *m_use_order;
	std::scoped_lock lock(order.mutex);
	for (const auto* stage: stages) {
		if (stage != nullptr && order.noted.insert(stage->info.shader_hash).second) {
			order.pending += fmt::format("{:016x}\n", stage->info.shader_hash);
			if (!order.first_use) order.first_use = std::chrono::steady_clock::now();
		}
	}
}

#if defined(ANYPS5_KYTY)
bool PipelineCache::StartupStages(std::span<const ShaderModule* const> stages) const {
	if (m_use_order == nullptr) return true;
	for (const auto* stage: stages) {
		if (stage == nullptr) continue;
		const auto found = m_use_order->rank.find(stage->info.shader_hash);
		if (found == m_use_order->rank.end() || found->second >= m_use_order->startup) return false;
	}
	return true;
}

bool PipelineCache::TakeReleasedGraphics(const GraphicsPipelineKey& key) {
	std::scoped_lock lock(m_async_mutex);
	return m_released_graphics.erase(key) != 0;
}

bool PipelineCache::TakeReleasedCompute(uint64_t module_id) {
	std::scoped_lock lock(m_async_mutex);
	m_released_compute_modules.erase(module_id);
	return m_released_compute.erase(module_id) != 0;
}

void PipelineCache::NoteReleasedReuse(bool reused, const char* kind, uint64_t key) {
	if (reused) {
		MemoryTelemetry::released_reused.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	MemoryTelemetry::released_missed.fetch_add(1, std::memory_order_relaxed);
	ManifestLog("[kyty-startup] released_pipeline_missed kind={} key={:016x}", kind, key);
}

size_t PipelineCache::ReleaseCachedReadyPipelines() {
	std::vector<Pipeline> released;
	{
		std::scoped_lock lock(m_async_mutex);
		for (const auto& key: m_cached_ready_graphics) {
			if (auto node = m_async_ready.extract(key); !node.empty()) {
				released.push_back(node.mapped());
				m_released_graphics.insert(key);
			}
		}
		for (const auto id: m_cached_ready_compute) {
			if (auto node = m_async_ready_compute.extract(id); !node.empty()) {
				released.push_back(node.mapped());
				m_released_compute.insert(id);
			}
		}
		m_cached_ready_graphics.clear();
		m_cached_ready_compute.clear();
	}
	for (auto& pipeline: released) DestroyPreparedPipeline(pipeline);
	MemoryTelemetry::released_pressure.fetch_add(released.size(), std::memory_order_relaxed);
	return released.size();
}
#endif

void PipelineCache::DestroyPreparedPipeline(Pipeline& pipeline) const {
	MemoryTelemetry::Destroy(m_graphics.device, pipeline.pipeline);
	m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	DescriptorHeap::UnregisterLayout(pipeline.descriptor_set_layout);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	DescriptorHeap::UnregisterLayout(pipeline.fragment_set_layout);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
	pipeline = {};
}

uint32_t PipelineCache::UseRank(uint64_t program_hash) const {
	bool    is_mapped = false;
	uint8_t tier      = 255u;
	if (m_use_order != nullptr) {
		if (const auto found = m_use_order->rank.find(program_hash); found != m_use_order->rank.end()) {
			return ResolveProgramUseRank(true, found->second, false, 255u, MappedRank, ArchiveRankBase, NoRank);
		}
		std::scoped_lock lock(m_use_order->mapped_mutex);
		is_mapped = m_use_order->mapped.contains(program_hash);
	}
	if (!is_mapped && m_manifest != nullptr) {
		std::scoped_lock lock(m_manifest->archive_tiers_mutex);
		if (const auto found = m_manifest->archive_tiers.find(program_hash);
		    found != m_manifest->archive_tiers.end()) {
			tier = found->second;
		}
	}
	return ResolveProgramUseRank(false, 0u, is_mapped, tier, MappedRank, ArchiveRankBase, NoRank);
}

void PipelineCache::DecideRuntimeStrides(std::span<PipelineManifest*> manifests) {
	std::unordered_set<uint64_t> listed;
	std::unordered_set<uint64_t> runtime;
	for (const auto* manifest: manifests) {
		for (const auto& module: manifest->modules) {
			if (module.stage != ShaderType::Compute) {
				continue;
			}
			const auto hash = module.ProgramHash();
			const bool has_baked_stride = std::ranges::any_of(module.specialization.buffers, [](const auto& buffer) {
				return buffer.indirect_root == ShaderRecompiler::IR::BufferResource::NoIndirectBuffer &&
				       !buffer.zero_stride_oob && (buffer.packed_stride & (1u << 14u)) == 0u &&
				       buffer.packed_stride != 0u && !ShaderRecompiler::IR::HasRuntimeStride(buffer.packed_stride);
			});
			if (has_baked_stride) {
				listed.insert(hash);
			}
			if (std::ranges::any_of(module.specialization.buffers, [](const auto& buffer) {
				    return ShaderRecompiler::IR::HasRuntimeStride(buffer.packed_stride);
			    })) {
				runtime.insert(hash);
			}
		}
	}
	const Common::ScopedLock lock(m_baked_stride_mutex);
	for (const auto hash: listed) {
		if (!runtime.contains(hash)) {
			m_baked_stride_programs.insert(hash);
		}
	}
}

const ShaderModule* PipelineCache::FindCompiledModule(
    const ProgramKey& key, const ShaderRecompiler::IR::ResourceSpecialization& specialization,
    uint32_t push_data_cursor, bool generic_graphics, std::span<const uint32_t> function_code) const {
	const auto entry = m_program_cache.find(key);
	if (entry == m_program_cache.end()) {
		return nullptr;
	}
	if (generic_graphics) return entry->second.GenericModule(push_data_cursor);
	for (const auto& module: entry->second.modules) {
		const auto& layout = module.info.bindings;
#if defined(ANYPS5_KYTY)
		const bool same = module.specialization == specialization ||
		                  (!module.shared_variant && ShaderRecompiler::IR::SharesEmptyBuffers() &&
		                   ShaderRecompiler::IR::SameModuleCode(*entry->second.resource_plan, specialization,
		                                                        module.specialization));
#else
		const bool same = module.specialization == specialization;
#endif
		if (std::ranges::equal(module.function_code, function_code) && same &&
		    layout.push_data_start_dword == ShaderRecompiler::IR::PushData::StartFor(
		                                        push_data_cursor, layout.ShaderDataDwords())) {
			return &module;
		}
	}
	return nullptr;
}

#if defined(ANYPS5_KYTY)
std::string PipelineCache::StartupRefusal(uint64_t program, bool generic) const {
	if (m_manifest == nullptr) return {};
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	const auto&      refusals = generic ? state.refused_generics : state.refused_recipes;
	const auto       found    = refusals.find(program);
	return found != refusals.end() ? found->second : std::string {};
}

int PipelineCache::KnownProgram(uint64_t program) const {
	if (m_manifest == nullptr) return -1;
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	if (state.known_code.contains(program) ||
	    std::ranges::any_of(state.warm_modules, [&](const ManifestModule& module) { return module.ProgramHash() == program; })) {
		return 1;
	}
	if (!state.known_code_read) return -1;
	return state.known_code.empty() ? ProgramWaitFacts::CodeStoreEmpty : 0;
}
#endif

PipelineCache::ProgramKey PipelineCache::ManifestProgramKey(const ManifestModule& record, bool guest_traversal,
                                                          const ShaderComputeInputInfo* compute_input) {
	return ManifestShaderProgramKey(record, guest_traversal, compute_input);
}

std::string PipelineCacheTitleStem(const std::string& title) {
	std::string version;
	Loader::SystemContentParamSfoGetString("APP_VER", &version);
	return SafeFileName(version.empty() ? title : title + "_" + version);
}

namespace {

std::filesystem::path ManifestAssetFolder() {
	if (const char* base = SDL_GetBasePath(); base != nullptr) {
		return Common::PathFromUtf8(base) / "assets" / "pipelines";
	}
	return {};
}

}

static std::filesystem::path ResolveAutoPrecookAppRoot(const std::filesystem::path&           cache_dir,
                                                       const std::string&                     stem,
                                                       std::span<const std::filesystem::path> folders) {
	if (!Config::AutoPrecookEnabled() || !Config::PipelineManifestEnabled() || !Config::ShaderCacheEnabled() ||
	    Config::PipelineManifestRecord() || stem.empty()) {
		return {};
	}
	auto root = LibKernel::FileSystem::GetRealFilename("/app0");
	if (!root.empty()) {
		return root;
	}
	const auto has_seed = [&](const std::filesystem::path& folder) {
		if (folder.empty()) return false;
		return HasValidManifestHeader(folder / (stem + ".compute.kpm")) ||
		       HasValidManifestHeader(folder / (stem + ".shared.kpm"));
	};
	if (has_seed(cache_dir) || std::ranges::any_of(folders, has_seed)) {
		return {};
	}
	const auto is_nonempty = [](const std::filesystem::path& p) {
		std::error_code ec;
		return std::filesystem::is_regular_file(p, ec) && !ec && std::filesystem::file_size(p, ec) > 0 && !ec;
	};
	if (HasValidManifestHeader(cache_dir / (stem + ".kpm")) && is_nonempty(cache_dir / (stem + ".code"))) {
		return {};
	}
	for (uint32_t tries = 0; tries < 25; ++tries) {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
		root = LibKernel::FileSystem::GetRealFilename("/app0");
		if (!root.empty()) {
			return root;
		}
	}
	return {};
}

bool PipelineCache::HasStartupPipelineData() {
	const auto store = ShaderStorePath();
	std::error_code error;
	if (!store.empty() && std::filesystem::file_size(store, error) > 0 && !error) return true;
	if (!Config::PipelineManifestEnabled()) return false;
	const auto title = PipelineCacheTitleId();
	if (title.empty()) return false;
	const auto stem = PipelineCacheTitleStem(title);
	const auto assets = ManifestAssetFolder();
	std::vector<std::filesystem::path> folders;
	if (!assets.empty()) folders.push_back(assets);
	folders.push_back(PipelineCacheDirectory());
	if (!FindManifestFiles(folders, title, stem).empty()) return true;
	const auto app_root = ResolveAutoPrecookAppRoot(PipelineCacheDirectory(), stem, folders);
	return IsAutoPrecookNeeded(PipelineCacheDirectory(), stem, app_root, folders);
}

void PipelineCache::StartManifestWorkers() {
	auto&      state       = *m_manifest;
	const auto workers     = ManifestWorkerCount();
	const bool auto_needed = state.auto_precook_needed.load(std::memory_order_acquire);
	bool custom_manifest_data = false;
	if (!m_graphics.precache_manifest_dir.empty()) {
		std::scoped_lock lock(state.mutex);
		custom_manifest_data = !state.warm_modules.empty() || !state.warm_pipelines.empty() ||
		                       !m_restore_jobs.empty();
	}
	const bool waits       = Config::StartupWaitSeconds() != 0 &&
	                         (HasStartupPipelineData() || auto_needed || custom_manifest_data);
	const auto driver_workers = std::max<size_t>(m_large_manifest_workers, 1);
	const bool prefer_translation = m_large_manifest_workers > 0 && m_manifest_workers > driver_workers;
	{
		std::scoped_lock lock(state.mutex);
		state.compile_queue.SetWorkers(static_cast<uint32_t>(workers));
		if (!waits) state.PlayInBackground();
		state.startup_total =static_cast<uint32_t>(state.warm_modules.size() + state.warm_pipelines.size() +
		                                            m_restore_jobs.size());
		state.restored_graphics = std::max(
		    state.restored_graphics,
		    static_cast<size_t>(std::ranges::count_if(
		        m_restore_jobs, [](const AsyncPipelineJob& job) { return !job.compute && !job.library; })));
		if (m_compile_compute_pipelines) {
			state.restored_compute = std::max(
			    state.restored_compute,
			    static_cast<size_t>(std::ranges::count_if(m_restore_jobs, [](const AsyncPipelineJob& job) { return job.compute; })));
		}
		state.restored_stage_libraries = std::max(
		    state.restored_stage_libraries,
		    static_cast<size_t>(std::ranges::count_if(m_restore_jobs, [](const AsyncPipelineJob& job) { return job.library; })));
		const bool prepare_samplers = !state.sampler_plan_modules.empty();
		state.startup_total += prepare_samplers ? 1u : 0u;
		state.startup_done = state.found + state.superseded_modules + state.superseded_pipelines;
		state.scanning.store(!state.code.empty() || prepare_samplers || auto_needed,
		                     std::memory_order_relaxed);
		state.startup = state.startup_total != state.startup_done || auto_needed;
		if (state.startup) {
			ManifestLog("Pipeline manifest: startup with {} workers, {} jobs ({} modules restored)", workers,
			            state.startup_total, state.found);
		} else {
			state.FinishStartup(state.unsupported != 0 || state.unreadable != 0 ? "partial" : "ready");
		}
	}
	if (prefer_translation) {
		ManifestLog("Pipeline manifest: {} spare workers prefer ready module translations", workers - driver_workers);
	}
	{
		std::scoped_lock lock(state.mutex);
		for (size_t i = 0; i < workers; i++) {
			state.threads.emplace_back([this, i, driver_workers, prefer_translation](const std::stop_token& stop) {
				struct ActiveGuard {
					ManifestState& state_ref;
					~ActiveGuard() {
						{
							std::scoped_lock guard_lock(state_ref.mutex);
							--state_ref.workers_active;
						}
						state_ref.workers_done.notify_all();
					}
				};
				const ActiveGuard active_guard {*m_manifest};
				const bool allow_large = i < driver_workers;
				ManifestWorker(stop, allow_large, prefer_translation && !allow_large);
			});
			++state.workers_active;
		}
	}
}

bool PipelineCache::WantManifestGraphics(const GraphicsPipelineKey& key) {
	if (m_manifest == nullptr) return false;
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	const auto       want = state.graphics_promotion.Ask(key);
	if (want == ManifestWant::Promoted) {
		++state.admission_epoch;
		state.admission_changed.notify_all();
		state.available.notify_all();
	}
	return want != ManifestWant::Unknown;
}

bool PipelineCache::WantManifestCompute(uint64_t module_id) {
	if (m_manifest == nullptr) return false;
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	const auto       want = state.compute_promotion.Ask(module_id);
	if (want == ManifestWant::Promoted) {
		++state.admission_epoch;
		state.admission_changed.notify_all();
		state.available.notify_all();
	}
	return want != ManifestWant::Unknown;
}

std::optional<bool> PipelineCache::TakeQueuedManifestCompute(uint64_t module_id) {
	if (m_graphics.precache_rebuild_vulkan || m_manifest == nullptr || module_id == 0) return std::nullopt;
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	if (state.startup && !state.guest_released) return std::nullopt;
	auto stolen = state.compile_queue.Steal(
	    [module_id](const ManifestState::DeferredCompile& job) { return job.compute_module_id == module_id; });
	if (!stolen) return std::nullopt;
	state.compute_promotion.End(module_id);
	++state.running;
	return stolen->counted;
}

void PipelineCache::CompleteQueuedManifestCompute(bool counted, bool compiled) {
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	--state.running;
	++state.compute_resolved_other;
	if (compiled) ++state.promoted_jobs;
	if (state.startup && counted) {
		++state.startup_done;
		if (state.startup_wait) state.startup_wait->last_progress = std::chrono::steady_clock::now();
	}
	state.available.notify_all();
	FinishStartupIfIdle();
}

bool PipelineCache::ManifestStartupLoading() const {
	if (m_manifest == nullptr || !m_manifest_warm) return false;
	std::scoped_lock lock(m_manifest->mutex);
	return m_manifest->startup;
}

bool PipelineCache::LoadStartupComputeNow(const ShaderModule& module) {
	if (m_graphics.precache_rebuild_vulkan || m_manifest == nullptr || !m_manifest_warm ||
	    !m_compile_compute_pipelines || !HasShaderModule(module)) return false;
	auto& state = *m_manifest;
	{
		std::unique_lock lock(m_async_mutex);
		const auto ready = [&] {
			const auto found = m_async_ready_compute.find(module.id);
			return (found != m_async_ready_compute.end() && found->second.pipeline && found->second.pipeline_layout) ||
			       m_released_compute.contains(module.id);
		};
		if (ready()) return true;
		{
			std::scoped_lock manifest_lock(state.mutex);
			if (!state.startup || state.uncached_compute.contains(module.id)) return false;
		}
		if (m_claimed_compute.contains(module.id)) {
			const auto until = std::chrono::steady_clock::now() + FirstUseLoadWait;
			while (!m_async_stopping && m_async_pending_compute.contains(module.id)) {
				{
					std::scoped_lock manifest_lock(state.mutex);
					if (!state.compute_promotion.Holds(module.id)) return false;
					if (state.compute_promotion.Compiling(module.id)) {
						if (state.compute_promotion.Ask(module.id) == ManifestWant::Promoted) {
							++state.admission_epoch;
							state.admission_changed.notify_all();
							state.available.notify_all();
						}
						return false;
					}
				}
				const auto now = std::chrono::steady_clock::now();
				if (now >= until) return false;
				m_async_finished.wait_until(lock, std::min(until, now + std::chrono::milliseconds(10)));
			}
			return ready();
		}
		m_claimed_compute.insert(module.id);
		m_async_pending_compute.insert(module.id);
	}
	Pipeline pipeline;
	bool     hit = false;
	{
		const StallScope stall(*this, "compute-cache", module.info.shader_hash, "first-use", false);
		hit = FindComputePipeline(m_graphics, pipeline, module, m_driver_cache);
	}
	Pipeline duplicate;
	{
		std::scoped_lock lock(m_async_mutex);
		m_async_pending_compute.erase(module.id);
		m_compute_non_store_demand.erase(module.id);
		if (hit) {
			if (!m_async_ready_compute.try_emplace(module.id, pipeline).second) {
				duplicate = pipeline;
			}
		} else {
			m_claimed_compute.erase(module.id);
		}
	}
	if (duplicate.pipeline != nullptr || duplicate.pipeline_layout != nullptr ||
	    duplicate.descriptor_set_layout != nullptr || duplicate.fragment_set_layout != nullptr) {
		DestroyPreparedPipeline(duplicate);
	}
	m_async_finished.notify_all();
	std::scoped_lock lock(state.mutex);
	if (hit) {
		++state.first_use_loads;
	} else {
		state.uncached_compute.insert(module.id);
	}
	return hit;
}

void PipelineCache::NoteStartupFirstUseLoad() {
	if (m_manifest == nullptr) return;
	std::scoped_lock lock(m_manifest->mutex);
	++m_manifest->first_use_loads;
}

void PipelineCache::OpenManifest() {
	const bool warm   = Config::PipelineManifestEnabled();
	const bool record = Config::PipelineManifestRecord() || warm;
	const auto title  = PipelineCacheTitleId();
	m_manifest.reset(new ManifestState());
	m_manifest->restore_jobs         = &m_restore_jobs;
	m_manifest->defer_before_lookups = !m_graphics.precache_rebuild_vulkan;
	auto& state = *m_manifest;
	const auto workers = ManifestWorkerCount();
	state.admission.SetLimit(static_cast<uint32_t>(workers));
	state.next_admission_log = std::chrono::steady_clock::now() + std::chrono::minutes(1);
	if ((!warm && !record) || title.empty()) return;

	const auto stem         = PipelineCacheTitleStem(title);
	const auto name         = stem + ".kpm";
	const auto cache_dir    = PipelineCacheDirectory();
	const bool custom_dir   = !m_graphics.precache_manifest_dir.empty();
	const auto manifest_dir = custom_dir ? m_graphics.precache_manifest_dir : cache_dir;
	OpenUseOrder(manifest_dir / (stem + ".use"), custom_dir);
	const auto assets = custom_dir ? std::filesystem::path {} : ManifestAssetFolder();
	std::vector<std::filesystem::path> folders;
	if (!assets.empty()) folders.push_back(assets);
	folders.push_back(manifest_dir);
	const auto shared_path = manifest_dir / (stem + ".shared.kpm");
	const auto files = FindManifestFiles(folders, title, stem);
	const auto compute_name = std::filesystem::path(stem + ".compute.kpm");

	auto& all   = state.recorded;
	if (warm) {
		state.shared_path = shared_path;
		std::error_code error;
		state.shared_size = std::filesystem::file_size(shared_path, error);
		if (error) state.shared_size = 0;
		state.shared_time = std::filesystem::last_write_time(shared_path, error);
	}
	struct ReadManifest {
		PipelineManifest                      manifest;
		uint32_t                              skipped = 0;
		std::vector<std::string>              unlinked;
		bool                                  read    = false;
		std::chrono::steady_clock::duration   time {};
	};
	state.stale_path = StaleComputePath(cache_dir, stem);
	if (!custom_dir) {
		std::error_code kpm_ec;
		const bool      has_local_kpm = std::filesystem::is_regular_file(cache_dir / name, kpm_ec) && !kpm_ec;
		if (has_local_kpm) {
			state.stale_module_identities = ReadStaleComputeIdentities(state.stale_path, ShaderStoreBuildStamp());
		} else {
			std::error_code rm_ec;
			std::filesystem::remove(state.stale_path, rm_ec);
			state.stale_module_identities.clear();
		}
	} else {
		std::error_code kpm_ec;
		const bool      has_local_kpm = std::filesystem::is_regular_file(cache_dir / name, kpm_ec) && !kpm_ec;
		if (has_local_kpm) {
			state.stale_module_identities = ReadStaleComputeIdentities(state.stale_path, ShaderStoreBuildStamp());
		} else {
			state.stale_module_identities.clear();
		}
	}
	state.persisted_stale_count   = state.stale_module_identities.size();
	size_t suppressed_stale       = 0;
	std::vector<ReadManifest> read_files(files.size());
	std::unordered_set<uint64_t> compute_manifest_identities;
	std::unordered_set<uint64_t> non_local_exact_identities;
	std::unordered_set<uint64_t> non_local_exact_hashes;
	const auto                   local_kpm_path   = folders.back() / name;
	const auto                   compute_identity = [&](const ManifestModule& module) {
		auto host = module;
		SetHostInput(host);
		return ManifestModuleIdentity(module, StaticKey(host));
	};
	{
		std::vector<PipelineManifest*> manifests;
		for (size_t i = 0; i < files.size(); i++) {
			auto&      file  = read_files[i];
			const auto start = std::chrono::steady_clock::now();
			file.read = LoadManifest(ReadFile(files[i]), file.manifest, &file.skipped, &file.unlinked);
			file.time = std::chrono::steady_clock::now() - start;
			if (!file.read) continue;
			suppressed_stale += PruneStaleComputeModules(file.manifest, state.stale_module_identities,
			                                             [&](ManifestModule& m) { SetHostInput(m); });
			if (files[i].filename() != compute_name) {
				if (files[i] != local_kpm_path) {
					for (const auto& module: file.manifest.modules) {
						if (module.stage == ShaderType::Compute) {
							non_local_exact_identities.insert(compute_identity(module));
							non_local_exact_hashes.insert(module.ProgramHash());
						}
					}
				}
				manifests.push_back(&file.manifest);
				continue;
			}
			const Common::ScopedLock lock(m_baked_stride_mutex);
			for (const auto& module: file.manifest.modules) {
				if (module.stage == ShaderType::Compute) {
					compute_manifest_identities.insert(compute_identity(module));
					m_baked_stride_programs.insert(module.ProgramHash());
				}
			}
		}
		state.exact_compute_hashes.insert(non_local_exact_hashes.begin(), non_local_exact_hashes.end());
		DecideRuntimeStrides(manifests);
	}
	if (suppressed_stale != 0) {
		ManifestLog("Pipeline manifest: skipped {} previously pruned stale compute module(s)", suppressed_stale);
	}
	const char* checkpoint_scope = std::getenv("KYTY_STARTUP_CHECKPOINT_SCOPE");
	if (warm && checkpoint_scope != nullptr && std::string_view(checkpoint_scope) == "1") {
		const auto valid_manifest = [&](const std::filesystem::path& path) -> const PipelineManifest* {
			const auto found = std::ranges::find(files, path);
			if (found == files.end()) return nullptr;
			const auto& file = read_files[static_cast<size_t>(found - files.begin())];
			return file.read && file.skipped == 0 && file.unlinked.empty() && !file.manifest.modules.empty()
			           ? &file.manifest : nullptr;
		};
		const auto prediction_path = folders.back() / compute_name;
		const auto* exact = valid_manifest(folders.back() / name);
		const auto* predictions = valid_manifest(prediction_path);
		const char* strict = std::getenv("KYTY_STARTUP_REQUIRE_READY");
		if (strict != nullptr && std::string_view(strict) == "1" && Config::StartupWaitSeconds() != 0 &&
		    m_use_order->valid && !m_use_order->rank.empty() && exact != nullptr && predictions != nullptr) {
			for (const auto& module: predictions->modules) {
				if (module.stage == ShaderType::Compute) state.checkpoint_predictions.insert(module.ProgramHash());
			}
			for (size_t i = 0; i < files.size(); i++) {
				if (files[i] == prediction_path || !read_files[i].read) continue;
				for (const auto& module: read_files[i].manifest.modules) {
					state.checkpoint_predictions.erase(module.ProgramHash());
				}
			}
			for (const auto hash: m_use_order->rank | std::views::keys) state.checkpoint_predictions.erase(hash);
			state.checkpoint_scope = true;
			ManifestLog("[kyty-startup] checkpoint_scope enabled speculative_compute_programs={} exact_modules={} "
			            "observed_use_programs={}",
			            state.checkpoint_predictions.size(), exact->modules.size(), m_use_order->rank.size());
		} else {
			ManifestLog("[kyty-startup] checkpoint_scope inactive: strict startup and valid exact, predictive, and use inputs are required");
		}
	}
	for (const auto& path: files) {
		auto&      file     = read_files[static_cast<size_t>(&path - files.data())];
		auto&      loaded   = file.manifest;
		const auto skipped  = file.skipped;
		const auto start    = std::chrono::steady_clock::now() - file.time;
		const auto& unlinked = file.unlinked;
		if (!file.read) {
			++state.unreadable;
			ManifestLog("Pipeline manifest: ignoring {} (another format)",
			            Common::PathToString(path));
			continue;
		}
		state.unreadable += skipped;
		if (Common::PathToString(path.filename()).ends_with(".shared.kpm")) {
			loaded.tessellation_layouts.clear();
		}
		if (!assets.empty() && path.parent_path() == assets) {
			for (auto& module: loaded.modules) {
				module.from_assets = true;
			}
			for (auto& pipeline: loaded.pipelines) {
				pipeline.from_assets = true;
			}
		}
		if (path.filename() == compute_name) {
			for (auto& module: loaded.modules) {
				if (module.stage == ShaderType::Compute) {
					module.from_compute_manifest = true;
				}
			}
		} else if (path == local_kpm_path) {
			for (auto& module: loaded.modules) {
				if (module.stage != ShaderType::Compute) continue;
				const auto id   = compute_identity(module);
				const auto hash = module.ProgramHash();
				if (compute_manifest_identities.contains(id) && !non_local_exact_identities.contains(id) &&
				    (m_use_order == nullptr || !m_use_order->rank.contains(hash))) {
					module.from_compute_manifest = true;
				} else {
					state.exact_compute_hashes.insert(hash);
				}
			}
		}
		MergeLoadedManifest(all, state.module_index, state.pipeline_index, state.mixed_float_modes, loaded, warm,
		                    [&](ManifestModule& module) { SetHostInput(module); });
		for (const auto& layout: loaded.tessellation_layouts) {
			if (state.layout_keys.insert(layout.first).second) {
				all.tessellation_layouts.push_back(layout);
			}
		}
		const auto load_time = std::chrono::steady_clock::now() - start;
		ManifestLog("Pipeline manifest: {} modules, {} pipelines in {} (loaded in {:.1f} ms{})",
		            loaded.modules.size(), loaded.pipelines.size(), Common::PathToString(path),
		            Seconds(load_time) * 1000.0,
		            skipped != 0 ? fmt::format(", {} records left out", skipped) : std::string {});
		if (!unlinked.empty()) {
			ManifestLog("Pipeline manifest: left out {} pipelines of {} that no draw creates from "
			            "the modules they name, such as {}",
			            unlinked.size(), Common::PathToString(path), unlinked.front());
		}
	}
	if (files.empty()) {
		ManifestLog("Pipeline manifest: none for {}", name);
	}
	const bool auto_needed =
	    warm && !custom_dir && IsAutoPrecookNeeded(cache_dir, stem,
	                                               ResolveAutoPrecookAppRoot(cache_dir, stem, folders), folders);
	state.auto_precook_needed.store(auto_needed, std::memory_order_release);
	state.auto_precook_stem = stem;
	state.auto_precook_dir  = cache_dir;
	if (auto_needed) {
		ManifestLog("[kyty-autoprecook] first run for {}: will scan /app0 and cook compute shaders before guest entry",
		            stem);
	}
	if (const std::filesystem::path prepared = "_PipelineCache"; cache_dir != prepared) {
		std::error_code error;
		if (std::filesystem::exists(prepared / (stem + ".shared.kpm"), error) ||
		    std::filesystem::exists(prepared / name, error)) {
			ManifestLog("Pipeline manifest: ray tracing statistics keep their own cache in {}; the prepared cache in {} "
			            "is not read, so its modules and libraries are built in game (KYTY_RT_STATS=0 to use it)",
			            Common::PathToString(cache_dir), Common::PathToString(prepared));
		}
	}
	const bool record_manifest = record && !custom_dir;
	if (record_manifest) {
		state.record_path = cache_dir / name;
		ManifestLog("Pipeline manifest: recording into {}",
		            Common::PathToString(state.record_path));
	}
	const auto start_saver = [&] {
		if (!record_manifest) return;
		{
			std::scoped_lock lock(state.mutex);
			state.saver_active = true;
			state.saver = std::jthread([this](const std::stop_token& stop) {
				struct ActiveGuard {
					ManifestState& state_ref;
					~ActiveGuard() {
						{
							std::scoped_lock guard_lock(state_ref.mutex);
							state_ref.saver_active = false;
						}
						state_ref.workers_done.notify_all();
					}
				};
				const ActiveGuard active_guard {*m_manifest};
#if defined(__linux__)
				pthread_setname_np(pthread_self(), "kytyManifestSav");
#endif
				constexpr auto StartupPeriod = std::chrono::seconds(30);
				constexpr auto RuntimePeriod = std::chrono::seconds(2);
				while (!stop.stop_requested()) {
					{
						auto&            manifest_state = *m_manifest;
						std::unique_lock lock(manifest_state.mutex);
						const auto       period = (manifest_state.BulkWarmupActive() || manifest_state.running != 0)
						                              ? StartupPeriod
						                              : RuntimePeriod;
						manifest_state.save_available.wait_for(lock, stop, period,
						                                       [&] { return manifest_state.save_urgent; });
						manifest_state.save_urgent   = false;
						manifest_state.save_deferred = false;
						if (!manifest_state.dirty) continue;
					}
					SaveManifestRecording();
				}
			});
		}
	};
	if (!warm) {
		{
			std::scoped_lock lock(state.mutex);
			state.known_code_read = true;
		}
		start_saver();
		return;
	}

	for (const auto& key: m_graphics_pipelines | std::views::keys) {
		m_claimed_graphics.insert(key);
	}
	for (const auto id: m_compute_pipelines | std::views::keys) {
		m_claimed_compute.insert(id);
	}
	m_manifest_warm = true;
	state.start     = std::chrono::steady_clock::now();
	state.last_log  = state.start;
#if defined(ANYPS5_KYTY)
	if (PipelineBinariesUsable(m_graphics)) {
		const auto warm_mode = ConfiguredWarmManifestMode();
		if (warm_mode != WarmManifestMode::Off) {
			const auto warm_start  = std::chrono::steady_clock::now();
			const auto store_hdr = StoreHeader(m_graphics, ShaderStoreBuildStamp());
			if (!store_hdr.empty()) {
				const auto dev_key = ComputeBinaryDeviceKeyHash(m_graphics);
				const auto vk_layers = std::getenv("VK_INSTANCE_LAYERS");
				const bool validation_active =
				    Config::VulkanValidationEnabled() || Config::GpuAssistedValidationEnabled() ||
				    (vk_layers != nullptr && std::string_view(vk_layers).find("VK_LAYER_KHRONOS_validation") != std::string_view::npos);
				const WarmManifestIdentityInputs id_inputs {
				    .store_header          = store_hdr,
				    .device_key_hash       = dev_key,
				    .split_descriptor_sets = SplitDescriptorSets(m_graphics),
				    .gpl_enabled           = m_libraries != nullptr,
				    .mesh_shader_enabled   = m_graphics.mesh_shader_enabled,
				    .native_ray_tracing    = RayTracing::NativeTraversals(),
				    .rt_emulation          = Config::RayTracingEmulation(),
				    .breadcrumbs_per_op    = GpuBreadcrumbs::PerOperation(),
				    .vulkan_validation     = validation_active,
				    .rt_oracle             = Config::RayTracingOracle(),
				    .table_xpr             = TableXprMode(),
				};
				const uint64_t identity = ComputeWarmManifestIdentity(id_inputs);
				const bool     loaded   = state.warm_manifest.Open(cache_dir, stem, identity, dev_key,
				                                                   m_graphics.compute_pipeline_binary_directory, warm_mode);
				const auto     ws       = state.warm_manifest.Stats();
				if (loaded) {
					ManifestLog("Pipeline warm manifest: loaded {} entries ({} binaries on disk, {} trial checks, "
					            "mode={}) in {:.1f} ms",
					            ws.loaded_entries, ws.present_bins, ws.trial_selected,
					            warm_mode == WarmManifestMode::Verify ? "verify" : "on",
					            Seconds(std::chrono::steady_clock::now() - warm_start) * 1000.0);
				}
			}
		}
	}
#endif
	std::unordered_set<uint64_t> selected_compute;
	std::unordered_set<uint64_t> selected_graphics_modules;
	if (custom_dir) {
		for (const auto& module: all.modules) {
			if (module.stage == ShaderType::Compute) {
				selected_compute.insert(module.ProgramHash());
			} else {
				selected_graphics_modules.insert(module.ProgramHash());
			}
		}
		struct SelectedPipeline {
			GraphicsPipelineKey      key {};
			std::array<uint64_t, 4>  stages {};
			bool operator==(const SelectedPipeline&) const = default;
		};
		struct SelectedPipelineHash {
			size_t operator()(const SelectedPipeline& entry) const noexcept {
				size_t hash = GraphicsPipelineKeyHash {}(entry.key);
				for (const uint64_t stage: entry.stages) {
					hash ^= std::hash<uint64_t> {}(stage) + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
				}
				return hash;
			}
		};
		std::unordered_set<SelectedPipeline, SelectedPipelineHash> selected_pipelines;
		selected_pipelines.reserve(all.pipelines.size());
		for (const auto& pipeline: all.pipelines) {
			SelectedPipeline entry {.key = pipeline.key};
			entry.key.stage_ids = {};
			bool valid = true;
			for (size_t i = 0; i < pipeline.stages.size(); i++) {
				const uint32_t stage_idx = pipeline.stages[i];
				if (stage_idx == ManifestPipeline::NoStage) continue;
				if (stage_idx >= all.modules.size()) {
					valid = false;
					break;
				}
				entry.stages[i] = all.modules[stage_idx].ProgramHash();
			}
			if (valid) selected_pipelines.insert(entry);
		}
		const size_t before = m_restore_jobs.size();
		std::erase_if(m_restore_jobs, [&](const AsyncPipelineJob& job) {
			if (job.library) return false;
			if (job.compute) {
				return job.module == nullptr || !selected_compute.contains(job.module->info.shader_hash);
			}
			SelectedPipeline entry {.key = job.key};
			entry.key.stage_ids = {};
			for (size_t i = 0; i < job.stages.size(); i++) {
				if (job.stages[i] != nullptr) entry.stages[i] = job.stages[i]->info.shader_hash;
			}
			return !selected_pipelines.contains(entry);
		});
		if (m_restore_jobs.size() != before) {
			ManifestLog("Pipeline manifest: filtered {} stored restore job(s) to {} matching --manifest-dir",
			            before - m_restore_jobs.size(), m_restore_jobs.size());
		}
	}
	if (record_manifest) {
		auto listed = all;
		AddManifestRecords(listed);
	} else {
		AddManifestRecords(all);
	}
	const auto restored_rank = [&](const AsyncPipelineJob& job) {
		if (job.compute) return UseRank(job.module->info.shader_hash);
		uint32_t rank = 0;
		for (const auto* stage: job.stages) {
			if (stage != nullptr) rank = std::max(rank, UseRank(stage->info.shader_hash));
		}
		return rank;
	};
	std::ranges::stable_sort(m_restore_jobs, std::ranges::less {}, restored_rank);
#if defined(ANYPS5_KYTY)
	ManifestState::PrioritizeRestoredCompute(m_restore_jobs);
	state.restored_graphics = std::ranges::count_if(
	    m_restore_jobs, [](const AsyncPipelineJob& job) { return !job.compute && !job.library; });
	state.restored_compute = m_compile_compute_pipelines
	                             ? std::ranges::count_if(m_restore_jobs,
	                                                     [](const AsyncPipelineJob& job) { return job.compute; })
	                             : 0u;
	ChooseStageLibraryKeys();
	QueueStoredStageLibraries(custom_dir ? &selected_graphics_modules : nullptr);
#endif
	StartManifestWorkers();
	state.code_path = cache_dir / (stem + ".code");
	{
		std::scoped_lock lock(state.mutex);
		state.code_thread_active = true;
		state.code_thread = std::jthread([this](const std::stop_token& stop) {
			struct ActiveGuard {
				ManifestState& state_ref;
				~ActiveGuard() {
					{
						std::scoped_lock guard_lock(state_ref.mutex);
						state_ref.code_thread_active = false;
					}
					state_ref.workers_done.notify_all();
				}
			};
			const ActiveGuard active_guard {*m_manifest};
			CodeStoreThread(stop);
		});
		state.watcher_active = true;
		state.watcher = std::jthread([this](const std::stop_token& stop) {
			struct ActiveGuard {
				ManifestState& state_ref;
				~ActiveGuard() {
					{
						std::scoped_lock guard_lock(state_ref.mutex);
						state_ref.watcher_active = false;
					}
					state_ref.workers_done.notify_all();
				}
			};
			const ActiveGuard active_guard {*m_manifest};
			KYTY_PROFILER_THREAD("Thread_PipelineManifestShared");
			Common::Thread::LowerCurrentPriority();
			constexpr auto Period = std::chrono::seconds(15);
			auto           next   = std::chrono::steady_clock::now() + Period;
			while (!stop.stop_requested()) {
				std::this_thread::sleep_for(std::chrono::milliseconds(250));
				{
					std::scoped_lock lock(m_manifest->mutex);
					m_manifest->SampleAdmission(std::chrono::steady_clock::now());
				}
				if (std::chrono::steady_clock::now() >= next) {
					ReloadSharedManifest();
					next = std::chrono::steady_clock::now() + Period;
				}
			}
		});
	}
	start_saver();
	ShaderSetMapListener(OnShaderMapped, this);
}

std::pair<uint32_t, uint32_t> PipelineCache::AddManifestRecords(PipelineManifest& loaded,
                                                                std::string_view  source_label) {
	auto&                 state = *m_manifest;
	std::scoped_lock      ingest_lock(state.add_records_mutex);
	std::vector<uint32_t> indices(loaded.modules.size(), ManifestPipeline::NoStage);
	std::vector<uint32_t> new_modules;
	std::vector<uint32_t> new_pipelines;
	uint32_t unsupported = 0;
	const auto supported = [&](const ManifestModule& module) {
		return module.stage != ShaderType::Mesh || m_graphics.mesh_shader_enabled;
	};
	std::vector<uint64_t> identities(loaded.modules.size());
	for (uint32_t i = 0; i < loaded.modules.size(); i++) {
		const auto& module = loaded.modules[i];
		identities[i]      = ManifestModuleIdentity(module, StaticKey(module));
		if (!supported(module)) {
			++unsupported;
			ManifestLog("[kyty-startup] unresolved_module stage={} program={:016x} variant={:016x} reason=unsupported_stage",
			            static_cast<unsigned>(module.stage), module.ProgramHash(), identities[i]);
		}
	}
	std::unique_lock records_lock(state.mutex);
	const auto       locked = std::chrono::steady_clock::now();
#if defined(ANYPS5_KYTY)
	++state.adding_records;
#endif
	auto next_module = static_cast<uint32_t>(state.warm_modules.size());
	for (uint32_t i = 0; i < loaded.modules.size(); i++) {
		if (!supported(loaded.modules[i])) continue;
		const auto [found, inserted] = state.warm_index.try_emplace(identities[i], next_module);
		if (inserted) {
			new_modules.push_back(i);
			next_module++;
		}
		indices[i] = found->second;
	}
	const auto lock_held = std::chrono::steady_clock::now() - locked;
	records_lock.unlock();
	for (uint32_t i = 0; i < loaded.pipelines.size(); i++) {
		auto& pipeline = loaded.pipelines[i];
		const bool unsupported_stage = std::ranges::any_of(pipeline.stages, [&](auto stage) {
			return stage != ManifestPipeline::NoStage && indices[stage] == ManifestPipeline::NoStage;
		});
		if (unsupported_stage) {
			++unsupported;
			ManifestLog("[kyty-startup] unresolved_graphics variant={:016x} reason=unsupported_stage",
			            ManifestPipelineIdentity(pipeline));
			continue;
		}
		for (auto& stage: pipeline.stages) {
			if (stage != ManifestPipeline::NoStage) stage = indices[stage];
		}
		if (state.warm_pipeline_ids.insert(ManifestPipelineIdentity(pipeline)).second) {
			new_pipelines.push_back(i);
		}
	}
	std::vector<const ShaderModule*> cached(loaded.modules.size());
	uint32_t new_layouts = 0;
	{
		LockPrograms();
#if defined(ANYPS5_KYTY)
		if (state.threads.empty()) {
			std::unordered_set<ProgramKey, ProgramKeyHash> planned;
			for (const auto i: new_modules) {
				const auto& record = loaded.modules[i];
				if (!record.generic_graphics && !record.runtime_samplers && !record.runtime_buffers)
					planned.insert(ManifestProgramKey(record, false));
			}
			const bool native = RayTracing::NativeTraversals();
			for (const auto i: new_modules) {
				const auto& record = loaded.modules[i];
				const auto key = ManifestProgramKey(record, false);
				if (!record.generic_graphics && record.runtime_samplers && !record.runtime_buffers &&
				    record.back_hash == 0 && record.function_code.empty() && Common::Fallback::Containable()) {
					auto ordinary = WithoutRuntimeSamplers(key);
					if (!m_program_cache.contains(ordinary) && planned.insert(std::move(ordinary)).second) {
						state.sampler_plan_modules.emplace(record.code_hash, indices[i]);
					}
				}
				const auto* hit = FindCompiledModule(key, record.specialization, record.push_data_cursor,
				                                     record.generic_graphics, record.function_code);
				if (!hit && !record.generic_graphics && record.stage != ShaderType::Compute &&
				    RuntimeStride(record.stage, key.hash) && !record.specialization.buffers.empty()) {
					if (const auto entry = m_program_cache.find(key); entry != m_program_cache.end()) {
						auto shape = record.specialization;
						ShaderRecompiler::IR::ReadStridesAtRunTime(*entry->second.resource_plan, shape);
						hit = FindCompiledModule(key, shape, record.push_data_cursor, false, record.function_code);
					}
				}
				if (hit && native && record.stage == ShaderType::Compute && hit->info.info.ray_query &&
				    !FindCompiledModule(ManifestProgramKey(record, true), record.specialization, record.push_data_cursor,
				                        false, record.function_code)) {
					continue;
				}
				cached[i] = hit;
			}
		}
#endif
		for (const auto& layout: loaded.tessellation_layouts) {
			if (state.warm_layout_keys.insert(layout.first).second) {
				m_tess_layouts.try_emplace(layout.first, layout.second);
				new_layouts++;
			}
		}
		UnlockPrograms();
	}
	{
		std::scoped_lock lock(state.mutex);
		state.unsupported += unsupported;
		if (new_modules.empty() && new_pipelines.empty()) {
#if defined(ANYPS5_KYTY)
			AddDeferredSamplerForms();
			state.available.notify_all();
#endif
			return {0, 0};
		}
		const auto first_module = static_cast<uint32_t>(state.warm_modules.size());
		for (const auto loaded_index: new_modules) {
			state.warm_modules.push_back(std::move(loaded.modules[loaded_index]));
			const auto& module = state.warm_modules.back();
			state.missing_code.push_back(0);
			state.module_rank.push_back(UseRank(module.ProgramHash()));
			state.module_words.push_back(0);
			state.modules.push_back(cached[loaded_index]);
			state.module_failed.push_back(0);
			state.module_failure.emplace_back();
			state.module_refused.push_back(0);
			state.module_pipelines.emplace_back();
			state.module_generic.push_back(ManifestNoStage);
			state.module_hold.push_back(ManifestState::Hold::None);
			state.held_open.push_back(0);
			state.held_wanted.push_back(0);
			state.generic_pipelines.emplace_back();
			state.generic_exacts.emplace_back();
		}
		std::vector<uint32_t> held;
		for (uint32_t index = first_module; index < state.warm_modules.size(); ++index) {
			const auto& module = state.warm_modules[index];
			if (!ManifestServedByGenericForm(module)) continue;
			const auto generic = ManifestGenericForm(module);
			const auto found   = state.warm_index.find(ManifestModuleIdentity(generic, StaticKey(generic)));
			if (found == state.warm_index.end() || found->second >= state.warm_modules.size()) continue;
			state.module_generic[index] = found->second;
			if (state.modules[index] != nullptr) continue;
			state.module_hold[index] = ManifestState::Hold::Held;
			held.push_back(index);
			if (!state.GenericDecided(found->second)) state.generic_exacts[found->second].push_back(index);
		}
		for (uint32_t index = first_module; index < state.warm_modules.size(); ++index) {
			const auto& module = state.warm_modules[index];
			if (const auto* hit = state.modules[index]) {
				const auto id = ManifestModuleIdentity(module, StaticKey(module));
				const auto record = state.module_index.at(id);
				state.module_records[hit->id] = {record, false};
				if (hit->plain) state.module_records[hit->plain->id] = {record, true};
				state.found++;
				continue;
			}
			for (const auto hash: {module.code_hash, module.back_hash}) {
				if (hash == 0) continue;
				auto& code = state.code[hash];
				code.readers++;
				if (code.mapped && code.words != nullptr) continue;
				code.mapped = false;
				code.waiting.push_back(index);
				state.missing_code[index]++;
			}
			if (state.missing_code[index] == 0 && state.Runnable(index)) {
				state.QueueModule(index);
			}
		}
		std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> restored;
		if (state.threads.empty()) {
			for (const auto& job: m_restore_jobs) {
				if (!job.compute && !job.library) restored.insert(job.key);
			}
		}
		const auto first_pipeline = static_cast<uint32_t>(state.warm_pipelines.size());
		for (const auto loaded_index: new_pipelines) {
			const auto& pipeline = loaded.pipelines[loaded_index];
			const auto  identity = ManifestPipelineIdentity(pipeline);
			if (!restored.empty()) {
				const auto job = state.GraphicsJob(pipeline);
				if (job && restored.contains(job->key)) {
					state.warm_pipeline_slots.insert_or_assign(identity, ManifestState::RestoredPipeline);
					continue;
				}
			}
			state.warm_pipeline_slots.insert_or_assign(identity, static_cast<uint32_t>(state.warm_pipelines.size()));
			state.warm_pipelines.push_back(pipeline);
			state.missing_modules.push_back(0);
			state.pipeline_open.push_back(0);
			state.pipeline_decisions.push_back(0);
			state.pipeline_outcome.push_back(ManifestState::Outcome::Unknown);
			state.upgrade_waiters.emplace_back();
			state.upgrade_deferred.push_back(0);
		}
		for (auto index = first_pipeline; index < state.warm_pipelines.size(); ++index) {
			const auto& pipeline = state.warm_pipelines[index];
			std::array<uint32_t, 4> undecided {ManifestNoStage, ManifestNoStage, ManifestNoStage, ManifestNoStage};
			bool                    exact_with_generic = false;
			for (size_t slot = 0; slot < pipeline.stages.size(); ++slot) {
				const auto stage = pipeline.stages[slot];
				if (stage == ManifestPipeline::NoStage || state.module_generic[stage] == ManifestNoStage) continue;
				exact_with_generic = true;
				const auto generic = state.module_generic[stage];
				if (!state.GenericDecided(generic) && std::ranges::find(undecided, generic) == undecided.end()) {
					undecided[slot] = generic;
				}
			}
			auto& missing = state.missing_modules[index];
			for (const auto generic: undecided) {
				if (generic == ManifestNoStage) continue;
				state.generic_pipelines[generic].push_back(index);
				++state.pipeline_open[index];
				AddManifestStage(missing, ManifestStage::Pending);
			}
			state.pipeline_decisions[index] = state.pipeline_open[index];
			const auto upgraded = state.UpgradedStages(pipeline);
			if (exact_with_generic && state.pipeline_open[index] == 0) {
				const auto upgrade = state.UpgradeOf(pipeline);
				if (upgrade.superseded) {
					missing = ManifestPipelineSkipped;
					++state.superseded_pipelines;
					if (state.startup) ++state.startup_done;
					state.ResolvePipeline(index, false);
					continue;
				}
				if (upgrade.pending != ManifestNoStage) {
					++state.pipeline_open[index];
					++state.pipeline_decisions[index];
					AddManifestStage(missing, ManifestStage::Pending);
					state.upgrade_waiters[upgrade.pending].push_back(index);
					state.upgrade_deferred[index] = 1;
				}
			}
			for (const auto stage: pipeline.stages) {
				if (stage == ManifestPipeline::NoStage || state.module_hold[stage] != ManifestState::Hold::Superseded) continue;
				state.ReviveExact(stage);
				held.push_back(stage);
			}
			if (exact_with_generic && state.pipeline_open[index] == 0) {
				for (const auto stage: pipeline.stages) {
					if (stage != ManifestPipeline::NoStage && state.module_hold[stage] == ManifestState::Hold::Held) {
						state.held_wanted[stage] = 1;
					}
				}
			}
			for (size_t slot = 0; slot < pipeline.stages.size(); ++slot) {
				const auto stage = pipeline.stages[slot];
				if (stage == ManifestPipeline::NoStage || state.modules[stage] != nullptr) continue;
				if (state.module_failed[stage] != 0) {
					AddManifestStage(missing, ManifestStage::Failed);
				} else if (state.module_refused[stage] != 0) {
					AddManifestStage(missing, ManifestStage::Refused);
				} else {
					if (state.pipeline_open[index] != 0 && state.module_hold[stage] == ManifestState::Hold::Held) {
						if (state.upgrade_deferred[index] != 0 && upgraded[slot] == stage) {
							state.held_wanted[stage] = 1;
						} else {
							++state.held_open[stage];
						}
					}
					state.module_pipelines[stage].push_back(index);
					AddManifestStage(missing, ManifestStage::Pending);
				}
			}
			const auto change = FinishManifestPipelineStages(missing);
			state.pipelines_skipped += change.skipped;
			if (state.startup) state.startup_done += change.skipped;
			if (change.queue) state.QueuePipeline(index);
			state.ResolveIfSettled(index);
		}
		for (const auto index: held) state.DecideExact(index);
		if (state.startup) {
			state.startup_total += static_cast<uint32_t>(new_modules.size() + new_pipelines.size());
		}
		state.logged_idle = false;
#if defined(ANYPS5_KYTY)
		AddDeferredSamplerForms();
#endif
	}
	state.available.notify_all();
	if (state.watcher.joinable()) {
		const std::string source = source_label.empty() ? Common::PathToString(state.shared_path) : std::string(source_label);
		ManifestLog("Pipeline manifest: {} new modules, {} new pipelines and {} tessellation "
		            "layouts from {} (the manifest lock was held {:.3f} ms to place the new modules)",
		            new_modules.size(), new_pipelines.size(), new_layouts, source, Seconds(lock_held) * 1000.0);
	}
	return {static_cast<uint32_t>(new_modules.size()), static_cast<uint32_t>(new_pipelines.size())};
}

void PipelineCache::ReloadSharedManifest() {
	auto&           state = *m_manifest;
	if (state.checkpoint_scope) {
		std::scoped_lock lock(state.mutex);
		if (state.startup) return;
	}
	std::error_code error;
	const auto      size = std::filesystem::file_size(state.shared_path, error);
	if (error) return;
	const auto time = std::filesystem::last_write_time(state.shared_path, error);
	if (error || (size == state.shared_size && time == state.shared_time)) return;
	state.shared_size = size;
	state.shared_time = time;
	constexpr uintmax_t MaxSize = 1ull << 29;
	if (size > MaxSize) {
		ManifestLog("Pipeline manifest: ignoring {} ({} bytes)",
		            Common::PathToString(state.shared_path), size);
		return;
	}
	PipelineManifest loaded;
	uint32_t         skipped = 0;
	if (!LoadManifest(ReadFile(state.shared_path), loaded, &skipped)) {
		return;
	}
	loaded.tessellation_layouts.clear();
	std::unordered_set<uint64_t> stale_identities;
	{
		std::scoped_lock lock(state.mutex);
		stale_identities = state.stale_module_identities;
	}
	PruneStaleComputeModules(loaded, stale_identities, [&](ManifestModule& m) { SetHostInput(m); });
	for (auto& module: loaded.modules) {
		SetHostInput(module);
	}
	if (AddManifestRecords(loaded) != std::pair<uint32_t, uint32_t> {0, 0}) {
		ShaderSetMapListener(OnShaderMapped, this);
	}
}

void PipelineCache::RequestStopManifest() {
	if (m_manifest == nullptr) {
		return;
	}
	auto& state = *m_manifest;
	if (m_manifest_warm) {
		ShaderSetMapListener(nullptr, nullptr);
	}
	{
		std::scoped_lock lock(state.mutex);
		if (state.watcher.joinable()) state.watcher.request_stop();
		if (state.saver.joinable()) state.saver.request_stop();
		if (state.code_thread.joinable()) state.code_thread.request_stop();
		for (auto& thread: state.threads) {
			thread.request_stop();
		}
	}
	state.admission_changed.notify_all();
	state.available.notify_all();
	state.reg_done.notify_all();
	state.code_available.notify_all();
	state.save_available.notify_all();
}

bool PipelineCache::WaitManifestUntil(std::chrono::steady_clock::time_point deadline) {
	if (m_manifest == nullptr) {
		return true;
	}
	auto& state = *m_manifest;
	std::unique_lock lock(state.mutex);
	return state.workers_done.wait_until(lock, deadline, [&] {
		return state.workers_active == 0 && !state.code_thread_active && !state.watcher_active && !state.saver_active;
	});
}

void PipelineCache::CloseManifest() {
	if (m_manifest == nullptr) {
		return;
	}
	auto& state   = *m_manifest;
	state.watcher = {};
	if (m_manifest_warm) {
		ShaderSetMapListener(nullptr, nullptr);
		state.code_thread = {};
		for (auto& thread: state.threads) {
			thread.request_stop();
		}
		state.available.notify_all();
		state.threads.clear();
		ManifestProgress(true);
		state.reg_pending_store.clear();
		state.reg_pending_store_bytes = 0;
		state.has_reg_pending_store.store(false, std::memory_order_relaxed);
	}
	state.saver = {};
	state.failed_plans.clear();
	SaveManifestRecording();
#if defined(ANYPS5_KYTY)
	static_cast<void>(state.warm_manifest.Save());
#endif
}

size_t PipelineCache::ManifestWorkerCount() const {
	return m_manifest_workers != 0 ? m_manifest_workers : Common::ParallelThreads();
}

void PipelineCache::StopManifestAdmission() {
	if (m_manifest == nullptr || !m_manifest_warm) return;
	m_manifest->CloseAdmission();
	ManifestLog("Pipeline manifest: admission closed, {} jobs still running", GetManifestBacklog().running);
}

void PipelineCache::FlushManifestRecording() {
#if defined(ANYPS5_KYTY)
	if (m_libraries != nullptr) {
		m_libraries->LogStats();
	}
#endif
	if (m_manifest == nullptr) {
		return;
	}
	auto& state   = *m_manifest;
	state.watcher = {};
	state.saver   = {};
	SaveManifestRecording();
#if defined(ANYPS5_KYTY)
	static_cast<void>(state.warm_manifest.Save());
#endif
}

void PipelineCache::OnShaderMapped(void* userdata, uint64_t hash, std::span<const uint32_t> code,
                                   const ShaderRegistrationInfo* registration) {
	auto& cache = *static_cast<PipelineCache*>(userdata);
	auto& state = *cache.m_manifest;
	{
		std::scoped_lock lock(state.code_mutex);
		if (state.code_seen.insert(hash).second) {
			state.code_queue.emplace_back(hash, std::vector<uint32_t>(code.begin(), code.end()));
		}
	}
	state.code_available.notify_all();
	{
		std::scoped_lock lock(cache.m_use_order->mapped_mutex);
		cache.m_use_order->mapped.insert(hash);
	}
	cache.ProvideCode(hash, code, true);
	cache.QueueRegistrationPrecompile(hash, code, registration);
}

namespace {

uint64_t RegistrationFingerprint(uint64_t hash, const ShaderRegistrationInfo& reg) {
	struct KeyData {
		uint64_t hash;
		uint32_t kind;
		uint32_t a;
		uint32_t b;
		uint32_t c;
		uint32_t d;
		uint32_t e;
		uint32_t f;
		uint32_t g;
		uint32_t h;
	} data {};
	data.hash = hash;
	if (reg.has_compute) {
		data.kind = 1u;
		data.a    = reg.compute.threads[0];
		data.b    = reg.compute.threads[1];
		data.c    = reg.compute.threads[2];
		data.d    = reg.compute.rsrc1;
		data.e    = reg.compute.rsrc2;
		data.f    = reg.compute.modifier;
		data.g    = reg.compute.scratch;
	} else if (reg.has_vertex) {
		data.kind = 2u;
		data.a    = reg.vertex.user_sgpr;
		data.b    = reg.vertex.lds_size_dwords;
		data.c    = reg.vertex.wave_size;
		data.d    = reg.vertex.scratch_size_dwords;
		data.e    = reg.vertex.pa_cl_vs_out_cntl;
		data.f    = static_cast<uint32_t>(reg.vertex.fetch_attrib_reg);
		data.g    = static_cast<uint32_t>(reg.vertex.fetch_buffer_reg);
		data.h    = reg.vertex.has_dynamic_fetch ? 1u : 0u;
	}
	return XXH3_64bits(&data, sizeof(data));
}

}

void PipelineCache::DeferRegistrationStore(uint64_t module_id, const ProgramKey& key, std::vector<uint32_t> spirv,
                                           std::vector<uint32_t> plain_spirv) {
	if (!m_store || m_manifest == nullptr || ShaderRecompiler::MarkedProgram(key.hash) || spirv.empty()) {
		return;
	}
	const size_t     bytes = (spirv.size() + plain_spirv.size()) * sizeof(uint32_t);
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	if (state.reg_pending_store_bytes + bytes > ManifestState::MaxPendingRegStoreBytes) {
		return;
	}
	if (state.reg_pending_store
	        .try_emplace(module_id, ManifestState::PendingRegStore {.key         = key,
	                                                                .spirv       = std::move(spirv),
	                                                                .plain_spirv = std::move(plain_spirv)})
	        .second) {
		state.reg_pending_store_bytes += bytes;
		state.has_reg_pending_store.store(true, std::memory_order_release);
	}
}

void PipelineCache::FlushRegistrationStore(std::span<const ShaderModule* const> stages) {
	if (m_manifest == nullptr || !m_manifest->has_reg_pending_store.load(std::memory_order_acquire) || !m_store) {
		return;
	}
	auto&                                                    state = *m_manifest;
	std::vector<std::pair<uint64_t, ManifestState::PendingRegStore>> pending;
	{
		std::scoped_lock lock(state.mutex);
		for (const auto* stage: stages) {
			if (stage == nullptr) continue;
			if (auto node = state.reg_pending_store.extract(stage->id); !node.empty()) {
				const size_t bytes = (node.mapped().spirv.size() + node.mapped().plain_spirv.size()) * sizeof(uint32_t);
				state.reg_pending_store_bytes -= bytes;
				pending.emplace_back(stage->id, std::move(node.mapped()));
			}
		}
		if (state.reg_pending_store.empty()) {
			state.has_reg_pending_store.store(false, std::memory_order_release);
		}
	}
	if (pending.empty()) {
		return;
	}
	uint32_t persisted = 0;
	{
		LockPrograms();
		for (const auto& [module_id, item]: pending) {
			const auto found = m_program_cache.find(item.key);
			if (found == m_program_cache.end() || found->second.resource_plan == nullptr) {
				continue;
			}
			for (const auto& mod: found->second.modules) {
				if (mod.id == module_id) {
					StoreModule(item.key, found->second, mod, item.spirv, item.plain_spirv);
					++persisted;
					break;
				}
			}
		}
		UnlockPrograms();
	}
	if (persisted != 0) {
		std::scoped_lock lock(state.mutex);
		state.reg_persisted += persisted;
	}
}

void PipelineCache::QueueRegistrationPrecompile(uint64_t hash, std::span<const uint32_t> code,
                                                const ShaderRegistrationInfo* registration) {
	if (!m_manifest_warm || m_manifest == nullptr || !Config::RegistrationPrecompileEnabled() ||
	    registration == nullptr || (!registration->has_compute && !registration->has_vertex) || code.empty() ||
	    ShaderRecompiler::MarkedProgram(hash)) {
		return;
	}
	auto& state  = *m_manifest;
	bool  queued = false;
	{
		std::scoped_lock lock(state.mutex);
		if (state.admission_closed || state.code.contains(hash)) {
			return;
		}
		if (code.size() > ManifestState::MaxRegistrationWords) {
			++state.reg_skipped_large;
			return;
		}
		const uint64_t fingerprint = RegistrationFingerprint(hash, *registration);
		if (state.reg_seen.contains(fingerprint)) {
			return;
		}
		if (state.reg_compiled >= ManifestState::MaxRegistrationCompiled) {
			++state.reg_skipped_budget;
			return;
		}
		if (state.reg_jobs.size() >= ManifestState::MaxRegistrationQueue) {
			++state.reg_dropped_full;
			return;
		}
		state.reg_seen.insert(fingerprint);
		state.reg_jobs.push_back({.hash = hash,
		                          .code = std::vector<uint32_t>(code.begin(), code.end()),
		                          .registration = *registration});
		++state.reg_queued;
		queued = true;
	}
	if (queued) {
		state.available.notify_one();
	}
}

PipelineCache::RegistrationPrecompileStats PipelineCache::GetRegistrationPrecompileStats() const {
	RegistrationPrecompileStats stats;
	if (m_manifest == nullptr) {
		return stats;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	stats.queued         = state.reg_queued;
	stats.compiled       = state.reg_compiled;
	stats.persisted      = state.reg_persisted;
	stats.skipped_cached = state.reg_skipped_cached;
	stats.skipped_large  = state.reg_skipped_large;
	stats.skipped_budget = state.reg_skipped_budget;
	stats.yielded        = state.reg_yielded;
	stats.failed         = state.reg_failed;
	stats.dropped_full   = state.reg_dropped_full;
	stats.pending        = static_cast<uint32_t>(state.reg_jobs.size());
	stats.running        = state.reg_running;
	return stats;
}

bool PipelineCache::WaitForRegistrationPrecompile(std::chrono::milliseconds timeout) const {
	if (!m_manifest_warm || m_manifest == nullptr) {
		return true;
	}
	auto&            state    = *m_manifest;
	const auto       deadline = std::chrono::steady_clock::now() + timeout;
	std::unique_lock lock(state.mutex);
	return state.reg_done.wait_until(lock, deadline, [&] {
		return state.admission_closed ||
		       (state.reg_jobs.empty() && state.reg_running == 0 && state.compile_queue.Empty() && state.running == 0);
	});
}

void PipelineCache::RunRegistrationPrecompile(uint64_t hash, std::span<const uint32_t> code,
                                              const ShaderRegistrationInfo& registration,
                                              const std::stop_token& stop) {
	if (stop.stop_requested() || code.empty()) {
		return;
	}
	auto& state = *m_manifest;
	const auto note_result = [&](bool compiled, bool skipped, bool failed, std::string_view stage_name = {},
	                             std::string_view reason = {}) {
		bool log_failure = false;
		{
			std::scoped_lock lock(state.mutex);
			if (compiled) ++state.reg_compiled;
			else if (skipped) ++state.reg_skipped_cached;
			else if (failed) {
				++state.reg_failed;
				if (state.reg_failure_logs < ManifestState::MaxRegistrationFailureLogs) {
					++state.reg_failure_logs;
					log_failure = true;
				}
			}
		}
		if (log_failure) {
			ManifestLog("[kyty-reg-precompile] {} {:016x} failed: {}", stage_name.empty() ? "shader" : stage_name, hash,
			            reason.empty() ? "unknown" : reason);
		}
	};
	const auto note_yield = [&] {
		std::scoped_lock lock(state.mutex);
		++state.reg_yielded;
	};
	const auto foreground_busy = [&] {
		std::scoped_lock lock(state.mutex);
		return state.ForegroundBusyLocked(std::chrono::steady_clock::now());
	};
	if (registration.has_compute) {
		const ComputeHeader header {
		    .threads  = {registration.compute.threads[0], registration.compute.threads[1], registration.compute.threads[2]},
		    .rsrc1    = registration.compute.rsrc1,
		    .rsrc2    = registration.compute.rsrc2,
		    .modifier = registration.compute.modifier,
		    .scratch  = registration.compute.scratch,
		};
		auto base_info              = ComputeHeaderInput(header);
		base_info.host_subgroup_size = m_graphics.ComputeHostSubgroupSize();
		SetComputeLdsStorage(base_info);
		ProgramKey base_key {.stage           = ShaderType::Compute,
		                     .hash            = hash,
		                     .user_data_count = static_cast<uint32_t>(base_info.workgroup_register)};
		BuildStageStaticKey(base_info, base_key.static_state);

		bool                              in_flight_or_skipped = false;
		std::vector<const ShaderModule*>  existing_modules;
		{
			const auto rb_key   = WithRuntimeBuffers(base_key);
			const auto rs_key   = WithRuntimeSamplers(base_key);
			const auto rbrs_key = WithRuntimeSamplers(rb_key);
			LockPrograms();
			in_flight_or_skipped = m_in_flight.contains(base_key) || m_in_flight.contains(rb_key) ||
			                       m_in_flight.contains(rs_key) || m_in_flight.contains(rbrs_key);
			if (!in_flight_or_skipped) {
				const std::array<const ProgramKey*, 4> candidates {&base_key, &rb_key, &rs_key, &rbrs_key};
				for (const auto* candidate: candidates) {
					const auto entry = m_program_cache.find(*candidate);
					if (entry == m_program_cache.end()) continue;
					if (entry->second.skip_dispatch) {
						in_flight_or_skipped = true;
						break;
					}
					for (const auto& mod: entry->second.modules) {
						existing_modules.push_back(&mod);
					}
				}
			}
			UnlockPrograms();
		}
		if (in_flight_or_skipped) {
			note_result(false, true, false);
			return;
		}
		if (!existing_modules.empty()) {
			std::vector<const ShaderModule*> need_pipeline;
			{
				std::scoped_lock lock(m_async_mutex);
				for (const auto* mod: existing_modules) {
					const bool ready = m_claimed_compute.contains(mod->id) ||
					                   m_async_ready_compute.contains(mod->id)
#if defined(ANYPS5_KYTY)
					                   || m_installed_compute_ready.contains(mod->id) ||
					                   m_released_compute.contains(mod->id)
#endif
					                   ;
					if (!ready) {
						need_pipeline.push_back(mod);
					}
				}
			}
			bool initiated = false;
			for (const auto* mod: need_pipeline) {
				if (stop.stop_requested()) return;
				if (!m_graphics.precache_rebuild_vulkan && ComputePipelineOnDisk(m_graphics, *mod)) {
					continue;
				}
				if (foreground_busy()) {
					note_yield();
					return;
				}
				CreateManifestComputePipeline(*mod, false, stop, false, true);
				initiated = true;
			}
			note_result(initiated, !initiated, false);
			return;
		}

		auto admitted = state.AdmitRegistration(stop, code.size(), false);
		if (!admitted) {
			if (!stop.stop_requested()) note_yield();
			return;
		}
		PreparedComputeRecipe prepared;
		const auto what = fmt::format("registration compute {:016x}", hash);
		const bool prepared_ok = RunDroppable(state.dropped, false, hash, 0, what, [&] {
			prepared = PrepareComputeModules(hash, code, header, {});
		}, true);
		if (!prepared_ok || prepared.modules.empty() || stop.stop_requested()) {
			admitted.Reset();
			if (!stop.stop_requested()) {
				note_result(false, false, true, "compute",
				            !prepared_ok ? "prepare_dropped" : "no_compute_recipe");
			}
			return;
		}

		constexpr size_t                 MaxRegistrationVariants = 4u;
		std::vector<const ShaderModule*> ready_modules;
		bool                             any_built = false;
		bool                             yielded   = false;
		std::string                      last_reason;
		const size_t variant_count = std::min(prepared.modules.size(), MaxRegistrationVariants);
		for (size_t i = 0; i < variant_count && !stop.stop_requested(); ++i) {
			if (i != 0 && foreground_busy()) {
				yielded = true;
				break;
			}
			auto& record = prepared.modules[i];
			SetHostInput(record);
			const auto& compute_input = std::get<ShaderComputeInputInfo>(record.input);
			const auto  key           = ManifestProgramKey(record, false, &compute_input);
			const bool  runtime_stride = RuntimeStride(ShaderType::Compute, key.hash);
			const std::vector<uint32_t> user_data(record.user_data_count);
			auto options = StageCompileOptions(compute_input, m_graphics.subgroup_size);
			SetShaderCompileOptions(options, key.hash, user_data, {}, RayTracing::NativeTraversals(),
			                        {.runtime_buffers  = record.runtime_buffers,
			                         .runtime_samplers = record.runtime_samplers});

			auto                specialization = record.specialization;
			const ShaderModule* compiled       = nullptr;
			bool                already_busy   = false;
			{
				LockPrograms();
				already_busy = m_in_flight.contains(key);
				if (!already_busy) {
					compiled = FindCompiledModule(key, specialization, record.push_data_cursor, false,
					                              record.function_code);
				}
				UnlockPrograms();
			}
			if (already_busy) {
				continue;
			}
			if (compiled != nullptr) {
				ready_modules.push_back(compiled);
				continue;
			}

			std::shared_ptr<ShaderRecompiler::IR::ResourcePlan> plan;
			std::optional<ShaderModule>                         module;
			std::vector<uint32_t>                               spirv;
			std::vector<uint32_t>                               plain_spirv;
			std::string                                         refusal;
			std::string                                         build_refusal;
			const bool ran = RunDroppable(state.dropped, false, hash, 0, what, [&] {
				auto source = PrepareManifestShader(record, code, options, refusal);
				if (!source) return;
				if (source->linked) {
					refusal = "linked_calls";
					return;
				}
				auto translated = ShaderRecompiler::TranslateProgram(source->decoded, options);
				plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(
				    ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
				if (!ResolveManifestSpecialization(record, translated.program, *plan, specialization, refusal)) {
					return;
				}
				ShaderRecompiler::IR::ResourceSpecialization addressed;
				FinishManifestSpecialization(record, *plan, runtime_stride, specialization, &addressed);
				for (const auto* shape: {&addressed, &specialization}) {
					LockPrograms();
					compiled = FindCompiledModule(key, *shape, record.push_data_cursor, false, record.function_code);
					UnlockPrograms();
					if (compiled != nullptr) return;
				}
				module = BuildModule(key, options, std::move(translated), specialization, record.function_code,
				                     record.push_data_cursor, spirv, plain_spirv, &build_refusal);
			}, true);
			if (!ran || stop.stop_requested()) {
				if (!ran && last_reason.empty()) last_reason = "dropped_exception";
				if (module) DestroyModule(*module);
				continue;
			}
			if (compiled != nullptr) {
				if (module) DestroyModule(*module);
				ready_modules.push_back(compiled);
				continue;
			}
			if (!module) {
				if (last_reason.empty()) {
					last_reason = !build_refusal.empty() ? build_refusal : (!refusal.empty() ? refusal : "build_refused");
				}
				continue;
			}
			if (m_spill != nullptr) {
				SpillShaderModules(m_graphics.device, *m_spill, SplitDescriptorSets(m_graphics), *module, spirv,
				                   plain_spirv);
			}
			uint64_t deferred_module_id = 0;
			{
				LockPrograms();
				auto       entry   = m_program_cache.find(key);
				const bool created = entry == m_program_cache.end();
				if (created) {
					entry = m_program_cache.try_emplace(key, Program {}).first;
					entry->second.UseLinkedPlan(std::move(*plan));
				}
				auto& program  = entry->second;
				compiled       = FindCompiledModule(key, specialization, record.push_data_cursor, false,
				                                    record.function_code);
				const bool same_kind = program.call_source == nullptr;
				if (compiled != nullptr || program.skip_dispatch || !same_kind) {
					DestroyModule(*module);
				} else {
					auto& added_module     = program.modules.emplace_back(std::move(*module));
					added_module.plan      = program.resource_plan.get();
					added_module.held_plan = program.resource_plan;
					compiled               = &added_module;
					deferred_module_id     = compiled->id;
					any_built              = true;
				}
				UnlockPrograms();
			}
			if (deferred_module_id != 0) {
				DeferRegistrationStore(deferred_module_id, key, std::move(spirv), std::move(plain_spirv));
			}
			if (compiled != nullptr) {
				ready_modules.push_back(compiled);
			}
		}
		admitted.Reset();

		bool initiated_pipeline = false;
		for (const auto* mod: ready_modules) {
			if (stop.stop_requested()) return;
			if (foreground_busy()) {
				yielded = true;
				break;
			}
			bool already_ready = false;
			{
				std::scoped_lock lock(m_async_mutex);
				already_ready = m_claimed_compute.contains(mod->id) ||
				                m_async_ready_compute.contains(mod->id)
#if defined(ANYPS5_KYTY)
				                || m_installed_compute_ready.contains(mod->id) ||
				                m_released_compute.contains(mod->id)
#endif
				                ;
			}
			if (already_ready) continue;
			CreateManifestComputePipeline(*mod, false, stop, false, true);
			initiated_pipeline = true;
		}
		if (any_built || initiated_pipeline) {
			note_result(true, false, false);
		} else if (yielded) {
			note_yield();
		} else if (!ready_modules.empty()) {
			note_result(false, true, false);
		} else if (!stop.stop_requested()) {
			note_result(false, false, true, "compute", last_reason);
		}
		return;
	}

	if (registration.has_vertex) {
		ShaderVertexInputInfo vinfo {};
		vinfo.logical_stage            = ShaderType::Vertex;
		vinfo.wave_size                = registration.vertex.wave_size;
		vinfo.scratch_size_dwords      = registration.vertex.scratch_size_dwords;
		vinfo.lds_size_dwords          = registration.vertex.lds_size_dwords;
		vinfo.pa_cl_vs_out_cntl        = registration.vertex.pa_cl_vs_out_cntl;
		vinfo.has_dynamic_vertex_fetch = registration.vertex.has_dynamic_fetch;
		vinfo.fetch_attrib_reg         = registration.vertex.fetch_attrib_reg;
		vinfo.fetch_buffer_reg         = registration.vertex.fetch_buffer_reg;

		ManifestModule record {
		    .stage            = ShaderType::Vertex,
		    .code_hash        = hash,
		    .user_data_count  = registration.vertex.user_sgpr,
		    .push_data_cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(ShaderType::Vertex),
		    .generic_graphics = true,
		    .input            = vinfo,
		};
		SetHostInput(record);
		auto exact_record             = record;
		exact_record.generic_graphics = false;
		const auto exact_key          = ManifestProgramKey(exact_record, false);
		const auto generic_key        = ManifestProgramKey(record, false);

		bool already_cached = false;
		{
			LockPrograms();
			already_cached = m_program_cache.contains(exact_key) || m_program_cache.contains(generic_key) ||
			                 m_in_flight.contains(exact_key) || m_in_flight.contains(generic_key);
			UnlockPrograms();
		}
		if (already_cached) {
			note_result(false, true, false);
			return;
		}

		auto admitted = state.AdmitRegistration(stop, code.size(), false);
		if (!admitted) {
			if (!stop.stop_requested()) note_yield();
			return;
		}
		const std::vector<uint32_t> user_data(record.user_data_count);
		auto options = StageCompileOptions(std::get<ShaderVertexInputInfo>(record.input), m_graphics.subgroup_size);
		SetShaderCompileOptions(options, generic_key.hash, user_data, {}, RayTracing::NativeTraversals(),
		                        {.generic_graphics = true});

		std::shared_ptr<ShaderRecompiler::IR::ResourcePlan> plan;
		std::optional<ShaderModule>                         module;
		ShaderRecompiler::IR::ResourceSpecialization        specialization;
		std::vector<uint32_t>                               spirv;
		std::vector<uint32_t>                               plain_spirv;
		std::string                                         refusal;
		std::string                                         build_refusal;
		const auto what = fmt::format("registration vertex {:016x}", hash);
		const bool ran = RunDroppable(state.dropped, false, hash, 0, what, [&] {
			auto source = PrepareManifestShader(record, code, options, refusal);
			if (!source) return;
			if (source->linked) {
				refusal = "linked_calls";
				return;
			}
			auto translated = ShaderRecompiler::TranslateProgram(source->decoded, options);
			plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(
			    ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
			if (!ResolveManifestSpecialization(record, translated.program, *plan, specialization, refusal)) {
				return;
			}
			FinishManifestSpecialization(record, *plan, RuntimeStride(ShaderType::Vertex, generic_key.hash),
			                             specialization);
			module = BuildModule(generic_key, options, std::move(translated), specialization, {},
			                     record.push_data_cursor, spirv, plain_spirv, &build_refusal);
		}, true);
		admitted.Reset();
		if (!ran || !module || stop.stop_requested()) {
			if (module) DestroyModule(*module);
			if (!stop.stop_requested()) {
				const std::string_view reason =
				    !ran ? "dropped_exception"
				         : (!build_refusal.empty() ? std::string_view {build_refusal}
				                                   : (!refusal.empty() ? std::string_view {refusal} : "build_refused"));
				note_result(false, false, true, "vertex", reason);
			}
			return;
		}
		if (m_spill != nullptr) {
			SpillShaderModules(m_graphics.device, *m_spill, SplitDescriptorSets(m_graphics), *module, spirv,
			                   plain_spirv);
		}
		bool     added              = false;
		bool     skipped            = false;
		uint64_t deferred_module_id = 0;
		{
			LockPrograms();
			if (m_program_cache.contains(exact_key) ||
			    FindCompiledModule(generic_key, specialization, record.push_data_cursor, true) != nullptr) {
				DestroyModule(*module);
				skipped = true;
			} else {
				auto       entry   = m_program_cache.find(generic_key);
				const bool created = entry == m_program_cache.end();
				if (created) {
					entry = m_program_cache.try_emplace(generic_key, Program {}).first;
					entry->second.UseLinkedPlan(std::move(*plan));
				}
				auto& program = entry->second;
				if (program.skip_dispatch || program.call_source != nullptr) {
					DestroyModule(*module);
					skipped = true;
				} else {
					auto& added_module     = program.modules.emplace_back(std::move(*module));
					added_module.plan      = program.resource_plan.get();
					added_module.held_plan = program.resource_plan;
					deferred_module_id     = added_module.id;
					m_has_generic_graphics.store(true, std::memory_order_relaxed);
					if (program.GenericModule(record.push_data_cursor) != nullptr) {
						m_generic_graphics_stages.insert({generic_key.stage, generic_key.hash});
					}
					added = true;
				}
			}
			UnlockPrograms();
		}
		if (deferred_module_id != 0) {
			DeferRegistrationStore(deferred_module_id, generic_key, std::move(spirv), std::move(plain_spirv));
		}
		note_result(added, skipped, !added && !skipped, "vertex", "cache_insert_skipped");
	}
}

bool PipelineCache::ProvideCode(uint64_t hash, std::span<const uint32_t> code, bool from_guest) {
	auto& state = *m_manifest;
	{
		std::scoped_lock lock(state.mutex);
		const auto       found = state.code.find(hash);
		if (found == state.code.end()) {
			return false;
		}
		auto& entry = found->second;
		const auto mapped_first = [&](uint32_t index) {
			if (state.module_rank[index] <= MappedRank) {
				return false;
			}
			state.module_rank[index] = MappedRank;
			return true;
		};
		if (entry.mapped) {
			for (const auto index: from_guest ? std::exchange(entry.early, {}) : std::vector<uint32_t> {}) {
				if (!mapped_first(index)) {
					continue;
				}
				if (const auto queued = std::ranges::find(state.module_jobs, index);
				    queued != state.module_jobs.end()) {
					state.module_jobs.erase(queued);
					state.QueueModule(index);
				}
			}
			return false;
		}
		entry.words  = std::make_shared<const std::vector<uint32_t>>(code.begin(), code.end());
		entry.mapped = true;
		for (const auto index: entry.waiting) {
			if (from_guest) {
				mapped_first(index);
			}
			if (--state.missing_code[index] == 0 && state.Runnable(index)) {
				state.QueueModule(index);
			}
		}
		if (entry.readers == 0) entry.words = nullptr;
		if (!from_guest) {
			entry.early = entry.waiting;
		}
		entry.waiting     = {};
		state.logged_idle = false;
	}
	state.available.notify_all();
	return true;
}

namespace {

constexpr uint64_t CodeStoreMagic = 0x3145444F4359544Bull;
constexpr uint32_t ScanMark       = 0xffffffffu;
constexpr uint32_t ScanVersion    = 2;
struct CodeRecord {
	uint64_t hash;
	uint32_t words;
	uint32_t compressed_bytes;
};

bool ReadCodeRecord(const CodeRecord& record, const uint8_t* compressed, std::vector<uint32_t>& words) {
	const auto bytes = uint64_t {record.words} * sizeof(uint32_t);
	if (ZSTD_getFrameContentSize(compressed, record.compressed_bytes) != bytes) {
		return false;
	}
	words.resize(record.words);
	return ZSTD_decompress(words.data(), bytes, compressed, record.compressed_bytes) == bytes;
}

constexpr std::string_view ShaderFooterMagic = "barefoot";
constexpr size_t ShaderFooterSize = 0x30;

std::span<const uint8_t> ShaderProgramAt(std::span<const uint8_t> data, size_t footer_offset) {
	if (data.size() - footer_offset < ShaderFooterSize ||
	    std::memcmp(data.data() + footer_offset, ShaderFooterMagic.data(), ShaderFooterMagic.size()) != 0) {
		return {};
	}
	std::array<uint32_t, 8> footer {};
	std::memcpy(footer.data(), data.data() + footer_offset, sizeof(footer));
	const auto program = Common::AlignUp(uint64_t {footer[5]}, 16) + footer[6];
	const auto before = Common::AlignUp(program, 16) + Common::AlignUp(uint64_t {footer[7]}, 16);
	if (footer[4] != 1 || footer[5] == 0 || program % 4 != 0 || before > footer_offset) {
		return {};
	}
	return data.subspan(footer_offset - before, program);
}

template <typename Found>
uint32_t FindShaderPrograms(std::span<const uint8_t> data, Found&& found) {
	const std::string_view text(reinterpret_cast<const char*>(data.data()), data.size());
	uint32_t count = 0;
	for (size_t at = text.find(ShaderFooterMagic); at != std::string_view::npos;
	     at = text.find(ShaderFooterMagic, at + 1)) {
		const auto program = ShaderProgramAt(data, at);
		if (!program.empty()) {
			found(program);
			count++;
		}
	}
	return count;
}

template <typename Found>
void FindShaderCreationRecords(std::span<const uint8_t> data, Found&& found) {
	constexpr std::string_view Magic("1234\x18\0\0\0", 8);
	constexpr size_t HeaderSize = 96;
	const std::string_view text(reinterpret_cast<const char*>(data.data()), data.size());
	for (size_t at = text.find(Magic); at != std::string_view::npos; at = text.find(Magic, at + Magic.size())) {
		if (data.size() - at < HeaderSize) {
			break;
		}
		std::array<uint32_t, 2> sizes {};
		std::memcpy(sizes.data(), data.data() + at + 64, sizeof(sizes));
		const auto [header, code] = sizes;
		if (header < HeaderSize || header > data.size() - at || code < ShaderFooterSize ||
		    code > data.size() - at - header) {
			continue;
		}
		const auto program = ShaderProgramAt(data, at + header + code - ShaderFooterSize);
		if (!program.empty() && program.data() == data.data() + at + header) {
			found(data.subspan(at, size_t {header} + code));
		}
	}
}

bool Lz4Decompress(std::span<const uint8_t> src, std::span<uint8_t> dst) {
	size_t     s      = 0;
	size_t     d      = 0;
	const auto length = [&](size_t& value) {
		for (uint8_t more = 255; more == 255;) {
			if (s == src.size()) {
				return false;
			}
			more = src[s++];
			value += more;
		}
		return true;
	};
	while (s < src.size()) {
		const auto token    = src[s++];
		size_t     literals = token >> 4u;
		if ((literals == 15 && !length(literals)) || literals > src.size() - s || literals > dst.size() - d) {
			return false;
		}
		std::memcpy(dst.data() + d, src.data() + s, literals);
		s += literals;
		d += literals;
		if (s == src.size()) {
			break;
		}
		if (src.size() - s < 2) {
			return false;
		}
		const size_t offset = src[s] | (size_t {src[s + 1]} << 8u);
		s += 2;
		size_t match = token & 15u;
		if (offset == 0 || offset > d || (match == 15 && !length(match)) || match + 4 > dst.size() - d) {
			return false;
		}
		for (const auto end = d + match + 4; d < end; d++) {
			dst[d] = dst[d - offset];
		}
	}
	return d == dst.size();
}

template <typename Found>
void FindCompressedShaders(std::span<const uint8_t> data, std::vector<uint8_t>& shader, Found&& found) {
	constexpr std::string_view Magic      = "barefoot";
	constexpr size_t           FooterSize = 0x30;
	constexpr uint32_t         MaxSize    = 4u << 20u;
	constexpr uint64_t         MaxStored  = 256u << 10u;
	const std::string_view     text(reinterpret_cast<const char*>(data.data()), data.size());
	const auto                 word = [&](uint64_t at) {
		uint32_t value = 0;
		std::memcpy(&value, data.data() + at, sizeof(value));
		return value;
	};
	uint64_t done = 0;
	for (size_t at = text.find(Magic); at != std::string_view::npos; at = text.find(Magic, at + 1)) {
		if (at < done) {
			continue;
		}
		if (data.size() - at >= FooterSize) {
			const auto program = Common::AlignUp(uint64_t {word(at + 20)}, 16) + word(at + 24);
			const auto before  = program + Common::AlignUp(uint64_t {word(at + 28)}, 16);
			if (word(at + 16) == 1 && word(at + 20) != 0 && program % 4 == 0 && before <= at) {
				continue;
			}
		}
		for (uint64_t end = at + FooterSize - 4; end <= at + FooterSize + 64 && end + 5 <= data.size(); end++) {
			const auto size = word(end);
			if (data[end + 4] >= 8 || size < 64 || size > MaxSize) {
				continue;
			}
			const auto most = std::min({uint64_t {size}, end - 4, MaxStored});
			for (uint64_t stored = std::max<uint64_t>(size / 16, end - at); stored <= most; stored++) {
				if (word(end - 4 - stored) != stored) {
					continue;
				}
				shader.resize(size);
				if (Lz4Decompress(data.subspan(end - stored, stored), shader)) {
					found(std::span<const uint8_t>(shader));
					done = end;
					break;
				}
			}
			if (done == end) {
				break;
			}
		}
	}
}

struct SpanReader {
	std::span<const uint8_t> data;
	size_t                   at = 0;
	bool                     ok = true;

	bool Skip(uint64_t bytes) {
		if (at > data.size() || data.size() - at < bytes) {
			ok = false;
			at = data.size();
		} else {
			at += bytes;
		}
		return ok;
	}
	template <typename T>
	T Get() {
		T value {};
		const auto from = at;
		if (Skip(sizeof(T))) {
			std::memcpy(&value, data.data() + from, sizeof(T));
		}
		return value;
	}
	std::string String() {
		const auto  length = Get<int32_t>();
		const auto  units  = length < 0 ? -int64_t {length} : int64_t {length};
		const auto  unit   = length < 0 ? 2u : 1u;
		const auto  from   = at;
		std::string text;
		if (units > 0 && Skip(units * unit)) {
			for (int64_t i = 0; i + 1 < units; i++) {
				text.push_back(static_cast<char>(data[from + i * unit]));
			}
		}
		return text;
	}
};

template <typename Found>
bool ForEachUnrealShader(std::span<const uint8_t> archive, Found&& found) {
	SpanReader reader {archive};
	const auto array = [&](uint32_t element) {
		const auto count = reader.Get<uint32_t>();
		return reader.Skip(uint64_t {count} * element) ? count : 0;
	};
	if (reader.Get<uint32_t>() != 2) {
		return false;
	}
	array(20);
	array(20);
	array(16);
	const auto table   = reader.at + 4;
	const auto shaders = array(17);
	array(16);
	array(4);
	if (!reader.ok) {
		return false;
	}
	const auto code = archive.subspan(reader.at);
	bool complete = true;
	for (uint32_t i = 0; i < shaders; i++) {
		SpanReader entry {archive, table + i * 17};
		const auto offset = entry.Get<uint64_t>();
		const auto stored = entry.Get<uint32_t>();
		const auto size   = entry.Get<uint32_t>();
		if (offset <= code.size() && stored <= code.size() - offset) {
			found(code.subspan(offset, stored), size, i, shaders);
		} else {
			complete = false;
		}
	}
	return complete;
}

template <typename Visit>
bool VisitUnrealFrozenIndex(std::span<const uint8_t> data, Visit&& visit) {
	constexpr size_t EntryStride = 80;
	constexpr size_t DirStride   = 80;
	constexpr size_t FileStride  = 32;
	constexpr size_t MaxString   = 1u << 16u;
	if (data.size() < 0x58u) {
		return false;
	}
	const auto read_u32 = [&](size_t at, uint32_t& out) -> bool {
		if (at > data.size() || data.size() - at < sizeof(uint32_t)) return false;
		std::memcpy(&out, data.data() + at, sizeof(out));
		return true;
	};
	const auto read_i32 = [&](size_t at, int32_t& out) -> bool {
		if (at > data.size() || data.size() - at < sizeof(int32_t)) return false;
		std::memcpy(&out, data.data() + at, sizeof(out));
		return true;
	};
	const auto read_i64 = [&](size_t at, int64_t& out) -> bool {
		if (at > data.size() || data.size() - at < sizeof(int64_t)) return false;
		std::memcpy(&out, data.data() + at, sizeof(out));
		return true;
	};
	const auto read_relptr = [&](size_t field_pos, std::optional<size_t>& target) -> bool {
		int64_t raw = 0;
		if (!read_i64(field_pos, raw)) return false;
		if ((raw & 1) == 0) {
			target = std::nullopt;
			return raw == 0;
		}
		const int64_t delta = raw >> 1;
		if (delta < 0) {
			const uint64_t back = static_cast<uint64_t>(-(delta + 1)) + 1u;
			if (back > field_pos) return false;
			target = field_pos - static_cast<size_t>(back);
		} else {
			const uint64_t fwd = static_cast<uint64_t>(delta);
			if (fwd > data.size() - field_pos) return false;
			target = field_pos + static_cast<size_t>(fwd);
		}
		return true;
	};
	const auto read_bit_allocated = [&](size_t array_pos, uint32_t index, bool& allocated) -> bool {
		std::optional<size_t> bits_ptr;
		int32_t               num_bits = 0;
		if (!read_relptr(array_pos, bits_ptr) || !read_i32(array_pos + 8u, num_bits) || num_bits < 0) {
			return false;
		}
		if (!bits_ptr.has_value() || static_cast<uint32_t>(num_bits) == 0u) {
			allocated = true;
			return true;
		}
		if (index >= static_cast<uint32_t>(num_bits)) {
			allocated = false;
			return true;
		}
		uint32_t word = 0;
		if (!read_u32(*bits_ptr + size_t {index >> 5u} * sizeof(uint32_t), word)) {
			return false;
		}
		allocated = ((word >> (index & 31u)) & 1u) != 0u;
		return true;
	};
	const auto read_utf16_string = [&](size_t field_pos, std::string& out) -> bool {
		out.clear();
		std::optional<size_t> str_ptr;
		int32_t               num = 0;
		if (!read_relptr(field_pos, str_ptr) || !read_i32(field_pos + 8u, num) || num < 0) {
			return false;
		}
		if (!str_ptr.has_value() || num <= 1) {
			return true;
		}
		const size_t chars = static_cast<size_t>(num - 1);
		if (chars > MaxString || chars > (data.size() - *str_ptr) / 2u) {
			return false;
		}
		out.reserve(chars);
		for (size_t i = 0; i < chars; ++i) {
			uint16_t unit = 0;
			std::memcpy(&unit, data.data() + *str_ptr + i * 2u, sizeof(unit));
			if (unit == 0u) break;
			if (unit < 0x80u) {
				out.push_back(static_cast<char>(unit));
			} else if (unit < 0x800u) {
				out.push_back(static_cast<char>(0xC0u | (unit >> 6u)));
				out.push_back(static_cast<char>(0x80u | (unit & 0x3Fu)));
			} else {
				out.push_back(static_cast<char>(0xE0u | (unit >> 12u)));
				out.push_back(static_cast<char>(0x80u | ((unit >> 6u) & 0x3Fu)));
				out.push_back(static_cast<char>(0x80u | (unit & 0x3Fu)));
			}
		}
		return true;
	};

	std::string mount_point;
	if (!read_utf16_string(0x00u, mount_point)) {
		return false;
	}
	std::optional<size_t> ent_ptr;
	int32_t               ent_num = 0;
	if (!read_relptr(0x10u, ent_ptr) || !read_i32(0x18u, ent_num) || ent_num < 0) {
		return false;
	}
	if (ent_num > 0 && (!ent_ptr.has_value() || static_cast<size_t>(ent_num) > (data.size() - *ent_ptr) / EntryStride)) {
		return false;
	}
	std::optional<size_t> dir_ptr;
	int32_t               dir_num = 0;
	if (!read_relptr(0x20u, dir_ptr) || !read_i32(0x28u, dir_num) || dir_num < 0) {
		return false;
	}
	if (dir_num > 0 && (!dir_ptr.has_value() || static_cast<size_t>(dir_num) > (data.size() - *dir_ptr) / DirStride)) {
		return false;
	}
	std::string dir_name;
	std::string file_name;
	for (uint32_t d = 0; d < static_cast<uint32_t>(dir_num); ++d) {
		bool dir_allocated = false;
		if (!read_bit_allocated(0x30u, d, dir_allocated)) return false;
		if (!dir_allocated) continue;
		const size_t dir_pos = *dir_ptr + size_t {d} * DirStride;
		if (!read_utf16_string(dir_pos, dir_name)) return false;
		std::optional<size_t> file_ptr;
		int32_t               file_num = 0;
		if (!read_relptr(dir_pos + 0x10u, file_ptr) || !read_i32(dir_pos + 0x18u, file_num) || file_num < 0) {
			return false;
		}
		if (file_num == 0 || !file_ptr.has_value()) continue;
		if (static_cast<size_t>(file_num) > (data.size() - *file_ptr) / FileStride) return false;
		for (uint32_t f = 0; f < static_cast<uint32_t>(file_num); ++f) {
			bool file_allocated = false;
			if (!read_bit_allocated(dir_pos + 0x20u, f, file_allocated)) return false;
			if (!file_allocated) continue;
			const size_t file_pos    = *file_ptr + size_t {f} * FileStride;
			int32_t      entry_index = -1;
			if (!read_utf16_string(file_pos, file_name) || !read_i32(file_pos + 0x10u, entry_index)) {
				return false;
			}
			if (entry_index < 0 || entry_index >= ent_num) continue;
			const size_t entry_pos = *ent_ptr + static_cast<size_t>(entry_index) * EntryStride;
			int64_t      offset    = 0;
			int64_t      stored    = 0;
			int64_t      length    = 0;
			int32_t      blocks    = 0;
			uint32_t     method    = 0;
			if (!read_i64(entry_pos + 0x00u, offset) || !read_i64(entry_pos + 0x08u, stored) ||
			    !read_i64(entry_pos + 0x10u, length) || !read_i32(entry_pos + 0x38u, blocks) ||
			    !read_u32(entry_pos + 0x44u, method)) {
				return false;
			}
			const uint8_t flags = data[entry_pos + 0x48u];
			if (offset < 0 || stored < 0 || length < 0 || blocks < 0) continue;
			if ((flags & 0x03u) != 0u) continue;
			std::string full_name;
			full_name.reserve(dir_name.size() + file_name.size());
			full_name.append(dir_name);
			full_name.append(file_name);
			visit(std::move(full_name), static_cast<uint64_t>(offset), static_cast<uint64_t>(length),
			      static_cast<uint64_t>(stored), method, static_cast<uint64_t>(blocks));
		}
	}
	return true;
}

bool HasUnrealShaderAssetExport(std::span<const uint8_t> data) {
	constexpr uint32_t PackageTag = 0x9E2A83C1u;
	if (data.size() < 96u) {
		return false;
	}
	SpanReader reader {data};
	if (reader.Get<uint32_t>() != PackageTag) {
		return false;
	}
	const auto legacy_ver = reader.Get<int32_t>();
	if (legacy_ver > -6 || legacy_ver < -8) {
		return false;
	}
	reader.Skip(4);
	const auto ue4_ver = reader.Get<int32_t>();
	reader.Skip(4);
	const auto custom_count = reader.Get<int32_t>();
	if (!reader.ok || custom_count < 0 || custom_count > 4096 || !reader.Skip(static_cast<size_t>(custom_count) * 20u)) {
		return false;
	}
	reader.Skip(4);
	reader.String();
	const auto package_flags = reader.Get<uint32_t>();
	const auto name_count    = reader.Get<int32_t>();
	const auto name_offset   = reader.Get<int32_t>();
	if (!reader.ok) {
		return false;
	}
	if ((package_flags & 0x80000000u) == 0u && (ue4_ver == 0 || ue4_ver >= 516)) {
		reader.String();
	}
	if (ue4_ver == 0 || ue4_ver >= 459) {
		reader.Skip(8);
	}
	const auto export_count  = reader.Get<int32_t>();
	const auto export_offset = reader.Get<int32_t>();
	const auto import_count  = reader.Get<int32_t>();
	const auto import_offset = reader.Get<int32_t>();
	if (!reader.ok || name_count <= 0 || name_count > 131072 || name_offset <= 0 ||
	    static_cast<size_t>(name_offset) >= data.size() || import_count <= 0 || import_count > 131072 ||
	    import_offset <= 0 || static_cast<size_t>(import_offset) >= data.size() || export_count <= 0 ||
	    export_offset <= 0 || static_cast<size_t>(export_offset) + sizeof(int32_t) > data.size()) {
		return false;
	}
	SpanReader name_reader {data, static_cast<size_t>(name_offset)};
	std::vector<std::string> names;
	names.reserve(static_cast<size_t>(name_count));
	const bool has_name_hashes = ue4_ver == 0 || ue4_ver >= 504;
	for (int32_t i = 0; i < name_count && name_reader.ok; ++i) {
		names.push_back(name_reader.String());
		if (has_name_hashes) {
			name_reader.Skip(4);
		}
	}
	if (!name_reader.ok || names.size() != static_cast<size_t>(name_count)) {
		return false;
	}
	int32_t class_index = 0;
	std::memcpy(&class_index, data.data() + static_cast<size_t>(export_offset), sizeof(class_index));
	if (class_index >= 0) {
		return false;
	}
	const uint64_t imp_idx = static_cast<uint64_t>(-static_cast<int64_t>(class_index) - 1);
	if (imp_idx >= static_cast<uint64_t>(import_count)) {
		return false;
	}
	const size_t imp_pos = static_cast<size_t>(import_offset) + static_cast<size_t>(imp_idx) * 28u;
	if (imp_pos + 28u > data.size()) {
		return false;
	}
	int32_t obj_name_idx = -1;
	std::memcpy(&obj_name_idx, data.data() + imp_pos + 20u, sizeof(obj_name_idx));
	if (obj_name_idx < 0 || static_cast<size_t>(obj_name_idx) >= names.size()) {
		return false;
	}
	const std::string_view cls = names[static_cast<size_t>(obj_name_idx)];
	return cls == "Material" || cls == "MaterialInstanceConstant" || cls == "MaterialInstance" ||
	       cls == "MaterialFunction" || cls == "LandscapeMaterialInstanceConstant" || cls == "NiagaraSystem" ||
	       cls == "NiagaraScript" || cls == "NiagaraEmitter" || cls == "World";
}

template <typename Read, typename Archive, typename Assets>
bool ForEachUnrealEntry(uint64_t size, Read&& read, Archive&& archive, Assets&& assets, bool inventory) {
	constexpr uint32_t   Magic           = 0x5A6F12E1u;
	constexpr uint64_t   MaxAsset        = 1u << 20u;
	constexpr uint64_t   MaxMaterialUexp = 32u << 20u;
	std::vector<uint8_t> data;
	const auto           tail = std::min<uint64_t>(size, 1024);
	if (!read(size - tail, tail, data)) {
		return false;
	}
	size_t magic = 0;
	for (size_t at = data.size() >= 24 ? data.size() - 24 : 0; at > 17 && magic == 0; at--) {
		if (std::memcmp(data.data() + at, &Magic, 4) == 0) {
			magic = at;
		}
	}
	if (magic == 0) {
		return false;
	}
	SpanReader footer {data, magic + 4};
	const auto version      = footer.Get<uint32_t>();
	const auto index_offset = footer.Get<uint64_t>();
	const auto index_size   = footer.Get<uint64_t>();
	footer.Skip(20);
	const bool frozen_index = version == 9 && footer.Get<uint8_t>() != 0;
	std::array<bool, 6> zlib {false, version < 8};
	for (size_t method = 1; version >= 8 && method < zlib.size() && footer.Skip(0) &&
	                        footer.data.size() - footer.at >= 32;
	     method++) {
		const auto* name = reinterpret_cast<const char*>(data.data() + footer.at);
		zlib[method]     = std::string_view(name, strnlen(name, 32)) == "Zlib";
		footer.Skip(32);
	}
	const bool legacy = (version >= 3 && version <= 8) || (version == 9 && !frozen_index);
	const bool frozen = version == 9 && frozen_index;
	if (!footer.ok || (version >= 4 && data[magic - 1] != 0) || (!legacy && !frozen && version != 10 && version != 11) ||
	    index_offset > size || index_size > size - index_offset || index_size > (256u << 20u) ||
	    !read(index_offset, index_size, data)) {
		return false;
	}
	std::vector<uint8_t> entry_data;
	std::vector<uint8_t> inflated;
	struct DeferredUexp {
		std::string name;
		uint64_t    offset = 0;
		uint64_t    length = 0;
		uint64_t    stored = 0;
		uint32_t    method = 0;
		uint64_t    blocks = 0;
		uint64_t    header = 0;
	};
	bool                                          saw_shader_archive = false;
	std::unordered_set<std::string>               umap_stems;
	std::unordered_map<std::string, DeferredUexp> uasset_entries;
	std::vector<DeferredUexp>                     large_uexps;
	const auto read_entry_payload = [&](uint64_t offset, uint64_t length, uint64_t stored, uint32_t method,
	                                    uint64_t blocks, uint64_t header, std::span<const uint8_t>& out,
	                                    bool require_full) -> bool {
		if (!read(offset, header + stored, entry_data)) {
			return false;
		}
		SpanReader copy {entry_data, 8};
		if (copy.Get<uint64_t>() != stored || copy.Get<uint64_t>() != length) {
			return false;
		}
		if (method == 0) {
			out = std::span<const uint8_t>(entry_data).subspan(header);
			return true;
		}
		copy.Skip(4 + 20 + 4);
		inflated.resize(length);
		const uint64_t base   = version < 5 ? offset : 0;
		uint64_t       filled = 0;
		for (uint64_t block = 0; block < blocks && copy.ok; block++) {
			const auto start = copy.Get<uint64_t>() - base;
			const auto end   = copy.Get<uint64_t>() - base;
			if (start < header || end < start || end > entry_data.size() || end - start > INT32_MAX) {
				break;
			}
			const auto decoded = stbi_zlib_decode_buffer(
			    reinterpret_cast<char*>(inflated.data() + filled), static_cast<int>(length - filled),
			    reinterpret_cast<const char*>(entry_data.data() + start), static_cast<int>(end - start));
			if (decoded <= 0) {
				break;
			}
			filled += static_cast<uint64_t>(decoded);
		}
		if (require_full && filled != length) {
			return false;
		}
		out = std::span<const uint8_t>(inflated).first(filled);
		return true;
	};
	const auto visit = [&](std::string name, uint64_t offset, uint64_t length, uint64_t stored, uint32_t method,
	                       uint64_t blocks) {
		std::ranges::transform(name, name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		const bool is_archive  = name.ends_with(".ushaderbytecode");
		const bool is_manifest = inventory && name.ends_with(".kpm");
		if (inventory && name.ends_with(".upipelinecache")) {
			assets(name, {});
			return;
		}
		const bool     is_global      = name.ends_with(".bin");
		const bool     is_map         = name.ends_with(".umap");
		const bool     is_uexp        = name.ends_with(".uexp");
		const bool     is_uasset      = name.ends_with(".uasset");
		const bool     is_asset       = is_map || is_uexp || is_uasset;
		const uint64_t header         = 8 + 8 + 8 + 4 + 20 + (method != 0 ? 4 + 16 * blocks : 0) + 1 + 4;
		const bool     stored_archive = is_archive && method == 0;
		const bool     supported_comp = method == 0 || (method < zlib.size() && zlib[method]);
		const uint64_t limit          = is_manifest ? 64u << 20u : 256u << 20u;
		if (stored_archive && length > 0 && offset <= size && stored <= size - offset &&
		    header <= size - offset - stored && length <= limit) {
			saw_shader_archive = true;
		}
		if (is_map) {
			umap_stems.insert(name.substr(0, name.size() - 5u));
		} else if (is_uasset && supported_comp && length <= MaxAsset && offset <= size && stored <= size - offset &&
		           header <= size - offset - stored) {
			uasset_entries.emplace(name.substr(0, name.size() - 7u),
			                       DeferredUexp {{}, offset, length, stored, method, blocks, header});
		} else if (is_uexp && method == 0 && length > MaxAsset && length <= limit && offset <= size &&
		           stored <= size - offset && header <= size - offset - stored) {
			large_uexps.push_back({std::move(name), offset, length, stored, method, blocks, header});
			return;
		}
		const bool readable_asset = (is_manifest || is_global || (is_asset && (method != 0 || is_map || length <= MaxAsset))) &&
		                            supported_comp;
		std::span<const uint8_t> payload;
		if ((!stored_archive && !readable_asset) || offset > size || stored > size - offset ||
		    header > size - offset - stored || length > limit ||
		    !read_entry_payload(offset, length, stored, method, blocks, header, payload, is_manifest)) {
			if (is_manifest) assets(name, {});
			return;
		}
		is_archive ? archive(name, payload) : assets(name, payload);
	};
	const auto scan_deferred_uexps = [&]() {
		if (saw_shader_archive || large_uexps.empty()) {
			return;
		}
		for (const auto& cand: large_uexps) {
			const std::string stem = cand.name.substr(0, cand.name.size() - 5u);
			bool              keep = umap_stems.contains(stem);
			if (!keep && cand.length <= MaxMaterialUexp) {
				if (const auto it = uasset_entries.find(stem); it != uasset_entries.end()) {
					std::span<const uint8_t> uasset_payload;
					const auto&              ua = it->second;
					if (read_entry_payload(ua.offset, ua.length, ua.stored, ua.method, ua.blocks, ua.header,
					                       uasset_payload, true) &&
					    HasUnrealShaderAssetExport(uasset_payload)) {
						keep = true;
					}
				}
			}
			if (!keep) {
				continue;
			}
			std::span<const uint8_t> payload;
			if (read_entry_payload(cand.offset, cand.length, cand.stored, cand.method, cand.blocks, cand.header,
			                       payload, false)) {
				assets(cand.name, payload);
			}
		}
	};
	if (frozen) {
		const bool ok = VisitUnrealFrozenIndex(data, [&](std::string name, uint64_t offset, uint64_t length,
		                                                 uint64_t stored, uint32_t method, uint64_t blocks) {
			if (method < zlib.size()) {
				visit(std::move(name), offset, length, stored, method, blocks);
			}
		});
		if (ok) {
			scan_deferred_uexps();
		}
		return ok;
	}
	SpanReader index {data};
	index.String();
	if (legacy) {
		const auto entries = index.Get<uint32_t>();
		for (uint32_t entry = 0; entry < entries && index.ok; entry++) {
			auto           name   = index.String();
			const auto     offset = index.Get<uint64_t>();
			const auto     stored = index.Get<uint64_t>();
			const auto     length = index.Get<uint64_t>();
			const auto     method = index.Get<uint32_t>();
			uint64_t       blocks = 0;
			index.Skip(20);
			if (method != 0) {
				blocks = index.Get<uint32_t>();
				index.Skip(16 * blocks);
			}
			const auto flags = index.Get<uint8_t>();
			index.Skip(4);
			if (index.ok && (flags & 0x03u) == 0u && method < zlib.size()) {
				visit(std::move(name), offset, length, stored, method, blocks);
			}
		}
		if (index.ok) {
			scan_deferred_uexps();
		}
		return index.ok;
	}
	index.Skip(4 + 8);
	if (index.Get<uint32_t>() != 0) {
		index.Skip(8 + 8 + 20);
	}
	if (index.Get<uint32_t>() == 0) {
		return false;
	}
	const auto directory_offset = index.Get<uint64_t>();
	const auto directory_size   = index.Get<uint64_t>();
	index.Skip(20);
	const auto           encoded_size = index.Get<uint32_t>();
	const auto           encoded_at   = index.at;
	std::vector<uint8_t> directory;
	if (!index.Skip(encoded_size) || directory_offset > size || directory_size > size - directory_offset ||
	    directory_size > (256u << 20u) || !read(directory_offset, directory_size, directory)) {
		return false;
	}
	const auto encoded = std::span<const uint8_t>(data).subspan(encoded_at, encoded_size);
	SpanReader names {directory};
	const auto folders = names.Get<uint32_t>();
	for (uint32_t folder = 0; folder < folders && names.ok; folder++) {
		const auto folder_name = names.String();
		const auto files       = names.Get<uint32_t>();
		for (uint32_t file = 0; file < files && names.ok; file++) {
			auto       file_name = names.String();
			const auto entry     = names.Get<int32_t>();
			if (entry < 0) {
				continue;
			}
			SpanReader     reader {encoded, static_cast<size_t>(entry)};
			const auto     flags  = reader.Get<uint32_t>();
			const auto     method = (flags >> 23u) & 0x3fu;
			const uint64_t offset = (flags & (1u << 31u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
			const uint64_t length = (flags & (1u << 30u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
			uint64_t       stored = length;
			if (method != 0) {
				stored = (flags & (1u << 29u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
			}
			if (reader.ok && (flags & (1u << 22u)) == 0) {
				std::string full_name;
				full_name.reserve(folder_name.size() + file_name.size());
				full_name.append(folder_name);
				full_name.append(file_name);
				visit(std::move(full_name), offset, length, stored, method, (flags >> 6u) & 0xffffu);
			}
		}
	}
	if (names.ok) {
		scan_deferred_uexps();
	}
	return names.ok;
}

struct UnrealPakEntry {
	std::string name;
	uint64_t    offset = 0;
	uint64_t    length = 0;
	uint64_t    stored = 0;
	uint32_t    method = 0;
	uint64_t    blocks = 0;
	uint64_t    header = 0;
	bool        is_archive        = false;
	bool        is_manifest       = false;
	bool        is_upipelinecache = false;
	bool        is_asset          = false;
};

struct UnrealPakToc {
	uint32_t                    version = 0;
	std::array<bool, 6>         zlib {};
	bool                        has_shader_archive = false;
	std::vector<UnrealPakEntry> entries;
};

template <typename Read>
bool ReadUnrealPakEntryBytes(const UnrealPakToc& toc, const UnrealPakEntry& entry, Read&& read,
                             std::vector<uint8_t>& entry_data, std::vector<uint8_t>& inflated,
                             std::span<const uint8_t>& out) {
	if (!read(entry.offset, entry.header + entry.stored, entry_data)) {
		return false;
	}
	SpanReader copy {entry_data, 8};
	if (copy.Get<uint64_t>() != entry.stored || copy.Get<uint64_t>() != entry.length) {
		return false;
	}
	if (entry.method == 0) {
		out = std::span<const uint8_t>(entry_data).subspan(entry.header);
		return true;
	}
	copy.Skip(4 + 20 + 4);
	inflated.resize(entry.length);
	const uint64_t base   = toc.version < 5 ? entry.offset : 0;
	uint64_t       filled = 0;
	for (uint64_t block = 0; block < entry.blocks && copy.ok; block++) {
		const auto start = copy.Get<uint64_t>() - base;
		const auto end   = copy.Get<uint64_t>() - base;
		if (start < entry.header || end < start || end > entry_data.size() || end - start > INT32_MAX) {
			break;
		}
		const auto decoded = stbi_zlib_decode_buffer(
		    reinterpret_cast<char*>(inflated.data() + filled), static_cast<int>(entry.length - filled),
		    reinterpret_cast<const char*>(entry_data.data() + start), static_cast<int>(end - start));
		if (decoded <= 0) {
			break;
		}
		filled += static_cast<uint64_t>(decoded);
	}
	if (entry.is_manifest && filled != entry.length) {
		return false;
	}
	out = std::span<const uint8_t>(inflated).first(filled);
	return true;
}

template <typename Read>
bool ParseUnrealPakToc(uint64_t size, Read&& read, UnrealPakToc& toc) {
	constexpr uint32_t   Magic           = 0x5A6F12E1u;
	constexpr uint64_t   MaxAsset        = 1u << 20u;
	constexpr uint64_t   MaxMaterialUexp = 32u << 20u;
	std::vector<uint8_t> data;
	const auto           tail = std::min<uint64_t>(size, 1024);
	if (!read(size - tail, tail, data)) {
		return false;
	}
	size_t magic = 0;
	for (size_t at = data.size() >= 24 ? data.size() - 24 : 0; at > 17 && magic == 0; at--) {
		if (std::memcmp(data.data() + at, &Magic, 4) == 0) {
			magic = at;
		}
	}
	if (magic == 0) {
		return false;
	}
	SpanReader footer {data, magic + 4};
	const auto version      = footer.Get<uint32_t>();
	const auto index_offset = footer.Get<uint64_t>();
	const auto index_size   = footer.Get<uint64_t>();
	footer.Skip(20);
	const bool frozen_index = version == 9 && footer.Get<uint8_t>() != 0;
	std::array<bool, 6> zlib {false, version < 8};
	for (size_t method = 1; version >= 8 && method < zlib.size() && footer.Skip(0) &&
	                        footer.data.size() - footer.at >= 32;
	     method++) {
		const auto* name = reinterpret_cast<const char*>(data.data() + footer.at);
		zlib[method]     = std::string_view(name, strnlen(name, 32)) == "Zlib";
		footer.Skip(32);
	}
	const bool legacy = (version >= 3 && version <= 8) || (version == 9 && !frozen_index);
	const bool frozen = version == 9 && frozen_index;
	if (!footer.ok || (version >= 4 && data[magic - 1] != 0) || (!legacy && !frozen && version != 10 && version != 11) ||
	    index_offset > size || index_size > size - index_offset || index_size > (256u << 20u) ||
	    !read(index_offset, index_size, data)) {
		return false;
	}
	toc.version            = version;
	toc.zlib               = zlib;
	toc.has_shader_archive = false;
	toc.entries.clear();
	std::unordered_set<std::string>                 umap_stems;
	std::unordered_map<std::string, UnrealPakEntry> uasset_entries;
	std::vector<UnrealPakEntry>                     large_uexps;
	const auto add_entry = [&](std::string name, uint64_t offset, uint64_t length, uint64_t stored, uint32_t method,
	                           uint64_t blocks) {
		std::ranges::transform(name, name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		const bool is_archive  = name.ends_with(".ushaderbytecode");
		const bool is_manifest = name.ends_with(".kpm");
		if (name.ends_with(".upipelinecache")) {
			toc.entries.push_back({.name = std::move(name), .is_upipelinecache = true});
			return;
		}
		const bool     is_global      = name.ends_with(".bin");
		const bool     is_map         = name.ends_with(".umap");
		const bool     is_uexp        = name.ends_with(".uexp");
		const bool     is_uasset      = name.ends_with(".uasset");
		const bool     is_asset       = is_map || is_uexp || is_uasset;
		const uint64_t header         = 8 + 8 + 8 + 4 + 20 + (method != 0 ? 4 + 16 * blocks : 0) + 1 + 4;
		const bool     stored_archive = is_archive && method == 0 && length > 0;
		const bool     supported_comp = method == 0 || (method < zlib.size() && zlib[method]);
		const uint64_t limit = is_manifest ? (64u << 20u) : (stored_archive ? (512u << 20u) : (256u << 20u));
		if (is_map) {
			umap_stems.insert(name.substr(0, name.size() - 5u));
		} else if (is_uasset && supported_comp && length <= MaxAsset && offset <= size && stored <= size - offset &&
		           header <= size - offset - stored) {
			uasset_entries.emplace(name.substr(0, name.size() - 7u),
			                       UnrealPakEntry {.offset   = offset,
			                                       .length   = length,
			                                       .stored   = stored,
			                                       .method   = method,
			                                       .blocks   = blocks,
			                                       .header   = header,
			                                       .is_asset = true});
		} else if (is_uexp && method == 0 && length > MaxAsset && length <= limit && offset <= size &&
		           stored <= size - offset && header <= size - offset - stored) {
			large_uexps.push_back({.name     = std::move(name),
			                       .offset   = offset,
			                       .length   = length,
			                       .stored   = stored,
			                       .method   = method,
			                       .blocks   = blocks,
			                       .header   = header,
			                       .is_asset = true});
			return;
		}
		const bool readable_asset =
		    (is_manifest || is_global || (is_asset && (method != 0 || is_map || length <= MaxAsset))) &&
		    supported_comp;
		if ((!stored_archive && !readable_asset) || offset > size || stored > size - offset ||
		    header > size - offset - stored || length > limit) {
			return;
		}
		if (stored_archive) {
			toc.has_shader_archive = true;
		}
		toc.entries.push_back({.name        = std::move(name),
		                       .offset      = offset,
		                       .length      = length,
		                       .stored      = stored,
		                       .method      = method,
		                       .blocks      = blocks,
		                       .header      = header,
		                       .is_archive  = stored_archive,
		                       .is_manifest = is_manifest,
		                       .is_asset    = is_asset});
	};
	if (frozen) {
		if (!VisitUnrealFrozenIndex(data, [&](std::string name, uint64_t offset, uint64_t length, uint64_t stored,
		                                      uint32_t method, uint64_t blocks) {
			    if (method < zlib.size()) {
				    add_entry(std::move(name), offset, length, stored, method, blocks);
			    }
		    })) {
			return false;
		}
	} else if (legacy) {
		SpanReader index {data};
		index.String();
		const auto entries = index.Get<uint32_t>();
		for (uint32_t entry = 0; entry < entries && index.ok; entry++) {
			auto       name   = index.String();
			const auto offset = index.Get<uint64_t>();
			const auto stored = index.Get<uint64_t>();
			const auto length = index.Get<uint64_t>();
			const auto method = index.Get<uint32_t>();
			uint64_t   blocks = 0;
			index.Skip(20);
			if (method != 0) {
				blocks = index.Get<uint32_t>();
				index.Skip(16 * blocks);
			}
			const auto flags = index.Get<uint8_t>();
			index.Skip(4);
			if (index.ok && (flags & 0x03u) == 0u && method < zlib.size()) {
				add_entry(std::move(name), offset, length, stored, method, blocks);
			}
		}
		if (!index.ok) return false;
	} else {
		SpanReader index {data};
		index.String();
		index.Skip(4 + 8);
		if (index.Get<uint32_t>() != 0) {
			index.Skip(8 + 8 + 20);
		}
		if (index.Get<uint32_t>() == 0) {
			return false;
		}
		const auto directory_offset = index.Get<uint64_t>();
		const auto directory_size   = index.Get<uint64_t>();
		index.Skip(20);
		const auto           encoded_size = index.Get<uint32_t>();
		const auto           encoded_at   = index.at;
		std::vector<uint8_t> directory;
		if (!index.Skip(encoded_size) || directory_offset > size || directory_size > size - directory_offset ||
		    directory_size > (256u << 20u) || !read(directory_offset, directory_size, directory)) {
			return false;
		}
		const auto encoded = std::span<const uint8_t>(data).subspan(encoded_at, encoded_size);
		SpanReader names {directory};
		const auto folders = names.Get<uint32_t>();
		for (uint32_t folder = 0; folder < folders && names.ok; folder++) {
			const auto folder_name = names.String();
			const auto files       = names.Get<uint32_t>();
			for (uint32_t file = 0; file < files && names.ok; file++) {
				auto       file_name = names.String();
				const auto entry     = names.Get<int32_t>();
				if (entry < 0) continue;
				SpanReader     reader {encoded, static_cast<size_t>(entry)};
				const auto     flags  = reader.Get<uint32_t>();
				const auto     method = (flags >> 23u) & 0x3fu;
				const uint64_t offset = (flags & (1u << 31u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
				const uint64_t length = (flags & (1u << 30u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
				uint64_t       stored = length;
				if (method != 0) {
					stored = (flags & (1u << 29u)) != 0 ? reader.Get<uint32_t>() : reader.Get<uint64_t>();
				}
				if (reader.ok && (flags & (1u << 22u)) == 0) {
					std::string full_name;
					full_name.reserve(folder_name.size() + file_name.size());
					full_name.append(folder_name);
					full_name.append(file_name);
					add_entry(std::move(full_name), offset, length, stored, method, (flags >> 6u) & 0xffffu);
				}
			}
		}
		if (!names.ok) return false;
	}
	if (toc.has_shader_archive) {
		std::erase_if(toc.entries, [](const UnrealPakEntry& e) { return e.is_asset; });
	} else if (!large_uexps.empty()) {
		std::vector<uint8_t> uasset_data;
		std::vector<uint8_t> uasset_inflated;
		for (auto& cand: large_uexps) {
			const std::string stem = cand.name.substr(0, cand.name.size() - 5u);
			bool              keep = umap_stems.contains(stem);
			if (!keep && cand.length <= MaxMaterialUexp) {
				if (const auto it = uasset_entries.find(stem); it != uasset_entries.end()) {
					std::span<const uint8_t> uasset_payload;
					if (ReadUnrealPakEntryBytes(toc, it->second, read, uasset_data, uasset_inflated,
					                            uasset_payload) &&
					    HasUnrealShaderAssetExport(uasset_payload)) {
						keep = true;
					}
				}
			}
			if (keep) {
				toc.entries.push_back(std::move(cand));
			}
		}
	}
	return true;
}

template <typename Found>
void FindUnityShaders(std::span<const uint8_t> data, std::vector<uint8_t>& shader, Found&& found) {
	constexpr uint32_t MaxChunks = 64;
	constexpr uint32_t MaxSize   = 64u << 20u;
	const auto         word      = [&](uint64_t at) {
		uint32_t value = 0;
		std::memcpy(&value, data.data() + at, sizeof(value));
		return value;
	};
	for (uint64_t at = 0; at + 16 <= data.size(); at += 4) {
		const auto chunks = word(at + 4);
		if (word(at) != 1 || chunks == 0 || chunks > MaxChunks) {
			continue;
		}
		const uint64_t list = 8 + 4 * uint64_t {chunks};
		const uint64_t blob = at + 3 * list;
		if (blob + 4 > data.size() || word(at + list) != 1 || word(at + list + 4) != chunks ||
		    word(at + 2 * list) != 1 || word(at + 2 * list + 4) != chunks) {
			continue;
		}
		const uint64_t blob_size = word(blob);
		if (blob_size > data.size() - blob - 4) {
			continue;
		}
		for (uint32_t chunk = 0; chunk < chunks; chunk++) {
			const uint64_t offset = word(at + 8 + 4 * chunk);
			const uint64_t stored = word(at + list + 8 + 4 * chunk);
			const auto     size   = word(at + 2 * list + 8 + 4 * chunk);
			if (stored == 0 || size < stored || size > MaxSize || offset > blob_size || stored > blob_size - offset) {
				break;
			}
			shader.resize(size);
			if (Lz4Decompress(data.subspan(blob + 4 + offset, stored), shader)) {
				found(std::span<const uint8_t>(shader));
			}
		}
	}
}

template <typename Read, typename Found>
void ForEachUnityShaderFile(uint64_t size, Read&& read, Found&& found) {
	const auto big = [](std::span<const uint8_t> data, uint64_t at, uint32_t bytes) {
		uint64_t value = 0;
		for (uint32_t i = 0; i < bytes && at + i < data.size(); i++) {
			value = (value << 8u) | data[at + i];
		}
		return value;
	};
	const auto text = [](SpanReader& reader) {
		const auto rest = reader.data.subspan(reader.at);
		const auto end  = std::ranges::find(rest, uint8_t {0});
		reader.Skip(static_cast<uint64_t>(end - rest.begin()) + 1);
	};
	const auto has_shaders = [&](std::span<const uint8_t> head) -> std::optional<bool> {
		const auto version = big(head, 8, 4);
		if (head.size() < 48 || version < 19 || version > 23 || head[16] != 0) {
			return false;
		}
		SpanReader reader {head, version >= 22 ? 48u : 20u};
		text(reader);
		reader.Skip(4);
		const bool trees = reader.Get<uint8_t>() != 0;
		const auto types = reader.Get<uint32_t>();
		for (uint32_t type = 0; type < types && reader.ok; type++) {
			const auto id = reader.Get<int32_t>();
			if (id == 48 && reader.ok) {
				return true;
			}
			reader.Skip(1 + 2 + (id == 114 ? 16 : 0) + 16);
			if (trees) {
				const auto nodes   = reader.Get<uint32_t>();
				const auto strings = reader.Get<uint32_t>();
				reader.Skip(32 * uint64_t {nodes} + strings);
				if (version >= 21) {
					reader.Skip(4 * uint64_t {reader.Get<uint32_t>()});
				}
			}
		}
		return reader.ok ? std::optional<bool>(false) : std::nullopt;
	};
	std::vector<uint8_t> head;
	std::vector<uint8_t> serialized;
	const auto           search = [&](uint64_t offset, uint64_t length) {
		for (const uint64_t most: {uint64_t {256u << 10u}, uint64_t {4u << 20u}}) {
			if (!read(offset, std::min(length, most), head)) {
				return;
			}
			const auto shaders = has_shaders(head);
			if (shaders.has_value() || length <= most) {
				if (shaders.value_or(false) && read(offset, length, serialized)) {
					found(std::span<const uint8_t>(serialized));
				}
				return;
			}
		}
	};
	if (!read(0, std::min<uint64_t>(size, 4u << 10u), head)) {
		return;
	}
	if (std::string_view(reinterpret_cast<const char*>(head.data()), std::min<size_t>(head.size(), 8)) !=
	    std::string_view("UnityFS\0", 8)) {
		search(0, size);
		return;
	}
	SpanReader reader {head, 8};
	const auto version = big(head, reader.at, 4);
	reader.Skip(4);
	text(reader);
	text(reader);
	reader.Skip(8);
	const auto table_stored = big(head, reader.at, 4);
	const auto table_size   = big(head, reader.at + 4, 4);
	const auto flags        = big(head, reader.at + 8, 4);
	reader.Skip(12);
	uint64_t table_at = version >= 7 ? Common::AlignUp(uint64_t {reader.at}, 16) : reader.at;
	uint64_t data_at  = table_at + table_stored;
	if ((flags & 0x80u) != 0) {
		data_at  = table_at;
		table_at = size - table_stored;
	}
	if ((flags & 0x200u) != 0) {
		data_at = Common::AlignUp(data_at, 16);
	}
	std::vector<uint8_t> stored;
	if (!reader.ok || table_at > size || table_stored > size - table_at || data_at > size ||
	    table_size > (64u << 20u) || !read(table_at, table_stored, stored)) {
		return;
	}
	std::vector<uint8_t> table(table_size);
	const auto method = flags & 0x3fu;
	if (method == 0 && table_stored == table_size) {
		table = stored;
	} else if ((method != 2 && method != 3) || !Lz4Decompress(stored, table)) {
		return;
	}
	uint64_t   at     = 16;
	const auto blocks = big(table, at, 4);
	at += 4;
	for (uint64_t block = 0; block < blocks && at + 10 <= table.size(); block++, at += 10) {
		if (big(table, at, 4) != big(table, at + 4, 4) || (big(table, at + 8, 2) & 0x3fu) != 0) {
			return;
		}
	}
	const auto files = big(table, at, 4);
	at += 4;
	for (uint64_t file = 0; file < files && at + 20 < table.size(); file++) {
		const auto offset     = big(table, at, 8);
		const auto length     = big(table, at + 8, 8);
		const auto file_flags = big(table, at + 16, 4);
		SpanReader name {table, static_cast<size_t>(at + 20)};
		text(name);
		at = name.at;
		if ((file_flags & 4u) != 0 && offset <= size - data_at && length <= size - data_at - offset) {
			search(data_at + offset, length);
		}
	}
}

template <typename Read, typename Decompress, typename Found>
bool ForEachIoStoreShaderGroup(std::span<const uint8_t> toc, Read&& read, Decompress&& decompress,
                               Found&& found) {
	constexpr std::string_view Magic("-==--==--==--==-");
	constexpr uint64_t         MaxChunk = 64u << 20u;
	if (toc.size() < 144 || std::memcmp(toc.data(), Magic.data(), Magic.size()) != 0) {
		return false;
	}
	SpanReader header {toc, Magic.size()};
	const auto version = header.Get<uint8_t>();
	header.Skip(3);
	const auto header_size   = header.Get<uint32_t>();
	const auto chunks        = header.Get<uint32_t>();
	const auto blocks        = header.Get<uint32_t>();
	const auto block_entry   = header.Get<uint32_t>();
	const auto method_count  = header.Get<uint32_t>();
	const auto method_length = header.Get<uint32_t>();
	const auto block_size    = header.Get<uint32_t>();
	header.Skip(4);
	const auto partitions = header.Get<uint32_t>();
	header.Skip(8 + 16);
	const auto flags = header.Get<uint8_t>();
	header.Skip(3);
	const auto        seeds          = header.Get<uint32_t>();
	auto              partition_size = header.Get<uint64_t>();
	const auto        unhashed       = header.Get<uint32_t>();
	constexpr uint8_t Encrypted      = 2;
	if (!header.ok || version < 3 || version > 8 || (flags & Encrypted) != 0 || block_entry != 12 ||
	    block_size == 0) {
		return false;
	}
	if (partitions <= 1 || partition_size == 0) {
		partition_size = UINT64_MAX;
	}
	SpanReader body {toc, header_size};
	const auto ids_at = body.at;
	body.Skip(uint64_t {chunks} * 12);
	const auto spans_at = body.at;
	body.Skip(uint64_t {chunks} * 10);
	body.Skip((version >= 4 ? uint64_t {seeds} * 4 : 0) +
	          (version >= 5 ? uint64_t {unhashed} * 4 : 0));
	const auto blocks_at = body.at;
	body.Skip(uint64_t {blocks} * 12);
	const auto methods_at = body.at;
	body.Skip(uint64_t {method_count} * method_length);
	if (!body.ok) {
		return false;
	}
	const auto number = [&](size_t at, uint32_t bytes, bool big_endian) {
		uint64_t value = 0;
		for (uint32_t i = 0; i < bytes; i++) {
			value |= uint64_t {toc[at + i]} << (8u * (big_endian ? bytes - 1 - i : i));
		}
		return value;
	};
	const auto id = [&](uint32_t chunk) {
		return std::string_view(reinterpret_cast<const char*>(toc.data() + ids_at + chunk * 12),
		                        12);
	};
	std::vector<uint8_t> stored;
	const auto           read_chunk = [&](uint32_t chunk, std::vector<uint8_t>& out) {
		const auto offset = number(spans_at + chunk * 10, 5, true);
		const auto length = number(spans_at + chunk * 10 + 5, 5, true);
		out.clear();
		if (length > MaxChunk) {
			return false;
		}
		const auto last = (offset + length + block_size - 1) / block_size;
		for (uint64_t block = offset / block_size; block < last;) {
			if (block >= blocks) {
				return false;
			}
			const auto entry  = blocks_at + block * 12;
			const auto at     = number(entry, 5, false);
			const auto size   = number(entry + 8, 3, false);
			const auto method = toc[entry + 11];
			if (method == 0) {
				auto end   = block;
				auto bytes = uint64_t {0};
				for (; end < last && end < blocks; end++) {
					const auto next = blocks_at + end * 12;
					if (toc[next + 11] != 0 || number(next, 5, false) != at + bytes ||
					    number(next + 5, 3, false) != number(next + 8, 3, false) ||
					    (at + bytes) / partition_size != at / partition_size) {
						break;
					}
					bytes += number(next + 8, 3, false);
				}
				if (end == block || !read(static_cast<uint32_t>(at / partition_size),
				                          at % partition_size, bytes, stored)) {
					return false;
				}
				out.insert(out.end(), stored.begin(), stored.end());
				block = end;
				continue;
			}
			if (method > method_count ||
			    !read(static_cast<uint32_t>(at / partition_size), at % partition_size,
			          number(entry + 5, 3, false), stored)) {
				return false;
			}
			const auto* name = reinterpret_cast<const char*>(toc.data() + methods_at +
			                                                 (method - 1u) * method_length);
			const auto  from = out.size();
			out.resize(from + size);
			if (!decompress(std::string_view(name, strnlen(name, method_length)),
			                std::span<const uint8_t>(stored),
			                std::span<uint8_t>(out).subspan(from))) {
				return false;
			}
			block++;
		}
		const auto skip = offset % block_size;
		if (out.size() < skip + length) {
			return false;
		}
		out.erase(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(skip));
		out.resize(length);
		return true;
	};
	constexpr uint8_t                              LibraryChunk = 8, GroupChunk = 9;
	std::unordered_map<std::string_view, uint32_t> groups;
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		if (static_cast<uint8_t>(id(chunk)[11]) == GroupChunk) {
			groups.emplace(id(chunk), chunk);
		}
	}
	struct ShaderLibraryInfo {
		std::vector<uint8_t>   library;
		size_t                 ids     = 0;
		size_t                 entries = 0;
		uint32_t               count   = 0;
	};
	std::vector<ShaderLibraryInfo> libs;
	uint32_t                    total_groups = 0;
	std::vector<uint8_t>        group, shaders;
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		std::vector<uint8_t> library;
		if (static_cast<uint8_t>(id(chunk)[11]) != LibraryChunk || !read_chunk(chunk, library)) {
			continue;
		}
		SpanReader reader {library};
		const auto array = [&](uint32_t element) {
			const auto count = reader.Get<uint32_t>();
			const auto at    = reader.at;
			reader.Skip(uint64_t {count} * element);
			return std::pair {at, count};
		};
		if (reader.Get<uint32_t>() != 1) {
			continue;
		}
		array(20);
		array(20);
		const auto [ids, id_count] = array(12);
		array(8);
		array(8);
		const auto [entries, group_count] = array(16);
		array(4);
		if (!reader.ok || id_count != group_count) {
			continue;
		}
		if (group_count > UINT32_MAX - total_groups) {
			continue;
		}
		total_groups += group_count;
		libs.push_back({std::move(library), ids, entries, group_count});
	}
	uint32_t global_group_idx = 0;
	for (const auto& lib: libs) {
		for (uint32_t i = 0; i < lib.count; i++) {
			const uint32_t group_idx = global_group_idx++;
			const auto chunk_of = groups.find(
			    std::string_view(reinterpret_cast<const char*>(lib.library.data() + lib.ids + i * 12), 12));
			uint32_t size   = 0;
			uint32_t length = 0;
			std::memcpy(&size, lib.library.data() + lib.entries + i * 16 + 8, 4);
			std::memcpy(&length, lib.library.data() + lib.entries + i * 16 + 12, 4);
			if (chunk_of == groups.end() || size > MaxChunk ||
			    !read_chunk(chunk_of->second, group) || group.size() != length) {
				continue;
			}
			if (length == size) {
				found(std::span<const uint8_t>(group), group_idx, total_groups);
				continue;
			}
			shaders.resize(size);
			if (decompress(std::string_view(), std::span<const uint8_t>(group),
			               std::span<uint8_t>(shaders))) {
				found(std::span<const uint8_t>(shaders), group_idx, total_groups);
			}
		}
	}
	return true;
}

constexpr std::string_view FrostbiteSignature("\x00\xd1\xce\x01", 4);
constexpr size_t           FrostbiteSignatureSize = 0x22c;

std::span<const uint8_t> FrostbiteUnsigned(std::span<const uint8_t> data) {
	if (data.size() >= FrostbiteSignatureSize &&
	    std::memcmp(data.data(), FrostbiteSignature.data(), FrostbiteSignature.size()) == 0) {
		return data.subspan(FrostbiteSignatureSize);
	}
	return data;
}

struct DbField {
	std::string_view         name;
	uint8_t                  type = 0;
	std::span<const uint8_t> value;
};

bool ReadDbField(SpanReader& reader, DbField& field) {
	const auto type = reader.Get<uint8_t>();
	if (!reader.ok || type == 0) {
		return false;
	}
	field.type = type & 0x1fu;
	field.name = {};
	if ((type & 0x80u) == 0) {
		const auto* begin = reinterpret_cast<const char*>(reader.data.data() + reader.at);
		const auto  name  = std::string_view(begin, strnlen(begin, reader.data.size() - reader.at));
		if (!reader.Skip(name.size() + 1)) {
			return false;
		}
		field.name = name;
	}
	uint64_t size = 0;
	switch (field.type) {
		case 0x01:
		case 0x02:
		case 0x07:
		case 0x13:
			for (uint32_t shift = 0; shift < 35; shift += 7) {
				const auto byte = reader.Get<uint8_t>();
				size |= uint64_t {byte & 0x7fu} << shift;
				if ((byte & 0x80u) == 0) {
					break;
				}
			}
			break;
		case 0x06: size = 1; break;
		case 0x08:
		case 0x0b: size = 4; break;
		case 0x09:
		case 0x0c: size = 8; break;
		case 0x0f: size = 16; break;
		case 0x10: size = 20; break;
		default: return false;
	}
	const auto at = reader.at;
	if (!reader.ok || !reader.Skip(size)) {
		return false;
	}
	field.value = reader.data.subspan(at, size);
	return true;
}

template <typename F>
void ForEachDbField(std::span<const uint8_t> value, F&& f) {
	SpanReader reader {value};
	DbField    field;
	while (ReadDbField(reader, field)) {
		f(field);
	}
}

std::string_view DbString(const DbField& field) {
	return field.type == 0x07 && !field.value.empty()
	           ? std::string_view(reinterpret_cast<const char*>(field.value.data()),
	                              field.value.size() - 1)
	           : std::string_view();
}

struct FrostbiteLayout {
	std::string                               platform;
	std::vector<std::string>                  superbundles;
	std::unordered_map<uint32_t, std::string> chunks;
};

bool ReadFrostbiteLayout(std::span<const uint8_t> data, FrostbiteLayout& layout) {
	SpanReader reader {FrostbiteUnsigned(data)};
	DbField    root;
	if (!ReadDbField(reader, root) || root.type != 0x02) {
		return false;
	}
	ForEachDbField(root.value, [&](const DbField& field) {
		if (field.name == "superBundles" && field.type == 0x01) {
			ForEachDbField(field.value, [&](const DbField& superbundle) {
				ForEachDbField(superbundle.value, [&](const DbField& item) {
					if (item.name == "name" && !DbString(item).empty()) {
						layout.superbundles.emplace_back(DbString(item));
					}
				});
			});
		}
		if (field.name != "installManifest" || field.type != 0x02) {
			return;
		}
		ForEachDbField(field.value, [&](const DbField& item) {
			if (item.name == "platform") {
				layout.platform = DbString(item);
			}
			if (item.name != "installChunks" || item.type != 0x01) {
				return;
			}
			ForEachDbField(item.value, [&](const DbField& chunk) {
				std::string_view name;
				uint32_t         index = 0;
				bool             known = false;
				ForEachDbField(chunk.value, [&](const DbField& key) {
					if (key.name == "name") {
						name = DbString(key);
					} else if (key.name == "persistentIndex" && key.type == 0x08) {
						std::memcpy(&index, key.value.data(), 4);
						known = true;
					}
				});
				if (known && !name.empty()) {
					layout.chunks.emplace(index, name);
				}
			});
		});
	});
	return !layout.platform.empty() && !layout.chunks.empty();
}

struct FrostbiteEntry {
	bool     patch;
	uint32_t chunk;
	uint32_t cas;
	uint64_t offset;
	uint32_t size;
};

template <typename Read, typename Found, typename Stop>
void ForEachFrostbiteShaderEntry(const std::vector<std::vector<uint8_t>>& tocs, uint32_t quiet,
                                 Read&& read, Found&& found, Stop&& stop) {
	const auto big = [](std::span<const uint8_t> data, size_t at, uint32_t bytes) {
		uint64_t value = 0;
		for (uint32_t i = 0; i < bytes; i++) {
			value = (value << 8u) | data[at + i];
		}
		return value;
	};
	struct Bundle {
		std::span<const uint8_t> data;
		uint32_t                 entries;
	};
	std::vector<Bundle> bundles;
	for (const auto& file: tocs) {
		const auto toc = FrostbiteUnsigned(file);
		if (toc.size() < 0x3c || big(toc, 0, 4) != 0x3c) {
			continue;
		}
		const auto at    = big(toc, 4, 4);
		const auto count = big(toc, 8, 4);
		for (uint64_t i = 0; i < count && at + (i + 1) * 16 <= toc.size(); i++) {
			const auto         size   = big(toc, at + i * 16 + 4, 4);
			const auto         offset = big(toc, at + i * 16 + 8, 8);
			constexpr uint32_t InToc  = 0x40000000;
			if ((size & InToc) == 0 || offset > toc.size() ||
			    (size & 0xffffffu) > toc.size() - offset || (size & 0xffffffu) < 0x24) {
				continue;
			}
			const auto data = toc.subspan(offset, size & 0xffffffu);
			bundles.push_back({data, static_cast<uint32_t>(big(data, 12, 4))});
		}
	}
	std::ranges::stable_sort(bundles, std::ranges::greater {}, &Bundle::entries);
	std::unordered_map<uint32_t, bool> shader_type;
	std::vector<FrostbiteEntry>        entries, shaders;
	std::vector<uint8_t>               head, table, name;
	uint32_t                           silent = 0;
	for (const auto& bundle: bundles) {
		if (silent >= quiet || stop()) {
			break;
		}
		silent++;
		const auto flags_at = big(bundle.data, 8, 4);
		const auto count    = big(bundle.data, 12, 4);
		auto       at       = big(bundle.data, 16, 4);
		if (count < 2 || flags_at > bundle.data.size() || count > bundle.data.size() - flags_at) {
			continue;
		}
		entries.clear();
		FrostbiteEntry cas {};
		bool           named = false;
		for (uint64_t i = 0; i < count; i++) {
			const bool next = (bundle.data[flags_at + i] & 0x80u) != 0;
			if (at + (next ? 16 : 8) > flags_at) {
				break;
			}
			if (next) {
				cas = {bundle.data[at + 1] != 0, static_cast<uint32_t>(big(bundle.data, at + 2, 4)),
				       static_cast<uint32_t>(big(bundle.data, at + 6, 2)), 0, 0};
				named = true;
				at += 8;
			}
			if (!named) {
				break;
			}
			cas.offset = big(bundle.data, at, 4);
			cas.size   = static_cast<uint32_t>(big(bundle.data, at + 4, 4));
			entries.push_back(cas);
			at += 8;
		}
		if (entries.size() != count) {
			continue;
		}
		const auto& meta = entries[0];
		if (!read(meta, meta.offset, 0x24, head) || head.size() != 0x24 ||
		    big(head, 0, 4) + 4 != meta.size) {
			continue;
		}
		uint32_t counts[5] = {};
		std::memcpy(counts, head.data() + 8, sizeof(counts));
		const auto [total, ebx, res, chunk_count, names_at] = counts;
		if (uint64_t {ebx} + res + chunk_count != total || uint64_t {total} + 1 != count ||
		    res == 0) {
			continue;
		}
		const auto res_at = uint64_t {0x24} + uint64_t {total} * 20 + uint64_t {ebx} * 8;
		if (res_at + uint64_t {res} * 12 > meta.size ||
		    !read(meta, meta.offset + res_at, uint64_t {res} * 12, table) ||
		    table.size() != uint64_t {res} * 12) {
			continue;
		}
		shaders.clear();
		for (uint32_t i = 0; i < res; i++) {
			uint32_t type = 0;
			std::memcpy(&type, table.data() + uint64_t {res} * 8 + i * 4, 4);
			auto known = shader_type.find(type);
			if (known == shader_type.end()) {
				constexpr std::string_view Shaders("shaders/bytecode/");
				uint32_t                   name_at = 0;
				std::memcpy(&name_at, table.data() + i * 8, 4);
				const auto from = uint64_t {4} + names_at + name_at;
				known = shader_type
				            .emplace(type,
				                     from + Shaders.size() <= meta.size &&
				                         read(meta, meta.offset + from, Shaders.size(), name) &&
				                         std::ranges::equal(name, Shaders,
				                                            [](uint8_t a, char b) {
					                                            return a == static_cast<uint8_t>(b);
				                                            }))
				            .first;
			}
			if (known->second) {
				shaders.push_back(entries[1 + ebx + i]);
			}
		}
		if (!shaders.empty() && found(std::span<const FrostbiteEntry>(shaders))) {
			silent = 0;
		}
	}
}

template <typename Search>
uint32_t SearchZstdFrames(ZSTD_DCtx* context, std::vector<uint8_t>& frame, std::span<const uint8_t> chunk, Search&& search) {
	constexpr std::string_view Magic("\x28\xb5\x2f\xfd", 4);
	constexpr uint64_t         MaxFrame = 64u << 20u;
	const std::string_view     text(reinterpret_cast<const char*>(chunk.data()), chunk.size());
	uint32_t                   shaders = 0;
	for (size_t at = text.find(Magic); at != std::string_view::npos && context != nullptr; at = text.find(Magic, at + 1)) {
		const auto stored = ZSTD_findFrameCompressedSize(chunk.data() + at, chunk.size() - at);
		if (ZSTD_isError(stored) != 0) {
			continue;
		}
		const auto size = ZSTD_getFrameContentSize(chunk.data() + at, stored);
		if (size == ZSTD_CONTENTSIZE_UNKNOWN || size == ZSTD_CONTENTSIZE_ERROR || size > MaxFrame) {
			continue;
		}
		frame.resize(size);
		const auto done = ZSTD_decompressDCtx(context, frame.data(), frame.size(), chunk.data() + at, stored);
		if (ZSTD_isError(done) == 0) {
			shaders += search(std::span<const uint8_t>(frame).first(done));
			at += stored - 1;
		}
	}
	return shaders;
}

struct InventorySink {
	struct Program {
		uint64_t             hash;
		uint32_t             words;
		std::vector<uint8_t> packed;
	};
	struct Record {
		uint64_t             hash;
		std::vector<uint8_t> bytes;
	};
	std::unordered_set<uint64_t> program_hashes;
	std::unordered_set<uint64_t> record_hashes;
	std::vector<Program>         programs;
	std::vector<Record>          records;
	std::unordered_map<uint64_t, AutoPrecookArchiveOrder> program_orders;
	AutoPrecookArchiveOrder                               current_order {};
	std::vector<uint8_t>         compressed;
	bool                         failed = false;

	uint32_t operator()(std::span<const uint8_t> chunk) {
		const auto found = FindShaderPrograms(chunk, [&](std::span<const uint8_t> program) {
			const auto hash = XXH3_64bits(program.data(), program.size());
			if (current_order.tier < 255u) {
				auto [it, inserted] = program_orders.try_emplace(hash, current_order);
				if (!inserted && BetterArchiveOrder(current_order, it->second)) it->second = current_order;
			}
			if (!program_hashes.insert(hash).second) return;
			compressed.resize(ZSTD_compressBound(program.size()));
			const auto size = ZSTD_compress(compressed.data(), compressed.size(), program.data(), program.size(), 3);
			if (ZSTD_isError(size) != 0 || size > UINT32_MAX) {
				failed = true;
				return;
			}
			programs.push_back({hash, static_cast<uint32_t>(program.size() / sizeof(uint32_t)),
			                    std::vector<uint8_t>(compressed.begin(), compressed.begin() + static_cast<std::ptrdiff_t>(size))});
		});
		FindShaderCreationRecords(chunk, [&](std::span<const uint8_t> record) {
			const auto hash = XXH3_64bits(record.data(), record.size());
			if (record_hashes.insert(hash).second) records.push_back({hash, std::vector<uint8_t>(record.begin(), record.end())});
		});
		return found;
	}
};

struct RawScanStats {
	uint64_t bytes          = 0;
	uint32_t files          = 0;
	uint32_t raw_files      = 0;
	uint32_t read_failures  = 0;
};

uint32_t InventoryThreads(uint32_t requested, size_t tasks) {
	constexpr uint64_t PerThread = 640ull << 20u;
	uint32_t           limit     = requested;
	if (limit == 0) {
		const auto cpus = std::max(1u, std::thread::hardware_concurrency());
		limit           = cpus > 4 ? cpus - 4 : 1;
		std::ifstream meminfo("/proc/meminfo");
		for (std::string key, unit; meminfo >> key;) {
			uint64_t kilobytes = 0;
			meminfo >> kilobytes >> unit;
			if (key == "MemAvailable:") {
				limit = std::min<uint32_t>(limit, static_cast<uint32_t>(std::max<uint64_t>(1, kilobytes * 1024 / 2 / PerThread)));
				break;
			}
		}
	}
	return static_cast<uint32_t>(std::max<size_t>(1, std::min<size_t>(limit, tasks)));
}

template <typename Merge>
RawScanStats ScanRawFiles(std::span<const std::filesystem::path> paths, uint32_t requested_threads, Merge&& merge) {
	constexpr uint32_t Piece      = 64u << 20u;
	constexpr uint64_t RangeBytes = 32ull * Piece;
	struct Task {
		const std::filesystem::path* path;
		uint64_t                     begin;
		uint64_t                     end;
	};
	RawScanStats stats;
	std::vector<Task> tasks;
	for (const auto& path: paths) {
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read)) {
			stats.read_failures++;
			continue;
		}
		stats.files++;
		stats.raw_files++;
		const auto size = file.Size();
		for (uint64_t begin = 0; begin < size; begin += RangeBytes) {
			tasks.push_back({&path, begin, std::min(size, begin + RangeBytes)});
		}
	}
	const auto threads = InventoryThreads(requested_threads, tasks.size());
	std::fprintf(stderr, "kyty_precache: inventory: %zu files, %zu ranges, %u threads\n", paths.size(), tasks.size(), threads);
	std::mutex                                  mutex;
	std::vector<std::unique_ptr<InventorySink>> done(tasks.size());
	size_t                                      next_merge = 0;
	std::atomic_size_t                          next_task  = 0;
	std::atomic_bool                            broken     = false;
	const auto                                  work       = [&] {
		std::vector<uint8_t> data;
		std::vector<uint8_t> frame;
		const std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context(ZSTD_createDCtx(), &ZSTD_freeDCtx);
		for (auto index = next_task++; index < tasks.size() && !broken; index = next_task++) {
			const auto&  task = tasks[index];
			auto         sink = std::make_unique<InventorySink>();
			RawScanStats local;
			Common::File file;
			bool         ok = file.Open(*task.path, Common::File::Mode::Read);
			size_t       kept = 0;
			if (ok && task.begin != 0) {
				data.resize(Piece);
				uint32_t read = 0;
				ok            = file.Seek(task.begin - Piece);
				if (ok) file.Read(data.data(), Piece, &read);
				ok   = ok && read == Piece;
				kept = Piece;
			}
			for (uint64_t at = task.begin; ok && at < task.end;) {
				const auto size = static_cast<uint32_t>(std::min<uint64_t>(task.end - at, Piece));
				data.resize(kept + size);
				uint32_t read = 0;
				if (at == task.begin && !file.Seek(at)) {
					ok = false;
					break;
				}
				file.Read(data.data() + kept, size, &read);
				if (read != size) {
					ok = false;
					break;
				}
				at += size;
				local.bytes += size;
				(*sink)(data);
				SearchZstdFrames(context.get(), frame, data, *sink);
				kept = std::min<size_t>(data.size(), Piece);
				std::memmove(data.data(), data.data() + data.size() - kept, kept);
			}
			if (!ok) local.read_failures++;
			std::scoped_lock lock(mutex);
			stats.bytes += local.bytes;
			stats.read_failures += local.read_failures;
			done[index] = std::move(sink);
			for (; next_merge < done.size() && done[next_merge] != nullptr; next_merge++) {
				if (!merge(*done[next_merge])) broken = true;
				done[next_merge].reset();
			}
		}
	};
	{
		std::vector<std::jthread> helpers;
		for (auto i = threads; i > 1; i--) helpers.emplace_back(work);
		work();
	}
	return stats;
}

struct ShaderScanStats {
	uint64_t bytes = 0;
	uint32_t files = 0;
	uint32_t read_failures = 0;
	uint32_t skipped_entries = 0;
	uint32_t unresolved_containers = 0;
	uint32_t unresolved_container_blocks = 0;
	uint32_t raw_files = 0;
	uint32_t foreign_pipeline_caches = 0;
};

template <typename Search, typename Stop, typename Known, typename Provided, typename Recipe>
ShaderScanStats ScanShaderFiles(const std::filesystem::path& root, const std::stop_token& stop,
                                Search&& search, Stop&& nothing_missing, Known&& known, Provided&& provided,
                                Recipe&& recipe, bool exhaustive,
                                std::span<const std::filesystem::path> images = {},
                                std::vector<std::filesystem::path>* deferred = nullptr,
                                bool follow_symlinks = false,
                                std::vector<std::filesystem::path>* deferred_paks = nullptr,
                                const std::function<void(const AutoPrecookArchiveOrder&)>& on_order = {}) {
	constexpr uint32_t SampleFiles = 32;
	constexpr uint64_t SampleBytes = 256ull << 20u;
	constexpr uint32_t Piece   = 64u << 20u;
	constexpr uint32_t Overlap = 4u << 20u;
	constexpr uint32_t ProbeBytes  = 1u << 20u;
	constexpr uint64_t ProbeStride = 32ull << 20u;
	constexpr uint32_t RunPiece    = 8u << 20u;
	constexpr uint64_t RunQuiet    = 16ull << 20u;
	constexpr uint32_t ProbeFiles = 256;
	ShaderScanStats stats;
	auto& bytes = stats.bytes;
	auto& files = stats.files;
	std::vector<uint8_t> data;
	struct Run {
		uint64_t end;
		uint32_t shaders;
		uint64_t silent;
	};
	const std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> frames(ZSTD_createDCtx(), &ZSTD_freeDCtx);
	std::vector<uint8_t>                                       frame;
	const auto search_frames = [&](std::span<const uint8_t> chunk) {
		return SearchZstdFrames(frames.get(), frame, chunk, search);
	};
	const auto read_run = [&](Common::File& file, uint64_t from, uint64_t reach, uint64_t quiet,
	                          uint64_t end, uint32_t piece, uint64_t quiet_after) {
		Run    run {from, 0, 0};
		size_t kept = 0;
		if (!file.Seek(from)) {
			return run;
		}
		while (run.end < end && !stop.stop_requested()) {
			const auto size = static_cast<uint32_t>(std::min<uint64_t>(end - run.end, piece));
			data.resize(kept + size);
			uint32_t read = 0;
			file.Read(data.data() + kept, size, &read);
			if (read != size) {
				break;
			}
			run.end += size;
			bytes += size;
			const auto shaders = search(data) + search_frames(data);
			run.shaders += shaders;
			run.silent = shaders != 0 ? 0 : run.silent + size;
			if (shaders != 0 && quiet_after != 0) {
				quiet = quiet_after;
			}
			if (run.end >= reach && run.silent >= quiet) {
				break;
			}
			kept = std::min<size_t>(data.size(), exhaustive ? Piece : Overlap);
			std::memmove(data.data(), data.data() + data.size() - kept, kept);
		}
		return run;
	};
	std::vector<uint8_t> shader;
	const auto           search_archive = [&](std::span<const uint8_t> archive, uint8_t archive_tier) {
		const bool ok = ForEachUnrealShader(
		    archive, [&](std::span<const uint8_t> stored, uint32_t size, uint32_t entry_idx, uint32_t entry_count) {
			if (size == 0) {
				stats.unresolved_container_blocks++;
				return;
			}
			if (on_order) on_order({archive_tier, entry_idx, entry_count});
			if (stored.size() == size) {
				search(stored);
				return;
			}
			if (size > (16u << 20u)) {
				stats.unresolved_container_blocks++;
				return;
			}
			shader.resize(size);
			if (Lz4Decompress(stored, shader)) {
				search(shader);
			} else {
				stats.unresolved_container_blocks++;
			}
		});
		if (on_order) on_order({});
		return ok;
	};
	const auto read_file = [&](Common::File& file, uint64_t offset, uint64_t size, std::vector<uint8_t>& out) {
		uint32_t done = 0;
		if (size > (1u << 30u) || !file.Seek(offset)) {
			stats.read_failures++;
			return false;
		}
		out.resize(size);
		file.Read(out.data(), static_cast<uint32_t>(size), &done);
		bytes += done;
		if (done != size) stats.read_failures++;
		return done == size;
	};
	const auto scan_file = [&](const std::filesystem::path& path, bool manifest) {
		if (!manifest && deferred != nullptr) {
			deferred->push_back(path);
			return;
		}
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read)) {
			stats.read_failures++;
			return;
		}
		files++;
		const auto size = file.Size();
		if (manifest) {
			if (size <= Piece && read_file(file, 0, size, data)) recipe(data);
			else stats.unresolved_containers++;
			return;
		}
		stats.raw_files++;
		if (read_run(file, 0, size, 0, size, Piece, 0).end != size) stats.read_failures++;
	};
	for (const auto& image: images) {
		if (stop.stop_requested() || nothing_missing()) break;
		scan_file(image, false);
	}
	const auto search_unreal = [&](const std::filesystem::path& path, const std::string& extension) {
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read)) {
			return false;
		}
		const auto read = [&](uint64_t offset, uint64_t size, std::vector<uint8_t>& out) {
			return read_file(file, offset, size, out);
		};
		std::vector<uint8_t> archive;
		if (extension == ".pak") {
			files++;
			const uint8_t pak_tier = UnrealArchivePriorityTier(Common::PathToString(path));
			uint32_t      inline_asset_idx = 0;
			const auto archive_entry = [&](std::string_view name, std::span<const uint8_t> contents) {
				if (!search_archive(contents, UnrealArchivePriorityTier(name, pak_tier))) stats.unresolved_container_blocks++;
			};
			return ForEachUnrealEntry(file.Size(), read, archive_entry, [&](std::string_view name, std::span<const uint8_t> asset) {
				if (exhaustive && name.ends_with(".kpm")) {
					recipe(asset);
				} else if (exhaustive && name.ends_with(".upipelinecache")) {
					stats.foreign_pipeline_caches++;
				} else {
					struct OrderGuard {
						const std::function<void(const AutoPrecookArchiveOrder&)>& fn;
						~OrderGuard() {
							if (fn) fn({});
						}
					} order_guard {on_order};
					const uint32_t asset_idx = inline_asset_idx < UINT32_MAX - 1u ? inline_asset_idx++ : UINT32_MAX - 1u;
					if (on_order) on_order({pak_tier, asset_idx, 0u});
					search(asset);
					FindCompressedShaders(asset, archive, [&](std::span<const uint8_t> shader) { search(shader); });
				}
			}, exhaustive);
		}
		if (!read(0, file.Size(), archive)) {
			return false;
		}
		files++;
		return search_archive(archive, UnrealArchivePriorityTier(Common::PathToString(path)));
	};
	const auto search_unity = [&](const std::filesystem::path& path) {
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read)) {
			return;
		}
		const auto read = [&](uint64_t offset, uint64_t size, std::vector<uint8_t>& out) {
			return read_file(file, offset, size, out);
		};
		ForEachUnityShaderFile(file.Size(), read, [&](std::span<const uint8_t> serialized) {
			FindUnityShaders(serialized, shader, [&](std::span<const uint8_t> code) { search(code); });
		});
	};
	const auto iostore_toc = [](const std::filesystem::path& path) {
		auto toc = path;
		toc.replace_extension(".utoc");
		const auto stem = Common::PathToString(path.stem());
		const auto cut  = stem.rfind("_s");
		if (path.extension() == ".ucas" && !Common::File::IsFileExisting(toc) &&
		    cut != std::string::npos && cut + 2 < stem.size() &&
		    std::all_of(stem.begin() + static_cast<std::ptrdiff_t>(cut + 2), stem.end(),
		                [](unsigned char c) { return std::isdigit(c) != 0; })) {
			toc.replace_filename(Common::PathFromUtf8(stem.substr(0, cut) + ".utoc"));
		}
		return toc;
	};
	struct QueuedIoStore {
		std::filesystem::path              toc_path;
		std::vector<std::filesystem::path> files;
	};
	std::unordered_set<std::string>            iostore_read;
	std::unordered_map<std::string, size_t>    iostore_queued_idx;
	std::vector<QueuedIoStore>                 iostore_queued;
	std::vector<uint8_t>            toc;
	const auto                      search_iostore = [&](const std::filesystem::path& toc_path) {
		struct OrderGuard {
			const std::function<void(const AutoPrecookArchiveOrder&)>& fn;
			~OrderGuard() {
				if (fn) fn({});
			}
		} order_guard {on_order};
		Common::File toc_file;
		if (!toc_file.Open(toc_path, Common::File::Mode::Read) ||
		    !read_file(toc_file, 0, toc_file.Size(), toc)) {
			return false;
		}
		std::vector<std::unique_ptr<Common::File>> partitions;
		const auto read = [&](uint32_t partition, uint64_t offset, uint64_t size,
		                      std::vector<uint8_t>& out) {
			while (partitions.size() <= partition && partitions.size() < 64) {
				auto path = toc_path;
				path.replace_extension(".ucas");
				if (!partitions.empty()) {
					path.replace_filename(Common::PathFromUtf8(fmt::format(
					    "{}_s{}.ucas", Common::PathToString(toc_path.stem()), partitions.size())));
				}
				auto file = std::make_unique<Common::File>();
				if (!file->Open(path, Common::File::Mode::Read)) {
					file.reset();
				} else if (partitions.empty()) {
					files++;
				}
				partitions.push_back(std::move(file));
			}
			return partition < partitions.size() && partitions[partition] != nullptr &&
			       read_file(*partitions[partition], offset, size, out);
		};
		const auto named = [](std::string_view method, std::string_view name) {
			return std::ranges::equal(method, name, [](char a, char b) {
				return std::tolower(static_cast<unsigned char>(a)) ==
				       std::tolower(static_cast<unsigned char>(b));
			});
		};
		const auto decode = [&](std::string_view method, std::span<const uint8_t> stored,
		                            std::span<uint8_t> out) {
			if (method.empty() ? stored.size() >= 2 && (stored[0] & 0x0fu) == 0x0c
			                   : named(method, "Oodle")) {
				return Loader::GuestOodle::Decompress(stored, out, stop);
			}
			if (named(method, "Zlib")) {
				return stbi_zlib_decode_buffer(
				           reinterpret_cast<char*>(out.data()), static_cast<int>(out.size()),
				           reinterpret_cast<const char*>(stored.data()),
				           static_cast<int>(stored.size())) == static_cast<int>(out.size());
			}
			return (method.empty() || named(method, "LZ4")) && Lz4Decompress(stored, out);
		};
		const auto decompress = [&](std::string_view method, std::span<const uint8_t> stored,
		                            std::span<uint8_t> out) {
			const bool decoded = decode(method, stored, out);
			if (!decoded) stats.unresolved_container_blocks++;
			return decoded;
		};
		const uint8_t toc_tier = UnrealIoStorePriorityTier(Common::PathToString(toc_path));
		const bool    ok       = ForEachIoStoreShaderGroup(
		    toc, read, decompress,
		    [&](std::span<const uint8_t> group, uint32_t group_idx, uint32_t group_count) {
			    if (on_order) on_order({toc_tier, group_idx, group_count});
			    search(group);
		    });
		return ok;
	};
	constexpr uint32_t FrostbiteQuiet   = 256;
	const auto         search_frostbite = [&] {
		FrostbiteLayout      layout;
		std::vector<uint8_t> text;
		for (const char* folder: {"Patch", "Data"}) {
			Common::File file;
			if (file.Open(root / folder / "layout.toc", Common::File::Mode::Read) &&
			    read_file(file, 0, file.Size(), text)) {
				files++;
				ReadFrostbiteLayout(text, layout);
			}
		}
		if (layout.chunks.empty()) {
			return false;
		}
		std::vector<std::vector<uint8_t>> tocs;
		std::unordered_set<std::string>   superbundles;
		for (const char* folder: {"Patch", "Data"}) {
			for (const auto& name: layout.superbundles) {
				Common::File file;
				if (superbundles.insert(std::string(folder) + "/" + name).second &&
				    file.Open(root / folder / Common::PathFromUtf8(name + ".toc"),
				              Common::File::Mode::Read) &&
				    read_file(file, 0, file.Size(), text)) {
					files++;
					tocs.push_back(std::move(text));
				}
			}
		}
		if (tocs.empty()) {
			return false;
		}
		using Cas = std::tuple<bool, uint32_t, uint32_t>;
		std::map<Cas, std::unique_ptr<Common::File>> cas_files;
		const auto read = [&](const FrostbiteEntry& entry, uint64_t offset, uint64_t size,
		                      std::vector<uint8_t>& out) {
			auto& file = cas_files[{entry.patch, entry.chunk, entry.cas}];
			if (file == nullptr) {
				file             = std::make_unique<Common::File>();
				const auto chunk = layout.chunks.find(entry.chunk);
				if (chunk == layout.chunks.end() ||
				    !file->Open(root / (entry.patch ? "Patch" : "Data") /
				                    Common::PathFromUtf8(layout.platform) /
				                    Common::PathFromUtf8(chunk->second) /
				                    Common::PathFromUtf8(fmt::format("cas_{:02}.cas", entry.cas)),
				                Common::File::Mode::Read)) {
					return false;
				}
				files++;
			}
			return !file->IsInvalid() && read_file(*file, offset, size, out);
		};
		std::set<std::tuple<bool, uint32_t, uint32_t, uint64_t>> seen;
		std::vector<FrostbiteEntry>                              todo;
		std::vector<uint8_t>                                     run;
		ForEachFrostbiteShaderEntry(
		    tocs, exhaustive ? UINT32_MAX : FrostbiteQuiet, read,
		    [&](std::span<const FrostbiteEntry> shaders) {
			    const auto before_known = known();
			    todo.clear();
			    for (const auto& entry: shaders) {
				    if (seen.emplace(entry.patch, entry.chunk, entry.cas, entry.offset).second) {
					    todo.push_back(entry);
				    }
			    }
			    const auto order = [](const FrostbiteEntry& e) {
				    return std::tuple(e.patch, e.chunk, e.cas, e.offset);
			    };
			    std::ranges::sort(todo, {}, order);
			    for (size_t i = 0; i < todo.size() && !stop.stop_requested();) {
				    auto end  = todo[i].offset + todo[i].size;
				    auto next = i + 1;
				    for (; next < todo.size() && todo[next].patch == todo[i].patch &&
				           todo[next].chunk == todo[i].chunk && todo[next].cas == todo[i].cas &&
				           todo[next].offset == end && end - todo[i].offset < RunPiece;
				         next++) {
					    end += todo[next].size;
				    }
				    if (read(todo[i], todo[i].offset, end - todo[i].offset, run)) {
					    search(run);
				    }
				    i = next;
			    }
			    return known() != before_known;
		    },
		    [&] { return stop.stop_requested() || nothing_missing(); });
		return true;
	};
	const bool frostbite = search_frostbite();
	struct Kind {
		uint32_t files  = 0;
		uint64_t bytes  = 0;
		uint32_t probed = 0;
	};
	std::unordered_map<std::string, Kind> kinds;
	std::vector<std::filesystem::path>    folders {root};
	std::unordered_set<std::string>       visited_dirs;
	if (follow_symlinks) {
		std::error_code root_ec;
		const auto      canon = std::filesystem::canonical(root, root_ec);
		if (!root_ec) visited_dirs.insert(Common::PathToString(canon));
	}
	struct Later {
		std::filesystem::path path;
		uint64_t              from;
		Kind*                 kind;
	};
	std::vector<Later> later;
	while (!folders.empty() && !stop.stop_requested() && !nothing_missing()) {
		const auto folder = std::move(folders.back());
		folders.pop_back();
		std::vector<Common::File::DirEntry> entries;
		if (exhaustive) {
			std::error_code error;
			for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
				std::error_code status_error;
				const auto status = follow_symlinks ? it->status(status_error) : it->symlink_status(status_error);
				if (!status_error && (std::filesystem::is_regular_file(status) || std::filesystem::is_directory(status))) {
					if (follow_symlinks && std::filesystem::is_directory(status)) {
						std::error_code canon_ec;
						const auto      canon = std::filesystem::canonical(it->path(), canon_ec);
						if (canon_ec || !visited_dirs.insert(Common::PathToString(canon)).second) {
							continue;
						}
					}
					entries.push_back({Common::PathToString(it->path().filename()), std::filesystem::is_regular_file(status)});
				} else {
					stats.skipped_entries++;
				}
			}
			if (error) stats.read_failures++;
		} else {
			entries = Common::File::GetDirEntries(folder);
		}
		if (exhaustive) {
			std::ranges::sort(entries, {}, &Common::File::DirEntry::name);
		}
		for (const auto& entry: entries) {
			if (stop.stop_requested() || nothing_missing()) {
				break;
			}
			if (entry.name == "." || entry.name == "..") {
				continue;
			}
			const auto path = folder / Common::PathFromUtf8(entry.name);
			if (!entry.is_file) {
				folders.push_back(path);
				continue;
			}
			auto extension = Common::PathToString(path.extension());
			std::ranges::transform(extension, extension.begin(),
			                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			if (frostbite && (extension == ".cas" || extension == ".toc")) {
				continue;
			}
			if (extension == ".pak" || extension == ".ushaderbytecode") {
				if (deferred_paks != nullptr) {
					deferred_paks->push_back(path);
					continue;
				}
				if (search_unreal(path, extension)) continue;
				stats.unresolved_containers++;
			}
			if (extension == ".ucas" || extension == ".utoc") {
				const auto toc_path = iostore_toc(path);
				const auto toc_key  = Common::PathToString(toc_path);
				if (!on_order && iostore_read.contains(toc_key)) continue;
				if (on_order) {
					auto [it, inserted] = iostore_queued_idx.try_emplace(toc_key, iostore_queued.size());
					if (inserted) {
						iostore_queued.push_back({toc_path, {path}});
					} else {
						iostore_queued[it->second].files.push_back(path);
					}
					continue;
				}
				if (search_iostore(toc_path)) {
					iostore_read.insert(toc_key);
					continue;
				}
				stats.unresolved_containers++;
			}
			if (extension == ".bundle" || extension == ".unity3d" || extension == ".assets") {
				search_unity(path);
			}
			if (exhaustive && extension == ".upipelinecache") {
				stats.foreign_pipeline_caches++;
				continue;
			}
			if (exhaustive) {
				scan_file(path, extension == ".kpm");
				continue;
			}
			auto& kind = kinds[extension];
			if (kind.files >= SampleFiles || kind.bytes >= SampleBytes) {
				later.push_back({path, 0, &kind});
				continue;
			}
			Common::File file;
			if (!file.Open(path, Common::File::Mode::Read)) {
				continue;
			}
			files++;
			const auto size = file.Size();
			const auto run  = read_run(file, 0, 0, SampleBytes - kind.bytes, size, Piece, SampleBytes);
			if (run.shaders != 0) {
				kind.files = 0;
				kind.bytes = run.silent;
			} else {
				kind.files++;
				kind.bytes += run.end;
			}
			if (run.end < size) {
				later.push_back({path, run.end, &kind});
			}
		}
	}
	for (const auto& [path, from, kind]: later) {
		if (stop.stop_requested() || nothing_missing()) {
			break;
		}
		if (kind->probed >= ProbeFiles) {
			continue;
		}
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read)) {
			continue;
		}
		files += from == 0 ? 1 : 0;
		const auto size   = file.Size();
		const auto before = provided();
		uint64_t   read   = from;
		for (uint64_t at = from; at < size && !stop.stop_requested() && !nothing_missing();) {
			const auto window = std::min<uint64_t>(size, at + ProbeBytes);
			if (read_run(file, at, window, 0, window, ProbeBytes, 0).shaders == 0) {
				at += ProbeStride;
				continue;
			}
			const auto begin = std::max(read, at >= from + ProbeStride ? at - ProbeStride + ProbeBytes : from);
			const auto floor = read;
			const auto before_known = known();
			read             = read_run(file, begin, window, RunQuiet, size, RunPiece, 0).end;
			for (uint64_t end = begin, silent = 0; known() != before_known && end > floor &&
			                                       silent < RunQuiet && !stop.stop_requested();) {
				const auto back = end > RunPiece ? std::max(floor, end - RunPiece) : floor;
				const auto run  = read_run(file, back, 0, 0, std::min(size, end + Overlap),
				                           RunPiece + Overlap, 0);
				silent          = run.shaders != 0 ? 0 : silent + (end - back);
				end             = back;
			}
			at = std::max(at + ProbeStride, read);
		}
		kind->probed = provided() != before ? 0 : kind->probed + 1;
	}
	if (!iostore_queued.empty() && !stop.stop_requested() && !nothing_missing()) {
		std::ranges::stable_sort(iostore_queued, [](const QueuedIoStore& a, const QueuedIoStore& b) {
			return UnrealIoStorePriorityTier(Common::PathToString(a.toc_path)) <
			       UnrealIoStorePriorityTier(Common::PathToString(b.toc_path));
		});
		for (const auto& item: iostore_queued) {
			if (stop.stop_requested()) break;
			const uint8_t tier = UnrealIoStorePriorityTier(Common::PathToString(item.toc_path));
			if (on_order) on_order({tier, UINT32_MAX, 0u});
			if (!search_iostore(item.toc_path)) {
				stats.unresolved_containers++;
				if (exhaustive) {
					if (on_order) on_order({tier, UINT32_MAX, 0u});
					for (const auto& orig: item.files) {
						if (stop.stop_requested()) break;
						scan_file(orig, false);
					}
				}
			}
		}
		if (on_order) on_order({});
	}
	return stats;
}

}

bool WriteShaderInventory(const std::filesystem::path& root, std::span<const std::filesystem::path> images,
                          std::ostream& code_store,
                          std::ostream& creation_records, std::ostream& shipped_recipes, std::ostream& report,
                          uint32_t threads, std::ostream* shader_order) {
	const auto start = std::chrono::steady_clock::now();
	code_store.write(reinterpret_cast<const char*>(&CodeStoreMagic), sizeof(CodeStoreMagic));
	std::unordered_set<uint64_t>                          programs;
	std::unordered_set<uint64_t>                          records;
	std::vector<uint64_t>                                 program_sequence;
	std::unordered_map<uint64_t, AutoPrecookArchiveOrder> merged_orders;
	const auto merge = [&](const InventorySink& sink) {
		if (sink.failed) {
			code_store.setstate(std::ios::failbit);
		}
		for (const auto& [hash, order]: sink.program_orders) {
			auto [it, inserted] = merged_orders.try_emplace(hash, order);
			if (!inserted && BetterArchiveOrder(order, it->second)) it->second = order;
		}
		for (const auto& program: sink.programs) {
			if (!programs.insert(program.hash).second) continue;
			program_sequence.push_back(program.hash);
			const CodeRecord record {program.hash, program.words, static_cast<uint32_t>(program.packed.size())};
			code_store.write(reinterpret_cast<const char*>(&record), sizeof(record));
			code_store.write(reinterpret_cast<const char*>(program.packed.data()), static_cast<std::streamsize>(program.packed.size()));
		}
		for (const auto& record: sink.records) {
			if (!records.insert(record.hash).second) continue;
			creation_records.write(reinterpret_cast<const char*>(record.bytes.data()), static_cast<std::streamsize>(record.bytes.size()));
		}
		return static_cast<bool>(code_store) && static_cast<bool>(creation_records);
	};
	InventorySink main_sink;
	const auto search = [&](std::span<const uint8_t> chunk) { return main_sink(chunk); };
	PipelineManifest packaged;
	uint32_t packaged_manifests = 0;
	uint32_t invalid_manifests = 0;
	uint32_t skipped_records = 0;
	const auto recipe = [&](std::span<const uint8_t> bytes) {
		PipelineManifest loaded;
		uint32_t skipped = 0;
		if (!LoadManifest(bytes, loaded, &skipped) || loaded.modules.size() > UINT32_MAX - packaged.modules.size()) {
			invalid_manifests++;
			return;
		}
		packaged_manifests++;
		skipped_records += skipped;
		const auto first = static_cast<uint32_t>(packaged.modules.size());
		for (auto& pipeline: loaded.pipelines) {
			for (auto& stage: pipeline.stages) {
				if (stage != ManifestPipeline::NoStage) stage += first;
			}
		}
		packaged.modules.insert(packaged.modules.end(), std::make_move_iterator(loaded.modules.begin()),
		                        std::make_move_iterator(loaded.modules.end()));
		packaged.pipelines.insert(packaged.pipelines.end(), loaded.pipelines.begin(), loaded.pipelines.end());
		packaged.tessellation_layouts.insert(packaged.tessellation_layouts.end(), loaded.tessellation_layouts.begin(),
		                                     loaded.tessellation_layouts.end());
	};
	const auto found_count = [&] { return main_sink.programs.size(); };
	const auto should_stop = [&] { return !code_store || !creation_records || main_sink.failed; };
	std::vector<std::filesystem::path> raw;
	auto stats = ScanShaderFiles(root, {}, search, should_stop, found_count, found_count, recipe, true, images, &raw,
	                             false, nullptr,
	                             [&](const AutoPrecookArchiveOrder& order) { main_sink.current_order = order; });
	merge(main_sink);
	std::sort(raw.begin() + static_cast<std::ptrdiff_t>(std::min(raw.size(), images.size())), raw.end());
	const auto scanned = ScanRawFiles(raw, threads, merge);
	stats.bytes += scanned.bytes;
	stats.files += scanned.files;
	stats.raw_files += scanned.raw_files;
	stats.read_failures += scanned.read_failures;
	if (shader_order != nullptr) {
		uint32_t non_archive_count = 0u;
		for (const uint64_t hash: program_sequence) {
			if (!merged_orders.contains(hash)) ++non_archive_count;
		}
		uint32_t seq = 0u;
		std::vector<std::pair<AutoPrecookArchiveOrder, uint64_t>> ordered;
		ordered.reserve(program_sequence.size());
		for (const uint64_t hash: program_sequence) {
			const auto it = merged_orders.find(hash);
			if (it != merged_orders.end()) {
				ordered.emplace_back(it->second, hash);
			} else {
				ordered.emplace_back(AutoPrecookArchiveOrder {255u, seq++, non_archive_count}, hash);
			}
		}
		std::ranges::sort(ordered, [](const auto& a, const auto& b) {
			if (a.first.tier != b.first.tier) return a.first.tier < b.first.tier;
			if (a.first.entry_idx != b.first.entry_idx) return a.first.entry_idx < b.first.entry_idx;
			return a.second < b.second;
		});
		(*shader_order) << "# kyty shader order v1\n";
		for (const auto& [order, hash]: ordered) {
			(*shader_order) << fmt::format("{:016x} {} {} {}\n", hash, order.tier, order.entry_idx, order.entry_count);
		}
	}
	std::fprintf(stderr, "kyty_precache: inventory: %.1f s, %.2f GB read\n",
	             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
	             static_cast<double>(stats.bytes) / 1e9);
	const auto serialized = SaveManifest(packaged);
	shipped_recipes.write(reinterpret_cast<const char*>(serialized.data()), serialized.size());
	report << fmt::format("{{\"shader_programs\":{},\"creation_records\":{},\"files_read\":{},\"bytes_read\":{},"
	                      "\"read_failures\":{},\"skipped_entries\":{},\"unresolved_containers\":{},"
	                      "\"unresolved_container_blocks\":{},\"raw_files\":{},\"foreign_pipeline_caches\":{},"
	                      "\"packaged_manifests\":{},\"invalid_manifests\":{},\"skipped_packaged_records\":{}}}\n",
	                      programs.size(), records.size(), stats.files, stats.bytes, stats.read_failures,
	                      stats.skipped_entries, stats.unresolved_containers, stats.unresolved_container_blocks,
	                      stats.raw_files, stats.foreign_pipeline_caches, packaged_manifests, invalid_manifests,
	                      skipped_records);
	return code_store && creation_records && shipped_recipes && report &&
	       (shader_order == nullptr || static_cast<bool>(*shader_order));
}

bool PipelineCache::ScanGameFiles(const std::stop_token&                                          stop,
                                  const std::function<void(uint64_t, std::span<const uint32_t>)>& append) {
	auto& state = *m_manifest;
	std::filesystem::path root;
	for (uint32_t tries = 0; tries < 200 && !stop.stop_requested(); tries++) {
		root = LibKernel::FileSystem::GetRealFilename("/app0");
		if (!root.empty()) {
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
	if (root.empty()) {
		return false;
	}
	const auto         start      = std::chrono::steady_clock::now();
	size_t             listed     = 0;
	{
		std::scoped_lock lock(state.mutex);
		listed = state.code.size();
	}
	std::unordered_set<uint64_t> found;
	std::unordered_set<uint64_t> found_listed;
	uint32_t                     provided = 0;
	std::vector<uint32_t>        code;
	const auto search = [&](std::span<const uint8_t> chunk) {
		return FindShaderPrograms(chunk, [&](std::span<const uint8_t> program) {
			const auto hash = XXH3_64bits(program.data(), program.size());
			if (!found.insert(hash).second) {
				return;
			}
			{
				std::scoped_lock lock(state.mutex);
				const auto       entry = state.code.find(hash);
				if (entry == state.code.end()) {
					return;
				}
				found_listed.insert(hash);
				if (entry->second.mapped) {
					return;
				}
			}
			code.resize(program.size() / sizeof(uint32_t));
			std::memcpy(code.data(), program.data(), program.size());
			if (ProvideCode(hash, code, false)) {
				provided++;
				append(hash, code);
			}
		});
	};
	auto       next_count      = start;
	bool       missing         = true;
	const auto nothing_missing = [&] {
		if (const auto now = std::chrono::steady_clock::now(); now >= next_count) {
			next_count = now + std::chrono::milliseconds(250);
			std::scoped_lock lock(state.mutex);
			missing = std::ranges::any_of(state.code | std::views::values,
			                              [](const auto& entry) { return !entry.mapped; });
		}
		return !missing;
	};
	const auto stats = ScanShaderFiles(root, stop, search, nothing_missing,
	                                  [&] { return found_listed.size(); }, [&] { return provided; },
	                                  [](std::span<const uint8_t>) {}, false);
	ManifestLog("[ShaderScan] game files: {} shaders found ({} of {} listed by the manifest, {} new), {:.1f} s "
	            "({} files, {:.0f} MB read)",
	            found.size(), found_listed.size(), listed, provided,
	            Seconds(std::chrono::steady_clock::now() - start), stats.files,
	            static_cast<double>(stats.bytes) / (1024.0 * 1024.0));
	return true;
}

#if defined(ANYPS5_KYTY)
void PipelineCache::PrepareSamplerCandidatePlan(uint32_t index, std::span<const uint32_t> code, const std::stop_token& stop) {
	auto& state = *m_manifest;
	std::unique_lock lock(state.mutex);
	const auto& record = state.warm_modules[index];
	auto input = record.input;
	lock.unlock();
	auto admitted = state.Admit(stop, code.size(), false);
	if (!admitted) return;
	auto* compute = std::get_if<ShaderComputeInputInfo>(&input);
	auto key = WithoutRuntimeSamplers(ManifestProgramKey(record, false, compute));
	LockPrograms();
	const bool known = m_program_cache.contains(key);
	UnlockPrograms();
	if (known) return;
	ShaderRecompiler::CompileOptions options;
	std::visit([&](const auto& info) { options = StageCompileOptions(info, m_graphics.subgroup_size); }, input);
	const std::vector<uint32_t> user_data(record.user_data_count);
	SetShaderCompileOptions(options, key.hash, user_data, {}, RayTracing::NativeTraversals(), {});
	std::optional<ShaderRecompiler::IR::ResourcePlan> plan;
	const bool prepared = Common::Fallback::Run("sampler candidate plan could not be prepared",
	    "PipelineCache::PrepareSamplerCandidatePlan", key.hash, 0, true, [&] {
		    auto source = ShaderRecompiler::PrepareShaderSource(code, options);
		    if (source.HasCalls() || source.unsupported_call_pc != UINT32_MAX) return;
		    auto translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
		    plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
	    });
	if (prepared && plan) {
		LockPrograms();
		m_program_cache.try_emplace(std::move(key),
		                            Program {.resource_plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(*plan))});
		UnlockPrograms();
	} else if (!prepared && ShaderRecompiler::IR::TakeRuntimeSamplerStop()) {
		LockPrograms();
		m_program_cache.try_emplace(std::move(key), Program {.skip_dispatch          = true,
		                                                     .serve_runtime_samplers = true,
		                                                     .skip_cause             = Common::SkipLog::Cause::RecompilerStopped});
		UnlockPrograms();
	}
}
#endif

bool PipelineCache::RunAutoPrecook(const std::stop_token&                                          stop,
                                   const std::function<void(uint64_t, std::span<const uint32_t>)>& append) {
	auto& state = *m_manifest;
	std::filesystem::path root;
	for (uint32_t tries = 0; tries < 200 && !stop.stop_requested(); tries++) {
		root = LibKernel::FileSystem::GetRealFilename("/app0");
		if (!root.empty()) break;
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
	std::error_code error;
	const auto      canonical_root = root.empty() ? std::filesystem::path {} : std::filesystem::canonical(root, error);
	if (error || canonical_root.empty() || !std::filesystem::is_directory(canonical_root, error)) {
		ManifestLog("[kyty-autoprecook] skipped: /app0 is unavailable");
		return false;
	}
	const auto            start = std::chrono::steady_clock::now();
	std::atomic<int64_t>  next_progress_ns {0};
	const auto            touch_progress = [&](bool force = false) {
		const auto    now    = std::chrono::steady_clock::now();
		const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
		if (!force) {
			int64_t expected = next_progress_ns.load(std::memory_order_relaxed);
			if (now_ns < expected) return;
			if (!next_progress_ns.compare_exchange_strong(expected, now_ns + 1'000'000'000ll,
			                                              std::memory_order_relaxed)) {
				return;
			}
		} else {
			next_progress_ns.store(now_ns + 1'000'000'000ll, std::memory_order_relaxed);
		}
		std::scoped_lock lock(state.mutex);
		if (state.startup_wait) state.startup_wait->last_progress = now;
	};
	touch_progress(true);

	std::mutex                                          merge_mutex;
	std::unordered_set<uint64_t>                        seen_programs;
	std::unordered_set<uint64_t>                        recipe_hashes;
	std::unordered_map<uint64_t, std::vector<uint32_t>> recipe_code;
	std::unordered_map<uint64_t, AutoPrecookArchiveOrder> code_archive_orders;
	AutoPrecookArchiveOrder                               main_order {};
	std::vector<std::vector<uint32_t>>                  leaf_functions;
	size_t                                              leaf_bytes = 0;
	constexpr size_t                                    MaxLeafFunctions = 2048;
	constexpr size_t                                    MaxLeafBytes     = 16u << 20u;
	std::vector<ExtractedComputeRecipe>                 unique_recipes;
	std::unordered_set<uint64_t>                        seen_recipe_keys;
	PipelineManifest                                    packaged;

	const auto recipe_key = [](const ExtractedComputeRecipe& recipe) {
		const uint32_t rsrc1 = recipe.header.rsrc1 & (0xffu << 12u);
		const uint32_t rsrc2 = recipe.header.rsrc2 & ((0x1fu << 1u) | (0x3fu << 7u) | (0x1ffu << 15u));
		const uint32_t mod   = recipe.header.modifier & (1u << 15u);
		const uint32_t raw[] {static_cast<uint32_t>(recipe.code_hash),
		                      static_cast<uint32_t>(recipe.code_hash >> 32u),
		                      recipe.header.threads[0],
		                      recipe.header.threads[1],
		                      recipe.header.threads[2],
		                      rsrc1,
		                      rsrc2,
		                      mod,
		                      recipe.header.scratch};
		return XXH3_64bits(raw, sizeof(raw));
	};
	const auto merge_findings = [&](std::vector<ExtractedComputeRecipe>&                       local_recipes,
	                                std::vector<std::pair<uint64_t, std::vector<uint32_t>>>& local_programs,
	                                const std::unordered_map<uint64_t, AutoPrecookArchiveOrder>* local_orders = nullptr,
	                                uint8_t default_tier = 255u) {
		if (local_recipes.empty() && local_programs.empty()) return;
		std::scoped_lock lock(merge_mutex);
		const auto record_order = [&](uint64_t hash) {
			AutoPrecookArchiveOrder candidate {};
			if (local_orders != nullptr) {
				const auto order_it = local_orders->find(hash);
				if (order_it != local_orders->end()) candidate = order_it->second;
			}
			if (candidate.tier >= 255u && default_tier < 255u) {
				candidate = {default_tier, UINT32_MAX, 0u};
			}
			if (candidate.tier >= 255u) return;
			auto [it, inserted] = code_archive_orders.try_emplace(hash, candidate);
			if (!inserted && BetterArchiveOrder(candidate, it->second)) it->second = candidate;
		};
		for (const auto& recipe: local_recipes) {
			recipe_hashes.insert(recipe.code_hash);
			record_order(recipe.code_hash);
			if (seen_recipe_keys.insert(recipe_key(recipe)).second) {
				unique_recipes.push_back(recipe);
			}
		}
		for (auto& [hash, words]: local_programs) {
			record_order(hash);
			const bool is_new    = seen_programs.insert(hash).second;
			const bool need_code = recipe_hashes.contains(hash) && !recipe_code.contains(hash);
			if (!is_new && !need_code) continue;
			if (is_new) {
				append(hash, words);
				if (leaf_functions.size() < MaxLeafFunctions &&
				    leaf_bytes + words.size() * sizeof(uint32_t) <= MaxLeafBytes &&
				    IsLeafFunctionCode(words)) {
					leaf_bytes += words.size() * sizeof(uint32_t);
					leaf_functions.push_back(words);
				}
			}
			if (need_code) {
				recipe_code.emplace(hash, std::move(words));
			}
		}
		local_recipes.clear();
		local_programs.clear();
	};
	std::vector<ExtractedComputeRecipe>                       main_recipes;
	std::vector<std::pair<uint64_t, std::vector<uint32_t>>>   main_programs;
	std::unordered_map<uint64_t, AutoPrecookArchiveOrder>     main_orders;
	const auto search = [&](std::span<const uint8_t> chunk) {
		touch_progress();
		main_orders.clear();
		ExtractComputeRecipesFromBytes(chunk, main_recipes);
		const uint32_t found = FindShaderPrograms(chunk, [&](std::span<const uint8_t> program) {
			const auto hash = XXH3_64bits(program.data(), program.size());
			if (main_order.tier < 255u) {
				auto [it, inserted] = main_orders.try_emplace(hash, main_order);
				if (!inserted && BetterArchiveOrder(main_order, it->second)) it->second = main_order;
			}
			std::vector<uint32_t> words(program.size() / sizeof(uint32_t));
			std::memcpy(words.data(), program.data(), program.size());
			main_programs.emplace_back(hash, std::move(words));
		});
		if (main_order.tier < 255u) {
			for (const auto& recipe: main_recipes) {
				auto [it, inserted] = main_orders.try_emplace(recipe.code_hash, main_order);
				if (!inserted && BetterArchiveOrder(main_order, it->second)) it->second = main_order;
			}
		}
		merge_findings(main_recipes, main_programs, main_orders.empty() ? nullptr : &main_orders);
		return found;
	};
	const auto on_packaged = [&](std::span<const uint8_t> bytes) {
		PipelineManifest loaded;
		uint32_t         skipped = 0;
		if (!LoadManifest(bytes, loaded, &skipped) ||
		    loaded.modules.size() > UINT32_MAX - packaged.modules.size()) {
			return;
		}
		const auto first = static_cast<uint32_t>(packaged.modules.size());
		for (auto& pipeline: loaded.pipelines) {
			for (auto& stage: pipeline.stages) {
				if (stage != ManifestPipeline::NoStage) stage += first;
			}
		}
		packaged.modules.insert(packaged.modules.end(), std::make_move_iterator(loaded.modules.begin()),
		                        std::make_move_iterator(loaded.modules.end()));
		packaged.pipelines.insert(packaged.pipelines.end(), loaded.pipelines.begin(), loaded.pipelines.end());
		packaged.tessellation_layouts.insert(packaged.tessellation_layouts.end(), loaded.tessellation_layouts.begin(),
		                                     loaded.tessellation_layouts.end());
	};

	std::vector<std::filesystem::path> raw_files;
	std::vector<std::filesystem::path> pak_files;
	auto stats = ScanShaderFiles(canonical_root, stop, search, [] { return false; },
	                             [&] {
		                             touch_progress();
		                             return seen_programs.size();
	                             },
	                             [&] { return seen_programs.size(); }, on_packaged, true, {}, &raw_files, true,
	                             &pak_files,
	                             [&](const AutoPrecookArchiveOrder& order) { main_order = order; });
	if (stop.stop_requested()) return false;

	const auto scan_unreal_archive_parallel = [&](std::span<const uint8_t> archive_bytes,
	                                              uint8_t                  archive_tier) -> bool {
		struct ShaderSlice {
			std::span<const uint8_t> stored;
			uint32_t                 uncompressed = 0;
			uint32_t                 entry_idx    = 0;
			uint32_t                 entry_count  = 0;
		};
		std::vector<ShaderSlice> slices;
		const bool ok = ForEachUnrealShader(
		    archive_bytes,
		    [&](std::span<const uint8_t> stored, uint32_t size, uint32_t entry_idx, uint32_t entry_count) {
			if (size == 0 || (stored.size() != size && size > (16u << 20u))) {
				++stats.unresolved_container_blocks;
				return;
			}
			slices.push_back({stored, size, entry_idx, entry_count});
		});
		if (!ok || slices.empty()) {
			return ok;
		}
		std::atomic<size_t>   next_slice {0};
		std::atomic<uint32_t> bad_blocks {0};
		const size_t          workers = std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), slices.size()));
		const auto            worker  = [&] {
			std::vector<uint8_t>                                    unpacked;
			std::vector<ExtractedComputeRecipe>                     local_recipes;
			std::vector<std::pair<uint64_t, std::vector<uint32_t>>> local_programs;
			std::unordered_map<uint64_t, AutoPrecookArchiveOrder>   local_orders;
			std::unordered_set<uint64_t>                            local_seen;
			const auto record_local = [&](uint64_t hash, const AutoPrecookArchiveOrder& order) {
				if (order.tier >= 255u) return;
				auto [it, inserted] = local_orders.try_emplace(hash, order);
				if (!inserted && BetterArchiveOrder(order, it->second)) it->second = order;
			};
			for (size_t i = next_slice.fetch_add(1, std::memory_order_relaxed);
			     i < slices.size() && !stop.stop_requested();
			     i = next_slice.fetch_add(1, std::memory_order_relaxed)) {
				touch_progress();
				const auto&              slice = slices[i];
				std::span<const uint8_t> payload;
				if (slice.stored.size() == slice.uncompressed) {
					payload = slice.stored;
				} else {
					unpacked.resize(slice.uncompressed);
					if (!Lz4Decompress(slice.stored, unpacked)) {
						bad_blocks.fetch_add(1, std::memory_order_relaxed);
						continue;
					}
					payload = unpacked;
				}
				const AutoPrecookArchiveOrder slice_order {archive_tier, slice.entry_idx, slice.entry_count};
				const size_t                  recipe_start = local_recipes.size();
				ExtractComputeRecipesFromBytes(payload, local_recipes);
				for (size_t r = recipe_start; r < local_recipes.size(); ++r) {
					record_local(local_recipes[r].code_hash, slice_order);
				}
				FindShaderPrograms(payload, [&](std::span<const uint8_t> program) {
					const auto hash = XXH3_64bits(program.data(), program.size());
					record_local(hash, slice_order);
					if (!local_seen.insert(hash).second) return;
					std::vector<uint32_t> words(program.size() / sizeof(uint32_t));
					std::memcpy(words.data(), program.data(), program.size());
					local_programs.emplace_back(hash, std::move(words));
				});
				if (local_programs.size() >= 256u || local_recipes.size() >= 256u) {
					merge_findings(local_recipes, local_programs, &local_orders);
					local_orders.clear();
				}
			}
			if (!local_recipes.empty() || !local_programs.empty()) {
				merge_findings(local_recipes, local_programs, &local_orders);
			}
		};
		if (workers == 1) {
			worker();
		} else {
			std::vector<std::jthread> helpers;
			helpers.reserve(workers - 1);
			for (size_t t = 1; t < workers; ++t) helpers.emplace_back(worker);
			worker();
		}
		stats.unresolved_container_blocks += bad_blocks.load(std::memory_order_relaxed);
		return true;
	};

	std::ranges::stable_sort(pak_files, [](const std::filesystem::path& a, const std::filesystem::path& b) {
		return UnrealArchivePriorityTier(Common::PathToString(a)) < UnrealArchivePriorityTier(Common::PathToString(b));
	});
	for (const auto& pak_path: pak_files) {
		if (stop.stop_requested()) return false;
		touch_progress();
		auto ext = Common::PathToString(pak_path.extension());
		std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		Common::File file;
		if (!file.Open(pak_path, Common::File::Mode::Read)) {
			++stats.read_failures;
			++stats.unresolved_containers;
			continue;
		}
		const uint64_t file_size = file.Size();
		const auto     read_seq  = [&](uint64_t offset, uint64_t sz, std::vector<uint8_t>& out) {
			uint32_t done = 0;
			if (sz > (1u << 30u) || !file.Seek(offset)) {
				++stats.read_failures;
				return false;
			}
			out.resize(sz);
			file.Read(out.data(), static_cast<uint32_t>(sz), &done);
			stats.bytes += done;
			if (done != sz) ++stats.read_failures;
			return done == sz;
		};
		if (ext == ".ushaderbytecode") {
			if (file_size > (1u << 30u)) {
				raw_files.push_back(pak_path);
				continue;
			}
			std::vector<uint8_t> archive_bytes;
			if (!read_seq(0, file_size, archive_bytes)) {
				++stats.unresolved_containers;
				continue;
			}
			++stats.files;
			if (!scan_unreal_archive_parallel(archive_bytes,
			                                  UnrealArchivePriorityTier(Common::PathToString(pak_path)))) {
				++stats.unresolved_containers;
				raw_files.push_back(pak_path);
			}
			continue;
		}
		UnrealPakToc toc;
		if (!ParseUnrealPakToc(file_size, read_seq, toc)) {
			++stats.unresolved_containers;
			raw_files.push_back(pak_path);
			continue;
		}
		++stats.files;
		std::vector<size_t>  archive_indices;
		std::vector<size_t>  asset_indices;
		std::vector<uint8_t> entry_data;
		std::vector<uint8_t> inflated;
		for (size_t i = 0; i < toc.entries.size() && !stop.stop_requested(); ++i) {
			const auto& entry = toc.entries[i];
			if (entry.is_upipelinecache) {
				++stats.foreign_pipeline_caches;
				continue;
			}
			if (entry.is_manifest || entry.is_archive) {
				archive_indices.push_back(i);
				continue;
			}
			asset_indices.push_back(i);
		}
		const uint8_t pak_tier = UnrealArchivePriorityTier(Common::PathToString(pak_path));
		std::ranges::stable_sort(archive_indices, [&](size_t a, size_t b) {
			const auto& ea = toc.entries[a];
			const auto& eb = toc.entries[b];
			if (ea.is_manifest != eb.is_manifest) {
				return ea.is_manifest;
			}
			return UnrealArchivePriorityTier(ea.name, pak_tier) < UnrealArchivePriorityTier(eb.name, pak_tier);
		});
		for (const size_t i: archive_indices) {
			if (stop.stop_requested()) break;
			const auto& entry = toc.entries[i];
			std::span<const uint8_t> payload;
			if (!ReadUnrealPakEntryBytes(toc, entry, read_seq, entry_data, inflated, payload)) {
				if (entry.is_archive) ++stats.unresolved_container_blocks;
				continue;
			}
			if (entry.is_manifest) {
				on_packaged(payload);
			} else if (!scan_unreal_archive_parallel(payload, UnrealArchivePriorityTier(entry.name, pak_tier))) {
				++stats.unresolved_container_blocks;
			}
		}
		if (!asset_indices.empty() && !stop.stop_requested()) {
			std::atomic<size_t>   next_entry {0};
			std::atomic<uint64_t> pak_bytes {0};
			std::atomic<uint32_t> pak_failures {0};
			const size_t          workers =
			    std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), asset_indices.size()));
			const auto pak_worker = [&] {
				Common::File local_file;
				if (!local_file.Open(pak_path, Common::File::Mode::Read)) {
					pak_failures.fetch_add(1, std::memory_order_relaxed);
					return;
				}
				const auto local_read = [&](uint64_t offset, uint64_t sz, std::vector<uint8_t>& out) {
					uint32_t done = 0;
					if (sz > (1u << 30u) || !local_file.Seek(offset)) {
						pak_failures.fetch_add(1, std::memory_order_relaxed);
						return false;
					}
					out.resize(sz);
					local_file.Read(out.data(), static_cast<uint32_t>(sz), &done);
					pak_bytes.fetch_add(done, std::memory_order_relaxed);
					if (done != sz) pak_failures.fetch_add(1, std::memory_order_relaxed);
					return done == sz;
				};
				std::vector<uint8_t>                                    local_entry;
				std::vector<uint8_t>                                    local_inflated;
				std::vector<uint8_t>                                    local_lz4;
				std::vector<ExtractedComputeRecipe>                     local_recipes;
				std::vector<std::pair<uint64_t, std::vector<uint32_t>>> local_programs;
				std::unordered_set<uint64_t>                            local_seen;
				const auto scan_buf = [&](std::span<const uint8_t> buf) {
					ExtractComputeRecipesFromBytes(buf, local_recipes);
					FindShaderPrograms(buf, [&](std::span<const uint8_t> program) {
						const auto hash = XXH3_64bits(program.data(), program.size());
						if (!local_seen.insert(hash).second) return;
						std::vector<uint32_t> words(program.size() / sizeof(uint32_t));
						std::memcpy(words.data(), program.data(), program.size());
						local_programs.emplace_back(hash, std::move(words));
					});
				};
				for (size_t idx = next_entry.fetch_add(1, std::memory_order_relaxed);
				     idx < asset_indices.size() && !stop.stop_requested();
				     idx = next_entry.fetch_add(1, std::memory_order_relaxed)) {
					touch_progress();
					const auto&              entry = toc.entries[asset_indices[idx]];
					std::span<const uint8_t> payload;
					if (!ReadUnrealPakEntryBytes(toc, entry, local_read, local_entry, local_inflated, payload)) {
						continue;
					}
					scan_buf(payload);
					FindCompressedShaders(payload, local_lz4, [&](std::span<const uint8_t> shader) { scan_buf(shader); });
					if (local_programs.size() >= 256u || local_recipes.size() >= 256u) {
						merge_findings(local_recipes, local_programs, nullptr, pak_tier);
					}
				}
				if (!local_recipes.empty() || !local_programs.empty()) {
					merge_findings(local_recipes, local_programs, nullptr, pak_tier);
				}
			};
			if (workers == 1) {
				pak_worker();
			} else {
				std::vector<std::jthread> helpers;
				helpers.reserve(workers - 1);
				for (size_t t = 1; t < workers; ++t) helpers.emplace_back(pak_worker);
				pak_worker();
			}
			stats.bytes += pak_bytes.load(std::memory_order_relaxed);
			stats.read_failures += pak_failures.load(std::memory_order_relaxed);
		}
	}
	if (stop.stop_requested()) return false;

	struct RawFileEntry {
		std::filesystem::path path;
		uint64_t              size = 0;
		AutoPrecookFileTier   tier = AutoPrecookFileTier::Exhaustive;
		bool                  priority_name = false;
	};
	std::vector<RawFileEntry> exhaustive_files;
	std::vector<RawFileEntry> probe_files;
	uint32_t                  skipped_media = 0;
	for (auto& path: raw_files) {
		std::error_code sz_ec;
		const uint64_t  file_size = std::filesystem::file_size(path, sz_ec);
		if (sz_ec) {
			++stats.read_failures;
			continue;
		}
		if (file_size == 0) {
			++stats.files;
			continue;
		}
		const auto tier = ClassifyAutoPrecookRawFile(path, file_size);
		if (tier == AutoPrecookFileTier::SkipMedia) {
			++skipped_media;
			continue;
		}
		auto lower_name = Common::PathToString(path.filename());
		std::ranges::transform(lower_name, lower_name.begin(),
		                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		const bool prio = lower_name == "eboot.bin" || lower_name.find("shader") != std::string::npos;
		if (tier == AutoPrecookFileTier::Exhaustive) {
			exhaustive_files.push_back({std::move(path), file_size, tier, prio});
		} else {
			probe_files.push_back({std::move(path), file_size, tier, false});
		}
	}
	std::ranges::sort(exhaustive_files, [](const RawFileEntry& a, const RawFileEntry& b) {
		if (a.priority_name != b.priority_name) return a.priority_name > b.priority_name;
		if (a.size != b.size) return a.size < b.size;
		return a.path < b.path;
	});
	std::ranges::sort(probe_files, [](const RawFileEntry& a, const RawFileEntry& b) {
		if (a.size != b.size) return a.size < b.size;
		return a.path < b.path;
	});

	struct RawScanTask {
		const std::filesystem::path* path;
		uint64_t                     file_size;
		uint64_t                     begin;
		uint64_t                     end;
		bool                         probe;
	};
	constexpr uint64_t       ExhaustiveRange = 256ull << 20u;
	constexpr uint64_t       ProbeRange      = 2ull << 30u;
	std::vector<RawScanTask> tasks;
	for (const auto& entry: exhaustive_files) {
		++stats.files;
		++stats.raw_files;
		for (uint64_t begin = 0; begin < entry.size; begin += ExhaustiveRange) {
			tasks.push_back({&entry.path, entry.size, begin, std::min(entry.size, begin + ExhaustiveRange), false});
		}
	}
	for (const auto& entry: probe_files) {
		++stats.files;
		++stats.raw_files;
		for (uint64_t begin = 0; begin < entry.size; begin += ProbeRange) {
			tasks.push_back({&entry.path, entry.size, begin, std::min(entry.size, begin + ProbeRange), true});
		}
	}
	if (!tasks.empty()) {
		constexpr uint32_t    Piece       = 32u << 20u;
		constexpr uint32_t    Overlap     = 4u << 20u;
		constexpr uint32_t    ProbeBytes  = 1u << 20u;
		constexpr uint64_t    ProbeStride = 32ull << 20u;
		constexpr uint32_t    RunPiece    = 8u << 20u;
		constexpr uint64_t    RunQuiet    = 16ull << 20u;
		std::atomic<size_t>   next_task {0};
		std::atomic<uint64_t> raw_bytes {0};
		std::atomic<uint32_t> raw_failures {0};
		const size_t          scan_threads =
		    std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), tasks.size()));
		const auto raw_worker = [&] {
			std::vector<uint8_t>                                    data;
			std::vector<uint8_t>                                    frame;
			const std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
			std::vector<ExtractedComputeRecipe>                     local_recipes;
			std::vector<std::pair<uint64_t, std::vector<uint32_t>>> local_programs;
			std::unordered_set<uint64_t>                            local_seen;
			const auto scan_chunk = [&](std::span<const uint8_t> chunk) -> uint32_t {
				const size_t before_recipes = local_recipes.size();
				ExtractComputeRecipesFromBytes(chunk, local_recipes);
				const uint32_t direct = FindShaderPrograms(chunk, [&](std::span<const uint8_t> program) {
					const auto hash = XXH3_64bits(program.data(), program.size());
					if (!local_seen.insert(hash).second) return;
					std::vector<uint32_t> words(program.size() / sizeof(uint32_t));
					std::memcpy(words.data(), program.data(), program.size());
					local_programs.emplace_back(hash, std::move(words));
				});
				const uint32_t zstd = SearchZstdFrames(dctx.get(), frame, chunk, [&](std::span<const uint8_t> unpacked) {
					ExtractComputeRecipesFromBytes(unpacked, local_recipes);
					return FindShaderPrograms(unpacked, [&](std::span<const uint8_t> program) {
						const auto hash = XXH3_64bits(program.data(), program.size());
						if (!local_seen.insert(hash).second) return;
						std::vector<uint32_t> words(program.size() / sizeof(uint32_t));
						std::memcpy(words.data(), program.data(), program.size());
						local_programs.emplace_back(hash, std::move(words));
					});
				});
				const uint32_t hits =
				    direct + zstd + static_cast<uint32_t>(local_recipes.size() - before_recipes);
				if (!local_recipes.empty() || !local_programs.empty()) {
					merge_findings(local_recipes, local_programs);
				}
				return hits;
			};
			const auto read_run = [&](Common::File& file, uint64_t from, uint64_t reach, uint64_t quiet, uint64_t end,
			                          uint32_t piece) -> std::pair<uint64_t, uint32_t> {
				uint64_t cur    = from;
				uint32_t total  = 0;
				uint64_t silent = 0;
				size_t   kept   = 0;
				if (!file.Seek(from)) return {cur, 0};
				while (cur < end && !stop.stop_requested()) {
					touch_progress();
					const auto size = static_cast<uint32_t>(std::min<uint64_t>(end - cur, piece));
					data.resize(kept + size);
					uint32_t read = 0;
					file.Read(data.data() + kept, size, &read);
					if (read != size) break;
					cur += size;
					raw_bytes.fetch_add(size, std::memory_order_relaxed);
					const uint32_t hits = scan_chunk(data);
					total += hits;
					silent = hits != 0 ? 0 : silent + size;
					if (cur >= reach && silent >= quiet) break;
					kept = std::min<size_t>(data.size(), Overlap);
					std::memmove(data.data(), data.data() + data.size() - kept, kept);
				}
				return {cur, total};
			};
			for (size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
			     idx < tasks.size() && !stop.stop_requested();
			     idx = next_task.fetch_add(1, std::memory_order_relaxed)) {
				const auto&  task = tasks[idx];
				Common::File file;
				if (!file.Open(*task.path, Common::File::Mode::Read)) {
					raw_failures.fetch_add(1, std::memory_order_relaxed);
					continue;
				}
				if (!task.probe) {
					const uint64_t seed_from = task.begin > Overlap ? task.begin - Overlap : 0;
					const auto [end_pos, hits] = read_run(file, seed_from, task.end, 0, task.end, Piece);
					static_cast<void>(hits);
					if (end_pos != task.end && !stop.stop_requested()) {
						raw_failures.fetch_add(1, std::memory_order_relaxed);
					}
					continue;
				}
				uint64_t floor = task.begin;
				for (uint64_t at = task.begin; at < task.end && !stop.stop_requested();) {
					touch_progress();
					const uint64_t window = std::min<uint64_t>(task.file_size, at + ProbeBytes);
					const auto [probe_end, hits] = read_run(file, at, window, 0, window, ProbeBytes);
					if (probe_end == at) {
						if (!stop.stop_requested()) raw_failures.fetch_add(1, std::memory_order_relaxed);
						break;
					}
					if (hits == 0) {
						at += ProbeStride;
						continue;
					}
					const uint64_t back_limit =
					    at >= floor + ProbeStride ? at - ProbeStride + ProbeBytes : floor;
					const auto [fwd_end, fwd_hits] =
					    read_run(file, back_limit, window, RunQuiet, task.end, RunPiece);
					static_cast<void>(fwd_hits);
					for (uint64_t back_end = back_limit, silent = 0;
					     back_end > floor && silent < RunQuiet && !stop.stop_requested();) {
						const uint64_t back_start =
						    back_end > RunPiece ? std::max(floor, back_end - RunPiece) : floor;
						const uint64_t span_end = std::min(task.file_size, back_end + Overlap);
						const auto [step_end, step_hits] =
						    read_run(file, back_start, span_end, 0, span_end, RunPiece + Overlap);
						static_cast<void>(step_end);
						silent   = step_hits != 0 ? 0 : silent + (back_end - back_start);
						back_end = back_start;
					}
					floor = std::max(floor, fwd_end);
					at    = std::max(at + ProbeStride, fwd_end);
				}
			}
		};
		if (scan_threads == 1) {
			raw_worker();
		} else {
			std::vector<std::jthread> helpers;
			helpers.reserve(scan_threads - 1);
			for (size_t t = 1; t < scan_threads; ++t) helpers.emplace_back(raw_worker);
			raw_worker();
		}
		stats.bytes += raw_bytes.load(std::memory_order_relaxed);
		stats.read_failures += raw_failures.load(std::memory_order_relaxed);
	}
	if (stop.stop_requested()) return false;
	if ((stats.files == 0 && skipped_media == 0) ||
	    (stats.read_failures != 0 && stats.bytes == 0 && seen_programs.empty())) {
		ManifestLog("[kyty-autoprecook] skipped receipt: 0 readable files found under /app0");
		return false;
	}

	std::vector<uint8_t> code_store_bytes;
	bool                 code_store_loaded = false;
	const auto           scan_code_store   = [&](std::unordered_set<uint64_t>& want, const auto& on_found) {
		if (want.empty()) return;
		if (!code_store_loaded) {
			code_store_bytes  = ReadFile(state.code_path);
			code_store_loaded = true;
		}
		uint64_t magic = 0;
		if (code_store_bytes.size() >= sizeof(magic)) std::memcpy(&magic, code_store_bytes.data(), sizeof(magic));
		std::vector<uint32_t> code;
		for (size_t at = sizeof(magic); magic == CodeStoreMagic;) {
			CodeRecord record {};
			if (code_store_bytes.size() - at < sizeof(record)) break;
			std::memcpy(&record, code_store_bytes.data() + at, sizeof(record));
			if (record.words == 0 || code_store_bytes.size() - at - sizeof(record) < record.compressed_bytes) break;
			const auto* compressed = code_store_bytes.data() + at + sizeof(record);
			at += sizeof(record) + record.compressed_bytes;
			if (want.contains(record.hash) && ReadCodeRecord(record, compressed, code)) {
				on_found(record.hash, code);
				want.erase(record.hash);
				if (want.empty()) break;
			}
		}
	};

	std::unordered_set<uint64_t> missing_recipe_code;
	for (const auto hash: recipe_hashes) {
		if (!recipe_code.contains(hash)) missing_recipe_code.insert(hash);
	}
	scan_code_store(missing_recipe_code, [&](uint64_t hash, const std::vector<uint32_t>& code) {
		recipe_code.emplace(hash, code);
	});

	std::vector<std::span<const uint32_t>> leaf_spans;
	leaf_spans.reserve(leaf_functions.size());
	for (const auto& fn: leaf_functions) leaf_spans.emplace_back(fn);

	std::unordered_map<uint64_t, std::vector<ManifestModule>> recorded_by_hash;
	{
		std::scoped_lock lock(state.mutex);
		for (const auto& mod: state.recorded.modules) {
			if (mod.stage == ShaderType::Compute && !mod.generic_graphics) {
				recorded_by_hash[mod.code_hash].push_back(mod);
			}
		}
	}

	std::vector<std::vector<ManifestModule>> prepared_per_recipe(unique_recipes.size());
	std::atomic<size_t>                      next_recipe {0};
	const size_t                             prep_threads =
	    std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), unique_recipes.size()));
	const auto prep_worker = [&] {
		for (size_t i = next_recipe.fetch_add(1, std::memory_order_relaxed);
		     i < unique_recipes.size() && !stop.stop_requested();
		     i = next_recipe.fetch_add(1, std::memory_order_relaxed)) {
			touch_progress();
			const auto& recipe = unique_recipes[i];
			const auto  code_it = recipe_code.find(recipe.code_hash);
			if (code_it == recipe_code.end()) continue;
			std::span<const ManifestModule> sigs;
			if (const auto sig_it = recorded_by_hash.find(recipe.code_hash); sig_it != recorded_by_hash.end()) {
				sigs = sig_it->second;
			}
			PreparedComputeRecipe prepared;
			const bool ok = Common::Fallback::Run(
			    "auto-precook skipped a compute shader recipe", "PipelineCache::RunAutoPrecook", recipe.code_hash, 0,
			    true, [&] {
				    prepared = PrepareComputeModules(recipe.code_hash, code_it->second, recipe.header, sigs, leaf_spans,
				                                     m_graphics.maintenance8_enabled);
			    });
			if (ok && !prepared.modules.empty()) {
				prepared_per_recipe[i] = std::move(prepared.modules);
			}
		}
	};
	if (prep_threads == 1) {
		prep_worker();
	} else {
		std::vector<std::jthread> helpers;
		helpers.reserve(prep_threads - 1);
		for (size_t t = 1; t < prep_threads; ++t) helpers.emplace_back(prep_worker);
		prep_worker();
	}
	if (stop.stop_requested()) return false;

	std::vector<ManifestModule>  compute_modules;
	std::unordered_set<uint64_t> seen_identities;
	for (auto& batch: prepared_per_recipe) {
		for (auto& mod: batch) {
			auto host = mod;
			SetHostInput(host);
			const auto identity = ManifestModuleIdentity(mod, StaticKey(host));
			if (seen_identities.insert(identity).second) {
				compute_modules.push_back(std::move(mod));
			}
		}
	}

	if (!code_archive_orders.empty()) {
		const auto archive_order_of = [&](const ManifestModule& mod) {
			const auto it = code_archive_orders.find(mod.code_hash);
			return it != code_archive_orders.end() ? it->second : AutoPrecookArchiveOrder {};
		};
		std::ranges::stable_sort(compute_modules, [&](const ManifestModule& lhs, const ManifestModule& rhs) {
			return BetterArchiveOrder(archive_order_of(lhs), archive_order_of(rhs));
		});
	}

	const auto compute_path = state.auto_precook_dir / (state.auto_precook_stem + ".compute.kpm");
	const uint64_t packaged_modules   = packaged.modules.size();
	const uint64_t packaged_pipelines = packaged.pipelines.size();
	PipelineManifest                       persisted;
	std::unordered_map<uint64_t, uint32_t> persisted_module_index;
	std::unordered_map<uint64_t, uint32_t> persisted_pipeline_index;
	std::unordered_set<uint32_t>           persisted_mixed_float_modes;
	std::unordered_set<uint64_t>           persisted_layout_keys;
	if (!packaged.modules.empty() || !packaged.pipelines.empty() || !packaged.tessellation_layouts.empty()) {
		PipelineManifest packaged_copy = packaged;
		MergeLoadedManifest(persisted, persisted_module_index, persisted_pipeline_index, persisted_mixed_float_modes,
		                    packaged_copy, false, [&](ManifestModule& module) { SetHostInput(module); });
		for (const auto& layout: packaged.tessellation_layouts) {
			if (persisted_layout_keys.insert(layout.first).second) {
				persisted.tessellation_layouts.push_back(layout);
			}
		}
	}
	if (!compute_modules.empty()) {
		PipelineManifest compute_manifest;
		compute_manifest.modules = compute_modules;
		MergeLoadedManifest(persisted, persisted_module_index, persisted_pipeline_index, persisted_mixed_float_modes,
		                    compute_manifest, false, [&](ManifestModule& module) { SetHostInput(module); });
	}
	const bool has_persisted =
	    !persisted.modules.empty() || !persisted.pipelines.empty() || !persisted.tessellation_layouts.empty();
	const bool wrote_manifest =
	    stats.read_failures == 0 && (!has_persisted || WriteManifestAtomic(compute_path, persisted));
	if (stats.read_failures == 0 && !wrote_manifest) {
		ManifestLog("[kyty-autoprecook] failed to write {}; skipping receipt so next launch can retry",
		            Common::PathToString(compute_path));
	}

	PipelineManifest combined;
	std::unordered_map<uint64_t, uint32_t> merged_module_index;
	std::unordered_map<uint64_t, uint32_t> merged_pipeline_index;
	std::unordered_set<uint32_t>           mixed_float_modes;
	std::unordered_set<uint64_t>           combined_layout_keys;
	if (!packaged.modules.empty() || !packaged.pipelines.empty() || !packaged.tessellation_layouts.empty()) {
		MergeLoadedManifest(combined, merged_module_index, merged_pipeline_index, mixed_float_modes, packaged, true,
		                    [&](ManifestModule& module) { SetHostInput(module); });
		for (const auto& layout: packaged.tessellation_layouts) {
			if (combined_layout_keys.insert(layout.first).second) {
				combined.tessellation_layouts.push_back(layout);
			}
		}
	}
	if (!compute_modules.empty()) {
		PipelineManifest compute_manifest;
		compute_manifest.modules = compute_modules;
		for (auto& module: compute_manifest.modules) {
			if (module.stage == ShaderType::Compute) {
				module.from_compute_manifest = true;
			}
		}
		MergeLoadedManifest(combined, merged_module_index, merged_pipeline_index, mixed_float_modes, compute_manifest,
		                    true, [&](ManifestModule& module) { SetHostInput(module); });
		const Common::ScopedLock lock(m_baked_stride_mutex);
		for (const auto& module: compute_modules) {
			if (module.stage == ShaderType::Compute) m_baked_stride_programs.insert(module.ProgramHash());
		}
	}
	if (!combined.modules.empty() || !combined.pipelines.empty() || !combined.tessellation_layouts.empty()) {
		if (!code_archive_orders.empty()) {
			std::scoped_lock lock(state.archive_tiers_mutex);
			for (const auto& [hash, order]: code_archive_orders) {
				if (order.tier >= 255u) continue;
				auto [it, inserted] = state.archive_tiers.try_emplace(hash, order.tier);
				if (!inserted && order.tier < it->second) it->second = order.tier;
			}
			for (const auto& mod: combined.modules) {
				uint8_t tier = 255u;
				if (const auto it = code_archive_orders.find(mod.code_hash); it != code_archive_orders.end()) {
					tier = std::min(tier, it->second.tier);
				}
				if (mod.back_hash != 0u) {
					if (const auto it = code_archive_orders.find(mod.back_hash); it != code_archive_orders.end()) {
						tier = std::min(tier, it->second.tier);
					}
				}
				if (tier >= 255u) continue;
				const auto prog_hash = mod.ProgramHash();
				auto [pit, pinserted] = state.archive_tiers.try_emplace(prog_hash, tier);
				if (!pinserted && tier < pit->second) pit->second = tier;
			}
		}
		const std::string source_label =
		    wrote_manifest && has_persisted ? Common::PathToString(compute_path) : Common::PathToString(canonical_root);
		AddManifestRecords(combined, source_label);
		std::unordered_set<uint64_t> provided_hashes;
		for (const auto& mod: compute_modules) {
			if (!provided_hashes.insert(mod.code_hash).second) continue;
			if (const auto it = recipe_code.find(mod.code_hash); it != recipe_code.end()) {
				ProvideCode(it->first, it->second, false);
			}
		}
		for (const auto& [hash, words]: recipe_code) {
			if (!provided_hashes.insert(hash).second) continue;
			ProvideCode(hash, words, false);
		}
		std::unordered_set<uint64_t> still_missing;
		{
			std::scoped_lock lock(state.mutex);
			for (const auto& [hash, entry]: state.code) {
				if (!entry.mapped) still_missing.insert(hash);
			}
		}
		scan_code_store(still_missing, [&](uint64_t hash, const std::vector<uint32_t>& code) {
			ProvideCode(hash, code, false);
		});
		touch_progress(true);
	}
	code_store_bytes.clear();
	code_store_bytes.shrink_to_fit();

	if (ShouldWriteAutoPrecookReceipt(wrote_manifest, stats.files, skipped_media, stats.read_failures)) {
		AutoPrecookReceipt receipt;
		receipt.version         = AutoPrecookReceipt::CurrentVersion;
		receipt.root            = Common::PathToString(canonical_root);
		receipt.programs        = seen_programs.size();
		receipt.compute_modules = compute_modules.size();
		WriteAutoPrecookReceipt(AutoPrecookReceiptPath(state.auto_precook_dir, state.auto_precook_stem), receipt);
	} else if (stats.read_failures != 0) {
		ManifestLog("[kyty-autoprecook] skipped receipt: {} read failure(s) while scanning /app0; will retry on next launch",
		            stats.read_failures);
	}

	ManifestLog("[kyty-autoprecook] scanned /app0 in {:.1f} s ({} files, {} media skipped, {:.0f} MB): {} shaders, "
	            "{} compute recipes, {} compute modules, {} packaged modules, {} packaged pipelines",
	            Seconds(std::chrono::steady_clock::now() - start), stats.files, skipped_media,
	            static_cast<double>(stats.bytes) / (1024.0 * 1024.0), seen_programs.size(), unique_recipes.size(),
	            compute_modules.size(), packaged_modules, packaged_pipelines);
	return wrote_manifest;
}

void PipelineCache::CodeStoreThread(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_PipelineManifestCode");
	auto& state = *m_manifest;
	std::unordered_set<uint64_t> stored;
	std::unordered_set<uint64_t> not_in_files;
	uint64_t                     valid = 0;
	const bool had_sampler_plans = !state.sampler_plan_modules.empty();
#if defined(ANYPS5_KYTY)
	const auto prepare_sampler_plans = [&](uint64_t hash, std::span<const uint32_t> words) {
		if (stop.stop_requested()) return;
		const auto [first, last] = state.sampler_plan_modules.equal_range(hash);
		if (first == last) return;
		std::vector<uint32_t> indices;
		for (auto plan = first; plan != last; ++plan) indices.push_back(plan->second);
		state.sampler_plan_modules.erase(first, last);
		for (const auto module_index: indices) PrepareSamplerCandidatePlan(module_index, words, stop);
	};
#endif
	{
		const auto bytes = ReadFile(state.code_path);
		uint64_t   magic = 0;
		if (bytes.size() >= sizeof(magic)) {
			std::memcpy(&magic, bytes.data(), sizeof(magic));
		}
		uint32_t              provided = 0;
		std::vector<uint32_t> code;
		for (size_t at = sizeof(magic); magic == CodeStoreMagic;) {
			CodeRecord record {};
			if (bytes.size() - at < sizeof(record)) {
				break;
			}
			std::memcpy(&record, bytes.data() + at, sizeof(record));
			if (record.words == 0 || bytes.size() - at - sizeof(record) < record.compressed_bytes) {
				break;
			}
			const auto* compressed = bytes.data() + at + sizeof(record);
			at += sizeof(record) + record.compressed_bytes;
			valid = at;
			if (record.hash == 0) {
				not_in_files.clear();
				if (ReadCodeRecord(record, compressed, code) && code.size() >= 2 && code[0] == ScanMark &&
				    code[1] == ScanVersion) {
					for (size_t i = 2; i + 1 < code.size(); i += 2) {
						not_in_files.insert(code[i] | (uint64_t {code[i + 1]} << 32u));
					}
				}
				continue;
			}
			stored.insert(record.hash);
			bool wanted = false;
			{
				std::scoped_lock lock(state.mutex);
				const auto       found = state.code.find(record.hash);
				wanted = found != state.code.end() && !found->second.mapped;
			}
			if ((wanted || state.sampler_plan_modules.contains(record.hash)) && !stop.stop_requested() &&
			    ReadCodeRecord(record, compressed, code) && XXH3_64bits(code.data(), code.size() * sizeof(uint32_t)) == record.hash) {
				provided += ProvideCode(record.hash, code, false) ? 1u : 0u;
#if defined(ANYPS5_KYTY)
				prepare_sampler_plans(record.hash, code);
#endif
			}
		}
		if (provided != 0) {
			ManifestLog("Pipeline manifest: the code of {} shaders comes from {} ({} shaders)", provided,
			            Common::PathToString(state.code_path), stored.size());
		}
		std::scoped_lock lock(state.mutex);
		state.known_code      = stored;
		state.known_code_read = true;
		if (state.startup && had_sampler_plans) ++state.startup_done;
	}
	Common::File file;
	bool         opened         = false;
	size_t       pending_writes = 0;
	auto         last_flush     = std::chrono::steady_clock::now();
	const auto   flush_code     = [&] {
		if (!opened || file.IsInvalid() || pending_writes == 0) return;
		file.Flush();
		pending_writes = 0;
		last_flush     = std::chrono::steady_clock::now();
	};
	const auto   append = [&](uint64_t hash, std::span<const uint32_t> code) {
#if defined(ANYPS5_KYTY)
		if (hash != 0) prepare_sampler_plans(hash, code);
#endif
		if (hash != 0 && !stored.insert(hash).second) {
			return;
		}
		if (!opened) {
			opened = true;
			Common::File::CreateDirectories(state.code_path.parent_path());
			if (valid != 0 && file.Open(state.code_path, Common::File::Mode::ReadWrite)) {
				file.Truncate(valid);
				file.Seek(valid);
			} else if (file.Create(state.code_path)) {
				file.Write(&CodeStoreMagic, sizeof(CodeStoreMagic));
			}
		}
		if (file.IsInvalid()) {
			return;
		}
		std::vector<uint8_t> bytes(sizeof(CodeRecord) + ZSTD_compressBound(code.size_bytes()));
		const auto size = ZSTD_compress(bytes.data() + sizeof(CodeRecord), bytes.size() - sizeof(CodeRecord),
		                                code.data(), code.size_bytes(), 3);
		if (ZSTD_isError(size)) {
			return;
		}
		const CodeRecord record {.hash             = hash,
		                         .words            = static_cast<uint32_t>(code.size()),
		                         .compressed_bytes = static_cast<uint32_t>(size)};
		std::memcpy(bytes.data(), &record, sizeof(record));
		file.Write(bytes.data(), static_cast<uint32_t>(sizeof(record) + size));
		if (++pending_writes >= 512u) {
			flush_code();
		}
	};
	bool ran_autoprecook = false;
	if (state.auto_precook_needed.exchange(false, std::memory_order_acq_rel)) {
		ran_autoprecook = RunAutoPrecook(stop, append);
		flush_code();
		if (stop.stop_requested()) {
			std::scoped_lock lock(state.mutex);
			state.scanning.store(false, std::memory_order_release);
			FinishStartupIfIdle();
			return;
		}
	}
	const auto listed_code = [&] {
		std::scoped_lock lock(state.mutex);
		return state.code.size();
	};
	const auto missing = [&] {
		std::vector<uint64_t> hashes;
		std::scoped_lock      lock(state.mutex);
		for (const auto& [hash, entry]: state.code) {
			if (!entry.mapped) {
				hashes.push_back(hash);
			}
		}
		std::ranges::sort(hashes);
		return hashes;
	};
	if (ran_autoprecook) {
	} else if (const auto still = missing();
	    std::ranges::any_of(still, [&](uint64_t hash) { return !not_in_files.contains(hash); })) {
		if (ScanGameFiles(stop, append) && !stop.stop_requested()) {
			std::vector<uint32_t> words {ScanMark, ScanVersion};
			for (const auto hash: missing()) {
				words.push_back(static_cast<uint32_t>(hash));
				words.push_back(static_cast<uint32_t>(hash >> 32u));
			}
			append(0, words);
		}
		flush_code();
	} else if (still.empty()) {
		ManifestLog("[ShaderScan] game files: not searched (the code store has all {} shaders the manifest lists)",
		            listed_code());
	} else {
		ManifestLog("[ShaderScan] game files: not searched ({} of the {} shaders the manifest lists are missing, "
		            "and the last search did not find them)",
		            still.size(), listed_code());
	}
	{
		std::scoped_lock lock(state.mutex);
		state.scanning.store(false, std::memory_order_release);
		FinishStartupIfIdle();
		if (!state.reg_jobs.empty()) {
			state.available.notify_all();
		}
		if (!state.BulkWarmupActive() && state.running == 0 && state.dirty && state.save_deferred) {
			state.save_deferred = false;
			state.save_urgent   = true;
			state.save_available.notify_all();
		}
	}
	Common::Thread::LowerCurrentPriority();
	for (;;) {
		std::pair<uint64_t, std::vector<uint32_t>> job;
		bool                                       queue_empty = false;
		{
			std::unique_lock lock(state.code_mutex);
			state.code_available.wait(lock, stop, [&] { return !state.code_queue.empty(); });
			if (state.code_queue.empty()) {
				flush_code();
				return;
			}
			job = std::move(state.code_queue.front());
			state.code_queue.pop_front();
			queue_empty = state.code_queue.empty();
		}
		append(job.first, job.second);
		if (queue_empty && pending_writes != 0 &&
		    std::chrono::steady_clock::now() - last_flush >= std::chrono::seconds(2)) {
			flush_code();
		}
	}
}

void PipelineCache::FinishStartupIfIdle() {
	auto& state = *m_manifest;
	if (!state.startup || state.scanning.load(std::memory_order_relaxed) || state.running != 0 ||
	    !m_restore_jobs.empty() || !state.module_jobs.empty() || !state.pipeline_jobs.empty() ||
	    !state.large_compute.empty() || !state.compile_queue.Empty()) {
		return;
	}
	{
		std::lock_guard lock(m_driver_cache_mutex);
		PostDueDriverCache(true);
	}
	const auto unresolved_modules = std::ranges::count(state.modules, nullptr) - state.generic_refused -
	                                static_cast<std::ptrdiff_t>(state.superseded_modules);
	const auto unresolved_graphics = std::ranges::count_if(state.missing_modules, ManifestPipelineUnresolved);
	for (size_t i = 0; i < state.missing_modules.size(); ++i) {
		if (!ManifestPipelineUnresolved(state.missing_modules[i])) continue;
		ManifestLog("[kyty-startup] unresolved_graphics variant={:016x} reason=missing_stage",
		            ManifestPipelineIdentity(state.warm_pipelines[i]));
	}
	for (size_t i = 0; i < state.modules.size(); ++i) {
		if (state.modules[i] != nullptr || state.module_hold[i] == ManifestState::Hold::Superseded) continue;
		const auto& record = state.warm_modules[i];
		if (state.module_refused[i] != 0) {
			ManifestLog("[kyty-startup] generic_refused stage={} program={:016x} variant={:016x} reason={}",
			            static_cast<unsigned>(record.stage), record.ProgramHash(),
			            ManifestModuleIdentity(record, StaticKey(record)), state.module_failure[i]);
			continue;
		}
		ManifestLog("[kyty-startup] unresolved_module stage={} program={:016x} variant={:016x} generic={} reason={}{}{}",
		            static_cast<unsigned>(record.stage), record.ProgramHash(),
		            ManifestModuleIdentity(record, StaticKey(record)), record.generic_graphics ? 1 : 0,
		            state.module_failed[i] != 0 ? "failed" : "missing_code",
		            state.module_failure[i].empty() ? "" : " detail=", state.module_failure[i]);
	}
	if (state.checkpoint_scope) {
		ManifestLog("[kyty-startup] checkpoint_scope speculative_compute_misses_skipped={}", state.checkpoint_compute_skipped);
	}
	if (state.unbinaried_compute_deferred != 0) {
		ManifestLog("[kyty-startup] unbinaried_compute_deferred={}", state.unbinaried_compute_deferred);
	}
	const bool checkpoint_error = state.checkpoint_scope && state.dropped.load(std::memory_order_relaxed) != 0;
	state.FinishStartup(unresolved_modules == 0 && unresolved_graphics == 0 && !checkpoint_error &&
	                            state.pipelines_failed == 0 && state.compute_failed == 0 &&
	                            state.unsupported == 0 && state.unreadable == 0 ? "ready" : "partial");
	ManifestLog("[kyty-startup] unresolved modules={} graphics_dependencies={} unsupported={} unreadable={}",
	            unresolved_modules, unresolved_graphics, state.unsupported, state.unreadable);
	if (state.generic_refused != 0) {
		ManifestLog("[kyty-startup] generic candidates refused modules={} pipelines_skipped={}",
		            state.generic_refused, state.pipelines_skipped);
	}
	ManifestLog("[kyty-startup] exact stages served by their generic forms: modules={} pipelines={}",
	            state.superseded_modules, state.superseded_pipelines);
	ManifestLog("Pipeline manifest: startup modules {} built, {} cached, {} failed; graphics pipelines {} built, "
	            "{} known, {} failed; compute pipelines {} built, {} cached, {} failed",
	            state.built, state.found, state.failed, state.pipelines, state.pipelines_known, state.pipelines_failed,
	            state.compute, state.compute_cached, state.compute_failed);
	if (state.small_built != 0) {
		ManifestLog("Pipeline manifest: {} modules up to 50000 SPIR-V words built by {:.2f} s",
		            state.small_built, Seconds(state.last_small - state.start));
	}
	if (state.promoted_jobs != 0) {
		ManifestLog("Pipeline manifest: {} startup pipelines a draw or dispatch waited for were compiled ahead of the "
		            "other startup jobs",
		            state.promoted_jobs);
	}
	if (state.deferred_compiles != 0 || state.first_use_loads != 0) {
		ManifestLog("Pipeline manifest: {} startup jobs missed the driver cache and compiled after the loads, at most {} "
		            "at a time; {} startup pipelines a draw or dispatch needed first came from the driver cache at once",
		            state.deferred_compiles, state.compile_queue.BackgroundLimit(), state.first_use_loads);
	}
	m_store.CheckpointIndex();
	state.save_urgent = true;
	state.save_available.notify_all();
	if (!state.reg_jobs.empty() && state.reg_running == 0) {
		state.available.notify_one();
	}
#if defined(ANYPS5_KYTY)
	if (state.warm_manifest.Active()) {
		const bool saved = state.warm_manifest.Save();
		const auto ws    = state.warm_manifest.Stats();
		if (state.warm_manifest.Mode() == WarmManifestMode::Verify) {
			ManifestLog("Pipeline warm manifest: verified {} entries (mode=verify, {} failed, {} recorded{})",
			            ws.trial_passed, ws.trial_failed, ws.recorded, saved ? ", saved" : "");
		} else {
			ManifestLog(
			    "Pipeline warm manifest: skipped {} on-disk jobs (trial verified {}/{}, {} failed, {} recorded{})",
			    ws.skipped, ws.trial_passed, ws.trial_selected, ws.trial_failed, ws.recorded,
			    saved ? ", saved" : "");
		}
	}
#endif
	state.failed_plans.clear();
}

bool PipelineCache::WaitForStartupManifest(std::chrono::milliseconds timeout, uint32_t& done,
                                           uint32_t& total, bool& memory_paused, std::string* strict_failure) {
	if (!m_manifest_warm) {
		if (strict_failure == nullptr) return true;
		*strict_failure = "startup pipeline manifest is disabled or unavailable";
		return false;
	}
	auto& state = *m_manifest;
	std::unique_lock lock(state.mutex);
	const auto wait = std::chrono::seconds(Config::StartupWaitSeconds());
	if (strict_failure != nullptr && wait.count() == 0) {
		*strict_failure = "KYTY_STARTUP_REQUIRE_READY=1 requires a nonzero KYTY_STARTUP_WAIT_SECONDS";
		return false;
	}
	if (!state.guest_released && state.startup && wait.count() != 0) {
		const auto now = std::chrono::steady_clock::now();
		if (!state.startup_wait) state.startup_wait.emplace(now, wait);
		state.startup_finished.wait_until(lock, std::min(now + timeout, state.startup_wait->Deadline()),
		                                  [&] { return !state.startup; });
		if (state.startup) {
			const auto reason = state.startup_wait->ReleaseReason(std::chrono::steady_clock::now());
			if (!reason.empty()) {
				if (strict_failure != nullptr) {
					*strict_failure = fmt::format("startup pipeline preparation {}", reason);
					return false;
				}
#if defined(ANYPS5_KYTY)
				m_graphics.BeginGuestPipelines();
#endif
				state.ReleaseGuest(reason);
			}
		}
	}
	if (!state.startup && strict_failure != nullptr &&
	    (state.startup_result != "ready" || state.startup_total == 0 || state.startup_done != state.startup_total)) {
		*strict_failure = fmt::format("startup pipeline preparation ended with result {} and {}/{} jobs ready",
		                              state.startup_result, state.startup_done, state.startup_total);
		return false;
	}
	if (!state.startup || wait.count() == 0) {
#if defined(ANYPS5_KYTY)
		m_graphics.BeginGuestPipelines();
#endif
		state.ReleaseGuest(state.startup ? "background" : state.startup_result);
	}
	done          = state.startup_done;
	total         = state.startup_total;
	memory_paused = state.memory_blocked;
	return state.guest_released;
}

void PipelineCache::ManifestWorker(const std::stop_token& stop, bool allow_large, bool prefer_translation) {
	KYTY_PROFILER_THREAD("Thread_PipelineManifest");
	Common::Thread::LowerCurrentPriority();
	t_manifest_worker = true;
	auto& state = *m_manifest;
	const bool prefer_large = allow_large && ManifestWorkerCount() > m_large_manifest_workers;
	bool       background   = false;
	for (;;) {
		std::shared_ptr<const std::vector<uint32_t>> code;
		std::shared_ptr<const std::vector<uint32_t>> back_code;
		uint32_t                                     index    = 0;
		bool                                         pipeline = false;
		std::optional<AsyncPipelineJob> restore;
		std::optional<ManifestState::ComputeJob> compute;
		std::optional<ManifestState::DeferredCompile> deferred;
		std::optional<ManifestState::RegistrationJob> reg_job;
		std::optional<ManifestState::ScopedLookup>    lookup_guard;
		bool                                     lower = false;
#if defined(ANYPS5_KYTY)
		SetPipelineWorkSource(PipelineWorkSource::Startup);
#endif
		{
			std::unique_lock lock(state.mutex);
			auto module_job = state.module_jobs.end();
			auto pipeline_job = state.pipeline_jobs.end();
			auto restore_job = m_restore_jobs.end();
			std::optional<size_t> compile_job;
			const auto small_stages = [](const auto& stages) {
				return std::ranges::all_of(stages, [](const ShaderModule* stage) {
					return stage == nullptr || stage->spirv_words <= LargeSpirvWords;
				});
			};
			bool       translate = false;
			bool       playing   = false;
			const auto offline_lpt = [&] { return !state.admission.Playing(); };
			const auto large    = [&] { return allow_large || (state.startup && offline_lpt()); };
			const auto any_size = [&] { return large() || state.admission.Playing(); };
			const auto eligible = [&](auto& jobs, auto small) {
				return any_size() ? jobs.begin() : std::ranges::find_if(jobs, small);
			};
			bool                                                 take_reg = false;
			std::optional<std::chrono::steady_clock::time_point> reg_cooldown;
			const auto has_work = [&] {
				if (state.admission_closed) return true;
				translate    = false;
				take_reg     = false;
				module_job   = state.module_jobs.end();
				pipeline_job = state.pipeline_jobs.end();
				restore_job  = m_restore_jobs.end();
				compile_job  = state.NextWantedCompile();
				if (compile_job) return true;
				playing = state.admission.Playing();
				if (prefer_translation || (playing && state.driver_waiting != 0)) {
					module_job = NextManifestModule(state.module_jobs, state.module_rank, state.module_words, large(),
					                                prefer_large && !playing, offline_lpt());
					translate  = module_job != state.module_jobs.end();
					if (translate) return true;
				}
				if (!playing && any_size() && !state.large_compute.empty()) return true;
				const auto restore_eligible = [&](bool library) {
					return std::ranges::find_if(m_restore_jobs, [&](const AsyncPipelineJob& job) {
						return job.library == library &&
						       (any_size() || (job.compute ? job.module->spirv_words <= LargeSpirvWords
						                                   : small_stages(job.stages)));
					});
				};
				restore_job = restore_eligible(false);
				if (restore_job != m_restore_jobs.end()) return true;
				pipeline_job = eligible(state.pipeline_jobs, [&](auto job) {
					return small_stages(state.PipelineStages(state.warm_pipelines[job]));
				});
				if (pipeline_job != state.pipeline_jobs.end()) return true;
				restore_job = restore_eligible(true);
				if (restore_job != m_restore_jobs.end()) return true;
				module_job = NextManifestModule(state.module_jobs, state.module_rank, state.module_words, large(),
				                                prefer_large && !playing, offline_lpt());
				if (module_job != state.module_jobs.end()) return true;
				if (playing && any_size() && !state.large_compute.empty()) return true;
				compile_job = state.NextBackgroundCompile();
				if (compile_job.has_value()) return true;
				if (!state.startup && !state.scanning.load(std::memory_order_acquire) && !state.reg_jobs.empty() &&
				    state.reg_running == 0 && state.running == 0 && state.compile_queue.Empty()) {
					if (state.reg_compiled >= ManifestState::MaxRegistrationCompiled) {
						state.reg_skipped_budget += static_cast<uint32_t>(state.reg_jobs.size());
						state.reg_jobs.clear();
						state.reg_done.notify_all();
						return false;
					}
					const auto now = std::chrono::steady_clock::now();
					if (!state.ForegroundBusyLocked(now)) {
						reg_cooldown.reset();
						take_reg = true;
						return true;
					}
					if (state.admission.ForegroundWaiting() == 0 && state.admission.ForegroundRunning() == 0 &&
					    state.admission.PromotedWaiting() == 0 && !state.HasPendingLookups() &&
					    state.ForegroundRecentlyActive(now)) {
						reg_cooldown = state.last_foreground_activity + ManifestState::RegistrationForegroundCooldown;
					} else {
						reg_cooldown.reset();
					}
				} else {
					reg_cooldown.reset();
				}
				return false;
			};
			bool woke = false;
			for (;;) {
				reg_cooldown.reset();
				if (has_work()) {
					woke = true;
					break;
				}
				if (reg_cooldown) {
					if (state.available.wait_until(lock, stop, *reg_cooldown, has_work)) {
						woke = true;
						break;
					}
					if (stop.stop_requested()) break;
					continue;
				}
				woke = state.available.wait(lock, stop, has_work);
				break;
			}
			if (!woke || stop.stop_requested() || state.admission_closed) {
				if (stop.stop_requested()) return;
				compile_job = state.compile_queue.Front();
				if (!compile_job) return;
			}
			if (compile_job) {
				deferred = state.compile_queue.Take(*compile_job);
			} else if (translate) {
				index = *module_job;
				state.module_jobs.erase(module_job);
				state.TakeModuleCode(index, code, back_code);
			} else if (!playing && any_size() && !state.large_compute.empty()) {
				if (!state.admission.Playing() && state.large_compute.size() > 1) {
					auto best = state.large_compute.begin();
					auto best_rank = UseRank(best->module->info.shader_hash);
					for (auto it = std::next(best); it != state.large_compute.end(); ++it) {
						const auto rank = UseRank(it->module->info.shader_hash);
						if (rank < best_rank ||
						    (rank == best_rank && it->module->spirv_words > best->module->spirv_words)) {
							best = it;
							best_rank = rank;
						}
					}
					compute = *best;
					state.large_compute.erase(best);
				} else {
					compute = state.large_compute.front();
					state.large_compute.pop_front();
				}
			} else if (restore_job != m_restore_jobs.end()) {
				restore = *restore_job;
				m_restore_jobs.erase(restore_job);
			} else if (pipeline_job != state.pipeline_jobs.end() || module_job != state.module_jobs.end()) {
				pipeline = pipeline_job != state.pipeline_jobs.end() &&
				           (module_job == state.module_jobs.end() ||
				            state.PipelineRank(*pipeline_job) <= state.module_rank[*module_job]);
				auto& jobs = pipeline ? state.pipeline_jobs : state.module_jobs;
				const auto selected = pipeline ? pipeline_job : module_job;
				index = *selected;
				jobs.erase(selected);
				if (!pipeline) state.TakeModuleCode(index, code, back_code);
			} else if (playing && any_size() && !state.large_compute.empty()) {
				auto best      = state.large_compute.begin();
				auto best_rank = UseRank(best->module->info.shader_hash);
				for (auto it = std::next(best); it != state.large_compute.end(); ++it) {
					const auto rank = UseRank(it->module->info.shader_hash);
					if (rank < best_rank ||
					    (rank == best_rank && it->module->spirv_words < best->module->spirv_words)) {
						best      = it;
						best_rank = rank;
					}
				}
				compute = *best;
				state.large_compute.erase(best);
			} else if (take_reg && !state.reg_jobs.empty()) {
				const auto smallest = std::min_element(
				    state.reg_jobs.begin(), state.reg_jobs.end(),
				    [](const auto& a, const auto& b) { return a.code.size() < b.code.size(); });
				reg_job = std::move(*smallest);
				state.reg_jobs.erase(smallest);
			} else {
				continue;
			}
			if (reg_job) {
				state.reg_running++;
			} else {
				state.running++;
			}
			if (!deferred && !reg_job && state.defer_before_lookups && (compute || restore || pipeline)) {
				lookup_guard.emplace(state, true);
			}
			lower = !background && state.admission.Playing();
		}
#if defined(ANYPS5_KYTY)
		if (lower) {
			PlaceBackgroundCompileThread(true);
			background = true;
		}
#else
		background = background || lower;
#endif
		t_manifest_deferred  = false;
		t_manifest_compiling = deferred.has_value();
		ManifestWorkResult work_result {};
		{
			struct WorkResultGuard {
				ManifestWorkResult* prev;
				~WorkResultGuard() { t_manifest_work_result = prev; }
			} work_guard {std::exchange(t_manifest_work_result, reg_job ? nullptr : &work_result)};
			if (reg_job) {
				RunRegistrationPrecompile(reg_job->hash, reg_job->code, reg_job->registration, stop);
			} else if (deferred) {
				deferred->run(stop);
			} else if (compute) {
				CreateManifestComputePipeline(*compute->module, compute->from_assets, stop, false, false,
				                              compute->defer_unbinaried);
			} else if (restore) {
				if (restore->compute) {
					CreateManifestComputePipeline(*restore->module, false, stop, false, false, restore->from_store);
#if defined(ANYPS5_KYTY)
				} else if (restore->library) {
					CreateManifestStageLibrary(*restore, stop);
#endif
				} else {
					CreateManifestGraphicsPipeline(restore->key, restore->stages, false, true, stop);
				}
			} else if (pipeline) {
				CreateManifestPipeline(index, stop);
			} else {
				BuildManifestModule(index, *code,
				                    back_code ? std::span<const uint32_t>(*back_code)
				                              : std::span<const uint32_t> {}, stop);
			}
		}
		lookup_guard.reset();
		{
			std::scoped_lock lock(state.mutex);
			if (reg_job) {
				state.reg_running--;
				if (!state.reg_jobs.empty() && state.reg_running == 0 && state.running == 0) {
					state.available.notify_one();
				}
				if (state.reg_jobs.empty() && state.reg_running == 0 && state.compile_queue.Empty() && state.running == 0) {
					state.reg_done.notify_all();
				}
			} else {
				state.running--;
				if (work_result.deferred_unwinding && state.deferred_unwinding != 0) {
					state.deferred_unwinding--;
				}
				if (work_result.stage_library_done) {
					state.stage_libraries_done++;
				}
				state.pipelines += work_result.graphics_created;
				state.pipelines_known += work_result.graphics_known;
				state.pipelines_failed += work_result.graphics_failed;
				state.pre_rasterization_requests += work_result.pre_rasterization_requests;
				state.graphics_resolved_other += work_result.graphics_other;
				state.compute += work_result.compute_created;
				state.compute_cached += work_result.compute_cached;
				state.compute_failed += work_result.compute_failed;
				state.checkpoint_compute_skipped += work_result.compute_skipped;
				state.compute_resolved_other += work_result.compute_other;
				state.pipeline_ns += work_result.pipeline_ns;
				const bool left = std::exchange(t_manifest_deferred, false);
				if (deferred) state.compile_queue.Done();
				if (state.startup && (deferred ? deferred->counted : !left)) {
					++state.startup_done;
					if (state.startup_wait) state.startup_wait->last_progress = std::chrono::steady_clock::now();
				}
				if (deferred) state.available.notify_all();
				if (state.running == 0 && !state.reg_jobs.empty() && state.reg_running == 0) {
					state.available.notify_one();
				}
				if (state.reg_jobs.empty() && state.reg_running == 0 && state.compile_queue.Empty() && state.running == 0) {
					state.reg_done.notify_all();
				}
				FinishStartupIfIdle();
				if (!state.BulkWarmupActive() && state.running == 0 && state.dirty && state.save_deferred) {
					state.save_deferred = false;
					state.save_urgent   = true;
					state.save_available.notify_all();
				}
			}
		}
		if (!reg_job) {
			ManifestProgress(false);
		}
	}
}

void PipelineCache::BuildManifestModule(uint32_t index, std::span<const uint32_t> code,
                                        std::span<const uint32_t> back_code, const std::stop_token& stop, bool guest_traversal) {
	auto&       state  = *m_manifest;
	const auto& record = [&]() -> const ManifestModule& {
		std::scoped_lock lock(state.mutex);
		return state.warm_modules[index];
	}();
	const auto start = std::chrono::steady_clock::now();
	auto        input  = record.input;
	const std::vector<uint32_t>      user_data(record.user_data_count);
	ShaderRecompiler::CompileOptions options;
	const bool native = RayTracing::NativeTraversals() && !guest_traversal;
	auto* compute = std::get_if<ShaderComputeInputInfo>(&input);
	const auto key = ManifestProgramKey(record, guest_traversal, compute);
	std::visit([&](const auto& info) { options = StageCompileOptions(info, m_graphics.subgroup_size); }, input);
	SetShaderCompileOptions(options, key.hash, user_data, back_code, native,
	                        {.generic_graphics = record.generic_graphics,
	                         .runtime_buffers  = record.runtime_buffers,
	                         .runtime_samplers = record.runtime_samplers});
	std::vector<uint32_t> spirv;
	std::vector<uint32_t> plain_spirv;
	std::string           refusal;
	bool                  generic_refusal = false;
	bool                  adapted_recipe  = false;
	const bool            sampler_form    = record.generic_graphics && record.runtime_samplers;

	const auto build_compute = [&](const ShaderModule* module) {
		if (!m_compile_compute_pipelines || module == nullptr || module->info.stage != ShaderType::Compute) return;
		if (module->spirv_words <= LargeSpirvWords) {
			{
				std::scoped_lock lock(state.mutex);
				++state.large_compute_enqueued;
			}
			CreateManifestComputePipeline(*module, record.from_assets, stop, false, false, record.from_compute_manifest);
			return;
		}
		std::scoped_lock lock(state.mutex);
		state.large_compute.push_back({module, record.from_assets, record.from_compute_manifest});
		++state.large_compute_enqueued;
		if (state.startup) ++state.startup_total;
		state.available.notify_all();
	};
	const auto finish = [&](const ShaderModule* module, bool built) {
		if (guest_traversal) {
			if (module == nullptr) {
				std::scoped_lock lock(state.mutex);
				++state.compute_failed;
				ManifestLog("[kyty-startup] unresolved_compute shader={:016x} variant={:016x} reason=traversal_translation_failed",
				            record.ProgramHash(), ManifestModuleIdentity(record, StaticKey(record)));
			}
			build_compute(module);
			return;
		}
		const auto elapsed =
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                              std::chrono::steady_clock::now() - start)
		                              .count());
		std::optional<ManifestModule> recorded;
		uint64_t identity = 0;
		if (!state.record_path.empty() && module != nullptr && !record.from_compute_manifest) {
			recorded = record;
			if (record.stage == ShaderType::Compute) recorded->specialization = module->specialization;
			identity = ManifestModuleIdentity(*recorded, StaticKey(*recorded));
		}
		{
			std::scoped_lock lock(state.mutex);
			state.modules[index] = module;
			if (module == nullptr && (generic_refusal || sampler_form)) {
				state.module_refused[index] = 1;
				state.module_failure[index] = refusal.empty() ? "unknown" : refusal;
				state.generic_refused++;
				if (!sampler_form) state.refused_generics.insert_or_assign(record.ProgramHash(), refusal);
			} else if (module == nullptr) {
				state.module_failed[index] = 1;
				state.module_failure[index] = refusal.empty() ? "unknown" : refusal;
				state.failed++;
				(record.generic_graphics ? state.refused_generics : state.refused_recipes)
				    .insert_or_assign(record.ProgramHash(), state.module_failure[index]);
				if (record.stage == ShaderType::Compute && !record.generic_graphics &&
				    refusal == "specialization_does_not_fit") {
					state.stale_module_identities.insert(ManifestModuleIdentity(record, StaticKey(record)));
					state.dirty = true;
				}
			} else {
				(built ? state.built : state.found)++;
				state.build_ns += built ? elapsed : 0u;
				if (built) {
					if (module->spirv_words <= LargeSpirvWords) {
						state.small_built++;
						state.last_small = std::chrono::steady_clock::now();
					}
					state.module_time.Add(static_cast<double>(elapsed) / 1e9);
				}
				if (!state.record_path.empty() && identity != 0 && adapted_recipe &&
				    record.stage == ShaderType::Compute && !record.generic_graphics) {
					const auto stale_id = ManifestModuleIdentity(record, StaticKey(record));
					if (stale_id != identity) {
						state.stale_module_identities.insert(stale_id);
						state.dirty = true;
					}
				}
				if (recorded) {
					const auto [found, inserted] = state.module_index.try_emplace(
					    identity, static_cast<uint32_t>(state.recorded.modules.size()));
					if (inserted) {
						state.recorded.modules.push_back(std::move(*recorded));
						state.dirty = true;
						if (elapsed >= 250'000'000ull) {
							if (state.BulkWarmupActive()) {
								state.save_deferred = true;
							} else {
								state.save_urgent = true;
								state.save_available.notify_all();
							}
						}
					}
					state.module_records[module->id] = {found->second, false};
					if (module->plain != nullptr) {
						state.module_records[module->plain->id] = {found->second, true};
					}
					state.module_generation.fetch_add(1, std::memory_order_release);
				}
			}
			const auto stage = module != nullptr                     ? ManifestStage::Built
			                   : generic_refusal || sampler_form ? ManifestStage::Refused
			                                                     : ManifestStage::Failed;
			for (const auto pipeline: state.module_pipelines[index]) {
				const auto change = SettleManifestStage(state.missing_modules[pipeline], stage);
				state.pipelines_skipped += change.skipped;
				if (state.startup) state.startup_done += change.skipped;
				if (change.queue) state.QueuePipeline(pipeline);
			}
			if (stage != ManifestStage::Built) {
				for (const auto pipeline: std::vector<uint32_t>(state.module_pipelines[index])) state.ResolveIfSettled(pipeline);
			}
			state.DecideGeneric(index);
		}
		state.available.notify_all();
#if defined(ANYPS5_KYTY)
		if (module != nullptr && record.generic_graphics && record.stage == ShaderType::Pixel && !record.runtime_samplers &&
		    record.back_hash == 0 && module->plan != nullptr && ShaderRecompiler::IR::HasIndirectSamplers(*module->plan))
			QueueGenericSamplerForm(record, code);
#endif
		build_compute(module);
		if (ManifestBuildsGuestTraversal(native, record.stage == ShaderType::Compute, module != nullptr,
		                                 module != nullptr && module->info.info.ray_query, Config::RayTracingCheckPeriod()) &&
		    (module != nullptr || ManifestGuestTraversalWorthRetrying(refusal))) {
			BuildManifestModule(index, code, back_code, stop, true);
		}
	};
	auto                specialization = record.specialization;
	const ShaderModule* compiled       = nullptr;
	LockPrograms();
	compiled = FindCompiledModule(key, specialization, record.push_data_cursor, record.generic_graphics,
	                              record.function_code);
	UnlockPrograms();
	if (compiled != nullptr) {
		finish(compiled, false);
		return;
	}
	const bool shareable      = record.stage == ShaderType::Compute && !record.generic_graphics;
	const bool runtime_stride = RuntimeStride(record.stage, key.hash);
	const auto normalize = [&](const ShaderRecompiler::IR::ResourcePlan& known, ShaderRecompiler::IR::ResourceSpecialization& shape,
	                           ShaderRecompiler::IR::ResourceSpecialization& addressed) {
		NormalizeManifestSpecialization(record, known, runtime_stride, shape, &addressed);
	};
	bool claimed_translation = false;
	bool claimed_shape       = false;
	const auto claim_shape = [&](const ShaderRecompiler::IR::ResourceSpecialization& shape) {
		const auto same = std::ranges::find_if(state.translating_shapes, [&](const auto& pending) {
			return pending.key == key && pending.push_data_cursor == record.push_data_cursor &&
			       pending.function_code == record.function_code && pending.specialization == shape;
		});
		if (same != state.translating_shapes.end()) return false;
		state.translating_shapes.push_back({.owner = index, .guest_traversal = guest_traversal, .key = key,
		                                    .push_data_cursor = record.push_data_cursor,
		                                    .function_code = record.function_code, .specialization = shape});
		claimed_shape = true;
		return true;
	};
	const auto release_claims = [&] {
		if (!claimed_translation && !claimed_shape) return;
		{
			std::scoped_lock lock(state.mutex);
			if (claimed_translation) {
				state.translating_programs.erase(key);
				state.translated_plans.erase(key);
			}
			if (claimed_shape) {
				std::erase_if(state.translating_shapes, [&](const auto& shape) {
					return shape.owner == index && shape.guest_traversal == guest_traversal;
				});
			}
		}
		claimed_translation = claimed_shape = false;
		state.available.notify_all();
	};
	struct ClaimGuard {
		const decltype(release_claims)& release;
		~ClaimGuard() { release(); }
	} claim_guard {release_claims};
	while (shareable) {
		std::optional<ShaderRecompiler::IR::ResourceSpecialization> shape;
		bool                                                        mismatched = false;
		LockPrograms();
		if (const auto entry = m_program_cache.find(key);
		    entry != m_program_cache.end() && entry->second.resource_plan != nullptr) {
			if (ShaderRecompiler::IR::ResourceSpecializationFits(entry->second.resource_plan->info, specialization)) {
				ShaderRecompiler::IR::ResourceSpecialization addressed;
				shape = specialization;
				normalize(*entry->second.resource_plan, *shape, addressed);
				compiled = FindCompiledModule(key, addressed, record.push_data_cursor, false, record.function_code);
				if (compiled == nullptr)
					compiled = FindCompiledModule(key, *shape, record.push_data_cursor, false, record.function_code);
			} else if (record.function_code.empty() && entry->second.call_source == nullptr) {
				auto adapted = specialization;
				if (AdaptComputeSpecialization(*entry->second.resource_plan, adapted)) {
					ShaderRecompiler::IR::ResourceSpecialization addressed;
					shape = std::move(adapted);
					normalize(*entry->second.resource_plan, *shape, addressed);
					compiled = FindCompiledModule(key, addressed, record.push_data_cursor, false, record.function_code);
					if (compiled == nullptr)
						compiled = FindCompiledModule(key, *shape, record.push_data_cursor, false, record.function_code);
				} else {
					mismatched = true;
				}
			}
		}
		UnlockPrograms();
		if (mismatched) {
			refusal = "specialization_does_not_fit";
			finish(nullptr, false);
			return;
		}
		if (compiled != nullptr) {
			finish(compiled, false);
			return;
		}
		std::unique_lock lock(state.mutex);
		if (!shape && record.function_code.empty()) {
			if (const auto failed_it = state.failed_plans.find(key);
			    failed_it != state.failed_plans.end() &&
			    !ShaderRecompiler::IR::ResourceSpecializationFits(failed_it->second->info, specialization)) {
				auto probe = specialization;
				if (!AdaptComputeSpecialization(*failed_it->second, probe)) {
					lock.unlock();
					refusal = "specialization_does_not_fit";
					finish(nullptr, false);
					return;
				}
			}
		}
		if (!shape) {
			if (const auto found = state.translated_plans.find(key);
			    found != state.translated_plans.end() &&
			    ShaderRecompiler::IR::ResourceSpecializationFits(found->second->info, specialization)) {
				ShaderRecompiler::IR::ResourceSpecialization addressed;
				shape = specialization;
				normalize(*found->second, *shape, addressed);
			}
		}
		if (shape ? claim_shape(*shape) : state.translating_programs.insert(key).second) {
			claimed_translation = !shape;
			break;
		}
		state.available.wait_for(lock, std::chrono::milliseconds(50));
		if (stop.stop_requested()) return;
	}
	auto admitted = state.Admit(stop, code.size(), false);
	if (!admitted) return;
	std::shared_ptr<ShaderRecompiler::IR::ResourcePlan> plan;
	std::optional<ShaderModule>                       module;
	std::unique_ptr<ShaderRecompiler::ShaderSource>   call_source;
	bool linked_cache_hit = false;
	const auto what = fmt::format("module {:016x}", record.code_hash);
	const bool ran = RunDroppable(state.dropped, record.from_assets, record.code_hash, 0, what, [&] {
		auto source = PrepareManifestShader(record, code, options, refusal);
		if (!source) return;
#if defined(ANYPS5_KYTY)
		const auto linked_cache = source->linked ? MakeLinkedComputeCacheKey(m_graphics, record, key, options, code, runtime_stride)
		                                         : LinkedComputeCacheKey {};
		if (auto stored = ReadLinkedComputeCache(linked_cache, record, key, options)) {
			const std::array<const ShaderModule*, 1> stages {&stored->module};
			if (SampledDescriptorBudgetFits(stages)) {
				stored->module.module = CompileStageSPV(stored->spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
				if (stored->module.module != nullptr) {
					specialization = stored->module.specialization;
					plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(stored->plan));
					module = std::move(stored->module);
					call_source = std::make_unique<ShaderRecompiler::ShaderSource>(std::move(*source));
					linked_cache_hit = true;
					ManifestLog("[kyty-linked-startup] hit shader={:016x} module={:016x}", key.hash, module->id);
					return;
				}
			}
		}
#endif
		auto translated = ShaderRecompiler::TranslateProgram(source->linked ? source->linked->decoded : source->decoded,
		                                                     options);
		plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(ShaderRecompiler::IR::ExtractResourcePlan(translated.program));
		if (!ResolveManifestSpecialization(record, translated.program, *plan, specialization, refusal,
		                                   &adapted_recipe)) {
			generic_refusal = record.generic_graphics;
			if (shareable && !source->linked && record.function_code.empty() &&
			    refusal == "specialization_does_not_fit") {
				std::scoped_lock lock(state.mutex);
				state.failed_plans.try_emplace(key, plan);
			}
			return;
		}
		if (adapted_recipe) {
			ManifestLog("[kyty-startup] adapted_compute_specialization shader={:016x} variant={:016x}",
			            record.ProgramHash(), ManifestModuleIdentity(record, StaticKey(record)));
		}
		const auto& recorded = record.specialization;
		ShaderRecompiler::IR::ResourceSpecialization addressed;
		FinishManifestSpecialization(record, *plan, runtime_stride, specialization, &addressed);
		for (const auto* shape: {&addressed, &specialization}) {
			if (*shape == recorded || (shape == &specialization && specialization == addressed)) continue;
			LockPrograms();
			compiled = FindCompiledModule(key, *shape, record.push_data_cursor, record.generic_graphics,
			                              record.function_code);
			UnlockPrograms();
			if (compiled != nullptr) {
				return;
			}
		}
		if (claimed_translation) {
			std::scoped_lock lock(state.mutex);
			state.translated_plans.emplace(key, plan);
			if (!claimed_shape) claim_shape(specialization);
		}
		std::string build_refusal;
		module          = BuildModule(key, options, std::move(translated), specialization, record.function_code,
		                              record.push_data_cursor, spirv, plain_spirv, &build_refusal);
		if (!module) refusal = build_refusal.empty() ? "build_refused" : fmt::format("build_{}", build_refusal);
#if defined(ANYPS5_KYTY)
		if (module && !linked_cache.path.empty()) {
			const bool saved = WriteLinkedComputeCache(linked_cache, *plan, *module, spirv);
			ManifestLog("[kyty-linked-startup] {} shader={:016x} module={:016x}",
			            saved ? "saved" : "save_refused", key.hash, module->id);
		}
#endif
		if (module && source->linked) call_source = std::make_unique<ShaderRecompiler::ShaderSource>(std::move(*source));
	});
	admitted.Reset();
	if (!ran) refusal = "dropped_after_fatal_error";
	if (compiled != nullptr || !module) release_claims();
	if (compiled != nullptr) {
		finish(compiled, false);
		return;
	}
	if (!module) {
		finish(nullptr, false);
		return;
	}
	if (m_spill != nullptr) {
		SpillShaderModules(m_graphics.device, *m_spill, SplitDescriptorSets(m_graphics), *module, spirv, plain_spirv);
	}
	bool added = false;
	if (claimed_translation) {
		std::scoped_lock lock(state.mutex);
		state.translated_plans.erase(key);
	}
	{
		LockPrograms();
		const bool linked = call_source != nullptr;
		auto       entry  = m_program_cache.find(key);
		const bool created = entry == m_program_cache.end();
		if (created) {
			entry = m_program_cache.try_emplace(key, Program {.call_source = std::move(call_source)}).first;
			entry->second.UseLinkedPlan(std::move(*plan));
		}
		auto& program = entry->second;
		compiled      = FindCompiledModule(key, specialization, record.push_data_cursor, record.generic_graphics,
		                                   record.function_code);
		const bool same_kind = linked ? program.call_source != nullptr && !program.call_source->expand_calls
		                              : program.call_source == nullptr;
		if (!created && linked && same_kind)
			program.KeepLinkedPlan(record.function_code,
			                       std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(*plan)));
		if (compiled != nullptr || program.skip_dispatch || !same_kind) {
			DestroyModule(*module);
			if (compiled == nullptr) refusal = same_kind ? "program_skipped" : "program_links_differently";
		} else {
			auto& added_module = program.modules.emplace_back(std::move(*module));
			added_module.plan  = program.resource_plan.get();
			added_module.held_plan = program.resource_plan;
			compiled           = &added_module;
			if (!linked) StoreModule(key, program, *compiled, spirv, plain_spirv);
			added = true;
		}
		UnlockPrograms();
	}
	release_claims();
	finish(compiled, added && !linked_cache_hit);
#if defined(ANYPS5_KYTY)
	if (added && compiled != nullptr) QueueStageLibrary(*compiled, false);
#endif
}

#if defined(ANYPS5_KYTY)
void PipelineCache::QueueGenericSamplerForm(const ManifestModule& form, std::span<const uint32_t> words) {
	auto sister             = form;
	sister.runtime_samplers = true;
	sister.from_assets      = false;
	auto&            state  = *m_manifest;
	std::scoped_lock lock(state.mutex);
	if (state.adding_records != 0) {
		state.deferred_sampler_forms.emplace_back(std::move(sister), std::vector<uint32_t>(words.begin(), words.end()));
		return;
	}
	AddGenericSamplerForm(std::move(sister), words);
	state.available.notify_all();
}

void PipelineCache::AddDeferredSamplerForms() {
	auto& state = *m_manifest;
	if (--state.adding_records != 0) return;
	for (auto& [sister, words]: std::exchange(state.deferred_sampler_forms, {})) AddGenericSamplerForm(std::move(sister), words);
}

void PipelineCache::AddGenericSamplerForm(ManifestModule sister, std::span<const uint32_t> words) {
	auto&      state                 = *m_manifest;
	const auto [found, inserted] = state.warm_index.try_emplace(ManifestModuleIdentity(sister, StaticKey(sister)),
	                                                            static_cast<uint32_t>(state.warm_modules.size()));
	if (!inserted) return;
	const auto index = found->second;
	state.warm_modules.push_back(std::move(sister));
	const auto& module = state.warm_modules.back();
	state.missing_code.push_back(0);
	state.module_rank.push_back(UseRank(module.ProgramHash()));
	state.module_words.push_back(0);
	state.modules.push_back(nullptr);
	state.module_failed.push_back(0);
	state.module_failure.emplace_back();
	state.module_refused.push_back(0);
	state.module_pipelines.emplace_back();
	state.module_generic.push_back(ManifestNoStage);
	state.module_hold.push_back(ManifestState::Hold::None);
	state.held_open.push_back(0);
	state.held_wanted.push_back(0);
	state.generic_pipelines.emplace_back();
	state.generic_exacts.emplace_back();
	auto& code = state.code[module.code_hash];
	code.readers++;
	if (code.words == nullptr) code.words = std::make_shared<const std::vector<uint32_t>>(words.begin(), words.end());
	state.QueueModule(index);
	if (state.startup) ++state.startup_total;
}
#endif

#if defined(ANYPS5_KYTY)
namespace {

constexpr uint64_t NativeStageLibrary = 0x9e3779b97f4a7c15ull;

}

void PipelineCache::ChooseStageLibraryKeys() {
	auto&                            state = *m_manifest;
	std::vector<GraphicsPipelineKey> recorded;
	for (const auto& pipeline: state.warm_pipelines) {
		if (pipeline.key.static_params.patch_control_points == 0 && pipeline.stages[1] == ManifestNoStage &&
		    !pipeline.pre_rasterization_library) {
			recorded.push_back(pipeline.key);
		}
	}
	for (const auto& job: m_restore_jobs) {
		if (job.compute || job.library || job.stages[1] != nullptr || job.key.static_params.patch_control_points != 0) {
			continue;
		}
		recorded.push_back(job.key);
	}
	auto states           = ChooseStageLibraryStates(recorded);
	m_stage_raster_keys   = std::move(states.pre_rasterization);
	m_stage_fragment_keys = std::move(states.fragment);
}

void PipelineCache::QueueStageLibrary(const ShaderModule& module, bool native, bool from_store) {
	if (m_libraries == nullptr || (!native && !module.info.bindings.generic_graphics)) return;
	const auto stage = module.info.stage;
	const bool pixel = stage == ShaderType::Pixel;
	if (!pixel && stage != ShaderType::Vertex && !(stage == ShaderType::Mesh && m_graphics.mesh_shader_enabled)) return;
	const auto& keys = pixel ? m_stage_fragment_keys : m_stage_raster_keys;
	const auto  slot = pixel ? 3u : 0u;
	auto&       state  = *m_manifest;
	bool        queued = false;
	for (const auto* used: {&module, pixel ? module.plain.get() : nullptr}) {
		if (used == nullptr) continue;
		const std::array<const ShaderModule*, 1> budget {used};
		if (!SampledDescriptorBudgetFits(budget)) continue;
		std::scoped_lock lock(state.mutex);
		if (!m_stage_library_queued.insert(used->id ^ (native ? NativeStageLibrary : 0u)).second) continue;
		for (const auto& key: keys) {
			AsyncPipelineJob job {.native = native, .key = key, .library = true, .from_store = from_store};
			job.stages[slot]        = used;
			job.key.stage_ids[slot] = used->id;
			m_restore_jobs.push_back(job);
			state.restored_stage_libraries++;
			if (state.startup) state.startup_total++;
			queued = true;
		}
	}
	if (queued) state.available.notify_all();
}

void PipelineCache::QueueStoredStageLibraries(const std::unordered_set<uint64_t>* allowed_graphics_modules) {
	if (m_libraries == nullptr) return;
	std::vector<std::pair<const ShaderModule*, bool>> modules;
	LockPrograms();
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			if (module.info.bindings.generic_graphics &&
			    (allowed_graphics_modules == nullptr || allowed_graphics_modules->contains(module.info.shader_hash))) {
				modules.emplace_back(&module, false);
			}
		}
	}
	for (const auto& variants: m_table_programs | std::views::values) {
		for (const auto& variant: variants) {
			if (variant.module &&
			    (allowed_graphics_modules == nullptr ||
			     allowed_graphics_modules->contains(variant.module->info.shader_hash))) {
				modules.emplace_back(&*variant.module, true);
			}
		}
	}
	const bool tables = !m_table_programs.empty();
	UnlockPrograms();
	if (allowed_graphics_modules == nullptr || !allowed_graphics_modules->empty()) {
		auto&            state = *m_manifest;
		std::scoped_lock lock(state.mutex);
		for (const bool native: {false, true}) {
			if ((native && !tables) || !m_stage_library_queued.insert(native ? NativeStageLibrary : 0u).second) continue;
			for (const auto& key: m_stage_fragment_keys) {
				m_restore_jobs.push_back({.native = native, .key = key, .library = true, .from_store = true});
				state.restored_stage_libraries++;
				if (state.startup) state.startup_total++;
			}
		}
	}
	std::ranges::stable_sort(modules, std::ranges::less {},
	                         [&](const auto& entry) { return UseRank(entry.first->info.shader_hash); });
	for (const auto& [module, native]: modules) QueueStageLibrary(*module, native, true);
	m_manifest->available.notify_all();
}

void PipelineCache::CreateManifestStageLibrary(const AsyncPipelineJob& job, const std::stop_token& stop, bool resumed,
                                               uint32_t manifest_index) {
	auto&          state     = *m_manifest;
	const auto*    stage     = job.stages[0] != nullptr ? job.stages[0] : job.stages[3];
	const auto     hash      = stage != nullptr ? stage->info.shader_hash : 0u;
	const uint64_t stage_key = StageLibraryWarmKey(static_cast<uint64_t>(GraphicsPipelineKeyHash {}(job.key)), job.native);
	bool           deferred  = false;
	bool           built     = false;
	const bool     ran       = RunDroppable(state.dropped, false, hash, 0, fmt::format("library of stage {:016x}", hash), [&] {
		if (m_libraries->MeshLinkBlocked(job.stages)) return;
		const std::array<const ShaderModule*, 1> used {stage};
		const bool startup = stage != nullptr ? StartupStages(used) : m_use_order == nullptr;
		if (!resumed && !m_graphics.precache_rebuild_vulkan && !startup) {
			const auto warm = state.warm_manifest.Check(WarmEntryKind::StageLibrary, stage_key);
			if (warm.decision == WarmDecision::Skip) {
				m_libraries->NoteStageOnDiskSkip(job.stages[0] == nullptr);
				built = true;
				return;
			}
			uint64_t   bin_hash = 0;
			const bool on_disk  = m_libraries->StageOnDisk(job.key, job.stages, job.native, &bin_hash);
			if (!on_disk && m_libraries->MeshLinkBlocked(job.stages)) return;
			if (warm.decision == WarmDecision::Verify &&
			    !state.warm_manifest.RecordVerification(WarmEntryKind::StageLibrary, stage_key, bin_hash, 0, on_disk)) {
				ManifestLog("Pipeline warm manifest: trial mismatch for stage library {:016x}; disabling warm skip",
				            stage_key);
			}
			if (on_disk) {
				if (bin_hash != 0) state.warm_manifest.Note(WarmEntryKind::StageLibrary, stage_key, bin_hash);
				built = true;
				return;
			}
		}
		const bool defer_unbinaried = !resumed && job.from_store && stage != nullptr &&
		                              ShouldDeferUnbinariedStoreRestore(hash, false);
		uint64_t bin_hash = 0;
		if (defer_unbinaried) {
			if (!m_graphics.precache_rebuild_vulkan && startup &&
			    m_libraries->StageOnDisk(job.key, job.stages, job.native, &bin_hash, false) &&
			    m_libraries->PrepareStage(job.key, job.stages, job.native, false, &bin_hash, &built) &&
			    built && bin_hash != 0) {
				state.warm_manifest.Note(WarmEntryKind::StageLibrary, stage_key, bin_hash);
			}
			return;
		}
		if (!resumed && !m_graphics.precache_rebuild_vulkan &&
		    m_libraries->PrepareStage(job.key, job.stages, job.native, false, &bin_hash, &built)) {
			if (built && bin_hash != 0) state.warm_manifest.Note(WarmEntryKind::StageLibrary, stage_key, bin_hash);
			return;
		}
		if (const auto ticket = state.Admit(stop, stage != nullptr ? stage->spirv_words : 0u, true,
		                                    ManifestState::Source::Manifest, {},
		                                    Deferrable(&deferred))) {
			if (m_libraries->PrepareStage(job.key, job.stages, job.native, true, &bin_hash, &built) &&
			    built && bin_hash != 0) {
				state.warm_manifest.Note(WarmEntryKind::StageLibrary, stage_key, bin_hash);
			}
		}
	});
	if (deferred) {
		uint32_t stage_rank = 0;
		for (const auto* s: job.stages) {
			if (s != nullptr) stage_rank = std::max(stage_rank, UseRank(s->info.shader_hash));
		}
		state.Defer({.run   = [this, job, manifest_index](const std::stop_token& token) {
			               CreateManifestStageLibrary(job, token, true, manifest_index);
		               },
		             .words = stage != nullptr ? stage->spirv_words : 0u,
		             .rank  = stage_rank});
		return;
	}
	if (manifest_index != UINT32_MAX) {
		if (t_manifest_work_result != nullptr) {
			t_manifest_work_result->pre_rasterization_requests++;
		}
		std::scoped_lock lock(state.mutex);
		if (t_manifest_work_result == nullptr) {
			state.pre_rasterization_requests++;
		}
		state.ResolvePipeline(manifest_index, ran && built);
	} else if (t_manifest_work_result != nullptr) {
		t_manifest_work_result->stage_library_done = true;
	} else {
		std::scoped_lock lock(state.mutex);
		state.stage_libraries_done++;
	}
}
#endif

void PipelineCache::CreateManifestPipeline(uint32_t index, const std::stop_token& stop) {
	auto& state = *m_manifest;
	std::optional<AsyncPipelineJob> job;
	bool from_assets;
	bool pre_rasterization_library = false;
	{
		std::scoped_lock lock(state.mutex);
		const auto& record = state.warm_pipelines[index];
		from_assets = record.from_assets;
		pre_rasterization_library = record.pre_rasterization_library;
		job = state.GraphicsJob(record);
		if (!job) {
			if (t_manifest_work_result != nullptr) {
				t_manifest_work_result->graphics_failed++;
			} else {
				state.pipelines_failed++;
			}
			state.ResolvePipeline(index, false);
			ManifestLog("[kyty-startup] unresolved_graphics variant={:016x} reason=incompatible_stages",
			            ManifestPipelineIdentity(record));
			return;
		}
		if (pre_rasterization_library) {
#if defined(ANYPS5_KYTY)
			if (m_libraries == nullptr) {
				if (t_manifest_work_result != nullptr) {
					t_manifest_work_result->pre_rasterization_requests++;
				} else {
					state.pre_rasterization_requests++;
				}
				state.ResolvePipeline(index, false);
			}
#else
			if (t_manifest_work_result != nullptr) {
				t_manifest_work_result->pre_rasterization_requests++;
			} else {
				state.pre_rasterization_requests++;
			}
			state.ResolvePipeline(index, false);
#endif
		}
	}
	if (pre_rasterization_library) {
#if defined(ANYPS5_KYTY)
		if (m_libraries != nullptr) {
			job->library = true;
			CreateManifestStageLibrary(*job, stop, false, index);
		}
#endif
		return;
	}
	CreateManifestGraphicsPipeline(job->key, job->stages, from_assets, false, stop, false, index);
}

void PipelineCache::CreateManifestGraphicsPipeline(const GraphicsPipelineKey& key,
                                                  const std::array<const ShaderModule*, 4>& stages,
                                                  bool from_assets, bool stored, const std::stop_token& stop, bool resumed,
                                                  uint32_t manifest_index) {
	auto& state = *m_manifest;
	if (!resumed) {
		if (!SampledDescriptorBudgetFits(stages)) {
			if (t_manifest_work_result != nullptr) {
				t_manifest_work_result->graphics_failed++;
			}
			std::scoped_lock lock(state.mutex);
			if (t_manifest_work_result == nullptr) {
				state.pipelines_failed++;
			}
			state.ResolvePipeline(manifest_index, false);
			return;
		}
		std::scoped_lock lock(m_async_mutex);
		std::scoped_lock manifest_lock(state.mutex);
		if (m_async_pending_graphics.contains(key) || !m_claimed_graphics.insert(key).second) {
			if (t_manifest_work_result != nullptr) {
				t_manifest_work_result->graphics_known++;
			} else {
				state.pipelines_known++;
			}
			state.ResolvePipeline(manifest_index, !m_async_failed_graphics.contains(key));
			return;
		}
		m_async_pending_graphics.insert(key);
		state.graphics_promotion.Begin(key);
	}
	const auto start = std::chrono::steady_clock::now();
	Pipeline   pipeline;
	const auto key_hash = static_cast<uint64_t>(GraphicsPipelineKeyHash {}(key));
	const auto what     = fmt::format("pipeline {:016x}", key_hash);
	bool cache_hit = false;
	bool on_disk   = false;
	bool admitted  = true;
#if defined(ANYPS5_KYTY)
	const bool libraries = m_libraries != nullptr && RecordedLibrariesWanted(stages);
#endif
	size_t words = 0;
	for (const auto* stage: stages) words += stage != nullptr ? stage->spirv_words : 0;
	bool       deferred = false;
	const bool ran = RunDroppable(state.dropped, from_assets, stages[0]->info.shader_hash,
	                              key_hash, what, [&] {
#if defined(ANYPS5_KYTY)
		if (!resumed) {
			if (!m_graphics.precache_rebuild_vulkan &&
			    (m_retention == PipelineRetention::ReleaseSaved || !StartupStages(stages))) {
				const bool mesh_link_blocked = m_libraries != nullptr && m_libraries->MeshLinkBlocked(stages);
				const auto warm = mesh_link_blocked
				                      ? state.warm_manifest.Check(WarmEntryKind::GraphicsWhole, key_hash)
				                      : state.warm_manifest.CheckGraphics(key_hash);
				if (warm.decision == WarmDecision::Skip) {
					on_disk = true;
					return;
				}
				struct ProbeGuard {
					const PipelineCache* self;
					Pipeline             probe;
					~ProbeGuard() { self->DestroyPreparedPipeline(probe); }
				} guard {this, {}};
				auto& probe = guard.probe;
				CreateGraphicsPipelineLayout(m_graphics, probe, key, stages);
				uint64_t whole_hash    = 0;
				uint64_t pre_hash      = 0;
				uint64_t frag_hash     = 0;
				bool     whole_on_disk = false;
				bool     libs_on_disk  = false;
				if (warm.decision == WarmDecision::Verify && warm.kind == WarmEntryKind::GraphicsLibPair &&
				    !mesh_link_blocked) {
					libs_on_disk =
					    m_libraries != nullptr &&
					    m_libraries->LibrariesOnDisk(key, stages, probe.native_bindings, &pre_hash, &frag_hash);
					if (libs_on_disk && m_libraries->MeshLinkBlocked(stages)) libs_on_disk = false;
					if ((libs_on_disk || m_libraries == nullptr || !m_libraries->MeshLinkBlocked(stages)) &&
					    !state.warm_manifest.RecordVerification(WarmEntryKind::GraphicsLibPair, key_hash, pre_hash,
					                                            frag_hash, libs_on_disk)) {
						ManifestLog("Pipeline warm manifest: trial mismatch for graphics lib pair {:016x}; "
						            "disabling warm skip",
						            key_hash);
					}
					if (!libs_on_disk) {
						ClearLastPipelineBinaryHash();
						whole_on_disk = GraphicsPipelineWholeOnDisk(m_graphics, probe.pipeline_layout, key, stages);
						if (whole_on_disk) whole_hash = LastPipelineBinaryHash();
					}
				} else {
					ClearLastPipelineBinaryHash();
					whole_on_disk = GraphicsPipelineWholeOnDisk(m_graphics, probe.pipeline_layout, key, stages);
					if (whole_on_disk) whole_hash = LastPipelineBinaryHash();
					if (warm.decision == WarmDecision::Verify &&
					    !state.warm_manifest.RecordVerification(WarmEntryKind::GraphicsWhole, key_hash, whole_hash, 0,
					                                            whole_on_disk)) {
						ManifestLog("Pipeline warm manifest: trial mismatch for graphics whole {:016x}; "
						            "disabling warm skip",
						            key_hash);
					}
					if (!whole_on_disk && m_libraries != nullptr && !mesh_link_blocked) {
						libs_on_disk =
						    m_libraries->LibrariesOnDisk(key, stages, probe.native_bindings, &pre_hash, &frag_hash);
						if (libs_on_disk && m_libraries->MeshLinkBlocked(stages)) libs_on_disk = false;
					}
				}
				DestroyPreparedPipeline(probe);
				on_disk = whole_on_disk || libs_on_disk;
				if (whole_on_disk && whole_hash != 0) {
					state.warm_manifest.Note(WarmEntryKind::GraphicsWhole, key_hash, whole_hash);
				} else if (libs_on_disk && pre_hash != 0 && frag_hash != 0) {
					state.warm_manifest.Note(WarmEntryKind::GraphicsLibPair, key_hash, pre_hash, frag_hash);
				}
				if (on_disk) return;
			}
			ClearLastPipelineBinaryHash();
			cache_hit = CreateGraphicsPipelineNow(pipeline, key, stages, GraphicsProbe::CachedLibraries);
			if (cache_hit) {
				if (state.warm_manifest.Active()) {
					if (const uint64_t whole_hash = LastPipelineBinaryHash(); whole_hash != 0) {
						state.warm_manifest.Note(WarmEntryKind::GraphicsWhole, key_hash, whole_hash);
					} else if (m_libraries != nullptr) {
						uint64_t pre_hash  = 0;
						uint64_t frag_hash = 0;
						if (m_libraries->ReadyBinaryHashes(key, stages, pipeline.native_bindings, pre_hash,
						                                   frag_hash)) {
							state.warm_manifest.Note(WarmEntryKind::GraphicsLibPair, key_hash, pre_hash, frag_hash);
						}
					}
				}
				return;
			}
		}
#endif
		{
			std::scoped_lock lock(state.mutex);
			state.graphics_promotion.Compile(key);
		}
		const auto ticket = state.Admit(stop, words, true, ManifestState::Source::Manifest,
		                                [&] { return state.graphics_promotion.Wanted(key); },
		                                Deferrable(&deferred));
		admitted          = static_cast<bool>(ticket);
		if (admitted) {
#if defined(ANYPS5_KYTY)
			ClearLastPipelineBinaryHash();
#endif
			CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
#if defined(ANYPS5_KYTY)
			if (const uint64_t whole_hash = LastPipelineBinaryHash(); whole_hash != 0) {
				state.warm_manifest.Note(WarmEntryKind::GraphicsWhole, key_hash, whole_hash);
			}
#endif
		}
	}) && admitted;
	if (deferred) {
		uint32_t pipeline_rank = 0;
		for (const auto* stage: stages) {
			if (stage != nullptr) pipeline_rank = std::max(pipeline_rank, UseRank(stage->info.shader_hash));
		}
		state.Defer({.run    = [this, key, stages, from_assets, stored, manifest_index](const std::stop_token& token) {
			             CreateManifestGraphicsPipeline(key, stages, from_assets, stored, token, true, manifest_index);
		             },
		             .wanted = [&state, key] { return state.graphics_promotion.Wanted(key); },
		             .words  = words,
		             .rank   = pipeline_rank});
		return;
	}
	{
		std::scoped_lock lock(state.mutex);
		state.graphics_promotion.End(key);
	}
	const bool created = ran && pipeline.pipeline != nullptr && pipeline.pipeline_layout != nullptr;
	if (created || on_disk) {
		if (!stored) StorePipeline(key);
		pipeline.stored = true;
		if (created && !cache_hit) NoteCreatedPipeline(start);
		NoteExactGraphicsPipeline(stages);
	}
#if defined(ANYPS5_KYTY)
	const bool release =
	    on_disk || (created && (m_retention == PipelineRetention::ReleaseSaved || (cache_hit && !StartupStages(stages))));
#endif
	Pipeline duplicate;
	{
		std::scoped_lock lock(m_async_mutex);
#if defined(ANYPS5_KYTY)
		if (release) {
			m_released_graphics.insert(key);
			const uint64_t anchor = stages[3] != nullptr ? stages[3]->id : (stages[0] != nullptr ? stages[0]->id : 0u);
			if (anchor != 0u) {
				m_released_graphics_by_stage[anchor].push_back({key, stages});
			}
		} else if (created) {
			if (m_async_ready.try_emplace(key, pipeline).second) {
				if (cache_hit) m_cached_ready_graphics.insert(key);
			} else {
				duplicate = pipeline;
			}
		} else if (ran) {
#else
		if (created) {
			if (!m_async_ready.try_emplace(key, pipeline).second) {
				duplicate = pipeline;
			}
		} else if (ran) {
#endif
			m_async_failed_graphics.insert(key);
		} else {
			m_claimed_graphics.erase(key);
		}
		m_async_pending_graphics.erase(key);
	}
	if (duplicate.pipeline != nullptr || duplicate.pipeline_layout != nullptr ||
	    duplicate.descriptor_set_layout != nullptr || duplicate.fragment_set_layout != nullptr) {
		DestroyPreparedPipeline(duplicate);
	}
#if defined(ANYPS5_KYTY)
	if (release || !created) {
		if (pipeline.pipeline != nullptr || pipeline.pipeline_layout != nullptr ||
		    pipeline.descriptor_set_layout != nullptr || pipeline.fragment_set_layout != nullptr) {
			DestroyPreparedPipeline(pipeline);
		}
		if (release) {
			MemoryTelemetry::released_pipelines.fetch_add(1, std::memory_order_relaxed);
		}
	}
#else
	if (!created && (pipeline.pipeline != nullptr || pipeline.pipeline_layout != nullptr ||
	                 pipeline.descriptor_set_layout != nullptr || pipeline.fragment_set_layout != nullptr)) {
		DestroyPreparedPipeline(pipeline);
	}
#endif
	m_async_finished.notify_all();
	if (!admitted) {
		if (t_manifest_work_result != nullptr) {
			t_manifest_work_result->graphics_other++;
		}
		std::scoped_lock lock(state.mutex);
		if (t_manifest_work_result == nullptr) {
			state.graphics_resolved_other++;
		}
		state.ResolvePipeline(manifest_index, false);
		return;
	}
	{
		const auto elapsed    = std::chrono::steady_clock::now() - start;
		const auto elapsed_ns = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
		if (!created && !on_disk) {
			ManifestLog("[kyty-startup] unresolved_graphics key={:016x} reason=creation_failed", key_hash);
		}
		const bool known_hit = (cache_hit && created) || on_disk;
		if (t_manifest_work_result != nullptr) {
			std::scoped_lock lock(state.mutex);
			state.ResolvePipeline(manifest_index, created || on_disk);
			if (created) {
				state.pipeline_time.Add(std::chrono::duration<double>(elapsed).count());
			}
			if (known_hit) {
				t_manifest_work_result->graphics_known++;
			} else if (created) {
				t_manifest_work_result->graphics_created++;
			} else {
				t_manifest_work_result->graphics_failed++;
			}
			t_manifest_work_result->pipeline_ns += elapsed_ns;
		} else {
			std::scoped_lock lock(state.mutex);
			state.ResolvePipeline(manifest_index, created || on_disk);
			if (known_hit) {
				state.pipelines_known++;
			} else {
				(created ? state.pipelines : state.pipelines_failed)++;
			}
			state.pipeline_ns += elapsed_ns;
			if (created) {
				state.pipeline_time.Add(std::chrono::duration<double>(elapsed).count());
			}
		}
	}
#if defined(ANYPS5_KYTY)
	if (libraries && created) PrepareManifestLibraries(key, stages, from_assets, stop, false);
#endif
}

#if defined(ANYPS5_KYTY)
void PipelineCache::PrepareManifestLibraries(const GraphicsPipelineKey& key, const std::array<const ShaderModule*, 4>& stages,
                                             bool from_assets, const std::stop_token& stop, bool resumed) {
	auto&      state    = *m_manifest;
	const auto key_hash = static_cast<uint64_t>(GraphicsPipelineKeyHash {}(key));
	size_t     words    = 0;
	for (const auto* stage: stages) words += stage != nullptr ? stage->spirv_words : 0;
	bool deferred = false;
	(void)RunDroppable(state.dropped, from_assets, stages[0]->info.shader_hash, key_hash,
	                   fmt::format("libraries of pipeline {:016x}", key_hash), [&] {
		if (!resumed && !m_graphics.precache_rebuild_vulkan && m_libraries->PrepareRecorded(key, stages, false)) return;
		if (const auto ticket = state.Admit(stop, words, true, ManifestState::Source::Manifest, {},
		                                    Deferrable(&deferred))) {
			(void)m_libraries->PrepareRecorded(key, stages, true);
		}
	});
	if (deferred) {
		uint32_t pipeline_rank = 0;
		for (const auto* stage: stages) {
			if (stage != nullptr) pipeline_rank = std::max(pipeline_rank, UseRank(stage->info.shader_hash));
		}
		state.Defer({.run       = [this, key, stages, from_assets](const std::stop_token& token) {
			                   PrepareManifestLibraries(key, stages, from_assets, token, true);
		                   },
		             .words     = words,
		             .rank      = pipeline_rank,
		             .follow_up = !resumed});
	} else if (resumed) {
		if (t_manifest_work_result != nullptr) {
			t_manifest_work_result->stage_library_done = true;
		} else {
			std::scoped_lock lock(state.mutex);
			++state.stage_libraries_done;
		}
	}
}
#endif

bool PipelineCache::ShouldDeferUnbinariedStoreRestore(uint64_t program_hash, bool compute) const {
#if defined(ANYPS5_KYTY)
	if (m_retention == PipelineRetention::ReleaseSaved) return false;
	if (m_graphics.precache_rebuild_vulkan) return false;
	if (!PipelineBinariesUsable(m_graphics)) return false;
	if (compute && m_manifest != nullptr && m_manifest->exact_compute_hashes.contains(program_hash)) return false;
	if (m_use_order != nullptr && m_use_order->rank.contains(program_hash)) return false;
	return true;
#else
	static_cast<void>(program_hash);
	static_cast<void>(compute);
	return false;
#endif
}

void PipelineCache::CreateManifestComputePipeline(const ShaderModule& module, bool from_assets, const std::stop_token& stop,
                                                  bool resumed, bool registration, bool from_store) {
	const auto record_compute_other = [&] {
		if (registration) return;
		if (t_manifest_work_result != nullptr) {
			t_manifest_work_result->compute_other++;
			return;
		}
		if (m_manifest != nullptr) {
			std::scoped_lock manifest_lock(m_manifest->mutex);
			++m_manifest->compute_resolved_other;
		}
	};
	if (!m_compile_compute_pipelines) {
		return;
	}
	auto& state = *m_manifest;
	if (!resumed) {
		bool duplicate = false;
		{
			std::scoped_lock lock(m_async_mutex);
			if (!m_claimed_compute.insert(module.id).second) {
				if (!from_store && m_async_pending_compute.contains(module.id)) {
					m_compute_non_store_demand.insert(module.id);
				}
				duplicate = true;
			} else {
				m_async_pending_compute.insert(module.id);
				std::scoped_lock manifest_lock(state.mutex);
				state.compute_promotion.Begin(module.id);
			}
		}
		if (duplicate) {
			record_compute_other();
			return;
		}
	}
	const auto start = std::chrono::steady_clock::now();
	Pipeline   pipeline;
	const auto what  = fmt::format("compute pipeline {:016x}", module.info.shader_hash);
	const bool checkpoint_prediction = !from_assets && state.checkpoint_scope &&
	                                   state.checkpoint_predictions.contains(module.info.shader_hash);
	bool checkpoint_skipped = false;
	bool deferred_unbinaried = false;
	bool cache_hit = false;
	bool on_disk   = false;
	bool admitted  = true;
	bool       deferred = false;
	[[maybe_unused]] const ShaderModule* const stages[] = {&module};
	const bool ran   = RunDroppable(state.dropped, from_assets, module.info.shader_hash, 0, what, [&] {
		if (!resumed && !m_graphics.precache_rebuild_vulkan) {
#if defined(ANYPS5_KYTY)
			if (m_retention == PipelineRetention::ReleaseSaved || !StartupStages(stages)) {
				const auto warm = state.warm_manifest.Check(WarmEntryKind::Compute, module.id);
				if (warm.decision == WarmDecision::Skip) {
					on_disk = true;
					std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
					return;
				}
				ClearLastPipelineBinaryHash();
				on_disk                 = ComputePipelineOnDisk(m_graphics, module);
				const uint64_t bin_hash = on_disk ? LastPipelineBinaryHash() : 0u;
				if (warm.decision == WarmDecision::Verify &&
				    !state.warm_manifest.RecordVerification(WarmEntryKind::Compute, module.id, bin_hash, 0, on_disk)) {
					ManifestLog("Pipeline warm manifest: trial mismatch for compute {:016x}; disabling warm skip",
					            module.id);
				}
				if (on_disk) {
					if (bin_hash != 0) state.warm_manifest.Note(WarmEntryKind::Compute, module.id, bin_hash);
					std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
					return;
				}
			}
#endif
			vk::Result lookup_result = vk::Result::eSuccess;
			{
				const ManifestState::ScopedLookup inner_lookup(state);
#if defined(ANYPS5_KYTY)
				ClearLastPipelineBinaryHash();
#endif
				cache_hit = FindComputePipeline(m_graphics, pipeline, module, m_driver_cache,
				                                (checkpoint_prediction || from_store) ? &lookup_result : nullptr);
			}
			if (cache_hit) {
#if defined(ANYPS5_KYTY)
				if (const uint64_t bin_hash = LastPipelineBinaryHash(); bin_hash != 0) {
					state.warm_manifest.Note(WarmEntryKind::Compute, module.id, bin_hash);
				}
				std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
#endif
				return;
			}
			if (checkpoint_prediction && lookup_result == vk::Result::ePipelineCompileRequired) {
				std::scoped_lock lock(state.mutex);
				if (state.startup && !state.guest_released && !state.admission.Playing()) {
					checkpoint_skipped = true;
					return;
				}
			}
			if (from_store && !from_assets && lookup_result == vk::Result::ePipelineCompileRequired &&
			    ShouldDeferUnbinariedStoreRestore(module.info.shader_hash)) {
				std::scoped_lock async_lock(m_async_mutex);
				std::scoped_lock manifest_lock(state.mutex);
				if (m_compute_non_store_demand.erase(module.id) == 0u &&
				    !state.compute_promotion.Wanted(module.id)) {
					m_claimed_compute.erase(module.id);
					m_async_pending_compute.erase(module.id);
					state.compute_promotion.End(module.id);
					++state.unbinaried_compute_deferred;
					deferred_unbinaried = true;
					return;
				}
			}
		}
#if defined(ANYPS5_KYTY)
		std::atomic_ref<bool>(module.pipeline_requested).store(true, std::memory_order_relaxed);
#endif
		{
			std::scoped_lock lock(state.mutex);
			state.compute_promotion.Compile(module.id);
		}
		const auto ticket = registration
		                        ? state.AdmitRegistration(stop, module.spirv_words, true)
		                        : state.Admit(stop, module.spirv_words, true, ManifestState::Source::Manifest,
		                                      [&] { return state.compute_promotion.Wanted(module.id); },
		                                      Deferrable(&deferred));
		admitted = static_cast<bool>(ticket);
		if (admitted) {
			const auto mode = m_graphics.precache_rebuild_vulkan || resumed ? ComputePipelineCacheMode::Full
			                                                               : ComputePipelineCacheMode::KnownMiss;
#if defined(ANYPS5_KYTY)
			ClearLastPipelineBinaryHash();
#endif
			CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache, mode);
#if defined(ANYPS5_KYTY)
			if (const uint64_t bin_hash = LastPipelineBinaryHash(); bin_hash != 0) {
				state.warm_manifest.Note(WarmEntryKind::Compute, module.id, bin_hash);
			}
#endif
		}
	}) && admitted;
	if (deferred_unbinaried) {
		record_compute_other();
		m_async_finished.notify_all();
		return;
	}
	if (deferred) {
		state.Defer({.run    = [this, &module, from_assets](const std::stop_token& token) {
			             CreateManifestComputePipeline(module, from_assets, token, true);
		             },
		             .wanted            = [&state, id = module.id] { return state.compute_promotion.Wanted(id); },
		             .compute_module_id = module.id,
		             .words             = module.spirv_words,
		             .rank              = UseRank(module.info.shader_hash)});
		return;
	}
	{
		std::scoped_lock lock(state.mutex);
		state.compute_promotion.End(module.id);
	}
	const bool created = ran && pipeline.pipeline != nullptr && pipeline.pipeline_layout != nullptr;
	if (created && !cache_hit) {
		NoteCreatedPipeline(start);
	}
#if defined(ANYPS5_KYTY)
	const bool release =
	    on_disk || (created && (m_retention == PipelineRetention::ReleaseSaved || (cache_hit && !StartupStages(stages))));
#endif
	Pipeline duplicate;
	{
		std::scoped_lock lock(m_async_mutex);
		if (checkpoint_skipped) {
			m_claimed_compute.erase(module.id);
#if defined(ANYPS5_KYTY)
			std::atomic_ref<bool>(module.pipeline_requested).store(false, std::memory_order_relaxed);
#endif
		}
#if defined(ANYPS5_KYTY)
		if (release) {
			m_released_compute.insert(module.id);
			m_released_compute_modules[module.id] = &module;
		} else if (created) {
			if (m_async_ready_compute.try_emplace(module.id, pipeline).second) {
				if (cache_hit) m_cached_ready_compute.insert(module.id);
			} else {
				duplicate = pipeline;
			}
		} else if (!ran) {
#else
		if (created) {
			if (!m_async_ready_compute.try_emplace(module.id, pipeline).second) {
				duplicate = pipeline;
			}
		} else if (!ran) {
#endif
			m_claimed_compute.erase(module.id);
#if defined(ANYPS5_KYTY)
			if (!admitted) {
				std::atomic_ref<bool>(module.pipeline_requested).store(false, std::memory_order_relaxed);
			}
#endif
		}
		m_async_pending_compute.erase(module.id);
		m_compute_non_store_demand.erase(module.id);
	}
	if (duplicate.pipeline != nullptr || duplicate.pipeline_layout != nullptr ||
	    duplicate.descriptor_set_layout != nullptr || duplicate.fragment_set_layout != nullptr) {
		DestroyPreparedPipeline(duplicate);
	}
#if defined(ANYPS5_KYTY)
	if (release || !created) {
		if (pipeline.pipeline != nullptr || pipeline.pipeline_layout != nullptr ||
		    pipeline.descriptor_set_layout != nullptr || pipeline.fragment_set_layout != nullptr) {
			DestroyPreparedPipeline(pipeline);
		}
		if (release) {
			MemoryTelemetry::released_pipelines.fetch_add(1, std::memory_order_relaxed);
		}
	}
#else
	if (!created && (pipeline.pipeline != nullptr || pipeline.pipeline_layout != nullptr ||
	                 pipeline.descriptor_set_layout != nullptr || pipeline.fragment_set_layout != nullptr)) {
		DestroyPreparedPipeline(pipeline);
	}
#endif
	m_async_finished.notify_all();
	if (!admitted) {
		record_compute_other();
		return;
	}
	if (checkpoint_skipped) {
		if (!registration && t_manifest_work_result != nullptr) {
			t_manifest_work_result->compute_skipped++;
		} else {
			std::scoped_lock lock(state.mutex);
			++state.checkpoint_compute_skipped;
		}
		return;
	}
	const bool     is_created = created && !cache_hit;
	const bool     is_cached  = (cache_hit && created) || on_disk;
	const bool     is_failed  = !created && !on_disk;
	const uint64_t elapsed_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                                      std::chrono::steady_clock::now() - start)
	                                                      .count());
	if (is_failed) {
		ManifestLog("[kyty-startup] unresolved_compute shader={:016x} module={:016x} reason=creation_failed",
		            module.info.shader_hash, module.id);
	}
	if (!registration && t_manifest_work_result != nullptr) {
		t_manifest_work_result->compute_created += is_created ? 1u : 0u;
		t_manifest_work_result->compute_cached += is_cached ? 1u : 0u;
		t_manifest_work_result->compute_failed += is_failed ? 1u : 0u;
		t_manifest_work_result->pipeline_ns += elapsed_ns;
		return;
	}
	std::scoped_lock lock(state.mutex);
	state.compute += is_created ? 1u : 0u;
	state.compute_cached += is_cached ? 1u : 0u;
	if (is_failed) {
		++state.compute_failed;
	}
	state.pipeline_ns += elapsed_ns;
}

PipelineCache::ManifestBacklog PipelineCache::GetManifestBacklog(bool detailed) const {
	ManifestBacklog backlog;
	if (m_manifest == nullptr) {
		return backlog;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	backlog.modules   = static_cast<uint32_t>(state.module_jobs.size());
	backlog.pipelines = static_cast<uint32_t>(state.pipeline_jobs.size());
	backlog.pipelines += static_cast<uint32_t>(m_restore_jobs.size() + state.large_compute.size() + state.compile_queue.Size());
	backlog.running   = state.running;
	backlog.running_work = state.running > state.deferred_unwinding ? state.running - state.deferred_unwinding : 0u;
	backlog.startup_total = state.startup ? state.startup_total : 0;
	backlog.startup_done  = state.startup_done;
	backlog.memory_paused = state.startup && state.memory_blocked;
	backlog.scanning  = state.scanning.load(std::memory_order_acquire);
	for (const auto index: state.module_jobs) {
		backlog.compute_modules += state.warm_modules[index].stage == ShaderType::Compute ? 1u : 0u;
	}
	backlog.modules_done     = state.ModulesDone();
	backlog.modules_total    = state.warm_modules.size();
	const uint64_t compute_done = static_cast<uint64_t>(state.compute) + state.compute_cached + state.compute_failed +
	                              state.checkpoint_compute_skipped + state.compute_resolved_other;
	if (detailed) {
		for (size_t i = 0; i < state.warm_modules.size(); ++i) {
			if (state.warm_modules[i].stage != ShaderType::Compute) continue;
			++backlog.compute_total;
			backlog.compute_done += state.modules[i] != nullptr || state.module_failed[i] != 0 ||
			                        state.module_refused[i] != 0;
		}
		backlog.pipelines_total = state.warm_pipelines.size() + state.restored_graphics +
		                          std::max<uint64_t>(state.restored_stage_libraries, state.stage_libraries_done) +
		                          std::max<uint64_t>(state.restored_compute + state.large_compute_enqueued, compute_done);
	}
	backlog.failures         = state.failed + state.pipelines_failed + state.compute_failed +
	                           state.dropped.load(std::memory_order_relaxed);
	backlog.pipelines_done   = static_cast<uint64_t>(state.PipelinesDone()) + compute_done + state.stage_libraries_done;
	backlog.threads          = static_cast<uint32_t>(state.threads.size());
	backlog.module_seconds   = state.module_time.Get();
	backlog.pipeline_seconds = state.pipeline_time.Get();
	backlog.modules_found     = state.found;
	backlog.modules_built     = state.built;
	backlog.pipelines_created = state.pipelines + state.compute;
	backlog.startup_promoted  = state.promoted_jobs;
	backlog.background        = state.admission.Playing();
	backlog.startup_deferred  = state.deferred_compiles;
	backlog.startup_first_use = state.first_use_loads;
	backlog.deferred_waiting  = static_cast<uint32_t>(state.compile_queue.Size());
	backlog.deferred_running  = state.compile_queue.Running();
	return backlog;
}

bool PipelineCache::WaitForManifestCompletion(std::chrono::milliseconds timeout) const {
	if (!m_manifest_warm || m_manifest == nullptr) {
		return false;
	}
	auto& state = *m_manifest;
	const auto deadline = std::chrono::steady_clock::now() + timeout;
	std::unique_lock lock(state.mutex);
	for (;;) {
		const bool complete = !state.scanning.load(std::memory_order_acquire) &&
		                      state.module_jobs.empty() && state.pipeline_jobs.empty() &&
		                      state.large_compute.empty() && m_restore_jobs.empty() && state.compile_queue.Empty() &&
		                      state.running == 0 &&
		                      state.ModulesDone() ==
		                          state.warm_modules.size() &&
		                      state.PipelinesDone() ==
		                          state.warm_pipelines.size() + state.restored_graphics &&
		                      std::ranges::all_of(state.missing_code, [](uint8_t missing) { return missing == 0; });
		if (complete) {
			return state.failed == 0 && state.pipelines_failed == 0 && state.compute_failed == 0 &&
			       state.graphics_resolved_other == 0 &&
			       state.dropped.load(std::memory_order_relaxed) == 0;
		}
		if (state.available.wait_until(lock, std::min(deadline, std::chrono::steady_clock::now() +
		                                         std::chrono::milliseconds(10))) == std::cv_status::timeout &&
		    std::chrono::steady_clock::now() >= deadline) {
			return false;
		}
	}
}

void PipelineCache::ManifestProgress(bool force) {
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	const auto       now = std::chrono::steady_clock::now();
	const bool       idle = state.module_jobs.empty() && state.pipeline_jobs.empty() && state.large_compute.empty() &&
	                  m_restore_jobs.empty() && state.compile_queue.Empty() && state.running == 0;
	if (!force &&
	    (state.logged_idle || (!idle && now - state.last_log < std::chrono::seconds(2)))) {
		return;
	}
	state.last_log   = now;
	uint32_t waiting = 0;
	for (const auto missing: state.missing_code) {
		waiting += missing != 0 ? 1u : 0u;
	}
	const auto modules   = state.warm_modules.size();
	const auto pipelines = state.warm_pipelines.size() + state.restored_graphics;
	if (!idle && !force) {
		ManifestLog("Pipeline manifest: {}/{} modules, {}/{} pipelines ({} modules wait for "
		            "their shaders) at {:.1f} s",
		            state.ModulesDone(), modules,
		            state.PipelinesDone(), pipelines,
		            waiting, Seconds(now - state.start));
		return;
	}
	state.logged_idle = idle;
	ManifestLog("Pipeline manifest: {} at {:.1f} s: {} modules compiled ({:.0f} ms), {} compiled "
	            "already, {} failed, {} waiting for their shaders; {} pipelines and {} compute "
	            "pipelines created ({:.0f} ms), {} created already, {} failed; {} compute failed; {} records dropped "
	            "after a fatal error (creation time includes admission)",
	            idle ? "idle" : "stopped", Seconds(now - state.start), state.built,
	            Milliseconds(state.build_ns), state.found, state.failed, waiting, state.pipelines,
	            state.compute, Milliseconds(state.pipeline_ns), state.pipelines_known,
	            state.pipelines_failed, state.compute_failed, state.dropped.load(std::memory_order_relaxed));
#if defined(ANYPS5_KYTY)
	LogDriverCompileSummary("manifest");
	ManifestLog("Pipeline manifest: {} pipelines found in the cache and released until their first use; the pipelines "
	            "of the {} shaders of the last session's first minute stay created",
	            MemoryTelemetry::released_pipelines.load(std::memory_order_relaxed), m_use_order != nullptr ? m_use_order->startup : 0u);
#endif
	LogSrtWalkers(idle ? "when the manifest is idle" : "when the manifest stops");
	if (state.reg_queued != 0 || state.reg_skipped_large != 0 || state.reg_skipped_budget != 0 ||
	    state.reg_dropped_full != 0) {
		ManifestLog("[kyty-reg-precompile] queued={} compiled={} persisted={} skipped_cached={} "
		            "skipped_large={} skipped_budget={} yielded={} failed={} dropped_full={}",
		            state.reg_queued, state.reg_compiled, state.reg_persisted, state.reg_skipped_cached,
		            state.reg_skipped_large, state.reg_skipped_budget, state.reg_yielded, state.reg_failed,
		            state.reg_dropped_full);
	}
}

void PipelineCache::RecordModule(const ProgramKey&                       key,
                                 const ShaderRecompiler::CompileOptions& options,
                                 std::span<const uint32_t> code, uint32_t push_data_cursor,
                                 const ShaderModule& module) {
	if (m_manifest == nullptr || m_manifest->record_path.empty()) {
		return;
	}
	constexpr size_t MaxRecordedSpecializationImages = 8192u;
	if (!options.generic_graphics && module.specialization.images.size() > MaxRecordedSpecializationImages) {
		return;
	}
	ManifestModule record {.stage            = key.stage,
	                       .code_hash        = key.hash,
	                       .user_data_count  = key.user_data_count,
	                       .push_data_cursor = push_data_cursor,
	                       .runtime_buffers  = options.runtime_buffer_descriptors,
	                       .runtime_samplers = options.runtime_sampler_descriptors,
	                       .generic_graphics = options.generic_graphics,
	                       .specialization   = options.generic_graphics ? ShaderRecompiler::IR::ResourceSpecialization {}
	                                                                   : module.specialization};
	if (!options.back_code.empty()) {
		record.code_hash = XXH3_64bits(code.data(), code.size_bytes());
		record.back_hash = XXH3_64bits(options.back_code.data(), options.back_code.size_bytes());
		if (record.ProgramHash() != key.hash) {
			return;
		}
	}
	switch (key.stage) {
		case ShaderType::Pixel: record.input = *options.input_info.pixel; break;
		case ShaderType::Compute:
			record.input         = *options.input_info.compute;
			record.function_code = module.function_code;
			break;
		default: record.input = *options.input_info.vertex; break;
	}
	NormalizeManifestInput(record);
	auto host = record;
	SetHostInput(host);
	const auto       identity = ManifestModuleIdentity(record, StaticKey(host));
	auto&            state    = *m_manifest;
	std::scoped_lock lock(state.mutex);
	const auto [found, inserted] = state.module_index.try_emplace(
	    identity, static_cast<uint32_t>(state.recorded.modules.size()));
	if (inserted) {
		state.recorded.modules.push_back(std::move(record));
		state.added_modules++;
		state.dirty = true;
	} else if (state.recorded.modules[found->second].from_compute_manifest) {
		state.recorded.modules[found->second].from_compute_manifest = false;
		state.added_modules++;
		state.dirty = true;
	}
	state.module_records[module.id] = {found->second, false};
	if (module.plain != nullptr) {
		state.module_records[module.plain->id] = {found->second, true};
	}
	state.module_generation.fetch_add(1, std::memory_order_release);
}

void PipelineCache::CaptureQueuedPipeline(const GraphicsPipelineKey& key, const HW::Shader& shaders) {
	static const bool enabled = std::getenv("KYTY_CAPTURE_QUEUED_PIPELINES") != nullptr;
	if (!enabled || m_manifest == nullptr || m_manifest->record_path.empty()) {
		return;
	}
	PipelineManifest capture;
	ManifestPipeline recipe {.key = key, .float_modes = ReadManifestFloatModes(shaders, key.stage_ids)};
	recipe.key.stage_ids = {};
	const auto variant = GraphicsPipelineKeyHash {}(key);
	{
		std::scoped_lock lock(m_manifest->mutex);
		for (size_t i = 0; i < key.stage_ids.size(); ++i) {
			if (key.stage_ids[i] == 0) continue;
			const auto found = m_manifest->module_records.find(key.stage_ids[i]);
			if (found == m_manifest->module_records.end() || (found->second.second && i != 3)) {
				ManifestLog("[kyty-queued-recipe] {:016x} missing stage={} module={:016x}",
				            variant, i, key.stage_ids[i]);
				return;
			}
			recipe.stages[i] = static_cast<uint32_t>(capture.modules.size());
			recipe.plain_pixel |= found->second.second;
			capture.modules.push_back(m_manifest->recorded.modules[found->second.first]);
		}
	}
	capture.pipelines.push_back(recipe);
	const auto bytes = SaveManifest(capture);
	std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
	for (auto line: ManifestText::Split(text, '\n')) {
		if (!line.empty()) ManifestLog("[kyty-queued-recipe] {:016x} {}", variant, line);
	}
}

bool PipelineCache::RecordPipeline(const GraphicsPipelineKey& key,
                                   const ManifestFloatModes&  float_modes) {
	auto&            state = *m_manifest;
	ManifestPipeline record {.key = key, .float_modes = float_modes};
	record.key.stage_ids = {};
	const auto       key_hash = GraphicsPipelineKeyHash {}(key);
	std::scoped_lock lock(state.mutex);
	for (size_t i = 0; i < key.stage_ids.size(); i++) {
		if (key.stage_ids[i] == 0) {
			continue;
		}
		const auto found = state.module_records.find(key.stage_ids[i]);
		if (found == state.module_records.end() || (found->second.second && i != 3)) {
			state.unlinked_pipelines.insert(key_hash);
			return false;
		}
		record.stages[i]   = found->second.first;
		record.plain_pixel = record.plain_pixel || found->second.second;
	}
	state.unlinked_pipelines.erase(key_hash);
	const auto [found, inserted] = state.pipeline_index.try_emplace(
	    ManifestPipelineIdentity(record), static_cast<uint32_t>(state.recorded.pipelines.size()));
	if (inserted) {
		state.recorded.pipelines.push_back(record);
		state.added_pipelines++;
		state.dirty = true;
		return true;
	}
	const auto merge =
	    MergeFloatModes(state.recorded.pipelines[found->second].float_modes, float_modes);
	state.dirty = state.dirty || merge.changed;
	if (merge.mixed && state.mixed_float_modes.insert(found->second).second) {
		state.dirty = true;
	}
	return true;
}

void PipelineCache::NoteMissingGraphicsPipeline(const GraphicsPipelineKey& key, const HW::Shader& shaders) {
	if (!m_manifest || m_manifest->record_path.empty()) return;
	if (m_manifest->last_missing_key != key) {
		m_manifest->last_missing_key = key;
		m_manifest->last_missing_pipeline = {};
	}
	NoteFloatModes(m_manifest->last_missing_pipeline, key, shaders);
}

void PipelineCache::NoteFloatModes(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                   const HW::Shader& shaders) {
	if (m_manifest == nullptr || m_manifest->record_path.empty()) {
		return;
	}
	constexpr uint64_t Linked     = UINT64_MAX;
	const auto         modes      = ReadManifestFloatModes(shaders, key.stage_ids);
	const auto         generation = m_manifest->module_generation.load(std::memory_order_acquire);
	if (modes == pipeline.float_modes &&
	    (pipeline.float_modes_generation == Linked || pipeline.float_modes_generation == generation)) {
		return;
	}
	pipeline.float_modes            = modes;
	pipeline.float_modes_generation = RecordPipeline(key, modes) ? Linked : generation;
}

void PipelineCache::RecordLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	if (m_manifest == nullptr || m_manifest->record_path.empty()) {
		return;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	if (state.layout_keys.insert(key).second) {
		state.recorded.tessellation_layouts.emplace_back(key, layout);
		state.dirty = true;
	}
}

void PipelineCache::RecordManifestModuleForTest(const std::filesystem::path& path, ManifestModule module) {
	if (m_manifest == nullptr) {
		return;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	state.record_path = path;
	state.recorded.modules.push_back(std::move(module));
	++state.added_modules;
	state.dirty = true;
}

void PipelineCache::SaveManifestForTest() {
	if (m_manifest == nullptr) {
		return;
	}
	{
		std::scoped_lock lock(m_manifest->mutex);
		m_manifest->dirty = true;
	}
	SaveManifestRecording();
}

std::filesystem::path PipelineCache::ManifestRecordPathForTest() const {
	if (m_manifest == nullptr) {
		return {};
	}
	std::scoped_lock lock(m_manifest->mutex);
	return m_manifest->record_path;
}

bool PipelineCache::IsExactComputeHashForTest(uint64_t hash) const {
	if (m_manifest == nullptr) {
		return false;
	}
	std::scoped_lock lock(m_manifest->mutex);
	return m_manifest->exact_compute_hashes.contains(hash);
}

void PipelineCache::SeedRegistrationQueueForTest(uint32_t compiled_count, bool hold_startup) {
	if (m_manifest == nullptr) {
		return;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	state.reg_compiled = compiled_count;
	state.startup      = hold_startup;
	if (!hold_startup) {
		state.available.notify_all();
	}
}

void PipelineCache::ResetStageLibraryQueueForTest(bool clear_fragment_keys) {
	CloseManifest();
	if (m_manifest == nullptr) {
		m_manifest.reset(new ManifestState());
		m_manifest->restore_jobs = &m_restore_jobs;
	}
	auto&            state = *m_manifest;
	std::scoped_lock lock(state.mutex);
	m_restore_jobs.clear();
	m_stage_library_queued.clear();
	if (clear_fragment_keys) {
		m_stage_fragment_keys.clear();
	}
}

size_t PipelineCache::PendingRestoreLibraryCountForTest() const {
	const auto count_jobs = [&]() {
		size_t count = 0u;
		for (const auto& job: m_restore_jobs) {
			if (job.library) ++count;
		}
		return count;
	};
	if (m_manifest != nullptr) {
		std::scoped_lock lock(m_manifest->mutex);
		return count_jobs();
	}
	return count_jobs();
}

bool PipelineCache::WarmWholeGraphicsCacheForTest(const GraphicsPipelineKey& key,
                                                  const std::array<const ShaderModule*, 4>& stages) {
#if defined(ANYPS5_KYTY)
	if (m_driver_cache == nullptr) {
		const vk::PipelineCacheCreateInfo create {};
		if (MemoryTelemetry::Create(m_graphics.device, create, m_driver_cache) != vk::Result::eSuccess) {
			m_driver_cache = nullptr;
			return false;
		}
	}
	Pipeline warm;
	CreatePipelineInternal(m_graphics, warm, key, stages, m_driver_cache);
	const bool built = warm.pipeline != nullptr && warm.pipeline_layout != nullptr;
	DestroyPreparedPipeline(warm);
	if (!built) return false;
	Pipeline   probe;
	const bool hit = CreateGraphicsPipelineNow(probe, key, stages, GraphicsProbe::CachedLibraries);
	DestroyPreparedPipeline(probe);
	return hit;
#else
	static_cast<void>(key);
	static_cast<void>(stages);
	return false;
#endif
}

uint32_t PipelineCache::RestoredStageLibrariesForTest() const {
	if (m_manifest == nullptr) return 0u;
	std::scoped_lock lock(m_manifest->mutex);
	return static_cast<uint32_t>(m_manifest->restored_stage_libraries);
}

uint32_t PipelineCache::StageLibrariesDoneForTest() const {
	if (m_manifest == nullptr) return 0u;
	std::scoped_lock lock(m_manifest->mutex);
	return m_manifest->stage_libraries_done;
}

void PipelineCache::RequestManifestSave(bool urgent) {
	if (m_manifest == nullptr || m_manifest->record_path.empty()) return;
	auto& state = *m_manifest;
	{
		std::scoped_lock lock(state.mutex);
		if (urgent) state.save_urgent = true;
	}
	state.save_available.notify_all();
}

void PipelineCache::SaveManifestRecording() {
	auto& state = *m_manifest;
	if (state.record_path.empty()) {
		return;
	}
	PipelineManifest             manifest;
	std::unordered_set<uint64_t> stale_identities;
	std::filesystem::path        stale_path;
	bool                         write_stale     = false;
	uint32_t                     added_modules   = 0;
	uint32_t                     added_pipelines = 0;
	size_t                       mixed           = 0;
	size_t                       unlinked        = 0;
	{
		std::scoped_lock lock(state.mutex);
		if (!state.dirty) {
			return;
		}
		manifest         = state.recorded;
		stale_identities = state.stale_module_identities;
		stale_path       = state.stale_path;
		write_stale      = !stale_path.empty() && stale_identities.size() > state.persisted_stale_count;
		added_modules    = state.added_modules;
		added_pipelines  = state.added_pipelines;
		mixed            = state.mixed_float_modes.size();
		unlinked         = state.unlinked_pipelines.size();
		state.dirty      = false;
	}
	const size_t pruned =
	    PruneStaleComputeModules(manifest, stale_identities, [&](ManifestModule& m) { SetHostInput(m); });
	if (std::ranges::any_of(manifest.modules, &ManifestModule::from_compute_manifest)) {
		std::vector<uint32_t> remap(manifest.modules.size(), ManifestPipeline::NoStage);
		std::vector<ManifestModule> kept_modules;
		kept_modules.reserve(manifest.modules.size());
		for (size_t i = 0; i < manifest.modules.size(); i++) {
			if (manifest.modules[i].from_compute_manifest) continue;
			remap[i] = static_cast<uint32_t>(kept_modules.size());
			kept_modules.push_back(std::move(manifest.modules[i]));
		}
		std::vector<ManifestPipeline> kept_pipelines;
		kept_pipelines.reserve(manifest.pipelines.size());
		for (auto& pipeline: manifest.pipelines) {
			bool valid = true;
			for (auto& stage: pipeline.stages) {
				if (stage == ManifestPipeline::NoStage) continue;
				if (stage >= remap.size() || remap[stage] == ManifestPipeline::NoStage) {
					valid = false;
					break;
				}
				stage = remap[stage];
			}
			if (valid) kept_pipelines.push_back(std::move(pipeline));
		}
		manifest.modules   = std::move(kept_modules);
		manifest.pipelines = std::move(kept_pipelines);
	}
	const auto with_modes =
	    std::ranges::count_if(manifest.pipelines, [](const ManifestPipeline& pipeline) {
		    return pipeline.float_modes[0].recorded;
	    });
	const auto bytes = SaveManifest(manifest);
	if (!WriteAtomicBytes(state.record_path, bytes)) {
		std::scoped_lock lock(state.mutex);
		state.dirty = true;
		return;
	}
	if (write_stale && WriteStaleComputeIdentities(stale_path, ShaderStoreBuildStamp(), stale_identities)) {
		std::scoped_lock lock(state.mutex);
		state.persisted_stale_count = std::max(state.persisted_stale_count, stale_identities.size());
	}
	ManifestLog(
	    "Pipeline manifest: wrote {} ({} modules, {} pipelines, {:.1f} KB; {} modules and {} "
	    "pipelines new in this session{}; float modes of {} pipelines, {} of them drawn with more "
	    "than one, {} drawn pipelines whose modules the manifest does not list)",
	    Common::PathToString(state.record_path), manifest.modules.size(), manifest.pipelines.size(),
	    static_cast<double>(bytes.size()) / 1024.0, added_modules, added_pipelines,
	    pruned != 0 ? fmt::format(", {} stale compute pruned", pruned) : std::string {}, with_modes, mixed, unlinked);
}

}
