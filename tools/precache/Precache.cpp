#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"

#include "common/hostStats.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/floatMinMaxProbe.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderDiagnostics.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"
#include "graphics/presentation/precompileNotice.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <fmt/format.h>
#include <xxhash.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <direct.h>
#include <windows.h>
#else
#include <sched.h>
#include <unistd.h>
#endif
#include <signal.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace {
std::string g_title;
std::string g_version;
PFN_vkCreateComputePipelines g_create_compute_pipelines = nullptr;
std::mutex g_jobs_mutex;
std::condition_variable g_jobs_available;
unsigned g_jobs_active = 0;
unsigned g_jobs_peak = 0;
unsigned g_jobs_limit = 1;
uint64_t g_finished_pipelines = 0;
const char* g_four_job_marker = nullptr;
const char* g_stop_marker = nullptr;
std::atomic<int> g_signal {0};
static_assert(std::atomic<int>::is_always_lock_free);
PFN_vkGetPipelineKeyKHR g_get_pipeline_key = nullptr;
std::mutex g_binary_keys_mutex;
std::set<uint64_t> g_binary_keys;
std::set<uint64_t> g_compute_binary_keys;
bool g_binary_key_failed = false;

void OnStopSignal(int signal) {
	g_signal.store(signal, std::memory_order_relaxed);
}

unsigned UsableCpus() {
#ifdef _WIN32
	DWORD_PTR process_mask = 0;
	DWORD_PTR system_mask  = 0;
	if (GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) && process_mask != 0) {
		return static_cast<unsigned>(std::popcount(static_cast<uintptr_t>(process_mask)));
	}
	SYSTEM_INFO info {};
	GetSystemInfo(&info);
	return info.dwNumberOfProcessors > 0 ? static_cast<unsigned>(info.dwNumberOfProcessors) : 1u;
#else
	cpu_set_t usable;
	CPU_ZERO(&usable);
	if (sched_getaffinity(0, sizeof(usable), &usable) != 0) return 1;
	return std::max(1, CPU_COUNT(&usable));
#endif
}

std::string DeviceSignature(const vk::PhysicalDeviceProperties& properties) {
	std::string uuid;
	char        byte[3];
	for (const auto value: properties.pipelineCacheUUID) {
		std::snprintf(byte, sizeof(byte), "%02x", static_cast<unsigned>(value));
		uuid += byte;
	}
	char ids[32];
	std::snprintf(ids, sizeof(ids), "%08x:%08x:%08x:", properties.vendorID, properties.deviceID, properties.driverVersion);
	return ids + uuid;
}

unsigned EnvCount(const char* name, unsigned fallback) {
	const char* value = std::getenv(name);
	const int   count = value != nullptr ? std::atoi(value) : 0;
	return count > 0 ? static_cast<unsigned>(count) : fallback;
}

void ObserveBinaryKey(uint64_t hash, bool compute) {
	std::lock_guard lock(g_binary_keys_mutex);
	g_binary_keys.insert(hash);
	if (compute) g_compute_binary_keys.insert(hash);
}

VKAPI_ATTR VkResult VKAPI_CALL RecordPipelineKey(VkDevice device, const VkPipelineCreateInfoKHR* info,
                                                VkPipelineBinaryKeyKHR* key) {
	const auto result = g_get_pipeline_key(device, info, key);
	if (info != nullptr) {
		std::lock_guard lock(g_binary_keys_mutex);
		if (result == VK_SUCCESS && key->keySize != 0 && key->keySize <= sizeof(key->key)) {
			const auto hash = XXH3_64bits(key->key, key->keySize);
			g_binary_keys.insert(hash);
			const auto* create = static_cast<const VkBaseInStructure*>(info->pNext);
			if (create != nullptr && create->sType == VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO)
				g_compute_binary_keys.insert(hash);
		} else {
			g_binary_key_failed = true;
		}
	}
	return result;
}

struct DriverComputeTiming {
	uint64_t calls = 0;
	uint64_t successful = 0;
	std::chrono::steady_clock::duration waited {};
	std::chrono::steady_clock::duration duration {};
	std::chrono::steady_clock::duration longest {};

	void Record(VkResult result, std::chrono::steady_clock::duration queue_time,
	            std::chrono::steady_clock::duration driver_time) {
		calls++;
		successful += result == VK_SUCCESS;
		waited += queue_time;
		duration += driver_time;
		longest = std::max(longest, driver_time);
	}

	void Report(const char* route) const {
		const auto millis = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };
		std::fprintf(stderr,
		             "kyty_precache: compute_%s calls=%llu success=%llu queue_ms=%.1f driver_ms=%.1f longest_ms=%.1f\n",
		             route, static_cast<unsigned long long>(calls), static_cast<unsigned long long>(successful),
		             millis(waited), millis(duration), millis(longest));
	}
};

DriverComputeTiming g_lookup_time;
DriverComputeTiming g_create_time;

bool IsCachedComputeCall(const VkComputePipelineCreateInfo& info) {
	if ((info.flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0) {
		return true;
	}
	for (const auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next != nullptr; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR) {
			return reinterpret_cast<const VkPipelineBinaryInfoKHR*>(next)->binaryCount != 0;
		}
	}
	return false;
}

void NoteFinishedPipelinesLocked(VkResult result, uint32_t count) {
	if (result != VK_SUCCESS) return;
	const auto previous = g_finished_pipelines;
	g_finished_pipelines += count;
	if (previous / 32 != g_finished_pipelines / 32) {
		std::fprintf(stderr, "kyty_precache: %llu compute pipelines ready, limit %u\n",
		             static_cast<unsigned long long>(g_finished_pipelines), g_jobs_limit);
	}
}

VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                      const VkComputePipelineCreateInfo* infos,
                                                      const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
	const auto asked  = std::chrono::steady_clock::now();
	const bool lookup = count == 0 || std::ranges::all_of(std::span(infos, count), IsCachedComputeCall);
	if (lookup) {
		const auto result   = g_create_compute_pipelines(device, cache, count, infos, allocator, pipelines);
		const auto finished = std::chrono::steady_clock::now();
		Libs::Graphics::RecordPipelineDriverDuration(finished - asked);
		{
			std::lock_guard lock(g_jobs_mutex);
			g_lookup_time.Record(result, std::chrono::steady_clock::duration::zero(), finished - asked);
			NoteFinishedPipelinesLocked(result, count);
		}
		return result;
	}
	{
		std::unique_lock lock(g_jobs_mutex);
		g_jobs_available.wait(lock, [] {
			if (g_four_job_marker && g_jobs_limit > 4 && access(g_four_job_marker, F_OK) == 0) g_jobs_limit = 4;
			return g_jobs_active < g_jobs_limit;
		});
		++g_jobs_active;
		g_jobs_peak = std::max(g_jobs_peak, g_jobs_active);
	}
	const auto admitted = std::chrono::steady_clock::now();
	const auto result   = g_create_compute_pipelines(device, cache, count, infos, allocator, pipelines);
	const auto finished = std::chrono::steady_clock::now();
	Libs::Graphics::RecordPipelineDriverDuration(finished - admitted);
	{
		std::lock_guard lock(g_jobs_mutex);
		--g_jobs_active;
		g_create_time.Record(result, admitted - asked, finished - admitted);
		NoteFinishedPipelinesLocked(result, count);
	}
	g_jobs_available.notify_one();
	return result;
}
}

namespace Loader {
bool SystemContentParamSfoGetString(const char* name, std::string* value) {
	if (std::strcmp(name, "TITLE_ID") == 0) {
		*value = g_title;
		return true;
	}
	if (std::strcmp(name, "APP_VER") == 0) {
		*value = g_version;
		return true;
	}
	return false;
}
bool SystemContentParamSfoGetString(const char* name, char* value, size_t value_size) {
	std::string text;
	if (!SystemContentParamSfoGetString(name, &text) || text.size() + 1 > value_size) return false;
	std::memcpy(value, text.c_str(), text.size() + 1);
	return true;
}
}

unsigned int std::thread::hardware_concurrency() noexcept {
	return EnvCount("KYTY_PRECACHE_CPUS", UsableCpus());
}

extern "C" void GuestThreadStackMappings_nid_no_patch(std::uintptr_t, std::uintptr_t, void (*)(void*, std::uintptr_t, std::uintptr_t),
                                                      void*) {}
extern "C" void GuestDeliveryHold_nid_no_patch() {}
extern "C" void GuestDeliveryRelease_nid_no_patch() {}
extern "C" void KernelPauseGuestClock_nid_no_patch() {}
extern "C" void KernelResumeGuestClock_nid_no_patch() {}

namespace Loader::GuestOodle {
bool Decompress(std::span<const uint8_t>, std::span<uint8_t>, const std::stop_token&) {
	return false;
}
}

namespace Libs::LibKernel::FileSystem {
std::filesystem::path GetRealFilename(const std::string&) {
	return {};
}
}

namespace Libs::Vr {
void OpenXrAppendExtensions(std::vector<const char*>&, const std::vector<vk::ExtensionProperties>&, bool) {}
}

namespace Libs::Graphics {
void ShowPrecompileNotice(const PrecompileNotice&) {}
void HidePrecompileNotice() {}
void ShowManifestProgress(const ManifestProgress&) {}
void HideManifestProgress() {}
bool ManifestProgressVisible() noexcept { return false; }

struct PipelineCacheTestAccess {
	static PipelineCache::ManifestBacklog Backlog(const PipelineCache& cache) { return cache.GetManifestBacklog(true); }
	static void Progress(PipelineCache& cache) { cache.ManifestProgress(true); }
	static std::vector<const ShaderModule*> ComputeModules(PipelineCache& cache, bool requested_only) {
		std::vector<const ShaderModule*> modules;
		const auto add = [&](const ShaderModule& module) {
			for (const ShaderModule* candidate: {&module, module.plain.get()}) {
				if (candidate != nullptr && candidate->info.stage == ShaderType::Compute &&
			    (!requested_only || std::atomic_ref<bool>(candidate->pipeline_requested).load(std::memory_order_relaxed))) {
					modules.push_back(candidate);
				}
			}
		};
		while (cache.m_program_lock.flag.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
		for (const auto& [key, program]: cache.m_program_cache) {
			for (const auto& module: program.modules) add(module);
		}
		for (const auto& [key, variants]: cache.m_table_programs) {
			for (const auto& variant: variants) {
				if (variant.module) add(*variant.module);
			}
		}
		cache.m_program_lock.flag.clear(std::memory_order_release);
		return modules;
	}
};
}

namespace {
using namespace Libs::Graphics;

struct NoImageHeap final: ShaderRecompiler::IR::ImageHeapSource {
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest&, ShaderRecompiler::IR::ImageHeapView&) override { return false; }
};

template <typename Backlog>
void ReportProgress(unsigned second, const Backlog& backlog, const Common::HostStats& stats) {
	const auto row = fmt::format(
	    "precook-progress {{\"seconds\":{},\"compute\":[{},{}],\"graphics\":[{},{}],\"pipelines\":[{},{}],"
	    "\"queued\":{},\"running\":{},\"workers\":{},\"scanning\":{},\"memory_paused\":{},\"failures\":{},"
	    "\"system_cores\":{},\"system_cpu\":{:.1f},\"process_cpu\":{:.1f},\"ram_total\":{},\"ram_free\":{},\"process_ram\":{}}}\n",
	    second, backlog.compute_done, backlog.compute_total,
	    backlog.modules_done - std::min(backlog.modules_done, backlog.compute_done),
	    backlog.modules_total - backlog.compute_total, backlog.pipelines_done, backlog.pipelines_total,
	    static_cast<uint64_t>(backlog.modules) + backlog.pipelines, backlog.running, backlog.threads,
	    backlog.scanning, backlog.memory_paused, backlog.failures,
	    stats.logical_cores, stats.system_cpu_percent.value_or(0), stats.process_cpu_percent.value_or(0),
	    stats.system_memory_total.value_or(0), stats.system_free.value_or(0), stats.process_memory.value_or(0));
	std::fputs(row.c_str(), stderr);
	std::fflush(stderr);
}

bool IsShaderStoreFile(const std::string& name, const std::string& title) {
	std::string_view view(name);
	if (view.ends_with(".idx")) view.remove_suffix(4);
	if (!view.ends_with(".shaders")) return false;
	view.remove_suffix(8);
	if (view == title) return true;
	if (view.size() != title.size() + 17 || !view.starts_with(title) || view[title.size()] != '.') return false;
	const std::string_view hex = view.substr(title.size() + 1);
	return std::all_of(hex.begin(), hex.end(), [](unsigned char c) {
		return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
	});
}

bool HasComputeProbeInputs(const std::filesystem::path& manifest_dir = {}) {
	const auto directory = std::filesystem::path("_PipelineCache");
	const auto scan_dir  = manifest_dir.empty() ? directory : manifest_dir;
	const auto stem      = g_title + "_" + g_version;
	const auto manifest  = scan_dir / (stem + ".shared.kpm");
	const auto code      = directory / (stem + ".code");
	const auto use_file   = scan_dir / (stem + ".use");
	const auto order_file = scan_dir / (stem + ".order");
	std::error_code error;
	for (std::filesystem::directory_iterator it(scan_dir, error), end; !error && it != end; it.increment(error)) {
		const auto& path = it->path();
		if (path != manifest && path != (scan_dir / (stem + ".code")) && path != use_file && path != order_file &&
		    !IsShaderStoreFile(path.filename().string(), g_title)) {
			return false;
		}
	}
	if (error || !std::filesystem::is_regular_file(code, error)) return false;
	std::ifstream input(manifest);
	std::string line;
	if (!std::getline(input, line) || line != "# kyty pipeline manifest v1") return false;
	bool has_compute = false;
	while (std::getline(input, line)) {
		if (line.empty()) continue;
		const auto stage = line.find(' ', 2);
		if (!line.starts_with("M ") || stage == std::string::npos || line.compare(stage + 1, 3, "cs ") != 0) return false;
		has_compute = true;
	}
	return input.eof() && has_compute;
}
using BinaryFiles = std::map<std::string, std::pair<uintmax_t, std::filesystem::file_time_type>>;

BinaryFiles ListBinaryFiles(const std::filesystem::path& directory) {
	BinaryFiles     files;
	std::error_code error;
	for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
		std::error_code stat;
		if (it->path().extension() != ".bin" || !it->is_regular_file(stat)) continue;
		const auto size = it->file_size(stat);
		if (stat) continue;
		const auto time = it->last_write_time(stat);
		if (!stat) files[it->path().filename().string()] = {size, time};
	}
	return files;
}

size_t ChangedFiles(const BinaryFiles& before, const BinaryFiles& after) {
	size_t changed = 0;
	for (const auto& [name, state]: after) {
		const auto found = before.find(name);
		if (found == before.end() || found->second != state) changed++;
	}
	return changed;
}

bool PrunePipelineBinaries(const std::filesystem::path& directory, uint64_t device_key,
                           std::filesystem::file_time_type started) {
	const auto prefix = fmt::format("{:016x}-", device_key);
	std::vector<std::filesystem::path> obsolete;
	std::vector<std::pair<std::filesystem::path, bool>> kept;
	std::vector<std::filesystem::path> records;
	std::error_code error;
	for (const auto key: g_binary_keys) {
		if (!std::filesystem::is_regular_file(directory / fmt::format("{}{:016x}.bin", prefix, key), error)) return false;
	}
	for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
		const auto name = it->path().filename().string();
		const bool record = name.ends_with(".rec");
		if (!name.starts_with(prefix) || (!record && !name.ends_with(".bin")) || name.size() != prefix.size() + 20) continue;
		uint64_t key = 0;
		if (!ManifestText::ParseNumber(std::string_view(name).substr(prefix.size(), 16), key, 16)) continue;
		if (!it->is_regular_file(error) || error) {
			if (error) return false;
			continue;
		}
		const bool old = it->last_write_time(error) < started;
		if (error) return false;
		if (record) {
			if (old) records.push_back(it->path());
		} else if (g_binary_keys.contains(key) || !old) {
			kept.emplace_back(it->path(), g_binary_keys.contains(key));
		} else {
			obsolete.push_back(it->path());
		}
	}
	if (error) return false;
	std::set<std::string> referenced;
	for (const auto& [path, live]: kept) {
		const auto names = ComputeBinaryRecordNames(path);
		if (!names && live) return false;
		if (names) referenced.insert(names->begin(), names->end());
	}
	size_t removed = 0;
	for (const auto& path: obsolete) {
		removed += std::filesystem::remove(path, error);
		if (error) return false;
	}
	size_t unused = 0;
	for (const auto& path: records) {
		if (referenced.contains(path.filename().string())) continue;
		unused += std::filesystem::remove(path, error);
		if (error) return false;
	}
	std::fprintf(stderr,
	             "kyty_precache: retained %zu pipeline keys and %zu shared records, removed %zu stale binary files and "
	             "%zu unused records\n",
	             g_binary_keys.size(), referenced.size(), removed, unused);
	return true;
}

size_t CreateEach(GraphicContext& graphics, const std::vector<const ShaderModule*>& modules, unsigned threads,
                  ComputePipelineCacheMode mode) {
	std::atomic<size_t> next {0};
	std::atomic<size_t> failed {0};
	std::atomic<size_t> done {0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < threads; t++) {
		pool.emplace_back([&] {
			for (size_t i = next++; i < modules.size() && g_signal.load(std::memory_order_relaxed) == 0; i = next++) {
				PipelineCache::Pipeline pipeline;
				const auto result = CreateComputePipeline(graphics, pipeline, *modules[i], nullptr, mode);
				const bool ok = mode == ComputePipelineCacheMode::Lookup
				                    ? result == vk::Result::ePipelineCompileRequired && !pipeline.pipeline
				                    : result == vk::Result::eSuccess && pipeline.pipeline;
				if (!ok) failed++;
				MemoryTelemetry::Destroy(graphics.device, pipeline.pipeline);
				graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
				graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
				graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
				done++;
			}
		});
	}
	for (auto& thread: pool) thread.join();
	return failed + (modules.size() - done);
}

bool EnsureComputeBinaries(GraphicContext& graphics, PipelineCache& cache, unsigned workers, uint64_t device_key,
                           bool probe) {
	const auto& directory = graphics.compute_pipeline_binary_directory;
	if (!PipelineBinariesUsable(graphics)) {
		std::fprintf(stderr, "kyty_precache: compute pipeline binaries unavailable\n");
		return false;
	}
	std::vector<const ShaderModule*> modules;
	for (const auto* module: PipelineCacheTestAccess::ComputeModules(cache, !probe)) modules.push_back(module);
	const unsigned threads = std::max(1u, std::min(workers, 6u));
	if (probe) {
		std::error_code error;
		const bool exists = std::filesystem::exists(directory, error);
		if (error || (exists && !std::filesystem::is_empty(directory, error))) return false;
		const auto failed = CreateEach(graphics, modules, threads, ComputePipelineCacheMode::Lookup);
		std::fprintf(stderr, "kyty_precache: probed %zu compute recipes, %zu failed\n", modules.size(), failed);
		return failed == 0 && !g_binary_key_failed;
	}
	const auto     before  = ListBinaryFiles(directory);
	const auto     start   = std::chrono::steady_clock::now();
	const size_t   failed  = CreateEach(graphics, modules, threads, ComputePipelineCacheMode::Full);
	const auto     written = ListBinaryFiles(directory);
	const size_t   check_failed = failed == 0 ? CreateEach(graphics, modules, threads, ComputePipelineCacheMode::Full) : 0;
	const auto     after   = ListBinaryFiles(directory);
	const size_t   changed = ChangedFiles(written, after);
	size_t missing = 0;
	{
		std::lock_guard lock(g_binary_keys_mutex);
		for (const auto key: g_compute_binary_keys) {
			missing += !after.contains(fmt::format("{:016x}-{:016x}.bin", device_key, key));
		}
	}
	const bool complete = g_signal.load(std::memory_order_relaxed) == 0 && failed == 0 && check_failed == 0 && changed == 0 &&
	                      missing == 0;
	std::fprintf(stderr,
	             "kyty_precache: compute binaries: %zu compute pipelines, %zu files before, %zu written now, %zu failed, "
	             "check: %zu failed, %zu files still changing, %zu missing, %.1f s: %s\n",
	             modules.size(), before.size(), ChangedFiles(before, written), failed, check_failed, changed, missing,
	             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
	             complete ? "compute binaries complete" : "compute binaries incomplete");
	return complete;
}

int InventoryShaders(const char* assets, const char* destination, std::span<char*> input_images, uint32_t threads) {
	std::error_code error;
	const auto root = std::filesystem::canonical(assets, error);
	if (error || !std::filesystem::is_directory(root, error)) {
		std::fprintf(stderr, "kyty_precache: inventory requires a readable assets directory\n");
		return 66;
	}
	size_t symlinks = 0;
	std::error_code walk_error;
	for (std::filesystem::recursive_directory_iterator it(root, std::filesystem::directory_options::none, walk_error), end;
	     !walk_error && it != end; it.increment(walk_error)) {
		std::error_code link_error;
		if (it->is_symlink(link_error) && !link_error) {
			symlinks++;
		}
	}
	if (symlinks != 0) {
		std::fprintf(stderr,
		             "kyty_precache: %s contains %zu symbolic link(s); inventory skips links inside the assets tree, "
		             "pass the real assets directory instead\n",
		             root.string().c_str(), symlinks);
		return 66;
	}
	std::vector<std::filesystem::path> images;
	for (const auto* image: input_images) {
		auto path = std::filesystem::canonical(image, error);
		if (error || !std::filesystem::is_regular_file(path, error)) {
			std::fprintf(stderr, "kyty_precache: inventory image must be a readable file\n");
			return 66;
		}
		if (std::mismatch(root.begin(), root.end(), path.begin(), path.end()).first != root.end() &&
		    std::ranges::find(images, path) == images.end()) {
			images.push_back(std::move(path));
		}
	}
	const auto output = std::filesystem::weakly_canonical(destination, error);
	if (error || std::mismatch(root.begin(), root.end(), output.begin(), output.end()).first == root.end() ||
	    !std::filesystem::create_directory(output, error)) {
		std::fprintf(stderr, "kyty_precache: inventory requires a new output directory outside the assets directory\n");
		return 73;
	}
	const auto code_path = output / "shaders.code";
	const auto creation_path = output / "creation-records.bin";
	const auto shipped_path = output / "shipped.kpm";
	const auto report_path = output / "report.json";
	const auto order_path = output / "shader-order.txt";
	std::ofstream code_store(code_path, std::ios::binary);
	std::ofstream creation_records(creation_path, std::ios::binary);
	std::ofstream shipped_recipes(shipped_path, std::ios::binary);
	std::ofstream report(report_path);
	std::ofstream shader_order(order_path, std::ios::binary);
	const bool written = code_store && creation_records && shipped_recipes && report && shader_order &&
	                     WriteShaderInventory(root, images, code_store, creation_records, shipped_recipes, report,
	                                          threads, &shader_order);
	code_store.close();
	creation_records.close();
	shipped_recipes.close();
	report.close();
	shader_order.close();
	if (written && code_store && creation_records && shipped_recipes && report && shader_order) return 0;
	std::filesystem::remove(code_path, error);
	std::filesystem::remove(creation_path, error);
	std::filesystem::remove(shipped_path, error);
	std::filesystem::remove(report_path, error);
	std::filesystem::remove(order_path, error);
	std::filesystem::remove(output, error);
	std::fprintf(stderr, "kyty_precache: failed to write shader inventory\n");
	return 74;
}

bool ParsePositiveCount(std::string_view text, unsigned& value) {
	if (text.empty()) return false;
	unsigned parsed = 0;
	for (const char ch: text) {
		if (ch < '0' || ch > '9') return false;
		parsed = parsed * 10u + static_cast<unsigned>(ch - '0');
		if (parsed > 1024u) return false;
	}
	if (parsed == 0u) return false;
	value = parsed;
	return true;
}

}

int PrepareComputeRecipe(const char* signatures, const char* function_path, bool maintenance8);

static int PrecacheMain(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "--inventory") == 0) {
		int first = 2;
		uint32_t threads = 0;
		if (argc > first && std::strncmp(argv[first], "--jobs=", 7) == 0) {
			char* end = nullptr;
			const auto value = std::strtoul(argv[first] + 7, &end, 10);
			if (end == argv[first] + 7 || *end != '\0' || value == 0 || value > 1024) {
				std::fprintf(stderr, "kyty_precache: --jobs needs a count from 1 to 1024\n");
				return 64;
			}
			threads = static_cast<uint32_t>(value);
			first++;
		}
		if (argc >= first + 2) {
			return InventoryShaders(argv[first], argv[first + 1], {argv + first + 2, static_cast<size_t>(argc - first - 2)}, threads);
		}
		std::fprintf(stderr, "usage: kyty_precache --inventory [--jobs=N] <assets-directory> <new-output-directory> [image ...]\n");
		return 64;
	}
	if (argc > 1 && std::strcmp(argv[1], "--prepare-compute") == 0) {
		const char* functions    = nullptr;
		bool        maintenance8 = false;
		int         next         = 2;
		while (argc > next) {
			if (std::strncmp(argv[next], "--functions=", 12) == 0) {
				functions = argv[next++] + 12;
			} else if (std::strcmp(argv[next], "--maintenance8") == 0) {
				maintenance8 = true;
				next++;
			} else {
				break;
			}
		}
		if (argc > next + 1) return 64;
		return PrepareComputeRecipe(argc == next + 1 ? argv[next] : nullptr, functions, maintenance8);
	}
	if (argc < 4) {
		std::fprintf(stderr, "usage: kyty_precache <work directory> <title id> <version> [seconds=3600] "
		                     "[--modules-only] [--exclude-device signature] [--expected-device signature] "
		                     "[--compute-binaries] [--compute-binaries-best-effort] [--binary-index] "
		                     "[--compute-key-probe] [--prune-binaries] "
		                     "[--manifest-dir dir] [--workers N] [--driver-jobs N]\n");
		return 64;
	}
	const char* excluded_device = nullptr;
	const char* expected_device = nullptr;
	const char* manifest_dir = nullptr;
	bool modules_only = false;
	bool compute_binaries = false;
	bool compute_binaries_best_effort = false;
	bool binary_index = false;
	bool compute_key_probe = false;
	bool prune_binaries = false;
	unsigned cli_workers = 0;
	unsigned cli_driver_jobs = 0;
	int limit = 3600;
	int arg = 4;
	if (arg < argc && argv[arg][0] != '-') limit = std::atoi(argv[arg++]);
	for (; arg < argc; arg++) {
		const std::string_view option = argv[arg];
		if (option == "--modules-only") {
			modules_only = true;
		} else if (option == "--compute-binaries") {
			compute_binaries = true;
		} else if (option == "--compute-binaries-best-effort") {
			compute_binaries_best_effort = true;
		} else if (option == "--binary-index") {
			binary_index = true;
		} else if (option == "--compute-key-probe") {
			compute_key_probe = true;
		} else if (option == "--prune-binaries") {
			prune_binaries = true;
			binary_index = true;
		} else if (option == "--workers" || option.starts_with("--workers=")) {
			const std::string_view raw = option.starts_with("--workers=")
			                                 ? option.substr(10)
			                                 : (arg + 1 < argc ? std::string_view(argv[++arg]) : std::string_view {});
			if (!ParsePositiveCount(raw, cli_workers)) {
				std::fprintf(stderr, "kyty_precache: --workers needs a count from 1 to 1024\n");
				return 64;
			}
		} else if (option == "--driver-jobs" || option.starts_with("--driver-jobs=")) {
			const std::string_view raw = option.starts_with("--driver-jobs=")
			                                 ? option.substr(14)
			                                 : (arg + 1 < argc ? std::string_view(argv[++arg]) : std::string_view {});
			if (!ParsePositiveCount(raw, cli_driver_jobs)) {
				std::fprintf(stderr, "kyty_precache: --driver-jobs needs a count from 1 to 1024\n");
				return 64;
			}
		} else if (option == "--manifest-dir" || option.starts_with("--manifest-dir=")) {
			const char* value = option.starts_with("--manifest-dir=")
			                        ? argv[arg] + 15
			                        : (arg + 1 < argc ? argv[++arg] : nullptr);
			if (value == nullptr || *value == '\0') {
				std::fprintf(stderr, "kyty_precache: --manifest-dir needs a directory path\n");
				return 64;
			}
			manifest_dir = value;
		} else if (option == "--exclude-device" && arg + 1 < argc) {
			excluded_device = argv[++arg];
		} else if (option == "--expected-device" && arg + 1 < argc) {
			expected_device = argv[++arg];
		} else {
			std::fprintf(stderr, "kyty_precache: unknown or incomplete option %s\n", argv[arg]);
			return 64;
		}
	}
	if (limit <= 0 || (modules_only && (compute_binaries || compute_binaries_best_effort || binary_index)) ||
	    (compute_key_probe && (modules_only || compute_binaries || compute_binaries_best_effort || binary_index))) {
		return 64;
	}
	std::filesystem::path resolved_manifest_dir;
	if (manifest_dir != nullptr) {
		std::error_code dir_ec;
		resolved_manifest_dir = std::filesystem::absolute(Common::PathFromUtf8(manifest_dir), dir_ec);
		if (dir_ec || !std::filesystem::is_directory(resolved_manifest_dir, dir_ec)) {
			std::fprintf(stderr, "kyty_precache: --manifest-dir does not exist: %s\n", manifest_dir);
			return 64;
		}
	}
	g_title   = argv[2];
	g_version = argv[3];
#ifdef _WIN32
	if (_chdir(argv[1]) != 0) {
#else
	if (chdir(argv[1]) != 0) {
#endif
		std::perror(argv[1]);
		return 2;
	}
	if (compute_key_probe && !HasComputeProbeInputs(resolved_manifest_dir)) {
		std::fprintf(stderr, "kyty_precache: key probe requires code and a compute-only manifest in the probe cache\n");
		return 65;
	}
#ifdef _WIN32
	::signal(SIGTERM, OnStopSignal);
	::signal(SIGINT, OnStopSignal);
#else
	struct sigaction stop {};
	stop.sa_handler = OnStopSignal;
	stop.sa_flags = SA_RESETHAND;
	sigemptyset(&stop.sa_mask);
	sigaction(SIGTERM, &stop, nullptr);
	sigaction(SIGINT, &stop, nullptr);
#endif
	const char* driver_cache_path = std::getenv("__GL_SHADER_DISK_CACHE_PATH");
	const char* driver_cache_app  = std::getenv("__GL_SHADER_DISK_CACHE_APP_NAME");
	const char* driver_cache_on   = std::getenv("__GL_SHADER_DISK_CACHE");
	const bool  keep_driver_cache = driver_cache_path != nullptr && *driver_cache_path != '\0' &&
	                               driver_cache_app != nullptr && *driver_cache_app != '\0' &&
	                               (driver_cache_on == nullptr || std::strcmp(driver_cache_on, "0") != 0);
	if (keep_driver_cache) {
#ifdef _WIN32
		if (_putenv_s("DISPLAY", "") != 0 || _putenv_s("XAUTHORITY", "") != 0) {
#else
		if (unsetenv("DISPLAY") != 0 || unsetenv("XAUTHORITY") != 0) {
#endif
			std::perror("kyty_precache: could not clear DISPLAY for the shared NVIDIA shader disk cache");
			return 3;
		}
		std::fprintf(stderr, "kyty_precache: driver disk cache %s, application %s\n", driver_cache_path, driver_cache_app);
#ifdef _WIN32
	} else if (_putenv_s("__GL_SHADER_DISK_CACHE", "0") != 0) {
#else
	} else if (setenv("__GL_SHADER_DISK_CACHE", "0", 1) != 0) {
#endif
		std::perror("kyty_precache: could not disable the NVIDIA shader disk cache");
		return 3;
	} else {
		std::fprintf(stderr, "kyty_precache: driver disk cache off\n");
	}
	Common::InitializeThreads();
	KytyShim::StartRuntime();
	const auto shader_store = ShaderStorePath();
	if (prune_binaries && (shader_store.empty() || std::filesystem::exists(shader_store))) {
		std::fprintf(stderr, "kyty_precache: pruning requires replay into a fresh shader store\n");
		return 65;
	}
	GraphicContext graphics;
	std::string error;
	if (!CreatePrecacheVulkan(graphics, error)) {
		std::fprintf(stderr, "kyty_precache: %s\n", error.c_str());
		return 3;
	}
	const char* rebuild_vulkan = std::getenv("KYTY_PRECACHE_REBUILD_VULKAN");
	graphics.precache_rebuild_vulkan = rebuild_vulkan != nullptr && std::string_view(rebuild_vulkan) == "1";
	if (!resolved_manifest_dir.empty()) {
		graphics.precache_manifest_dir = resolved_manifest_dir;
	}
	if (graphics.precache_rebuild_vulkan) {
		std::fputs("kyty_precache: populating the explicit Vulkan cache through pipeline creation\n", stderr);
	}
	const auto& properties     = graphics.GetPhysicalDeviceProperties();
	const auto  base_signature = DeviceSignature(properties);
	const auto  signature      = SplitDescriptorSets(graphics) ? base_signature + ":sets3" : base_signature;
	const auto  driver_id      = static_cast<uint32_t>(graphics.driver_id);
	const auto  device_key     = ComputeBinaryDeviceKeyHash(graphics);
	std::fprintf(stderr, "kyty_precache: device key %016llx, signature %s, driver id %u\n",
	             static_cast<unsigned long long>(device_key), signature.c_str(), driver_id);
	if (expected_device) {
		const std::string_view expected(expected_device);
		const bool             has_suffix = expected.ends_with(":sets3");
		if (has_suffix ? signature != expected : base_signature != expected) {
			std::fprintf(stderr, "kyty_precache: device signature %s differs from the game's %s\n", signature.c_str(),
			             expected_device);
			std::fflush(stderr);
			std::_Exit(12);
		}
	}
	if (excluded_device &&
	    ("KytyPC2:" + signature == excluded_device || "KytyPC2:" + base_signature == excluded_device)) {
		std::fprintf(stderr, "kyty_precache: batch contains quarantined compute programs for this device\n");
		return 77;
	}
	KytyShim::ReportNativeRayTracing(graphics);
	if (compute_key_probe) static_cast<void>(ProbeFloatMinMax(graphics));
	constexpr unsigned DefaultDriverJobs = 4;
#ifdef _WIN32
	constexpr int MaxLegacyDriverJobs = 12;
#else
	constexpr int MaxLegacyDriverJobs = 6;
#endif
	const unsigned cpus = UsableCpus();
	const auto threads = std::min(cpus, std::max(1u, std::thread::hardware_concurrency() / 2));
	const bool amd_proprietary = graphics.driver_id == vk::DriverId::eAmdProprietary;
	const unsigned env_workers = EnvCount("KYTY_PRECACHE_WORKERS", 0);
	const auto* legacy_jobs = std::getenv("KYTY_PRECACHE_DRIVER_JOBS");
	const unsigned env_jobs = legacy_jobs
	                              ? static_cast<unsigned>(std::clamp(std::atoi(legacy_jobs), 1, MaxLegacyDriverJobs))
	                              : 0;
	const unsigned requested_driver_jobs = cli_driver_jobs != 0 ? cli_driver_jobs : env_jobs;
	const unsigned default_other_workers = std::min(threads, DefaultDriverJobs + 2u);
	const unsigned workers =
	    cli_workers != 0
	        ? std::min(cpus, cli_workers)
	        : (env_workers != 0
	               ? std::min(cpus, env_workers)
	               : (amd_proprietary
	                      ? std::min(cpus, std::max(DefaultDriverJobs, requested_driver_jobs))
	                      : std::min(cpus, std::max(default_other_workers, requested_driver_jobs))));
	g_jobs_limit = requested_driver_jobs != 0
	                   ? std::min(workers, requested_driver_jobs)
	                   : std::min(workers, DefaultDriverJobs);
	if (cli_workers == 0 && env_workers == 0 && requested_driver_jobs == 0 &&
	    (cpus > workers || cpus > g_jobs_limit)) {
		std::fprintf(stderr,
		             "kyty_precache: default concurrency cap workers=%u compute_driver_jobs=%u "
		             "(override with --workers / --driver-jobs)\n",
		             workers, g_jobs_limit);
	}
	g_four_job_marker = std::getenv("KYTY_PRECACHE_FOUR_JOB_MARKER");
	g_stop_marker     = std::getenv("KYTY_PRECACHE_STOP_MARKER");
	auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	g_create_compute_pipelines = dispatcher.vkCreateComputePipelines;
	dispatcher.vkCreateComputePipelines = CreateComputePipelines;
	if ((binary_index || compute_binaries || compute_binaries_best_effort || compute_key_probe) &&
	    graphics.compute_pipeline_binaries && dispatcher.vkGetPipelineKeyKHR) {
		g_get_pipeline_key = dispatcher.vkGetPipelineKeyKHR;
		dispatcher.vkGetPipelineKeyKHR = RecordPipelineKey;
		SetPipelineBinaryKeyObserver(&ObserveBinaryKey);
	}
	std::fprintf(stderr, "kyty_precache: GPU %s, store %s\n", properties.deviceName.data(), shader_store.string().c_str());
	std::fprintf(stderr, "kyty_precache: manifest workers=%u compute driver limit=%u\n", workers, g_jobs_limit);
	ShaderRecompiler::IR::ConfigureRecompiler();
	graphics.image_heap_layout = ImageHeap::CreateLayout(graphics);
	NoImageHeap heap;
	bool drained = false;
	bool completed = false;
	bool binaries_verified = !compute_binaries && !compute_binaries_best_effort && !compute_key_probe;
	bool binaries_ok       = !compute_binaries && !compute_key_probe;
	const auto started_writing = std::filesystem::file_time_type::clock::now();
	const auto start = std::chrono::steady_clock::now();
	{
		MasterSemaphore timeline(graphics);
		DescriptorHeap descriptors(graphics, timeline);
		std::fprintf(stderr, "kyty_precache: run-time image tables: %u sampled images per dispatch\n", graphics.runtime_table_limit);
		PipelineCache cache(graphics, &heap, shader_store, !modules_only && !compute_key_probe,
		                    g_jobs_limit, workers, PipelineRetention::ReleaseSaved);
		std::fprintf(stderr, "kyty_precache: WarmUp done after %.1f s\n",
		             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		Common::HostStatsSampler stats;
		uint32_t idle = 0;
		bool draining = false;
		for (int second = 0; ; second++) {
			std::this_thread::sleep_for(std::chrono::seconds(1));
			if (g_stop_marker && g_signal.load(std::memory_order_relaxed) == 0 && access(g_stop_marker, F_OK) == 0) {
				g_signal.store(SIGINT, std::memory_order_relaxed);
			}
			if (!draining && (g_signal.load(std::memory_order_relaxed) != 0 || second >= limit)) {
				cache.StopManifestAdmission();
				draining = true;
			}
			const auto backlog = PipelineCacheTestAccess::Backlog(cache);
			const bool empty = backlog.modules == 0 && backlog.pipelines == 0 && backlog.running == 0 && !backlog.scanning;
			ReportProgress(static_cast<unsigned>(second), backlog, stats.Sample());
			if (second % 5 == 0 || empty || draining) {
				std::fprintf(stderr,
				             "kyty_precache: %d s, queued modules %u (compute %u), queued pipelines %u, running %u, scan %d, "
				             "modules done %llu, pipelines done %llu\n",
				             second, backlog.modules, backlog.compute_modules, backlog.pipelines, backlog.running,
				             backlog.scanning ? 1 : 0, static_cast<unsigned long long>(backlog.modules_done),
				             static_cast<unsigned long long>(backlog.pipelines_done));
			}
			if (draining && backlog.running == 0 && !backlog.scanning) break;
			idle = empty ? idle + 1 : 0;
			if (!draining && idle >= 3) {
				drained = true;
				completed = backlog.modules_total != 0 && cache.WaitForManifestCompletion(std::chrono::milliseconds(0));
				break;
			}
		}
		PipelineCacheTestAccess::Progress(cache);
		const bool want_binaries = compute_binaries || compute_binaries_best_effort;
		if (want_binaries && drained && g_signal.load(std::memory_order_relaxed) == 0) {
			if (compute_binaries_best_effort && !compute_binaries &&
			    (graphics.precache_rebuild_vulkan || !PipelineBinariesUsable(graphics))) {
				std::fprintf(stderr,
				             "kyty_precache: skipping best-effort compute pipeline binaries "
				             "(unavailable or rebuilding Vulkan cache)\n");
				binaries_ok = true;
			} else if (compute_binaries_best_effort && !compute_binaries) {
				binaries_verified = EnsureComputeBinaries(graphics, cache, workers, device_key, false);
				if (!binaries_verified) {
					std::fprintf(stderr,
					             "kyty_precache: warning: best-effort compute pipeline binaries incomplete; "
					             "continuing without failing the pass\n");
				}
				binaries_ok = true;
			} else {
				binaries_verified = EnsureComputeBinaries(graphics, cache, workers, device_key, false);
				binaries_ok       = binaries_verified;
			}
		} else if (compute_key_probe && completed && g_get_pipeline_key && g_signal.load(std::memory_order_relaxed) == 0) {
			binaries_verified = EnsureComputeBinaries(graphics, cache, workers, device_key, true);
			binaries_ok       = binaries_verified;
		}
		if (!compute_key_probe) {
			cache.Save();
			std::fprintf(stderr, "kyty_precache: saved after %.1f s\n",
			             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		}
	}
	static_cast<void>(graphics.device.waitIdle());
	if (graphics.image_heap_layout) graphics.device.destroyDescriptorSetLayout(graphics.image_heap_layout);
	graphics.device.destroy();
	graphics.instance.destroy();
	const int stopped = g_signal.load(std::memory_order_relaxed);
	const bool index_complete = stopped == 0 && completed && binaries_verified && device_key != 0 &&
	                            g_get_pipeline_key && !g_binary_key_failed && !g_binary_keys.empty();
	if (prune_binaries && (!index_complete ||
	                       !PrunePipelineBinaries(graphics.compute_pipeline_binary_directory, device_key,
	                                              started_writing))) {
		std::fprintf(stderr, "kyty_precache: could not prune pipeline binaries from a complete replay\n");
		binaries_ok = false;
	}
	if (compute_key_probe && (g_create_time.calls != 0 || g_lookup_time.calls != 0)) {
		std::fprintf(stderr, "kyty_precache: unexpected pipeline creation during key probe\n");
		binaries_ok = false;
	}
	if ((binary_index || compute_key_probe) && index_complete && binaries_ok) {
		std::fprintf(stderr, "kyty_precache: compute binary index %016llx %zu\n",
		             static_cast<unsigned long long>(device_key), g_binary_keys.size());
		for (const auto key: g_binary_keys) {
			std::fprintf(stderr, "kyty_precache: compute binary key %016llx-%016llx.bin\n",
			             static_cast<unsigned long long>(device_key), static_cast<unsigned long long>(key));
		}
	}
	g_lookup_time.Report("lookup");
	g_create_time.Report("create");
	std::fprintf(stderr, "kyty_precache: compute_driver_peak=%u\n", g_jobs_peak);
	std::fprintf(stderr, "kyty_precache: done\n");
	std::fflush(stderr);
	std::_Exit(stopped ? 128 + stopped : drained && binaries_ok && completed ? 0 : 124);
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
	std::vector<std::string> values;
	std::vector<char*>       arguments;
	values.reserve(argc);
	arguments.reserve(argc);
	for (int i = 0; i < argc; ++i) {
		const auto value = std::filesystem::path(argv[i]).u8string();
		values.emplace_back(value.begin(), value.end());
	}
	for (auto& value: values) arguments.push_back(value.data());
	return PrecacheMain(argc, arguments.data());
}
#else
int main(int argc, char** argv) { return PrecacheMain(argc, argv); }
#endif
