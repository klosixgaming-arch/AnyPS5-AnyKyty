#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbHistory.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace {

namespace Snapshot = Libs::Graphics::StallSnapshot;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_stall_snapshot: FAILED %s\n", what);
	g_failures++;
}

std::string Read(const std::string& path) {
	std::ifstream      in(path);
	std::ostringstream text;
	text << in.rdbuf();
	return text.str();
}

void Section(void* owner, std::FILE* file) {
	std::fprintf(file, "section of %s\n", static_cast<const char*>(owner));
}

namespace Crumbs = Libs::Graphics::GpuBreadcrumbs;
uintptr_t checkpoint;

VKAPI_ATTR void VKAPI_CALL Checkpoints(VkQueue, uint32_t* count, VkCheckpointDataNV* data) {
	if (data) {
		Check(*count == 2 && data[0].sType == VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, "checkpoint destination is initialized");
		data[0].stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		data[0].pCheckpointMarker = reinterpret_cast<void*>(checkpoint);
		data[1].stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
		data[1].pCheckpointMarker = reinterpret_cast<void*>(checkpoint - 1);
	}
	*count = 2;
}

int DeviceLost(const std::filesystem::path& directory, bool enabled, bool nv_only) {
	using namespace Libs::Graphics;
	setenv("KYTY_HANG_SNAPSHOT_DIR", directory.c_str(), 1);
	setenv("KYTY_GPU_BREADCRUMBS", enabled ? "1" : "0", 1);
	GraphicContext graphics;
	if (!enabled) {
		Crumbs::ReportDeviceLost(graphics, vk::Result::eErrorDeviceLost, "vkQueueSubmit", "work", 92);
		Check(!Crumbs::PerOperation() && !std::filesystem::exists(directory), "the disabled device-loss path leaves no report");
		return g_failures == 0 ? 0 : 1;
	}
	Crumbs::History history;
	const auto work = Crumbs::SubmissionSlot("work");
	const auto present = Crumbs::SubmissionSlot("present");
	const auto finished = history.Record(work, 39, "draw", 7, nullptr);
	const auto open = history.Record(work, 40, "dispatch", 11, nullptr);
	history.AddProgram(open, {ShaderType::Compute, 0xba5e, 0x1234, static_cast<uint8_t>(BvhPath::Empty)});
	std::array<Crumbs::Markers, 2> markers {};
	markers[work] = {40, open, finished};
	const auto mapped = nv_only ? std::span<const Crumbs::Markers>() : std::span<const Crumbs::Markers>(markers);
	if (!nv_only) history.Sample(mapped);
	const auto callback = history.Record(present, 40, "callback", 13, "flush");
	markers[present] = {40, callback, 0};
	for (unsigned i = 0; i < 32768; ++i) history.Record(work, 41, "callback", 12, "copy");
	history.Retire(work, 39);
	history.Retire(present, 40);
	Check(Crumbs::PerOperation() == enabled, "operation marker switch");
	graphics.queue = vk::Queue(reinterpret_cast<VkQueue>(uintptr_t{1}));
	graphics.checkpoints_enabled = true;
	checkpoint = uintptr_t{open} << 1;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkGetQueueCheckpointDataNV = Checkpoints;
	history.Report(graphics, vk::Result::eTimeout, "wait", "work", 90, mapped);
	Check(!std::filesystem::exists(directory), "a timeout does not create a device-loss file");
	history.Report(graphics, vk::Result::eErrorDeviceLost, "vkWaitSemaphores", "present", 91, mapped);
	std::thread second([&] { history.Report(graphics, vk::Result::eErrorDeviceLost, "vkQueueSubmit", "work", 92, mapped); });
	second.join();
	{
		size_t count = 0;
		if (std::filesystem::is_directory(directory)) {
			for (const auto& entry: std::filesystem::directory_iterator(directory)) {
				++count;
				const auto report = Read(entry.path().string());
				Check(report.starts_with("VK_ERROR_DEVICE_LOST call=vkWaitSemaphores scheduler=present tick=91"), "the first error is retained");
				Check(report.find("last begun, not finished: operation 2 scheduler=work tick=40 submission=11 type=dispatch CS=0x000000000000ba5e module=0x0000000000001234 bvh=empty") != std::string::npos,
				      "the open operation survives wrap of the former ring and retirement on a different scheduler");
				Check((report.find("sample steady_ms=") == std::string::npos) == nv_only, "the report keeps a pre-loss observation");
				if (!nv_only) Check(report.find("operation 3 (descriptor retired") != std::string::npos, "a signalled tick releases its descriptors");
				Check(report.find("checkpoint=begin operation 2 scheduler=work") != std::string::npos, "NV checkpoints resolve to the recorded operation");
			}
		}
		Check(count == 1, "only the first loss writes a file");
	}
	return g_failures == 0 ? 0 : 1;
}

}

int main(int argc, char** argv) {
	if (argc >= 2) {
		const auto directory = argc == 3 ? std::filesystem::path(argv[2]) :
		    std::filesystem::temp_directory_path() / ("kyty-device-lost-" + std::to_string(getpid()));
		const auto mode = std::string_view(argv[1]);
		const auto result = DeviceLost(directory, mode != "--device-lost-disabled", mode == "--device-lost-nv");
		if (argc == 2) std::filesystem::remove_all(directory);
		return result;
	}
	const auto directory = std::filesystem::temp_directory_path() / ("kyty-stall-snapshot-" + std::to_string(getpid()));
	std::filesystem::remove_all(directory);
	setenv("KYTY_HANG_SNAPSHOT_DIR", directory.c_str(), 1);
	Check(Snapshot::Enabled(), "the snapshot is on when its directory is set");

	const auto timeline = vk::Semaphore(reinterpret_cast<VkSemaphore>(uintptr_t {0x1000}));
	const auto binary   = vk::Semaphore(reinterpret_cast<VkSemaphore>(uintptr_t {0x2000}));
	const auto unknown  = vk::Semaphore(reinterpret_cast<VkSemaphore>(uintptr_t {0x3000}));
	Snapshot::Name(timeline, "the test binds", true);
	Snapshot::Name(binary, "the test acquisition", false);
	Check(Snapshot::Describe(timeline) == "the test binds", "a named semaphore is described by its name");
	Check(Snapshot::Timeline(timeline) && !Snapshot::Timeline(binary), "the kind of a named semaphore is kept");
	Check(Snapshot::Describe(unknown) == "semaphore 0x3000", "an unnamed semaphore is described by its handle");
	Check(!Snapshot::Timeline(unknown), "an unnamed semaphore is not read as a timeline");
	Snapshot::Name(timeline, "the renamed binds", true);
	Check(Snapshot::Describe(timeline) == "the renamed binds", "naming a semaphore again replaces its name");
	Snapshot::Forget(binary);
	Check(Snapshot::Describe(binary) == "semaphore 0x2000", "a forgotten semaphore loses its name");

	using Snapshot::Holder;
	Check(Snapshot::Classify(16186, 16187, 16185, 16186, 0.16) == Holder::Recording,
	      "a tick issued but still in vkQueueSubmit for a moment is held by the CPU side");
	Check(!Snapshot::GpuSide(Snapshot::Classify(16186, 16187, 16185, 16186, 0.16)), "a tick held by the CPU side is not a GPU stall");
	Check(Snapshot::Classify(15404, 15404, 15403, 0, 0) == Holder::NotIssued, "the open tick is not issued");
	Check(Snapshot::Classify(14420, 14421, 14420, 0, 0) == Holder::Gpu, "a submitted tick is the GPU's");
	Check(Snapshot::Classify(14420, 14421, 14419, 14420, 12.0) == Holder::Driver,
	      "a tick in vkQueueSubmit for more than 10 s is held by the driver");
	Check(Snapshot::GpuSide(Holder::Driver) && Snapshot::GpuSide(Holder::Gpu), "the driver and the GPU are on the GPU side");
	Check(Snapshot::Classify(14421, 14422, 14419, 14420, 12.0) == Holder::Driver,
	      "a later tick behind a submission stuck in the driver is held by the driver");
	Check(Snapshot::Classify(14420, 14421, 14419, 14418, 12.0) == Holder::Recording,
	      "a stale submission note does not blame the driver");
	constexpr uint64_t second = 1'000'000'000;
	Snapshot::StallWatch watch;
	Check(!watch.GpuStallSeconds(20 * second, 14'971'000'000), "a tick submitted 5.029 s ago can keep running");
	Check(!watch.GpuStallSeconds(24'970'999'999, 14'971'000'000), "the guard allows the full ten seconds");
	Check(watch.GpuStallSeconds(24'971'000'000, 14'971'000'000) == 10.0, "ten seconds since submission can report a stall");
	Snapshot::StallWatch wrapped;
	Check(!wrapped.GpuStallSeconds(20 * second, 0), "a missing submission timestamp starts observation");
	Check(!wrapped.GpuStallSeconds(30 * second - 1, 0), "a missing timestamp cannot shorten the grace period");
	Check(wrapped.GpuStallSeconds(30 * second, 0) == 10.0, "an evicted submission can still be reported");
	Check(watch.GpuStallSeconds(34'971'000'000, 0) == 20.0, "evicting a known submission keeps its age");

	Snapshot::CompileWait none;
	Snapshot::CompileWait one;
	one.count = 1;
	Check(Snapshot::Stuck(Holder::Recording, Snapshot::StuckPeriods, none), "a CPU hold of 60 s with no compile is stuck");
	Check(!Snapshot::Stuck(Holder::Recording, Snapshot::StuckPeriods, one), "a CPU hold during a compile is not stuck");
	Check(!Snapshot::Stuck(Holder::NotIssued, Snapshot::StuckPeriods - 1, none), "a CPU hold under 60 s is not stuck");
	Check(!Snapshot::Stuck(Holder::Gpu, Snapshot::StuckPeriods, none), "a GPU stall is never called a stuck CPU");

	const int first_compile  = 0;
	const int second_compile = 0;
	Check(Snapshot::LongestCompileWait().count == 0, "no compile wait at start");
	Snapshot::EnterCompileWait(&first_compile, "graphics-wait", 0x12);
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	Snapshot::EnterCompileWait(&second_compile, "compute-sync", 0x34);
	const auto longest = Snapshot::LongestCompileWait();
	Check(longest.count == 2, "two compile waits are counted");
	Check(longest.what != nullptr && std::string(longest.what) == "graphics-wait" && longest.hash == 0x12 && longest.seconds >= 0.04,
	      "the longest compile wait is the oldest");

	static const char owner[] = "the test scheduler";
	Snapshot::Register(const_cast<char*>(owner), "test section", &Section);

	Snapshot::NoteOperation(30, "draw", 0, 6);
	Snapshot::NoteOperation(40, "draw", 0, 7);
	Snapshot::NoteOperation(41, "dispatch", 0, 8);
	Snapshot::NoteOperation(42, "draw", 1, 9);
	Snapshot::NoteOperation(42, "draw", 1, 9);
	Snapshot::NoteOperation(42, "callback", 1, 10);

	int pipe_ends[2] = {-1, -1};
	Check(pipe(pipe_ends) == 0, "a pipe for a blocked thread");
	std::atomic<bool> reading {false};
	std::thread       reader([&] {
        reading.store(true);
        char byte = 0;
        (void)read(pipe_ends[0], &byte, 1);
	});
	while (!reading.load()) std::this_thread::yield();
	std::this_thread::sleep_for(std::chrono::milliseconds(100));

	Libs::Graphics::GraphicContext graphics;
	const auto path = Snapshot::Write(graphics, 42, 41, "[kyty] test verdict");
	Check(!path.empty() && std::filesystem::exists(path), "the snapshot is written into its directory");
	Check(std::filesystem::path(path).parent_path() == directory, "the snapshot lands in KYTY_HANG_SNAPSHOT_DIR");
	const auto text = Read(path);
	Check(text.starts_with("[kyty] test verdict\n"), "the snapshot starts with the verdict");
	Check(text.find("tick 42 awaited, the GPU is at 41") != std::string::npos, "the snapshot names the awaited tick");
	Check(text.find("== test section\nsection of the test scheduler\n") != std::string::npos, "a registered section is written");
	Check(text.find("tick 42 (unfinished): submissions 9 to 10") != std::string::npos, "the operations of the unfinished tick are grouped");
	Check(text.find("callback 1 draw 2") != std::string::npos, "the operations of a tick are counted by kind");
	Check(text.find("tick 41 (finished)") != std::string::npos, "the last finished tick is kept");
	Check(text.find("tick 30 (") == std::string::npos, "ticks long finished are left out of the grouping");
	Check(text.find("the driver does not report the heap budgets") != std::string::npos, "the heaps are reported");
	Check(text.find("== threads (") != std::string::npos, "the threads are listed");
	Check(text.find("read on pipe:") != std::string::npos, "a thread blocked in read names the pipe it reads");
	Check(text.find("writing this report") != std::string::npos, "the thread that writes the report is named as such");
	Check(text.find("== pipeline compile waits in progress: 2\ngraphics-wait 0x0000000000000012 for ") != std::string::npos,
	      "the compile waits in progress are listed");
	Snapshot::LeaveCompileWait(&first_compile);
	Snapshot::LeaveCompileWait(&second_compile);
	Check(Snapshot::LongestCompileWait().count == 0, "a compile wait that ended is forgotten");

	Check(write(pipe_ends[1], "x", 1) == 1, "the blocked thread is released");
	reader.join();
	close(pipe_ends[0]);
	close(pipe_ends[1]);

	Snapshot::Unregister(const_cast<char*>(owner));
	const auto again = Snapshot::Write(graphics, 43, 42, "[kyty] second verdict");
	Check(!again.empty() && again != path, "a second stall gets its own file");
	Check(Read(again).find("== test section") == std::string::npos, "an unregistered section is not written");

	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::QueueWait)) == "queue_wait", "wait kind names QueueWait");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::FenceWait)) == "fence_wait", "wait kind names FenceWait");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::CompileWait)) == "compile_wait", "wait kind names CompileWait");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::ResourceLock)) == "resource_lock", "wait kind names ResourceLock");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::SemaphoreWait)) == "semaphore_wait", "wait kind names SemaphoreWait");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::PresentWait)) == "present_wait", "wait kind names PresentWait");
	Check(std::string(Snapshot::WaitKindName(Snapshot::WaitKind::Custom)) == "custom", "wait kind names Custom");
	Check(Snapshot::ActiveThreadWaits().empty(), "no thread waits are active before entering a WaitScope");

	Snapshot::SetThreadWaitName("main-worker");
	{
		const Snapshot::WaitScope outer(Snapshot::WaitKind::QueueWait, "vkQueueSubmit", 0xabc1);
		auto                      waits = Snapshot::ActiveThreadWaits();
		Check(waits.size() == 1 && waits[0].kind == Snapshot::WaitKind::QueueWait &&
		          std::string(waits[0].detail) == "vkQueueSubmit" && waits[0].key == 0xabc1 &&
		          waits[0].thread_name == "main-worker" && waits[0].depth == 1,
		      "outer WaitScope records kind, detail, key, thread name, and depth 1");
		{
			const Snapshot::WaitScope inner(Snapshot::WaitKind::FenceWait, "vkWaitForFences", 0xdef2);
			waits = Snapshot::ActiveThreadWaits();
			Check(waits.size() == 1 && waits[0].kind == Snapshot::WaitKind::FenceWait &&
			          std::string(waits[0].detail) == "vkWaitForFences" && waits[0].key == 0xdef2 &&
			          waits[0].depth == 2,
			      "nested WaitScope overrides wait state and bumps depth to 2");
		}
		waits = Snapshot::ActiveThreadWaits();
		Check(waits.size() == 1 && waits[0].kind == Snapshot::WaitKind::QueueWait &&
		          std::string(waits[0].detail) == "vkQueueSubmit" && waits[0].key == 0xabc1 &&
		          waits[0].depth == 1,
		      "leaving nested WaitScope restores outer wait state cleanly");
	}
	Check(Snapshot::ActiveThreadWaits().empty(), "leaving outer WaitScope clears active wait");

	{
		std::atomic<bool> waiting {false};
		std::atomic<bool> release {false};
		std::thread       worker([&] {
            Snapshot::SetThreadWaitName("wait-worker");
            const Snapshot::WaitScope scope(Snapshot::WaitKind::SemaphoreWait, "semWait", 0x99);
            waiting.store(true, std::memory_order_release);
            while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
		});
		while (!waiting.load(std::memory_order_acquire)) std::this_thread::yield();
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		const auto wait_report = Snapshot::Write(graphics, 44, 43, "[kyty] wait verdict");
		const auto wait_text   = Read(wait_report);
		Check(wait_text.find("== thread waits: 1\n") != std::string::npos &&
		          wait_text.find("(wait-worker) semaphore_wait semWait 0x0000000000000099 depth 1 for ") != std::string::npos,
		      "snapshot Write reports active thread waits");
		release.store(true, std::memory_order_release);
		worker.join();
	}
	Check(Snapshot::ActiveThreadWaits().empty(), "thread exit reclaims wait slot");

	for (int batch = 0; batch < 10; ++batch) {
		std::vector<std::thread> workers;
		workers.reserve(16);
		for (int t = 0; t < 16; ++t) {
			workers.emplace_back([t, batch] {
				Snapshot::SetThreadWaitName("reclaim");
				const Snapshot::WaitScope outer(Snapshot::WaitKind::ResourceLock, "resLock", static_cast<uint64_t>(batch * 16 + t));
				const Snapshot::WaitScope inner(Snapshot::WaitKind::Custom, "inner", static_cast<uint64_t>(t));
			});
		}
		for (auto& w: workers) w.join();
	}
	Check(Snapshot::ActiveThreadWaits().empty(), "160 short-lived worker threads cleanly reclaim slots");

	Snapshot::NoteOperation(50, "callback", 2, 100, "SubmitFlipCallback");
	for (uint64_t i = 0; i < 2100; ++i) {
		Snapshot::NoteOperation(51, "draw", 0, 101 + i);
	}
	const auto cb_report = Snapshot::Write(graphics, 52, 50, "[kyty] callback ring verdict");
	const auto cb_text   = Read(cb_report);
	Check(cb_text.find("== the last guest callbacks, last first\n") != std::string::npos &&
	          cb_text.find("tick 50 SubmitFlipCallback queue 2 submission 100\n") != std::string::npos,
	      "dedicated callback ring retains named callbacks past operation ring wrap");

	std::filesystem::remove_all(directory);
	if (g_failures != 0) return 1;
	std::printf("kyty_shim_stall_snapshot: ok\n");
	return 0;
}
