#include "graphics/host_gpu/renderer/pipeline/manifestAdmission.h"
#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"

#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace std::chrono_literals;

void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(1);
	}
}

void ManifestDiscovery() {
	namespace fs = std::filesystem;
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = fs::temp_directory_path() / ("kyty_manifest_startup_" + std::to_string(stamp));
	Check(fs::create_directory(root), "new manifest fixture directory");
	const std::array folders {root / "packaged", root / "local"};
	for (const auto& folder: folders) Check(fs::create_directory(folder), "manifest fixture subdirectory");
	const auto write = [](const fs::path& path) {
		std::ofstream file(path);
		file << "# kyty pipeline manifest v1\n";
		file.close();
		Check(static_cast<bool>(file), "manifest fixture file");
	};

	const auto local_compute = folders[1] / "fixture.compute.kpm";
	Check(FindManifestFiles(folders, "fixture", "fixture").empty(), "no startup data with empty cache directories");
	write(local_compute);
	Check(FindManifestFiles(folders, "fixture", "fixture") == std::vector {local_compute},
	      "an unversioned compute-only cache counts as startup data");
	const auto packaged_compute = folders[0] / "fixture_1.compute.kpm";
	write(packaged_compute);
	Check(FindManifestFiles(folders, "fixture", "fixture_1") == std::vector {packaged_compute},
	      "a packaged compute-only cache is discovered once");
	const auto primary = folders[1] / "fixture_1.kpm";
	const auto shared = folders[1] / "fixture_1.shared.kpm";
	const auto versioned_compute = folders[1] / "fixture_1.compute.kpm";
	write(primary);
	write(shared);
	write(versioned_compute);
	const auto graphics = folders[0] / "fixture_1.graphics.kpm";
	write(graphics);
	Check(FindManifestFiles(folders, "fixture", "fixture_1") ==
	          std::vector {primary, shared, packaged_compute, graphics, versioned_compute},
	      "primary and shared manifests preserve priority and compute and graphics sidecars are loaded");
	fs::remove_all(root);
}

void ModuleScheduling() {
	const std::array<uint32_t, 4> ranks {0, 0, 1, 1};
	const std::array<size_t, 4> words {2048, 4000, 16, 8000};
	std::deque<uint32_t> jobs {0, 1, 2, 3};
	const auto next = [&](bool allow_large, bool prefer_large) {
		return NextManifestModule(jobs, ranks, words, allow_large, prefer_large);
	};
	Check(*next(true, true) == 1, "a large worker overlaps work within the first rank");
	Check(*next(true, false) == 0, "a small pool preserves normal priority");
	Check(*next(false, false) == 0, "a 2048-word input qualifies as small");
	jobs.pop_front();
	Check(*next(false, false) == 2, "a small worker can pass a large job");
	jobs.erase(next(false, false));
	Check(next(false, false) == jobs.end(), "only large workers can take the remaining jobs");
	const std::array<uint32_t, 4> small_ranks {0, 0, 1, 1};
	const std::array<size_t, 4> small_words {256, 1800, 64, 2048};
	std::deque<uint32_t> small_jobs {0, 1, 2, 3};
	Check(*NextManifestModule(small_jobs, small_ranks, small_words, true, false, true) == 1,
	      "largest_first picks the largest module <= 2048 words within the best rank");
	small_jobs.erase(small_jobs.begin() + 1);
	Check(*NextManifestModule(small_jobs, small_ranks, small_words, true, false, true) == 0,
	      "largest_first keeps rank 0 ahead of rank 1");
}

void VideoWait() {
	const auto start = ManifestStartupWait::Clock::time_point {};
	Check(ManifestStartupWait(start, 0s).ReleaseReason(start) == "timed out", "zero wait releases immediately");
	Check(ManifestStartupWait(start, 5s).ReleaseReason(start + 5s) == "timed out", "a short user limit wins over the stall timeout");
	ManifestStartupWait wait(start, 900s);
	Check(wait.ReleaseReason(start + 119s).empty(), "a running job has time to finish");
	Check(wait.ReleaseReason(start + 120s) == "stalled", "a stalled job releases video");
	for (auto time = start + 100s; time < start + 900s; time += 100s) {
		wait.last_progress = time;
		Check(wait.ReleaseReason(time + 99s).empty(), "ongoing progress extends the stall deadline");
	}
	Check(wait.ReleaseReason(start + 900s) == "timed out", "progress cannot extend the maximum wait");
}

void SetVariable(const char* name, const char* value) {
#if defined(_WIN32)
	_putenv_s(name, value);
#else
	setenv(name, value, 1);
#endif
}

void AdmissionSettings() {
	constexpr const char* Name = "KYTY_ADMISSION_TEST_MB";
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an unset admission setting keeps the default");
	SetVariable(Name, "3072");
	Check(ManifestAdmission::SettingMiB(Name) == 3072 * ManifestAdmission::MiB, "an admission setting is read in MiB");
	SetVariable(Name, "3072x");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an admission setting that is not a whole number keeps the default");
	SetVariable(Name, "-1");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "a negative admission setting keeps the default");
	SetVariable(Name, "18446744073709551616");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an out-of-range admission setting keeps the default");
	SetVariable(Name, "8796093022208");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an admission setting too large for the signed budget keeps the default");
	SetVariable(Name, "17592186044416");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an admission setting that overflows bytes keeps the default");
	SetVariable(Name, "");
	Check(ManifestAdmission::SettingMiB(Name) == 0, "an empty admission setting keeps the default");
}

void MemoryAdmission() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	constexpr size_t   Words = 150'000;
	const auto start = ManifestAdmission::Clock::time_point {};
	const auto first = std::this_thread::get_id();
	std::thread second_thread([] {});
	const auto second = second_thread.get_id();
	second_thread.join();

	ManifestAdmission admission(28, nullptr);
	admission.Sample(start, {.total = 60 * GiB, .available = 40 * GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(admission.Reserve() == 12 * GiB, "a fifth of the memory stays free, at most 12 GiB");
	std::vector<uint64_t> running;
	while (const auto ticket = admission.Admit(start, Words, true, first, start)) running.push_back(*ticket);
	const auto fits = static_cast<size_t>((40 - 12) * GiB / admission.Estimate(Words, true));
	Check(running.size() == fits, "compilations are admitted while their estimates fit above the reserve");
	Check(admission.MemoryBlocked(), "the next compilation waits for memory");

	admission.Sample(start + 5s, {.total = 60 * GiB, .available = 30 * GiB, .process = 14 * GiB, .busy_cpus = 20.0, .cpus = 32});
	Check(!admission.Admit(start + 5s, Words, true, first, start), "memory taken by admitted compilations is not counted twice");

	admission.Sample(start + 10s, {.total = 60 * GiB, .available = 6 * GiB, .process = 20 * GiB, .busy_cpus = 20.0, .cpus = 32});
	for (auto time = start + 10s; time < start + 40s; time += 1s) {
		Check(!admission.Admit(time, 1, false, first, start + 10s), "no translation is admitted under the reserve");
		Check(!admission.Admit(time, Words, true, second, start + 10s), "no compilation is admitted under the reserve");
	}
	Check(admission.Running() == running.size(), "running compilations are never suspended");
	for (const auto ticket: running) admission.Finish(ticket);
	Check(admission.Running() == 0, "running compilations finish under memory pressure");
	running.clear();

	const auto low = start + 60s;
	admission.Sample(low, {.total = 60 * GiB, .available = 6 * GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	const auto alone = admission.Admit(low, Words, true, first, low);
	Check(alone.has_value(), "under the reserve one compilation runs alone when it fits in what is available");
	Check(!admission.Admit(low, Words, true, second, low), "only one compilation runs under the reserve");
	admission.Finish(*alone);

	admission.Sample(low + 1s, {.total = 60 * GiB, .available = 2 * GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!admission.Admit(low + 1s, Words, true, first, low + 1s), "nothing starts when even one compilation does not fit");
	Check(!admission.Admit(low + 30s, Words, true, first, low + 1s), "nothing starts for 30 s when even one does not fit");
	const auto lone = admission.Admit(low + 31s, Words, true, first, low + 1s);
	Check(lone.has_value(), "a lone compilation can use its margin after 30 s");
	Check(!admission.Admit(low + 32s, Words, true, second, low + 1s), "and only one");
	admission.Finish(*lone);

	const auto estimate = admission.Estimate(Words, true);
	admission.Sample(low + 33s, {.total = 44 * GiB, .available = estimate - 1});
	Check(!admission.Admit(low + 33s, Words, true, first, start), "waiting cannot spend more than available memory");
	admission.Sample(low + 34s, {.total = 44 * GiB, .available = estimate});
	const auto fitting = admission.Admit(low + 34s, Words, true, first, start);
	Check(fitting.has_value(), "a lone waiting compilation resumes when its estimate fits");
	admission.Finish(*fitting);

	constexpr size_t Huge = 400'000'000;
	admission.Sample(low + 35s, {.total = 32 * GiB, .available = 5 * GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(admission.Estimate(Huge, true) > 5 * GiB, "the estimate of a huge compilation reaches its cap");
	Check(!admission.Admit(low + 35s, Huge, true, first, low + 35s), "a capped estimate still waits for the lone delay");
	const auto capped = admission.Admit(low + 66s, Huge, true, first, low + 35s);
	Check(capped.has_value(), "a lone compilation whose estimate is only its cap runs after 30 s while the lone margin is free");
	Check(!admission.Admit(low + 66s, Words, true, second, low + 66s), "and nothing joins it");
	admission.Finish(*capped);
	admission.Sample(low + 67s, {.total = 32 * GiB, .available = GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!admission.Admit(low + 98s, Huge, true, first, low + 67s), "a capped estimate does not run without the lone margin");
	Check(!admission.AdmitForeground(low + 80s, Huge, true, first, low + 67s), "a compilation the title waits for waits for the lone delay too");
	const auto waited_for = admission.AdmitForeground(low + 98s, Huge, true, first, low + 67s);
	Check(waited_for.has_value(), "a compilation the title waits for runs alone after 30 s whatever memory is left");
	Check(!admission.AdmitForeground(low + 98s, Words, true, second, low + 98s), "and nothing joins it");
	admission.Finish(*waited_for);

	admission.Sample(low + 40s, {.total = 60 * GiB, .available = 30 * GiB, .process = 4 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(admission.Admit(low + 40s, Words, true, second, low + 40s).has_value(), "work resumes when memory comes back");
	admission.Close();
	Check(!admission.Admit(low + 41s, 1, false, first, low + 41s) && admission.LastRefusal() == ManifestAdmission::Refusal::Closed,
	      "a closed admission takes no new work");
}

void AwaitedDriverAdmission() {
	constexpr size_t Words = 75'000;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto caller = std::this_thread::get_id();
	const std::thread::id other;
	ManifestAdmission admission(2, nullptr);
	ManifestAdmissionSample sample {.total = 32 * ManifestAdmission::GiB, .process = ManifestAdmission::GiB, .cpus = 8};
	sample.available = admission.Estimate(Words, true) + ManifestAdmission::AwaitedMargin;
	admission.Sample(now, sample);
	Check(!admission.AdmitAwaitedForeground(now, Words, caller, now), "startup retains its normal memory margin");
	admission.SetPlaying(true);
	Check(!admission.Admit(now, Words, true, caller, now), "the wake-up margin does not admit background compilation");
	Check(!admission.AdmitForeground(now, Words, true, caller, now), "the wake-up margin does not admit speculative title work");
	Check(!admission.AdmitPromoted(now, Words, true, caller, now), "the wake-up margin does not admit promoted startup work");
	admission.NotePromotedWaiting(true);
	Check(!admission.AdmitAwaitedForeground(now, Words, caller, now) &&
	          admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "an awaited draw respects a promoted job's priority");
	admission.NotePromotedWaiting(false);

	--sample.available;
	admission.Sample(now, sample);
	Check(!admission.AdmitAwaitedForeground(now, Words, caller, now), "an awaited draw retains 512 MiB after its estimate");
	++sample.available;
	admission.Sample(now, sample);
	const auto ticket = admission.AdmitAwaitedForeground(now, Words, caller, now);
	Check(ticket.has_value(), "a lone awaited draw with 512 MiB of headroom can compile immediately");
	Check(!admission.AdmitAwaitedForeground(now, Words, other, now), "the lower margin cannot admit a second compilation");

	const auto starved = now + ManifestAdmission::StarveWait;
	Check(!admission.Admit(starved, Words, true, other, now) && admission.Reserved().has_value(),
	      "background work can reserve room while the awaited draw is running");
	admission.Finish(*ticket);
	Check(!admission.AdmitAwaitedForeground(starved, Words, caller, starved), "an awaited draw respects an existing reservation");
}

void TitleJobsDoNotWaitForStartupJobs() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto id  = std::this_thread::get_id();
	const ManifestAdmissionSample idle {.total = 60 * GiB, .available = 50 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32};

	ManifestAdmission slots(3, nullptr);
	slots.Sample(now, idle);
	std::vector<uint64_t> startup;
	while (const auto ticket = slots.Admit(now, 1, true, id, now)) startup.push_back(*ticket);
	Check(startup.size() == 3 && slots.LastRefusal() == ManifestAdmission::Refusal::Limit,
	      "startup jobs fill every compilation slot");
	std::vector<uint64_t> title;
	while (const auto ticket = slots.AdmitForeground(now, 1, true, id, now)) title.push_back(*ticket);
	Check(title.size() == 3, "the title's compilations start while startup jobs hold every slot");
	Check(slots.LastRefusal() == ManifestAdmission::Refusal::Limit && slots.ForegroundRunning() == 3 && slots.Running() == 6,
	      "the title's compilations keep the limit among themselves");
	Check(!slots.Admit(now, 1, true, id, now), "a startup job still waits for a slot");
	for (const auto ticket: title) slots.Finish(ticket);
	slots.Finish(startup.back());
	startup.pop_back();
	slots.NoteForegroundWaiting(true);
	Check(slots.ForegroundWaiting() == 1, "the waiting compilation of the title is counted");
	Check(!slots.Admit(now, 1, true, id, now) && slots.LastRefusal() == ManifestAdmission::Refusal::Limit,
	      "a free slot is kept for the title while one of its compilations waits");
	slots.NoteForegroundWaiting(false);
	const auto resumed = slots.Admit(now, 1, true, id, now);
	Check(resumed.has_value() && slots.ForegroundWaiting() == 0, "startup jobs resume when the title waits for nothing");
	startup.push_back(*resumed);
	for (const auto ticket: startup) slots.Finish(ticket);
	Check(slots.Running() == 0 && slots.ForegroundRunning() == 0, "every compilation finished");

	ManifestAdmission cpus(8, nullptr);
	cpus.Sample(now, idle);
	std::vector<uint64_t> running;
	for (int i = 0; i < 3; ++i) running.push_back(*cpus.Admit(now, 1, true, id, now));
	cpus.Sample(now + 1s, {.total = 60 * GiB, .available = 50 * GiB, .process = GiB, .busy_cpus = 30.0, .cpus = 32});
	Check(cpus.CpuCap() == 4, "threads busy elsewhere leave four CPUs");
	running.push_back(*cpus.Admit(now + 1s, 1, true, id, now + 1s));
	Check(!cpus.Admit(now + 1s, 1, true, id, now + 1s) && cpus.LastRefusal() == ManifestAdmission::Refusal::Cpu,
	      "startup jobs wait for a free CPU");
	for (int i = 0; i < 4; ++i) {
		const auto ticket = cpus.AdmitForeground(now + 1s, 1, true, id, now + 1s);
		Check(ticket.has_value(), "startup jobs do not take the CPUs of the title's compilations");
		running.push_back(*ticket);
	}
	Check(!cpus.AdmitForeground(now + 1s, 1, true, id, now + 1s) && cpus.LastRefusal() == ManifestAdmission::Refusal::Cpu,
	      "the title's compilations respect the CPU cap among themselves");
	for (const auto ticket: running) cpus.Finish(ticket);

	ManifestAdmission memory(8, nullptr);
	memory.Sample(now, {.total = 60 * GiB, .available = 2 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!memory.AdmitForeground(now, 150'000, true, id, now) && memory.LastRefusal() == ManifestAdmission::Refusal::Memory,
	      "the title's compilations still respect the memory reserve");
}

void DriverCompilationsCappedWhileTitleRuns() {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Large = 455'000;
	constexpr size_t   Small = 20'000;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto id  = std::this_thread::get_id();
	ManifestAdmission admission(16, nullptr);
	admission.Sample(now, {.total = 512 * GiB, .available = 400 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	std::vector<uint64_t> running;
	while (const auto ticket = admission.Admit(now, Large, true, id, now)) running.push_back(*ticket);
	Check(running.size() == 16, "before the title starts, every worker compiles a large pipeline in the driver");
	for (const auto ticket: running) admission.Finish(ticket);
	running.clear();

	admission.SetPlaying(true);
	running.push_back(*admission.Admit(now, Large, true, id, now));
	const auto second = admission.Admit(now, Large, true, id, now);
	Check(second.has_value(), "two large driver compilations run in the background while the title runs");
	running.push_back(*second);
	Check(!admission.Admit(now, Large, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "a third large driver compilation waits while the title runs");
	const auto small = admission.Admit(now, Small, true, id, now);
	Check(small.has_value(), "a small driver compilation fits beside two large ones");
	running.push_back(*small);
	const auto light = admission.Admit(now, 100'000, false, id, now);
	Check(light.has_value(), "translations are not driver compilations");
	running.push_back(*light);
	Check(!admission.Admit(now, Small, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "the background keeps the last driver slot free for a pipeline the title waits for");
	const auto promoted = admission.AdmitPromoted(now, Small, true, id, now);
	Check(promoted.has_value(), "a promoted startup pipeline takes the slot the background keeps free");
	running.push_back(*promoted);
	Check(!admission.AdmitPromoted(now, Small, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "a promoted startup pipeline does not exceed four driver compilations");
	const auto title = admission.AdmitForeground(now, Large, true, id, now);
	Check(title.has_value(), "a compilation of the title itself is not held back by the background cap");
	running.push_back(*title);
	for (const auto ticket: running) admission.Finish(ticket);
	running.clear();

	const auto lone = admission.Admit(now, 1'200'000, true, id, now);
	Check(lone.has_value(), "a driver compilation larger than the budget still runs alone");
	Check(!admission.Admit(now, Small, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "nothing joins a compilation that fills the budget");
	Check(!admission.AdmitPromoted(now, Small, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "a promoted startup pipeline does not join a compilation that fills the budget either");
	admission.Finish(*lone);
}

void PromotedJobsKeepTheCap() {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Large = 455'000;
	constexpr size_t   Small = 20'000;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto id  = std::this_thread::get_id();
	ManifestAdmission admission(16, nullptr);
	admission.Sample(now, {.total = 512 * GiB, .available = 400 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	admission.SetPlaying(true);
	std::vector<uint64_t> running {*admission.Admit(now, Large, true, id, now), *admission.Admit(now, Large, true, id, now)};
	Check(!admission.AdmitPromoted(now, 100'000, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "a promoted startup pipeline respects the word budget of the driver compilations");
	admission.NotePromotedWaiting(true);
	Check(admission.PromotedWaiting() == 1, "the waiting promoted pipeline is counted");
	Check(!admission.Admit(now, Small, true, id, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "background driver compilations wait while a promoted pipeline waits for the driver");
	Check(!admission.AdmitForeground(now, Large, true, id, now) &&
	          admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "foreground driver compilations wait while a promoted pipeline waits for the driver");
	const auto light = admission.Admit(now, 100'000, false, id, now);
	Check(light.has_value(), "translations still run while a promoted pipeline waits for the driver");
	running.push_back(*light);
	admission.Finish(running.front());
	running.erase(running.begin());
	const auto promoted = admission.AdmitPromoted(now, 100'000, true, id, now);
	Check(promoted.has_value(), "the promoted pipeline takes the first driver room that frees up");
	running.push_back(*promoted);
	admission.NotePromotedWaiting(false);
	const auto background = admission.Admit(now, Small, true, id, now);
	Check(background.has_value(), "background driver compilations resume once the promoted pipeline started");
	running.push_back(*background);
	const auto foreground = admission.AdmitForeground(now, Small, true, id, now);
	Check(foreground.has_value(), "foreground driver compilations resume once promoted waiting clears");
	running.push_back(*foreground);
	for (const auto ticket: running) admission.Finish(ticket);

	ManifestAdmission waiting(2, nullptr);
	waiting.Sample(now, {.total = 512 * GiB, .available = 400 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	waiting.SetPlaying(true);
	const auto held = waiting.Admit(now, 1, false, id, now);
	waiting.NoteForegroundWaiting(true);
	Check(!waiting.Admit(now, Small, true, id, now) && waiting.LastRefusal() == ManifestAdmission::Refusal::Limit,
	      "a startup job yields a slot to a waiting compilation of the title");
	const auto first = waiting.AdmitPromoted(now, Small, true, id, now);
	Check(first.has_value(), "a promoted startup pipeline does not yield to the title's own compilations");
	waiting.NoteForegroundWaiting(false);
	waiting.Finish(*held);
	waiting.Finish(*first);
	Check(waiting.Running() == 0 && waiting.ForegroundRunning() == 0, "promoted and title jobs are counted together");

	const auto starved = now + ManifestAdmission::StarveWait;
	waiting.Sample(now, {.total = 32 * GiB, .available = 16 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	const auto light_job = waiting.Admit(now, Small, false, id, now);
	Check(light_job.has_value(), "a translation is running when the foreground compile runs short of memory");
	waiting.Sample(starved, {.total = 32 * GiB, .available = GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!waiting.AdmitForeground(starved, Large, true, id, now) && waiting.Reserved().has_value(),
	      "a foreground compile can already have a memory reservation when a pipeline is promoted");
	waiting.NotePromotedWaiting(true);
	Check(!waiting.AdmitForeground(starved, Large, true, id, now) && !waiting.Reserved().has_value() &&
	          waiting.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "a foreground compile gives up its memory reservation while the promoted pipeline waits");
	if (light_job) waiting.Finish(*light_job);
}

void LargeDriverJobsAreReserved() {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Huge  = 1'200'000;
	constexpr size_t   Large = 455'000;
	constexpr size_t   Small = 20'000;
	const auto now   = ManifestAdmission::Clock::time_point {};
	const auto mine  = std::thread::id {};
	const auto other = std::this_thread::get_id();
	ManifestAdmission admission(16, nullptr);
	admission.Sample(now, {.total = 512 * GiB, .available = 400 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	admission.SetPlaying(true);
	auto small = admission.Admit(now, Small, true, other, now);
	Check(small.has_value(), "a small background driver compilation runs");
	Check(!admission.Admit(now, Huge, true, mine, now) && admission.DriverReserved(),
	      "a driver compilation larger than the budget reserves the driver while it waits");
	Check(!admission.Admit(now, Small, true, other, now) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "smaller compilations do not keep a reserved driver busy");
	admission.Finish(*small);
	const auto huge = admission.Admit(now + 1s, Huge, true, mine, now);
	Check(huge.has_value() && !admission.DriverReserved(), "the large compilation runs once the driver drained");
	admission.Finish(*huge);

	small = admission.Admit(now, Large, true, other, now);
	const auto large = admission.Admit(now, Large, true, other, now);
	Check(small && large, "two large compilations fill the word budget");
	Check(!admission.Admit(now, Large, true, mine, now) && !admission.DriverReserved(),
	      "a compilation that fits the budget does not reserve the driver at once");
	const auto starved = now + ManifestAdmission::DriverStarveWait;
	Check(!admission.Admit(starved, Large, true, mine, now) && admission.DriverReserved(),
	      "a compilation kept waiting for the driver reserves it");
	admission.Finish(*small);
	Check(!admission.Admit(starved, Small, true, other, starved) && admission.LastRefusal() == ManifestAdmission::Refusal::Driver,
	      "newer compilations do not overtake the reserved one");
	const auto reserved = admission.Admit(starved, Large, true, mine, now);
	Check(reserved.has_value() && !admission.DriverReserved(), "the reserved compilation takes the room that freed up");
	admission.Finish(*reserved);
	admission.Finish(*large);

	small = admission.Admit(now, Large, true, other, now);
	const auto second = admission.Admit(now, Large, true, other, now);
	Check(!admission.Admit(starved, Large, true, mine, now) && admission.DriverReserved(), "the driver is reserved again");
	admission.Withdraw(mine);
	Check(!admission.DriverReserved(), "a compilation that leaves its wait gives the reservation back");
	Check(!admission.Admit(starved, Large, true, mine, now) && admission.DriverReserved(), "the driver is reserved once more");
	admission.Sample(starved + ManifestAdmission::ReservationLife + 1s,
	                 {.total = 512 * GiB, .available = 400 * GiB, .process = GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!admission.DriverReserved(), "a reservation nobody renews expires");
	admission.Finish(*small);
	admission.Finish(*second);
}

void PromotionRules() {
	using Promotion = ManifestPromotion<uint64_t>;
	Promotion promotion;
	Check(promotion.Ask(7) == ManifestWant::Unknown, "a job no worker holds cannot be promoted");
	Check(promotion.Held() == 0, "asking for a job leaves nothing behind");
	promotion.Begin(7);
	Check(!promotion.Wanted(7), "a claimed job keeps its place until a draw needs it");
	Check(promotion.Ask(7) == ManifestWant::Promoted && promotion.Wanted(7), "a draw promotes the job");
	Check(promotion.Ask(7) == ManifestWant::Held && promotion.Wanted(7), "a job is promoted once and stays promoted");
	promotion.End(7);
	Check(promotion.Held() == 0 && promotion.Ask(7) == ManifestWant::Unknown, "a finished job is forgotten");

	promotion.Begin(8);
	Check(promotion.Holds(8) && !promotion.Compiling(8), "a job loading from the driver cache is not compiling");
	promotion.Compile(8);
	Check(promotion.Compiling(8) && promotion.WantedCount() == 0, "a job that missed the driver cache compiles, nobody waits");
	Check(promotion.Ask(8) == ManifestWant::Promoted && promotion.WantedCount() == 1, "a draw promotes the compiling job");
	promotion.Begin(8);
	Check(!promotion.Wanted(8) && !promotion.Compiling(8) && promotion.WantedCount() == 0,
	      "a job claimed again starts over without a stale promotion");
	promotion.Ask(8);
	promotion.End(8);
	Check(promotion.WantedCount() == 0 && !promotion.Holds(8), "a finished promoted job leaves no wanted count");
}

void CompileQueueKeepsLoadsAndTitleFirst() {
	ManifestCompileQueue<int> queue(ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs,
	                                ManifestAdmission::PromotedDriverJobs);
	queue.SetWorkers(16);
	const auto nobody = [](int) { return false; };
	Check(!queue.Next(false, nobody) && queue.Empty(), "an empty compile queue holds no worker");
	for (int job = 0; job < 6; ++job) queue.Push(job);
	for (int job = 0; job < 3; ++job) {
		const auto next = queue.Next(false, nobody);
		Check(next && queue.Take(*next) == job, "compile jobs nobody waits for leave in their order");
	}
	Check(queue.Running() == 3 && !queue.Next(false, nobody),
	      "a fourth compile job nobody waits for leaves the worker free for driver cache loads");
	const auto fourth = queue.Next(true, [](int job) { return job == 4; });
	Check(fourth && queue.Take(*fourth) == 4, "a compile job the title waits for takes the kept place, ahead of older jobs");
	Check(!queue.Next(true, [](int job) { return job == 5; }), "a second wanted compile job waits for a place");
	queue.Done();
	const auto fifth = queue.Next(true, [](int job) { return job == 5; });
	Check(fifth && queue.Take(*fifth) == 5, "a wanted compile job goes before older ones once a place frees");
	queue.Done();
	Check(!queue.Next(false, nobody), "the background compile jobs still fill their three places");
	queue.Done();
	const auto third = queue.Next(false, nobody);
	Check(third && queue.Take(*third) == 3 && queue.Empty(), "the older compile job runs once a background place frees");
	queue.Push(10);
	queue.Push(20);
	queue.Push(30);
	const auto running_before = queue.Running();
	Check(!queue.Steal([](int job) { return job == 99; }).has_value(), "stealing an absent job returns nothing");
	const auto stolen = queue.Steal([](int job) { return job == 20; });
	Check(stolen.has_value() && *stolen == 20 && queue.Running() == running_before && queue.Size() == 2u,
	      "stealing removes the matching queued job without taking a worker slot");
	Check(queue.Take(*queue.Front()) == 10 && queue.Take(*queue.Front()) == 30 && queue.Empty(),
	      "remaining queued jobs stay in order after a steal");
	queue.SetWorkers(4);
	Check(queue.BackgroundLimit() == 3, "four workers keep one for driver cache loads");
	queue.SetWorkers(2);
	Check(queue.BackgroundLimit() == 1, "two workers keep one for driver cache loads");
	queue.SetWorkers(1);
	Check(queue.BackgroundLimit() == 1, "a single worker still compiles");

	ManifestCompileQueue<int> startup_queue(ManifestAdmission::PlayingDriverJobs - ManifestAdmission::PromotedDriverJobs,
	                                        ManifestAdmission::PromotedDriverJobs);
	startup_queue.SetWorkers(16);
	for (int job = 100; job < 104; ++job) startup_queue.Push(job);
	for (int job = 100; job < 103; ++job) {
		const auto next = startup_queue.NextBackground(false);
		Check(next && startup_queue.Take(*next) == job, "capped startup queue did not return jobs in order");
	}
	Check(!startup_queue.NextBackground(false).has_value(), "capped queue should stop at BackgroundLimit");
	const auto uncapped = startup_queue.NextBackground(true);
	Check(uncapped && startup_queue.Take(*uncapped) == 103, "uncapped startup queue should emit remaining compile job");
	for (int i = 0; i < 4; ++i) startup_queue.Done();
	Check(startup_queue.Running() == 0 && startup_queue.Empty(), "startup queue did not return to idle after Done");

	struct RankedJob {
		uint32_t rank;
		uint64_t words;
		int      id;
	};
	ManifestCompileQueue<RankedJob> lpt_queue(3, 1);
	lpt_queue.SetWorkers(8);
	lpt_queue.Push({1, 50000, 1});
	lpt_queue.Push({0, 10000, 2});
	lpt_queue.Push({0, 80000, 3});
	lpt_queue.Push({1, 90000, 4});
	const auto better = [](const RankedJob& a, const RankedJob& b) {
		return a.rank != b.rank ? a.rank < b.rank : a.words > b.words;
	};
	std::vector<int> order;
	while (const auto pick = lpt_queue.NextBackground(true, better)) {
		order.push_back(lpt_queue.Take(*pick).id);
	}
	Check(order == (std::vector<int> {3, 2, 4, 1}),
	      "offline background compile queue orders by lowest rank then largest SPIR-V word count");

	ManifestCompileQueue<RankedJob> sjf_queue(3, 1);
	sjf_queue.SetWorkers(8);
	sjf_queue.Push({1, 200000, 1});
	sjf_queue.Push({0, 90000, 2});
	sjf_queue.Push({0, 15000, 3});
	sjf_queue.Push({1, 10000, 4});
	const auto sjf_better = [](const RankedJob& a, const RankedJob& b) {
		return a.rank != b.rank ? a.rank < b.rank : a.words < b.words;
	};
	std::vector<int> sjf_order;
	while (const auto pick = sjf_queue.NextBackground(false, sjf_better)) {
		sjf_order.push_back(sjf_queue.Take(*pick).id);
	}
	Check(sjf_order == (std::vector<int> {3, 2, 4}),
	      "playing background compile queue orders by lowest rank then smallest SPIR-V word count within BackgroundLimit");
	Check(!sjf_queue.NextBackground(false, sjf_better).has_value() && sjf_queue.Size() == 1u,
	      "playing background compile queue still respects BackgroundLimit");
	sjf_queue.Done();
	const auto last_sjf = sjf_queue.NextBackground(false, sjf_better);
	Check(last_sjf.has_value() && sjf_queue.Take(*last_sjf).id == 1 && sjf_queue.Empty(),
	      "largest higher-rank background compile job runs last once a slot frees");
}

void DriverCheckpointAdmission() {
	constexpr auto GiB = ManifestAdmission::GiB;
	constexpr auto payload = GiB + GiB / 4;
	Check(!ManifestAdmission::CheckpointFits(payload, 44 * GiB, GiB), "a checkpoint larger than the scope headroom waits");
	Check(!ManifestAdmission::CheckpointFits(payload, 44 * GiB, payload + 2 * GiB - 1), "a checkpoint leaves room for a lone compilation");
	Check(ManifestAdmission::CheckpointFits(payload, 44 * GiB, payload + 2 * GiB), "a deferred checkpoint fits when the headroom returns");
	Check(ManifestAdmission::CheckpointFits(GiB / 2, GiB, GiB), "a small scope keeps a proportional checkpoint margin");
}

void OptimizationAdmission() {
	constexpr size_t Words = 200'000;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto caller = std::this_thread::get_id();
	ManifestAdmission admission(2, nullptr);
	ManifestAdmissionSample sample {.total = 44 * ManifestAdmission::GiB};
	admission.Sample(now, sample);
	const auto estimate = admission.Estimate(Words, true);
	sample.available = admission.Reserve() + estimate - 1;
	admission.Sample(now, sample);
	Check(!admission.AdmitOptimization(now, Words), "a replacement pipeline leaves the full reserve for rendering");
	Check(!admission.AdmitOptimization(now + 90s, Words), "an optional replacement never borrows the lone worker margin");
	Check(!admission.Reserved(), "optional work does not reserve the next slot from a required pipeline");
	++sample.available;
	admission.Sample(now + 91s, sample);
	const auto replacement = admission.AdmitOptimization(now + 91s, Words);
	Check(replacement && admission.Pending() == estimate, "the optimization charges every SPIR-V word to the shared budget");
	Check(!admission.Admit(now + 91s, Words, true, caller, now), "required work sees the optimization's reservation");
	admission.Finish(*replacement);
	Check(admission.Admit(now + 92s, Words, true, caller, now).has_value(), "finishing the optimization releases its bytes");
	Check(!admission.AdmitOptimization(now + 92s, Words), "the optimizer sees the required pipeline's reservation");

	ManifestAdmission playing(4, nullptr);
	playing.SetPlaying(true);
	playing.Sample(now, {.total = 44 * ManifestAdmission::GiB, .available = 36 * ManifestAdmission::GiB, .process = ManifestAdmission::GiB, .busy_cpus = 0.0, .cpus = 16});
	const auto fg = playing.AdmitForeground(now, Words, true, caller, now);
	Check(fg.has_value(), "foreground job starts during gameplay");
	Check(!playing.AdmitOptimization(now, Words) && playing.LastRefusal() == ManifestAdmission::Refusal::Limit,
	      "optimizer yields while a foreground compile runs during gameplay");
	playing.Finish(*fg);
	Check(playing.AdmitOptimization(now + 1s, Words).has_value(),
	      "optimizer resumes once the foreground compile finishes");
}

void CpuAdmission() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto id = std::this_thread::get_id();
	ManifestAdmission admission(28, nullptr);
	admission.Sample(now, {.total = 60 * GiB, .available = 50 * GiB, .process = 1 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(admission.CpuCap() == 28, "an idle machine runs as many compilations as the limit");
	Check(admission.Admit(now, 1, false, id, now) && admission.Admit(now, 1, false, id, now), "two translations start");
	admission.Sample(now + 1s, {.total = 60 * GiB, .available = 50 * GiB, .process = 1 * GiB, .busy_cpus = 30.0, .cpus = 32});
	Check(admission.CpuCap() == 3, "threads busy elsewhere lower the cap, one CPU stays spare");
	Check(admission.Admit(now + 1s, 1, false, id, now + 1s).has_value(), "the third compilation fits the free CPUs");
	Check(!admission.Admit(now + 1s, 1, false, id, now + 1s) && admission.LastRefusal() == ManifestAdmission::Refusal::Cpu,
	      "the fourth waits for a free CPU");
	admission.Sample(now + 2s, {.total = 60 * GiB, .available = 50 * GiB, .process = 1 * GiB, .busy_cpus = 34.0, .cpus = 32});
	Check(admission.CpuCap() == 1, "a saturated machine still keeps one compilation");
}

void LearnedEstimate() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto id = std::this_thread::get_id();
	ManifestAdmission admission(4, nullptr);
	admission.Sample(now, {.total = 60 * GiB, .available = 50 * GiB, .process = 2 * GiB, .busy_cpus = 0.0, .cpus = 32});
	const auto before = admission.Estimate(100'000, true);
	Check(admission.Estimate(100'000, false) == ManifestAdmission::LightBytes, "a translation has a fixed estimate");
	Check(admission.Estimate(1, true) >= ManifestAdmission::MinDriverBytes && admission.Estimate(1, true) < ManifestAdmission::MinDriverBytes + 1 * ManifestAdmission::MiB, "a driver compilation needs at least its minimum estimate");
	Check(admission.Estimate(1'000'000'000, true) == 15 * GiB, "an estimate never exceeds a quarter of the memory");
	const auto ticket = admission.Admit(now, 100'000, true, id, now);
	Check(ticket.has_value(), "a compilation starts");
	admission.Sample(now + 10s, {.total = 60 * GiB, .available = 42 * GiB, .process = 10 * GiB, .busy_cpus = 1.0, .cpus = 32});
	admission.Finish(*ticket);
	Check(admission.Estimate(100'000, true) > before, "an observed peak raises the estimate");
	const auto quick = admission.Admit(now + 11s, 100'000, true, id, now + 11s);
	const auto learned = admission.Estimate(100'000, true);
	admission.Finish(*quick);
	Check(admission.Estimate(100'000, true) == learned, "a compilation shorter than a sample teaches nothing");
}

void LearnedEstimateFollowsMeasuredUse() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	constexpr uint64_t MiB = ManifestAdmission::MiB;
	constexpr size_t   Words = 150'000;
	constexpr uint64_t Real = 512 * MiB;
	const auto start = ManifestAdmission::Clock::time_point {};
	const auto id = std::this_thread::get_id();
	ManifestAdmission admission(28, nullptr);
	const ManifestAdmissionSample idle {.total = 60 * GiB, .available = 48 * GiB, .process = 2 * GiB, .busy_cpus = 0.0, .cpus = 32};
	admission.Sample(start, idle);
	Check(admission.BytesPerWord() > 4096.0, "the first estimate starts cautious");

	auto now = start;
	for (int round = 0; round < 60; ++round) {
		std::vector<uint64_t> batch;
		for (int i = 0; i < 8; ++i) {
			const auto ticket = admission.Admit(now, Words, true, id, now);
			Check(ticket.has_value(), "a batch starts while the memory is free");
			batch.push_back(*ticket);
		}
		for (int tick = 1; tick <= 4; ++tick) {
			now += 250ms;
			admission.Sample(now, {.total = 60 * GiB, .available = 48 * GiB - 8 * Real, .process = 2 * GiB + 8 * Real * tick / 4,
			                       .busy_cpus = 8.0, .cpus = 32});
		}
		for (const auto ticket: batch) admission.Finish(ticket);
		now += 250ms;
		admission.Sample(now, idle);
	}

	const auto per_job = admission.Estimate(Words, true);
	Check(per_job < 2 * Real, "the estimate drops to about what a compilation really takes");
	Check(per_job >= Real, "the estimate does not go below what a compilation really takes");
	Check(admission.BytesPerWord() >= ManifestAdmission::MinBytesPerWord, "the learned size per word keeps its floor");
	Check(admission.BytesPerWord() < 4096.0, "the learned size per word is no longer held at 4 KiB");

	const ManifestAdmissionSample loaded {.total = 60 * GiB, .available = 34 * GiB, .process = 2 * GiB, .busy_cpus = 0.0, .cpus = 32};
	admission.Sample(now + 1s, loaded);
	size_t admitted = 0;
	while (admitted < 28 && admission.Admit(now + 1s, Words, true, id, now + 1s)) ++admitted;
	Check(admitted == 28, "the real memory lets all 28 compilations run");
}

void MemoryFloorStaysLow() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	const auto start = ManifestAdmission::Clock::time_point {};
	const auto id = std::this_thread::get_id();
	ManifestAdmission admission(4, nullptr);
	auto now = start;
	admission.Sample(now, {.total = 60 * GiB, .available = 50 * GiB, .process = 2 * GiB, .busy_cpus = 0.0, .cpus = 32});
	for (int round = 0; round < 200; ++round) {
		const auto ticket = admission.Admit(now, 100'000, true, id, now);
		Check(ticket.has_value(), "a compilation starts");
		now += 500ms;
		admission.Sample(now, {.total = 60 * GiB, .available = 50 * GiB, .process = 2 * GiB, .busy_cpus = 1.0, .cpus = 32});
		admission.Finish(*ticket);
	}
	Check(admission.BytesPerWord() == ManifestAdmission::MinBytesPerWord, "a size per word never goes under its floor");
	Check(admission.Estimate(100'000, true) >= ManifestAdmission::BaseBytes + 100'000 * 768, "the estimate keeps the fixed base");
}

std::unordered_map<int, uint64_t> g_thread_bytes;

std::optional<uint64_t> SimulatedThreadBytes(int thread) {
	const auto found = g_thread_bytes.find(thread);
	if (found == g_thread_bytes.end()) return std::nullopt;
	return found->second;
}

void GuestGrowthDoesNotSpendReservations() {
	const auto now = ManifestAdmission::Clock::time_point {};
	const auto caller = std::this_thread::get_id();
	constexpr auto total = 44 * ManifestAdmission::GiB;
	ManifestAdmission admission(16, SimulatedThreadBytes);
	g_thread_bytes = {{1, 0}, {2, 0}, {3, 0}};
	admission.Sample(now, {.total = total, .available = total, .process = ManifestAdmission::GiB});
	const auto cost = admission.LightEstimate();
	const auto first = admission.Admit(now, 0, false, caller, now, 1);
	Check(first.has_value(), "one translation holds a reservation");
	admission.Sample(now + 1s, {.total = total, .available = admission.Reserve() + 2 * cost, .process = 16 * ManifestAdmission::GiB});
	Check(admission.Pending() == cost, "guest RSS growth leaves the worker's reservation intact");
	Check(admission.Admit(now + 1s, 0, false, caller, now, 2).has_value(), "the second translation fits");
	Check(!admission.Admit(now + 1s, 0, false, caller, now, 3), "new tickets cannot use RSS growth from an earlier sample");
	g_thread_bytes[1] = cost;
	admission.Sample(now + 2s, {.total = total, .available = admission.Reserve() + 2 * cost, .process = 16 * ManifestAdmission::GiB});
	Check(admission.Pending() == cost, "observed memory covers only its own translation");
	admission.Finish(*first);
	Check(admission.Pending() == cost, "finishing a worker preserves the other reservation");
}

struct GrowthRun {
	double   measured_per_word = 0.0;
	double   blind_per_word    = 0.0;
	uint64_t measured_estimate = 0;
};

GrowthRun RunWithGrowth(uint64_t game_growth_per_tick, uint64_t real_per_job, int first_thread, bool playing = false) {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Words = 150'000;
	const int          Jobs  = playing ? 2 : 4;
	const auto         id    = std::this_thread::get_id();
	ManifestAdmission  measured(16, SimulatedThreadBytes);
	ManifestAdmission  blind(16, nullptr);
	measured.SetPlaying(playing);
	blind.SetPlaying(playing);
	g_thread_bytes.clear();
	uint64_t process = 20 * GiB;
	auto     now     = ManifestAdmission::Clock::time_point {};
	const auto sample = [&](uint64_t taken) {
		const ManifestAdmissionSample values {.total = 44 * GiB, .available = 30 * GiB - taken, .process = process,
		                                      .busy_cpus = 4.0, .cpus = 32};
		measured.Sample(now, values);
		blind.Sample(now, values);
	};
	sample(0);
	for (int round = 0; round < 80; ++round) {
		std::vector<uint64_t> measured_jobs;
		std::vector<uint64_t> blind_jobs;
		for (int job = 0; job < Jobs; ++job) {
			const int thread = first_thread + job;
			if (first_thread > 0) g_thread_bytes.try_emplace(thread, 0);
			const auto a = measured.Admit(now, Words, true, id, now, thread);
			const auto b = blind.Admit(now, Words, true, id, now, thread);
			Check(a.has_value() && b.has_value(), "the compilations of a round start");
			measured_jobs.push_back(*a);
			blind_jobs.push_back(*b);
		}
		for (int tick = 1; tick <= 4; ++tick) {
			now += 250ms;
			process += game_growth_per_tick + Jobs * real_per_job / 4;
			for (auto& bytes: g_thread_bytes | std::views::values) bytes += real_per_job / 4;
			sample(Jobs * real_per_job * tick / 4);
		}
		for (const auto ticket: measured_jobs) measured.Finish(ticket);
		for (const auto ticket: blind_jobs) blind.Finish(ticket);
		now += 250ms;
		process -= Jobs * real_per_job;
		sample(0);
	}
	return {.measured_per_word = measured.BytesPerWord(), .blind_per_word = blind.BytesPerWord(),
	        .measured_estimate = measured.Estimate(Words, true)};
}

void GameGrowthIsNotLearned() {
	constexpr uint64_t GiB  = ManifestAdmission::GiB;
	constexpr uint64_t MiB  = ManifestAdmission::MiB;
	constexpr uint64_t Real = 512 * MiB;
	const auto run = RunWithGrowth(3 * GiB, Real, 101);
	Check(run.blind_per_word > 8192.0, "without a measure per thread the game's growth is learned as compilation memory");
	Check(run.measured_per_word < 4096.0, "the game's growth is not learned as compilation memory");
	Check(run.measured_estimate >= Real, "the estimate still covers what a compilation really takes");
	Check(run.measured_estimate < 2 * Real, "the estimate stays near what a compilation really takes");
}

void CompilationGrowthStillLearned() {
	constexpr uint64_t MiB  = ManifestAdmission::MiB;
	constexpr uint64_t Real = 768 * MiB;
	const auto run = RunWithGrowth(0, Real, 201);
	Check(std::abs(run.measured_per_word - run.blind_per_word) <= run.blind_per_word * 0.01,
	      "when only the compilations grow, the measure per thread learns what the process memory shows");
	Check(run.measured_estimate >= Real, "the learned estimate covers a compilation");
	const auto unmeasured = RunWithGrowth(0, Real, 0);
	Check(unmeasured.measured_per_word == unmeasured.blind_per_word,
	      "a job whose thread cannot be measured is learned from the process memory as before");
}

void PlayingGrowthIsNotLearnedWithoutThreadMeasure() {
	constexpr uint64_t GiB  = ManifestAdmission::GiB;
	constexpr uint64_t MiB  = ManifestAdmission::MiB;
	constexpr uint64_t Real = 512 * MiB;
	const double       prior = ManifestAdmission().BytesPerWord();
	const auto before_play = RunWithGrowth(3 * GiB, Real, 0, false);
	Check(before_play.blind_per_word > 8192.0, "before the title runs, unmeasured growth is learned from the process memory");
	const auto playing = RunWithGrowth(3 * GiB, Real, 0, true);
	Check(playing.blind_per_word == prior, "while the title runs, a job without a thread measure learns nothing");
	const auto measured = RunWithGrowth(3 * GiB, Real, 101, true);
	Check(measured.measured_per_word < 4096.0, "while the title runs, a measured job still learns what it took");
}

void LargeJobsDoNotStarve() {
	constexpr uint64_t GiB = ManifestAdmission::GiB;
	const auto start = ManifestAdmission::Clock::time_point {};
	const auto big = std::this_thread::get_id();
	std::thread other_thread([] {});
	const auto small = other_thread.get_id();
	other_thread.join();
	ManifestAdmission admission(28, nullptr);
	admission.Sample(start, {.total = 60 * GiB, .available = 20 * GiB, .process = 1 * GiB, .busy_cpus = 0.0, .cpus = 32});
	const auto running = admission.Admit(start, 1, true, small, start);
	Check(running.has_value(), "a small compilation runs");
	Check(!admission.Admit(start + 59s, 2'000'000, true, big, start), "a large compilation waits for room");
	Check(admission.Admit(start + 59s, 1, true, small, start + 59s).has_value(), "small work passes before the wait is long");
	Check(!admission.Admit(start + 60s, 2'000'000, true, big, start) && admission.Reserved().has_value(),
	      "after a minute the large compilation reserves its room");
	Check(!admission.Admit(start + 60s, 1, true, small, start + 60s), "small work no longer passes the reservation");
	admission.Sample(start + 63s, {.total = 60 * GiB, .available = 20 * GiB, .process = 1 * GiB, .busy_cpus = 0.0, .cpus = 32});
	Check(!admission.Reserved().has_value(), "a reservation its owner no longer renews expires");
}

void ReservationYieldsToWaitingTitle() {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Large = 500'000;
	constexpr size_t   Small = 100'000;
	const auto         start = ManifestAdmission::Clock::time_point {};
	const auto background = std::thread::id {};
	const auto title      = std::this_thread::get_id();
	const ManifestAdmissionSample sample {.total = 32 * GiB, .available = 7 * GiB, .process = 20 * GiB, .busy_cpus = 0.0, .cpus = 16};
	ManifestAdmission admission(8, nullptr);
	admission.Sample(start, sample);
	admission.SetPlaying(true);
	const auto running = admission.Admit(start, Large, true, background, start);
	Check(running.has_value(), "a lone compilation runs while memory is short");
	auto now = start + ManifestAdmission::StarveWait;
	admission.Sample(now, sample);
	Check(!admission.Admit(now, Large, true, background, start) && admission.Reserved().has_value(),
	      "a background compilation kept waiting for memory reserves its room");
	admission.Finish(*running);
	admission.NoteForegroundWaiting(true);
	const auto waiting_since = now;
	Check(!admission.AdmitAwaitedForeground(now, Small, title, waiting_since) &&
	          admission.LastRefusal() == ManifestAdmission::Refusal::Memory,
	      "the background reservation initially keeps the title's compilation waiting for memory");
	bool       admitted      = false;
	while (!admitted && now < waiting_since + 10s) {
		now += 250ms;
		admission.Sample(now, sample);
		Check(!admission.Admit(now, Large, true, background, start) &&
		          admission.LastRefusal() == ManifestAdmission::Refusal::Limit,
		      "background work yields to a compilation the title waits for");
		admitted = admission.AdmitAwaitedForeground(now, Small, title, waiting_since).has_value();
	}
	Check(admitted, "a reservation whose owner yields to the title does not keep the title's compilation waiting");
	Check(now <= waiting_since + ManifestAdmission::ReservationLife + 1s,
	      "the title's compilation starts once the yielding owner's reservation expires");
	admission.NoteForegroundWaiting(false);
}

void ReservationSurvivesFullSlots() {
	constexpr uint64_t GiB   = ManifestAdmission::GiB;
	constexpr size_t   Huge  = 2'000'000;
	const auto         start = ManifestAdmission::Clock::time_point {};
	const auto owner = std::thread::id {};
	const auto small = std::this_thread::get_id();
	const ManifestAdmissionSample sample {.total = 32 * GiB, .available = 7 * GiB, .process = 20 * GiB, .busy_cpus = 0.0, .cpus = 16};
	ManifestAdmission admission(2, nullptr);
	admission.Sample(start, sample);
	const auto running = admission.Admit(start, 1, true, small, start);
	Check(running.has_value(), "a small compilation runs");
	auto now = start + ManifestAdmission::StarveWait;
	admission.Sample(now, sample);
	Check(!admission.Admit(now, Huge, true, owner, start) && admission.Reserved().has_value(),
	      "a large compilation kept waiting for memory reserves its room");
	admission.SetLimit(1);
	const auto full_since = now;
	while (now < full_since + ManifestAdmission::ReservationLife + 1s) {
		now += 250ms;
		admission.Sample(now, sample);
		Check(!admission.Admit(now, Huge, true, owner, start) && admission.LastRefusal() == ManifestAdmission::Refusal::Limit,
		      "the owner is refused while every slot is taken");
	}
	Check(admission.Reserved().has_value(), "an owner refused only because every slot is taken keeps its reservation");
	admission.Finish(*running);
	admission.SetLimit(2);
	Check(!admission.Admit(now, 1, true, small, now), "small work does not pass the kept reservation when a slot frees");
	Check(admission.Admit(now, Huge, true, owner, start).has_value(), "the reservation owner takes the freed slot");
}

void GenericRefusalSkipsPipelines() {
	const auto pending = [](int stages) {
		uint8_t missing = 0;
		for (int i = 0; i < stages; ++i) AddManifestStage(missing, ManifestStage::Pending);
		return missing;
	};

	auto both = pending(2);
	Check(!FinishManifestPipelineStages(both).queue, "a pipeline waits for its pending stages");
	auto change = SettleManifestStage(both, ManifestStage::Built);
	Check(!change.queue && change.skipped == 0 && ManifestPipelineUnresolved(both), "one built stage is not enough");
	change = SettleManifestStage(both, ManifestStage::Built);
	Check(change.queue && !ManifestPipelineUnresolved(both), "the last built stage queues the pipeline");

	auto generic = pending(2);
	change = SettleManifestStage(generic, ManifestStage::Refused);
	Check(!change.queue && change.skipped == 1 && !ManifestPipelineUnresolved(generic),
	      "a refused generic stage skips its pipeline without leaving it unresolved");
	change = SettleManifestStage(generic, ManifestStage::Built);
	Check(!change.queue && change.skipped == 0 && generic == ManifestPipelineSkipped,
	      "a skipped pipeline is not queued by its other stages");
	change = SettleManifestStage(generic, ManifestStage::Refused);
	Check(change.skipped == 0, "a skipped pipeline is counted once");
	change = SettleManifestStage(generic, ManifestStage::Failed);
	Check(change.skipped == -1 && ManifestPipelineUnresolved(generic),
	      "a real failure still leaves a skipped pipeline unresolved");

	auto failed = pending(1);
	change = SettleManifestStage(failed, ManifestStage::Failed);
	Check(!change.queue && change.skipped == 0 && ManifestPipelineUnresolved(failed),
	      "a failed stage leaves its pipeline unresolved");
	change = SettleManifestStage(failed, ManifestStage::Refused);
	Check(change.skipped == 0 && ManifestPipelineUnresolved(failed), "a refusal cannot hide an earlier failure");

	uint8_t late = 0;
	AddManifestStage(late, ManifestStage::Refused);
	AddManifestStage(late, ManifestStage::Pending);
	change = FinishManifestPipelineStages(late);
	Check(!change.queue && change.skipped == 1 && !ManifestPipelineUnresolved(late),
	      "a pipeline added after its generic stage was refused is skipped at once");
	Check(!SettleManifestStage(late, ManifestStage::Built).queue, "its pending stage does not queue it");

	uint8_t mixed = 0;
	AddManifestStage(mixed, ManifestStage::Failed);
	AddManifestStage(mixed, ManifestStage::Refused);
	change = FinishManifestPipelineStages(mixed);
	Check(change.skipped == 0 && ManifestPipelineUnresolved(mixed), "a failed stage wins over a refused one");

	uint8_t ready = 0;
	Check(FinishManifestPipelineStages(ready).queue, "a pipeline with every stage built is queued at once");
}

void GenericProjectionsCoverMixedPairs() {
	constexpr auto none = ManifestNoStage;
	const std::array<uint32_t, 2> exact {10u, 11u};
	const std::array<uint32_t, 2> generic {20u, 21u};
	const std::array<uint32_t, 4> pair {0u, none, none, 1u};
	const auto has = [](const std::vector<std::array<uint32_t, 4>>& list, std::array<uint32_t, 4> stages) {
		return std::ranges::find(list, stages) != list.end();
	};

	auto projections = GenericStageProjections(pair, exact, generic);
	Check(projections.size() == 3u, "a pair with two generic forms gets three projections");
	Check(projections.front() == std::array<uint32_t, 4> {20u, none, none, 21u}, "the all-generic projection comes first");
	Check(has(projections, {20u, none, none, 11u}), "a generic vertex stage with the exact pixel stage is projected");
	Check(has(projections, {10u, none, none, 21u}), "the exact vertex stage with a generic pixel stage is projected");
	Check(!has(projections, {10u, none, none, 11u}), "the exact pipeline is not a projection");

	const std::array<uint32_t, 2> refused {20u, none};
	projections = GenericStageProjections(pair, exact, refused);
	Check(projections.size() == 1u && projections.front() == std::array<uint32_t, 4> {20u, none, none, 11u},
	      "a pixel stage without a generic form still lets the vertex stage be generic");

	const std::array<uint32_t, 2> recorded {10u, 21u};
	projections = GenericStageProjections(pair, recorded, generic);
	Check(projections.size() == 1u && projections.front() == std::array<uint32_t, 4> {20u, none, none, 21u},
	      "a recorded mixed pipeline projects to the all-generic one only");

	const std::array<uint32_t, 4> exact4 {10u, 11u, 12u, 13u};
	const std::array<uint32_t, 4> generic4 {20u, 21u, 22u, 23u};
	projections = GenericStageProjections({0u, 1u, 2u, 3u}, exact4, generic4);
	Check(projections.size() == 1u && projections.front() == generic4,
	      "a tessellation pipeline keeps a single all-generic projection");
	const std::array<uint32_t, 4> partial4 {20u, none, 22u, 23u};
	Check(GenericStageProjections({0u, 1u, 2u, 3u}, exact4, partial4).empty(),
	      "a tessellation pipeline with a stage lacking a generic form is not projected");
	Check(GenericStageProjections({0u, none, none, 5u}, exact, generic).empty(), "a stage outside the module list is not projected");
}

void GuestTraversalWarmup() {
	Check(!ManifestBuildsGuestTraversal(true, true, true, true, 0u),
	      "a native ray query module warms no guest BVH walk while the ray tracing check is off");
	Check(ManifestBuildsGuestTraversal(true, true, true, true, 1u),
	      "a native ray query module warms the guest BVH walk the ray tracing check compares against");
	Check(ManifestBuildsGuestTraversal(true, true, false, false, 0u),
	      "a compute module whose native build failed still warms the guest BVH walk");
	Check(!ManifestBuildsGuestTraversal(true, true, true, false, 1u), "a module without ray queries warms no guest BVH walk");
	Check(!ManifestBuildsGuestTraversal(false, true, true, true, 1u), "an emulated build warms no second guest BVH walk");
	Check(!ManifestBuildsGuestTraversal(true, false, true, true, 1u), "a graphics module warms no guest BVH walk");
}

}

void BlockedJobsSkipTheLoneWait() {
	constexpr size_t Words = 75'000;
	const auto start  = ManifestAdmission::Clock::time_point {};
	const auto caller = std::this_thread::get_id();
	ManifestAdmission admission(2, nullptr);
	ManifestAdmissionSample sample {.total = 16 * ManifestAdmission::GiB, .process = ManifestAdmission::GiB, .cpus = 8};
	sample.available = 512 * ManifestAdmission::MiB;
	admission.Sample(start, sample);
	admission.SetPlaying(true);
	Check(!admission.AdmitAwaitedForeground(start, Words, caller, start), "short memory keeps a fresh awaited draw waiting");
	const auto blocked = start + ManifestAdmission::BlockedLoneWait;
	admission.Sample(blocked, sample);
	Check(!admission.AdmitForeground(blocked, Words, true, caller, start), "speculative title work keeps the long lone wait");
	Check(!admission.Admit(blocked, Words, true, caller, start), "background work keeps the long lone wait");
	const auto awaited = admission.AdmitAwaitedForeground(blocked, Words, caller, start);
	Check(awaited.has_value(), "a lone awaited draw compiles once the short wait has passed");
	admission.Finish(*awaited);
	const auto promoted = admission.AdmitPromoted(blocked, Words, true, caller, start);
	Check(promoted.has_value(), "a lone promoted job compiles once the short wait has passed");
	admission.Finish(*promoted);
	const auto lone = start + ManifestAdmission::LoneWait;
	admission.Sample(lone, sample);
	Check(admission.AdmitForeground(lone, Words, true, caller, start).has_value(), "other title work still runs after the long lone wait");
}

int main() {
	ManifestDiscovery();
	GuestTraversalWarmup();
	ModuleScheduling();
	VideoWait();
	AdmissionSettings();
	MemoryAdmission();
	AwaitedDriverAdmission();
	BlockedJobsSkipTheLoneWait();
	TitleJobsDoNotWaitForStartupJobs();
	DriverCompilationsCappedWhileTitleRuns();
	PromotedJobsKeepTheCap();
	LargeDriverJobsAreReserved();
	PromotionRules();
	CompileQueueKeepsLoadsAndTitleFirst();
	DriverCheckpointAdmission();
	OptimizationAdmission();
	CpuAdmission();
	LearnedEstimate();
	LearnedEstimateFollowsMeasuredUse();
	MemoryFloorStaysLow();
	GameGrowthIsNotLearned();
	GuestGrowthDoesNotSpendReservations();
	CompilationGrowthStillLearned();
	PlayingGrowthIsNotLearnedWithoutThreadMeasure();
	LargeJobsDoNotStarve();
	ReservationYieldsToWaitingTitle();
	ReservationSurvivesFullSlots();
	GenericRefusalSkipsPipelines();
	GenericProjectionsCoverMixedPairs();
	return 0;
}
