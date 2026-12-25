#include "prx/libc/include/Api.hpp"
#include "prx/libkernel/KernelErrors.hpp"
#include "prx/libkernel/include/Api.hpp"
#include "prx/libkernel/Pthread/include/Cond.hpp"
#include "prx/libkernel/Pthread/include/Mutex.hpp"
#include "prx/libkernel/Time/include/Time.hpp"
#include "prx/libkernel/Time/include/TimedWait.hpp"
#include "SceTypes.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string_view>
#include <thread>

static void Require(bool value, std::source_location location = std::source_location::current()) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s:%u\n", location.function_name(), static_cast<unsigned>(location.line()));
    std::abort();
}

using Clock = std::chrono::steady_clock;

static constexpr std::uint64_t Millisecond = 1000000ULL;

static std::uint64_t GuestNanos() {
    return KernelGuestClockNanos_nid_no_patch();
}

static std::uint64_t RealNanos(Clock::duration duration) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
}

static std::uint64_t ClockNanos(int clockId) {
    KernelTimespec time{};
    Require(clock_gettime_nid_postfix(clockId, &time) == 0);
    return static_cast<std::uint64_t>(time.tv_sec) * 1000000000ULL + static_cast<std::uint64_t>(time.tv_nsec);
}

static std::uint64_t MonotonicNanos() {
    return ClockNanos(4);
}

static std::uint64_t ProcessElapsedNanos() {
    return ClockNanos(15);
}

static bool SameMonotonicTimeDomain() {
#ifdef _WIN32
    return true;
#else
    const char* scale = std::getenv("APS5_TIME_SCALE");
    return scale == nullptr || std::strtod(scale, nullptr) == 1.0;
#endif
}

static void PausedTimeIsNotCounted() {
    const auto before = sceKernelGetProcessTime();
    KernelPauseGuestClock_nid_no_patch();
    KernelPauseGuestClock_nid_no_patch();
    const auto paused = sceKernelGetProcessTime();
    const auto pausedNanos = MonotonicNanos();
    const auto pausedTsc = sceKernelReadTsc();
    Require(paused >= before);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    KernelResumeGuestClock_nid_no_patch();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Require(sceKernelGetProcessTime() == paused);
    Require(MonotonicNanos() == pausedNanos);
    Require(sceKernelReadTsc() == pausedTsc);
    KernelResumeGuestClock_nid_no_patch();
    const auto resumed = sceKernelGetProcessTime();
    const auto resumedTsc = sceKernelReadTsc();
    const auto frequency = sceKernelGetTscFrequency();
    Require(resumed >= paused);
    Require(resumedTsc >= pausedTsc);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    Require(sceKernelGetProcessTime() - resumed >= 15000);
    Require((sceKernelReadTsc() - resumedTsc) * 1000000 / frequency >= 15000);
    KernelResumeGuestClock_nid_no_patch();
    const auto unbalanced = sceKernelGetProcessTime();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Require(sceKernelGetProcessTime() > unbalanced);
}

static void ClockStaysMonotonicWhileToggled() {
    std::atomic<bool> stop{false};
    std::atomic<bool> backwards{false};
    std::thread reader([&] {
        auto last = MonotonicNanos();
        auto lastTsc = sceKernelReadTsc();
        while (!stop.load()) {
            const auto now = MonotonicNanos();
            const auto nowTsc = sceKernelReadTsc();
            if (now < last || nowTsc < lastTsc) backwards.store(true);
            last = now;
            lastTsc = nowTsc;
        }
    });
    for (unsigned i = 0; i < 2000; ++i) {
        KernelPauseGuestClock_nid_no_patch();
        std::this_thread::yield();
        KernelResumeGuestClock_nid_no_patch();
    }
    stop.store(true);
    reader.join();
    Require(!backwards.load());
}

struct TimedConditionContext {
    PthreadMutex mutex = nullptr;
    PthreadCond cond = nullptr;
    std::atomic<bool> entered{false};
    std::atomic<bool> finished{false};
    int result = 0;
    std::uint64_t guestElapsed = 0;
};

static void* APS5_VABI TimedConditionWaiter(void* arg) {
    auto& context = *static_cast<TimedConditionContext*>(arg);
    Require(scePthreadMutexLock(&context.mutex) == 0);
    const auto start = TimedWait::ClockNanos();
    context.entered.store(true, std::memory_order_release);
    context.result = scePthreadCondTimedwait(&context.cond, &context.mutex, 300000);
    context.guestElapsed = TimedWait::ClockNanos() - start;
    Require(scePthreadMutexUnlock(&context.mutex) == 0);
    context.finished.store(true, std::memory_order_release);
    return nullptr;
}

static void TimedConditionExcludesPausedTime() {
    TimedConditionContext context;
    Require(scePthreadMutexInit(&context.mutex, nullptr, nullptr) == 0);
    Require(scePthreadCondInit(&context.cond, nullptr, nullptr) == 0);
    Pthread thread = nullptr;
    Require(scePthreadCreate(&thread, nullptr, TimedConditionWaiter, &context, nullptr) == 0);

    const auto entryDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!context.entered.load(std::memory_order_acquire)) {
        Require(std::chrono::steady_clock::now() < entryDeadline);
        std::this_thread::yield();
    }

    const auto lockDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        const int result = scePthreadMutexTrylock(&context.mutex);
        if (result == 0) break;
        Require(result == SCE_KERNEL_ERROR_EBUSY);
        Require(std::chrono::steady_clock::now() < lockDeadline);
        std::this_thread::yield();
    }
    Require(!context.finished.load(std::memory_order_acquire));
    KernelPauseGuestClock_nid_no_patch();
    Require(scePthreadMutexUnlock(&context.mutex) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(450));
    Require(!context.finished.load(std::memory_order_acquire));
    KernelResumeGuestClock_nid_no_patch();

    const auto finishDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!context.finished.load(std::memory_order_acquire)) {
        Require(std::chrono::steady_clock::now() < finishDeadline);
        std::this_thread::yield();
    }
    Require(scePthreadJoin(thread, nullptr) == 0);
    Require(context.result == SCE_KERNEL_ERROR_ETIMEDOUT);
    Require(context.guestElapsed >= 300000000ULL);
    Require(scePthreadCondDestroy(&context.cond) == 0);
    Require(scePthreadMutexDestroy(&context.mutex) == 0);
}

static void ProcessElapsedClockFollowsThePause() {
    KernelPauseGuestClock_nid_no_patch();
    const auto elapsed = ProcessElapsedNanos();
    Require(sceKernelGetProcessTime() == elapsed / 1000);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Require(ProcessElapsedNanos() == elapsed);
    KernelResumeGuestClock_nid_no_patch();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto before = sceKernelGetProcessTime();
    const auto resumed = ProcessElapsedNanos();
    const auto after = sceKernelGetProcessTime();
    Require(resumed > elapsed);
    const auto resumedMicros = resumed / 1000;
    Require(before <= resumedMicros && resumedMicros <= after);
}

static void MonotonicClocksAgree() {
    const auto outerStart = MonotonicNanos();
    const auto innerStart = sceKernelGetProcessTime();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto innerEnd = sceKernelGetProcessTime();
    const auto outerEnd = MonotonicNanos();
    Require(outerEnd - outerStart + 1000 >= (innerEnd - innerStart) * 1000);
    const auto processStart = sceKernelGetProcessTime();
    const auto monotonicStart = MonotonicNanos();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto monotonicEnd = MonotonicNanos();
    const auto processEnd = sceKernelGetProcessTime();
    Require((processEnd - processStart + 1) * 1000 >= monotonicEnd - monotonicStart);
}

static void DisabledPauseKeepsRealTime() {
    const auto nanos = MonotonicNanos();
    const auto elapsed = ProcessElapsedNanos();
    const auto tsc = sceKernelReadTsc();
    KernelPauseGuestClock_nid_no_patch();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Require(MonotonicNanos() > nanos);
    Require(ProcessElapsedNanos() - elapsed >= 15 * Millisecond);
    Require(sceKernelReadTsc() > tsc);
    KernelResumeGuestClock_nid_no_patch();
    Require(KernelGuestClockPausedNanos_nid_no_patch() == 0);
    const auto start = Clock::now();
    Require(sceKernelUsleep_nid_postfix(20000) == 0);
    Require(RealNanos(Clock::now() - start) >= 20 * Millisecond);
    const std::int64_t sleepNanos = 20 * Millisecond;
    const auto libcxxStart = Clock::now();
    _ZNSt3__111this_thread9sleep_forERKNS_6chrono8durationIxNS_5ratioILl1ELl1000000000EEEEE_nid_postfix(&sleepNanos);
    Require(RealNanos(Clock::now() - libcxxStart) >= 20 * Millisecond);
}

int main(int argc, char** argv) {
    Require(argc == 2);
    const std::string_view expected = argv[1];
    Require(expected == "enabled" || expected == "disabled");
    const bool pauseEnabled = KernelGuestClockPauseEnabled_nid_no_patch();
    Require(pauseEnabled == (expected == "enabled"));
    if (SameMonotonicTimeDomain()) MonotonicClocksAgree();
    if (!pauseEnabled) {
        DisabledPauseKeepsRealTime();
        return 0;
    }
    PausedTimeIsNotCounted();
    ProcessElapsedClockFollowsThePause();
    ClockStaysMonotonicWhileToggled();
    TimedConditionExcludesPausedTime();
    return 0;
}
