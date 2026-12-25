#include "prx/libSceRudp/include/Api.hpp"
#include "SceTypes.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

namespace ObservedWait {

using TimedWait::DeadlineNanos;
using TimedWait::SleepNanos;

thread_local std::latch* registered = nullptr;
thread_local bool blocked = false;
thread_local std::latch* holdWoken = nullptr;
thread_local std::latch* releaseWoken = nullptr;

struct Condition : TimedWait::Condition {
    template <class Predicate>
    static auto Observe(Predicate ready) {
        return [ready] {
            if (ready()) return true;
            if (!blocked && registered) registered->count_down();
            blocked = true;
            return false;
        };
    }

    template <class Lock, class Predicate>
    void Wait(Lock& lock, Predicate ready) {
        TimedWait::Condition::Wait(lock, Observe(ready));
        if (holdWoken) {
            auto* woken = holdWoken;
            auto* release = releaseWoken;
            holdWoken = nullptr;
            releaseWoken = nullptr;
            lock.unlock();
            woken->count_down();
            release->wait();
            lock.lock();
        }
    }

    template <class Lock, class Predicate>
    bool WaitUntil(Lock& lock, std::uint64_t deadline, Predicate ready) {
        return TimedWait::Condition::WaitUntil(lock, deadline, Observe(ready));
    }
};

}

#define TimedWait ObservedWait
#include "prx/libSceRudp/Export.cpp"
#undef TimedWait

namespace {

constexpr int NotInitialized = static_cast<int>(0x80770001u);
constexpr int Cancelled = static_cast<int>(0x80770014u);
constexpr int InvalidPoll = static_cast<int>(0x8077001Fu);
constexpr std::uint64_t Forever = std::numeric_limits<std::uint64_t>::max();
constexpr int Rounds = 20;

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "Rudp poll drain: %s\n", message);
    std::abort();
}

struct Round {
    int callResult;
    int backWhenReturned;
    std::vector<int> results;
};

template <typename Call>
Round RunRound(int poll, const std::vector<std::uint64_t>& timeouts, Call call) {
    std::atomic<int> entering{0};
    std::atomic<int> back{0};
    std::vector<int> results(timeouts.size(), 0);
    std::vector<std::thread> waiters;
    for (std::size_t index = 0; index < timeouts.size(); ++index) {
        waiters.emplace_back([&, index] {
            std::array<RudpPollEvent, 4> events{};
            entering.fetch_add(1);
            results[index] = sceRudpPollWait(poll, events.data(), static_cast<std::uint32_t>(events.size()), timeouts[index]);
            back.fetch_add(1);
        });
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (entering.load() != static_cast<int>(timeouts.size()) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const int callResult = call();
    const int backWhenReturned = back.load();
    for (auto& waiter : waiters) waiter.join();
    return {callResult, backWhenReturned, results};
}

void CheckCancelWhileDraining() {
    const int poll = sceRudpPollCreate(1);
    Require(poll > 0, "sceRudpPollCreate failed");
    std::latch waiterBlocked(1);
    std::latch waiterDraining(1);
    std::latch releaseDraining(1);
    std::latch secondCancelObserved(1);
    std::atomic<bool> secondCancelReturnedEarly{false};
    std::atomic<bool> secondCancelBlocked{false};
    std::thread waiter([poll, &waiterBlocked, &waiterDraining, &releaseDraining] {
        ObservedWait::registered = &waiterBlocked;
        ObservedWait::blocked = false;
        ObservedWait::holdWoken = &waiterDraining;
        ObservedWait::releaseWoken = &releaseDraining;
        std::array<RudpPollEvent, 4> events{};
        const int result = sceRudpPollWait(poll, events.data(), events.size(), Forever);
        Require(result == Cancelled, "a cancelled poll waiter did not return 0x80770014");
    });
    waiterBlocked.wait();
    std::thread firstCancel([poll] {
        Require(sceRudpPollCancel(poll) == 0, "first sceRudpPollCancel failed");
    });
    waiterDraining.wait();
    std::thread secondCancel([poll, &secondCancelObserved, &secondCancelReturnedEarly, &secondCancelBlocked] {
        ObservedWait::registered = &secondCancelObserved;
        ObservedWait::blocked = false;
        Require(sceRudpPollCancel(poll) == 0, "second sceRudpPollCancel failed");
        const bool blocked = ObservedWait::blocked;
        secondCancelBlocked.store(blocked);
        if (!blocked) {
            secondCancelReturnedEarly.store(true);
            secondCancelObserved.count_down();
        }
    });
    secondCancelObserved.wait();
    Require(!secondCancelReturnedEarly.load(), "sceRudpPollCancel returned while a waiter was draining");
    releaseDraining.count_down();
    waiter.join();
    firstCancel.join();
    secondCancel.join();
    Require(secondCancelBlocked.load(), "sceRudpPollCancel did not wait for draining waiters");
    std::array<RudpPollEvent, 4> events{};
    Require(sceRudpPollWait(poll, events.data(), events.size(), 0) == 0,
            "sceRudpPollCancel armed cancelPending while a waiter was draining");
    Require(sceRudpPollDestroy(poll) == 0, "sceRudpPollDestroy failed");
}

}

int main() {
    alignas(16) static std::array<unsigned char, 0x10000> pool{};
    Require(sceRudpInit_nid_postfix(pool.data(), static_cast<int>(pool.size())) == 0, "sceRudpInit failed");

    CheckCancelWhileDraining();
    CheckDrain({Forever, 10000000}, [](int poll) {
        Require(sceRudpPollDestroy(poll) == 0, "sceRudpPollDestroy with waiters failed");
    });
    CheckDrain({Forever}, [](int) {
        Require(sceRudpEnd() == 0, "sceRudpEnd with a waiter failed");
    });
    Require(sceRudpInit_nid_postfix(pool.data(), static_cast<int>(pool.size())) == 0, "sceRudpInit after sceRudpEnd failed");
    Require(sceRudpEnd() == 0, "the last sceRudpEnd failed");
    std::puts("Rudp poll drain tests passed");
    return 0;
}
