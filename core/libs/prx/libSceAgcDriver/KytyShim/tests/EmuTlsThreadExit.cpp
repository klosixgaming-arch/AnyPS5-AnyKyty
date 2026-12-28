#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr std::uint64_t Seed = 0x6b7974795f746c73ull;
constexpr int Threads = 8;
constexpr int Rounds = 4;
constexpr std::size_t Values = 64;
constexpr int Touched = 100;

std::atomic<int> constructed{0};
std::atomic<int> destroyed{0};
std::atomic<int> moved{0};
std::atomic<int> damaged{0};
bool checkMainTeardown = false;

struct Probe {
    std::uint64_t value = Seed;
    std::vector<int> values = std::vector<int>(Values, 7);
    Probe();
    ~Probe();
};

thread_local Probe probe;
thread_local volatile std::uint64_t lateValue = 0;

struct TeardownCheck {
    ~TeardownCheck() {
        const DWORD slot = TlsAlloc();
        if (slot == TLS_OUT_OF_INDEXES) std::abort();
        void* const sentinel = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x5a5a5a5aull));
        if (!TlsSetValue(slot, sentinel)) std::abort();
        lateValue = 0x12345678ull;
        if (TlsGetValue(slot) != sentinel || lateValue != 0x12345678ull) std::abort();
        TlsFree(slot);
        if (checkMainTeardown) {
            const int expected = Rounds * Threads * 2 + 1;
            if (constructed.load() != expected || destroyed.load() != expected || moved.load() != 0 || damaged.load() != 0) {
                std::fprintf(stderr, "kyty_shim_emutls: main teardown %d constructed and %d destroyed of %d, %d moved, %d damaged\n", constructed.load(), destroyed.load(), expected, moved.load(), damaged.load());
                std::abort();
            }
            std::puts("kyty_shim_emutls: ok");
        }
    }
};

TeardownCheck teardownCheck;

Probe::Probe() {
    constructed.fetch_add(1);
}

Probe::~Probe() {
    if (this != &probe) moved.fetch_add(1);
    if (value != Seed || values.size() != Values || values[0] < Touched || values[Values - 1] != 7) damaged.fetch_add(1);
    lateValue = value;
    if (lateValue != Seed) damaged.fetch_add(1);
    destroyed.fetch_add(1);
}

void Touch(int round) {
    probe.values[0] = Touched + round;
}

DWORD WINAPI WinThreadEntry(LPVOID parameter) {
    Touch(static_cast<int>(reinterpret_cast<std::intptr_t>(parameter)));
    return 0;
}

}

int main() {
    for (int round = 0; round < Rounds; ++round) {
        std::vector<std::thread> threads;
        for (int index = 0; index < Threads; ++index) threads.emplace_back(Touch, round);
        for (auto& thread : threads) thread.join();
    }
    for (int round = 0; round < Rounds; ++round) {
        std::vector<HANDLE> handles;
        bool failed = false;
        for (int index = 0; index < Threads; ++index) {
            HANDLE handle = CreateThread(nullptr, 0, WinThreadEntry, reinterpret_cast<LPVOID>(static_cast<std::intptr_t>(round)), 0, nullptr);
            if (handle == nullptr) {
                failed = true;
                break;
            }
            handles.push_back(handle);
        }
        const bool waited = handles.empty() || WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(), TRUE, INFINITE) == WAIT_OBJECT_0;
        for (HANDLE handle : handles) CloseHandle(handle);
        if (failed || !waited) return 1;
    }
    const int expected = Rounds * Threads * 2;
    if (constructed.load() != expected || destroyed.load() != expected || moved.load() != 0 || damaged.load() != 0) {
        std::fprintf(stderr, "kyty_shim_emutls: %d thread_local objects constructed and %d destroyed of %d, %d destroyed away from their thread's storage, %d with changed values\n", constructed.load(), destroyed.load(), expected, moved.load(), damaged.load());
        return 1;
    }
    checkMainTeardown = true;
    Touch(0);
    return 0;
}
