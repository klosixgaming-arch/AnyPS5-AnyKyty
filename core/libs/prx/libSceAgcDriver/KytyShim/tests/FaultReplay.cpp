#include "FaultReplay.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>
#include <utility>
#include <cpuid.h>
#ifndef _WIN32
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

namespace Replay = KytyShim::FaultReplay;

constexpr std::size_t   PageSize = 4096;
constexpr std::uint64_t Word     = 0x1122334455667788ull;
constexpr std::uint8_t  Byte     = 0xAB;

std::uint8_t*              g_guest   = nullptr;
std::uint8_t*              g_backing = nullptr;
std::atomic<int>           g_replays {0};
std::atomic<int>           g_fallbacks {0};
std::atomic<int>           g_traps {0};
std::atomic<int>           g_steps {0};
std::atomic<bool>          g_eligible {true};
std::atomic<std::uint64_t> g_last_size {0};
std::atomic<std::uint64_t> g_blocked_begin {0};
std::atomic<std::uint64_t> g_blocked_end {0};
std::atomic<std::size_t>   g_snapshot_bytes {0};
alignas(8) std::uint64_t    g_snapshot_value = 0;
std::atomic<int>           g_store_replays {0};
std::atomic<std::uint64_t> g_stored_begin {0};
std::atomic<std::uint64_t> g_stored_size {0};
std::atomic<bool>          g_allow_emulate {false};
Replay::ReplayStormTracker* g_storm = nullptr;
std::atomic<std::uint64_t>  g_storm_now {0};
#ifndef _WIN32
std::atomic<bool>          g_raise_on_replay {false};
std::atomic<int>           g_user_traps {-1};
std::atomic<std::uint64_t> g_user_value {0};
#endif

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "kyty_shim_fault_replay: %s\n", message);
    std::abort();
}

int Register(std::initializer_list<std::uint8_t> bytes) {
    std::array<std::uint8_t, 32> code {};
    std::size_t                  i = 0;
    for (const auto b : bytes) code[i++] = b;
    return Replay::ReplayRegister(code.data());
}

std::uint8_t Width(std::initializer_list<std::uint8_t> bytes) {
    std::array<std::uint8_t, 32> code {};
    std::size_t                  i = 0;
    for (const auto b : bytes) code[i++] = b;
    Replay::Operand operand;
    return Replay::Decode(code.data(), operand) ? operand.width : 0;
}

const void* Backing(std::uint64_t ea, std::uint64_t size) {
    const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
    if (ea < guest || ea + size > guest + PageSize) return nullptr;
    return g_backing + (ea - guest);
}

bool ProtectGuest(bool readable, bool writable = false) {
#ifdef _WIN32
    DWORD previous;
    return VirtualProtect(g_guest, PageSize, writable ? PAGE_READWRITE : readable ? PAGE_READONLY : PAGE_NOACCESS, &previous) != 0;
#else
    return ::mprotect(g_guest, PageSize, writable ? PROT_READ | PROT_WRITE : readable ? PROT_READ : PROT_NONE) == 0;
#endif
}

void NoteFinished(const Replay::StoreRange& stored) {
    if (stored.size == 0) return;
    ++g_store_replays;
    g_stored_begin = stored.begin;
    g_stored_size  = stored.size;
}

bool ReplayWriteFault(Replay::Context& context, std::uint64_t address) {
    const auto eligible = [](std::uint64_t ea, std::uint64_t size) {
        const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
        return g_eligible.load() && ea >= guest && ea + size <= guest + PageSize;
    };
    if (g_allow_emulate.load()) {
        Replay::StoreRange emulated;
        if (!Replay::StartStore(context, address, eligible, Backing, &emulated)) return false;
        NoteFinished(emulated);
    } else if (!Replay::StartStore(context, address, eligible, Backing)) {
        return false;
    }
    ++g_replays;
    return true;
}

bool StepReadFault(Replay::Context& context, std::uint64_t address) {
    const auto protected_by_us = [](std::uint64_t ea) {
        const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
        return g_eligible.load() && ea >= guest && ea < guest + PageSize;
    };
    if (!Replay::StepAddressOnly(context, address, protected_by_us)) return false;
    ++g_steps;
    return true;
}

bool ReplayReadFault(Replay::Context& context, std::uint64_t address) {
    const auto eligible = [address](std::uint64_t ea, std::uint64_t size) {
        g_last_size.store(size);
        if (!g_eligible.load()) return false;
        const auto blocked_begin = g_blocked_begin.load();
        const auto blocked_end   = g_blocked_end.load();
        if (blocked_begin < blocked_end && ea + size > blocked_begin && ea < blocked_end) return false;
        return g_storm == nullptr ||
               !g_storm->ShouldRetire(address, [] { return g_storm_now.fetch_add(1000, std::memory_order_relaxed); });
    };
    if (g_snapshot_bytes.load() != 0) {
        const auto from_copy = [](std::uint64_t, std::uint64_t) { return &g_snapshot_value; };
        const auto exact = [address](std::uint64_t ea, std::uint64_t size) {
            return ea == address && size == g_snapshot_bytes.load();
        };
        if (!Replay::Start(context, address, exact, from_copy, true, g_allow_emulate.load())) return false;
    } else if (!Replay::Start(context, address, eligible, Backing, false, g_allow_emulate.load())) {
        return false;
    }
    ++g_replays;
    return true;
}

#ifdef _WIN32
LONG CALLBACK OnVectoredException(EXCEPTION_POINTERS* exception) {
    const auto& record = *exception->ExceptionRecord;
    auto& context = *exception->ContextRecord;
    if (record.ExceptionCode == EXCEPTION_SINGLE_STEP) {
        Replay::StoreRange stored;
        if (!Replay::Finish(context, true, &stored)) return EXCEPTION_CONTINUE_SEARCH;
        NoteFinished(stored);
        ++g_traps;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 ||
        record.ExceptionInformation[0] > 1) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const auto address = record.ExceptionInformation[1];
    const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
    if (address < guest || address - guest >= PageSize) return EXCEPTION_CONTINUE_SEARCH;
    const bool write = record.ExceptionInformation[0] == 1;
    if (!write && StepReadFault(context, address)) return EXCEPTION_CONTINUE_EXECUTION;
    if (write ? ReplayWriteFault(context, address) : ReplayReadFault(context, address)) return EXCEPTION_CONTINUE_EXECUTION;
    ++g_fallbacks;
    return ProtectGuest(true, write) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
#else
void OnSegv(int, siginfo_t* info, void* native) {
    auto&      context = *static_cast<ucontext_t*>(native);
    const auto address = reinterpret_cast<std::uint64_t>(info->si_addr);
    const bool write   = (static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_ERR]) & 2u) != 0;
    if (!write && StepReadFault(context, address)) return;
    if (write ? ReplayWriteFault(context, address) : ReplayReadFault(context, address)) {
        if (g_raise_on_replay.exchange(false)) ::raise(SIGUSR1);
        return;
    }
    g_fallbacks++;
    (void)ProtectGuest(true, write);
}

void OnTrap(int, siginfo_t*, void* native) {
    Replay::StoreRange stored;
    if (!Replay::Finish(*static_cast<ucontext_t*>(native), true, &stored)) {
        static const char message[] = "kyty_shim_fault_replay: SIGTRAP not claimed\n";
        (void)!::write(2, message, sizeof(message) - 1);
        ::_exit(1);
    }
    NoteFinished(stored);
    g_traps++;
}

void OnUser(int) {
    g_user_traps = g_traps.load();
    g_user_value = *reinterpret_cast<volatile std::uint64_t*>(g_guest + 64);
}

void Install(int number, void (*handler)(int, siginfo_t*, void*), int blocked) {
    struct sigaction action {};
    action.sa_sigaction = handler;
    action.sa_flags     = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    if (blocked != 0) sigaddset(&action.sa_mask, blocked);
    Require(::sigaction(number, &action, nullptr) == 0, "sigaction failed");
}
#endif

struct Outcome {
    int replays;
    int fallbacks;
    int traps;
};

template <typename Body>
Outcome Run(Body&& body, bool eligible = true) {
    g_eligible = eligible;
    Require(ProtectGuest(false), "could not protect the guest view");
    const int replays   = g_replays;
    const int fallbacks = g_fallbacks;
    const int traps     = g_traps;
    body();
    const Outcome outcome {g_replays - replays, g_fallbacks - fallbacks, g_traps - traps};
    if (!g_allow_emulate.load()) {
        Require(outcome.traps == outcome.replays, "a replay did not receive exactly one single-step event");
    }
    return outcome;
}

std::uint64_t Address(std::size_t offset) {
    return reinterpret_cast<std::uint64_t>(g_guest + offset);
}

std::uint64_t LoadThrough(std::uint64_t address, std::uint64_t& base_after) {
    std::uint64_t value = 0;
    std::uint64_t base  = address;
    asm volatile("mov (%1), %0" : "=&r"(value), "+d"(base) : : "memory");
    base_after = base;
    return value;
}

std::uint32_t LoadDwordThrough(std::uint64_t address, std::uint64_t& base_after) {
    std::uint32_t value = 0;
    std::uint64_t base  = address;
    asm volatile("movl (%1), %k0" : "=&r"(value), "+d"(base) : : "memory");
    base_after = base;
    return value;
}

std::uint8_t LoadByteThrough(std::uint64_t address, std::uint64_t& base_after) {
    std::uint32_t value = 0;
    std::uint64_t base  = address;
    asm volatile("movzbl (%1), %k0" : "=&r"(value), "+d"(base) : : "memory");
    base_after = base;
    return static_cast<std::uint8_t>(value);
}

std::uint64_t LoadSelf(std::uint64_t address) {
    asm volatile("mov (%0), %0" : "+d"(address) : : "memory");
    return address;
}

std::uint64_t LoadDwordSelf(std::uint64_t address) {
    asm volatile("movl (%0), %k0" : "+d"(address) : : "memory");
    return address;
}

bool CompareSelf(std::uint64_t address) {
    bool equal = false;
    asm volatile("cmp (%1), %1\n\tsete %0" : "=&q"(equal) : "D"(address) : "cc", "memory");
    return equal;
}

std::uint64_t AddSelf(std::uint64_t address) {
    asm volatile("add 8(%0), %0" : "+b"(address) : : "cc", "memory");
    return address;
}

std::uint64_t LoadLowByteSelf(std::uint64_t address) {
    asm volatile("movb (%0), %%al" : "+a"(address) : : "memory");
    return address;
}

std::uint64_t LoadHighByteSelf(std::uint64_t address) {
    asm volatile("movb (%0), %%ah" : "+a"(address) : : "memory");
    return address;
}

std::uint64_t ZeroHighBitsSelf(std::uint64_t address) {
    std::uint64_t value = 0;
    asm volatile("bzhi %1, (%1), %0" : "=&a"(value) : "c"(address) : "memory");
    return value;
}

std::uint64_t ZeroHighBits(std::uint64_t address, std::uint64_t bits) {
    std::uint64_t value = 0;
    asm volatile("bzhi %2, (%1), %0" : "=&a"(value) : "c"(address), "d"(bits) : "memory");
    return value;
}

void Decoding() {
    const std::array<std::uint8_t, 3> load32 {0x44, 0x8b, 0x02};
    const std::array<std::uint8_t, 3> load64 {0x48, 0x8b, 0x02};
    const std::array<std::uint8_t, 3> load16 {0x66, 0x8b, 0x02};
    const std::array<std::uint8_t, 3> store {0x48, 0x89, 0x02};
    Require(Replay::PlainLoadSize(load32.data()) == 4 && Replay::PlainLoadSize(load64.data()) == 8,
            "wrong scalar read width");
    Require(!Replay::PlainLoadSize(load16.data()) && !Replay::PlainLoadSize(store.data()),
            "unsupported operand accepted as a scalar read");
    Require(Register({0x48, 0x3B, 0x3F}) == -1, "cmp rdi, [rdi] would be replayed");
    Require(Register({0x48, 0x03, 0x5B, 0x08}) == -1, "add rbx, [rbx+8] would be replayed");
    Require(Register({0x48, 0x8B, 0x02}) == 2, "mov rax, [rdx] would not be replayed through rdx");
    Require(Register({0x48, 0x8B, 0x12}) == 2, "mov rdx, [rdx] would not be replayed");
    Require(Register({0x8A, 0x00}) == -1, "mov al, [rax] would be replayed");
    Require(Register({0x8A, 0x20}) == -1, "mov ah, [rax] would be replayed");
    Require(Register({0x40, 0x8A, 0x20}) == 0, "mov spl, [rax] would not be replayed");
    Require(Register({0x8A, 0x38}) == 0, "mov bh, [rax] would not be replayed");
    Require(Register({0x66, 0x8B, 0x00}) == -1, "mov ax, [rax] would be replayed");
    Require(Register({0x0F, 0xB6, 0x00}) == 0, "movzx eax, byte [rax] would not be replayed");
    Require(Register({0x66, 0x0F, 0xB6, 0x00}) == -1, "movzx ax, byte [rax] would be replayed");
    Require(Register({0x48, 0x0F, 0x44, 0x00}) == -1, "cmove rax, [rax] would be replayed");
    Require(Register({0x48, 0x0F, 0xA3, 0x00}) == -1, "bt [rax], rax would be replayed");
    Require(Register({0x48, 0x0F, 0xAF, 0x00}) == -1, "imul rax, [rax] would be replayed");
    Require(Register({0x48, 0x6B, 0x00, 0x05}) == 0, "imul rax, [rax], 5 would not be replayed");
    Require(Register({0x48, 0x0F, 0xBC, 0x00}) == -1, "bsf rax, [rax] would be replayed");
    Require(Register({0xF3, 0x48, 0x0F, 0xBC, 0x00}) == 0, "tzcnt rax, [rax] would not be replayed");
    Require(Register({0xF2, 0x48, 0x0F, 0x38, 0xF1, 0x00}) == -1, "crc32 rax, [rax] would be replayed");
    Require(Register({0x45, 0x3B, 0x00}) == -1, "cmp r8d, [r8] would be replayed");
    Require(Register({0x44, 0x3B, 0x00}) == 0, "cmp r8d, [rax] would not be replayed");
    Require(Register({0x41, 0x3B, 0x00}) == 8, "cmp eax, [r8] would not be replayed");
    Require(Register({0x48, 0x03, 0x04, 0x18}) == -1, "add rax, [rax+rbx] would be replayed");
    Require(Register({0x48, 0x03, 0x1C, 0x18}) == 0, "add rbx, [rax+rbx] would not be replayed through rax");
    Require(Register({0xC4, 0xE2, 0xF8, 0xF5, 0x04, 0x19}) == 1, "bzhi rax, [rcx+rbx], rax would not be replayed");
    Require(Register({0xC4, 0xE2, 0xF0, 0xF5, 0x04, 0x19}) == -1, "bzhi rax, [rcx+rbx], rcx would be replayed");
    Require(Register({0xC4, 0xE2, 0xF1, 0xF7, 0x01}) == -1, "shlx rax, [rcx], rcx would be replayed");
    Require(Register({0xC5, 0xF8, 0x10, 0x00}) == 0, "vmovups xmm0, [rax] would not be replayed");
    Require(Register({0x0F, 0xAE, 0x08}) == -1, "fxrstor [rax] would be replayed");
    Require(Register({0x0F, 0xAE, 0x28}) == -1, "xrstor [rax] would be replayed");
    Require(Register({0xDD, 0x20}) == -1, "frstor [rax] would be replayed");
    Require(Register({0x0F, 0xAE, 0x10}) == 0, "ldmxcsr [rax] would not be replayed");
    Require(Register({0xF7, 0x20}) == -1, "mul [rax] would be replayed");
    Require(Register({0x48, 0x8B, 0x05, 0x00, 0x00, 0x00, 0x00}) == -1, "a RIP-relative load would be replayed");
    Require(Register({0x01, 0x00}) == -1, "add [rax], eax would be replayed");
    Require(Register({0x39, 0x08}) == 0, "cmp [rax], ecx would not be replayed");
    Require(Register({0x80, 0x00, 0x01}) == -1, "add byte [rax], 1 would be replayed");
    Require(Register({0x80, 0x38, 0x01}) == 0, "cmp byte [rax], 1 would not be replayed");
    Require(Register({0xF7, 0x00, 0x01, 0x00, 0x00, 0x00}) == 0, "test dword [rax], 1 would not be replayed");
    Require(Register({0xF7, 0x18}) == -1, "neg dword [rax] would be replayed");
    Require(Register({0xFF, 0x00}) == -1, "inc dword [rax] would be replayed");
    Require(Register({0xFF, 0x10}) == 0, "call [rax] would not be replayed");
    Require(Register({0x87, 0x08}) == -1, "xchg [rax], ecx would be replayed");
    Require(Register({0xD1, 0x20}) == -1, "shl dword [rax], 1 would be replayed");
    Require(Register({0x0F, 0xBA, 0x20, 0x01}) == 0, "bt dword [rax], 1 would not be replayed");
    Require(Register({0x0F, 0xBA, 0x28, 0x01}) == -1, "bts dword [rax], 1 would be replayed");
    Require(Register({0x0F, 0xAB, 0x08}) == -1, "bts [rax], ecx would be replayed");
    Require(Register({0x0F, 0xB1, 0x08}) == -1, "cmpxchg [rax], ecx would be replayed");
    Require(Register({0x0F, 0xC1, 0x08}) == -1, "xadd [rax], ecx would be replayed");
    Require(Register({0x0F, 0xA5, 0x08}) == -1, "shld [rax], ecx, cl would be replayed");
    Require(Width({0x8A, 0x02}) == 1 && Width({0x0F, 0xB6, 0x02}) == 1 &&
                Width({0x48, 0x0F, 0xBE, 0x02}) == 1 && Width({0x80, 0x3A, 0x01}) == 1 &&
                Width({0xF6, 0x02, 0x01}) == 1 && Width({0xC4, 0xE2, 0x79, 0x78, 0x02}) == 1 &&
                Width({0xF2, 0x0F, 0x38, 0xF0, 0x02}) == 1,
            "wrong 1-byte operand width");
    Require(Width({0x66, 0x8B, 0x02}) == 2 && Width({0x0F, 0xB7, 0x02}) == 2 &&
                Width({0x48, 0x0F, 0xBF, 0x02}) == 2 && Width({0x66, 0x39, 0x0A}) == 2 &&
                Width({0xC4, 0xE2, 0x79, 0x79, 0x02}) == 2,
            "wrong 2-byte operand width");
    Require(Width({0x8B, 0x02}) == 4 && Width({0x48, 0x63, 0x02}) == 4 &&
                Width({0xF3, 0x0F, 0x10, 0x02}) == 4 && Width({0xC5, 0xFA, 0x10, 0x02}) == 4 &&
                Width({0xC4, 0xE2, 0x7D, 0x18, 0x02}) == 4 && Width({0xC4, 0xE2, 0x71, 0xA9, 0x02}) == 4 &&
                Width({0xC5, 0xF8, 0x2E, 0x02}) == 4 && Width({0x0F, 0xAE, 0x12}) == 4 &&
                Width({0xC4, 0xE2, 0x68, 0xF5, 0x01}) == 4,
            "wrong 4-byte operand width");
    Require(Width({0x48, 0x8B, 0x02}) == 8 && Width({0xF2, 0x0F, 0x10, 0x02}) == 8 &&
                Width({0xC5, 0xFB, 0x10, 0x02}) == 8 && Width({0xC4, 0xE2, 0x7D, 0x19, 0x02}) == 8 &&
                Width({0xC4, 0xE2, 0xF1, 0xA9, 0x02}) == 8 && Width({0xC5, 0xFA, 0x7E, 0x02}) == 8 &&
                Width({0x0F, 0x12, 0x02}) == 8 && Width({0xC4, 0xE2, 0xE8, 0xF5, 0x01}) == 8 &&
                Width({0xFF, 0x12}) == 8,
            "wrong 8-byte operand width");
    Require(Width({0x0F, 0x10, 0x02}) == 16 && Width({0x0F, 0x28, 0x02}) == 16 &&
                Width({0xF3, 0x0F, 0x6F, 0x02}) == 16 && Width({0xC5, 0xF8, 0x10, 0x02}) == 16 &&
                Width({0xF3, 0x0F, 0x5B, 0x02}) == 16 && Width({0xC4, 0xE2, 0x7D, 0x1A, 0x02}) == 16,
            "wrong 16-byte operand width");
    Require(Width({0xC5, 0xFC, 0x10, 0x02}) == 32 && Width({0xC5, 0xFF, 0x12, 0x02}) == 32 &&
                Width({0xC4, 0xE2, 0x75, 0xA8, 0x02}) == 32,
            "wrong 32-byte operand width");
    Require(Width({0xD9, 0x02}) == Replay::Span && Width({0x48, 0x0F, 0xA3, 0x02}) == Replay::Span &&
                Width({0xF2, 0xF3, 0x0F, 0x10, 0x02}) == Replay::Span,
            "unknown or conflicting encoding did not fall back to the cache line span");
    {
        const std::array<std::uint8_t, 4> movsx16 {0x66, 0x0F, 0xBF, 0x02};
        Replay::Operand operand {};
        Replay::EmulatedLoad load {};
        Require(Replay::DecodeEmulatableLoad(movsx16.data(), operand, load) && load.size == 2 &&
                    load.kind == Replay::EmulatedLoadKind::GprLow16 && load.dst == 0,
                "66 0F BF decoded with wrong emulated load kind or width");
        std::uint16_t source = 0x1280u;
#ifdef _WIN32
        CONTEXT ctx {};
        ctx.Rax = 0xAABBCCDDEEFF0000ull;
#else
        ucontext_t ctx {};
        ctx.uc_mcontext.gregs[REG_RAX] = static_cast<greg_t>(0xAABBCCDDEEFF0000ull);
#endif
        Require(Replay::ApplyEmulatedLoad(ctx, load, 0, &source), "66 0F BF ApplyEmulatedLoad failed");
#ifdef _WIN32
        Require(ctx.Rax == 0xAABBCCDDEEFF1280ull, "66 0F BF corrupted destination register");
#else
        Require(static_cast<std::uint64_t>(ctx.uc_mcontext.gregs[REG_RAX]) == 0xAABBCCDDEEFF1280ull,
                "66 0F BF corrupted destination register");
#endif
    }
}

std::uint32_t StoreSize(std::initializer_list<std::uint8_t> bytes, int* shifted = nullptr) {
    std::array<std::uint8_t, 32> code {};
    std::size_t                  i = 0;
    for (const auto b : bytes) code[i++] = b;
    Replay::Operand operand;
    const auto      size = Replay::DecodeStore(code.data(), operand);
    if (shifted != nullptr) *shifted = size != 0 ? Replay::ShiftedRegister(operand) : -1;
    return size;
}

void StoreDecoding() {
    int shifted = -1;
    Require(StoreSize({0x48, 0x89, 0x02}, &shifted) == 8 && shifted == 2, "mov [rdx], rax is not an 8-byte store through rdx");
    Require(StoreSize({0x89, 0x02}) == 4 && StoreSize({0x66, 0x89, 0x02}) == 2, "wrong width for mov [rdx], eax or ax");
    Require(StoreSize({0x88, 0x02}, &shifted) == 1 && shifted == 2, "mov [rdx], al is not a byte store through rdx");
    Require(StoreSize({0x88, 0x20}, &shifted) == 1 && shifted == -1, "mov [rax], ah would be replayed through rax");
    Require(StoreSize({0x40, 0x88, 0x20}, &shifted) == 1 && shifted == 0, "mov [rax], spl would not be replayed through rax");
    Require(StoreSize({0x48, 0x89, 0x12}, &shifted) == 8 && shifted == -1, "mov [rdx], rdx would be replayed through rdx");
    Require(StoreSize({0x4C, 0x89, 0x04, 0x0A}, &shifted) == 8 && shifted == 2, "mov [rdx+rcx], r8 would not be replayed through rdx");
    Require(StoreSize({0xC7, 0x02, 0x78, 0x56, 0x34, 0x12}) == 4 && StoreSize({0x48, 0xC7, 0x02, 0, 0, 0, 0}) == 8 &&
                StoreSize({0xC6, 0x02, 0x01}) == 1 && StoreSize({0x66, 0xC7, 0x02, 0x01, 0x00}) == 2,
            "wrong width for an immediate store");
    Require(StoreSize({0xC7, 0x0A, 0, 0, 0, 0}) == 0, "an invalid C7 encoding was accepted as a store");
    Require(StoreSize({0x0F, 0x11, 0x02}) == 16 && StoreSize({0x66, 0x0F, 0x11, 0x02}) == 16 &&
                StoreSize({0xF3, 0x0F, 0x11, 0x02}) == 4 && StoreSize({0xF2, 0x0F, 0x11, 0x02}) == 8,
            "wrong width for movups, movupd, movss or movsd stores");
    Require(StoreSize({0x0F, 0x29, 0x02}) == 16 && StoreSize({0x66, 0x0F, 0x7F, 0x02}) == 16 &&
                StoreSize({0xF3, 0x0F, 0x7F, 0x02}) == 16 && StoreSize({0x66, 0x0F, 0xE7, 0x02}) == 16,
            "wrong width for an aligned, integer or non-temporal vector store");
    Require(StoreSize({0x66, 0x0F, 0xD6, 0x02}) == 8 && StoreSize({0x66, 0x0F, 0x7E, 0x02}) == 4 &&
                StoreSize({0x66, 0x48, 0x0F, 0x7E, 0x02}) == 8 && StoreSize({0x0F, 0x13, 0x02}) == 8 &&
                StoreSize({0x0F, 0xC3, 0x02}) == 4 && StoreSize({0x48, 0x0F, 0xC3, 0x02}) == 8,
            "wrong width for a scalar vector or non-temporal store");
    Require(StoreSize({0xC5, 0xF8, 0x11, 0x02}) == 16 && StoreSize({0xC5, 0xFC, 0x11, 0x02}) == 32 &&
                StoreSize({0xC5, 0xFE, 0x7F, 0x02}) == 32 && StoreSize({0xC5, 0xFA, 0x11, 0x02}) == 4 &&
                StoreSize({0xC5, 0xF9, 0xD6, 0x02}) == 8 && StoreSize({0xC4, 0xE1, 0xF9, 0x7E, 0x02}) == 8,
            "wrong width for a VEX store");
    Require(StoreSize({0xC5, 0xF0, 0x11, 0x02}) == 0, "a VEX store with a vvvv operand was accepted");
    Require(StoreSize({0xF3, 0x0F, 0x7E, 0x02}) == 0, "movq xmm, [rdx] was decoded as a store");
    Require(StoreSize({0x48, 0x8B, 0x02}) == 0 && StoreSize({0x01, 0x02}) == 0 && StoreSize({0xF3, 0xAB}) == 0 &&
                StoreSize({0x48, 0x87, 0x02}) == 0 && StoreSize({0xF0, 0x48, 0x89, 0x02}) == 0,
            "a load, a read-modify-write or a string store was decoded as a plain store");
    Require(StoreSize({0x48, 0x89, 0x05, 0, 0, 0, 0}) == 0 && StoreSize({0x64, 0x48, 0x89, 0x02}) == 0 &&
                StoreSize({0x48, 0x89, 0xC2}) == 0 && StoreSize({0xF3, 0x89, 0x02}) == 0,
            "a RIP-relative, segment, register or prefixed store was accepted");
}

void BulkStoreDecoding() {
    constexpr std::uint64_t Address = 0x3ffc;
    constexpr std::uint64_t DirectionFlag = 0x400;
    constexpr std::array<std::uint8_t, 2> byte_store {0xf3, 0xaa};
    constexpr std::array<std::uint8_t, 3> word_store {0xf3, 0x66, 0xab};
    constexpr std::array<std::uint8_t, 3> word_store_reversed {0x66, 0xf3, 0xab};
    constexpr std::array<std::uint8_t, 2> dword_store {0xf3, 0xab};
    constexpr std::array<std::uint8_t, 3> qword_store {0xf3, 0x48, 0xab};
    constexpr std::array<std::uint8_t, 3> short_address {0x67, 0xf3, 0xaa};
    constexpr std::array<std::uint8_t, 2> rep_movs {0xf3, 0xa4};
    constexpr std::array<std::uint8_t, 2> repne_stos {0xf2, 0xaa};
    const auto check_fetch = [](std::span<const std::uint8_t> available, std::size_t expected, std::size_t calls) {
        std::uint8_t code[3] {};
        std::size_t reads = 0;
        const auto size = Replay::ReadBulkStoreInstruction(code, [&](std::size_t index, std::uint8_t& byte) {
            ++reads;
            if (index >= available.size()) return false;
            byte = available[index];
            return true;
        });
        Require(size == expected && reads == calls, "bulk-store fetch read an unexpected instruction byte");
    };
    check_fetch(byte_store, 2, 2);
    check_fetch(qword_store, 3, 3);
    check_fetch(std::span(qword_store).first(2), 0, 3);
    check_fetch(short_address, 0, 1);
    const auto check = [](std::span<const std::uint8_t> code, std::uint64_t count, std::uint64_t size) {
        const auto range = Replay::DecodeBulkStore(code, Address, count, 0, Address);
        Require(range.begin == Address && range.size == size, "wrong forward bulk-store range");
    };
    check(byte_store, 3, 3);
    check(word_store, 3, 6);
    check(word_store_reversed, 3, 6);
    check(dword_store, 3, 12);
    check(qword_store, 3, 24);

    const auto crosses_page = Replay::DecodeBulkStore(qword_store, Address, 2, 0, Address + 4);
    Require(crosses_page.begin == Address && crosses_page.size == 16, "a cross-page element was not recognized");
    const auto resumed = Replay::DecodeBulkStore(byte_store, Address + 4, 2, 0, Address + 4);
    Require(resumed.begin == Address + 4 && resumed.size == 2, "a restarted store includes completed iterations");
    const auto backward = Replay::DecodeBulkStore(qword_store, Address, 3, DirectionFlag, Address + 4);
    Require(backward.begin == Address - 16 && backward.size == 24, "wrong backward bulk-store range");
    Require(!Replay::DecodeBulkStore(qword_store, Address, 2, 0, Address + 8).size,
            "a fault outside the current element was attributed");
    Require(!Replay::DecodeBulkStore(byte_store, Address, 0, 0, Address).size, "a zero-count store was accepted");
    Require(!Replay::DecodeBulkStore(qword_store, Address, UINT64_MAX, 0, Address).size,
            "an overflowing store count was accepted");
    Require(!Replay::DecodeBulkStore(byte_store, UINT64_MAX - 1, 2, 0, UINT64_MAX - 1).size,
            "an overflowing forward range was accepted");
    Require(!Replay::DecodeBulkStore(qword_store, 4, 2, DirectionFlag, 4).size,
            "an underflowing backward range was accepted");
    Require(!Replay::DecodeBulkStore(qword_store, UINT64_MAX - 3, 2, DirectionFlag, UINT64_MAX - 3).size,
            "an overflowing backward range was accepted");
    Require(!Replay::DecodeBulkStore(std::span(qword_store).first(2), Address, 1, 0, Address).size,
            "a truncated bulk-store instruction was accepted");
    Require(!Replay::DecodeBulkStore({}, Address, 1, 0, Address).size &&
                !Replay::DecodeBulkStore(short_address, Address, 1, 0, Address).size &&
                !Replay::DecodeBulkStore(rep_movs, Address, 1, 0, Address).size &&
                !Replay::DecodeBulkStore(repne_stos, Address, 1, 0, Address).size,
            "an unsupported bulk-store instruction was accepted");
}

void Replaying() {
    std::uint64_t base   = 0;
    std::uint64_t value  = 0;
    auto          result = Run([&] { value = LoadThrough(Address(64), base); });
    Require(result.replays == 1 && result.fallbacks == 0, "mov r, [rdx] was not replayed");
    Require(value == Word && base == Address(64), "mov r, [rdx] read a wrong value or left rdx shifted");

    result = Run([&] { value = LoadThrough(Address(64), base); }, false);
    Require(result.replays == 0 && result.fallbacks == 1, "a read outside the eligible range was replayed");
    Require(value == Word && base == Address(64), "an ineligible read fell back with the wrong state");

    result = Run([&] { value = LoadSelf(Address(64)); });
    Require(result.replays == 1 && result.fallbacks == 0, "mov rdx, [rdx] was not replayed");
    Require(value == Word, "mov rdx, [rdx] read a wrong value");

    bool equal = false;
    result     = Run([&] { equal = CompareSelf(Address(0)); });
    Require(result.replays == 0 && result.fallbacks == 1, "cmp rdi, [rdi] was replayed");
    Require(equal, "cmp rdi, [rdi] compared a shifted rdi");

    result = Run([&] { value = AddSelf(Address(0)); });
    Require(result.replays == 0 && result.fallbacks == 1, "add rbx, [rbx+8] was replayed");
    Require(value == Address(0) + 1, "add rbx, [rbx+8] added to a shifted rbx");

    result = Run([&] { value = LoadLowByteSelf(Address(16)); });
    Require(result.replays == 0 && result.fallbacks == 1, "mov al, [rax] was replayed");
    Require(value == ((Address(16) & ~0xFFull) | Byte), "mov al, [rax] left rax shifted");

    result = Run([&] { value = LoadHighByteSelf(Address(16)); });
    Require(result.replays == 0 && result.fallbacks == 1, "mov ah, [rax] was replayed");
    Require(value == ((Address(16) & ~0xFF00ull) | (std::uint64_t {Byte} << 8u)), "mov ah, [rax] left rax shifted");

    if (__builtin_cpu_supports("bmi2")) {
        result = Run([&] { value = ZeroHighBitsSelf(Address(64)); });
        Require(result.replays == 0 && result.fallbacks == 1, "bzhi rax, [rcx], rcx was replayed");
        const auto index = Address(64) & 0xFFu;
        Require(value == (index >= 64 ? Word : Word & ((std::uint64_t {1} << index) - 1)), "bzhi rax, [rcx], rcx read a wrong value");

        result = Run([&] { value = ZeroHighBits(Address(64), 16); });
        Require(result.replays == 1 && result.fallbacks == 0, "bzhi rax, [rcx], rdx was not replayed");
        Require(value == (Word & 0xFFFFu), "bzhi rax, [rcx], rdx read a wrong value");
    }

    g_last_size.store(0);
    result = Run([&] { value = LoadThrough(Address(PageSize - 8), base); });
    Require(result.replays == 1 && result.fallbacks == 0 && g_last_size.load() == 8 && value == Word &&
                base == Address(PageSize - 8),
            "8-byte read at the page boundary did not replay with its operand width");

    g_last_size.store(0);
    std::uint32_t dword_value = 0;
    result = Run([&] { dword_value = LoadDwordThrough(Address(PageSize - 4), base); });
    Require(result.replays == 1 && result.fallbacks == 0 && g_last_size.load() == 4 &&
                dword_value == static_cast<std::uint32_t>(Word >> 32u) && base == Address(PageSize - 4),
            "4-byte read at the page boundary did not replay with its operand width");

    g_last_size.store(0);
    std::uint8_t byte_value = 0;
    result = Run([&] { byte_value = LoadByteThrough(Address(PageSize - 1), base); });
    Require(result.replays == 1 && result.fallbacks == 0 && g_last_size.load() == 1 &&
                byte_value == static_cast<std::uint8_t>(Word >> 56u) && base == Address(PageSize - 1),
            "1-byte read at the page boundary did not replay with its operand width");

    g_blocked_begin.store(Address(64));
    g_blocked_end.store(Address(128));
    g_last_size.store(0);
    result = Run([&] { dword_value = LoadDwordThrough(Address(60), base); });
    Require(result.replays == 1 && result.fallbacks == 0 && g_last_size.load() == 4 &&
                dword_value == 0x99AABBCCu && base == Address(60),
            "4-byte read next to a blocked cache line fell back");

    g_last_size.store(0);
    result = Run([&] { value = LoadThrough(Address(60), base); });
    Require(result.replays == 0 && result.fallbacks == 1 && g_last_size.load() == 8 && base == Address(60),
            "8-byte read crossing into a blocked cache line was replayed");
    g_blocked_begin.store(0);
    g_blocked_end.store(0);

#ifndef _WIN32
    const int traps   = g_traps;
    g_raise_on_replay = true;
    result            = Run([&] { value = LoadThrough(Address(64), base); });
    Require(result.replays == 2 && result.fallbacks == 0, "the read of a signal pending during a replay was not replayed after it");
    Require(value == Word && base == Address(64), "a signal pending during a replay broke the replayed read");
    Require(g_user_traps == traps + 1, "a signal pending during a replay ran before the replayed instruction");
    Require(g_user_value == Word, "a signal handler read a wrong value during a replay");
#endif
}

bool HasMonitorX() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    return __get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) != 0 && (ecx & (1u << 29u)) != 0;
}

void MonitorX(std::uint64_t address) {
    asm volatile(".byte 0x0f, 0x01, 0xfa" : : "a"(address), "c"(0u), "d"(0u) : "memory");
}

void WaitX() {
    asm volatile(".byte 0x0f, 0x01, 0xfb" : : "a"(0u), "c"(2u), "b"(1000u) : "memory");
}

void AddressOnly() {
    const std::array<std::uint8_t, 3> monitorx {0x0F, 0x01, 0xFA};
    const std::array<std::uint8_t, 3> mwaitx {0x0F, 0x01, 0xFB};
    const std::array<std::uint8_t, 3> rdtscp {0x0F, 0x01, 0xF9};
    const std::array<std::uint8_t, 3> monitor {0x0F, 0x01, 0xC8};
    const std::array<std::uint8_t, 3> load64 {0x48, 0x8B, 0x02};
    Require(Replay::AddressOnlyLength(monitorx.data()) == 3, "monitorx is not stepped over as an access without data");
    Require(!Replay::AddressOnlyLength(mwaitx.data()) && !Replay::AddressOnlyLength(rdtscp.data()) &&
                !Replay::AddressOnlyLength(monitor.data()) && !Replay::AddressOnlyLength(load64.data()),
            "an instruction other than monitorx is stepped over");
    if (!HasMonitorX()) {
        std::puts("kyty_shim_fault_replay: this processor has no monitorx, the stepped monitorx is not run");
        return;
    }
    int           steps  = g_steps;
    std::uint64_t value  = 0;
    auto          result = Run([&] {
        MonitorX(Address(64));
        WaitX();
        value = LoadSelf(Address(64));
    });
    Require(g_steps - steps == 1, "monitorx on a page the GPU tracking protects was not stepped over");
    Require(result.replays == 1 && result.fallbacks == 0,
            "monitorx gave the page back or the read after it was not replayed on the backing");
    Require(value == Word, "the read after a stepped monitorx read a wrong value");
    steps  = g_steps;
    result = Run([&] { MonitorX(Address(64)); }, false);
    Require(g_steps == steps && result.replays == 0 && result.fallbacks == 1,
            "monitorx was stepped over on a page the GPU tracking does not protect");
}

void StoreThrough(std::uint64_t address, std::uint64_t value, std::uint64_t& base_after) {
    std::uint64_t base = address;
    asm volatile("mov %1, (%0)" : "+d"(base) : "c"(value) : "memory");
    base_after = base;
}

void StoreByte(std::uint64_t address, std::uint8_t value) {
    asm volatile("movb %1, (%0)" : : "d"(address), "c"(value) : "memory");
}

void StoreImmediate(std::uint64_t address) {
    asm volatile("movl $0x5a5aa5a5, (%0)" : : "d"(address) : "memory");
}

void StoreSignedQwordImmediate(std::uint64_t address) {
    asm volatile("movq $-12345, (%0)" : : "d"(address) : "memory");
}

void StoreVector(std::uint64_t address, const std::uint8_t* bytes) {
    asm volatile("movups (%1), %%xmm0\n\tmovups %%xmm0, (%0)" : : "d"(address), "r"(bytes) : "xmm0", "memory");
}

void StoreHighHalf(std::uint64_t address, const std::uint8_t* bytes) {
    asm volatile("movups (%1), %%xmm0\n\tmovhps %%xmm0, (%0)" : : "d"(address), "r"(bytes) : "xmm0", "memory");
}

void StoreSelf(std::uint64_t address) {
    asm volatile("mov %0, (%0)" : : "d"(address) : "memory");
}

void AddInPlace(std::uint64_t address, std::uint32_t value) {
    asm volatile("addl %1, (%0)" : : "d"(address), "c"(value) : "cc", "memory");
}

template <typename Body>
Outcome RunStore(Body&& body, bool eligible = true) {
    g_stored_begin = 0;
    g_stored_size  = 0;
    const int stores = g_store_replays;
    const auto outcome = Run(std::forward<Body>(body), eligible);
    Require(g_store_replays - stores == outcome.replays, "a replayed store did not report its range");
    return outcome;
}

std::uint64_t Backed(std::size_t offset) {
    std::uint64_t value = 0;
    std::memcpy(&value, g_backing + offset, sizeof(value));
    return value;
}

void StoreReplaying() {
    constexpr std::uint64_t Value = 0x0123456789abcdefull;
    std::uint64_t           base  = 0;
    auto result = RunStore([&] { StoreThrough(Address(256), Value, base); });
    Require(result.replays == 1 && result.fallbacks == 0, "a store into a page the GPU wrote elsewhere was not replayed on the backing view");
    Require(Backed(256) == Value && base == Address(256), "a replayed store missed the backing view or left rdx shifted");
    Require(g_stored_begin == Address(256) && g_stored_size == 8, "a replayed store reported a wrong range");

    result = RunStore([&] { StoreByte(Address(300), 0x7e); });
    Require(result.replays == 1 && result.fallbacks == 0 && g_backing[300] == 0x7e, "a byte store was not replayed");
    Require(g_stored_begin == Address(300) && g_stored_size == 1, "a replayed byte store reported a wrong range");

    result = RunStore([&] { StoreImmediate(Address(320)); });
    Require(result.replays == 1 && result.fallbacks == 0 && static_cast<std::uint32_t>(Backed(320)) == 0x5a5aa5a5u,
            "an immediate store was not replayed");
    Require(g_stored_size == 4, "a replayed immediate store reported a wrong width");

    alignas(16) std::uint8_t vector[16];
    for (std::size_t i = 0; i < sizeof(vector); i++) vector[i] = static_cast<std::uint8_t>(0xc0 + i);
    result = RunStore([&] { StoreVector(Address(384), vector); });
    Require(result.replays == 1 && result.fallbacks == 0 && std::memcmp(g_backing + 384, vector, sizeof(vector)) == 0,
            "a vector store was not replayed");
    Require(g_stored_begin == Address(384) && g_stored_size == 16, "a replayed vector store reported a wrong range");

    result = RunStore([&] { StoreThrough(Address(448), Value, base); }, false);
    Require(result.replays == 0 && result.fallbacks == 1 && Backed(448) == Value, "an ineligible store was replayed or lost");

    result = RunStore([&] { StoreSelf(Address(512)); });
    Require(result.replays == 0 && result.fallbacks == 1 && Backed(512) == Address(512), "mov [rdx], rdx was replayed");

    std::memcpy(g_backing + 576, &Value, sizeof(Value));
    result = RunStore([&] { AddInPlace(Address(576), 1); });
    Require(result.replays == 0 && result.fallbacks >= 1 && Backed(576) == Value + 1, "a read-modify-write was replayed as a store");
}

void LoadLowHalfKeepHi(std::uint64_t address, const std::uint8_t* seed, std::uint8_t* out) {
    asm volatile("movups (%1), %%xmm0\n\tmovlps (%0), %%xmm0\n\tmovups %%xmm0, (%2)"
                 :
                 : "d"(address), "r"(seed), "r"(out)
                 : "xmm0", "memory");
}

void LoadHighHalfKeepLow(std::uint64_t address, const std::uint8_t* seed, std::uint8_t* out) {
    asm volatile("movups (%1), %%xmm0\n\tmovhps (%0), %%xmm0\n\tmovups %%xmm0, (%2)"
                 :
                 : "d"(address), "r"(seed), "r"(out)
                 : "xmm0", "memory");
}

void LoadDup64(std::uint64_t address, std::uint8_t* out) {
    asm volatile("movddup (%0), %%xmm0\n\tmovups %%xmm0, (%1)" : : "d"(address), "r"(out) : "xmm0", "memory");
}

#ifdef _WIN32
void VexLoad128(std::uint64_t address, const std::uint8_t* seed32, std::uint8_t* out32) {
    asm volatile(".byte 0xc5, 0xfc, 0x10, 0x01\n\t"
                 ".byte 0xc5, 0xf8, 0x10, 0x02\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x00\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(seed32), "a"(out32)
                 : "xmm0", "memory");
}

void VexLoad256(std::uint64_t address, const std::uint8_t* seed32, std::uint8_t* out32) {
    asm volatile(".byte 0xc5, 0xfc, 0x10, 0x01\n\t"
                 ".byte 0xc5, 0xfc, 0x10, 0x02\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x00\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(seed32), "a"(out32)
                 : "xmm0", "memory");
}

void VexBroadcast32To256(std::uint64_t address, const std::uint8_t* seed32, std::uint8_t* out32) {
    asm volatile(".byte 0xc5, 0xfc, 0x10, 0x01\n\t"
                 ".byte 0xc4, 0xe2, 0x7d, 0x18, 0x02\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x00\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(seed32), "a"(out32)
                 : "xmm0", "memory");
}

void VexStore256(std::uint64_t address, const std::uint8_t* src32) {
    asm volatile(".byte 0xc5, 0xfc, 0x10, 0x01\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x02\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(src32)
                 : "xmm0", "memory");
}

void VexLoad256AfterVzeroupper(std::uint64_t address, std::uint8_t* out32, std::uint8_t* ymm1_out32) {
    asm volatile(".byte 0xc5, 0xf8, 0x77\n\t"
                 ".byte 0xc5, 0xfc, 0x10, 0x02\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x00\n\t"
                 ".byte 0xc5, 0xfc, 0x11, 0x09\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "a"(out32), "c"(ymm1_out32)
                 : "xmm0", "xmm1", "memory");
}

void VexLoad128ClearsZmmHi(std::uint64_t address, const std::uint8_t* seed64, std::uint8_t* out64) {
    asm volatile(".byte 0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x01\n\t"
                 ".byte 0xc5, 0xf8, 0x10, 0x02\n\t"
                 ".byte 0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x00\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(seed64), "a"(out64)
                 : "xmm0", "memory");
}

void VexLoad256ClearsZmmHi(std::uint64_t address, const std::uint8_t* seed64, std::uint8_t* out64) {
    asm volatile(".byte 0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x01\n\t"
                 ".byte 0xc5, 0xfc, 0x10, 0x02\n\t"
                 ".byte 0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x00\n\t"
                 ".byte 0xc5, 0xf8, 0x77"
                 :
                 : "d"(address), "c"(seed64), "a"(out64)
                 : "xmm0", "memory");
}
#endif

void EmulatedLoadAndStoreReplaying() {
    g_allow_emulate.store(true);
    std::uint64_t base  = 0;
    std::uint64_t value = 0;
    auto          res   = Run([&] { value = LoadThrough(Address(64), base); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 && value == Word && base == Address(64),
            "emulated 64-bit load did not complete without single-step traps");

    alignas(16) std::uint8_t seed16[16];
    alignas(16) std::uint8_t out16[16];
    for (std::size_t i = 0; i < 16; i++) seed16[i] = static_cast<std::uint8_t>(0xA0u + i);
    res = Run([&] { LoadLowHalfKeepHi(Address(64), seed16, out16); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                std::memcmp(out16, &Word, 8) == 0 && std::memcmp(out16 + 8, seed16 + 8, 8) == 0,
            "emulated movlps did not preserve upper 64 bits without trapping");

    res = Run([&] { LoadHighHalfKeepLow(Address(64), seed16, out16); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                std::memcmp(out16, seed16, 8) == 0 && std::memcmp(out16 + 8, &Word, 8) == 0,
            "emulated movhps did not preserve lower 64 bits without trapping");

    res = Run([&] { LoadDup64(Address(64), out16); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                std::memcmp(out16, &Word, 8) == 0 && std::memcmp(out16 + 8, &Word, 8) == 0,
            "emulated movddup did not duplicate 64 bits without trapping");

    alignas(64) std::uint8_t vec32[32];
    for (std::size_t i = 0; i < 32; i++) vec32[i] = static_cast<std::uint8_t>(0x30u + i);
    std::memcpy(g_backing + 768, vec32, 32);

#ifdef _WIN32
    if (__builtin_cpu_supports("avx")) {
        alignas(32) std::uint8_t seed32[32];
        alignas(32) std::uint8_t out32[32];
        std::memset(seed32, 0xEE, sizeof(seed32));
        std::memset(out32, 0xCC, sizeof(out32));
        res = Run([&] { VexLoad128(Address(768), seed32, out32); });
        std::uint8_t zero16[16] {};
        Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                    std::memcmp(out32, vec32, 16) == 0 && std::memcmp(out32 + 16, zero16, 16) == 0,
                "emulated vmovups xmm did not load and zero upper YMM without trapping");

        std::memset(out32, 0xCC, sizeof(out32));
        res = Run([&] { VexLoad256(Address(768), seed32, out32); });
        Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                    std::memcmp(out32, vec32, 32) == 0,
                "emulated vmovups ymm did not load 32 bytes without trapping");

        std::memset(out32, 0xCC, sizeof(out32));
        alignas(32) std::uint8_t ymm1_out32[32];
        std::memset(ymm1_out32, 0xCC, sizeof(ymm1_out32));
        res = Run([&] { VexLoad256AfterVzeroupper(Address(768), out32, ymm1_out32); });
        Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                    std::memcmp(out32, vec32, 32) == 0 && std::memcmp(ymm1_out32 + 16, zero16, 16) == 0,
                "emulated vmovups ymm after vzeroupper trapped or failed to keep other upper YMM lanes zeroed");

        std::memset(out32, 0xCC, sizeof(out32));
        res = Run([&] { VexBroadcast32To256(Address(768), seed32, out32); });
        bool broadcast_ok = res.replays == 1 && res.fallbacks == 0 && res.traps == 0;
        for (std::size_t lane = 0; lane < 8 && broadcast_ok; lane++) {
            broadcast_ok = std::memcmp(out32 + lane * 4, vec32, 4) == 0;
        }
        Require(broadcast_ok, "emulated vbroadcastss ymm did not broadcast without trapping");

        if (__builtin_cpu_supports("avx512f")) {
            alignas(64) std::uint8_t seed64[64];
            alignas(64) std::uint8_t out64[64];
            std::uint8_t             zero32[32] {};
            std::memset(seed64, 0xDD, sizeof(seed64));
            std::memset(out64, 0xAA, sizeof(out64));
            res = Run([&] { VexLoad128ClearsZmmHi(Address(768), seed64, out64); });
            Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                        std::memcmp(out64, vec32, 16) == 0 && std::memcmp(out64 + 16, zero16, 16) == 0 &&
                        std::memcmp(out64 + 32, zero32, 32) == 0,
                    "emulated vmovups xmm on AVX-512 host did not zero ZMM upper bits without trapping");

            std::memset(out64, 0xAA, sizeof(out64));
            res = Run([&] { VexLoad256ClearsZmmHi(Address(768), seed64, out64); });
            Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                        std::memcmp(out64, vec32, 32) == 0 && std::memcmp(out64 + 32, zero32, 32) == 0,
                    "emulated vmovups ymm on AVX-512 host did not zero ZMM upper bits without trapping");
        }
    }
#endif

    constexpr std::uint64_t StoreVal = 0xCAFEBABE11223344ull;
    res = RunStore([&] { StoreThrough(Address(832), StoreVal, base); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                Backed(832) == StoreVal && base == Address(832) &&
                g_stored_begin == Address(832) && g_stored_size == 8,
            "emulated 64-bit GPR store trapped or wrote wrong bytes");

    res = RunStore([&] { StoreSelf(Address(848)); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                Backed(848) == Address(848) && g_stored_begin == Address(848) && g_stored_size == 8,
            "emulated self-storing mov [rdx], rdx trapped or wrote wrong bytes");

    res = RunStore([&] { StoreByte(Address(860), 0x5Du); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                g_backing[860] == 0x5Du && g_stored_begin == Address(860) && g_stored_size == 1,
            "emulated byte store trapped or wrote wrong bytes");

    res = RunStore([&] { StoreImmediate(Address(864)); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                static_cast<std::uint32_t>(Backed(864)) == 0x5a5aa5a5u &&
                g_stored_begin == Address(864) && g_stored_size == 4,
            "emulated 32-bit immediate store trapped or wrote wrong bytes");

    res = RunStore([&] { StoreSignedQwordImmediate(Address(872)); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                Backed(872) == static_cast<std::uint64_t>(std::int64_t {-12345}) &&
                g_stored_begin == Address(872) && g_stored_size == 8,
            "emulated 64-bit sign-extended immediate store trapped or wrote wrong bytes");

    alignas(16) std::uint8_t store16[16];
    for (std::size_t i = 0; i < 16; i++) store16[i] = static_cast<std::uint8_t>(0x70u + i);
    res = RunStore([&] { StoreVector(Address(896), store16); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                std::memcmp(g_backing + 896, store16, 16) == 0 &&
                g_stored_begin == Address(896) && g_stored_size == 16,
            "emulated movups store trapped or wrote wrong bytes");

    res = RunStore([&] { StoreHighHalf(Address(928), store16); });
    Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                std::memcmp(g_backing + 928, store16 + 8, 8) == 0 &&
                g_stored_begin == Address(928) && g_stored_size == 8,
            "emulated movhps store trapped or wrote wrong bytes");

#ifdef _WIN32
    if (__builtin_cpu_supports("avx")) {
        alignas(32) std::uint8_t store32[32];
        for (std::size_t i = 0; i < 32; i++) store32[i] = static_cast<std::uint8_t>(0xB0u + i);
        res = RunStore([&] { VexStore256(Address(960), store32); });
        Require(res.replays == 1 && res.fallbacks == 0 && res.traps == 0 &&
                    std::memcmp(g_backing + 960, store32, 32) == 0 &&
                    g_stored_begin == Address(960) && g_stored_size == 32,
                "emulated vmovups ymm store trapped or wrote wrong bytes");
    }
#endif
    g_allow_emulate.store(false);
}

void StormRetirement() {
    Replay::ReplayStormTracker tracker;
    std::uint64_t              now = 0;
    const auto                 clock = [&] { return now; };
    constexpr std::uint64_t    Page  = 0x200000000ull;

    for (std::uint64_t i = 1; i < Replay::ReplayStormTracker::Threshold; i++) {
        now += 1000;
        Require(!tracker.ShouldRetire(Page, clock), "a page retired before the burst threshold");
    }
    now += 1000;
    Require(tracker.ShouldRetire(Page, clock), "a burst within the window did not retire on the threshold hit");

    for (std::uint64_t i = 0; i < Replay::ReplayStormTracker::Threshold + 16; i++) {
        now += 1000;
        Require(!tracker.ShouldRetire(Page, clock), "a page retired again during the cooldown");
    }

    now += Replay::ReplayStormTracker::CooldownNs;
    for (std::uint64_t i = 1; i < Replay::ReplayStormTracker::Threshold; i++) {
        now += 1000;
        Require(!tracker.ShouldRetire(Page, clock), "a page retired again before a new burst after cooldown");
    }
    now += 1000;
    Require(tracker.ShouldRetire(Page, clock), "a page did not retire on a new burst after cooldown");

    const std::uint64_t slow_page = Page + 2 * PageSize;
    for (std::uint64_t i = 1; i < Replay::ReplayStormTracker::Threshold; i++) {
        now += 1000;
        Require(!tracker.ShouldRetire(slow_page, clock), "a slow page retired early");
    }
    now += Replay::ReplayStormTracker::WindowNs + 1;
    Require(!tracker.ShouldRetire(slow_page, clock), "a steady slow replay rate retired after the burst window elapsed");
    for (std::uint64_t i = 2; i < Replay::ReplayStormTracker::Threshold; i++) {
        now += 1000;
        Require(!tracker.ShouldRetire(slow_page, clock), "a slow page retired before a new burst filled the threshold");
    }
    now += 1000;
    Require(tracker.ShouldRetire(slow_page, clock), "a subsequent burst on the slow page did not retire");

    Replay::ReplayStormTracker deferred_tracker;
    std::uint64_t              deferred_now = 1'000'000ull;
    const auto                 deferred_clock = [&] { return deferred_now; };
    constexpr std::uint64_t    DeferredPage   = 0x210000000ull;
    bool                       allow_retire   = false;
    int                        can_retire_calls = 0;
    const auto                 can_retire_probe = [&](std::uint64_t addr) {
        Require(addr == DeferredPage, "can_retire received an unexpected address");
        ++can_retire_calls;
        return allow_retire;
    };
    for (std::uint64_t i = 0; i < Replay::ReplayStormTracker::Threshold; i++) {
        deferred_now += 1000;
        Require(!deferred_tracker.ShouldRetire(DeferredPage, deferred_clock, can_retire_probe),
                "a burst retired while can_retire returned false");
    }
    Require(can_retire_calls == 1, "deferred threshold hit did not query can_retire exactly once");
    for (std::uint64_t i = 1; i < 32u; i++) {
        deferred_now += 1000;
        Require(!deferred_tracker.ShouldRetire(DeferredPage, deferred_clock, can_retire_probe),
                "deferred burst re-checked or retired before 32 additional hits");
    }
    Require(can_retire_calls == 1, "deferred burst re-queried can_retire too early");
    allow_retire = true;
    deferred_now += 1000;
    Require(deferred_tracker.ShouldRetire(DeferredPage, deferred_clock, can_retire_probe),
            "deferred page did not retire promptly once can_retire became true without consuming cooldown");
    Require(can_retire_calls == 2, "deferred retry did not re-query can_retire");

    Replay::ReplayStormTracker backoff_tracker;
    std::uint64_t              backoff_now   = 1'000'000ull;
    const auto                 backoff_clock = [&] { return backoff_now; };
    constexpr std::uint64_t    BackoffPage   = 0x220000000ull;
    const auto                 run_burst     = [&](std::uint64_t address) {
        for (std::uint64_t i = 0; i < Replay::ReplayStormTracker::Threshold; i++) {
            backoff_now += 1000;
            if (backoff_tracker.ShouldRetire(address, backoff_clock)) return true;
        }
        return false;
    };
    Require(run_burst(BackoffPage), "initial burst did not retire");
    std::uint64_t last_retired = backoff_now;
    const std::array<std::uint64_t, 6> expected_cooldowns {
        50'000'000ull,  100'000'000ull, 200'000'000ull,
        400'000'000ull, 800'000'000ull, 800'000'000ull,
    };
    for (const auto cooldown : expected_cooldowns) {
        backoff_now = last_retired + cooldown - 10'000'000ull;
        Require(!run_burst(BackoffPage), "page retired before adaptive backoff cooldown elapsed");
        backoff_now = last_retired + cooldown;
        Require(run_burst(BackoffPage), "page did not retire once adaptive backoff cooldown elapsed");
        last_retired = backoff_now;
    }
    backoff_now = last_retired + Replay::ReplayStormTracker::BackoffResetNs + 1'000'000ull;
    Require(run_burst(BackoffPage), "page did not retire after quiet period exceeding backoff reset");
    last_retired = backoff_now;
    backoff_now  = last_retired + Replay::ReplayStormTracker::CooldownNs - 10'000'000ull;
    Require(!run_burst(BackoffPage), "page retired before base cooldown after backoff reset");
    constexpr auto CollidingPage = BackoffPage ^ (0x101ull * PageSize);
    Require(!run_burst(CollidingPage), "a colliding page erased the retirement cooldown");
    Require(!run_burst(BackoffPage), "returning to the original page erased the retirement cooldown");
    backoff_now  = last_retired + Replay::ReplayStormTracker::CooldownNs;
    Require(run_burst(BackoffPage), "adaptive backoff did not reset to base cooldown after quiet period");

    Replay::ReplayStormTracker live_tracker;
    g_storm_now.store(0, std::memory_order_relaxed);
    g_storm = &live_tracker;
    const auto burst = Run([&] {
        for (int i = 0; i < 300; i++) {
            std::uint64_t base = 0;
            Require(LoadThrough(Address(64), base) == Word && base == Address(64),
                    "a burst read returned wrong bytes or left the base shifted");
        }
    });
    Require(burst.replays == static_cast<int>(Replay::ReplayStormTracker::Threshold - 1) && burst.fallbacks == 1,
            "a read replay burst did not fall back on the threshold hit and unprotect the page");

    constexpr std::uint64_t Updated = 0x8877665544332211ull;
    std::memcpy(g_backing + 64, &Updated, sizeof(Updated));
    const auto rewatched = Run([&] {
        std::uint64_t base = 0;
        Require(LoadThrough(Address(64), base) == Updated && base == Address(64),
                "a re-protected page did not return the updated word");
    });
    Require(rewatched.replays == 1 && rewatched.fallbacks == 0,
            "a retired page was not watched again after re-protection");
    std::memcpy(g_backing + 64, &Word, sizeof(Word));
    g_storm = nullptr;

    Replay::ReplayStormTracker notify_tracker;
    std::uint64_t              notify_now   = 1'000'000ull;
    std::uint64_t              storm_hits   = 0;
    std::uint64_t              storm_addr   = 0;
    const auto                 notify_clock = [&] {
        notify_now += 1000ull;
        return notify_now;
    };
    const auto on_storm = [&](std::uint64_t addr) {
        ++storm_hits;
        storm_addr = addr;
    };
    constexpr std::uint64_t NotifyPage = 0x330000ull;
    for (std::uint64_t i = 1; i < Replay::ReplayStormTracker::StormNotifyCount; ++i) {
        Require(!notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return false; }, on_storm),
                "storm notify retired before threshold");
    }
    Require(storm_hits == 0, "on_storm fired before StormNotifyCount");
    Require(!notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return false; }, on_storm),
            "storm notify retired at StormNotifyCount");
    Require(storm_hits == 1 && storm_addr == NotifyPage + 16u, "on_storm did not fire at StormNotifyCount");
    for (std::uint64_t i = Replay::ReplayStormTracker::StormNotifyCount + 1; i <= Replay::ReplayStormTracker::Threshold; ++i) {
        Require(!notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return false; }, on_storm),
                "blocked page retired when can_retire returned false");
    }
    Require(storm_hits == 2, "on_storm did not fire when can_retire blocked retirement");
    Require(notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return true; }, on_storm) == false,
            "deferred page retired before 32-hit retry");
    for (std::uint64_t i = 1; i < 31u; ++i) {
        (void)notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return true; }, on_storm);
    }
    Require(notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return true; }, on_storm),
            "deferred page did not retire once can_retire turned true");
    const std::uint64_t before_cooldown = storm_hits;
    for (std::uint64_t i = 0; i < Replay::ReplayStormTracker::Threshold; ++i) {
        Require(!notify_tracker.ShouldRetire(NotifyPage + 16u, notify_clock, [](std::uint64_t) { return true; }, on_storm),
                "page retired during cooldown");
    }
    Require(storm_hits >= before_cooldown + 2u, "on_storm did not fire during cooldown storm");
}

void SlotTableTracking() {
    Require(Replay::g_active_slots.load() == 0u, "slot table was not idle initially");
    Require(Replay::Find(0x100001) == nullptr, "idle Find returned non-null");
    constexpr std::int64_t t1 = 0x100001;
    auto*                  s1 = Replay::Claim(t1);
    Require(s1 != nullptr, "Claim failed for t1");
    Require(Replay::g_active_slots.load() == 1u, "active slot count mismatch after claiming t1");
    Require(Replay::Find(t1) == s1, "Find failed to locate t1");
    Require(Replay::Find(t1 + 4) == nullptr, "Find matched absent thread");
    const auto   home = Replay::SlotHome(t1);
    std::int64_t t2   = t1 + 1;
    while (Replay::SlotHome(t2) != home) ++t2;
    auto* s2 = Replay::Claim(t2);
    Require(s2 != nullptr && s2 != s1, "Claim failed for colliding t2");
    Require(Replay::g_active_slots.load() == 2u, "active slot count mismatch after claiming t2");
    Require(Replay::Find(t1) == s1 && Replay::Find(t2) == s2, "Find failed with colliding active slots");
    Replay::ReleaseSlot(s1);
    Require(Replay::g_active_slots.load() == 1u, "active slot count mismatch after releasing s1");
    Require(Replay::Find(t1) == nullptr, "Find still matched released t1");
    Require(Replay::Find(t2) == s2, "Find lost displaced t2 after home slot release");
    Replay::ReleaseSlot(s2);
    Require(Replay::g_active_slots.load() == 0u, "active slot count did not return to zero");
    Require(Replay::Find(t2) == nullptr, "Find still matched released t2");
    for (std::size_t word = 0; word < Replay::SlotMaskWords; ++word) {
        Require(Replay::g_slot_mask[word].load() == 0u, "slot occupancy mask remained dirty after release");
    }
}

}

int main() {
    Decoding();
    StoreDecoding();
    BulkStoreDecoding();
    SlotTableTracking();
#ifdef _WIN32
    const HANDLE mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, PageSize, nullptr);
    Require(mapping != nullptr, "could not create the page mapping");
    g_guest   = static_cast<std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, PageSize));
    g_backing = static_cast<std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PageSize));
    CloseHandle(mapping);
    Require(g_guest != nullptr && g_backing != nullptr, "could not map both views");
#else
    const int file = ::memfd_create("kyty-fault-replay", 0);
    Require(file >= 0 && ::ftruncate(file, PageSize) == 0, "memfd failed");
    g_guest   = static_cast<std::uint8_t*>(::mmap(nullptr, PageSize, PROT_NONE, MAP_SHARED, file, 0));
    g_backing = static_cast<std::uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0));
    Require(g_guest != MAP_FAILED && g_backing != MAP_FAILED, "mmap failed");
#endif
    const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
    std::memcpy(g_backing, &guest, sizeof(guest));
    const std::uint64_t one = 1;
    std::memcpy(g_backing + 8, &one, sizeof(one));
    g_backing[16] = Byte;
    constexpr std::uint32_t BoundaryDword = 0x99AABBCCu;
    std::memcpy(g_backing + 60, &BoundaryDword, sizeof(BoundaryDword));
    std::memcpy(g_backing + 64, &Word, sizeof(Word));
    std::memcpy(g_backing + PageSize - 8, &Word, sizeof(Word));
#ifdef _WIN32
    void* handler = AddVectoredExceptionHandler(1, OnVectoredException);
    Require(handler != nullptr, "could not install the vectored exception handler");
#else
    Install(SIGSEGV, OnSegv, SIGUSR1);
    Install(SIGTRAP, OnTrap, 0);
    Require(std::signal(SIGUSR1, OnUser) != SIG_ERR, "signal failed");
#endif
    Replaying();
    AddressOnly();
    StormRetirement();
    StoreReplaying();
    EmulatedLoadAndStoreReplaying();
    g_snapshot_bytes.store(8);
    g_snapshot_value = reinterpret_cast<std::uint64_t>(&g_snapshot_value);
    std::uint64_t captured = 0;
    const auto snapshot = Run([&] { captured = LoadSelf(Address(PageSize - 8)); });
    Require(snapshot.replays == 1 && snapshot.fallbacks == 0 && captured == g_snapshot_value,
            "scalar read at the page boundary did not keep the published value");
    g_snapshot_bytes.store(4);
    g_snapshot_value = Word;
    const auto dword = Run([&] { captured = LoadDwordSelf(Address(PageSize - 4)); });
    Require(dword.replays == 1 && dword.fallbacks == 0 && captured == static_cast<std::uint32_t>(Word),
            "a four-byte snapshot did not zero-extend the destination register");
    const auto short_copy = Run([&] { captured = LoadSelf(Address(64)); });
    Require(short_copy.replays == 0 && short_copy.fallbacks == 1 && captured == Word,
            "an eight-byte load accepted an incomplete snapshot");
#ifdef _WIN32
    Require(RemoveVectoredExceptionHandler(handler) != 0, "could not remove the vectored exception handler");
    Require(UnmapViewOfFile(g_guest) != 0 && UnmapViewOfFile(g_backing) != 0, "could not unmap both views");
#endif
    std::puts("kyty_shim_fault_replay: ok");
    return 0;
}
