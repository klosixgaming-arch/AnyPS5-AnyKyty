#include "FaultReplay.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>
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
std::atomic<bool>          g_eligible {true};
std::atomic<std::uint64_t> g_last_size {0};
std::atomic<std::uint64_t> g_blocked_begin {0};
std::atomic<std::uint64_t> g_blocked_end {0};
std::atomic<std::size_t>   g_snapshot_bytes {0};
alignas(8) std::uint64_t    g_snapshot_value = 0;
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

bool ProtectGuest(bool readable) {
#ifdef _WIN32
    DWORD previous;
    return VirtualProtect(g_guest, PageSize, readable ? PAGE_READONLY : PAGE_NOACCESS, &previous) != 0;
#else
    return ::mprotect(g_guest, PageSize, readable ? PROT_READ : PROT_NONE) == 0;
#endif
}

bool ReplayReadFault(Replay::Context& context, std::uint64_t address) {
    const auto eligible = [](std::uint64_t ea, std::uint64_t size) {
        g_last_size.store(size);
        if (!g_eligible.load()) return false;
        const auto blocked_begin = g_blocked_begin.load();
        const auto blocked_end   = g_blocked_end.load();
        return blocked_begin >= blocked_end || ea + size <= blocked_begin || ea >= blocked_end;
    };
    if (g_snapshot_bytes.load() != 0) {
        const auto from_copy = [](std::uint64_t, std::uint64_t) { return &g_snapshot_value; };
        const auto exact = [address](std::uint64_t ea, std::uint64_t size) {
            return ea == address && size == g_snapshot_bytes.load();
        };
        if (!Replay::Start(context, address, exact, from_copy, true)) return false;
    } else if (!Replay::Start(context, address, eligible, Backing)) {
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
        if (!Replay::Finish(context)) return EXCEPTION_CONTINUE_SEARCH;
        ++g_traps;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 ||
        record.ExceptionInformation[0] != 0) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const auto address = record.ExceptionInformation[1];
    const auto guest = reinterpret_cast<std::uint64_t>(g_guest);
    if (address < guest || address - guest >= PageSize) return EXCEPTION_CONTINUE_SEARCH;
    if (ReplayReadFault(context, address)) return EXCEPTION_CONTINUE_EXECUTION;
    ++g_fallbacks;
    return ProtectGuest(true) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
#else
void OnSegv(int, siginfo_t* info, void* native) {
    auto&      context = *static_cast<ucontext_t*>(native);
    const auto address = reinterpret_cast<std::uint64_t>(info->si_addr);
    if (ReplayReadFault(context, address)) {
        if (g_raise_on_replay.exchange(false)) ::raise(SIGUSR1);
        return;
    }
    g_fallbacks++;
    (void)ProtectGuest(true);
}

void OnTrap(int, siginfo_t*, void* native) {
    if (!Replay::Finish(*static_cast<ucontext_t*>(native))) {
        static const char message[] = "kyty_shim_fault_replay: SIGTRAP not claimed\n";
        (void)!::write(2, message, sizeof(message) - 1);
        ::_exit(1);
    }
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
};

template <typename Body>
Outcome Run(Body&& body, bool eligible = true) {
    g_eligible = eligible;
    Require(ProtectGuest(false), "could not protect the guest view");
    const int replays   = g_replays;
    const int fallbacks = g_fallbacks;
    const int traps     = g_traps;
    body();
    const Outcome outcome {g_replays - replays, g_fallbacks - fallbacks};
    Require(g_traps - traps == outcome.replays, "a replay did not receive exactly one single-step event");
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

}

int main() {
    Decoding();
    BulkStoreDecoding();
#ifdef _WIN32
    const HANDLE mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, PageSize, nullptr);
    Require(mapping != nullptr, "could not create the page mapping");
    g_guest   = static_cast<std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PageSize));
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
