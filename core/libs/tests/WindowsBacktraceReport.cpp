#include "prx/libc/include/Api.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <windows.h>
#include "../prx/libc/include/general/VabiMacros.hpp"
#include "../prx/libc/include/FailureReport.hpp"
#include "../prx/libc/include/GuestArena.hpp"

namespace {

void KeptReport() noexcept {
    std::fputs("kept failure report ran\n", stderr);
}

void DroppedReport() noexcept {
    std::fputs("dropped failure report ran\n", stderr);
}

LONG WINAPI EndAfterReport(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) TerminateProcess(GetCurrentProcess(), 3);
    return EXCEPTION_CONTINUE_SEARCH;
}

int repeatedFatalCount = 0;

LONG WINAPI ContinueRepeatedFatal(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION) return EXCEPTION_CONTINUE_SEARCH;
    ++repeatedFatalCount;
    return EXCEPTION_CONTINUE_EXECUTION;
}

int TestRepeatedFatal() {
    if (AddVectoredExceptionHandler(0, ContinueRepeatedFatal) == nullptr) return 1;
    RaiseException(EXCEPTION_ILLEGAL_INSTRUCTION, 0, 0, nullptr);
    RaiseException(EXCEPTION_ILLEGAL_INSTRUCTION, 0, 0, nullptr);
    if (repeatedFatalCount != 2) return 1;
    std::fputs("repeated fatal exceptions reached the next handler\n", stderr);
    return 0;
}

[[gnu::noinline]] void FaultHoldingObject() {
    AddVectoredExceptionHandler(0, EndAfterReport);
    auto* object = static_cast<std::uint64_t*>(VirtualAlloc(nullptr, 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (object == nullptr) std::exit(1);
    for (std::uint64_t i = 0; i < 8; ++i) object[i] = 0xc0ffee0000000000ull + i;
    std::uint64_t* volatile held = object;
    volatile int* volatile target = nullptr;
    *target = static_cast<int>(reinterpret_cast<std::uintptr_t>(held));
}

constexpr std::size_t GuardedBytes = 0x10000;

std::byte* GuardedSource() {
    auto* source = static_cast<std::byte*>(GuestArena::GuestArenaAllocate_nid_postfix(GuardedBytes, GuardedBytes));
    if (source == nullptr) std::exit(1);
    GuestArena::GuestArenaCommit_nid_postfix(source, GuardedBytes, PAGE_READWRITE, GuardedBytes);
    return source;
}

std::byte* NoAccessPages() {
    auto* pages = static_cast<std::byte*>(VirtualAlloc(nullptr, GuardedBytes, MEM_COMMIT | MEM_RESERVE, PAGE_NOACCESS));
    if (pages == nullptr) std::exit(1);
    return pages;
}

LONG WINAPI ShrinkSourceInterval(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) info->ContextRecord->R9 = info->ContextRecord->Rcx;
    return EXCEPTION_CONTINUE_SEARCH;
}

[[gnu::noinline]] void GuardedWildFault(const char* mode) {
    AddVectoredExceptionHandler(0, EndAfterReport);
    auto* source = GuardedSource();
    const auto address = reinterpret_cast<std::uintptr_t>(source);
    bool equal = false;
    if (std::strcmp(mode, "guarded-destination") == 0) GuestArena::GuestArenaCopyOwned_nid_no_patch(address, NoAccessPages(), GuardedBytes);
    if (std::strcmp(mode, "guarded-expected") == 0) GuestArena::GuestArenaCompareOwned_nid_no_patch(address, NoAccessPages(), GuardedBytes, &equal);
    if (std::strcmp(mode, "guarded-outside") == 0) {
        DWORD previous = 0;
        if (!VirtualProtect(source, 0x1000, PAGE_NOACCESS, &previous)) std::exit(1);
        AddVectoredExceptionHandler(1, ShrinkSourceInterval);
        static std::byte destination[GuardedBytes];
        GuestArena::GuestArenaCopyOwned_nid_no_patch(address, destination, GuardedBytes);
    }
    std::exit(1);
}

[[noreturn]] void Park() {
    Sleep(INFINITE);
    std::abort();
}

LONG WINAPI ParkFaultingThread(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    info->ContextRecord->Rsp = (info->ContextRecord->Rsp & ~static_cast<DWORD64>(15)) - 8;
    info->ContextRecord->Rip = reinterpret_cast<DWORD64>(&Park);
    return EXCEPTION_CONTINUE_EXECUTION;
}

DWORD WINAPI FaultReadingAddressEight(LPVOID) {
    const std::uintptr_t unmapped = 8;
    asm volatile("movq (%0), %%rax" : : "r"(unmapped) : "rax", "memory");
    return 0;
}

[[noreturn]] void FaultThenWait() {
    if (AddVectoredExceptionHandler(0, ParkFaultingThread) == nullptr) std::exit(1);
    HANDLE faulting = CreateThread(nullptr, 0, FaultReadingAddressEight, nullptr, 0, nullptr);
    if (faulting == nullptr) std::exit(1);
    WaitForSingleObject(faulting, INFINITE);
    std::exit(1);
}

int TestExitAfterReport(const wchar_t* childMode, const DWORD expectedCode) {
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (length == 0 || length == MAX_PATH) return 1;
    std::wstring command = L"\"" + std::wstring(path) + L"\" " + childMode;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(path, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &startup, &child)) return 1;
    CloseHandle(child.hThread);
    if (WaitForSingleObject(child.hProcess, 15000) != WAIT_OBJECT_0) {
        std::fputs("the process is still running 15 s after its fatal report\n", stderr);
        TerminateProcess(child.hProcess, 1);
        CloseHandle(child.hProcess);
        return 1;
    }
    DWORD code = 0;
    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hProcess);
    std::fprintf(stderr, "the process ended with 0x%08lx\n", static_cast<unsigned long>(code));
    return code == expectedCode ? 0 : 1;
}

[[gnu::noinline]] void FaultUnderMappingLock(const char* mode) {
    AddVectoredExceptionHandler(0, EndAfterReport);
    if (std::strcmp(mode, "mappings-read") == 0) {
        const auto address = reinterpret_cast<std::uintptr_t>(GuardedSource());
        GuestArena::GuestArenaCollectWrites_nid_postfix(address, GuardedBytes, nullptr, nullptr, false);
    }
    if (std::strcmp(mode, "mappings-write") == 0) {
        HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE, 0, GuardedBytes, nullptr);
        auto* base = static_cast<std::byte*>(GuestArena::GuestArenaAllocate_nid_postfix(GuardedBytes, GuardedBytes));
        if (section == nullptr || base == nullptr) std::exit(1);
        GuestArena::GuestArenaMapDirect_nid_postfix(base, GuardedBytes, section, 0, PAGE_READWRITE);
        base[0] = std::byte{1};
        std::size_t count = 1;
        GuestArena::GuestArenaCollectWrites_nid_postfix(reinterpret_cast<std::uintptr_t>(base), GuardedBytes, nullptr, &count, false);
    }
    std::exit(1);
}

}

int main(int argc, char** argv) {
    if (__error_nid_postfix() == nullptr) return 1;
    if (argc == 2 && std::strcmp(argv[1], "repeat-fatal") == 0) return TestRepeatedFatal();
    if (argc == 2 && std::strcmp(argv[1], "exit-after-report") == 0) return TestExitAfterReport(L"fault-then-wait", EXCEPTION_ACCESS_VIOLATION);
    if (argc == 2 && std::strcmp(argv[1], "abort-exits-after-report") == 0) return TestExitAfterReport(L"abort-now", STATUS_STACK_BUFFER_OVERRUN);
    if (argc == 2 && std::strcmp(argv[1], "abort-now") == 0) {
        std::fputs("aborting\n", stderr);
        std::fflush(stderr);
        std::abort();
    }
    if (argc == 2 && std::strcmp(argv[1], "fault-then-wait") == 0) FaultThenWait();
    if (argc == 2 && std::strcmp(argv[1], "fault") == 0) FaultHoldingObject();
    if (argc == 2 && std::strncmp(argv[1], "guarded-", 8) == 0) GuardedWildFault(argv[1]);
    if (argc == 2 && std::strncmp(argv[1], "mappings-", 9) == 0) FaultUnderMappingLock(argv[1]);
    if (argc == 2 && std::strcmp(argv[1], "report") == 0) {
        LibcRegisterFailureReport_nid_no_patch(DroppedReport);
        LibcRegisterFailureReport_nid_no_patch(KeptReport);
        LibcRegisterFailureReport_nid_no_patch(KeptReport);
        LibcUnregisterFailureReport_nid_no_patch(DroppedReport);
    }
    if (argc == 2 && std::strcmp(argv[1], "report-once") == 0) {
        LibcRegisterFailureReport_nid_no_patch(KeptReport);
        LibcRunFailureReports_nid_no_patch();
    }
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    std::fputs("aborting\n", stderr);
    std::abort();
}
