#ifndef CORE_LIBS_PRX_LIBKERNEL_DIRECTMEMORY_DIRECTMEMORY_HPP
#define CORE_LIBS_PRX_LIBKERNEL_DIRECTMEMORY_DIRECTMEMORY_HPP

#include "prx/libkernel/include/DirectMemoryAlias.hpp"
#include <cstdint>
#include <cstddef>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "prx/libkernel/KernelErrors.hpp"

static constexpr size_t DIRECT_MEMORY_SIZE = 13824ULL * 1024 * 1024;
static constexpr size_t DIRECT_MEMORY_OVERFLOW_SIZE = 2048ULL * 1024 * 1024;
static constexpr size_t GAME_MEMORY_SIZE = 12736ULL * 1024 * 1024;
static constexpr size_t PS5_PAGE_SIZE = 0x4000;

#ifdef _WIN32
using HostSharedMemory = void*;
#else
using HostSharedMemory = int;
#endif

struct VirtualQueryInfo;

size_t DirectMemorySize();
int DirectMemoryAlloc(int64_t searchStart, int64_t searchEnd, size_t len, size_t alignment, int memoryType, int64_t* physOut);
void DirectMemoryFree(int64_t start, size_t len);
int64_t DirectMemorySearchEnd(int64_t searchStart, int64_t searchEnd);
bool DirectMemoryAllocationValid(int64_t searchStart, int64_t searchEnd, size_t len, size_t alignment, const int64_t* out);
bool DirectMemoryCheckedFree(int64_t start, size_t len);
enum class DirectMemoryReleaseClaim { Claimed, Refused, Busy };
DirectMemoryReleaseClaim DirectMemoryTryClaimRelease(int64_t start, size_t len, bool requireAllocated);
DirectMemoryReleaseClaim DirectMemoryAwaitReleaseClaim(int64_t start, size_t len, bool requireAllocated);
size_t DirectMemoryReleaseWaitersForTest();
bool DirectMemoryClaimRelease(int64_t start, size_t len, bool requireAllocated);
void DirectMemoryFinishRelease(int64_t start, size_t len);
void DirectMemoryAbandonRelease(int64_t start, size_t len) noexcept;
void DirectMemoryWakeReleaseClaims();
void CreateDirectMemoryBacking(int64_t start, size_t len);
bool QueryDirectMapping(std::uintptr_t address, std::uintptr_t* start, std::uintptr_t* end, std::uint64_t* offset, int* memoryType, std::uintptr_t mapStart = 0, std::uintptr_t mapEnd = 0);
bool QueryNextDirectMapping(std::uintptr_t address, std::uintptr_t limit, std::uintptr_t* start, std::uintptr_t* end, std::uint64_t* offset);
extern "C" bool KernelDirectReadWriteView_nid_no_patch(std::uintptr_t address, std::uintptr_t* end, std::uint64_t* offset);
bool QuerySharedMapping(std::uintptr_t start, std::uintptr_t end);
bool DirectMemoryAliased(std::uintptr_t address, std::size_t bytes);
std::size_t DirectMemoryAliases(std::uintptr_t address, std::size_t bytes, DirectMemoryAlias* aliases, std::size_t capacity);
bool DirectMemoryUse(const std::uintptr_t* bounds, std::size_t count, std::uint64_t* direct, std::uint64_t* mapped);
bool DirectMemoryTypeTotals(int* types, std::uint64_t* bytes, std::size_t capacity, std::size_t* count);
void ForgetDirectMemory(int64_t start, size_t len);
bool LimitDirectMemoryProtection(int64_t start, size_t len, int prot);
bool DirectMemoryProtectionAllowed(int64_t start, size_t len, int prot);

struct DirectMemoryView {
    std::uintptr_t address;
    std::size_t bytes;
};

void UnmapDirectMemoryRange(int64_t start, size_t len);
bool DirectMemoryReleaseClaimed(std::uint64_t first, std::uint64_t last, std::uint64_t* claimEnd);
bool DirectMemoryTryAddReleaseClaim(std::uint64_t first, std::uint64_t last);
bool DirectMemoryMapHeld(std::uint64_t first, std::uint64_t last);
void DirectMemoryRemoveReleaseClaim(std::uint64_t first);
bool DirectMemoryFind(int64_t offset, bool findNext, int64_t* start, int64_t* end, int* memoryType);
bool DirectMemoryFindTypeRun(uint64_t offset, uint64_t low, uint64_t high, int64_t* start, int64_t* end, int* memoryType);
void DirectMemoryRetype(int64_t start, size_t len, int memoryType);
struct DirectMemoryBlock {
    uint64_t end;
    int type;
};
using DirectMemoryBlocks = std::map<uint64_t, DirectMemoryBlock>;
DirectMemoryBlocks DirectMemoryRetypeSpares();
void DirectMemoryRetypeWithSpares(int64_t start, size_t len, int memoryType, DirectMemoryBlocks& spares);
std::unique_lock<std::mutex> DirectMemoryPoolLock();
void DirectMemoryRetypeLocked(const std::unique_lock<std::mutex>& pool, int64_t start, size_t len, int memoryType);
void DirectMemoryPauseBeforeRetypeForTest(void (*pause)());
int DirectMemoryLargestFree(int64_t searchStart, int64_t searchEnd, size_t alignment, int64_t* startOut, size_t* sizeOut);
size_t DirectMemoryFreeRun(uint64_t offset, uint64_t limit);
void RequireMapperAccess(const void* addr, size_t len);
bool ValidFixedTarget(const void* addr, size_t len);
bool MapperOnlyTarget(const void* addr, size_t len);
bool DirectMemoryViewEnabled();
void RequireFixedTarget(void* addr, size_t len, int flags, size_t alignment, int prot);
bool FixedReserveValid(const void* addr, size_t len, size_t alignment);
void RequireProtectTarget(const void* addr, size_t len, int prot);
constexpr int KeepMemoryType = -1;
int DoMapDirect(void** addr, size_t len, int prot, int flags, int64_t physStart, size_t alignment, int memoryType = KeepMemoryType, bool limited = true);
int DoMapAnon(void** addr, size_t len, int prot, int flags, size_t alignment = PS5_PAGE_SIZE, bool exclusive = false, bool allowStackReplacement = false);
int DoMapFlexibleAnon(void** addr, size_t len, int prot, int flags);
extern "C" int DoMapZero_nid_no_patch(void** addr, size_t len, int prot, int flags);
int DoMapFileBacked_nid_no_patch(void** addr, size_t len, int prot, int flags, int descriptor, std::uint64_t offset, size_t alignment);
void ReleaseFlexibleMappingRange(std::uintptr_t address, size_t len);
void DropRangeNames(std::uintptr_t address, size_t len);
int DoMapShared(void** addr, size_t len, int prot, HostSharedMemory object);
enum class PoolCommitment { None, Commit, Decommit };
int DoMprotect(const void* addr, size_t len, int prot, bool requireMappedStart = true, PoolCommitment commitment = PoolCommitment::None);
int DoMtypeprotect(const void* addr, size_t len, int type, int prot, bool requireMappedStart = true, PoolCommitment commitment = PoolCommitment::None, bool refuseFlexible = false);
int DoMunmap(void* addr, size_t len);
int DoReserveVirtual(void** addr, size_t len, int flags, size_t alignment, bool* refinedReservation = nullptr);
bool GuestPoolCommit(std::uintptr_t addr);
std::size_t PoolCommittedBytes();
bool GuestProtection(uintptr_t addr, int* prot);
bool GuestReservation(std::uintptr_t addr, std::uintptr_t* start, std::uintptr_t* end);
bool QueryGuestRange(std::uintptr_t address, VirtualQueryInfo& info);
bool GuestRangeMapped(std::uintptr_t start, std::uintptr_t end);
bool GuestMapRange(std::uintptr_t addr, std::uintptr_t* start, std::uintptr_t* end, int* prot);
void ForgetJitSharedMemory(int descriptor);
void DuplicateJitSharedMemory(int from, int to);
bool IsJitSharedMemory(int descriptor);
void GuestPageTableUsage(std::uint64_t granularity, std::uint64_t* cpu_entries, std::uint64_t* gpu_entries);
#ifdef _WIN32
void MarkFileMappingPastEnd(void* addr, size_t len);
bool FileMappingPastEnd(std::uintptr_t address);
#endif

#if defined(ANYPS5_KYTY)
inline constexpr std::uint64_t DirectMemoryViewUnmapped = ~std::uint64_t{0};
inline constexpr std::uint64_t DirectMemoryViewPrivate = ~std::uint64_t{0} - 1;
inline constexpr std::uint64_t DirectMemoryViewReplacing = ~std::uint64_t{0} - 2;
inline constexpr std::uint64_t DirectMemoryViewZero = ~std::uint64_t{0} - 3;
inline constexpr std::uint64_t DirectMemoryViewBatchUnmapAdd = ~std::uint64_t{0} - 4;
inline constexpr std::uint64_t DirectMemoryViewBatchUnmapFlush = ~std::uint64_t{0} - 5;

void NotifyBatchGpuUnmapBegin(const std::pair<std::uintptr_t, std::size_t>* ranges, std::size_t count);
void NotifyBatchGpuUnmapEnd();
#endif

class BatchGpuUnmapScope {
public:
    BatchGpuUnmapScope(const std::pair<std::uintptr_t, std::size_t>* ranges, std::size_t count) : active(count > 1) {
#if defined(ANYPS5_KYTY)
        if (active) NotifyBatchGpuUnmapBegin(ranges, count);
#else
        (void)ranges;
#endif
    }
    ~BatchGpuUnmapScope() {
#if defined(ANYPS5_KYTY)
        if (active) NotifyBatchGpuUnmapEnd();
#endif
    }
    BatchGpuUnmapScope(const BatchGpuUnmapScope&) = delete;
    BatchGpuUnmapScope& operator=(const BatchGpuUnmapScope&) = delete;
private:
    bool active = false;
};

#if defined(ANYPS5_KYTY)

extern "C" {
using DirectMemoryMapAdmission = bool (*)(std::uintptr_t address, std::size_t bytes);
void DirectMemorySetMapAdmission_nid_no_patch(DirectMemoryMapAdmission admit);
using DirectMemoryMapCancellation = void (*)(std::uintptr_t address, std::size_t bytes);
void DirectMemorySetMapCancellation_nid_no_patch(DirectMemoryMapCancellation cancel);
using DirectMemoryViewObserver = void (*)(std::uintptr_t address, std::size_t bytes, std::uint64_t viewOffset);
bool DirectMemoryEnableView_nid_no_patch(DirectMemoryViewObserver observer, std::uint8_t** view, std::size_t* guestBytes, std::size_t* viewBytes);
bool DirectMemoryViewFiles_nid_no_patch(int* guestFile, int* directFile);
using DirectMemoryProtectionObserver = void (*)(std::uintptr_t address, std::size_t bytes, int protection);
void DirectMemoryWatchProtections_nid_no_patch(DirectMemoryProtectionObserver observer);
std::size_t DirectMemorySize_nid_no_patch();
bool DirectMemoryFind_nid_no_patch(std::int64_t offset, bool findNext, std::int64_t* start, std::int64_t* end, int* memoryType);
void GuestPageTableUsage_nid_no_patch(std::uint64_t granularity, std::uint64_t* cpuEntries, std::uint64_t* gpuEntries);
int DoMapAnon_nid_no_patch(void** addr, std::size_t len, int prot, int flags, std::size_t alignment, bool exclusive);
int DoMunmap_nid_no_patch(void* addr, std::size_t len);
void* DirectMemoryMapHostView_nid_no_patch(std::uintptr_t address, std::size_t bytes, int prot);
#ifdef _WIN32
bool DirectMemoryCommitGuestFile_nid_no_patch(void* addr, std::size_t len, std::uint32_t winProt);
void DirectMemoryEnableWindowsSparseShadow_nid_no_patch() noexcept;
bool ResolveWindowsSparseDirectBacking_nid_no_patch(const std::uint8_t* host, std::size_t bytes,
                                                    std::uint64_t* offset, void** file, std::uint64_t* owner);
bool ValidateWindowsSparseDirectBacking_nid_no_patch(const std::uint8_t* host, std::size_t bytes,
                                                      std::uint64_t expectedOffset, std::uint64_t expectedOwner);
bool AcquireWindowsSparseDirectBackingAlias_nid_no_patch(const std::uint8_t* host, std::size_t bytes,
                                                          std::uint64_t expectedOffset, std::uint64_t expectedOwner,
                                                          std::size_t alignment, void** alias);
bool ReleaseWindowsSparseDirectBackingAlias_nid_no_patch(void* alias);
#endif
}
#endif

#endif
