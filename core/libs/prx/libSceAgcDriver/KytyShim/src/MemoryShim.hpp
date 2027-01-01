#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_KYTYSHIM_SRC_MEMORYSHIM_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_KYTYSHIM_SRC_MEMORYSHIM_HPP

#include <cstddef>
#include <cstdint>
#include <utility>

namespace Libs::LibKernel::Memory::Shim {

using RangeHook = void (*)(uint64_t vaddr, uint64_t size);
using BatchRangeHook = void (*)(const std::pair<uint64_t, uint64_t>* ranges, std::size_t count);

[[noreturn]] void Fail(const char* format, ...);
[[nodiscard]] bool ViewEnabled();
[[nodiscard]] bool IsBacked(uint64_t vaddr, uint64_t size);
[[nodiscard]] bool IsBackedOrZero(uint64_t vaddr, uint64_t size);
[[nodiscard]] bool InGuestSpace(uint64_t vaddr, uint64_t size);
[[nodiscard]] bool OverlapsPrivate(uint64_t vaddr, uint64_t size);
bool TryWriteBackedRuns(uint64_t vaddr, const void* data, uint64_t size);
bool TryWriteBackedQwords(uint64_t vaddr, const uint64_t* values, uint32_t count, uint64_t stride);
using MapAdmission = bool (*)(uint64_t, uint64_t);
bool SetGpuRangeHooks(RangeHook map, RangeHook unmap, MapAdmission admit = nullptr, RangeHook cancel = nullptr, BatchRangeHook unmap_batch = nullptr);
[[noreturn]] void RefuseGpuMappings();
[[nodiscard]] uint64_t ProbeCalls();
void EnableView();
void HoldHostWrite(std::uintptr_t address, std::size_t bytes);
bool ReleaseHostWrite(std::uintptr_t address, std::size_t bytes);
[[nodiscard]] uint64_t DirectMappedBytes();

}

#endif
