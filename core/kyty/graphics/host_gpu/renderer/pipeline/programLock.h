#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PROGRAMLOCK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PROGRAMLOCK_H_

#if defined(ANYPS5_KYTY)

#include <atomic>
#include <cstdint>
#include <source_location>
#include <span>
#include <string>

namespace Libs::Graphics::ProgramLock {

namespace Detail {

extern std::atomic<uint8_t>  g_enabled_cache;
extern std::atomic<uint32_t> g_slow_release_count;

void AcquireSlow(std::atomic_flag& flag, const std::source_location& where);
void ReleaseSlow(std::atomic_flag& flag);

}

[[nodiscard]] bool Enabled();
[[nodiscard]] bool Narrow();

inline void Acquire(std::atomic_flag& flag, const std::source_location& where) {
	if (Detail::g_enabled_cache.load(std::memory_order_relaxed) == 1u &&
	    !flag.test_and_set(std::memory_order_acquire)) [[likely]] {
		return;
	}
	Detail::AcquireSlow(flag, where);
}

inline void Release(std::atomic_flag& flag) {
	if (Detail::g_slow_release_count.load(std::memory_order_relaxed) == 0u) [[likely]] {
		flag.clear(std::memory_order_release);
		return;
	}
	Detail::ReleaseSlow(flag);
}

void               DeferLine(std::string&& line);
[[nodiscard]] bool TimedGuestRead(uint64_t address, std::span<uint32_t> values);

}

#endif

#endif
