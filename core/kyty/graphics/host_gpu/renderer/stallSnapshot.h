#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STALLSNAPSHOT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STALLSNAPSHOT_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;

namespace StallSnapshot {

using Section = void (*)(void* owner, std::FILE* file);

[[nodiscard]] bool               Enabled();
[[nodiscard]] const std::string& Directory();

void Register(void* owner, const char* name, Section section);
void Unregister(void* owner);

void Name(vk::Semaphore semaphore, std::string name, bool timeline);
void Forget(vk::Semaphore semaphore);
[[nodiscard]] std::string Describe(vk::Semaphore semaphore);
[[nodiscard]] bool        Timeline(vk::Semaphore semaphore);

void NoteOperation(uint64_t tick, const char* kind, uint32_t queue, uint64_t submit_id,
                   const char* detail = nullptr) noexcept;

struct CompileWait {
	const char* what    = nullptr;
	uint64_t    hash    = 0;
	double      seconds = 0;
	uint32_t    count   = 0;
};
void                      EnterCompileWait(const void* key, const char* what, uint64_t hash);
void                      LeaveCompileWait(const void* key);
[[nodiscard]] CompileWait LongestCompileWait();

struct StallWatch {
	uint32_t periods = 0;
	[[nodiscard]] std::optional<double> GpuStallSeconds(uint64_t now_ns, uint64_t submitted_ns) noexcept;

private:
	uint64_t submitted_by_ns = 0;
};

enum class WaitKind : uint8_t {
	None,
	QueueWait,
	FenceWait,
	CompileWait,
	ResourceLock,
	SemaphoreWait,
	PresentWait,
	Custom,
};

struct ThreadWait {
	uint64_t    tid         = 0;
	std::string thread_name;
	WaitKind    kind        = WaitKind::None;
	const char* detail      = nullptr;
	uint64_t    key         = 0;
	double      seconds     = 0.0;
	uint32_t    depth       = 0;
};

[[nodiscard]] const char* WaitKindName(WaitKind kind) noexcept;
void                      SetThreadWaitName(const char* name) noexcept;

class WaitScope {
public:
	explicit WaitScope(WaitKind kind, const char* detail = nullptr, uint64_t key = 0) noexcept;
	~WaitScope() noexcept;
	WaitScope(const WaitScope&)            = delete;
	WaitScope& operator=(const WaitScope&) = delete;
	WaitScope(WaitScope&&)                 = delete;
	WaitScope& operator=(WaitScope&&)      = delete;

private:
	void*       m_slot        = nullptr;
	WaitKind    m_prev_kind   = WaitKind::None;
	const char* m_prev_detail = nullptr;
	uint64_t    m_prev_key    = 0;
	uint64_t    m_prev_since  = 0;
	uint32_t    m_prev_depth  = 0;
};

[[nodiscard]] std::vector<ThreadWait> ActiveThreadWaits();

enum class Holder : uint8_t { NotIssued, Recording, Driver, Gpu };
inline constexpr double DriverHoldSeconds = 10.0;
inline constexpr uint32_t StuckPeriods    = 6;
[[nodiscard]] Holder Classify(uint64_t tick, uint64_t next_tick, uint64_t submitted, uint64_t submitting_tick,
                              double submitting_seconds) noexcept;
[[nodiscard]] bool   GpuSide(Holder holder) noexcept;
[[nodiscard]] bool   Stuck(Holder holder, uint32_t periods, const CompileWait& compiling) noexcept;

[[nodiscard]] std::string Write(GraphicContext& graphics, uint64_t awaited, uint64_t reached, const std::string& verdict);

}

}

#endif
