#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GPU_OPERATION_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GPU_OPERATION_H

#include "common/inlineFunction.h"
#include "graphics/guest_gpu/command_processor/computeDispatchOrigin.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Libs::Graphics {

class CommandProcessor;

namespace HW {
class Context;
class UserConfig;
class Shader;
}

struct GpuRegisterState {
	const HW::Context*    context     = nullptr;
	const HW::UserConfig* user_config = nullptr;
	const HW::Shader*     shaders     = nullptr;
	uint64_t context_id = 0;
	uint64_t user_config_id = 0;
};

struct GpuNumInstances {
	uint32_t value    = 1;
	uint64_t sequence = 0;
};

struct IndirectDrawRegisters {
	uint32_t vertex_offset;
	uint32_t instance_offset;
	uint32_t index_offset;
	uint32_t draw_index;
};

struct GpuDrawIndirectArgs {
	uint64_t                 args_base         = 0;
	uint32_t                 data_offset       = 0;
	uint32_t                 max_count         = 1;
	const volatile uint32_t* count_addr        = nullptr;
	uint32_t                 stride            = 0;
	uint32_t                 draw_initiator    = 0;
	uint32_t                 index_buffer_size = 0;
	uint8_t                  index_type        = 0;
	bool                     indexed           = false;
	bool                     multi             = false;
	uint64_t                 index_base        = 0;
	IndirectDrawRegisters    registers {};
	const uint32_t*          run_offsets       = nullptr;
};
static_assert(sizeof(GpuDrawIndirectArgs) <= sizeof(DrawIndexArgs));

struct GpuDispatchArgs {
	uint32_t thread_group_x = 0;
	uint32_t thread_group_y = 0;
	uint32_t thread_group_z = 0;
	uint32_t mode           = 0;
	uint64_t args_addr      = 0;
	ComputeDispatchOrigin origin;
};

enum class GpuWriteSource : uint8_t { Other, ReleaseMem, WriteData, DmaData, Clock };
enum class GuestMemoryEffects : uint8_t { Unknown, Tracked };
enum class CallbackMode : uint8_t { Full, LabelDeferred };

struct GpuGuestWrite {
	uint64_t address = 0;
	uint32_t bytes = 0;
	const uint32_t* data = nullptr;
	std::array<uint32_t, 2> immediate {};
	std::shared_ptr<const std::vector<uint32_t>> owned {};
	std::shared_ptr<std::atomic_bool> publication {};
	bool known = false;

	[[nodiscard]] std::span<const uint32_t> Words() const {
		if (!known) return {};
		return {owned ? owned->data() : data ? data : immediate.data(), bytes / sizeof(uint32_t)};
	}
};

using GpuCallback = Common::InlineFunction<96>;

enum class GpuOperationKind : uint8_t {
	DrawIndex,
	DrawAuto,
	DrawIndirect,
	DispatchDirect,
	DispatchIndirect,
	Callback,
};

struct GpuOperation {
	GpuOperationKind  kind      = GpuOperationKind::Callback;
	CommandProcessor* processor = nullptr;
	uint64_t          submit_id = 0;
	uint64_t          sequence  = 0;
	GpuRegisterState  state;
	GpuNumInstances   num_instances;
	RenderExecutor::ResolvedDraw* resolved = nullptr;
	RenderExecutor::AheadNote     ahead_note = RenderExecutor::AheadNote::NotAttempted;
	bool after_wait = false;
	bool after_cpu_wait = false;
	bool after_acquire = false;
	bool guest_sync = true;
	bool clean = false;
	bool stream_in_place = false;
	GuestMemoryEffects memory_effects = GuestMemoryEffects::Unknown;
	CallbackMode callback_mode = CallbackMode::Full;
	const void*     table_ticket   = nullptr;
	uint64_t        scout_sequence = 0;
	union {
		DrawIndexArgs       draw_index;
		DrawAutoArgs        draw_auto;
		GpuDrawIndirectArgs draw_indirect;
		GpuDispatchArgs     dispatch;
		const char*         callback_name;
	};
	GpuCallback callback;
	GpuGuestWrite guest_write;
	std::shared_ptr<const std::vector<uint32_t>> run_offsets_storage {};

	GpuOperation(): draw_index {} {}
};

}

#endif
