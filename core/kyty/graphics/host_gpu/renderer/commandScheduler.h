#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/threadSafety.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <span>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <source_location>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class FrameGpuTimer;

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics,
	                 bool deferred_recording = false, const char* name = "work");
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(const HW::Context& registers, const HW::UserConfig& user_config,
	                     const HW::Shader& shaders);
	void           EndRendering() { m_command.EndRendering(); }
	void           RecordLabelWaitBarrier();
	[[nodiscard]] uint32_t MarkerSlot() const noexcept { return m_marker_slot; }
	void           Flush(std::source_location where = std::source_location::current());
	void           Flush(SubmitInfo& submit, std::source_location where = std::source_location::current());
	void           Finish(std::source_location where = std::source_location::current());
	void           TrimCommandPool();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {}, std::source_location where = std::source_location::current());
	void                      Shutdown();
	void                      Wait(uint64_t tick, std::source_location where = std::source_location::current());
	void                      PopPendingOperations(bool wait_priority = false);
	void                      DrainPriorityOperations();
	[[nodiscard]] bool        DrainPriorityOperationsUntil(std::chrono::steady_clock::time_point deadline);
	[[nodiscard]] uint64_t PendingGuestTick(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasPendingGuestOperations(uint64_t address, uint64_t size);
	[[nodiscard]] bool HasHostPendingGuestOperations(uint64_t address, uint64_t size);
	void               WaitPriorityOperations(uint64_t tick);
	struct GuestWriteFence {
		uint64_t id = 0;
		uint64_t tick = 0;
		uint64_t regular_tick = 0;
	};
	[[nodiscard]] GuestWriteFence PendingGuestWrites(uint64_t address, uint64_t size);
	[[nodiscard]] GuestWriteFence PendingHostGuestWrites(uint64_t address, uint64_t size);
	[[nodiscard]] GuestWriteFence SupersedeHostWrites(uint64_t address, uint64_t size);
	void               WaitGuestWriteFence(uint64_t address, uint64_t size, const GuestWriteFence& fence);
	void               WaitGuestWrites(uint64_t address, uint64_t size);
	void               WaitHostGuestWrites(uint64_t address, uint64_t size);
	void               WaitGuestWritesUpTo(uint64_t address, uint64_t size, uint64_t id);
	void DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                    uint64_t size = UINT64_MAX);
	uint64_t DeferPriorityOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                                uint64_t size = UINT64_MAX, bool can_supersede = false);
	enum class LabelProducer : uint8_t { ReleaseMem, WriteData, DmaData };
	void DeferLabelWrite(Common::UniqueFunction<void>&& operation, uint64_t address, uint64_t size,
	                     uint64_t value, LabelProducer producer = LabelProducer::ReleaseMem,
	                     bool gpu_ordered = false, bool can_supersede = false);
	void DeferLabelWrite(Common::UniqueFunction<void>&& operation, uint64_t address,
	                     std::span<const uint32_t> words, LabelProducer producer,
	                     bool can_supersede = false);
	struct PendingLabel {
		uint64_t      tick;
		uint64_t      value;
		LabelProducer producer;
		bool          gpu_ordered = false;
	};
	struct PendingWaitInfo {
		uint64_t                    pending_tick = 0;
		std::optional<PendingLabel> label {};
	};
	[[nodiscard]] std::optional<PendingLabel> FindPendingLabel(uint64_t address, uint32_t size);
	[[nodiscard]] PendingWaitInfo             FindPendingWaitLabel(uint64_t address, uint32_t size);
	[[nodiscard]] bool HasGpuOrderedLabels() const noexcept {
		return m_gpu_ordered_labels.load(std::memory_order_acquire) != 0;
	}
	void InvalidateGpuOrderedLabels(uint64_t address, uint64_t size);
	[[nodiscard]] uint64_t OldestPriorityTick();
	[[nodiscard]] bool PriorityOperationsPendingThrough(uint64_t tick);
	void DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
	                            const std::vector<std::pair<uint64_t, uint64_t>>& ranges);
	void DeferHostOperation(Common::UniqueFunction<void>&& operation, bool priority = false);
	struct ClockBatch {
		std::vector<uint32_t> blocks;
		std::vector<uint64_t> refs;
		uint32_t              count        = 0;
		uint32_t              anchor_index = UINT32_MAX;
		bool                  resolved     = false;
	};
	struct ClockTimestamp {
		std::shared_ptr<ClockBatch> batch;
		uint32_t                    index = 0;

		[[nodiscard]] explicit operator bool() const noexcept { return batch != nullptr; }
	};
	[[nodiscard]] ClockTimestamp RecordClockTimestamp();
	[[nodiscard]] uint64_t       ResolveClockTimestamp(const ClockTimestamp& timestamp);
#if defined(ANYPS5_KYTY)
	[[nodiscard]] uint64_t NewestPendingGuestOperation(uint64_t address, uint64_t size, uint64_t after);
	void DeferFlipCompletion(Common::UniqueFunction<void>&& complete);
#endif
	[[nodiscard]] bool HasPendingPriorityOperations();
	[[nodiscard]] uint64_t PriorityNotifies() const noexcept {
		return m_priority_notifies.load(std::memory_order_relaxed);
	}
	[[nodiscard]] static bool InDeferredOperation() noexcept;
	[[nodiscard]] static bool CurrentOperationSuperseded() noexcept;

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	[[nodiscard]] bool NeedsBegin() const noexcept { return m_command.IsInvalid() || m_command.m_registers == nullptr; }
	[[nodiscard]] bool Recording() const noexcept { return !m_command.IsInvalid(); }
	void                           CheckActive() const;
	CommandBuffer& Current() {
		EXIT_IF(m_command.IsInvalid());
		return m_command;
	}
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] uint64_t         KnownGpuTick() const noexcept { return m_master.KnownGpuTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] uint64_t SubmittedTick() const noexcept {
		return m_submitted_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }
	[[nodiscard]] HostCopyQueue* HostCopies() noexcept { return m_host_copies.get(); }
	void SetFrameTimer(FrameGpuTimer* timer) noexcept { m_frame_timer = timer; }
	using SubmitHook = void (*)(void* userdata, CommandBuffer& command, SubmitInfo& submit);
	void SetSubmitHook(SubmitHook hook, void* userdata) noexcept {
		m_submit_hook      = hook;
		m_submit_hook_data = userdata;
	}

private:
	friend struct VramBudgetTestAccess;
	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick             = 0;
		uint32_t                     guest_write_slot = UINT32_MAX;
		bool                         can_supersede    = false;
	};
	void QueueOperation(PendingOperation&& operation);
	void QueueOperation(Common::UniqueFunction<void>&& operation);
	uint64_t QueuePriorityOperation(PendingOperation&& operation);
	uint64_t QueuePriorityOperation(Common::UniqueFunction<void>&& operation);
	Common::UniqueFunction<void> TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
	                                                 const std::vector<std::pair<uint64_t, uint64_t>>& ranges);

	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		void              TrimCompleted();
		vk::CommandBuffer Commit();
		[[nodiscard]] std::pair<vk::CommandBuffer, size_t> CommitDeferred();
		void                                               Retire(size_t index, uint64_t tick);

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();
		size_t Acquire(uint64_t busy_until);
		friend struct VramBudgetTestAccess;

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct RecordedSubmit {
		SubmitInfo info;
		uint64_t   tick            = 0;
		uint64_t   host_copies     = 0;
		std::source_location where {};
	};

	struct QueuedSubmit {
		vk::CommandBuffer    buffer       = nullptr;
		size_t               buffer_index = 0;
		SubmitInfo           info;
		uint64_t             tick         = 0;
		std::source_location where {};
	};

	static constexpr size_t MaxSubmitBatch = 16;

	void BeginNext();
	void RecordingThread();
	void QueueSubmit(vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick, const std::source_location& where);
	void QueueSubmitBatch(std::span<QueuedSubmit> batch);
	enum class RecordStage : uint32_t { Commands, Replaying, HostCopies, Submitting };
	enum class SubmitStage : uint32_t { None, QueueLock, Submit, WaitGates };
	void        EnterRecord(RecordStage stage, uint64_t tick) noexcept;
	void        EnterSubmit(SubmitStage stage, uint64_t tick) noexcept;
	static void WriteSnapshot(void* self, std::FILE* file);
	void PriorityOperationsThread(std::stop_token stop);
	void UpdateOldestPriorityTick() noexcept KYTY_REQUIRES(m_operation_mutex);
	[[nodiscard]] bool PriorityPendingThroughLocked(uint64_t tick) const noexcept KYTY_REQUIRES(m_operation_mutex);
	void RunOperation(const Common::UniqueFunction<void>& operation);
	void RunPendingOperation(PendingOperation&& operation);
	static constexpr uint32_t ClockBlockShift   = 6;
	static constexpr uint32_t ClockBlockQueries = uint32_t {1} << ClockBlockShift;
	static constexpr uint32_t ClockBlockMask    = ClockBlockQueries - 1u;
	static constexpr uint32_t ClockPoolBlocks   = 64;
	static constexpr uint32_t ClockPoolQueries  = ClockPoolBlocks * ClockBlockQueries;
	bool EnsureClockQueryPool();
	bool AllocateClockQuery(ClockBatch& batch, uint32_t& query_out);
	void ReleaseClockBlocks(ClockBatch& batch);
#if defined(ANYPS5_KYTY)
	struct FlipCompletion {
		Common::UniqueFunction<void> complete;
		uint64_t                     submitted_tick = 0;
		uint64_t                     previous_tick  = 0;
	};
	void FlipCompletionThread(std::stop_token stop);
	void DrainFlipCompletions();
#endif

	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	CommandPool                  m_command_pool;
	const bool                   m_deferred;
	CommandChunkQueue            m_chunk_queue;
	CommandStream                m_stream;
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	std::queue<PendingOperation> m_pending_operations KYTY_GUARDED_BY(m_operation_mutex);
	std::atomic<uint64_t>        m_pending_front_tick {UINT64_MAX};
	std::atomic<uint64_t>        m_submitted_tick {0};
	uint64_t                     m_label_barrier_tick = 0;
	uint64_t                     m_label_barrier_position = 0;
	std::atomic<uint32_t>        m_pending_skips {0};
	std::queue<PendingOperation> m_priority_operations KYTY_GUARDED_BY(m_operation_mutex);
	Common::AnnotatedMutex       m_operation_mutex;
	std::condition_variable      m_operation_available;
	std::condition_variable      m_priority_done;
	uint32_t                     m_priority_waiters KYTY_GUARDED_BY(m_operation_mutex) = 0;
	OperationState               m_operation_state KYTY_GUARDED_BY(m_operation_mutex) = OperationState::Open;
	bool                         m_priority_sleeping KYTY_GUARDED_BY(m_operation_mutex) = false;
	std::atomic<uint64_t>        m_priority_notifies {0};
	uint64_t                     m_priority_active_tick KYTY_GUARDED_BY(m_operation_mutex) = 0;
	std::atomic<uint64_t>        m_oldest_priority_tick {UINT64_MAX};
	std::atomic<uint64_t>        m_priority_enqueued {0};
	std::jthread                 m_priority_thread;
	static constexpr uint32_t GuestWritePageShift      = 12;
	static constexpr uint64_t MaxIndexedGuestWritePages = 16;
	struct GuestWrite {
		uint64_t tick  = 0;
		uint64_t id    = 0;
		uint64_t begin = 0;
		uint64_t end   = 0;
		std::optional<uint64_t> label {};
		bool priority = false;
		LabelProducer producer = LabelProducer::ReleaseMem;
		std::span<const uint32_t> words {};
		bool gpu_ordered   = false;
		bool gpu_only      = false;
		bool active        = false;
		bool cancelled     = false;
		bool can_supersede = false;
	};
	struct GuestWriteSlot {
		GuestWrite write;
		uint32_t   prev  = UINT32_MAX;
		uint32_t   next  = UINT32_MAX;
		bool       alive = false;
		bool       large = false;
	};
	uint32_t InsertGuestWriteLocked(GuestWrite&& write) KYTY_REQUIRES(m_guest_writes_mutex);
	void     EraseGuestWriteLocked(uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex);
	uint32_t AllocateGuestWriteSlot(uint64_t address, uint64_t size,
	                                std::optional<uint64_t> label = std::nullopt,
	                                bool priority = false,
	                                LabelProducer producer = LabelProducer::ReleaseMem,
	                                std::span<const uint32_t> words = {},
	                                bool gpu_ordered = false, bool can_supersede = false);
	Common::AnnotatedMutex                             m_guest_writes_mutex;
	std::condition_variable                            m_guest_writes_changed;
	std::vector<GuestWriteSlot>                        m_guest_write_slots KYTY_GUARDED_BY(m_guest_writes_mutex);
	std::vector<uint32_t>                              m_guest_write_free_slots KYTY_GUARDED_BY(m_guest_writes_mutex);
	std::unordered_map<uint64_t, std::vector<uint32_t>> m_guest_write_pages KYTY_GUARDED_BY(m_guest_writes_mutex);
	std::vector<uint32_t>                              m_large_guest_writes KYTY_GUARDED_BY(m_guest_writes_mutex);
	uint32_t                                           m_guest_write_head KYTY_GUARDED_BY(m_guest_writes_mutex) = UINT32_MAX;
	uint32_t                                           m_guest_write_tail KYTY_GUARDED_BY(m_guest_writes_mutex) = UINT32_MAX;
	size_t                                             m_guest_write_live KYTY_GUARDED_BY(m_guest_writes_mutex) = 0;
	uint32_t                                           m_non_priority_guest_writes KYTY_GUARDED_BY(m_guest_writes_mutex) = 0;
	uint64_t                                           m_next_guest_write KYTY_GUARDED_BY(m_guest_writes_mutex) = 0;
	uint32_t                                           m_guest_writes_waiters KYTY_GUARDED_BY(m_guest_writes_mutex) = 0;
	std::atomic<size_t>                                m_guest_write_count {0};
	std::unique_ptr<HostCopyQueue> m_host_copies;
	SubmitHook                     m_submit_hook      = nullptr;
	void*                          m_submit_hook_data = nullptr;
	FrameGpuTimer*                 m_frame_timer      = nullptr;
#if defined(ANYPS5_KYTY)
	Common::AnnotatedMutex      m_flip_mutex;
	std::condition_variable_any m_flip_changed;
	std::deque<FlipCompletion>  m_flip_completions KYTY_GUARDED_BY(m_flip_mutex);
	std::atomic<bool>           m_flips_pending {false};
	bool                        m_flip_running KYTY_GUARDED_BY(m_flip_mutex) = false;
	uint64_t                    m_last_flip_tick = 0;
	std::once_flag              m_flip_thread_once;
	std::jthread                m_flip_thread;
#endif
	std::string           m_snapshot_name;
	uint32_t              m_marker_slot = UINT32_MAX;
	std::atomic<uint32_t> m_record_stage {0};
	std::atomic<uint64_t> m_record_tick {0};
	std::atomic<uint64_t> m_record_since {0};
	std::atomic<uint32_t> m_submit_stage {0};
	std::atomic<uint64_t> m_submit_tick {0};
	std::atomic<uint64_t> m_submit_since {0};
	std::atomic<uint32_t> m_gpu_ordered_labels {0};
	Common::AnnotatedMutex      m_clock_mutex;
	vk::QueryPool               m_clock_pool        = nullptr;
	bool                        m_clock_pool_probed = false;
	uint64_t                    m_clock_mask        = 0;
	double                      m_clock_period_ns   = 0.0;
	uint64_t                    m_last_clock_ref    = 0;
	std::vector<uint32_t>       m_free_clock_blocks KYTY_GUARDED_BY(m_clock_mutex);
	std::shared_ptr<ClockBatch> m_tick_clock_batch;
	std::jthread m_recording_thread;
};

}

#endif
