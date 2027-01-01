#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/frameProfile.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/frameGpuTimer.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/stallSnapshot.h"
#include "graphics/host_gpu/renderer/submitStats.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/host_gpu/renderer/urgentWait.h"
#if defined(ANYPS5_KYTY)
#include "graphics/guest_gpu/graphicsRun.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <tuple>

#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <string_view>
#endif

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;
static thread_local bool              g_current_operation_superseded = false;

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = MemoryTelemetry::Create(graphics.device, create, m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	MemoryTelemetry::Destroy(m_graphics.device, m_pool);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	return m_buffers[Acquire(m_master.CurrentTick())];
}

std::pair<vk::CommandBuffer, size_t> CommandScheduler::CommandPool::CommitDeferred() {
	const auto index = Acquire(std::numeric_limits<uint64_t>::max());
	return {m_buffers[index], index};
}

void CommandScheduler::CommandPool::Retire(size_t index, uint64_t tick) {
	EXIT_IF(index >= m_ticks.size() || m_ticks[index] != std::numeric_limits<uint64_t>::max());
	m_ticks[index] = tick;
}

void CommandScheduler::CommandPool::TrimCompleted() {
	if (m_ticks.empty()) return;
	m_master.Refresh();
	const auto done = m_master.KnownGpuTick();
	size_t keep = m_ticks.size();
	while (keep > GrowStep && m_ticks[keep - 1] <= done) {
		--keep;
	}
	if (keep < m_ticks.size()) {
		m_graphics.device.freeCommandBuffers(m_pool, static_cast<uint32_t>(m_ticks.size() - keep), m_buffers.data() + keep);
		m_ticks.resize(keep);
		m_buffers.resize(keep);
		m_hint %= keep;
	}
	if (std::ranges::all_of(m_ticks, [done](uint64_t tick) { return tick <= done; })) {
		EXIT_IF(m_graphics.device.resetCommandPool(m_pool, vk::CommandPoolResetFlagBits::eReleaseResources) != vk::Result::eSuccess);
	} else {
		for (size_t i = 0; i < keep; ++i) {
			if (m_ticks[i] <= done) {
				EXIT_IF(m_buffers[i].reset(vk::CommandBufferResetFlagBits::eReleaseResources) != vk::Result::eSuccess);
			}
		}
		m_graphics.device.trimCommandPool(m_pool, {});
	}
}

size_t CommandScheduler::CommandPool::Acquire(uint64_t busy_until) {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick, busy_until](size_t begin,
	                                                  size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = busy_until;
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = busy_until;
	}

	m_hint = (*found + 1) % m_ticks.size();
	return *found;
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

bool CommandScheduler::CurrentOperationSuperseded() noexcept {
	return g_current_operation_superseded;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics,
                                   bool deferred_recording, const char* name)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_deferred(deferred_recording),
      m_stream(&m_chunk_queue), m_command(*this, deferred_recording ? &m_stream : nullptr),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }),
      m_snapshot_name(std::string("scheduler of the ") + name + " ticks") {
	StallSnapshot::Name(m_master.Handle(), std::string("the ") + name + " ticks", true);
	StallSnapshot::Register(this, m_snapshot_name.c_str(), &CommandScheduler::WriteSnapshot);
	if (GpuBreadcrumbs::Requested()) {
		m_marker_slot = GpuBreadcrumbs::SubmissionSlot(name);
		m_master.SetMarkerSlot(m_marker_slot, name);
	}
	if (m_deferred) {
		m_host_copies = std::make_unique<HostCopyQueue>(
		    [] { Config::ConfigureGpuStageThread(Config::GpuStageThread::HostCopy); });
		m_recording_thread = std::jthread([this] { RecordingThread(); });
	}
}

CommandScheduler::~CommandScheduler() {
	StallSnapshot::Unregister(this);
	StallSnapshot::Forget(m_master.Handle());
	Shutdown();
	if (m_clock_pool != nullptr) {
		m_graphics.device.destroyQueryPool(m_clock_pool, nullptr);
		m_clock_pool = nullptr;
	}
}

bool CommandScheduler::EnsureClockQueryPool() {
	if (m_clock_pool != nullptr) {
		return true;
	}
	if (m_clock_pool_probed) {
		return false;
	}
	m_clock_pool_probed = true;
	if (!m_graphics.occlusion_queries_enabled) {
		return false;
	}
	const double period_ns = static_cast<double>(m_graphics.physical_device_properties.limits.timestampPeriod);
	if (period_ns <= 0.0) {
		return false;
	}
	uint32_t family_count = 0;
	m_graphics.physical_device.getQueueFamilyProperties(&family_count, nullptr);
	if (m_graphics.queue_family >= family_count) {
		return false;
	}
	std::vector<vk::QueueFamilyProperties> families(family_count);
	m_graphics.physical_device.getQueueFamilyProperties(&family_count, families.data());
	const uint32_t bits = families[m_graphics.queue_family].timestampValidBits;
	if (bits == 0) {
		return false;
	}
	vk::QueryPoolCreateInfo info {
	    .queryType  = vk::QueryType::eTimestamp,
	    .queryCount = ClockPoolQueries,
	};
	vk::QueryPool pool = nullptr;
	if (m_graphics.device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess || pool == nullptr) {
		return false;
	}
	m_graphics.device.resetQueryPool(pool, 0, ClockPoolQueries);
	m_clock_pool      = pool;
	m_clock_mask      = bits >= 64 ? UINT64_MAX : (uint64_t {1} << bits) - 1u;
	m_clock_period_ns = period_ns;
	Common::ScopedLock lock(m_clock_mutex);
	m_free_clock_blocks.reserve(ClockPoolBlocks);
	for (uint32_t block = ClockPoolBlocks; block-- > 0;) {
		m_free_clock_blocks.push_back(block);
	}
	return true;
}

bool CommandScheduler::AllocateClockQuery(ClockBatch& batch, uint32_t& query_out) {
	const uint32_t slot      = batch.count;
	const uint32_t block_idx = slot >> ClockBlockShift;
	if (block_idx >= batch.blocks.size()) {
		Common::ScopedLock lock(m_clock_mutex);
		if (m_free_clock_blocks.empty()) {
			return false;
		}
		batch.blocks.push_back(m_free_clock_blocks.back());
		m_free_clock_blocks.pop_back();
	}
	query_out = (batch.blocks[block_idx] << ClockBlockShift) + (slot & ClockBlockMask);
	++batch.count;
	return true;
}

void CommandScheduler::ReleaseClockBlocks(ClockBatch& batch) {
	if (batch.blocks.empty()) {
		return;
	}
	for (const uint32_t block: batch.blocks) {
		m_graphics.device.resetQueryPool(m_clock_pool, block << ClockBlockShift, ClockBlockQueries);
	}
	{
		Common::ScopedLock lock(m_clock_mutex);
		for (const uint32_t block: batch.blocks) {
			m_free_clock_blocks.push_back(block);
		}
	}
	batch.blocks.clear();
}

CommandScheduler::ClockTimestamp CommandScheduler::RecordClockTimestamp() {
	if (m_command.IsInvalid() || !EnsureClockQueryPool()) {
		return {};
	}
	if (m_tick_clock_batch == nullptr) {
		m_tick_clock_batch = std::make_shared<ClockBatch>();
	}
	uint32_t query = 0;
	if (!AllocateClockQuery(*m_tick_clock_batch, query)) {
		return {};
	}
	const uint32_t index = m_tick_clock_batch->count - 1u;
	m_command.EndRendering();
	const auto pool = m_clock_pool;
	m_command.Handle().Custom([pool, query](vk::CommandBuffer c) {
		c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, query);
	});
	return {m_tick_clock_batch, index};
}

uint64_t CommandScheduler::ResolveClockTimestamp(const ClockTimestamp& timestamp) {
	if (!timestamp.batch) {
		const uint64_t now = Sync::ReadReferenceClock();
		m_last_clock_ref   = std::max(m_last_clock_ref, now);
		return m_last_clock_ref;
	}
	auto& batch = *timestamp.batch;
	if (!batch.resolved) {
		const uint64_t end_ref       = Sync::ReadReferenceClock();
		const uint32_t guest_count   = batch.anchor_index != UINT32_MAX ? batch.anchor_index : batch.count;
		const uint32_t total_queries = batch.count;
		batch.refs.assign(guest_count, std::max(end_ref, m_last_clock_ref));
		bool fetched = batch.anchor_index != UINT32_MAX && total_queries > batch.anchor_index &&
		               !batch.blocks.empty() && m_clock_pool != nullptr;
		std::vector<uint64_t> raw;
		if (fetched) {
			raw.resize(total_queries, 0);
			for (uint32_t b = 0; b < batch.blocks.size(); ++b) {
				const uint32_t first = b << ClockBlockShift;
				if (first >= total_queries) {
					break;
				}
				const uint32_t n = std::min(ClockBlockQueries, total_queries - first);
				const auto res   = m_graphics.device.getQueryPoolResults(
				    m_clock_pool, batch.blocks[b] << ClockBlockShift, n, sizeof(uint64_t) * n,
				    raw.data() + first, sizeof(uint64_t),
				    vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
				if (res != vk::Result::eSuccess) {
					fetched = false;
					break;
				}
			}
		}
		ReleaseClockBlocks(batch);
		if (fetched) {
			const uint64_t gpu_end      = raw[batch.anchor_index] & m_clock_mask;
			const uint64_t half_range   = m_clock_mask >> 1u;
			const double   ticks_to_ref =
			    m_clock_period_ns * (static_cast<double>(Sync::GRAPHICS_REFERENCE_CLOCK_FREQUENCY) / 1e9);
			for (uint32_t i = 0; i < guest_count; ++i) {
				const uint64_t gpu_i = raw[i] & m_clock_mask;
				uint64_t       delta = (gpu_end - gpu_i) & m_clock_mask;
				if (delta > half_range) {
					delta = 0;
				}
				const uint64_t delta_ref = static_cast<uint64_t>(static_cast<double>(delta) * ticks_to_ref);
				uint64_t       ref       = end_ref > delta_ref ? end_ref - delta_ref : 0u;
				if (ref < m_last_clock_ref) {
					ref = m_last_clock_ref;
				} else {
					m_last_clock_ref = ref;
				}
				batch.refs[i] = ref;
			}
		} else {
			m_last_clock_ref = std::max(m_last_clock_ref, end_ref);
			std::fill(batch.refs.begin(), batch.refs.end(), m_last_clock_ref);
		}
		batch.resolved = true;
	}
	if (timestamp.index < batch.refs.size()) {
		return batch.refs[timestamp.index];
	}
	const uint64_t now = Sync::ReadReferenceClock();
	m_last_clock_ref   = std::max(m_last_clock_ref, now);
	return m_last_clock_ref;
}

void CommandScheduler::EnterRecord(RecordStage stage, uint64_t tick) noexcept {
	m_record_tick.store(tick, std::memory_order_relaxed);
	m_record_since.store(Common::SteadyNs(), std::memory_order_relaxed);
	m_record_stage.store(static_cast<uint32_t>(stage), std::memory_order_release);
}

void CommandScheduler::EnterSubmit(SubmitStage stage, uint64_t tick) noexcept {
	m_submit_tick.store(tick, std::memory_order_relaxed);
	m_submit_since.store(Common::SteadyNs(), std::memory_order_relaxed);
	m_submit_stage.store(static_cast<uint32_t>(stage), std::memory_order_release);
}

void CommandScheduler::WriteSnapshot(void* self, std::FILE* file) {
	auto&      scheduler = *static_cast<CommandScheduler*>(self);
	const auto now       = Common::SteadyNs();
	const auto ago       = [now](uint64_t then) { return then == 0 || then > now ? 0.0 : static_cast<double>(now - then) / 1e9; };
	static constexpr const char* RecordStages[] {"waiting for recorded commands", "replaying recorded commands",
	                                             "waiting for the host copies of a submission", "submitting"};
	static constexpr const char* SubmitStages[] {"none", "waiting for the queue lock", "in vkQueueSubmit",
	                                                     "waiting for the mirror to queue the sparse binds it waits for"};
	if (scheduler.m_deferred) {
		const auto stage = std::min<uint32_t>(scheduler.m_record_stage.load(std::memory_order_acquire), std::size(RecordStages) - 1);
		std::fprintf(file, "recording thread: %s (tick %" PRIu64 ") for %.3f s\n", RecordStages[stage],
		             scheduler.m_record_tick.load(std::memory_order_relaxed),
		             ago(scheduler.m_record_since.load(std::memory_order_relaxed)));
		if (scheduler.m_host_copies != nullptr) {
			std::fprintf(file, "host copies: %" PRIu64 " handed to their thread, %" PRIu64 " done\n",
			             scheduler.m_host_copies->Published(), scheduler.m_host_copies->Completed());
		}
	} else {
		std::fprintf(file, "recorded on the submitting thread\n");
	}
	const auto submit = std::min<uint32_t>(scheduler.m_submit_stage.load(std::memory_order_acquire), std::size(SubmitStages) - 1);
	if (submit == 0) {
		std::fprintf(file, "queue submission: none in progress (the last was tick %" PRIu64 ", %.3f s ago)\n",
		             scheduler.m_submit_tick.load(std::memory_order_relaxed),
		             ago(scheduler.m_submit_since.load(std::memory_order_relaxed)));
	} else {
		std::fprintf(file, "queue submission: tick %" PRIu64 " %s for %.3f s\n", scheduler.m_submit_tick.load(std::memory_order_relaxed),
		             SubmitStages[submit], ago(scheduler.m_submit_since.load(std::memory_order_relaxed)));
	}
	const auto front = scheduler.m_pending_front_tick.load(std::memory_order_acquire);
	if (front != UINT64_MAX) std::fprintf(file, "deferred operations wait for tick %" PRIu64 "\n", front);
	scheduler.m_master.WriteSubmissions(file, 24);
}

void CommandScheduler::Shutdown() {
	{
		Common::UniqueLock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			++m_priority_waiters;
			m_priority_done.wait(
			    lock.Native(), [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
			--m_priority_waiters;
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	if (m_recording_thread.joinable()) {
		m_chunk_queue.Stop();
		m_recording_thread.join();
	}
	PopPendingOperations(true);
	DrainPriorityOperations();
#if defined(ANYPS5_KYTY)
	DrainFlipCompletions();
	if (m_flip_thread.joinable()) {
		m_flip_thread.request_stop();
		m_flip_thread.join();
	}
#endif
	{
		Common::ScopedLock lock(m_operation_mutex);
		m_priority_thread.request_stop();
	}
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		Common::ScopedLock lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
	m_priority_done.notify_all();
}

void CommandScheduler::Begin(const HW::Context& registers, const HW::UserConfig& user_config,
                             const HW::Shader& shaders) {
	if (!m_command.IsInvalid()) {
		m_command.Bind(registers, user_config, shaders);
		return;
	}
	{
		Common::ScopedLock lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);
	BeginNext();
}

void CommandScheduler::Flush(std::source_location where) {
	SubmitInfo submit;
	Flush(submit, where);
}

void CommandScheduler::RecordLabelWaitBarrier() {
	EndRendering();
	const auto tick = CurrentTick();
	if (m_deferred && m_label_barrier_tick == tick &&
	    m_label_barrier_position == m_stream.CommandCount()) {
		return;
	}

	const vk::MemoryBarrier2 barrier {
	    .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
	    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
	};
	Current().Handle().pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
	m_label_barrier_tick = tick;
	m_label_barrier_position = m_stream.CommandCount();
}

void CommandScheduler::Flush(SubmitInfo& submit, std::source_location where) {
	KYTY_FRAME_STAGE(Flush);
	Submit(submit, where);
	BeginNext();
}

void CommandScheduler::TrimCommandPool() {
	if (m_deferred) {
		(void)m_stream.RecordSpecial<uint8_t>(CommandStream::RecordKind::TrimPool);
		m_stream.Publish();
	} else {
		m_command_pool.TrimCompleted();
	}
}

void CommandScheduler::Finish(std::source_location where) {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit({}, where);
	}
	const auto wait_tick = CurrentTick() - 1;
	BeginNext();
	{
		UrgentWaitScope urgent_wait;
		m_master.Wait(wait_tick);
	}
	PopPendingOperations(true);
}

void CommandScheduler::Wait(uint64_t tick, std::source_location where) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		const auto submitted_tick = Submit({}, where);
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick);
		BeginNext();
	} else {
		m_master.Wait(tick);
	}
}

void CommandScheduler::PopPendingOperations(bool wait_priority) {
	bool refreshed = false;
	if (const auto front = m_pending_front_tick.load(std::memory_order_acquire);
	    front == UINT64_MAX) {
		return;
	} else if (!wait_priority && m_oldest_priority_tick.load(std::memory_order_acquire) <= front) {
		return;
	} else if (!m_master.IsFree(front)) {
		if (front >= CurrentTick()) {
			return;
		}
		constexpr uint32_t RefreshInterval = 8;
		if (const auto skips = m_pending_skips.load(std::memory_order_relaxed) + 1;
		    skips < RefreshInterval) {
			m_pending_skips.store(skips, std::memory_order_relaxed);
			return;
		}
		m_pending_skips.store(0, std::memory_order_relaxed);
		m_master.Refresh();
		refreshed = true;
		if (!m_master.IsFree(front)) {
			return;
		}
	}
	for (;;) {
		PendingOperation operation;
		{
			Common::ScopedLock lock(m_operation_mutex);
			if (m_pending_operations.empty()) {
				return;
			}
			const auto tick = m_pending_operations.front().tick;
			if (!wait_priority && PriorityPendingThroughLocked(tick)) {
				return;
			}
			if (!m_master.IsFree(tick)) {
				if (refreshed || tick >= CurrentTick()) {
					return;
				}
				m_master.Refresh();
				refreshed = true;
				if (!m_master.IsFree(tick)) {
					return;
				}
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
			m_pending_front_tick.store(m_pending_operations.empty()
			                               ? UINT64_MAX
			                               : m_pending_operations.front().tick,
			                           std::memory_order_release);
		}
		if (wait_priority) {
			WaitPriorityOperations(operation.tick);
		}
		RunPendingOperation(std::move(operation));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address,
                                      uint64_t size) {
	if (address == 0 && size == UINT64_MAX) {
		QueueOperation(std::move(operation));
		return;
	}
	EXIT_IF(!operation);
	const auto slot = AllocateGuestWriteSlot(address, size);
	QueueOperation(PendingOperation {std::move(operation), 0, slot, false});
}

uint64_t CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                                  uint64_t address, uint64_t size,
                                                  bool can_supersede) {
	EXIT_IF(!operation);
	const auto slot = AllocateGuestWriteSlot(address, size, std::nullopt, true,
	                                         LabelProducer::ReleaseMem, {}, false, can_supersede);
	return QueuePriorityOperation(PendingOperation {std::move(operation), 0, slot, can_supersede});
}

void CommandScheduler::DeferLabelWrite(Common::UniqueFunction<void>&& operation, uint64_t address,
                                       uint64_t size, uint64_t value, LabelProducer producer,
                                       bool gpu_ordered, bool can_supersede) {
	EXIT_IF(size != sizeof(uint32_t) && size != sizeof(uint64_t));
	EXIT_IF(!operation);
	const auto slot = AllocateGuestWriteSlot(address, size, value, true, producer, {}, gpu_ordered,
	                                         can_supersede);
	(void)QueuePriorityOperation(PendingOperation {std::move(operation), 0, slot, can_supersede});
}

void CommandScheduler::DeferLabelWrite(Common::UniqueFunction<void>&& operation, uint64_t address,
                                       std::span<const uint32_t> words, LabelProducer producer,
                                       bool can_supersede) {
	if (words.size_bytes() <= sizeof(uint64_t)) {
		uint64_t value = 0;
		std::memcpy(&value, words.data(), words.size_bytes());
		DeferLabelWrite(std::move(operation), address, words.size_bytes(), value, producer, false,
		                can_supersede);
		return;
	}
	EXIT_IF(!operation);
	const auto slot = AllocateGuestWriteSlot(address, words.size_bytes(), std::nullopt, true,
	                                         producer, words, false, can_supersede);
	(void)QueuePriorityOperation(PendingOperation {std::move(operation), 0, slot, can_supersede});
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
                                              const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	QueuePriorityOperation(TrackGuestOperation(std::move(operation), ranges));
}

void CommandScheduler::DeferHostOperation(Common::UniqueFunction<void>&& operation,
                                          bool                           priority) {
	if (priority) {
		QueuePriorityOperation(std::move(operation));
	} else {
		QueueOperation(std::move(operation));
	}
}

bool CommandScheduler::TryDeferHostOperation(Common::UniqueFunction<void>&& operation,
                                             bool                           priority) {
	if (!operation || m_command.IsInvalid()) {
		return false;
	}
	PendingOperation pending {std::move(operation)};
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state != OperationState::Open) {
		return false;
	}
	pending.tick = CurrentTick();
	if (priority) {
		m_priority_operations.push(std::move(pending));
		m_priority_enqueued.fetch_add(1, std::memory_order_release);
		UpdateOldestPriorityTick();
		const bool notify = m_priority_sleeping;
		if (notify) {
			m_priority_sleeping = false;
		}
		lock.unlock();
		if (notify) {
			m_priority_notifies.fetch_add(1, std::memory_order_relaxed);
			m_operation_available.notify_one();
		}
		return true;
	}
	m_pending_operations.push(std::move(pending));
	if (m_pending_operations.size() == 1) {
		m_pending_front_tick.store(m_pending_operations.front().tick, std::memory_order_release);
	}
	return true;
}

#if defined(ANYPS5_KYTY)
static bool EarlyFlipEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_EARLY_FLIP");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_EARLY_FLIP: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

void CommandScheduler::DeferFlipCompletion(Common::UniqueFunction<void>&& complete) {
	CheckActive();
	EXIT_IF(!complete);
	const uint64_t previous = std::exchange(m_last_flip_tick, CurrentTick());
	if (!EarlyFlipEnabled()) {
		QueuePriorityOperation(std::move(complete));
		return;
	}
	std::call_once(m_flip_thread_once, [this] {
		m_flip_thread =
		    std::jthread([this](std::stop_token stop) { FlipCompletionThread(stop); });
	});
	Common::ScopedLock lock(m_flip_mutex);
	m_flip_completions.push_back({std::move(complete), m_last_flip_tick, previous});
	m_flips_pending.store(true, std::memory_order_release);
}

void CommandScheduler::FlipCompletionThread(std::stop_token stop) {
	for (;;) {
		FlipCompletion flip;
		{
			Common::UniqueLock lock(m_flip_mutex);
			if (!m_flip_changed.wait(lock, stop, [this]() KYTY_REQUIRES(m_flip_mutex) {
				    return !m_flip_completions.empty() &&
				           SubmittedTick() >= m_flip_completions.front().submitted_tick;
			    })) {
				return;
			}
			flip = std::move(m_flip_completions.front());
			m_flip_completions.pop_front();
			m_flips_pending.store(!m_flip_completions.empty(), std::memory_order_release);
			m_flip_running = true;
		}
		if (flip.previous_tick != 0) {
			m_master.Wait(flip.previous_tick);
			WaitPriorityOperations(flip.previous_tick);
		}
		RunOperation(flip.complete);
		{
			Common::ScopedLock lock(m_flip_mutex);
			m_flip_running = false;
		}
		m_flip_changed.notify_all();
	}
}

void CommandScheduler::DrainFlipCompletions() {
	Common::UniqueLock lock(m_flip_mutex);
	m_flip_changed.wait(lock, [this]() KYTY_REQUIRES(m_flip_mutex) { return m_flip_completions.empty() && !m_flip_running; });
}
#endif

uint32_t CommandScheduler::InsertGuestWriteLocked(GuestWrite&& write) {
	uint32_t slot = 0;
	if (!m_guest_write_free_slots.empty()) {
		slot = m_guest_write_free_slots.back();
		m_guest_write_free_slots.pop_back();
	} else {
		slot = static_cast<uint32_t>(m_guest_write_slots.size());
		m_guest_write_slots.emplace_back();
	}
	const bool indexed =
	    write.end > write.begin &&
	    ((write.end - 1) >> GuestWritePageShift) - (write.begin >> GuestWritePageShift) <
	        MaxIndexedGuestWritePages;
	if (indexed) {
		const auto first_page = write.begin >> GuestWritePageShift;
		const auto last_page  = (write.end - 1) >> GuestWritePageShift;
		for (auto page = first_page; page <= last_page; ++page) {
			m_guest_write_pages.Insert(page, slot);
			const size_t bit = GuestWriteBloomBit(page);
			if (++m_guest_write_bloom_counts[bit] == 1u) {
				m_guest_write_page_bloom[bit >> 6u].fetch_or(uint64_t {1} << (bit & 63u),
				                                             std::memory_order_release);
			}
		}
	} else {
		m_large_guest_writes.push_back(slot);
		m_large_guest_write_count.fetch_add(1u, std::memory_order_release);
	}
	if (!write.priority) {
		++m_non_priority_guest_writes;
	}
	if (write.gpu_ordered) {
		m_gpu_ordered_labels.fetch_add(1, std::memory_order_release);
	}
	auto& entry = m_guest_write_slots[slot];
	entry.write = std::move(write);
	entry.prev  = m_guest_write_tail;
	entry.next  = UINT32_MAX;
	entry.alive = true;
	entry.large = !indexed;
	if (m_guest_write_tail != UINT32_MAX) {
		m_guest_write_slots[m_guest_write_tail].next = slot;
	} else {
		m_guest_write_head = slot;
	}
	m_guest_write_tail = slot;
	++m_guest_write_live;
	m_guest_write_count.store(m_guest_write_live, std::memory_order_release);
	return slot;
}

void CommandScheduler::EraseGuestWriteLocked(uint32_t slot) {
	auto& entry = m_guest_write_slots[slot];
	EXIT_IF(!entry.alive);
	if (entry.prev != UINT32_MAX) {
		m_guest_write_slots[entry.prev].next = entry.next;
	} else {
		m_guest_write_head = entry.next;
	}
	if (entry.next != UINT32_MAX) {
		m_guest_write_slots[entry.next].prev = entry.prev;
	} else {
		m_guest_write_tail = entry.prev;
	}
	if (!entry.write.priority) {
		--m_non_priority_guest_writes;
	}
	if (entry.write.gpu_ordered) {
		m_gpu_ordered_labels.fetch_sub(1, std::memory_order_acq_rel);
	}
	if (entry.large) {
		if (const auto it = std::find(m_large_guest_writes.begin(), m_large_guest_writes.end(), slot);
		    it != m_large_guest_writes.end()) {
			m_large_guest_writes.erase(it);
			m_large_guest_write_count.fetch_sub(1u, std::memory_order_release);
		}
	} else {
		const auto first_page = entry.write.begin >> GuestWritePageShift;
		const auto last_page  = (entry.write.end - 1) >> GuestWritePageShift;
		for (auto page = first_page; page <= last_page; ++page) {
			m_guest_write_pages.Erase(page, slot);
			const size_t bit = GuestWriteBloomBit(page);
			if (--m_guest_write_bloom_counts[bit] == 0u) {
				m_guest_write_page_bloom[bit >> 6u].fetch_and(~(uint64_t {1} << (bit & 63u)),
				                                              std::memory_order_release);
			}
		}
	}
	entry.write = {};
	entry.prev  = UINT32_MAX;
	entry.next  = UINT32_MAX;
	entry.alive = false;
	entry.large = false;
	m_guest_write_free_slots.push_back(slot);
	--m_guest_write_live;
	m_guest_write_count.store(m_guest_write_live, std::memory_order_release);
}

bool CommandScheduler::MayHavePendingGuestWrite(uint64_t address, uint64_t size) const noexcept {
	if (m_guest_write_count.load(std::memory_order_acquire) == 0u) {
		return false;
	}
	if (size == 0u) {
		return true;
	}
	const uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	if (end <= address) {
		return true;
	}
	const uint64_t first_page = address >> GuestWritePageShift;
	const uint64_t last_page  = (end - 1u) >> GuestWritePageShift;
	if (last_page - first_page >= MaxIndexedGuestWritePages) {
		return true;
	}
	if (m_large_guest_write_count.load(std::memory_order_acquire) != 0u) {
		return true;
	}
	for (auto page = first_page; page <= last_page; ++page) {
		const size_t bit = GuestWriteBloomBit(page);
		if ((m_guest_write_page_bloom[bit >> 6u].load(std::memory_order_acquire) &
		     (uint64_t {1} << (bit & 63u))) != 0u) {
			return true;
		}
	}
	return false;
}

uint32_t CommandScheduler::AllocateGuestWriteSlot(uint64_t address, uint64_t size,
                                                  std::optional<uint64_t> label, bool priority,
                                                  LabelProducer producer,
                                                  std::span<const uint32_t> words,
                                                  bool gpu_ordered, bool can_supersede) {
	Common::ScopedLock lock(m_guest_writes_mutex);
	const uint64_t     id  = ++m_next_guest_write;
	const uint64_t     end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	return InsertGuestWriteLocked(
	    {CurrentTick(), id, address, end, label, priority, producer, words, gpu_ordered, gpu_ordered,
	     false, false, can_supersede});
}

void CommandScheduler::InvalidateGpuOrderedLabels(uint64_t address, uint64_t size) {
	if (size == 0 || !HasGpuOrderedLabels() || !MayHavePendingGuestWrite(address, size)) {
		return;
	}
	const auto         end        = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	const auto         first_page = address >> GuestWritePageShift;
	const auto         last_page  = (end - 1) >> GuestWritePageShift;
	Common::ScopedLock lock(m_guest_writes_mutex);
	const auto         invalidate = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
		auto& entry = m_guest_write_slots[slot].write;
		if (entry.gpu_ordered && entry.begin < end && address < entry.end) {
			entry.gpu_ordered = false;
			entry.label.reset();
			m_gpu_ordered_labels.fetch_sub(1, std::memory_order_acq_rel);
		}
	};
	if (end > address && last_page - first_page < MaxIndexedGuestWritePages) {
		for (auto page = first_page; page <= last_page; ++page) {
			if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
				for (uint32_t i = 0, n = bucket->Size(); i < n; ++i) {
					invalidate(bucket->SlotAt(i));
				}
			}
		}
		for (const uint32_t slot: m_large_guest_writes) invalidate(slot);
	} else {
		for (uint32_t slot = m_guest_write_head; slot != UINT32_MAX; slot = m_guest_write_slots[slot].next) {
			invalidate(slot);
		}
	}
}

Common::UniqueFunction<void>
CommandScheduler::TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
                                      const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	EXIT_IF(!operation);
	std::vector<uint32_t> slots;
	slots.reserve(ranges.size());
	{
		Common::ScopedLock lock(m_guest_writes_mutex);
		const uint64_t     id   = ++m_next_guest_write;
		const uint64_t     tick = CurrentTick();
		for (const auto& [address, size]: ranges) {
			const uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
			slots.push_back(InsertGuestWriteLocked({tick, id, address, end, std::nullopt, true}));
		}
	}
	return [this, slots = std::move(slots), operation = std::move(operation)]() {
		operation();
		bool notify = false;
		{
			Common::ScopedLock lock(m_guest_writes_mutex);
			for (const uint32_t slot: slots) {
				EraseGuestWriteLocked(slot);
			}
			notify = m_guest_writes_waiters != 0;
		}
		if (notify) m_guest_writes_changed.notify_all();
	};
}

#if defined(ANYPS5_KYTY)
uint64_t CommandScheduler::NewestPendingGuestOperation(uint64_t address, uint64_t size,
                                                        uint64_t after) {
	if (!MayHavePendingGuestWrite(address, size)) return 0;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	if (end > address) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		if (last_page - first_page < MaxIndexedGuestWritePages) {
			uint64_t best = 0;
			const auto check = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
				const auto& w = m_guest_write_slots[slot].write;
				if (w.id > after && w.id > best && !w.cancelled && w.begin < end && address < w.end) {
					best = w.id;
				}
			};
			for (auto page = first_page; page <= last_page; ++page) {
				if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
					for (uint32_t i = bucket->Size(); i-- > 0;) {
						const uint32_t slot = bucket->SlotAt(i);
						check(slot);
						if (best != 0 && m_guest_write_slots[slot].write.id <= best) break;
					}
				}
			}
			for (auto it = m_large_guest_writes.rbegin(); it != m_large_guest_writes.rend(); ++it) {
				check(*it);
				if (best != 0 && m_guest_write_slots[*it].write.id <= best) break;
			}
			return best;
		}
	}
	for (uint32_t slot = m_guest_write_tail; slot != UINT32_MAX; slot = m_guest_write_slots[slot].prev) {
		const auto& w = m_guest_write_slots[slot].write;
		if (w.id <= after) break;
		if (!w.cancelled && w.begin < end && address < w.end) {
			return w.id;
		}
	}
	return 0;
}
#endif

uint64_t CommandScheduler::PendingGuestTick(uint64_t address, uint64_t size) {
	if (!MayHavePendingGuestWrite(address, size)) return 0;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	if (end > address) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		if (first_page == last_page && m_large_guest_writes.empty()) {
			const auto* bucket = m_guest_write_pages.Find(first_page);
			if (bucket == nullptr) return 0;
			for (uint32_t i = bucket->Size(); i-- > 0;) {
				const auto& w = m_guest_write_slots[bucket->SlotAt(i)].write;
				if (!w.cancelled && w.begin < end && address < w.end) return w.tick;
			}
			return 0;
		}
		if (last_page - first_page < MaxIndexedGuestWritePages) {
			uint64_t best_id   = 0;
			uint64_t best_tick = 0;
			const auto check_slot = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
				const auto& w = m_guest_write_slots[slot].write;
				if (w.id <= best_id) return false;
				if (!w.cancelled && w.begin < end && address < w.end) {
					best_id   = w.id;
					best_tick = w.tick;
					return false;
				}
				return true;
			};
			for (auto page = first_page; page <= last_page; ++page) {
				if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
					for (uint32_t i = bucket->Size(); i-- > 0;) {
						if (!check_slot(bucket->SlotAt(i))) break;
					}
				}
			}
			for (auto it = m_large_guest_writes.rbegin(); it != m_large_guest_writes.rend(); ++it) {
				if (!check_slot(*it)) break;
			}
			return best_tick;
		}
	}
	for (uint32_t slot = m_guest_write_tail; slot != UINT32_MAX; slot = m_guest_write_slots[slot].prev) {
		const auto& w = m_guest_write_slots[slot].write;
		if (!w.cancelled && w.begin < end && address < w.end) return w.tick;
	}
	return 0;
}

CommandScheduler::GuestWriteFence CommandScheduler::PendingGuestWrites(uint64_t address, uint64_t size) {
	GuestWriteFence fence;
	if (!MayHavePendingGuestWrite(address, size)) return fence;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	const auto         visit = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
		const auto& write = m_guest_write_slots[slot].write;
		if (write.cancelled || write.begin >= end || address >= write.end) return;
		fence.id   = std::max(fence.id, write.id);
		fence.tick = std::max(fence.tick, write.tick);
		if (!write.priority) fence.regular_tick = std::max(fence.regular_tick, write.tick);
	};
	if (end > address && ((end - 1) >> GuestWritePageShift) - (address >> GuestWritePageShift) < MaxIndexedGuestWritePages) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		for (auto page = first_page; page <= last_page; ++page) {
			if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
				for (uint32_t i = 0, n = bucket->Size(); i < n; ++i) {
					visit(bucket->SlotAt(i));
				}
			}
		}
		for (const uint32_t slot: m_large_guest_writes) visit(slot);
	} else {
		for (uint32_t slot = m_guest_write_head; slot != UINT32_MAX; slot = m_guest_write_slots[slot].next) {
			visit(slot);
		}
	}
	return fence;
}

CommandScheduler::GuestWriteFence CommandScheduler::PendingHostGuestWrites(uint64_t address, uint64_t size) {
	GuestWriteFence fence;
	if (!MayHavePendingGuestWrite(address, size)) return fence;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	const auto         visit = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
		const auto& write = m_guest_write_slots[slot].write;
		if (write.cancelled || write.gpu_only || write.begin >= end || address >= write.end) return;
		fence.id   = std::max(fence.id, write.id);
		fence.tick = std::max(fence.tick, write.tick);
		if (!write.priority) fence.regular_tick = std::max(fence.regular_tick, write.tick);
	};
	if (end > address && ((end - 1) >> GuestWritePageShift) - (address >> GuestWritePageShift) < MaxIndexedGuestWritePages) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		for (auto page = first_page; page <= last_page; ++page) {
			if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
				for (uint32_t i = 0, n = bucket->Size(); i < n; ++i) {
					visit(bucket->SlotAt(i));
				}
			}
		}
		for (const uint32_t slot: m_large_guest_writes) visit(slot);
	} else {
		for (uint32_t slot = m_guest_write_head; slot != UINT32_MAX; slot = m_guest_write_slots[slot].next) {
			visit(slot);
		}
	}
	return fence;
}

CommandScheduler::GuestWriteFence CommandScheduler::SupersedeHostWrites(uint64_t address, uint64_t size) {
	GuestWriteFence fence;
	if (size == 0 || !MayHavePendingGuestWrite(address, size)) return fence;
	const auto end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	bool       notify = false;
	{
		Common::ScopedLock lock(m_guest_writes_mutex);
		const auto         visit = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
			auto& write = m_guest_write_slots[slot].write;
			if (write.cancelled || write.gpu_only || write.begin >= end || address >= write.end) return;
			if (write.can_supersede && !write.active && address <= write.begin && write.end <= end) {
				write.cancelled = true;
				write.label.reset();
				write.words = {};
				notify      = notify || m_guest_writes_waiters != 0;
				return;
			}
			fence.id   = std::max(fence.id, write.id);
			fence.tick = std::max(fence.tick, write.tick);
			if (!write.priority) fence.regular_tick = std::max(fence.regular_tick, write.tick);
		};
		if (end > address && ((end - 1) >> GuestWritePageShift) - (address >> GuestWritePageShift) < MaxIndexedGuestWritePages) {
			const auto first_page = address >> GuestWritePageShift;
			const auto last_page  = (end - 1) >> GuestWritePageShift;
			for (auto page = first_page; page <= last_page; ++page) {
				if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
					for (uint32_t i = 0, n = bucket->Size(); i < n; ++i) {
						visit(bucket->SlotAt(i));
					}
				}
			}
			for (const uint32_t slot: m_large_guest_writes) visit(slot);
		} else {
			for (uint32_t slot = m_guest_write_head; slot != UINT32_MAX; slot = m_guest_write_slots[slot].next) {
				visit(slot);
			}
		}
	}
	if (notify) m_guest_writes_changed.notify_all();
	return fence;
}

void CommandScheduler::WaitGuestWriteFence(uint64_t address, uint64_t size, const GuestWriteFence& fence) {
	EXIT_IF(InDeferredOperation());
	if (fence.id == 0) return;
	if (fence.tick == CurrentTick()) Flush();
	if (fence.regular_tick != 0) {
		Wait(fence.regular_tick);
		PopPendingOperations(true);
	}
	WaitGuestWritesUpTo(address, size, fence.id);
}

void CommandScheduler::WaitGuestWrites(uint64_t address, uint64_t size) {
	WaitGuestWriteFence(address, size, PendingGuestWrites(address, size));
}

void CommandScheduler::WaitHostGuestWrites(uint64_t address, uint64_t size) {
	WaitGuestWriteFence(address, size, PendingHostGuestWrites(address, size));
}

void CommandScheduler::WaitGuestWritesUpTo(uint64_t address, uint64_t size, uint64_t id) {
	if (!MayHavePendingGuestWrite(address, size)) return;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::UniqueLock lock(m_guest_writes_mutex);
	auto               none_matching = [&]() KYTY_REQUIRES(m_guest_writes_mutex) {
		if (end > address &&
		    ((end - 1) >> GuestWritePageShift) - (address >> GuestWritePageShift) < MaxIndexedGuestWritePages) {
			const auto first_page = address >> GuestWritePageShift;
			const auto last_page  = (end - 1) >> GuestWritePageShift;
			for (auto page = first_page; page <= last_page; ++page) {
				if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
					for (uint32_t i = bucket->Size(); i-- > 0;) {
						const auto& w = m_guest_write_slots[bucket->SlotAt(i)].write;
						if (!w.cancelled && w.id <= id && w.begin < end && address < w.end) return false;
					}
				}
			}
			for (const uint32_t slot: m_large_guest_writes) {
				const auto& w = m_guest_write_slots[slot].write;
				if (!w.cancelled && w.id <= id && w.begin < end && address < w.end) return false;
			}
			return true;
		}
		for (uint32_t slot = m_guest_write_head; slot != UINT32_MAX; slot = m_guest_write_slots[slot].next) {
			const auto& w = m_guest_write_slots[slot].write;
			if (!w.cancelled && w.id <= id && w.begin < end && address < w.end) return false;
		}
		return true;
	};
	if (none_matching()) return;
	++m_guest_writes_waiters;
	m_guest_writes_changed.wait(lock.Native(), none_matching);
	--m_guest_writes_waiters;
}

bool CommandScheduler::HasPendingGuestOperations(uint64_t address, uint64_t size) {
	return PendingGuestTick(address, size) != 0;
}

bool CommandScheduler::HasHostPendingGuestOperations(uint64_t address, uint64_t size) {
	if (!MayHavePendingGuestWrite(address, size)) return false;
	const auto         end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	if (end > address &&
	    ((end - 1) >> GuestWritePageShift) - (address >> GuestWritePageShift) < MaxIndexedGuestWritePages) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		for (auto page = first_page; page <= last_page; ++page) {
			if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
				for (uint32_t i = bucket->Size(); i-- > 0;) {
					const auto& w = m_guest_write_slots[bucket->SlotAt(i)].write;
					if (!w.cancelled && !w.gpu_only && w.begin < end && address < w.end) return true;
				}
			}
		}
		for (auto it = m_large_guest_writes.rbegin(); it != m_large_guest_writes.rend(); ++it) {
			const auto& w = m_guest_write_slots[*it].write;
			if (!w.cancelled && !w.gpu_only && w.begin < end && address < w.end) return true;
		}
		return false;
	}
	for (uint32_t slot = m_guest_write_tail; slot != UINT32_MAX; slot = m_guest_write_slots[slot].prev) {
		const auto& w = m_guest_write_slots[slot].write;
		if (!w.cancelled && !w.gpu_only && w.begin < end && address < w.end) return true;
	}
	return false;
}

CommandScheduler::PendingWaitInfo CommandScheduler::FindPendingWaitLabel(uint64_t address,
                                                                         uint32_t size) {
	PendingWaitInfo info;
	if (!MayHavePendingGuestWrite(address, size)) return info;
	const auto         end = address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	const auto         decode = [&](const GuestWrite& w) -> std::optional<PendingLabel> {
		if (!w.priority || (!w.label && w.words.empty()) || w.begin > address || w.end < end) {
			return std::nullopt;
		}
		uint64_t    value = 0;
		const void* data  = w.label ? static_cast<const void*>(&*w.label) : w.words.data();
		std::memcpy(&value, static_cast<const uint8_t*>(data) + (address - w.begin), size);
		return PendingLabel {w.tick, value, w.producer, w.gpu_ordered};
	};
	if (end > address) {
		const auto first_page = address >> GuestWritePageShift;
		const auto last_page  = (end - 1) >> GuestWritePageShift;
		if (first_page == last_page && m_large_guest_writes.empty()) {
			const auto* bucket = m_guest_write_pages.Find(first_page);
			if (bucket == nullptr) return info;
			for (uint32_t i = bucket->Size(); i-- > 0;) {
				const auto& w = m_guest_write_slots[bucket->SlotAt(i)].write;
				if (w.cancelled || w.begin >= end || address >= w.end) continue;
				if (info.pending_tick == 0) {
					info.pending_tick = w.tick;
					if (!w.priority) return info;
					info.label = decode(w);
					if (m_non_priority_guest_writes == 0 || !info.label) return info;
				} else if (!w.priority) {
					info.label.reset();
					return info;
				}
			}
			return info;
		}
		if (last_page - first_page < MaxIndexedGuestWritePages) {
			uint64_t best_id          = 0;
			uint32_t best_slot        = UINT32_MAX;
			bool     non_priority_hit = false;
			const auto scan_slot = [&](uint32_t slot) KYTY_REQUIRES(m_guest_writes_mutex) {
				const auto& w = m_guest_write_slots[slot].write;
				if (w.cancelled || w.begin >= end || address >= w.end) return true;
				if (w.id > best_id) {
					best_id   = w.id;
					best_slot = slot;
				}
				if (!w.priority) {
					non_priority_hit = true;
					return false;
				}
				return m_non_priority_guest_writes != 0;
			};
			for (auto page = first_page; page <= last_page; ++page) {
				if (const auto* bucket = m_guest_write_pages.Find(page); bucket != nullptr) {
					for (uint32_t i = bucket->Size(); i-- > 0;) {
						if (!scan_slot(bucket->SlotAt(i))) break;
					}
				}
			}
			for (auto it = m_large_guest_writes.rbegin(); it != m_large_guest_writes.rend(); ++it) {
				if (!scan_slot(*it)) break;
			}
			if (best_slot != UINT32_MAX) {
				const auto& w     = m_guest_write_slots[best_slot].write;
				info.pending_tick = w.tick;
				if (!non_priority_hit) info.label = decode(w);
			}
			return info;
		}
	}
	for (uint32_t slot = m_guest_write_tail; slot != UINT32_MAX; slot = m_guest_write_slots[slot].prev) {
		const auto& w = m_guest_write_slots[slot].write;
		if (w.cancelled || w.begin >= end || address >= w.end) continue;
		if (info.pending_tick == 0) {
			info.pending_tick = w.tick;
			if (!w.priority) return info;
			info.label = decode(w);
			if (m_non_priority_guest_writes == 0 || !info.label) return info;
		} else if (!w.priority) {
			info.label.reset();
			return info;
		}
	}
	return info;
}

std::optional<CommandScheduler::PendingLabel> CommandScheduler::FindPendingLabel(uint64_t address,
                                                                                uint32_t size) {
	return FindPendingWaitLabel(address, size).label;
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(PendingOperation {std::move(operation)});
}

void CommandScheduler::QueueOperation(PendingOperation&& operation) {
	CheckActive();
	EXIT_IF(!operation.callback);
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		operation.tick = CurrentTick();
		m_pending_operations.push(std::move(operation));
		if (m_pending_operations.size() == 1) {
			m_pending_front_tick.store(m_pending_operations.front().tick,
			                           std::memory_order_release);
		}
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		RunPendingOperation(std::move(operation));
		return;
	}
	++m_priority_waiters;
	m_priority_done.wait(lock.Native(),
	                     [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
	--m_priority_waiters;
	lock.unlock();
	RunPendingOperation(std::move(operation));
}

uint64_t CommandScheduler::QueuePriorityOperation(Common::UniqueFunction<void>&& operation) {
	return QueuePriorityOperation(PendingOperation {std::move(operation)});
}

uint64_t CommandScheduler::QueuePriorityOperation(PendingOperation&& operation) {
	CheckActive();
	EXIT_IF(!operation.callback);
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		operation.tick = CurrentTick();
		m_priority_operations.push(std::move(operation));
		const auto seq = m_priority_enqueued.fetch_add(1, std::memory_order_release) + 1u;
		UpdateOldestPriorityTick();
		const bool notify = m_priority_sleeping;
		if (notify) {
			m_priority_sleeping = false;
		}
		lock.unlock();
		if (notify) {
			m_priority_notifies.fetch_add(1, std::memory_order_relaxed);
			m_operation_available.notify_one();
		}
		return seq;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		RunPendingOperation(std::move(operation));
		return 0;
	}
	++m_priority_waiters;
	m_priority_done.wait(lock.Native(),
	                     [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
	--m_priority_waiters;
	lock.unlock();
	RunPendingOperation(std::move(operation));
	return 0;
}

void CommandScheduler::UpdateOldestPriorityTick() noexcept {
	const uint64_t queued = m_priority_operations.empty() ? UINT64_MAX : m_priority_operations.front().tick;
	m_oldest_priority_tick.store(
	    m_priority_active_tick != 0 ? std::min(queued, m_priority_active_tick) : queued,
	    std::memory_order_release);
}

bool CommandScheduler::PriorityPendingThroughLocked(uint64_t tick) const noexcept {
	return (m_priority_active_tick != 0 && m_priority_active_tick <= tick) ||
	       (!m_priority_operations.empty() && m_priority_operations.front().tick <= tick);
}

bool CommandScheduler::HasPendingPriorityOperations() {
	return m_oldest_priority_tick.load(std::memory_order_acquire) != UINT64_MAX;
}

uint64_t CommandScheduler::OldestPriorityTick() {
	return m_oldest_priority_tick.load(std::memory_order_acquire);
}

bool CommandScheduler::PriorityOperationsPendingThrough(uint64_t tick) {
	return OldestPriorityTick() <= tick;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	Common::Thread::RaiseCurrentPriority();
	std::vector<PendingOperation> batch;
	batch.reserve(16);
	std::vector<uint8_t> cancelled;
	cancelled.reserve(16);
	while (!stop.stop_requested()) {
		uint64_t batch_tick = 0;
		batch.clear();
		{
			Common::UniqueLock lock(m_operation_mutex);
			m_priority_sleeping = true;
			m_operation_available.wait(lock.Native(), [this, &stop]() KYTY_REQUIRES(m_operation_mutex) {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			m_priority_sleeping = false;
			if (stop.stop_requested()) {
				return;
			}
			batch_tick = m_priority_operations.front().tick;
			while (!m_priority_operations.empty() && m_priority_operations.front().tick == batch_tick) {
				batch.push_back(std::move(m_priority_operations.front()));
				m_priority_operations.pop();
			}
			m_priority_active_tick = batch_tick;
			UpdateOldestPriorityTick();
		}
		for (;;) {
			if (!m_master.IsFree(batch_tick)) {
				m_master.Wait(batch_tick);
			}
			if (!stop.stop_requested()) {
				if (batch.size() == 1) {
					RunPendingOperation(std::move(batch[0]));
				} else if (!batch.empty()) {
					bool has_supersede = false;
					for (const auto& operation: batch) {
						if (operation.guest_write_slot != UINT32_MAX && operation.can_supersede) {
							has_supersede = true;
							break;
						}
					}
					cancelled.assign(batch.size(), 0);
					if (has_supersede) {
						Common::ScopedLock lock(m_guest_writes_mutex);
						for (size_t i = 0; i < batch.size(); ++i) {
							if (batch[i].guest_write_slot != UINT32_MAX && batch[i].can_supersede) {
								auto& write = m_guest_write_slots[batch[i].guest_write_slot].write;
								if (write.cancelled) {
									cancelled[i] = 1;
								} else {
									write.active = true;
								}
							}
						}
					}
					const bool prev_superseded = g_current_operation_superseded;
					for (size_t i = 0; i < batch.size(); ++i) {
						g_current_operation_superseded = cancelled[i] != 0;
						RunOperation(batch[i].callback);
						if (batch[i].guest_write_slot != UINT32_MAX) {
							bool notify = false;
							{
								Common::ScopedLock lock(m_guest_writes_mutex);
								EraseGuestWriteLocked(batch[i].guest_write_slot);
								notify = m_guest_writes_waiters != 0;
							}
							if (notify) m_guest_writes_changed.notify_all();
						}
					}
					g_current_operation_superseded = prev_superseded;
				}
			}
			batch.clear();
			const uint64_t finished_tick = batch_tick;
			bool           notify        = false;
			bool           has_next      = false;
			{
				Common::ScopedLock lock(m_operation_mutex);
				if (!stop.stop_requested() && !m_priority_operations.empty() &&
				    m_master.IsFree(m_priority_operations.front().tick)) {
					batch_tick = m_priority_operations.front().tick;
					while (!m_priority_operations.empty() &&
					       m_priority_operations.front().tick == batch_tick) {
						batch.push_back(std::move(m_priority_operations.front()));
						m_priority_operations.pop();
					}
					m_priority_active_tick = batch_tick;
					UpdateOldestPriorityTick();
					notify   = batch_tick > finished_tick && m_priority_waiters != 0;
					has_next = true;
				} else {
					m_priority_active_tick = 0;
					UpdateOldestPriorityTick();
					notify = m_priority_waiters != 0;
				}
			}
			if (notify) {
				m_priority_done.notify_all();
			}
			if (!has_next) {
				break;
			}
		}
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	if (!HasPendingPriorityOperations()) return;
	KYTY_FRAME_STAGE(WaitOps);
	Common::UniqueLock lock(m_operation_mutex);
	++m_priority_waiters;
	m_priority_done.wait(
	    lock.Native(), [this]() KYTY_REQUIRES(m_operation_mutex) { return m_priority_operations.empty() && m_priority_active_tick == 0; });
	--m_priority_waiters;
}

bool CommandScheduler::DrainPriorityOperationsUntil(std::chrono::steady_clock::time_point deadline) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	if (!HasPendingPriorityOperations()) return true;
	KYTY_FRAME_STAGE(WaitOps);
	Common::UniqueLock lock(m_operation_mutex);
	++m_priority_waiters;
	const bool done = m_priority_done.wait_until(
	    lock.Native(), deadline, [this]() KYTY_REQUIRES(m_operation_mutex) {
		    return m_priority_operations.empty() && m_priority_active_tick == 0;
	    });
	--m_priority_waiters;
	return done;
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	if (OldestPriorityTick() > tick) return;
#if defined(ANYPS5_KYTY)
	if (tick >= CurrentTick() && Active() && !m_command.IsInvalid() && GuestGpu::IsGpuThread() &&
	    HasPendingPriorityOperations()) {
		m_command.EndRendering();
		Flush();
	}
#endif
	KYTY_FRAME_STAGE(WaitOps);
	Common::UniqueLock lock(m_operation_mutex);
	if (!PriorityPendingThroughLocked(tick)) return;
	++m_priority_waiters;
	m_priority_done.wait(lock.Native(), [this, tick]() KYTY_REQUIRES(m_operation_mutex) {
		return !PriorityPendingThroughLocked(tick);
	});
	--m_priority_waiters;
}

void CommandScheduler::RunOperation(const Common::UniqueFunction<void>& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

void CommandScheduler::RunPendingOperation(PendingOperation&& operation) {
	bool cancelled = false;
	if (operation.guest_write_slot != UINT32_MAX && operation.can_supersede) {
		Common::ScopedLock lock(m_guest_writes_mutex);
		auto&              write = m_guest_write_slots[operation.guest_write_slot].write;
		cancelled                = write.cancelled;
		if (!cancelled) {
			write.active = true;
		}
	}
	const bool prev_superseded     = g_current_operation_superseded;
	g_current_operation_superseded = cancelled;
	RunOperation(operation.callback);
	g_current_operation_superseded = prev_superseded;
	if (operation.guest_write_slot != UINT32_MAX) {
		bool notify = false;
		{
			Common::ScopedLock lock(m_guest_writes_mutex);
			EraseGuestWriteLocked(operation.guest_write_slot);
			notify = m_guest_writes_waiters != 0;
		}
		if (notify) m_guest_writes_changed.notify_all();
	}
	operation.callback.Reset();
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	if (tick >= CurrentTick()) {
		return false;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	if (m_deferred) {
		m_command.m_open = true;
	} else {
		m_command.m_buffer = m_command_pool.Commit();
	}
	m_command.Begin();
	if (m_frame_timer != nullptr) [[unlikely]] m_frame_timer->OnBegin(m_command.Handle());
	GpuBreadcrumbs::MarkSubmission(m_graphics, m_command.Handle(), m_marker_slot, m_master.CurrentTick());
	m_dynamic_state.Invalidate();
	if (GpuBreadcrumbs::PerOperation()) GpuBreadcrumbs::AfterBegin(*this);
	return m_command;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit, std::source_location where) {
	EXIT_IF(m_command.IsInvalid());
	Common::FrameProfile::NoteSubmit();
	if (m_submit_hook != nullptr) {
		m_submit_hook(m_submit_hook_data, m_command, submit);
	}

	if (GpuBreadcrumbs::PerOperation()) GpuBreadcrumbs::BeforeSubmit(*this);
	if (m_tick_clock_batch != nullptr) {
		auto     batch        = std::move(m_tick_clock_batch);
		uint32_t anchor_query = 0;
		if (m_clock_pool != nullptr && AllocateClockQuery(*batch, anchor_query)) {
			batch->anchor_index = batch->count - 1u;
			m_command.EndRendering();
			const auto pool = m_clock_pool;
			m_command.Handle().Custom([pool, anchor_query](vk::CommandBuffer c) {
				c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, anchor_query);
			});
		}
	}
	if (m_frame_timer != nullptr) [[unlikely]] m_frame_timer->OnSubmit(m_command.Handle());
	m_command.End();
	const auto     tick = m_master.NextTick();
	m_master.NoteIssued(tick);
	if (m_deferred) {
		auto* recorded = m_stream.RecordSpecial<RecordedSubmit>(CommandStream::RecordKind::Submit);
		recorded->info = submit;
		recorded->tick = tick;
		recorded->host_copies = m_host_copies != nullptr ? m_host_copies->Flush() : 0;
		recorded->where       = where;
		m_stream.Publish();
		m_command.m_open = false;
		return tick;
	}

	QueueSubmit(m_command.m_buffer, submit, tick, where);
	m_command.m_buffer = nullptr;
	return tick;
}

void CommandScheduler::QueueSubmit(vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick,
                                   const std::source_location& where) {
	QueuedSubmit item {.buffer = buffer, .buffer_index = 0, .info = submit, .tick = tick, .where = where};
	QueueSubmitBatch(std::span<QueuedSubmit>(&item, 1u));
}

void CommandScheduler::QueueSubmitBatch(std::span<QueuedSubmit> batch) {
	EXIT_IF(batch.empty() || batch.size() > MaxSubmitBatch);
	KYTY_FRAME_STAGE(Submit);
	Common::FrameProfile::Count(Common::FrameProfile::Counter::Submits);
	auto& graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	std::array<vk::TimelineSemaphoreSubmitInfo, MaxSubmitBatch> timelines {};
	std::array<vk::SubmitInfo, MaxSubmitBatch>                  submit_infos {};
	SubmitInfo::TimelineWaitTracker                             waited_timelines {};
	uint32_t                                                    out_count               = 0;
	size_t                                                      prev_emitted_idx        = 0;
	uint32_t                                                    prev_master_signal_slot = 0;
	uint32_t                                                    total_command_buffers   = 0;
	uint32_t                                                    total_signal_only       = 0;
	uint32_t                                                    total_waits             = 0;
	bool                                                        any_ends_frame          = false;
	for (size_t i = 0; i < batch.size(); ++i) {
		auto& item = batch[i];
		EnterSubmit(SubmitStage::WaitGates, item.tick);
		item.info.PassWaitGates();
		item.info.PruneRedundantTimelineWaits(waited_timelines);
		any_ends_frame |= item.info.ends_frame;

		if (out_count > 0 && item.buffer == nullptr && item.info.num_wait_semaphores == 0 &&
		    item.info.num_signal_semaphores == 0) {
			batch[prev_emitted_idx].info.signal_ticks[prev_master_signal_slot] = item.tick;
			continue;
		}

		item.info.AddSignal(m_master.Handle(), item.tick);

		timelines[out_count].waitSemaphoreValueCount   = item.info.num_wait_semaphores;
		timelines[out_count].pWaitSemaphoreValues      = item.info.wait_ticks.data();
		timelines[out_count].signalSemaphoreValueCount = item.info.num_signal_semaphores;
		timelines[out_count].pSignalSemaphoreValues    = item.info.signal_ticks.data();

		submit_infos[out_count].pNext                = &timelines[out_count];
		submit_infos[out_count].waitSemaphoreCount   = item.info.num_wait_semaphores;
		submit_infos[out_count].pWaitSemaphores      = item.info.wait_semaphores.data();
		submit_infos[out_count].pWaitDstStageMask    = item.info.wait_stages.data();
		submit_infos[out_count].commandBufferCount   = item.buffer != nullptr ? 1u : 0u;
		submit_infos[out_count].pCommandBuffers      = item.buffer != nullptr ? &item.buffer : nullptr;
		submit_infos[out_count].signalSemaphoreCount = item.info.num_signal_semaphores;
		submit_infos[out_count].pSignalSemaphores    = item.info.signal_semaphores.data();

		total_command_buffers += submit_infos[out_count].commandBufferCount;
		total_waits += submit_infos[out_count].waitSemaphoreCount;
		if (submit_infos[out_count].commandBufferCount == 0 && submit_infos[out_count].waitSemaphoreCount == 0) {
			++total_signal_only;
		}
		prev_emitted_idx        = i;
		prev_master_signal_slot = item.info.num_signal_semaphores - 1u;
		++out_count;
	}

	const auto last_tick  = batch.back().tick;
	const bool stats      = SubmitStats::Enabled();
	const auto lock_start = stats ? Common::SteadyNs() : 0;
	uint64_t   call_start = 0;
	uint64_t   call_end   = 0;
	vk::Result result;
	EnterSubmit(SubmitStage::QueueLock, last_tick);
	{
		std::optional<Common::FrameProfile::Scope> lock_stage(std::in_place, Common::FrameProfile::Stage::QueueLock);
		Common::LockGuard lock(graphics.queue_mutex);
		lock_stage.reset();
		EnterSubmit(SubmitStage::Submit, last_tick);
		m_master.NoteSubmitting(last_tick);
		KYTY_FRAME_STAGE(VkSubmit);
		call_start = stats ? Common::SteadyNs() : 0;
		result     = graphics.queue.submit(out_count, submit_infos.data(), nullptr);
		call_end   = stats ? Common::SteadyNs() : 0;
	}
	EnterSubmit(SubmitStage::None, last_tick);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	if (result != vk::Result::eSuccess) {
		GpuBreadcrumbs::ReportDeviceLost(graphics, result, "vkQueueSubmit", m_snapshot_name.c_str(), last_tick);
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), last_tick);
	}
	for (const auto& item: batch) {
		m_master.NoteSubmitted(item.tick, std::span(item.info.wait_semaphores.data(), item.info.num_wait_semaphores),
		                       std::span(item.info.wait_ticks.data(), item.info.num_wait_semaphores));
	}
	m_submitted_tick.store(last_tick, std::memory_order_release);
#if defined(ANYPS5_KYTY)
	if (m_flips_pending.load(std::memory_order_acquire)) {
		{
			Common::ScopedLock lock(m_flip_mutex);
		}
		m_flip_changed.notify_all();
	}
#endif
	if (stats) {
		SubmitStats::Record({.queue           = SubmitStats::Queue::Graphics,
		                     .batches         = out_count,
		                     .command_buffers = total_command_buffers,
		                     .signal_only     = total_signal_only,
		                     .waits           = total_waits,
		                     .lock_ns         = call_start - lock_start,
		                     .call_ns         = call_end - call_start,
		                     .tick            = last_tick,
		                     .where           = batch.back().where}, any_ends_frame);
	}
}

void CommandScheduler::RecordingThread() {
	KYTY_PROFILER_THREAD("Thread_GpuRecord");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Recording);
	vk::CommandBuffer          buffer       = nullptr;
	size_t                     buffer_index = 0;
	std::vector<QueuedSubmit>  pending;
	pending.reserve(MaxSubmitBatch);
	const auto acquire = [this, &buffer, &buffer_index] {
		if (buffer == nullptr) {
			std::tie(buffer, buffer_index) = m_command_pool.CommitDeferred();
			vk::CommandBufferBeginInfo begin_info {};
			begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
			EXIT_NOT_IMPLEMENTED(buffer.begin(&begin_info) != vk::Result::eSuccess);
		}
		return buffer;
	};
	const auto flush_pending = [this, &pending] {
		if (pending.empty()) {
			return;
		}
		const auto last_tick = pending.back().tick;
		EnterRecord(RecordStage::Submitting, last_tick);
		QueueSubmitBatch(pending);
		for (const auto& item: pending) {
			if (item.buffer != nullptr) {
				m_command_pool.Retire(item.buffer_index, item.tick);
			}
		}
		pending.clear();
		EnterRecord(RecordStage::Replaying, last_tick + 1);
	};
	for (;;) {
		std::unique_ptr<CommandStream::Chunk> chunk;
		if (!pending.empty()) {
			chunk = m_chunk_queue.TryPop();
			if (chunk == nullptr) {
				flush_pending();
				continue;
			}
		} else {
			EnterRecord(RecordStage::Commands, m_submitted_tick.load(std::memory_order_relaxed));
			{
				KYTY_FRAME_STAGE(Idle);
				chunk = m_chunk_queue.Pop();
			}
			if (chunk == nullptr) {
				break;
			}
		}
		const auto active_tick = pending.empty() ? m_submitted_tick.load(std::memory_order_relaxed) : pending.back().tick;
		EnterRecord(RecordStage::Replaying, active_tick + 1);
		KYTY_FRAME_STAGE(Replay);
		CommandStream::Replay(*chunk, acquire, [&](const CommandStream::Entry& entry) {
			if (entry.kind == CommandStream::RecordKind::TrimPool) {
				m_command_pool.TrimCompleted();
				return;
			}
			EXIT_IF(entry.kind != CommandStream::RecordKind::Submit);
			const auto& recorded = *static_cast<const RecordedSubmit*>(entry.Payload());
			if (buffer != nullptr) {
				EXIT_NOT_IMPLEMENTED(buffer.end() != vk::Result::eSuccess);
			}
			if (m_host_copies != nullptr) {
				if (!pending.empty() && m_host_copies->Completed() < recorded.host_copies) {
					flush_pending();
				}
				EnterRecord(RecordStage::HostCopies, recorded.tick);
				m_host_copies->WaitFor(recorded.host_copies);
			}
			if (!pending.empty() && recorded.info.HasWaitGates()) {
				flush_pending();
			}
			pending.push_back({.buffer       = buffer,
			                   .buffer_index = buffer_index,
			                   .info         = recorded.info,
			                   .tick         = recorded.tick,
			                   .where        = recorded.where});
			buffer = nullptr;
			if (recorded.info.ends_frame || pending.size() >= MaxSubmitBatch) {
				flush_pending();
			}
		});
		m_chunk_queue.Recycle(std::move(chunk));
	}
	flush_pending();
	EXIT_IF(buffer != nullptr);
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

}
