#include "graphics/host_gpu/renderer/frameGpuTimer.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

std::atomic<FrameGpuTimer*> g_active {nullptr};

struct TopKey {
	uint64_t shader = 0;
	uint8_t  op     = 0;

	bool operator==(const TopKey&) const = default;
};

struct TopKeyHash {
	size_t operator()(const TopKey& key) const noexcept {
		uint64_t x = key.shader ^ (static_cast<uint64_t>(key.op) * 0x9e3779b97f4a7c15ull);
		x ^= x >> 33u;
		x *= 0xff51afd7ed558ccdull;
		x ^= x >> 33u;
		return static_cast<size_t>(x);
	}
};

void SetGpuOps(bool on) {
	Common::FrameProfile::Detail::g_gpu_ops.store(on, std::memory_order_release);
}

}

std::unique_ptr<FrameGpuTimer> FrameGpuTimer::Create(GraphicContext& graphics, MasterSemaphore& master) {
	if (!graphics.occlusion_queries_enabled) {
		std::fprintf(stderr, "[kyty-frame-profile] GPU time off: the device has no host query reset\n");
		return nullptr;
	}
	uint32_t count = 0;
	graphics.physical_device.getQueueFamilyProperties(&count, nullptr);
	std::vector<vk::QueueFamilyProperties> families(count);
	graphics.physical_device.getQueueFamilyProperties(&count, families.data());
	const uint32_t bits = graphics.queue_family < count ? families[graphics.queue_family].timestampValidBits : 0;
	if (bits == 0) {
		std::fprintf(stderr, "[kyty-frame-profile] GPU time off: the graphics queue has no timestamps\n");
		return nullptr;
	}
	const uint64_t mask      = bits >= 64 ? UINT64_MAX : (uint64_t {1} << bits) - 1;
	const double   period_ms = static_cast<double>(graphics.physical_device_properties.limits.timestampPeriod) / 1e6;
	auto           timer     = std::unique_ptr<FrameGpuTimer>(new FrameGpuTimer(graphics.device, master, mask, period_ms));
	g_active.store(timer.get(), std::memory_order_release);
	return timer;
}

void FrameGpuTimer::StampActive(const CommandRecorder& command, GpuOp op) {
	auto* timer = g_active.load(std::memory_order_acquire);
	if (timer != nullptr) timer->Stamp(command, op);
}

FrameGpuTimer::FrameGpuTimer(vk::Device device, MasterSemaphore& master, uint64_t mask, double period_ms)
    : m_device(device), m_master(master), m_mask(mask), m_period_ms(period_ms) {}

FrameGpuTimer::~FrameGpuTimer() {
	FrameGpuTimer* self = this;
	g_active.compare_exchange_strong(self, nullptr, std::memory_order_acq_rel);
	SetGpuOps(false);
	for (const auto pool: m_pools) m_device.destroyQueryPool(pool, nullptr);
}

void FrameGpuTimer::Stop() {
	m_stopped.store(true, std::memory_order_release);
	m_detail_next = false;
	SetGpuOps(false);
}

bool FrameGpuTimer::Write(const CommandRecorder& command, GpuOp op, uint64_t shader) {
	static_assert(std::has_single_bit(BlockQueries) && std::has_single_bit(BlocksPerPool));
	constexpr uint32_t BlockQueriesShift  = std::countr_zero(BlockQueries);
	constexpr uint32_t BlockQueriesMask   = BlockQueries - 1u;
	constexpr uint32_t BlocksPerPoolShift = std::countr_zero(BlocksPerPool);
	constexpr uint32_t BlocksPerPoolMask  = BlocksPerPool - 1u;
	auto& record = m_records[static_cast<uint32_t>(m_active)];
	if (record.full) {
		record.lost++;
		return false;
	}
	if (record.count == (record.blocks.size() << BlockQueriesShift)) {
		std::scoped_lock lock(m_mutex);
		if (m_free_blocks.empty() && m_pools.size() < MaxPools) {
			vk::QueryPoolCreateInfo info {.queryType = vk::QueryType::eTimestamp, .queryCount = PoolQueries};
			vk::QueryPool           pool = nullptr;
			if (m_device.createQueryPool(&info, nullptr, &pool) == vk::Result::eSuccess) {
				m_device.resetQueryPool(pool, 0, PoolQueries);
				const auto index = static_cast<uint32_t>(m_pools.size());
				m_pools.push_back(pool);
				for (uint32_t block = BlocksPerPool; block-- > 0;) m_free_blocks.push_back((index << BlocksPerPoolShift) + block);
			}
		}
		if (m_free_blocks.empty()) {
			record.full = true;
			record.lost++;
			return false;
		}
		const auto block = m_free_blocks.back();
		m_free_blocks.pop_back();
		record.blocks.push_back(block);
	}
	const auto block = record.blocks[record.count >> BlockQueriesShift];
	const auto pool  = m_pools[block >> BlocksPerPoolShift];
	const auto query = ((block & BlocksPerPoolMask) << BlockQueriesShift) + (record.count & BlockQueriesMask);
	record.metas.push_back({shader, static_cast<uint32_t>(record.notes.size()), op});
	record.last_tick = m_master.CurrentTick();
	record.count++;
	command.Custom([pool, query](vk::CommandBuffer buffer) {
		buffer.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, query);
	});
	return true;
}

void FrameGpuTimer::Stamp(const CommandRecorder& command, GpuOp op) {
	const auto* identity = m_identity.load(std::memory_order_relaxed);
	if (identity == nullptr || command.Identity() != identity) return;
	if (m_active < 0 || !m_open) return;
	auto& record = m_records[static_cast<uint32_t>(m_active)];
	if (!record.detailed) return;
	if (op == GpuOp::Dispatch || op == GpuOp::Draw || op == GpuOp::Copy) {
		record.notes.push_back({Common::FrameProfile::CurrentShader(), op});
		return;
	}
	(void)Write(command, op, Common::FrameProfile::CurrentShader());
}

void FrameGpuTimer::OnBegin(const CommandRecorder& command) {
	if (m_stopped.load(std::memory_order_relaxed)) return;
	if (m_active < 0) {
		for (uint32_t slot = 0; slot < Records; ++slot) {
			auto& record = m_records[slot];
			if (record.state.load(std::memory_order_acquire) != Free) continue;
			record.blocks.clear();
			record.metas.clear();
			record.notes.clear();
			record.last_tick = 0;
			record.count    = 0;
			record.lost     = 0;
			record.full     = false;
			record.detailed = m_detail_next;
			record.abandon.store(false, std::memory_order_relaxed);
			record.state.store(Recording, std::memory_order_relaxed);
			m_active      = static_cast<int32_t>(slot);
			m_detail_next = false;
			if (record.detailed) SetGpuOps(true);
			break;
		}
	}
	if (m_active < 0) return;
	m_identity.store(command.Identity(), std::memory_order_relaxed);
	m_open = Write(command, GpuOp::Begin, 0);
}

void FrameGpuTimer::OnSubmit(const CommandRecorder& command) {
	if (m_active < 0) return;
	if (m_open) {
		(void)Write(command, GpuOp::End, 0);
		m_open = false;
	}
	if (m_closing) Close();
}

void FrameGpuTimer::Close() {
	auto& record = m_records[static_cast<uint32_t>(m_active)];
	SetGpuOps(false);
	m_identity.store(nullptr, std::memory_order_relaxed);
	record.state.store(Closed, std::memory_order_seq_cst);
	if (record.abandon.load(std::memory_order_seq_cst)) {
		uint32_t expected = Closed;
		record.state.compare_exchange_strong(expected, Abandoned, std::memory_order_seq_cst);
	}
	m_active  = -1;
	m_closing = false;
	m_open    = false;
}

int32_t FrameGpuTimer::OnFlip(uint64_t ending_frame, uint32_t every) {
	int32_t slot = -1;
	if (m_active >= 0 && !m_closing) {
		slot      = m_active;
		m_closing = true;
		if (!m_open) Close();
	}
	m_detail_next = !m_stopped.load(std::memory_order_relaxed) && every != 0 && (ending_frame + 1) % every == 0;
	return slot;
}

void FrameGpuTimer::Abandon(int32_t slot) {
	if (slot < 0 || static_cast<uint32_t>(slot) >= Records) return;
	auto& record = m_records[static_cast<uint32_t>(slot)];
	record.abandon.store(true, std::memory_order_seq_cst);
	uint32_t expected = Closed;
	record.state.compare_exchange_strong(expected, Abandoned, std::memory_order_seq_cst);
}

bool FrameGpuTimer::HasCompleted(const Record& record) {
	if (m_master.IsFree(record.last_tick)) return true;
	m_master.Refresh();
	return m_master.IsFree(record.last_tick);
}

bool FrameGpuTimer::Fetch(Record& record) {
	static_assert(std::has_single_bit(BlockQueries) && std::has_single_bit(BlocksPerPool));
	constexpr uint32_t BlockQueriesShift  = std::countr_zero(BlockQueries);
	constexpr uint32_t BlocksPerPoolShift = std::countr_zero(BlocksPerPool);
	constexpr uint32_t BlocksPerPoolMask  = BlocksPerPool - 1u;
	m_results.assign(size_t {record.count} * 2u, 0);
	std::scoped_lock lock(m_mutex);
	for (uint32_t index = 0; index < record.blocks.size(); ++index) {
		const auto first = index << BlockQueriesShift;
		if (first >= record.count) break;
		const auto count  = std::min(BlockQueries, record.count - first);
		const auto block  = record.blocks[index];
		auto*      out    = m_results.data() + size_t {first} * 2u;
		const auto result = m_device.getQueryPoolResults(
		    m_pools[block >> BlocksPerPoolShift], (block & BlocksPerPoolMask) << BlockQueriesShift, count, sizeof(uint64_t) * 2u * count, out,
		    sizeof(uint64_t) * 2u, vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
		if (result != vk::Result::eSuccess && result != vk::Result::eNotReady) return false;
		for (uint32_t query = 0; query < count; ++query) {
			if (out[query * 2u + 1u] == 0) return false;
		}
	}
	return true;
}

void FrameGpuTimer::Release(Record& record) {
	static_assert(std::has_single_bit(BlockQueries) && std::has_single_bit(BlocksPerPool));
	constexpr uint32_t BlockQueriesShift  = std::countr_zero(BlockQueries);
	constexpr uint32_t BlocksPerPoolShift = std::countr_zero(BlocksPerPool);
	constexpr uint32_t BlocksPerPoolMask  = BlocksPerPool - 1u;
	{
		std::scoped_lock lock(m_mutex);
		for (const auto block: record.blocks) {
			m_device.resetQueryPool(m_pools[block >> BlocksPerPoolShift], (block & BlocksPerPoolMask) << BlockQueriesShift, BlockQueries);
			m_free_blocks.push_back(block);
		}
	}
	record.blocks.clear();
	record.state.store(Free, std::memory_order_release);
}

void FrameGpuTimer::Collect() {
	for (auto& record: m_records) {
		if (record.state.load(std::memory_order_acquire) != Abandoned) continue;
		if (HasCompleted(record)) Release(record);
	}
}

FrameGpuTimer::Result FrameGpuTimer::Read(int32_t slot, Common::FrameProfile::GpuFrame& frame) {
	if (slot < 0 || static_cast<uint32_t>(slot) >= Records) return Result::Lost;
	auto&      record = m_records[static_cast<uint32_t>(slot)];
	const auto state  = record.state.load(std::memory_order_acquire);
	if (state == Recording) return Result::Pending;
	if (state != Closed) return Result::Lost;
	if (record.count == 0) {
		Release(record);
		return Result::Lost;
	}
	if (!HasCompleted(record) || !Fetch(record)) return Result::Pending;
	std::array<double, Common::FrameProfile::GpuOpCount>                 by {};
	std::vector<std::pair<uint64_t, uint64_t>>                           intervals;
	intervals.reserve(record.count / 2u + 1u);
	const bool                                                           detailed = record.detailed;
	std::unordered_map<TopKey, std::pair<double, uint32_t>, TopKeyHash>  tops;
	if (detailed) {
		tops.reserve(256u);
	}
	uint64_t begin = 0;
	uint64_t prev  = 0;
	uint32_t noted = 0;
	bool     open  = false;
	const auto charge = [&](GpuOp op, uint64_t shader, double ticks, uint32_t count) {
		by[static_cast<size_t>(op)] += ticks;
		if (detailed) {
			auto& top = tops[TopKey {shader, static_cast<uint8_t>(op)}];
			top.first += ticks;
			top.second += count;
		}
	};
	for (uint32_t index = 0; index < record.count; ++index) {
		const auto  stamp = m_results[size_t {index} * 2u] & m_mask;
		const auto& meta  = record.metas[index];
		if (meta.op == GpuOp::Begin) {
			if (open) intervals.emplace_back(begin, prev);
			open  = true;
			begin = stamp;
			prev  = stamp;
			noted = meta.notes;
			frame.buffers++;
			continue;
		}
		if (!open || stamp < prev) continue;
		const auto delta = static_cast<double>(stamp - prev);
		prev             = stamp;
		const auto notes = meta.notes > noted ? meta.notes - noted : 0u;
		if (notes == 0) {
			charge(meta.op == GpuOp::End ? GpuOp::Other : meta.op, meta.op == GpuOp::End ? 0 : meta.shader, delta, 1);
		} else {
			const auto share = delta / static_cast<double>(notes);
			for (auto note = noted; note < meta.notes; ++note) {
				charge(record.notes[note].op, record.notes[note].shader, share, 1);
			}
		}
		noted = meta.notes;
		if (meta.op == GpuOp::End) {
			intervals.emplace_back(begin, stamp);
			open = false;
		}
	}
	if (open) intervals.emplace_back(begin, prev);
	std::ranges::sort(intervals);
	uint64_t busy = 0;
	uint64_t end  = 0;
	for (const auto& [from, to]: intervals) {
		if (from >= end) {
			busy += to - from;
			end = to;
		} else if (to > end) {
			busy += to - end;
			end = to;
		}
	}
	frame.busy_ms  = static_cast<double>(busy) * m_period_ms;
	frame.span_ms  = intervals.empty() ? 0.0 : static_cast<double>(end - intervals.front().first) * m_period_ms;
	frame.stamps   = record.count;
	frame.lost     = record.lost;
	frame.detailed = record.detailed;
	for (size_t op = 0; op < by.size(); ++op) frame.by[op] = by[op] * m_period_ms;
	if (detailed) {
		std::vector<std::pair<TopKey, std::pair<double, uint32_t>>> list(tops.begin(), tops.end());
		frame.top_count = static_cast<uint32_t>(std::min(list.size(), Common::FrameProfile::GpuFrame::TopCount));
		std::partial_sort(list.begin(), list.begin() + frame.top_count, list.end(),
		                  [](const auto& a, const auto& b) {
			                  return a.second.first > b.second.first ||
			                         (a.second.first == b.second.first &&
			                          std::tie(a.first.op, a.first.shader) < std::tie(b.first.op, b.first.shader));
		                  });
		for (uint32_t index = 0; index < frame.top_count; ++index) {
			const auto& [key, value] = list[index];
			frame.top[index]         = {key.shader, value.first * m_period_ms, value.second, static_cast<GpuOp>(key.op)};
		}
	}
	Release(record);
	return Result::Ready;
}

}
