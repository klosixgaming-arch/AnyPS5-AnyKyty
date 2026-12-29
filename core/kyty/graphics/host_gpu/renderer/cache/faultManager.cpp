#include "graphics/host_gpu/renderer/cache/faultManager.h"

#include "common/assert.h"
#include "common/frameProfile.h"
#include "common/emulatorConfig.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <cstring>
#include <limits>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr size_t MaxPageFaults = 16384;
constexpr size_t MaxPageWrites = 16384;
constexpr size_t MaxPageUses = 65536;

struct HackMarkNotice {
	const char* hack;
	const char* site;
	const char* what;
};
constexpr std::array<HackMarkNotice, static_cast<size_t>(HackMark::Count)> HackMarkNotices {{
    {"compute loop left by the loop guard", "ShaderRecompiler::GuardComputeLoops",
     "guest lanes left a loop after 1048576 complete iterations while it would have gone on"},
}};

}

FaultManager::Reader::Reader(GraphicContext& graphics, CommandScheduler& scheduler,
                             size_t capacity)
    : download(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
               MaxPendingFaults * capacity * sizeof(uint64_t)),
      area_size(capacity * sizeof(uint64_t)) {}

FaultManager::FaultManager(GraphicContext& graphics, CommandScheduler& scheduler,
                           BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_buffer_cache(buffer_cache),
      m_fault_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                     BufferCache::FAULT_BUFFER_SIZE),
      m_faults(graphics, scheduler, MaxPageFaults), m_writes(graphics, scheduler, MaxPageWrites),
      m_uses(graphics, scheduler, MaxPageUses),
      m_marks_download(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                       BufferCache::HACK_MARKS_SIZE) {
	SetVulkanObjectNameF(m_graphics.device, m_fault_buffer.Handle(), "Fault Buffer");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
	                                                &m_fault_process_desc_layout),
	    "create fault-buffer descriptor layout");

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts    = &m_fault_process_desc_layout;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                           &m_fault_process_pipeline_layout),
	    "create fault-buffer pipeline layout");

	m_fault_process_pipeline =
	    CreateComputePipeline(m_graphics.device, FAULT_BUFFER_PROCESS_SPV,
		                      m_fault_process_pipeline_layout, "create fault-buffer pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_fault_process_pipeline, "Fault Buffer Parser");
}

FaultManager::~FaultManager() {
	MemoryTelemetry::Destroy(m_graphics.device, m_fault_process_pipeline);
	m_graphics.device.destroyPipelineLayout(m_fault_process_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_fault_process_desc_layout, nullptr);
}

void FaultManager::PrepareFaultBuffer() {
	if (!m_cleared) {
		m_fault_buffer.Fill(0, BufferCache::RT_STATS_OFFSET, 0);
		m_fault_buffer.Fill(BufferCache::RT_STATS_OFFSET, sizeof(uint32_t), Config::RayTracingStatsEnabled() ? 1u : 0u);
		m_cleared = true;
	}
}

void FaultManager::ProcessFaultBuffer() {
	Process(m_faults, BufferCache::FAULT_BITMAP_OFFSET, [this](std::span<const uint64_t> blocks) {
		RangeSet fault_ranges;
		for (const auto block: blocks) {
			m_buffer_cache.GetGuestMirror()->NoteUnboundRead();
			for (uint64_t offset = 0; offset < BufferCache::MIRROR_BLOCK_SIZE; offset += BufferCache::CACHING_PAGESIZE) {
				const auto page = block + offset;
				if (m_scheduler.Context().IsMapped(page, BufferCache::CACHING_PAGESIZE)) {
					fault_ranges.Add(page, BufferCache::CACHING_PAGESIZE);
				}
			}
		}
		fault_ranges.ForEach([this](uint64_t start, uint64_t end) {
			EXIT_IF(end - start > std::numeric_limits<uint32_t>::max());
			if (m_scheduler.Context().IsMapped(start, end - start)) {
				m_buffer_cache.CacheFaultedMemory(start, end - start);
			}
		});
	});
}

bool FaultManager::ProcessHackMarks() {
	if ((HackMarkNotices.empty() && !Config::RayTracingStatsEnabled()) || m_marks_tick != 0 || ++m_marks_countdown < HackMarksPeriod) {
		return false;
	}
	m_marks_countdown     = 0;
	constexpr auto offset = BufferCache::HACK_MARKS_OFFSET;
	constexpr auto size   = BufferCache::HACK_MARKS_SIZE;

	constexpr auto shader_stages =
	    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader;
	std::array<vk::BufferMemoryBarrier2, 2> barriers {};
	barriers[0].srcStageMask  = shader_stages;
	barriers[0].srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	barriers[0].dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	barriers[0].dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite;
	barriers[0].buffer        = m_fault_buffer.Handle();
	barriers[0].offset        = offset;
	barriers[0].size          = size;
	vk::DependencyInfo dependency {};
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = barriers.data();

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	command.pipelineBarrier2(dependency);
	const vk::BufferCopy region {offset, 0, size};
	command.copyBuffer(m_fault_buffer.Handle(), m_marks_download.Handle(), 1, &region);
	barriers[0].srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	barriers[0].srcAccessMask = vk::AccessFlagBits2::eNone;
	barriers[0].dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
	command.pipelineBarrier2(dependency);
	command.fillBuffer(m_fault_buffer.Handle(), offset, size, 0);
	barriers[0].srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
	barriers[0].dstStageMask  = shader_stages;
	barriers[0].dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	barriers[1]               = barriers[0];
	barriers[1].dstStageMask  = vk::PipelineStageFlagBits2::eHost;
	barriers[1].dstAccessMask = vk::AccessFlagBits2::eHostRead;
	barriers[1].buffer        = m_marks_download.Handle();
	barriers[1].offset        = 0;
	dependency.bufferMemoryBarrierCount = 2;
	command.pipelineBarrier2(dependency);

	m_scheduler.DeferHostOperation([this] {
		m_marks_download.Invalidate(0, BufferCache::HACK_MARKS_SIZE);
		const auto* words = std::bit_cast<const uint32_t*>(m_marks_download.Mapped().data());
		Common::HackNotice::ScopedShader no_shader(0);
		for (uint32_t entry = 0; entry < BufferCache::HACK_MARK_ENTRIES; entry++) {
			const auto* mark = words + uint64_t {entry} * BufferCache::HACK_MARK_DWORDS;
			const bool alone = (mark[0] ^ mark[2]) == ~0u && (mark[1] ^ mark[3]) == ~0u;
			const auto hash  = alone ? (uint64_t {mark[1]} << 32u) | mark[0] : 0;
			if (const auto rays = mark[BufferCache::HACK_MARK_GUEST_RAYS]; rays != 0) {
				RayTracing::NoteGuestRays(hash, rays);
			}
			const auto returned   = mark[BufferCache::HACK_MARK_ORACLE_RETURNED];
			const auto served     = mark[BufferCache::HACK_MARK_ORACLE_RAYS];
			const auto candidates = mark[BufferCache::HACK_MARK_ORACLE_CANDIDATES];
			const auto rounds     = mark[BufferCache::HACK_MARK_ORACLE_ROUNDS];
			const auto waves      = mark[BufferCache::HACK_MARK_ORACLE_WAVES];
			if (returned + served + candidates + rounds + waves != 0) {
				RayTracing::NoteOracle(hash, {returned, served, candidates, rounds, waves});
			}
			for (size_t kind = 0; kind < HackMarkNotices.size(); kind++) {
				const auto count = mark[BufferCache::HACK_MARK_COUNTS + kind];
				if (count == 0) {
					continue;
				}
				const auto& notice = HackMarkNotices[kind];
				Common::HackNotice::Report(notice.hack, notice.site, hash, 0,
				                           fmt::format("{} {}{}", count, notice.what,
				                                       alone ? "" : " (several shaders in the entry)"));
			}
		}
		m_marks_tick = 0;
	});
	m_marks_tick = m_scheduler.CurrentTick();
	return true;
}

void FaultManager::ProcessWriteBuffer(PagesHandler&& handler) {
	Process(m_writes, BufferCache::WRITE_BITMAP_OFFSET, std::move(handler));
}

bool FaultManager::ProcessUseBuffer(PagesHandler&& handler, bool before_eviction) {
	if (before_eviction) {
		if (!m_cleared) return true;
		if (!m_scheduler.Active() || !m_scheduler.Recording() || CommandScheduler::InDeferredOperation() ||
		    std::ranges::any_of(m_uses.ticks, [](uint64_t tick) { return tick != 0; })) return false;
	}
	return Process(m_uses, BufferCache::USE_BITMAP_OFFSET, std::move(handler), before_eviction);
}

bool FaultManager::Process(Reader& reader, uint64_t bitmap_offset, PagesHandler&& handler, bool before_eviction) {
	if (const auto wait_tick = reader.ticks[reader.current]; wait_tick != 0) {
		KYTY_FRAME_STAGE(Fault);
		m_scheduler.Wait(wait_tick);
		m_scheduler.PopPendingOperations(true);
	}

	const auto area_size = reader.area_size;
	const auto offset    = reader.current * area_size;
	auto*      mapped    = reader.download.Mapped().data() + offset;
	std::memset(mapped, 0, sizeof(uint64_t));
	reader.download.Flush(offset, sizeof(uint64_t));

	const bool page_writes = bitmap_offset == BufferCache::WRITE_BITMAP_OFFSET;
	const auto bitmap_size = page_writes ? BufferCache::CACHING_NUMPAGES / 8 : BufferCache::MIRROR_BITMAP_SIZE;
	constexpr auto shader_stages =
	    vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader;
	vk::BufferMemoryBarrier2 pre_barrier {};
	pre_barrier.srcStageMask  = shader_stages;
	pre_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	pre_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.buffer        = m_fault_buffer.Handle();
	pre_barrier.offset        = bitmap_offset;
	pre_barrier.size          = bitmap_size;
	auto post_barrier          = pre_barrier;
	post_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	post_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	post_barrier.dstStageMask  = shader_stages;
	post_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;

	const vk::DescriptorBufferInfo infos[] {
	    {m_fault_buffer.Handle(), bitmap_offset, bitmap_size},
	    {reader.download.Handle(), offset, area_size},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &pre_barrier;
	command.pipelineBarrier2(dependency);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_fault_process_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
	                             m_fault_process_pipeline_layout, 0, writes);
	const auto num_threads    = bitmap_size / 16;
	const auto num_workgroups = (num_threads + 63) / 64;
	command.dispatch(static_cast<uint32_t>(num_workgroups), 1, 1);
	const std::array barriers {
	    post_barrier,
	    vk::BufferMemoryBarrier2 {
	        .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	        .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
	        .dstAccessMask = vk::AccessFlagBits2::eHostRead,
	        .buffer        = reader.download.Handle(),
	        .offset        = offset,
	        .size          = area_size,
	    },
	};
	dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
	dependency.pBufferMemoryBarriers    = barriers.data();
	command.pipelineBarrier2(dependency);

	const auto area = reader.current;
	auto scan = [&reader, mapped, offset, area, area_size, page_writes, handler = std::move(handler)] {
		reader.download.Invalidate(offset, area_size);
		const auto* entries = std::bit_cast<const uint64_t*>(mapped);
		const auto capacity = area_size / sizeof(uint64_t) - 1;
		const auto reported = static_cast<uint32_t>(entries[0]);
		const auto count    = std::min<uint64_t>(reported, capacity);
		std::vector<uint64_t> pages;
		pages.reserve(count);
		for (uint64_t index = 1; index <= count; ++index) {
			const auto shift = page_writes ? BufferCache::CACHING_PAGEBITS : BufferCache::MIRROR_BLOCK_BITS;
			pages.push_back(BufferCache::GuestAddress(entries[index] << shift));
		}
		if (!pages.empty()) {
			handler(pages);
		}
		reader.ticks[area] = 0;
		return reported < capacity;
	};
	if (before_eviction) {
		m_scheduler.Wait(m_scheduler.CurrentTick());
		return scan();
	}
	auto deferred = [scan = std::move(scan)] { (void)scan(); };
	if (&reader == &m_writes) {
		m_scheduler.DeferOperation(std::move(deferred));
	} else {
		m_scheduler.DeferHostOperation(std::move(deferred));
	}

	reader.ticks[reader.current++] = m_scheduler.CurrentTick();
	reader.current %= MaxPendingFaults;
	return true;
}

}
