#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace Libs::Graphics;

namespace Libs::Graphics {

struct BufferCacheTestAccess {
	static void DiscardGpuWrites(BufferCache& cache, uint64_t address, uint64_t size) {
		cache.DiscardGpuWrites(address, size);
	}
};

}

namespace {

constexpr uint32_t ProducerValue = 0x12345678;
constexpr uint64_t ReleaseValue = 0x89abcdef12345678ull;
constexpr uint64_t OlderSignal = 1;
constexpr uint64_t ProducerSignal = 2;

void Require(bool passed, const char* description) {
	if (!passed) {
		throw std::runtime_error(description);
	}
}

class TimelineGate {
public:
	explicit TimelineGate(vk::Device device) : m_device(device) {
		const vk::SemaphoreTypeCreateInfo type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo info {.pNext = &type};
		Require(m_device.createSemaphore(&info, nullptr, &m_semaphore) == vk::Result::eSuccess,
		        "could not create the host-controlled timeline");
	}

	~TimelineGate() {
		if (!m_producer_released) {
			const vk::SemaphoreSignalInfo info {.semaphore = m_semaphore, .value = ProducerSignal};
			(void)m_device.signalSemaphore(info);
		}
		(void)m_device.waitIdle();
		m_device.destroySemaphore(m_semaphore);
	}

	TimelineGate(const TimelineGate&) = delete;
	TimelineGate& operator=(const TimelineGate&) = delete;

	void Signal(uint64_t value) {
		const vk::SemaphoreSignalInfo info {.semaphore = m_semaphore, .value = value};
		Require(m_device.signalSemaphore(info) == vk::Result::eSuccess,
		        "could not advance the host-controlled timeline");
		m_producer_released = value == ProducerSignal;
	}

	[[nodiscard]] vk::Semaphore Handle() const { return m_semaphore; }

private:
	vk::Device m_device;
	vk::Semaphore m_semaphore;
	bool m_producer_released = false;
};

void WaitForTick(CommandScheduler& scheduler, uint64_t tick) {
	auto& master = scheduler.GetMasterSemaphore();
	const auto semaphore = master.Handle();
	const vk::SemaphoreWaitInfo info {
	    .semaphoreCount = 1, .pSemaphores = &semaphore, .pValues = &tick};
	constexpr uint64_t TimeoutNs = 5'000'000'000;
	Require(scheduler.Graphics().device.waitSemaphores(info, TimeoutNs) == vk::Result::eSuccess,
	        "GPU did not finish the released test submission");
	master.Refresh();
	scheduler.WaitPriorityOperations(tick);
}

const char* ProbeCrossQueueLabelOrder(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x10000;
	auto* guest = static_cast<uint64_t*>(
	    GuestArena::GuestArenaAllocate_nid_postfix(GuestBytes, GuestBytes));
	Require(guest != nullptr, "could not allocate guest test memory");
	GuestArena::GuestArenaCommit_nid_postfix(guest, GuestBytes, 0x04, GuestBytes);
	guest[0] = ReleaseValue;
	const auto label = reinterpret_cast<uint64_t>(guest);
	const auto dump_address = label + 0x2000;
	const char* failure = nullptr;

	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		CommandProcessor consumer(renderer, 0x20);
		producer.Reset();
		consumer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		auto& queries = renderer.GetOcclusionQueries();
		Require(queries.Enabled(), "the test needs an occlusion query pool");
		Buffer output(graphics, scheduler, MemoryUsage::Download, 0,
		              vk::BufferUsageFlagBits::eTransferDst, sizeof(ProducerValue));
		TimelineGate gate(graphics.device);

		const auto older_tick = scheduler.CurrentTick();
		queries.Dump(scheduler, dump_address);
		SubmitInfo older;
		older.AddWait(gate.Handle(), OlderSignal);
		scheduler.Flush(older);

		const auto producer_tick = scheduler.CurrentTick();
		Require(older_tick < producer_tick && queries.LastPendingDumpTick() == older_tick,
		        "the RELEASE_MEM must see an older pending occlusion dump");
		output.Fill(0, sizeof(ProducerValue), ProducerValue);
		producer.ReleaseMem(2, 0, guest, ReleaseValue, 0, false);
		Require(scheduler.HasPendingGuestOperations(label, sizeof(ReleaseValue)),
		        "RELEASE_MEM did not queue a deferred label");
		SubmitInfo submission;
		submission.AddWait(gate.Handle(), ProducerSignal);
		scheduler.Flush(submission);

		gate.Signal(OlderSignal);
		WaitForTick(scheduler, older_tick);
		Require(!queries.HasPendingDumps() && !scheduler.IsFree(producer_tick),
		        "the older dump must finish while the producer is still gated");
		constexpr uint32_t MemEqual = 0x13;
		const std::array<uint32_t, 9> wait {
		    KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0), MemEqual,
		    static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u),
		    static_cast<uint32_t>(ReleaseValue), static_cast<uint32_t>(ReleaseValue >> 32u),
		    UINT32_MAX, UINT32_MAX, 0};
		Pm4Execution waiting;
		const auto before = consumer.Process(waiting, wait);

		gate.Signal(ProducerSignal);
		WaitForTick(scheduler, producer_tick);
		output.Invalidate(0, sizeof(ProducerValue));
		uint32_t produced = 0;
		std::memcpy(&produced, output.Mapped().data(), sizeof(produced));
		Require(produced == ProducerValue, "the producer did not write the expected GPU data");
		if (before != Pm4ProcessResult::Blocked) {
			failure = "WAIT_REG_MEM passed before the producer's own GPU tick completed";
		} else if (consumer.Process(waiting, {}) != Pm4ProcessResult::Complete) {
			failure = "WAIT_REG_MEM stayed blocked after the producer's GPU tick completed";
		}
	}

	GuestArena::GuestArenaReset_nid_postfix(guest, GuestBytes);
	GuestArena::GuestArenaRelease_nid_postfix(guest, GuestBytes);
	return failure;
}

const char* ProbeBufferWriteCoverageCase(GraphicContext& graphics, bool per_invocation) {
	constexpr uint64_t Page = 0x4000;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t FirstWrite = 0x12345678u;
	constexpr uint32_t LastWrite = 0x9abcdeffu;
	constexpr uint32_t GuestWrite = 0xabcd9876u;
	constexpr std::array ShaderCode {
	    0x7e0002ffu, FirstWrite,
	    0xe0700004u, 0x80000000u,
	    0x7e0002ffu, LastWrite,
	    0xe0700010u, 0x80000000u,
	    0xbf810000u,
	};

	constexpr std::array DispatchShaderCode {
	    0x8f048804u, 0x34000082u, 0x4a000004u,
	    0x7e0202ffu, FirstWrite,
	    0xe0701004u, 0x80000100u,
	    0x7e0202ffu, LastWrite,
	    0xe0701300u, 0x80000100u,
	    0xbf810000u,
	};
	constexpr uint32_t FirstWord = 1;
	const auto last_word = per_invocation ? 192u : 4u;
	const auto local_x   = per_invocation ? 64u : 1u;
	const auto groups_x  = per_invocation ? 2u : 1u;
	const auto words     = local_x * groups_x;
	const auto shader    = per_invocation ? std::span<const uint32_t>(DispatchShaderCode)
	                                      : std::span<const uint32_t>(ShaderCode);

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest backing for the storage buffer");
	const auto code = reinterpret_cast<uint64_t>(guest);
	const auto output = code + Page;
	std::memcpy(guest, shader.data(), shader.size_bytes());
	ShaderMapUserData(code, {.type = Prospero::ShaderBinaryType::kCs,
	                        .code_size_bytes = static_cast<uint32_t>(shader.size_bytes())});

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		producer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		constexpr uint32_t Format32UInt = 20;
		constexpr uint32_t Control = (0x01016facu & ~(0x7fu << 12u)) |
		                             (Format32UInt << 12u) | (3u << 28u);
		const std::array<uint32_t, 26> commands {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code >> 8u),
		    static_cast<uint32_t>(code >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213,
		    (4u << 1u) | (uint32_t {per_invocation} << Pm4::COMPUTE_PGM_RSRC2_TGID_X_EN_SHIFT),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, local_x, 1, 1,
		    KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, static_cast<uint32_t>(output),
		    static_cast<uint32_t>((output >> 32u) & 0xffffu), Page, Control,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), groups_x, 1, 1, 0x41,
		};
		Pm4Execution dispatch;
		Require(producer.Process(dispatch, commands) == Pm4ProcessResult::Complete,
		        "the storage-buffer dispatch did not finish recording");
		if (per_invocation) {
			struct Check {
				uint32_t bytes;
				uint64_t reference;
				uint64_t mask;
				uint32_t function;
				std::unique_ptr<Buffer> result;
			};
			const uint64_t pair = uint64_t {FirstWrite} << 32u | FirstWrite;
			std::vector<Check> checks;
			for (const uint32_t bytes: {4u, 8u}) {
				const uint64_t value = bytes == 8u ? pair : FirstWrite;
				const uint64_t mask = bytes == 8u ? UINT64_C(0xff00ff00ff00ff00) : UINT64_C(0xff00ff00);
				const auto masked = value & mask;
				std::vector<uint64_t> references {masked - 1u, masked, masked + 1u};
				if (bytes == 8u) {
					const auto high = masked & UINT64_C(0xffffffff00000000);
					references.push_back(high - 1u);
					references.push_back(high + (uint64_t {1} << 32u));
				}
				for (uint32_t function = 0; function <= 6; ++function) {
					for (const auto reference: references) {
						auto result = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
						                                       vk::BufferUsageFlagBits::eStorageBuffer, sizeof(uint32_t));
						renderer.GetBufferCache().CompareWaitLabel(output + 2u * sizeof(uint32_t), bytes, reference,
						                                           mask, function, *result);
						checks.push_back({bytes, reference, mask, function, std::move(result)});
					}
				}
			}
			scheduler.Finish();
			for (auto& check: checks) {
				check.result->Invalidate(0, sizeof(uint32_t));
				uint32_t passed;
				std::memcpy(&passed, check.result->Mapped().data(), sizeof(passed));
				Require(passed == TestWaitRegMemValue(check.bytes == 8u ? pair : FirstWrite, check.reference,
				                                      check.mask, check.function), "GPU wait comparison differs from PM4");
			}
		}
		const std::array guest_words {0u, FirstWord + words, last_word + words};
		for (const auto index: guest_words) {
			Libs::LibKernel::Memory::WriteBacking(output + sizeof(uint32_t) * index, &GuestWrite,
			                                     sizeof(GuestWrite));
		}
		std::array<uint32_t, 384> backing {};
		BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), output + sizeof(backing),
		                                       Page - sizeof(backing));
		if (!Libs::LibKernel::Memory::TryReadBacking(output, backing.data(), sizeof(backing))) {
			failure = "could not read the guest backing";
		} else if (!std::ranges::all_of(std::span(backing).subspan(FirstWord, words),
		                               [](uint32_t word) { return word == FirstWrite; }) ||
		           !std::ranges::all_of(std::span(backing).subspan(last_word, words),
		                               [](uint32_t word) { return word == LastWrite; })) {
			failure = "read-back missed a compute store";
		} else if (!std::ranges::all_of(guest_words, [&](uint32_t index) {
			           return backing[index] == GuestWrite;
		           })) {
			failure = per_invocation ? "read-back overwrote a guest word outside the dispatch writes"
			                         : "read-back overwrote a guest word outside the fixed stores";
		}
	}
	Require(sceKernelMunmap(code, 2 * Page) == 0, "could not unmap the test backing");
	return failure;
}
const char* ProbeBufferWriteCoverage(GraphicContext& graphics) {
	if (const auto* failure = ProbeBufferWriteCoverageCase(graphics, false)) {
		return failure;
	}
	return ProbeBufferWriteCoverageCase(graphics, true);
}

const char* ProbeCpuKick(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t Signal = 1;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Page, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map CPU label backing");
	auto* words = static_cast<volatile uint32_t*>(guest);
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const std::array<uint32_t, 12> blocked {
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13, low(address), high(address), Signal, UINT32_MAX, 0,
	    KYTY_PM4(5, Pm4::IT_WRITE_DATA, 0), 1u << 8u, low(address + 4), high(address + 4), Signal,
	};
	const std::array<uint32_t, 8> independent {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
	    low(address + 8), high(address + 8), Signal, 0, 0,
	};
	bool isolated = false;
	bool resumed = false;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		gpu.Submit(blocked);
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		gpu.SubmitCompute(0x20, independent);
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (words[2] == 0 && std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		isolated = words[2] == Signal && words[1] == 0;
		if (!isolated) {
			std::fprintf(stderr, "before CPU signal: blocked marker=%u, independent marker=%u\n",
			             static_cast<uint32_t>(words[1]), static_cast<uint32_t>(words[2]));
		}
		words[0] = Signal;
		gpu.WaitForIdle();
		renderer.ShutdownGpu();
		resumed = words[1] == Signal;
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap CPU label backing");
	if (!isolated) return "the CPU wait did not isolate the other queue";
	return resumed ? nullptr : "the CPU write did not resume the blocked queue";
}

const char* ProbeGuestCpuRead(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map the guest label page");
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto low = [](uint64_t value) { return static_cast<uint32_t>(value); };
	const auto high = [](uint64_t value) { return static_cast<uint32_t>(value >> 32u); };
	const auto target = address + 8;
	const auto unrelated = address + 16;
	const std::array<uint32_t, 22> commands {
	    KYTY_PM4(8, Pm4::IT_RELEASE_MEM, 0), 0x528, (1u << 29u) | (3u << 24u),
	    low(address), high(address), ProducerValue, 0, 0,
	    KYTY_PM4(7, Pm4::IT_WAIT_REG_MEM, 0), 0x13, low(address), high(address), ProducerValue, UINT32_MAX, 0,
	    KYTY_PM4(7, Pm4::IT_DMA_DATA, 0), (1u << 31u) | (2u << 29u) | (3u << 20u),
	    ProducerValue, 0, low(target), high(target), sizeof(ProducerValue),
	};
	bool recorded = false;
	bool blocked = false;
	bool isolated = false;
	uint32_t observed = 0;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		TimelineGate gate(graphics.device);
		struct Submission {
			CommandScheduler& scheduler;
			vk::Semaphore gate;
			uint64_t target;
			uint64_t unrelated;
			std::binary_semaphore recorded {0};
			std::binary_semaphore release_unrelated {0};
			bool gated = false;
			bool queued = false;
		} submission {scheduler, gate.Handle(), target, unrelated};
		gpu.SendCommandSync([&] {
			scheduler.SetSubmitHook([](void* data, Libs::Graphics::CommandBuffer&, SubmitInfo& info) {
				auto& state = *static_cast<Submission*>(data);
				if (!state.gated) {
					state.gated = true;
					info.AddWait(state.gate, ProducerSignal);
				}
				if (state.queued || !state.scheduler.HasPendingGuestOperations(state.target, sizeof(ProducerValue))) return;
				state.queued = true;
				state.scheduler.DeferPriorityOperation([&state] { state.release_unrelated.acquire(); },
				                                      state.unrelated, sizeof(ProducerValue));
				state.recorded.release();
			}, &submission);
		});
		gpu.Submit(commands);
		recorded = submission.recorded.try_acquire_for(std::chrono::seconds(5));
		if (recorded) {
			std::binary_semaphore started {0};
			std::binary_semaphore finished {0};
			std::jthread reader([&] {
				started.release();
				renderer.GetBufferCache().ReadMemory(target, sizeof(observed), false, true);
				observed = *reinterpret_cast<volatile const uint32_t*>(target);
				finished.release();
			});
			started.acquire();
			blocked = !finished.try_acquire_for(std::chrono::milliseconds(25));
			gate.Signal(ProducerSignal);
			isolated = finished.try_acquire_for(std::chrono::seconds(2));
			submission.release_unrelated.release();
		} else {
			gate.Signal(ProducerSignal);
			submission.release_unrelated.release();
		}
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { scheduler.SetSubmitHook(nullptr, nullptr); });
		renderer.ShutdownGpu();
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap the guest label page");
	Require(recorded, "the DMA did not enter the publication queue while the producer was gated");
	Require(blocked, "the guest CPU read completed before the DMA could publish");
	Require(isolated, "the guest CPU waited for an unrelated write in the same submission");
	return observed == ProducerValue ? nullptr : "the guest CPU saw stale DMA bytes";
}

const char* ProbeRendererShutdown(GraphicContext& graphics) {
	struct Completion {
		std::binary_semaphore host_submit {0};
		bool finishing = false;
		bool saw_stopping_gpu = false;
	} completion;
	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	auto& scheduler = renderer.GetCommandScheduler();
	CommandProcessor processor(renderer, 0);
	processor.Reset();
	scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
	scheduler.SetSubmitHook([](void* data, Libs::Graphics::CommandBuffer&, Libs::Graphics::SubmitInfo&) {
		auto& completion = *static_cast<Completion*>(data);
		if (!GuestGpu::IsGpuThread() && !completion.finishing) {
			completion.finishing = true;
			completion.host_submit.release();
		}
	}, &completion);
	scheduler.DeferHostOperation([&] {
		if (completion.host_submit.try_acquire_for(std::chrono::seconds(5)) && completion.finishing) {
			completion.saw_stopping_gpu = renderer.GetGpu().IsStopping();
		}
	}, true);

	renderer.ShutdownGpu();
	scheduler.SetSubmitHook(nullptr, nullptr);
	if (!completion.finishing) {
		completion.host_submit.release();
		scheduler.DrainPriorityOperations();
		return "the renderer did not finish its scheduler during GPU shutdown";
	}
	if (!completion.saw_stopping_gpu) {
		return "the queued completion did not observe the stopped GPU during shutdown";
	}
	renderer.ShutdownGpu();
	return nullptr;
}

int RunProbe(const char* name, const char* (*probe)(GraphicContext&)) {
	try {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", name,
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (const auto* failure = probe(gpu.graphics)) {
			std::fprintf(stderr, "%s: FAILED: %s\n", name, failure);
			return 1;
		}
		std::printf("%s: ok\n", name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "%s: FAILED: %s\n", name, error.what());
		return 1;
	}
}

}

extern "C" int RunKytyCrossQueueLabelOrderTest(bool buffer_write_coverage) {
	return buffer_write_coverage ? RunProbe("kyty_shim_buffer_write_coverage", ProbeBufferWriteCoverage)
	                             : RunProbe("kyty_shim_cross_queue_label_order", ProbeCrossQueueLabelOrder);
}

extern "C" int RunKytyRendererShutdownTest() {
	return RunProbe("kyty_shim_renderer_shutdown", ProbeRendererShutdown);
}

extern "C" int RunKytyCpuKickTest() {
	return RunProbe("kyty_shim_cross_queue_cpu_kick", ProbeCpuKick);
}

const char* ProbeGpuOrderedReleaseMem(GraphicContext& graphics) {
	constexpr uint64_t Block = 0x10000;
	constexpr uint64_t Mapped = 2 * Block;
	constexpr int CpuReadWrite = 0x03;
	constexpr uint32_t FillPattern = 0xaaaa5555u;
	constexpr uint32_t OverwritePattern = 0xdeadbeefu;
	constexpr uint32_t Value32 = 0x11223344u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Mapped, CpuReadWrite, 0) == 0 && guest != nullptr,
	        "could not map guest test memory");
	const auto raw = reinterpret_cast<uint64_t>(guest);
	const auto block = (raw + Block - 1) / Block * Block;
	const auto label32 = block;
	const auto label64 = block + 8;
	const auto label_overwritten = block + 32;
	const char* failure = nullptr;

	{
		RenderContext renderer(graphics);
		CommandProcessor producer(renderer, 0);
		CommandProcessor consumer(renderer, 0x20);
		producer.Reset();
		consumer.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers = renderer.GetBufferCache();
		scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());

		uint64_t dummy = ReleaseValue;
		Require(!buffers.WriteGpuLabel(block, nullptr, sizeof(uint32_t)), "WriteGpuLabel accepted null data");
		Require(!buffers.WriteGpuLabel(block, &dummy, 0), "WriteGpuLabel accepted zero size");
		Require(!buffers.WriteGpuLabel(block, &dummy, 12), "WriteGpuLabel accepted unsupported size");
		Require(!buffers.WriteGpuLabel(block + 2, &dummy, sizeof(uint32_t)),
		        "WriteGpuLabel accepted unaligned address");
		Require(!buffers.WriteGpuLabel(0, &dummy, sizeof(uint32_t)), "WriteGpuLabel accepted null address");
		Require(!buffers.WriteGpuLabel(block, &dummy, sizeof(uint32_t)),
		        "WriteGpuLabel accepted an unowned range");

		TimelineGate gate(graphics.device);
		(void)buffers.ObtainRange(block, 64, true, true);
		buffers.FillBuffer(block, 64, FillPattern, false);

		const auto tick_before = scheduler.CurrentTick();
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label32), Value32, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "32-bit RELEASE_MEM drained the command buffer");
		producer.ReleaseMem(2, 0, reinterpret_cast<void*>(label64), ReleaseValue, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "64-bit RELEASE_MEM drained the command buffer");
		producer.ReleaseMem(1, 0, reinterpret_cast<void*>(label_overwritten), Value32, 0, false);
		Require(scheduler.CurrentTick() == tick_before, "overwritten RELEASE_MEM drained the command buffer");
		Require(scheduler.FindPendingLabel(label_overwritten, sizeof(Value32)).has_value(),
		        "overwritten slot did not record GPU-ordered pending label before FillBuffer");
		buffers.FillBuffer(label_overwritten, sizeof(OverwritePattern), OverwritePattern, false);
		Require(!scheduler.FindPendingLabel(label_overwritten, sizeof(OverwritePattern)).has_value(),
		        "intervening GPU write did not invalidate pending GPU-ordered label");

		const auto pending32 = scheduler.FindPendingLabel(label32, sizeof(Value32));
		const auto pending64 = scheduler.FindPendingLabel(label64, sizeof(ReleaseValue));
		Require(pending32.has_value() && pending32->value == Value32 && pending32->gpu_ordered,
		        "32-bit GPU-ordered label did not record pending metadata");
		Require(pending64.has_value() && pending64->value == ReleaseValue && pending64->gpu_ordered,
		        "64-bit GPU-ordered label did not record pending metadata");
		Require(buffers.HasGpuDirtyBytes(label32, sizeof(Value32)) &&
		            buffers.HasGpuDirtyBytes(label64, sizeof(ReleaseValue)),
		        "GPU-ordered RELEASE_MEM unexpectedly cleared dirty cache tracking");

		const auto [src_buf, src_offset] = buffers.ObtainRange(block, 64, false, false);
		Buffer download(graphics, scheduler, MemoryUsage::Download, 0,
		                vk::BufferUsageFlagBits::eTransferDst, 64);
		download.CopyFrom(scheduler.Current(), *src_buf, src_offset, 0, 64);

		SubmitInfo submission;
		submission.AddWait(gate.Handle(), ProducerSignal);
		scheduler.Flush(submission);

		constexpr uint32_t MemEqual = 0x13;
		const std::array<uint32_t, 9> wait {
		    KYTY_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0), MemEqual,
		    static_cast<uint32_t>(label64), static_cast<uint32_t>(label64 >> 32u),
		    static_cast<uint32_t>(ReleaseValue), static_cast<uint32_t>(ReleaseValue >> 32u),
		    UINT32_MAX, UINT32_MAX, 0};
		Pm4Execution waiting;
		const auto before = consumer.Process(waiting, wait);

		gate.Signal(ProducerSignal);
		WaitForTick(scheduler, tick_before);
		scheduler.WaitPriorityOperations(tick_before);

		download.Invalidate(0, 64);
		uint32_t got32 = 0;
		uint64_t got64 = 0;
		uint32_t got_tail = 0;
		uint32_t got_overwritten = 0;
		std::memcpy(&got32, download.Mapped().data(), sizeof(got32));
		std::memcpy(&got64, download.Mapped().data() + 8, sizeof(got64));
		std::memcpy(&got_tail, download.Mapped().data() + 16, sizeof(got_tail));
		std::memcpy(&got_overwritten, download.Mapped().data() + 32, sizeof(got_overwritten));
		Require(got32 == Value32, "GPU buffer missed the 32-bit GPU-ordered label");
		Require(got64 == ReleaseValue, "GPU buffer missed the 64-bit GPU-ordered label");
		Require(got_tail == FillPattern, "GPU-ordered label overwrote adjacent GPU data");
		Require(got_overwritten == OverwritePattern, "GPU buffer missed the intervening GPU write over label");
		if (before != Pm4ProcessResult::Blocked) {
			failure = "WAIT_REG_MEM passed before the gated GPU-ordered label completed";
		} else {
			const auto compare_tick = scheduler.CurrentTick();
			const auto after_first = consumer.Process(waiting, {});
			if (after_first == Pm4ProcessResult::Blocked) {
				WaitForTick(scheduler, compare_tick);
				if (consumer.Process(waiting, {}) != Pm4ProcessResult::Complete) {
					failure = "WAIT_REG_MEM stayed blocked after the GPU-ordered label compare completed";
				}
			} else if (after_first != Pm4ProcessResult::Complete) {
				failure = "WAIT_REG_MEM failed unexpectedly after the GPU-ordered label completed";
			}
		}
		BufferCacheTestAccess::DiscardGpuWrites(buffers, block, 64);
		scheduler.Finish();
	}

	Require(sceKernelMunmap(raw, Mapped) == 0, "could not unmap the guest test memory");
	return failure;
}

extern "C" int RunKytyGpuOrderedReleaseMemTest() {
	return RunProbe("kyty_shim_gpu_ordered_release_mem", ProbeGpuOrderedReleaseMem);
}

extern "C" int RunKytyGuestCpuReadTest() {
	return RunProbe("kyty_shim_cross_queue_label_guest_cpu_read", ProbeGuestCpuRead);
}
