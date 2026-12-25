#include "TestVulkanDevice.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr uint32_t DispatchDirectOpcode   = Pm4::IT_DISPATCH_DIRECT;
constexpr uint32_t DispatchIndirectOpcode = Pm4::IT_DISPATCH_INDIRECT;
constexpr uint32_t SetShRegOpcode         = Pm4::IT_SET_SH_REG;
constexpr uint32_t Format32UInt         = 20u;
constexpr uint32_t VSharpControl        = (0x01016facu & ~(0x7fu << 12u)) | (Format32UInt << 12u) | (3u << 28u);

void Require(bool passed, const char* description) {
	if (!passed) {
		throw std::runtime_error(description);
	}
}

template <typename Fn>
struct ScopeExit {
	Fn fn;
	~ScopeExit() { fn(); }
};

template <typename Pred>
bool WaitUntil(Pred&& pred, int timeout_ms) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		if (pred()) {
			return true;
		}
		std::this_thread::yield();
	}
	return pred();
}

uint32_t Low32(uint64_t value) { return static_cast<uint32_t>(value); }
uint32_t High32(uint64_t value) { return static_cast<uint32_t>(value >> 32u); }

std::array<uint32_t, 5> MakeStoreShader(uint32_t value) {
	return {
	    0x7e0002ffu, value,
	    0xe0700000u, 0x80000000u,
	    0xbf810000u,
	};
}

void AppendCsDispatchOnly(std::vector<uint32_t>& cmd, uint32_t group_x = 1u, uint64_t indirect_args = 0) {
	if (indirect_args != 0) {
		cmd.push_back(KYTY_PM4(4, DispatchIndirectOpcode, 0));
		cmd.push_back(Low32(indirect_args));
		cmd.push_back(High32(indirect_args));
		cmd.push_back(0x41u);
	} else {
		cmd.push_back(KYTY_PM4(5, DispatchDirectOpcode, 0));
		cmd.push_back(group_x);
		cmd.push_back(1u);
		cmd.push_back(1u);
		cmd.push_back(0x41u);
	}
}

void AppendCsSetupAndDispatch(std::vector<uint32_t>& cmd, uint64_t code_addr, uint64_t dst_addr, uint32_t dst_size,
                              uint32_t group_x = 1u, uint64_t indirect_args = 0) {
	cmd.push_back(KYTY_PM4(4, SetShRegOpcode, 0));
	cmd.push_back(0x20cu);
	cmd.push_back(Low32(code_addr >> 8u));
	cmd.push_back(Low32(code_addr >> 40u));
	cmd.push_back(KYTY_PM4(3, SetShRegOpcode, 0));
	cmd.push_back(0x212u);
	cmd.push_back(0u);
	cmd.push_back(KYTY_PM4(3, SetShRegOpcode, 0));
	cmd.push_back(0x213u);
	cmd.push_back(4u << 1u);
	cmd.push_back(KYTY_PM4(5, SetShRegOpcode, 0));
	cmd.push_back(0x207u);
	cmd.push_back(1u);
	cmd.push_back(1u);
	cmd.push_back(1u);
	cmd.push_back(KYTY_PM4(6, SetShRegOpcode, 0));
	cmd.push_back(0x240u);
	cmd.push_back(Low32(dst_addr));
	cmd.push_back(High32(dst_addr) & 0xffffu);
	cmd.push_back(dst_size);
	cmd.push_back(VSharpControl);
	AppendCsDispatchOnly(cmd, group_x, indirect_args);
}

void WriteGuestZeroPage(uint64_t address, uint64_t size) {
	const std::vector<uint8_t> zeros(size, 0);
	Libs::LibKernel::Memory::WriteBacking(address, zeros.data(), zeros.size());
}

uint32_t ReadGuestWord(BufferCache& buffers, uint64_t address) {
	buffers.ReadMemory(address, sizeof(uint32_t));
	uint32_t value = 0;
	Require(Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value)),
	        "could not read guest word from backing");
	return value;
}

const char* ProbeIdleFlushDispatchesWithoutExplicitFlush(GraphicContext& graphics) {
	constexpr uint64_t Page   = 0x4000;
	constexpr uint32_t Magic1 = 0x13572468u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for idle-flush test");
	const auto base      = reinterpret_cast<uint64_t>(guest);
	const auto code1     = base;
	const auto dst_addr  = base + Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 2 * Page); }};

	const auto shader1 = MakeStoreShader(Magic1);
	Libs::LibKernel::Memory::WriteBacking(code1, shader1.data(), sizeof(shader1));
	ShaderMapUserData(code1, {.type = Prospero::ShaderBinaryType::kCs,
	                          .code_size_bytes = static_cast<uint32_t>(sizeof(shader1))});
	WriteGuestZeroPage(dst_addr, Page);

	std::vector<uint32_t> cmd1;
	AppendCsSetupAndDispatch(cmd1, code1, dst_addr, 16u);
	std::vector<uint32_t> cmd32;
	AppendCsSetupAndDispatch(cmd32, code1, dst_addr, 16u);
	for (uint32_t i = 1; i < 128u; i++) {
		AppendCsDispatchOnly(cmd32);
	}

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& master    = scheduler.GetMasterSemaphore();
		auto& buffers   = renderer.GetBufferCache();
		const ScopeExit shutdown_guard {[&] {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { scheduler.Finish(); });
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, 2 * Page);
			(void)renderer.InvalidateMemory(base, 2 * Page);
			renderer.ShutdownGpu();
		}};

		gpu.Submit(cmd1);
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { scheduler.Finish(); });
		std::this_thread::sleep_for(std::chrono::milliseconds(9));

		gpu.SendCommandSync([&] {
			BufferCacheTestAccess::DiscardGpuWrites(buffers, dst_addr, sizeof(uint32_t));
			const uint32_t zero = 0;
			Libs::LibKernel::Memory::WriteBacking(dst_addr, &zero, sizeof(zero));
		});
		const auto tick_single_before = scheduler.CurrentTick();
		gpu.Submit(cmd1);
		gpu.WaitForIdle();
		if (scheduler.CurrentTick() != tick_single_before + 1) {
			failure = "single dispatch triggered an immediate 1-op micro-flush";
		}

		if (failure == nullptr) {
			std::this_thread::sleep_for(std::chrono::milliseconds(9));
			const auto tick_batch = scheduler.CurrentTick();
			gpu.Submit(cmd32);
			gpu.WaitForIdle();
			if (scheduler.CurrentTick() != tick_batch + 2) {
				failure = "128 recorded dispatches did not flush mid-submission when GPU was idle";
			} else {
				const bool completed = WaitUntil([&] {
					master.Refresh();
					return master.IsFree(tick_batch);
				}, 2000);
				if (!completed) {
					failure = "flushed batch did not complete on GPU";
				} else if (ReadGuestWord(buffers, dst_addr) != Magic1) {
					failure = "GPU execution after paced idle flush did not write expected Magic1";
				}
			}
		}
	}
	return failure;
}

const char* ProbePacingAndNoWorkSuppression(GraphicContext& graphics) {
	constexpr uint64_t Page  = 0x4000;
	constexpr uint32_t Magic = 0xCAFEBABEu;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for pacing test");
	const auto base     = reinterpret_cast<uint64_t>(guest);
	const auto code     = base;
	const auto dst_addr = base + Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 2 * Page); }};

	const auto shader = MakeStoreShader(Magic);
	Libs::LibKernel::Memory::WriteBacking(code, shader.data(), sizeof(shader));
	ShaderMapUserData(code, {.type = Prospero::ShaderBinaryType::kCs,
	                         .code_size_bytes = static_cast<uint32_t>(sizeof(shader))});
	WriteGuestZeroPage(dst_addr, Page);

	std::vector<uint32_t> cmd_work;
	AppendCsSetupAndDispatch(cmd_work, code, dst_addr, 16u, 1u);
	std::vector<uint32_t> cmd_work32;
	AppendCsSetupAndDispatch(cmd_work32, code, dst_addr, 16u, 1u);
	for (uint32_t i = 1; i < 128u; i++) {
		AppendCsDispatchOnly(cmd_work32, 1u);
	}
	std::vector<uint32_t> cmd_work64;
	AppendCsSetupAndDispatch(cmd_work64, code, dst_addr, 16u, 1u);
	for (uint32_t i = 1; i < 160u; i++) {
		AppendCsDispatchOnly(cmd_work64, 1u);
	}
	std::vector<uint32_t> cmd_zero40;
	AppendCsSetupAndDispatch(cmd_zero40, code, dst_addr, 16u, 0u);
	for (uint32_t i = 1; i < 136u; i++) {
		AppendCsDispatchOnly(cmd_zero40, 0u);
	}

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& master    = scheduler.GetMasterSemaphore();
		auto& buffers   = renderer.GetBufferCache();

		const vk::SemaphoreTypeCreateInfo sem_type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo     sem_info {.pNext = &sem_type};
		vk::Semaphore                     gate_sem {};
		Require(graphics.device.createSemaphore(&sem_info, nullptr, &gate_sem) == vk::Result::eSuccess,
		        "could not create timeline gate semaphore");
		bool sem_signaled = false;
		const ScopeExit shutdown_guard {[&] {
			if (!sem_signaled) {
				sem_signaled = true;
				const vk::SemaphoreSignalInfo sig {.semaphore = gate_sem, .value = 1};
				(void)graphics.device.signalSemaphore(sig);
			}
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { scheduler.Finish(); });
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, 2 * Page);
			(void)renderer.InvalidateMemory(base, 2 * Page);
			renderer.ShutdownGpu();
			graphics.device.destroySemaphore(gate_sem);
		}};

		gpu.Submit(cmd_work);
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { scheduler.Finish(); });
		std::this_thread::sleep_for(std::chrono::milliseconds(9));

		const auto tick_zero_before = scheduler.CurrentTick();
		for (uint32_t i = 0; i < 136u; i++) {
			gpu.SendCommand([] {});
		}
		gpu.Submit(cmd_zero40);
		gpu.WaitForIdle();
		if (scheduler.CurrentTick() != tick_zero_before + 1) {
			failure = "callbacks or zero-sized dispatches triggered an empty idle flush";
		}

		if (failure == nullptr) {
			gpu.Submit(cmd_work);
			gpu.WaitForIdle();
			uint64_t gated_tick = 0;
			gpu.SendCommandSync([&] {
				gated_tick = scheduler.CurrentTick();
				SubmitInfo submit;
				submit.AddWait(gate_sem, 1u);
				scheduler.Flush(submit);
			});
			Require(WaitUntil([&] { return scheduler.SubmittedTick() >= gated_tick; }, 2000),
			        "gated tick was not submitted");
			std::this_thread::sleep_for(std::chrono::milliseconds(9));

			const auto tick_busy_before = scheduler.CurrentTick();
			gpu.Submit(cmd_work64);
			gpu.WaitForIdle();
			if (scheduler.CurrentTick() != tick_busy_before + 1) {
				failure = "idle flush fired while previous GPU submission was still busy";
			} else {
				sem_signaled = true;
				const vk::SemaphoreSignalInfo sig {.semaphore = gate_sem, .value = 1};
				Require(graphics.device.signalSemaphore(sig) == vk::Result::eSuccess,
				        "could not signal timeline gate semaphore");
				Require(WaitUntil([&] {
					        master.Refresh();
					        return master.IsFree(gated_tick);
				        }, 2000),
				        "gated tick did not finish after signaling");
				std::this_thread::sleep_for(std::chrono::milliseconds(9));
				const auto tick_free_before = scheduler.CurrentTick();
				gpu.Submit(cmd_work32);
				gpu.WaitForIdle();
				if (scheduler.CurrentTick() != tick_free_before + 2) {
					failure = "queued work did not flush after previous GPU submission became free";
				}
			}
		}

		if (failure == nullptr) {
			bool checked_window = false;
			for (uint32_t attempt = 0; attempt < 3u && !checked_window && failure == nullptr; attempt++) {
				gpu.SendCommandSync([&] { scheduler.Finish(); });
				std::this_thread::sleep_for(std::chrono::milliseconds(9));
				const auto tick_a = scheduler.CurrentTick();
				gpu.Submit(cmd_work32);
				gpu.WaitForIdle();
				if (scheduler.CurrentTick() != tick_a + 2) {
					failure = "pacing setup batch did not flush";
					break;
				}
				const int64_t t_flush = Common::SteadyNs();
				Require(WaitUntil([&] { return scheduler.SubmittedTick() >= tick_a; }, 2000),
				        "pacing setup tick was not submitted");
				if (Common::SteadyNs() - t_flush < 6'000'000) {
					const auto tick_b = scheduler.CurrentTick();
					gpu.Submit(cmd_work32);
					gpu.WaitForIdle();
					if (Common::SteadyNs() - t_flush < 7'200'000) {
						checked_window = true;
						if (scheduler.CurrentTick() != tick_b + 1) {
							failure = "idle flush fired inside MinFlushGapNs pacing window";
							break;
						}
						std::this_thread::sleep_for(std::chrono::milliseconds(9));
						Require(WaitUntil([&] {
							        master.Refresh();
							        return master.IsFree(tick_a);
						        }, 2000),
						        "pacing setup tick did not finish");
						const auto tick_c = scheduler.CurrentTick();
						gpu.Submit(cmd_work32);
						gpu.WaitForIdle();
						if (scheduler.CurrentTick() != tick_c + 2) {
							failure = "work did not flush after MinFlushGapNs pacing window elapsed";
						}
					}
				}
			}
		}
	}
	return failure;
}

const char* ProbeIndirectDispatchThroughGuestGpu(GraphicContext& graphics) {
	constexpr uint64_t Page  = 0x4000;
	constexpr uint32_t Magic = 0x55AA33CCu;
	constexpr std::array<uint32_t, 13> dimensions_shader {
	    0x7e0002ffu, 2u, 0xe0700000u, 0x80000000u,
	    0x7e0002ffu, 3u, 0xe0700004u, 0x80000000u,
	    0x7e0002ffu, 1u, 0xe0700008u, 0x80000000u,
	    0xbf810000u,
	};
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for indirect dispatch test");
	const auto base     = reinterpret_cast<uint64_t>(guest);
	const auto dim_code = base;
	const auto out_code = base + 0x100u;
	const auto args     = base + Page;
	const auto dst_addr = base + 2 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 3 * Page); }};

	const auto out_shader = MakeStoreShader(Magic);
	Libs::LibKernel::Memory::WriteBacking(dim_code, dimensions_shader.data(),
	                                      dimensions_shader.size() * sizeof(uint32_t));
	Libs::LibKernel::Memory::WriteBacking(out_code, out_shader.data(), sizeof(out_shader));
	ShaderMapUserData(dim_code, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes = static_cast<uint32_t>(dimensions_shader.size() * sizeof(uint32_t))});
	ShaderMapUserData(out_code, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes = static_cast<uint32_t>(sizeof(out_shader))});
	WriteGuestZeroPage(args, Page);
	WriteGuestZeroPage(dst_addr, Page);

	std::vector<uint32_t> cmd_dim;
	AppendCsSetupAndDispatch(cmd_dim, dim_code, args, 12u);
	std::vector<uint32_t> cmd_ind;
	AppendCsSetupAndDispatch(cmd_ind, out_code, dst_addr, 16u, 1u, args);

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& buffers   = renderer.GetBufferCache();
		const ScopeExit shutdown_guard {[&] {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { scheduler.Finish(); });
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, 3 * Page);
			(void)renderer.InvalidateMemory(base, 3 * Page);
			renderer.ShutdownGpu();
		}};

		for (uint32_t i = 0; i < 6u; i++) {
			gpu.Submit(cmd_dim);
			gpu.Submit(cmd_ind);
		}
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { scheduler.Finish(); });
		const uint32_t observed = ReadGuestWord(buffers, dst_addr);
		if (observed != Magic) {
			failure = "GPU-written indirect dispatch through GuestGpu did not write expected Magic";
		}
	}
	return failure;
}

const char* ProbeBatchedRecordingSubmits(GraphicContext& graphics) {
	const bool prev_enabled = Common::DebugCounters::Enabled();
	Common::DebugCounters::SetEnabled(true);
	const ScopeExit restore_counters {[&] { Common::DebugCounters::SetEnabled(prev_enabled); }};

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		auto& master    = scheduler.GetMasterSemaphore();
		const ScopeExit shutdown_guard {[&] {
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { scheduler.Finish(); });
			renderer.ShutdownGpu();
		}};

		gpu.SendCommandSync([&] { scheduler.Finish(); });
		const auto before = Common::DebugCounters::Detail::g_counters[static_cast<int>(
		    Common::DebugCounters::Counter::QueueSubmits)].load(std::memory_order_relaxed);
		uint64_t last_tick = 0;
		{
			Common::LockGuard hold_queue(graphics.queue_mutex);
			gpu.SendCommandSync([&] {
				scheduler.Flush();
			});
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
			gpu.SendCommandSync([&] {
				for (uint32_t i = 0; i < 6u; ++i) {
					scheduler.Flush();
				}
				last_tick = scheduler.CurrentTick() - 1;
			});
		}
		Require(WaitUntil([&] {
			        master.Refresh();
			        return master.IsFree(last_tick);
		        }, 2000),
		        "batched submits did not complete on GPU");
		const auto after = Common::DebugCounters::Detail::g_counters[static_cast<int>(
		    Common::DebugCounters::Counter::QueueSubmits)].load(std::memory_order_relaxed);
		const auto calls = after - before;
		if (calls == 0 || calls >= 7u) {
			failure = "queued deferred submits were not batched into fewer vkQueueSubmit calls";
		}
	}
	return failure;
}

int RunAllProbes() {
	try {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "kyty_shim_paced_idle_submit: %s, no usable Vulkan device (%s)\n",
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (const auto* failure = ProbeIdleFlushDispatchesWithoutExplicitFlush(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_paced_idle_submit: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbePacingAndNoWorkSuppression(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_paced_idle_submit: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeIndirectDispatchThroughGuestGpu(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_paced_idle_submit: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeBatchedRecordingSubmits(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_paced_idle_submit: FAILED: %s\n", failure);
			return 1;
		}
		std::printf("kyty_shim_paced_idle_submit: ok\n");
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "kyty_shim_paced_idle_submit: FAILED: %s\n", error.what());
		return 1;
	}
}

}

extern "C" int RunKytyPacedIdleSubmitTest() {
	return RunAllProbes();
}
