#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/spscQueue.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace Libs::Graphics {

struct Pm4ExecutionTestAccess {
	template <typename Pause>
	static uint32_t PollRewind(Pm4Execution& execution, const uint32_t& control, Pause&& pause) {
		return execution.PollRewindOnce(control, pause);
	}
};

struct BufferCacheTestAccess {
	static void WaitReadbackQueueCopies(BufferCache& cache) { cache.WaitReadbackQueueCopies(); }
};

}

using namespace Libs::Graphics;

namespace {

constexpr uint32_t WriteDataOpcode    = 0x37u;
constexpr uint32_t ReleaseMemOpcode   = 0x49u;
constexpr uint32_t WaitRegMem64Opcode = Pm4::IT_WAIT_REG_MEM_64;
constexpr uint32_t DmaDataOpcode      = 0x50u;

void Require(bool passed, const char* description) {
	if (!passed) {
		throw std::runtime_error(description);
	}
}

void AppendWriteData32(std::vector<uint32_t>& cmd, uint64_t address, uint32_t value) {
	cmd.push_back(KYTY_PM4(5, WriteDataOpcode, 0));
	cmd.push_back((5u << 8u) | (1u << 20u));
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffffcu));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(value);
}

void AppendWriteData64(std::vector<uint32_t>& cmd, uint64_t address, uint64_t value) {
	cmd.push_back(KYTY_PM4(6, WriteDataOpcode, 0));
	cmd.push_back((5u << 8u) | (1u << 20u));
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffffcu));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(static_cast<uint32_t>(value));
	cmd.push_back(static_cast<uint32_t>(value >> 32u));
}

void AppendReleaseMem64(std::vector<uint32_t>& cmd, uint64_t address, uint64_t value) {
	cmd.push_back(KYTY_PM4(8, ReleaseMemOpcode, 0));
	cmd.push_back(0x28u | (5u << 8u));
	cmd.push_back(2u << 29u);
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffff8u));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(static_cast<uint32_t>(value));
	cmd.push_back(static_cast<uint32_t>(value >> 32u));
	cmd.push_back(0u);
}

void AppendWaitRegMem64Equal(std::vector<uint32_t>& cmd, uint64_t address, uint64_t reference) {
	cmd.push_back(KYTY_PM4(9, WaitRegMem64Opcode, 0));
	cmd.push_back(0x13u);
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffff8u));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(static_cast<uint32_t>(reference));
	cmd.push_back(static_cast<uint32_t>(reference >> 32u));
	cmd.push_back(UINT32_MAX);
	cmd.push_back(UINT32_MAX);
	cmd.push_back(0u);
}

void AppendDmaFill(std::vector<uint32_t>& cmd, uint64_t dst, uint32_t pattern, uint32_t bytes) {
	cmd.push_back(KYTY_PM4(7, DmaDataOpcode, 0));
	cmd.push_back((2u << 29u) | (0u << 20u));
	cmd.push_back(pattern);
	cmd.push_back(0u);
	cmd.push_back(static_cast<uint32_t>(dst));
	cmd.push_back(static_cast<uint32_t>(dst >> 32u));
	cmd.push_back(bytes & 0x3ffffffu);
}

void AppendDmaCopy(std::vector<uint32_t>& cmd, uint64_t dst, uint64_t src, uint32_t bytes) {
	cmd.push_back(KYTY_PM4(7, DmaDataOpcode, 0));
	cmd.push_back((0u << 29u) | (0u << 20u));
	cmd.push_back(static_cast<uint32_t>(src));
	cmd.push_back(static_cast<uint32_t>(src >> 32u));
	cmd.push_back(static_cast<uint32_t>(dst));
	cmd.push_back(static_cast<uint32_t>(dst >> 32u));
	cmd.push_back(bytes & 0x3ffffffu);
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

void TestRewindPollingBudget() {
	uint32_t control = 0;
	unsigned pauses = 0;
	Pm4Execution released;
	const auto publish = [&] {
		++pauses;
		std::atomic_ref<uint32_t>(control).store(0x81000000u, std::memory_order_release);
		return true;
	};
	Require(Pm4ExecutionTestAccess::PollRewind(released, control, publish) == 0x81000000u && pauses == 1,
	        "release during rewind polling did not pass in the same attempt");

	control = 0;
	pauses = 0;
	Pm4Execution blocked;
	const auto expire = [&] { ++pauses; return false; };
	Require(Pm4ExecutionTestAccess::PollRewind(blocked, control, expire) == 0 && pauses == 1,
	        "invalid rewind did not stop when the poll budget expired");
	Require(Pm4ExecutionTestAccess::PollRewind(blocked, control, expire) == 0 && pauses == 1,
	        "blocked rewind retried its poll budget");
}

void TestProgressCounterAudit() {
	{
		Common::ProgressCounter counter;
		std::binary_semaphore   woke {0};
		std::thread             waiter([&] {
			counter.WaitFor(1);
			woke.release();
		});
		ScopeExit cleanup {[&] {
			counter.Advance(1);
			if (waiter.joinable()) {
				waiter.join();
			}
		}};

		Require(WaitUntil([&] { return counter.HasWaiter(); }, 2000),
		        "ProgressCounter waiter did not park");
		counter.Advance(1);
		Require(woke.try_acquire_for(std::chrono::seconds(2)),
		        "ProgressCounter::Advance did not wake parked waiter immediately");
	}

	{
		Common::ProgressCounter           multi;
		std::array<std::binary_semaphore, 3> woke {
		    std::binary_semaphore {0}, std::binary_semaphore {0}, std::binary_semaphore {0}};
		std::array<std::thread, 3>        waiters;
		const std::array<uint64_t, 3>     targets {10, 20, 30};
		for (size_t i = 0; i < 3; i++) {
			waiters[i] = std::thread([&, i] {
				multi.WaitFor(targets[i]);
				woke[i].release();
			});
		}
		ScopeExit cleanup {[&] {
			multi.Advance(30);
			for (auto& t : waiters) {
				if (t.joinable()) {
					t.join();
				}
			}
		}};

		Require(WaitUntil([&] { return multi.HasWaiter(); }, 2000),
		        "ProgressCounter multi-waiter did not park");
		for (uint64_t s = 1; s <= 10; s++) {
			multi.Advance(s);
		}
		Require(woke[0].try_acquire_for(std::chrono::seconds(2)),
		        "ProgressCounter did not wake first waiter at target 10");
		Require(!woke[1].try_acquire(), "ProgressCounter woke second waiter before target 20");
		Require(!woke[2].try_acquire(), "ProgressCounter woke third waiter before target 30");

		for (uint64_t s = 11; s <= 20; s++) {
			multi.Advance(s);
		}
		Require(woke[1].try_acquire_for(std::chrono::seconds(2)),
		        "ProgressCounter did not wake second waiter at target 20");
		Require(!woke[2].try_acquire(), "ProgressCounter woke third waiter before target 30");

		for (uint64_t s = 21; s <= 30; s++) {
			multi.Advance(s);
		}
		Require(woke[2].try_acquire_for(std::chrono::seconds(2)),
		        "ProgressCounter did not wake third waiter at target 30");
	}

	{
		Common::ProgressCounter stress;
		std::thread             stress_producer([&] {
			for (uint64_t i = 1; i <= 1000; i++) {
				stress.Advance(i);
			}
		});
		ScopeExit cleanup {[&] {
			if (stress_producer.joinable()) {
				stress_producer.join();
			}
		}};
		for (uint64_t i = 1; i <= 1000; i++) {
			stress.WaitFor(i);
		}
	}
}

bool WaitForExecutionWaiter(GuestGpu& gpu, int timeout_ms) {
	return WaitUntil([&] { return gpu.ExecutionWaiting(); }, timeout_ms);
}

void SettleLabels(RenderContext& renderer) {
	auto& gpu = renderer.GetGpu();
	gpu.WaitForIdle();
	gpu.SendCommandSync([&] {
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Wait(scheduler.CurrentTick());
		scheduler.DrainPriorityOperations();
	});
}

void TestImmediateRetirementWakeup(RenderContext& renderer) {
	auto& gpu = renderer.GetGpu();
	gpu.WaitForIdle();
	const auto first = gpu.NextSequence();

	std::binary_semaphore gate1 {0};
	std::binary_semaphore gate2 {0};
	std::binary_semaphore entered1 {0};
	std::binary_semaphore entered2 {0};
	std::atomic<bool>     gate1_released {false};
	std::atomic<bool>     gate2_released {false};
	std::atomic<bool>     op2_done {false};
	std::atomic<bool>     waiter_woke {false};
	std::atomic<bool>     op3_done {false};

	auto release_gate1 = [&] {
		if (!gate1_released.exchange(true, std::memory_order_acq_rel)) {
			gate1.release();
		}
	};
	auto release_gate2 = [&] {
		if (!gate2_released.exchange(true, std::memory_order_acq_rel)) {
			gate2.release();
		}
	};

	std::thread waiter;
	ScopeExit   cleanup {[&] {
		release_gate1();
		release_gate2();
		if (waiter.joinable()) {
			waiter.join();
		}
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered1.release();
		gate1.acquire();
	});
	Require(entered1.try_acquire_for(std::chrono::seconds(5)), "executor did not enter gate1");

	gpu.SendCommand([&] { op2_done.store(true, std::memory_order_release); });
	gpu.SendCommand([&] {
		entered2.release();
		gate2.acquire();
		op3_done.store(true, std::memory_order_release);
	});
	Require(WaitUntil([&] { return gpu.PendingCommands() == 0; }, 5000),
	        "command processor did not dequeue the queued operations");

	waiter = std::thread([&] {
		gpu.WaitForExecution(first + 1);
		waiter_woke.store(true, std::memory_order_release);
	});
	Require(WaitForExecutionWaiter(gpu, 5000), "execution waiter did not park");
	Require(!waiter_woke.load(std::memory_order_acquire), "execution waiter returned before its operation retired");

	release_gate1();
	Require(entered2.try_acquire_for(std::chrono::seconds(5)),
	        "executor did not enter the third operation after the second retired");
	const bool woke_while_op3_blocked = WaitUntil([&] { return waiter_woke.load(std::memory_order_acquire); }, 2000);
	const bool op3_still_blocked      = !op3_done.load(std::memory_order_acquire);
	release_gate2();
	gpu.WaitForIdle();
	Require(op2_done.load(std::memory_order_acquire), "second operation did not run");
	Require(woke_while_op3_blocked && op3_still_blocked,
	        "execution waiter stalled behind an unrelated subsequent operation");
}

void TestCrossQueueTransitiveOrder(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu    = renderer.GetGpu();
	const auto buf_a  = base_addr + 0x10000;
	const auto lbl_01 = base_addr + 0x11000;
	const auto buf_b  = base_addr + 0x12000;
	const auto lbl_12 = base_addr + 0x13000;
	const auto buf_c  = base_addr + 0x14000;

	std::vector<uint32_t> q0_cmd;
	AppendWriteData32(q0_cmd, buf_a, 0x1234ABCDu);
	AppendReleaseMem64(q0_cmd, lbl_01, 0x5555666677778888ull);
	gpu.Submit(q0_cmd);

	std::vector<uint32_t> q1_cmd;
	AppendWaitRegMem64Equal(q1_cmd, lbl_01, 0x5555666677778888ull);
	AppendWriteData32(q1_cmd, buf_b, 0x5678EF01u);
	AppendReleaseMem64(q1_cmd, lbl_12, 0x9999AAAABBBBCCCCull);
	gpu.SubmitCompute(0x20, q1_cmd);

	std::vector<uint32_t> q2_cmd;
	AppendWaitRegMem64Equal(q2_cmd, lbl_12, 0x9999AAAABBBBCCCCull);
	AppendWriteData32(q2_cmd, buf_c, 0x00C0FFEEu);
	gpu.SubmitCompute(0x21, q2_cmd);

	SettleLabels(renderer);

	uint32_t a = 0, b = 0, c = 0;
	uint64_t l01 = 0, l12 = 0;
	std::memcpy(&a, reinterpret_cast<const void*>(buf_a), sizeof(a));
	std::memcpy(&l01, reinterpret_cast<const void*>(lbl_01), sizeof(l01));
	std::memcpy(&b, reinterpret_cast<const void*>(buf_b), sizeof(b));
	std::memcpy(&l12, reinterpret_cast<const void*>(lbl_12), sizeof(l12));
	std::memcpy(&c, reinterpret_cast<const void*>(buf_c), sizeof(c));
	Require(a == 0x1234ABCDu, "Q0 WRITE_DATA bytes were stale");
	Require(l01 == 0x5555666677778888ull, "Q0->Q1 RELEASE_MEM label was stale");
	Require(b == 0x5678EF01u, "Q1 WRITE_DATA bytes were stale");
	Require(l12 == 0x9999AAAABBBBCCCCull, "Q1->Q2 RELEASE_MEM label was stale");
	Require(c == 0x00C0FFEEu, "Q2 transitive dependent write did not complete");
}

void TestOverlappingBoundaryDmaAndRemap(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu       = renderer.GetGpu();
	auto&      buffers   = renderer.GetBufferCache();
	const auto data_a    = base_addr + 0x2000;
	const auto boundary  = base_addr + 0x2ffc;
	const auto dma_src   = base_addr + 0x4000;
	const auto dma_dst   = base_addr + 0x5000;
	const auto dma_page0 = base_addr + 0x8000;
	const auto dma_page1 = base_addr + 0x9000;

	std::vector<uint32_t> multi_cmd;
	AppendWriteData32(multi_cmd, data_a, 0x11111111u);
	AppendWriteData32(multi_cmd, data_a, 0x22222222u);
	AppendWriteData64(multi_cmd, boundary, 0xFEDCBA9876543210ull);
	AppendDmaFill(multi_cmd, dma_src, 0x33445566u, 64u);
	AppendDmaCopy(multi_cmd, dma_dst, dma_src, 64u);
	AppendDmaFill(multi_cmd, dma_page0, 0x778899AAu, 64u);
	AppendDmaFill(multi_cmd, dma_page1, 0xBBCCDDEEu, 64u);
	gpu.Submit(multi_cmd);
	gpu.WaitForIdle();

	buffers.ReadMemory(dma_src, 64u, false, false);
	buffers.ReadMemory(dma_dst, 64u, false, false);
	buffers.ReadMemory(dma_page0, 64u, false, false);
	buffers.ReadMemory(dma_page1, 64u, false, false);

	uint32_t a_val = 0, src_val = 0, dst_val = 0, p0_val = 0, p1_val = 0;
	uint64_t bnd_val = 0;
	std::memcpy(&a_val, reinterpret_cast<const void*>(data_a), sizeof(a_val));
	std::memcpy(&bnd_val, reinterpret_cast<const void*>(boundary), sizeof(bnd_val));
	std::memcpy(&src_val, reinterpret_cast<const void*>(dma_src), sizeof(src_val));
	std::memcpy(&dst_val, reinterpret_cast<const void*>(dma_dst), sizeof(dst_val));
	std::memcpy(&p0_val, reinterpret_cast<const void*>(dma_page0), sizeof(p0_val));
	std::memcpy(&p1_val, reinterpret_cast<const void*>(dma_page1), sizeof(p1_val));
	Require(a_val == 0x22222222u, "multiple overlapping WRITE_DATA did not preserve latest value");
	Require(bnd_val == 0xFEDCBA9876543210ull, "page-boundary WRITE_DATA did not preserve exact bytes");
	Require(src_val == 0x33445566u, "DMA_DATA fill did not return exact bytes");
	Require(dst_val == 0x33445566u, "DMA_DATA copy did not return exact bytes");
	Require(p0_val == 0x778899AAu, "DMA_DATA page0 fill did not return exact bytes");
	Require(p1_val == 0xBBCCDDEEu, "DMA_DATA page1 fill did not return exact bytes");

	renderer.UnmapMemory(dma_page0, 0x2000u);
	std::vector<uint32_t> remap_cmd;
	AppendDmaFill(remap_cmd, dma_page0, 0x13572468u, 64u);
	gpu.Submit(remap_cmd);
	gpu.WaitForIdle();
	buffers.ReadMemory(dma_page0, 64u, false, false);
	uint32_t remapped_val = 0;
	std::memcpy(&remapped_val, reinterpret_cast<const void*>(dma_page0), sizeof(remapped_val));
	Require(remapped_val == 0x13572468u, "remapped range returned stale bytes");
}

void TestReplayAfterReadbackPageSpan(RenderContext& renderer) {
	auto&              gpu     = renderer.GetGpu();
	auto&              buffers = renderer.GetBufferCache();
	constexpr uint64_t Block   = 0x10000u;
	constexpr uint64_t Mapped  = 2u * Block;
	void*              guest   = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Mapped, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for readback replay test");
	std::memset(guest, 0, Mapped);
	const auto raw  = reinterpret_cast<uint64_t>(guest);
	const auto page = (raw + Block - 1u) / Block * Block;
	ScopeExit  unmap {[&] {
		gpu.WaitForIdle();
		renderer.UnmapMemory(raw, Mapped);
		gpu.WaitForIdle();
		(void)sceKernelMunmap(raw, Mapped);
	}};

	const auto write_gpu = [&](uint32_t pattern, bool flush) {
		gpu.SendCommandSync([&] {
			(void)buffers.ObtainRange(page, 64u, true, true);
			buffers.FillBuffer(page, 64u, pattern, false);
			if (flush) {
				renderer.GetCommandScheduler().Flush();
			}
		});
		Require(buffers.IsRegionGpuModified(page, TRACKER_PAGE_SIZE),
		        "GPU fill did not mark the page GPU-modified");
	};

	{
		write_gpu(0xCAFEBABEu, false);

		BufferCache::AllowReplayAfterReadback(0);
		buffers.ReadMemory(page + 128u, 1u, false, true);

		uint64_t       begin  = 0;
		uint64_t       end    = 0;
		const uint8_t* copied = nullptr;
		const bool     ok     = BufferCache::TakeReplayAfterReadback(&begin, &end, &copied);
		buffers.WaitReadbackRelease();
		Require(ok && copied == nullptr && begin == page && end == page + TRACKER_PAGE_SIZE,
		        "uncopied readback replay did not publish the full downloaded page span");

		uint32_t val = 0;
		std::memcpy(&val, reinterpret_cast<const void*>(page), sizeof(val));
		Require(val == 0xCAFEBABEu, "uncopied readback did not publish the downloaded page data");
	}

	{
		write_gpu(0xA1B2C3D4u, true);

		BufferCache::AllowReplayAfterReadback(4);
		buffers.ReadMemory(page + 128u, 1u, false, true);

		uint64_t       begin  = 0;
		uint64_t       end    = 0;
		const uint8_t* copied = nullptr;
		const bool     ok     = BufferCache::TakeReplayAfterReadback(&begin, &end, &copied);
		buffers.WaitReadbackRelease();
		Require(ok && copied == nullptr && begin == page && end == page + TRACKER_PAGE_SIZE,
		        "copy-queue false-sharing replay did not publish the full downloaded page span");

		uint32_t val = 0;
		std::memcpy(&val, reinterpret_cast<const void*>(page), sizeof(val));
		Require(val == 0xA1B2C3D4u, "copy-queue false-sharing readback did not publish the downloaded page data");
	}

	{
		write_gpu(0x12345678u, true);

		BufferCache::AllowReplayAfterReadback(4);
		buffers.ReadMemory(page, 1u, false, true);

		uint64_t       begin  = 0;
		uint64_t       end    = 0;
		const uint8_t* copied = nullptr;
		const bool     ok     = BufferCache::TakeReplayAfterReadback(&begin, &end, &copied);
		buffers.WaitReadbackRelease();
		Require(ok, "copy-queue scalar load replay did not publish after readback");
		if (copied != nullptr) {
			uint32_t val = 0;
			std::memcpy(&val, copied, sizeof(val));
			Require(begin == page && end == page + 4u && val == 0x12345678u,
			        "copied scalar load snapshot had unexpected span or value");
		} else {
			Require(begin == page && end == page + TRACKER_PAGE_SIZE,
			        "uncopied scalar load fallback did not publish the full page span");
		}
	}
}

void PrintStats(const char* name, std::vector<double> samples, int ok) {
	double total = 0.0;
	for (double v : samples) {
		total += v;
	}
	std::sort(samples.begin(), samples.end());
	auto pct = [&](double p) {
		return samples[static_cast<size_t>(p * static_cast<double>(samples.size() - 1))];
	};
	std::printf("BENCH %s count=%zu ok=%d total_ms=%.3f median_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f\n",
	            name, samples.size(), ok, total, pct(0.50), pct(0.95), pct(0.99), samples.back());
}

void RunProductionBench(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x40000;
	auto* base = static_cast<uint8_t*>(
	    GuestArena::GuestArenaAllocate_nid_postfix(GuestBytes, 0x10000));
	Require(base != nullptr, "could not allocate guest memory for benchmark");
	GuestArena::GuestArenaCommit_nid_postfix(base, GuestBytes, 0x04, GuestBytes);
	std::memset(base, 0, GuestBytes);

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	auto& gpu = renderer.GetGpu();
	Require(gpu.Pipelined(), "benchmark requires KYTY_GPU_PIPELINE=1");

	constexpr int Iterations = 25;
	constexpr int SlowMs     = 15;

	{
		std::vector<double> samples;
		int                 ok = 0;
		for (int it = 0; it < Iterations; it++) {
			gpu.WaitForIdle();
			const auto            first = gpu.NextSequence();
			std::binary_semaphore gate1 {0};
			std::binary_semaphore entered1 {0};
			std::atomic<bool>     woke {false};

			gpu.SendCommand([&] {
				entered1.release();
				gate1.acquire();
			});
			Require(entered1.try_acquire_for(std::chrono::seconds(5)),
			        "bench executor did not enter gate1");
			gpu.SendCommand([&] {
				std::this_thread::sleep_for(std::chrono::milliseconds(SlowMs));
			});
			Require(WaitUntil([&] { return gpu.PendingCommands() == 0; }, 5000),
			        "bench command processor did not dequeue slow op");
			std::thread waiter([&] {
				gpu.WaitForExecution(first);
				woke.store(true, std::memory_order_release);
			});
			Require(WaitForExecutionWaiter(gpu, 5000), "bench execution waiter did not park");

			const auto t0 = Common::SteadyNs();
			gate1.release();
			const bool in_time = WaitUntil([&] { return woke.load(std::memory_order_acquire); }, 2000);
			const auto t1      = Common::SteadyNs();
			waiter.join();
			gpu.WaitForIdle();
			if (in_time) {
				ok++;
			}
			samples.push_back(static_cast<double>(t1 - t0) / 1e6);
		}
		PrintStats("prod_wakeup", samples, ok);
	}

	{
		constexpr uint64_t N = 5'000'000;
		Common::ProgressCounter c1;
		const auto a0 = Common::SteadyNs();
		for (uint64_t i = 1; i <= N; i++) {
			c1.Publish(i);
		}
		const auto a1 = Common::SteadyNs();
		Common::ProgressCounter c2;
		const auto b0 = Common::SteadyNs();
		for (uint64_t i = 1; i <= N; i++) {
			c2.Advance(i);
		}
		const auto b1 = Common::SteadyNs();
		std::printf("BENCH no_waiter_overhead publish_ns=%.2f advance_ns=%.2f delta_ns=%.2f\n",
		            static_cast<double>(a1 - a0) / static_cast<double>(N),
		            static_cast<double>(b1 - b0) / static_cast<double>(N),
		            static_cast<double>((b1 - b0) - (a1 - a0)) / static_cast<double>(N));
	}

	gpu.WaitForIdle();
	renderer.ShutdownGpu();
	GuestArena::GuestArenaRelease_nid_postfix(base, GuestBytes);
}

void TestDirectNonCpReleaseAndGpuReDirty(RenderContext& renderer);
void TestUrgentCommandsDuringGpuWait(RenderContext& renderer);
void TestConcurrentOffThreadReadbackQueue(RenderContext& renderer, GraphicContext& graphics);
void TestCoalescedIdleBufferFlush(RenderContext& renderer, uint64_t base_addr);
void TestRewindFlushDeferral(RenderContext& renderer, uint64_t base_addr);
void TestRewindPolling(RenderContext& renderer, uint64_t base_addr);

void TestPipelinedOrderedReadbacks(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x40000;
	auto* base = static_cast<uint8_t*>(
	    GuestArena::GuestArenaAllocate_nid_postfix(GuestBytes, 0x10000));
	Require(base != nullptr, "could not allocate guest memory for ordered readback test");
	GuestArena::GuestArenaCommit_nid_postfix(base, GuestBytes, 0x04, GuestBytes);
	std::memset(base, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(base);

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	Require(renderer.GetGpu().Pipelined(), "ordered readback test requires KYTY_GPU_PIPELINE=1");

	TestImmediateRetirementWakeup(renderer);
	TestCrossQueueTransitiveOrder(renderer, base_addr);
	TestOverlappingBoundaryDmaAndRemap(renderer, base_addr);
	TestReplayAfterReadbackPageSpan(renderer);
	TestDirectNonCpReleaseAndGpuReDirty(renderer);
	TestUrgentCommandsDuringGpuWait(renderer);
	TestConcurrentOffThreadReadbackQueue(renderer, graphics);
	TestCoalescedIdleBufferFlush(renderer, base_addr);
	TestRewindFlushDeferral(renderer, base_addr);
	TestRewindPolling(renderer, base_addr);

	renderer.GetGpu().WaitForIdle();
	renderer.ShutdownGpu();
	GuestArena::GuestArenaRelease_nid_postfix(base, GuestBytes);
}

}

extern "C" int RunKytyOrderedReadbackTest(bool bench) {
	try {
		if (!bench) {
			TestProgressCounterAudit();
			TestRewindPollingBudget();
		}
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "kyty_shim_ordered_readback: %s, no usable Vulkan device (%s)\n",
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (bench) {
			RunProductionBench(gpu.graphics);
			return 0;
		}
		TestPipelinedOrderedReadbacks(gpu.graphics);
		std::printf("kyty_shim_ordered_readback: ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "kyty_shim_ordered_readback: FAILED: %s\n", e.what());
		return 1;
	}
}

namespace {

void TestDirectNonCpReleaseAndGpuReDirty(RenderContext& renderer) {
	constexpr uint64_t GuestBytes = 0x40000;
	void*              guest      = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) == 0 && guest != nullptr,
	        "could not allocate guest memory for direct readback test");
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);
	auto&      gpu       = renderer.GetGpu();
	ScopeExit  unmap {[&] {
		gpu.WaitForIdle();
		renderer.UnmapMemory(base_addr, GuestBytes);
		gpu.WaitForIdle();
		(void)sceKernelMunmap(base_addr, GuestBytes);
	}};
	auto&      cache     = renderer.GetBufferCache();
	const auto addr1 = base_addr + 0x20000;
	const auto addr2 = base_addr + 0x24000;

	gpu.SendCommandSync([&] {
		(void)cache.ObtainRange(addr1, 4096, true);
		renderer.GetCommandScheduler().Flush();
	});
	Require(cache.IsRegionGpuModified(addr1, 4096), "addr1 should be GPU-modified after write ObtainRange");
	cache.InvalidateMemory(addr1, 4, true);
	Require(!cache.IsRegionGpuModified(addr1, 4), "direct non-CP release should clear GPU-modified state");

	std::atomic<bool> stop_writers {false};
	std::thread       writer([&] {
		while (!stop_writers.load(std::memory_order_acquire)) {
			gpu.SendCommandSync([&] {
				(void)cache.ObtainRange(addr2, 4096, true);
				renderer.GetCommandScheduler().Flush();
			});
		}
	});
	for (int iter = 0; iter < 32; ++iter) {
		cache.InvalidateMemory(addr2, 4, true);
	}
	stop_writers.store(true, std::memory_order_release);
	writer.join();
	gpu.WaitForIdle();
	cache.InvalidateMemory(addr2, 4096, true);
	Require(!cache.IsRegionGpuModified(addr2, 4096), "final invalidate should leave range clean");
}

void TestUrgentCommandsDuringGpuWait(RenderContext& renderer) {
	auto&                    gpu = renderer.GetGpu();
	auto&                    dev = renderer.GetGraphics().device;
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;
	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;
	vk::Semaphore wait_sem = nullptr;
	Require(dev.createSemaphore(&create_info, nullptr, &wait_sem) == vk::Result::eSuccess,
	        "could not create timeline semaphore for urgent wait test");

	std::binary_semaphore entered {0};
	std::atomic<bool>     urgent_ran {false};
	std::atomic<bool>     signaled {false};
	const auto            signal_sem = [&] {
		if (!signaled.exchange(true, std::memory_order_acq_rel)) {
			vk::SemaphoreSignalInfo sig {};
			sig.semaphore = wait_sem;
			sig.value     = 1;
			(void)dev.signalSemaphore(&sig);
		}
	};
	std::thread watchdog([&] {
		std::this_thread::sleep_for(std::chrono::seconds(3));
		signal_sem();
	});
	ScopeExit cleanup {[&] {
		signal_sem();
		if (watchdog.joinable()) {
			watchdog.join();
		}
		gpu.WaitForIdle();
		dev.destroySemaphore(wait_sem, nullptr);
	}};

	gpu.SendCommand([&] {
		auto&      scheduler = renderer.GetCommandScheduler();
		SubmitInfo submit {};
		submit.AddWait(wait_sem, 1);
		scheduler.Flush(submit);
		entered.release();
		scheduler.Finish();
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "executor did not enter Finish wait");
	std::this_thread::sleep_for(std::chrono::milliseconds(10));
	bool recording_during_wait = false;
	gpu.SendUrgentCommandSync(
	    [&] {
		    recording_during_wait = renderer.GetCommandScheduler().Recording();
		    if (recording_during_wait) {
			    (void)renderer.GetCommandScheduler().Current();
		    }
		    urgent_ran.store(true, std::memory_order_release);
	    },
	    false);
	Require(recording_during_wait, "command buffer must stay open during urgent wait polling");
	const bool ran_before_signal =
	    urgent_ran.load(std::memory_order_acquire) && !signaled.load(std::memory_order_acquire);
	signal_sem();
	gpu.WaitForIdle();
	Require(ran_before_signal, "urgent command stalled behind Finish GPU wait");
}

void TestConcurrentOffThreadReadbackQueue(RenderContext& renderer, GraphicContext& graphics) {
	if (!graphics.readback_queue) {
		return;
	}
	constexpr size_t   ReaderThreads = 4;
	constexpr size_t   PageCount     = ReaderThreads + 2;
	constexpr uint64_t GuestBytes    = 0x40000;
	void*              guest         = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) == 0 && guest != nullptr,
	        "concurrent readback queue: map flexible guest memory");
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);
	auto&      gpu       = renderer.GetGpu();
	auto&      buffers   = renderer.GetBufferCache();
	ScopeExit  cleanup {[&] {
		gpu.WaitForIdle();
		renderer.UnmapMemory(base_addr, GuestBytes);
		gpu.WaitForIdle();
		(void)sceKernelMunmap(base_addr, GuestBytes);
	}};

	std::array<uint64_t, PageCount> pages {};
	for (size_t i = 0; i < PageCount; ++i) {
		pages[i] = base_addr + (uint64_t {i} + 1u) * 0x4000u;
	}
	for (uint32_t round = 0; round < 8u; ++round) {
		std::vector<uint32_t> cmd;
		for (size_t i = 0; i < PageCount; ++i) {
			const uint32_t pattern = 0x20000000u + (round << 8u) + static_cast<uint32_t>(i);
			AppendDmaFill(cmd, pages[i], pattern, 64u);
		}
		gpu.Submit(cmd);
		gpu.WaitForIdle();

		std::barrier           start_barrier(static_cast<std::ptrdiff_t>(ReaderThreads) + 1);
		std::atomic<bool>      ok {true};
		std::vector<std::thread> readers;
		readers.reserve(ReaderThreads);
		for (size_t tid = 0; tid < ReaderThreads; ++tid) {
			readers.emplace_back([&, tid] {
				start_barrier.arrive_and_wait();
				buffers.ReadMemory(pages[tid], 64u, false, false);
				uint32_t value = 0;
				std::memcpy(&value, reinterpret_cast<const void*>(pages[tid]), sizeof(value));
				const uint32_t expected = 0x20000000u + (round << 8u) + static_cast<uint32_t>(tid);
				if (value != expected) {
					ok.store(false, std::memory_order_release);
				}
			});
		}
		start_barrier.arrive_and_wait();
		gpu.SendCommandSync([&] {
			buffers.ReadMemory(pages[ReaderThreads], 64u, false, false);
			BufferCacheTestAccess::WaitReadbackQueueCopies(buffers);
		});
		for (auto& reader: readers) {
			reader.join();
		}
		buffers.ReadMemory(pages[ReaderThreads + 1], 64u, false, false);
		uint32_t gpu_read = 0;
		uint32_t last_read = 0;
		std::memcpy(&gpu_read, reinterpret_cast<const void*>(pages[ReaderThreads]), sizeof(gpu_read));
		std::memcpy(&last_read, reinterpret_cast<const void*>(pages[ReaderThreads + 1]), sizeof(last_read));
		Require(ok.load(std::memory_order_acquire),
		        "concurrent readback queue: parallel off-thread readers read exact GPU-written values");
		Require(gpu_read == 0x20000000u + (round << 8u) + static_cast<uint32_t>(ReaderThreads),
		        "concurrent readback queue: GPU-thread DownloadOnReadbackQueue read exact value");
		Require(last_read == 0x20000000u + (round << 8u) + static_cast<uint32_t>(ReaderThreads + 1),
		        "concurrent readback queue: trailing page read exact value after WaitReadbackQueueCopies");
	}

	const uint64_t join_pair   = base_addr + 0x20000u;
	const uint64_t join_single = base_addr + 0x28000u;
	const uint64_t gpu_direct  = base_addr + 0x30000u;
	auto&          scheduler   = renderer.GetCommandScheduler();
	const std::vector<uint8_t> zeros(0x2000u, 0u);
	for (uint32_t round = 0; round < 8u; ++round) {
		const uint32_t pair_lo    = 0x30000000u + (round << 8u) + 1u;
		const uint32_t pair_hi    = 0x30000000u + (round << 8u) + 2u;
		const uint32_t single     = 0x30000000u + (round << 8u) + 3u;
		const uint32_t direct_val = 0x30000000u + (round << 8u) + 4u;
		Libs::LibKernel::Memory::WriteBacking(join_pair, zeros.data(), 0x2000u);
		Libs::LibKernel::Memory::WriteBacking(join_single, zeros.data(), 0x1000u);
		Libs::LibKernel::Memory::WriteBacking(gpu_direct, zeros.data(), 0x1000u);
		gpu.SendCommandSync([&] {
			auto [buf0, off0] = buffers.ObtainRange(join_pair, 64u, true);
			buf0->Fill(off0, 64u, pair_lo);
			auto [buf1, off1] = buffers.ObtainRange(join_pair + 0x1000u, 64u, true);
			buf1->Fill(off1, 64u, pair_hi);
			auto [buf2, off2] = buffers.ObtainRange(join_single, 64u, true);
			buf2->Fill(off2, 64u, single);
			auto [buf3, off3] = buffers.ObtainRange(gpu_direct, 64u, true);
			buf3->Fill(off3, 64u, direct_val);
			buffers.CommitWriteTicks();
			const auto fill_tick = scheduler.CurrentTick();
			scheduler.Flush();
			while (scheduler.SubmittedTick() < fill_tick) {
				std::this_thread::yield();
			}
		});

		std::barrier             start_barrier(static_cast<std::ptrdiff_t>(ReaderThreads));
		std::atomic<bool>        ok {true};
		std::vector<std::thread> readers;
		readers.reserve(ReaderThreads);
		for (size_t tid = 0; tid < ReaderThreads; ++tid) {
			readers.emplace_back([&] {
				start_barrier.arrive_and_wait();
				buffers.ReadMemory(join_pair, 0x2000u, false, true);
				uint32_t v0 = 0;
				uint32_t v1 = 0;
				std::memcpy(&v0, reinterpret_cast<const void*>(join_pair), sizeof(v0));
				std::memcpy(&v1, reinterpret_cast<const void*>(join_pair + 0x1000u), sizeof(v1));
				buffers.ReadMemory(join_single, 1u, false, true);
				uint32_t v2 = 0;
				std::memcpy(&v2, reinterpret_cast<const void*>(join_single), sizeof(v2));
				if (v0 != pair_lo || v1 != pair_hi || v2 != single) {
					ok.store(false, std::memory_order_release);
				}
			});
		}
		for (auto& reader: readers) {
			reader.join();
		}
		gpu.SendCommandSync([&] {
			buffers.ReadMemory(gpu_direct, 64u, false, false);
		});
		uint32_t direct_read = 0;
		std::memcpy(&direct_read, reinterpret_cast<const void*>(gpu_direct), sizeof(direct_read));
		Require(ok.load(std::memory_order_acquire),
		        "concurrent readback queue: shared guest-fault join readers observed exact GPU-written values");
		Require(direct_read == direct_val,
		        "concurrent readback queue: GPU-thread copy-queue readback observed exact GPU-written value");
	}
}

void TestCoalescedIdleBufferFlush(RenderContext& renderer, uint64_t base_addr) {
	constexpr size_t FlushCount = 136;
	auto&            gpu        = renderer.GetGpu();
	auto&            scheduler  = renderer.GetCommandScheduler();
	gpu.WaitForIdle();

	std::binary_semaphore gate {0};
	std::binary_semaphore entered {0};
	std::atomic<bool>     released {false};
	uint64_t              tick_before = 0;
	std::array<std::vector<uint32_t>, FlushCount> cmds;
	std::vector<uint32_t> single_cmd;
	ScopeExit             cleanup {[&] {
		if (!released.exchange(true, std::memory_order_acq_rel)) {
			gate.release();
		}
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		tick_before = scheduler.CurrentTick();
		entered.release();
		gate.acquire();
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)),
	        "coalesce flush: executor did not enter gate");

	for (size_t i = 0; i < FlushCount; ++i) {
		const uint64_t data_addr  = base_addr + 0x20000u + i * 64u;
		const uint64_t label_addr = base_addr + 0x30000u + i * sizeof(uint64_t);
		std::memset(reinterpret_cast<void*>(label_addr), 0, sizeof(uint64_t));
		AppendDmaFill(cmds[i], data_addr, 0x55000000u + static_cast<uint32_t>(i), 64u);
		AppendReleaseMem64(cmds[i], label_addr, 0x4400000000000000ull | (i + 1u));
		const auto seq_before = gpu.LatestFlushSequence();
		gpu.Submit(cmds[i]);
		Require(WaitUntil([&] { return gpu.LatestFlushSequence() > seq_before; }, 5000),
		        "coalesce flush: command processor did not emit idle BufferFlush");
	}

	released.store(true, std::memory_order_release);
	gate.release();

	const auto wait_submitted = [&] {
		const auto tick = scheduler.CurrentTick();
		scheduler.Wait(tick - 1);
		scheduler.DrainPriorityOperations();
		return tick;
	};
	const auto published_label = [&](uint64_t address, uint64_t expected) {
		if (scheduler.HasPendingGuestOperations(address, sizeof(expected)) ||
		    !renderer.GetBufferCache().NoGpuBytesNow(address, sizeof(expected))) return false;
		uint64_t value = 0;
		std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
		return value == expected;
	};
	gpu.WaitForIdle();
	bool labels_landed = true;
	uint64_t tick_after = 0;
	gpu.SendCommandSync([&] {
		tick_after = wait_submitted();
		for (size_t i = 0; i < FlushCount; ++i) {
			labels_landed &= published_label(base_addr + 0x30000u + i * sizeof(uint64_t),
			                                 0x4400000000000000ull | (i + 1u));
		}
	});
	Require(labels_landed, "coalesce flush: trailing RELEASE_MEM labels did not publish without deadlock");

	const uint64_t flushes_executed = tick_after - tick_before;
	Require(flushes_executed < FlushCount, "coalesce flush: back-to-back idle flushes did not coalesce");
	Require(flushes_executed >= 2u, "coalesce flush: MaxCoalescedFlushes bound did not cap burst");

	const uint64_t idle_label = base_addr + 0x38000u;
	std::memset(reinterpret_cast<void*>(idle_label), 0, sizeof(uint64_t));
	AppendDmaFill(single_cmd, base_addr + 0x28000u, 0x77778888u, 64u);
	AppendReleaseMem64(single_cmd, idle_label, 0x9988776655443322ull);
	gpu.Submit(single_cmd);
	gpu.WaitForIdle();
	bool single_landed = false;
	gpu.SendCommandSync([&] {
		single_landed = wait_submitted() > tick_after && published_label(idle_label, 0x9988776655443322ull);
	});
	Require(single_landed, "coalesce flush: uncontested single idle submission stalled without flushing");
}

void TestRewindFlushDeferral(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu          = renderer.GetGpu();
	auto&      scheduler    = renderer.GetCommandScheduler();
	const auto scratch_addr = base_addr + 0x18000u;
	const auto align_addr   = base_addr + 0x18200u;

	const auto label_eq = [&](uint64_t address, uint64_t expected, uint64_t tick_before) {
		if (scheduler.CurrentTick() == tick_before ||
		    scheduler.HasPendingGuestOperations(address, sizeof(expected))) {
			return false;
		}
		uint64_t value = 0;
		std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
		return value == expected;
	};

	std::vector<uint32_t> align_cmd;
	AppendWriteData32(align_cmd, align_addr, 0xaaaa0001u);
	const auto align_to_gfx = [&] {
		gpu.WaitForIdle();
		gpu.SubmitCompute(0x20, align_cmd);
		gpu.WaitForIdle();
	};

	{
		align_to_gfx();
		const auto label_a = base_addr + 0x18800u;
		const auto out_a   = base_addr + 0x18808u;
		const auto label_b = base_addr + 0x18810u;
		std::memset(reinterpret_cast<void*>(label_a), 0, 24u);

		std::vector<uint32_t> cmd_a;
		AppendDmaFill(cmd_a, scratch_addr, 0x11001100u, 64u);
		AppendReleaseMem64(cmd_a, label_a, 0xa1a1a1a100000001ull);
		const size_t ctrl_a_idx = cmd_a.size() + 1u;
		cmd_a.push_back(KYTY_PM4(2, Pm4::IT_REWIND, 0));
		cmd_a.push_back(0u);
		AppendWriteData32(cmd_a, out_a, 0x1111aaaau);

		std::vector<uint32_t> cmd_b;
		AppendDmaFill(cmd_b, scratch_addr + 64u, 0x22002200u, 64u);
		AppendReleaseMem64(cmd_b, label_b, 0xb2b2b2b200000002ull);

		bool held = false;
		ScopeExit cleanup {[&] {
			if (held) gpu.ReleaseSubmissions();
			std::atomic_ref<uint32_t>(cmd_a[ctrl_a_idx]).store(0x80000000u, std::memory_order_release);
			gpu.WaitForIdle();
		}};
		Require(gpu.HoldSubmissions(5000), "rewind defer case 1: failed to hold submissions");
		held                    = true;
		const auto flush_before = gpu.LatestFlushSequence();
		const auto tick_before  = scheduler.CurrentTick();
		gpu.Submit(cmd_a);
		gpu.SubmitCompute(0x20, cmd_b);
		held = false;
		gpu.ReleaseSubmissions();

		Require(WaitUntil([&] { return gpu.LatestFlushSequence() > flush_before; }, 5000),
		        "rewind defer case 1: merged flush did not happen");
		const bool landed = WaitUntil(
		    [&] {
			    return label_eq(label_a, 0xa1a1a1a100000001ull, tick_before) &&
			           label_eq(label_b, 0xb2b2b2b200000002ull, tick_before);
		    },
		    5000);
		Require(landed, "rewind defer case 1: pre-rewind and cross-queue labels did not land");
		Require(scheduler.CurrentTick() - tick_before == 1u,
		        "rewind defer case 1: blocked IT_REWIND with ready second queue did not coalesce into 1 flush");

		std::atomic_ref<uint32_t>(cmd_a[ctrl_a_idx]).store(0x80000000u, std::memory_order_release);
		SettleLabels(renderer);
		uint32_t val_a = 0;
		std::memcpy(&val_a, reinterpret_cast<const void*>(out_a), sizeof(val_a));
		Require(val_a == 0x1111aaaau, "rewind defer case 1: post-rewind write did not complete after release");
	}

	{
		gpu.WaitForIdle();
		const auto label_1 = base_addr + 0x19000u;
		const auto out_1   = base_addr + 0x19008u;
		const auto out_2   = base_addr + 0x19010u;
		std::memset(reinterpret_cast<void*>(label_1), 0, 24u);

		std::vector<uint32_t> cmd_1;
		AppendDmaFill(cmd_1, scratch_addr, 0x33003300u, 64u);
		AppendReleaseMem64(cmd_1, label_1, 0xc3c3c3c300000003ull);
		const size_t ctrl_1_idx = cmd_1.size() + 1u;
		cmd_1.push_back(KYTY_PM4(2, Pm4::IT_REWIND, 0));
		cmd_1.push_back(0u);
		AppendWriteData32(cmd_1, out_1, 0x2222bbbbu);

		std::vector<uint32_t> cmd_2;
		AppendWriteData32(cmd_2, out_2, 0x3333ccccu);

		bool held = false;
		ScopeExit cleanup {[&] {
			if (held) gpu.ReleaseSubmissions();
			std::atomic_ref<uint32_t>(cmd_1[ctrl_1_idx]).store(0x80000000u, std::memory_order_release);
			gpu.WaitForIdle();
		}};
		Require(gpu.HoldSubmissions(5000), "rewind defer case 2: failed to hold submissions");
		held                    = true;
		const auto flush_before = gpu.LatestFlushSequence();
		const auto tick_before  = scheduler.CurrentTick();
		gpu.Submit(cmd_1);
		gpu.Submit(cmd_2);
		held = false;
		gpu.ReleaseSubmissions();

		Require(WaitUntil([&] { return gpu.LatestFlushSequence() > flush_before; }, 5000),
		        "rewind defer case 2: blocked submission with same-queue successor suppressed flush");
		const bool label_landed = WaitUntil(
		    [&] { return label_eq(label_1, 0xc3c3c3c300000003ull, tick_before); }, 5000);
		Require(label_landed, "rewind defer case 2: same-queue successor blocked pre-rewind label publication");

		std::atomic_ref<uint32_t>(cmd_1[ctrl_1_idx]).store(0x80000000u, std::memory_order_release);
		SettleLabels(renderer);
		uint32_t val_1 = 0;
		uint32_t val_2 = 0;
		std::memcpy(&val_1, reinterpret_cast<const void*>(out_1), sizeof(val_1));
		std::memcpy(&val_2, reinterpret_cast<const void*>(out_2), sizeof(val_2));
		Require(val_1 == 0x2222bbbbu && val_2 == 0x3333ccccu,
		        "rewind defer case 2: queued same-queue submissions did not finish after release");
	}

	{
		align_to_gfx();
		const auto label_q0 = base_addr + 0x19800u;
		const auto out_q0   = base_addr + 0x19808u;
		std::memset(reinterpret_cast<void*>(label_q0), 0, 16u);

		std::vector<uint32_t> cmd_q0;
		AppendDmaFill(cmd_q0, scratch_addr, 0x44004400u, 64u);
		AppendReleaseMem64(cmd_q0, label_q0, 0xd4d4d4d400000004ull);
		const size_t ctrl_q0_idx = cmd_q0.size() + 1u;
		cmd_q0.push_back(KYTY_PM4(2, Pm4::IT_REWIND, 0));
		cmd_q0.push_back(0u);
		AppendWriteData32(cmd_q0, out_q0, 0x4444ddddu);

		std::vector<uint32_t> cmd_q1;
		AppendDmaFill(cmd_q1, scratch_addr + 128u, 0x55005500u, 64u);

		bool held = false;
		ScopeExit cleanup {[&] {
			if (held) gpu.ReleaseSubmissions();
			std::atomic_ref<uint32_t>(cmd_q0[ctrl_q0_idx]).store(0x80000000u, std::memory_order_release);
			gpu.WaitForIdle();
		}};
		Require(gpu.HoldSubmissions(5000), "rewind defer case 3: failed to hold submissions");
		held                    = true;
		const auto flush_before = gpu.LatestFlushSequence();
		const auto tick_before  = scheduler.CurrentTick();
		gpu.Submit(cmd_q0);
		for (uint32_t i = 0; i < 260u; ++i) {
			gpu.SubmitCompute(0x20, cmd_q1);
		}
		held = false;
		gpu.ReleaseSubmissions();

		Require(WaitUntil([&] { return gpu.LatestFlushSequence() > flush_before; }, 5000),
		        "rewind defer case 3: sustained second queue suppressed flush indefinitely");
		const bool q0_label_landed = WaitUntil(
		    [&] { return label_eq(label_q0, 0xd4d4d4d400000004ull, tick_before); }, 5000);
		Require(q0_label_landed, "rewind defer case 3: pre-rewind label stalled under sustained second-queue work");

		Require(WaitUntil([&] { return scheduler.CurrentTick() - tick_before >= 2u; }, 5000),
		        "rewind defer case 3: no batch was flushed before the second queue drained");
		std::atomic_ref<uint32_t>(cmd_q0[ctrl_q0_idx]).store(0x80000000u, std::memory_order_release);
		SettleLabels(renderer);
		uint32_t val_q0 = 0;
		std::memcpy(&val_q0, reinterpret_cast<const void*>(out_q0), sizeof(val_q0));
		Require(val_q0 == 0x4444ddddu, "rewind defer case 3: blocked IT_REWIND write failed after release");
	}
}

void TestRewindPolling(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu       = renderer.GetGpu();
	auto&      scheduler = renderer.GetCommandScheduler();
	const auto out_a     = base_addr + 0x1b000u;
	const auto out_b     = out_a + sizeof(uint32_t);
	const auto compute   = out_a + sizeof(uint64_t);
	constexpr uint64_t ComputeValue = 0x13572460u;

	std::vector<uint32_t> words {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u};
	AppendWriteData32(words, out_a, 0xfeed0001u);
	const size_t second_control = words.size() + 1u;
	words.push_back(KYTY_PM4(2, Pm4::IT_REWIND, 0));
	words.push_back(0u);
	AppendWriteData32(words, out_b, 0xbeef5678u);
	std::vector<uint32_t> compute_words;
	AppendReleaseMem64(compute_words, compute, ComputeValue);

	const auto release = [&](size_t index) {
		std::atomic_ref<uint32_t>(words[index]).store(0x80000000u, std::memory_order_release);
	};
	const auto blocked = [&](size_t index) {
		GuestGpu::BlockedWait waits[2];
		const auto count = gpu.BlockedWaits(waits, std::size(waits));
		return std::any_of(waits, waits + count, [&](const auto& wait) {
			return wait.address == reinterpret_cast<uint64_t>(&words[index]);
		});
	};
	ScopeExit cleanup {[&] {
		release(1u);
		release(second_control);
		gpu.WaitForIdle();
	}};

	gpu.Submit(words);
	Require(WaitUntil([&] { return blocked(1u); }, 5000), "first invalid REWIND did not suspend");
	const auto tick_before = scheduler.CurrentTick();
	gpu.SubmitCompute(0x20, compute_words);
	Require(WaitUntil([&] {
		if (scheduler.CurrentTick() == tick_before ||
		    scheduler.HasPendingGuestOperations(compute, sizeof(ComputeValue))) return false;
		uint64_t value = 0;
		std::memcpy(&value, reinterpret_cast<const void*>(compute), sizeof(value));
		return value == ComputeValue;
	}, 5000), "another queue did not publish its label while REWIND was blocked");

	release(1u);
	Require(WaitUntil([&] { return blocked(second_control); }, 5000), "second invalid REWIND did not suspend");
	release(second_control);
	SettleLabels(renderer);
	uint32_t first = 0;
	uint32_t second = 0;
	std::memcpy(&first, reinterpret_cast<const void*>(out_a), sizeof(first));
	std::memcpy(&second, reinterpret_cast<const void*>(out_b), sizeof(second));
	Require(first == 0xfeed0001u && second == 0xbeef5678u, "writes after the REWIND packets did not finish");
}

}
