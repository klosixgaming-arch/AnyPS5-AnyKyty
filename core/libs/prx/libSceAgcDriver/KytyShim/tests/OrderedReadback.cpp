#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/spscQueue.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
void TestRewindSpinAndDeferredFlush(RenderContext& renderer, uint64_t base_addr);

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
	TestRewindSpinAndDeferredFlush(renderer, base_addr);

	renderer.GetGpu().WaitForIdle();
	renderer.ShutdownGpu();
	GuestArena::GuestArenaRelease_nid_postfix(base, GuestBytes);
}

}

extern "C" int RunKytyOrderedReadbackTest(bool bench) {
	try {
		if (!bench) {
			TestProgressCounterAudit();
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

void TestRewindSpinAndDeferredFlush(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu    = renderer.GetGpu();
	const auto out_a  = base_addr + 0x18800;
	const auto out_b  = base_addr + 0x19800;
	const auto out_q1 = base_addr + 0x1a000;

	std::vector<uint32_t> cmd_a {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u};
	AppendWriteData32(cmd_a, out_a, 0xcafe1234u);
	auto* words_a = reinterpret_cast<uint32_t*>(base_addr + 0x18000);
	std::memcpy(words_a, cmd_a.data(), cmd_a.size() * sizeof(uint32_t));
	std::thread releaser_a([&] {
		std::this_thread::sleep_for(std::chrono::microseconds(10));
		std::atomic_ref<uint32_t>(words_a[1]).store(0x80000000u, std::memory_order_release);
	});
	ScopeExit join_a {[&] {
		std::atomic_ref<uint32_t>(words_a[1]).store(0x80000000u, std::memory_order_release);
		if (releaser_a.joinable()) releaser_a.join();
	}};
	gpu.Submit(std::span<const uint32_t>(words_a, cmd_a.size()));
	releaser_a.join();
	SettleLabels(renderer);
	uint32_t val_a = 0;
	std::memcpy(&val_a, reinterpret_cast<const void*>(out_a), sizeof(val_a));
	Require(val_a == 0xcafe1234u, "short-released IT_REWIND write did not land");

	std::vector<uint32_t> cmd_b {KYTY_PM4(2, Pm4::IT_REWIND, 0), 0u};
	AppendWriteData32(cmd_b, out_b, 0xbeef5678u);
	auto* words_b = reinterpret_cast<uint32_t*>(base_addr + 0x19000);
	std::memcpy(words_b, cmd_b.data(), cmd_b.size() * sizeof(uint32_t));
	ScopeExit release_b {[&] {
		std::atomic_ref<uint32_t>(words_b[1]).store(0x80000000u, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	std::vector<uint32_t> cmd_q1;
	AppendWriteData32(cmd_q1, out_q1, 0x13572468u);
	gpu.Submit(std::span<const uint32_t>(words_b, cmd_b.size()));
	gpu.SubmitCompute(0x20, cmd_q1);
	const bool q1_done = WaitUntil([&] {
		gpu.SendCommandSync([&] {
			auto& scheduler = renderer.GetCommandScheduler();
			scheduler.Wait(scheduler.CurrentTick());
			scheduler.DrainPriorityOperations();
		});
		uint32_t val_q1 = 0;
		std::memcpy(&val_q1, reinterpret_cast<const void*>(out_q1), sizeof(val_q1));
		return val_q1 == 0x13572468u;
	}, 5000);
	Require(q1_done, "compute queue did not complete while queue 0 waited on IT_REWIND");

	std::atomic_ref<uint32_t>(words_b[1]).store(0x80000000u, std::memory_order_release);
	SettleLabels(renderer);
	uint32_t val_b = 0;
	std::memcpy(&val_b, reinterpret_cast<const void*>(out_b), sizeof(val_b));
	Require(val_b == 0xbeef5678u, "queue 0 trailing write did not complete after releasing IT_REWIND");
}

}
