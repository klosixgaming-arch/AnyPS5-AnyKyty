#include "graphics/host_gpu/renderer/hostCopyQueue.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <semaphore>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::HostCopyQueue;

void Require(bool condition, const char* what) {
	if (condition) return;
	std::fprintf(stderr, "kyty_shim_host_copy_queue: FAILED: %s\n", what);
	std::exit(1);
}

struct Gate {
	std::binary_semaphore entered {0};
	std::binary_semaphore release {0};
	std::atomic<bool>     released {false};

	void Unlock() noexcept {
		if (!released.exchange(true, std::memory_order_acq_rel)) {
			release.release();
		}
	}
};

void WaitGate(void* context, uint64_t, uint64_t) {
	auto* gate = static_cast<Gate*>(context);
	gate->entered.release();
	gate->release.acquire();
}

void WaitForWakesWhileTrailingJobBlocks() {
	HostCopyQueue queue;
	Gate          first_gate;
	Gate          trailing_gate;
	std::array<uint8_t, 64> src {};
	std::array<uint8_t, 64> dst {};
	for (size_t i = 0; i < src.size(); ++i) {
		src[i] = static_cast<uint8_t>(i + 1u);
	}

	queue.Call(&WaitGate, &first_gate, 0, 0);
	const uint64_t first_job = queue.Flush();
	Require(first_job == 1u, "first gate job count");
	Require(first_gate.entered.try_acquire_for(std::chrono::seconds(2)), "first gate entered");

	queue.Copy(dst.data(), src.data(), src.size());
	const uint64_t copy_job = queue.Flush();
	Require(copy_job == 2u, "copy job count");

	queue.Call(&WaitGate, &trailing_gate, 0, 0);
	const uint64_t trailing_job = queue.Flush();
	Require(trailing_job == 3u, "trailing gate job count");

	std::binary_semaphore waiter_done {0};
	std::thread           waiter([&] {
		queue.WaitFor(copy_job);
		waiter_done.release();
	});

	std::this_thread::sleep_for(std::chrono::milliseconds(5));
	first_gate.Unlock();

	Require(trailing_gate.entered.try_acquire_for(std::chrono::seconds(2)), "trailing gate entered");
	const bool woke = waiter_done.try_acquire_for(std::chrono::milliseconds(500));
	trailing_gate.Unlock();
	waiter.join();

	Require(woke, "WaitFor did not wake when target batch completed while trailing job remained blocked");
	Require(std::memcmp(dst.data(), src.data(), src.size()) == 0, "copy payload mismatch");
}

void DrainWakesBeforeTrailingCallFinishes() {
	HostCopyQueue queue;
	Gate          first_gate;
	Gate          trailing_gate;
	std::array<uint8_t, 64> src {};
	std::array<uint8_t, 64> dst {};
	src.fill(0x5au);

	queue.Call(&WaitGate, &first_gate, 0, 0);
	Require(queue.Flush() == 1u, "drain first gate count");
	Require(first_gate.entered.try_acquire_for(std::chrono::seconds(2)), "drain first gate entered");

	queue.Copy(dst.data(), src.data(), src.size());
	Require(queue.Flush() == 2u, "drain copy count");

	queue.Call(&WaitGate, &trailing_gate, 0, 0);
	Require(queue.Flush() == 3u, "drain trailing gate count");

	std::atomic<bool> drain_finished {false};
	std::atomic<bool> timed_out {false};
	std::thread       driver([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
		first_gate.Unlock();
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
		while (!drain_finished.load(std::memory_order_acquire) &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		if (!drain_finished.load(std::memory_order_acquire)) {
			timed_out.store(true, std::memory_order_release);
		}
		trailing_gate.Unlock();
	});

	queue.Drain();
	drain_finished.store(true, std::memory_order_release);
	driver.join();

	Require(!timed_out.load(std::memory_order_acquire),
	        "Drain did not wake when source copies completed while trailing Call remained blocked");
	Require(std::memcmp(dst.data(), src.data(), src.size()) == 0, "drain copy payload mismatch");
}

void MultipleWaitersWakeWhileTrailingJobBlocks() {
	HostCopyQueue queue;
	Gate          first_gate;
	Gate          trailing_gate;
	std::array<uint8_t, 32> src1 {};
	std::array<uint8_t, 32> dst1 {};
	std::array<uint8_t, 32> src2 {};
	std::array<uint8_t, 32> dst2 {};
	src1.fill(0x11u);
	src2.fill(0x22u);

	queue.Call(&WaitGate, &first_gate, 0, 0);
	Require(queue.Flush() == 1u, "multi first gate count");
	Require(first_gate.entered.try_acquire_for(std::chrono::seconds(2)), "multi first gate entered");

	queue.Copy(dst1.data(), src1.data(), src1.size());
	const uint64_t target1 = queue.Flush();
	queue.Copy(dst2.data(), src2.data(), src2.size());
	const uint64_t target2 = queue.Flush();
	queue.Call(&WaitGate, &trailing_gate, 0, 0);
	Require(queue.Flush() == 4u, "multi trailing gate count");

	std::binary_semaphore woke1 {0};
	std::binary_semaphore woke2 {0};
	std::thread           t1([&] {
		queue.WaitFor(target1);
		woke1.release();
	});
	std::thread t2([&] {
		queue.WaitFor(target2);
		woke2.release();
	});

	std::this_thread::sleep_for(std::chrono::milliseconds(5));
	first_gate.Unlock();

	Require(trailing_gate.entered.try_acquire_for(std::chrono::seconds(2)), "multi trailing gate entered");
	const bool ok1 = woke1.try_acquire_for(std::chrono::milliseconds(500));
	const bool ok2 = woke2.try_acquire_for(std::chrono::milliseconds(500));
	trailing_gate.Unlock();
	t1.join();
	t2.join();

	Require(ok1 && ok2, "multiple WaitFor callers did not wake while trailing job remained blocked");
	Require(std::memcmp(dst1.data(), src1.data(), src1.size()) == 0, "multi copy 1 mismatch");
	Require(std::memcmp(dst2.data(), src2.data(), src2.size()) == 0, "multi copy 2 mismatch");
}

void CopyInlineDirectAndQueuedBoundaries() {
	HostCopyQueue queue;
	Gate          gate;
	queue.Call(&WaitGate, &gate, 0, 0);
	const uint64_t gate_job = queue.Flush();
	Require(gate_job == 1u, "inline gate job count");
	Require(gate.entered.try_acquire_for(std::chrono::seconds(2)), "inline gate entered");

	std::array<uint8_t, 16384> small_src {};
	std::array<uint8_t, 16384> small_dst {};
	for (size_t i = 0; i < small_src.size(); ++i) {
		small_src[i] = static_cast<uint8_t>(i ^ 0xa5u);
	}
	queue.CopyInline(small_dst.data(), nullptr, 0);
	queue.CopyInline(small_dst.data(), small_src.data(), 64);
	Require(std::memcmp(small_dst.data(), small_src.data(), 64) == 0, "64-byte CopyInline must complete directly");
	queue.CopyInline(small_dst.data(), small_src.data(), 16384);
	Require(std::memcmp(small_dst.data(), small_src.data(), 16384) == 0, "16384-byte CopyInline must complete directly");
	Require(queue.Flush() == gate_job, "direct CopyInline must not enqueue a worker batch");

	std::array<uint8_t, 16385> queued_src {};
	std::array<uint8_t, 16385> queued_expected {};
	std::array<uint8_t, 16385> queued_dst {};
	for (size_t i = 0; i < queued_src.size(); ++i) {
		queued_src[i]      = static_cast<uint8_t>((i * 7u + 3u) & 0xffu);
		queued_expected[i] = queued_src[i];
	}
	queue.CopyInline(queued_dst.data(), queued_src.data(), queued_src.size());
	queued_src.fill(0x00u);
	const uint64_t queued_job = queue.Flush();
	Require(queued_job == gate_job + 1u, "16385-byte CopyInline must enqueue a worker batch");

	constexpr size_t     large_size = (size_t {128} << 10u) + 64u;
	std::vector<uint8_t> large_src(large_size, 0x3cu);
	std::vector<uint8_t> large_dst(large_size, 0x00u);
	large_src.front() = 0x12u;
	large_src.back()  = 0x34u;
	queue.CopyInline(large_dst.data(), large_src.data(), large_size);
	Require(large_dst == large_src, "oversize CopyInline must complete directly");

	gate.Unlock();
	queue.WaitFor(queued_job);
	Require(std::memcmp(queued_dst.data(), queued_expected.data(), queued_expected.size()) == 0,
	        "16385-byte CopyInline must preserve source snapshot across queued flush");
}

}

int main() {
	WaitForWakesWhileTrailingJobBlocks();
	DrainWakesBeforeTrailingCallFinishes();
	MultipleWaitersWakeWhileTrailingJobBlocks();
	CopyInlineDirectAndQueuedBoundaries();
	std::printf("kyty_shim_host_copy_queue: ok\n");
	return 0;
}
