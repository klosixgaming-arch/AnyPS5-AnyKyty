#include "../src/Faults.hpp"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/strictWatch.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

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
#include <thread>
#include <vector>

using namespace Libs::Graphics;

namespace Libs::Graphics {

struct GuestGpuPendingWriteTestAccess {
	static void NoteWrite(GuestGpu& gpu, uint64_t sequence, uint64_t address, uint64_t size,
	                      const void* value, std::shared_ptr<std::atomic_bool> publication) {
		gpu.NoteGuestWrite(sequence, address, size, value, std::move(publication), GpuWriteSource::Other, {});
	}
	static void Forget(GuestGpu& gpu) {
		gpu.ForgetPublishedWrites();
	}
	static bool HasPending(GuestGpu& gpu, uint64_t address, uint64_t size) {
		return gpu.FindPendingWrite(address, size) != nullptr;
	}
	static size_t Count(const GuestGpu& gpu) {
		return gpu.m_pending_count;
	}
	static uint32_t WideCount(const GuestGpu& gpu) {
		return gpu.m_pending_wide_count;
	}
	static uint64_t ScanCount(const GuestGpu& gpu) {
		return gpu.m_pending_scan_count;
	}
	static size_t NonZeroFilterBuckets(const GuestGpu& gpu) {
		if (!gpu.m_pending_filter) return 0;
		size_t nonzero = 0;
		for (const uint32_t v: *gpu.m_pending_filter) {
			if (v != 0) nonzero++;
		}
		return nonzero;
	}
	static uint64_t Executed(const GuestGpu& gpu) {
		return gpu.m_executed.Load();
	}
};

struct GuestGpuExecWaitTestAccess {
	static uint64_t ExecWaitSkips(const GuestGpu& gpu) {
		return gpu.m_exec_wait_skips.load(std::memory_order_relaxed);
	}
	static void NotifyLabel(GuestGpu& gpu) {
		gpu.NotifyLabelProgress();
	}
};

struct BufferCacheTestAccess {
	static void DiscardGpuWrites(BufferCache& cache, uint64_t address, uint64_t size) {
		cache.DiscardGpuWrites(address, size);
	}
};

}

namespace {

constexpr uint32_t WriteDataOpcode       = 0x37u;
constexpr uint32_t CondExecOpcode        = Pm4::IT_COND_EXEC;
constexpr uint32_t SetPredicationOpcode  = Pm4::IT_SET_PREDICATION;
constexpr uint32_t DispatchDirectOpcode  = Pm4::IT_DISPATCH_DIRECT;
constexpr uint32_t SetShRegOpcode        = Pm4::IT_SET_SH_REG;
constexpr uint32_t SetShRegIndirectOp    = Pm4::IT_SET_SH_REG_INDIRECT;
constexpr uint32_t PfpSyncMeOpcode       = Pm4::IT_PFP_SYNC_ME;
constexpr uint32_t EventWriteOpcode      = Pm4::IT_EVENT_WRITE;
constexpr uint32_t ReleaseMemOpcode      = Pm4::IT_RELEASE_MEM;
constexpr uint32_t WaitRegMemOpcode      = Pm4::IT_WAIT_REG_MEM;

constexpr uint32_t Format32UInt = 20u;
constexpr uint32_t VSharpControl = (0x01016facu & ~(0x7fu << 12u)) | (Format32UInt << 12u) | (3u << 28u);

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

void AppendWriteData32(std::vector<uint32_t>& cmd, uint64_t address, uint32_t value, bool predicated = false) {
	cmd.push_back(KYTY_PM4(5, WriteDataOpcode, 0) | (predicated ? 1u : 0u));
	cmd.push_back((5u << 8u) | (1u << 20u));
	cmd.push_back(Low32(address) & 0xfffffffcu);
	cmd.push_back(High32(address));
	cmd.push_back(value);
}

void AppendReleaseMem32(std::vector<uint32_t>& cmd, uint64_t address, uint32_t value) {
	cmd.push_back(KYTY_PM4(8, ReleaseMemOpcode, 0));
	cmd.push_back(0x28u | (5u << 8u));
	cmd.push_back(1u << 29u);
	cmd.push_back(Low32(address) & 0xfffffffcu);
	cmd.push_back(High32(address));
	cmd.push_back(value);
	cmd.push_back(0u);
	cmd.push_back(0u);
}

void AppendWaitRegMem32Equal(std::vector<uint32_t>& cmd, uint64_t address, uint32_t reference) {
	cmd.push_back(KYTY_PM4(7, WaitRegMemOpcode, 0));
	cmd.push_back(0x13u);
	cmd.push_back(Low32(address) & 0xfffffffcu);
	cmd.push_back(High32(address));
	cmd.push_back(reference);
	cmd.push_back(UINT32_MAX);
	cmd.push_back(0u);
}

void AppendCondExec32EqualZero(std::vector<uint32_t>& cmd, uint64_t address, uint32_t skip_dw) {
	cmd.push_back(KYTY_PM4(5, CondExecOpcode, 0));
	cmd.push_back(Low32(address) & 0xfffffffcu);
	cmd.push_back(High32(address));
	cmd.push_back(0u);
	cmd.push_back(skip_dw & 0x3fffu);
}

void AppendSetPredication32NonZero(std::vector<uint32_t>& cmd, uint32_t condition, uint64_t address) {
	const uint32_t flags = ((condition & 1u) << 8u) | (3u << 16u);
	cmd.push_back(KYTY_PM4(4, SetPredicationOpcode, 0));
	cmd.push_back(flags);
	cmd.push_back(Low32(address) & 0xfffffff0u);
	cmd.push_back(High32(address) & 0xffffu);
}

void AppendSetPredicationOcclusion(std::vector<uint32_t>& cmd, uint32_t condition, uint64_t address) {
	const uint32_t flags = ((condition & 1u) << 8u) | (1u << 16u);
	cmd.push_back(KYTY_PM4(4, SetPredicationOpcode, 0));
	cmd.push_back(flags);
	cmd.push_back(Low32(address) & 0xfffffff0u);
	cmd.push_back(High32(address) & 0xffffu);
}

void AppendClearPredication(std::vector<uint32_t>& cmd) {
	cmd.push_back(KYTY_PM4(3, SetPredicationOpcode, 0));
	cmd.push_back(0u);
	cmd.push_back(0u);
}

void AppendEventWrite(std::vector<uint32_t>& cmd, uint32_t event_type, uint32_t event_index) {
	cmd.push_back(KYTY_PM4(2, EventWriteOpcode, 0));
	cmd.push_back((event_type & 0x3fu) | ((event_index & 0xfu) << 8u));
}

void AppendPfpSyncMe(std::vector<uint32_t>& cmd) {
	cmd.push_back(KYTY_PM4(2, PfpSyncMeOpcode, 0));
	cmd.push_back(0u);
}

void AppendSetShRegIndirect(std::vector<uint32_t>& cmd, uint64_t table_addr, uint32_t reg_offset, uint32_t count) {
	cmd.push_back(KYTY_PM4(5, SetShRegIndirectOp, 0));
	cmd.push_back(Low32(table_addr) & 0xfffffffcu);
	cmd.push_back(High32(table_addr));
	cmd.push_back(reg_offset & 0xffffu);
	cmd.push_back(count & 0x3fffu);
}

void AppendCsSetupAndDispatch(std::vector<uint32_t>& cmd, uint64_t code_addr, uint64_t dst_addr, uint32_t dst_size,
                              bool bind_vsharp = true) {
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
	if (bind_vsharp) {
		cmd.push_back(KYTY_PM4(6, SetShRegOpcode, 0));
		cmd.push_back(0x240u);
		cmd.push_back(Low32(dst_addr));
		cmd.push_back(High32(dst_addr) & 0xffffu);
		cmd.push_back(dst_size);
		cmd.push_back(VSharpControl);
	}
	cmd.push_back(KYTY_PM4(5, DispatchDirectOpcode, 0));
	cmd.push_back(1u);
	cmd.push_back(1u);
	cmd.push_back(1u);
	cmd.push_back(0x41u);
}

bool HasBlockedAddress(GuestGpu& gpu, uint64_t target_address) {
	std::array<GuestGpu::BlockedWait, 8> waits {};
	const auto                           count = gpu.BlockedWaits(waits.data(), waits.size());
	for (size_t i = 0; i < count; i++) {
		if (waits[i].address == target_address) {
			return true;
		}
	}
	return false;
}

void WriteBackingWord(uint64_t address, uint32_t value) {
	if (const void* ptr = Libs::LibKernel::Memory::FindBackingPointer(address, sizeof(value));
	    ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0) {
		std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(static_cast<const uint32_t*>(ptr)))
		    .store(value, std::memory_order_release);
		Libs::LibKernel::Memory::NoteEmulatorWrite(address, sizeof(value));
		return;
	}
	Libs::LibKernel::Memory::WriteBacking(address, &value, sizeof(value));
}

uint32_t ReadBackingWord(uint64_t address, const char* description) {
	uint32_t value = 0;
	Require(Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value)), description);
	return value;
}

uint32_t FinishAndReadWord(RenderContext& renderer, uint64_t address) {
	uint32_t value = 0;
	renderer.GetGpu().SendCommand([&] {
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Finish();
		scheduler.WaitPriorityOperations(scheduler.CurrentTick() - 1);
		auto& buffers = renderer.GetBufferCache();
		if (buffers.MayBeGpuModified(address, sizeof(value)) &&
		    buffers.IsRegionGpuModified(address, sizeof(value))) {
			buffers.ReadMemory(address, sizeof(value));
		}
		if (!Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value))) {
			std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
		}
	});
	renderer.GetGpu().WaitForIdle();
	return value;
}

std::array<uint32_t, 5> MakeStoreZeroShader(uint32_t value) {
	return {
	    0x7e0002ffu, value,
	    0xe0700000u, 0x80000000u,
	    0xbf810000u,
	};
}

const char* ProbeKnownReleaseMemNoFalseSuspend(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t Label1Val = 0x1111u;
	constexpr uint32_t Label2Val = 0x2222u;
	constexpr uint32_t Label3Val = 0x3333u;
	constexpr uint32_t ShaderVal = 0x55667788u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for known RELEASE_MEM test");
	const auto base = reinterpret_cast<uint64_t>(guest);
	const auto code_addr = base;
	const auto data_addr = base + Page;
	const auto other_buf = base + 2 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 3 * Page); }};

	const auto shader = MakeStoreZeroShader(ShaderVal);
	Libs::LibKernel::Memory::WriteBacking(code_addr, shader.data(), sizeof(shader));
	ShaderMapUserData(code_addr, {.type = Prospero::ShaderBinaryType::kCs,
	                              .code_size_bytes = static_cast<uint32_t>(sizeof(shader))});

	const std::vector<uint8_t> zeros(Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(data_addr, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(other_buf, zeros.data(), Page);

	const auto label1    = data_addr + 0x00u;
	const auto sentinel1 = data_addr + 0x10u;
	const auto label2    = data_addr + 0x20u;
	const auto sentinel2 = data_addr + 0x30u;
	const auto label3    = data_addr + 0x40u;
	const auto sentinel3 = data_addr + 0x50u;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();

		std::binary_semaphore gate_entered {0};
		std::binary_semaphore gate_release {0};
		bool gate_released = false;

		const vk::SemaphoreTypeCreateInfo sem_type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo sem_info {.pNext = &sem_type};
		vk::Semaphore timeline_sem {};
		Require(graphics.device.createSemaphore(&sem_info, nullptr, &timeline_sem) == vk::Result::eSuccess,
		        "could not create timeline gate semaphore");
		uint64_t sem_signaled = 0;
		const ScopeExit shutdown_guard {[&] {
			if (sem_signaled < 2) {
				sem_signaled = 2;
				const vk::SemaphoreSignalInfo sig {.semaphore = timeline_sem, .value = 2};
				(void)graphics.device.signalSemaphore(sig);
			}
			if (!gate_released) {
				gate_released = true;
				gate_release.release();
			}
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 3 * Page);
			renderer.ShutdownGpu();
			graphics.device.destroySemaphore(timeline_sem);
		}};

		gpu.SendCommand([&] {
			gate_entered.release();
			gate_release.acquire();
		});
		Require(gate_entered.try_acquire_for(std::chrono::seconds(2)),
		        "execute thread did not enter gate");

		std::vector<uint32_t> gfx1;
		std::vector<uint32_t> gfx_rel;
		std::vector<uint32_t> comp_disp;
		std::vector<uint32_t> gfx_wait;
		std::vector<uint32_t> gfx3_rel;
		std::vector<uint32_t> gfx3_wait;
		AppendReleaseMem32(gfx1, label1, Label1Val);
		AppendEventWrite(gfx1, 0x16u, 0u);
		AppendWaitRegMem32Equal(gfx1, label1, Label1Val);
		AppendWaitRegMem32Equal(gfx1, sentinel1, 1u);
		gpu.Submit(gfx1);

		if (!WaitUntil([&] { return HasBlockedAddress(gpu, sentinel1); }, 1500)) {
			failure = "same-queue RELEASE_MEM -> EVENT_WRITE(0x16) -> WAIT_REG_MEM suspended instead of reaching sentinel";
		}

		WriteBackingWord(sentinel1, 1u);
		gate_released = true;
		gate_release.release();
		gpu.WaitForIdle();

		if (failure == nullptr) {
			std::vector<uint32_t> warmup;
			AppendCsSetupAndDispatch(warmup, code_addr, other_buf, static_cast<uint32_t>(Page));
			gpu.SubmitCompute(0x20u, warmup);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { renderer.GetCommandScheduler().Finish(); });
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), other_buf, Page);
			WriteBackingWord(other_buf, 0u);

			gpu.SendCommand([&] {
				auto& scheduler = renderer.GetCommandScheduler();
				scheduler.Current();
				SubmitInfo wait_submit;
				wait_submit.AddWait(timeline_sem, 1);
				scheduler.Flush(wait_submit);
			});

			AppendReleaseMem32(gfx_rel, label2, Label2Val);
			gpu.Submit(gfx_rel);

			AppendCsSetupAndDispatch(comp_disp, code_addr, other_buf, static_cast<uint32_t>(Page));
			gpu.SubmitCompute(0x20u, comp_disp);
			Require(gpu.WaitForIdleUntil(std::chrono::steady_clock::now() + std::chrono::seconds(5)),
			        "execute thread did not drain before other-queue wait probe");

			AppendWaitRegMem32Equal(gfx_wait, label2, Label2Val);
			AppendWaitRegMem32Equal(gfx_wait, sentinel2, 1u);
			gpu.Submit(gfx_wait);

			if (!WaitUntil([&] { return HasBlockedAddress(gpu, sentinel2); }, 1500)) {
				failure = "RELEASE_MEM -> other-queue DISPATCH (executed, unpublished) -> WAIT_REG_MEM suspended";
			}

			WriteBackingWord(sentinel2, 1u);
			sem_signaled = 1;
			const vk::SemaphoreSignalInfo sig {.semaphore = timeline_sem, .value = 1};
			(void)graphics.device.signalSemaphore(sig);
			gpu.WaitForIdle();
		}

		if (failure == nullptr) {
			gpu.SendCommand([&] {
				auto& scheduler = renderer.GetCommandScheduler();
				scheduler.Current();
				SubmitInfo wait_submit;
				wait_submit.AddWait(timeline_sem, 2);
				scheduler.Flush(wait_submit);
			});

			AppendReleaseMem32(gfx3_rel, label3, Label3Val);
			AppendCsSetupAndDispatch(gfx3_rel, code_addr, other_buf, static_cast<uint32_t>(Page));
			gpu.Submit(gfx3_rel);
			Require(gpu.WaitForIdleUntil(std::chrono::steady_clock::now() + std::chrono::seconds(5)),
			        "execute thread did not drain before same-queue wait probe");

			AppendWaitRegMem32Equal(gfx3_wait, label3, Label3Val);
			AppendWaitRegMem32Equal(gfx3_wait, sentinel3, 1u);
			gpu.Submit(gfx3_wait);

			if (!WaitUntil([&] { return HasBlockedAddress(gpu, sentinel3); }, 1500)) {
				failure = "same-queue RELEASE_MEM -> DISPATCH (executed, unpublished) -> WAIT_REG_MEM suspended";
			}

			WriteBackingWord(sentinel3, 1u);
			sem_signaled = 2;
			const vk::SemaphoreSignalInfo sig {.semaphore = timeline_sem, .value = 2};
			(void)graphics.device.signalSemaphore(sig);
			gpu.WaitForIdle();
		}

		const uint32_t v1 = FinishAndReadWord(renderer, label1);
		const uint32_t v2 = FinishAndReadWord(renderer, label2);
		const uint32_t v3 = FinishAndReadWord(renderer, label3);
		const uint32_t s_out = FinishAndReadWord(renderer, other_buf);
		if (failure == nullptr) {
			if (v1 != Label1Val || v2 != Label2Val || v3 != Label3Val) {
				failure = "RELEASE_MEM did not write expected label values";
			} else if (s_out != ShaderVal) {
				failure = "unrelated compute dispatch did not write expected value";
			}
		}
	}
	return failure;
}

const char* ProbeCpuCleanWaitCondAndIndirectRegs(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t ShaderVal = 0x33445566u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for CPU-clean wait/indirect test");
	const auto base = reinterpret_cast<uint64_t>(guest);
	const auto code_addr = base;
	const auto data_addr = base + Page;
	const auto other_buf = base + 2 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 3 * Page); }};

	const auto shader = MakeStoreZeroShader(ShaderVal);
	Libs::LibKernel::Memory::WriteBacking(code_addr, shader.data(), sizeof(shader));
	ShaderMapUserData(code_addr, {.type = Prospero::ShaderBinaryType::kCs,
	                              .code_size_bytes = static_cast<uint32_t>(sizeof(shader))});

	const std::vector<uint8_t> zeros(Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(data_addr, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(other_buf, zeros.data(), Page);

	const auto cpu_label  = data_addr + 0x00u;
	const auto cond_label = data_addr + 0x10u;
	const auto sentinel   = data_addr + 0x20u;
	const auto reg_table  = data_addr + 0x100u;

	WriteBackingWord(cpu_label, 0x42u);
	WriteBackingWord(cond_label, 0x99u);
	WriteBackingWord(sentinel, 0u);
	const std::array<uint32_t, 4> reg_words {
	    Low32(other_buf),
	    High32(other_buf) & 0xffffu,
	    static_cast<uint32_t>(Page),
	    VSharpControl,
	};
	Libs::LibKernel::Memory::WriteBacking(reg_table, reg_words.data(), sizeof(reg_words));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();

		const ScopeExit release_gate {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 3 * Page);
			renderer.ShutdownGpu();
		}};

		std::vector<uint32_t> comp_cmd;
		AppendCsSetupAndDispatch(comp_cmd, code_addr, other_buf, static_cast<uint32_t>(Page));
		AppendPfpSyncMe(comp_cmd);
		gpu.SubmitCompute(0x20u, comp_cmd);

		std::vector<uint32_t> gfx_cmd;
		AppendEventWrite(gfx_cmd, 0x16u, 0u);
		AppendPfpSyncMe(gfx_cmd);
		AppendSetShRegIndirect(gfx_cmd, reg_table, 0x240u, 4u);
		AppendWaitRegMem32Equal(gfx_cmd, cpu_label, 0x42u);
		AppendCondExec32EqualZero(gfx_cmd, cond_label, 5u);
		AppendWriteData32(gfx_cmd, data_addr + 0x30u, 0x1234u);
		AppendWaitRegMem32Equal(gfx_cmd, sentinel, 1u);
		gpu.Submit(gfx_cmd);

		if (!WaitUntil([&] { return HasBlockedAddress(gpu, sentinel); }, 1500)) {
			failure = "CPU-clean WAIT_REG_MEM / COND_EXEC / SET_SH_REG_INDIRECT suspended while unrelated queue work was in flight";
		}

		WriteBackingWord(sentinel, 1u);
		gpu.WaitForIdle();

		const uint32_t cond_out = FinishAndReadWord(renderer, data_addr + 0x30u);
		const uint32_t s_out    = FinishAndReadWord(renderer, other_buf);
		if (failure == nullptr && cond_out != 0x1234u) {
			failure = "COND_EXEC unexpectedly skipped body when label was nonzero";
		} else if (failure == nullptr && s_out != ShaderVal) {
			failure = "unrelated compute dispatch did not write expected value";
		}
	}
	return failure;
}

const char* ProbeShaderWriteSafety(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t StoreTwo = 2u;
	constexpr uint32_t StoreZero = 0u;
	constexpr uint32_t SentinelMagic = 0x13572468u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 6 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for shader-write safety test");
	const auto base = reinterpret_cast<uint64_t>(guest);
	const auto code_two   = base;
	const auto code_zero  = base + 0x100u;
	const auto code_table = base + 0x200u;
	const auto code_magic = base + 0x300u;
	const auto data_addr  = base + Page;
	const auto wrong_buf  = base + 2 * Page;
	const auto right_buf  = base + 3 * Page;
	const auto reg_table  = base + 4 * Page;
	const auto label_page = base + 5 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 6 * Page); }};

	const auto sh_two = MakeStoreZeroShader(StoreTwo);
	Libs::LibKernel::Memory::WriteBacking(code_two, sh_two.data(), sizeof(sh_two));
	ShaderMapUserData(code_two, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes = static_cast<uint32_t>(sizeof(sh_two))});

	const auto sh_zero = MakeStoreZeroShader(StoreZero);
	Libs::LibKernel::Memory::WriteBacking(code_zero, sh_zero.data(), sizeof(sh_zero));
	ShaderMapUserData(code_zero, {.type = Prospero::ShaderBinaryType::kCs,
	                              .code_size_bytes = static_cast<uint32_t>(sizeof(sh_zero))});

	const auto sh_magic = MakeStoreZeroShader(SentinelMagic);
	Libs::LibKernel::Memory::WriteBacking(code_magic, sh_magic.data(), sizeof(sh_magic));
	ShaderMapUserData(code_magic, {.type = Prospero::ShaderBinaryType::kCs,
	                               .code_size_bytes = static_cast<uint32_t>(sizeof(sh_magic))});

	const std::array<uint32_t, 17> sh_table {
	    0x7e0002ffu, Low32(right_buf),
	    0xe0700000u, 0x80000000u,
	    0x7e0002ffu, High32(right_buf) & 0xffffu,
	    0xe0700004u, 0x80000000u,
	    0x7e0002ffu, static_cast<uint32_t>(Page),
	    0xe0700008u, 0x80000000u,
	    0x7e0002ffu, VSharpControl,
	    0xe070000cu, 0x80000000u,
	    0xbf810000u,
	};
	Libs::LibKernel::Memory::WriteBacking(code_table, sh_table.data(), sizeof(sh_table));
	ShaderMapUserData(code_table, {.type = Prospero::ShaderBinaryType::kCs,
	                               .code_size_bytes = static_cast<uint32_t>(sizeof(sh_table))});

	const std::vector<uint8_t> zeros(Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(data_addr, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(wrong_buf, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(right_buf, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(reg_table, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(label_page, zeros.data(), Page);

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 6 * Page);
			renderer.ShutdownGpu();
		}};

		const auto label_a      = label_page + 0x00u;
		const auto after_marker = data_addr + 0x00u;
		std::vector<uint32_t> cmd_a;
		AppendReleaseMem32(cmd_a, label_a, 1u);
		AppendCsSetupAndDispatch(cmd_a, code_two, label_a, 16u);
		AppendWaitRegMem32Equal(cmd_a, label_a, 1u);
		AppendWriteData32(cmd_a, after_marker, 0xBADu);
		gpu.Submit(cmd_a);

		if (!WaitUntil([&] { return HasBlockedAddress(gpu, label_a); }, 1500)) {
			failure = "same-queue shader overwrite of RELEASE_MEM label did not suspend WAIT_REG_MEM";
		} else {
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			if (ReadBackingWord(after_marker, "could not read after_marker backing") != 0u) {
				failure = "WAIT_REG_MEM passed despite intervening shader overwrite of RELEASE_MEM label";
			}
		}

		std::vector<uint32_t> unblock_a;
		AppendWriteData32(unblock_a, label_a, 1u);
		gpu.SubmitCompute(0x20u, unblock_a);
		gpu.WaitForIdle();
		if (failure == nullptr && FinishAndReadWord(renderer, after_marker) != 0xBADu) {
			failure = "WAIT_REG_MEM did not resume after label was restored to 1";
		}

		if (failure == nullptr) {
			const auto pred_label    = label_page + 0x100u;
			const auto branch_marker = data_addr + 0x10u;
			const auto done_marker   = data_addr + 0x20u;
			WriteBackingWord(pred_label, 1u);
			std::vector<uint32_t> cmd_b;
			AppendCsSetupAndDispatch(cmd_b, code_zero, pred_label, 16u);
			AppendSetPredication32NonZero(cmd_b, 1u, pred_label);
			AppendWriteData32(cmd_b, branch_marker, 0xBADu, true);
			AppendClearPredication(cmd_b);
			AppendWriteData32(cmd_b, done_marker, 1u);
			gpu.Submit(cmd_b);
			gpu.WaitForIdle();
			const uint32_t done_val   = FinishAndReadWord(renderer, done_marker);
			const uint32_t branch_val = FinishAndReadWord(renderer, branch_marker);
			const uint32_t pred_val   = FinishAndReadWord(renderer, pred_label);
			if (done_val != 1u || branch_val != 0u || pred_val != 0u) {
				failure = "SET_PREDICATION read stale CPU value instead of shader-written zero";
			}
		}

		if (failure == nullptr) {
			const std::array<uint32_t, 4> reg_words {
			    Low32(wrong_buf),
			    High32(wrong_buf) & 0xffffu,
			    static_cast<uint32_t>(Page),
			    VSharpControl,
			};
			Libs::LibKernel::Memory::WriteBacking(reg_table, reg_words.data(), sizeof(reg_words));

			std::vector<uint32_t> cmd_c;
			AppendCsSetupAndDispatch(cmd_c, code_table, reg_table, 64u);
			AppendPfpSyncMe(cmd_c);
			AppendSetShRegIndirect(cmd_c, reg_table, 0x240u, 4u);
			AppendCsSetupAndDispatch(cmd_c, code_magic, 0u, 0u, false);
			gpu.Submit(cmd_c);
			gpu.WaitForIdle();

			const uint32_t right_word = FinishAndReadWord(renderer, right_buf);
			const uint32_t wrong_word = FinishAndReadWord(renderer, wrong_buf);
			if (right_word != SentinelMagic || wrong_word != 0u) {
				failure = "SET_SH_REG_INDIRECT after PFP_SYNC_ME read stale CPU register table instead of shader-written descriptor";
			}
		}

		if (failure == nullptr) {
			const auto pred_label2    = label_page + 0x200u;
			const auto sync_label     = label_page + 0x300u;
			const auto branch_marker2 = data_addr + 0x30u;
			const auto done_marker2   = data_addr + 0x40u;
			WriteBackingWord(pred_label2, 1u);

			std::vector<uint32_t> comp_d;
			AppendCsSetupAndDispatch(comp_d, code_zero, pred_label2, 16u);
			AppendReleaseMem32(comp_d, sync_label, 1u);
			gpu.SubmitCompute(0x20u, comp_d);

			std::vector<uint32_t> gfx_d;
			AppendWaitRegMem32Equal(gfx_d, sync_label, 1u);
			AppendSetPredication32NonZero(gfx_d, 1u, pred_label2);
			AppendWriteData32(gfx_d, branch_marker2, 0xBADu, true);
			AppendClearPredication(gfx_d);
			AppendWriteData32(gfx_d, done_marker2, 1u);
			gpu.Submit(gfx_d);
			gpu.WaitForIdle();

			const uint32_t done_val2   = FinishAndReadWord(renderer, done_marker2);
			const uint32_t branch_val2 = FinishAndReadWord(renderer, branch_marker2);
			const uint32_t pred_val2   = FinishAndReadWord(renderer, pred_label2);
			if (done_val2 != 1u || branch_val2 != 0u || pred_val2 != 0u) {
				failure = "cross-queue RELEASE_MEM -> WAIT_REG_MEM -> SET_PREDICATION missed shader-written zero";
			}
		}
	}
	return failure;
}

const char* ProbeCrossQueueUntrackedFloor(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	constexpr uint32_t StoreTwo = 2u;
	constexpr uint32_t StoreOne = 1u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 4 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for cross-queue untracked floor test");
	const auto base       = reinterpret_cast<uint64_t>(guest);
	const auto code_two   = base;
	const auto code_one   = base + 0x100u;
	const auto data_addr  = base + Page;
	const auto label_page = base + 2 * Page;
	const auto sync_page  = base + 3 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 4 * Page); }};

	const auto sh_two = MakeStoreZeroShader(StoreTwo);
	Libs::LibKernel::Memory::WriteBacking(code_two, sh_two.data(), sizeof(sh_two));
	ShaderMapUserData(code_two, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes = static_cast<uint32_t>(sizeof(sh_two))});

	const auto sh_one = MakeStoreZeroShader(StoreOne);
	Libs::LibKernel::Memory::WriteBacking(code_one, sh_one.data(), sizeof(sh_one));
	ShaderMapUserData(code_one, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes = static_cast<uint32_t>(sizeof(sh_one))});

	const std::vector<uint8_t> zeros(Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(data_addr, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(label_page, zeros.data(), Page);
	Libs::LibKernel::Memory::WriteBacking(sync_page, zeros.data(), Page);

	const auto label_l   = label_page + 0x00u;
	const auto label_m   = sync_page + 0x00u;
	const auto other_buf = sync_page + 0x100u;
	const auto sentinel  = data_addr + 0x00u;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();

		std::binary_semaphore gate_entered {0};
		std::binary_semaphore gate_release {0};
		bool gate_released = true;

		const vk::SemaphoreTypeCreateInfo sem_type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo sem_info {.pNext = &sem_type};
		vk::Semaphore timeline_sem {};
		Require(graphics.device.createSemaphore(&sem_info, nullptr, &timeline_sem) == vk::Result::eSuccess,
		        "could not create timeline semaphore for cross-queue untracked floor test");
		bool sem_signaled = false;
		const ScopeExit shutdown {[&] {
			if (!sem_signaled) {
				sem_signaled = true;
				const vk::SemaphoreSignalInfo sig {.semaphore = timeline_sem, .value = 1};
				(void)graphics.device.signalSemaphore(sig);
			}
			if (!gate_released) {
				gate_released = true;
				gate_release.release();
			}
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 4 * Page);
			renderer.ShutdownGpu();
			graphics.device.destroySemaphore(timeline_sem);
		}};

		std::vector<uint32_t> warmup;
		AppendCsSetupAndDispatch(warmup, code_two, other_buf, 16u);
		AppendCsSetupAndDispatch(warmup, code_one, other_buf, 16u);
		gpu.SubmitCompute(0x20u, warmup);
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { renderer.GetCommandScheduler().Finish(); });
		BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), other_buf, 16u);
		WriteBackingWord(other_buf, 0u);

		gpu.SendCommand([&] {
			auto& scheduler = renderer.GetCommandScheduler();
			scheduler.Current();
			SubmitInfo wait_submit;
			wait_submit.AddWait(timeline_sem, 1);
			scheduler.Flush(wait_submit);
		});

		std::vector<uint32_t> cmd_a_rel;
		AppendReleaseMem32(cmd_a_rel, label_l, 1u);
		gpu.Submit(cmd_a_rel);

		std::vector<uint32_t> comp_b1;
		AppendCsSetupAndDispatch(comp_b1, code_two, label_l, 16u);
		AppendReleaseMem32(comp_b1, label_m, 1u);
		gpu.SubmitCompute(0x20u, comp_b1);
		Require(gpu.WaitForIdleUntil(std::chrono::steady_clock::now() + std::chrono::seconds(5)),
		        "execute thread did not drain before cross-queue untracked floor gate");

		gate_released = false;
		gpu.SendCommand([&] {
			gate_entered.release();
			gate_release.acquire();
		});
		Require(gate_entered.try_acquire_for(std::chrono::seconds(2)),
		        "execute thread did not enter gate for cross-queue untracked floor test");

		std::vector<uint32_t> comp_b2;
		AppendCsSetupAndDispatch(comp_b2, code_one, other_buf, 16u);
		gpu.SubmitCompute(0x20u, comp_b2);

		std::vector<uint32_t> cmd_a_wait;
		AppendWaitRegMem32Equal(cmd_a_wait, label_m, 1u);
		AppendWaitRegMem32Equal(cmd_a_wait, label_l, 1u);
		AppendWriteData32(cmd_a_wait, sentinel, 0xBADu);
		gpu.Submit(cmd_a_wait);

		gate_released = true;
		gate_release.release();

		const bool blocked = WaitUntil([&] { return HasBlockedAddress(gpu, label_l); }, 1500);
		sem_signaled = true;
		const vk::SemaphoreSignalInfo sig {.semaphore = timeline_sem, .value = 1};
		(void)graphics.device.signalSemaphore(sig);

		if (!blocked) {
			failure = "cross-queue sampled wait did not suspend WAIT_REG_MEM after other-queue shader overwrite";
		} else {
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			if (!WaitUntil([&] { return HasBlockedAddress(gpu, label_l); }, 500) ||
			    ReadBackingWord(sentinel, "could not read sentinel backing") != 0u) {
				failure = "WAIT_REG_MEM passed on stale RELEASE_MEM value after cross-queue sampled wait";
			}
		}

		std::vector<uint32_t> unblock;
		AppendWriteData32(unblock, label_l, 1u);
		gpu.SubmitCompute(0x20u, unblock);
		gpu.WaitForIdle();
		if (failure == nullptr && FinishAndReadWord(renderer, sentinel) != 0xBADu) {
			failure = "WAIT_REG_MEM did not resume after cross-queue label was restored to 1";
		} else if (failure == nullptr && FinishAndReadWord(renderer, label_m) != 1u) {
			failure = "cross-queue sync label M did not observe release value 1";
		}
	}
	return failure;
}

const char* ProbeStaleCpuDirtyImageAllowsLabelCoalescing(GraphicContext& graphics) {
	constexpr uint64_t Page      = 0x4000;
	constexpr uint64_t ImageSize = Page;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 4 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for stale-image label test");
	const auto base       = reinterpret_cast<uint64_t>(guest);
	const auto image_addr = base + Page;
	const auto label_addr = image_addr + 0x40u;
	const auto write_addr = image_addr + 0x100u;
	const auto defer_addr = image_addr + 0x200u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 4 * Page); }};

	const std::vector<uint8_t> zeros(4 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	TextureCache::ImageDesc desc {};
	desc.info.data            = {image_addr, ImageSize};
	desc.info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
	desc.info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = vk::Extent3D {64u, 64u, 1u};
	desc.info.resources       = {.levels = 1u, .layers = 1u};
	desc.info.pitch           = 64u;
	desc.info.bytes_per_block = 4u;
	desc.info.tile_mode       = Prospero::TileMode::kLinear;
	desc.info.UpdateSize();
	desc.view_info.format     = vk::Format::eR8G8B8A8Unorm;
	desc.view_info.type       = vk::ImageViewType::e2D;
	desc.type                 = TextureCache::BindingType::Texture;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 4 * Page);
			renderer.ShutdownGpu();
		}};

		auto& textures = renderer.GetTextureCache();
		ImageId img_id {};
		bool clean_active = false;
		bool dirty_active = true;
		gpu.SendCommandSync([&] {
			img_id = textures.FindImage(desc);
			textures.UpdateImage(img_id);
			clean_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
			(void)textures.InvalidateMemory(image_addr, ImageSize);
			dirty_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
		});
		if (!clean_active) {
			failure = "clean registered image was not protected by HasActiveOrGpuWrittenImages";
		} else if (dirty_active) {
			failure = "stale CPU-dirty non-GPU-modified image remained marked active";
		}

		uint64_t tick_before = 0;
		uint64_t tick_after  = 0;
		if (failure == nullptr) {
			gpu.SendCommandSync([&] { tick_before = renderer.GetCommandScheduler().CurrentTick(); });
			std::vector<uint32_t> cmd;
			for (uint32_t v = 1u; v <= 4u; ++v) {
				AppendReleaseMem32(cmd, label_addr, v);
				AppendWaitRegMem32Equal(cmd, label_addr, v);
				AppendWriteData32(cmd, write_addr, 0x1000u + v);
			}
			gpu.Submit(cmd);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { tick_after = renderer.GetCommandScheduler().CurrentTick(); });
			if (tick_after - tick_before > 2u) {
				failure = "stale CPU-dirty registered image forced extra flushes across RELEASE_MEM/WAIT_REG_MEM/WRITE_DATA";
			}
			if (failure == nullptr && FinishAndReadWord(renderer, label_addr) != 4u) {
				failure = "label_addr did not observe final RELEASE_MEM value 4";
			} else if (failure == nullptr && FinishAndReadWord(renderer, write_addr) != 0x1004u) {
				failure = "write_addr did not observe final WRITE_DATA value 0x1004";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_defer;
			AppendReleaseMem32(cmd_defer, label_addr, 9u);
			AppendWaitRegMem32Equal(cmd_defer, label_addr, 9u);
			AppendWriteData32(cmd_defer, defer_addr, 0x11223344u);
			gpu.Submit(cmd_defer);
			gpu.WaitForIdle();
			bool refreshed_clean = false;
			gpu.SendCommandSync([&] {
				textures.RefreshImages({&img_id, 1});
				refreshed_clean = textures.HasActiveOrGpuWrittenImages(defer_addr, sizeof(uint32_t));
			});
			if (ReadBackingWord(defer_addr, "could not read deferred image write backing") != 0x11223344u) {
				failure = "RefreshImages did not settle pending deferred WRITE_DATA";
			} else if (!refreshed_clean) {
				failure = "RefreshImages left refreshed image spuriously CPU-dirty after settling deferred WRITE_DATA";
			}
		}

		if (failure == nullptr) {
			bool rt_active      = false;
			bool rt_inv_active  = false;
			gpu.SendCommandSync([&] {
				TextureCache::ImageDesc rt_desc = desc;
				rt_desc.type = TextureCache::BindingType::RenderTarget;
				rt_desc.view_info.usage = vk::ImageUsageFlagBits::eColorAttachment;
				const auto rt_id = textures.FindImage(rt_desc);
				(void)textures.FindRenderTarget(rt_id, rt_desc);
				rt_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
				(void)textures.InvalidateMemory(image_addr, ImageSize);
				rt_inv_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
			});
			if (!rt_active || !rt_inv_active) {
				failure = "GPU-modified render target was not protected by HasActiveOrGpuWrittenImages";
			}
		}
	}
	return failure;
}

const char* ProbeStaleBufferModifiedCpuDirtyImageAllowsLabelCoalescing(GraphicContext& graphics) {
	constexpr uint64_t Page      = 0x4000;
	constexpr uint64_t ImageSize = Page;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 4 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for stale buffer-modified image label test");
	const auto base       = reinterpret_cast<uint64_t>(guest);
	const auto image_addr = base + Page;
	const auto label_addr = image_addr + 0x40u;
	const auto write_addr = image_addr + 0x100u;
	const auto defer_addr = image_addr + 0x200u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 4 * Page); }};

	const std::vector<uint8_t> zeros(4 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	TextureCache::ImageDesc desc {};
	desc.info.data            = {image_addr, ImageSize};
	desc.info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
	desc.info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
	desc.info.type            = Prospero::ImageType::kColor2D;
	desc.info.extent          = vk::Extent3D {64u, 64u, 1u};
	desc.info.resources       = {.levels = 1u, .layers = 1u};
	desc.info.pitch           = 64u;
	desc.info.bytes_per_block = 4u;
	desc.info.tile_mode       = Prospero::TileMode::kLinear;
	desc.info.UpdateSize();
	desc.view_info.format     = vk::Format::eR8G8B8A8Unorm;
	desc.view_info.type       = vk::ImageViewType::e2D;
	desc.type                 = TextureCache::BindingType::Texture;

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 4 * Page);
			renderer.ShutdownGpu();
		}};

		auto& textures = renderer.GetTextureCache();
		ImageId img_id {};
		bool buf_only_active   = false;
		bool buf_dirty_active  = true;
		gpu.SendCommandSync([&] {
			img_id = textures.FindImage(desc);
			textures.UpdateImage(img_id);
			textures.InvalidateMemoryFromGPU(image_addr, ImageSize, TextureCache::BufferWrite::Binding);
			buf_only_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
			(void)textures.InvalidateMemory(image_addr, ImageSize);
			buf_dirty_active = textures.HasActiveOrGpuWrittenImages(label_addr, sizeof(uint32_t));
		});
		if (!buf_only_active) {
			failure = "buffer-modified non-CPU-dirty image was not protected by HasActiveOrGpuWrittenImages";
		} else if (buf_dirty_active) {
			failure = "stale CPU-dirty buffer-modified non-GPU-modified image remained marked active";
		}

		uint64_t tick_before = 0;
		uint64_t tick_after  = 0;
		if (failure == nullptr) {
			gpu.SendCommandSync([&] { tick_before = renderer.GetCommandScheduler().CurrentTick(); });
			std::vector<uint32_t> cmd;
			for (uint32_t v = 1u; v <= 4u; ++v) {
				AppendReleaseMem32(cmd, label_addr, v);
				AppendWaitRegMem32Equal(cmd, label_addr, v);
				AppendWriteData32(cmd, write_addr, 0x2000u + v);
			}
			gpu.Submit(cmd);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] { tick_after = renderer.GetCommandScheduler().CurrentTick(); });
			if (tick_after - tick_before > 2u) {
				failure = "stale CPU-dirty buffer-modified image forced extra flushes across RELEASE_MEM/WAIT_REG_MEM";
			}
			if (failure == nullptr && FinishAndReadWord(renderer, label_addr) != 4u) {
				failure = "label_addr did not observe final RELEASE_MEM value 4";
			} else if (failure == nullptr && FinishAndReadWord(renderer, write_addr) != 0x2004u) {
				failure = "write_addr did not observe final WRITE_DATA value 0x2004";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_defer;
			AppendReleaseMem32(cmd_defer, label_addr, 9u);
			AppendWaitRegMem32Equal(cmd_defer, label_addr, 9u);
			AppendWriteData32(cmd_defer, defer_addr, 0x55667788u);
			gpu.Submit(cmd_defer);
			gpu.WaitForIdle();
			bool refreshed_clean = false;
			gpu.SendCommandSync([&] {
				textures.RefreshImages({&img_id, 1});
				refreshed_clean = textures.HasActiveOrGpuWrittenImages(defer_addr, sizeof(uint32_t));
			});
			if (ReadBackingWord(defer_addr, "could not read deferred image write backing") != 0x55667788u) {
				failure = "RefreshImages did not settle pending deferred WRITE_DATA on buffer-modified stale image";
			} else if (!refreshed_clean) {
				failure = "RefreshImages did not restore active state on refreshed buffer-modified stale image";
			}
		}

		if (failure == nullptr) {
			gpu.SendCommandSync([&] {
				textures.InvalidateMemoryFromGPU(image_addr, ImageSize, TextureCache::BufferWrite::Binding);
				(void)textures.InvalidateMemory(image_addr, ImageSize);
			});
			std::vector<uint32_t> cmd_clear_defer;
			AppendReleaseMem32(cmd_clear_defer, label_addr, 12u);
			AppendWaitRegMem32Equal(cmd_clear_defer, label_addr, 12u);
			AppendWriteData32(cmd_clear_defer, defer_addr, 0x778899aau);
			gpu.Submit(cmd_clear_defer);
			gpu.WaitForIdle();
			bool     cleared_ok     = false;
			bool     clear_kept_gpu = false;
			uint32_t settled_before = 0;
			gpu.SendCommandSync([&] {
				auto& scheduler = renderer.GetCommandScheduler();
				cleared_ok      = textures.ClearImageFromBuffer(scheduler.Current(), image_addr, ImageSize, 0u);
				settled_before  = ReadBackingWord(defer_addr, "could not read deferred clear settle backing");
				scheduler.Finish();
				scheduler.DrainPriorityOperations();
				clear_kept_gpu = textures.HasGpuWrittenImages(defer_addr, sizeof(uint32_t)) &&
				                 textures.IsSampledImageCurrent(img_id, desc);
			});
			if (!cleared_ok) {
				failure = "ClearImageFromBuffer did not clear stale buffer-modified image";
			} else if (settled_before != 0x778899aau) {
				failure = "ClearImageFromBuffer did not settle pending deferred WRITE_DATA before clearing";
			} else if (!clear_kept_gpu) {
				failure = "ClearImageFromBuffer did not retain clean GPU-modified state after settling deferred write";
			}
		}
	}
	return failure;
}

const char* ProbeDeferredWriteAroundGpuSiblingSkipsReadback(GraphicContext& graphics) {
	constexpr uint64_t Page         = 0x4000;
	constexpr uint64_t MapSize      = StrictWatch::MinSize + 2 * Page;
	constexpr uint32_t SiblingVal   = 0xA1B2C3D4u;
	constexpr uint32_t WriteVal     = 0x55667788u;
	constexpr uint32_t DmaVal       = 0x11223344u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, MapSize, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for deferred-write sibling test");
	const auto base       = reinterpret_cast<uint64_t>(guest);
	const auto page       = base + Page;
	const auto sibling    = page + 0x000u;
	const auto label_addr = page + 0x080u;
	const auto write_addr = page + 0x100u;
	const auto dma_addr   = page + 0x140u;
	const auto clock_addr = page + 0x180u;
	const auto copy_dst   = base + 2 * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, MapSize); }};

	const std::vector<uint8_t> zeros(MapSize, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu          = renderer.GetGpu();
		auto& buffers      = renderer.GetBufferCache();
		auto& scheduler    = renderer.GetCommandScheduler();
		auto& strict_watch = renderer.GetStrictWatch();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			renderer.GetTextureCache().UnmapMemory(base, MapSize);
			strict_watch.UnmapMemory(base, MapSize);
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, MapSize);
			renderer.ShutdownGpu();
		}};

		gpu.SendCommandSync([&] {
			(void)buffers.ObtainRange(sibling, sizeof(uint32_t), true, true);
			buffers.FillBuffer(sibling, sizeof(uint32_t), SiblingVal, false);
			scheduler.Flush();
		});
		const uint64_t watch_version = strict_watch.Watch(page, StrictWatch::MinSize);

		std::vector<uint32_t> cmd;
		AppendReleaseMem32(cmd, label_addr, 1u);
		AppendWaitRegMem32Equal(cmd, label_addr, 1u);
		AppendWriteData32(cmd, write_addr, WriteVal);
		cmd.push_back(KYTY_PM4(7, Pm4::IT_DMA_DATA, 0));
		cmd.push_back(2u << 29u);
		cmd.push_back(DmaVal);
		cmd.push_back(0u);
		cmd.push_back(Low32(dma_addr));
		cmd.push_back(High32(dma_addr));
		cmd.push_back(sizeof(uint32_t));
		cmd.push_back(KYTY_PM4(6, Pm4::IT_COPY_DATA, 0));
		cmd.push_back(0x4u | (1u << 8u) | (1u << 16u) | (1u << 30u));
		cmd.push_back(0u);
		cmd.push_back(0u);
		cmd.push_back(Low32(clock_addr));
		cmd.push_back(High32(clock_addr));
		gpu.Submit(cmd);
		gpu.WaitForIdle();

		bool sibling_still_gpu = false;
		gpu.SendCommandSync([&] {
			scheduler.Finish();
			scheduler.WaitPriorityOperations(scheduler.CurrentTick() - 1);
			sibling_still_gpu = buffers.IsRegionGpuModified(sibling, sizeof(uint32_t));
		});
		if (!sibling_still_gpu) {
			failure = "deferred write triggered a readback that evicted GPU-modified sibling bytes";
		}

		if (failure == nullptr) {
			std::vector<std::pair<uint64_t, uint64_t>> changed_runs;
			strict_watch.Changed(write_addr, sizeof(uint32_t), watch_version, changed_runs);
			if (changed_runs.empty()) {
				failure = "deferred write did not invalidate StrictWatch for GPU-modified sibling page";
			}
		}

		uint64_t clock_backing = 0;
		if (failure == nullptr) {
			const auto w = ReadBackingWord(write_addr, "could not read deferred write_addr backing");
			const auto d = ReadBackingWord(dma_addr, "could not read deferred dma_addr backing");
			Require(Libs::LibKernel::Memory::TryReadBacking(clock_addr, &clock_backing, sizeof(clock_backing)),
			        "could not read deferred clock_addr backing");
			if (w != WriteVal) {
				failure = "deferred WRITE_DATA value mismatch in backing";
			} else if (d != DmaVal) {
				failure = "deferred DMA_DATA value mismatch in backing";
			} else if (clock_backing == 0u) {
				failure = "deferred reference-clock copy wrote zero to backing";
			}
		}

		if (failure == nullptr) {
			gpu.SendCommandSync([&] {
				buffers.MaterializeWaitLabels(write_addr, sizeof(uint32_t));
				buffers.CopyBuffer(copy_dst, page, 0x200u, false, false);
				scheduler.Flush();
				scheduler.Finish();
				buffers.ReadMemory(copy_dst, 0x200u);
			});
			const auto c_sib   = ReadBackingWord(copy_dst + 0x000u, "could not read copied sibling");
			const auto c_write = ReadBackingWord(copy_dst + 0x100u, "could not read copied write_addr");
			const auto c_dma   = ReadBackingWord(copy_dst + 0x140u, "could not read copied dma_addr");
			uint64_t   c_clock = 0;
			Require(Libs::LibKernel::Memory::TryReadBacking(copy_dst + 0x180u, &c_clock, sizeof(c_clock)),
			        "could not read copied clock_addr");
			if (c_sib != SiblingVal) {
				failure = "GPU buffer sibling value was lost after deferred writes";
			} else if (c_write != WriteVal) {
				failure = "GPU buffer did not observe deferred WRITE_DATA value";
			} else if (c_dma != DmaVal) {
				failure = "GPU buffer did not observe deferred DMA_DATA value";
			} else if (c_clock == 0u || c_clock != clock_backing) {
				failure = "GPU buffer did not observe deferred reference-clock value";
			}
		}

		if (failure == nullptr) {
			const auto part_addr = page + 0x200u;
			const auto line_gpu  = page + 0x400u;
			const auto line_def  = page + 0x410u;
			constexpr uint32_t PartGpuVal  = 0xaaaa1111u;
			constexpr uint32_t LineGpuVal  = 0x12345678u;
			constexpr uint32_t LineDefVal  = 0x778899aau;
			const std::array<uint32_t, 4> part_words {0x0000deadu, 0xbbbb2222u, 0xcccc3333u, 0xdddd4444u};
			auto& textures = renderer.GetTextureCache();
			ImageId img_id {};
			gpu.SendCommandSync([&] {
				(void)buffers.ObtainRange(part_addr, sizeof(uint32_t), true, true);
				buffers.FillBuffer(part_addr, sizeof(uint32_t), PartGpuVal, false);
				(void)buffers.ObtainRange(line_gpu, sizeof(uint32_t), true, true);
				buffers.FillBuffer(line_gpu, sizeof(uint32_t), LineGpuVal, false);
				scheduler.Flush();
				scheduler.Finish();
				TextureCache::ImageDesc desc {};
				desc.type                 = TextureCache::BindingType::Texture;
				desc.info.data            = {line_gpu, 0};
				desc.info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
				desc.info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
				desc.info.type            = Prospero::ImageType::kColor2D;
				desc.info.extent          = vk::Extent3D {16u, 16u, 1u};
				desc.info.resources       = {.levels = 1u, .layers = 1u};
				desc.info.pitch           = 16u;
				desc.info.bytes_per_block = 4u;
				desc.info.samples         = 1u;
				desc.info.tile_mode       = Prospero::TileMode::kLinear;
				desc.info.UpdateSize();
				desc.view_info.format      = vk::Format::eR8G8B8A8Unorm;
				desc.view_info.type        = vk::ImageViewType::e2D;
				desc.view_info.aspect      = vk::ImageAspectFlagBits::eColor;
				desc.view_info.level_count = 1u;
				desc.view_info.layer_count = 1u;
				img_id = textures.FindImage(desc);
			});
			Require(static_cast<bool>(img_id), "could not register same-page linear image");
			renderer.WriteFromCompletion(reinterpret_cast<void*>(part_addr), part_words.data(),
			                             sizeof(part_words));
			renderer.WriteFromCompletion(reinterpret_cast<void*>(line_def), &LineDefVal, sizeof(LineDefVal));
			gpu.SendCommandSync([&] {
				textures.UpdateImage(img_id);
				buffers.CopyBuffer(copy_dst, part_addr, sizeof(part_words), false, false);
				buffers.CopyBuffer(copy_dst + 0x40u, line_gpu, 0x20u, false, false);
				scheduler.Flush();
				scheduler.Finish();
				buffers.ReadMemory(copy_dst, 0x60u);
			});
			const auto p0 = ReadBackingWord(copy_dst + 0x00u, "could not read partial overlap word 0");
			const auto p1 = ReadBackingWord(copy_dst + 0x04u, "could not read partial overlap word 1");
			const auto p2 = ReadBackingWord(copy_dst + 0x08u, "could not read partial overlap word 2");
			const auto p3 = ReadBackingWord(copy_dst + 0x0cu, "could not read partial overlap word 3");
			const auto l0 = ReadBackingWord(copy_dst + 0x40u, "could not read same-line gpu word");
			const auto l1 = ReadBackingWord(copy_dst + 0x50u, "could not read same-line deferred word");
			if (p0 != PartGpuVal) {
				failure = "partial-overlap deferred write clobbered GPU-dirty prefix";
			} else if (p1 != part_words[1] || p2 != part_words[2] || p3 != part_words[3]) {
				failure = "partial-overlap deferred write dropped clean tail subrange";
			} else if (l0 != LineGpuVal || l1 != LineDefVal) {
				failure = "same-line completion replay failed during locked image update";
			}
		}
	}
	return failure;
}

const char* ProbeCleanPm4PacketOnGpuModifiedPageSkipsReadback(GraphicContext& graphics) {
	constexpr uint64_t Page     = 0x4000;
	constexpr uint32_t Pattern1 = 0x13579BDFu;
	constexpr uint32_t Pattern2 = 0x2468ACE0u;
	constexpr uint32_t Pattern3 = 0x55AA33CCu;
	constexpr uint64_t ReadyBit = 1ull << 63u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for clean-packet false-sharing test");
	const auto base         = reinterpret_cast<uint64_t>(guest);
	const auto code_store1  = base + 0x000u;
	const auto code_store3  = base + 0x100u;
	const auto result_addr1 = base + 0x200u;
	const auto result_addr2 = base + 0x210u;
	const auto result_addr3 = base + 0x220u;
	const auto result_addr4 = base + 0x230u;
	const auto result_addr5 = base + 0x240u;
	const auto result_addr6 = base + 0x250u;
	const auto sync_label   = base + 0x260u;
	const auto gpu_addr     = base + Page + 0x000u;
	const auto ib_addr1     = base + Page + 0x400u;
	const auto pred_addr    = base + Page + 0x800u;
	const auto pred_addr2   = base + Page + 0xA00u;
	const auto ib_addr2     = base + 2 * Page + 0x000u;
	const auto cond_addr    = base + 2 * Page + 0x100u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 3 * Page); }};

	const std::vector<uint8_t> zeros(3 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	std::array<uint64_t, 32> pred_init {};
	pred_init.fill(ReadyBit | 10ull);
	Libs::LibKernel::Memory::WriteBacking(pred_addr, pred_init.data(), sizeof(pred_init));
	Libs::LibKernel::Memory::WriteBacking(pred_addr2, pred_init.data(), sizeof(pred_init));

	const auto sh_store1 = MakeStoreZeroShader(Pattern1);
	Libs::LibKernel::Memory::WriteBacking(code_store1, sh_store1.data(), sizeof(sh_store1));
	ShaderMapUserData(code_store1, {.type = Prospero::ShaderBinaryType::kCs,
	                                .code_size_bytes = static_cast<uint32_t>(sizeof(sh_store1))});

	const auto sh_store3 = MakeStoreZeroShader(Pattern3);
	Libs::LibKernel::Memory::WriteBacking(code_store3, sh_store3.data(), sizeof(sh_store3));
	ShaderMapUserData(code_store3, {.type = Prospero::ShaderBinaryType::kCs,
	                                .code_size_bytes = static_cast<uint32_t>(sizeof(sh_store3))});

	std::vector<uint32_t> ib1;
	AppendReleaseMem32(ib1, result_addr1, Pattern2);
	Libs::LibKernel::Memory::WriteBacking(ib_addr1, ib1.data(), ib1.size() * sizeof(uint32_t));

	std::vector<uint32_t> ib2;
	AppendReleaseMem32(ib2, result_addr2, 0xDEAD0001u);
	Libs::LibKernel::Memory::WriteBacking(ib_addr2, ib2.data(), ib2.size() * sizeof(uint32_t));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		Require(renderer.MapMemory(base, 3 * Page), "could not map memory into renderer for clean-packet test");
		Libs::LibKernel::Memory::InstallGpuResources(&renderer);
		KytyShim::InstallFaultChain();
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 3 * Page);
			renderer.UnmapMemory(base, 3 * Page);
			KytyShim::RemoveFaultChain();
			Libs::LibKernel::Memory::InstallGpuResources(nullptr);
			renderer.ShutdownGpu();
		}};

		std::vector<uint32_t> setup;
		AppendCsSetupAndDispatch(setup, code_store1, gpu_addr, 16u);
		gpu.Submit(setup);
		gpu.WaitForIdle();

		bool page_mod = false;
		bool ib_dirty = true;
		gpu.SendCommandSync([&] {
			auto& buffers = renderer.GetBufferCache();
			page_mod = buffers.IsRegionGpuModified(ib_addr1, 4u);
			ib_dirty = buffers.HasGpuDirtyBytes(ib_addr1, ib1.size() * sizeof(uint32_t));
		});
		if (!page_mod || ib_dirty) {
			failure = "setup did not leave ib_addr1 clean on a GPU-modified page";
		} else {
			std::vector<uint32_t> run_ib1 {
			    KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0),
			    Low32(ib_addr1),
			    High32(ib_addr1),
			    static_cast<uint32_t>(ib1.size()),
			};
			gpu.Submit(run_ib1);
			gpu.WaitForIdle();

			bool still_gpu_modified = false;
			gpu.SendCommandSync([&] {
				still_gpu_modified = renderer.GetBufferCache().IsRegionGpuModified(gpu_addr, 4u);
			});
			if (!still_gpu_modified) {
				failure = "clean PM4 packet on GPU-modified page triggered unnecessary readback";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_pred1;
			AppendSetPredicationOcclusion(cmd_pred1, 1u, pred_addr);
			AppendWriteData32(cmd_pred1, result_addr4, 0xBAD00001u, true);
			AppendClearPredication(cmd_pred1);
			gpu.Submit(cmd_pred1);
			gpu.WaitForIdle();

			bool still_gpu_modified = false;
			gpu.SendCommandSync([&] {
				still_gpu_modified = renderer.GetBufferCache().IsRegionGpuModified(gpu_addr, 4u);
			});
			if (!still_gpu_modified) {
				failure = "clean IT_SET_PREDICATION buffer on GPU-modified page triggered unnecessary readback";
			} else if (FinishAndReadWord(renderer, result_addr4) != 0u) {
				failure = "clean IT_SET_PREDICATION did not skip predicated packet when occlusion sum was zero";
			} else if (FinishAndReadWord(renderer, result_addr1) != Pattern2) {
				failure = "clean PM4 indirect buffer did not execute expected RELEASE_MEM";
			} else if (FinishAndReadWord(renderer, gpu_addr) != Pattern1) {
				failure = "neighboring GPU write on same page was corrupted";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_reseed;
			AppendCsSetupAndDispatch(cmd_reseed, code_store1, gpu_addr, 4u);
			gpu.Submit(cmd_reseed);
			gpu.WaitForIdle();

			bool page_mod2   = false;
			bool pred2_dirty = true;
			gpu.SendCommandSync([&] {
				auto& buffers = renderer.GetBufferCache();
				page_mod2   = buffers.IsRegionGpuModified(pred_addr2, sizeof(pred_init));
				pred2_dirty = buffers.HasGpuDirtyBytes(pred_addr2, sizeof(pred_init));
			});
			if (!page_mod2 || pred2_dirty) {
				failure = "setup did not leave pred_addr2 clean on a GPU-modified page";
			} else {
				std::binary_semaphore gate_entered {0};
				std::binary_semaphore gate_release {0};
				bool gate_released = false;
				const ScopeExit release_gate {[&] {
					if (!gate_released) {
						gate_released = true;
						gate_release.release();
					}
				}};
				gpu.SendCommand([&] {
					gate_entered.release();
					gate_release.acquire();
				});
				if (!gate_entered.try_acquire_for(std::chrono::seconds(2))) {
					failure = "execute thread did not enter gate for untracked decision-memory test";
				} else {
					std::vector<uint32_t> comp_pred;
					AppendCsSetupAndDispatch(comp_pred, code_store3, pred_addr2 + 8u, 4u);
					AppendReleaseMem32(comp_pred, sync_label, 1u);
					gpu.SubmitCompute(0x20u, comp_pred);

					std::vector<uint32_t> gfx_pred;
					AppendWaitRegMem32Equal(gfx_pred, sync_label, 1u);
					AppendSetPredicationOcclusion(gfx_pred, 1u, pred_addr2);
					AppendWriteData32(gfx_pred, result_addr6, Pattern3, true);
					AppendClearPredication(gfx_pred);
					gpu.Submit(gfx_pred);

					(void)WaitUntil([&] { return gpu.ExecutionWaiting(); }, 100);
					gate_released = true;
					gate_release.release();
					gpu.WaitForIdle();

					if (FinishAndReadWord(renderer, result_addr6) != Pattern3) {
						failure = "ReadDecisionMemory read stale backing while an untracked compute write was unexecuted";
					}
				}
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_pred2_setup;
			AppendCsSetupAndDispatch(cmd_pred2_setup, code_store3, pred_addr + 8u, 4u);
			gpu.Submit(cmd_pred2_setup);
			gpu.WaitForIdle();
			std::vector<uint32_t> cmd_pred2;
			AppendSetPredicationOcclusion(cmd_pred2, 1u, pred_addr);
			AppendWriteData32(cmd_pred2, result_addr5, Pattern3, true);
			AppendClearPredication(cmd_pred2);
			gpu.Submit(cmd_pred2);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, result_addr5) != Pattern3) {
				failure = "ReadDecisionMemory read stale backing for GPU-modified IT_SET_PREDICATION buffer";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd2;
			AppendCsSetupAndDispatch(cmd2, code_store3, ib_addr2 + 20u, 16u);
			AppendPfpSyncMe(cmd2);
			cmd2.push_back(KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0));
			cmd2.push_back(Low32(ib_addr2));
			cmd2.push_back(High32(ib_addr2));
			cmd2.push_back(static_cast<uint32_t>(ib2.size()));
			gpu.Submit(cmd2);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, result_addr2) != Pattern3) {
				failure = "ProcessPm4 read stale backing for GPU-modified PM4 packet bytes";
			}
		}

		if (failure == nullptr) {
			WriteBackingWord(cond_addr, 0u);
			WriteBackingWord(result_addr3, 0u);
			std::vector<uint32_t> cmd3_setup;
			AppendCsSetupAndDispatch(cmd3_setup, code_store3, cond_addr, 16u);
			gpu.Submit(cmd3_setup);
			gpu.WaitForIdle();
			std::vector<uint32_t> cmd3;
			AppendCondExec32EqualZero(cmd3, cond_addr, 5u);
			AppendWriteData32(cmd3, result_addr3, Pattern3, false);
			gpu.Submit(cmd3);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, result_addr3) != Pattern3) {
				failure = "CompareMemory read stale backing for GPU-modified IT_COND_EXEC word";
			}
		}
	}
	return failure;
}

const char* ProbeNoopEventsAndRedundantWritebacksSkipCallbacks(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for noop-event test");
	const auto base       = reinterpret_cast<uint64_t>(guest);
	const auto label_addr = base + Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 2 * Page); }};

	const std::vector<uint8_t> zeros(2 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 2 * Page);
			renderer.ShutdownGpu();
		}};

		const uint64_t emitted_before = gpu.EmittedOperations();
		std::vector<uint32_t> cmd;
		constexpr std::array<uint32_t, 4> NoopTypes {0x07u, 0x10u, 0x2cu, 0x2eu};
		for (uint32_t i = 0; i < 32u; ++i) {
			cmd.push_back(KYTY_PM4(2, EventWriteOpcode, 0));
			cmd.push_back(NoopTypes[i % NoopTypes.size()]);
		}
		for (uint32_t i = 0; i < 16u; ++i) {
			cmd.push_back(KYTY_PM4(8, ReleaseMemOpcode, 0));
			cmd.push_back(1u << 21u);
			cmd.push_back(0u);
			cmd.push_back(0u);
			cmd.push_back(0u);
			cmd.push_back(0u);
			cmd.push_back(0u);
			cmd.push_back(0u);
		}
		AppendReleaseMem32(cmd, label_addr, 1u);
		AppendWaitRegMem32Equal(cmd, label_addr, 1u);
		gpu.Submit(cmd);
		gpu.WaitForIdle();
		const uint64_t emitted_delta = gpu.EmittedOperations() - emitted_before;
		if (emitted_delta > 6u) {
			std::fprintf(stderr, "noop events and writebacks emitted=%llu expected<=6\n",
			             static_cast<unsigned long long>(emitted_delta));
			failure = "no-op EVENT_WRITE or redundant WriteBackImages emitted unnecessary callbacks";
		} else if (FinishAndReadWord(renderer, label_addr) != 1u) {
			failure = "RELEASE_MEM label did not write expected value after no-op events";
		}

		if (failure == nullptr) {
			const uint64_t wakeup_label = label_addr + 0x100u;
			Libs::LibKernel::Memory::WriteBacking(wakeup_label, zeros.data(), sizeof(uint32_t));
			std::vector<uint32_t> wait_cmd;
			AppendWaitRegMem32Equal(wait_cmd, wakeup_label, 0xCAFEBABEu);
			AppendReleaseMem32(wait_cmd, wakeup_label + 0x40u, 0x12345678u);
			gpu.Submit(wait_cmd);
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
			const uint32_t wake_value = 0xCAFEBABEu;
			std::vector<uint32_t> wake_cmd;
			AppendReleaseMem32(wake_cmd, wakeup_label, wake_value);
			gpu.SubmitCompute(0x20u, wake_cmd);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, wakeup_label + 0x40u) != 0x12345678u) {
				failure = "WAIT_REG_MEM did not wake and complete after NotifyLabelProgress";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> event_cmd;
			event_cmd.push_back(KYTY_PM4(2, EventWriteOpcode, 0));
			event_cmd.push_back(0x07u);
			AppendReleaseMem32(event_cmd, label_addr + 0x200u, 0xDEADBEEFu);
			AppendWaitRegMem32Equal(event_cmd, label_addr + 0x200u, 0xDEADBEEFu);
			gpu.Submit(event_cmd);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, label_addr + 0x200u) != 0xDEADBEEFu) {
				failure = "EVENT_WRITE(0x07) barrier path failed to complete subsequent label";
			}
		}
	}
	return failure;
}

const char* ProbeDmaDataGpuOrderedAfterWaitAndTracked(GraphicContext& graphics) {
	constexpr uint64_t Page         = 0x4000;
	constexpr int      CpuReadWrite = 0x03;
	constexpr uint64_t MapSize      = 5 * Page;
	constexpr uint32_t CopyWords    = 16u;
	constexpr uint32_t CopyBytes    = CopyWords * sizeof(uint32_t);
	constexpr uint32_t BigWords     = 256u;
	constexpr uint32_t BigBytes     = BigWords * sizeof(uint32_t);
	constexpr uint32_t LabelValue   = 0x55667788u;
	constexpr uint32_t UpdatedVal   = 0x99AABBCCu;
	void* mapped = nullptr;
	Require(sceKernelMapFlexibleMemory(&mapped, MapSize, CpuReadWrite, 0) == 0 && mapped != nullptr,
	        "could not map memory for DmaData GPU-ordered probe");
	const auto base      = reinterpret_cast<uint64_t>(mapped);
	const auto label1    = base + 0x040u;
	const auto label2    = base + 0x080u;
	const auto src_label = base + 0x0c0u;
	const auto src       = base + 0x200u;
	const auto big_src   = base + 0x400u;
	const auto dst       = base + Page + 0x200u;
	const auto dst2      = base + 2 * Page + 0x200u;
	const auto big_dst   = base + 3 * Page + 0x200u;
	const auto mod_src   = base + 4 * Page + 0x200u;
	const auto mod_dst   = base + 4 * Page + 0x800u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, MapSize); }};

	const std::vector<uint8_t> zeros(MapSize, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());
	std::array<uint32_t, CopyWords> pattern {};
	for (uint32_t i = 0; i < CopyWords; ++i) {
		pattern[i] = 0x11110000u + i;
	}
	Libs::LibKernel::Memory::WriteBacking(src, pattern.data(), CopyBytes);
	std::array<uint32_t, BigWords> big_pattern {};
	for (uint32_t i = 0; i < BigWords; ++i) {
		big_pattern[i] = 0x22220000u + i;
	}
	Libs::LibKernel::Memory::WriteBacking(big_src, big_pattern.data(), BigBytes);

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& buffers   = renderer.GetBufferCache();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			renderer.GetTextureCache().UnmapMemory(base, MapSize);
			renderer.GetStrictWatch().UnmapMemory(base, MapSize);
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, MapSize);
			renderer.ShutdownGpu();
		}};

		const auto append_dma_copy = [](std::vector<uint32_t>& cmd, uint64_t dst_addr, uint64_t src_addr,
		                                uint32_t bytes) {
			cmd.push_back(KYTY_PM4(7, Pm4::IT_DMA_DATA, 0));
			cmd.push_back(0u);
			cmd.push_back(Low32(src_addr));
			cmd.push_back(High32(src_addr));
			cmd.push_back(Low32(dst_addr));
			cmd.push_back(High32(dst_addr));
			cmd.push_back(bytes);
		};
		const auto append_dma_fill = [](std::vector<uint32_t>& cmd, uint64_t dst_addr, uint32_t value,
		                                uint32_t bytes) {
			cmd.push_back(KYTY_PM4(7, Pm4::IT_DMA_DATA, 0));
			cmd.push_back(2u << 29u);
			cmd.push_back(value);
			cmd.push_back(0u);
			cmd.push_back(Low32(dst_addr));
			cmd.push_back(High32(dst_addr));
			cmd.push_back(bytes);
		};

		std::vector<uint32_t> cmd;
		AppendReleaseMem32(cmd, label1, 1u);
		AppendReleaseMem32(cmd, label2, 2u);
		AppendWaitRegMem32Equal(cmd, label1, 1u);
		append_dma_copy(cmd, dst, src, CopyBytes);
		AppendWaitRegMem32Equal(cmd, label2, 2u);
		gpu.Submit(cmd);
		gpu.WaitForIdle();

		bool dst_gpu_modified = false;
		gpu.SendCommandSync([&] {
			dst_gpu_modified = buffers.IsRegionGpuModified(dst, CopyBytes);
			scheduler.Finish();
			buffers.ReadMemory(dst, CopyBytes);
		});
		if (dst_gpu_modified) {
			failure = "small clean-source DMA_DATA copy marked destination GPU-modified instead of deferring";
		}
		if (failure == nullptr) {
			std::array<uint32_t, CopyWords> actual {};
			Require(Libs::LibKernel::Memory::TryReadBacking(dst, actual.data(), CopyBytes),
			        "could not read small DMA_DATA destination backing");
			if (actual != pattern) {
				failure = "deferred small DMA_DATA copy bytes mismatch";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_big;
			AppendReleaseMem32(cmd_big, label1, 3u);
			AppendReleaseMem32(cmd_big, label2, 4u);
			AppendWaitRegMem32Equal(cmd_big, label1, 3u);
			append_dma_copy(cmd_big, big_dst, big_src, BigBytes);
			AppendWaitRegMem32Equal(cmd_big, label2, 4u);
			gpu.Submit(cmd_big);
			gpu.WaitForIdle();

			bool big_gpu_modified = false;
			gpu.SendCommandSync([&] {
				big_gpu_modified = buffers.IsRegionGpuModified(big_dst, BigBytes);
				scheduler.Finish();
				buffers.ReadMemory(big_dst, BigBytes);
			});
			if (!big_gpu_modified) {
				failure = "large DMA_DATA copy after WAIT_REG_MEM did not execute on GPU when force_gpu was active";
			}
			if (failure == nullptr) {
				std::array<uint32_t, BigWords> actual_big {};
				Require(Libs::LibKernel::Memory::TryReadBacking(big_dst, actual_big.data(), BigBytes),
				        "could not read large DMA_DATA destination backing");
				if (actual_big != big_pattern) {
					failure = "GPU-ordered large DMA_DATA copy bytes mismatch";
				}
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd_mod;
			AppendReleaseMem32(cmd_mod, label1, 5u);
			AppendWaitRegMem32Equal(cmd_mod, label1, 5u);
			append_dma_fill(cmd_mod, mod_src, UpdatedVal, 1024u);
			append_dma_copy(cmd_mod, mod_dst, mod_src, CopyBytes);
			gpu.Submit(cmd_mod);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				scheduler.Finish();
				buffers.ReadMemory(mod_dst, CopyBytes);
			});
			std::array<uint32_t, CopyWords> actual_mod {};
			Require(Libs::LibKernel::Memory::TryReadBacking(mod_dst, actual_mod.data(), CopyBytes),
			        "could not read GPU-modified-source DMA_DATA destination backing");
			if (std::ranges::any_of(actual_mod, [&](uint32_t word) { return word != UpdatedVal; })) {
				failure = "DMA_DATA copy from GPU-modified source returned stale bytes";
			}
		}

		if (failure == nullptr) {
			std::vector<uint32_t> cmd2;
			AppendReleaseMem32(cmd2, src_label, LabelValue);
			append_dma_copy(cmd2, dst2, src_label, sizeof(uint32_t));
			gpu.Submit(cmd2);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				scheduler.Finish();
				buffers.ReadMemory(dst2, sizeof(uint32_t));
			});
			const auto actual_label = ReadBackingWord(dst2, "could not read DMA_DATA settled label backing");
			if (actual_label != LabelValue) {
				failure = "DMA_DATA copy from deferred RELEASE_MEM label did not settle source";
			}
		}
	}
	return failure;
}

const char* ProbeDeferredWriteGpuOrderedOnGpuDirtyBytes(GraphicContext& graphics) {
	constexpr uint64_t Page         = 0x4000;
	constexpr int      CpuReadWrite = 0x03;
	constexpr uint64_t MapSize      = 2 * Page;
	constexpr uint32_t LabelVal     = 0xCAFE1234u;
	constexpr uint32_t DmaVal       = 0x778899AAu;
	constexpr std::array<uint32_t, 4> MultiVals {1u, 2u, 3u, 4u};
	void* mapped = nullptr;
	Require(sceKernelMapFlexibleMemory(&mapped, MapSize, CpuReadWrite, 0) == 0 && mapped != nullptr,
	        "could not map memory for GPU-ordered deferred write probe");
	const auto base         = reinterpret_cast<uint64_t>(mapped);
	const auto gate_addr    = base + 0x040u;
	const auto target_label = base + 0x100u;
	const auto target_multi = base + 0x140u;
	const auto target_dma   = base + 0x180u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, MapSize); }};

	const std::vector<uint8_t> zeros(MapSize, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& buffers   = renderer.GetBufferCache();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			renderer.GetTextureCache().UnmapMemory(base, MapSize);
			renderer.GetStrictWatch().UnmapMemory(base, MapSize);
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, MapSize);
			renderer.ShutdownGpu();
		}};

		gpu.SendCommandSync([&] {
			buffers.FillBuffer(target_label, sizeof(uint32_t), 0xAAAAAAAAu, false, true);
			buffers.FillBuffer(target_multi, MultiVals.size() * sizeof(uint32_t), 0xBBBBBBBBu, false, true);
			buffers.FillBuffer(target_dma, 4u * sizeof(uint32_t), 0xCCCCCCCCu, false, true);
			scheduler.Flush();
		});

		std::vector<uint32_t> cmd;
		AppendReleaseMem32(cmd, gate_addr, 1u);
		AppendWaitRegMem32Equal(cmd, gate_addr, 1u);
		AppendWriteData32(cmd, target_label, LabelVal);
		AppendWaitRegMem32Equal(cmd, target_label, LabelVal);
		AppendWriteData32(cmd, target_label, LabelVal + 1u);
		AppendWaitRegMem32Equal(cmd, target_label, LabelVal + 1u);
		cmd.push_back(KYTY_PM4(static_cast<uint32_t>(4u + MultiVals.size()), Pm4::IT_WRITE_DATA, 0));
		cmd.push_back(2u << 8u);
		cmd.push_back(Low32(target_multi));
		cmd.push_back(High32(target_multi));
		for (const auto value: MultiVals) {
			cmd.push_back(value);
		}
		cmd.push_back(KYTY_PM4(7, Pm4::IT_DMA_DATA, 0));
		cmd.push_back(2u << 29u);
		cmd.push_back(DmaVal);
		cmd.push_back(0u);
		cmd.push_back(Low32(target_dma));
		cmd.push_back(High32(target_dma));
		cmd.push_back(static_cast<uint32_t>(4u * sizeof(uint32_t)));
		gpu.Submit(cmd);
		gpu.WaitForIdle();

		gpu.SendCommandSync([&] {
			scheduler.Finish();
			buffers.ReadMemory(target_label, sizeof(uint32_t));
			buffers.ReadMemory(target_multi, MultiVals.size() * sizeof(uint32_t));
			buffers.ReadMemory(target_dma, 4u * sizeof(uint32_t));
		});
		if (ReadBackingWord(target_label, "could not read target_label backing") != LabelVal + 1u) {
			failure = "GPU-ordered deferred WRITE_DATA label mismatch";
		}
		if (failure == nullptr) {
			std::array<uint32_t, 4> actual_multi {};
			Require(Libs::LibKernel::Memory::TryReadBacking(target_multi, actual_multi.data(), sizeof(actual_multi)),
			        "could not read target_multi backing");
			if (actual_multi != MultiVals) {
				failure = "GPU-ordered deferred multi-word WRITE_DATA mismatch";
			}
		}
		if (failure == nullptr) {
			std::array<uint32_t, 4> actual_dma {};
			Require(Libs::LibKernel::Memory::TryReadBacking(target_dma, actual_dma.data(), sizeof(actual_dma)),
			        "could not read target_dma backing");
			if (actual_dma != std::array<uint32_t, 4> {DmaVal, DmaVal, DmaVal, DmaVal}) {
				failure = "GPU-ordered deferred DMA_DATA immediate fill mismatch";
			}
		}
	}
	return failure;
}

const char* ProbeHostRetryWakeupFast(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for host retry wakeup test");
	const auto base        = reinterpret_cast<uint64_t>(guest);
	const auto host_label  = base + 0x00u;
	const auto host_done   = base + 0x40u;
	const auto xq_label    = base + 0x80u;
	const auto xq_done     = base + 0xc0u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 2 * Page); }};

	const std::vector<uint8_t> zeros(2 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 2 * Page);
			renderer.ShutdownGpu();
		}};

		std::vector<uint32_t> cmd_host;
		AppendWaitRegMem32Equal(cmd_host, host_label, 0x77u);
		AppendWriteData32(cmd_host, host_done, 0x12345678u);
		gpu.Submit(cmd_host);

		if (!WaitUntil([&] { return HasBlockedAddress(gpu, host_label); }, 1500)) {
			failure = "host-backed WAIT_REG_MEM did not suspend on non-matching initial value";
		} else {
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			WriteBackingWord(host_label, 0x77u);
			if (!WaitUntil([&] { return ReadBackingWord(host_done, "could not read host_done") == 0x12345678u; }, 1000)) {
				failure = "host-backed WAIT_REG_MEM did not wake after host CPU write";
			}
		}

		if (failure == nullptr) {
			gpu.WaitForIdle();
			std::vector<uint32_t> cmd_xq;
			AppendWaitRegMem32Equal(cmd_xq, xq_label, 0x99u);
			AppendWriteData32(cmd_xq, xq_done, 0x87654321u);
			gpu.Submit(cmd_xq);
			if (!WaitUntil([&] { return HasBlockedAddress(gpu, xq_label); }, 1500)) {
				failure = "cross-queue WAIT_REG_MEM did not suspend on non-matching initial value";
			} else {
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
				std::vector<uint32_t> unblock;
				AppendWriteData32(unblock, xq_label, 0x99u);
				gpu.SubmitCompute(0x20u, unblock);
				gpu.WaitForIdle();
				if (FinishAndReadWord(renderer, xq_done) != 0x87654321u) {
					failure = "cross-queue WAIT_REG_MEM did not wake after other-queue write";
				}
			}
		}
	}
	return failure;
}

const char* ProbeHackMarksAndBatchedWaitLabels(GraphicContext& graphics) {
	constexpr uint64_t MapSize = 0x10000u;
	void*              guest   = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, MapSize, 0x03, 0) == 0 && guest != nullptr,
	        "could not map memory for hack marks and batched wait labels probe");
	const auto      base = reinterpret_cast<uint64_t>(guest);
	const ScopeExit unmap {[&] { (void)sceKernelMunmap(base, MapSize); }};
	const std::array<uint64_t, 4> addrs {base + 0x100u, base + 0x200u, base + 0x300u, base + 0x400u};
	const std::array<uint32_t, 4> vals {0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff00u};
	const uint64_t                gate = base + 0x800u;
	const std::array<uint32_t, 4> zeros {};
	for (size_t i = 0; i < addrs.size(); ++i) {
		Libs::LibKernel::Memory::WriteBacking(addrs[i], &zeros[i], sizeof(uint32_t));
	}
	Libs::LibKernel::Memory::WriteBacking(gate, &zeros[0], sizeof(uint32_t));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& buffers   = renderer.GetBufferCache();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			renderer.GetTextureCache().UnmapMemory(base, MapSize);
			renderer.GetStrictWatch().UnmapMemory(base, MapSize);
			BufferCacheTestAccess::DiscardGpuWrites(buffers, base, MapSize);
			renderer.ShutdownGpu();
		}};

		gpu.SendCommandSync([&] {
			const auto tick = scheduler.CurrentTick();
			for (size_t i = 0; i < addrs.size(); ++i) {
				const auto vaddr = addrs[i];
				const auto value = vals[i];
				scheduler.DeferLabelWrite(
				    [&renderer, vaddr, value] {
					    renderer.WriteFromCompletion(reinterpret_cast<void*>(vaddr), &value, sizeof(value));
				    },
				    vaddr, sizeof(value), value, CommandScheduler::LabelProducer::WriteData, false);
				buffers.NoteWaitLabel(vaddr, sizeof(value), tick);
			}
			renderer.PrepareHackMarks();
			for (const auto vaddr: addrs) {
				if (buffers.HasGpuDirtyBytes(vaddr, sizeof(uint32_t))) {
					failure = "PrepareHackMarks materialized an unrelated deferred wait label";
					break;
				}
			}
			if (failure == nullptr) {
				buffers.MaterializeWaitLabels(addrs[0], (addrs[3] - addrs[0]) + sizeof(uint32_t));
				for (const auto vaddr: addrs) {
					if (!buffers.HasGpuDirtyBytes(vaddr, sizeof(uint32_t))) {
						failure = "batched MaterializeWaitLabels missed a deferred wait label";
						break;
					}
				}
			}
			scheduler.Flush();
			scheduler.Finish();
			for (const auto vaddr: addrs) {
				buffers.ReadMemory(vaddr, sizeof(uint32_t));
			}
		});
		if (failure == nullptr) {
			for (size_t i = 0; i < addrs.size(); ++i) {
				if (ReadBackingWord(addrs[i], "could not read batched wait label backing") != vals[i]) {
					failure = "batched MaterializeWaitLabels wrote the wrong value";
					break;
				}
			}
		}
	}
	return failure;
}

const char* ProbeIndexedWaitLabelsAndSupersede(GraphicContext& graphics) {
	constexpr uint64_t MapSize = 0x10000u;
	void*              guest   = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, MapSize, 0x03, 0) == 0 && guest != nullptr,
	        "could not map memory for indexed wait label probe");
	const auto      base = reinterpret_cast<uint64_t>(guest);
	const ScopeExit unmap {[&] { (void)sceKernelMunmap(base, MapSize); }};
	const uint64_t  single_addr = base + 0x100u;
	const uint64_t  span_addr   = base + 0x0ffc;
	const uint64_t  mixed_addr  = base + 0x2100u;
	const uint32_t  zero        = 0u;
	Libs::LibKernel::Memory::WriteBacking(single_addr, &zero, sizeof(zero));
	Libs::LibKernel::Memory::WriteBacking(span_addr, &zero, sizeof(zero));
	Libs::LibKernel::Memory::WriteBacking(span_addr + 4u, &zero, sizeof(zero));
	Libs::LibKernel::Memory::WriteBacking(mixed_addr, &zero, sizeof(zero));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			renderer.GetTextureCache().UnmapMemory(base, MapSize);
			renderer.GetStrictWatch().UnmapMemory(base, MapSize);
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, MapSize);
			renderer.ShutdownGpu();
		}};

		bool superseded_ran   = false;
		bool superseded_seen  = false;
		bool keeper_ran       = false;
		bool keeper_cancelled = false;
		gpu.SendCommandSync([&] {
			const auto tick = scheduler.CurrentTick();
			scheduler.DeferLabelWrite(
			    [&renderer, single_addr, &superseded_ran, &superseded_seen] {
				    superseded_ran  = true;
				    superseded_seen = CommandScheduler::CurrentOperationSuperseded();
				    if (!superseded_seen) {
					    const uint32_t stale = 0xdeadbeefu;
					    renderer.WriteFromCompletion(reinterpret_cast<void*>(single_addr), &stale, sizeof(stale));
				    }
			    },
			    single_addr, sizeof(uint32_t), 0xdeadbeefu, CommandScheduler::LabelProducer::WriteData,
			    false, true);

			const auto single_info = scheduler.FindPendingWaitLabel(single_addr, sizeof(uint32_t));
			if (single_info.pending_tick != tick || !single_info.label || single_info.label->value != 0xdeadbeefu) {
				failure = "FindPendingWaitLabel missed single-page deferred label";
			}

			const auto fence = scheduler.SupersedeHostWrites(single_addr, sizeof(uint32_t));
			if (fence.id != 0) {
				failure = "SupersedeHostWrites returned a fence for a fully superseded label";
			}
			const auto after_cancel = scheduler.FindPendingWaitLabel(single_addr, sizeof(uint32_t));
			if (after_cancel.pending_tick != 0 || after_cancel.label.has_value()) {
				failure = "FindPendingWaitLabel still returned a superseded label";
			}

			if (failure == nullptr) {
				scheduler.DeferLabelWrite(
				    [&renderer, single_addr, &keeper_ran, &keeper_cancelled] {
					    keeper_ran       = true;
					    keeper_cancelled = CommandScheduler::CurrentOperationSuperseded();
					    const uint32_t fresh = 0x13579bdfu;
					    renderer.WriteFromCompletion(reinterpret_cast<void*>(single_addr), &fresh, sizeof(fresh));
				    },
				    single_addr, sizeof(uint32_t), 0x13579bdfu, CommandScheduler::LabelProducer::ReleaseMem,
				    false, true);
			}

			const std::array<uint32_t, 2> span_words {0x11112222u, 0x33334444u};
			if (failure == nullptr) {
				scheduler.DeferLabelWrite([] {}, span_addr, span_words,
				                          CommandScheduler::LabelProducer::WriteData, false);
				const auto lo = scheduler.FindPendingWaitLabel(span_addr, sizeof(uint32_t));
				const auto hi = scheduler.FindPendingWaitLabel(span_addr + 4u, sizeof(uint32_t));
				if (lo.pending_tick != tick || !lo.label || lo.label->value != span_words[0] ||
				    hi.pending_tick != tick || !hi.label || hi.label->value != span_words[1]) {
					failure = "FindPendingWaitLabel missed cross-page deferred label words";
				}
			}

			if (failure == nullptr) {
				scheduler.DeferOperation([] {}, mixed_addr, sizeof(uint32_t));
				scheduler.DeferLabelWrite([] {}, mixed_addr, sizeof(uint32_t), 0xabcdef01u,
				                          CommandScheduler::LabelProducer::WriteData, false);
				const auto mixed_info = scheduler.FindPendingWaitLabel(mixed_addr, sizeof(uint32_t));
				if (mixed_info.pending_tick != tick || mixed_info.label.has_value()) {
					failure = "FindPendingWaitLabel returned a label across an overlapping regular guest write";
				}
			}

			scheduler.Flush();
			scheduler.Finish();
			scheduler.DrainPriorityOperations();
		});
		if (failure == nullptr) {
			if (!superseded_ran || !superseded_seen) {
				failure = "superseded deferred label did not observe CurrentOperationSuperseded";
			} else if (!keeper_ran || keeper_cancelled) {
				failure = "subsequent deferred label was incorrectly marked superseded";
			} else if (ReadBackingWord(single_addr, "could not read single_addr backing") != 0x13579bdfu) {
				failure = "superseded label overwrote newer label value";
			}
		}
	}
	return failure;
}

const char* ProbeSetPredicationSkipsUnrelatedLabelDrain(GraphicContext& graphics) {
	constexpr uint64_t Page = 0x4000;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 2 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for predication label test");
	const auto base      = reinterpret_cast<uint64_t>(guest);
	const auto label     = base + 0x100u;
	const auto pred_addr = base + 0x200u;
	const auto cond_addr = base + 0x280u;
	const auto sentinel  = base + 0x300u;
	const ScopeExit free_guest {[&] { (void)sceKernelMunmap(base, 2 * Page); }};
	const std::vector<uint8_t> zeros(2 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 2 * Page);
			renderer.ShutdownGpu();
		}};

		uint64_t tick_before = 0;
		uint64_t tick_after  = 0;
		gpu.SendCommandSync([&] { tick_before = renderer.GetCommandScheduler().CurrentTick(); });
		std::vector<uint32_t> cmd;
		for (uint32_t v = 1u; v <= 4u; ++v) {
			AppendReleaseMem32(cmd, label, v);
			AppendWaitRegMem32Equal(cmd, label, v);
			AppendSetPredication32NonZero(cmd, 0u, pred_addr);
			AppendClearPredication(cmd);
		}
		AppendWriteData32(cmd, sentinel, 0xCAFEu);
		gpu.Submit(cmd);
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { tick_after = renderer.GetCommandScheduler().CurrentTick(); });
		if (tick_after - tick_before > 2u) {
			failure = "SET_PREDICATION forced unnecessary label drain flushes on clean backing";
		} else if (FinishAndReadWord(renderer, sentinel) != 0xCAFEu) {
			failure = "predication clear and clean backing predication did not preserve sentinel write";
		}

		WriteBackingWord(pred_addr, 0u);
		WriteBackingWord(sentinel, 0u);
		std::vector<uint32_t> cmd2;
		AppendReleaseMem32(cmd2, pred_addr, 1u);
		AppendWaitRegMem32Equal(cmd2, pred_addr, 1u);
		AppendSetPredication32NonZero(cmd2, 1u, pred_addr);
		AppendWriteData32(cmd2, sentinel, 0xBEEFu, true);
		AppendClearPredication(cmd2);
		gpu.Submit(cmd2);
		gpu.WaitForIdle();
		if (failure == nullptr && FinishAndReadWord(renderer, sentinel) != 0xBEEFu) {
			failure = "predicated WRITE_DATA did not observe pending write to predicate address";
		}

		WriteBackingWord(pred_addr, 0u);
		WriteBackingWord(sentinel, 0x1111u);
		std::vector<uint32_t> cmd3;
		AppendSetPredication32NonZero(cmd3, 1u, pred_addr);
		AppendWriteData32(cmd3, sentinel, 0xBAD0u, true);
		AppendClearPredication(cmd3);
		gpu.Submit(cmd3);
		gpu.WaitForIdle();
		if (failure == nullptr && FinishAndReadWord(renderer, sentinel) != 0x1111u) {
			failure = "predicated WRITE_DATA was not skipped when predicate word was zero";
		}

		WriteBackingWord(cond_addr, 0u);
		WriteBackingWord(sentinel, 0x1111u);
		uint64_t cond_before = 0;
		uint64_t cond_after  = 0;
		gpu.SendCommandSync([&] { cond_before = renderer.GetCommandScheduler().CurrentTick(); });
		std::vector<uint32_t> cmd4;
		for (uint32_t v = 1u; v <= 4u; ++v) {
			AppendReleaseMem32(cmd4, label, 10u + v);
			AppendWaitRegMem32Equal(cmd4, label, 10u + v);
			AppendCondExec32EqualZero(cmd4, cond_addr, 5u);
			AppendWriteData32(cmd4, sentinel, 0xDEAD0000u + v);
		}
		gpu.Submit(cmd4);
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] { cond_after = renderer.GetCommandScheduler().CurrentTick(); });
		if (failure == nullptr && cond_after - cond_before > 2u) {
			failure = "COND_EXEC forced unnecessary label drain flushes on clean backing";
		} else if (failure == nullptr && FinishAndReadWord(renderer, sentinel) != 0x1111u) {
			failure = "COND_EXEC did not skip WRITE_DATA when condition word was zero";
		}
	}
	return failure;
}

const char* ProbePendingWriteFilterAndCompaction(GraphicContext& graphics) {
	constexpr uint64_t Page     = 0x4000;
	constexpr uint64_t WideSize = 80u * 4096u;
	constexpr uint64_t MapSize  = 140u * Page;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, MapSize, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for pending-write filter test");
	const auto base          = reinterpret_cast<uint64_t>(guest);
	const auto pinned_addr   = base + Page;
	const auto disjoint_addr = base + 4u * Page;
	const auto reg_addr      = base + 6u * Page;
	const auto wide_addr     = base + 16u * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, MapSize); }};

	const std::vector<uint8_t> zeros(MapSize, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, MapSize);
			renderer.ShutdownGpu();
		}};

		gpu.WaitForIdle();
		const uint64_t executed   = GuestGpuPendingWriteTestAccess::Executed(gpu);
		auto           pinned_pub = std::make_shared<std::atomic_bool>(false);
		const uint32_t word       = 0x12345678u;
		GuestGpuPendingWriteTestAccess::NoteWrite(gpu, executed + 100u, pinned_addr, sizeof(word), &word, pinned_pub);
		std::vector<std::shared_ptr<std::atomic_bool>> pubs;
		pubs.reserve(64u);
		for (uint64_t i = 0; i < 64u; i++) {
			const uint64_t addr = wide_addr + i * 4096u;
			auto           pub  = std::make_shared<std::atomic_bool>(false);
			pubs.push_back(pub);
			GuestGpuPendingWriteTestAccess::NoteWrite(gpu, executed + 1u + i, addr, sizeof(word), &word, pub);
		}
		if (GuestGpuPendingWriteTestAccess::Count(gpu) != 65u) {
			failure = "unpublished pending writes were not all retained before compaction";
		}
		if (failure == nullptr) {
			for (const auto& pub: pubs) {
				pub->store(true, std::memory_order_release);
			}
			GuestGpuPendingWriteTestAccess::Forget(gpu);
			if (GuestGpuPendingWriteTestAccess::Count(gpu) != 1u ||
			    GuestGpuPendingWriteTestAccess::NonZeroFilterBuckets(gpu) != 1u) {
				failure = "mid-queue compaction did not reclaim published writes behind pinned publication write";
			}
		}
		if (failure == nullptr) {
			const uint64_t scans0 = GuestGpuPendingWriteTestAccess::ScanCount(gpu);
			for (int i = 0; i < 64; i++) {
				if (GuestGpuPendingWriteTestAccess::HasPending(gpu, disjoint_addr, 64u)) {
					failure = "disjoint query unexpectedly matched pinned pending write";
					break;
				}
			}
			if (failure == nullptr && GuestGpuPendingWriteTestAccess::ScanCount(gpu) != scans0) {
				failure = "disjoint pending-write query performed a linear scan";
			}
		}
		if (failure == nullptr && !GuestGpuPendingWriteTestAccess::HasPending(gpu, pinned_addr, sizeof(word))) {
			failure = "pending-write filter missed pinned unpublished write";
		}
		auto wide_pub = std::make_shared<std::atomic_bool>(false);
		if (failure == nullptr) {
			GuestGpuPendingWriteTestAccess::NoteWrite(gpu, executed + 101u, wide_addr, WideSize, nullptr, wide_pub);
			if (GuestGpuPendingWriteTestAccess::WideCount(gpu) != 1u) {
				failure = "wide pending write did not increment wide counter";
			} else if (!GuestGpuPendingWriteTestAccess::HasPending(gpu, wide_addr + 70u * 4096u, sizeof(word))) {
				failure = "wide pending write was missed by filter";
			}
		}
		if (failure == nullptr) {
			wide_pub->store(true, std::memory_order_release);
			GuestGpuPendingWriteTestAccess::Forget(gpu);
			if (GuestGpuPendingWriteTestAccess::WideCount(gpu) != 0u) {
				failure = "published wide pending write did not decrement wide counter";
			} else {
				const uint64_t scans1 = GuestGpuPendingWriteTestAccess::ScanCount(gpu);
				if (GuestGpuPendingWriteTestAccess::HasPending(gpu, disjoint_addr, 64u)) {
					failure = "disjoint query matched after wide write published";
				} else if (GuestGpuPendingWriteTestAccess::ScanCount(gpu) != scans1) {
					failure = "disjoint query scanned after wide write published";
				}
			}
		}
		if (failure == nullptr) {
			pinned_pub->store(true, std::memory_order_release);
			GuestGpuPendingWriteTestAccess::Forget(gpu);
			if (GuestGpuPendingWriteTestAccess::Count(gpu) != 0u ||
			    GuestGpuPendingWriteTestAccess::WideCount(gpu) != 0u ||
			    GuestGpuPendingWriteTestAccess::NonZeroFilterBuckets(gpu) != 0u) {
				failure = "pending-write filter refcounts did not return to zero";
			}
		}
		if (failure == nullptr) {
			const uint64_t scans_before_cmd = GuestGpuPendingWriteTestAccess::ScanCount(gpu);
			std::vector<uint32_t> cmd1;
			AppendReleaseMem32(cmd1, pinned_addr, 7u);
			for (int i = 0; i < 64; i++) {
				AppendSetShRegIndirect(cmd1, reg_addr, 0x240u, 1u);
			}
			gpu.Submit(cmd1);
			gpu.WaitForIdle();
			const uint64_t scan_delta = GuestGpuPendingWriteTestAccess::ScanCount(gpu) - scans_before_cmd;
			if (scan_delta >= 32u) {
				failure = "disjoint IT_SET_SH_REG_INDIRECT packets triggered excessive pending-write scans";
			}
		}
		if (failure == nullptr) {
			std::vector<uint32_t> cmd2;
			cmd2.push_back(KYTY_PM4(7, Pm4::IT_DMA_DATA, 0));
			cmd2.push_back(2u << 29u);
			cmd2.push_back(0xdeadbeefu);
			cmd2.push_back(0u);
			cmd2.push_back(Low32(wide_addr));
			cmd2.push_back(High32(wide_addr));
			cmd2.push_back(static_cast<uint32_t>(WideSize));
			AppendWriteData32(cmd2, reg_addr, 0u);
			AppendSetShRegIndirect(cmd2, reg_addr, 0x240u, 1u);
			gpu.Submit(cmd2);
			gpu.WaitForIdle();
			gpu.SendCommandSync([&] {
				scheduler.Flush();
				scheduler.Finish();
				scheduler.DrainPriorityOperations();
			});
			GuestGpuPendingWriteTestAccess::Forget(gpu);
			if (GuestGpuPendingWriteTestAccess::Count(gpu) != 0u ||
			    GuestGpuPendingWriteTestAccess::WideCount(gpu) != 0u ||
			    GuestGpuPendingWriteTestAccess::NonZeroFilterBuckets(gpu) != 0u) {
				failure = "pending-write state not clean after PM4 indirect-register and wide DMA submits";
			}
		}
	}
	return failure;
}

const char* ProbeNonFlipUconfigAndNopOnGpuModifiedPage(GraphicContext& graphics) {
	constexpr uint64_t Page     = 0x4000;
	constexpr uint32_t Pattern1 = 0x13579BDFu;
	constexpr uint32_t Pattern2 = 0x12345678u;
	constexpr uint32_t Pattern3 = 0x55AAu;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for uconfig/nop backing test");
	const auto base         = reinterpret_cast<uint64_t>(guest);
	const auto code_store   = base + 0x000u;
	const auto result_addr1 = base + 0x200u;
	const auto result_addr2 = base + 0x210u;
	const auto host_label   = base + 0x220u;
	const auto gpu_addr     = base + Page + 0x000u;
	const auto ib_addr1     = base + Page + 0x400u;
	const auto ib_addr2     = base + Page + 0x800u;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, 3 * Page); }};
	const std::vector<uint8_t> zeros(3 * Page, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());

	const auto sh_store = MakeStoreZeroShader(Pattern1);
	Libs::LibKernel::Memory::WriteBacking(code_store, sh_store.data(), sizeof(sh_store));
	ShaderMapUserData(code_store, {.type = Prospero::ShaderBinaryType::kCs,
	                               .code_size_bytes = static_cast<uint32_t>(sizeof(sh_store))});

	std::vector<uint32_t> ib1;
	ib1.push_back(KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER));
	ib1.push_back(0u);
	ib1.push_back(KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1u));
	ib1.push_back(Pm4::SQ_THREAD_TRACE_USERDATA_2);
	ib1.push_back(0x00000001u);
	AppendReleaseMem32(ib1, result_addr1, Pattern2);
	Libs::LibKernel::Memory::WriteBacking(ib_addr1, ib1.data(), ib1.size() * sizeof(uint32_t));

	std::vector<uint32_t> ib2;
	ib2.push_back(KYTY_PM4(3, Pm4::IT_SET_UCONFIG_REG, 1u));
	ib2.push_back(Pm4::SQ_THREAD_TRACE_USERDATA_2);
	ib2.push_back(0x00000002u);
	AppendWaitRegMem32Equal(ib2, host_label, 0xAAu);
	AppendReleaseMem32(ib2, result_addr2, Pattern3);
	Libs::LibKernel::Memory::WriteBacking(ib_addr2, ib2.data(), ib2.size() * sizeof(uint32_t));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu = renderer.GetGpu();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, 3 * Page);
			renderer.ShutdownGpu();
		}};

		std::vector<uint32_t> cmd_seed;
		AppendCsSetupAndDispatch(cmd_seed, code_store, gpu_addr, 4u);
		gpu.Submit(cmd_seed);
		gpu.WaitForIdle();

		bool page_mod_before = false;
		bool ib_dirty_before = true;
		gpu.SendCommandSync([&] {
			auto& buffers = renderer.GetBufferCache();
			page_mod_before = buffers.IsRegionGpuModified(ib_addr1, 64u);
			ib_dirty_before = buffers.HasGpuDirtyBytes(ib_addr1, 64u);
		});
		if (!page_mod_before || ib_dirty_before) {
			return "setup did not leave ib_addr1 clean on a GPU-modified page";
		}

		std::vector<uint32_t> cmd1;
		cmd1.push_back(KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0));
		cmd1.push_back(Low32(ib_addr1));
		cmd1.push_back(High32(ib_addr1));
		cmd1.push_back(static_cast<uint32_t>(ib1.size()));
		gpu.Submit(cmd1);
		gpu.WaitForIdle();

		bool page_mod_after = false;
		gpu.SendCommandSync([&] {
			page_mod_after = renderer.GetBufferCache().IsRegionGpuModified(ib_addr1, 64u);
		});
		if (!page_mod_after) {
			failure = "non-flip IT_NOP or IT_SET_UCONFIG_REG triggered unnecessary readback on GPU-modified page";
		} else if (FinishAndReadWord(renderer, result_addr1) != Pattern2) {
			failure = "non-flip uconfig and nop indirect buffer did not execute expected RELEASE_MEM";
		}

		if (failure == nullptr) {
			ReadbackExecutorGate gate(gpu);
			Require(gate.Arm(std::chrono::milliseconds(500)), "could not arm executor gate for packet wait test");
			std::vector<uint32_t> cmd_wait;
			AppendCsSetupAndDispatch(cmd_wait, code_store, gpu_addr, 4u);
			cmd_wait.push_back(KYTY_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0));
			cmd_wait.push_back(Low32(ib_addr2));
			cmd_wait.push_back(High32(ib_addr2));
			cmd_wait.push_back(static_cast<uint32_t>(ib2.size()));
			gpu.Submit(cmd_wait);
			(void)gate.WaitForEntry(std::chrono::milliseconds(200));
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
			gate.Release();
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
			WriteBackingWord(host_label, 0xAAu);
			gpu.WaitForIdle();
			if (FinishAndReadWord(renderer, result_addr2) != Pattern3) {
				failure = "stale m_packet_wait_sequence prevented subsequent WAIT_REG_MEM completion";
			}
		}
	}
	return failure;
}

const char* ProbeWaitLabelSkipsSpuriousExecutionWakeup(GraphicContext& graphics) {
	constexpr uint64_t Page    = 0x4000;
	constexpr uint64_t MapSize = 4u * Page;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, MapSize, 0x03, 0) == 0 && guest != nullptr,
	        "could not map flexible memory for execution-wait wakeup test");
	const auto base      = reinterpret_cast<uint64_t>(guest);
	const auto pred_addr = base + Page;
	const auto dst_addr  = base + 2u * Page;
	const ScopeExit cleanup {[&] { (void)sceKernelMunmap(base, MapSize); }};

	const std::vector<uint8_t> zeros(MapSize, 0u);
	Libs::LibKernel::Memory::WriteBacking(base, zeros.data(), zeros.size());
	const uint64_t pred_val = 0u;
	Libs::LibKernel::Memory::WriteBacking(pred_addr, &pred_val, sizeof(pred_val));

	const char* failure = nullptr;
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		auto& gpu       = renderer.GetGpu();
		auto& scheduler = renderer.GetCommandScheduler();
		const ScopeExit shutdown {[&] {
			gpu.WaitForIdle();
			BufferCacheTestAccess::DiscardGpuWrites(renderer.GetBufferCache(), base, MapSize);
			renderer.ShutdownGpu();
		}};

		gpu.WaitForIdle();
		ReadbackExecutorGate gate(gpu);
		Require(gate.Arm(std::chrono::milliseconds(500)), "could not arm executor gate");
		gpu.SendCommand([] {});
		if (!gate.WaitForEntry(std::chrono::milliseconds(200))) {
			gate.Release();
			return "executor gate did not enter in time";
		}

		std::vector<uint32_t> cmd;
		AppendSetPredication32NonZero(cmd, 0u, pred_addr);
		AppendWriteData32(cmd, dst_addr, 0x778899aau, true);
		AppendClearPredication(cmd);
		gpu.Submit(cmd);

		(void)WaitUntil([&] { return gpu.ExecutionWaiting(); }, 200);
		const uint64_t skips_before = GuestGpuExecWaitTestAccess::ExecWaitSkips(gpu);
		for (int i = 0; i < 6; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(3));
			GuestGpuExecWaitTestAccess::NotifyLabel(gpu);
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
		const uint64_t skips_after = GuestGpuExecWaitTestAccess::ExecWaitSkips(gpu);
		gate.Release();
		gpu.WaitForIdle();
		gpu.SendCommandSync([&] {
			scheduler.Flush();
			scheduler.Finish();
			scheduler.DrainPriorityOperations();
		});
		if (skips_after <= skips_before) {
			failure = "WaitLabel did not keep execution-sequence blocked queue asleep on unrelated label progress";
		} else if (ReadBackingWord(dst_addr, "could not read predicated dst_addr backing") != 0x778899aau) {
			failure = "execution-sequence blocked queue did not wake and execute after gate release";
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
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: %s, no usable Vulkan device (%s)\n",
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (const auto* failure = ProbeKnownReleaseMemNoFalseSuspend(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeCpuCleanWaitCondAndIndirectRegs(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeShaderWriteSafety(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeCrossQueueUntrackedFloor(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeStaleCpuDirtyImageAllowsLabelCoalescing(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeStaleBufferModifiedCpuDirtyImageAllowsLabelCoalescing(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeDeferredWriteAroundGpuSiblingSkipsReadback(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeCleanPm4PacketOnGpuModifiedPageSkipsReadback(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeNoopEventsAndRedundantWritebacksSkipCallbacks(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeDmaDataGpuOrderedAfterWaitAndTracked(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeDeferredWriteGpuOrderedOnGpuDirtyBytes(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeHostRetryWakeupFast(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeHackMarksAndBatchedWaitLabels(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeIndexedWaitLabelsAndSupersede(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeSetPredicationSkipsUnrelatedLabelDrain(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbePendingWriteFilterAndCompaction(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeNonFlipUconfigAndNopOnGpuModifiedPage(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		if (const auto* failure = ProbeWaitLabelSkipsSpuriousExecutionWakeup(gpu.graphics)) {
			std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", failure);
			return 1;
		}
		std::printf("kyty_shim_cp_targeted_waits: ok\n");
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "kyty_shim_cp_targeted_waits: FAILED: %s\n", error.what());
		return 1;
	}
}

}

extern "C" int RunKytyCpTargetedWaitsTest() {
	return RunAllProbes();
}
