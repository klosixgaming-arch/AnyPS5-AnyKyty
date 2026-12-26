#include "TestVulkanDevice.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace Libs::Graphics;

namespace Libs::Graphics {

struct IndirectDispatchTestAccess {
	static uint64_t ReadbackCount(const BufferCache& cache) { return cache.m_readback_count; }
	static void DiscardGpuWrites(BufferCache& cache, uint64_t address, uint64_t size) {
		cache.DiscardGpuWrites(address, size);
	}
};

}

namespace {

constexpr uint64_t Page = 0x4000;
constexpr uint32_t Format32UInt = 20;
constexpr uint32_t DispatchMode = 0x41;
constexpr uint32_t Sentinel = 0x5aa55aa5;
constexpr std::array SentinelShader {
	0x7e0002ffu, Sentinel, 0xe0700000u, 0x80000000u, 0xbf810000u,
};
constexpr std::array DimensionsShader {
	0x7e0002ffu, 3u, 0xe0700000u, 0x80000000u,
	0x7e0002ffu, 2u, 0xe0700004u, 0x80000000u,
	0x7e0002ffu, 2u, 0xe0700008u, 0x80000000u,
	0xbf810000u,
};
constexpr std::array CounterShader {
	0x7e000281u, 0xe0c80000u, 0x80000000u, 0xbf810000u,
};
constexpr std::array<uint32_t, 8> FormattedCopyShader {
	0x8f088608u, 0x4a000008u, 0xe0002000u, 0x80000100u,
	0xbf8c3f70u, 0xe0102000u, 0x80010100u, 0xbf810000u,
};
constexpr std::array<uint32_t, 8> FormattedCopyX4Shader {
	0x8f088608u, 0x4a000008u, 0xe00c2000u, 0x80000100u,
	0xbf8c3f70u, 0xe01c2000u, 0x80010100u, 0xbf810000u,
};
constexpr std::array<uint32_t, 8> RawCopyX4Shader {
	0x8f088608u, 0x4a000008u, 0xe0382000u, 0x80000100u,
	0xbf8c3f70u, 0xe0782000u, 0x80010100u, 0xbf810000u,
};
constexpr std::array<uint32_t, 20> ColorImage2DClearShader {
	0x8f108310u, 0x8f118311u, 0x4a000010u, 0x4a020211u,
	0x9392ff0fu, 0x00100010u, 0x7d880212u, 0x87fe6a7eu,
	0x7d88000eu, 0x87fe6a7eu, 0xbf880008u, 0x4a04000cu,
	0x4a06020du, 0x7e080208u, 0x7e0a0209u, 0x7e0c020au,
	0x7e0e020bu, 0xf0201f08u, 0x00000402u, 0xbf810000u,
};

struct GpuWritesCleanup {
	BufferCache& cache;
	uint64_t args;
	uint64_t output = 0;
	~GpuWritesCleanup() {
		IndirectDispatchTestAccess::DiscardGpuWrites(cache, args, Page);
		if (output != 0) IndirectDispatchTestAccess::DiscardGpuWrites(cache, output, Page);
	}
};

void Require(bool passed, const char* description) {
	if (!passed) throw std::runtime_error(description);
}

void WaitForTick(CommandScheduler& scheduler, uint64_t tick) {
	auto& master = scheduler.GetMasterSemaphore();
	const auto semaphore = master.Handle();
	const vk::SemaphoreWaitInfo info {
		.semaphoreCount = 1, .pSemaphores = &semaphore, .pValues = &tick};
	Require(scheduler.Graphics().device.waitSemaphores(info, 5'000'000'000) == vk::Result::eSuccess,
	        "GPU dispatch did not finish");
	master.Refresh();
	scheduler.WaitPriorityOperations(tick);
}

void Dispatch(CommandProcessor& processor, uint64_t code, uint64_t output, uint32_t size,
              uint64_t args = 0) {
	constexpr uint32_t Control = (0x01016facu & ~(0x7fu << 12u)) |
	                             (Format32UInt << 12u) | (3u << 28u);
	std::vector<uint32_t> commands {
		KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code >> 8u),
		static_cast<uint32_t>(code >> 40u),
		KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, 0,
		KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, 4u << 1u,
		KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 1, 1, 1,
		KYTY_PM4(6, Pm4::IT_SET_SH_REG, 0), 0x240, static_cast<uint32_t>(output),
		static_cast<uint32_t>((output >> 32u) & 0xffffu), size, Control,
	};
	if (args != 0) {
		commands.insert(commands.end(), {
			KYTY_PM4(4, Pm4::IT_DISPATCH_INDIRECT, 0), static_cast<uint32_t>(args),
			static_cast<uint32_t>(args >> 32u), DispatchMode,
		});
	} else {
		commands.insert(commands.end(), {
			KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, DispatchMode,
		});
	}
	Pm4Execution execution;
	Require(processor.Process(execution, commands) == Pm4ProcessResult::Complete,
	        "the compute dispatch did not finish recording");
}

void Complete(CommandScheduler& scheduler) {
	const auto tick = scheduler.CurrentTick();
	scheduler.Flush();
	WaitForTick(scheduler, tick);
}

uint32_t ReadCounter(BufferCache& cache, uint64_t address) {
	uint32_t value = 0;
	cache.ReadMemory(address, sizeof(value));
	Require(Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value)),
	        "could not read the output counter");
	return value;
}

void ProbeBulkClearReadback(GraphicContext& graphics) {
	constexpr uint32_t GpuValue = 0x1234abcd;
	constexpr uint64_t GpuBytes = 7 * sizeof(GpuValue);
	constexpr std::array<uint32_t, 2> cleared {};
	constexpr std::array expected {
	    Sentinel, 0u, 0u, GpuValue, GpuValue, GpuValue, GpuValue, GpuValue, Sentinel,
	};
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map synthetic bulk-clear memory");
	const auto address = reinterpret_cast<uint64_t>(guest);
	const auto target = address + sizeof(GpuValue);
	std::array<uint32_t, expected.size()> initial;
	initial.fill(Sentinel);
	Libs::LibKernel::Memory::WriteBacking(address, initial.data(), sizeof(initial));
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& cache = renderer.GetBufferCache();
		Require(renderer.MapMemory(address, Page), "could not register synthetic bulk-clear memory");
		GpuWritesCleanup cleanup {cache, address};
		const auto [buffer, offset] = cache.ObtainRange(target, GpuBytes, true);
		buffer->Fill(offset, GpuBytes, GpuValue);
		(void)cache.CommitWriteTicks();
		Complete(scheduler);
		std::array<uint32_t, expected.size()> observed {};
		Require(cache.HasGpuDirtyBytes(target, GpuBytes) &&
		        Libs::LibKernel::Memory::TryReadBacking(address, observed.data(), sizeof(observed)) &&
		        observed == initial, "GPU fill was not isolated from the guest backing");
		const auto previous = BufferCache::ExchangeReadbackBulkStore({target, sizeof(cleared)});
		cache.ReadMemory(target, 1, true, true);
		(void)BufferCache::ExchangeReadbackBulkStore(previous);
		Libs::LibKernel::Memory::WriteBacking(target, cleared.data(), sizeof(cleared));
		Require(Libs::LibKernel::Memory::TryReadBacking(address, observed.data(), sizeof(observed)) &&
		        observed == expected, "bulk clear did not preserve GPU bytes and neighboring canaries");
	}
	Require(sceKernelMunmap(address, Page) == 0, "could not unmap synthetic bulk-clear memory");
}

void Probe(GraphicContext& graphics) {
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 3 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map synthetic guest memory");
	const auto code = reinterpret_cast<uint64_t>(guest);
	const auto sentinel_code = code;
	const auto dimensions_code = code + 0x100;
	const auto counter_code = code + 0x200;
	const auto clamp_code = code + 0x300;
	const auto args = code + Page;
	const auto output = code + 2 * Page;
	const auto max_y = graphics.GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount[1];
	const uint32_t over_y = max_y < UINT32_MAX ? max_y + 1u : max_y;
	const std::array<uint32_t, 10> clamp_shader {
	    0x7e0002ffu, 0u, 0xe0700000u, 0x80000000u,
	    0x7e0002ffu, over_y, 0xe0700004u, 0x80000000u,
	    0x7e0002ffu, 1u,
	};
	const std::array<uint32_t, 13> clamp_full_shader {
	    clamp_shader[0], clamp_shader[1], clamp_shader[2], clamp_shader[3],
	    clamp_shader[4], clamp_shader[5], clamp_shader[6], clamp_shader[7],
	    clamp_shader[8], clamp_shader[9], 0xe0700008u, 0x80000000u,
	    0xbf810000u,
	};
	std::memcpy(reinterpret_cast<void*>(sentinel_code), SentinelShader.data(),
	            SentinelShader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(dimensions_code), DimensionsShader.data(),
	            DimensionsShader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(counter_code), CounterShader.data(),
	            CounterShader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(clamp_code), clamp_full_shader.data(),
	            clamp_full_shader.size() * sizeof(uint32_t));
	ShaderMapUserData(sentinel_code, {.type = Prospero::ShaderBinaryType::kCs,
	                                 .code_size_bytes = static_cast<uint32_t>(SentinelShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(dimensions_code, {.type = Prospero::ShaderBinaryType::kCs,
	                                   .code_size_bytes = static_cast<uint32_t>(DimensionsShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(counter_code, {.type = Prospero::ShaderBinaryType::kCs,
	                                .code_size_bytes = static_cast<uint32_t>(CounterShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(clamp_code, {.type = Prospero::ShaderBinaryType::kCs,
	                              .code_size_bytes = static_cast<uint32_t>(clamp_full_shader.size() * sizeof(uint32_t))});
	const uint32_t zero = 0;
	Libs::LibKernel::Memory::WriteBacking(output, &zero, sizeof(zero));
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& cache = renderer.GetBufferCache();
		GpuWritesCleanup cleanup {cache, args, output};
		Dispatch(processor, counter_code, output, sizeof(uint32_t));
		Complete(scheduler);
		if (GpuBreadcrumbs::PerOperation() && graphics.buffer_marker_enabled && StallSnapshot::Enabled()) {
			const auto tick = scheduler.CurrentTick() - 1;
			const auto path = StallSnapshot::Write(graphics, tick, tick, "synthetic dispatch completed");
			std::ifstream file(path);
			std::string line;
			bool attributed = false;
			while (std::getline(file, line)) {
				if (line.starts_with("last finished:") && line.find("type=dispatch CS=0x") != std::string::npos) attributed = true;
			}
			Require(attributed, "the completed dispatch marker did not resolve to its compute program");
		}
		Require(ReadCounter(cache, output) == 1, "the direct counter control produced the wrong count");
		Dispatch(processor, sentinel_code, args + 12, sizeof(uint32_t));
		Complete(scheduler);
		Require(cache.HasGpuDirtyBytes(args + 12, sizeof(uint32_t)),
		        "the GPU-written neighbor was not tracked");
		const auto readbacks_before = IndirectDispatchTestAccess::ReadbackCount(cache);
		const std::array<uint32_t, 3> cpu_dimensions {2, 3, 1};
		Require(renderer.WriteAroundGpuWrites(reinterpret_cast<void*>(args), cpu_dimensions.data(),
		                                     sizeof(cpu_dimensions)),
		        "could not write CPU dispatch dimensions");
		Require(!cache.HasGpuDirtyBytes(args, sizeof(cpu_dimensions)),
		        "the CPU-written dimensions are GPU-dirty");
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		Complete(scheduler);
		const auto readbacks_after = IndirectDispatchTestAccess::ReadbackCount(cache);
		Require(readbacks_after == readbacks_before,
		        "indirect dispatch read back the neighboring GPU-written value");
		Require(cache.HasGpuDirtyBytes(args + 12, sizeof(uint32_t)),
		        "indirect dispatch consumed the neighboring GPU-written value");
		const auto cpu_count = ReadCounter(cache, output);
		if (cpu_count != 7) std::fprintf(stderr, "CPU indirect counter: %u, expected 7\n", cpu_count);
		Require(cpu_count == 7, "CPU-written dimensions produced the wrong count");
		Require(IndirectDispatchTestAccess::ReadbackCount(cache) > readbacks_before,
		        "the output read did not exercise the readback counter");
		const std::array<uint32_t, 3> zero_dimensions {0, 2, 3};
		Require(renderer.WriteAroundGpuWrites(reinterpret_cast<void*>(args), zero_dimensions.data(),
		                                     sizeof(zero_dimensions)),
		        "could not write zero dispatch dimensions");
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		Complete(scheduler);
		Require(ReadCounter(cache, output) == 7, "zero dimensions executed compute threads");
		Dispatch(processor, dimensions_code, args, sizeof(cpu_dimensions));
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		Complete(scheduler);
		const auto gpu_count = ReadCounter(cache, output);
		Require(gpu_count == 19, "GPU-written dimensions produced the wrong count");
		const auto batch_tick = scheduler.CurrentTick();
		Dispatch(processor, dimensions_code, args, sizeof(cpu_dimensions));
		const auto barriers_before_indirect = CommandRecorder::RecordedBarriers();
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		const auto gpu_indirect_barriers = CommandRecorder::RecordedBarriers() - barriers_before_indirect;
		Require(gpu_indirect_barriers <= 2,
		        "GPU-written indirect dispatch emitted a redundant write-hazard barrier");
		if (max_y < UINT32_MAX) {
			Dispatch(processor, clamp_code, args, sizeof(cpu_dimensions));
			Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		}
		Dispatch(processor, dimensions_code, args, sizeof(cpu_dimensions));
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		Require(scheduler.CurrentTick() == batch_tick, "batched indirect dispatches crossed a submission tick");
		Complete(scheduler);
		scheduler.PopPendingOperations();
		const auto batched_count = ReadCounter(cache, output);
		Require(batched_count == 43, "batched same-tick GPU indirect dispatches produced the wrong count");
		constexpr uint32_t BurstDispatches = 1100;
		const auto         burst_tick      = scheduler.CurrentTick();
		Dispatch(processor, dimensions_code, args, sizeof(cpu_dimensions));
		for (uint32_t i = 0; i < BurstDispatches; ++i) {
			Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		}
		Require(scheduler.CurrentTick() == burst_tick, "burst indirect dispatches crossed a submission tick");
		Complete(scheduler);
		scheduler.PopPendingOperations();
		const auto burst_count = ReadCounter(cache, output);
		Require(burst_count == batched_count + BurstDispatches * 12u,
		        "burst same-tick GPU indirect dispatches produced the wrong count");
		Dispatch(processor, dimensions_code, args, sizeof(cpu_dimensions));
		Dispatch(processor, counter_code, output, sizeof(uint32_t), args);
		Complete(scheduler);
		scheduler.PopPendingOperations();
		const auto reuse_count = ReadCounter(cache, output);
		Require(reuse_count == burst_count + 12u,
		        "post-burst GPU indirect dispatch produced the wrong count");
		std::printf(
		    "CPU dispatch readbacks %llu -> %llu; counter direct 1, CPU %u, zero 7, GPU %u, batched %u, burst %u, reuse %u; indirect barriers %llu\n",
		    static_cast<unsigned long long>(readbacks_before),
		    static_cast<unsigned long long>(readbacks_after), cpu_count, gpu_count, batched_count, burst_count,
		    reuse_count, static_cast<unsigned long long>(gpu_indirect_barriers));
	}
	Require(sceKernelMunmap(code, 3 * Page) == 0, "could not unmap synthetic guest memory");
}

void ProbeComputeLinearBufferCopy(GraphicContext& graphics) {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	namespace IR         = Recompiler::IR;
	const auto verify_plan = [](std::span<const uint32_t> words, uint32_t expected_words,
	                            uint32_t expected_raw) {
		ShaderComputeInputInfo info {};
		info.wave_size          = 64;
		info.host_subgroup_size = 32;
		info.threads_num[0]     = 64;
		info.threads_num[1]     = 1;
		info.threads_num[2]     = 1;
		info.thread_ids_num     = 1;
		info.group_id[0]        = true;
		info.workgroup_register = 8;
		std::array<uint32_t, 16> user_data {};
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = expected_raw ? 0x23602ull : 0x23601ull;
		options.user_data          = user_data;
		options.input_info.compute = &info;
		const std::vector<uint32_t> code(words.begin(), words.end());
		const auto                  source     = Recompiler::PrepareShaderSource(code, options);
		auto                        translated = Recompiler::TranslateProgram(source.decoded, options);
		const auto                  plan       = IR::ExtractResourcePlan(translated.program);
		const auto&                 fill       = plan.uniform_fill.fill;
		Require(fill.kind == IR::UniformFillKind::Copy && fill.words == expected_words &&
		            fill.source == 0u && fill.resource == 1u && fill.group_stride[0] == 64u &&
		            fill.pattern_elements == expected_raw,
		        "linear buffer copy shader was not recognized as UniformFillKind::Copy");
		std::vector<uint8_t> serialized;
		IR::EncodeFailure    failure;
		IR::ResourcePlan     roundtrip;
		Require(IR::SaveResourcePlan(plan, serialized, failure) &&
		            IR::LoadResourcePlan(serialized, roundtrip) &&
		            roundtrip.uniform_fill.fill == fill,
		        "UniformFillKind::Copy did not survive ResourcePlan serialization");
	};
	verify_plan(FormattedCopyShader, 1u, 0u);
	verify_plan(FormattedCopyX4Shader, 4u, 0u);
	verify_plan(RawCopyX4Shader, 4u, 1u);

	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 6 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map synthetic linear-copy guest memory");
	const auto base        = reinterpret_cast<uint64_t>(guest);
	const auto fmt_code    = base;
	const auto raw_code    = base + 0x100u;
	const auto fmtx4_code  = base + 0x200u;
	const auto clear_code  = base + 0x300u;
	const auto src_addr    = base + Page;
	const auto dst_addr    = base + 2 * Page;
	const auto overlap_dst = base + 3 * Page;
	const auto img_src     = base + 4 * Page;
	const auto img_dst     = base + 5 * Page;
	std::memcpy(reinterpret_cast<void*>(fmt_code), FormattedCopyShader.data(),
	            FormattedCopyShader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(raw_code), RawCopyX4Shader.data(),
	            RawCopyX4Shader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(fmtx4_code), FormattedCopyX4Shader.data(),
	            FormattedCopyX4Shader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(clear_code), ColorImage2DClearShader.data(),
	            ColorImage2DClearShader.size() * sizeof(uint32_t));
	ShaderMapUserData(fmt_code, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes =
	                                 static_cast<uint32_t>(FormattedCopyShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(raw_code, {.type = Prospero::ShaderBinaryType::kCs,
	                             .code_size_bytes =
	                                 static_cast<uint32_t>(RawCopyX4Shader.size() * sizeof(uint32_t))});
	ShaderMapUserData(fmtx4_code,
	                  {.type = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes =
	                       static_cast<uint32_t>(FormattedCopyX4Shader.size() * sizeof(uint32_t))});
	ShaderMapUserData(clear_code,
	                  {.type = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes =
	                       static_cast<uint32_t>(ColorImage2DClearShader.size() * sizeof(uint32_t))});

	const auto make_desc = [](uint64_t addr, uint32_t stride, uint32_t records, uint32_t format,
	                          uint32_t dst_sel = 0xfacu) {
		const uint32_t control = 0x01000000u | (dst_sel & 0xfffu) | ((format & 0x7fu) << 12u) | (1u << 28u);
		return std::array<uint32_t, 4> {
		    static_cast<uint32_t>(addr),
		    static_cast<uint32_t>((addr >> 32u) & 0xffffu) | ((stride & 0x3fffu) << 16u),
		    records,
		    control,
		};
	};
	const auto dispatch_copy = [&](CommandProcessor& processor, uint64_t code,
	                               const std::array<uint32_t, 4>& src_desc,
	                               const std::array<uint32_t, 4>& dst_desc, uint32_t gx,
	                               uint32_t mode) {
		std::vector<uint32_t> commands {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(code >> 8u),
		    static_cast<uint32_t>(code >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, (1u << 7u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (8u << 1u) | (1u << 7u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 64u, 1u, 1u,
		    KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), 0x240,
		    src_desc[0], src_desc[1], src_desc[2], src_desc[3],
		    dst_desc[0], dst_desc[1], dst_desc[2], dst_desc[3],
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), gx, 1u, 1u, mode,
		};
		Pm4Execution execution;
		Require(processor.Process(execution, commands) == Pm4ProcessResult::Complete,
		        "linear buffer copy dispatch did not finish recording");
	};
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& cache = renderer.GetBufferCache();
		Require(renderer.MapMemory(base, 6 * Page), "could not register linear-copy memory");
		GpuWritesCleanup cleanup {cache, src_addr, dst_addr};
		GpuWritesCleanup cleanup2 {cache, overlap_dst, img_src};
		GpuWritesCleanup cleanup3 {cache, img_dst};

		constexpr uint32_t Count = 100u;
		std::array<uint32_t, Count + 4u> initial_dst {};
		initial_dst.fill(Sentinel);
		Libs::LibKernel::Memory::WriteBacking(dst_addr, initial_dst.data(), sizeof(initial_dst));

		constexpr uint32_t GpuPattern = 0x13579bdfu;
		const auto [src_buf, src_off] = cache.ObtainRange(src_addr, Count * sizeof(uint32_t), true);
		src_buf->Fill(src_off, Count * sizeof(uint32_t), GpuPattern);
		(void)cache.CommitWriteTicks();

		dispatch_copy(processor, fmt_code, make_desc(src_addr, 4u, Count, Format32UInt),
		              make_desc(dst_addr, 4u, Count, Format32UInt), 2u, DispatchMode);
		Complete(scheduler);
		std::array<uint32_t, Count + 4u> observed {};
		cache.ReadMemory(dst_addr, sizeof(observed));
		Require(Libs::LibKernel::Memory::TryReadBacking(dst_addr, observed.data(), sizeof(observed)),
		        "could not read back formatted linear copy destination");
		for (uint32_t i = 0; i < Count; ++i) {
			Require(observed[i] == GpuPattern, "formatted GPU linear buffer copy mismatched element");
		}
		Require(observed[Count] == Sentinel, "formatted GPU linear buffer copy overwrote past NumRecords");

		constexpr uint32_t PartialPattern = 0x2468ace0u;
		const auto [src_buf2, src_off2] = cache.ObtainRange(src_addr, Count * sizeof(uint32_t), true);
		src_buf2->Fill(src_off2, Count * sizeof(uint32_t), PartialPattern);
		(void)cache.CommitWriteTicks();
		dispatch_copy(processor, fmt_code, make_desc(src_addr, 4u, Count, Format32UInt),
		              make_desc(dst_addr, 4u, Count, Format32UInt), 40u, 0x61u);
		Complete(scheduler);
		cache.ReadMemory(dst_addr, sizeof(observed));
		Require(Libs::LibKernel::Memory::TryReadBacking(dst_addr, observed.data(), sizeof(observed)),
		        "could not read back partial 0x61 linear copy destination");
		for (uint32_t i = 0; i < 40u; ++i) {
			Require(observed[i] == PartialPattern, "0x61 partial linear copy mismatched copied element");
		}
		for (uint32_t i = 40u; i < Count; ++i) {
			Require(observed[i] == GpuPattern, "0x61 partial linear copy overwrote past thread extent");
		}

		constexpr uint32_t X4Count   = 32u;
		constexpr uint32_t X4Pattern = 0x76543210u;
		std::array<uint32_t, X4Count * 4u + 4u> raw_init {};
		raw_init.fill(Sentinel);
		Libs::LibKernel::Memory::WriteBacking(dst_addr, raw_init.data(), sizeof(raw_init));
		const auto [raw_src, raw_off] = cache.ObtainRange(src_addr, X4Count * 16u, true);
		raw_src->Fill(raw_off, X4Count * 16u, X4Pattern);
		(void)cache.CommitWriteTicks();
		dispatch_copy(processor, raw_code, make_desc(src_addr, 16u, X4Count, Format32UInt),
		              make_desc(dst_addr, 16u, X4Count, Format32UInt), 1u, DispatchMode);
		Complete(scheduler);
		std::array<uint32_t, X4Count * 4u + 4u> raw_obs {};
		cache.ReadMemory(dst_addr, sizeof(raw_obs));
		Require(Libs::LibKernel::Memory::TryReadBacking(dst_addr, raw_obs.data(), sizeof(raw_obs)),
		        "could not read back raw x4 linear copy destination");
		for (uint32_t i = 0; i < X4Count * 4u; ++i) {
			Require(raw_obs[i] == X4Pattern, "raw x4 GPU linear copy mismatched word");
		}
		Require(raw_obs[X4Count * 4u] == Sentinel, "raw x4 GPU linear copy overwrote canary");

		constexpr uint32_t Format32Float = 22u;
		std::array<uint32_t, 64u> float_src {};
		for (uint32_t i = 0; i < 64u; ++i) float_src[i] = 0x3f800000u + i;
		Libs::LibKernel::Memory::WriteBacking(overlap_dst, float_src.data(), sizeof(float_src));
		dispatch_copy(processor, fmt_code, make_desc(overlap_dst, 4u, 32u, Format32Float),
		              make_desc(overlap_dst + 16u, 4u, 32u, Format32UInt), 1u, DispatchMode);
		Complete(scheduler);
		std::array<uint32_t, 64u> fallback_obs {};
		cache.ReadMemory(overlap_dst, sizeof(fallback_obs));
		Require(Libs::LibKernel::Memory::TryReadBacking(overlap_dst, fallback_obs.data(),
		                                                sizeof(fallback_obs)),
		        "could not read back overlapping fallback copy");
		Require(fallback_obs[4] == 0x3f800000u,
		        "mismatched/overlapping fallback copy did not execute on GPU");

		constexpr uint32_t OneChPattern = 0x51a2b3c4u;
		std::array<uint32_t, Count + 4u> onech_init {};
		onech_init.fill(Sentinel);
		Libs::LibKernel::Memory::WriteBacking(dst_addr, onech_init.data(), sizeof(onech_init));
		const auto [onech_src, onech_off] = cache.ObtainRange(src_addr, Count * sizeof(uint32_t), true);
		onech_src->Fill(onech_off, Count * sizeof(uint32_t), OneChPattern);
		(void)cache.CommitWriteTicks();
		const auto work_before_1ch = CommandRecorder::RecordedWorkOps();
		dispatch_copy(processor, fmtx4_code, make_desc(src_addr, 4u, Count, Format32UInt, 0x204u),
		              make_desc(dst_addr, 4u, Count, Format32UInt, 0x204u), 2u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_1ch,
		        "1-channel xyzw formatted copy fell back to compute dispatch");
		Complete(scheduler);
		std::array<uint32_t, Count + 4u> onech_obs {};
		cache.ReadMemory(dst_addr, sizeof(onech_obs));
		Require(Libs::LibKernel::Memory::TryReadBacking(dst_addr, onech_obs.data(), sizeof(onech_obs)),
		        "could not read back 1-channel xyzw formatted copy destination");
		for (uint32_t i = 0; i < Count; ++i) {
			Require(onech_obs[i] == OneChPattern, "1-channel xyzw formatted copy mismatched element");
		}
		Require(onech_obs[Count] == Sentinel, "1-channel xyzw formatted copy overwrote canary");

		constexpr uint32_t ImgW = 64u;
		constexpr uint32_t ImgH = 16u;
		const auto make_img = [](uint64_t addr) {
			const uint32_t w = ImgW - 1u;
			const uint32_t h = ImgH - 1u;
			std::array<uint32_t, 8> dwords {};
			dwords[0] = static_cast<uint32_t>(addr >> 8u);
			dwords[1] = static_cast<uint32_t>((addr >> 40u) & 0xffu) |
			            (static_cast<uint32_t>(Prospero::BufferFormat::k8_8_8_8UNorm) << 20u) |
			            ((w & 3u) << 30u);
			dwords[2] = ((w >> 2u) & 0xfffu) | (h << 14u);
			dwords[3] = 0xfacu |
			            (static_cast<uint32_t>(Prospero::TileMode::kLinear) << 20u) |
			            (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
			return dwords;
		};
		const auto clear_img = [&](uint64_t addr, const std::array<uint32_t, 4>& rgba) {
			const auto img_desc = make_img(addr);
			std::vector<uint32_t> commands {
			    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(clear_code >> 8u),
			    static_cast<uint32_t>(clear_code >> 40u),
			    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, (1u << 7u) | (1u << 8u),
			    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213,
			    (16u << 1u) | (1u << 7u) | (1u << 8u) | (1u << 11u),
			    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 8u, 8u, 1u,
			    KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), 0x240,
			    img_desc[0], img_desc[1], img_desc[2], img_desc[3],
			    img_desc[4], img_desc[5], img_desc[6], img_desc[7],
			    rgba[0], rgba[1], rgba[2], rgba[3],
			    0u, 0u, ImgW, ImgH << 16u,
			    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), ImgW / 8u, ImgH / 8u, 1u, DispatchMode,
			};
			Pm4Execution execution;
			Require(processor.Process(execution, commands) == Pm4ProcessResult::Complete,
			        "image clear for image-copy test failed");
		};
		clear_img(img_src, {0x3f800000u, 0x00000000u, 0x3f800000u, 0x3f800000u});
		clear_img(img_dst, {0x00000000u, 0x3f800000u, 0x00000000u, 0x3f800000u});
		const auto work_before_img_copy = CommandRecorder::RecordedWorkOps();
		dispatch_copy(processor, fmtx4_code, make_desc(img_src, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              make_desc(img_dst, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              (ImgW * ImgH) / 64u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_img_copy,
		        "matching image-to-image compute copy fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, ImgW * ImgH> img_obs {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img_dst, img_obs.data(), sizeof(img_obs)),
		        "could not read back image-to-image compute copy destination");
		for (uint32_t i = 0; i < ImgW * ImgH; ++i) {
			Require(img_obs[i] == 0xffff00ffu, "image-to-image compute copy mismatched texel");
		}

		auto&       textures = renderer.GetTextureCache();
		const auto  src_id   = textures.FindImageFromRange(img_src, ImgW * ImgH * 4u);
		const auto  dst_id   = textures.FindImageFromRange(img_dst, ImgW * ImgH * 4u);
		Require(static_cast<bool>(src_id) && static_cast<bool>(dst_id),
		        "could not locate source/destination images for metadata copy test");
		const uint64_t src_meta_addr = overlap_dst + 512u;
		const uint64_t dst_meta_addr = overlap_dst + 1024u;
		{
			auto& src_img                     = textures.GetImage(src_id);
			auto& dst_img                     = textures.GetImage(dst_id);
			src_img.info.metadata.kind        = ImageMetadataKind::Dcc;
			src_img.info.metadata.compression = VideoOutCompression::Uncompressed;
			src_img.info.metadata.range       = {src_meta_addr, 256u};
			dst_img.info.metadata.kind        = ImageMetadataKind::Dcc;
			dst_img.info.metadata.compression = VideoOutCompression::Uncompressed;
			dst_img.info.metadata.range       = {dst_meta_addr, 256u};
		}
		clear_img(img_src, {0x00000000u, 0x00000000u, 0x3f800000u, 0x3f800000u});
		clear_img(img_dst, {0x3f800000u, 0x3f800000u, 0x00000000u, 0x3f800000u});
		textures.NoteMetaFill(src_meta_addr, 256u, 0u, false);
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer accepted source with pending metadata clear");
		textures.DropPendingMetaClears(src_meta_addr, 256u);
		textures.GetImage(src_id).info.metadata.compression = VideoOutCompression::Dcc256_256_0;
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer accepted compressed source metadata");
		textures.GetImage(src_id).info.metadata.compression = VideoOutCompression::Uncompressed;
		textures.GetImage(dst_id).info.metadata.compression = VideoOutCompression::Dcc256_256_0;
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer accepted compressed destination metadata");
		textures.GetImage(dst_id).info.metadata.compression = VideoOutCompression::Uncompressed;
		textures.NoteMetaFill(dst_meta_addr, 256u, 0u, false);
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer accepted destination with pending metadata clear");
		textures.DropPendingMetaClears(dst_meta_addr, 256u);
		const bool prev_counters = Common::DebugCounters::Enabled();
		Common::DebugCounters::SetEnabled(true);
		const auto downloads_before_meta_copy =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureDownloadBytes);
		const auto work_before_meta_copy = CommandRecorder::RecordedWorkOps();
		dispatch_copy(processor, fmtx4_code, make_desc(img_src, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              make_desc(img_dst, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              (ImgW * ImgH) / 64u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_meta_copy,
		        "uncompressed metadata image-to-image compute copy fell back to compute dispatch");
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureDownloadBytes) ==
		            downloads_before_meta_copy,
		        "CopyImageFromBuffer triggered unnecessary source image download");
		Common::DebugCounters::SetEnabled(prev_counters);
		textures.ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_dst, img_obs.data(), sizeof(img_obs)),
		        "could not read back uncompressed metadata copy destination");
		for (uint32_t i = 0; i < ImgW * ImgH; ++i) {
			Require(img_obs[i] == 0xffff0000u, "uncompressed metadata image copy mismatched texel");
		}

		const auto make_alias_desc = [](uint64_t addr, uint32_t width, uint32_t height) {
			ImageInfo info {};
			info.data.address    = addr;
			info.pixel_format    = vk::Format::eR8G8B8A8Unorm;
			info.guest_format    = Prospero::BufferFormat::k8_8_8_8UNorm;
			info.extent          = vk::Extent3D {width, height, 1u};
			info.pitch           = width;
			info.bytes_per_block = 4u;
			info.UpdateSize();
			ImageViewInfo view {};
			view.format = info.pixel_format;
			view.type   = vk::ImageViewType::e2D;
			view.usage  = vk::ImageUsageFlagBits::eColorAttachment;
			return TextureCache::ImageDesc {info, view, TextureCache::BindingType::RenderTarget};
		};
		auto       stale_exact_desc = make_alias_desc(img_dst, ImgW * 2u, ImgH / 2u);
		const auto stale_exact_id   = textures.FindImage(stale_exact_desc, true);
		Require(static_cast<bool>(stale_exact_id) && stale_exact_id != dst_id &&
		            textures.GetImage(dst_id).registered,
		        "could not register exact-size stale alias alongside destination");
		textures.GetImage(stale_exact_id).binding.is_target = true;
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer evicted an active render-target alias");
		Require(textures.GetImage(stale_exact_id).registered,
		        "active render-target alias was unregistered on aborted copy");
		textures.GetImage(stale_exact_id).binding.is_target = false;

		clear_img(img_src, {0x00000000u, 0x3f800000u, 0x3f800000u, 0x3f800000u});
		const bool prev_alias_counters = Common::DebugCounters::Enabled();
		Common::DebugCounters::SetEnabled(true);
		const auto downloads_before_exact_alias =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureDownloadBytes);
		const auto work_before_exact_alias = CommandRecorder::RecordedWorkOps();
		dispatch_copy(processor, fmtx4_code, make_desc(img_src, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              make_desc(img_dst, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              (ImgW * ImgH) / 64u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_exact_alias,
		        "exact-size stale alias copy fell back to compute dispatch");
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureDownloadBytes) ==
		            downloads_before_exact_alias,
		        "exact-size stale alias eviction triggered unnecessary image download");
		Common::DebugCounters::SetEnabled(prev_alias_counters);
		Require(!textures.GetImage(stale_exact_id).registered,
		        "exact-size stale alias was not evicted by CopyImageFromBuffer");
		textures.ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_dst, img_obs.data(), sizeof(img_obs)),
		        "could not read back exact-alias copy destination");
		for (uint32_t i = 0; i < ImgW * ImgH; ++i) {
			Require(img_obs[i] == 0xffffff00u, "exact-alias copy destination mismatched texel");
		}

		auto       larger_clean_desc = make_alias_desc(img_dst, ImgW, ImgH * 2u);
		const auto larger_clean_id   = textures.FindImage(larger_clean_desc, true);
		Require(static_cast<bool>(larger_clean_id) && larger_clean_id != dst_id &&
		            textures.GetImage(dst_id).registered && !textures.GetImage(larger_clean_id).IsGpuModified(),
		        "could not register clean larger stale alias alongside destination");
		clear_img(img_src, {0x3f800000u, 0x00000000u, 0x00000000u, 0x3f800000u});
		const auto work_before_larger_clean = CommandRecorder::RecordedWorkOps();
		dispatch_copy(processor, fmtx4_code, make_desc(img_src, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              make_desc(img_dst, 4u, ImgW * ImgH, Format32UInt, 0x204u),
		              (ImgW * ImgH) / 64u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_larger_clean,
		        "clean larger stale alias copy fell back to compute dispatch");
		Require(!textures.GetImage(larger_clean_id).registered,
		        "clean larger stale alias was not evicted by CopyImageFromBuffer");
		Require(!cache.IsRegionGpuModified(img_dst + ImgW * ImgH * 4u, ImgW * ImgH * 4u),
		        "clean larger stale alias eviction marked tail bytes GPU-modified in BufferCache");
		textures.ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_dst, img_obs.data(), sizeof(img_obs)),
		        "could not read back clean larger-alias copy destination");
		for (uint32_t i = 0; i < ImgW * ImgH; ++i) {
			Require(img_obs[i] == 0xff0000ffu, "clean larger-alias copy destination mismatched texel");
		}

		auto       larger_dirty_desc = make_alias_desc(img_dst, ImgW, ImgH * 2u);
		const auto larger_dirty_id   = textures.FindImage(larger_dirty_desc, true);
		Require(static_cast<bool>(larger_dirty_id) && larger_dirty_id != dst_id &&
		            textures.GetImage(dst_id).registered,
		        "could not register GPU-modified larger alias alongside destination");
		Require(textures.ClearImageFromBuffer(scheduler.Current(), img_dst, ImgW * ImgH * 2u * 4u, 0xff00ffffu),
		        "could not clear GPU-modified larger alias at copy destination");
		Require(!textures.CopyImageFromBuffer(img_dst, img_src, ImgW * ImgH * 4u),
		        "CopyImageFromBuffer evicted a GPU-modified extending alias");
		Require(textures.GetImage(larger_dirty_id).registered,
		        "GPU-modified extending alias was unregistered on aborted copy");
		Require(!cache.IsRegionGpuModified(img_dst + ImgW * ImgH * 4u, ImgW * ImgH * 4u),
		        "aborted GPU-modified extending alias copy marked tail bytes GPU-modified");
	}
	Require(sceKernelMunmap(base, 6 * Page) == 0, "could not unmap linear-copy memory");
}

void ProbeComputeColorImage2DClear(GraphicContext& graphics) {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	namespace IR         = Recompiler::IR;
	{
		ShaderComputeInputInfo info {};
		info.wave_size          = 64;
		info.host_subgroup_size = 32;
		info.threads_num[0]     = 8;
		info.threads_num[1]     = 8;
		info.threads_num[2]     = 1;
		info.thread_ids_num     = 2;
		info.group_id[0]        = true;
		info.group_id[1]        = true;
		info.workgroup_register = 16;
		std::array<uint32_t, 16> user_data {};
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x24601ull;
		options.user_data          = user_data;
		options.input_info.compute = &info;
		const std::vector<uint32_t> code(ColorImage2DClearShader.begin(), ColorImage2DClearShader.end());
		const auto                  source     = Recompiler::PrepareShaderSource(code, options);
		auto                        translated = Recompiler::TranslateProgram(source.decoded, options);
		const auto                  plan       = IR::ExtractResourcePlan(translated.program);
		const auto&                 fill       = plan.uniform_fill.fill;
		Require(fill.kind == IR::UniformFillKind::ColorImage2D && fill.words == 4u &&
		            fill.resource == 0u && fill.group_stride[0] == 8u && fill.group_stride[1] == 8u &&
		            fill.group_stride[2] == 1u && !plan.uniform_fill.image_offsets[0].IsEmpty() &&
		            !plan.uniform_fill.image_offsets[1].IsEmpty() &&
		            !plan.uniform_fill.image_extents[0].IsEmpty() &&
		            !plan.uniform_fill.image_extents[1].IsEmpty(),
		        "2D color clear shader was not recognized as UniformFillKind::ColorImage2D");
		std::vector<uint8_t> serialized;
		IR::EncodeFailure    failure;
		IR::ResourcePlan     roundtrip;
		Require(IR::SaveResourcePlan(plan, serialized, failure) &&
		            IR::LoadResourcePlan(serialized, roundtrip) &&
		            roundtrip.uniform_fill.fill == fill,
		        "UniformFillKind::ColorImage2D did not survive ResourcePlan serialization");

		auto inclusive_code = std::vector<uint32_t>(ColorImage2DClearShader.begin(),
		                                            ColorImage2DClearShader.end());
		inclusive_code[6] = 0x7d8c0212u;
		options.shader_hash = 0x24602ull;
		const auto inc_source     = Recompiler::PrepareShaderSource(inclusive_code, options);
		auto       inc_translated = Recompiler::TranslateProgram(inc_source.decoded, options);
		const auto inc_plan       = IR::ExtractResourcePlan(inc_translated.program);
		const auto& inc_fill      = inc_plan.uniform_fill.fill;
		Require(inc_fill.kind == IR::UniformFillKind::ColorImage2D && inc_fill.words == 4u &&
		            inc_fill.value == 2u && inc_fill.group_stride[0] == 8u &&
		            inc_fill.group_stride[1] == 8u &&
		            !inc_plan.uniform_fill.image_extents[0].IsEmpty() &&
		            !inc_plan.uniform_fill.image_extents[1].IsEmpty(),
		        "inclusive-bound 2D color clear shader was not recognized");
		std::vector<uint8_t> inc_serialized;
		IR::ResourcePlan     inc_roundtrip;
		Require(IR::SaveResourcePlan(inc_plan, inc_serialized, failure) &&
		            IR::LoadResourcePlan(inc_serialized, inc_roundtrip) &&
		            inc_roundtrip.uniform_fill.fill == inc_fill,
		        "inclusive-bound ColorImage2D did not survive ResourcePlan serialization");
	}

	constexpr uint32_t Width  = 64u;
	constexpr uint32_t Height = 16u;
	void* guest = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 4 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map synthetic 2D-color-clear guest memory");
	const auto base          = reinterpret_cast<uint64_t>(guest);
	const auto code_addr     = base;
	const auto inc_code_addr = base + 256u;
	const auto img_unorm     = base + Page;
	const auto img_uint      = base + 2 * Page;
	const auto img_srgb      = base + 3 * Page;
	std::memcpy(reinterpret_cast<void*>(code_addr), ColorImage2DClearShader.data(),
	            ColorImage2DClearShader.size() * sizeof(uint32_t));
	auto inclusive_clear_shader = ColorImage2DClearShader;
	inclusive_clear_shader[6]   = 0x7d8c0212u;
	std::memcpy(reinterpret_cast<void*>(inc_code_addr), inclusive_clear_shader.data(),
	            inclusive_clear_shader.size() * sizeof(uint32_t));
	ShaderMapUserData(code_addr,
	                  {.type = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes =
	                       static_cast<uint32_t>(ColorImage2DClearShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(inc_code_addr,
	                  {.type = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes =
	                       static_cast<uint32_t>(inclusive_clear_shader.size() * sizeof(uint32_t))});

	const auto make_img = [](uint64_t addr, Prospero::BufferFormat fmt, uint32_t swizzle) {
		const uint32_t w = Width - 1u;
		const uint32_t h = Height - 1u;
		std::array<uint32_t, 8> dwords {};
		dwords[0] = static_cast<uint32_t>(addr >> 8u);
		dwords[1] = static_cast<uint32_t>((addr >> 40u) & 0xffu) |
		            (static_cast<uint32_t>(fmt) << 20u) | ((w & 3u) << 30u);
		dwords[2] = ((w >> 2u) & 0xfffu) | (h << 14u);
		dwords[3] = (swizzle & 0xfffu) |
		            (static_cast<uint32_t>(Prospero::TileMode::kLinear) << 20u) |
		            (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
		return dwords;
	};
	const auto dispatch_clear = [&](CommandProcessor& processor, const std::array<uint32_t, 8>& img_desc,
	                                const std::array<uint32_t, 4>& rgba, uint32_t ox, uint32_t oy,
	                                uint32_t w, uint32_t h, uint32_t gx, uint32_t gy, uint32_t mode,
	                                uint64_t shader_addr = 0) {
		const uint64_t pc = shader_addr != 0 ? shader_addr : code_addr;
		std::vector<uint32_t> commands {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(pc >> 8u),
		    static_cast<uint32_t>(pc >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, (1u << 7u) | (1u << 8u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (16u << 1u) | (1u << 7u) | (1u << 8u) | (1u << 11u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 8u, 8u, 1u,
		    KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), 0x240,
		    img_desc[0], img_desc[1], img_desc[2], img_desc[3],
		    img_desc[4], img_desc[5], img_desc[6], img_desc[7],
		    rgba[0], rgba[1], rgba[2], rgba[3],
		    ox, oy, w, h << 16u,
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), gx, gy, 1u, mode,
		};
		Pm4Execution execution;
		Require(processor.Process(execution, commands) == Pm4ProcessResult::Complete,
		        "2D color clear dispatch did not finish recording");
	};
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& cache = renderer.GetBufferCache();
		Require(renderer.MapMemory(base, 4 * Page), "could not register 2D-color-clear memory");
		GpuWritesCleanup cleanup {cache, img_unorm, img_uint};

		std::array<uint32_t, Width * Height> seed {};
		seed.fill(0x11223344u);
		Libs::LibKernel::Memory::WriteBacking(img_unorm, seed.data(), sizeof(seed));
		const auto unorm_desc = make_img(img_unorm, Prospero::BufferFormat::k8_8_8_8UNorm, 0xfacu);
		const std::array<uint32_t, 4> unorm_color {0x3f800000u, 0x3f000000u, 0x00000000u, 0x3f800000u};
		dispatch_clear(processor, unorm_desc, unorm_color, 0u, 0u, Width, Height, Width / 8u,
		               Height / 8u, DispatchMode);
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, Width * Height> unorm_obs {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img_unorm, unorm_obs.data(), sizeof(unorm_obs)),
		        "could not read back UNORM 2D clear image");
		for (uint32_t i = 0; i < Width * Height; ++i) {
			const uint32_t p = unorm_obs[i];
			const uint32_t g = (p >> 8u) & 0xffu;
			Require((p & 0xffu) == 0xffu && (g == 0x7fu || g == 0x80u) && ((p >> 16u) & 0xffu) == 0u &&
			            ((p >> 24u) & 0xffu) == 0xffu,
			        "UNORM 2D color clear produced wrong texel");
		}

		constexpr uint32_t SwapAlphaToRed = 7u | (5u << 3u) | (6u << 6u) | (4u << 9u);
		std::array<uint32_t, Width * Height * 4u> uint_seed {};
		uint_seed.fill(Sentinel);
		Libs::LibKernel::Memory::WriteBacking(img_uint, uint_seed.data(), sizeof(uint_seed));
		const auto uint_desc = make_img(img_uint, Prospero::BufferFormat::k32_32_32_32UInt, SwapAlphaToRed);
		const std::array<uint32_t, 4> uint_color {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
		dispatch_clear(processor, uint_desc, uint_color, 0u, 0u, Width, Height, Width, Height, 0x61u);
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, Width * Height * 4u> uint_obs {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img_uint, uint_obs.data(), sizeof(uint_obs)),
		        "could not read back swizzled UINT 2D clear image");
		for (uint32_t p = 0; p < Width * Height; ++p) {
			Require(uint_obs[p * 4u + 0u] == 0x44444444u && uint_obs[p * 4u + 1u] == 0x22222222u &&
			            uint_obs[p * 4u + 2u] == 0x33333333u && uint_obs[p * 4u + 3u] == 0x11111111u,
			        "swizzled UINT 2D color clear produced wrong texel");
		}

		const std::array<uint32_t, 4> sub_color {0x00000000u, 0x00000000u, 0x3f800000u, 0x3f800000u};
		const auto work_before_offset_sub = CommandRecorder::RecordedWorkOps();
		dispatch_clear(processor, unorm_desc, sub_color, 4u, 4u, 8u, 8u, 1u, 1u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_offset_sub,
		        "offset sub-rect 2D color clear fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_unorm, unorm_obs.data(), sizeof(unorm_obs)),
		        "could not read back offset sub-rect 2D clear image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const uint32_t p      = unorm_obs[y * Width + x];
				const bool     inside = x >= 4u && x < 12u && y >= 4u && y < 12u;
				if (inside) {
					Require(p == 0xffff0000u, "offset sub-rect clear produced wrong interior texel");
				} else {
					const uint32_t g = (p >> 8u) & 0xffu;
					Require((p & 0xffu) == 0xffu && (g == 0x7fu || g == 0x80u) &&
					            ((p >> 16u) & 0xffu) == 0u && ((p >> 24u) & 0xffu) == 0xffu,
					        "offset sub-rect clear modified exterior texel");
				}
			}
		}

		const std::array<uint32_t, 4> sub_color2 {0x00000000u, 0x3f800000u, 0x00000000u, 0x3f800000u};
		const auto work_before_unaligned_sub = CommandRecorder::RecordedWorkOps();
		dispatch_clear(processor, unorm_desc, sub_color2, 0u, 0u, 26u, Height, 4u, Height / 8u,
		               DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_unaligned_sub,
		        "unaligned sub-rect 2D color clear fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_unorm, unorm_obs.data(), sizeof(unorm_obs)),
		        "could not read back unaligned sub-rect 2D clear image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const uint32_t p = unorm_obs[y * Width + x];
				if (x < 26u) {
					Require(p == 0xff00ff00u, "unaligned sub-rect clear produced wrong interior texel");
				} else {
					const uint32_t g = (p >> 8u) & 0xffu;
					Require((p & 0xffu) == 0xffu && (g == 0x7fu || g == 0x80u) &&
					            ((p >> 16u) & 0xffu) == 0u && ((p >> 24u) & 0xffu) == 0xffu,
					        "unaligned sub-rect clear modified exterior texel");
				}
			}
		}

		const std::array<uint32_t, 4> inc_color {0x3f800000u, 0x00000000u, 0x3f800000u, 0x3f800000u};
		const auto work_before_inc = CommandRecorder::RecordedWorkOps();
		dispatch_clear(processor, unorm_desc, inc_color, 0u, 0u, Width, 6u, Width / 8u, 1u,
		               DispatchMode, inc_code_addr);
		Require(CommandRecorder::RecordedWorkOps() == work_before_inc,
		        "inclusive-bound 2D color clear fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_unorm, unorm_obs.data(), sizeof(unorm_obs)),
		        "could not read back inclusive-bound 2D clear image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const uint32_t p = unorm_obs[y * Width + x];
				if (y <= 6u) {
					Require(p == 0xffff00ffu, "inclusive-bound clear produced wrong interior texel");
				} else if (x < 26u) {
					Require(p == 0xff00ff00u, "inclusive-bound clear modified exterior left texel");
				} else {
					const uint32_t g = (p >> 8u) & 0xffu;
					Require((p & 0xffu) == 0xffu && (g == 0x7fu || g == 0x80u) &&
					            ((p >> 16u) & 0xffu) == 0u && ((p >> 24u) & 0xffu) == 0xffu,
					        "inclusive-bound clear modified exterior right texel");
				}
			}
		}

		std::array<uint32_t, Width * Height> srgb_seed {};
		srgb_seed.fill(0x11223344u);
		Libs::LibKernel::Memory::WriteBacking(img_srgb, srgb_seed.data(), sizeof(srgb_seed));
		ImageInfo srgb_info {};
		srgb_info.data.address    = img_srgb;
		srgb_info.pixel_format    = vk::Format::eR8G8B8A8Srgb;
		srgb_info.guest_format    = Prospero::BufferFormat::k8_8_8_8Srgb;
		srgb_info.extent          = vk::Extent3D {Width, Height, 1u};
		srgb_info.pitch           = Width;
		srgb_info.bytes_per_block = 4u;
		srgb_info.tile_mode       = Prospero::TileMode::kLinear;
		srgb_info.UpdateSize();
		ImageViewInfo srgb_view {};
		srgb_view.format = vk::Format::eR8G8B8A8Srgb;
		srgb_view.type   = vk::ImageViewType::e2D;
		srgb_view.usage  = vk::ImageUsageFlagBits::eColorAttachment;
		TextureCache::ImageDesc srgb_desc {srgb_info, srgb_view, TextureCache::BindingType::RenderTarget};
		const auto              srgb_id = renderer.GetTextureCache().FindImage(srgb_desc, true);
		Require(static_cast<bool>(srgb_id), "could not pre-register sRGB backing image");

		const auto srgb_unorm_desc = make_img(img_srgb, Prospero::BufferFormat::k8_8_8_8UNorm, 0xfacu);
		const std::array<uint32_t, 4> srgb_full_color {0x3f800000u, 0x3f000000u, 0x3e800000u, 0x3f800000u};
		const auto work_before_srgb_full = CommandRecorder::RecordedWorkOps();
		dispatch_clear(processor, srgb_unorm_desc, srgb_full_color, 0u, 0u, Width, Height, Width / 8u,
		               Height / 8u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_srgb_full,
		        "mutable-format full-mip 2D color clear fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, Width * Height> srgb_obs {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img_srgb, srgb_obs.data(), sizeof(srgb_obs)),
		        "could not read back mutable-format full-mip clear image");
		for (uint32_t i = 0; i < Width * Height; ++i) {
			const uint32_t p = srgb_obs[i];
			const uint32_t r = p & 0xffu;
			const uint32_t g = (p >> 8u) & 0xffu;
			const uint32_t b = (p >> 16u) & 0xffu;
			const uint32_t a = (p >> 24u) & 0xffu;
			Require(r == 0xffu && (g == 0x7fu || g == 0x80u) && (b == 0x3fu || b == 0x40u) && a == 0xffu,
			        "mutable-format full-mip clear wrote wrong bytes or applied sRGB encoding");
		}

		const std::array<uint32_t, 4> srgb_sub_color {0x3e800000u, 0x3f000000u, 0x3f400000u, 0x3f800000u};
		const auto work_before_srgb_sub = CommandRecorder::RecordedWorkOps();
		dispatch_clear(processor, srgb_unorm_desc, srgb_sub_color, 4u, 4u, 8u, 8u, 1u, 1u, DispatchMode);
		Require(CommandRecorder::RecordedWorkOps() == work_before_srgb_sub,
		        "mutable-format sub-rect 2D color clear fell back to compute dispatch");
		renderer.GetTextureCache().ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img_srgb, srgb_obs.data(), sizeof(srgb_obs)),
		        "could not read back mutable-format sub-rect clear image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const uint32_t p      = srgb_obs[y * Width + x];
				const uint32_t r      = p & 0xffu;
				const uint32_t g      = (p >> 8u) & 0xffu;
				const uint32_t b      = (p >> 16u) & 0xffu;
				const uint32_t a      = (p >> 24u) & 0xffu;
				const bool     inside = x >= 4u && x < 12u && y >= 4u && y < 12u;
				if (inside) {
					Require((r == 0x3fu || r == 0x40u) && (g == 0x7fu || g == 0x80u) &&
					            (b == 0xbfu || b == 0xc0u) && a == 0xffu,
					        "mutable-format sub-rect clear produced wrong interior texel");
				} else {
					Require(r == 0xffu && (g == 0x7fu || g == 0x80u) && (b == 0x3fu || b == 0x40u) &&
					            a == 0xffu,
					        "mutable-format sub-rect clear modified exterior texel");
				}
			}
		}
		IndirectDispatchTestAccess::DiscardGpuWrites(cache, img_srgb, Page);
	}
	Require(sceKernelMunmap(base, 4 * Page) == 0, "could not unmap 2D-color-clear memory");
}

void ProbeComputeProvenImageOverwrite(GraphicContext& graphics) {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	namespace IR         = Recompiler::IR;
	constexpr std::array<uint32_t, 20> BoundedOverwriteShader {
	    0x8f108310u, 0x8f118311u, 0x4a000010u, 0x4a020211u,
	    0x9392ff0fu, 0x00100010u, 0x7d880212u, 0x87fe6a7eu,
	    0x7d88000eu, 0x87fe6a7eu, 0xbf880008u, 0x4a04000cu,
	    0x4a06020du, 0x4a080300u, 0x7e0a0209u, 0x7e0c020au,
	    0x7e0e020bu, 0xf0201f08u, 0x00000402u, 0xbf810000u,
	};
	constexpr std::array<uint32_t, 23> SubTile2x2OverwriteShader {
	    0x8f108410u, 0x8f118411u, 0x4a000010u, 0x4a020211u,
	    0x7e080300u, 0x7e0a0301u, 0x7e0c0208u, 0x7e0e0209u,
	    0x4a100088u, 0x7e120301u, 0x7e140300u, 0x4a160288u,
	    0x7e180308u, 0x7e1a030bu,
	    0xf0201f08u, 0x00000400u,
	    0xf0201f08u, 0x00000408u,
	    0xf0201f08u, 0x0000040au,
	    0xf0201f08u, 0x0000040cu,
	    0xbf810000u,
	};
	{
		ShaderComputeInputInfo info {};
		info.wave_size          = 64;
		info.host_subgroup_size = 32;
		info.threads_num[0]     = 8;
		info.threads_num[1]     = 8;
		info.threads_num[2]     = 1;
		info.thread_ids_num     = 2;
		info.group_id[0]        = true;
		info.group_id[1]        = true;
		info.workgroup_register = 16;
		std::array<uint32_t, 16> user_data {};
		Recompiler::CompileOptions options;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x29301ull;
		options.user_data          = user_data;
		options.input_info.compute = &info;
		const std::vector<uint32_t> code1(BoundedOverwriteShader.begin(), BoundedOverwriteShader.end());
		const auto                  src1   = Recompiler::PrepareShaderSource(code1, options);
		auto                        trans1 = Recompiler::TranslateProgram(src1.decoded, options);
		const auto                  plan1  = IR::ExtractResourcePlan(trans1.program);
		Require(plan1.uniform_fill.fill.kind == IR::UniformFillKind::None &&
		            plan1.image_overwrites.size() == 1u && plan1.image_overwrites[0].resource == 0u &&
		            plan1.image_overwrites[0].tile_size[0] == 8u &&
		            plan1.image_overwrites[0].tile_size[1] == 8u &&
		            (plan1.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::BoundedXFlag) != 0u &&
		            (plan1.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::BoundedYFlag) != 0u &&
		            !plan1.image_overwrites[0].image_offsets[0].IsEmpty() &&
		            !plan1.image_overwrites[0].image_offsets[1].IsEmpty() &&
		            !plan1.image_overwrites[0].image_extents[0].IsEmpty() &&
		            !plan1.image_overwrites[0].image_extents[1].IsEmpty(),
		        "bounded 1x1 storage overwrite shader was not recognized");
		std::vector<uint8_t> bytes1;
		IR::EncodeFailure    failure;
		IR::ResourcePlan     rt1;
		Require(IR::SaveResourcePlan(plan1, bytes1, failure) && IR::LoadResourcePlan(bytes1, rt1) &&
		            rt1.image_overwrites.size() == 1u &&
		            rt1.image_overwrites[0].tile_size == plan1.image_overwrites[0].tile_size &&
		            rt1.image_overwrites[0].bound_flags == plan1.image_overwrites[0].bound_flags,
		        "bounded 1x1 ImageOverwritePlan did not survive ResourcePlan serialization");

		options.shader_hash = 0x29302ull;
		const std::vector<uint32_t> code2(SubTile2x2OverwriteShader.begin(), SubTile2x2OverwriteShader.end());
		const auto                  src2   = Recompiler::PrepareShaderSource(code2, options);
		auto                        trans2 = Recompiler::TranslateProgram(src2.decoded, options);
		const auto                  plan2  = IR::ExtractResourcePlan(trans2.program);
		Require(plan2.uniform_fill.fill.kind == IR::UniformFillKind::None &&
		            plan2.image_overwrites.size() == 1u && plan2.image_overwrites[0].resource == 0u &&
		            plan2.image_overwrites[0].tile_size[0] == 16u &&
		            plan2.image_overwrites[0].tile_size[1] == 16u &&
		            (((plan2.image_overwrites[0].bound_flags >> IR::ProvenImageOverwrite::SubTilesXShift) &
		              IR::ProvenImageOverwrite::SubTilesMask) +
		             1u) == 2u &&
		            (((plan2.image_overwrites[0].bound_flags >> IR::ProvenImageOverwrite::SubTilesYShift) &
		              IR::ProvenImageOverwrite::SubTilesMask) +
		             1u) == 2u,
		        "2x2 sub-tile storage overwrite shader was not recognized");
		std::vector<uint8_t> bytes2;
		IR::ResourcePlan     rt2;
		Require(IR::SaveResourcePlan(plan2, bytes2, failure) && IR::LoadResourcePlan(bytes2, rt2) &&
		            rt2.image_overwrites.size() == 1u &&
		            rt2.image_overwrites[0].tile_size == plan2.image_overwrites[0].tile_size &&
		            rt2.image_overwrites[0].bound_flags == plan2.image_overwrites[0].bound_flags,
		        "2x2 sub-tile ImageOverwritePlan did not survive ResourcePlan serialization");
	}

	constexpr uint32_t Width  = 32u;
	constexpr uint32_t Height = 16u;
	constexpr uint64_t ImgBytes = uint64_t {Width} * Height * 16u;
	void*              guest    = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, 4 * Page, 0x03, 0) == 0 && guest != nullptr,
	        "could not map synthetic proven-overwrite guest memory");
	const auto base         = reinterpret_cast<uint64_t>(guest);
	const auto code1_addr   = base;
	const auto code2_addr   = base + 256u;
	const auto img1_addr    = base + Page;
	const auto img2_addr    = base + 2 * Page;
	std::memcpy(reinterpret_cast<void*>(code1_addr), BoundedOverwriteShader.data(),
	            BoundedOverwriteShader.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(code2_addr), SubTile2x2OverwriteShader.data(),
	            SubTile2x2OverwriteShader.size() * sizeof(uint32_t));
	ShaderMapUserData(code1_addr,
	                  {.type            = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes = static_cast<uint32_t>(BoundedOverwriteShader.size() * sizeof(uint32_t))});
	ShaderMapUserData(code2_addr,
	                  {.type            = Prospero::ShaderBinaryType::kCs,
	                   .code_size_bytes = static_cast<uint32_t>(SubTile2x2OverwriteShader.size() * sizeof(uint32_t))});

	const auto make_img = [](uint64_t addr) {
		const uint32_t w = Width - 1u;
		const uint32_t h = Height - 1u;
		std::array<uint32_t, 8> dwords {};
		dwords[0] = static_cast<uint32_t>(addr >> 8u);
		dwords[1] = static_cast<uint32_t>((addr >> 40u) & 0xffu) |
		            (static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32UInt) << 20u) | ((w & 3u) << 30u);
		dwords[2] = ((w >> 2u) & 0xfffu) | (h << 14u);
		dwords[3] = 0xfacu | (static_cast<uint32_t>(Prospero::TileMode::kLinear) << 20u) |
		            (static_cast<uint32_t>(Prospero::ImageType::kColor2D) << 28u);
		return dwords;
	};
	const auto dispatch_shader = [](CommandProcessor& processor, uint64_t pc,
	                                const std::array<uint32_t, 8>& img_desc,
	                                const std::array<uint32_t, 8>& params, uint32_t gx, uint32_t gy) {
		std::vector<uint32_t> commands {
		    KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), 0x20c, static_cast<uint32_t>(pc >> 8u),
		    static_cast<uint32_t>(pc >> 40u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x212, (1u << 7u) | (1u << 8u),
		    KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), 0x213, (16u << 1u) | (1u << 7u) | (1u << 8u) | (1u << 11u),
		    KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), 0x207, 8u, 8u, 1u,
		    KYTY_PM4(18, Pm4::IT_SET_SH_REG, 0), 0x240,
		    img_desc[0], img_desc[1], img_desc[2], img_desc[3],
		    img_desc[4], img_desc[5], img_desc[6], img_desc[7],
		    params[0], params[1], params[2], params[3],
		    params[4], params[5], params[6], params[7],
		    KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), gx, gy, 1u, DispatchMode,
		};
		Pm4Execution execution;
		Require(processor.Process(execution, commands) == Pm4ProcessResult::Complete,
		        "proven-overwrite dispatch did not finish recording");
	};

	const bool prev_counters = Common::DebugCounters::Enabled();
	Common::DebugCounters::SetEnabled(true);
	{
		RenderContext renderer(graphics);
		renderer.InitializeGpu(nullptr);
		CommandProcessor processor(renderer, 0);
		processor.Reset();
		auto& scheduler = renderer.GetCommandScheduler();
		scheduler.Begin(processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx());
		auto& cache    = renderer.GetBufferCache();
		auto& textures = renderer.GetTextureCache();
		Require(renderer.MapMemory(base, 4 * Page), "could not register proven-overwrite memory");
		GpuWritesCleanup cleanup {cache, img1_addr, img2_addr};

		std::array<uint32_t, Width * Height * 4u> seed {};
		seed.fill(0xdeadbeefu);
		Libs::LibKernel::Memory::WriteBacking(img1_addr, seed.data(), sizeof(seed));
		Libs::LibKernel::Memory::WriteBacking(img2_addr, seed.data(), sizeof(seed));

		const auto desc1 = make_img(img1_addr);
		const auto desc2 = make_img(img2_addr);
		const std::array<uint32_t, 8> full_params1 {0u, 0x11110001u, 0x22220002u, 0x33330003u, 0u, 0u, Width,
		                                            Height << 16u};
		const auto uploads_before_init1 =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes);
		dispatch_shader(processor, code1_addr, desc1, full_params1, Width / 8u, Height / 8u);
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes) ==
		            uploads_before_init1,
		        "1x1 full-overwrite storage shader unexpectedly uploaded initial contents");
		cache.FillBuffer(img1_addr, ImgBytes, 0xdeadbeefu, false);
		textures.InvalidateMemoryFromGPU(img1_addr, ImgBytes);
		const auto uploads_before_bm1 =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes);
		dispatch_shader(processor, code1_addr, desc1, full_params1, Width / 8u, Height / 8u);
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes) ==
		            uploads_before_bm1,
		        "1x1 full-overwrite storage shader unexpectedly uploaded BufferModified contents");
		textures.ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, Width * Height * 4u> obs1 {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img1_addr, obs1.data(), sizeof(obs1)),
		        "could not read back 1x1 proven-overwrite image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const size_t idx = (size_t {y} * Width + x) * 4u;
				Require(obs1[idx + 0u] == x + y && obs1[idx + 1u] == 0x11110001u &&
				            obs1[idx + 2u] == 0x22220002u && obs1[idx + 3u] == 0x33330003u,
				        "1x1 full-overwrite storage shader wrote wrong texel");
			}
		}

		cache.FillBuffer(img1_addr, ImgBytes, 0xfeedfaceu, false);
		textures.InvalidateMemoryFromGPU(img1_addr, ImgBytes);
		const std::array<uint32_t, 8> partial_params {0u, 0xaaaa0001u, 0xbbbb0002u, 0xcccc0003u, 0u, 0u, Width / 2u,
		                                              Height << 16u};
		const auto uploads_before_partial =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes);
		dispatch_shader(processor, code1_addr, desc1, partial_params, Width / 8u, Height / 8u);
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes) >
		            uploads_before_partial,
		        "partial-bound storage overwrite skipped required BufferModified upload");
		textures.ProcessDownloadImages();
		Complete(scheduler);
		Require(Libs::LibKernel::Memory::TryReadBacking(img1_addr, obs1.data(), sizeof(obs1)),
		        "could not read back partial-bound overwrite image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const size_t idx = (size_t {y} * Width + x) * 4u;
				if (x < Width / 2u) {
					Require(obs1[idx + 0u] == x + y && obs1[idx + 1u] == 0xaaaa0001u &&
					            obs1[idx + 2u] == 0xbbbb0002u && obs1[idx + 3u] == 0xcccc0003u,
					        "partial-bound overwrite wrote wrong left-half texel");
				} else {
					Require(obs1[idx + 0u] == 0xfeedfaceu && obs1[idx + 1u] == 0xfeedfaceu &&
					            obs1[idx + 2u] == 0xfeedfaceu && obs1[idx + 3u] == 0xfeedfaceu,
					        "partial-bound overwrite corrupted preserved right-half BufferModified texel");
				}
			}
		}

		const std::array<uint32_t, 8> params2 {0x44440004u, 0x55550005u, 0u, 0u, 0u, 0u, 0u, 0u};
		const auto uploads_before_2x2 =
		    Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes);
		dispatch_shader(processor, code2_addr, desc2, params2, Width / 16u, Height / 16u);
		cache.FillBuffer(img2_addr, ImgBytes, 0xdeadbeefu, false);
		textures.InvalidateMemoryFromGPU(img2_addr, ImgBytes);
		dispatch_shader(processor, code2_addr, desc2, params2, Width / 16u, Height / 16u);
		Require(Common::DebugCounters::Get(Common::DebugCounters::Counter::TextureUploadBytes) ==
		            uploads_before_2x2,
		        "2x2 sub-tile full-overwrite storage shader unexpectedly uploaded image contents");
		textures.ProcessDownloadImages();
		Complete(scheduler);
		std::array<uint32_t, Width * Height * 4u> obs2 {};
		Require(Libs::LibKernel::Memory::TryReadBacking(img2_addr, obs2.data(), sizeof(obs2)),
		        "could not read back 2x2 sub-tile proven-overwrite image");
		for (uint32_t y = 0; y < Height; ++y) {
			for (uint32_t x = 0; x < Width; ++x) {
				const size_t   idx = (size_t {y} * Width + x) * 4u;
				const uint32_t bx  = (x & ~15u) | (x & 7u);
				const uint32_t by  = (y & ~15u) | (y & 7u);
				Require(obs2[idx + 0u] == bx && obs2[idx + 1u] == by && obs2[idx + 2u] == 0x44440004u &&
				            obs2[idx + 3u] == 0x55550005u,
				        "2x2 sub-tile full-overwrite storage shader wrote wrong texel");
			}
		}
	}
	Common::DebugCounters::SetEnabled(prev_counters);

	{
		const auto make_base_program = [](uint32_t user_data_count) {
			IR::Program program;
			program.stage                    = ShaderType::Compute;
			program.wave_size                = 64u;
			program.user_data_count          = user_data_count;
			program.srt_plan_complete        = true;
			program.resource_tracking_complete = true;
			IR::DescriptorSource ds {};
			ds.dword_count = 8u;
			program.descriptor_sources.push_back(ds);
			IR::ImageResource img {};
			img.resource_class = IR::ImageResourceClass::Storage;
			img.dimension      = Recompiler::Decoder::ImageDimension::Dim2D;
			img.written        = true;
			img.source         = 0u;
			program.info.images.push_back(img);
			return program;
		};
		const auto make_img_handle = [](IR::Block& b, IR::Program& program) {
			std::array<IR::Value, 8> regs {};
			for (uint32_t i = 0; i < 8u; ++i) {
				regs[i] = IR::Value(&b.AppendNewInst(IR::ValueOpcode::GetUserData,
				                                     {IR::Value(static_cast<IR::ScalarReg>(i))}));
				program.descriptor_sources[0].dwords[i] = regs[i];
			}
			return IR::Value(&b.AppendNewInst(IR::ValueOpcode::GetImageResource,
			                                  {regs[0], regs[1], regs[2], regs[3], regs[4], regs[5], regs[6], regs[7]}));
		};
		const auto add_full_dispatch = [](IR::Block& b) {
			IR::Value acc;
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				auto& ext = b.AppendNewInst(IR::ValueOpcode::GetDispatchThreadExtent, {IR::Value(axis)});
				auto& gid = b.AppendNewInst(IR::ValueOpcode::GetBuiltin,
				                            {IR::Value(static_cast<uint32_t>(IR::StageInputKind::GlobalInvocationId)),
				                             IR::Value(axis)});
				auto& lt = b.AppendNewInst(IR::ValueOpcode::ULessThan32, {IR::Value(&gid), IR::Value(&ext)});
				acc      = axis == 0u ? IR::Value(&lt)
				                      : IR::Value(&b.AppendNewInst(IR::ValueOpcode::LogicalAnd, {acc, IR::Value(&lt)}));
			}
			return acc;
		};
		const auto append_image_write = [](IR::Program& program, IR::Block& b, IR::Value handle, IR::Value a0,
		                                   IR::Value a1, IR::Value guard, uint32_t sample_flags) {
			IR::MemoryInfo mem {};
			mem.kind                     = IR::ResourceKind::Image;
			mem.resource                 = 0u;
			mem.dmask                    = 0xfu;
			mem.image_dimension          = Recompiler::Decoder::ImageDimension::Dim2D;
			mem.image_sample_flags       = sample_flags;
			mem.image_address_components = sample_flags == Recompiler::Decoder::ImageSampleFlagA16 ? 1u : 2u;
			const uint32_t mem_idx       = static_cast<uint32_t>(program.memory_info.size());
			program.memory_info.push_back(mem);
			auto& addr = b.AppendNewInst(
			    IR::ValueOpcode::MakeImageAddress,
			    {a0, a1, IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
			     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
			auto& val = b.AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
			                            {IR::Value(1u), IR::Value(2u), IR::Value(3u), IR::Value(4u)});
			b.AppendNewInst(IR::ValueOpcode::ImageWrite, {handle, IR::Value(&addr), IR::Value(&val), guard},
			                std::bit_cast<uint64_t>(IR::MemoryFlags {.index = mem_idx}));
		};

		const auto build_a16_swizzle = [&](bool bijective) {
			auto program = make_base_program(8u);
			program.block_storage.push_back(std::make_unique<IR::Block>());
			auto* b            = program.block_storage.back().get();
			b->terminator.kind = Recompiler::CFG::TerminatorKind::Return;
			program.blocks.push_back(b);
			const auto handle = make_img_handle(*b, program);
			const auto full   = add_full_dispatch(*b);
			auto&      lid_x  = b->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                     {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)),
			                                      IR::Value(0u)});
			auto&      wg_x   = b->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                     {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                      IR::Value(0u)});
			auto&      wg_y   = b->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                     {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                      IR::Value(1u)});
			auto&      lx     = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
			                                     {IR::Value(&lid_x), IR::Value(1u), IR::Value(3u)});
			IR::Value  ly_val;
			if (bijective) {
				auto& y_lo  = b->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(1u), IR::Value(&lid_x)});
				auto& shr   = b->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&lid_x), IR::Value(3u)});
				auto& y_hi  = b->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(6u), IR::Value(&shr)});
				auto& ly_or = b->AppendNewInst(IR::ValueOpcode::BitwiseOr32, {IR::Value(&y_lo), IR::Value(&y_hi)});
				ly_val      = IR::Value(&ly_or);
			} else {
				ly_val = IR::Value(&lx);
			}
			auto& bx_sh = b->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_x), IR::Value(4u)});
			auto& bx0   = b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&bx_sh), IR::Value(&lx)});
			auto& bx8   = b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(8u), IR::Value(&bx0)});
			auto& by_sh = b->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_y), IR::Value(4u)});
			auto& by0   = b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&by_sh), ly_val});
			auto& by8   = b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(8u), IR::Value(&by0)});
			auto& y0_16 = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract, {IR::Value(&by0), IR::Value(0u), IR::Value(16u)});
			auto& x8_16 = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract, {IR::Value(&bx8), IR::Value(0u), IR::Value(16u)});
			auto& p00   = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(&bx0), IR::Value(&y0_16), IR::Value(16u), IR::Value(16u)});
			auto& p10_l = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(0u), IR::Value(&x8_16), IR::Value(0u), IR::Value(16u)});
			auto& p10   = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(&p10_l), IR::Value(&y0_16), IR::Value(16u), IR::Value(16u)});
			auto& y8_hi = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(0u), IR::Value(&by8), IR::Value(16u), IR::Value(16u)});
			auto& f16_0 = b->AppendNewInst(IR::ValueOpcode::InsertF16Lane,
			                               {IR::Value(&y8_hi), IR::Value::F16(0u), IR::Value(0u)});
			auto& p11   = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(&f16_0), IR::Value(&x8_16), IR::Value(0u), IR::Value(16u)});
			auto& y8_ex = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
			                               {IR::Value(&f16_0), IR::Value(16u), IR::Value(16u)});
			auto& p01_l = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(0u), IR::Value(&bx0), IR::Value(0u), IR::Value(16u)});
			auto& p01   = b->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
			                               {IR::Value(&p01_l), IR::Value(&y8_ex), IR::Value(16u), IR::Value(16u)});
			for (const auto packed: {IR::Value(&p00), IR::Value(&p10), IR::Value(&p01), IR::Value(&p11)}) {
				append_image_write(program, *b, handle, packed, IR::Value(0u), full,
				                   Recompiler::Decoder::ImageSampleFlagA16);
			}
			return IR::ExtractResourcePlan(program);
		};
		const auto a16_plan = build_a16_swizzle(true);
		Require(a16_plan.image_overwrites.size() == 1u &&
		            a16_plan.image_overwrites[0].tile_size[0] == 16u &&
		            a16_plan.image_overwrites[0].tile_size[1] == 16u &&
		            (a16_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::SwizzledLocal1DFlag) != 0u &&
		            (((a16_plan.image_overwrites[0].bound_flags >> IR::ProvenImageOverwrite::SubTilesXShift) &
		              IR::ProvenImageOverwrite::SubTilesMask) +
		             1u) == 2u &&
		            (((a16_plan.image_overwrites[0].bound_flags >> IR::ProvenImageOverwrite::SubTilesYShift) &
		              IR::ProvenImageOverwrite::SubTilesMask) +
		             1u) == 2u,
		        "A16 1D-swizzled 2x2 sub-tile storage overwrite was not recognized");
		std::vector<uint8_t> a16_bytes;
		IR::EncodeFailure    a16_fail;
		IR::ResourcePlan     a16_rt;
		Require(IR::SaveResourcePlan(a16_plan, a16_bytes, a16_fail) && IR::LoadResourcePlan(a16_bytes, a16_rt) &&
		            a16_rt.image_overwrites.size() == 1u &&
		            a16_rt.image_overwrites[0].bound_flags == a16_plan.image_overwrites[0].bound_flags,
		        "A16 1D-swizzled ImageOverwritePlan did not survive serialization");
		const auto bad_swizzle = build_a16_swizzle(false);
		Require(bad_swizzle.image_overwrites.empty(),
		        "non-bijective 1D swizzle was wrongly accepted as a full storage overwrite");

		{
			ImageInfo sw_info {};
			sw_info.data.address    = img1_addr;
			sw_info.pixel_format    = vk::Format::eR32G32B32A32Uint;
			sw_info.guest_format    = Prospero::BufferFormat::k32_32_32_32UInt;
			sw_info.extent          = vk::Extent3D {Width, Height, 1u};
			sw_info.pitch           = Width;
			sw_info.bytes_per_block = 16u;
			sw_info.tile_mode       = Prospero::TileMode::kLinear;
			sw_info.UpdateSize();
			ImageViewInfo sw_view {};
			sw_view.format = vk::Format::eR32G32B32A32Uint;
			sw_view.type   = vk::ImageViewType::e2D;
			sw_view.usage  = vk::ImageUsageFlagBits::eStorage;
			TextureCache::ImageDesc sw_desc {sw_info, sw_view, TextureCache::BindingType::Storage};
			RenderContext sw_renderer(graphics);
			sw_renderer.InitializeGpu(nullptr);
			Require(sw_renderer.MapMemory(base, 4 * Page), "could not register swizzled-overwrite test memory");
			const auto sw_id = sw_renderer.GetTextureCache().FindImage(sw_desc, true);
			Require(static_cast<bool>(sw_id), "could not create swizzled-overwrite test image");
			const auto& sw_img = sw_renderer.GetTextureCache().GetImage(sw_id);
			IR::ProvenImageOverwrite sw_ow {};
			sw_ow.resource    = 0u;
			sw_ow.tile_size   = {16u, 16u};
			sw_ow.dmask       = 0xfu;
			sw_ow.bound_flags = a16_plan.image_overwrites[0].bound_flags;
			IR::ComputeOverwriteDispatch sw_ok {.groups = {2u, 1u, 1u}, .threads = {64u, 1u, 1u}};
			IR::ComputeOverwriteDispatch sw_short {.groups = {2u, 1u, 1u}, .threads = {32u, 1u, 1u}};
			IR::ComputeOverwriteDispatch sw_2d {.groups = {2u, 1u, 1u}, .threads = {8u, 8u, 1u}};
			IR::ComputeOverwriteDispatch sw_tdims {
			    .groups = {2u, 1u, 1u}, .threads = {64u, 1u, 1u}, .dispatch_threads = {32u, 16u, 1u},
			    .use_thread_dimensions = true};
			Require(RenderExecutor::CanDiscardStorageImage(sw_img, sw_desc, sw_ow, sw_ok),
			        "CanDiscardStorageImage rejected valid 64x1x1 swizzled 16x16 overwrite");
			Require(!RenderExecutor::CanDiscardStorageImage(sw_img, sw_desc, sw_ow, sw_short),
			        "CanDiscardStorageImage accepted under-sized 32x1x1 swizzled thread group");
			Require(!RenderExecutor::CanDiscardStorageImage(sw_img, sw_desc, sw_ow, sw_2d),
			        "CanDiscardStorageImage accepted 2D thread group for 1D-swizzled overwrite");
			Require(!RenderExecutor::CanDiscardStorageImage(sw_img, sw_desc, sw_ow, sw_tdims),
			        "CanDiscardStorageImage accepted dispatch_thread_dimensions for 1D-swizzled overwrite");
		}
		Require(sceKernelMunmap(base, 4 * Page) == 0, "could not unmap proven-overwrite memory");

		const auto build_complementary_branch = [&](bool complementary) {
			auto program = make_base_program(12u);
			for (uint32_t i = 0; i < 6u; ++i) {
				program.block_storage.push_back(std::make_unique<IR::Block>());
				program.blocks.push_back(program.block_storage.back().get());
			}
			auto* b0 = program.blocks[0];
			auto* b1 = program.blocks[1];
			auto* b2 = program.blocks[2];
			auto* b3 = program.blocks[3];
			auto* b4 = program.blocks[4];
			auto* b5 = program.blocks[5];
			const auto handle = make_img_handle(*b0, program);
			const auto full   = add_full_dispatch(*b0);
			auto&      s8     = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(8u))});
			auto&      s9     = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(9u))});
			auto&      s10    = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(10u))});
			auto&      s11    = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(11u))});
			auto&      lid_x  = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)),
			                                       IR::Value(0u)});
			auto&      lid_y  = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)),
			                                       IR::Value(1u)});
			auto&      wg_x   = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                       IR::Value(0u)});
			auto&      wg_y   = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                       IR::Value(1u)});
			auto&      x      = b0->AppendNewInst(
			    IR::ValueOpcode::IAdd32,
			    {IR::Value(&b0->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_x), IR::Value(4u)})),
			     IR::Value(&lid_x)});
			auto&      y      = b0->AppendNewInst(
			    IR::ValueOpcode::IAdd32,
			    {IR::Value(&b0->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_y), IR::Value(4u)})),
			     IR::Value(&lid_y)});
			auto&      fx0    = b0->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&s8)});
			auto&      fx1    = b0->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&s9)});
			auto&      mad_x  = b0->AppendNewInst(IR::ValueOpcode::FPMad32, {IR::Value(&fx0), IR::Value(&fx1), IR::Value::F32(1.0f)});
			auto&      ux     = b0->AppendNewInst(IR::ValueOpcode::ConvertU32F32, {IR::Value(&mad_x)});
			auto&      max_x  = b0->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(0xffffffffu), IR::Value(&ux)});
			auto&      fy0    = b0->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&s10)});
			auto&      fy1    = b0->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&s11)});
			auto&      mad_y  = b0->AppendNewInst(IR::ValueOpcode::FPMad32, {IR::Value(&fy0), IR::Value(&fy1), IR::Value::F32(1.0f)});
			auto&      uy     = b0->AppendNewInst(IR::ValueOpcode::ConvertU32F32, {IR::Value(&mad_y)});
			auto&      max_y  = b0->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(0xffffffffu), IR::Value(&uy)});
			auto&      gt_x   = b0->AppendNewInst(IR::ValueOpcode::UGreaterThan32, {IR::Value(&x), IR::Value(&max_x)});
			auto&      gt_y   = b0->AppendNewInst(IR::ValueOpcode::UGreaterThan32, {IR::Value(&y), IR::Value(&max_y)});
			auto&      oob    = b0->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(&gt_x), IR::Value(&gt_y)});
			auto&      act_o  = b0->AppendNewInst(IR::ValueOpcode::LogicalAnd, {full, IR::Value(&oob)});
			auto&      base_g = b0->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&act_o)});
			auto&      c_base = b0->AppendNewInst(IR::ValueOpcode::ConditionRef, {IR::Value(&base_g)},
			                                      static_cast<uint64_t>(Recompiler::CFG::BranchCondition::ExecNonZero));
			b0->condition              = IR::Value(&c_base);
			b0->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
			b0->terminator.true_block  = b1;
			b0->terminator.false_block = b5;
			auto&      p_cond = b1->AppendNewInst(IR::ValueOpcode::IEqual32, {IR::Value(&lid_x), IR::Value(0u)});
			auto&      g1     = b1->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&base_g), IR::Value(&p_cond)});
			auto&      c_g1   = b1->AppendNewInst(IR::ValueOpcode::ConditionRef, {IR::Value(&g1)},
			                                      static_cast<uint64_t>(Recompiler::CFG::BranchCondition::ExecNonZero));
			b1->condition              = IR::Value(&c_g1);
			b1->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
			b1->terminator.true_block  = b2;
			b1->terminator.false_block = b3;
			append_image_write(program, *b2, handle, IR::Value(&x), IR::Value(&y), IR::Value(&g1), 0u);
			b2->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
			b2->terminator.true_block = b3;
			auto&      other  = b3->AppendNewInst(IR::ValueOpcode::IEqual32, {IR::Value(&lid_y), IR::Value(1u)});
			auto&      not_g1 = b3->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&g1)});
			auto&      g2     = b3->AppendNewInst(IR::ValueOpcode::LogicalAnd,
			                                      {IR::Value(&base_g), IR::Value(complementary ? &not_g1 : &other)});
			auto&      c_g2   = b3->AppendNewInst(IR::ValueOpcode::ConditionRef, {IR::Value(&g2)},
			                                      static_cast<uint64_t>(Recompiler::CFG::BranchCondition::ExecNonZero));
			b3->condition              = IR::Value(&c_g2);
			b3->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
			b3->terminator.true_block  = b4;
			b3->terminator.false_block = b5;
			append_image_write(program, *b4, handle, IR::Value(&x), IR::Value(&y), IR::Value(&g2), 0u);
			b4->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
			b4->terminator.true_block = b5;
			b5->terminator.kind       = Recompiler::CFG::TerminatorKind::Return;
			return IR::ExtractResourcePlan(program);
		};
		const auto br_plan = build_complementary_branch(true);
		Require(br_plan.image_overwrites.size() == 1u &&
		            br_plan.image_overwrites[0].tile_size[0] == 16u &&
		            br_plan.image_overwrites[0].tile_size[1] == 16u &&
		            (br_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::BoundedXFlag) != 0u &&
		            (br_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::InclusiveXFlag) != 0u &&
		            (br_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::BoundedYFlag) != 0u &&
		            (br_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::InclusiveYFlag) != 0u,
		        "complementary if/else storage overwrite with De Morgan FPMad32 bounds was not recognized");
		std::vector<uint8_t> br_bytes;
		IR::EncodeFailure    br_fail;
		IR::ResourcePlan     br_rt;
		Require(IR::SaveResourcePlan(br_plan, br_bytes, br_fail) && IR::LoadResourcePlan(br_bytes, br_rt),
		        "complementary branch ImageOverwritePlan did not survive serialization");
		std::array<uint32_t, 12> br_ud {};
		br_ud[8]  = std::bit_cast<uint32_t>(159.5f);
		br_ud[9]  = std::bit_cast<uint32_t>(2.0f);
		br_ud[10] = std::bit_cast<uint32_t>(89.5f);
		br_ud[11] = std::bit_cast<uint32_t>(2.0f);
		IR::SrtRuntime            br_runtime {.user_data = br_ud};
		IR::ResourceSnapshot      br_snap;
		IR::ResourceSpecialization br_spec;
		Require(IR::MaterializeResources(br_rt, br_runtime, br_snap, br_spec) &&
		            br_snap.image_overwrites.size() == 1u &&
		            br_snap.image_overwrites[0].image_extent[0] == 320u &&
		            br_snap.image_overwrites[0].image_extent[1] == 180u,
		        "FPMad32 SrtWalker evaluation produced wrong inclusive image extents");
		const auto bad_br = build_complementary_branch(false);
		Require(bad_br.image_overwrites.empty(),
		        "non-complementary if/else storage writes were wrongly merged into a full overwrite");

		{
			auto program = make_base_program(10u);
			for (uint32_t i = 0; i < 3u; ++i) {
				program.block_storage.push_back(std::make_unique<IR::Block>());
				program.blocks.push_back(program.block_storage.back().get());
			}
			auto* b0 = program.blocks[0];
			auto* b1 = program.blocks[1];
			auto* b2 = program.blocks[2];
			const auto handle = make_img_handle(*b0, program);
			auto&      s8     = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(8u))});
			auto&      s9     = b0->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(9u))});
			auto&      lid_x  = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)),
			                                       IR::Value(0u)});
			auto&      lid_y  = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)),
			                                       IR::Value(1u)});
			auto&      wg_x   = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                       IR::Value(0u)});
			auto&      wg_y   = b0->AppendNewInst(IR::ValueOpcode::GetBuiltin,
			                                      {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)),
			                                       IR::Value(1u)});
			auto&      x      = b0->AppendNewInst(
			    IR::ValueOpcode::IAdd32,
			    {IR::Value(&b0->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_x), IR::Value(3u)})),
			     IR::Value(&lid_x)});
			auto&      y      = b0->AppendNewInst(
			    IR::ValueOpcode::IAdd32,
			    {IR::Value(&b0->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32, {IR::Value(&wg_y), IR::Value(3u)})),
			     IR::Value(&lid_y)});
			auto&      sg_x   = b0->AppendNewInst(IR::ValueOpcode::SGreaterThan32, {IR::Value(&s8), IR::Value(&x)});
			auto&      sg_y   = b0->AppendNewInst(IR::ValueOpcode::SGreaterThan32, {IR::Value(&s9), IR::Value(&y)});
			auto&      sg     = b0->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&sg_x), IR::Value(&sg_y)});
			auto&      c_sg   = b0->AppendNewInst(IR::ValueOpcode::ConditionRef, {IR::Value(&sg)},
			                                      static_cast<uint64_t>(Recompiler::CFG::BranchCondition::ExecNonZero));
			b0->condition              = IR::Value(&c_sg);
			b0->terminator.kind        = Recompiler::CFG::TerminatorKind::ConditionalBranch;
			b0->terminator.true_block  = b1;
			b0->terminator.false_block = b2;
			append_image_write(program, *b1, handle, IR::Value(&x), IR::Value(&y), IR::Value(&sg), 0u);
			b1->terminator.kind       = Recompiler::CFG::TerminatorKind::Branch;
			b1->terminator.true_block = b2;
			b2->terminator.kind       = Recompiler::CFG::TerminatorKind::Return;
			const auto sg_plan = IR::ExtractResourcePlan(program);
			Require(sg_plan.image_overwrites.size() == 1u &&
			            (sg_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::SignedXFlag) != 0u &&
			            (sg_plan.image_overwrites[0].bound_flags & IR::ProvenImageOverwrite::SignedYFlag) != 0u,
			        "signed SGreaterThan32 tail-guarded storage overwrite was not recognized");
			const auto eval_signed = [&](uint32_t w, uint32_t h) {
				std::array<uint32_t, 10> ud {};
				ud[8] = w;
				ud[9] = h;
				IR::SrtRuntime             rt {.user_data = ud};
				IR::ResourceSnapshot       snap;
				IR::ResourceSpecialization spec;
				Require(IR::MaterializeResources(sg_plan, rt, snap, spec),
				        "signed storage overwrite MaterializeResources failed");
				return snap.image_overwrites;
			};
			const auto pos = eval_signed(32u, 16u);
			Require(pos.size() == 1u && pos[0].image_extent[0] == 32u && pos[0].image_extent[1] == 16u,
			        "positive signed storage overwrite extents did not materialize");
			Require(eval_signed(0u, 16u).empty(),
			        "zero signed strict storage overwrite bound was not rejected");
			Require(eval_signed(0xffffffffu, 16u).empty(),
			        "negative signed storage overwrite bound was not rejected");
		}
	}
}

}

extern "C" int RunKytyIndirectDispatchDimensionsTest(bool bulk_clear) {
	const char* name = bulk_clear ? "kyty_shim_bulk_clear_readback" : "kyty_shim_indirect_dispatch_dimensions";
	try {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true, false, false, GpuBreadcrumbs::PerOperation())) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n",
			             name, required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (bulk_clear) {
			ProbeBulkClearReadback(gpu.graphics);
			ProbeComputeLinearBufferCopy(gpu.graphics);
			ProbeComputeColorImage2DClear(gpu.graphics);
			ProbeComputeProvenImageOverwrite(gpu.graphics);
		} else {
			Probe(gpu.graphics);
		}
		std::printf("%s: ok\n", name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "%s: FAILED: %s\n", name, error.what());
		return 1;
	}
}
