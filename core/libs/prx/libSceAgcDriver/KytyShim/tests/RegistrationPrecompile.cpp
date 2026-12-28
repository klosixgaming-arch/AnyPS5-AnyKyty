#include "SceShaders.hpp"
#include "TestVulkanDevice.h"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/shader/shader.h"

#include <xxhash.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct PipelineCacheTestAccess {
	static bool HasGenericVertexProgram(PipelineCache& cache, uint64_t hash, uint32_t user_sgpr,
	                                    const ShaderVertexInputInfo& info) {
		ShaderParams params {};
		params.hash            = hash;
		params.user_data_count = user_sgpr;
		PipelineCache::ProgramKey key {};
		SetShaderLookupKey(key, params, info, false, {});
		cache.LockPrograms();
		const auto found = FindGenericGraphicsProgram(cache.m_program_cache, key);
		const bool ok    = found != cache.m_program_cache.end() &&
		                found->second.GenericModule(ShaderRecompiler::IR::PushData::GraphicsStageCursor(
		                    ShaderType::Vertex)) != nullptr;
		cache.UnlockPrograms();
		return ok;
	}
};

}

namespace {

using namespace Libs::Graphics;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

constexpr const char* Name = "kyty_shim_registration_precompile";

int g_failures = 0;

void Check(bool ok, const std::string& label) {
	if (ok) return;
	std::fprintf(stderr, "FAILED: %s\n", label.c_str());
	++g_failures;
}

void Require(bool ok, const std::string& label) {
	if (!ok) throw std::runtime_error(label);
}

struct NoImageHeap final: ShaderRecompiler::IR::ImageHeapSource {
	bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest&, ShaderRecompiler::IR::ImageHeapView&) override {
		return false;
	}
};

struct ComputeFixture {
	std::vector<uint32_t>           code;
	std::array<::ShaderRegister, 7> sh_regs {};
	::ShaderSpecialRegs             specials {};
	::Shader                        shader {};
	HW::ComputeShaderInfo           hw {};

	ComputeFixture(uint32_t nop_count, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t user_sgpr, bool wave32) {
		code.assign(nop_count, 0xbf800000u);
		code.push_back(0xbf810000u);
		const uint64_t addr      = reinterpret_cast<uintptr_t>(code.data());
		const uint32_t rsrc1     = 0x000c0000u;
		const uint32_t rsrc2     = ((user_sgpr & 0x1fu) << 1u) | (1u << 7u);
		const uint32_t modifier  = wave32 ? (1u << 15u) : 0u;
		sh_regs                  = {{
		    {0x207u, gx},
		    {0x208u, gy},
		    {0x209u, gz},
		    {0x20cu, static_cast<uint32_t>(addr >> 8u)},
		    {0x20du, static_cast<uint32_t>((addr >> 40u) & 0xffu)},
		    {0x212u, rsrc1},
		    {0x213u, rsrc2},
		}};
		specials.dispatch_modifier = modifier;

		shader.file_header                = 0x34333231u;
		shader.version                    = 0x18u;
		shader.code                       = code.data();
		shader.sh_registers               = sh_regs.data();
		shader.specials                   = &specials;
		shader.header_size                = sizeof(::Shader);
		shader.shader_size                = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
		shader.scratch_size_dw_per_thread = 0u;
		shader.special_sizes_bytes        = sizeof(::ShaderSpecialRegs);
		shader.type                       = 0u;
		shader.num_sh_registers           = static_cast<uint8_t>(sh_regs.size());

		hw.cs_regs.data_addr       = addr;
		hw.cs_regs.num_thread_x    = gx;
		hw.cs_regs.num_thread_y    = gy;
		hw.cs_regs.num_thread_z    = gz;
		hw.cs_regs.float_mode      = 0xc0u;
		hw.cs_regs.user_sgpr       = static_cast<uint8_t>(user_sgpr);
		hw.cs_regs.tgid_x_en       = true;
		hw.cs_regs.tidig_comp_cnt  = 0u;
		hw.cs_regs.wave_size       = wave32 ? 32u : 64u;
	}
};

struct VertexFixture {
	std::array<uint32_t, 16>        code {
	    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
	    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u,
	};
	::ShaderUserData                user {};
	std::array<::ShaderRegister, 1> sh_regs {};
	std::array<::ShaderRegister, 1> cx_regs {};
	::ShaderSpecialRegs             specials {};
	::Shader                        shader {};

	VertexFixture(uint32_t user_sgpr, uint32_t lds_blocks, uint32_t stages_en, uint32_t pa_cl_vs_out) {
		const uint32_t rsrc2 = ((user_sgpr & 0x1fu) << 1u) | ((lds_blocks & 0xffu) << 19u) |
		                       (((user_sgpr >> 5u) & 0x1u) << 27u);
		sh_regs = {{{0x8bu, rsrc2}}};
		cx_regs = {{{0x207u, pa_cl_vs_out}}};
		specials.vgt_shader_stages_en = {0x2d5u, stages_en};

		shader.file_header                = 0x34333231u;
		shader.version                    = 0x18u;
		shader.user_data                  = &user;
		shader.code                       = code.data();
		shader.cx_registers               = cx_regs.data();
		shader.sh_registers               = sh_regs.data();
		shader.specials                   = &specials;
		shader.header_size                = sizeof(::Shader);
		shader.shader_size                = static_cast<uint32_t>(code.size() * sizeof(uint32_t));
		shader.scratch_size_dw_per_thread = 0u;
		shader.special_sizes_bytes        = sizeof(::ShaderSpecialRegs);
		shader.type                       = 2u;
		shader.num_cx_registers           = static_cast<uint8_t>(cx_regs.size());
		shader.num_sh_registers           = static_cast<uint8_t>(sh_regs.size());
	}
};

struct TempDirGuard {
	fs::path previous;
	fs::path temp;

	explicit TempDirGuard(const char* tag) : previous(fs::current_path()) {
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		temp = fs::temp_directory_path() / (std::string(tag) + "_" + std::to_string(stamp));
		fs::create_directories(temp / "app0" / "sce_sys");
		std::ofstream param(temp / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
		param << "{\"titleId\":\"REG000001\",\"appVersion\":\"01.00\"}\n";
		Require(static_cast<bool>(param), "could not write param.json");
		fs::current_path(temp);
	}

	~TempDirGuard() {
		std::error_code ec;
		fs::current_path(previous, ec);
		fs::remove_all(temp, ec);
	}
};

void RunTests(GraphicContext& graphics) {
	TempDirGuard workdir("kyty_reg_precompile");

	Config::ConfigOptions opts {};
	opts.shader_cache_enabled            = true;
	opts.auto_precook_enabled            = false;
	opts.registration_precompile_enabled = true;
	opts.pipeline_manifest_enabled       = true;
	opts.pipeline_manifest_record        = false;
	opts.startup_wait_seconds            = 10;
	Config::Load(opts);

	NoImageHeap heap;

	ComputeFixture cs_manifest(9, 64, 1, 1, 2, true);
	ComputeFixture cs1(3, 64, 1, 1, 2, true);
	ComputeFixture cs_large(600, 64, 1, 1, 2, true);
	ComputeFixture cs_cached(5, 32, 1, 1, 2, true);
	VertexFixture  vs1(1, 0, 0x2000u, 0u);
	VertexFixture  vs_ngg(1, 4, 0x2000u, 0u);
	VertexFixture  vs_merged(1, 0, 0x2020u, 0u);
	ComputeFixture cs_off(7, 64, 1, 1, 2, true);
	std::vector<std::unique_ptr<ComputeFixture>> burst;
	burst.reserve(24);
	for (uint32_t i = 0; i < 24; ++i) {
		burst.push_back(std::make_unique<ComputeFixture>(11u + i, 64, 1, 1, 2, true));
	}

	{
		const fs::path cache_dir = fs::path("_PipelineCache");
		fs::create_directories(cache_dir);
		const uint64_t manifest_hash = XXH3_64bits(cs_manifest.code.data(), cs_manifest.code.size() * sizeof(uint32_t));
		PipelineManifest manifest;
		ManifestModule   mod;
		mod.stage           = ShaderType::Compute;
		mod.code_hash       = manifest_hash;
		mod.user_data_count = 2u;
		ShaderComputeInputInfo minfo {};
		minfo.threads_num[0]     = 64u;
		minfo.threads_num[1]     = 1u;
		minfo.threads_num[2]     = 1u;
		minfo.wave_size          = 32u;
		minfo.float_mode         = 0xc0u;
		minfo.workgroup_register = 2;
		minfo.group_id[0]        = true;
		minfo.thread_ids_num     = 1;
		mod.input                = minfo;
		manifest.modules.push_back(mod);
		const auto    bytes = SaveManifest(manifest);
		std::ofstream out(cache_dir / "REG000001_01.00.kpm", std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
		out.close();

		PipelineCache cache(graphics, &heap, {}, true, 2, 2);
		AgcDriverRegisterShader_nid_postfix(&cs_manifest.shader);
		Check(cache.WaitForManifestCompletion(15s), "manifest-listed shader finished through manifest path");
		Check(cache.WaitForRegistrationPrecompile(5s), "registration precompile idle after manifest shader");
		const auto st = cache.GetRegistrationPrecompileStats();
		Check(st.queued == 0u, "manifest-listed shader is not re-queued by registration precompile");
	}

	{
		std::error_code ec;
		fs::remove_all("_PipelineCache", ec);
		PipelineCache cache(graphics, &heap, ShaderStorePath(), true, 2, 2);

		uint32_t done          = 0;
		uint32_t total         = 0;
		bool     memory_paused = false;
		Check(cache.WaitForStartupManifest(100ms, done, total, memory_paused) && total == 0,
		      "empty startup manifest releases immediately with startup_total == 0");
		Check(cache.WaitForRegistrationPrecompile(15s), "replayed registration precompile drained");

		const auto st0 = cache.GetRegistrationPrecompileStats();
		AgcDriverRegisterShader_nid_postfix(&cs_large.shader);
		Check(cache.WaitForRegistrationPrecompile(5s), "oversized compute registration drained");
		const auto st_large = cache.GetRegistrationPrecompileStats();
		Check(st_large.queued == st0.queued && st_large.skipped_large == st0.skipped_large + 1u,
		      "oversized >512-word compute shader skipped at registration");

		AgcDriverRegisterShader_nid_postfix(&cs1.shader);
		Check(cache.WaitForRegistrationPrecompile(15s), "compute registration precompile completed");
		const auto st1 = cache.GetRegistrationPrecompileStats();
		Check(st1.queued == st_large.queued + 1u && st1.compiled == st_large.compiled + 1u &&
		          st1.failed == st_large.failed && st1.dropped_full == 0u && st1.persisted == st_large.persisted,
		      "first uncached compute shader queued, compiled, and deferred from shader store until used");

		ShaderComputeInputInfo cs1_input {};
		ProgramResolution      cs1_ahead;
		const auto*            cs1_mod = cache.GetComputeProgramAhead(cs1.hw, cs1_input, cs1_ahead);
		Check(cs1_mod != nullptr && !cs1_ahead.reads.Failed(),
		      "first compute dispatch hits precompiled module in m_program_cache");
		if (cs1_mod != nullptr) {
			const auto* cs1_pipe = cache.TryGetComputePipeline(cs1_input);
			Check(cs1_pipe != nullptr && cs1_pipe->pipeline != nullptr,
			      "first compute dispatch hits ready Vulkan pipeline before dispatch");
			const auto st_used = cache.GetRegistrationPrecompileStats();
			Check(st_used.persisted == st1.persisted + 1u,
			      "first actual use of precompiled compute shader flushes deferred shader-store record");
		}

		AgcDriverRegisterShader_nid_postfix(&cs1.shader);
		Check(cache.WaitForRegistrationPrecompile(5s), "duplicate compute registration drained");
		const auto st_dup = cache.GetRegistrationPrecompileStats();
		Check(st_dup.queued == st1.queued && st_dup.compiled == st1.compiled,
		      "duplicate registration of identical compute shader does zero extra work");

		ShaderMapUserData(cs_cached.hw.cs_regs.data_addr,
		                  {.type            = Prospero::ShaderBinaryType::kCs,
		                   .code_size_bytes = cs_cached.shader.shader_size});
		ShaderComputeInputInfo cached_input {};
		const auto*            cached_mod = cache.GetComputeProgram(cs_cached.hw, cached_input);
		Require(cached_mod != nullptr, "could not pre-populate cached compute module");
		const auto* cached_pipe = cache.GetComputePipeline(cached_input);
		Require(cached_pipe != nullptr && cached_pipe->pipeline != nullptr,
		        "could not pre-populate cached compute pipeline");
		const auto st_before_cached = cache.GetRegistrationPrecompileStats();
		AgcDriverRegisterShader_nid_postfix(&cs_cached.shader);
		Check(cache.WaitForRegistrationPrecompile(10s), "already-cached compute registration drained");
		const auto st_after_cached = cache.GetRegistrationPrecompileStats();
		Check(st_after_cached.skipped_cached == st_before_cached.skipped_cached + 1u &&
		          st_after_cached.compiled == st_before_cached.compiled,
		      "already-cached compute shader skips duplicate compilation");

		const auto st_before_vs = cache.GetRegistrationPrecompileStats();
		AgcDriverRegisterShader_nid_postfix(&vs1.shader);
		Check(cache.WaitForRegistrationPrecompile(15s), "plain vertex registration precompile completed");
		const auto st_after_vs = cache.GetRegistrationPrecompileStats();
		Check(st_after_vs.queued == st_before_vs.queued + 1u && st_after_vs.compiled == st_before_vs.compiled + 1u,
		      "plain vertex shader pre-translated at registration");
		Check(cache.HasGenericGraphicsModules(), "generic graphics module flag set after VS registration");
		ShaderVertexInputInfo vs1_info {};
		vs1_info.logical_stage = ShaderType::Vertex;
		vs1_info.wave_size     = 64u;
		Check(PipelineCacheTestAccess::HasGenericVertexProgram(
		          cache, ShaderHashAt(reinterpret_cast<uintptr_t>(vs1.code.data())), 1u, vs1_info),
		      "registered plain vertex shader hits generic lookup key");

		const auto st_before_skip_vs = cache.GetRegistrationPrecompileStats();
		AgcDriverRegisterShader_nid_postfix(&vs_ngg.shader);
		AgcDriverRegisterShader_nid_postfix(&vs_merged.shader);
		Check(cache.WaitForRegistrationPrecompile(5s), "skipped NGG/merged VS drained");
		const auto st_after_skip_vs = cache.GetRegistrationPrecompileStats();
		Check(st_after_skip_vs.queued == st_before_skip_vs.queued,
		      "native NGG and merged GS shaders are skipped by plain-VS registration precompile");

		opts.registration_precompile_enabled = false;
		Config::Load(opts);
		const auto st_before_off = cache.GetRegistrationPrecompileStats();
		AgcDriverRegisterShader_nid_postfix(&cs_off.shader);
		Check(cache.WaitForRegistrationPrecompile(5s), "disabled registration precompile drained");
		const auto st_after_off = cache.GetRegistrationPrecompileStats();
		Check(st_after_off.queued == st_before_off.queued,
		      "KYTY_REGISTRATION_PRECOMPILE=0 disables queuing new registration jobs");

		opts.registration_precompile_enabled = true;
		Config::Load(opts);
	}

	{
		std::error_code ec;
		fs::remove_all("_PipelineCache", ec);
		std::unique_ptr<PipelineCache> cache(new PipelineCache(graphics, &heap, {}, true, 2, 2));
		for (auto& item: burst) {
			AgcDriverRegisterShader_nid_postfix(&item->shader);
		}
		cache.reset();
		Check(true, "burst registration followed by immediate PipelineCache teardown completed cleanly");
	}
}

}

extern "C" int RunKytyRegistrationPrecompileTest() {
	try {
		const Common::SoftExitScope soft_exit;
		Common::InitializeThreads();
		KytyShim::StartRuntime();
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, false)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "%s: %s, no usable Vulkan device (%s)\n", Name, required ? "FAILED" : "skipped",
			             unavailable);
			return required ? 1 : 77;
		}
		vk::PhysicalDeviceVulkan11Properties properties11 {};
		vk::PhysicalDeviceProperties2        properties2 {.pNext = &properties11};
		gpu.graphics.physical_device.getProperties2(&properties2);
		gpu.graphics.subgroup_size = properties11.subgroupSize;
		RunTests(gpu.graphics);
		if (g_failures != 0) {
			std::fprintf(stderr, "%s: %d failure(s)\n", Name, g_failures);
			return 1;
		}
		std::printf("%s: ok\n", Name);
		return 0;
	} catch (const std::exception& error) {
		std::fprintf(stderr, "FAILED: %s: %s\n", Name, error.what());
		return 1;
	}
}
