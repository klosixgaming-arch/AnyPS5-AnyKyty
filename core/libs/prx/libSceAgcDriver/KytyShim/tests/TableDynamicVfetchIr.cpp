#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/TableMode.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;

constexpr const char* Name = "kyty_shim_table_dynamic_vfetch_ir";

void Require(bool condition, const std::string& message) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, message.c_str());
	std::abort();
}

constexpr uint32_t Sop2(uint32_t op, uint32_t sdst, uint32_t ssrc1, uint32_t ssrc0) {
	return 0x80000000u | (op << 23u) | (sdst << 16u) | (ssrc1 << 8u) | ssrc0;
}

constexpr uint32_t Sopc(uint32_t op, uint32_t ssrc1, uint32_t ssrc0) {
	return 0xbf000000u | (op << 16u) | (ssrc1 << 8u) | ssrc0;
}

constexpr uint32_t SmemW0(uint32_t op, uint32_t sdst, uint32_t sbase) {
	return 0xf4000000u | (op << 18u) | (sdst << 6u) | (sbase >> 1u);
}

constexpr uint32_t SmemW1(uint32_t soffset, uint32_t offset) {
	return (soffset << 25u) | (offset & 0x1fffffu);
}

constexpr uint32_t MubufW0(uint32_t op, bool idxen, uint32_t offset) {
	return 0xe0000000u | (op << 18u) | (idxen ? (1u << 13u) : 0u) | (offset & 0xfffu);
}

constexpr uint32_t MubufW1(uint32_t soffset, uint32_t srsrc, uint32_t vdata, uint32_t vaddr) {
	return (soffset << 24u) | ((srsrc >> 2u) << 16u) | (vdata << 8u) | vaddr;
}

constexpr uint32_t ExpW0(uint32_t target, uint32_t en, bool done) {
	return 0xf8000000u | (done ? (1u << 11u) : 0u) | (target << 4u) | en;
}

constexpr uint32_t ExpW1(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
	return (v3 << 24u) | (v2 << 16u) | (v1 << 8u) | v0;
}

std::vector<uint32_t> BuildDynamicVfetchVs() {
	return {
	    SmemW0(0x00u, 4u, 8u),
	    SmemW1(0x7du, 0u),
	    0xbf8c0000u,
	    Sop2(0x0eu, 5u, 0x80u + 0x1fu, 4u),
	    Sop2(0x1eu, 5u, 0x80u + 4u, 5u),
	    SmemW0(0x02u, 12u, 10u),
	    SmemW1(5u, 0u),
	    Sop2(0x27u, 6u, 0xffu, 4u),
	    0x00070007u,
	    Sop2(0x1eu, 7u, 0x80u + 12u, 6u),
	    0xbf8c0000u,
	    Sop2(0x0eu, 0u, 0xffu, 15u),
	    0xfff80fffu,
	    Sop2(0x10u, 0u, 7u, 0u),
	    Sopc(0x06u, 0x80u, 6u),
	    Sop2(0x0au, 15u, 0u, 15u),
	    MubufW0(0x03u, true, 0u),
	    MubufW1(0x80u, 12u, 0u, 0u),
	    0xbf8c0000u,
	    ExpW0(12u, 0xfu, true),
	    ExpW1(0u, 1u, 2u, 3u),
	    0xbf810000u,
	};
}

std::vector<uint32_t> BuildDynamicSamplerPs(bool supported_offset) {
	return {
	    Sop2(supported_offset ? 0x1eu : 0x26u, 13u, supported_offset ? (0x80u + 4u) : (0x80u + 16u), 12u),
	    SmemW0(0x0au, 12u, 0u),
	    SmemW1(13u, 0u),
	    0xbf8c0000u,
	    0x7e0402ffu,
	    0x3fa00000u,
	    0x7e0602f0u,
	    0xf0800f08u,
	    0x00610402u,
	    0xbf8c3f70u,
	    ExpW0(0u, 0xfu, true),
	    ExpW1(4u, 5u, 6u, 7u),
	    0xbf810000u,
	};
}

}

int main() {
	const auto words = BuildDynamicVfetchVs();
	ShaderVertexInputInfo input {};
	input.logical_stage = ShaderType::Vertex;
	input.wave_size     = 64;
	const std::array<uint32_t, 4> user_data {};
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Vertex;
	options.wave_size          = 64;
	options.host_subgroup_size = 64;
	options.user_data_base     = 8;
	options.shader_hash        = 0x123456789abcdef0ull;
	options.user_data          = user_data;
	options.input_info.vertex  = &input;
	options.table_mode         = true;
	auto translated = Recompiler::TranslateProgram(words, options);
	auto& ir        = translated.program;
	std::string reason;
	const bool entered = Recompiler::IR::EnterTableMode(ir, reason);
	Require(entered, "expected EnterTableMode to succeed, got refusal: " + reason);
	Require(ir.table_plan.slots.size() == ir.srt_reads.size(),
	        "plan.slots must remain 1:1 with program.srt_reads");
	Require(!ir.table_plan.eval_ops.empty(), "expected non-empty plan.eval_ops");
	Require(ir.table_plan.buffers.size() == 1, "expected 1 buffer descriptor");
	Require(!ir.table_plan.cpu.empty() && ir.table_plan.cpu[0] == 1,
	        "expected SRT slot feeding eval_ops to be marked in plan.cpu");

	for (const uint32_t bad_bit : {1u << 14u, 1u << 20u, Recompiler::IR::RuntimeBufferAddressing}) {
		auto bad_translated = Recompiler::TranslateProgram(words, options);
		bad_translated.program.info.buffers[0].packed_stride |= bad_bit;
		std::string bad_reason;
		Require(!Recompiler::IR::EnterTableMode(bad_translated.program, bad_reason),
		        "expected EnterTableMode to refuse unsafe buffer flag");
	}

	ShaderPixelInputInfo ps_input {};
	ps_input.wave_size = 64;
	const std::array<uint32_t, 16> ps_user_data {};
	Recompiler::CompileOptions ps_options;
	ps_options.stage              = ShaderType::Pixel;
	ps_options.wave_size          = 64;
	ps_options.host_subgroup_size = 64;
	ps_options.user_data_base     = 0;
	ps_options.shader_hash        = 0x0fedcba987654321ull;
	ps_options.user_data          = ps_user_data;
	ps_options.input_info.pixel   = &ps_input;
	ps_options.table_mode         = true;

	const auto ps_words      = BuildDynamicSamplerPs(true);
	auto       ps_translated = Recompiler::TranslateProgram(ps_words, ps_options);
	auto&      ps_ir         = ps_translated.program;
	std::string ps_reason;
	Require(Recompiler::IR::EnterTableMode(ps_ir, ps_reason),
	        "expected dynamic sampler EnterTableMode to succeed, got refusal: " + ps_reason);
	Require(ps_ir.table_plan.samplers.size() == 1, "expected 1 sampler descriptor in table_plan");
	uint32_t shift_evals = 0;
	uint32_t buffer_evals = 0;
	for (const auto& op : ps_ir.table_plan.eval_ops) {
		if (op.opcode == Recompiler::IR::TablePlan::EvalOp::Opcode::ShiftLeftLogical32) ++shift_evals;
		if (op.opcode == Recompiler::IR::TablePlan::EvalOp::Opcode::ReadConstBuffer) {
			Require(op.bounded, "expected ReadConstBuffer eval_op to be bounded");
			Require(op.d.kind == Recompiler::IR::TablePlan::Operand::Kind::Eval,
			        "expected dynamic ReadConstBuffer offset to reference Eval operand");
			++buffer_evals;
		}
	}
	Require(shift_evals == 1 && buffer_evals == 4, "expected 1 ShiftLeftLogical32 and 4 bounded ReadConstBuffer ops");

	const auto bad_ps_words      = BuildDynamicSamplerPs(false);
	auto       bad_ps_translated = Recompiler::TranslateProgram(bad_ps_words, ps_options);
	std::string bad_ps_reason;
	Require(!Recompiler::IR::EnterTableMode(bad_ps_translated.program, bad_ps_reason),
	        "expected EnterTableMode to refuse unsupported dynamic ReadConstBuffer offset");

	std::printf("%s: ok\n", Name);
	return 0;
}
