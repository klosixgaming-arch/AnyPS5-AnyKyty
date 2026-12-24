#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <spirv-tools/libspirv.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace Decoder    = Recompiler::Decoder;
namespace CFG        = Recompiler::CFG;
namespace Frontend   = Recompiler::Frontend;
namespace IR         = Recompiler::IR;

constexpr const char* Name = "kyty_shim_const_prop_and_movreld";

uint32_t g_failures = 0;

void Require(bool value, const std::string& what) {
	if (value) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
	std::abort();
}

void Check(bool value, const std::string& what) {
	if (value) return;
	if (g_failures++ < 16) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

void TestMoveRelDestinationReadsExecOnce() {
	Decoder::Program decoded;
	decoded.instructions.emplace_back();
	auto& store     = decoded.instructions.front();
	store.family    = Decoder::Family::VOP1;
	store.opcode    = Decoder::Opcode::V_MOVRELD_B32;
	store.dst.kind  = Decoder::OperandKind::Vgpr;
	store.dst.reg   = 0u;
	store.src0.kind = Decoder::OperandKind::Vgpr;
	store.src0.reg  = 7u;
	store.src_count = 1u;

	CFG::Graph cfg;
	CFG::BasicBlock block;
	block.inst_end = 1u;
	cfg.blocks.push_back(block);
	cfg.entry_block = 0u;

	ShaderComputeInputInfo     compute {};
	Frontend::TranslateOptions options {};
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64u;
	options.input_info.compute = &compute;

	const auto ir = Frontend::TranslateProgram(decoded, cfg, options);
	size_t     candidates = 0u;
	size_t     exec_reads = 0u;
	for (const auto* typed_block: ir.blocks) {
		for (const auto& typed_inst: *typed_block) {
			candidates += typed_inst.GetOpcode() == IR::ValueOpcode::IEqual32;
			exec_reads += typed_inst.GetOpcode() == IR::ValueOpcode::GetExec;
		}
	}
	Check(candidates == 8u, "V_MOVRELD_B32 did not compare M0 with every candidate");
	Check(exec_reads == 1u, "V_MOVRELD_B32 read EXEC more than once across candidate registers");

	constexpr std::array<uint32_t, 5> MovreldCode {
	    0x7e0e0282u,
	    0xbefc0381u,
	    0x7e008507u,
	    0xbf810000u,
	    0x00000000u,
	};
	ShaderComputeInputInfo compile_compute {};
	compile_compute.threads_num[0]     = 1u;
	compile_compute.threads_num[1]     = 1u;
	compile_compute.threads_num[2]     = 1u;
	compile_compute.wave_size          = 64u;
	compile_compute.host_subgroup_size = 32u;
	Recompiler::CompileOptions compile_options {};
	compile_options.stage              = ShaderType::Compute;
	compile_options.wave_size          = 64u;
	compile_options.shader_hash        = 0x68290001ull;
	compile_options.input_info.compute = &compile_compute;

	const auto                       source     = Recompiler::PrepareShaderSource(MovreldCode, compile_options);
	auto                             translated = Recompiler::TranslateProgram(source.decoded, compile_options);
	const auto                       plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime             runtime {};
	IR::ResourceSnapshot             snapshot;
	IR::ResourceSpecialization       specialization;
	Require(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	        "V_MOVRELD_B32 MaterializeResources failed");
	const auto compiled = Recompiler::CompileProgram(std::move(translated), compile_options, specialization, 0u);

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* msg) {
		messages += msg;
		messages += '\n';
	});
	Check(tools.Validate(compiled.spirv), "V_MOVRELD_B32 SPIR-V validation failed: " + messages);
}

void TestConstantPropagationStress() {
	IR::Program program;
	program.stage     = ShaderType::Compute;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto* block            = program.block_storage.back().get();
	block->id              = 0u;
	block->terminator.kind = CFG::TerminatorKind::Return;
	program.blocks.push_back(block);

	auto& live_base = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {0})});
	auto& live_root = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&live_base), IR::Value(7u)});
	IR::Value fanout_acc(&live_root);

	IR::Value const_acc = IR::Value(3u);
	uint32_t  expected  = 3u;
	for (uint32_t i = 0u; i < 2048u; i++) {
		const uint32_t step = (i & 31u) + 1u;
		auto&          added = block->AppendNewInst(IR::ValueOpcode::IAdd32, {const_acc, IR::Value(step)});
		const uint32_t xor_k = 0x55aau + i;
		auto&          xored = block->AppendNewInst(IR::ValueOpcode::BitwiseXor32, {IR::Value(&added), IR::Value(xor_k)});
		const_acc            = IR::Value(&xored);
		expected             = (expected + step) ^ xor_k;
		fanout_acc = IR::Value(&block->AppendNewInst(IR::ValueOpcode::BitwiseXor32,
		                                             {IR::Value(&live_root), fanout_acc}));
	}
	auto& mixed_single = block->AppendNewInst(IR::ValueOpcode::IAdd32, {const_acc, fanout_acc});
	auto& export_vec   = block->AppendNewInst(
        IR::ValueOpcode::CompositeConstructU32x4,
        {IR::Value(&mixed_single), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&export_vec), IR::Value(true)});

	const auto t0 = std::chrono::steady_clock::now();
	IR::ConstantPropagationPass(program.blocks, 64u);
	const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
	Check(dt.count() < 1000, "ConstantPropagationPass exceeded 1s on 4,096+ instructions");

	const auto resolved = mixed_single.Arg(0).Resolve();
	Check(resolved.IsImmediate() && resolved.U32() == expected,
	      "constant chain folded to wrong immediate value");
	Check(live_root.HasUses() && mixed_single.Arg(1).Resolve().TryInstruction() != nullptr,
	      "multi-use non-constant chain was lost during constant propagation");
}

void TestUnreachableEqualityFold() {
	IR::Program program;
	program.stage     = ShaderType::Compute;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto* block = program.block_storage.back().get();
	program.blocks.push_back(block);
	block->terminator.kind = CFG::TerminatorKind::Return;

	auto& lane    = block->AppendNewInst(IR::ValueOpcode::LaneId);
	auto& masked  = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32,
	                                     {IR::Value(&lane), IR::Value(0x3u)});
	auto& eq_bad  = block->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                     {IR::Value(&masked), IR::Value(0x7u)});
	auto& neq_bad = block->AppendNewInst(IR::ValueOpcode::INotEqual32,
	                                     {IR::Value(&masked), IR::Value(0x7u)});
	auto& eq_ok   = block->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                     {IR::Value(&masked), IR::Value(0x2u)});
	auto& sel1    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&eq_bad), IR::Value(11u), IR::Value(22u)});
	auto& sel2    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&neq_bad), IR::Value(33u), IR::Value(44u)});
	auto& sel3    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&eq_ok), IR::Value(55u), IR::Value(66u)});
	auto& vec     = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&sel1), IR::Value(&sel2), IR::Value(&sel3), IR::Value(0u)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(true)});

	IR::ConstantPropagationPass(program.blocks, 64u);
	Check(sel1.Arg(0).Resolve() == IR::Value(false) || vec.Arg(0).Resolve() == IR::Value(22u),
	      "impossible equality did not fold to false");
	Check(sel2.Arg(0).Resolve() == IR::Value(true) || vec.Arg(1).Resolve() == IR::Value(33u),
	      "impossible inequality did not fold to true");
	Check(!vec.Arg(2).Resolve().IsImmediate(),
	      "reachable equality was incorrectly folded");
}

}

int main() {
	TestMoveRelDestinationReadsExecOnce();
	TestConstantPropagationStress();
	TestUnreachableEqualityFold();
	if (g_failures != 0u) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
