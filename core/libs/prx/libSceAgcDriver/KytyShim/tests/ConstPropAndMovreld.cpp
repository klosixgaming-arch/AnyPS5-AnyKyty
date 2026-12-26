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

	IR::Program kp;
	kp.stage     = ShaderType::Compute;
	kp.wave_size = 64u;
	kp.block_storage.push_back(std::make_unique<IR::Block>());
	auto* kb = kp.block_storage.back().get();
	kp.blocks.push_back(kb);
	kb->terminator.kind = CFG::TerminatorKind::Return;

	auto& k_lane    = kb->AppendNewInst(IR::ValueOpcode::LaneId);
	auto& k_scaled  = kb->AppendNewInst(IR::ValueOpcode::ShiftLeftLogical32,
	                                    {IR::Value(&k_lane), IR::Value(2u)});
	auto& k_index   = kb->AppendNewInst(IR::ValueOpcode::BitwiseAnd32,
	                                    {IR::Value(&k_scaled), IR::Value(255u)});
	auto& k_odd     = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_index), IR::Value(107u)});
	auto& k_high    = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_index), IR::Value(256u)});
	auto& k_odd_neq = kb->AppendNewInst(IR::ValueOpcode::INotEqual32,
	                                    {IR::Value(3u), IR::Value(&k_index)});
	auto& k_aligned = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_index), IR::Value(108u)});
	auto& k_is0     = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_lane), IR::Value(0u)});
	auto& k_choice  = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_is0), IR::Value(4u), IR::Value(8u)});
	auto& k_miss    = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_choice), IR::Value(5u)});
	auto& k_hit     = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_choice), IR::Value(8u)});
	auto& k_bf      = kb->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                    {IR::Value(&k_lane), IR::Value(4u), IR::Value(2u)});
	auto& k_bf_bad  = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_bf), IR::Value(4u)});
	auto& k_bf_ok   = kb->AppendNewInst(IR::ValueOpcode::IEqual32,
	                                    {IR::Value(&k_bf), IR::Value(3u)});
	auto& r_odd     = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_odd), IR::Value(1u), IR::Value(2u)});
	auto& r_high    = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_high), IR::Value(1u), IR::Value(2u)});
	auto& r_neq     = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_odd_neq), IR::Value(1u), IR::Value(2u)});
	auto& r_aligned = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_aligned), IR::Value(1u), IR::Value(2u)});
	auto& r_miss    = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_miss), IR::Value(1u), IR::Value(2u)});
	auto& r_hit     = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_hit), IR::Value(1u), IR::Value(2u)});
	auto& r_bf_bad  = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_bf_bad), IR::Value(1u), IR::Value(2u)});
	auto& r_bf_ok   = kb->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&k_bf_ok), IR::Value(1u), IR::Value(2u)});
	auto& kv0 = kb->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&r_odd), IR::Value(&r_high), IR::Value(&r_neq), IR::Value(&r_aligned)});
	auto& kv1 = kb->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&r_miss), IR::Value(&r_hit), IR::Value(&r_bf_bad), IR::Value(&r_bf_ok)});
	kb->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&kv0), IR::Value(true)});
	kb->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&kv1), IR::Value(true)});
	IR::ConstantPropagationPass(kp.blocks, 64u);
	Check(kv0.Arg(0).Resolve() == IR::Value(2u), "KnownZeroU32 odd equality did not fold false");
	Check(kv0.Arg(1).Resolve() == IR::Value(2u), "KnownZeroU32 overflow equality did not fold false");
	Check(kv0.Arg(2).Resolve() == IR::Value(1u), "KnownZeroU32 odd inequality did not fold true");
	Check(!kv0.Arg(3).Resolve().IsImmediate(), "KnownZeroU32 reachable equality folded");
	Check(kv1.Arg(0).Resolve() == IR::Value(2u), "SelectU32 impossible equality did not fold false");
	Check(!kv1.Arg(1).Resolve().IsImmediate(), "SelectU32 reachable equality folded");
	Check(kv1.Arg(2).Resolve() == IR::Value(2u), "BitFieldUExtract impossible equality did not fold false");
	Check(!kv1.Arg(3).Resolve().IsImmediate(), "BitFieldUExtract reachable equality folded");

	IR::Program cp;
	cp.stage     = ShaderType::Compute;
	cp.wave_size = 64u;
	for (uint32_t i = 0; i < 3u; ++i) {
		cp.block_storage.push_back(std::make_unique<IR::Block>());
		cp.block_storage.back()->id = i;
		cp.blocks.push_back(cp.block_storage.back().get());
	}
	auto* entry_b = cp.blocks[0];
	auto* loop_b  = cp.blocks[1];
	auto* exit_b  = cp.blocks[2];
	entry_b->AddBranch(loop_b);
	loop_b->AddBranch(loop_b);
	loop_b->AddBranch(exit_b);
	entry_b->terminator.kind       = CFG::TerminatorKind::Branch;
	entry_b->terminator.true_block = loop_b;
	loop_b->terminator.kind        = CFG::TerminatorKind::ConditionalBranch;
	loop_b->terminator.true_block  = loop_b;
	loop_b->terminator.false_block = exit_b;
	loop_b->terminator.merge_block = exit_b;
	loop_b->terminator.continue_block = loop_b;
	loop_b->terminator.loop_header = true;
	exit_b->terminator.kind        = CFG::TerminatorKind::Return;
	auto& c_phi  = loop_b->AppendNewInst(IR::ValueOpcode::Phi, {}, static_cast<uint64_t>(IR::Type::U32));
	auto& c_next = loop_b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&c_phi), IR::Value(4u)});
	c_phi.AddPhiOperand(entry_b, IR::Value(0u));
	c_phi.AddPhiOperand(loop_b, IR::Value(&c_next));
	auto& c_eq4 = loop_b->AppendNewInst(IR::ValueOpcode::IEqual32, {IR::Value(&c_phi), IR::Value(4u)});
	auto& c_eq1 = loop_b->AppendNewInst(IR::ValueOpcode::IEqual32, {IR::Value(&c_phi), IR::Value(1u)});
	loop_b->condition = IR::Value(&c_eq4);
	auto& c_sel4 = exit_b->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&c_eq4), IR::Value(1u), IR::Value(2u)});
	auto& c_sel1 = exit_b->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&c_eq1), IR::Value(3u), IR::Value(4u)});
	auto& c_vec  = exit_b->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&c_sel4), IR::Value(&c_sel1), IR::Value(0u), IR::Value(0u)});
	exit_b->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&c_vec), IR::Value(true)});
	IR::ConstantPropagationPass(cp.blocks, 64u);
	Check(!c_vec.Arg(0).Resolve().IsImmediate(), "cyclic phi reachable equality == 4 folded");
	Check(!c_vec.Arg(1).Resolve().IsImmediate() || c_vec.Arg(1).Resolve() == IR::Value(4u),
	      "cyclic phi equality == 1 folded to impossible true");
}

void TestSelectBoolReassocAndLocalCse() {
	IR::Program program;
	program.stage     = ShaderType::Compute;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto* block            = program.block_storage.back().get();
	block->id              = 0u;
	block->terminator.kind = CFG::TerminatorKind::Return;
	program.blocks.push_back(block);

	auto& x      = block->AppendNewInst(IR::ValueOpcode::LaneId);
	auto& y      = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {0})});
	auto& z      = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {1})});
	auto& cond   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&x), IR::Value(0u)});
	auto& cond2  = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&y), IR::Value(0u)});
	auto& not_c  = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond)});

	auto& inner_t = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(&x), IR::Value(&y)});
	auto& outer_t = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(&inner_t), IR::Value(&z)});

	auto& inner_f = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(&y), IR::Value(&z)});
	auto& outer_f = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&not_c), IR::Value(&inner_f), IR::Value(&x)});

	auto& nested_diff = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                         {IR::Value(&cond2), IR::Value(&inner_t), IR::Value(&z)});

	auto& add1 = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&x), IR::Value(12u)});
	auto& sub1 = block->AppendNewInst(IR::ValueOpcode::ISub32, {IR::Value(&add1), IR::Value(12u)});

	auto& shr1 = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&y), IR::Value(2u)});
	auto& shr2 = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&shr1), IR::Value(3u)});

	auto& and_a = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond), IR::Value(&cond2)});
	auto& and_b = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond2), IR::Value(&cond)});
	auto& and_dup = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&and_a), IR::Value(&and_b)});
	auto& and_absorb = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond), IR::Value(&and_a)});

	auto& one_cmp = block->AppendNewInst(IR::ValueOpcode::ULessThan32, {IR::Value(&x), IR::Value(&y)});
	auto& inv_cmp = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&one_cmp)});

	auto& sub_xy = block->AppendNewInst(IR::ValueOpcode::ISub32, {IR::Value(&x), IR::Value(&y)});
	auto& sub_yx = block->AppendNewInst(IR::ValueOpcode::ISub32, {IR::Value(&y), IR::Value(&x)});

	auto& sel_and = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&and_dup), IR::Value(1u), IR::Value(2u)});
	auto& sel_abs = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&and_absorb), IR::Value(3u), IR::Value(4u)});
	auto& sel_inv = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&inv_cmp), IR::Value(5u), IR::Value(6u)});

	auto& out0 = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&outer_t), IR::Value(&outer_f), IR::Value(&nested_diff), IR::Value(&sub1)});
	auto& out1 = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&shr2), IR::Value(&sel_and), IR::Value(&sel_abs), IR::Value(&sel_inv)});
	auto& out2 = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&sub_xy), IR::Value(&sub_yx), IR::Value(0u), IR::Value(0u)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out0), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out1), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out2), IR::Value(true)});

	IR::ConstantPropagationPass(program.blocks, 64u);

	Check(outer_t.Arg(1).Resolve() == IR::Value(&x),
	      "Select(c, Select(c, x, y), z) did not narrow true arm to x");
	Check(out0.Arg(1).Resolve() == IR::Value(&outer_t),
	      "Select(!c, Select(c, y, z), x) did not flip, narrow false arm, and CSE with Select(c, x, z)");
	Check(nested_diff.Arg(1).Resolve() == IR::Value(&inner_t),
	      "Select with different condition was incorrectly narrowed");
	Check(out0.Arg(3).Resolve() == IR::Value(&x),
	      "(x + 12) - 12 did not collapse back to x");
	Check(shr2.Arg(0).Resolve() == IR::Value(&y) && shr2.Arg(1).Resolve() == IR::Value(5u),
	      "(y >> 2) >> 3 did not fold to y >> 5");
	Check(sel_and.Arg(0).Resolve() == IR::Value(&and_a),
	      "commutative LogicalAnd CSE + self-idempotence did not collapse to single LogicalAnd");
	Check(sel_abs.Arg(0).Resolve() == IR::Value(&and_a),
	      "c && (c && c2) did not collapse to c && c2");
	const auto* inv_res = sel_inv.Arg(0).Resolve().TryInstruction();
	Check(inv_res != nullptr && inv_res->GetOpcode() == IR::ValueOpcode::UGreaterThanEqual32,
	      "LogicalNot of single-use ULessThan32 did not invert to UGreaterThanEqual32");
	Check(out2.Arg(0).Resolve() != out2.Arg(1).Resolve(),
	      "non-commutative ISub32(x, y) and ISub32(y, x) were wrongly CSE'd");
}

void TestBitfieldMulDivAndFpFolds() {
	IR::Program program;
	program.stage     = ShaderType::Compute;
	program.wave_size = 64u;
	program.block_storage.push_back(std::make_unique<IR::Block>());
	auto* block            = program.block_storage.back().get();
	block->id              = 0u;
	block->terminator.kind = CFG::TerminatorKind::Return;
	program.blocks.push_back(block);

	auto& x = block->AppendNewInst(IR::ValueOpcode::LaneId);
	auto& y = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {0})});
	auto& f = block->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&y)});

	auto& mul0    = block->AppendNewInst(IR::ValueOpcode::IMul32, {IR::Value(&x), IR::Value(0u)});
	auto& mul8    = block->AppendNewInst(IR::ValueOpcode::IMul32, {IR::Value(&x), IR::Value(8u)});
	auto& mul3    = block->AppendNewInst(IR::ValueOpcode::IMul32, {IR::Value(&x), IR::Value(3u)});
	auto& div16   = block->AppendNewInst(IR::ValueOpcode::UDiv32, {IR::Value(&y), IR::Value(16u)});
	auto& div3    = block->AppendNewInst(IR::ValueOpcode::UDiv32, {IR::Value(&y), IR::Value(3u)});

	auto& bfi0    = block->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
	                                     {IR::Value(&x), IR::Value(&y), IR::Value(4u), IR::Value(0u)});
	auto& bfi32   = block->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
	                                     {IR::Value(&x), IR::Value(&y), IR::Value(0u), IR::Value(32u)});
	auto& bfi_mid = block->AppendNewInst(IR::ValueOpcode::BitFieldInsert,
	                                     {IR::Value(&x), IR::Value(&y), IR::Value(8u), IR::Value(8u)});
	auto& bfe_in  = block->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                     {IR::Value(&bfi_mid), IR::Value(10u), IR::Value(4u)});
	auto& bfe_out = block->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                     {IR::Value(&bfi_mid), IR::Value(0u), IR::Value(8u)});
	auto& bfe_ov  = block->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                     {IR::Value(&bfi_mid), IR::Value(4u), IR::Value(8u)});
	auto& bfe0    = block->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                     {IR::Value(&x), IR::Value(5u), IR::Value(0u)});
	auto& bfe32   = block->AppendNewInst(IR::ValueOpcode::BitFieldSExtract,
	                                     {IR::Value(&x), IR::Value(0u), IR::Value(32u)});

	auto& neg1    = block->AppendNewInst(IR::ValueOpcode::FPNeg32, {IR::Value(&f)});
	auto& neg2    = block->AppendNewInst(IR::ValueOpcode::FPNeg32, {IR::Value(&neg1)});
	auto& abs_neg = block->AppendNewInst(IR::ValueOpcode::FPAbs32, {IR::Value(&neg1)});
	auto& abs2    = block->AppendNewInst(IR::ValueOpcode::FPAbs32, {IR::Value(&abs_neg)});
	auto& sat1    = block->AppendNewInst(IR::ValueOpcode::FPSaturate32, {IR::Value(&f)});
	auto& sat2    = block->AppendNewInst(IR::ValueOpcode::FPSaturate32, {IR::Value(&sat1)});
	auto& neg_c   = block->AppendNewInst(IR::ValueOpcode::FPNeg32, {IR::Value::F32(-2.5f)});
	auto& abs_c   = block->AppendNewInst(IR::ValueOpcode::FPAbs32, {IR::Value::F32(-3.25f)});

	auto& u_neg2  = block->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&neg2)});
	auto& u_abs2  = block->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&abs2)});
	auto& u_sat2  = block->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&sat2)});
	auto& u_negc  = block->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&neg_c)});
	auto& u_absc  = block->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&abs_c)});

	auto& out0 = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&mul0), IR::Value(&mul8), IR::Value(&mul3), IR::Value(&div16)});
	auto& out1 = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&div3), IR::Value(&bfi0), IR::Value(&bfi32), IR::Value(&bfe_in)});
	auto& out2 = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&bfe_out), IR::Value(&bfe_ov), IR::Value(&bfe0), IR::Value(&bfe32)});
	auto& out3 = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&u_neg2), IR::Value(&u_abs2), IR::Value(&u_sat2), IR::Value(&u_negc)});
	auto& out4 = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&u_absc), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out0), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out1), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out2), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out3), IR::Value(true)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out4), IR::Value(true)});

	IR::ConstantPropagationPass(program.blocks, 64u);

	Check(out0.Arg(0).Resolve() == IR::Value(0u), "IMul32(x, 0) did not fold to 0");
	const auto* mul8_res = out0.Arg(1).Resolve().TryInstruction();
	Check(mul8_res != nullptr && mul8_res->GetOpcode() == IR::ValueOpcode::ShiftLeftLogical32 &&
	          mul8_res->Arg(0).Resolve() == IR::Value(&x) && mul8_res->Arg(1).Resolve() == IR::Value(3u),
	      "IMul32(x, 8) did not strength-reduce to ShiftLeftLogical32(x, 3)");
	Check(out0.Arg(2).Resolve().TryInstruction() == &mul3, "IMul32(x, 3) should stay IMul32");
	const auto* div16_res = out0.Arg(3).Resolve().TryInstruction();
	Check(div16_res != nullptr && div16_res->GetOpcode() == IR::ValueOpcode::ShiftRightLogical32 &&
	          div16_res->Arg(0).Resolve() == IR::Value(&y) && div16_res->Arg(1).Resolve() == IR::Value(4u),
	      "UDiv32(y, 16) did not strength-reduce to ShiftRightLogical32(y, 4)");
	Check(out1.Arg(0).Resolve().TryInstruction() == &div3, "UDiv32(y, 3) should stay UDiv32");
	Check(out1.Arg(1).Resolve() == IR::Value(&x), "BitFieldInsert(..., count=0) did not fold to base");
	Check(out1.Arg(2).Resolve() == IR::Value(&y), "BitFieldInsert(..., 0, 32) did not fold to insert");
	Check(bfe_in.Arg(0).Resolve() == IR::Value(&y) && bfe_in.Arg(1).Resolve() == IR::Value(2u),
	      "BitFieldUExtract inside BitFieldInsert did not forward to insert");
	Check(bfe_out.Arg(0).Resolve() == IR::Value(&x),
	      "BitFieldUExtract disjoint from BitFieldInsert did not forward to base");
	Check(bfe_ov.Arg(0).Resolve() == IR::Value(&bfi_mid),
	      "BitFieldUExtract partially overlapping BitFieldInsert was wrongly forwarded");
	Check(out2.Arg(2).Resolve() == IR::Value(0u), "BitFieldUExtract(..., count=0) did not fold to 0");
	Check(out2.Arg(3).Resolve() == IR::Value(&x), "BitFieldSExtract(x, 0, 32) did not fold to x");
	Check(out3.Arg(0).Resolve() == IR::Value(&y), "FPNeg32(FPNeg32(f)) did not cancel");
	Check(u_abs2.Arg(0).Resolve() == IR::Value(&abs_neg) && abs_neg.Arg(0).Resolve() == IR::Value(&f),
	      "FPAbs32(FPAbs32(FPNeg32(f))) did not simplify to FPAbs32(f)");
	Check(u_sat2.Arg(0).Resolve() == IR::Value(&sat1), "FPSaturate32(FPSaturate32(f)) did not collapse");
	Check(out3.Arg(3).Resolve() == IR::Value(std::bit_cast<uint32_t>(2.5f)),
	      "FPNeg32(-2.5f) did not fold to 2.5f");
	Check(out4.Arg(0).Resolve() == IR::Value(std::bit_cast<uint32_t>(3.25f)),
	      "FPAbs32(-3.25f) did not fold to 3.25f");
}

void TestDomGvnAndExtendedFolds() {
	IR::Program gvn;
	gvn.stage     = ShaderType::Compute;
	gvn.wave_size = 64u;
	for (uint32_t i = 0; i < 4u; ++i) {
		gvn.block_storage.push_back(std::make_unique<IR::Block>());
		gvn.block_storage.back()->id = i;
		gvn.blocks.push_back(gvn.block_storage.back().get());
	}
	auto* entry  = gvn.blocks[0];
	auto* then_b = gvn.blocks[1];
	auto* else_b = gvn.blocks[2];
	auto* merge  = gvn.blocks[3];
	entry->AddBranch(then_b);
	entry->AddBranch(else_b);
	then_b->AddBranch(merge);
	else_b->AddBranch(merge);
	entry->terminator.kind        = CFG::TerminatorKind::ConditionalBranch;
	entry->terminator.true_block  = then_b;
	entry->terminator.false_block = else_b;
	entry->terminator.merge_block = merge;
	then_b->terminator.kind       = CFG::TerminatorKind::Branch;
	then_b->terminator.true_block = merge;
	else_b->terminator.kind       = CFG::TerminatorKind::Branch;
	else_b->terminator.true_block = merge;
	merge->terminator.kind        = CFG::TerminatorKind::Return;

	auto& u0     = entry->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {0})});
	auto& cond   = entry->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&u0), IR::Value(0u)});
	entry->condition = IR::Value(&cond);
	auto& a      = entry->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(7u)});
	entry->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&a)});
	auto& f0     = entry->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&u0)});
	auto& r      = entry->AppendNewInst(IR::ValueOpcode::FPRecip32, {IR::Value(&f0)});
	auto& r_bits = entry->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&r)});
	auto& a_then = then_b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(7u)});
	auto& f_then = then_b->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&u0)});
	auto& r_then = then_b->AppendNewInst(IR::ValueOpcode::FPRecip32, {IR::Value(&f_then)});
	auto& only_then = then_b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(99u)});
	auto& a_else = else_b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(7u)});
	auto& only_else = else_b->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(99u)});
	auto& phi_sib = merge->AppendNewInst(IR::ValueOpcode::Phi, {}, static_cast<uint64_t>(IR::Type::U32));
	phi_sib.AddPhiOperand(then_b, IR::Value(&only_then));
	phi_sib.AddPhiOperand(else_b, IR::Value(&only_else));
	auto& phi_a = merge->AppendNewInst(IR::ValueOpcode::Phi, {}, static_cast<uint64_t>(IR::Type::U32));
	phi_a.AddPhiOperand(then_b, IR::Value(&a_then));
	phi_a.AddPhiOperand(else_b, IR::Value(&a_else));
	auto& a_merge = merge->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&u0), IR::Value(7u)});
	auto& rt_bits = then_b->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&r_then)});
	auto& phi_r   = merge->AppendNewInst(IR::ValueOpcode::Phi, {}, static_cast<uint64_t>(IR::Type::U32));
	phi_r.AddPhiOperand(then_b, IR::Value(&rt_bits));
	phi_r.AddPhiOperand(else_b, IR::Value(&r_bits));
	auto& g_out = merge->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&phi_a), IR::Value(&a_merge), IR::Value(&phi_sib), IR::Value(&phi_r)});
	merge->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&g_out), IR::Value(true)});

	IR::ConstantPropagationPass(gvn.blocks, 64u);
	Check(g_out.Arg(0).Resolve() == IR::Value(&a), "Dom-GVN did not fold diamond a_then/a_else to entry a");
	Check(g_out.Arg(1).Resolve() == IR::Value(&a), "Dom-GVN did not fold merge a_merge to entry a");
	Check(g_out.Arg(3).Resolve() == IR::Value(&r_bits), "Dom-GVN did not fold then FPRecip32 to entry r");
	Check(phi_sib.Arg(0).Resolve() == IR::Value(&only_then) &&
	          phi_sib.Arg(1).Resolve() == IR::Value(&only_else),
	      "Dom-GVN wrongly merged sibling non-dominating instructions");

	IR::Program fp;
	fp.stage     = ShaderType::Compute;
	fp.wave_size = 64u;
	fp.block_storage.push_back(std::make_unique<IR::Block>());
	auto* b            = fp.block_storage.back().get();
	b->id              = 0u;
	b->terminator.kind = CFG::TerminatorKind::Return;
	fp.blocks.push_back(b);

	auto& x = b->AppendNewInst(IR::ValueOpcode::LaneId);
	auto& y = b->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg {0})});
	auto& f = b->AppendNewInst(IR::ValueOpcode::BitCastF32U32, {IR::Value(&y)});

	IR::FPCompareFlags flush_flags {};
	flush_flags.flush_input_denorms = true;
	auto& fcmp = b->AppendNewInst(IR::ValueOpcode::FPOrdLessThan32, {IR::Value(&f), IR::Value::F32(1.0f)});
	fcmp.SetFlags(flush_flags);
	auto& fnot = b->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&fcmp)});
	auto& fsel = b->AppendNewInst(IR::ValueOpcode::SelectU32,
	                              {IR::Value(&fnot), IR::Value(11u), IR::Value(22u)});

	auto& bfe8    = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                 {IR::Value(&x), IR::Value(4u), IR::Value(8u)});
	auto& and_red = b->AppendNewInst(IR::ValueOpcode::BitwiseAnd32,
	                                 {IR::Value(&bfe8), IR::Value(0xffu)});
	auto& shr4    = b->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32,
	                                 {IR::Value(&y), IR::Value(4u)});
	auto& bfe_shr = b->AppendNewInst(IR::ValueOpcode::BitFieldUExtract,
	                                 {IR::Value(&shr4), IR::Value(2u), IR::Value(6u)});
	auto& sra0    = b->AppendNewInst(IR::ValueOpcode::ShiftRightArithmetic32,
	                                 {IR::Value(&x), IR::Value(0u)});
	auto& sra_neg = b->AppendNewInst(IR::ValueOpcode::ShiftRightArithmetic32,
	                                 {IR::Value(UINT32_MAX), IR::Value(&x)});
	auto& ult0    = b->AppendNewInst(IR::ValueOpcode::ULessThan32, {IR::Value(&x), IR::Value(0u)});
	auto& uge0    = b->AppendNewInst(IR::ValueOpcode::UGreaterThanEqual32, {IR::Value(&x), IR::Value(0u)});
	auto& ugt0    = b->AppendNewInst(IR::ValueOpcode::UGreaterThan32, {IR::Value(&x), IR::Value(0u)});
	auto& sel_ult = b->AppendNewInst(IR::ValueOpcode::SelectU32, {IR::Value(&ult0), IR::Value(1u), IR::Value(2u)});
	auto& sel_uge = b->AppendNewInst(IR::ValueOpcode::SelectU32, {IR::Value(&uge0), IR::Value(3u), IR::Value(4u)});
	auto& sel_ugt = b->AppendNewInst(IR::ValueOpcode::SelectU32, {IR::Value(&ugt0), IR::Value(5u), IR::Value(6u)});
	auto& umin1   = b->AppendNewInst(IR::ValueOpcode::UMin32, {IR::Value(&x), IR::Value(100u)});
	auto& umin2   = b->AppendNewInst(IR::ValueOpcode::UMin32, {IR::Value(&umin1), IR::Value(50u)});
	auto& flr1    = b->AppendNewInst(IR::ValueOpcode::FPFloor32, {IR::Value(&f)});
	auto& flr2    = b->AppendNewInst(IR::ValueOpcode::FPFloor32, {IR::Value(&flr1)});
	auto& u_flr2  = b->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&flr2)});
	auto& cvt42   = b->AppendNewInst(IR::ValueOpcode::ConvertF32U32, {IR::Value(42u)});
	auto& u_cvt42 = b->AppendNewInst(IR::ValueOpcode::BitCastU32F32, {IR::Value(&cvt42)});

	auto& out0 = b->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                              {IR::Value(&fsel), IR::Value(&and_red), IR::Value(&bfe_shr), IR::Value(&sra0)});
	auto& out1 = b->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                              {IR::Value(&sra_neg), IR::Value(&sel_ult), IR::Value(&sel_uge), IR::Value(&sel_ugt)});
	auto& out2 = b->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                              {IR::Value(&umin2), IR::Value(&u_flr2), IR::Value(&u_cvt42), IR::Value(0u)});
	b->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out0), IR::Value(true)});
	b->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out1), IR::Value(true)});
	b->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&out2), IR::Value(true)});

	IR::ConstantPropagationPass(fp.blocks, 64u);

	const auto* inv_fp = fsel.Arg(0).Resolve().TryInstruction();
	Check(inv_fp != nullptr && inv_fp->GetOpcode() == IR::ValueOpcode::FPUnordGreaterThanEqual32 &&
	          inv_fp->Flags<IR::FPCompareFlags>().flush_input_denorms,
	      "LogicalNot of FPOrdLessThan32 did not invert or lost flush_input_denorms");
	Check(out0.Arg(1).Resolve() == IR::Value(&bfe8), "redundant BitwiseAnd32 mask after BitFieldUExtract not removed");
	Check(bfe_shr.Arg(0).Resolve() == IR::Value(&y) && bfe_shr.Arg(1).Resolve() == IR::Value(6u),
	      "BitFieldUExtract(ShiftRightLogical32(y, 4), 2, 6) did not fold to offset 6");
	Check(out0.Arg(3).Resolve() == IR::Value(&x), "ShiftRightArithmetic32(x, 0) did not fold to x");
	Check(out1.Arg(0).Resolve() == IR::Value(UINT32_MAX),
	      "ShiftRightArithmetic32(UINT32_MAX, x) did not fold to UINT32_MAX");
	Check(out1.Arg(1).Resolve() == IR::Value(2u), "ULessThan32(x, 0) did not fold to false");
	Check(out1.Arg(2).Resolve() == IR::Value(3u), "UGreaterThanEqual32(x, 0) did not fold to true");
	const auto* neq_res = sel_ugt.Arg(0).Resolve().TryInstruction();
	Check(neq_res != nullptr && neq_res->GetOpcode() == IR::ValueOpcode::INotEqual32 &&
	          neq_res->Arg(0).Resolve() == IR::Value(&x) && neq_res->Arg(1).Resolve() == IR::Value(0u),
	      "UGreaterThan32(x, 0) did not fold to INotEqual32(x, 0)");
	Check(umin2.Arg(0).Resolve() == IR::Value(&x) && umin2.Arg(1).Resolve() == IR::Value(50u),
	      "UMin32(UMin32(x, 100), 50) did not reassociate to UMin32(x, 50)");
	Check(u_flr2.Arg(0).Resolve() == IR::Value(&flr1), "FPFloor32(FPFloor32(f)) did not collapse");
	Check(out2.Arg(2).Resolve() == IR::Value(std::bit_cast<uint32_t>(42.0f)),
	      "ConvertF32U32(42) did not fold to 42.0f");
}

}

int main() {
	TestMoveRelDestinationReadsExecOnce();
	TestConstantPropagationStress();
	TestUnreachableEqualityFold();
	TestSelectBoolReassocAndLocalCse();
	TestBitfieldMulDivAndFpFolds();
	TestDomGvnAndExtendedFolds();
	if (g_failures != 0u) {
		std::fprintf(stderr, "%s: %u checks failed\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
