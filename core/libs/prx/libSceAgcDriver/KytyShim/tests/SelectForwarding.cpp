#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/Block.h"
#include "graphics/shader/recompiler/ir/Value.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/SelectForwarding.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

namespace IR = Libs::Graphics::ShaderRecompiler::IR;
namespace CFG = Libs::Graphics::ShaderRecompiler::CFG;
namespace Decoder = Libs::Graphics::ShaderRecompiler::Decoder;
using Libs::Graphics::ShaderType;

constexpr const char* Name = "kyty_shim_select_forwarding";

uint32_t g_failures = 0;

void Check(bool value, const char* what) {
	if (value) return;
	if (g_failures++ < 16) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what);
}

uint32_t CountSelects(const IR::BlockList& blocks) {
	uint32_t count = 0;
	for (const auto* block: blocks) {
		for (const auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == IR::ValueOpcode::SelectU1 || op == IR::ValueOpcode::SelectU32 ||
			    op == IR::ValueOpcode::SelectF32 || op == IR::ValueOpcode::SelectF64) {
				++count;
			}
		}
	}
	return count;
}

void DestroyBlocks(std::vector<std::unique_ptr<IR::Block>>& storage) {
	for (auto it = storage.rbegin(); it != storage.rend(); ++it) {
		it->reset();
	}
}

void TestChainedGuardedSelectsForwarded() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& cond    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(1u), IR::Value(0u)});
	auto& a       = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(10u), IR::Value(2u)});
	auto& old_val = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(20u), IR::Value(3u)});
	auto& sel1    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(&a), IR::Value(&old_val)});
	auto& add2    = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel1), IR::Value(5u)});
	auto& sel2    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(&add2), IR::Value(&sel1)});
	auto& sink_vec = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&sel2), IR::Value(&sel2), IR::Value(&sel2), IR::Value(&sel2)});
	auto& sink = block->AppendNewInst(IR::ValueOpcode::SetAttribute,
	                                  {IR::Value(&sink_vec), IR::Value(true)});
	(void)sink;

	Check(CountSelects(blocks) == 2u, "expected 2 selects before forwarding");
	Check(IR::ForwardGuardedSelects(blocks) == 1u, "expected 1 select forwarded");
	IR::EliminateDeadCode(blocks);
	Check(CountSelects(blocks) == 1u, "expected intermediate select to be eliminated");
	Check(add2.Arg(0).Resolve() == IR::Value(&a), "expected guarded ALU to read true arm directly");
	Check(sel2.Arg(2).Resolve() == IR::Value(&old_val),
	      "expected outer select false arm to read inner false arm directly");
	DestroyBlocks(storage);
}

void TestNestedImpliedAndRefutedGuardsForwarded() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane    = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& cond1   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& cond2   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
	auto& cond3   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(2u)});
	auto& both12  = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond1), IR::Value(&cond2)});
	auto& both21  = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond2), IR::Value(&cond1)});
	auto& both13  = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond1), IR::Value(&cond3)});
	auto& not2    = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond2)});
	auto& else_g  = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&cond1), IR::Value(&not2)});
	auto& a       = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
	auto& b       = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
	auto& old_val = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(30u)});

	auto& sel_outer  = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                        {IR::Value(&cond1), IR::Value(&a), IR::Value(&old_val)});
	auto& shared_alu = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel_outer), IR::Value(5u)});
	auto& sel_inner1 = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                        {IR::Value(&both12), IR::Value(&shared_alu), IR::Value(&old_val)});
	auto& sel_inner2 = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                        {IR::Value(&both13), IR::Value(&shared_alu), IR::Value(&sel_inner1)});

	auto& sel_then = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                      {IR::Value(&both21), IR::Value(&b), IR::Value(&old_val)});
	auto& else_alu = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel_then), IR::Value(7u)});
	auto& sel_else = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                      {IR::Value(&else_g), IR::Value(&else_alu), IR::Value(&old_val)});

	auto& sel_narrow = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                        {IR::Value(&both12), IR::Value(&a), IR::Value(&b)});
	auto& sel_false  = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                        {IR::Value(&cond1), IR::Value(&old_val), IR::Value(&sel_narrow)});

	auto& sel_unsound_src = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                             {IR::Value(&both12), IR::Value(&a), IR::Value(&b)});
	auto& sel_unsound_use = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                             {IR::Value(&cond1), IR::Value(&sel_unsound_src), IR::Value(&old_val)});

	auto& vec = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&sel_inner2), IR::Value(&sel_else), IR::Value(&sel_false), IR::Value(&sel_unsound_use)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(true)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded == 3u, "expected 3 selects forwarded (nested common guard, refuted else, implied false arm)");
	Check(shared_alu.Arg(0).Resolve() == IR::Value(&a),
	      "expected common implied outer guard to forward true arm");
	Check(else_alu.Arg(0).Resolve() == IR::Value(&old_val),
	      "expected refuted else guard to forward false arm directly");
	Check(sel_false.Arg(2).Resolve() == IR::Value(&b),
	      "expected stronger-condition inner select in false arm to forward false arm");
	Check(sel_unsound_use.Arg(1).Resolve() == IR::Value(&sel_unsound_src),
	      "expected weaker outer guard NOT to forward stronger inner select");
	DestroyBlocks(storage);
}

void TestMismatchedGuardAndNonLaneLocalBlocked() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& cond1   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(1u), IR::Value(0u)});
	auto& cond2   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(2u), IR::Value(0u)});
	auto& a       = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(10u), IR::Value(2u)});
	auto& old_val = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(20u), IR::Value(3u)});
	auto& sel1    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond1), IR::Value(&a), IR::Value(&old_val)});
	auto& sel2    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond2), IR::Value(&sel1), IR::Value(&old_val)});
	auto& sel3    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond1), IR::Value(&a), IR::Value(&old_val)});
	auto& lane0   = block->AppendNewInst(IR::ValueOpcode::ReadFirstLane,
	                                     {IR::Value(&sel3), IR::Value(&cond1)});
	auto& sink_vec = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&sel2), IR::Value(&lane0), IR::Value(&sel2), IR::Value(&lane0)});
	auto& sink = block->AppendNewInst(IR::ValueOpcode::SetAttribute,
	                                  {IR::Value(&sink_vec), IR::Value(true)});
	(void)sink;

	Check(IR::ForwardGuardedSelects(blocks) == 0u, "expected 0 selects forwarded");
	IR::EliminateDeadCode(blocks);
	Check(CountSelects(blocks) == 3u, "expected mismatched-guard and non-lane-local selects kept");
	Check(sel2.Arg(1).Resolve() == IR::Value(&sel1),
	      "expected mismatched guard select not forwarded");
	Check(lane0.Arg(0).Resolve() == IR::Value(&sel3),
	      "expected non-lane-local consumer not forwarded");
	DestroyBlocks(storage);
}

void TestBranchConditionSelectPinned() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& cond = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(1u), IR::Value(0u)});
	auto& sel  = block->AppendNewInst(IR::ValueOpcode::SelectU1,
	                                  {IR::Value(&cond), IR::Value(true), IR::Value(false)});
	block->condition = IR::Value(&sel);

	Check(IR::ForwardGuardedSelects(blocks) == 0u, "expected pinned branch select not forwarded");
	Check(block->Instructions().size() == 2u, "expected branch condition instructions kept");
	Check(sel.GetOpcode() == IR::ValueOpcode::SelectU1,
	      "expected branch-condition select not invalidated");
	Check(block->condition.Resolve() == IR::Value(&sel),
	      "expected branch condition preserved");
	DestroyBlocks(storage);
}

void TestPinnedBranchConditionConsumerNotMiscompiled() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane    = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& cond    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& sel1    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&cond), IR::Value(1u), IR::Value(0u)});
	auto& cmp     = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&sel1), IR::Value(0u)});
	auto& sel2    = block->AppendNewInst(IR::ValueOpcode::SelectU1,
	                                     {IR::Value(&cond), IR::Value(&cmp), IR::Value(false)});
	auto& out_val = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&sel2), IR::Value(1u), IR::Value(0u)});
	auto& vec     = block->AppendNewInst(
	    IR::ValueOpcode::CompositeConstructU32x4,
	    {IR::Value(&out_val), IR::Value(&out_val), IR::Value(&out_val), IR::Value(&out_val)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(true)});
	block->condition = IR::Value(&cmp);

	Check(IR::ForwardGuardedSelects(blocks) == 0u,
	      "expected pinned branch condition consumer to block forwarding");
	Check(cmp.Arg(0).Resolve() == IR::Value(&sel1),
	      "expected pinned branch condition operand not rewritten");
	Check(sel1.GetOpcode() == IR::ValueOpcode::SelectU32,
	      "expected select feeding pinned branch condition not invalidated");
	DestroyBlocks(storage);
}

void TestSelectF64Forwarded() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& cond    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(1u), IR::Value(0u)});
	auto& a       = block->AppendNewInst(IR::ValueOpcode::BitCastF64U64, {IR::Value(uint64_t {1})});
	auto& old_val = block->AppendNewInst(IR::ValueOpcode::BitCastF64U64, {IR::Value(uint64_t {2})});
	auto& sel1    = block->AppendNewInst(IR::ValueOpcode::SelectF64,
	                                     {IR::Value(&cond), IR::Value(&a), IR::Value(&old_val)});
	auto& add2    = block->AppendNewInst(IR::ValueOpcode::FPAdd64, {IR::Value(&sel1), IR::Value(&a)});
	auto& sel2    = block->AppendNewInst(IR::ValueOpcode::SelectF64,
	                                     {IR::Value(&cond), IR::Value(&add2), IR::Value(&sel1)});
	auto& bits    = block->AppendNewInst(IR::ValueOpcode::BitCastU64F64, {IR::Value(&sel2)});
	auto& lo      = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64,
	                                     {IR::Value(&bits), IR::Value(0u)});
	block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&lo)});

	Check(IR::ForwardGuardedSelects(blocks) == 1u, "expected 1 SelectF64 forwarded");
	IR::EliminateDeadCode(blocks);
	Check(CountSelects(blocks) == 1u, "expected intermediate SelectF64 eliminated");
	Check(add2.Arg(0).Resolve() == IR::Value(&a), "expected FPAdd64 to read true arm directly");
	Check(sel2.Arg(2).Resolve() == IR::Value(&old_val),
	      "expected outer SelectF64 false arm to read inner false arm directly");
	DestroyBlocks(storage);
}

void TestDispatchBoundSelectsShareStrippedGuardAndForward() {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	Libs::Graphics::ShaderComputeInputInfo compute {};
	compute.wave_size                  = 64;
	compute.host_subgroup_size         = 64;
	compute.threads_num[0]             = 64;
	compute.threads_num[1]             = 1;
	compute.threads_num[2]             = 1;
	compute.thread_ids_num             = 1;
	compute.dispatch_thread_dimensions = true;
	const std::vector<uint32_t> code {
	    0x7d140080u,
	    0xbe90246au,
	    0x7d140081u,
	    0xbe92246au,
	    0x7e080280u,
	    0x4a080900u,
	    0x4a080900u,
	    0x4a080900u,
	    0x4a080900u,
	    0xbefe0410u,
	    0xe0780000u, 0x80020400u,
	    0xbf810000u,
	};
	std::vector<uint32_t> user(16, 0u);
	user[8]  = 0x10000u;
	user[9]  = 0u;
	user[10] = 4096u;
	user[11] = 0xfacu | (4u << 12u) | (1u << 24u) | (3u << 28u);
	Recompiler::CompileOptions options;
	options.stage              = Libs::Graphics::ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x5e1ec7u;
	options.dump_ir            = false;
	options.user_data          = user;
	options.input_info.compute = &compute;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const uint32_t forwarded = IR::ForwardGuardedSelects(translated.program.blocks);
	IR::EliminateDeadCode(translated.program.blocks);
	uint32_t body_ands = 0;
	for (size_t bi = 1; bi < translated.program.blocks.size(); ++bi) {
		for (const auto& inst: *translated.program.blocks[bi]) {
			if (inst.GetOpcode() == IR::ValueOpcode::LogicalAnd) ++body_ands;
		}
	}
	const uint32_t select_count = CountSelects(translated.program.blocks);
	Check(body_ands == 1u, "expected dispatch-bound strip to share 1 LogicalAnd across guarded selects");
	Check(forwarded >= 3u && select_count == 1u,
	      "expected shared stripped guard to unlock SelectForwarding");
	std::printf("%s: dispatch-bound select dedup: body_ands=%u forwarded=%u selects=%u\n", Name, body_ands,
	            forwarded, select_count);
}

void TestMaskedSelectPolarityAndIfElseCollapse() {
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};

		auto& lane      = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec      = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& cond      = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
		auto& not_cond  = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond)});
		auto& exec_if   = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&cond)});
		auto& exec_else = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&not_cond)});
		auto& v0        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
		auto& v1        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
		auto& v2        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(30u)});
		auto& init      = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(40u)});
		auto& r_if      = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&exec_if), IR::Value(&v1), IR::Value(&v0)});
		auto& r_final   = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&exec_else), IR::Value(&v2), IR::Value(&r_if)});
		auto& out       = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&exec), IR::Value(&r_final), IR::Value(&init)});
		block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&out)});

		const uint32_t replaced = IR::EliminateMaskedSelects(blocks);
		Check(replaced == 1u, "expected if/else double select to collapse 1 select");
		Check(r_final.Arg(2).Resolve() == IR::Value(&v1),
		      "expected r_if under negated exec_else and exec to collapse to true arm v1");
		Check(out.Arg(1).Resolve() == IR::Value(&r_final),
		      "expected r_final NOT to be replaced");
		DestroyBlocks(storage);
	}
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};

		auto& lane        = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec        = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& cond        = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
		auto& not_cond    = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond)});
		auto& exec_if     = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&cond)});
		auto& exec_else   = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&not_cond)});
		auto& v0          = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
		auto& v1          = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
		auto& init        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(30u)});
		auto& sel_if      = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                         {IR::Value(&exec_if), IR::Value(&v1), IR::Value(&v0)});
		auto& use_in_else = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel_if), IR::Value(7u)});
		auto& out         = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                         {IR::Value(&exec_else), IR::Value(&use_in_else), IR::Value(&init)});
		block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&out)});

		const uint32_t replaced = IR::EliminateMaskedSelects(blocks);
		Check(replaced == 1u, "expected refuted select inside else branch to collapse");
		Check(use_in_else.Arg(0).Resolve() == IR::Value(&v0),
		      "expected refuted sel_if inside else branch to resolve to false arm v0");
		DestroyBlocks(storage);
	}
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};

		auto& lane      = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec      = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& cond      = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
		auto& not_cond  = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond)});
		auto& exec_if   = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&cond)});
		auto& exec_else = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&not_cond)});
		auto& v0        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
		auto& v1        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
		auto& v2        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(30u)});
		auto& r_if      = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&exec_if), IR::Value(&v1), IR::Value(&v0)});
		auto& r_final   = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&exec_else), IR::Value(&v2), IR::Value(&r_if)});
		block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&r_final)});

		const uint32_t replaced = IR::EliminateMaskedSelects(blocks);
		Check(replaced == 0u, "expected unconditional if/else double select NOT to collapse");
		Check(r_final.Arg(2).Resolve() == IR::Value(&r_if),
		      "expected r_if preserved without outer exec demand");
		DestroyBlocks(storage);
	}
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};

		auto& lane      = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& cond      = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
		auto& not_cond  = block->AppendNewInst(IR::ValueOpcode::LogicalNot, {IR::Value(&cond)});
		auto& v0        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
		auto& v1        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
		auto& v2        = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(30u)});
		auto& sel_inner = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&cond), IR::Value(&v1), IR::Value(&v0)});
		auto& alu       = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel_inner), IR::Value(3u)});
		auto& sel_outer = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                       {IR::Value(&not_cond), IR::Value(&v2), IR::Value(&alu)});
		block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&sel_outer)});

		const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
		Check(forwarded == 1u, "expected LogicalNot false-arm guard to forward 1 select");
		Check(alu.Arg(0).Resolve() == IR::Value(&v1),
		      "expected alu inside LogicalNot false arm to read true arm v1 directly");
		DestroyBlocks(storage);
	}
}

void TestZeroSelectFastExit() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& add = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(1u), IR::Value(2u)});
	block->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&add)});
	Check(IR::ForwardGuardedSelects(blocks) == 0u, "expected 0 forwarded with no selects");
	DestroyBlocks(storage);
}

bool HasBarycentricBuiltin(const IR::BlockList& blocks) {
	for (const auto* block: blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::GetBuiltin && inst.Arg(0).IsImmediate() &&
			    inst.Arg(0).U32() == 0u) {
				return true;
			}
		}
	}
	return false;
}

void TestSetAttributeExecGuardForwardsBarycentric() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& exec = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& bary = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& val  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(7u)});
	auto& sel  = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                  {IR::Value(&exec), IR::Value(&val), IR::Value(&bary)});
	auto& vec  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                  {IR::Value(&sel), IR::Value(&sel), IR::Value(&sel), IR::Value(&sel)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&exec)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected SetAttribute exec guard to forward select");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric builtin to be eliminated after SetAttribute forwarding");
	DestroyBlocks(storage);
}

void TestImageReadAndWriteForwardThroughMakeImageAddress() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& exec = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& bary = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& coord = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
	auto& sel   = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                   {IR::Value(&exec), IR::Value(&coord), IR::Value(&bary)});
	auto& img   = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
	                                   {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& addr  = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
	                                   {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& tex   = block->AppendNewInst(IR::ValueOpcode::ImageRead,
	                                   {IR::Value(&img), IR::Value(&addr), IR::Value(&exec)});
	block->AppendNewInst(IR::ValueOpcode::ImageWrite,
	                     {IR::Value(&img), IR::Value(&addr), IR::Value(&tex), IR::Value(&exec)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected ImageRead/ImageWrite via MakeImageAddress to forward select");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric builtin eliminated for ImageRead/Write");
	DestroyBlocks(storage);
}

void TestAcyclicPhiGuardForwardsBarycentric() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	auto entry  = std::make_unique<IR::Block>();
	auto then_b = std::make_unique<IR::Block>();
	auto else_b = std::make_unique<IR::Block>();
	auto merge  = std::make_unique<IR::Block>();
	auto* e = entry.get();
	auto* t = then_b.get();
	auto* f = else_b.get();
	auto* m = merge.get();
	e->AddBranch(t);
	e->AddBranch(f);
	t->AddBranch(m);
	f->AddBranch(m);
	storage.push_back(std::move(entry));
	storage.push_back(std::move(then_b));
	storage.push_back(std::move(else_b));
	storage.push_back(std::move(merge));
	IR::BlockList blocks {e, t, f, m};

	auto& lane   = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& cond   = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& bary   = e->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& exec_t = t->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
	auto& val_t  = t->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
	auto& sel_t  = t->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                {IR::Value(&exec_t), IR::Value(&val_t), IR::Value(&bary)});
	auto& exec_f = f->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(2u)});
	auto& val_f  = f->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
	auto& sel_f  = f->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                {IR::Value(&exec_f), IR::Value(&val_f), IR::Value(&bary)});
	e->condition = IR::Value(&cond);

	auto& exec_phi = m->AppendNewInst(IR::ValueOpcode::Phi, {});
	exec_phi.SetFlags(IR::Type::U1);
	exec_phi.AddPhiOperand(t, IR::Value(&exec_t));
	exec_phi.AddPhiOperand(f, IR::Value(&exec_f));

	auto& val_phi = m->AppendNewInst(IR::ValueOpcode::Phi, {});
	val_phi.SetFlags(IR::Type::U32);
	val_phi.AddPhiOperand(t, IR::Value(&sel_t));
	val_phi.AddPhiOperand(f, IR::Value(&sel_f));

	auto& vec = m->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                             {IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi)});
	m->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&exec_phi)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 2u, "expected acyclic merge Phi to forward both branch selects");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric builtin eliminated across acyclic Phi");
	DestroyBlocks(storage);
}

void TestLoopPhiDeadFeedbackCycleEliminated() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	auto entry  = std::make_unique<IR::Block>();
	auto header = std::make_unique<IR::Block>();
	auto exit_b = std::make_unique<IR::Block>();
	auto* e = entry.get();
	auto* h = header.get();
	auto* x = exit_b.get();
	e->AddBranch(h);
	h->AddBranch(h);
	h->AddBranch(x);
	storage.push_back(std::move(entry));
	storage.push_back(std::move(header));
	storage.push_back(std::move(exit_b));
	IR::BlockList blocks {e, h, x};

	auto& lane    = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& exec    = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& bary    = e->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& new_val = h->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(5u)});

	auto& g_phi = h->AppendNewInst(IR::ValueOpcode::Phi, {});
	g_phi.SetFlags(IR::Type::U1);
	g_phi.AddPhiOperand(e, IR::Value(&exec));
	g_phi.AddPhiOperand(h, IR::Value(&exec));
	auto& v_phi = h->AppendNewInst(IR::ValueOpcode::Phi, {});
	v_phi.SetFlags(IR::Type::U32);
	auto& sel = h->AppendNewInst(IR::ValueOpcode::SelectU32,
	                             {IR::Value(&g_phi), IR::Value(&new_val), IR::Value(&v_phi)});
	v_phi.AddPhiOperand(e, IR::Value(&bary));
	v_phi.AddPhiOperand(h, IR::Value(&sel));
	h->condition = IR::Value(&exec);

	auto& vec = x->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                             {IR::Value(&sel), IR::Value(&sel), IR::Value(&sel), IR::Value(&sel)});
	x->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&g_phi)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected loop feedback cycle select consumer to be forwarded");
	Check(!HasBarycentricBuiltin(blocks), "expected dead loop Phi feedback cycle and barycentric builtin eliminated");
	DestroyBlocks(storage);
}

void TestImageSampleRawBlocksForwarding() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane    = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& exec    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& old_val = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& coord   = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
	auto& sel     = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&exec), IR::Value(&coord), IR::Value(&old_val)});
	auto& img     = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
	                                     {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& samp    = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
	                                     {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& addr    = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
	                                     {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& tex     = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
	                                     {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&exec)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&exec)});

	Check(IR::ForwardGuardedSelects(blocks) == 0u, "expected ImageSampleRaw NOT to forward select");
	Check(HasBarycentricBuiltin(blocks), "expected ImageSampleRaw helper-lane operand preserved");
	DestroyBlocks(storage);
}

void TestLoopPhiVaryingGuardSoundness() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	auto entry  = std::make_unique<IR::Block>();
	auto header = std::make_unique<IR::Block>();
	auto* e = entry.get();
	auto* h = header.get();
	e->AddBranch(h);
	h->AddBranch(h);
	storage.push_back(std::move(entry));
	storage.push_back(std::move(header));
	IR::BlockList blocks {e, h};

	auto& lane    = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& entry_g = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(3u)});
	auto& entry_e = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(4u)});
	auto& a       = e->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(1u)});
	auto& b       = e->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& sel_ini = e->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                 {IR::Value(&entry_g), IR::Value(&a), IR::Value(&b)});
	auto& new_val = h->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(9u)});
	auto& g_phi   = h->AppendNewInst(IR::ValueOpcode::Phi, {});
	g_phi.SetFlags(IR::Type::U1);
	g_phi.AddPhiOperand(e, IR::Value(&entry_e));
	g_phi.AddPhiOperand(h, IR::Value(true));
	auto& v_phi = h->AppendNewInst(IR::ValueOpcode::Phi, {});
	v_phi.SetFlags(IR::Type::U32);
	auto& latch_sel = h->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                   {IR::Value(&g_phi), IR::Value(&new_val), IR::Value(&v_phi)});
	v_phi.AddPhiOperand(e, IR::Value(&sel_ini));
	v_phi.AddPhiOperand(h, IR::Value(&latch_sel));
	auto& vec = h->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                             {IR::Value(&v_phi), IR::Value(&v_phi), IR::Value(&v_phi), IR::Value(&v_phi)});
	h->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&g_phi)});

	(void)IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(HasBarycentricBuiltin(blocks), "expected varying loop guard Phi NOT to drop false entry arm b");
	DestroyBlocks(storage);
}

void TestNonDominatingGuardBlockedAcrossPhi() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	auto entry  = std::make_unique<IR::Block>();
	auto header = std::make_unique<IR::Block>();
	auto body   = std::make_unique<IR::Block>();
	auto* e = entry.get();
	auto* h = header.get();
	auto* b_blk = body.get();
	e->AddBranch(h);
	h->AddBranch(b_blk);
	b_blk->AddBranch(h);
	storage.push_back(std::move(entry));
	storage.push_back(std::move(header));
	storage.push_back(std::move(body));
	IR::BlockList blocks {e, h, b_blk};

	auto& lane    = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& g_entry = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& a       = e->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
	auto& bary    = e->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& sel_ini = e->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                 {IR::Value(&g_entry), IR::Value(&a), IR::Value(&bary)});
	auto& val_phi = h->AppendNewInst(IR::ValueOpcode::Phi, {});
	val_phi.SetFlags(IR::Type::U32);
	auto& b_next  = b_blk->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&val_phi), IR::Value(1u)});
	val_phi.AddPhiOperand(e, IR::Value(&sel_ini));
	val_phi.AddPhiOperand(b_blk, IR::Value(&b_next));
	auto& g_extra = b_blk->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
	auto& g_body  = b_blk->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&g_entry), IR::Value(&g_extra)});
	auto& vec = b_blk->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                 {IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi)});
	b_blk->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&g_body)});

	Check(IR::ForwardGuardedSelects(blocks) == 0u,
	      "expected body-defined non-dominating guard NOT to propagate into loop-header Phi");
	IR::EliminateDeadCode(blocks);
	Check(HasBarycentricBuiltin(blocks), "expected non-dominating guard NOT to propagate through Phi");
	DestroyBlocks(storage);
}

void TestLogicalOrWqmImplicationForwardsBarycentric() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& src_lo = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
	auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(&src_lo), IR::Value(0u)});
	auto& src_e  = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&src64), IR::Value(0u)});
	auto& src_sh = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&src_e), IR::Value(&lane)});
	auto& src_bt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&src_sh), IR::Value(1u)});
	auto& exec   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&src_bt), IR::Value(0u)});
	auto& wqm64  = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
	auto& wqm_e  = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqm64), IR::Value(0u)});
	auto& wqm_sh = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&wqm_e), IR::Value(&lane)});
	auto& wqm_bt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&wqm_sh), IR::Value(1u)});
	auto& wqmb   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&wqm_bt), IR::Value(0u)});
	auto& wqm    = block->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(&exec), IR::Value(&wqmb)});
	auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& val    = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(7u)});
	auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&wqm), IR::Value(&val), IR::Value(&bary)});
	auto& vec    = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                    {IR::Value(&sel), IR::Value(&sel), IR::Value(&sel), IR::Value(&sel)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&exec)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected WQM LogicalOr implication to forward select");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric eliminated under WQM LogicalOr");
	DestroyBlocks(storage);
}

void TestLogicalAndFeedingBallotForwardsBarycentric() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto*         block = storage.back().get();
	IR::BlockList blocks {block};

	auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& exec   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& val    = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(5u)});
	auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&exec), IR::Value(&val), IR::Value(&bary)});
	auto& cmp    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&sel), IR::Value(0u)});
	auto& masked = block->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&exec), IR::Value(&cmp)});
	auto& ballot = block->AppendNewInst(IR::ValueOpcode::Ballot, {IR::Value(&masked)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&ballot), IR::Value(true)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected LogicalAnd sibling guard to forward select into Ballot");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric eliminated through LogicalAnd->Ballot");
	DestroyBlocks(storage);
}

void TestWqmImplicitLodImageSampleForwardsAndRejectsNarrowerExec() {
	auto run = [](bool use_wqm_in_select, bool wave64, bool use_or_same_src, bool unguarded_consumer,
	              const char* label, bool expect_forward) {
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto* block = storage.back().get();
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = wave64 ? 64u : 32u;
		program.blocks.push_back(block);

		auto make_bit = [&](IR::Value mask64, IR::Inst& lane_inst) -> IR::Inst& {
			IR::Inst* word = &block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {mask64, IR::Value(0u)});
			if (wave64) {
				auto& hi  = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {mask64, IR::Value(1u)});
				auto& cmp = block->AppendNewInst(IR::ValueOpcode::ULessThan32, {IR::Value(&lane_inst), IR::Value(32u)});
				word = &block->AppendNewInst(IR::ValueOpcode::SelectU32, {IR::Value(&cmp), IR::Value(word), IR::Value(&hi)});
			}
			auto& sh_amt = wave64 ? block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane_inst), IR::Value(31u)})
			                      : lane_inst;
			auto& sh     = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(word), IR::Value(&sh_amt)});
			auto& bit    = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&sh), IR::Value(1u)});
			return block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&bit), IR::Value(0u)});
		};
		auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& u_lo   = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
		auto& u_hi   = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(1))});
		auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(&u_lo), IR::Value(&u_hi)});
		auto& src_b  = make_bit(IR::Value(&src64), lane);
		auto& wqmu64 = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
		auto& wqmb   = make_bit(IR::Value(&wqmu64), lane);
		IR::Inst& wqm = use_or_same_src
		                    ? block->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(&src_b), IR::Value(&wqmb)})
		                    : wqmb;
		auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
		auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                    {IR::Value(use_wqm_in_select ? &wqm : &src_b), IR::Value(&coord), IR::Value(&bary)});
		auto& img    = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp   = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr   = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& tex    = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
		                                    {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&wqm)});
		block->AppendNewInst(IR::ValueOpcode::SetAttribute,
		                     {IR::Value(&tex), unguarded_consumer ? IR::Value(true) : IR::Value(&wqm)});

		const uint32_t forwarded = IR::ForwardGuardedSelects(program);
		IR::EliminateDeadCode(program.blocks);
		if (expect_forward) {
			Check(forwarded >= 1u, label);
			Check(program.wqm_quad_lanes, label);
			Check(!HasBarycentricBuiltin(program.blocks), label);
		} else {
			Check(forwarded == 0u, label);
			Check(!program.wqm_quad_lanes, label);
			Check(HasBarycentricBuiltin(program.blocks), label);
		}
		program.blocks.clear();
		DestroyBlocks(storage);
	};
	run(true, false, false, false, "expected wave32 WQM implicit-LOD ImageSampleRaw to forward matching WQM select", true);
	run(true, true, true, false, "expected wave64 WQM||src implicit-LOD ImageSampleRaw to forward matching select", true);
	run(false, false, true, false, "expected WQM implicit-LOD ImageSampleRaw NOT to forward narrower non-WQM select", false);
	run(true, false, false, true, "expected unguarded ImageSampleRaw consumer NOT to forward WQM select", false);
}

void TestProgramOverloadImageSampleRaw() {
	auto run = [](ShaderType stage, uint32_t sample_flags, bool expect_forward, const char* label) {
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto* block = storage.back().get();
		IR::Program program;
		program.stage = stage;
		program.blocks.push_back(block);
		IR::MemoryInfo mem {};
		mem.image_sample_flags = sample_flags;
		program.memory_info.push_back(mem);

		auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
		auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                    {IR::Value(&exec), IR::Value(&coord), IR::Value(&bary)});
		auto& img    = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp   = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr   = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& tex    = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
		                                    {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&exec)});
		IR::MemoryFlags mf {};
		mf.index = 0u;
		tex.SetFlags(mf);
		block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&exec)});

		const uint32_t forwarded = IR::ForwardGuardedSelects(program);
		IR::EliminateDeadCode(program.blocks);
		if (expect_forward) {
			Check(forwarded >= 1u, label);
			Check(!HasBarycentricBuiltin(program.blocks), label);
		} else {
			Check(forwarded == 0u, label);
			Check(HasBarycentricBuiltin(program.blocks), label);
		}
		program.blocks.clear();
		DestroyBlocks(storage);
	};
	run(ShaderType::Pixel, Decoder::ImageSampleFlagLevelZero, true, "pixel LevelZero ImageSampleRaw forwards");
	run(ShaderType::Pixel, Decoder::ImageSampleFlagLod, false, "pixel Lod ImageSampleRaw blocked");
	run(ShaderType::Pixel, Decoder::ImageSampleFlagDerivative, false, "pixel Derivative ImageSampleRaw blocked");
	run(ShaderType::Pixel, 0u, false, "pixel implicit-LOD ImageSampleRaw blocked");
	run(ShaderType::Compute, Decoder::ImageSampleFlagLevelZero, true, "compute LevelZero ImageSampleRaw forwards");
}

void TestImageAtomicAndGatherForwarding() {
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};
		auto& lane  = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec  = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& bary  = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(2u)});
		auto& sel   = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                   {IR::Value(&exec), IR::Value(&coord), IR::Value(&bary)});
		auto& img   = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                   {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr  = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                   {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		block->AppendNewInst(IR::ValueOpcode::ImageAtomicIAdd32,
		                     {IR::Value(&img), IR::Value(&addr), IR::Value(1u), IR::Value(&exec)});
		const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
		IR::EliminateDeadCode(blocks);
		Check(forwarded >= 1u && !HasBarycentricBuiltin(blocks), "ImageAtomicIAdd32 forwards under exec");
		DestroyBlocks(storage);
	}
	{
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto*         block = storage.back().get();
		IR::BlockList blocks {block};
		auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& exec   = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(2u)});
		auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                    {IR::Value(&exec), IR::Value(&coord), IR::Value(&bary)});
		auto& img    = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp   = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr   = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& gather = block->AppendNewInst(IR::ValueOpcode::ImageGatherRaw,
		                                    {IR::Value(&img), IR::Value(&samp), IR::Value(&addr),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(&exec)});
		block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&gather), IR::Value(&exec)});
		const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
		IR::EliminateDeadCode(blocks);
		Check(forwarded >= 1u && !HasBarycentricBuiltin(blocks), "ImageGatherRaw forwards address under exec");
		DestroyBlocks(storage);
	}
}

void TestNegativeWqmPatternsBlocked() {
	auto run = [](int kind, const char* label) {
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto* block = storage.back().get();
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = (kind == 5 || kind == 7 || kind == 8 || kind == 10) ? 64u : 32u;
		if (kind == 10) {
			IR::ExportInfo exp {};
			exp.kind = IR::ExportTargetKind::Mrt;
			exp.vm   = true;
			program.export_info.push_back(exp);
		}
		program.blocks.push_back(block);
		auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& u_lo   = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
		auto& u_hi   = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(1))});
		auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64,
		                                    {kind == 1 ? IR::Value(&lane) : IR::Value(&u_lo), IR::Value(&u_hi)});
		auto& wqmu64 = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
		auto& other  = block->AppendNewInst(IR::ValueOpcode::WqmU64,
		                                    {IR::Value(&block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64,
		                                                                     {IR::Value(&u_hi), IR::Value(&u_lo)}))});
		auto& lo     = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqmu64), IR::Value(0u)});
		auto& hi     = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64,
		                                    {kind == 5 ? IR::Value(&other) : IR::Value(&wqmu64), IR::Value(1u)});
		auto& cmp    = block->AppendNewInst(IR::ValueOpcode::ULessThan32, {IR::Value(&lane), IR::Value(32u)});
		IR::Inst* word = (kind == 5 || kind == 7 || kind == 10 || kind == 11)
		                     ? &block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                             {IR::Value(&cmp), IR::Value(&lo), IR::Value(&hi)})
		                     : &lo;
		auto& sh_amt = (kind == 7)
		                   ? lane
		                   : block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
		auto& sh     = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32,
		                                    {IR::Value(word), kind == 3 ? IR::Value(1u) : IR::Value(&sh_amt)});
		auto& bit    = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32,
		                                    {IR::Value(&sh), IR::Value(kind == 2 ? 3u : 1u)});
		auto& wqmb   = block->AppendNewInst(IR::ValueOpcode::INotEqual32,
		                                    {IR::Value(&bit), IR::Value(kind == 4 ? 1u : 0u)});
		auto& div    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(5u)});
		auto& src_lo_w = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&src64), IR::Value(0u)});
		auto& src_hi_w = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&src64), IR::Value(1u)});
		auto& src_word = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                      {IR::Value(&cmp), IR::Value(&src_lo_w), IR::Value(&src_hi_w)});
		auto& src_sh_amt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
		auto& src_sh   = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32,
		                                      {IR::Value(&src_word), IR::Value(&src_sh_amt)});
		auto& src_bt   = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&src_sh), IR::Value(1u)});
		auto& src_wide = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&src_bt), IR::Value(0u)});
		IR::Inst& wqm = kind == 0
		                    ? block->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(&div), IR::Value(&wqmb)})
		                    : (kind == 6 || kind == 10)
		                          ? block->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(&wqmb), IR::Value(&src_wide)})
		                          : wqmb;
		auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
		auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                    {IR::Value(&wqm), IR::Value(&coord), IR::Value(&bary)});
		auto& img    = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp   = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr   = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& tex    = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
		                                    {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&wqm)});
		auto& out_exp  = block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&wqm)});
		if (kind == 10) {
			out_exp.SetFlags(IR::ExportFlags {.index = 0u});
		}
		const uint32_t forwarded = kind == 9 ? IR::ForwardGuardedSelects(program.blocks)
		                                     : IR::ForwardGuardedSelects(program);
		Check(forwarded == 0u, label);
		Check(!program.wqm_quad_lanes, label);
		Check(HasBarycentricBuiltin(program.blocks), label);
		program.blocks.clear();
		DestroyBlocks(storage);
	};
	run(0, "divergent LogicalOr with WQM blocked");
	run(1, "lane-varying WqmU64 source blocked");
	run(2, "non-1u BitwiseAnd32 mask blocked");
	run(3, "wrong ShiftRightLogical32 shift blocked");
	run(4, "non-0u INotEqual32 compare blocked");
	run(5, "mismatched wave64 SelectU32 halves blocked");
	run(6, "width-mismatched 32-bit WQM OR 64-bit src blocked");
	run(7, "unmasked wide ShiftRightLogical32 blocked");
	run(8, "narrow WQM mask on wave64 blocked");
	run(9, "WQM implicit-LOD with null program blocked");
	run(10, "LogicalOr WQM with pixel_valid_mask blocked");
	run(11, "wide WQM mask on wave32 blocked");
}

void TestWqmSharedDagBudgetBounded() {
	auto run = [](bool dag_outer, const char* label) {
		std::vector<std::unique_ptr<IR::Block>> storage;
		storage.push_back(std::make_unique<IR::Block>());
		auto* block = storage.back().get();
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = 32u;
		program.blocks.push_back(block);

		auto& lane = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& u0   = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
		IR::Inst* dag_word = &u0;
		if (!dag_outer) {
			for (uint32_t i = 0; i < 20u; ++i) {
				dag_word = &block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32,
				                                 {IR::Value(dag_word), IR::Value(dag_word)});
			}
		}
		auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(dag_word), IR::Value(0u)});
		auto& wqmu64 = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
		auto& lo     = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqmu64), IR::Value(0u)});
		auto& sh_amt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
		auto& sh     = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&lo), IR::Value(&sh_amt)});
		auto& bit    = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&sh), IR::Value(1u)});
		IR::Inst* wqm = &block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&bit), IR::Value(0u)});
		if (dag_outer) {
			for (uint32_t i = 0; i < 20u; ++i) {
				wqm = &block->AppendNewInst(IR::ValueOpcode::LogicalOr, {IR::Value(wqm), IR::Value(wqm)});
			}
		}
		auto& bary  = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
		auto& sel   = block->AppendNewInst(IR::ValueOpcode::SelectU32, {IR::Value(wqm), IR::Value(&coord), IR::Value(&bary)});
		auto& img   = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                   {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp  = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                   {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr  = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                   {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                    IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& tex   = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
		                                   {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(wqm)});
		block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(wqm)});

		Check(IR::ForwardGuardedSelects(program) == 0u, label);
		Check(!program.wqm_quad_lanes, label);
		Check(HasBarycentricBuiltin(program.blocks), label);
		program.blocks.clear();
		DestroyBlocks(storage);
	};
	run(true, "20-level outer LogicalOr WQM shared DAG stops within budget");
	run(false, "20-level inner BitwiseAnd32 mask shared DAG stops within budget");
}

void TestLogicalAndGuardPropagatesAcrossPhi() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	auto entry  = std::make_unique<IR::Block>();
	auto then_b = std::make_unique<IR::Block>();
	auto else_b = std::make_unique<IR::Block>();
	auto merge  = std::make_unique<IR::Block>();
	auto* e = entry.get();
	auto* t = then_b.get();
	auto* f = else_b.get();
	auto* m = merge.get();
	e->AddBranch(t);
	e->AddBranch(f);
	t->AddBranch(m);
	f->AddBranch(m);
	storage.push_back(std::move(entry));
	storage.push_back(std::move(then_b));
	storage.push_back(std::move(else_b));
	storage.push_back(std::move(merge));
	IR::BlockList blocks {e, t, f, m};

	auto& lane  = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& a     = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
	auto& b     = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(1u)});
	auto& guard = e->AppendNewInst(IR::ValueOpcode::LogicalAnd, {IR::Value(&a), IR::Value(&b)});
	auto& bary  = e->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& val_t = t->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(10u)});
	auto& sel_t = t->AppendNewInst(IR::ValueOpcode::SelectU32,
	                               {IR::Value(&guard), IR::Value(&val_t), IR::Value(&bary)});
	auto& val_f = f->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(20u)});
	e->condition = IR::Value(&a);

	auto& val_phi = m->AppendNewInst(IR::ValueOpcode::Phi, {});
	val_phi.SetFlags(IR::Type::U32);
	val_phi.AddPhiOperand(t, IR::Value(&sel_t));
	val_phi.AddPhiOperand(f, IR::Value(&val_f));
	auto& vec = m->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                             {IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi), IR::Value(&val_phi)});
	m->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&guard)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(blocks);
	IR::EliminateDeadCode(blocks);
	Check(forwarded >= 1u, "expected LogicalAnd guard strictly dominating Phi to forward select");
	Check(!HasBarycentricBuiltin(blocks), "expected dead barycentric eliminated across LogicalAnd-guarded Phi");
	DestroyBlocks(storage);
}

void TestMultiUseMixedWqmPropagatesQuadLanes() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto* block = storage.back().get();
	IR::Program program;
	program.stage     = ShaderType::Pixel;
	program.wave_size = 32u;
	program.blocks.push_back(block);

	auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& u0     = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
	auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(&u0), IR::Value(0u)});
	auto& wqmu64 = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
	auto& lo     = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqmu64), IR::Value(0u)});
	auto& sh_amt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
	auto& sh     = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&lo), IR::Value(&sh_amt)});
	auto& bit    = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&sh), IR::Value(1u)});
	auto& wqm    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&bit), IR::Value(0u)});
	auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
	auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&wqm), IR::Value(&coord), IR::Value(&bary)});
	auto& shared = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&sel), IR::Value(1u)});
	auto& non_wqm = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                     {IR::Value(&wqm), IR::Value(&shared), IR::Value(0u)});
	auto& vec     = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU32x4,
	                                     {IR::Value(&non_wqm), IR::Value(&non_wqm),
	                                      IR::Value(&non_wqm), IR::Value(&non_wqm)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&vec), IR::Value(&wqm)});
	auto& img     = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
	                                     {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& samp    = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
	                                     {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& addr    = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
	                                     {IR::Value(&shared), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                      IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& tex     = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
	                                     {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&wqm)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&wqm)});

	const uint32_t forwarded = IR::ForwardGuardedSelects(program);
	IR::EliminateDeadCode(program.blocks);
	Check(forwarded >= 1u, "expected multi-use mixed WQM select to forward");
	Check(program.wqm_quad_lanes, "expected multi-use mixed WQM forwarding to set wqm_quad_lanes");
	Check(!HasBarycentricBuiltin(program.blocks), "expected dead barycentric eliminated in mixed WQM test");
	program.blocks.clear();
	DestroyBlocks(storage);
}

void TestDivergentCfgWqmBlocked() {
	auto run = [](int mode, const char* label) {
		std::vector<std::unique_ptr<IR::Block>> storage;
		auto entry  = std::make_unique<IR::Block>();
		auto blk1   = std::make_unique<IR::Block>();
		auto blk2   = std::make_unique<IR::Block>();
		auto merge  = std::make_unique<IR::Block>();
		auto* e = entry.get();
		auto* b1 = blk1.get();
		auto* b2 = blk2.get();
		auto* m = merge.get();
		IR::Program program;
		program.stage     = ShaderType::Pixel;
		program.wave_size = 32u;

		auto& lane = e->AppendNewInst(IR::ValueOpcode::LaneId, {});
		auto& cond = e->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&lane), IR::Value(0u)});
		auto& u0   = e->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
		IR::Block* wqm_block = nullptr;
		if (mode == 0 || mode == 1) {
			e->terminator.kind = CFG::TerminatorKind::ConditionalBranch;
			e->condition       = IR::Value(&cond);
			e->AddBranch(b1);
			e->AddBranch(b2);
			b1->terminator.kind = CFG::TerminatorKind::Branch;
			b2->terminator.kind = CFG::TerminatorKind::Branch;
			b1->AddBranch(m);
			b2->AddBranch(m);
			program.blocks = {e, b1, b2, m};
			wqm_block = mode == 0 ? b1 : m;
		} else if (mode == 2) {
			e->terminator.kind = CFG::TerminatorKind::Branch;
			e->AddBranch(b1);
			b1->terminator.loop_header = true;
			b1->terminator.kind        = CFG::TerminatorKind::Branch;
			b1->AddBranch(b1);
			program.blocks = {e, b1};
			wqm_block = b1;
		} else {
			e->terminator.kind = CFG::TerminatorKind::Branch;
			e->AddBranch(b1);
			b1->terminator.loop_header = true;
			b1->terminator.kind        = CFG::TerminatorKind::ConditionalBranch;
			b1->condition              = IR::Value(&cond);
			b1->AddBranch(b1);
			b1->AddBranch(m);
			program.blocks = {e, b1, m};
			wqm_block = m;
		}

		auto& inner_src = e->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(&u0), IR::Value(0u)});
		auto& src64 = mode == 3
		                  ? b1->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&inner_src)})
		                  : inner_src;
		auto& wqmu64 = wqm_block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
		auto& lo     = wqm_block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqmu64), IR::Value(0u)});
		auto& sh_amt = wqm_block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
		auto& sh     = wqm_block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&lo), IR::Value(&sh_amt)});
		auto& bit    = wqm_block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&sh), IR::Value(1u)});
		auto& wqm    = wqm_block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&bit), IR::Value(0u)});
		auto& bary   = wqm_block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
		auto& coord  = wqm_block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
		auto& sel    = wqm_block->AppendNewInst(IR::ValueOpcode::SelectU32,
		                                        {IR::Value(&wqm), IR::Value(&coord), IR::Value(&bary)});
		auto& img    = wqm_block->AppendNewInst(IR::ValueOpcode::GetImageResource,
		                                        {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                         IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& samp   = wqm_block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
		                                        {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& addr   = wqm_block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
		                                        {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                         IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
		                                         IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
		auto& tex    = wqm_block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
		                                        {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&wqm)});
		wqm_block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&wqm)});

		storage.push_back(std::move(entry));
		storage.push_back(std::move(blk1));
		storage.push_back(std::move(blk2));
		storage.push_back(std::move(merge));

		Check(IR::ForwardGuardedSelects(program) == 0u, label);
		Check(!program.wqm_quad_lanes, label);
		Check(HasBarycentricBuiltin(program.blocks), label);
		program.blocks.clear();
		DestroyBlocks(storage);
	};
	run(0, "WqmU64 in then-branch blocked");
	run(1, "WqmU64 in merge block blocked");
	run(2, "WqmU64 in loop header blocked");
	run(3, "inner WqmU64 in non-uniform block blocked");
}

void TestAllowWqmQuadFalseBlocked() {
	std::vector<std::unique_ptr<IR::Block>> storage;
	storage.push_back(std::make_unique<IR::Block>());
	auto* block = storage.back().get();
	IR::Program program;
	program.stage     = ShaderType::Pixel;
	program.wave_size = 32u;
	program.blocks.push_back(block);

	auto& lane   = block->AppendNewInst(IR::ValueOpcode::LaneId, {});
	auto& u0     = block->AppendNewInst(IR::ValueOpcode::GetUserData, {IR::Value(IR::ScalarReg(0))});
	auto& src64  = block->AppendNewInst(IR::ValueOpcode::CompositeConstructU64, {IR::Value(&u0), IR::Value(0u)});
	auto& wqmu64 = block->AppendNewInst(IR::ValueOpcode::WqmU64, {IR::Value(&src64)});
	auto& lo     = block->AppendNewInst(IR::ValueOpcode::CompositeExtractU64, {IR::Value(&wqmu64), IR::Value(0u)});
	auto& sh_amt = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&lane), IR::Value(31u)});
	auto& sh     = block->AppendNewInst(IR::ValueOpcode::ShiftRightLogical32, {IR::Value(&lo), IR::Value(&sh_amt)});
	auto& bit    = block->AppendNewInst(IR::ValueOpcode::BitwiseAnd32, {IR::Value(&sh), IR::Value(1u)});
	auto& wqm    = block->AppendNewInst(IR::ValueOpcode::INotEqual32, {IR::Value(&bit), IR::Value(0u)});
	auto& bary   = block->AppendNewInst(IR::ValueOpcode::GetBuiltin, {IR::Value(0u), IR::Value(0u)});
	auto& coord  = block->AppendNewInst(IR::ValueOpcode::IAdd32, {IR::Value(&lane), IR::Value(3u)});
	auto& sel    = block->AppendNewInst(IR::ValueOpcode::SelectU32,
	                                    {IR::Value(&wqm), IR::Value(&coord), IR::Value(&bary)});
	auto& img    = block->AppendNewInst(IR::ValueOpcode::GetImageResource,
	                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& samp   = block->AppendNewInst(IR::ValueOpcode::GetSamplerResource,
	                                    {IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& addr   = block->AppendNewInst(IR::ValueOpcode::MakeImageAddress,
	                                    {IR::Value(&sel), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u),
	                                     IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u), IR::Value(0u)});
	auto& tex    = block->AppendNewInst(IR::ValueOpcode::ImageSampleRaw,
	                                    {IR::Value(&img), IR::Value(&samp), IR::Value(&addr), IR::Value(&wqm)});
	block->AppendNewInst(IR::ValueOpcode::SetAttribute, {IR::Value(&tex), IR::Value(&wqm)});

	Check(IR::ForwardGuardedSelects(program, false) == 0u,
	      "allow_wqm_quad=false blocked WQM implicit-LOD forwarding");
	Check(!program.wqm_quad_lanes, "allow_wqm_quad=false kept wqm_quad_lanes false");
	Check(HasBarycentricBuiltin(program.blocks), "allow_wqm_quad=false kept barycentric builtin");
	program.blocks.clear();
	DestroyBlocks(storage);
}

}

int main() {
	TestChainedGuardedSelectsForwarded();
	TestNestedImpliedAndRefutedGuardsForwarded();
	TestMismatchedGuardAndNonLaneLocalBlocked();
	TestBranchConditionSelectPinned();
	TestPinnedBranchConditionConsumerNotMiscompiled();
	TestSelectF64Forwarded();
	TestDispatchBoundSelectsShareStrippedGuardAndForward();
	TestMaskedSelectPolarityAndIfElseCollapse();
	TestZeroSelectFastExit();
	TestSetAttributeExecGuardForwardsBarycentric();
	TestImageReadAndWriteForwardThroughMakeImageAddress();
	TestAcyclicPhiGuardForwardsBarycentric();
	TestLoopPhiDeadFeedbackCycleEliminated();
	TestImageSampleRawBlocksForwarding();
	TestLoopPhiVaryingGuardSoundness();
	TestNonDominatingGuardBlockedAcrossPhi();
	TestLogicalOrWqmImplicationForwardsBarycentric();
	TestLogicalAndFeedingBallotForwardsBarycentric();
	TestWqmImplicitLodImageSampleForwardsAndRejectsNarrowerExec();
	TestProgramOverloadImageSampleRaw();
	TestImageAtomicAndGatherForwarding();
	TestNegativeWqmPatternsBlocked();
	TestWqmSharedDagBudgetBounded();
	TestLogicalAndGuardPropagatesAcrossPhi();
	TestMultiUseMixedWqmPropagatesQuadLanes();
	TestDivergentCfgWqmBlocked();
	TestAllowWqmQuadFalseBlocked();
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u failures\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
