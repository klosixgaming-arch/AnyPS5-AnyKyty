#include "graphics/shader/recompiler/ShaderRecompiler.h"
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
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u failures\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
