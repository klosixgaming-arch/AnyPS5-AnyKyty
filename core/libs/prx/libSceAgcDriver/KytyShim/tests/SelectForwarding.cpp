#include "graphics/shader/recompiler/ir/Block.h"
#include "graphics/shader/recompiler/ir/Value.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/SelectForwarding.h"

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
	TestMismatchedGuardAndNonLaneLocalBlocked();
	TestBranchConditionSelectPinned();
	TestPinnedBranchConditionConsumerNotMiscompiled();
	TestSelectF64Forwarded();
	TestZeroSelectFastExit();
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u failures\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
