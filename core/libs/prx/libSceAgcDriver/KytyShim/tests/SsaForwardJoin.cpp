#include "graphics/shader/recompiler/ir/Block.h"
#include "graphics/shader/recompiler/ir/Reg.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/Value.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/RelativeVgprLowering.h"
#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

namespace IR = Libs::Graphics::ShaderRecompiler::IR;

constexpr const char* Name = "kyty_shim_ssa_forward_join";

uint32_t g_failures = 0;

void Check(bool ok, const char* what) {
	if (ok) return;
	if (g_failures++ < 16) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what);
}

size_t CountPhis(const IR::Program& p) {
	size_t n = 0;
	for (const auto* b: p.blocks) {
		for (const auto& inst: *b) {
			if (inst.GetOpcode() == IR::ValueOpcode::Phi) ++n;
		}
	}
	return n;
}

std::vector<IR::Block*> AddBlocks(IR::Program& p, size_t count) {
	std::vector<IR::Block*> out;
	for (size_t i = 0; i < count; ++i) {
		auto* b = p.block_storage.emplace_back(std::make_unique<IR::Block>()).get();
		p.blocks.push_back(b);
		out.push_back(b);
	}
	return out;
}

IR::Inst* ReadS0(IR::Block* b) {
	auto& get = b->AppendNewInst(IR::ValueOpcode::GetScalarRegister, {IR::Value(IR::ScalarReg {0})});
	return &b->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&get)});
}

void SetS0(IR::Block* b, IR::Value v) {
	b->AppendNewInst(IR::ValueOpcode::SetScalarRegister, {IR::Value(IR::ScalarReg {0}), v});
}

void TestSingleValueDiamond() {
	IR::Program p;
	auto        bs = AddBlocks(p, 4);
	bs[0]->AddBranch(bs[1]);
	bs[0]->AddBranch(bs[2]);
	bs[1]->AddBranch(bs[3]);
	bs[2]->AddBranch(bs[3]);
	SetS0(bs[0], IR::Value(7u));
	auto* use = ReadS0(bs[3]);
	IR::RewriteToSsa(p.blocks);
	Check(use->Arg(0).Resolve() == IR::Value(7u), "single-value diamond expected 7");
	Check(CountPhis(p) == 0u, "single-value diamond expected 0 phis");
}

void TestDivergentDiamond() {
	IR::Program p;
	auto        bs = AddBlocks(p, 4);
	bs[0]->AddBranch(bs[1]);
	bs[0]->AddBranch(bs[2]);
	bs[1]->AddBranch(bs[3]);
	bs[2]->AddBranch(bs[3]);
	SetS0(bs[1], IR::Value(1u));
	SetS0(bs[2], IR::Value(2u));
	auto* use = ReadS0(bs[3]);
	IR::RewriteToSsa(p.blocks);
	const auto* phi = use->Arg(0).Resolve().TryInstruction();
	Check(phi != nullptr && phi->GetOpcode() == IR::ValueOpcode::Phi,
	      "divergent diamond expected phi");
	Check(phi != nullptr && phi->NumArgs() == 2u, "divergent diamond expected 2 phi args");
	Check(CountPhis(p) == 1u, "divergent diamond expected 1 phi");
}

void TestDeepDiamondChain() {
	constexpr size_t Depth = 80u;
	IR::Program      p;
	auto             bs = AddBlocks(p, 1u + Depth * 3u);
	SetS0(bs[0], IR::Value(42u));
	IR::Block* cur = bs[0];
	for (size_t i = 0; i < Depth; ++i) {
		IR::Block* l = bs[1u + i * 3u];
		IR::Block* r = bs[2u + i * 3u];
		IR::Block* j = bs[3u + i * 3u];
		cur->AddBranch(l);
		cur->AddBranch(r);
		l->AddBranch(j);
		r->AddBranch(j);
		cur = j;
	}
	auto* use = ReadS0(cur);
	IR::RewriteToSsa(p.blocks);
	IR::RemoveIdentities(p);
	IR::EliminateDeadCode(p.blocks);
	Check(use->Arg(0).Resolve() == IR::Value(42u), "80-deep diamonds expected 42");
	Check(CountPhis(p) == 0u, "80-deep diamonds expected 0 phis");
}

void TestIrreducibleForwardJoinCycle() {
	IR::Program p;
	auto        bs     = AddBlocks(p, 6);
	IR::Block*  entry  = bs[0];
	IR::Block*  a      = bs[1];
	IR::Block*  b      = bs[2];
	IR::Block*  j      = bs[3];
	IR::Block*  c      = bs[4];
	IR::Block*  exit_b = bs[5];
	entry->AddBranch(a);
	entry->AddBranch(b);
	a->AddBranch(j);
	b->AddBranch(j);
	j->AddBranch(c);
	c->AddBranch(a);
	j->AddBranch(exit_b);
	SetS0(entry, IR::Value(11u));
	SetS0(c, IR::Value(22u));
	(void)ReadS0(j);
	IR::RewriteToSsa(p.blocks);
	IR::RemoveIdentities(p);
	IR::EliminateDeadCode(p.blocks);
	bool valid_operands = true;
	for (const auto* block: p.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != IR::ValueOpcode::Phi) continue;
			if (inst.NumArgs() != block->ImmPredecessors().size()) valid_operands = false;
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				const auto v = inst.Arg(i).Resolve();
				if (v.IsEmpty()) valid_operands = false;
				if (const auto* src = v.TryInstruction();
				    src != nullptr && (src->Parent() == nullptr || src->GetOpcode() == IR::ValueOpcode::Void)) {
					valid_operands = false;
				}
			}
		}
	}
	Check(valid_operands, "irreducible cycle produced invalid phi operands");
}

void TestZeroPredUndefined() {
	IR::Program p;
	auto        bs  = AddBlocks(p, 1);
	auto*       use = ReadS0(bs[0]);
	IR::RewriteToSsa(p.blocks);
	Check(use->Arg(0).Resolve() == IR::Value(0u), "0-pred undefined read expected 0");
	Check(CountPhis(p) == 0u, "0-pred undefined read expected 0 phis");
}

void TestVectorRegPhiFlagsPreserved() {
	IR::Program         p;
	auto                bs = AddBlocks(p, 4);
	const IR::VectorReg v5 {5u};
	bs[0]->AddBranch(bs[1]);
	bs[0]->AddBranch(bs[2]);
	bs[1]->AddBranch(bs[3]);
	bs[2]->AddBranch(bs[3]);
	bs[1]->AppendNewInst(IR::ValueOpcode::SetVectorRegister, {IR::Value(v5), IR::Value(10u)});
	bs[2]->AppendNewInst(IR::ValueOpcode::SetVectorRegister, {IR::Value(v5), IR::Value(20u)});
	auto& get = bs[3]->AppendNewInst(IR::ValueOpcode::GetVectorRegister, {IR::Value(v5)});
	auto& use = bs[3]->AppendNewInst(IR::ValueOpcode::ReferenceU32, {IR::Value(&get)});
	IR::RewriteToSsa(p.blocks);
	const auto* phi = use.Arg(0).Resolve().TryInstruction();
	const auto expected_flags = IR::RelativeVgprPhiFlags(static_cast<uint32_t>(IR::Type::U32), 5u);
	Check(phi != nullptr && phi->GetOpcode() == IR::ValueOpcode::Phi,
	      "divergent VectorReg diamond expected phi");
	Check(phi != nullptr && phi->Flags<uint64_t>() == expected_flags,
	      "VectorReg forward-join phi lost RelativeVgprPhiFlags");
}

}

int main() {
	TestSingleValueDiamond();
	TestDivergentDiamond();
	TestDeepDiamondChain();
	TestIrreducibleForwardJoinCycle();
	TestZeroPredUndefined();
	TestVectorRegPhiFlagsPreserved();
	if (g_failures != 0u) {
		std::fprintf(stderr, "%s: %u failures\n", Name, g_failures);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
