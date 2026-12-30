#include "graphics/shader/recompiler/backend/spirv/SpirvForwarding.h"

#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <span>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

constexpr int    MaxRounds    = 6;

struct Inst {
	uint32_t offset  = 0;
	uint32_t op      = 0;
	uint32_t count   = 0;
	uint32_t type    = 0;
	uint32_t result  = 0;
	uint32_t first   = 0;
	bool     body    = false;
	bool     removed = false;
};

bool IsLanePure(uint32_t op) {
	switch (op) {
		case spv::OpIAdd:
		case spv::OpISub:
		case spv::OpIMul:
		case spv::OpFAdd:
		case spv::OpFSub:
		case spv::OpFMul:
		case spv::OpFDiv:
		case spv::OpFRem:
		case spv::OpFMod:
		case spv::OpFNegate:
		case spv::OpSNegate:
		case spv::OpBitwiseAnd:
		case spv::OpBitwiseOr:
		case spv::OpBitwiseXor:
		case spv::OpNot:
		case spv::OpShiftLeftLogical:
		case spv::OpShiftRightLogical:
		case spv::OpShiftRightArithmetic:
		case spv::OpBitFieldInsert:
		case spv::OpBitFieldSExtract:
		case spv::OpBitFieldUExtract:
		case spv::OpBitReverse:
		case spv::OpBitCount:
		case spv::OpLogicalAnd:
		case spv::OpLogicalOr:
		case spv::OpLogicalNot:
		case spv::OpLogicalEqual:
		case spv::OpLogicalNotEqual:
		case spv::OpSelect:
		case spv::OpIEqual:
		case spv::OpINotEqual:
		case spv::OpUGreaterThan:
		case spv::OpSGreaterThan:
		case spv::OpUGreaterThanEqual:
		case spv::OpSGreaterThanEqual:
		case spv::OpULessThan:
		case spv::OpSLessThan:
		case spv::OpULessThanEqual:
		case spv::OpSLessThanEqual:
		case spv::OpFOrdEqual:
		case spv::OpFUnordEqual:
		case spv::OpFOrdNotEqual:
		case spv::OpFUnordNotEqual:
		case spv::OpFOrdLessThan:
		case spv::OpFUnordLessThan:
		case spv::OpFOrdGreaterThan:
		case spv::OpFUnordGreaterThan:
		case spv::OpFOrdLessThanEqual:
		case spv::OpFUnordLessThanEqual:
		case spv::OpFOrdGreaterThanEqual:
		case spv::OpFUnordGreaterThanEqual:
		case spv::OpIsNan:
		case spv::OpIsInf:
		case spv::OpConvertFToU:
		case spv::OpConvertFToS:
		case spv::OpConvertSToF:
		case spv::OpConvertUToF:
		case spv::OpUConvert:
		case spv::OpSConvert:
		case spv::OpFConvert:
		case spv::OpBitcast:
		case spv::OpCompositeConstruct:
		case spv::OpCompositeExtract: return true;
		default: return false;
	}
}

class Pass {
public:
	Pass(std::vector<uint32_t>& module, size_t min_body_words, uint32_t fault_buffer)
	    : m_words(module), m_min_body_words(min_body_words), m_fault_buffer(fault_buffer) {}

	void Run() {
		Parse();
		if (m_body_words < m_min_body_words) {
			return;
		}
		CancelBitcasts();
		ForwardSelects();
		RemoveDead();
		CancelBitcasts();
		RemoveDead();
		ValueNumbering();
		RemoveDead();
		Write();
	}

private:
	static constexpr uint32_t None = 0xFFFFFFFFu;

	struct Use {
		uint32_t inst;
		uint32_t operand;
	};

	struct IdRange {
		uint32_t begin = 0;
		uint32_t end   = 0;
		bool     exact = true;
	};

	struct ImpliesCache {
		void Reset() {
			if (keys.empty()) {
				keys.assign(1024, 0);
				vals.assign(1024, 0);
			} else {
				std::fill(vals.begin(), vals.end(), 0);
			}
			count = 0;
		}

		static uint32_t Hash(uint64_t key) {
			key ^= key >> 33;
			key *= 0xff51afd7ed558ccdull;
			key ^= key >> 33;
			key *= 0xc4ceb9fe1a85ec53ull;
			key ^= key >> 33;
			return static_cast<uint32_t>(key);
		}

		void Grow() {
			const size_t          new_cap = keys.size() * 2;
			const uint32_t        mask    = static_cast<uint32_t>(new_cap - 1);
			std::vector<uint64_t> new_keys(new_cap, 0);
			std::vector<uint8_t>  new_vals(new_cap, 0);
			for (size_t i = 0; i < keys.size(); i++) {
				if (vals[i] == 0) continue;
				uint32_t slot = Hash(keys[i]) & mask;
				while (new_vals[slot] != 0) slot = (slot + 1) & mask;
				new_keys[slot] = keys[i];
				new_vals[slot] = vals[i];
			}
			keys = std::move(new_keys);
			vals = std::move(new_vals);
		}

		int Find(uint64_t key) const {
			const uint32_t mask = static_cast<uint32_t>(keys.size() - 1);
			uint32_t       slot = Hash(key) & mask;
			for (;;) {
				const auto v = vals[slot];
				if (v == 0) return -1;
				if (keys[slot] == key) return v - 1;
				slot = (slot + 1) & mask;
			}
		}

		void Insert(uint64_t key, bool value) {
			if ((count + 1) * 10 >= keys.size() * 7) Grow();
			const uint32_t mask = static_cast<uint32_t>(keys.size() - 1);
			uint32_t       slot = Hash(key) & mask;
			while (vals[slot] != 0 && keys[slot] != key) slot = (slot + 1) & mask;
			if (vals[slot] == 0) count++;
			keys[slot] = key;
			vals[slot] = value ? 2 : 1;
		}

		std::vector<uint64_t> keys;
		std::vector<uint8_t>  vals;
		size_t                count = 0;
	};

	void Parse() {
		auto&      w     = m_words;
		const auto bound = w[3];
		m_insts.reserve(w.size() / 4);
		m_type.assign(bound, 0);
		m_owner.assign(bound, None);
		m_ptr_class.assign(bound, None);
		m_ptr_pointee.assign(bound, 0);
		m_coherent.assign(bound, 0);
		m_def_index.assign(bound, None);
		m_base.assign(bound, 0);
		m_deco.assign(bound, 0);
		m_lane_pure.assign(bound, 0);
		m_has_select     = false;
		bool in_function = false;
		for (size_t i = 5; i < w.size();) {
			Inst inst;
			inst.offset = static_cast<uint32_t>(i);
			inst.op     = w[i] & spv::OpCodeMask;
			inst.count  = w[i] >> spv::WordCountShift;
			if (inst.count == 0 || i + inst.count > w.size()) {
				m_ok = false;
				return;
			}
			bool has_result = false, has_type = false;
			spv::HasResultAndType(static_cast<spv::Op>(inst.op), &has_result, &has_type);
			uint32_t at = inst.offset + 1;
			if (has_type) inst.type = w[at++];
			if (has_result) inst.result = w[at++];
			inst.first = at;
			if (inst.op == spv::OpFunction) in_function = true;
			inst.body = in_function && inst.op != spv::OpFunction && inst.op != spv::OpFunctionEnd &&
			            inst.op != spv::OpFunctionParameter;
			if (inst.op == spv::OpFunctionEnd) in_function = false;
			if (inst.body) {
				m_body_words += inst.count;
				if (inst.op == spv::OpSelect) m_has_select = true;
			}
			if (inst.op == spv::OpTypePointer && inst.result < bound) {
				m_ptr_class[inst.result] = w[inst.first];
				if (inst.count >= 4) m_ptr_pointee[inst.result] = w[inst.first + 1];
			}
			if (inst.op == spv::OpExtInstImport && w[inst.first] == 0x4c534c47u) m_glsl = inst.result;
			if (inst.op == spv::OpDecorate && inst.count >= 3 && w[inst.first] < bound) {
				uint64_t h = 0xcbf29ce484222325ull;
				for (uint32_t k = 1; k < inst.count - 1; k++) h = (h ^ w[inst.first + k]) * 0x100000001b3ull;
				m_deco[w[inst.first]] += h | 1;
				if (w[inst.first + 1] == spv::DecorationCoherent || w[inst.first + 1] == spv::DecorationVolatile) {
					m_coherent[w[inst.first]] = 1;
				}
			}
			if (inst.op == spv::OpMemberDecorate && inst.count >= 4 && w[inst.first] < bound &&
			    (w[inst.first + 2] == spv::DecorationCoherent || w[inst.first + 2] == spv::DecorationVolatile)) {
				m_coherent[w[inst.first]] = 1;
			}
			if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain ||
			     inst.op == spv::OpPtrAccessChain) &&
			    inst.result < bound) {
				const auto base = w[inst.first];
				m_base[inst.result] = base < bound && m_base[base] != 0 ? m_base[base] : base;
			}
			if (inst.result != 0 && inst.result < bound) {
				m_def_index[inst.result] = static_cast<uint32_t>(m_insts.size());
				if (inst.type != 0) m_type[inst.result] = inst.type;
				if (inst.body) {
					m_owner[inst.result] = static_cast<uint32_t>(m_insts.size());
					if (IsLanePure(inst.op)) m_lane_pure[inst.result] = 1;
				}
			}
			m_insts.push_back(inst);
			i += inst.count;
		}
		if (!m_ok) m_body_words = 0;
		m_repl.assign(bound, 0);
		m_gone.assign(bound, 0);
	}

	uint32_t& Operand(const Inst& inst, uint32_t index) { return m_words[inst.first + index]; }
	uint32_t  Operand(const Inst& inst, uint32_t index) const { return m_words[inst.first + index]; }
	uint32_t  Operands(const Inst& inst) const { return inst.offset + inst.count - inst.first; }

	IdRange IdOperands(const Inst& inst) const {
		const auto n = Operands(inst);
		if (IsLanePure(inst.op)) {
			return {0, inst.op == spv::OpCompositeExtract ? std::min<uint32_t>(n, 1) : n, true};
		}
		switch (inst.op) {
			case spv::OpPhi:
			case spv::OpFunctionCall:
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain:
			case spv::OpPtrAccessChain:
			case spv::OpConvertUToPtr:
			case spv::OpConvertPtrToU:
			case spv::OpCopyObject:
			case spv::OpDot:
			case spv::OpVectorTimesScalar:
			case spv::OpAny:
			case spv::OpAll:
			case spv::OpSampledImage:
			case spv::OpImage:
			case spv::OpImageTexelPointer:
			case spv::OpBranch:
			case spv::OpReturnValue: return {0, n, true};
			case spv::OpVectorShuffle:
			case spv::OpCompositeInsert: return {0, std::min<uint32_t>(n, 2), true};
			case spv::OpBranchConditional: return {0, std::min<uint32_t>(n, 3), true};
			case spv::OpLoad:
				return {0, std::min<uint32_t>(n, 1),
				        n == 1 || (n >= 2 && (Operand(inst, 1) & ~uint32_t(spv::MemoryAccessAlignedMask)) == 0)};
			case spv::OpStore:
				return {0, std::min<uint32_t>(n, 2),
				        n == 2 || (n >= 3 && (Operand(inst, 2) & ~uint32_t(spv::MemoryAccessAlignedMask)) == 0)};
			case spv::OpExtInst: return {std::min<uint32_t>(n, 2), n, true};
			default: return {0, n, false};
		}
	}

	bool RemovableIfUnused(const Inst& inst) {
		if (inst.result == 0) return false;
		if (IsLanePure(inst.op) || inst.op == spv::OpPhi || inst.op == spv::OpAccessChain ||
		    inst.op == spv::OpInBoundsAccessChain || inst.op == spv::OpPtrAccessChain) {
			return true;
		}
		if (inst.op == spv::OpLoad) {
			const auto n = Operands(inst);
			return n == 1 || (n >= 2 && (Operand(inst, 1) & ~uint32_t(spv::MemoryAccessAlignedMask)) == 0);
		}
		if (inst.op == spv::OpExtInst) {
			const auto number = Operand(inst, 1);
			return number != 35 && number != 51;
		}
		return false;
	}

	void BuildInexact() {
		const auto bound = static_cast<uint32_t>(m_type.size());
		m_inexact.assign(bound, 0);
		for (const auto& inst: m_insts) {
			if (!inst.body || inst.removed) continue;
			const auto range = IdOperands(inst);
			if (range.exact) continue;
			for (uint32_t op = range.begin; op < range.end; op++) {
				const auto id = Operand(inst, op);
				if (id < bound) m_inexact[id] = 1;
			}
		}
	}

	void BuildUses() {
		const auto bound = static_cast<uint32_t>(m_type.size());
		m_use_begin.assign(bound + 2, 0);
		for (int pass = 0; pass < 2; pass++) {
			if (pass == 1) {
				uint32_t sum = 0;
				for (uint32_t id = 0; id <= bound; id++) {
					const auto n    = m_use_begin[id];
					m_use_begin[id] = sum;
					sum += n;
				}
				m_use_list.resize(sum);
				m_use_fill.assign(m_use_begin.begin(), m_use_begin.end());
			}
			for (uint32_t index = 0; index < m_insts.size(); index++) {
				const auto& inst = m_insts[index];
				if (!inst.body || inst.removed) continue;
				const auto range = IdOperands(inst);
				for (uint32_t operand = range.begin; operand < range.end; operand++) {
					const auto id = Operand(inst, operand);
					if (id >= bound || !m_lane_pure[id]) continue;
					if (pass == 0) {
						m_use_begin[id]++;
					} else {
						m_use_list[m_use_fill[id]++] = {index, operand};
					}
				}
			}
		}
	}

	[[nodiscard]] std::span<const Use> UsesOf(uint32_t id) const {
		if (id >= m_type.size()) return {};
		return {m_use_list.data() + m_use_begin[id], m_use_list.data() + m_use_begin[id + 1]};
	}

	uint32_t Resolve(uint32_t id) const {
		while (id < m_repl.size() && m_repl[id] != 0) id = m_repl[id];
		return id;
	}

	void CancelBitcasts() {
		std::vector<uint32_t> defs(m_type.size(), None);
		bool                  any           = false;
		bool                  built_inexact = false;
		for (uint32_t index = 0; index < m_insts.size(); index++) {
			auto& inst = m_insts[index];
			if (!inst.body || inst.removed || inst.op != spv::OpBitcast) continue;
			const auto source = Resolve(Operand(inst, 0));
			if (source < defs.size() && defs[source] != None) {
				const auto inner = Resolve(Operand(m_insts[defs[source]], 0));
				if (inner < m_type.size() && m_type[inner] == inst.type) {
					if (!built_inexact) {
						BuildInexact();
						built_inexact = true;
					}
					if (!m_inexact[inst.result]) {
						m_repl[inst.result] = inner;
						inst.removed        = true;
						any                 = true;
						continue;
					}
				}
			}
			defs[inst.result] = index;
			Operand(inst, 0)  = source;
		}
		if (!any) return;
		for (auto& inst: m_insts) {
			if (!inst.body || inst.removed) continue;
			const auto range = IdOperands(inst);
			if (!range.exact) continue;
			for (uint32_t operand = range.begin; operand < range.end; operand++) {
				auto& id = Operand(inst, operand);
				if (id < m_repl.size() && m_repl[id] != 0) id = Resolve(id);
			}
		}
		for (uint32_t id = 0; id < m_repl.size(); id++) {
			if (m_repl[id] != 0) m_gone[id] = 1;
		}
		std::fill(m_repl.begin(), m_repl.end(), 0);
	}

	bool Implies(uint32_t q, uint32_t p, int depth = 0) {
		if (q == p) return true;
		if (q >= m_owner.size() || m_owner[q] == None) return false;
		const auto& d = m_insts[m_owner[q]];
		if (d.removed || d.op != spv::OpLogicalAnd || depth >= 16) return false;
		const auto key = (static_cast<uint64_t>(q) << 32) | p;
		if (const int found = m_implies.Find(key); found >= 0) return found != 0;
		const bool result = Implies(Operand(d, 0), p, depth + 1) || Implies(Operand(d, 1), p, depth + 1);
		m_implies.Insert(key, result);
		return result;
	}

	void ForwardSelects() {
		if (!m_has_select) return;
		struct AllowedSpan {
			uint32_t begin = 0;
			uint32_t count = 0;
			uint8_t  ok    = 0;
		};
		std::vector<AllowedSpan> allowed(m_type.size());
		std::vector<uint32_t>    pred_pool;
		std::vector<uint32_t>    scratch;
		pred_pool.reserve(16384);
		scratch.reserve(32);
		for (int round = 0; round < MaxRounds; round++) {
			BuildUses();
			m_implies.Reset();
			std::fill(allowed.begin(), allowed.end(), AllowedSpan {});
			pred_pool.clear();
			for (size_t k = m_insts.size(); k-- > 0;) {
				const auto& inst = m_insts[k];
				if (!inst.body || inst.removed || inst.result == 0 || !IsLanePure(inst.op)) continue;
				scratch.clear();
				bool ok = true;
				for (const auto& use: UsesOf(inst.result)) {
					const auto& user = m_insts[use.inst];
					if (user.op == spv::OpSelect) {
						if (use.operand == 1 && Operand(user, 0) != inst.result &&
						    Operand(user, 2) != inst.result) {
							scratch.push_back(Operand(user, 0));
						} else {
							ok = false;
							break;
						}
					} else if (user.op == spv::OpLogicalAnd && Operand(user, 0) != Operand(user, 1)) {
						scratch.push_back(Operand(user, 1 - use.operand));
					} else if (IsLanePure(user.op) && user.result != 0) {
						const auto& target = allowed[user.result];
						if (!target.ok) {
							ok = false;
							break;
						}
						pred_pool.reserve(pred_pool.size() + target.count);
						scratch.insert(scratch.end(), pred_pool.data() + target.begin,
						               pred_pool.data() + target.begin + target.count);
					} else {
						ok = false;
						break;
					}
				}
				if (ok) {
					if (scratch.size() > 1) {
						std::sort(scratch.begin(), scratch.end());
						scratch.erase(std::unique(scratch.begin(), scratch.end()), scratch.end());
					}
					const auto begin = static_cast<uint32_t>(pred_pool.size());
					const auto count = static_cast<uint32_t>(scratch.size());
					pred_pool.insert(pred_pool.end(), scratch.begin(), scratch.end());
					allowed[inst.result] = {begin, count, 1};
				}
			}
			uint32_t forwarded = 0, skipped = 0;
			for (uint32_t index = 0; index < m_insts.size(); index++) {
				const auto& sel = m_insts[index];
				if (!sel.body || sel.removed || sel.op != spv::OpSelect) continue;
				const auto q = Operand(sel, 0), value = Operand(sel, 1);
				for (const auto& use: UsesOf(sel.result)) {
					auto& user = m_insts[use.inst];
					if (user.op == spv::OpSelect) {
						if (use.operand == 1 && Operand(user, 0) != sel.result &&
						    Implies(Operand(user, 0), q) && Operand(user, 2) != sel.result) {
							Operand(user, 1) = value;
							forwarded++;
						}
					} else if (IsLanePure(user.op) && user.result != 0 && allowed[user.result].ok) {
						const auto& a = allowed[user.result];
						if (a.count != 0) {
							bool all_implied = true;
							for (uint32_t p = 0; p < a.count; p++) {
								if (!Implies(pred_pool[a.begin + p], q)) {
									all_implied = false;
									break;
								}
							}
							if (all_implied) {
								Operand(user, use.operand) = value;
								forwarded++;
							}
						}
					}
				}
			}
			for (uint32_t index = 0; index < m_insts.size(); index++) {
				const auto& sel = m_insts[index];
				if (!sel.body || sel.removed || sel.op != spv::OpSelect) continue;
				const auto q2  = Operand(sel, 0);
				const auto old = Operand(sel, 2);
				if (old >= m_owner.size() || m_owner[old] == None) continue;
				const auto& inner = m_insts[m_owner[old]];
				if (!inner.removed && inner.op == spv::OpSelect && Implies(Operand(inner, 0), q2)) {
					Operand(sel, 2) = Operand(inner, 2);
					skipped++;
				}
			}
			if (forwarded + skipped == 0) break;
		}
	}

	void RemoveDead() {
		const auto            bound = static_cast<uint32_t>(m_type.size());
		std::vector<uint32_t> count(bound, 0);
		for (const auto& inst: m_insts) {
			if (!inst.body || inst.removed) continue;
			const auto range = IdOperands(inst);
			for (uint32_t operand = range.begin; operand < range.end; operand++) {
				const auto id = Operand(inst, operand);
				if (id < bound) count[id]++;
			}
		}
		std::vector<uint32_t> stack;
		for (uint32_t index = 0; index < m_insts.size(); index++) {
			const auto& inst = m_insts[index];
			if (inst.body && !inst.removed && RemovableIfUnused(inst) && count[inst.result] == 0) {
				stack.push_back(index);
			}
		}
		while (!stack.empty()) {
			const auto index = stack.back();
			stack.pop_back();
			auto& inst = m_insts[index];
			if (inst.removed) continue;
			inst.removed = true;
			if (inst.result < bound) m_gone[inst.result] = 1;
			const auto range = IdOperands(inst);
			for (uint32_t operand = range.begin; operand < range.end; operand++) {
				const auto id = Operand(inst, operand);
				if (id >= bound || count[id] == 0) continue;
				if (--count[id] == 0 && m_owner[id] != None && !m_insts[m_owner[id]].removed &&
				    RemovableIfUnused(m_insts[m_owner[id]])) {
					stack.push_back(m_owner[id]);
				}
			}
		}
	}

	struct Function {
		uint32_t id            = 0;
		uint32_t begin         = 0;
		uint32_t end           = 0;
		bool     writes        = false;
		bool     entry         = false;
		bool     pure          = false;
		bool     reads_buffers = false;
		std::vector<uint32_t> callees;
	};

	struct Block {
		uint32_t              label = 0;
		uint32_t              begin = 0;
		uint32_t              end   = 0;
		std::vector<uint32_t> succ;
	};

	uint32_t PointerClass(uint32_t pointer) const {
		if (pointer >= m_type.size()) return None;
		const auto type = m_type[pointer];
		return type < m_ptr_class.size() ? m_ptr_class[type] : None;
	}

	uint32_t BaseOf(uint32_t pointer) const {
		return pointer < m_base.size() && m_base[pointer] != 0 ? m_base[pointer] : pointer;
	}

	bool IsFaultPointer(uint32_t pointer) const {
		return m_fault_buffer != 0 && BaseOf(pointer) == m_fault_buffer;
	}

	bool IsCoherentPointer(uint32_t pointer) const {
		const auto base = BaseOf(pointer);
		if (base < m_coherent.size() && m_coherent[base] != 0) return true;
		if (base < m_type.size()) {
			const auto ptr_type = m_type[base];
			if (ptr_type < m_ptr_pointee.size()) {
				const auto pointee = m_ptr_pointee[ptr_type];
				if (pointee < m_coherent.size() && m_coherent[pointee] != 0) return true;
			}
		}
		return false;
	}

	static bool IsGvnPure(uint32_t op) {
		if (IsLanePure(op)) return true;
		switch (op) {
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain:
			case spv::OpPtrAccessChain:
			case spv::OpCopyObject:
			case spv::OpConvertPtrToU:
			case spv::OpConvertUToPtr:
			case spv::OpQuantizeToF16:
			case spv::OpVectorShuffle:
			case spv::OpCompositeInsert:
			case spv::OpDot:
			case spv::OpVectorTimesScalar:
			case spv::OpAny:
			case spv::OpAll: return true;
			default: return false;
		}
	}

	void FindFunctions() {
		m_functions.clear();
		const auto bound = static_cast<uint32_t>(m_type.size());
		m_entry_ids.assign(bound, 0);
		std::vector<uint32_t> index(bound, None);
		for (uint32_t i = 0; i < m_insts.size(); i++) {
			const auto& inst = m_insts[i];
			if (inst.op == spv::OpFunction) {
				Function f;
				f.id    = inst.result;
				f.begin = i + 1;
				if (f.id < bound) index[f.id] = static_cast<uint32_t>(m_functions.size());
				m_functions.push_back(std::move(f));
			} else if (inst.op == spv::OpFunctionEnd && !m_functions.empty()) {
				m_functions.back().end = i;
			} else if (inst.op == spv::OpEntryPoint) {
				const auto id = Operand(inst, 1);
				if (id < bound) m_entry_ids[id] = 1;
			}
		}
		for (auto& f: m_functions) {
			f.entry = f.id < bound && m_entry_ids[f.id] != 0;
			for (uint32_t i = f.begin; i < f.end; i++) {
				const auto& inst = m_insts[i];
				if (inst.removed) continue;
				switch (inst.op) {
					case spv::OpStore: {
						const auto cls = PointerClass(Operand(inst, 0));
						if (cls == None || cls == spv::StorageClassStorageBuffer ||
						    cls == spv::StorageClassPhysicalStorageBuffer || cls == spv::StorageClassUniform) {
							f.writes = true;
						}
						break;
					}
					case spv::OpImageWrite:
					case spv::OpCopyMemory:
					case spv::OpCopyMemorySized:
					case spv::OpControlBarrier:
					case spv::OpMemoryBarrier: f.writes = true; break;
					case spv::OpExtInst:
						if (Operand(inst, 1) == 35 || Operand(inst, 1) == 51) f.writes = true;
						break;
					case spv::OpFunctionCall: f.callees.push_back(Operand(inst, 0)); break;
					default:
						if (((inst.op >= spv::OpAtomicLoad && inst.op <= spv::OpAtomicXor) ||
						     inst.op == spv::OpAtomicFlagTestAndSet ||
						     inst.op == spv::OpAtomicFlagClear ||
						     inst.op == spv::OpAtomicFMinEXT ||
						     inst.op == spv::OpAtomicFMaxEXT ||
						     inst.op == spv::OpAtomicFAddEXT) &&
						    !IsFaultPointer(Operand(inst, 0))) {
							f.writes = true;
						}
						break;
				}
			}
		}
		for (bool changed = true; changed;) {
			changed = false;
			for (auto& f: m_functions) {
				if (f.writes) continue;
				for (const auto callee: f.callees) {
					const auto ci = callee < bound ? index[callee] : None;
					if (ci == None || m_functions[ci].writes) {
						f.writes = true;
						changed  = true;
						break;
					}
				}
			}
		}
		FindPureFunctions(index);
	}

	bool Scalarish(uint32_t type, int depth = 0) const {
		if (type >= m_def_index.size() || m_def_index[type] == None) return false;
		const auto& d = m_insts[m_def_index[type]];
		if (d.op == spv::OpTypeInt || d.op == spv::OpTypeFloat || d.op == spv::OpTypeBool) return true;
		return d.op == spv::OpTypeVector && depth < 2 && Scalarish(m_words[d.first], depth + 1);
	}

	bool BodyIsPure(Function& f, const std::vector<uint32_t>& index) {
		if (f.entry || f.begin == 0 || f.begin > m_insts.size()) return false;
		const auto& head = m_insts[f.begin - 1];
		if (!Scalarish(head.type)) return false;
		if (Operands(head) < 2 || Operand(head, 1) >= m_def_index.size() || m_def_index[Operand(head, 1)] == None) {
			return false;
		}
		const auto& fn_type = m_insts[m_def_index[Operand(head, 1)]];
		for (uint32_t i = 1; i < Operands(fn_type); i++) {
			if (!Scalarish(Operand(fn_type, i))) return false;
		}
		for (uint32_t i = f.begin; i < f.end; i++) {
			const auto& inst = m_insts[i];
			if (inst.removed) continue;
			switch (inst.op) {
				case spv::OpFunctionParameter:
				case spv::OpLabel:
				case spv::OpPhi:
				case spv::OpBranch:
				case spv::OpBranchConditional:
				case spv::OpSwitch:
				case spv::OpSelectionMerge:
				case spv::OpLoopMerge:
				case spv::OpReturn:
				case spv::OpReturnValue:
				case spv::OpUnreachable:
				case spv::OpVariable: break;
				case spv::OpLoad: {
					const auto n = Operands(inst);
					if (n > 1 && (Operand(inst, 1) & 0x39u) != 0) return false;
					const auto pointer = Operand(inst, 0);
					if (IsFaultPointer(pointer) || IsCoherentPointer(pointer)) return false;
					switch (PointerClass(pointer)) {
						case spv::StorageClassPushConstant:
						case spv::StorageClassUniformConstant:
						case spv::StorageClassUniform:
						case spv::StorageClassFunction: break;
						case spv::StorageClassStorageBuffer:
						case spv::StorageClassPhysicalStorageBuffer: f.reads_buffers = true; break;
						default: return false;
					}
					break;
				}
				case spv::OpStore:
					if (PointerClass(Operand(inst, 0)) != spv::StorageClassFunction) return false;
					break;
				case spv::OpExtInst:
					if (Operand(inst, 0) != m_glsl || Operand(inst, 1) == 35 || Operand(inst, 1) == 51) return false;
					break;
				case spv::OpFunctionCall: {
					const auto callee = Operand(inst, 0);
					if (callee >= index.size() || index[callee] == None) return false;
					break;
				}
				default:
					if (IsGvnPure(inst.op)) break;
					if (inst.op >= spv::OpAtomicLoad && inst.op <= spv::OpAtomicXor && IsFaultPointer(Operand(inst, 0))) break;
					return false;
			}
		}
		return true;
	}

	void FindPureFunctions(const std::vector<uint32_t>& index) {
		for (auto& f: m_functions) f.pure = BodyIsPure(f, index);
		for (bool changed = true; changed;) {
			changed = false;
			for (auto& f: m_functions) {
				for (const auto callee: f.callees) {
					const auto ci = callee < index.size() ? index[callee] : None;
					if (ci == None) {
						if (f.pure) {
							f.pure  = false;
							changed = true;
						}
						continue;
					}
					if (f.pure && !m_functions[ci].pure) {
						f.pure  = false;
						changed = true;
					}
					if (!f.reads_buffers && m_functions[ci].reads_buffers) {
						f.reads_buffers = true;
						changed         = true;
					}
				}
			}
		}
		m_pure_functions.assign(m_type.size(), 0);
		m_reads_buffers.assign(m_type.size(), 0);
		for (const auto& f: m_functions) {
			if (f.id < m_pure_functions.size()) {
				if (f.pure) m_pure_functions[f.id] = 1;
				if (f.reads_buffers) m_reads_buffers[f.id] = 1;
			}
		}
	}

	void FindBlocks(const Function& f, std::vector<Block>& blocks, std::vector<uint32_t>& by_label) {
		for (const auto& blk: blocks) {
			if (blk.label < by_label.size()) by_label[blk.label] = None;
		}
		blocks.clear();
		for (uint32_t i = f.begin; i < f.end; i++) {
			const auto& inst = m_insts[i];
			if (inst.removed) continue;
			if (inst.op == spv::OpLabel) {
				if (inst.result < by_label.size()) by_label[inst.result] = static_cast<uint32_t>(blocks.size());
				blocks.push_back({inst.result, i + 1, i + 1, {}});
				continue;
			}
			if (blocks.empty()) continue;
			auto& block = blocks.back();
			block.end   = i + 1;
			switch (inst.op) {
				case spv::OpBranch: block.succ.push_back(Operand(inst, 0)); break;
				case spv::OpBranchConditional:
					block.succ.push_back(Operand(inst, 1));
					block.succ.push_back(Operand(inst, 2));
					break;
				case spv::OpSwitch:
					block.succ.push_back(Operand(inst, 1));
					for (uint32_t k = 3; k < Operands(inst); k += 2) block.succ.push_back(Operand(inst, k));
					break;
				default: break;
			}
		}
	}

	void ValueNumbering() {
		BuildInexact();
		FindFunctions();
		const auto bound = static_cast<uint32_t>(m_type.size());
		m_repl.assign(bound, 0);
		std::vector<Block>    blocks;
		std::vector<uint32_t> by_label(bound, None);
		bool                  any_merged = false;
		for (const auto& f: m_functions) {
			FindBlocks(f, blocks, by_label);
			if (blocks.empty()) continue;
			const auto n = static_cast<uint32_t>(blocks.size());
			std::vector<std::vector<uint32_t>> succ(n), pred(n);
			for (uint32_t b = 0; b < n; b++) {
				for (const auto label: blocks[b].succ) {
					if (label >= bound || by_label[label] == None) continue;
					const auto target = by_label[label];
					succ[b].push_back(target);
					pred[target].push_back(b);
				}
			}
			std::vector<uint32_t> post;
			post.reserve(n);
			std::vector<uint8_t>                   seen(n, 0);
			std::vector<std::pair<uint32_t, size_t>> stack;
			stack.reserve(n);
			stack.push_back({0, 0});
			seen[0] = 1;
			while (!stack.empty()) {
				auto& [node, next] = stack.back();
				if (next < succ[node].size()) {
					const auto child = succ[node][next++];
					if (!seen[child]) {
						seen[child] = 1;
						stack.push_back({child, 0});
					}
				} else {
					post.push_back(node);
					stack.pop_back();
				}
			}
			std::vector<uint32_t> rpo(post.rbegin(), post.rend());
			std::vector<uint32_t> number(n, None), idom(n, None);
			for (uint32_t i = 0; i < rpo.size(); i++) number[rpo[i]] = i;
			idom[0]              = 0;
			const auto intersect = [&](uint32_t a, uint32_t b) {
				while (a != b) {
					while (number[a] > number[b]) a = idom[a];
					while (number[b] > number[a]) b = idom[b];
				}
				return a;
			};
			for (bool changed = true; changed;) {
				changed = false;
				for (size_t i = 1; i < rpo.size(); i++) {
					const auto b    = rpo[i];
					uint32_t   best = None;
					for (const auto p: pred[b]) {
						if (idom[p] == None) continue;
						best = best == None ? p : intersect(p, best);
					}
					if (best != None && idom[b] != best) {
						idom[b] = best;
						changed = true;
					}
				}
			}
			std::vector<std::vector<uint32_t>> children(n);
			for (size_t i = 1; i < rpo.size(); i++) {
				if (idom[rpo[i]] != None) children[idom[rpo[i]]].push_back(rpo[i]);
			}
			struct GvnEntry {
				uint64_t hash;
				uint32_t inst;
				uint32_t prev;
				uint32_t bucket;
			};
			size_t       cap  = 64;
			const size_t want = static_cast<size_t>(f.end - f.begin) * 2;
			while (cap < want) cap <<= 1;
			std::vector<uint32_t> buckets(cap, None);
			const uint32_t        mask = static_cast<uint32_t>(cap - 1);
			std::vector<GvnEntry> entries;
			entries.reserve(f.end - f.begin);
			std::vector<uint32_t>                  marks(n, 0);
			std::vector<std::pair<uint32_t, bool>> work;
			work.reserve(n * 2);
			work.push_back({0, true});
			while (!work.empty()) {
				const auto [b, enter] = work.back();
				work.pop_back();
				if (!enter) {
					const auto target_size = marks[b];
					while (entries.size() > target_size) {
						const auto& e      = entries.back();
						buckets[e.bucket] = e.prev;
						entries.pop_back();
					}
					continue;
				}
				marks[b] = static_cast<uint32_t>(entries.size());
				for (uint32_t i = blocks[b].begin; i < blocks[b].end; i++) {
					auto& inst = m_insts[i];
					if (inst.removed) continue;
					const auto range = IdOperands(inst);
					if (range.exact) {
						for (uint32_t operand = range.begin; operand < range.end; operand++) {
							auto& id = Operand(inst, operand);
							if (id < m_repl.size() && m_repl[id] != 0) id = Resolve(id);
						}
					}
					if (inst.result == 0 || !Mergeable(inst, f)) continue;
					const auto     hash   = KeyHash(inst);
					const uint32_t bkt    = static_cast<uint32_t>(hash) & mask;
					bool           merged = false;
					for (uint32_t e = buckets[bkt]; e != None; e = entries[e].prev) {
						if (entries[e].hash == hash && SameKey(m_insts[entries[e].inst], inst)) {
							if (inst.result < m_inexact.size() && !m_inexact[inst.result]) {
								m_repl[inst.result] = m_insts[entries[e].inst].result;
								inst.removed        = true;
								m_gone[inst.result] = 1;
								merged              = true;
								any_merged          = true;
							}
							break;
						}
					}
					if (!merged) {
						const uint32_t idx = static_cast<uint32_t>(entries.size());
						entries.push_back({hash, i, buckets[bkt], bkt});
						buckets[bkt] = idx;
					}
				}
				work.push_back({b, false});
				for (auto c = children[b].rbegin(); c != children[b].rend(); ++c) work.push_back({*c, true});
			}
		}
		if (any_merged) {
			for (auto& inst: m_insts) {
				if (!inst.body || inst.removed) continue;
				const auto range = IdOperands(inst);
				if (!range.exact) continue;
				for (uint32_t operand = range.begin; operand < range.end; operand++) {
					auto& id = Operand(inst, operand);
					if (id < m_repl.size() && m_repl[id] != 0) id = Resolve(id);
				}
			}
		}
		std::fill(m_repl.begin(), m_repl.end(), 0);
	}

	bool Mergeable(const Inst& inst, const Function& f) {
		if (IsGvnPure(inst.op)) return true;
		if (inst.op == spv::OpExtInst) {
			const auto number = Operand(inst, 1);
			return Operand(inst, 0) == m_glsl && number != 35 && number != 51;
		}
		if (inst.op == spv::OpFunctionCall) {
			const auto callee = Operand(inst, 0);
			return callee < m_pure_functions.size() && m_pure_functions[callee] != 0 &&
			       (!m_reads_buffers[callee] || !f.writes);
		}
		if (inst.op == spv::OpLoad) {
			const auto n = Operands(inst);
			if (n > 1 && (Operand(inst, 1) & 0x39u) != 0) return false;
			const auto pointer = Operand(inst, 0);
			if (IsFaultPointer(pointer) || IsCoherentPointer(pointer)) return false;
			switch (PointerClass(pointer)) {
				case spv::StorageClassPushConstant:
				case spv::StorageClassUniformConstant:
				case spv::StorageClassUniform: return true;
				case spv::StorageClassStorageBuffer:
				case spv::StorageClassPhysicalStorageBuffer: return !f.writes;
				default: return false;
			}
		}
		return false;
	}

	uint64_t KeyHash(const Inst& inst) {
		uint64_t h = 0x9e3779b97f4a7c15ull ^ inst.op;
		const auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; h ^= h >> 29; };
		mix(inst.type);
		for (uint32_t i = 0; i < Operands(inst); i++) mix(Operand(inst, i));
		mix(inst.result < m_deco.size() ? m_deco[inst.result] : 0);
		return h;
	}

	bool SameKey(const Inst& a, const Inst& b) {
		if (a.op != b.op || a.type != b.type || a.count != b.count) return false;
		const auto da = a.result < m_deco.size() ? m_deco[a.result] : 0;
		const auto db = b.result < m_deco.size() ? m_deco[b.result] : 0;
		if (da != db) return false;
		for (uint32_t i = 0; i < Operands(a); i++) {
			if (Operand(a, i) != Operand(b, i)) return false;
		}
		return true;
	}

	void Write() {
		std::vector<uint32_t> out;
		out.reserve(m_words.size());
		out.insert(out.end(), m_words.begin(), m_words.begin() + 5);
		for (const auto& inst: m_insts) {
			if (inst.removed) continue;
			if ((inst.op == spv::OpDecorate || inst.op == spv::OpName) && m_words[inst.first] < m_gone.size() &&
			    m_gone[m_words[inst.first]]) {
				continue;
			}
			out.insert(out.end(), m_words.begin() + inst.offset, m_words.begin() + inst.offset + inst.count);
		}
		m_words = std::move(out);
	}

	std::vector<uint32_t>& m_words;
	size_t                 m_min_body_words;
	uint32_t               m_fault_buffer = 0;
	uint32_t               m_glsl         = 0;
	std::vector<uint32_t>  m_ptr_class;
	std::vector<uint32_t>  m_ptr_pointee;
	std::vector<uint8_t>   m_coherent;
	std::vector<uint32_t>  m_base;
	std::vector<uint64_t>  m_deco;
	std::vector<Function>  m_functions;
	std::vector<uint8_t>   m_entry_ids;
	std::vector<uint8_t>   m_pure_functions;
	std::vector<uint8_t>   m_reads_buffers;
	std::vector<uint32_t>  m_def_index;
	std::vector<Inst>      m_insts;
	std::vector<uint32_t>  m_type;
	std::vector<uint32_t>  m_owner;
	std::vector<uint8_t>   m_lane_pure;
	std::vector<uint32_t>  m_use_begin;
	std::vector<uint32_t>  m_use_fill;
	std::vector<Use>       m_use_list;
	std::vector<uint32_t>  m_repl;
	std::vector<uint8_t>   m_inexact;
	std::vector<uint8_t>   m_gone;
	ImpliesCache           m_implies;
	size_t                 m_body_words = 0;
	bool                   m_has_select = false;
	bool                   m_ok         = true;
};

}

void ForwardMaskedSelects(std::vector<uint32_t>& module, size_t min_body_words, uint32_t fault_buffer) {
	if (module.size() < min_body_words) {
		return;
	}
	Pass(module, min_body_words, fault_buffer).Run();
}

}
