#include "graphics/shader/recompiler/backend/spirv/SpirvWaveSplit.h"

#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

constexpr uint32_t None                    = UINT32_MAX;
constexpr uint32_t WaveLanes               = 64;
constexpr uint32_t MaxBatch                = 4;
constexpr uint32_t MaxThreads              = 1024;
constexpr uint32_t MaxSharedBytes          = 49152;
constexpr uint32_t MaxRelievedThreads      = 512;
constexpr uint32_t RegisterBoundLoopValues = 48;

struct Inst {
	uint32_t offset = 0;
	uint32_t op     = 0;
	uint32_t count  = 0;
	uint32_t type   = 0;
	uint32_t result = 0;
	uint32_t first  = 0;
};

struct Block {
	uint32_t              label = 0;
	uint32_t              begin = 0;
	uint32_t              end   = 0;
	uint32_t              merge = 0;
	std::vector<uint32_t> successors;
};

struct Function {
	uint32_t id    = 0;
	uint32_t begin = 0;
	uint32_t end   = 0;
};

bool IsSubgroupOp(uint32_t op) {
	switch (op) {
		case spv::OpGroupNonUniformRotateKHR:
		case spv::OpGroupNonUniformQuadAllKHR:
		case spv::OpGroupNonUniformQuadAnyKHR:
		case spv::OpGroupNonUniformPartitionNV:
		case spv::OpSubgroupBallotKHR:
		case spv::OpSubgroupFirstInvocationKHR:
		case spv::OpSubgroupAllKHR:
		case spv::OpSubgroupAnyKHR:
		case spv::OpSubgroupAllEqualKHR:
		case spv::OpSubgroupReadInvocationKHR: return true;
		default: return op >= spv::OpGroupNonUniformElect && op <= spv::OpGroupNonUniformQuadSwap;
	}
}

bool IsReduction(uint32_t op) {
	switch (op) {
		case spv::OpGroupNonUniformIAdd:
		case spv::OpGroupNonUniformSMin:
		case spv::OpGroupNonUniformUMin:
		case spv::OpGroupNonUniformSMax:
		case spv::OpGroupNonUniformUMax:
		case spv::OpGroupNonUniformBitwiseAnd:
		case spv::OpGroupNonUniformBitwiseOr:
		case spv::OpGroupNonUniformBitwiseXor:
		case spv::OpGroupNonUniformLogicalAnd:
		case spv::OpGroupNonUniformLogicalOr:
		case spv::OpGroupNonUniformLogicalXor: return true;
		default: return false;
	}
}

bool UniformResult(uint32_t op) {
	switch (op) {
		case spv::OpGroupNonUniformAll:
		case spv::OpGroupNonUniformAny:
		case spv::OpGroupNonUniformBroadcast:
		case spv::OpGroupNonUniformBroadcastFirst:
		case spv::OpGroupNonUniformBallot: return true;
		default: return IsReduction(op);
	}
}

bool IsImageOp(uint32_t op) {
	return (op >= spv::OpImageSampleImplicitLod && op <= spv::OpImageWrite) || op == spv::OpImageTexelPointer ||
	       (op >= spv::OpImageQuerySizeLod && op <= spv::OpImageQuerySamples) ||
	       (op >= spv::OpImageSparseSampleImplicitLod && op <= spv::OpImageSparseRead);
}

bool IsImageRead(uint32_t op) {
	return (op >= spv::OpImageSampleImplicitLod && op <= spv::OpImageRead) ||
	       (op >= spv::OpImageSparseSampleImplicitLod && op <= spv::OpImageSparseRead);
}

bool IsAtomic(uint32_t op) {
	return (op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) || op == spv::OpAtomicFlagTestAndSet || op == spv::OpAtomicFlagClear ||
	       op == spv::OpAtomicFMinEXT || op == spv::OpAtomicFMaxEXT || op == spv::OpAtomicFAddEXT;
}

bool IsRayQuery(uint32_t op) {
	return (op >= spv::OpRayQueryInitializeKHR && op <= spv::OpRayQueryGetIntersectionTypeKHR) ||
	       (op >= spv::OpRayQueryGetRayTMinKHR && op <= spv::OpRayQueryGetIntersectionWorldToObjectKHR);
}

class WaveSplit {
public:
	WaveSplit(const std::vector<uint32_t>& words, const SplitHints* hints): m_in(words) {
		if (hints != nullptr) {
			m_unordered = hints->unordered_updates;
		}
	}

	bool Run(std::vector<uint32_t>& out, std::string& refusal) {
		if (!Parse(refusal) || !Check(refusal)) {
			return false;
		}
		Analyze();
		if (!CheckUniform(refusal) || !PlaceSharedBarriers(refusal) || !WorthSplitting(refusal)) {
			return false;
		}
		Rewrite(out);
		return true;
	}

private:
	enum IdFlag : uint8_t {
		IdFlagConst         = 1u << 0,
		IdFlagTrue          = 1u << 1,
		IdFlagFalse         = 1u << 2,
		IdFlagStoredPrivate = 1u << 3,
		IdFlagBit32Type     = 1u << 4,
		IdFlagMoved         = 1u << 5,
		IdFlagInt32Type     = 1u << 6,
	};

	enum InstFlag : uint8_t {
		InstFlagBarrierBefore = 1u << 0,
		InstFlagBarrierAfter  = 1u << 1,
		InstFlagLastLaneStore = 1u << 2,
	};

	const std::vector<uint32_t>& m_in;
	std::vector<std::pair<uint32_t, SplitHints::Update>> m_unordered;
	std::vector<Inst>                                    m_insts;
	std::vector<uint32_t>                                m_def;
	std::vector<Function>                                m_functions;
	std::vector<Block>                                   m_blocks;
	std::vector<uint32_t>                                m_block_of;
	std::vector<uint32_t>                                m_label_block;
	std::vector<uint32_t>                                m_builtin;
	std::vector<std::pair<uint32_t, uint32_t>>           m_builtin_list;
	std::vector<uint32_t>                                m_var_class;
	std::vector<uint32_t>                                m_vars;
	std::vector<uint32_t>                                m_ptr_class;
	std::vector<uint32_t>                                m_ptr_pointee;
	std::vector<uint32_t>                                m_const;
	std::vector<uint8_t>                                 m_id_flags;
	std::vector<uint8_t>                                 m_impure;
	std::vector<uint8_t>                                 m_reads_workgroup;
	std::vector<uint32_t>                                m_shared_writes;
	std::vector<uint8_t>                                 m_inst_flags;
	bool                                                 m_has_last_lane_stores = false;
	struct PredicatedStore {
		uint32_t store = 0;
		uint32_t cond = 0;
		bool     invert = false;
		uint32_t merge_label = 0;
		uint32_t body_block = 0;
	};
	std::vector<PredicatedStore> m_predicated_stores;
	std::vector<uint32_t>        m_predicated_index;
	std::vector<uint8_t>         m_skipped_blocks;
	uint64_t                     m_shared_bytes = 0;

	uint32_t m_orig_bound     = 0;
	uint32_t m_bound          = 0;
	uint32_t m_u32            = 0;
	uint32_t m_bool           = 0;
	uint32_t m_glsl           = 0;
	uint32_t m_entry          = 0;
	uint32_t m_entry_point    = None;
	uint32_t m_entry_function = None;
	uint32_t m_first_function = None;
	uint32_t m_last_decoration = None;
	uint32_t m_memory_model   = None;
	uint32_t m_lii            = 0;
	uint32_t m_subgroup_lane  = 0;
	uint32_t m_lid            = 0;
	uint32_t m_gid            = 0;
	uint32_t m_wgid           = 0;
	uint32_t m_uvec4          = 0;
	uint32_t m_local_size     = None;
	uint32_t m_size[3]        = {1, 1, 1};
	uint32_t m_threads        = WaveLanes;
	uint32_t m_waves          = 1;
	uint32_t m_batch          = MaxBatch;
	uint32_t m_void           = 0;
	uint32_t m_sync_fn_type   = 0;
	uint64_t              m_caps_lo        = 0;
	std::vector<uint32_t> m_caps_hi;
	bool                  m_caps_done      = false;
	bool                  m_writes_buffers = false;
	bool                  m_writes_images  = false;

	std::vector<uint8_t> m_div;
	std::vector<uint8_t> m_var_div;
	std::vector<uint8_t> m_block_div;
	std::vector<uint8_t> m_phi_div;

	bool HasFlag(uint32_t id, IdFlag flag) const {
		return id < m_orig_bound && (m_id_flags[id] & static_cast<uint8_t>(flag)) != 0u;
	}

	uint32_t LookupU32(const std::vector<uint32_t>& table, uint32_t id) const {
		return id < m_orig_bound ? table[id] : None;
	}

	bool TryConst(uint32_t id, uint32_t& out) const {
		if (!HasFlag(id, IdFlagConst)) return false;
		out = m_const[id];
		return true;
	}

	void AddCap(uint32_t cap) {
		if (cap < 64u) {
			m_caps_lo |= (uint64_t {1} << cap);
		} else if (std::find(m_caps_hi.begin(), m_caps_hi.end(), cap) == m_caps_hi.end()) {
			m_caps_hi.push_back(cap);
		}
	}

	bool HasCap(uint32_t cap) const {
		if (cap < 64u) return (m_caps_lo & (uint64_t {1} << cap)) != 0u;
		return std::find(m_caps_hi.begin(), m_caps_hi.end(), cap) != m_caps_hi.end();
	}

	const SplitHints::Update* FindUnordered(uint32_t pointer) const {
		for (const auto& [ptr, update]: m_unordered) {
			if (ptr == pointer) return &update;
		}
		return nullptr;
	}

	uint32_t Word(const Inst& inst, uint32_t index) const { return m_in[inst.first + index]; }
	uint32_t Operands(const Inst& inst) const { return inst.offset + inst.count - inst.first; }

	bool Parse(std::string& refusal) {
		if (m_in.size() < 5 || m_in[0] != spv::MagicNumber) {
			refusal = "not a SPIR-V module";
			return false;
		}
		m_orig_bound = m_in[3];
		m_bound      = m_orig_bound;
		m_def.assign(m_orig_bound, None);
		m_label_block.assign(m_orig_bound, None);
		m_builtin.assign(m_orig_bound, None);
		m_var_class.assign(m_orig_bound, None);
		m_ptr_class.assign(m_orig_bound, None);
		m_ptr_pointee.assign(m_orig_bound, None);
		m_const.assign(m_orig_bound, 0u);
		m_id_flags.assign(m_orig_bound, 0u);
		m_impure_index.assign(m_orig_bound, None);
		m_insts.reserve(m_in.size() / 4u);
		Function* function = nullptr;
		for (size_t i = 5; i < m_in.size();) {
			Inst inst;
			inst.offset = static_cast<uint32_t>(i);
			inst.op     = m_in[i] & spv::OpCodeMask;
			inst.count  = m_in[i] >> spv::WordCountShift;
			if (inst.count == 0 || i + inst.count > m_in.size()) {
				refusal = "malformed instruction";
				return false;
			}
			bool has_result = false;
			bool has_type   = false;
			spv::HasResultAndType(static_cast<spv::Op>(inst.op), &has_result, &has_type);
			const uint32_t header_words = 1u + (has_type ? 1u : 0u) + (has_result ? 1u : 0u);
			if (inst.count < header_words) {
				refusal = "malformed instruction";
				return false;
			}
			uint32_t at = inst.offset + 1;
			if (has_type) inst.type = m_in[at++];
			if (has_result) inst.result = m_in[at++];
			inst.first       = at;
			const auto index = static_cast<uint32_t>(m_insts.size());
			if (inst.result != 0 && inst.result < m_bound) m_def[inst.result] = index;
			switch (inst.op) {
				case spv::OpTypeInt:
					if (Word(inst, 0) == 32u) {
						if (inst.result < m_orig_bound) m_id_flags[inst.result] |= IdFlagBit32Type | IdFlagInt32Type;
						if (Word(inst, 1) == 0u) m_u32 = inst.result;
					}
					break;
				case spv::OpTypeFloat:
					if (Word(inst, 0) == 32u && inst.result < m_orig_bound) m_id_flags[inst.result] |= IdFlagBit32Type;
					break;
				case spv::OpTypeBool: m_bool = inst.result; break;
				case spv::OpTypeVoid: m_void = inst.result; break;
				case spv::OpTypeVector:
					if (Word(inst, 0) == m_u32 && Word(inst, 1) == 4u) m_uvec4 = inst.result;
					break;
				case spv::OpTypePointer:
					if (inst.result < m_orig_bound) {
						m_ptr_class[inst.result]   = Word(inst, 0);
						m_ptr_pointee[inst.result] = Word(inst, 1);
					}
					break;
				case spv::OpVariable:
					if (inst.result < m_orig_bound) {
						if (m_var_class[inst.result] == None) m_vars.push_back(inst.result);
						m_var_class[inst.result] = Word(inst, 0);
					}
					break;
				case spv::OpConstant:
					if (Operands(inst) == 1u && inst.result < m_orig_bound && HasFlag(inst.type, IdFlagInt32Type)) {
						m_const[inst.result] = Word(inst, 0);
						m_id_flags[inst.result] |= IdFlagConst;
					}
					break;
				case spv::OpConstantTrue:
					if (inst.result < m_orig_bound) m_id_flags[inst.result] |= IdFlagTrue;
					break;
				case spv::OpConstantFalse:
					if (inst.result < m_orig_bound) m_id_flags[inst.result] |= IdFlagFalse;
					break;
				case spv::OpCapability: AddCap(Word(inst, 0)); break;
				case spv::OpExtInstImport:
					if (Operands(inst) >= 4u &&
					    std::strncmp(reinterpret_cast<const char*>(&m_in[inst.first]), "GLSL.std.450",
					                 Operands(inst) * 4u) == 0) {
						m_glsl = inst.result;
					}
					break;
				case spv::OpMemoryModel: m_memory_model = index; break;
				case spv::OpEntryPoint:
					if (m_entry_point != None) {
						refusal = "more than one entry point";
						return false;
					}
					if (m_in[inst.offset + 1] != spv::ExecutionModelGLCompute) {
						refusal = "not a compute entry point";
						return false;
					}
					m_entry_point = index;
					m_entry       = m_in[inst.offset + 2];
					break;
				case spv::OpExecutionMode:
					if (m_in[inst.offset + 2] == spv::ExecutionModeDerivativeGroupQuadsKHR ||
					    m_in[inst.offset + 2] == spv::ExecutionModeDerivativeGroupLinearKHR) {
						refusal = "compute derivatives group invocations by the workgroup layout";
						return false;
					}
					if (m_in[inst.offset + 2] == spv::ExecutionModeLocalSize) {
						const uint64_t threads =
						    uint64_t {m_in[inst.offset + 3]} * m_in[inst.offset + 4] * m_in[inst.offset + 5];
						if (threads == 0 || threads % WaveLanes != 0 || threads > MaxThreads) {
							refusal = "workgroup is not whole waves";
							return false;
						}
						m_local_size = index;
						m_threads    = static_cast<uint32_t>(threads);
						m_waves      = m_threads / WaveLanes;
						for (uint32_t k = 0; k < 3; k++) m_size[k] = m_in[inst.offset + 3 + k];
					}
					break;
				case spv::OpExecutionModeId:
					refusal = "workgroup size given by id";
					return false;
				case spv::OpDecorate:
				case spv::OpMemberDecorate:
				case spv::OpDecorateId:
				case spv::OpDecorateString:
				case spv::OpMemberDecorateString:
					m_last_decoration = index;
					if (inst.op == spv::OpDecorate && Word(inst, 1) == spv::DecorationBuiltIn) {
						const auto target = Word(inst, 0);
						const auto builtin = Word(inst, 2);
						if (target < m_orig_bound) {
							if (m_builtin[target] == None) {
								m_builtin_list.emplace_back(target, builtin);
							} else {
								for (auto& [id, val]: m_builtin_list) {
									if (id == target) {
										val = builtin;
										break;
									}
								}
							}
							m_builtin[target] = builtin;
						}
					}
					break;
				case spv::OpFunction:
					if (m_first_function == None) m_first_function = index;
					m_functions.push_back({inst.result, index, index});
					function = &m_functions.back();
					break;
				case spv::OpFunctionEnd:
					if (function != nullptr) function->end = index;
					function = nullptr;
					break;
				case spv::OpStore:
				case spv::OpCopyMemory:
				case spv::OpCopyMemorySized:
					if (const auto root = Root(m_in[inst.first]);
					    LookupU32(m_var_class, root) == spv::StorageClassPrivate) {
						m_id_flags[root] |= IdFlagStoredPrivate;
					}
					break;
				default: break;
			}
			m_insts.push_back(inst);
			i += inst.count;
		}
		if (m_entry_point == None || m_u32 == 0 || m_bool == 0 || m_void == 0 || m_first_function == None ||
		    m_memory_model == None || m_local_size == None) {
			refusal = "module lacks an entry point or basic types";
			return false;
		}
		m_inst_flags.assign(m_insts.size(), 0u);
		for (const auto& [variable, builtin]: m_builtin_list) {
			switch (builtin) {
				case spv::BuiltInLocalInvocationIndex: m_lii = variable; break;
				case spv::BuiltInSubgroupLocalInvocationId: m_subgroup_lane = variable; break;
				case spv::BuiltInLocalInvocationId: m_lid = variable; break;
				case spv::BuiltInGlobalInvocationId: m_gid = variable; break;
				case spv::BuiltInWorkgroupId: m_wgid = variable; break;
				case spv::BuiltInWorkgroupSize:
					refusal = "module reads the workgroup size builtin";
					return false;
				case spv::BuiltInSubgroupSize:
				case spv::BuiltInNumSubgroups:
				case spv::BuiltInSubgroupId:
				case spv::BuiltInSubgroupEqMask:
				case spv::BuiltInSubgroupGeMask:
				case spv::BuiltInSubgroupGtMask:
				case spv::BuiltInSubgroupLeMask:
				case spv::BuiltInSubgroupLtMask:
					refusal = "module reads a subgroup layout builtin";
					return false;
				default: break;
			}
		}
		for (uint32_t f = 0; f < m_functions.size(); f++) {
			if (m_functions[f].id == m_entry) m_entry_function = f;
		}
		if (m_entry_function == None) {
			refusal = "entry function not found";
			return false;
		}
		for (const auto& inst: m_insts) {
			if (inst.op != spv::OpFunctionCall) continue;
			for (uint32_t k = 1; k < Operands(inst); k++) {
				const auto root = Root(Word(inst, k));
				if (LookupU32(m_var_class, root) == spv::StorageClassPrivate) m_id_flags[root] |= IdFlagStoredPrivate;
			}
		}
		BuildBlocks();
		return true;
	}

	uint32_t Root(uint32_t pointer) const {
		for (uint32_t guard = 0; guard < 64 && pointer < m_bound && m_def[pointer] != None; guard++) {
			const auto& def = m_insts[m_def[pointer]];
			if (def.op != spv::OpAccessChain && def.op != spv::OpInBoundsAccessChain &&
			    def.op != spv::OpPtrAccessChain && def.op != spv::OpCopyObject) {
				break;
			}
			pointer = Word(def, 0);
		}
		return pointer;
	}

	void BuildBlocks() {
		const auto& function = m_functions[m_entry_function];
		m_block_of.assign(m_insts.size(), None);
		Block* block = nullptr;
		for (uint32_t i = function.begin; i <= function.end; i++) {
			const auto& inst = m_insts[i];
			if (inst.op == spv::OpLabel) {
				if (inst.result < m_orig_bound) m_label_block[inst.result] = static_cast<uint32_t>(m_blocks.size());
				m_blocks.push_back({inst.result, i, i, 0, {}});
				block = &m_blocks.back();
			}
			if (block == nullptr) continue;
			m_block_of[i] = static_cast<uint32_t>(m_blocks.size() - 1);
			switch (inst.op) {
				case spv::OpSelectionMerge:
				case spv::OpLoopMerge: block->merge = Word(inst, 0); break;
				case spv::OpBranch: block->successors = {Word(inst, 0)}; break;
				case spv::OpBranchConditional: block->successors = {Word(inst, 1), Word(inst, 2)}; break;
				case spv::OpSwitch:
					block->successors.push_back(Word(inst, 1));
					for (uint32_t k = 3; k < Operands(inst); k += 2) block->successors.push_back(Word(inst, k));
					break;
				default: break;
			}
			if (inst.op == spv::OpBranch || inst.op == spv::OpBranchConditional || inst.op == spv::OpSwitch ||
			    inst.op == spv::OpReturn || inst.op == spv::OpReturnValue || inst.op == spv::OpKill ||
			    inst.op == spv::OpUnreachable || inst.op == spv::OpTerminateInvocation) {
				block->end = i;
				block      = nullptr;
			}
		}
	}

	uint32_t ValueType(uint32_t id) const { return id < m_bound && m_def[id] != None ? m_insts[m_def[id]].type : 0; }

	uint32_t ScopeOf(const Inst& inst) const {
		uint32_t val = None;
		return TryConst(Word(inst, 0), val) ? val : None;
	}

	bool Check(std::string& refusal) {
		uint64_t shared_bytes = 0;
		for (const auto variable: m_vars) {
			if (m_var_class[variable] != spv::StorageClassWorkgroup) continue;
			const auto& def  = m_insts[m_def[variable]];
			const auto  type = LookupU32(m_ptr_pointee, def.type);
			if (type == None || type >= m_bound || m_def[type] == None) {
				refusal = "workgroup memory of an unknown size";
				return false;
			}
			const auto& arr      = m_insts[m_def[type]];
			uint32_t    arr_len  = 0;
			if (arr.op != spv::OpTypeArray || !HasFlag(Word(arr, 0), IdFlagBit32Type) ||
			    !TryConst(Word(arr, 1), arr_len)) {
				refusal = "workgroup memory of an unknown size";
				return false;
			}
			shared_bytes += uint64_t {arr_len} * 4u;
		}
		m_shared_bytes            = shared_bytes;
		const uint64_t sync_bytes = m_waves > 1 ? uint64_t {m_waves} * 4u : 0u;
		m_batch                   = MaxBatch;
		while (m_batch > 1 && shared_bytes + sync_bytes + uint64_t {m_waves} * ExchangeWords() * 4u > MaxSharedBytes) {
			m_batch /= 2;
		}
		if (shared_bytes + sync_bytes + uint64_t {m_waves} * ExchangeWords() * 4u > MaxSharedBytes) {
			refusal = "no workgroup memory left for the exchange";
			return false;
		}
		const auto& entry = m_functions[m_entry_function];
		for (uint32_t i = m_first_function; i < m_insts.size(); i++) {
			const auto& inst     = m_insts[i];
			const bool  in_entry = i >= entry.begin && i <= entry.end;
			if (inst.op == spv::OpImageWrite || inst.op == spv::OpImageTexelPointer) m_writes_images = true;
			if (inst.op == spv::OpStore || inst.op == spv::OpCopyMemory || inst.op == spv::OpCopyMemorySized ||
			    (IsAtomic(inst.op) && inst.op != spv::OpAtomicLoad)) {
				m_writes_buffers = m_writes_buffers || IsBufferPointer(Word(inst, 0));
			}
			if (inst.op == spv::OpStore || inst.op == spv::OpCopyMemory || inst.op == spv::OpCopyMemorySized ||
			    (IsAtomic(inst.op) && inst.op != spv::OpAtomicLoad)) {
				const auto root = Root(Word(inst, 0));
				if (LookupU32(m_var_class, root) == spv::StorageClassWorkgroup) {
					if (!in_entry) {
						refusal = "workgroup memory written outside the entry function";
						return false;
					}
					m_shared_writes.push_back(i);
				}
			}
			if ((inst.op == spv::OpCopyObject || inst.op == spv::OpPtrAccessChain || inst.op == spv::OpFunctionCall) &&
			    Operands(inst) > 0) {
				for (uint32_t k = 0; k < Operands(inst); k++) {
					const auto id      = Word(inst, k);
					const auto root    = Root(id);
					const auto builtin = LookupU32(m_builtin, root);
					if (builtin != None && LookupU32(m_var_class, root) != None &&
					    (builtin == spv::BuiltInLocalInvocationIndex || builtin == spv::BuiltInLocalInvocationId ||
					     builtin == spv::BuiltInGlobalInvocationId ||
					     builtin == spv::BuiltInSubgroupLocalInvocationId) &&
					    (inst.op != spv::OpFunctionCall || k > 0)) {
						refusal = "thread id builtin used through a copied pointer";
						return false;
					}
				}
			}
			if (inst.op == spv::OpControlBarrier) {
				if (!in_entry) {
					refusal = "barrier outside the entry function";
					return false;
				}
			}
			if ((inst.op >= spv::OpGroupAll && inst.op <= spv::OpGroupSMax) ||
			    (inst.op >= spv::OpSubgroupBallotKHR && inst.op <= spv::OpSubgroupReadInvocationKHR) ||
			    (inst.op >= spv::OpGroupIAddNonUniformAMD && inst.op <= spv::OpGroupSMaxNonUniformAMD)) {
				refusal = "group operation outside the supported set";
				return false;
			}
			if (!IsSubgroupOp(inst.op)) continue;
			if (!in_entry) {
				refusal = "subgroup operation outside the entry function";
				return false;
			}
			if (ScopeOf(inst) != spv::ScopeSubgroup) {
				refusal = "subgroup operation with another scope";
				return false;
			}
			switch (inst.op) {
				case spv::OpGroupNonUniformElect:
				case spv::OpGroupNonUniformAll:
				case spv::OpGroupNonUniformAny:
				case spv::OpGroupNonUniformBallotBitExtract:
				case spv::OpGroupNonUniformBallotFindLSB:
				case spv::OpGroupNonUniformBallotFindMSB: break;
				case spv::OpGroupNonUniformBallot:
					if (ValueTypeIsUvec4(inst.type)) break;
					refusal = "ballot of another type";
					return false;
				case spv::OpGroupNonUniformBallotBitCount:
					if (Word(inst, 1) <= spv::GroupOperationExclusiveScan) break;
					refusal = "clustered ballot count";
					return false;
				case spv::OpGroupNonUniformBroadcast:
				case spv::OpGroupNonUniformBroadcastFirst:
				case spv::OpGroupNonUniformShuffle:
					if (inst.type == m_bool || HasFlag(inst.type, IdFlagBit32Type)) break;
					refusal = "shuffle of a value wider than 32 bits";
					return false;
				case spv::OpGroupNonUniformShuffleXor: {
					uint32_t mask = 0u;
					if (Operands(inst) == 3u && TryConst(Word(inst, 2), mask) && mask < 32u &&
					    (inst.type == m_bool || HasFlag(inst.type, IdFlagBit32Type))) {
						break;
					}
					refusal = "unsupported subgroup operation";
					return false;
				}
				case spv::OpGroupNonUniformQuadBroadcast: {
					uint32_t lane = 0u;
					if (Operands(inst) == 3u && TryConst(Word(inst, 2), lane) && lane < 4u &&
					    (inst.type == m_bool || HasFlag(inst.type, IdFlagBit32Type))) {
						break;
					}
					refusal = "unsupported subgroup operation";
					return false;
				}
				default:
					if (IsReduction(inst.op) && Word(inst, 1) == spv::GroupOperationReduce && Operands(inst) == 3u &&
					    (inst.type == m_bool || HasFlag(inst.type, IdFlagBit32Type))) {
						break;
					}
					refusal = "unsupported subgroup operation";
					return false;
			}
		}
		return true;
	}

	uint32_t SlotStride() const { return WaveLanes * m_batch + (m_predicated_stores.empty() ? 0u : 2u); }

	uint32_t ExchangeWords() const { return 2u * SlotStride(); }

	bool DefinedInBlock(uint32_t b, uint32_t id) const {
		return id < m_bound && m_def[id] != None && m_block_of[m_def[id]] == b;
	}

	bool LaneIndexLoad(uint32_t id) const {
		if (id >= m_bound || m_def[id] == None) return false;
		const auto& load = m_insts[m_def[id]];
		if (load.op != spv::OpLoad) return false;
		const auto pointer = Word(load, 0);
		if (m_lii != 0 && pointer == m_lii) return true;
		if (pointer >= m_bound || m_def[pointer] == None || m_size[0] % WaveLanes != 0) return false;
		const auto& chain = m_insts[m_def[pointer]];
		if ((chain.op != spv::OpAccessChain && chain.op != spv::OpInBoundsAccessChain) || Operands(chain) != 2) return false;
		const auto variable = Word(chain, 0);
		uint32_t   axis     = 0;
		return (variable == m_lid || variable == m_gid) && variable != 0 && TryConst(Word(chain, 1), axis) && axis == 0;
	}

	bool WaveIndexOfLane(const Inst& inst) const {
		if ((inst.op != spv::OpUDiv && inst.op != spv::OpShiftRightLogical) || Operands(inst) != 2) {
			return false;
		}
		if (!LaneIndexLoad(Word(inst, 0))) return false;
		uint32_t divisor = 0;
		if (!TryConst(Word(inst, 1), divisor)) return false;
		return inst.op == spv::OpUDiv ? divisor != 0 && divisor % WaveLanes == 0
		                              : divisor >= 6u && divisor < 32u;
	}

	bool UniformVoteMerge(const Inst& inst) const {
		if ((inst.op != spv::OpLogicalAnd && inst.op != spv::OpLogicalOr) || Operands(inst) != 2) {
			return false;
		}
		const auto want  = inst.op == spv::OpLogicalAnd ? spv::OpGroupNonUniformAll : spv::OpGroupNonUniformAny;
		const auto match = [&](uint32_t vote_id, uint32_t pred_id) {
			if (vote_id >= m_bound || m_def[vote_id] == None) return false;
			const auto& def = m_insts[m_def[vote_id]];
			return def.op == want && Operands(def) >= 2 && Word(def, 1) == pred_id;
		};
		return match(Word(inst, 0), Word(inst, 1)) || match(Word(inst, 1), Word(inst, 0));
	}

	bool ValueTypeIsUvec4(uint32_t type) const {
		if (type >= m_bound || m_def[type] == None) return false;
		const auto& def = m_insts[m_def[type]];
		return def.op == spv::OpTypeVector && Word(def, 0) == m_u32 && Word(def, 1) == 4u;
	}

	bool Div(uint32_t id) const { return id < m_bound && m_div[id] != 0; }

	bool IsBufferPointer(uint32_t pointer) const {
		const auto storage = LookupU32(m_ptr_class, ValueType(pointer));
		return storage == spv::StorageClassStorageBuffer || storage == spv::StorageClassPhysicalStorageBuffer ||
		       storage == spv::StorageClassUniform;
	}

	bool LoadDivergent(uint32_t pointer) const {
		if (Div(pointer)) return true;
		if (m_writes_buffers && IsBufferPointer(pointer)) return true;
		const auto root    = Root(pointer);
		const auto storage = LookupU32(m_var_class, root);
		if (storage == None) return Div(root);
		switch (storage) {
			case spv::StorageClassInput: {
				const auto builtin = LookupU32(m_builtin, root);
				return builtin == None || (builtin != spv::BuiltInWorkgroupId &&
				                           builtin != spv::BuiltInNumWorkgroups &&
				                           builtin != spv::BuiltInWorkgroupSize);
			}
			case spv::StorageClassUniform:
			case spv::StorageClassUniformConstant:
			case spv::StorageClassPushConstant:
			case spv::StorageClassStorageBuffer:
			case spv::StorageClassPhysicalStorageBuffer: return false;
			case spv::StorageClassFunction: return m_var_div[root] != 0;
			case spv::StorageClassPrivate: return m_var_div[root] != 0;
			default: return true;
		}
	}

	void ComputeImpure() {
		m_impure.assign(m_functions.size(), 0);
		m_reads_workgroup.assign(m_functions.size(), 0);
		for (uint32_t f = 0; f < m_functions.size(); f++) {
			if (m_functions[f].id < m_orig_bound) m_impure_index[m_functions[f].id] = f;
		}
		const auto is_workgroup_ptr = [&](uint32_t ptr) {
			return LookupU32(m_ptr_class, ValueType(ptr)) == spv::StorageClassWorkgroup ||
			       LookupU32(m_var_class, Root(ptr)) == spv::StorageClassWorkgroup;
		};
		for (bool changed = true; changed;) {
			changed = false;
			for (uint32_t f = 0; f < m_functions.size(); f++) {
				if ((m_impure[f] != 0 && m_reads_workgroup[f] != 0) || f == m_entry_function) continue;
				for (uint32_t i = m_functions[f].begin; i <= m_functions[f].end; i++) {
					const auto& inst = m_insts[i];
					bool        bad  = (IsImageOp(inst.op) && (!IsImageRead(inst.op) || m_writes_images)) ||
					           IsAtomic(inst.op) || IsRayQuery(inst.op) || IsSubgroupOp(inst.op);
					bool reads_wg = IsAtomic(inst.op) && is_workgroup_ptr(Word(inst, 0));
					if (inst.op == spv::OpLoad) {
						bad = bad || (m_writes_buffers && IsBufferPointer(Word(inst, 0)));
						const auto root    = Root(Word(inst, 0));
						const auto storage = LookupU32(m_var_class, root);
						bad = bad || (storage != None &&
						              (storage == spv::StorageClassInput ||
						               storage == spv::StorageClassWorkgroup ||
						               (storage == spv::StorageClassPrivate && HasFlag(root, IdFlagStoredPrivate))));
						reads_wg = reads_wg || is_workgroup_ptr(Word(inst, 0));
					}
					if (inst.op == spv::OpCopyMemory || inst.op == spv::OpCopyMemorySized) {
						reads_wg = reads_wg || is_workgroup_ptr(Word(inst, 0)) || is_workgroup_ptr(Word(inst, 1));
					}
					if (inst.op == spv::OpFunctionCall) {
						const auto callee = LookupU32(m_impure_index, Word(inst, 0));
						bad      = bad || callee == None || m_impure[callee] != 0;
						reads_wg = reads_wg || callee == None || m_reads_workgroup[callee] != 0;
					}
					if (bad && m_impure[f] == 0) {
						m_impure[f] = 1;
						changed     = true;
					}
					if (reads_wg && m_reads_workgroup[f] == 0) {
						m_reads_workgroup[f] = 1;
						changed              = true;
					}
					if (m_impure[f] != 0 && m_reads_workgroup[f] != 0) break;
				}
			}
		}
	}

	std::vector<uint32_t> m_impure_index;

	bool CallDivergent(const Inst& inst) const {
		const auto callee = LookupU32(m_impure_index, Word(inst, 0));
		return callee == None || m_impure[callee] != 0;
	}

	bool CallReadsWorkgroup(const Inst& inst) const {
		const auto callee = LookupU32(m_impure_index, Word(inst, 0));
		return callee == None || m_reads_workgroup[callee] != 0;
	}

	bool AnyOperandDivergent(const Inst& inst) const {
		const auto n = Operands(inst);
		for (uint32_t k = 0; k < n; k++) {
			if (inst.op == spv::OpExtInst && k == 1u) continue;
			if (Div(Word(inst, k))) return true;
		}
		return false;
	}

	std::vector<uint32_t> Reach(const Block& from, uint32_t stop) const {
		std::vector<uint32_t> seen;
		std::vector<uint8_t>  mark(m_blocks.size(), 0);
		std::vector<uint32_t> work(from.successors.begin(), from.successors.end());
		while (!work.empty()) {
			const auto label = work.back();
			work.pop_back();
			const auto found = LookupU32(m_label_block, label);
			if (label == stop || found == None || mark[found] != 0) continue;
			mark[found] = 1;
			seen.push_back(found);
			for (const auto next: m_blocks[found].successors) work.push_back(next);
		}
		return seen;
	}

	void Analyze() {
		m_div.assign(m_bound, 0);
		m_var_div.assign(m_bound, 0);
		m_block_div.assign(m_blocks.size(), 0);
		m_phi_div.assign(m_blocks.size(), 0);
		ComputeImpure();
		const uint32_t        block_count = static_cast<uint32_t>(m_blocks.size());
		std::vector<uint32_t> label_to_block(m_bound, None);
		std::vector<uint8_t>  is_loop(block_count, 0);
		std::vector<uint32_t> loop_headers;
		std::vector<uint32_t> cond_blocks;
		for (uint32_t b = 0; b < block_count; b++) {
			const auto& block = m_blocks[b];
			if (block.label < m_bound) label_to_block[block.label] = b;
			if (block.end > block.begin && m_insts[block.end - 1].op == spv::OpLoopMerge) {
				is_loop[b] = 1;
				loop_headers.push_back(b);
			}
			const auto term_op = m_insts[block.end].op;
			if (term_op == spv::OpBranchConditional || term_op == spv::OpSwitch) {
				cond_blocks.push_back(b);
			}
		}
		std::vector<uint32_t>              mark(block_count, 0);
		uint32_t                           mark_gen = 0;
		std::vector<uint32_t>              work;
		std::vector<std::vector<uint32_t>> regions(block_count);
		std::vector<std::vector<uint32_t>> enclosing;
		bool                               regions_built = false;
		const auto                         reach_into    = [&](uint32_t from_block, uint32_t stop_label, std::vector<uint32_t>& out) {
			out.clear();
			mark_gen++;
			work.clear();
			for (const auto next: m_blocks[from_block].successors) {
				if (next == stop_label || next >= m_bound) continue;
				const auto nb = label_to_block[next];
				if (nb != None) work.push_back(nb);
			}
			while (!work.empty()) {
				const auto nb = work.back();
				work.pop_back();
				if (mark[nb] == mark_gen) continue;
				mark[nb] = mark_gen;
				out.push_back(nb);
				for (const auto next: m_blocks[nb].successors) {
					if (next == stop_label || next >= m_bound) continue;
					const auto target = label_to_block[next];
					if (target != None && mark[target] != mark_gen) work.push_back(target);
				}
			}
		};
		const auto ensure_regions = [&]() {
			if (regions_built) return;
			regions_built = true;
			enclosing.resize(block_count);
			for (uint32_t h = 0; h < block_count; h++) {
				const auto& outer = m_blocks[h];
				if (outer.merge == 0) continue;
				reach_into(h, outer.merge, regions[h]);
				for (const auto inner: regions[h]) enclosing[inner].push_back(h);
			}
		};
		const auto& entry = m_functions[m_entry_function];
		for (uint32_t i = m_first_function; i < m_insts.size(); i++) {
			const auto& inst = m_insts[i];
			if (i >= entry.begin && i <= entry.end) {
				if (inst.op != spv::OpFunctionCall) continue;
				for (uint32_t k = 1; k < Operands(inst); k++) {
					const auto root = Root(Word(inst, k));
					if (LookupU32(m_var_class, root) != None) m_var_div[root] = 1;
				}
				continue;
			}
			if (inst.op == spv::OpStore || inst.op == spv::OpCopyMemory || inst.op == spv::OpCopyMemorySized ||
			    IsAtomic(inst.op)) {
				const auto root = Root(m_in[inst.first]);
				if (root < m_bound) m_var_div[root] = 1;
			}
		}
		std::vector<uint8_t>  branch_done(block_count, 0);
		std::vector<uint32_t> exits;
		std::vector<uint32_t> targeted;
		for (bool changed = true; changed;) {
			changed           = false;
			const auto divide = [&](uint32_t id) {
				if (id < m_bound && m_div[id] == 0) {
					m_div[id] = 1;
					changed   = true;
				}
			};
			const auto divide_block = [&](uint32_t b) {
				if (m_block_div[b] == 0) {
					m_block_div[b] = 1;
					changed        = true;
				}
			};
			const auto divide_phis = [&](uint32_t label) {
				const auto nb = label < m_bound ? label_to_block[label] : None;
				if (nb != None && m_phi_div[nb] == 0) {
					m_phi_div[nb] = 1;
					changed       = true;
				}
			};
			for (uint32_t i = entry.begin; i <= entry.end; i++) {
				const auto& inst = m_insts[i];
				const auto  b    = m_block_of[i];
				if (b == None) continue;
				const bool in_div = m_block_div[b] != 0;
				if (inst.op == spv::OpStore) {
					const auto root = Root(Word(inst, 0));
					if (root < m_bound && m_var_div[root] == 0 && (in_div || Div(Word(inst, 1)) || Div(Word(inst, 0)))) {
						m_var_div[root] = 1;
						changed         = true;
					}
					continue;
				}
				if (inst.op == spv::OpCopyMemory || inst.op == spv::OpCopyMemorySized) {
					const auto root = Root(m_in[inst.first]);
					if (root < m_bound && m_var_div[root] == 0) {
						m_var_div[root] = 1;
						changed         = true;
					}
					continue;
				}
				if (inst.result == 0 || inst.type == 0 || (inst.result < m_bound && m_div[inst.result] != 0)) continue;
				bool d = in_div;
				switch (inst.op) {
					case spv::OpPhi:
						d = d || m_phi_div[b] != 0;
						for (uint32_t k = 0; k < Operands(inst); k += 2) d = d || Div(Word(inst, k));
						break;
					case spv::OpLoad: d = d || LoadDivergent(Word(inst, 0)); break;
					case spv::OpFunctionCall:
						d = d || AnyOperandDivergent(inst) || CallDivergent(inst);
						for (uint32_t k = 1; k < Operands(inst); k++) {
							const auto root = Root(Word(inst, k));
							d = d || (LookupU32(m_var_class, root) != None && m_var_div[root] != 0);
						}
						break;
					case spv::OpGroupNonUniformElect: d = true; break;
					case spv::OpUDiv:
					case spv::OpShiftRightLogical:
						d = d || (!WaveIndexOfLane(inst) && AnyOperandDivergent(inst));
						break;
					case spv::OpLogicalAnd:
					case spv::OpLogicalOr:
						d = d || (!UniformVoteMerge(inst) && AnyOperandDivergent(inst));
						break;
					case spv::OpGroupNonUniformShuffle: d = d || Div(Word(inst, 1)); break;
					case spv::OpGroupNonUniformBallotBitCount:
						d = d || Word(inst, 1) != spv::GroupOperationReduce || Div(Word(inst, 2));
						break;
					default:
						if (UniformResult(inst.op)) break;
						d = d || IsAtomic(inst.op) || IsRayQuery(inst.op) || (m_writes_images && IsImageRead(inst.op)) ||
						    AnyOperandDivergent(inst);
						break;
				}
				if (d) divide(inst.result);
			}
			for (const uint32_t b: cond_blocks) {
				if (branch_done[b] != 0) continue;
				const auto& block = m_blocks[b];
				const auto& term  = m_insts[block.end];
				if (!Div(Word(term, 0))) continue;
				branch_done[b] = 1;
				ensure_regions();
				if (block.merge != 0) {
					const auto& region = regions[b];
					for (const auto inner: region) divide_block(inner);
					divide_phis(block.merge);
					exits.clear();
					for (const auto inner: region) {
						for (const auto next: m_blocks[inner].successors) {
							if (next != block.merge) exits.push_back(next);
						}
					}
					for (const uint32_t h: enclosing[b]) {
						if (h == b) continue;
						const auto& outer = m_blocks[h];
						const auto& merge = m_insts[outer.end - 1];
						const bool  loop  = is_loop[h] != 0;
						const bool  left  = std::any_of(exits.begin(), exits.end(), [&](uint32_t next) {
							return next == outer.merge || (loop && (next == Word(merge, 1) || next == outer.label));
						});
						if (!left) continue;
						if (!loop) {
							m_unstructured_exit = true;
							return;
						}
						for (const auto inner: regions[h]) divide_block(inner);
						divide_block(h);
						divide_phis(outer.merge);
					}
					continue;
				}
				targeted.clear();
				for (const uint32_t h: loop_headers) {
					const auto& merge = m_insts[m_blocks[h].end - 1];
					for (const auto next: block.successors) {
						if (next == m_blocks[h].label || next == Word(merge, 0) || next == Word(merge, 1)) {
							targeted.push_back(h);
							break;
						}
					}
				}
				if (targeted.empty()) {
					m_unstructured_exit = true;
					return;
				}
				for (const uint32_t h: enclosing[b]) {
					if (is_loop[h] == 0) continue;
					if (std::find(targeted.begin(), targeted.end(), h) == targeted.end()) continue;
					for (const auto inner: regions[h]) divide_block(inner);
					divide_block(h);
					divide_phis(m_blocks[h].merge);
				}
			}
		}
	}

	bool m_unstructured_exit = false;

	bool CheckUniform(std::string& refusal) const {
		if (m_unstructured_exit) {
			refusal = "lanes leave a construct through a divergent branch";
			return false;
		}
		const auto& entry = m_functions[m_entry_function];
		for (uint32_t i = entry.begin; i <= entry.end; i++) {
			const auto& inst = m_insts[i];
			const auto  b    = m_block_of[i];
			if (b == None || m_block_div[b] == 0) continue;
			if (IsSubgroupOp(inst.op) || inst.op == spv::OpControlBarrier) {
				refusal = "subgroup operation in divergent control flow";
				return false;
			}
			if (inst.op == spv::OpReturn || inst.op == spv::OpReturnValue || inst.op == spv::OpKill ||
			    inst.op == spv::OpTerminateInvocation) {
				refusal = "lanes leave the wave early";
				return false;
			}
		}
		return true;
	}

	std::optional<std::vector<uint32_t>> ConstantWord(uint32_t pointer) const {
		if (pointer >= m_def.size() || m_def[pointer] == None) return std::nullopt;
		const auto& chain = m_insts[m_def[pointer]];
		if (chain.op != spv::OpAccessChain && chain.op != spv::OpInBoundsAccessChain) return std::nullopt;
		const uint32_t base = Word(chain, 0);
		if (base >= m_def.size() || m_def[base] == None) return std::nullopt;
		if (m_insts[m_def[base]].op != spv::OpVariable) return std::nullopt;
		std::vector<uint32_t> word {base};
		for (uint32_t k = 1; k < Operands(chain); k++) {
			const auto value = Fold(Word(chain, k), 0);
			if (!value) return std::nullopt;
			word.push_back(*value);
		}
		return word;
	}

	std::optional<uint32_t> Fold(uint32_t id, uint32_t depth) const {
		uint32_t val = 0;
		if (TryConst(id, val)) return val;
		if (depth > 16 || id >= m_def.size() || m_def[id] == None) return std::nullopt;
		const auto& inst = m_insts[m_def[id]];
		if (Operands(inst) != 2) return std::nullopt;
		switch (inst.op) {
			case spv::OpIAdd:
			case spv::OpISub:
			case spv::OpIMul:
			case spv::OpBitwiseAnd:
			case spv::OpBitwiseOr:
			case spv::OpBitwiseXor:
			case spv::OpShiftRightLogical:
			case spv::OpShiftLeftLogical:
				break;
			default: return std::nullopt;
		}
		const auto a = Fold(Word(inst, 0), depth + 1), b = Fold(Word(inst, 1), depth + 1);
		if (!a || !b) return std::nullopt;
		switch (inst.op) {
			case spv::OpIAdd: return *a + *b;
			case spv::OpISub: return *a - *b;
			case spv::OpIMul: return *a * *b;
			case spv::OpBitwiseAnd: return *a & *b;
			case spv::OpBitwiseOr: return *a | *b;
			case spv::OpBitwiseXor: return *a ^ *b;
			case spv::OpShiftRightLogical: return *b < 32u ? *a >> *b : 0u;
			case spv::OpShiftLeftLogical: return *b < 32u ? *a << *b : 0u;
			default: return std::nullopt;
		}
	}

	bool PlaceSharedBarriers(std::string& refusal) {
		if (m_shared_writes.empty()) return true;
		std::vector<uint32_t> owner(m_blocks.size(), None);
		for (uint32_t b = 0; b < m_blocks.size(); b++) {
			const auto& block = m_blocks[b];
			const auto& term  = m_insts[block.end];
			if (m_block_div[b] != 0 || block.merge == 0 ||
			    (term.op != spv::OpBranchConditional && term.op != spv::OpSwitch) || !Div(Word(term, 0))) {
				continue;
			}
			for (const auto inner: Reach(block, block.merge)) {
				if (owner[inner] == None) owner[inner] = b;
			}
		}
		m_predicated_index.assign(m_blocks.size(), None);
		m_skipped_blocks.assign(m_blocks.size(), 0u);
		std::vector<uint8_t> checked(m_blocks.size(), 0u);
		for (const auto i: m_shared_writes) {
			const auto b = m_block_of[i];
			if (m_block_div[b] == 0) {
				m_inst_flags[i] |= InstFlagBarrierBefore | InstFlagBarrierAfter;
				const auto& store = m_insts[i];
				if (store.op == spv::OpStore && !Div(Word(store, 0)) && Div(Word(store, 1)) &&
				    HasFlag(ValueType(Word(store, 1)), IdFlagBit32Type)) {
					m_inst_flags[i] |= InstFlagLastLaneStore;
					m_has_last_lane_stores = true;
				}
				continue;
			}
			if (owner[b] == None) {
				refusal = "workgroup memory written in a divergent loop";
				return false;
			}
			const auto& header = m_blocks[owner[b]];
			if (checked[owner[b]] != 0u) continue;
			checked[owner[b]] = 1u;
			const auto& store      = m_insts[i];
			const auto& term       = m_insts[header.end];
			const auto& body_block = m_blocks[b];
			const auto  merge      = LookupU32(m_label_block, header.merge);
			if (merge == None) {
				refusal = "divergent region without a merge block";
				return false;
			}
			const auto body_label = m_insts[body_block.begin].result;
			const auto is_predicated_last_lane = [&]() {
				if (header.end < header.begin + 2u || m_insts[header.end - 1u].op != spv::OpSelectionMerge ||
				    term.op != spv::OpBranchConditional || header.merge == 0 ||
				    store.op != spv::OpStore || Div(Word(store, 0)) || !Div(Word(store, 1)) ||
				    !HasFlag(ValueType(Word(store, 1)), IdFlagBit32Type) ||
				    DefinedInBlock(b, Word(store, 0)) || DefinedInBlock(b, Word(store, 1))) {
					return false;
				}
				const auto region = Reach(header, header.merge);
				if (region.size() != 1u || region[0] != b) return false;
				const bool match_true  = Word(term, 1) == body_label && Word(term, 2) == header.merge;
				const bool match_false = Word(term, 2) == body_label && Word(term, 1) == header.merge;
				if (!match_true && !match_false) return false;
				const auto& body_term = m_insts[body_block.end];
				if (body_term.op != spv::OpBranch || Word(body_term, 0) != header.merge) return false;
				for (uint32_t j = body_block.begin + 1u; j < body_block.end; j++) {
					if (j == i) continue;
					const auto op = m_insts[j].op;
					if (op != spv::OpLine && op != spv::OpNoLine) return false;
				}
				const auto& merge_block = m_blocks[merge];
				for (uint32_t j = merge_block.begin + 1u; j <= merge_block.end; j++) {
					const auto& inst = m_insts[j];
					if (inst.op == spv::OpLine || inst.op == spv::OpNoLine) continue;
					if (inst.op != spv::OpPhi) break;
					for (uint32_t k = 1u; k < Operands(inst); k += 2u) {
						if (Word(inst, k) == body_label) return false;
					}
				}
				return true;
			};
			if (is_predicated_last_lane()) {
				m_predicated_index[owner[b]] = static_cast<uint32_t>(m_predicated_stores.size());
				m_predicated_stores.push_back({i, Word(term, 0), Word(term, 1) == header.merge, header.merge, b});
				m_skipped_blocks[b] = 1u;
				m_inst_flags[i] |= InstFlagLastLaneStore;
				m_has_last_lane_stores = true;
				auto at = m_blocks[merge].begin + 1u;
				while (m_insts[at].op == spv::OpPhi || m_insts[at].op == spv::OpLine || m_insts[at].op == spv::OpNoLine) at++;
				m_inst_flags[at] |= InstFlagBarrierBefore;
				continue;
			}
			std::vector<std::pair<uint32_t, SplitHints::Update>> updates;
			bool                                                 plain_write = false;
			for (const auto inner: Reach(header, header.merge)) {
				for (uint32_t j = m_blocks[inner].begin; j <= m_blocks[inner].end; j++) {
					const auto& other = m_insts[j];
					if (other.op == spv::OpFunctionCall && CallReadsWorkgroup(other)) {
						refusal = "call that may read workgroup memory in a divergent region that writes it";
						return false;
					}
					if (other.op != spv::OpLoad && other.op != spv::OpCopyMemory && other.op != spv::OpCopyMemorySized &&
					    other.op != spv::OpStore && !IsAtomic(other.op)) {
						continue;
					}
					const bool store = other.op == spv::OpStore;
					const auto from  = Root(other.op == spv::OpLoad || store || IsAtomic(other.op) ? Word(other, 0) : Word(other, 1));
					const bool shared = LookupU32(m_var_class, from) == spv::StorageClassWorkgroup;
					const bool shared_target =
					    other.op == spv::OpCopyMemory || other.op == spv::OpCopyMemorySized
					        ? LookupU32(m_var_class, Root(Word(other, 0))) == spv::StorageClassWorkgroup
					        : shared;
					if (const auto* update = IsAtomic(other.op) ? FindUnordered(Word(other, 0)) : nullptr;
					    shared && update != nullptr) {
						updates.emplace_back(Word(other, 0), *update);
						continue;
					}
					if (store || ((other.op == spv::OpCopyMemory || other.op == spv::OpCopyMemorySized) && shared_target)) {
						plain_write = plain_write || shared_target;
						if (store) continue;
					}
					if (shared) {
						refusal = "workgroup memory read and written in one divergent region";
						return false;
					}
				}
			}
			if (!updates.empty() && plain_write) {
				refusal = "workgroup memory stored and updated by atomics in one divergent region";
				return false;
			}
			for (size_t x = 0; x < updates.size(); x++) {
				for (size_t y = x + 1; y < updates.size(); y++) {
					if (updates[x].second == updates[y].second) continue;
					const auto a = ConstantWord(updates[x].first), c = ConstantWord(updates[y].first);
					if (!a || !c || a->front() != c->front() || *a == *c) {
						refusal = "workgroup memory updated by different atomics in one divergent region";
						return false;
					}
				}
			}
			m_inst_flags[header.end - 1u] |= InstFlagBarrierBefore;
			auto at = m_blocks[merge].begin + 1u;
			while (m_insts[at].op == spv::OpPhi || m_insts[at].op == spv::OpLine || m_insts[at].op == spv::OpNoLine) at++;
			m_inst_flags[at] |= InstFlagBarrierBefore;
		}
		if (!m_predicated_stores.empty()) {
			const uint64_t sync_bytes = m_waves > 1 ? uint64_t {m_waves} * 4u : 0u;
			while (m_batch > 1 && m_shared_bytes + sync_bytes + uint64_t {m_waves} * ExchangeWords() * 4u > MaxSharedBytes) {
				m_batch /= 2;
			}
			if (m_shared_bytes + sync_bytes + uint64_t {m_waves} * ExchangeWords() * 4u > MaxSharedBytes) {
				refusal = "no workgroup memory left for the exchange";
				return false;
			}
		}
		return true;
	}

	uint32_t LoopCarriedValues() const {
		uint32_t most = 0;
		for (const auto& block: m_blocks) {
			if (block.merge == 0 || m_insts[block.end - 1].op != spv::OpLoopMerge) continue;
			uint32_t values = 0;
			for (uint32_t i = block.begin + 1; i < block.end && m_insts[i].op == spv::OpPhi; i++) values++;
			most = std::max(most, values);
		}
		return most;
	}

	bool WorthSplitting(std::string& refusal) const {
		if (m_waves == 1 || m_has_last_lane_stores) return true;
		const auto values = LoopCarriedValues();
		if (m_threads <= MaxRelievedThreads && values >= RegisterBoundLoopValues) return true;
		refusal = "several waves whose halves would wait on each other without registers to gain: threads=" +
		          std::to_string(m_threads) + " loop_values=" + std::to_string(values);
		return false;
	}

	static bool Pure(uint32_t op) {
		switch (op) {
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain:
			case spv::OpIAdd:
			case spv::OpISub:
			case spv::OpIMul:
			case spv::OpUDiv:
			case spv::OpUMod:
			case spv::OpShiftLeftLogical:
			case spv::OpShiftRightLogical:
			case spv::OpShiftRightArithmetic:
			case spv::OpBitwiseAnd:
			case spv::OpBitwiseOr:
			case spv::OpBitwiseXor:
			case spv::OpNot:
			case spv::OpBitcast:
			case spv::OpUConvert:
			case spv::OpSConvert:
			case spv::OpCompositeExtract:
			case spv::OpCompositeConstruct:
			case spv::OpCopyObject:
			case spv::OpSelect:
			case spv::OpIEqual:
			case spv::OpINotEqual:
			case spv::OpULessThan:
			case spv::OpULessThanEqual:
			case spv::OpUGreaterThan:
			case spv::OpUGreaterThanEqual:
			case spv::OpLogicalAnd:
			case spv::OpLogicalOr:
			case spv::OpLogicalNot:
			case spv::OpLine:
			case spv::OpNoLine: return true;
			default: return false;
		}
	}

	bool m_dirty = true;

	void EmitSharedBarrier() {
		m_dirty = false;
		if (m_waves > 1) {
			EmitHalvesSync(spv::ScopeWorkgroup, spv::MemorySemanticsWorkgroupMemoryMask);
			return;
		}
		Emit(spv::OpControlBarrier, {Const(spv::ScopeWorkgroup), Const(spv::ScopeWorkgroup),
		                             Const(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask)});
	}

	void EmitHalvesSync(uint32_t memory_scope, uint32_t storage) {
		const uint32_t ordering = static_cast<uint32_t>(spv::MemorySemanticsAcquireMask) |
		                          static_cast<uint32_t>(spv::MemorySemanticsReleaseMask) |
		                          static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
		                          static_cast<uint32_t>(spv::MemorySemanticsSequentiallyConsistentMask);
		const auto semantics = Const((storage & ~ordering) | static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask) |
		                             static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask));
		Emit(spv::OpControlBarrier, {Const(spv::ScopeSubgroup), Const(memory_scope), semantics});
		const auto target = U32(spv::OpIAdd, {U32(spv::OpLoad, {m_epoch}), Const(2)});
		Emit(spv::OpStore, {m_epoch, target});
		Value(spv::OpFunctionCall, m_void, {m_sync_fn, m_wave, target});
		Emit(spv::OpMemoryBarrier, {Const(memory_scope), semantics});
	}

	void EmitSyncFunction() {
		const auto wave   = NewId();
		const auto target = NewId();
		const auto start = NewId(), arrive = NewId(), arrived = NewId(), header = NewId(), body = NewId(), next = NewId(),
		           done = NewId();
		Put(*m_out, spv::OpFunction, {m_void, m_sync_fn, spv::FunctionControlMaskNone, m_sync_fn_type});
		Put(*m_out, spv::OpFunctionParameter, {m_u32, wave});
		Put(*m_out, spv::OpFunctionParameter, {m_u32, target});
		Put(*m_out, spv::OpLabel, {start});
		const auto counter = Value(spv::OpAccessChain, m_ptr_wg_u32, {m_sync, wave});
		const auto first   = Bool(spv::OpIEqual, {U32(spv::OpLoad, {m_real_lane}), Const(0)});
		Put(*m_out, spv::OpSelectionMerge, {arrived, spv::SelectionControlMaskNone});
		Put(*m_out, spv::OpBranchConditional, {first, arrive, arrived});
		Put(*m_out, spv::OpLabel, {arrive});
		U32(spv::OpAtomicIAdd, {counter, Const(spv::ScopeWorkgroup),
		                        Const(spv::MemorySemanticsReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask), Const(1)});
		Put(*m_out, spv::OpBranch, {arrived});
		Put(*m_out, spv::OpLabel, {arrived});
		Put(*m_out, spv::OpBranch, {header});
		Put(*m_out, spv::OpLabel, {header});
		Put(*m_out, spv::OpLoopMerge, {done, next, spv::LoopControlMaskNone});
		Put(*m_out, spv::OpBranch, {body});
		Put(*m_out, spv::OpLabel, {body});
		const auto seen = U32(spv::OpAtomicLoad, {counter, Const(spv::ScopeWorkgroup),
		                                         Const(spv::MemorySemanticsAcquireMask | spv::MemorySemanticsWorkgroupMemoryMask)});
		const auto reached = Bool(spv::OpSGreaterThanEqual, {U32(spv::OpISub, {seen, target}), Const(0)});
		Put(*m_out, spv::OpBranchConditional, {reached, done, next});
		Put(*m_out, spv::OpLabel, {next});
		Put(*m_out, spv::OpBranch, {header});
		Put(*m_out, spv::OpLabel, {done});
		Put(*m_out, spv::OpReturn, {});
		Put(*m_out, spv::OpFunctionEnd, {});
	}

	std::vector<uint32_t>*                 m_out = nullptr;
	std::vector<uint32_t>                  m_decls;
	std::vector<std::pair<uint32_t, uint32_t>> m_new_const;

	uint32_t NewId() { return m_bound++; }

	static void Put(std::vector<uint32_t>& to, uint32_t op, std::initializer_list<uint32_t> operands) {
		to.push_back(static_cast<uint32_t>((operands.size() + 1u) << spv::WordCountShift) | op);
		to.insert(to.end(), operands.begin(), operands.end());
	}

	void Emit(uint32_t op, std::initializer_list<uint32_t> operands) { Put(*m_out, op, operands); }

	uint32_t Value(uint32_t op, uint32_t type, std::initializer_list<uint32_t> operands) {
		const auto id = NewId();
		m_out->push_back(static_cast<uint32_t>((operands.size() + 3u) << spv::WordCountShift) | op);
		m_out->push_back(type);
		m_out->push_back(id);
		m_out->insert(m_out->end(), operands.begin(), operands.end());
		return id;
	}

	uint32_t Const(uint32_t value) {
		for (const auto& [cached_value, cached_id]: m_new_const) {
			if (cached_value == value) return cached_id;
		}
		const auto id = NewId();
		Put(m_decls, spv::OpConstant, {m_u32, id, value});
		m_new_const.emplace_back(value, id);
		return id;
	}

	uint32_t m_xchg = 0, m_slot = 0, m_ptr_wg_u32 = 0, m_ptr_priv_u32 = 0;
	uint32_t m_lane = 0, m_wave_lane = 0, m_wave = 0, m_wave_base = 0, m_bit = 0, m_in_lo = 0, m_other = 0, m_scope = 0;
	uint32_t m_sync = 0, m_epoch = 0, m_sync_fn = 0;

	uint32_t U32(uint32_t op, std::initializer_list<uint32_t> operands) { return Value(op, m_u32, operands); }
	uint32_t Bool(uint32_t op, std::initializer_list<uint32_t> operands) { return Value(op, m_bool, operands); }
	uint32_t Glsl(uint32_t instruction, std::initializer_list<uint32_t> operands) {
		const auto id = NewId();
		m_out->push_back(static_cast<uint32_t>((operands.size() + 5u) << spv::WordCountShift) | spv::OpExtInst);
		m_out->insert(m_out->end(), {m_u32, id, m_glsl, instruction});
		m_out->insert(m_out->end(), operands.begin(), operands.end());
		return id;
	}

	uint32_t m_sid = 0, m_real_lane = 0, m_wgid_in = 0, m_v3 = 0;

	void EmitSetup() {
		const auto sid  = U32(spv::OpLoad, {m_sid});
		const auto slii = U32(spv::OpLoad, {m_real_lane});
		m_lane          = U32(spv::OpIAdd, {U32(spv::OpShiftLeftLogical, {sid, Const(5)}), slii});
		m_wave_lane     = U32(spv::OpBitwiseAnd, {m_lane, Const(WaveLanes - 1u)});
		m_wave          = U32(spv::OpShiftRightLogical, {sid, Const(1)});
		m_wave_base     = U32(spv::OpIMul, {m_wave, Const(ExchangeWords())});
		m_bit           = U32(spv::OpShiftLeftLogical, {Const(1), slii});
		m_in_lo         = Bool(spv::OpIEqual, {U32(spv::OpBitwiseAnd, {sid, Const(1)}), Const(0)});
		m_other         = U32(spv::OpBitwiseXor, {m_wave_lane, Const(32)});
		if (m_waves > 1) {
			Emit(spv::OpAtomicStore, {Value(spv::OpAccessChain, m_ptr_wg_u32, {m_sync, m_wave}), Const(spv::ScopeWorkgroup),
			                          Const(spv::MemorySemanticsMaskNone), Const(0)});
			Emit(spv::OpControlBarrier, {Const(spv::ScopeWorkgroup), Const(spv::ScopeWorkgroup),
			                             Const(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask)});
		}
		if (m_lii != 0) Emit(spv::OpStore, {m_lii, m_lane});
		if (m_subgroup_lane != 0) Emit(spv::OpStore, {m_subgroup_lane, m_wave_lane});
		if (m_lid == 0 && m_gid == 0) return;
		const uint32_t local[3] = {
		    U32(spv::OpUMod, {m_lane, Const(m_size[0])}),
		    U32(spv::OpUMod, {U32(spv::OpUDiv, {m_lane, Const(m_size[0])}), Const(m_size[1])}),
		    U32(spv::OpUDiv, {m_lane, Const(m_size[0] * m_size[1])}),
		};
		if (m_lid != 0) Emit(spv::OpStore, {m_lid, Value(spv::OpCompositeConstruct, m_v3, {local[0], local[1], local[2]})});
		if (m_gid == 0) return;
		const auto group = Value(spv::OpLoad, m_v3, {m_wgid_in});
		uint32_t   global[3] {};
		for (uint32_t k = 0; k < 3; k++) {
			global[k] = U32(spv::OpIAdd,
			                {U32(spv::OpIMul, {U32(spv::OpCompositeExtract, {group, k}), Const(m_size[k])}), local[k]});
		}
		Emit(spv::OpStore, {m_gid, Value(spv::OpCompositeConstruct, m_v3, {global[0], global[1], global[2]})});
	}

	struct Job {
		uint32_t inst   = 0;
		uint32_t mine   = 0;
		uint32_t mine2  = 0;
		uint32_t loaded = None;
	};

	std::vector<Job>                            m_jobs;
	std::vector<uint32_t>                       m_job_index;
	std::vector<uint32_t>                       m_ballot_stamp;
	std::vector<std::pair<uint32_t, uint32_t>>  m_ballot_val;
	uint32_t                                    m_ballot_gen = 1u;

	bool HasBallot(uint32_t predicate) const {
		return predicate < m_orig_bound && m_ballot_stamp[predicate] == m_ballot_gen;
	}

	bool IsBallotOp(uint32_t op) const {
		return op == spv::OpGroupNonUniformBallot || op == spv::OpGroupNonUniformAny || op == spv::OpGroupNonUniformAll;
	}

	bool IsShuffleOp(uint32_t op) const {
		return op == spv::OpGroupNonUniformShuffle || op == spv::OpGroupNonUniformBroadcast ||
		       op == spv::OpGroupNonUniformBroadcastFirst;
	}

	bool NeedsExchange(const Inst& inst) const {
		if (IsBallotOp(inst.op)) {
			const auto predicate = Word(inst, 1);
			return Div(predicate) && !HasFlag(predicate, IdFlagTrue) && !HasFlag(predicate, IdFlagFalse) &&
			       !HasBallot(predicate);
		}
		if (IsShuffleOp(inst.op)) return Div(Word(inst, 1));
		if (IsReduction(inst.op)) return Div(Word(inst, 2));
		return false;
	}

	bool AvailableAt(const Inst& inst, uint32_t at) const {
		for (uint32_t k = 0; k < Operands(inst); k++) {
			const auto id = Word(inst, k);
			if (id < m_bound && m_def[id] != None && m_def[id] >= at) return false;
		}
		return true;
	}

	uint32_t ShuffleLane(const Inst& inst) {
		return inst.op == spv::OpGroupNonUniformBroadcastFirst ? Const(0) : U32(spv::OpBitwiseAnd, {Word(inst, 2), Const(WaveLanes - 1u)});
	}

	void EmitBatch(uint32_t first) {
		std::array<uint32_t, MaxBatch> group {};
		uint32_t                       group_count = 0;
		group[group_count++]                       = first;
		std::array<uint32_t, MaxBatch> predicates {};
		uint32_t                       predicate_count = 0;
		if (IsBallotOp(m_insts[first].op)) predicates[predicate_count++] = Word(m_insts[first], 1);
		const auto block = m_block_of[first];
		for (uint32_t j = first + 1; j <= m_blocks[block].end && group_count < m_batch; j++) {
			const auto& inst = m_insts[j];
			if (!IsSubgroupOp(inst.op) || !NeedsExchange(inst) || !AvailableAt(inst, first)) continue;
			if (IsBallotOp(inst.op)) {
				const uint32_t pred = Word(inst, 1);
				bool           seen = false;
				for (uint32_t p = 0; p < predicate_count; p++) {
					if (predicates[p] == pred) {
						seen = true;
						break;
					}
				}
				if (seen) continue;
				predicates[predicate_count++] = pred;
			}
			group[group_count++] = j;
		}
		std::array<uint32_t, MaxBatch> job_slots {};
		for (uint32_t member = 0; member < group_count; member++) {
			const auto     j        = group[member];
			const auto&    inst     = m_insts[j];
			uint32_t job_slot = m_job_index[j];
			if (job_slot == None) {
				job_slot       = static_cast<uint32_t>(m_jobs.size());
				m_job_index[j] = job_slot;
				m_jobs.emplace_back();
			}
			job_slots[member] = job_slot;
			m_jobs[job_slot].inst = j;
			if (IsBallotOp(inst.op)) {
				const auto mask = Value(spv::OpGroupNonUniformBallot, m_uvec4, {m_scope, Word(inst, 1)});
				m_jobs[job_slot].mine = U32(spv::OpCompositeExtract, {mask, 0});
			} else if (IsShuffleOp(inst.op)) {
				m_jobs[job_slot].mine = ToWord(inst.type, Word(inst, 1));
			} else {
				const auto reduced     = Value(inst.op, inst.type, {m_scope, spv::GroupOperationReduce, Word(inst, 2)});
				m_jobs[job_slot].mine  = reduced;
				m_jobs[job_slot].mine2 = ToWord(inst.type, reduced);
			}
		}
		const auto slot = U32(spv::OpLoad, {m_slot});
		const auto base = U32(spv::OpIAdd, {m_wave_base, U32(spv::OpIMul, {slot, Const(SlotStride())})});
		const auto at   = U32(spv::OpIAdd, {base, m_wave_lane});
		const auto store = [&](uint32_t member, uint32_t value) {
			const auto index = U32(spv::OpIAdd, {at, Const(member * WaveLanes)});
			Emit(spv::OpStore, {Value(spv::OpAccessChain, m_ptr_wg_u32, {m_xchg, index}), value});
		};
		for (uint32_t member = 0; member < group_count; member++) {
			const auto& inst = m_insts[group[member]];
			const auto& job  = m_jobs[job_slots[member]];
			store(member, IsReduction(inst.op) ? job.mine2 : job.mine);
		}
		std::array<uint32_t, MaxBatch> sources {};
		for (uint32_t member = 0; member < group_count; member++) {
			const auto& inst = m_insts[group[member]];
			sources[member]  = IsShuffleOp(inst.op) ? ShuffleLane(inst) : IsReduction(inst.op) ? m_other : 0;
		}
		EmitSharedBarrier();
		const auto load = [&](uint32_t member, uint32_t source) {
			const auto index = U32(spv::OpIAdd, {U32(spv::OpIAdd, {base, source}), Const(member * WaveLanes)});
			return U32(spv::OpLoad, {Value(spv::OpAccessChain, m_ptr_wg_u32, {m_xchg, index})});
		};
		for (uint32_t member = 0; member < group_count; member++) {
			const auto& inst = m_insts[group[member]];
			if (IsBallotOp(inst.op)) {
				const auto pred = Word(inst, 1);
				const auto lo   = load(member, Const(0));
				const auto hi   = load(member, Const(32));
				if (pred < m_orig_bound) {
					m_ballot_stamp[pred] = m_ballot_gen;
					m_ballot_val[pred]   = {lo, hi};
				}
				continue;
			}
			const auto loaded = load(member, sources[member]);
			if (m_jobs[job_slots[member]].loaded == None) m_jobs[job_slots[member]].loaded = loaded;
		}
		Emit(spv::OpStore, {m_slot, U32(spv::OpBitwiseXor, {slot, Const(1)})});
	}

	std::pair<uint32_t, uint32_t> BallotWords(uint32_t predicate) {
		if (HasFlag(predicate, IdFlagTrue)) return {Const(UINT32_MAX), Const(UINT32_MAX)};
		if (HasFlag(predicate, IdFlagFalse)) return {Const(0), Const(0)};
		if (HasBallot(predicate)) return m_ballot_val[predicate];
		const auto all = U32(spv::OpSelect, {predicate, Const(UINT32_MAX), Const(0)});
		return {all, all};
	}

	void EmitLastLaneStore(const Inst& store) {
		const auto type  = ValueType(Word(store, 1));
		const auto slot  = U32(spv::OpLoad, {m_slot});
		const auto base  = U32(spv::OpIAdd, {m_wave_base, U32(spv::OpIMul, {slot, Const(SlotStride())})});
		const auto entry = [&](uint32_t lane) { return Value(spv::OpAccessChain, m_ptr_wg_u32, {m_xchg, U32(spv::OpIAdd, {base, lane})}); };
		Emit(spv::OpStore, {entry(m_wave_lane), ToWord(type, Word(store, 1))});
		EmitSharedBarrier();
		const auto last = FromWord(type, U32(spv::OpLoad, {entry(Const(WaveLanes - 1u))}));
		Emit(spv::OpStore, {m_slot, U32(spv::OpBitwiseXor, {slot, Const(1)})});
		m_out->push_back(static_cast<uint32_t>(store.count << spv::WordCountShift) | spv::OpStore);
		m_out->push_back(Word(store, 0));
		m_out->push_back(last);
		for (uint32_t k = 2; k < Operands(store); k++) m_out->push_back(Word(store, k));
	}

	void EmitPredicatedLastLaneStore(const PredicatedStore& info) {
		if (m_dirty) EmitSharedBarrier();
		const auto& store       = m_insts[info.store];
		const auto  type        = ValueType(Word(store, 1));
		const auto  active      = info.invert ? Bool(spv::OpLogicalNot, {info.cond}) : info.cond;
		const auto  slot        = U32(spv::OpLoad, {m_slot});
		const auto  base        = U32(spv::OpIAdd, {m_wave_base, U32(spv::OpIMul, {slot, Const(SlotStride())})});
		const auto  entry       = [&](uint32_t lane) { return Value(spv::OpAccessChain, m_ptr_wg_u32, {m_xchg, U32(spv::OpIAdd, {base, lane})}); };
		Emit(spv::OpStore, {entry(m_wave_lane), ToWord(type, Word(store, 1))});
		const auto  ballot      = Value(spv::OpGroupNonUniformBallot, m_uvec4, {m_scope, active});
		const auto  my_mask     = U32(spv::OpCompositeExtract, {ballot, 0});
		const auto  mask_offset = U32(spv::OpSelect, {m_in_lo, Const(WaveLanes * m_batch), Const(WaveLanes * m_batch + 1u)});
		Emit(spv::OpStore, {entry(mask_offset), my_mask});
		EmitSharedBarrier();
		const auto  mask0       = U32(spv::OpLoad, {entry(Const(WaveLanes * m_batch))});
		const auto  mask1       = U32(spv::OpLoad, {entry(Const(WaveLanes * m_batch + 1u))});
		const auto  has1        = Bool(spv::OpINotEqual, {mask1, Const(0)});
		const auto  has_any     = Bool(spv::OpINotEqual, {U32(spv::OpBitwiseOr, {mask0, mask1}), Const(0)});
		const auto  hi1         = U32(spv::OpIAdd, {Glsl(GLSLstd450FindUMsb, {mask1}), Const(32)});
		const auto  hi0         = Glsl(GLSLstd450FindUMsb, {mask0});
		const auto  winner_lane = U32(spv::OpSelect, {has_any, U32(spv::OpSelect, {has1, hi1, hi0}), Const(0)});
		const auto  winner      = FromWord(type, U32(spv::OpLoad, {entry(winner_lane)}));
		Emit(spv::OpStore, {m_slot, U32(spv::OpBitwiseXor, {slot, Const(1)})});
		const auto  do_store    = NewId();
		Emit(spv::OpSelectionMerge, {info.merge_label, spv::SelectionControlMaskNone});
		Emit(spv::OpBranchConditional, {has_any, do_store, info.merge_label});
		Emit(spv::OpLabel, {do_store});
		m_out->push_back(static_cast<uint32_t>(store.count << spv::WordCountShift) | spv::OpStore);
		m_out->push_back(Word(store, 0));
		m_out->push_back(winner);
		for (uint32_t k = 2; k < Operands(store); k++) m_out->push_back(Word(store, k));
		Emit(spv::OpBranch, {info.merge_label});
	}

	uint32_t ToWord(uint32_t type, uint32_t value) {
		if (type == m_u32) return value;
		if (type == m_bool) return U32(spv::OpSelect, {value, Const(1), Const(0)});
		return U32(spv::OpBitcast, {value});
	}

	uint32_t FromWord(uint32_t type, uint32_t word) {
		if (type == m_u32) return word;
		if (type == m_bool) return Bool(spv::OpINotEqual, {word, Const(0)});
		return Value(spv::OpBitcast, type, {word});
	}

	uint32_t Combine(const Inst& inst, uint32_t mine, uint32_t theirs) {
		const auto ext = [&](uint32_t instruction) {
			const auto id = NewId();
			m_out->push_back(static_cast<uint32_t>(7u << spv::WordCountShift) | spv::OpExtInst);
			m_out->insert(m_out->end(), {inst.type, id, m_glsl, instruction, mine, theirs});
			return id;
		};
		switch (inst.op) {
			case spv::OpGroupNonUniformIAdd: return Value(spv::OpIAdd, inst.type, {mine, theirs});
			case spv::OpGroupNonUniformSMin: return ext(GLSLstd450SMin);
			case spv::OpGroupNonUniformUMin: return ext(GLSLstd450UMin);
			case spv::OpGroupNonUniformSMax: return ext(GLSLstd450SMax);
			case spv::OpGroupNonUniformUMax: return ext(GLSLstd450UMax);
			case spv::OpGroupNonUniformBitwiseAnd: return Value(spv::OpBitwiseAnd, inst.type, {mine, theirs});
			case spv::OpGroupNonUniformBitwiseOr: return Value(spv::OpBitwiseOr, inst.type, {mine, theirs});
			case spv::OpGroupNonUniformBitwiseXor: return Value(spv::OpBitwiseXor, inst.type, {mine, theirs});
			case spv::OpGroupNonUniformLogicalAnd: return Value(spv::OpLogicalAnd, inst.type, {mine, theirs});
			case spv::OpGroupNonUniformLogicalOr: return Value(spv::OpLogicalOr, inst.type, {mine, theirs});
			default: return Value(spv::OpLogicalNotEqual, inst.type, {mine, theirs});
		}
	}

	void FinishReduce(const Inst& inst, uint32_t mine, uint32_t theirs) {
		Emit(spv::OpCopyObject, {inst.type, inst.result, Combine(inst, mine, theirs)});
	}

	void UniformReduce(const Inst& inst) {
		const auto value = Word(inst, 2);
		switch (inst.op) {
			case spv::OpGroupNonUniformIAdd:
				Emit(spv::OpIMul, {inst.type, inst.result, value, FromWord(inst.type, Const(WaveLanes))});
				break;
			case spv::OpGroupNonUniformBitwiseXor:
				Emit(spv::OpCopyObject, {inst.type, inst.result, FromWord(inst.type, Const(0))});
				break;
			case spv::OpGroupNonUniformLogicalXor:
				Emit(spv::OpINotEqual, {inst.type, inst.result, Const(0), Const(0)});
				break;
			default: Emit(spv::OpCopyObject, {inst.type, inst.result, value}); break;
		}
	}

	void RewriteSubgroupOp(uint32_t index) {
		const auto& inst = m_insts[index];
		if (m_job_index[index] == None && NeedsExchange(inst)) EmitBatch(index);
		const auto words_of = [&](uint32_t vector) {
			return std::pair {U32(spv::OpCompositeExtract, {vector, 0}), U32(spv::OpCompositeExtract, {vector, 1})};
		};
		const auto job_slot = m_job_index[index];
		switch (inst.op) {
			case spv::OpGroupNonUniformElect: Emit(spv::OpIEqual, {inst.type, inst.result, m_wave_lane, Const(0)}); break;
			case spv::OpGroupNonUniformBallot: {
				const auto [lo, hi] = BallotWords(Word(inst, 1));
				Emit(spv::OpCompositeConstruct, {inst.type, inst.result, lo, hi, Const(0), Const(0)});
				break;
			}
			case spv::OpGroupNonUniformAny: {
				const auto [lo, hi] = BallotWords(Word(inst, 1));
				Emit(spv::OpINotEqual, {inst.type, inst.result, U32(spv::OpBitwiseOr, {lo, hi}), Const(0)});
				break;
			}
			case spv::OpGroupNonUniformAll: {
				const auto [lo, hi] = BallotWords(Word(inst, 1));
				Emit(spv::OpIEqual, {inst.type, inst.result, U32(spv::OpBitwiseAnd, {lo, hi}), Const(UINT32_MAX)});
				break;
			}
			case spv::OpGroupNonUniformBroadcastFirst:
			case spv::OpGroupNonUniformBroadcast:
			case spv::OpGroupNonUniformShuffle:
				Emit(spv::OpCopyObject,
				     {inst.type, inst.result,
				      job_slot == None ? Word(inst, 1) : FromWord(inst.type, m_jobs[job_slot].loaded)});
				break;
			case spv::OpGroupNonUniformShuffleXor:
			case spv::OpGroupNonUniformQuadBroadcast: {
				const auto src = std::span(m_in).subspan(inst.offset, inst.count);
				m_out->insert(m_out->end(), src.begin(), src.end());
				break;
			}
			case spv::OpGroupNonUniformBallotBitExtract: {
				const auto index_id = Word(inst, 2);
				const auto word     = U32(spv::OpVectorExtractDynamic,
				                          {Word(inst, 1), U32(spv::OpBitwiseAnd, {U32(spv::OpShiftRightLogical, {index_id, Const(5)}), Const(3)})});
				const auto bit      = U32(spv::OpBitwiseAnd,
				                          {U32(spv::OpShiftRightLogical, {word, U32(spv::OpBitwiseAnd, {index_id, Const(31)})}),
				                           Const(1)});
				Emit(spv::OpINotEqual, {inst.type, inst.result, bit, Const(0)});
				break;
			}
			case spv::OpGroupNonUniformBallotBitCount: {
				auto [lo, hi]        = words_of(Word(inst, 2));
				const auto operation = Word(inst, 1);
				if (operation != spv::GroupOperationReduce) {
					auto below = U32(spv::OpISub, {m_bit, Const(1)});
					if (operation == spv::GroupOperationInclusiveScan) below = U32(spv::OpBitwiseOr, {below, m_bit});
					lo = U32(spv::OpBitwiseAnd, {lo, U32(spv::OpSelect, {m_in_lo, below, Const(UINT32_MAX)})});
					hi = U32(spv::OpBitwiseAnd, {hi, U32(spv::OpSelect, {m_in_lo, Const(0), below})});
				}
				Emit(spv::OpIAdd, {inst.type, inst.result, U32(spv::OpBitCount, {lo}), U32(spv::OpBitCount, {hi})});
				break;
			}
			case spv::OpGroupNonUniformBallotFindLSB: {
				const auto [lo, hi] = words_of(Word(inst, 1));
				const auto high     = U32(spv::OpSelect, {Bool(spv::OpINotEqual, {hi, Const(0)}),
				                                          U32(spv::OpIAdd, {Glsl(GLSLstd450FindILsb, {hi}), Const(32)}),
				                                          Const(UINT32_MAX)});
				Emit(spv::OpSelect, {inst.type, inst.result, Bool(spv::OpINotEqual, {lo, Const(0)}),
				                     Glsl(GLSLstd450FindILsb, {lo}), high});
				break;
			}
			case spv::OpGroupNonUniformBallotFindMSB: {
				const auto [lo, hi] = words_of(Word(inst, 1));
				const auto high     = U32(spv::OpIAdd, {Glsl(GLSLstd450FindUMsb, {hi}), Const(32)});
				Emit(spv::OpSelect, {inst.type, inst.result, Bool(spv::OpINotEqual, {hi, Const(0)}), high,
				                     Glsl(GLSLstd450FindUMsb, {lo})});
				break;
			}
			default:
				if (job_slot == None) {
					UniformReduce(inst);
				} else {
					FinishReduce(inst, m_jobs[job_slot].mine, FromWord(inst.type, m_jobs[job_slot].loaded));
				}
				break;
		}
	}

	uint32_t FindSyncFunctionType() const {
		for (uint32_t i = 0; i < m_first_function; i++) {
			const auto& inst = m_insts[i];
			if (inst.op == spv::OpTypeFunction && Operands(inst) == 3u && Word(inst, 0) == m_void &&
			    Word(inst, 1) == m_u32 && Word(inst, 2) == m_u32) {
				return inst.result;
			}
		}
		return 0;
	}

	uint32_t Scope(uint32_t id) {
		uint32_t val = 0;
		return TryConst(id, val) && val == spv::ScopeSubgroup ? Const(spv::ScopeWorkgroup) : id;
	}

	void Rewrite(std::vector<uint32_t>& out) {
		m_out = &out;
		out.clear();
		out.reserve(m_in.size() * 2u);
		out.insert(out.end(), m_in.begin(), m_in.begin() + 5);
		m_jobs.clear();
		m_job_index.assign(m_insts.size(), None);
		m_ballot_stamp.assign(m_orig_bound, 0u);
		m_ballot_val.resize(m_orig_bound);
		m_ballot_gen   = 1u;
		m_scope        = Const(spv::ScopeSubgroup);
		const auto arr = NewId();
		Put(m_decls, spv::OpTypeArray, {arr, m_u32, Const(m_waves * ExchangeWords())});
		const auto ptr_arr = NewId();
		Put(m_decls, spv::OpTypePointer, {ptr_arr, spv::StorageClassWorkgroup, arr});
		m_ptr_wg_u32 = NewId();
		Put(m_decls, spv::OpTypePointer, {m_ptr_wg_u32, spv::StorageClassWorkgroup, m_u32});
		m_xchg = NewId();
		Put(m_decls, spv::OpVariable, {ptr_arr, m_xchg, spv::StorageClassWorkgroup});
		m_ptr_priv_u32 = NewId();
		Put(m_decls, spv::OpTypePointer, {m_ptr_priv_u32, spv::StorageClassPrivate, m_u32});
		m_slot = NewId();
		Put(m_decls, spv::OpVariable, {m_ptr_priv_u32, m_slot, spv::StorageClassPrivate, Const(0)});
		if (m_waves > 1) {
			const auto sync_arr = NewId();
			Put(m_decls, spv::OpTypeArray, {sync_arr, m_u32, Const(m_waves)});
			const auto ptr_sync = NewId();
			Put(m_decls, spv::OpTypePointer, {ptr_sync, spv::StorageClassWorkgroup, sync_arr});
			m_sync = NewId();
			Put(m_decls, spv::OpVariable, {ptr_sync, m_sync, spv::StorageClassWorkgroup});
			m_epoch = NewId();
			Put(m_decls, spv::OpVariable, {m_ptr_priv_u32, m_epoch, spv::StorageClassPrivate, Const(0)});
			m_sync_fn_type = FindSyncFunctionType();
			if (m_sync_fn_type == 0) {
				m_sync_fn_type = NewId();
				Put(m_decls, spv::OpTypeFunction, {m_sync_fn_type, m_void, m_u32, m_u32});
			}
			m_sync_fn = NewId();
		}
		std::vector<uint32_t> decorations;
		std::vector<uint32_t> interface_ids;
		uint32_t              first_global = m_memory_model + 1u;
		while (first_global < m_insts.size()) {
			const auto op = m_insts[first_global].op;
			if (op != spv::OpEntryPoint && op != spv::OpExecutionMode && op != spv::OpExecutionModeId &&
			    op != spv::OpString && op != spv::OpSourceExtension && op != spv::OpSource &&
			    op != spv::OpSourceContinued && op != spv::OpName && op != spv::OpMemberName &&
			    op != spv::OpModuleProcessed && op != spv::OpLine && op != spv::OpNoLine) {
				break;
			}
			first_global++;
		}
		if (m_uvec4 == 0) {
			m_uvec4 = NewId();
			Put(m_decls, spv::OpTypeVector, {m_uvec4, m_u32, 4});
		}
		const auto ptr_in_u32 = NewId();
		Put(m_decls, spv::OpTypePointer, {ptr_in_u32, spv::StorageClassInput, m_u32});
		const auto input = [&](uint32_t pointer, uint32_t builtin) {
			const auto id = NewId();
			Put(m_decls, spv::OpVariable, {pointer, id, spv::StorageClassInput});
			Put(decorations, spv::OpDecorate, {id, spv::DecorationBuiltIn, builtin});
			return id;
		};
		m_sid       = input(ptr_in_u32, spv::BuiltInSubgroupId);
		m_real_lane = input(ptr_in_u32, spv::BuiltInSubgroupLocalInvocationId);
		for (const auto variable: {m_lii, m_subgroup_lane, m_lid, m_gid}) {
			if (variable != 0 && variable < m_orig_bound) m_id_flags[variable] |= IdFlagMoved;
		}
		const auto pointee_of = [&](uint32_t variable) { return m_ptr_pointee[m_insts[m_def[variable]].type]; };
		if (m_lid != 0) m_v3 = pointee_of(m_lid);
		if (m_gid != 0) {
			m_v3 = pointee_of(m_gid);
			if (m_wgid != 0) {
				m_wgid_in = m_wgid;
			} else {
				const auto ptr_in_v3 = NewId();
				Put(m_decls, spv::OpTypePointer, {ptr_in_v3, spv::StorageClassInput, m_v3});
				m_wgid_in = input(ptr_in_v3, spv::BuiltInWorkgroupId);
			}
		}
		std::vector<std::pair<uint32_t, uint32_t>> private_ptr;
		const auto private_of = [&](uint32_t input_ptr, std::vector<uint32_t>& to) {
			const auto id = NewId();
			Put(to, spv::OpTypePointer, {id, spv::StorageClassPrivate, m_ptr_pointee[input_ptr]});
			return id;
		};
		std::vector<uint32_t> chain_type(m_insts.size(), 0u);
		for (uint32_t i = m_first_function; i < m_insts.size(); i++) {
			const auto& inst = m_insts[i];
			if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) &&
			    HasFlag(Root(Word(inst, 0)), IdFlagMoved)) {
				uint32_t pointer = 0u;
				for (const auto& [src_ptr, dst_ptr]: private_ptr) {
					if (src_ptr == inst.type) {
						pointer = dst_ptr;
						break;
					}
				}
				if (pointer == 0u) {
					pointer = private_of(inst.type, m_decls);
					private_ptr.emplace_back(inst.type, pointer);
				}
				chain_type[i] = pointer;
			}
		}
		std::vector<uint32_t> globals;
		globals.reserve(m_vars.size());
		for (const auto variable: m_vars) {
			if (m_var_class[variable] != spv::StorageClassFunction) globals.push_back(variable);
		}
		std::sort(globals.begin(), globals.end());
		interface_ids = globals;
		interface_ids.insert(interface_ids.end(), {m_xchg, m_slot, m_sid, m_real_lane});
		if (m_waves > 1) interface_ids.insert(interface_ids.end(), {m_sync, m_epoch});
		if (m_gid != 0 && m_wgid == 0) interface_ids.push_back(m_wgid_in);
		bool need_glsl = m_glsl == 0;
		if (need_glsl) m_glsl = NewId();
		const auto& entry      = m_functions[m_entry_function];
		const auto  entry_block = m_blocks.empty() ? None : m_blocks[0].begin;
		bool        setup_due   = false;
		size_t      decl_at = 0, deco_at = 0;
		for (uint32_t i = 0; i < m_insts.size(); i++) {
			const auto& inst = m_insts[i];
			const auto  src  = std::span(m_in).subspan(inst.offset, inst.count);
			if (i == m_memory_model && need_glsl) {
				out.push_back((6u << spv::WordCountShift) | spv::OpExtInstImport);
				out.push_back(m_glsl);
				const char name[16] = "GLSL.std.450";
				uint32_t   packed[4] {};
				std::memcpy(packed, name, sizeof(packed));
				out.insert(out.end(), packed, packed + 4);
			}
			if (i == m_first_function) decl_at = out.size();
			if (m_last_decoration == None ? i == first_global : i == m_last_decoration + 1u) deco_at = out.size();
			if (inst.op == spv::OpCapability && !m_caps_done) {
				out.insert(out.end(), src.begin(), src.end());
				for (const auto capability: {spv::CapabilityGroupNonUniform, spv::CapabilityGroupNonUniformBallot}) {
					if (!HasCap(capability)) Put(out, spv::OpCapability, {capability});
				}
				m_caps_done = true;
				continue;
			}
			if (inst.op == spv::OpEntryPoint) {
				uint32_t name_end = 3;
				while (name_end < inst.count && (src[name_end] >> 24u) != 0u) name_end++;
				name_end++;
				out.push_back(static_cast<uint32_t>((name_end + interface_ids.size()) << spv::WordCountShift) | inst.op);
				out.insert(out.end(), src.begin() + 1, src.begin() + name_end);
				out.insert(out.end(), interface_ids.begin(), interface_ids.end());
				continue;
			}
			if (i == m_local_size) {
				Put(out, spv::OpExecutionMode, {m_entry, spv::ExecutionModeLocalSize, m_threads, 1, 1});
				continue;
			}
			if (inst.op == spv::OpDecorate && HasFlag(Word(inst, 0), IdFlagMoved) &&
			    Word(inst, 1) == spv::DecorationBuiltIn) {
				continue;
			}
			if (inst.op == spv::OpVariable && HasFlag(inst.result, IdFlagMoved)) {
				std::vector<uint32_t> type_decl;
				const auto            pointer = private_of(inst.type, type_decl);
				out.insert(out.end(), type_decl.begin(), type_decl.end());
				Put(out, spv::OpVariable, {pointer, inst.result, spv::StorageClassPrivate});
				continue;
			}
			const bool     in_entry = i >= entry.begin && i <= entry.end;
			const uint32_t b        = in_entry ? m_block_of[i] : None;
			if (b != None && !m_skipped_blocks.empty() && m_skipped_blocks[b] != 0u) continue;
			if (b != None && !m_predicated_index.empty()) {
				if (const auto pred_idx = m_predicated_index[b]; pred_idx != None) {
					if (i == m_blocks[b].end - 1u) {
						EmitPredicatedLastLaneStore(m_predicated_stores[pred_idx]);
						m_dirty = true;
						continue;
					}
					if (i == m_blocks[b].end) continue;
				}
			}
			if (setup_due && inst.op != spv::OpVariable && inst.op != spv::OpLine && inst.op != spv::OpNoLine) {
				EmitSetup();
				setup_due = false;
			}
			if (in_entry && inst.op == spv::OpLabel) {
				if (++m_ballot_gen == 0u) {
					std::fill(m_ballot_stamp.begin(), m_ballot_stamp.end(), 0u);
					m_ballot_gen = 1u;
				}
			}
			const uint8_t flags = m_inst_flags[i];
			if ((flags & InstFlagBarrierBefore) != 0u && m_dirty && (flags & InstFlagLastLaneStore) == 0u) {
				EmitSharedBarrier();
			}
			if (const auto replaced_type = chain_type[i]; replaced_type != 0u) {
				out.insert(out.end(), src.begin(), src.end());
				out[out.size() - inst.count + 1] = replaced_type;
			} else if ((flags & InstFlagLastLaneStore) != 0u) {
				EmitLastLaneStore(inst);
			} else if (in_entry && IsSubgroupOp(inst.op)) {
				RewriteSubgroupOp(i);
			} else if (inst.op == spv::OpControlBarrier && m_waves > 1 && ScopeOf(inst) == spv::ScopeSubgroup) {
				uint32_t exec_scope = 0u;
				uint32_t semantics  = 0u;
				TryConst(m_in[inst.first + 2], semantics);
				EmitHalvesSync(TryConst(m_in[inst.first + 1], exec_scope) && exec_scope == spv::ScopeDevice
				                   ? spv::ScopeDevice
				                   : spv::ScopeWorkgroup,
				               semantics);
			} else if (inst.op == spv::OpControlBarrier) {
				Put(out, spv::OpControlBarrier, {Scope(m_in[inst.first]), Scope(m_in[inst.first + 1]), m_in[inst.first + 2]});
			} else if (inst.op == spv::OpMemoryBarrier) {
				Put(out, spv::OpMemoryBarrier, {Scope(m_in[inst.first]), m_in[inst.first + 1]});
			} else {
				out.insert(out.end(), src.begin(), src.end());
			}
			if (!Pure(inst.op)) m_dirty = true;
			if ((flags & InstFlagBarrierAfter) != 0u) EmitSharedBarrier();
			if (i == entry_block) setup_due = true;
		}
		if (m_waves > 1) EmitSyncFunction();
		out.insert(out.begin() + static_cast<std::ptrdiff_t>(decl_at), m_decls.begin(), m_decls.end());
		if (!decorations.empty()) {
			const auto at = deco_at;
			out.insert(out.begin() + static_cast<std::ptrdiff_t>(at), decorations.begin(), decorations.end());
		}
		out[1] = std::max(out[1], 0x00010600u);
		out[3] = m_bound;
	}
};

}

bool WaveSplitThreads(const uint32_t (&threads)[3]) {
	const uint64_t total = uint64_t {std::max(threads[0], 1u)} * std::max(threads[1], 1u) * std::max(threads[2], 1u);
	return total % WaveLanes == 0 && total <= MaxThreads;
}

bool SplitWaveAcrossSubgroups(std::vector<uint32_t>& module, std::string& refusal, const SplitHints* hints) {
	if (hints != nullptr && hints->refusal != nullptr) {
		refusal = hints->refusal;
		return false;
	}
	std::vector<uint32_t> out;
	WaveSplit             split(module, hints);
	if (!split.Run(out, refusal)) {
		return false;
	}
	module = std::move(out);
	return true;
}

const char* SubgroupDependency(std::span<const uint32_t> module) {
	if (module.size() < 5u || module[0] != spv::MagicNumber) return "malformed SPIR-V";
	const uint32_t                            bound = module[3];
	const bool                                flat  = bound > 0u && bound <= 1048576u;
	std::vector<uint8_t>                      non_subgroup_scope(flat ? bound : 0u, 0u);
	std::vector<std::pair<uint32_t, uint32_t>> fallback_consts;
	for (size_t at = 5u; at < module.size();) {
		const auto count = module[at] >> spv::WordCountShift;
		if (count == 0u || count > module.size() - at) return "malformed SPIR-V";
		if ((module[at] & spv::OpCodeMask) == spv::OpConstant && count >= 4u) {
			const uint32_t id  = module[at + 2u];
			const uint32_t val = module[at + 3u];
			if (flat && id < bound) {
				non_subgroup_scope[id] = val == spv::ScopeSubgroup ? 0u : 1u;
			} else {
				bool updated = false;
				for (auto& [existing_id, existing_val]: fallback_consts) {
					if (existing_id == id) {
						existing_val = val;
						updated      = true;
						break;
					}
				}
				if (!updated) fallback_consts.emplace_back(id, val);
			}
		}
		at += count;
	}
	const auto subgroup_scope = [&](uint32_t id) {
		if (flat && id < bound) return non_subgroup_scope[id] == 0u;
		for (const auto& [existing_id, existing_val]: fallback_consts) {
			if (existing_id == id) return existing_val == spv::ScopeSubgroup;
		}
		return true;
	};
	const auto subgroup_builtin = [](uint32_t builtin) {
		switch (builtin) {
			case spv::BuiltInSubgroupSize:
			case spv::BuiltInNumSubgroups:
			case spv::BuiltInSubgroupId:
			case spv::BuiltInSubgroupLocalInvocationId:
			case spv::BuiltInSubgroupEqMask:
			case spv::BuiltInSubgroupGeMask:
			case spv::BuiltInSubgroupGtMask:
			case spv::BuiltInSubgroupLeMask:
			case spv::BuiltInSubgroupLtMask: return true;
			default: return false;
		}
	};
	for (size_t at = 5u; at < module.size();) {
		const auto count = module[at] >> spv::WordCountShift;
		const auto op = module[at] & spv::OpCodeMask;
		if (IsSubgroupOp(op)) return "subgroup operation";
		if (op == spv::OpDecorate && count >= 4u &&
		    module[at + 2u] == spv::DecorationBuiltIn && subgroup_builtin(module[at + 3u])) {
			return "subgroup builtin";
		}
		if (op == spv::OpMemberDecorate && count >= 5u &&
		    module[at + 3u] == spv::DecorationBuiltIn && subgroup_builtin(module[at + 4u])) {
			return "subgroup builtin";
		}
		if (op == spv::OpControlBarrier && count >= 4u &&
		    (subgroup_scope(module[at + 1u]) || subgroup_scope(module[at + 2u]))) {
			return "subgroup barrier";
		}
		if (op == spv::OpMemoryBarrier && count >= 3u && subgroup_scope(module[at + 1u])) {
			return "subgroup memory barrier";
		}
		if (IsAtomic(op)) {
			bool has_result = false;
			bool has_type = false;
			spv::HasResultAndType(static_cast<spv::Op>(op), &has_result, &has_type);
			const auto first = 1u + static_cast<uint32_t>(has_result) + static_cast<uint32_t>(has_type);
			if (count <= first + 1u || subgroup_scope(module[at + first + 1u])) {
				return "subgroup atomic scope";
			}
		}
		at += count;
	}
	return nullptr;
}

}
