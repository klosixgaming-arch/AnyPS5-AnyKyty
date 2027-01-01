#include "common/assert.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/BufferFormat.h"

#include <fmt/format.h>
#include <xbyak/xbyak.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <new>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

[[noreturn]] void Fail(std::string_view message) {
	EXIT("shader IR validation failed: %s", std::string(message).c_str());
}

bool IsRegisterStatePseudo(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::GetThreadBitScalarRegister:
		case ValueOpcode::SetThreadBitScalarRegister:
		case ValueOpcode::GetScalarMaskTag:
		case ValueOpcode::SetScalarMaskTag:
		case ValueOpcode::GetScalarRegister:
		case ValueOpcode::SetScalarRegister:
		case ValueOpcode::GetVectorRegister:
		case ValueOpcode::SetVectorRegister:
		case ValueOpcode::GetGotoVariable:
		case ValueOpcode::SetGotoVariable:
		case ValueOpcode::GetScc:
		case ValueOpcode::SetScc:
		case ValueOpcode::GetExec:
		case ValueOpcode::SetExec:
		case ValueOpcode::GetExecLo:
		case ValueOpcode::SetExecLo:
		case ValueOpcode::GetExecHi:
		case ValueOpcode::SetExecHi:
		case ValueOpcode::GetVcc:
		case ValueOpcode::SetVcc:
		case ValueOpcode::GetVccLo:
		case ValueOpcode::SetVccLo:
		case ValueOpcode::GetVccHi:
		case ValueOpcode::SetVccHi:
		case ValueOpcode::GetM0:
		case ValueOpcode::SetM0: return true;
		default: return false;
	}
}

bool IsRuntimeRead(ValueOpcode opcode) {
	return opcode == ValueOpcode::ReadConstBuffer ||
	       AddressOpcodeInfoOf(opcode).access == AddressAccess::Read;
}

struct InstPairHash {
	size_t operator()(const std::pair<const Inst*, const Inst*>& pair) const noexcept {
		const auto a = reinterpret_cast<uintptr_t>(pair.first);
		const auto b = reinterpret_cast<uintptr_t>(pair.second);
		return std::hash<uintptr_t> {}(a ^ (b * 0x9e3779b97f4a7c15ull + (a << 6u) + (a >> 2u)));
	}
};

struct EquivalentVisited {
	static constexpr size_t InlineCapacity = 16;

	std::array<std::pair<const Inst*, const Inst*>, InlineCapacity>          inline_pairs {};
	size_t                                                                   inline_count = 0;
	std::unordered_set<std::pair<const Inst*, const Inst*>, InstPairHash>    overflow;

	bool Insert(const Inst* lhs, const Inst* rhs) {
		const std::pair pair {lhs, rhs};
		if (overflow.empty()) {
			for (size_t i = 0; i < inline_count; ++i) {
				if (inline_pairs[i] == pair) {
					return false;
				}
			}
			if (inline_count < InlineCapacity) {
				inline_pairs[inline_count++] = pair;
				return true;
			}
			overflow.reserve(InlineCapacity * 2u);
			for (size_t i = 0; i < inline_count; ++i) {
				overflow.insert(inline_pairs[i]);
			}
		}
		return overflow.insert(pair).second;
	}
};

bool EquivalentValue(const ResourcePlan& program, Value left, Value right, EquivalentVisited& visited) {
	left  = left.Resolve();
	right = right.Resolve();
	if (left == right) {
		return true;
	}
	if (left.IsImmediate() || right.IsImmediate() || left.GetType() != right.GetType()) {
		return false;
	}
	const auto* lhs = left.TryInstruction();
	const auto* rhs = right.TryInstruction();
	if (lhs == nullptr || rhs == nullptr || lhs->GetOpcode() != rhs->GetOpcode() ||
	    lhs->NumArgs() != rhs->NumArgs()) {
		return false;
	}
	if (!visited.Insert(lhs, rhs)) {
		return true;
	}
	if (IsRuntimeRead(lhs->GetOpcode())) {
		const auto li = lhs->Flags<MemoryFlags>().index;
		const auto ri = rhs->Flags<MemoryFlags>().index;
		if (li >= program.memory_info.size() || ri >= program.memory_info.size() ||
		    program.memory_info[li] != program.memory_info[ri]) {
			return false;
		}
	} else if (lhs->GetOpcode() != ValueOpcode::ReadConst &&
	           lhs->Flags<uint64_t>() != rhs->Flags<uint64_t>()) {
		return false;
	}
	for (size_t index = 0; index < lhs->NumArgs(); index++) {
		if (lhs->GetOpcode() == ValueOpcode::Phi && lhs->PhiBlock(index) != rhs->PhiBlock(index)) {
			return false;
		}
		if (!EquivalentValue(program, lhs->Arg(index), rhs->Arg(index), visited)) {
			return false;
		}
	}
	return true;
}

uint64_t MixPtrHash(uint64_t x) noexcept {
	x ^= x >> 33u;
	x *= 0xff51afd7ed558ccduLL;
	x ^= x >> 33u;
	x *= 0xc4ceb9fe1a85ec53uLL;
	x ^= x >> 33u;
	return x;
}

template <typename K, typename V>
struct FlatPtrMap {
	struct Entry {
		const K* key = nullptr;
		V        value {};
	};

	std::vector<Entry> entries;
	size_t             active_cap = 0;
	size_t             mask       = 0;
	size_t             count      = 0;

	void Reset(size_t expected) {
		size_t       target  = 16u;
		const size_t min_cap = expected > (SIZE_MAX >> 1u) ? SIZE_MAX : expected * 2u;
		while (target < min_cap && (target << 1u) > target) {
			target <<= 1u;
		}
		if (entries.size() < target) {
			entries.resize(target);
		}
		std::fill_n(entries.data(), target, Entry {});
		active_cap = target;
		mask       = target - 1u;
		count      = 0;
	}

	bool Emplace(const K* key, V value) {
		if (active_cap == 0u || (count + 1u) * 2u > active_cap) {
			const size_t       new_cap = active_cap == 0u ? 16u : (active_cap << 1u);
			std::vector<Entry> next(new_cap);
			const size_t       next_mask = new_cap - 1u;
			for (size_t i = 0; i < active_cap; ++i) {
				const auto& entry = entries[i];
				if (entry.key == nullptr) {
					continue;
				}
				size_t idx =
				    static_cast<size_t>(MixPtrHash(reinterpret_cast<uintptr_t>(entry.key))) & next_mask;
				while (next[idx].key != nullptr) {
					idx = (idx + 1u) & next_mask;
				}
				next[idx] = entry;
			}
			entries    = std::move(next);
			active_cap = new_cap;
			mask       = next_mask;
		}
		size_t idx = static_cast<size_t>(MixPtrHash(reinterpret_cast<uintptr_t>(key))) & mask;
		while (entries[idx].key != nullptr) {
			if (entries[idx].key == key) {
				return false;
			}
			idx = (idx + 1u) & mask;
		}
		entries[idx] = {key, value};
		++count;
		return true;
	}

	[[nodiscard]] const V* Find(const K* key) const noexcept {
		if (key == nullptr || active_cap == 0u) {
			return nullptr;
		}
		size_t idx = static_cast<size_t>(MixPtrHash(reinterpret_cast<uintptr_t>(key))) & mask;
		while (entries[idx].key != nullptr) {
			if (entries[idx].key == key) {
				return &entries[idx].value;
			}
			idx = (idx + 1u) & mask;
		}
		return nullptr;
	}
};

struct FlatU32Set {
	std::vector<uint32_t> keys;
	size_t                active_cap = 0;
	size_t                mask       = 0;
	size_t                count      = 0;

	void Reset(size_t expected) {
		size_t       target  = 16u;
		const size_t min_cap = expected > (SIZE_MAX >> 1u) ? SIZE_MAX : expected * 2u;
		while (target < min_cap && (target << 1u) > target) {
			target <<= 1u;
		}
		if (keys.size() < target) {
			keys.resize(target, UINT32_MAX);
		}
		std::fill_n(keys.data(), target, UINT32_MAX);
		active_cap = target;
		mask       = target - 1u;
		count      = 0;
	}

	bool Insert(uint32_t key) {
		if (active_cap == 0u || (count + 1u) * 2u > active_cap) {
			const size_t          new_cap = active_cap == 0u ? 16u : (active_cap << 1u);
			std::vector<uint32_t> next(new_cap, UINT32_MAX);
			const size_t          next_mask = new_cap - 1u;
			for (size_t i = 0; i < active_cap; ++i) {
				const uint32_t k = keys[i];
				if (k == UINT32_MAX) {
					continue;
				}
				size_t idx = static_cast<size_t>(MixPtrHash(k)) & next_mask;
				while (next[idx] != UINT32_MAX) {
					idx = (idx + 1u) & next_mask;
				}
				next[idx] = k;
			}
			keys       = std::move(next);
			active_cap = new_cap;
			mask       = next_mask;
		}
		size_t idx = static_cast<size_t>(MixPtrHash(key)) & mask;
		while (keys[idx] != UINT32_MAX) {
			if (keys[idx] == key) {
				return false;
			}
			idx = (idx + 1u) & mask;
		}
		keys[idx] = key;
		++count;
		return true;
	}
};

struct ValidateOpcodeMeta {
	std::array<Type, 16> arg_types {};
	AddressOpcodeInfo    address_info {};
	ImageOpcodeInfo      image_info {};
	uint16_t             num_args             = 0u;
	uint8_t              buffer_components    = 0u;
	BufferAccess         buffer_access        = BufferAccess::None;
	uint8_t              shared_components    = 0u;
	uint8_t              composite_components = 0u;
	bool                 is_register_pseudo   = false;
	bool                 fixed_signature      = false;
	bool                 has_special_check    = false;
};

const auto& GetValidateOpcodeTable() {
	static const auto table = [] {
		constexpr size_t OpcodeCount = static_cast<size_t>(ValueOpcode::Count);
		std::array<ValidateOpcodeMeta, OpcodeCount> result {};
		for (size_t i = 0; i < OpcodeCount; ++i) {
			const auto op             = static_cast<ValueOpcode>(i);
			auto&      m              = result[i];
			m.is_register_pseudo      = IsRegisterStatePseudo(op);
			m.fixed_signature         = op != ValueOpcode::Phi && op != ValueOpcode::Identity;
			if (m.fixed_signature) {
				const size_t n = NumArgsOf(op);
				m.num_args     = static_cast<uint16_t>(n);
				const size_t k = std::min(n, m.arg_types.size());
				for (size_t a = 0; a < k; ++a) {
					m.arg_types[a] = ArgTypeOf(op, a);
				}
			}
			m.address_info         = AddressOpcodeInfoOf(op);
			m.buffer_components    = static_cast<uint8_t>(BufferComponentCount(op));
			m.buffer_access        = BufferAccessOf(op);
			m.shared_components    = static_cast<uint8_t>(SharedComponentCount(op));
			m.image_info           = ImageOpcodeInfoOf(op);
			switch (op) {
				case ValueOpcode::CompositeExtractU64:
				case ValueOpcode::CompositeExtractU32x2: m.composite_components = 2u; break;
				case ValueOpcode::CompositeExtractU32x3: m.composite_components = 3u; break;
				case ValueOpcode::CompositeExtractU32x4: m.composite_components = 4u; break;
				default: break;
			}
			m.has_special_check = m.is_register_pseudo || op == ValueOpcode::ReadConstBuffer ||
			                      m.address_info.access != AddressAccess::None || m.buffer_components != 0u ||
			                      m.shared_components != 0u || m.image_info.access != ImageAccess::None ||
			                      op == ValueOpcode::SetAttribute || m.composite_components != 0u;
		}
		return result;
	}();
	return table;
}

struct InstMeta {
	uint32_t id;
	uint32_t position;
};

struct ValidateScratch {
	struct DfsFrame {
		uint32_t block_idx;
		uint32_t next_succ;
	};
	struct TourFrame {
		uint32_t node;
		uint32_t next_child;
	};
	struct DomCheck {
		const Block* def_parent;
		uint32_t     target_idx;
		uint8_t      kind;
	};

	FlatPtrMap<Block, uint32_t>                 block_indices;
	FlatU32Set                                  block_ids;
	FlatPtrMap<Inst, InstMeta>                  instruction_map;
	std::vector<const Inst*>                    id_to_inst;
	std::vector<uint32_t>                       pred_stamp;
	std::vector<uint32_t>                       succ_stamp;
	std::vector<uint32_t>                       expected_stamp;
	std::vector<uint32_t>                       phi_stamp;
	uint32_t                                    block_gen = 0u;
	uint32_t                                    phi_gen   = 0u;
	std::vector<uint32_t>                       high_fanout_forward_uses;
	std::vector<uint32_t>                       high_fanout_defs;
	std::vector<std::pair<const Inst*, size_t>> seen_uses;
	FlatU32Set                                  indirect_values;
	std::vector<DomCheck>                       dom_checks;
	std::vector<uint32_t>                       rpo_order;
	std::vector<uint8_t>                        visited;
	std::vector<DfsFrame>                       dfs_stack;
	std::vector<uint32_t>                       rpo_num;
	std::vector<uint32_t>                       pred_offsets;
	std::vector<uint32_t>                       pred_rpos;
	std::vector<uint32_t>                       idom;
	std::vector<uint32_t>                       first_child;
	std::vector<uint32_t>                       next_sibling;
	std::vector<uint32_t>                       block_dom_in;
	std::vector<uint32_t>                       block_dom_out;
	std::vector<TourFrame>                      tour_stack;

	void ClearFanoutCounts() noexcept {
		for (const uint32_t id: high_fanout_defs) {
			high_fanout_forward_uses[id] = 0u;
		}
		high_fanout_defs.clear();
	}
};

struct ValidateScratchPool {
	static constexpr size_t NumSlots = 64u;

	struct alignas(64) Slot {
		std::atomic<ValidateScratch*> ptr {nullptr};
	};

	std::array<Slot, NumSlots> slots {};
	std::atomic<uint32_t>      next_slot {0u};

	~ValidateScratchPool() {
		for (auto& slot: slots) {
			delete slot.ptr.exchange(nullptr, std::memory_order_acq_rel);
		}
	}

	ValidateScratch* Acquire(uint32_t& slot_hint) {
		if (slot_hint == 0u) {
			slot_hint = (next_slot.fetch_add(1u, std::memory_order_relaxed) & (NumSlots - 1u)) + 1u;
		}
		const size_t primary = static_cast<size_t>(slot_hint - 1u);
		if (auto* scratch = slots[primary].ptr.exchange(nullptr, std::memory_order_acquire)) {
			return scratch;
		}
		for (size_t offset = 1u; offset < NumSlots; ++offset) {
			if (auto* scratch = slots[(primary + offset) & (NumSlots - 1u)].ptr.exchange(
			        nullptr, std::memory_order_acquire)) {
				return scratch;
			}
		}
		return new ValidateScratch();
	}

	void Release(ValidateScratch* scratch, uint32_t slot_hint) noexcept {
		if (scratch == nullptr) {
			return;
		}
		const size_t     primary  = slot_hint == 0u ? 0u : static_cast<size_t>(slot_hint - 1u);
		ValidateScratch* expected = nullptr;
		if (slots[primary].ptr.compare_exchange_strong(expected, scratch, std::memory_order_release,
		                                               std::memory_order_relaxed)) {
			return;
		}
		for (size_t offset = 1u; offset < NumSlots; ++offset) {
			expected = nullptr;
			if (slots[(primary + offset) & (NumSlots - 1u)].ptr.compare_exchange_strong(
			        expected, scratch, std::memory_order_release, std::memory_order_relaxed)) {
				return;
			}
		}
		delete scratch;
	}
};

}

ResourcePlan::ResourcePlan() = default;
ResourcePlan::ResourcePlan(ResourcePlan&&) noexcept = default;

ResourcePlan::~ResourcePlan() {
	for (auto& inst: value_storage) {
		inst.DropArgs();
	}
}

ResourcePlan& ResourcePlan::operator=(ResourcePlan&& other) noexcept {
	if (this != &other) {
		this->~ResourcePlan();
		new (this) ResourcePlan(std::move(other));
	}
	return *this;
}

Program::~Program() {
	for (auto& inst: value_storage) {
		inst.DropArgs();
	}
	for (auto* block: blocks) {
		for (auto& inst: *block) {
			inst.DropArgs();
		}
	}
}

Program& Program::operator=(Program&& other) noexcept {
	if (this != &other) {
		this->~Program();
		new (this) Program(std::move(other));
	}
	return *this;
}

CompiledShaderInfo Program::TakeCompiledInfo() && {
	CompiledShaderInfo result {
	    .bda_read_plan      = BuildBdaReadPlan(*this),
	    .stage              = stage,
	    .shader_hash        = shader_hash,
	    .wave_size          = wave_size,
	    .user_data_base     = user_data_base,
	    .has_address_writes = has_address_writes,
	    .table_mode         = table_mode,
	    .table_plan         = std::move(table_plan),
	    .info               = std::move(info),
	    .bindings           = std::move(bindings),
	};
	for (const auto& output: result.info.outputs) {
		if (output.kind == StageOutputKind::Parameter && output.index < 32) {
			result.param_export_mask |= 1u << output.index;
		}
	}
	return result;
}

bool EquivalentValue(const ResourcePlan& program, Value left, Value right) {
	left  = left.Resolve();
	right = right.Resolve();
	if (left == right) {
		return true;
	}
	if (left.IsImmediate() || right.IsImmediate() || left.GetType() != right.GetType()) {
		return false;
	}
	const auto* lhs = left.TryInstruction();
	const auto* rhs = right.TryInstruction();
	if (lhs == nullptr || rhs == nullptr || lhs->GetOpcode() != rhs->GetOpcode() ||
	    lhs->NumArgs() != rhs->NumArgs()) {
		return false;
	}
	EquivalentVisited visited;
	return EquivalentValue(program, left, right, visited);
}

bool EquivalentSelectorDomain(const ResourcePlan& program,
                              const DescriptorSource::IndirectDescriptor& left,
                              const DescriptorSource::IndirectDescriptor& right) {
	return left.selector == right.selector && left.signed_count == right.signed_count &&
	       left.workgroup_axis == right.workgroup_axis &&
	       left.workgroup_multiplier == right.workgroup_multiplier &&
	       left.workgroup_shift == right.workgroup_shift &&
	       EquivalentValue(program, left.key_count, right.key_count) &&
	       EquivalentValue(program, left.selector_first, right.selector_first) &&
	       EquivalentValue(program, left.selector_mask, right.selector_mask) &&
	       EquivalentValue(program, left.selector_byte_bias, right.selector_byte_bias);
}

Value ResolveInvariantPhi(const ResourcePlan& program, Value value) {
	value            = value.Resolve();
	const auto* root = value.TryInstruction();
	if (root == nullptr || root->GetOpcode() != ValueOpcode::Phi) {
		return value;
	}
	Value                    invariant;
	std::vector<Value>       pending {value};
	std::vector<const Inst*> visited;
	visited.reserve(8);
	while (!pending.empty()) {
		const auto current = pending.back().Resolve();
		pending.pop_back();
		const auto* inst = current.TryInstruction();
		if (inst != nullptr && inst->GetOpcode() == ValueOpcode::Phi) {
			if (std::ranges::find(visited, inst) != visited.end()) {
				continue;
			}
			visited.push_back(inst);
			for (size_t index = 0; index < inst->NumArgs(); index++) {
				pending.push_back(inst->Arg(index));
			}
			continue;
		}
		if (invariant.IsEmpty()) {
			invariant = current;
		} else if (!EquivalentValue(program, invariant, current)) {
			return {};
		}
	}
	return invariant;
}

Value ResolveActiveU32(Value value, Value active) {
	for (uint32_t depth = 0; depth <= 32; ++depth) {
		value = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::SelectU32 ||
		    inst->Arg(0).Resolve() != active)
			return value;
		value = inst->Arg(1);
	}
	return {};
}

uint32_t StorageBufferElementBits(const Program& program, const MemoryInfo& memory) {
	if (!memory.formatted) return memory.data_bits;
	const auto format = memory.typed
	                        ? Format::DecodeTBufferFormat(memory.data_format, memory.number_format)
	                        : program.info.buffers[memory.resource].descriptor_format;
	const auto info = Format::GetFormatInfo(format);
	return info.type == Format::ComponentType::Unknown || info.packed_bitfield
	           ? 32u : info.component_bits[0];
}

bool HasShaderMemoryWrites(const Program& program) {
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			const auto op     = inst.GetOpcode();
			const auto buffer = BufferAccessOf(op);
			const auto image  = ImageOpcodeInfoOf(op).access;
			if (buffer == BufferAccess::Write || buffer == BufferAccess::Atomic ||
			    image == ImageAccess::Write || image == ImageAccess::Atomic ||
			    AddressOpcodeInfoOf(op).access == AddressAccess::Write) {
				return true;
			}
		}
	}
	return false;
}

void ValidateProgram(const Program& program) {
	if (program.blocks.size() != program.block_storage.size()) {
		return Fail("value IR block storage is inconsistent");
	}
	const size_t block_count = program.blocks.size();
	size_t       total_insts = 0u;
	for (const auto* block: program.blocks) {
		if (block != nullptr) {
			total_insts += block->Instructions().size();
		}
	}

	static ValidateScratchPool scratch_pool;
	thread_local uint32_t      slot_hint   = 0u;
	ValidateScratch*           scratch_ptr = scratch_pool.Acquire(slot_hint);
	scratch_ptr->ClearFanoutCounts();
	struct ScratchGuard {
		ValidateScratchPool& pool;
		ValidateScratch*     ptr;
		uint32_t             slot;
		bool                 trim;
		~ScratchGuard() {
			if (trim) {
				delete ptr;
			} else {
				ptr->ClearFanoutCounts();
				pool.Release(ptr, slot);
			}
		}
	} scratch_guard {scratch_pool, scratch_ptr, slot_hint,
	                 total_insts > 65536u || block_count > 8192u};
	auto& scratch = *scratch_ptr;

	auto& block_indices = scratch.block_indices;
	block_indices.Reset(block_count);
	auto& block_ids = scratch.block_ids;
	block_ids.Reset(block_count);
	auto& instruction_map = scratch.instruction_map;
	instruction_map.Reset(total_insts);
	auto& id_to_inst = scratch.id_to_inst;
	id_to_inst.clear();
	id_to_inst.reserve(total_insts);
	for (size_t block_index = 0; block_index < block_count; block_index++) {
		const auto* block = program.blocks[block_index];
		if (block == nullptr || program.block_storage[block_index] == nullptr ||
		    block != program.block_storage[block_index].get()) {
			return Fail("value IR block pointer is inconsistent");
		}
		if (!block_indices.Emplace(block, static_cast<uint32_t>(block_index))) {
			return Fail("value IR block pointer is duplicated");
		}
		if (block->id == UINT32_MAX) {
			return Fail("value IR block uses the reserved exit id");
		}
		if (!block_ids.Insert(block->id)) {
			return Fail("value IR block id is duplicated");
		}
		uint32_t position = 0;
		for (const auto& inst: *block) {
			const uint32_t id = static_cast<uint32_t>(id_to_inst.size());
			if (!instruction_map.Emplace(&inst, {id, position++})) {
				return Fail("value IR instruction is duplicated");
			}
			id_to_inst.push_back(&inst);
		}
	}
	if (block_count == 0u) {
		return;
	}
	if (!program.blocks.front()->ImmPredecessors().empty()) {
		return Fail("value IR entry block has a predecessor");
	}

	auto& pred_stamp     = scratch.pred_stamp;
	auto& succ_stamp     = scratch.succ_stamp;
	auto& expected_stamp = scratch.expected_stamp;
	auto& phi_stamp      = scratch.phi_stamp;
	if (pred_stamp.size() < block_count) {
		pred_stamp.resize(block_count, 0u);
		succ_stamp.resize(block_count, 0u);
		expected_stamp.resize(block_count, 0u);
		phi_stamp.resize(block_count, 0u);
	}
	auto& high_fanout_forward_uses = scratch.high_fanout_forward_uses;
	auto& high_fanout_defs         = scratch.high_fanout_defs;
	auto& indirect_values          = scratch.indirect_values;
	auto& dom_checks               = scratch.dom_checks;
	dom_checks.clear();
	const auto& opcode_table = GetValidateOpcodeTable();

	for (size_t block_index = 0; block_index < block_count; block_index++) {
		if (++scratch.block_gen == 0u) {
			std::ranges::fill(pred_stamp, 0u);
			std::ranges::fill(succ_stamp, 0u);
			std::ranges::fill(expected_stamp, 0u);
			scratch.block_gen = 1u;
		}
		const uint32_t block_gen  = scratch.block_gen;
		const auto*    block      = program.blocks[block_index];
		size_t         pred_count = 0;
		for (const auto* predecessor: block->ImmPredecessors()) {
			const auto* pred_idx = block_indices.Find(predecessor);
			if (predecessor == nullptr || pred_idx == nullptr) {
				return Fail("value IR block has a foreign predecessor");
			}
			if (pred_stamp[*pred_idx] == block_gen) {
				return Fail("value IR block predecessor is duplicated");
			}
			pred_stamp[*pred_idx] = block_gen;
			++pred_count;
			if (std::ranges::find(predecessor->ImmSuccessors(), block) ==
			    predecessor->ImmSuccessors().end()) {
				return Fail("value IR predecessor edge is not reciprocal");
			}
		}

		size_t succ_count = 0;
		for (const auto* successor: block->ImmSuccessors()) {
			const auto* succ_idx = block_indices.Find(successor);
			if (successor == nullptr || succ_idx == nullptr) {
				return Fail("value IR block has a foreign successor");
			}
			if (succ_stamp[*succ_idx] == block_gen) {
				return Fail("value IR block successor is duplicated");
			}
			succ_stamp[*succ_idx] = block_gen;
			++succ_count;
			if (std::ranges::find(successor->ImmPredecessors(), block) ==
			    successor->ImmPredecessors().end()) {
				return Fail("value IR successor edge is not reciprocal");
			}
		}

		size_t     expected_count        = 0;
		bool       expected_matches_succ = true;
		const auto add_target            = [&](const Block* target) {
			const auto* target_idx = block_indices.Find(target);
			if (target_idx == nullptr) {
				return false;
			}
			if (expected_stamp[*target_idx] != block_gen) {
				expected_stamp[*target_idx] = block_gen;
				++expected_count;
				if (succ_stamp[*target_idx] != block_gen) {
					expected_matches_succ = false;
				}
			}
			return true;
		};
		const auto& terminator             = block->terminator;
		const auto  validate_control_value = [&](Value value, Type type) {
			if (value.IsEmpty() || value.GetType() != type) {
				return false;
			}
			const auto* definition = value.TryInstruction();
			return definition == nullptr || instruction_map.Find(definition) != nullptr;
		};
		switch (terminator.kind) {
			case CFG::TerminatorKind::Branch:
				if (!add_target(terminator.true_block)) {
					return Fail("value IR branch target is missing");
				}
				break;
			case CFG::TerminatorKind::ConditionalBranch:
				if (!add_target(terminator.true_block) || !add_target(terminator.false_block)) {
					return Fail("value IR conditional branch target is missing");
				}
				if (!validate_control_value(block->condition, Type::U1)) {
					return Fail("value IR conditional branch condition is invalid");
				}
				break;
			case CFG::TerminatorKind::IndirectBranch: {
				if (!validate_control_value(block->indirect_target, Type::U32)) {
					return Fail("value IR indirect branch selector is invalid");
				}
				indirect_values.Reset(terminator.cases.size());
				bool has_max_indirect = false;
				for (const auto& branch: terminator.cases) {
					const bool inserted = branch.value == UINT32_MAX ? !std::exchange(has_max_indirect, true)
					                                                 : indirect_values.Insert(branch.value);
					if (!inserted) {
						return Fail("value IR indirect selector value is duplicated");
					}
					if (!add_target(branch.target)) {
						return Fail("value IR indirect branch target is missing");
					}
				}
				break;
			}
			case CFG::TerminatorKind::Return:
			case CFG::TerminatorKind::Unsupported: break;
		}
		if ((terminator.merge_block != nullptr &&
		     block_indices.Find(terminator.merge_block) == nullptr) ||
		    (terminator.continue_block != nullptr &&
		     block_indices.Find(terminator.continue_block) == nullptr)) {
			return Fail("value IR structured control target is missing");
		}
		if (!expected_matches_succ || expected_count != succ_count) {
			return Fail("value IR terminator and successor graph disagree");
		}

		bool     saw_non_phi = false;
		uint32_t inst_pos    = 0u;
		for (const auto& inst: *block) {
			if (inst.Parent() != block) {
				return Fail("value IR instruction has the wrong parent block");
			}
			const auto  op       = inst.GetOpcode();
			const auto& op_meta  = opcode_table[static_cast<size_t>(op)];
			const auto  num_args = inst.NumArgs();
			const bool  is_phi   = op == ValueOpcode::Phi;
			if (is_phi) {
				if (saw_non_phi) {
					return Fail("value IR Phi appears after a non-Phi instruction");
				}
				if (inst.NumPhiBlocks() != num_args) {
					return Fail("value IR Phi parent table is inconsistent");
				}
				if (num_args == 0) {
					return Fail("value IR Phi has no incoming values");
				}
				if (++scratch.phi_gen == 0u) {
					std::ranges::fill(phi_stamp, 0u);
					scratch.phi_gen = 1u;
				}
				const uint32_t phi_gen = scratch.phi_gen;
				for (size_t arg_index = 0; arg_index < num_args; arg_index++) {
					const auto* predecessor = inst.PhiBlock(arg_index);
					const auto* pred_idx    = block_indices.Find(predecessor);
					if (predecessor == nullptr || pred_idx == nullptr ||
					    pred_stamp[*pred_idx] != block_gen) {
						return Fail("value IR Phi has a foreign or non-predecessor parent");
					}
					if (phi_stamp[*pred_idx] == phi_gen) {
						return Fail("value IR Phi parent is duplicated");
					}
					phi_stamp[*pred_idx] = phi_gen;
					if (inst.Arg(arg_index).GetType() != inst.GetType()) {
						return Fail("value IR Phi incoming type does not match its result");
					}
				}
				if (num_args != pred_count) {
					return Fail("value IR Phi does not cover every predecessor");
				}
			} else {
				saw_non_phi = true;
			}
			if (op_meta.is_register_pseudo) {
				return Fail(fmt::format("register-state pseudo {} survived SSA rewrite",
				                        ValueOpcodeName(op)));
			}
			const bool fixed_signature = op_meta.fixed_signature;
			if (fixed_signature && inst.GetType() == Type::Opaque) {
				return Fail(fmt::format("untyped opcode {} survived translation",
				                        ValueOpcodeName(op)));
			}
			if (fixed_signature && num_args != op_meta.num_args) {
				return Fail(fmt::format("{} has {} arguments, expected {}",
				                        ValueOpcodeName(op), num_args,
				                        op_meta.num_args));
			}
			if (op_meta.has_special_check) {
				if (op == ValueOpcode::ReadConstBuffer) {
					const auto memory_index = inst.Flags<MemoryFlags>().index;
					if (memory_index >= program.memory_info.size()) {
						return Fail(fmt::format("{} has an invalid memory-info index",
						                        ValueOpcodeName(op)));
					}
					const auto& memory = program.memory_info[memory_index];
					if (memory.kind != ResourceKind::ScalarBuffer &&
					    memory.kind != ResourceKind::IndirectBuffer) {
						return Fail(fmt::format("{} has an invalid scalar-memory resource kind",
						                        ValueOpcodeName(op)));
					}
					const bool valid_group_width =
					    memory.component_count == 1u || memory.component_count == 2u ||
					    memory.component_count == 4u || memory.component_count == 8u ||
					    memory.component_count == 16u;
					if (memory.data_bits != 32u || memory.data_dwords != 1u || !valid_group_width ||
					    memory.component_index >= memory.component_count) {
						return Fail(fmt::format("{} has inconsistent scalar-memory metadata",
						                        ValueOpcodeName(op)));
					}
				}
				const auto& address_info = op_meta.address_info;
				if (address_info.access != AddressAccess::None) {
					const auto memory_index = inst.Flags<MemoryFlags>().index;
					if (memory_index >= program.memory_info.size()) {
						return Fail(fmt::format("{} has an invalid memory-info index",
						                        ValueOpcodeName(op)));
					}
					const auto& memory = program.memory_info[memory_index];
					if (!IsAddressResourceKind(memory.kind) ||
					    (memory.kind == ResourceKind::ScalarAddress &&
					     op != ValueOpcode::LoadAddressU32)) {
						return Fail(fmt::format("{} has an invalid address resource kind",
						                        ValueOpcodeName(op)));
					}
					const bool scalar_address = memory.kind == ResourceKind::ScalarAddress;
					const bool valid_group_width =
					    scalar_address
					        ? memory.component_count == 1u || memory.component_count == 2u ||
					              memory.component_count == 4u || memory.component_count == 8u ||
					              memory.component_count == 16u
					        : memory.component_count >= 1u && memory.component_count <= 4u;
					if (memory.data_bits != address_info.data_bits || memory.data_dwords != 1u ||
					    !valid_group_width || memory.component_index >= memory.component_count ||
					    memory.sampler != 0u) {
						return Fail(fmt::format("{} has inconsistent address-memory metadata",
						                        ValueOpcodeName(op)));
					}
				}
				const auto buffer_components = op_meta.buffer_components;
				if (buffer_components != 0u) {
					const auto memory_index = inst.Flags<MemoryFlags>().index;
					if (memory_index >= program.memory_info.size()) {
						return Fail(fmt::format("{} has an invalid memory-info index",
						                        ValueOpcodeName(op)));
					}
					const auto& memory = program.memory_info[memory_index];
					const bool  vector_buffer = memory.kind == ResourceKind::Buffer ||
					                            memory.kind == ResourceKind::IndirectBuffer;
					if (!vector_buffer && memory.kind != ResourceKind::ScalarBuffer) {
						return Fail(fmt::format("{} has a non-buffer resource kind",
						                        ValueOpcodeName(op)));
					}
					if (memory.kind == ResourceKind::IndirectBuffer &&
					    !memory.SupportsIndirectBufferAccess(op)) {
						return Fail("indirect buffer requires a scalar, raw 8/16-bit, raw DWORD x1/x2/x3/x4, "
						            "or 32-bit formatted (including typed) load, a raw 8/16-bit or DWORD store, a 32-bit formatted "
						            "(including typed) store or a raw 32-bit integer atomic");
					}
					const auto access = op_meta.buffer_access;
					const bool packed_formatted =
					    (access == BufferAccess::Read || access == BufferAccess::Write) && memory.formatted &&
					    memory.data_bits == 16u && (memory.component_count + 1u) / 2u == buffer_components;
					if (buffer_components > 1u &&
					    (!vector_buffer || (memory.data_bits != 32u && !packed_formatted) ||
					     memory.data_dwords != buffer_components || memory.component_index != 0u)) {
						return Fail(fmt::format("{} has inconsistent native-wide metadata",
						                        ValueOpcodeName(op)));
					}
					if (buffer_components == 1u &&
					    (op == ValueOpcode::LoadBufferU32 ||
					     op == ValueOpcode::StoreBufferU32) &&
					    memory.data_dwords != 1u) {
						return Fail(fmt::format("{} retains scalar-sibling width metadata",
						                        ValueOpcodeName(op)));
					}
				}
				const auto shared_components = op_meta.shared_components;
				if (shared_components != 0u) {
					const auto memory_index = inst.Flags<MemoryFlags>().index;
					if (memory_index >= program.memory_info.size()) {
						return Fail(fmt::format("{} has an invalid memory-info index",
						                        ValueOpcodeName(op)));
					}
					const auto& memory = program.memory_info[memory_index];
					if ((memory.kind != ResourceKind::Lds && memory.kind != ResourceKind::Gds) ||
					    memory.resource != 0u || memory.sampler != 0u || memory.component_count == 0u ||
					    memory.component_index >= memory.component_count) {
						return Fail(fmt::format("{} has invalid shared-memory metadata",
						                        ValueOpcodeName(op)));
					}
					uint32_t expected_bits = 32u;
					if (op == ValueOpcode::LoadSharedU8 ||
					    op == ValueOpcode::WriteSharedU8) {
						expected_bits = 8u;
					} else if (op == ValueOpcode::LoadSharedU16 ||
					           op == ValueOpcode::WriteSharedU16) {
						expected_bits = 16u;
					}
					if (memory.data_bits != expected_bits || memory.data_dwords != shared_components ||
					    (shared_components > 1u && memory.component_index != 0u)) {
						return Fail(fmt::format("{} has inconsistent shared-memory width",
						                        ValueOpcodeName(op)));
					}
				}
				const auto& image_info = op_meta.image_info;
				if (image_info.access != ImageAccess::None) {
					const auto memory_index = inst.Flags<MemoryFlags>().index;
					if (memory_index >= program.memory_info.size()) {
						return Fail(fmt::format("{} has an invalid memory-info index",
						                        ValueOpcodeName(op)));
					}
					const auto& memory = program.memory_info[memory_index];
					if (memory.kind != ResourceKind::Image ||
					    image_info.resource_class == ImageResourceClass::None) {
						return Fail(fmt::format("{} has invalid image-memory metadata",
						                        ValueOpcodeName(op)));
					}
				}
				if (op == ValueOpcode::SetAttribute &&
				    inst.Flags<ExportFlags>().index >= program.export_info.size()) {
					return Fail("SetAttribute has an invalid export-info index");
				}
				const uint32_t composite_components = op_meta.composite_components;
				if (composite_components != 0u &&
				    (!inst.Arg(1).IsImmediate() || inst.Arg(1).GetType() != Type::U32 ||
				     inst.Arg(1).U32() >= composite_components)) {
					return Fail(fmt::format("{} has an invalid component index",
					                        ValueOpcodeName(op)));
				}
			}
			for (size_t arg_index = 0; arg_index < num_args; arg_index++) {
				const auto arg = inst.Arg(arg_index);
				if (arg.IsEmpty()) {
					return Fail(
					    fmt::format("{} has an empty argument", ValueOpcodeName(op)));
				}
				if (fixed_signature) {
					const Type expected_type = arg_index < op_meta.arg_types.size()
					                               ? op_meta.arg_types[arg_index]
					                               : ArgTypeOf(op, arg_index);
					if (arg.GetType() != expected_type) {
						return Fail(fmt::format("{} argument {} has type {}, expected {}",
						                        ValueOpcodeName(op), arg_index,
						                        TypeName(arg.GetType()),
						                        TypeName(expected_type)));
					}
				}
				if (const auto* definition = arg.TryInstruction(); definition != nullptr) {
					const auto* def_meta = instruction_map.Find(definition);
					if (def_meta == nullptr) {
						return Fail("value IR argument has a foreign definition");
					}
					const auto& uses = definition->Uses();
					if (uses.size() <= 16u) {
						const auto use = std::ranges::find_if(uses, [&](const Use& candidate) {
							return candidate.user == &inst && candidate.operand == arg_index;
						});
						if (use == uses.end()) {
							return Fail(fmt::format("{} argument {} is absent from {} reverse uses",
							                        ValueOpcodeName(op), arg_index,
							                        ValueOpcodeName(definition->GetOpcode())));
						}
					} else {
						if (high_fanout_forward_uses.size() < id_to_inst.size()) {
							high_fanout_forward_uses.resize(id_to_inst.size(), 0u);
						}
						if (high_fanout_forward_uses[def_meta->id]++ == 0u) {
							high_fanout_defs.push_back(def_meta->id);
						}
					}
					const auto* def_parent = definition->Parent();
					if (is_phi) {
						const auto* predecessor = inst.PhiBlock(arg_index);
						if (def_parent != predecessor) {
							dom_checks.push_back({def_parent, *block_indices.Find(predecessor), 2u});
						}
					} else if (def_parent == block) {
						if (def_meta->position >= inst_pos) {
							dom_checks.push_back({nullptr, 0u, 0u});
						}
					} else {
						dom_checks.push_back({def_parent, static_cast<uint32_t>(block_index), 1u});
					}
				}
			}
			++inst_pos;
		}
		if (!block->condition.IsEmpty()) {
			if (const auto* def = block->condition.TryInstruction(); def != nullptr && def->Parent() != block) {
				dom_checks.push_back({def->Parent(), static_cast<uint32_t>(block_index), 3u});
			}
		}
		if (!block->indirect_target.IsEmpty()) {
			if (const auto* def = block->indirect_target.TryInstruction(); def != nullptr && def->Parent() != block) {
				dom_checks.push_back({def->Parent(), static_cast<uint32_t>(block_index), 4u});
			}
		}
	}

	if (!high_fanout_defs.empty()) {
		auto& seen_uses = scratch.seen_uses;
		for (const uint32_t def_id: high_fanout_defs) {
			const auto* def = id_to_inst[def_id];
			seen_uses.clear();
			seen_uses.reserve(def->Uses().size());
			for (const auto& u: def->Uses()) {
				if (u.user != nullptr && instruction_map.Find(u.user) != nullptr &&
				    u.operand < u.user->NumArgs() &&
				    u.user->Arg(u.operand).TryInstruction() == def) {
					seen_uses.emplace_back(u.user, u.operand);
				}
			}
			std::ranges::sort(seen_uses);
			const auto unique_range = std::ranges::unique(seen_uses);
			seen_uses.erase(unique_range.begin(), unique_range.end());
			if (seen_uses.size() != high_fanout_forward_uses[def_id]) {
				for (const auto* scan_block: program.blocks) {
					for (const auto& scan_inst: *scan_block) {
						for (size_t arg_index = 0; arg_index < scan_inst.NumArgs(); arg_index++) {
							if (scan_inst.Arg(arg_index).TryInstruction() == def &&
							    !std::ranges::binary_search(
							        seen_uses, std::pair<const Inst*, size_t> {&scan_inst, arg_index})) {
								return Fail(fmt::format("{} argument {} is absent from {} reverse uses",
								                        ValueOpcodeName(scan_inst.GetOpcode()), arg_index,
								                        ValueOpcodeName(def->GetOpcode())));
							}
						}
					}
				}
			}
		}
		scratch.ClearFanoutCounts();
	}

	if (block_count == 1u) {
		for (const auto& check: dom_checks) {
			if (check.kind == 0u) {
				return Fail("value IR instruction uses a same-block definition before it");
			}
			if (check.kind == 3u) {
				return Fail("value IR branch condition definition does not dominate its use");
			}
			if (check.kind == 4u) {
				return Fail("value IR indirect selector definition does not dominate its use");
			}
		}
		return;
	}

	auto& rpo_order = scratch.rpo_order;
	rpo_order.clear();
	rpo_order.reserve(block_count);
	{
		auto& visited = scratch.visited;
		if (visited.size() < block_count) {
			visited.resize(block_count, 0u);
		}
		std::fill_n(visited.data(), block_count, uint8_t {0u});
		auto& stack = scratch.dfs_stack;
		stack.clear();
		stack.reserve(block_count);
		visited[0] = 1u;
		stack.push_back({0u, 0u});
		while (!stack.empty()) {
			auto&      frame = stack.back();
			const auto succs = program.blocks[frame.block_idx]->ImmSuccessors();
			if (frame.next_succ < succs.size()) {
				const uint32_t succ_idx = *block_indices.Find(succs[frame.next_succ++]);
				if (visited[succ_idx] == 0u) {
					visited[succ_idx] = 1u;
					stack.push_back({succ_idx, 0u});
				}
			} else {
				rpo_order.push_back(frame.block_idx);
				stack.pop_back();
			}
		}
		std::ranges::reverse(rpo_order);
	}
	if (rpo_order.size() != block_count) {
		return Fail("value IR contains an unreachable block");
	}

	constexpr uint32_t InvalidIdx = UINT32_MAX;
	auto&              rpo_num    = scratch.rpo_num;
	if (rpo_num.size() < block_count) {
		rpo_num.resize(block_count);
	}
	for (size_t r = 0; r < block_count; r++) {
		rpo_num[rpo_order[r]] = static_cast<uint32_t>(r);
	}

	auto& pred_offsets = scratch.pred_offsets;
	if (pred_offsets.size() < block_count + 1u) {
		pred_offsets.resize(block_count + 1u);
	}
	size_t total_preds = 0u;
	for (size_t r = 0; r < block_count; r++) {
		pred_offsets[r] = static_cast<uint32_t>(total_preds);
		total_preds += program.blocks[rpo_order[r]]->ImmPredecessors().size();
	}
	pred_offsets[block_count] = static_cast<uint32_t>(total_preds);
	auto& pred_rpos           = scratch.pred_rpos;
	pred_rpos.clear();
	pred_rpos.reserve(total_preds);
	for (size_t r = 0; r < block_count; r++) {
		for (const auto* pred: program.blocks[rpo_order[r]]->ImmPredecessors()) {
			pred_rpos.push_back(rpo_num[*block_indices.Find(pred)]);
		}
	}

	auto& idom = scratch.idom;
	if (idom.size() < block_count) {
		idom.resize(block_count, InvalidIdx);
	}
	std::fill_n(idom.data(), block_count, InvalidIdx);
	idom[0]              = 0u;
	const auto intersect = [&](uint32_t b1, uint32_t b2) {
		while (b1 != b2) {
			while (b1 > b2) {
				b1 = idom[b1];
			}
			while (b2 > b1) {
				b2 = idom[b2];
			}
		}
		return b1;
	};
	bool changed = true;
	while (changed) {
		changed = false;
		for (size_t r = 1; r < block_count; r++) {
			const uint32_t begin    = pred_offsets[r];
			const uint32_t end      = pred_offsets[r + 1u];
			uint32_t       new_idom = InvalidIdx;
			for (uint32_t pi = begin; pi < end; ++pi) {
				const uint32_t p = pred_rpos[pi];
				if (idom[p] == InvalidIdx) {
					continue;
				}
				new_idom = new_idom == InvalidIdx ? p : intersect(p, new_idom);
			}
			if (new_idom != idom[r]) {
				idom[r] = new_idom;
				changed = true;
			}
		}
	}

	auto& first_child  = scratch.first_child;
	auto& next_sibling = scratch.next_sibling;
	if (first_child.size() < block_count) {
		first_child.resize(block_count, InvalidIdx);
		next_sibling.resize(block_count, InvalidIdx);
	}
	std::fill_n(first_child.data(), block_count, InvalidIdx);
	for (size_t r = 1; r < block_count; r++) {
		const uint32_t p = idom[r];
		next_sibling[r]  = first_child[p];
		first_child[p]   = static_cast<uint32_t>(r);
	}

	auto& block_dom_in  = scratch.block_dom_in;
	auto& block_dom_out = scratch.block_dom_out;
	if (block_dom_in.size() < block_count) {
		block_dom_in.resize(block_count, 0u);
		block_dom_out.resize(block_count, 0u);
	}
	{
		auto& stack = scratch.tour_stack;
		stack.clear();
		stack.reserve(block_count);
		uint32_t timer                 = 0u;
		block_dom_in[rpo_order[0]]     = timer++;
		stack.push_back({0u, first_child[0]});
		while (!stack.empty()) {
			auto& frame = stack.back();
			if (frame.next_child != InvalidIdx) {
				const uint32_t child           = frame.next_child;
				frame.next_child               = next_sibling[child];
				block_dom_in[rpo_order[child]] = timer++;
				stack.push_back({child, first_child[child]});
			} else {
				block_dom_out[rpo_order[frame.node]] = timer;
				stack.pop_back();
			}
		}
	}

	const auto dominates_idx = [&](uint32_t def_idx, uint32_t use_idx) {
		return block_dom_in[def_idx] <= block_dom_in[use_idx] &&
		       block_dom_in[use_idx] < block_dom_out[def_idx];
	};

	const Block* last_parent     = nullptr;
	uint32_t     last_parent_idx = 0u;
	const auto   parent_idx_of   = [&](const Block* parent) {
		if (parent == last_parent) {
			return last_parent_idx;
		}
		last_parent_idx = *block_indices.Find(parent);
		last_parent     = parent;
		return last_parent_idx;
	};

	for (const auto& check: dom_checks) {
		switch (check.kind) {
			case 0u:
				return Fail("value IR instruction uses a same-block definition before it");
			case 1u:
				if (!dominates_idx(parent_idx_of(check.def_parent), check.target_idx)) {
					return Fail("value IR instruction definition does not dominate its use");
				}
				break;
			case 2u:
				if (!dominates_idx(parent_idx_of(check.def_parent), check.target_idx)) {
					return Fail("value IR Phi incoming definition does not dominate its edge");
				}
				break;
			case 3u: {
				const auto* def_idx = block_indices.Find(check.def_parent);
				if (def_idx == nullptr || !dominates_idx(*def_idx, check.target_idx)) {
					return Fail("value IR branch condition definition does not dominate its use");
				}
				break;
			}
			case 4u: {
				const auto* def_idx = block_indices.Find(check.def_parent);
				if (def_idx == nullptr || !dominates_idx(*def_idx, check.target_idx)) {
					return Fail("value IR indirect selector definition does not dominate its use");
				}
				break;
			}
			default: break;
		}
	}
}

std::string ProgramToString(const Program& program) {
	std::map<const Inst*, size_t> ids;
	size_t                        next_id = 1;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			ids.emplace(&inst, next_id++);
		}
	}
	const auto value_string = [&](Value value) {
		if (value.IsEmpty()) {
			return std::string("<null>");
		}
		if (const auto* inst = value.TryInstruction(); inst != nullptr) {
			return fmt::format("%{}", ids.at(inst));
		}
		switch (value.GetType()) {
			case Type::ScalarReg: return fmt::format("s{}", RegIndex(value.ScalarRegister()));
			case Type::VectorReg: return fmt::format("v{}", RegIndex(value.VectorRegister()));
			case Type::U1: return std::string(value.U1() ? "true" : "false");
			case Type::U8: return fmt::format("{}u8", value.U8());
			case Type::U16: return fmt::format("{}u16", value.U16());
			case Type::U32: return fmt::format("0x{:08x}", value.U32());
			case Type::U64: return fmt::format("0x{:016x}", value.U64());
			case Type::F16: return fmt::format("f16(0x{:04x})", value.F16Bits());
			case Type::F32: return fmt::format("{}f", value.F32Value());
			default: return fmt::format("<{}>", TypeName(value.GetType()));
		}
	};

	std::string text;
	for (size_t block_index = 0; block_index < program.blocks.size(); block_index++) {
		text +=
		    fmt::format("Block ${} pc=0x{:08x}..0x{:08x}\n", block_index,
		                program.blocks[block_index]->start_pc, program.blocks[block_index]->end_pc);
		for (const auto& inst: *program.blocks[block_index]) {
			const auto type = inst.GetType();
			if (type != Type::Void) {
				text +=
				    fmt::format("  %{:<5} = {}", ids.at(&inst), ValueOpcodeName(inst.GetOpcode()));
			} else {
				text += fmt::format("          {}", ValueOpcodeName(inst.GetOpcode()));
			}
			for (size_t index = 0; index < inst.NumArgs(); index++) {
				text += index == 0 ? " " : ", ";
				if (inst.GetOpcode() == ValueOpcode::Phi) {
					const auto predecessor =
					    std::ranges::find(program.blocks, inst.PhiBlock(index));
					text += fmt::format("[{}, ${}]", value_string(inst.Arg(index)),
					                    std::distance(program.blocks.begin(), predecessor));
				} else {
					text += value_string(inst.Arg(index));
				}
			}
			text +=
			    fmt::format(" ({}; uses={})\n", TypeName(Value(const_cast<Inst*>(&inst)).GetType()),
			                inst.UseCount());
		}
	}
	return text;
}

}
