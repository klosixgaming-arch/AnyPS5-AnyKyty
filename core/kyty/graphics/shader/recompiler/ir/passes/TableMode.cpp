#include "graphics/shader/recompiler/ir/passes/TableMode.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

std::optional<TablePlan::Operand> TableOperand(Value value, size_t slots);

std::optional<TablePlan::Operand> TablePhiOperand(const Inst& phi, size_t slots) {
	std::optional<TablePlan::Operand> common;
	std::vector<const Inst*>          pending {&phi}, seen;
	while (!pending.empty()) {
		const auto* current = pending.back();
		pending.pop_back();
		if (std::ranges::find(seen, current) != seen.end()) continue;
		seen.push_back(current);
		if (seen.size() > 256) return std::nullopt;
		for (size_t i = 0; i < current->NumArgs(); ++i) {
			const auto incoming = current->Arg(i).Resolve();
			if (const auto* source = incoming.TryInstruction(); source != nullptr && source->GetOpcode() == ValueOpcode::Phi) {
				pending.push_back(source);
				continue;
			}
			const auto operand = TableOperand(incoming, slots);
			if (!operand || (common && !(*common == *operand))) return std::nullopt;
			common = operand;
		}
	}
	return common;
}

std::optional<TablePlan::Operand> TableOperand(Value value, size_t slots) {
	using Kind = TablePlan::Operand::Kind;
	value      = value.Resolve();
	if (value.IsImmediate()) {
		if (value.GetType() != Type::U32) return std::nullopt;
		return TablePlan::Operand {Kind::Immediate, value.U32()};
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return std::nullopt;
	if (inst->GetOpcode() == ValueOpcode::Phi) return TablePhiOperand(*inst, slots);
	if (inst->GetOpcode() == ValueOpcode::GetUserData && inst->Arg(0).GetType() == Type::ScalarReg)
		return TablePlan::Operand {Kind::UserData, static_cast<uint32_t>(RegIndex(inst->Arg(0).ScalarRegister()))};
	if (inst->GetOpcode() != ValueOpcode::ReadConst) return std::nullopt;
	const auto slot = inst->Arg(1).Resolve();
	if (!slot.IsImmediate() || slot.GetType() != Type::U32 || slot.U32() >= slots) return std::nullopt;
	return TablePlan::Operand {Kind::Slot, slot.U32()};
}

class EvalBuilder {
public:
	using Operand = TablePlan::Operand;
	using Kind    = Operand::Kind;
	using EvalOp  = TablePlan::EvalOp;
	using Opcode  = EvalOp::Opcode;
	using Pair64  = std::pair<Operand, Operand>;

	EvalBuilder(const Program& program, TablePlan& plan): m_program(program), m_plan(plan) {}

	std::optional<Operand> Eval32(Value value) {
		value = value.Resolve();
		if (value.IsImmediate()) {
			if (value.GetType() == Type::U32) return Operand {Kind::Immediate, value.U32()};
			if (value.GetType() == Type::U1) return Operand {Kind::Immediate, value.U1() ? 1u : 0u};
			return std::nullopt;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return std::nullopt;
		if (const auto it = m_memo32.find(inst); it != m_memo32.end()) return it->second;
		if (m_active.size() > 256 || std::ranges::find(m_active, inst) != m_active.end()) return std::nullopt;
		m_active.push_back(inst);
		const auto pop = [&] { m_active.pop_back(); };
		const auto result = EvalInst32(*inst);
		pop();
		if (result) m_memo32.emplace(inst, *result);
		return result;
	}

	std::optional<Pair64> Eval64(Value value) {
		value = value.Resolve();
		if (value.IsImmediate()) {
			if (value.GetType() != Type::U64) return std::nullopt;
			const auto raw = value.U64();
			return Pair64 {Operand {Kind::Immediate, static_cast<uint32_t>(raw)},
			               Operand {Kind::Immediate, static_cast<uint32_t>(raw >> 32u)}};
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return std::nullopt;
		if (const auto it = m_memo64.find(inst); it != m_memo64.end()) return it->second;
		if (m_active.size() > 256 || std::ranges::find(m_active, inst) != m_active.end()) return std::nullopt;
		m_active.push_back(inst);
		const auto result = EvalInst64(*inst);
		m_active.pop_back();
		if (result) m_memo64.emplace(inst, *result);
		return result;
	}

private:
	Operand Emit(const EvalOp& op) {
		const auto index = static_cast<uint32_t>(m_plan.eval_ops.size());
		m_plan.eval_ops.push_back(op);
		return Operand {Kind::Eval, index};
	}

	std::optional<Operand> EmitUnary(Opcode opcode, Value a) {
		const auto oa = Eval32(a);
		if (!oa) return std::nullopt;
		return Emit({.opcode = opcode, .a = *oa});
	}

	std::optional<Operand> EmitBinary(Opcode opcode, Value a, Value b) {
		const auto oa = Eval32(a), ob = Eval32(b);
		if (!oa || !ob) return std::nullopt;
		return Emit({.opcode = opcode, .a = *oa, .b = *ob});
	}

	std::optional<Operand> EmitTernary(Opcode opcode, Value a, Value b, Value c) {
		const auto oa = Eval32(a), ob = Eval32(b), oc = Eval32(c);
		if (!oa || !ob || !oc) return std::nullopt;
		return Emit({.opcode = opcode, .a = *oa, .b = *ob, .c = *oc});
	}

	std::optional<Operand> EmitQuaternary(Opcode opcode, Value a, Value b, Value c, Value d) {
		const auto oa = Eval32(a), ob = Eval32(b), oc = Eval32(c), od = Eval32(d);
		if (!oa || !ob || !oc || !od) return std::nullopt;
		return Emit({.opcode = opcode, .a = *oa, .b = *ob, .c = *oc, .d = *od});
	}

	std::optional<Operand> EvalPhi32(const Inst& phi) {
		std::optional<Operand>   common;
		std::vector<const Inst*> pending {&phi}, seen;
		while (!pending.empty()) {
			const auto* current = pending.back();
			pending.pop_back();
			if (std::ranges::find(seen, current) != seen.end()) continue;
			seen.push_back(current);
			if (seen.size() > 256) return std::nullopt;
			for (size_t i = 0; i < current->NumArgs(); ++i) {
				const auto incoming = current->Arg(i).Resolve();
				if (const auto* source = incoming.TryInstruction();
				    source != nullptr && source->GetOpcode() == ValueOpcode::Phi) {
					pending.push_back(source);
					continue;
				}
				const auto operand = Eval32(incoming);
				if (!operand || (common && !(*common == *operand))) return std::nullopt;
				common = operand;
			}
		}
		return common;
	}

	std::optional<Operand> EvalInst32(const Inst& inst) {
		switch (inst.GetOpcode()) {
			case ValueOpcode::Phi: return EvalPhi32(inst);
			case ValueOpcode::GetUserData:
				if (inst.Arg(0).GetType() != Type::ScalarReg) return std::nullopt;
				return Operand {Kind::UserData, static_cast<uint32_t>(RegIndex(inst.Arg(0).ScalarRegister()))};
			case ValueOpcode::ReadConst: {
				const auto slot = inst.Arg(1).Resolve();
				if (!slot.IsImmediate() || slot.GetType() != Type::U32 || slot.U32() >= m_program.srt_reads.size())
					return std::nullopt;
				return Operand {Kind::Slot, slot.U32()};
			}
			case ValueOpcode::LoadAddressU32: {
				if (inst.NumArgs() != 4 || inst.Flags<MemoryFlags>().index >= m_program.memory_info.size())
					return std::nullopt;
				const auto& memory    = m_program.memory_info[inst.Flags<MemoryFlags>().index];
				const auto  offset_hi = inst.Arg(2).Resolve();
				const auto  active    = inst.Arg(3).Resolve();
				const auto* handle    = inst.Arg(0).Resolve().TryInstruction();
				if (memory.kind != ResourceKind::ScalarAddress || memory.address_is_full || !offset_hi.IsImmediate() ||
				    offset_hi.GetType() != Type::U32 || offset_hi.U32() != 0 || !active.IsImmediate() || !active.U1() ||
				    handle == nullptr || handle->GetOpcode() != ValueOpcode::GetAddressResource ||
				    handle->NumArgs() != 2)
					return std::nullopt;
				const auto low = Eval32(handle->Arg(0)), high = Eval32(handle->Arg(1)), offset = Eval32(inst.Arg(1));
				if (!low || !high || !offset) return std::nullopt;
				return Emit({.opcode    = Opcode::LoadAddressU32,
				             .a         = *low,
				             .b         = *high,
				             .c         = *offset,
				             .immediate = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(memory.offset)) & ~3u)});
			}
			case ValueOpcode::ReadConstBuffer: {
				if (inst.NumArgs() != 2 || inst.Flags<MemoryFlags>().index >= m_program.memory_info.size())
					return std::nullopt;
				const auto& memory = m_program.memory_info[inst.Flags<MemoryFlags>().index];
				const auto* handle = inst.Arg(0).Resolve().TryInstruction();
				const auto  offset = inst.Arg(1).Resolve();
				if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetBufferResource ||
				    handle->NumArgs() != 4 || static_cast<int32_t>(memory.offset) < 0 ||
				    offset.GetType() != Type::U32)
					return std::nullopt;
				auto    bytes = uint64_t {memory.offset & ~3u};
				Operand dyn_offset {};
				if (offset.IsImmediate()) {
					const auto imm_bytes = bytes + (offset.U32() & ~3u);
					if (imm_bytes <= INT32_MAX) {
						bytes = imm_bytes;
					} else {
						dyn_offset = Operand {Kind::Immediate, offset.U32()};
					}
				} else {
					const auto evaluated = Eval32(offset);
					if (!evaluated) return std::nullopt;
					dyn_offset = *evaluated;
				}
				if (bytes > INT32_MAX) return std::nullopt;
				const auto low = Eval32(handle->Arg(0)), high = Eval32(handle->Arg(1)),
				           records = Eval32(handle->Arg(2));
				if (!low || !high || !records) return std::nullopt;
				return Emit({.opcode    = Opcode::ReadConstBuffer,
				             .a         = *low,
				             .b         = *high,
				             .c         = *records,
				             .d         = dyn_offset,
				             .immediate = static_cast<int32_t>(bytes),
				             .bounded   = true});
			}
			case ValueOpcode::CompositeExtractU64: {
				const auto index = inst.Arg(1).Resolve();
				if (!index.IsImmediate() || index.GetType() != Type::U32 || index.U32() >= 2) return std::nullopt;
				const auto pair = Eval64(inst.Arg(0));
				if (!pair) return std::nullopt;
				return index.U32() == 0 ? pair->first : pair->second;
			}
			case ValueOpcode::BitwiseNot32: return EmitUnary(Opcode::BitwiseNot32, inst.Arg(0));
			case ValueOpcode::IAdd32: return EmitBinary(Opcode::IAdd32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ISub32: return EmitBinary(Opcode::ISub32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::BitwiseAnd32: return EmitBinary(Opcode::BitwiseAnd32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::BitwiseOr32: return EmitBinary(Opcode::BitwiseOr32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::BitwiseXor32: return EmitBinary(Opcode::BitwiseXor32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ShiftLeftLogical32:
				return EmitBinary(Opcode::ShiftLeftLogical32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ShiftRightLogical32:
				return EmitBinary(Opcode::ShiftRightLogical32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ShiftRightArithmetic32:
				return EmitBinary(Opcode::ShiftRightArithmetic32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::UMin32: return EmitBinary(Opcode::UMin32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::UMax32: return EmitBinary(Opcode::UMax32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::IEqual32: return EmitBinary(Opcode::IEqual32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::INotEqual32: return EmitBinary(Opcode::INotEqual32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ULessThan32: return EmitBinary(Opcode::ULessThan32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::SLessThan32: return EmitBinary(Opcode::SLessThan32, inst.Arg(0), inst.Arg(1));
			case ValueOpcode::BitFieldUExtract:
				return EmitTernary(Opcode::BitFieldUExtract, inst.Arg(0), inst.Arg(1), inst.Arg(2));
			case ValueOpcode::SelectU1:
			case ValueOpcode::SelectU32:
				return EmitTernary(Opcode::SelectU32, inst.Arg(0), inst.Arg(1), inst.Arg(2));
			case ValueOpcode::BitFieldInsert:
				return EmitQuaternary(Opcode::BitFieldInsert, inst.Arg(0), inst.Arg(1), inst.Arg(2), inst.Arg(3));
			default: return std::nullopt;
		}
	}

	std::optional<Pair64> EvalInst64(const Inst& inst) {
		switch (inst.GetOpcode()) {
			case ValueOpcode::GetShaderBase:
				return Pair64 {Operand {Kind::ShaderBaseLow, 0}, Operand {Kind::ShaderBaseHigh, 0}};
			case ValueOpcode::CompositeConstructU64: {
				const auto lo = Eval32(inst.Arg(0)), hi = Eval32(inst.Arg(1));
				if (!lo || !hi) return std::nullopt;
				return Pair64 {*lo, *hi};
			}
			case ValueOpcode::BitwiseAnd64: {
				const auto a = Eval64(inst.Arg(0)), b = Eval64(inst.Arg(1));
				if (!a || !b) return std::nullopt;
				return Pair64 {Emit({.opcode = Opcode::BitwiseAnd32, .a = a->first, .b = b->first}),
				               Emit({.opcode = Opcode::BitwiseAnd32, .a = a->second, .b = b->second})};
			}
			case ValueOpcode::IAdd64: {
				const auto a = Eval64(inst.Arg(0)), b = Eval64(inst.Arg(1));
				if (!a || !b) return std::nullopt;
				const auto lo     = Emit({.opcode = Opcode::IAdd32, .a = a->first, .b = b->first});
				const auto carry  = Emit({.opcode = Opcode::ULessThan32, .a = lo, .b = a->first});
				const auto hi_sum = Emit({.opcode = Opcode::IAdd32, .a = a->second, .b = b->second});
				const auto hi     = Emit({.opcode = Opcode::IAdd32, .a = hi_sum, .b = carry});
				return Pair64 {lo, hi};
			}
			case ValueOpcode::ShiftRightLogical64: {
				const auto a = Eval64(inst.Arg(0));
				const auto s = Eval32(inst.Arg(1));
				if (!a || !s) return std::nullopt;
				return Pair64 {Emit({.opcode = Opcode::ShiftRightLogical64Lo, .a = a->first, .b = a->second, .c = *s}),
				               Emit({.opcode = Opcode::ShiftRightLogical64Hi, .a = a->second, .b = *s})};
			}
			default: return std::nullopt;
		}
	}

	const Program&                                  m_program;
	TablePlan&                                      m_plan;
	std::unordered_map<const Inst*, Operand>        m_memo32;
	std::unordered_map<const Inst*, Pair64>         m_memo64;
	std::vector<const Inst*>                        m_active;
};

}

bool EnterTableMode(Program& program, std::string& reason) {
	const auto refuse = [&](const char* why) {
		reason = why;
		return false;
	};
	if (!program.srt_plan_complete || !program.resource_tracking_complete) return refuse("no complete SRT plan");
	if (program.info.uses_gds) return refuse("GDS");
	TablePlan plan;
	plan.global_memory = program.info.uses_dma;
	for (size_t slot = 0; slot < program.srt_reads.size(); ++slot) {
		if (program.srt_reads[slot].flat_offset != slot) return refuse("an SRT slot out of order");
		const auto* load = program.srt_reads[slot].value.Resolve().TryInstruction();
		if (load != nullptr && load->GetOpcode() == ValueOpcode::ReadConstBuffer && load->NumArgs() == 2 &&
		    load->Flags<MemoryFlags>().index < program.memory_info.size()) {
			const auto& memory = program.memory_info[load->Flags<MemoryFlags>().index];
			const auto* handle = load->Arg(0).Resolve().TryInstruction();
			const auto  offset = load->Arg(1).Resolve();
			if (handle == nullptr || handle->GetOpcode() != ValueOpcode::GetBufferResource || handle->NumArgs() != 4 ||
			    static_cast<int32_t>(memory.offset) < 0 || offset.GetType() != Type::U32)
				return refuse("an SRT slot that is no scalar buffer load");
			const auto low = TableOperand(handle->Arg(0), slot), high = TableOperand(handle->Arg(1), slot),
			           records = TableOperand(handle->Arg(2), slot);
			auto               bytes = uint64_t {memory.offset & ~3u};
			TablePlan::Operand dyn_offset {};
			if (offset.IsImmediate()) {
				const auto imm_bytes = bytes + (offset.U32() & ~3u);
				if (imm_bytes <= INT32_MAX) {
					bytes = imm_bytes;
				} else {
					dyn_offset = TablePlan::Operand {TablePlan::Operand::Kind::Immediate, offset.U32()};
				}
			} else {
				const auto evaluated = TableOperand(offset, slot);
				if (!evaluated) return refuse("an SRT slot address table mode cannot evaluate");
				dyn_offset = *evaluated;
			}
			if (!low || !high || !records || bytes > INT32_MAX)
				return refuse("an SRT slot address table mode cannot evaluate");
			plan.slots.push_back({*low, *high, dyn_offset, static_cast<int32_t>(bytes), *records, true});
			continue;
		}
		if (load == nullptr || load->GetOpcode() != ValueOpcode::LoadAddressU32 || load->NumArgs() != 4 ||
		    load->Flags<MemoryFlags>().index >= program.memory_info.size())
			return refuse("an SRT slot that is no address load");
		const auto& memory = program.memory_info[load->Flags<MemoryFlags>().index];
		const auto  active = load->Arg(3).Resolve();
		const auto* handle = load->Arg(0).Resolve().TryInstruction();
		if (memory.kind != ResourceKind::ScalarAddress || memory.address_is_full || !active.IsImmediate() ||
		    !active.U1() || handle == nullptr || handle->GetOpcode() != ValueOpcode::GetAddressResource ||
		    handle->NumArgs() != 2)
			return refuse("an SRT slot that is no scalar address load");
		const auto low = TableOperand(handle->Arg(0), slot), high = TableOperand(handle->Arg(1), slot);
		const auto offset = TableOperand(load->Arg(1), slot);
		if (!low || !high || !offset) return refuse("an SRT slot address table mode cannot evaluate");
		plan.slots.push_back({*low, *high, *offset,
		                      static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(memory.offset)) & ~3u)});
	}
	EvalBuilder eval_builder(program, plan);
	const auto  words_of = [&](uint32_t source_index, uint32_t count, auto& words) {
		if (source_index >= program.descriptor_sources.size()) return false;
		const auto& source = program.descriptor_sources[source_index];
		if (source.dword_count != count || source.indirect_descriptor) return false;
		for (uint32_t i = 0; i < count; ++i) {
			const auto word = eval_builder.Eval32(source.dwords[i]);
			if (!word) return false;
			words[i] = *word;
		}
		return true;
	};
	for (const auto& buffer: program.info.buffers) {
		if (buffer.indirect_root != BufferResource::NoIndirectBuffer ||
		    buffer.indirect_write_table ||
		    (buffer.packed_stride & (RuntimeBufferAddressing | (1u << 14u) | (1u << 20u))) != 0)
			return refuse("an aliased, indirect, swizzled or ADD_TID buffer");
		if (!words_of(buffer.source, 4, plan.buffers.emplace_back()))
			return refuse("a buffer descriptor table mode cannot evaluate");
	}
	for (size_t i = 0; i < program.info.images.size(); ++i) {
		const auto& image = program.info.images[i];
		if (image.heap) {
			if (image.mip_mode != ImageMipMode::None || image.indirect_root == ImageResource::NoIndirectImage ||
			    image.indirect_search_iterations != 0 || image.table_capacity != 0)
				return refuse("an indirect image or one of dynamic mip levels");
			if (image.atomic || image.written || image.resource_class != ImageResourceClass::Sampled)
				return refuse("an image the shader writes");
			plan.images.emplace_back();
			if (image.indirect_root != i) continue;
			if (image.indirect_resources.size() < 2 || image.source >= program.descriptor_sources.size() ||
			    !program.descriptor_sources[image.source].indirect_descriptor.has_value())
				return refuse("an indirect image or one of dynamic mip levels");
			const auto& indirect = *program.descriptor_sources[image.source].indirect_descriptor;
			if (indirect.pointer_table.has_value() || !indirect.sources.empty() || !indirect.key_count.IsEmpty() ||
			    indirect.workgroup_axis != UINT32_MAX || indirect.table_source >= program.descriptor_sources.size())
				return refuse("an indirect image or one of dynamic mip levels");
			const auto& table_source = program.descriptor_sources[indirect.table_source];
			if (table_source.indirect_descriptor.has_value())
				return refuse("an indirect image or one of dynamic mip levels");
			if (indirect.table_array) {
				if (table_source.dword_count != 4u || (indirect.table_offset & 31u) != 0u)
					return refuse("an indirect image or one of dynamic mip levels");
			} else if ((indirect.selector && !indirect.table_scalar) ||
			           (table_source.dword_count != 4u &&
			            !(indirect.table_scalar && table_source.dword_count == 2u && indirect.table_maximum.has_value()))) {
				return refuse("an indirect image or one of dynamic mip levels");
			}
			TablePlan::HeapImage heap;
			heap.image_index        = static_cast<uint32_t>(i);
			heap.table_word_count   = table_source.dword_count;
			heap.table_offset       = indirect.table_offset;
			heap.table_immediate    = indirect.table_immediate;
			heap.table_stride       = indirect.table_stride;
			heap.table_record_bytes = indirect.table_record_bytes;
			heap.table_mask         = indirect.table_mask;
			heap.table_maximum      = indirect.table_maximum.value_or(UINT32_MAX);
			heap.has_table_maximum  = indirect.table_maximum.has_value();
			heap.table_scalar       = indirect.table_scalar;
			heap.table_array        = indirect.table_array;
			heap.byte_keys          = !indirect.table_array;
			if (!words_of(indirect.table_source, heap.table_word_count, heap.table_words))
				return refuse("an image descriptor table mode cannot evaluate");
			plan.heap_images.push_back(heap);
			continue;
		}
		if (image.mip_mode != ImageMipMode::None || image.indirect_root != ImageResource::NoIndirectImage ||
		    image.indirect_search_iterations != 0 || image.table_capacity != 0)
			return refuse("an indirect image or one of dynamic mip levels");
		if (image.atomic || ((image.written || image.resource_class == ImageResourceClass::Storage) &&
		                     program.stage != ShaderType::Pixel && program.stage != ShaderType::Compute))
			return refuse("an image the shader writes");
		auto& descriptor = plan.images.emplace_back();
		descriptor.count = image.source < program.descriptor_sources.size()
		                       ? program.descriptor_sources[image.source].dword_count
		                       : 0;
		if (descriptor.count != 4 && descriptor.count != 8) return refuse("an image descriptor of another size");
		if (!words_of(image.source, descriptor.count, descriptor.words))
			return refuse("an image descriptor table mode cannot evaluate");
	}
	for (const auto& sampler: program.info.samplers) {
		if (sampler.indirect_root != SamplerResource::NoIndirectSampler) return refuse("an indirect sampler");
		auto& descriptor = plan.samplers.emplace_back();
		descriptor.count = 4;
		if (!words_of(sampler.source, 4, descriptor.words))
			return refuse("a sampler descriptor table mode cannot evaluate");
	}
	using Kind = TablePlan::Operand::Kind;
	plan.gpu.assign(plan.slots.size(), 0);
	plan.cpu.assign(plan.slots.size(), 0);
	const auto mark = [](std::vector<uint8_t>& set, const TablePlan::Operand& operand) {
		if (operand.kind == Kind::Slot) set[operand.value] = 1;
	};
	const auto planning = [&](const Inst& inst) {
		const auto index = inst.Flags<MemoryFlags>().index;
		return (inst.GetOpcode() == ValueOpcode::LoadAddressU32 || inst.GetOpcode() == ValueOpcode::ReadConstBuffer) &&
		       index < program.memory_info.size() && program.memory_info[index].planning_only;
	};
	const auto planning_handle = [&](const Inst& handle) {
		return (handle.GetOpcode() == ValueOpcode::GetAddressResource ||
		        handle.GetOpcode() == ValueOpcode::GetBufferResource) &&
		       std::ranges::all_of(handle.Uses(), [&](const Use& use) { return planning(*use.user); });
	};
	for (const auto& words: plan.buffers)
		for (const auto& word: words) mark(plan.cpu, word);
	for (const auto* descriptors: {&plan.images, &plan.samplers})
		for (const auto& descriptor: *descriptors)
			for (uint32_t i = 0; i < descriptor.count; ++i) mark(plan.cpu, descriptor.words[i]);
	for (const auto& op: plan.eval_ops)
		for (const auto* operand: {&op.a, &op.b, &op.c, &op.d}) mark(plan.cpu, *operand);
	for (const auto& heap: plan.heap_images)
		for (uint32_t w = 0; w < heap.table_word_count; ++w) mark(plan.cpu, heap.table_words[w]);
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadConst) continue;
			const auto slot_value = inst.Arg(1).Resolve();
			if (!slot_value.IsImmediate() || slot_value.U32() >= plan.gpu.size())
				return refuse("a flattened SRT read table mode cannot serve");
			for (const auto& use: inst.Uses())
				if (!planning_handle(*use.user)) plan.gpu[slot_value.U32()] = 1;
		}
	}
	for (size_t slot = 0; slot < plan.slots.size(); ++slot) plan.cpu[slot] |= plan.gpu[slot];
	for (size_t slot = plan.slots.size(); slot-- > 0;) {
		if (plan.cpu[slot] == 0) continue;
		const auto& read = plan.slots[slot];
		for (const auto* operand: {&read.low, &read.high, &read.offset, &read.records}) mark(plan.cpu, *operand);
	}
	for (size_t i = 0; i < program.info.buffers.size() && i < 32; ++i) {
		const auto& buffer = program.info.buffers[i];
		if (buffer.formatted && !buffer.written && !buffer.atomic) plan.runtime_formats |= 1u << i;
	}
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (BufferComponentCount(inst.GetOpcode()) == 0 || inst.GetOpcode() == ValueOpcode::ReadConstBuffer) continue;
			const auto index = inst.Flags<MemoryFlags>().index;
			if (index >= program.memory_info.size()) continue;
			const auto& memory = program.memory_info[index];
			if (memory.kind != ResourceKind::Buffer || memory.resource >= 32) continue;
			if (BufferAccessOf(inst.GetOpcode()) != BufferAccess::Read || memory.typed || memory.data_bits != 32u ||
			    memory.IsCoherentBufferPairLoad(inst.GetOpcode()))
				plan.runtime_formats &= ~(1u << memory.resource);
		}
	}
	program.table_plan = std::move(plan);
	program.table_mode = true;
	return true;
}

}
