#include "graphics/shader/recompiler/backend/spirv/SpirvBuilder.h"

#include "common/assert.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

static constexpr size_t InitialSpirvAnnotationReserve      = 256;
static constexpr size_t InitialSpirvDeclarationReserve     = 512;
static constexpr size_t InitialSpirvFunctionSectionReserve = 4096;

static void AppendInstructionWords(std::vector<uint32_t>& section, const uint32_t* words,
                                   size_t words_num) {
	if (words_num == 0) {
		return;
	}
	const uint32_t opcode     = words[0];
	const auto     word_count = static_cast<uint32_t>(words_num);
	section.push_back((word_count << spv::WordCountShift) | opcode);
	section.insert(section.end(), words + 1, words + words_num);
}

Builder::Builder(uint32_t version): m_version(version) {
	m_annotations.reserve(InitialSpirvAnnotationReserve);
	m_declarations.reserve(InitialSpirvDeclarationReserve);
	m_functions.reserve(InitialSpirvFunctionSectionReserve);
	m_decl_table.resize(256);
	m_decl_pool.reserve(1024);
	m_key.reserve(16);
}

uint32_t Builder::AllocateId() {
	return m_next_id++;
}

void Builder::RequireVersion(uint32_t version) {
	m_version = std::max(m_version, version);
}

void Builder::RequireCapability(spv::Capability capability) {
	const auto cap = static_cast<uint32_t>(capability);
	if (cap < 128u) {
		const uint64_t bit = uint64_t {1} << (cap & 63u);
		auto&          word = m_capability_mask[cap >> 6u];
		if ((word & bit) != 0) {
			return;
		}
		word |= bit;
	} else {
		if (std::find(m_extra_capabilities.begin(), m_extra_capabilities.end(), capability) !=
		    m_extra_capabilities.end()) {
			return;
		}
		m_extra_capabilities.push_back(capability);
	}
	AppendInstruction(m_capabilities, spv::OpCapability, capability);
}

bool Builder::HasCapability(spv::Capability capability) const {
	const auto cap = static_cast<uint32_t>(capability);
	if (cap < 128u) {
		return (m_capability_mask[cap >> 6u] & (uint64_t {1} << (cap & 63u))) != 0;
	}
	return std::find(m_extra_capabilities.begin(), m_extra_capabilities.end(), capability) !=
	       m_extra_capabilities.end();
}

void Builder::RequireExtension(const char* name) {
	const std::string_view sv(name != nullptr ? name : "");
	for (const auto& existing: m_required_extensions) {
		if (existing == sv) {
			return;
		}
	}
	m_required_extensions.emplace_back(sv);
	const auto offset = m_extensions.size();
	m_extensions.push_back(static_cast<uint32_t>(spv::OpExtension));
	AppendString(m_extensions, name);
	m_extensions[offset] |= static_cast<uint32_t>(m_extensions.size() - offset) << spv::WordCountShift;
}

uint32_t Builder::Import(const char* name) {
	const std::string_view sv(name != nullptr ? name : "");
	for (const auto& [existing, id]: m_import_ids) {
		if (existing == sv) {
			return id;
		}
	}
	const auto id = AllocateId();
	m_import_ids.emplace_back(sv, id);
	const auto offset = m_ext_inst_imports.size();
	m_ext_inst_imports.push_back(static_cast<uint32_t>(spv::OpExtInstImport));
	m_ext_inst_imports.push_back(id);
	AppendString(m_ext_inst_imports, name);
	m_ext_inst_imports[offset] |=
	    static_cast<uint32_t>(m_ext_inst_imports.size() - offset) << spv::WordCountShift;
	return id;
}

uint32_t Builder::HashDeclKey(std::span<const uint32_t> key) {
	uint32_t h = static_cast<uint32_t>(key.size()) * 0x9e3779b1u;
	for (uint32_t w: key) {
		w *= 0xcc9e2d51u;
		w = std::rotl(w, 15);
		w *= 0x1b873593u;
		h ^= w;
		h = std::rotl(h, 13);
		h = h * 5u + 0xe6546b64u;
	}
	h ^= h >> 16;
	h *= 0x85ebca6bu;
	h ^= h >> 13;
	h *= 0xc2b2ae35u;
	h ^= h >> 16;
	return h;
}

uint32_t Builder::FindDeclaration(std::span<const uint32_t> key, uint32_t hash) const {
	if (m_decl_table.empty()) {
		return 0;
	}
	const size_t mask = m_decl_table.size() - 1u;
	size_t       idx  = hash & mask;
	for (;;) {
		const auto& slot = m_decl_table[idx];
		if (slot.id == 0) {
			return 0;
		}
		if (slot.hash == hash && slot.length == key.size() &&
		    std::memcmp(m_decl_pool.data() + slot.offset, key.data(), key.size_bytes()) == 0) {
			return slot.id;
		}
		idx = (idx + 1u) & mask;
	}
}

void Builder::InsertDeclaration(std::span<const uint32_t> key, uint32_t hash, uint32_t id) {
	if (m_decl_table.empty()) {
		m_decl_table.resize(256);
	} else if ((m_decl_count + 1u) * 5u >= m_decl_table.size() * 3u) {
		std::vector<DeclSlot> grown(m_decl_table.size() * 2u);
		const size_t          grown_mask = grown.size() - 1u;
		for (const auto& slot: m_decl_table) {
			if (slot.id == 0) {
				continue;
			}
			size_t idx = slot.hash & grown_mask;
			while (grown[idx].id != 0) {
				idx = (idx + 1u) & grown_mask;
			}
			grown[idx] = slot;
		}
		m_decl_table = std::move(grown);
	}
	const auto   offset = static_cast<uint32_t>(m_decl_pool.size());
	m_decl_pool.insert(m_decl_pool.end(), key.begin(), key.end());
	const size_t mask = m_decl_table.size() - 1u;
	size_t       idx  = hash & mask;
	while (m_decl_table[idx].id != 0) {
		idx = (idx + 1u) & mask;
	}
	m_decl_table[idx] = {hash, offset, static_cast<uint32_t>(key.size()), id};
	m_decl_count++;
}

uint32_t Builder::DeclareType(spv::Op opcode, std::initializer_list<TypeAnnotation> annotations) {
	const auto operand_count = m_key[1];
	m_key.push_back(static_cast<uint32_t>(annotations.size()));
	for (const auto& annotation: annotations) {
		AppendOperand(m_key, annotation.opcode);
		m_key.push_back(static_cast<uint32_t>(annotation.operands.size()));
		m_key.insert(m_key.end(), annotation.operands.begin(), annotation.operands.end());
	}
	const auto hash = HashDeclKey(m_key);
	if (const auto existing = FindDeclaration(m_key, hash); existing != 0) {
		return existing;
	}
	const auto id = AllocateId();
	AppendInstruction(m_declarations, opcode, id,
	                  std::span<const uint32_t>(m_key).subspan(2, operand_count));
	InsertDeclaration(m_key, hash, id);
	for (const auto& annotation: annotations) {
		AppendInstruction(m_annotations, annotation.opcode, id, annotation.operands);
	}
	return id;
}

uint32_t Builder::DeclareConstant(spv::Op opcode, std::span<const uint32_t> key) {
	const auto hash = HashDeclKey(key);
	if (const auto existing = FindDeclaration(key, hash); existing != 0) {
		return existing;
	}
	const auto id = AllocateId();
	AppendInstruction(m_declarations, opcode, key[1], id, key.subspan(2));
	InsertDeclaration(key, hash, id);
	return id;
}

uint32_t Builder::SpecConstant(uint32_t type, uint32_t spec_id, uint32_t default_value) {
	m_key.clear();
	AppendOperands(m_key, spv::OpSpecConstant, type, spec_id, default_value);
	const auto hash = HashDeclKey(m_key);
	if (const auto existing = FindDeclaration(m_key, hash); existing != 0) {
		return existing;
	}
	const auto id = AllocateId();
	AppendInstruction(m_declarations, spv::OpSpecConstant, type, id, default_value);
	AppendInstruction(m_annotations, spv::OpDecorate, id, spv::DecorationSpecId, spec_id);
	InsertDeclaration(m_key, hash, id);
	return id;
}

uint32_t Builder::DefineGlobalVariable(uint32_t pointer_type, spv::StorageClass storage_class) {
	const auto id = AllocateId();
	DefineGlobalVariable(id, pointer_type, storage_class);
	return id;
}

void Builder::DefineGlobalVariable(uint32_t id, uint32_t pointer_type,
                                   spv::StorageClass storage_class) {
	AppendInstruction(m_declarations, spv::OpVariable, pointer_type, id, storage_class);
}

uint32_t Builder::DefineGlobalVariable(uint32_t pointer_type, spv::StorageClass storage_class, uint32_t initializer) {
	const auto id = AllocateId();
	AppendInstruction(m_declarations, spv::OpVariable, pointer_type, id, storage_class, initializer);
	return id;
}

void Builder::AppendString(std::vector<uint32_t>& words, const char* text) {
	const auto len        = text != nullptr ? std::strlen(text) : 0;
	const auto word_count = (len + 1u + 3u) / 4u;
	for (size_t i = 0; i < word_count; i++) {
		uint32_t word = 0;
		for (size_t byte = 0; byte < 4; byte++) {
			const auto index = i * 4u + byte;
			if (index < len) {
				word |= static_cast<uint32_t>(static_cast<unsigned char>(text[index]))
				        << (byte * 8u);
			}
		}
		words.push_back(word);
	}
}

void Builder::AddMemoryModel(spv::AddressingModel addressing_model, spv::MemoryModel memory_model) {
	AppendInstruction(m_memory_model, spv::OpMemoryModel, addressing_model, memory_model);
}

void Builder::AddEntryPoint(spv::ExecutionModel execution_model, uint32_t entry_point,
                            const char* name, const std::vector<uint32_t>& interfaces) {
	const auto begin = m_entry_points.size();
	m_entry_points.push_back(static_cast<uint32_t>(spv::OpEntryPoint));
	m_entry_points.push_back(static_cast<uint32_t>(execution_model));
	m_entry_points.push_back(entry_point);
	AppendString(m_entry_points, name);
	const auto iface_begin = m_entry_points.size();
	m_entry_points.insert(m_entry_points.end(), interfaces.begin(), interfaces.end());
	if (m_version >= 0x00010400u) {
		for (size_t offset = 0; offset < m_declarations.size();) {
			const auto count = m_declarations[offset] >> spv::WordCountShift;
			if ((m_declarations[offset] & spv::OpCodeMask) == spv::OpVariable) {
				const auto id = m_declarations[offset + 2u];
				if (std::find(m_entry_points.begin() + iface_begin, m_entry_points.end(), id) ==
				    m_entry_points.end()) {
					m_entry_points.push_back(id);
				}
			}
			offset += count;
		}
	}
	m_entry_points[begin] |= static_cast<uint32_t>(m_entry_points.size() - begin) << spv::WordCountShift;
}

uint32_t Builder::AddString(const char* text) {
	const auto id     = AllocateId();
	const auto offset = m_debug.size();
	m_debug.push_back(static_cast<uint32_t>(spv::OpString));
	m_debug.push_back(id);
	AppendString(m_debug, text);
	m_debug[offset] |= static_cast<uint32_t>(m_debug.size() - offset) << spv::WordCountShift;
	return id;
}

void Builder::AddName(uint32_t target, const char* name) {
	if (!m_emit_names) {
		return;
	}
	const auto offset = m_debug.size();
	m_debug.push_back(static_cast<uint32_t>(spv::OpName));
	m_debug.push_back(target);
	AppendString(m_debug, name);
	m_debug[offset] |= static_cast<uint32_t>(m_debug.size() - offset) << spv::WordCountShift;
}

void Builder::AddFunction(std::span<const uint32_t> words) {
	if (!words.empty()) {
		const auto opcode = static_cast<spv::Op>(words[0] & spv::OpCodeMask);
		if (opcode == spv::OpLabel || opcode == spv::OpFunction || opcode == spv::OpFunctionEnd) {
			++m_label_epoch;
		}
	}
	AppendInstructionWords(m_functions, words.data(), words.size());
}

DeferredPhi Builder::AddDeferredPhi(uint32_t type, uint32_t result, size_t incoming_count) {
	const DeferredPhi phi {m_functions.size()};
	const auto word_count = static_cast<uint32_t>(3u + incoming_count * 2u);
	m_functions.push_back((word_count << spv::WordCountShift) | spv::OpPhi);
	m_functions.push_back(type);
	m_functions.push_back(result);
	m_functions.resize(m_functions.size() + incoming_count * 2u);
	m_unpatched_phi_incomings += incoming_count;
	return phi;
}

void Builder::PatchDeferredPhi(DeferredPhi phi, size_t incoming, uint32_t value, uint32_t parent) {
	const auto incoming_count =
	    ((m_functions.at(phi.word_offset) >> spv::WordCountShift) - 3u) / 2u;
	EXIT_IF(incoming >= incoming_count || value == 0 || parent == 0);
	const auto value_word  = phi.word_offset + 3u + incoming * 2u;
	const auto parent_word = value_word + 1u;
	EXIT_IF(m_functions.at(value_word) != 0 || m_functions.at(parent_word) != 0);
	m_functions[value_word]  = value;
	m_functions[parent_word] = parent;
	m_unpatched_phi_incomings--;
}

std::vector<uint32_t> Builder::Build() const {
	EXIT_IF(m_unpatched_phi_incomings != 0);

	std::vector<uint32_t> module;
	size_t prologue_words = 0;
	for (const auto& prologue: m_prologues) prologue_words += prologue.second.size();
	module.reserve(5u + m_capabilities.size() + m_extensions.size() + m_ext_inst_imports.size() +
	               m_memory_model.size() + m_entry_points.size() + m_execution_modes.size() +
	               m_debug.size() + m_annotations.size() + m_declarations.size() +
	               m_functions.size() + prologue_words);

	module.push_back(spv::MagicNumber);
	module.push_back(m_version);
	module.push_back(0u);
	module.push_back(m_next_id);
	module.push_back(0u);

	module.insert(module.end(), m_capabilities.begin(), m_capabilities.end());
	module.insert(module.end(), m_extensions.begin(), m_extensions.end());
	module.insert(module.end(), m_ext_inst_imports.begin(), m_ext_inst_imports.end());
	module.insert(module.end(), m_memory_model.begin(), m_memory_model.end());
	module.insert(module.end(), m_entry_points.begin(), m_entry_points.end());
	module.insert(module.end(), m_execution_modes.begin(), m_execution_modes.end());
	module.insert(module.end(), m_debug.begin(), m_debug.end());
	module.insert(module.end(), m_annotations.begin(), m_annotations.end());
	module.insert(module.end(), m_declarations.begin(), m_declarations.end());
	auto begin = m_functions.begin();
	for (const auto& [offset, words]: m_prologues) {
		const auto end = m_functions.begin() + offset;
		module.insert(module.end(), begin, end);
		module.insert(module.end(), words.begin(), words.end());
		begin = end;
	}
	module.insert(module.end(), begin, m_functions.end());

	return module;
}

}
