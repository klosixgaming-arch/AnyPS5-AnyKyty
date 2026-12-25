#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVBUILDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVBUILDER_H_

#include "common/common.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iterator>
#include <span>
#include <spirv/unified1/spirv.hpp>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

struct TypeAnnotation {
	spv::Op               opcode = spv::OpNop;
	std::vector<uint32_t> operands;
};

struct DeferredPhi {
	size_t word_offset    = 0;
};

class Builder {
public:
	explicit Builder(uint32_t version = 0x00010300u);
	~Builder() = default;
	KYTY_CLASS_DEFAULT_COPY(Builder);

	uint32_t AllocateId();
	void     RequireVersion(uint32_t version);
	void     RequireCapability(spv::Capability capability);
	void     RequireExtension(const char* name);
	[[nodiscard]] bool HasCapability(spv::Capability capability) const;
	uint32_t Import(const char* name);
	template <typename... Args>
	uint32_t Type(spv::Op opcode, const Args&... operands) {
		return DecoratedType(opcode, {}, operands...);
	}

	template <typename... Args>
	uint32_t DecoratedType(spv::Op opcode, std::initializer_list<TypeAnnotation> annotations,
	                       const Args&... operands) {
		const auto operand_count = static_cast<uint32_t>((0u + ... + OperandWordCount(operands)));
		m_key.clear();
		AppendOperands(m_key, opcode, operand_count, operands...);
		return DeclareType(opcode, annotations);
	}

	template <typename... Args>
	uint32_t Constant(spv::Op opcode, uint32_t type, const Args&... operands) {
		if constexpr (((std::is_same_v<std::decay_t<Args>, uint32_t> ||
		                std::is_same_v<std::decay_t<Args>, int32_t> || std::is_enum_v<Args>) &&
		               ...) &&
		              sizeof...(Args) <= 4) {
			const std::array<uint32_t, 2 + sizeof...(Args)> key {
			    static_cast<uint32_t>(opcode), type, static_cast<uint32_t>(operands)...};
			return DeclareConstant(opcode, key);
		} else {
			m_key.clear();
			AppendOperands(m_key, opcode, type, operands...);
			return DeclareConstant(opcode, m_key);
		}
	}
	uint32_t SpecConstant(uint32_t type, uint32_t spec_id, uint32_t default_value);

	uint32_t DefineGlobalVariable(uint32_t pointer_type, spv::StorageClass storage_class);
	void DefineGlobalVariable(uint32_t id, uint32_t pointer_type, spv::StorageClass storage_class);
	uint32_t DefineGlobalVariable(uint32_t pointer_type, spv::StorageClass storage_class, uint32_t initializer);

	void AddMemoryModel(spv::AddressingModel addressing_model, spv::MemoryModel memory_model);
	void AddEntryPoint(spv::ExecutionModel execution_model, uint32_t entry_point, const char* name,
	                   const std::vector<uint32_t>& interfaces);
	template <typename... Args>
	void AddExecutionMode(uint32_t entry_point, spv::ExecutionMode mode, const Args&... operands) {
		AppendInstruction(m_execution_modes, spv::OpExecutionMode, entry_point, mode, operands...);
	}

	uint32_t AddString(const char* text);
	void EnableNames() { m_emit_names = true; }
	void AddName(uint32_t target, const char* name);
	template <typename... Args>
	void AddAnnotation(spv::Op opcode, const Args&... operands) {
		AppendInstruction(m_annotations, opcode, operands...);
	}

	template <typename... Args>
	void AddFunction(spv::Op opcode, const Args&... operands) {
		if (opcode == spv::OpLabel || opcode == spv::OpFunction || opcode == spv::OpFunctionEnd) {
			++m_label_epoch;
		}
		AppendInstruction(m_functions, opcode, operands...);
	}

	void        AddFunction(std::span<const uint32_t> words);
	[[nodiscard]] uint64_t LabelEpoch() const { return m_label_epoch; }
	[[nodiscard]] bool     InPrologue() const { return m_prologue_depth != 0u; }
	void BeginFunctionPrologue() { m_prologues.emplace_back(m_functions.size(), std::vector<uint32_t>{}); }

	template <typename Fn>
	auto InFunctionPrologue(Fn emit) {
		const auto start = m_functions.size();
		++m_prologue_depth;
		auto result = emit();
		--m_prologue_depth;
		auto& words = m_prologues.back().second;
		words.insert(words.end(), m_functions.begin() + start, m_functions.end());
		m_functions.resize(start);
		return result;
	}

	DeferredPhi AddDeferredPhi(uint32_t type, uint32_t result, size_t incoming_count);
	void        PatchDeferredPhi(DeferredPhi phi, size_t incoming, uint32_t value, uint32_t parent);

	[[nodiscard]] std::vector<uint32_t> Build() const;

private:
	template <typename T>
	static constexpr bool IsScalarOperand =
	    std::is_integral_v<std::decay_t<T>> || std::is_enum_v<std::decay_t<T>>;

	static constexpr uint32_t EncodeScalarOperand(uint32_t value) {
		return value;
	}

	static constexpr uint32_t EncodeScalarOperand(int32_t value) {
		return static_cast<uint32_t>(value);
	}

	template <typename T>
	requires std::is_enum_v<T>
	static constexpr uint32_t EncodeScalarOperand(T value) {
		static_assert(sizeof(T) == sizeof(uint32_t));
		return static_cast<uint32_t>(value);
	}

	static void WriteOperand(uint32_t*& out, uint32_t value) {
		*out++ = value;
	}

	static void WriteOperand(uint32_t*& out, int32_t value) {
		*out++ = static_cast<uint32_t>(value);
	}

	template <typename T>
	requires std::is_enum_v<T>
	static void WriteOperand(uint32_t*& out, T value) {
		static_assert(sizeof(T) == sizeof(uint32_t));
		*out++ = static_cast<uint32_t>(value);
	}

	static void WriteOperand(uint32_t*& out, std::span<const uint32_t> values) {
		out = std::copy_n(values.data(), values.size(), out);
	}

	static void AppendOperand(std::vector<uint32_t>& words, uint32_t value) {
		words.push_back(value);
	}

	static void AppendOperand(std::vector<uint32_t>& words, int32_t value) {
		words.push_back(static_cast<uint32_t>(value));
	}

	template <typename T>
	requires std::is_enum_v<T>
	static void AppendOperand(std::vector<uint32_t>& words, T value) {
		static_assert(sizeof(T) == sizeof(uint32_t));
		words.push_back(static_cast<uint32_t>(value));
	}

	static void AppendOperand(std::vector<uint32_t>& words, std::span<const uint32_t> values) {
		words.insert(words.end(), values.begin(), values.end());
	}

	template <typename... Args>
	static void AppendOperands(std::vector<uint32_t>& words, const Args&... operands) {
		if constexpr ((IsScalarOperand<Args> && ...)) {
			const std::array<uint32_t, sizeof...(Args)> encoded {EncodeScalarOperand(operands)...};
			words.insert(words.end(), encoded.begin(), encoded.end());
		} else {
			const size_t add    = (0u + ... + OperandWordCount(operands));
			const size_t offset = words.size();
			words.resize(offset + add);
			auto* out = words.data() + offset;
			(WriteOperand(out, operands), ...);
		}
	}

	template <typename T>
	static size_t OperandWordCount(const T& operand) {
		if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
			return 1;
		} else {
			return std::size(operand);
		}
	}

	template <typename... Args>
	static void AppendInstruction(std::vector<uint32_t>& section, spv::Op opcode,
	                              const Args&... operands) {
		if constexpr ((IsScalarOperand<Args> && ...)) {
			constexpr uint32_t word_count = static_cast<uint32_t>(1u + sizeof...(Args));
			const std::array<uint32_t, word_count> encoded {
			    static_cast<uint32_t>(opcode) | (word_count << spv::WordCountShift),
			    EncodeScalarOperand(operands)...};
			section.insert(section.end(), encoded.begin(), encoded.end());
		} else {
			const size_t word_count = (1u + ... + OperandWordCount(operands));
			const size_t offset     = section.size();
			section.resize(offset + word_count);
			auto* out = section.data() + offset;
			*out++    = static_cast<uint32_t>(opcode) |
			         (static_cast<uint32_t>(word_count) << spv::WordCountShift);
			(WriteOperand(out, operands), ...);
		}
	}

	struct DeclSlot {
		uint32_t hash   = 0;
		uint32_t offset = 0;
		uint32_t length = 0;
		uint32_t id     = 0;
	};

	uint32_t        DeclareType(spv::Op opcode, std::initializer_list<TypeAnnotation> annotations);
	uint32_t        DeclareConstant(spv::Op opcode, std::span<const uint32_t> key);
	static void     AppendString(std::vector<uint32_t>& words, const char* text);
	static uint32_t HashDeclKey(std::span<const uint32_t> key);
	uint32_t        FindDeclaration(std::span<const uint32_t> key, uint32_t hash) const;
	void            InsertDeclaration(std::span<const uint32_t> key, uint32_t hash, uint32_t id);

	uint32_t                                  m_next_id = 1;
	uint32_t                                  m_version = 0;
	std::vector<uint32_t>                     m_capabilities;
	std::vector<uint32_t>                     m_extensions;
	std::vector<uint32_t>                     m_ext_inst_imports;
	std::vector<uint32_t>                     m_memory_model;
	std::vector<uint32_t>                     m_entry_points;
	std::vector<uint32_t>                     m_execution_modes;
	std::vector<uint32_t>                     m_debug;
	std::vector<uint32_t>                     m_annotations;
	std::vector<uint32_t>                     m_declarations;
	std::vector<uint32_t>                     m_functions;
	std::vector<std::pair<size_t, std::vector<uint32_t>>> m_prologues;
	std::array<uint64_t, 2>                   m_capability_mask {};
	std::vector<spv::Capability>              m_extra_capabilities;
	std::vector<std::string>                  m_required_extensions;
	std::vector<std::pair<std::string, uint32_t>> m_import_ids;
	std::vector<DeclSlot>                     m_decl_table;
	std::vector<uint32_t>                     m_decl_pool;
	size_t                                    m_decl_count = 0;
	std::vector<uint32_t>                     m_key;
	uint64_t                                  m_label_epoch             = 1;
	uint32_t                                  m_prologue_depth          = 0;
	size_t                                    m_unpatched_phi_incomings = 0;
	bool                                      m_emit_names              = false;
};

}

#endif
