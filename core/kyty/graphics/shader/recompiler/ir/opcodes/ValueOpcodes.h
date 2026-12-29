#pragma once

#include "graphics/shader/recompiler/ir/Type.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace Libs::Graphics::ShaderRecompiler::IR {

enum class ValueOpcode : uint16_t {
#define VALUE_OPCODE(name, ...) name,
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
	Count,
};

enum class BufferAccess { None, Read, Write, Atomic };
enum class SharedAccess { None, Read, Write, ReadWrite, Atomic, Append, Consume };
enum class AddressAccess { None, Read, Write };
enum class ImageAccess { None, Read, Write, Atomic };
enum class ImageResourceClass { None, Sampled, Storage };

struct AddressOpcodeInfo {
	AddressAccess access    = AddressAccess::None;
	uint32_t      data_bits = 0;
};

struct ImageOpcodeInfo {
	ImageAccess        access         = ImageAccess::None;
	ImageResourceClass resource_class = ImageResourceClass::None;
	bool               needs_sampler  = false;
};

struct DppMoveFlags {
	uint32_t control   : 24 = 0;
	uint32_t row_mask  : 4  = 0xf;
	uint32_t bank_mask : 4  = 0xf;
	bool     fetch_inactive = false;
	bool     bound_control  = false;
	bool     dpp8           = false;
};
static_assert(sizeof(DppMoveFlags) <= sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<DppMoveFlags>);

struct PermlaneFlags {
	bool x16            = false;
	bool fetch_inactive = false;
	bool bound_control  = false;
};
static_assert(sizeof(PermlaneFlags) <= sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<PermlaneFlags>);

struct FPCompareFlags {
	bool flush_input_denorms = false;
};

struct MemoryFlags {
	uint32_t index = 0;
	uint32_t pc    = 0;
};
static_assert(sizeof(MemoryFlags) == sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<MemoryFlags>);

struct ExportFlags {
	uint32_t index = 0;
	uint32_t pc    = 0;
};
static_assert(sizeof(ExportFlags) == sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<ExportFlags>);

struct AttributeFlags {
	bool linear = false;
};
static_assert(sizeof(AttributeFlags) <= sizeof(uint64_t));
static_assert(std::is_trivially_copyable_v<AttributeFlags>);

[[nodiscard]] constexpr BufferAccess BufferAccessOf(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::ReadConstBuffer:
		case ValueOpcode::LoadBufferU8:
		case ValueOpcode::LoadBufferU16:
		case ValueOpcode::LoadBufferU32:
		case ValueOpcode::LoadBufferU32x2:
		case ValueOpcode::LoadBufferU32x3:
		case ValueOpcode::LoadBufferU32x4: return BufferAccess::Read;
		case ValueOpcode::StoreBufferU8:
		case ValueOpcode::StoreBufferU16:
		case ValueOpcode::StoreBufferU32:
		case ValueOpcode::StoreBufferU32x2:
		case ValueOpcode::StoreBufferU32x3:
		case ValueOpcode::StoreBufferU32x4: return BufferAccess::Write;
		case ValueOpcode::BufferAtomicSwap32:
		case ValueOpcode::BufferAtomicCmpSwap32:
		case ValueOpcode::BufferAtomicSwap64:
		case ValueOpcode::BufferAtomicIAdd32:
		case ValueOpcode::BufferAtomicIAdd64:
		case ValueOpcode::BufferAtomicISub32:
		case ValueOpcode::BufferAtomicSMin32:
		case ValueOpcode::BufferAtomicUMin32:
		case ValueOpcode::BufferAtomicUMin64:
		case ValueOpcode::BufferAtomicSMax32:
		case ValueOpcode::BufferAtomicUMax32:
		case ValueOpcode::BufferAtomicAnd32:
		case ValueOpcode::BufferAtomicAnd64:
		case ValueOpcode::BufferAtomicOr32:
		case ValueOpcode::BufferAtomicOr64:
		case ValueOpcode::BufferAtomicXor32:
		case ValueOpcode::BufferAtomicFMin32:
		case ValueOpcode::BufferAtomicFMax32: return BufferAccess::Atomic;
		default: return BufferAccess::None;
	}
}

[[nodiscard]] constexpr SharedAccess SharedAccessOf(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::BvhStack: return SharedAccess::ReadWrite;
		case ValueOpcode::LoadSharedU8:
		case ValueOpcode::LoadSharedU16:
		case ValueOpcode::LoadSharedU32:
		case ValueOpcode::LoadSharedU32x2:
		case ValueOpcode::LoadSharedU32x3:
		case ValueOpcode::LoadSharedU32x4: return SharedAccess::Read;
		case ValueOpcode::WriteSharedU8:
		case ValueOpcode::WriteSharedU16:
		case ValueOpcode::WriteSharedU32:
		case ValueOpcode::WriteSharedU32x2:
		case ValueOpcode::WriteSharedU32x3:
		case ValueOpcode::WriteSharedU32x4: return SharedAccess::Write;
		case ValueOpcode::SharedAtomicFMin32:
		case ValueOpcode::SharedAtomicFMax32:
		case ValueOpcode::SharedAtomicSwap32:
		case ValueOpcode::SharedAtomicIAdd32:
		case ValueOpcode::SharedAtomicIAdd64:
		case ValueOpcode::SharedAtomicISub32:
		case ValueOpcode::SharedAtomicInc32:
		case ValueOpcode::SharedAtomicDec32:
		case ValueOpcode::SharedAtomicSMin32:
		case ValueOpcode::SharedAtomicUMin32:
		case ValueOpcode::SharedAtomicSMax32:
		case ValueOpcode::SharedAtomicUMax32:
		case ValueOpcode::SharedAtomicUMax64:
		case ValueOpcode::SharedAtomicCmpSwap32:
		case ValueOpcode::SharedAtomicCmpSwap64:
		case ValueOpcode::SharedAtomicAnd32:
		case ValueOpcode::SharedAtomicOr32:
		case ValueOpcode::SharedAtomicOr64:
		case ValueOpcode::SharedAtomicXor32:
		case ValueOpcode::SharedAtomicMaskedOr32: return SharedAccess::Atomic;
		case ValueOpcode::DataAppend: return SharedAccess::Append;
		case ValueOpcode::DataConsume: return SharedAccess::Consume;
		default: return SharedAccess::None;
	}
}

[[nodiscard]] constexpr AddressOpcodeInfo AddressOpcodeInfoOf(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::LoadAddressU8: return {AddressAccess::Read, 8u};
		case ValueOpcode::LoadAddressU16: return {AddressAccess::Read, 16u};
		case ValueOpcode::LoadAddressU32: return {AddressAccess::Read, 32u};
		case ValueOpcode::StoreAddressU8: return {AddressAccess::Write, 8u};
		case ValueOpcode::StoreAddressU16: return {AddressAccess::Write, 16u};
		case ValueOpcode::StoreAddressU32: return {AddressAccess::Write, 32u};
		default: return {};
	}
}

[[nodiscard]] constexpr ImageOpcodeInfo ImageOpcodeInfoOf(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::ImageQueryDimensions:
		case ValueOpcode::ImageRead: return {ImageAccess::Read, ImageResourceClass::Sampled, false};
		case ValueOpcode::ImageQueryLod:
		case ValueOpcode::ImageSampleRaw:
		case ValueOpcode::ImageGatherRaw:
			return {ImageAccess::Read, ImageResourceClass::Sampled, true};
		case ValueOpcode::ImageWrite:
			return {ImageAccess::Write, ImageResourceClass::Storage, false};
		case ValueOpcode::ImageAtomicCompareSwap32:
		case ValueOpcode::ImageAtomicSwap32:
		case ValueOpcode::ImageAtomicSwap64:
		case ValueOpcode::ImageAtomicIAdd32:
		case ValueOpcode::ImageAtomicIAdd64:
		case ValueOpcode::ImageAtomicSMin32:
		case ValueOpcode::ImageAtomicUMin32:
		case ValueOpcode::ImageAtomicUMin64:
		case ValueOpcode::ImageAtomicSMax32:
		case ValueOpcode::ImageAtomicUMax32:
		case ValueOpcode::ImageAtomicUMax64:
		case ValueOpcode::ImageAtomicAnd32:
		case ValueOpcode::ImageAtomicAnd64:
		case ValueOpcode::ImageAtomicOr32:
		case ValueOpcode::ImageAtomicOr64:
		case ValueOpcode::ImageAtomicXor32:
		case ValueOpcode::ImageAtomicXor64:
		case ValueOpcode::ImageAtomicFMin32:
		case ValueOpcode::ImageAtomicFMax32:
			return {ImageAccess::Atomic, ImageResourceClass::Storage, false};
		default: return {};
	}
}

namespace Detail {

template <typename... Args>
consteval uint8_t CountOpcodeArgs(Args...) {
	return static_cast<uint8_t>(sizeof...(Args));
}

consteval bool ComputeHasSideEffects(ValueOpcode opcode) {
	const auto buffer_access = BufferAccessOf(opcode);
	if (buffer_access == BufferAccess::Write || buffer_access == BufferAccess::Atomic) {
		return true;
	}
	const auto shared_access = SharedAccessOf(opcode);
	if (shared_access == SharedAccess::Write || shared_access == SharedAccess::ReadWrite ||
	    shared_access == SharedAccess::Atomic ||
	    shared_access == SharedAccess::Append || shared_access == SharedAccess::Consume) {
		return true;
	}
	if (AddressOpcodeInfoOf(opcode).access == AddressAccess::Write) {
		return true;
	}
	const auto image_info = ImageOpcodeInfoOf(opcode);
	if (image_info.access == ImageAccess::Write || image_info.access == ImageAccess::Atomic) {
		return true;
	}
	switch (opcode) {
		case ValueOpcode::Reference:
		case ValueOpcode::ReferenceU32:
		case ValueOpcode::SetAttribute:
		case ValueOpcode::SetTessellationAttribute:
		case ValueOpcode::MeshAllocate:
		case ValueOpcode::StoreRelativeVgpr:
		case ValueOpcode::StoreCompletion:
		case ValueOpcode::DataCacheInvalidate:
		case ValueOpcode::RayQueryInitialize:
		case ValueOpcode::RayQueryProceed:
		case ValueOpcode::RayQueryConfirm:
		case ValueOpcode::Barrier:
		case ValueOpcode::RayQueryInit:
		case ValueOpcode::RayQueryNext:
		case ValueOpcode::RayQueryMatch:
		case ValueOpcode::RayQuerySelectedLeaf:
		case ValueOpcode::RayQueryResult:
		case ValueOpcode::RayQueryMark:
		case ValueOpcode::RayQueryAlpha:
		case ValueOpcode::RayQueryAlphaDistance:
		case ValueOpcode::LoopGuardMark: return true;
		default: return false;
	}
}

inline constexpr std::array<Type, static_cast<size_t>(ValueOpcode::Count)> ValueOpcodeTypeTable = []() consteval {
	using enum Type;
	return std::array<Type, static_cast<size_t>(ValueOpcode::Count)> {{
#define VALUE_OPCODE(name, type, ...) type,
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
	}};
}();

inline constexpr std::array<uint8_t, static_cast<size_t>(ValueOpcode::Count)> ValueOpcodeNumArgsTable =
    []() consteval {
	    using enum Type;
	    return std::array<uint8_t, static_cast<size_t>(ValueOpcode::Count)> {{
#define VALUE_OPCODE(name, type, ...) CountOpcodeArgs(__VA_ARGS__),
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
	    }};
    }();

inline constexpr std::array<uint8_t, static_cast<size_t>(ValueOpcode::Count)> ValueOpcodeSideEffectsTable =
    []() consteval {
	    std::array<uint8_t, static_cast<size_t>(ValueOpcode::Count)> table {};
	    for (size_t i = 0; i < table.size(); ++i) {
		    table[i] = ComputeHasSideEffects(static_cast<ValueOpcode>(i)) ? 1u : 0u;
	    }
	    return table;
    }();

}

[[nodiscard]] constexpr Type TypeOf(ValueOpcode opcode) {
	return Detail::ValueOpcodeTypeTable[static_cast<size_t>(opcode)];
}

[[nodiscard]] constexpr size_t NumArgsOf(ValueOpcode opcode) {
	return Detail::ValueOpcodeNumArgsTable[static_cast<size_t>(opcode)];
}

[[nodiscard]] constexpr bool HasSideEffects(ValueOpcode opcode) {
	return Detail::ValueOpcodeSideEffectsTable[static_cast<size_t>(opcode)] != 0;
}

[[nodiscard]] Type              ArgTypeOf(ValueOpcode opcode, size_t index);
[[nodiscard]] uint32_t          BufferComponentCount(ValueOpcode opcode);
[[nodiscard]] uint32_t          SharedComponentCount(ValueOpcode opcode);
[[nodiscard]] std::string_view  ValueOpcodeName(ValueOpcode opcode);

}
