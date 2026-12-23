#pragma once

#include "common/assert.h"
#include "graphics/shader/recompiler/ir/Reg.h"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;
class Block;
class Inst;

class Value {
public:
	Value() = default;
	explicit Value(Inst* value);
	explicit Value(const Inst* value) = delete;
	explicit Value(ScalarReg value);
	explicit Value(VectorReg value);
	explicit Value(bool value);
	explicit Value(uint8_t value);
	explicit Value(uint16_t value);
	explicit Value(uint32_t value);
	explicit Value(uint64_t value);

	static Value F16(uint16_t bits);
	static Value F32(float value);

	[[nodiscard]] bool IsEmpty() const { return type == Type::Void; }
	[[nodiscard]] bool IsImmediate() const { return type != Type::Opaque; }
	[[nodiscard]] bool IsIdentity() const;
	[[nodiscard]] bool IsPhi() const;
	[[nodiscard]] Type GetType() const;

	[[nodiscard]] Inst*     Instruction() const;
	[[nodiscard]] Inst*     TryInstruction() const { return type == Type::Opaque ? inst : nullptr; }
	[[nodiscard]] Inst*     ResolveInstruction() const;
	[[nodiscard]] Value     Resolve() const;
	[[nodiscard]] ScalarReg ScalarRegister() const;
	[[nodiscard]] VectorReg VectorRegister() const;
	[[nodiscard]] bool      U1() const;
	[[nodiscard]] uint8_t   U8() const;
	[[nodiscard]] uint16_t  U16() const;
	[[nodiscard]] uint32_t  U32() const;
	[[nodiscard]] uint64_t  U64() const;
	[[nodiscard]] uint16_t  F16Bits() const;
	[[nodiscard]] float     F32Value() const;

	bool operator==(const Value& other) const;

private:
	Type type = Type::Void;
	union {
		Inst*     inst;
		ScalarReg scalar_reg;
		VectorReg vector_reg;
		bool      imm_u1;
		uint8_t   imm_u8;
		uint16_t  imm_u16;
		uint32_t  imm_u32;
		uint64_t  imm_u64;
	};

	explicit Value(Type type, uint64_t bits);
};
static_assert(std::is_trivially_copyable_v<Value>);

template <Type type_>
class TypedValue: public Value {
public:
	TypedValue() = default;

	explicit TypedValue(Value value): Value(value) {
		EXIT_IF(!AreTypesCompatible(value.GetType(), type_));
	}
};

using U1  = TypedValue<Type::U1>;
using U16 = TypedValue<Type::U16>;
using U32 = TypedValue<Type::U32>;
using U64 = TypedValue<Type::U64>;
using F16 = TypedValue<Type::F16>;
using F32 = TypedValue<Type::F32>;

struct Use {
	Inst*  user    = nullptr;
	size_t operand = 0;

	bool operator==(const Use&) const = default;
};
static_assert(std::is_trivially_copyable_v<Use>);

namespace Detail {
Use* AllocateUseBuffer(uint32_t cap);
void DeallocateUseBuffer(Use* ptr, uint32_t cap) noexcept;
}

class SmallUseList {
public:
	SmallUseList() noexcept = default;
	~SmallUseList() {
		if (on_heap) {
			Detail::DeallocateUseBuffer(storage.heap.ptr, storage.heap.capacity);
		}
	}

	SmallUseList(const SmallUseList& other) {
		if (other.count == 0u) {
			return;
		}
		if (other.count == 1u) {
			storage.inline_use = *other.data();
			count              = 1u;
			return;
		}
		Allocate(other.count);
		std::memcpy(storage.heap.ptr, other.data(), static_cast<size_t>(other.count) * sizeof(Use));
		count = other.count;
	}

	SmallUseList& operator=(const SmallUseList& other) {
		if (this == &other) {
			return *this;
		}
		if (other.count == 0u) {
			count = 0u;
			return *this;
		}
		if (!on_heap && other.count == 1u) {
			storage.inline_use = *other.data();
			count              = 1u;
			return *this;
		}
		if (on_heap) {
			if (storage.heap.capacity >= other.count) {
				std::memcpy(storage.heap.ptr, other.data(), static_cast<size_t>(other.count) * sizeof(Use));
				count = other.count;
				return *this;
			}
			Detail::DeallocateUseBuffer(storage.heap.ptr, storage.heap.capacity);
			on_heap = false;
			count   = 0u;
		}
		Allocate(other.count);
		std::memcpy(storage.heap.ptr, other.data(), static_cast<size_t>(other.count) * sizeof(Use));
		count = other.count;
		return *this;
	}

	SmallUseList(SmallUseList&& other) noexcept {
		if (other.on_heap) {
			storage.heap  = other.storage.heap;
			count         = other.count;
			on_heap       = true;
			other.on_heap = false;
			other.count   = 0u;
		} else if (other.count != 0u) {
			storage.inline_use = other.storage.inline_use;
			count              = other.count;
			other.count        = 0u;
		}
	}

	SmallUseList& operator=(SmallUseList&& other) noexcept {
		if (this == &other) {
			return *this;
		}
		if (on_heap) {
			Detail::DeallocateUseBuffer(storage.heap.ptr, storage.heap.capacity);
			on_heap = false;
		}
		count = 0u;
		if (other.on_heap) {
			storage.heap  = other.storage.heap;
			count         = other.count;
			on_heap       = true;
			other.on_heap = false;
			other.count   = 0u;
		} else if (other.count != 0u) {
			storage.inline_use = other.storage.inline_use;
			count              = other.count;
			other.count        = 0u;
		}
		return *this;
	}

	[[nodiscard]] const Use* data() const noexcept { return on_heap ? storage.heap.ptr : &storage.inline_use; }
	[[nodiscard]] Use*       data() noexcept { return on_heap ? storage.heap.ptr : &storage.inline_use; }
	[[nodiscard]] const Use* begin() const noexcept { return data(); }
	[[nodiscard]] Use*       begin() noexcept { return data(); }
	[[nodiscard]] const Use* end() const noexcept { return data() + count; }
	[[nodiscard]] Use*       end() noexcept { return data() + count; }
	[[nodiscard]] bool       empty() const noexcept { return count == 0u; }
	[[nodiscard]] size_t     size() const noexcept { return count; }
	[[nodiscard]] const Use& front() const noexcept { return data()[0]; }
	[[nodiscard]] Use&       front() noexcept { return data()[0]; }
	[[nodiscard]] const Use& back() const noexcept { return data()[count - 1u]; }
	[[nodiscard]] Use&       back() noexcept { return data()[count - 1u]; }
	[[nodiscard]] const Use& operator[](size_t index) const noexcept { return data()[index]; }
	[[nodiscard]] Use&       operator[](size_t index) noexcept { return data()[index]; }

	void push_back(const Use& value) {
		if (!on_heap) {
			if (count == 0u) {
				storage.inline_use = value;
				count              = 1u;
				return;
			}
			const Use first = storage.inline_use;
			Allocate(4u);
			storage.heap.ptr[0] = first;
			storage.heap.ptr[1] = value;
			count               = 2u;
			return;
		}
		if (count == storage.heap.capacity) {
			Grow(count + 1u);
		}
		storage.heap.ptr[count++] = value;
	}

	void append(const Use* items, size_t n) {
		if (n == 0u) {
			return;
		}
		const size_t needed = static_cast<size_t>(count) + n;
		if (!on_heap) {
			if (needed == 1u) {
				storage.inline_use = items[0];
				count              = 1u;
				return;
			}
			const Use first     = storage.inline_use;
			const uint32_t old_count = count;
			Allocate(static_cast<uint32_t>(std::max<size_t>(4u, needed)));
			if (old_count != 0u) {
				storage.heap.ptr[0] = first;
			}
			std::memcpy(storage.heap.ptr + old_count, items, n * sizeof(Use));
			count = static_cast<uint32_t>(needed);
			return;
		}
		if (needed > storage.heap.capacity) {
			Grow(static_cast<uint32_t>(needed));
		}
		std::memcpy(storage.heap.ptr + count, items, n * sizeof(Use));
		count = static_cast<uint32_t>(needed);
	}

	void pop_back() noexcept { --count; }
	void clear() noexcept { count = 0u; }

	template <typename Pred>
	void erase_if(Pred pred) {
		auto* first = begin();
		auto* last  = end();
		auto* kept  = std::remove_if(first, last, std::move(pred));
		count       = static_cast<uint32_t>(kept - first);
	}

private:
	void Allocate(uint32_t cap) {
		const uint32_t alloc_cap = cap <= 4u ? 4u : (cap <= 8u ? 8u : cap);
		storage.heap.ptr         = Detail::AllocateUseBuffer(alloc_cap);
		storage.heap.capacity    = alloc_cap;
		on_heap                  = true;
	}

	void Grow(uint32_t min_cap) {
		const uint32_t new_cap = std::max(min_cap, storage.heap.capacity * 2u);
		auto*          new_ptr = Detail::AllocateUseBuffer(new_cap);
		if (count != 0u) {
			std::memcpy(new_ptr, storage.heap.ptr, static_cast<size_t>(count) * sizeof(Use));
		}
		Detail::DeallocateUseBuffer(storage.heap.ptr, storage.heap.capacity);
		storage.heap.ptr      = new_ptr;
		storage.heap.capacity = new_cap;
	}

	union Storage {
		Use inline_use {};
		struct {
			Use*     ptr;
			uint32_t capacity;
		} heap;
	} storage {};
	uint32_t count   = 0u;
	bool     on_heap = false;
};
static_assert(sizeof(SmallUseList) == 24);

class Inst {
public:
	explicit Inst(ValueOpcode opcode, uint64_t flags = 0);
	Inst(ValueOpcode opcode, Block* owner, std::initializer_list<Value> args, uint64_t flags = 0);
	~Inst();

	Inst(const Inst&)            = delete;
	Inst& operator=(const Inst&) = delete;
	Inst(Inst&&)                 = delete;
	Inst& operator=(Inst&&)      = delete;

	[[nodiscard]] ValueOpcode             GetOpcode() const { return opcode; }
	[[nodiscard]] Type                    GetType() const;
	[[nodiscard]] bool                    MayHaveSideEffects() const;
	[[nodiscard]] bool                    HasUses() const { return !uses.empty(); }
	[[nodiscard]] size_t                  UseCount() const { return uses.size(); }
	[[nodiscard]] size_t                  NumArgs() const;
	[[nodiscard]] size_t                  NumPhiBlocks() const;
	[[nodiscard]] Value                   Arg(size_t index) const;
	[[nodiscard]] Block*                  PhiBlock(size_t index) const;
	[[nodiscard]] Block*                  Parent() const { return parent; }
	[[nodiscard]] const SmallUseList& Uses() const { return uses; }
	[[nodiscard]] uint32_t WalkOutput() const { return walk_output; }
	void SetWalkOutput(uint32_t index) const { walk_output = index; }
	[[nodiscard]] uint32_t Definition(uint32_t half) const { return definitions[half]; }
	void SetDefinition(uint32_t half, uint32_t definition) const {
		definitions[half] = definition;
	}
	void ResetDefinitions() const { definitions = {}; }

	void SetParent(Block* block);
	void SetArg(size_t index, Value value);
	void AddPhiOperand(Block* predecessor, Value value);
	void ReplaceUsesWith(Value replacement, bool preserve = true);
	void Invalidate();
	void DropArgs();

	template <typename T>
	requires(sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>)
	[[nodiscard]] T Flags() const {
		T result {};
		std::memcpy(&result, &flags, sizeof(result));
		return result;
	}

	template <typename T>
	requires(sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>)
	void SetFlags(T value) {
		flags = 0;
		std::memcpy(&flags, &value, sizeof(value));
	}

private:
	friend void RemoveIdentities(Program& program);
	friend void EliminateDeadCode(const std::vector<Block*>& blocks);

	template <typename Self>
	static auto& ArgSlot(Self& self, size_t index);
	void AddUse(Inst* used, size_t operand);
	void RemoveUse(Inst* used, size_t operand);
	void ClearArgs();

	static constexpr uint8_t InlineArity = 4;
	static constexpr uint8_t PhiArity = UINT8_MAX;

	ValueOpcode         opcode;
	uint8_t             num_args;
	bool                live = false;
	mutable uint32_t    walk_output = UINT32_MAX;
	mutable std::array<uint32_t, 2> definitions {};
	uint64_t            flags;
	Block*              parent = nullptr;
	union {
		std::array<Value, InlineArity> fixed_args {};
		std::vector<Value> large_args;
		std::vector<std::pair<Block*, Value>> phi_args;
	};
	SmallUseList    uses;
};

static_assert(sizeof(Inst) <= 120, "Inst operand and backend storage unintentionally increased");

inline bool Value::IsIdentity() const {
	return type == Type::Opaque && inst->GetOpcode() == ValueOpcode::Identity;
}

inline bool Value::IsPhi() const {
	return type == Type::Opaque && inst->GetOpcode() == ValueOpcode::Phi;
}

inline Inst* Value::ResolveInstruction() const {
	Value current = *this;
	while (current.IsIdentity()) {
		current = current.inst->Arg(0);
	}
	EXIT_IF(current.type != Type::Opaque);
	return current.inst;
}

inline Value Value::Resolve() const {
	Value current = *this;
	while (current.IsIdentity()) {
		current = current.inst->Arg(0);
	}
	return current;
}

inline bool Value::operator==(const Value& other) const {
	if (type != other.type) {
		return false;
	}
	switch (type) {
		case Type::Void: return true;
		case Type::Opaque: return inst == other.inst;
		case Type::ScalarReg: return scalar_reg == other.scalar_reg;
		case Type::VectorReg: return vector_reg == other.vector_reg;
		case Type::U1: return imm_u1 == other.imm_u1;
		case Type::U8: return imm_u8 == other.imm_u8;
		case Type::U16:
		case Type::F16: return imm_u16 == other.imm_u16;
		case Type::U32:
		case Type::F32: return imm_u32 == other.imm_u32;
		case Type::U64: return imm_u64 == other.imm_u64;
		default: return false;
	}
}

inline uint32_t Value::U32() const {
	EXIT_IF(type != Type::U32);
	return imm_u32;
}

inline size_t Inst::NumArgs() const {
	return num_args == PhiArity ? phi_args.size() : num_args;
}

template <typename Self>
auto& Inst::ArgSlot(Self& self, size_t index) {
	EXIT_IF(index >= self.NumArgs());
	if (self.num_args <= InlineArity) {
		return self.fixed_args[index];
	}
	return self.num_args == PhiArity ? self.phi_args[index].second : self.large_args[index];
}

inline Value Inst::Arg(size_t index) const {
	return ArgSlot(*this, index);
}

}
