#pragma once

#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/ir/Reg.h"
#include "graphics/shader/recompiler/ir/Value.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <list>
#include <new>
#include <span>
#include <type_traits>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace Detail {
[[nodiscard]] void* AllocateInstNode(size_t size, size_t align);
void                DeallocateInstNode(void* ptr, size_t size, size_t align) noexcept;
}

template <typename T>
struct InstNodeAllocator {
	using value_type = T;

	constexpr InstNodeAllocator() noexcept = default;
	template <typename U>
	constexpr InstNodeAllocator(const InstNodeAllocator<U>&) noexcept {}

	[[nodiscard]] T* allocate(size_t n) {
		if (n == 1 && sizeof(T) <= 16384 && alignof(T) <= alignof(std::max_align_t)) {
			return static_cast<T*>(Detail::AllocateInstNode(sizeof(T), alignof(T)));
		}
		return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t {alignof(T)}));
	}

	void deallocate(T* p, size_t n) noexcept {
		if (p == nullptr) {
			return;
		}
		if (n == 1 && sizeof(T) <= 16384 && alignof(T) <= alignof(std::max_align_t)) {
			Detail::DeallocateInstNode(p, sizeof(T), alignof(T));
			return;
		}
		::operator delete(p, std::align_val_t {alignof(T)});
	}

	template <typename U>
	constexpr bool operator==(const InstNodeAllocator<U>&) const noexcept {
		return true;
	}
};

static_assert(std::is_empty_v<InstNodeAllocator<Inst>>);

class Block {
public:
	using InstructionList = std::list<Inst, InstNodeAllocator<Inst>>;
	using iterator        = InstructionList::iterator;
	using const_iterator  = InstructionList::const_iterator;

	Block() = default;
	~Block();

	Block(const Block&)            = delete;
	Block& operator=(const Block&) = delete;
	Block(Block&&)                 = delete;
	Block& operator=(Block&&)      = delete;

	Inst&    AppendNewInst(ValueOpcode opcode, std::initializer_list<Value> args = {},
	                       uint64_t flags = 0);
	iterator PrependNewInst(iterator insertion_point, ValueOpcode opcode,
	                        std::initializer_list<Value> args = {}, uint64_t flags = 0);
	void     AddBranch(Block* block);

	[[nodiscard]] InstructionList&        Instructions();
	[[nodiscard]] const InstructionList&  Instructions() const;
	[[nodiscard]] std::span<Block* const> ImmPredecessors() const;
	[[nodiscard]] std::span<Block* const> ImmSuccessors() const;
	[[nodiscard]] uint32_t Definition() const { return definition; }
	void SetDefinition(uint32_t value) const { definition = value; }

	void               SsaSeal();
	[[nodiscard]] bool IsSsaSealed() const;

	iterator       begin();
	const_iterator begin() const;
	iterator       end();
	const_iterator end() const;
	bool           empty() const;

	struct SwitchCase {
		uint32_t value;
		Block*   target;
	};
	struct Terminator {
		CFG::TerminatorKind     kind           = CFG::TerminatorKind::Return;
		Block*                  true_block     = nullptr;
		Block*                  false_block    = nullptr;
		Block*                  merge_block    = nullptr;
		Block*                  continue_block = nullptr;
		std::vector<SwitchCase> cases;
		bool                    indexed     = false;
		bool                    loop_header = false;
	};
	uint32_t   id       = 0;
	uint32_t   start_pc = 0;
	uint32_t   end_pc   = 0;
	Terminator terminator;
	Value      condition;
	Value      indirect_target;

	std::array<Value, NumScalarRegs> ssa_sreg_values {};
	std::array<Value, NumScalarRegs> ssa_thread_bit_sreg_values {};
	std::array<Value, NumScalarRegs> ssa_sreg_mask_tags {};
	std::array<Value, NumVectorRegs> ssa_vreg_values {};
	std::array<Value, 8>             ssa_flag_values {};

private:
	InstructionList     instructions;
	std::vector<Block*> predecessors;
	std::vector<Block*> successors;
	bool                ssa_sealed = false;
	mutable uint32_t    definition = 0;
};

using BlockList = std::vector<Block*>;

}
