#include "graphics/shader/recompiler/ir/Block.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>

#if defined(__SANITIZE_ADDRESS__)
#define KYTY_IR_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define KYTY_IR_HAS_ASAN 1
#endif
#endif

#if defined(KYTY_IR_HAS_ASAN)
#if defined(__has_include) && __has_include(<sanitizer/asan_interface.h>)
#include <sanitizer/asan_interface.h>
#define KYTY_IR_ASAN_POISON(ptr, sz) ASAN_POISON_MEMORY_REGION((ptr), (sz))
#define KYTY_IR_ASAN_UNPOISON(ptr, sz) ASAN_UNPOISON_MEMORY_REGION((ptr), (sz))
#else
extern "C" {
void __asan_poison_memory_region(void const volatile* addr, size_t size);
void __asan_unpoison_memory_region(void const volatile* addr, size_t size);
}
#define KYTY_IR_ASAN_POISON(ptr, sz) __asan_poison_memory_region((ptr), (sz))
#define KYTY_IR_ASAN_UNPOISON(ptr, sz) __asan_unpoison_memory_region((ptr), (sz))
#endif
#else
#define KYTY_IR_ASAN_POISON(ptr, sz) ((void)(ptr), (void)(sz))
#define KYTY_IR_ASAN_UNPOISON(ptr, sz) ((void)(ptr), (void)(sz))
#endif

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

constexpr size_t ChunkSize       = 65536;
constexpr size_t HeaderSize      = 64;
constexpr size_t MaxCachedChunks = 4;

struct alignas(64) InstSlabChunk {
	std::atomic<uint32_t> remaining {0};
	uint32_t              bump_index  = 0;
	uint32_t              capacity    = 0;
	uint32_t              slot_stride = 0;
	InstSlabChunk*        next_free   = nullptr;
};
static_assert(sizeof(InstSlabChunk) <= HeaderSize);

struct ThreadSlabState {
	InstSlabChunk* active     = nullptr;
	InstSlabChunk* free_list  = nullptr;
	size_t         free_count = 0;
	bool           alive      = true;
};

constinit thread_local ThreadSlabState g_slab {};

void FreeChunkRaw(InstSlabChunk* chunk) noexcept {
	KYTY_IR_ASAN_UNPOISON(reinterpret_cast<char*>(chunk) + HeaderSize, ChunkSize - HeaderSize);
	chunk->~InstSlabChunk();
	::operator delete(chunk, ChunkSize, std::align_val_t {ChunkSize});
}

void RecycleOrFreeChunk(InstSlabChunk* chunk) noexcept;

struct ThreadSlabCleanup {
	bool touched = false;

	~ThreadSlabCleanup() {
		if (!touched) {
			return;
		}
		g_slab.alive = false;
		if (auto* chunk = std::exchange(g_slab.active, nullptr); chunk != nullptr) {
			const uint32_t release = 1u + (chunk->capacity - chunk->bump_index);
			if (chunk->remaining.fetch_sub(release, std::memory_order_acq_rel) == release) {
				FreeChunkRaw(chunk);
			}
		}
		while (auto* chunk = g_slab.free_list) {
			g_slab.free_list = chunk->next_free;
			FreeChunkRaw(chunk);
		}
		g_slab.free_count = 0;
	}
};

thread_local ThreadSlabCleanup g_slab_cleanup {};

void RecycleOrFreeChunk(InstSlabChunk* chunk) noexcept {
	if (g_slab.alive && g_slab.free_count < MaxCachedChunks) {
		g_slab_cleanup.touched = true;
		chunk->next_free       = g_slab.free_list;
		g_slab.free_list       = chunk;
		++g_slab.free_count;
		return;
	}
	FreeChunkRaw(chunk);
}

void RetireActiveChunk() noexcept {
	auto* chunk = std::exchange(g_slab.active, nullptr);
	if (chunk == nullptr) {
		return;
	}
	const uint32_t release = 1u + (chunk->capacity - chunk->bump_index);
	if (chunk->remaining.fetch_sub(release, std::memory_order_acq_rel) == release) {
		RecycleOrFreeChunk(chunk);
	}
}

}

namespace Detail {

void* AllocateInstNode(size_t size, size_t align) {
	const size_t stride_align = std::max<size_t>(align, alignof(void*));
	const size_t stride       = ((size + stride_align - 1) / stride_align) * stride_align;
	if (!g_slab.alive) {
		void* raw   = ::operator new(ChunkSize, std::align_val_t {ChunkSize});
		auto* chunk = new (raw) InstSlabChunk {};
		chunk->slot_stride = static_cast<uint32_t>(stride);
		chunk->remaining.store(1u, std::memory_order_relaxed);
		return reinterpret_cast<char*>(chunk) + HeaderSize;
	}
	g_slab_cleanup.touched = true;
	auto* chunk            = g_slab.active;
	if (chunk == nullptr || chunk->bump_index == chunk->capacity || chunk->slot_stride != stride) {
		RetireActiveChunk();
		if (g_slab.free_list != nullptr) {
			chunk            = g_slab.free_list;
			g_slab.free_list = chunk->next_free;
			--g_slab.free_count;
		} else {
			void* raw = ::operator new(ChunkSize, std::align_val_t {ChunkSize});
			chunk     = new (raw) InstSlabChunk {};
		}
		const uint32_t cap = static_cast<uint32_t>((ChunkSize - HeaderSize) / stride);
		chunk->bump_index  = 0;
		chunk->capacity    = cap;
		chunk->slot_stride = static_cast<uint32_t>(stride);
		chunk->next_free   = nullptr;
		chunk->remaining.store(cap + 1u, std::memory_order_relaxed);
		KYTY_IR_ASAN_POISON(reinterpret_cast<char*>(chunk) + HeaderSize, ChunkSize - HeaderSize);
		g_slab.active = chunk;
	}
	const uint32_t idx  = chunk->bump_index++;
	void*          slot = reinterpret_cast<char*>(chunk) + HeaderSize + static_cast<size_t>(idx) * stride;
	KYTY_IR_ASAN_UNPOISON(slot, stride);
	return slot;
}

void DeallocateInstNode(void* ptr, size_t, size_t) noexcept {
	auto* chunk = reinterpret_cast<InstSlabChunk*>(reinterpret_cast<uintptr_t>(ptr) & ~(ChunkSize - 1));
	KYTY_IR_ASAN_POISON(ptr, chunk->slot_stride);
	if (chunk->remaining.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
		RecycleOrFreeChunk(chunk);
	}
}

}

Block::~Block() {
	for (auto& inst: instructions) {
		if (inst.NumArgs() != 0) {
			inst.Invalidate();
		}
	}
}

Inst& Block::AppendNewInst(ValueOpcode opcode, std::initializer_list<Value> args, uint64_t flags) {
	return *PrependNewInst(end(), opcode, args, flags);
}

Block::iterator Block::PrependNewInst(iterator insertion_point, ValueOpcode opcode,
                                      std::initializer_list<Value> args, uint64_t flags) {
	const auto expected = NumArgsOf(opcode);
	EXIT_IF(expected != std::numeric_limits<size_t>::max() && expected != args.size());
	const auto inst = instructions.emplace(insertion_point, opcode, flags);
	inst->SetParent(this);
	size_t index = 0;
	for (const auto arg: args) {
		inst->SetArg(index++, arg);
	}
	return inst;
}

void Block::AddBranch(Block* block) {
	EXIT_IF(block == nullptr || std::ranges::find(successors, block) != successors.end());
	EXIT_IF(std::ranges::find(block->predecessors, this) != block->predecessors.end());
	successors.push_back(block);
	block->predecessors.push_back(this);
}

Block::InstructionList& Block::Instructions() {
	return instructions;
}

const Block::InstructionList& Block::Instructions() const {
	return instructions;
}

std::span<Block* const> Block::ImmPredecessors() const {
	return predecessors;
}

std::span<Block* const> Block::ImmSuccessors() const {
	return successors;
}

void Block::SsaSeal() {
	ssa_sealed = true;
}

bool Block::IsSsaSealed() const {
	return ssa_sealed;
}

Block::iterator Block::begin() {
	return instructions.begin();
}

Block::const_iterator Block::begin() const {
	return instructions.begin();
}

Block::iterator Block::end() {
	return instructions.end();
}

Block::const_iterator Block::end() const {
	return instructions.end();
}

bool Block::empty() const {
	return instructions.empty();
}

}
