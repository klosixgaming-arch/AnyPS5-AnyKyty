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

constexpr size_t ChunkSize       = 16000;
constexpr size_t HeaderSize      = 80;
constexpr size_t MaxCachedChunks = 8;

struct FreeNode {
	FreeNode* next;
};

enum class ChunkList : uint8_t { Detached, Partial, Full, Empty };

struct InstSlabChunk {
	uint64_t              owner_tid = 0;
	std::atomic<uint32_t> remaining {0};
	uint32_t              chunk_bytes      = 0;
	uint32_t              bump_index       = 0;
	uint32_t              capacity         = 0;
	uint32_t              slot_stride      = 0;
	uint32_t              payload_size     = 0;
	uint32_t              local_free_count = 0;
	ChunkList             list_state       = ChunkList::Detached;
	FreeNode*             local_free       = nullptr;
	InstSlabChunk*        prev             = nullptr;
	InstSlabChunk*        next             = nullptr;
};
static_assert(sizeof(InstSlabChunk) <= HeaderSize);

std::atomic<uint64_t> g_next_tid {1};
std::atomic<uint64_t> g_remote_empty_gen {0};

struct ThreadSlabState {
	uint64_t       tid                   = 0;
	uint64_t       seen_remote_empty_gen = 0;
	InstSlabChunk* partial_head          = nullptr;
	InstSlabChunk* full_head             = nullptr;
	InstSlabChunk* empty_head            = nullptr;
	size_t         empty_count           = 0;
	bool           alive                 = true;
};

constinit thread_local ThreadSlabState g_slab {};

void FreeChunkRaw(InstSlabChunk* chunk) noexcept {
	KYTY_IR_ASAN_UNPOISON(reinterpret_cast<char*>(chunk) + HeaderSize, chunk->chunk_bytes - HeaderSize);
	chunk->~InstSlabChunk();
	::operator delete(chunk);
}

void LinkHead(InstSlabChunk*& head, InstSlabChunk* chunk) noexcept {
	chunk->prev = nullptr;
	chunk->next = head;
	if (head != nullptr) {
		head->prev = chunk;
	}
	head = chunk;
}

void Unlink(InstSlabChunk*& head, InstSlabChunk* chunk) noexcept {
	if (chunk->prev != nullptr) {
		chunk->prev->next = chunk->next;
	} else {
		head = chunk->next;
	}
	if (chunk->next != nullptr) {
		chunk->next->prev = chunk->prev;
	}
	chunk->prev = nullptr;
	chunk->next = nullptr;
}

void DetachList(InstSlabChunk*& head) noexcept {
	while (auto* chunk = head) {
		head              = chunk->next;
		chunk->prev       = nullptr;
		chunk->next       = nullptr;
		chunk->list_state = ChunkList::Detached;
		const uint32_t release = 1u + chunk->local_free_count + (chunk->capacity - chunk->bump_index);
		if (chunk->remaining.fetch_sub(release, std::memory_order_acq_rel) == release) {
			FreeChunkRaw(chunk);
		}
	}
}

struct ThreadSlabCleanup {
	bool touched = false;

	~ThreadSlabCleanup() {
		if (!touched) {
			return;
		}
		g_slab.alive = false;
		DetachList(g_slab.partial_head);
		DetachList(g_slab.full_head);
		while (auto* chunk = g_slab.empty_head) {
			g_slab.empty_head = chunk->next;
			FreeChunkRaw(chunk);
		}
		g_slab.empty_count = 0;
	}
};

thread_local ThreadSlabCleanup g_slab_cleanup {};

void InitializeChunk(InstSlabChunk* chunk, uint64_t tid, size_t stride, size_t payload) noexcept {
	const uint32_t cap  = static_cast<uint32_t>((ChunkSize - HeaderSize) / stride);
	chunk->owner_tid        = tid;
	chunk->bump_index       = 0;
	chunk->capacity         = cap;
	chunk->slot_stride      = static_cast<uint32_t>(stride);
	chunk->payload_size     = static_cast<uint32_t>(payload);
	chunk->local_free       = nullptr;
	chunk->local_free_count = 0;
	chunk->remaining.store(cap + 1u, std::memory_order_relaxed);
	KYTY_IR_ASAN_POISON(reinterpret_cast<char*>(chunk) + HeaderSize, ChunkSize - HeaderSize);
}

}

namespace Detail {

void* AllocateInstNode(size_t size, size_t align) {
	const size_t slot_align = std::max<size_t>(align, alignof(void*));
	const size_t prefix     = slot_align;
	const size_t payload    = std::max<size_t>(size, sizeof(FreeNode));
	const size_t stride     = ((prefix + payload + slot_align - 1) / slot_align) * slot_align;
	if (!g_slab.alive) {
		const size_t bytes  = HeaderSize + stride;
		void*        raw    = ::operator new(bytes);
		auto*        chunk  = new (raw) InstSlabChunk {};
		chunk->chunk_bytes  = static_cast<uint32_t>(bytes);
		chunk->capacity     = 1u;
		chunk->slot_stride  = static_cast<uint32_t>(stride);
		chunk->payload_size = static_cast<uint32_t>(payload);
		chunk->remaining.store(1u, std::memory_order_relaxed);
		char* base = reinterpret_cast<char*>(chunk) + HeaderSize;
		void* ptr  = base + prefix;
		reinterpret_cast<InstSlabChunk**>(ptr)[-1] = chunk;
		return ptr;
	}
	if (g_slab.tid == 0) {
		g_slab.tid = g_next_tid.fetch_add(1u, std::memory_order_relaxed);
	}
	g_slab_cleanup.touched = true;
	InstSlabChunk* chunk   = nullptr;
	for (auto* c = g_slab.partial_head; c != nullptr; c = c->next) {
		if (c->slot_stride == stride && c->payload_size == payload) {
			chunk = c;
			break;
		}
	}
	if (chunk == nullptr && g_slab.empty_head != nullptr) {
		chunk             = g_slab.empty_head;
		g_slab.empty_head = chunk->next;
		--g_slab.empty_count;
		chunk->prev = nullptr;
		chunk->next = nullptr;
		InitializeChunk(chunk, g_slab.tid, stride, payload);
		chunk->list_state = ChunkList::Partial;
		LinkHead(g_slab.partial_head, chunk);
	}
	if (chunk == nullptr) {
		const uint64_t gen = g_remote_empty_gen.load(std::memory_order_acquire);
		if (gen != g_slab.seen_remote_empty_gen) {
			g_slab.seen_remote_empty_gen = gen;
			for (auto* c = g_slab.full_head; c != nullptr;) {
				auto* next = c->next;
				if (c->remaining.load(std::memory_order_acquire) == 1u) {
					Unlink(g_slab.full_head, c);
					if (chunk == nullptr) {
						InitializeChunk(c, g_slab.tid, stride, payload);
						c->list_state = ChunkList::Partial;
						LinkHead(g_slab.partial_head, c);
						chunk = c;
					} else if (g_slab.empty_count < MaxCachedChunks) {
						c->list_state     = ChunkList::Empty;
						c->prev           = nullptr;
						c->next           = g_slab.empty_head;
						g_slab.empty_head = c;
						++g_slab.empty_count;
					} else {
						FreeChunkRaw(c);
					}
				}
				c = next;
			}
		}
	}
	if (chunk == nullptr) {
		void* raw          = ::operator new(ChunkSize);
		chunk              = new (raw) InstSlabChunk {};
		chunk->chunk_bytes = static_cast<uint32_t>(ChunkSize);
		InitializeChunk(chunk, g_slab.tid, stride, payload);
		chunk->list_state = ChunkList::Partial;
		LinkHead(g_slab.partial_head, chunk);
	}
	void* ptr = nullptr;
	if (chunk->local_free != nullptr) {
		ptr = chunk->local_free;
		KYTY_IR_ASAN_UNPOISON(ptr, chunk->payload_size);
		chunk->local_free = static_cast<FreeNode*>(ptr)->next;
		--chunk->local_free_count;
	} else {
		const uint32_t idx  = chunk->bump_index++;
		char*          base = reinterpret_cast<char*>(chunk) + HeaderSize + static_cast<size_t>(idx) * stride;
		KYTY_IR_ASAN_UNPOISON(base, stride);
		ptr                                        = base + prefix;
		reinterpret_cast<InstSlabChunk**>(ptr)[-1] = chunk;
	}
	if (chunk->local_free == nullptr && chunk->bump_index == chunk->capacity) {
		Unlink(g_slab.partial_head, chunk);
		chunk->list_state = ChunkList::Full;
		LinkHead(g_slab.full_head, chunk);
	}
	return ptr;
}

void DeallocateInstNode(void* ptr, size_t, size_t) noexcept {
	auto* chunk = reinterpret_cast<InstSlabChunk**>(ptr)[-1];
	if (g_slab.alive && chunk->owner_tid == g_slab.tid) {
		auto* node = static_cast<FreeNode*>(ptr);
		node->next = chunk->local_free;
		chunk->local_free = node;
		++chunk->local_free_count;
		KYTY_IR_ASAN_POISON(ptr, chunk->payload_size);
		const uint32_t local_unused = chunk->local_free_count + (chunk->capacity - chunk->bump_index);
		if (chunk->remaining.load(std::memory_order_acquire) == local_unused + 1u) {
			if (chunk->list_state == ChunkList::Partial) {
				Unlink(g_slab.partial_head, chunk);
			} else if (chunk->list_state == ChunkList::Full) {
				Unlink(g_slab.full_head, chunk);
			}
			if (g_slab.empty_count < MaxCachedChunks) {
				chunk->list_state = ChunkList::Empty;
				chunk->prev       = nullptr;
				chunk->next       = g_slab.empty_head;
				g_slab.empty_head = chunk;
				++g_slab.empty_count;
			} else {
				FreeChunkRaw(chunk);
			}
		} else if (chunk->list_state == ChunkList::Full) {
			Unlink(g_slab.full_head, chunk);
			chunk->list_state = ChunkList::Partial;
			LinkHead(g_slab.partial_head, chunk);
		}
		return;
	}
	KYTY_IR_ASAN_POISON(ptr, chunk->payload_size);
	const uint32_t prev = chunk->remaining.fetch_sub(1u, std::memory_order_acq_rel);
	if (prev == 1u) {
		FreeChunkRaw(chunk);
	} else if (prev == 2u) {
		g_remote_empty_gen.fetch_add(1u, std::memory_order_release);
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
