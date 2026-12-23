#include "graphics/shader/recompiler/ir/Value.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>

#if defined(__SANITIZE_ADDRESS__)
#define KYTY_USE_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define KYTY_USE_HAS_ASAN 1
#endif
#endif

#if defined(KYTY_USE_HAS_ASAN) && defined(__has_include) && __has_include(<sanitizer/asan_interface.h>)
#include <sanitizer/asan_interface.h>
#define KYTY_USE_ASAN_POISON(ptr, sz) ASAN_POISON_MEMORY_REGION((ptr), (sz))
#define KYTY_USE_ASAN_UNPOISON(ptr, sz) ASAN_UNPOISON_MEMORY_REGION((ptr), (sz))
#else
#define KYTY_USE_ASAN_POISON(ptr, sz) ((void)(ptr), (void)(sz))
#define KYTY_USE_ASAN_UNPOISON(ptr, sz) ((void)(ptr), (void)(sz))
#endif

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

constexpr size_t UseChunkSize       = 65536;
constexpr size_t UseHeaderSize      = 80;
constexpr size_t UseMaxCachedChunks = 4;
constexpr size_t UsePrefixSize      = alignof(Use) > sizeof(void*) ? alignof(Use) : sizeof(void*);

struct UseFreeNode {
	UseFreeNode* next;
};

enum class UseChunkList : uint8_t { Detached, Partial, Full, Empty };

struct UseSlabChunk {
	uint64_t              owner_tid = 0;
	std::atomic<uint32_t> remaining {0};
	uint32_t              chunk_bytes      = 0;
	uint32_t              bump_index       = 0;
	uint32_t              capacity         = 0;
	uint32_t              slot_stride      = 0;
	uint32_t              payload_size     = 0;
	uint32_t              local_free_count = 0;
	uint8_t               bucket           = 0;
	UseChunkList          list_state       = UseChunkList::Detached;
	UseFreeNode*          local_free       = nullptr;
	UseSlabChunk*         prev             = nullptr;
	UseSlabChunk*         next             = nullptr;
};
static_assert(sizeof(UseSlabChunk) <= UseHeaderSize);

struct UseSlabBucket {
	UseSlabChunk* partial_head = nullptr;
	UseSlabChunk* full_head    = nullptr;
	UseSlabChunk* empty_head   = nullptr;
	size_t        empty_count  = 0;
};

std::atomic<uint64_t> g_next_use_tid {1};
std::atomic<uint64_t> g_remote_use_empty_gen {0};

struct ThreadUseSlabState {
	uint64_t                     tid                   = 0;
	uint64_t                     seen_remote_empty_gen = 0;
	std::array<UseSlabBucket, 2> buckets {};
	bool                         alive                 = true;
};

constinit thread_local ThreadUseSlabState g_use_slab {};

void FreeUseChunkRaw(UseSlabChunk* chunk) noexcept {
	KYTY_USE_ASAN_UNPOISON(reinterpret_cast<char*>(chunk) + UseHeaderSize, chunk->chunk_bytes - UseHeaderSize);
	chunk->~UseSlabChunk();
	::operator delete(chunk);
}

void LinkUseHead(UseSlabChunk*& head, UseSlabChunk* chunk) noexcept {
	chunk->prev = nullptr;
	chunk->next = head;
	if (head != nullptr) head->prev = chunk;
	head = chunk;
}

void UnlinkUse(UseSlabChunk*& head, UseSlabChunk* chunk) noexcept {
	if (chunk->prev != nullptr) chunk->prev->next = chunk->next;
	else head = chunk->next;
	if (chunk->next != nullptr) chunk->next->prev = chunk->prev;
	chunk->prev = nullptr;
	chunk->next = nullptr;
}

void DetachUseList(UseSlabChunk*& head) noexcept {
	while (auto* chunk = head) {
		head              = chunk->next;
		chunk->prev       = nullptr;
		chunk->next       = nullptr;
		chunk->list_state = UseChunkList::Detached;
		const uint32_t release = 1u + chunk->local_free_count + (chunk->capacity - chunk->bump_index);
		if (chunk->remaining.fetch_sub(release, std::memory_order_acq_rel) == release) {
			FreeUseChunkRaw(chunk);
		}
	}
}

struct ThreadUseSlabCleanup {
	bool touched = false;

	~ThreadUseSlabCleanup() {
		if (!touched) return;
		g_use_slab.alive = false;
		g_use_slab.tid   = 0;
		for (auto& bucket: g_use_slab.buckets) {
			DetachUseList(bucket.partial_head);
			DetachUseList(bucket.full_head);
			while (auto* chunk = bucket.empty_head) {
				bucket.empty_head = chunk->next;
				FreeUseChunkRaw(chunk);
			}
			bucket.empty_count = 0;
		}
	}
};

thread_local ThreadUseSlabCleanup g_use_slab_cleanup {};

void InitUseChunk(UseSlabChunk* chunk, uint64_t tid, uint8_t bucket_idx, uint32_t cap) noexcept {
	const uint32_t payload = static_cast<uint32_t>(static_cast<size_t>(cap) * sizeof(Use));
	const uint32_t stride  = static_cast<uint32_t>(UsePrefixSize + payload);
	const uint32_t slots   = static_cast<uint32_t>((UseChunkSize - UseHeaderSize) / stride);
	chunk->owner_tid        = tid;
	chunk->bucket           = bucket_idx;
	chunk->bump_index       = 0;
	chunk->capacity         = slots;
	chunk->slot_stride      = stride;
	chunk->payload_size     = payload;
	chunk->local_free       = nullptr;
	chunk->local_free_count = 0;
	chunk->remaining.store(slots + 1u, std::memory_order_relaxed);
	KYTY_USE_ASAN_POISON(reinterpret_cast<char*>(chunk) + UseHeaderSize, UseChunkSize - UseHeaderSize);
}

}

namespace Detail {

Use* AllocateUseBuffer(uint32_t cap) {
	if (cap != 4u && cap != 8u) {
		return static_cast<Use*>(::operator new(static_cast<size_t>(cap) * sizeof(Use)));
	}
	const uint8_t bucket_idx = cap == 4u ? 0u : 1u;
	if (!g_use_slab.alive) [[unlikely]] {
		const size_t payload = static_cast<size_t>(cap) * sizeof(Use);
		const size_t bytes   = UseHeaderSize + UsePrefixSize + payload;
		void*        raw     = ::operator new(bytes);
		auto*        chunk   = new (raw) UseSlabChunk {};
		chunk->chunk_bytes   = static_cast<uint32_t>(bytes);
		chunk->capacity      = 1u;
		chunk->slot_stride   = static_cast<uint32_t>(UsePrefixSize + payload);
		chunk->payload_size  = static_cast<uint32_t>(payload);
		chunk->bucket        = bucket_idx;
		chunk->remaining.store(1u, std::memory_order_relaxed);
		void* ptr = reinterpret_cast<char*>(chunk) + UseHeaderSize + UsePrefixSize;
		reinterpret_cast<UseSlabChunk**>(ptr)[-1] = chunk;
		return static_cast<Use*>(ptr);
	}
	if (g_use_slab.tid == 0) [[unlikely]] {
		g_use_slab.tid             = g_next_use_tid.fetch_add(1u, std::memory_order_relaxed);
		g_use_slab_cleanup.touched = true;
	}
	auto&         bucket = g_use_slab.buckets[bucket_idx];
	UseSlabChunk* chunk  = bucket.partial_head;
	if (chunk == nullptr && bucket.empty_head != nullptr) [[unlikely]] {
		chunk             = bucket.empty_head;
		bucket.empty_head = chunk->next;
		--bucket.empty_count;
		chunk->prev = nullptr;
		chunk->next = nullptr;
		InitUseChunk(chunk, g_use_slab.tid, bucket_idx, cap);
		chunk->list_state = UseChunkList::Partial;
		LinkUseHead(bucket.partial_head, chunk);
	}
	if (chunk == nullptr) {
		const uint64_t gen = g_remote_use_empty_gen.load(std::memory_order_acquire);
		if (gen != g_use_slab.seen_remote_empty_gen) {
			g_use_slab.seen_remote_empty_gen = gen;
			for (auto& scan_bucket: g_use_slab.buckets) {
				for (auto* c = scan_bucket.full_head; c != nullptr;) {
					auto* next = c->next;
					if (c->remaining.load(std::memory_order_acquire) == 1u) {
						UnlinkUse(scan_bucket.full_head, c);
						if (scan_bucket.empty_count < UseMaxCachedChunks) {
							c->list_state          = UseChunkList::Empty;
							c->prev                = nullptr;
							c->next                = scan_bucket.empty_head;
							scan_bucket.empty_head = c;
							++scan_bucket.empty_count;
						} else {
							FreeUseChunkRaw(c);
						}
					}
					c = next;
				}
			}
			if (bucket.empty_head != nullptr) {
				chunk             = bucket.empty_head;
				bucket.empty_head = chunk->next;
				--bucket.empty_count;
				chunk->prev = nullptr;
				chunk->next = nullptr;
				InitUseChunk(chunk, g_use_slab.tid, bucket_idx, cap);
				chunk->list_state = UseChunkList::Partial;
				LinkUseHead(bucket.partial_head, chunk);
			}
		}
	}
	if (chunk == nullptr) {
		void* raw          = ::operator new(UseChunkSize);
		chunk              = new (raw) UseSlabChunk {};
		chunk->chunk_bytes = static_cast<uint32_t>(UseChunkSize);
		InitUseChunk(chunk, g_use_slab.tid, bucket_idx, cap);
		chunk->list_state = UseChunkList::Partial;
		LinkUseHead(bucket.partial_head, chunk);
	}
	void* ptr = nullptr;
	if (chunk->local_free != nullptr) {
		ptr = chunk->local_free;
		KYTY_USE_ASAN_UNPOISON(ptr, chunk->payload_size);
		chunk->local_free = static_cast<UseFreeNode*>(ptr)->next;
		--chunk->local_free_count;
	} else {
		const uint32_t idx  = chunk->bump_index++;
		char*          base = reinterpret_cast<char*>(chunk) + UseHeaderSize + static_cast<size_t>(idx) * chunk->slot_stride;
		KYTY_USE_ASAN_UNPOISON(base, chunk->slot_stride);
		ptr                                       = base + UsePrefixSize;
		reinterpret_cast<UseSlabChunk**>(ptr)[-1] = chunk;
	}
	if (chunk->local_free == nullptr && chunk->bump_index == chunk->capacity) {
		UnlinkUse(bucket.partial_head, chunk);
		chunk->list_state = UseChunkList::Full;
		LinkUseHead(bucket.full_head, chunk);
	}
	return static_cast<Use*>(ptr);
}

void DeallocateUseBuffer(Use* ptr, uint32_t cap) noexcept {
	if (cap != 4u && cap != 8u) {
		::operator delete(ptr);
		return;
	}
	auto* chunk = reinterpret_cast<UseSlabChunk**>(ptr)[-1];
	if (const uint64_t tid = g_use_slab.tid; tid != 0 && chunk->owner_tid == tid) [[likely]] {
		auto& bucket      = g_use_slab.buckets[chunk->bucket];
		auto* node        = reinterpret_cast<UseFreeNode*>(ptr);
		node->next        = chunk->local_free;
		chunk->local_free = node;
		++chunk->local_free_count;
		KYTY_USE_ASAN_POISON(ptr, chunk->payload_size);
		const uint32_t local_unused = chunk->local_free_count + (chunk->capacity - chunk->bump_index);
		if (chunk->remaining.load(std::memory_order_acquire) == local_unused + 1u) [[unlikely]] {
			if (chunk->list_state == UseChunkList::Partial) UnlinkUse(bucket.partial_head, chunk);
			else if (chunk->list_state == UseChunkList::Full) UnlinkUse(bucket.full_head, chunk);
			if (bucket.empty_count < UseMaxCachedChunks) {
				chunk->list_state = UseChunkList::Empty;
				chunk->prev       = nullptr;
				chunk->next       = bucket.empty_head;
				bucket.empty_head = chunk;
				++bucket.empty_count;
			} else {
				FreeUseChunkRaw(chunk);
			}
		} else if (chunk->list_state == UseChunkList::Full) {
			UnlinkUse(bucket.full_head, chunk);
			chunk->list_state = UseChunkList::Partial;
			LinkUseHead(bucket.partial_head, chunk);
		}
		return;
	}
	KYTY_USE_ASAN_POISON(ptr, chunk->payload_size);
	const uint32_t prev = chunk->remaining.fetch_sub(1u, std::memory_order_acq_rel);
	if (prev == 1u) {
		FreeUseChunkRaw(chunk);
	} else if (prev == 2u) {
		g_remote_use_empty_gen.fetch_add(1u, std::memory_order_release);
	}
}

}

Value::Value(Inst* value): type(Type::Opaque), inst(value) {}
Value::Value(ScalarReg value): type(Type::ScalarReg), scalar_reg(value) {}
Value::Value(VectorReg value): type(Type::VectorReg), vector_reg(value) {}
Value::Value(bool value): type(Type::U1), imm_u1(value) {}
Value::Value(uint8_t value): type(Type::U8), imm_u8(value) {}
Value::Value(uint16_t value): type(Type::U16), imm_u16(value) {}
Value::Value(uint32_t value): type(Type::U32), imm_u32(value) {}
Value::Value(uint64_t value): type(Type::U64), imm_u64(value) {}

Value::Value(Type value_type, uint64_t bits): type(value_type), imm_u64(bits) {}

Value Value::F16(uint16_t bits) {
	return Value(Type::F16, bits);
}

Value Value::F32(float value) {
	return Value(Type::F32, std::bit_cast<uint32_t>(value));
}

Type Value::GetType() const {
	if (IsPhi()) {
		return inst->Flags<Type>();
	}
	if (IsIdentity()) {
		return inst->Arg(0).GetType();
	}
	return type == Type::Opaque ? inst->GetType() : type;
}

Inst* Value::Instruction() const {
	EXIT_IF(type != Type::Opaque);
	return inst;
}

ScalarReg Value::ScalarRegister() const {
	EXIT_IF(type != Type::ScalarReg);
	return scalar_reg;
}

VectorReg Value::VectorRegister() const {
	EXIT_IF(type != Type::VectorReg);
	return vector_reg;
}

bool Value::U1() const {
	EXIT_IF(type != Type::U1);
	return imm_u1;
}

uint8_t Value::U8() const {
	EXIT_IF(type != Type::U8);
	return imm_u8;
}

uint16_t Value::U16() const {
	EXIT_IF(type != Type::U16);
	return imm_u16;
}

uint64_t Value::U64() const {
	EXIT_IF(type != Type::U64);
	return imm_u64;
}

uint16_t Value::F16Bits() const {
	EXIT_IF(type != Type::F16);
	return imm_u16;
}

float Value::F32Value() const {
	EXIT_IF(type != Type::F32);
	return std::bit_cast<float>(imm_u32);
}

Inst::Inst(ValueOpcode value_opcode, uint64_t value_flags)
    : opcode(value_opcode),
      num_args(value_opcode == ValueOpcode::Phi ? PhiArity
                                               : static_cast<uint8_t>(NumArgsOf(value_opcode))),
      flags(value_flags) {
	if (num_args == PhiArity) {
		std::destroy_at(&fixed_args);
		std::construct_at(&phi_args);
	} else if (num_args > InlineArity) {
		std::destroy_at(&fixed_args);
		std::construct_at(&large_args, num_args);
	}
}

Inst::Inst(ValueOpcode value_opcode, Block* owner, std::initializer_list<Value> args,
           uint64_t value_flags)
    : opcode(value_opcode),
      num_args(value_opcode == ValueOpcode::Phi ? PhiArity
                                               : static_cast<uint8_t>(NumArgsOf(value_opcode))),
      flags(value_flags),
      parent(owner) {
	if (num_args == PhiArity) {
		std::destroy_at(&fixed_args);
		std::construct_at(&phi_args);
		size_t index = 0;
		for (const auto arg: args) {
			SetArg(index++, arg);
		}
	} else if (num_args > InlineArity) {
		std::destroy_at(&fixed_args);
		std::construct_at(&large_args, args.begin(), args.end());
		for (size_t index = 0; index < large_args.size(); ++index) {
			if (auto* new_inst = large_args[index].TryInstruction(); new_inst != nullptr) {
				AddUse(new_inst, index);
			}
		}
	} else {
		size_t index = 0;
		for (const auto arg: args) {
			fixed_args[index] = arg;
			if (auto* new_inst = arg.TryInstruction(); new_inst != nullptr) {
				AddUse(new_inst, index);
			}
			++index;
		}
	}
}

Inst::~Inst() {
	ClearArgs();
}

Type Inst::GetType() const {
	if (opcode == ValueOpcode::Phi) {
		return static_cast<Type>(flags);
	}
	if (opcode == ValueOpcode::Identity && num_args != 0) {
		return Arg(0).GetType();
	}
	return TypeOf(opcode);
}

bool Inst::MayHaveSideEffects() const {
	return HasSideEffects(opcode);
}

size_t Inst::NumPhiBlocks() const {
	return num_args == PhiArity ? phi_args.size() : 0;
}

Block* Inst::PhiBlock(size_t index) const {
	EXIT_IF(opcode != ValueOpcode::Phi || index >= phi_args.size());
	return phi_args[index].first;
}

void Inst::SetParent(Block* block) {
	parent = block;
}

void Inst::SetArg(size_t index, Value value) {
	auto& arg = ArgSlot(*this, index);
	if (auto* old_inst = arg.TryInstruction(); old_inst != nullptr) {
		RemoveUse(old_inst, index);
	}
	arg = value;
	if (auto* new_inst = value.TryInstruction(); new_inst != nullptr) {
		AddUse(new_inst, index);
	}
}

void Inst::AddPhiOperand(Block* predecessor, Value value) {
	EXIT_IF(opcode != ValueOpcode::Phi);
	const auto index = phi_args.size();
	phi_args.emplace_back(predecessor, value);
	if (auto* value_inst = value.TryInstruction(); value_inst != nullptr) {
		AddUse(value_inst, index);
	}
}

void Inst::ReplaceUsesWith(Value replacement, bool preserve) {
	ClearArgs();
	auto old_uses = std::move(uses);
	for (const auto& use: old_uses) {
		ArgSlot(*use.user, use.operand) = replacement;
	}
	if (auto* target = replacement.TryInstruction(); target != nullptr) {
		if (target->uses.empty()) {
			target->uses = std::move(old_uses);
		} else {
			target->uses.append(old_uses.data(), old_uses.size());
		}
	}
	if (preserve) {
		opcode        = ValueOpcode::Identity;
		num_args      = 1;
		fixed_args[0] = replacement;
		if (auto* target = replacement.TryInstruction(); target != nullptr) {
			AddUse(target, 0);
		}
	} else {
		opcode = ValueOpcode::Void;
	}
}

void Inst::Invalidate() {
	ClearArgs();
	opcode = ValueOpcode::Void;
}

void Inst::AddUse(Inst* used, size_t operand) {
	used->uses.push_back({this, operand});
}

void Inst::RemoveUse(Inst* used, size_t operand) {
	auto&        list = used->uses;
	const size_t n    = list.size();
	Use*         data = list.data();
	if (n == 1u) {
		if (data[0].user == this && data[0].operand == operand) {
			list.pop_back();
			return;
		}
		EXIT_IF(true);
	}
	for (size_t i = n; i-- > 0;) {
		if (data[i].user == this && data[i].operand == operand) {
			data[i] = data[n - 1u];
			list.pop_back();
			return;
		}
	}
	EXIT_IF(true);
}

void Inst::ClearArgs() {
	const uint8_t n = num_args;
	if (n == 0u) return;
	if (n <= InlineArity) {
		for (size_t i = 0; i < n; ++i) {
			if (auto* value_inst = fixed_args[i].TryInstruction(); value_inst != nullptr) {
				RemoveUse(value_inst, i);
			}
		}
		num_args = 0u;
		return;
	}
	if (n == PhiArity) {
		const size_t count = phi_args.size();
		for (size_t i = 0; i < count; ++i) {
			if (auto* value_inst = phi_args[i].second.TryInstruction(); value_inst != nullptr) {
				RemoveUse(value_inst, i);
			}
		}
		std::destroy_at(&phi_args);
		std::construct_at(&fixed_args);
		num_args = 0u;
		return;
	}
	const size_t count = large_args.size();
	for (size_t i = 0; i < count; ++i) {
		if (auto* value_inst = large_args[i].TryInstruction(); value_inst != nullptr) {
			RemoveUse(value_inst, i);
		}
	}
	std::destroy_at(&large_args);
	std::construct_at(&fixed_args);
	num_args = 0u;
}

void Inst::DropArgs() {
	const uint8_t n = num_args;
	if (n == 0u) return;
	if (n == PhiArity) {
		std::destroy_at(&phi_args);
		std::construct_at(&fixed_args);
	} else if (n > InlineArity) {
		std::destroy_at(&large_args);
		std::construct_at(&fixed_args);
	}
	num_args = 0u;
}

}
