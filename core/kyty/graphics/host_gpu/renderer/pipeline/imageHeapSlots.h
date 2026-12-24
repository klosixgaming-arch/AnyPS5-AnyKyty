#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAPSLOTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAPSLOTS_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::ImageHeapSlots {

inline constexpr uint32_t KeyWords     = 8u;
inline constexpr uint32_t EmptyProfile = 0xffffffffu;
inline constexpr uint32_t BucketBits   = 20u;
inline constexpr uint32_t BucketCount  = 1u << BucketBits;
inline constexpr uint32_t BucketMask   = BucketCount - 1u;
inline constexpr uint32_t MaxDistance  = 64u;
inline constexpr uint32_t MaxArms      = 8u;
inline constexpr uint32_t KindShift    = 20u;
inline constexpr uint32_t IndexMask    = (1u << KindShift) - 1u;
inline constexpr uint32_t ArmShift     = 20u;
inline constexpr uint32_t GroupProbes  = 64u;
inline constexpr uint32_t MaxGroups    = 65535u;
inline constexpr uint32_t RingCapacity = 4096u;
inline constexpr uint32_t NegativeFlag = 1u;
inline constexpr uint32_t DeadFlag     = 2u;

using KeyWordArray = std::array<uint32_t, KeyWords>;

struct Bucket {
	KeyWordArray words {};
	uint32_t     profile = EmptyProfile;
	uint32_t     value   = 0;
	uint32_t     flags   = 0;
	uint32_t     pad     = 0;
};
static_assert(sizeof(Bucket) == 48u);

struct Job {
	uint64_t                      table       = 0;
	uint64_t                      slots       = 0;
	uint64_t                      guest       = 0;
	uint32_t                      table_words = 0;
	uint32_t                      first_word  = 0;
	uint32_t                      step_words  = 0;
	uint32_t                      count       = 0;
	uint32_t                      begin       = 0;
	uint32_t                      end         = 0;
	uint32_t                      first_group = 0;
	uint32_t                      profile     = 0;
	uint32_t                      key_words   = 0;
	uint32_t                      view        = 0;
	uint32_t                      arm_count   = 0;
	uint32_t                      shape       = 0;
	std::array<uint32_t, MaxArms> kinds {};
};
static_assert(sizeof(Job) == 104u);

struct Miss {
	KeyWordArray words {};
	uint32_t     profile = 0;
	uint32_t     view    = 0;
	uint32_t     slot    = 0;
	uint32_t     shape   = 0;
	uint64_t     guest   = 0;
	uint64_t     pad     = 0;
};
static_assert(sizeof(Miss) == 64u);

inline constexpr uint64_t RingHeaderBytes = 16u;
inline constexpr uint64_t RingBytes       = RingHeaderBytes + uint64_t {RingCapacity} * sizeof(Miss);

struct Push {
	uint64_t jobs          = 0;
	uint64_t groups        = 0;
	uint64_t buckets       = 0;
	uint64_t ring          = 0;
	uint64_t used          = 0;
	uint32_t group_offset  = 0;
	uint32_t frame         = 0;
	uint32_t ring_capacity = RingCapacity;
	uint32_t bucket_mask   = BucketMask;
};
static_assert(sizeof(Push) == 56u);

constexpr uint32_t Mix(uint32_t value) {
	value ^= value >> 16u;
	value *= 0x7feb352du;
	value ^= value >> 15u;
	value *= 0x846ca68bu;
	value ^= value >> 16u;
	return value;
}

constexpr uint32_t KeyHash(const KeyWordArray& words, uint32_t profile) {
	uint32_t hash = Mix(profile ^ 0x9e3779b9u);
	for (const auto word: words) hash = Mix(hash ^ word);
	return hash;
}

constexpr bool NullKey(const KeyWordArray& words) {
	return words[0] == 0u && (words[1] & 0xffu) == 0u;
}

inline KeyWordArray ReadKey(std::span<const uint32_t> table, uint64_t slot, uint32_t key_words) {
	KeyWordArray words {};
	for (uint32_t word = 0; word < key_words && slot + word < table.size(); ++word) {
		words[word] = table[slot + word];
	}
	return words;
}

class Directory {
public:
	explicit Directory(uint32_t bucket_count = BucketCount)
	    : m_bucket_count(bucket_count), m_bucket_mask(bucket_count - 1u) {}

	[[nodiscard]] const Bucket* Find(const KeyWordArray& words, uint32_t profile) const {
		if (m_buckets.empty()) return nullptr;
		const auto home = KeyHash(words, profile);
		for (uint32_t distance = 0; distance < MaxDistance; ++distance) {
			const auto& bucket = m_buckets[(home + distance) & m_bucket_mask];
			if (bucket.profile == EmptyProfile) return nullptr;
			if (bucket.profile == profile && bucket.words == words) return &bucket;
		}
		return nullptr;
	}

	bool Insert(const KeyWordArray& words, uint32_t profile, uint32_t value, uint32_t flags) {
		EnsureStorage();
		const auto home = KeyHash(words, profile);
		for (uint32_t distance = 0; distance < MaxDistance; ++distance) {
			const auto at     = (home + distance) & m_bucket_mask;
			auto&      bucket = m_buckets[at];
			const bool empty  = bucket.profile == EmptyProfile;
			if (!empty && (bucket.profile != profile || bucket.words != words)) continue;
			if (empty) {
				++m_size;
			} else if ((bucket.flags & NegativeFlag) != 0u) {
				--m_negative;
			}
			if ((flags & NegativeFlag) != 0u) ++m_negative;
			bucket = {.words = words, .profile = profile, .value = value, .flags = flags};
			Mark(at);
			return true;
		}
		return false;
	}

	bool Erase(const KeyWordArray& words, uint32_t profile) {
		if (m_buckets.empty()) return false;
		const auto home = KeyHash(words, profile);
		for (uint32_t distance = 0; distance < MaxDistance; ++distance) {
			const auto  at     = (home + distance) & m_bucket_mask;
			const auto& bucket = m_buckets[at];
			if (bucket.profile == EmptyProfile) return false;
			if (bucket.profile == profile && bucket.words == words) {
				Remove(at);
				return true;
			}
		}
		return false;
	}

	template <typename Keep, typename Lost>
	void Rebuild(Keep&& keep, Lost&& lost) {
		if (m_buckets.empty()) return;
		std::vector<Bucket> kept;
		kept.reserve(m_size);
		for (const auto& bucket: m_buckets) {
			if (bucket.profile != EmptyProfile && keep(bucket)) kept.push_back(bucket);
		}
		std::fill(m_buckets.begin(), m_buckets.end(), Bucket {});
		m_size     = 0;
		m_negative = 0;
		for (const auto& bucket: kept) {
			if (!Insert(bucket.words, bucket.profile, bucket.value, bucket.flags)) lost(bucket);
		}
		m_all = true;
	}

	template <typename Fn>
	void TakeDirty(Fn&& fn) {
		EnsureStorage();
		if (m_all) {
			for (const auto at: m_dirty) m_marked[at] = 0u;
			m_dirty.clear();
			m_all = false;
			fn(uint32_t {0}, m_bucket_count);
			return;
		}
		std::ranges::sort(m_dirty);
		for (size_t first = 0; first < m_dirty.size();) {
			auto last = first + 1u;
			while (last < m_dirty.size() && m_dirty[last] == m_dirty[last - 1u] + 1u) ++last;
			fn(m_dirty[first], static_cast<uint32_t>(last - first));
			first = last;
		}
		for (const auto at: m_dirty) m_marked[at] = 0u;
		m_dirty.clear();
	}

	[[nodiscard]] bool                    Dirty() const noexcept { return m_all || !m_dirty.empty(); }
	[[nodiscard]] bool                    Allocated() const noexcept { return !m_buckets.empty(); }
	[[nodiscard]] size_t                  Size() const noexcept { return m_size; }
	[[nodiscard]] size_t                  Negative() const noexcept { return m_negative; }
	[[nodiscard]] uint32_t                BucketCountValue() const noexcept { return m_bucket_count; }
	[[nodiscard]] uint32_t                BucketMaskValue() const noexcept { return m_bucket_mask; }
	[[nodiscard]] std::span<const Bucket> Buckets() const {
		EnsureStorage();
		return m_buckets;
	}

private:
	void EnsureStorage() const {
		if (!m_buckets.empty()) return;
		m_buckets.resize(m_bucket_count);
		m_marked.assign(m_bucket_count, uint8_t {0});
	}

	void Mark(uint32_t at) {
		if (m_marked[at] != 0u) return;
		m_marked[at] = 1u;
		m_dirty.push_back(at);
	}

	void Remove(uint32_t hole) {
		--m_size;
		if ((m_buckets[hole].flags & NegativeFlag) != 0u) --m_negative;
		for (auto next = (hole + 1u) & m_bucket_mask; m_buckets[next].profile != EmptyProfile;
		     next = (next + 1u) & m_bucket_mask) {
			const auto home = KeyHash(m_buckets[next].words, m_buckets[next].profile) & m_bucket_mask;
			if (((next - home) & m_bucket_mask) >= ((next - hole) & m_bucket_mask)) {
				m_buckets[hole] = m_buckets[next];
				Mark(hole);
				hole = next;
			}
		}
		m_buckets[hole] = {};
		Mark(hole);
	}

	mutable std::vector<Bucket>  m_buckets;
	mutable std::vector<uint8_t> m_marked;
	std::vector<uint32_t>        m_dirty;
	uint32_t                     m_bucket_count = BucketCount;
	uint32_t                     m_bucket_mask  = BucketMask;
	size_t                       m_size         = 0;
	size_t                       m_negative     = 0;
	bool                         m_all          = true;
};

struct Lookup {
	uint32_t slot = 0;
	bool     miss = false;
};

inline Lookup Resolve(const Directory& directory, const KeyWordArray& words, uint32_t profile,
                      std::span<const uint32_t> kinds) {
	if (NullKey(words)) return {};
	const auto* bucket = directory.Find(words, profile);
	if (bucket == nullptr) return {.slot = 0u, .miss = true};
	if (bucket->value == 0u) return {};
	const auto arm = static_cast<uint32_t>(std::ranges::find(kinds, bucket->value >> KindShift) - kinds.begin());
	if (arm == kinds.size()) return {.slot = 0u, .miss = true};
	return {.slot = arm << ArmShift | (bucket->value & IndexMask)};
}

inline Lookup ExpectedSlot(const Directory& directory, std::span<const uint32_t> table, const Job& job,
                           uint32_t probe) {
	if (probe >= job.count) return {};
	const auto slot = uint64_t {job.first_word} + uint64_t {probe} * job.step_words;
	return Resolve(directory, ReadKey(table, slot, job.key_words), job.profile,
	               std::span(job.kinds).first(std::min(job.arm_count, MaxArms)));
}

inline constexpr uint64_t EstimatedDescriptorBytes = 64u;
inline constexpr uint64_t HeapBudgetDivisor        = 100u;

struct DeviceDescriptorLimits {
	uint32_t max_set_update_after_bind_sampled_images       = 0;
	uint32_t max_per_stage_update_after_bind_sampled_images = 0;
	uint32_t max_per_stage_update_after_bind_resources      = 0;
	uint32_t max_update_after_bind_descriptors_in_all_pools = 0;
	bool     sampled_image_update_after_bind                = true;
	bool     partially_bound                                = true;
	bool     update_unused_while_pending                    = true;
};

[[nodiscard]] inline constexpr uint32_t DeviceDescriptorLimit(const DeviceDescriptorLimits& limits) noexcept {
	if (!limits.sampled_image_update_after_bind || !limits.partially_bound || !limits.update_unused_while_pending) {
		return 0u;
	}
	const uint32_t stage_resources = limits.max_per_stage_update_after_bind_resources > 1u
	                                     ? limits.max_per_stage_update_after_bind_resources - 1u
	                                     : 0u;
	const uint32_t pool_descriptors = limits.max_update_after_bind_descriptors_in_all_pools > 1u
	                                      ? limits.max_update_after_bind_descriptors_in_all_pools - 1u
	                                      : 0u;
	return std::min({limits.max_set_update_after_bind_sampled_images,
	                 limits.max_per_stage_update_after_bind_sampled_images, stage_resources, pool_descriptors});
}

inline constexpr uint32_t HeapCapacity = 1u << 19u;
static_assert(std::has_single_bit(HeapCapacity) && HeapCapacity - 1u <= IndexMask &&
              HeapCapacity >= ShaderRecompiler::IR::ImageHeapCapacity);

struct HeapBudget {
	uint32_t target_capacity       = ShaderRecompiler::IR::ImageHeapCapacity;
	uint32_t min_capacity          = ShaderRecompiler::IR::MinImageHeapCapacity;
	uint32_t device_limit          = 0;
	uint64_t local_memory_budget   = 0;
	uint64_t heap_budget_cap_bytes = 0;
	uint32_t effective_capacity    = 0;
	uint32_t directory_buckets     = 0;
	uint64_t estimated_heap_bytes  = 0;
};

[[nodiscard]] inline constexpr uint32_t DirectoryBucketsForCapacity(uint32_t capacity) noexcept {
	if (capacity == 0u) return 0u;
	return std::bit_ceil(capacity) * 2u;
}

[[nodiscard]] inline constexpr uint64_t EstimatedHeapDeviceBytes(uint32_t capacity) noexcept {
	if (capacity == 0u) return 0u;
	const uint64_t buckets = DirectoryBucketsForCapacity(capacity);
	return uint64_t {capacity} * EstimatedDescriptorBytes + buckets * sizeof(Bucket) +
	       uint64_t {capacity} * sizeof(uint32_t) + uint64_t {capacity} / 8u;
}

[[nodiscard]] inline constexpr HeapBudget PlanHeapBudget(
    uint32_t device_limit, uint64_t local_memory_budget,
    uint32_t max_capacity = ShaderRecompiler::IR::ImageHeapCapacity) noexcept {
	HeapBudget     budget {};
	budget.min_capacity        = ShaderRecompiler::IR::MinImageHeapCapacity;
	budget.device_limit        = device_limit;
	budget.local_memory_budget = local_memory_budget;
	if (max_capacity < ShaderRecompiler::IR::MinImageHeapCapacity ||
	    device_limit < ShaderRecompiler::IR::MinImageHeapCapacity) {
		return budget;
	}
	const uint32_t clamped_max = std::min(max_capacity, HeapCapacity);
	budget.target_capacity     = std::bit_floor(clamped_max);
	const uint32_t device_cap  = std::min(budget.target_capacity, std::bit_floor(device_limit));
	uint32_t       selected    = device_cap;
	if (local_memory_budget == 0u) {
		selected = std::min(device_cap, ShaderRecompiler::IR::DefaultFallbackImageHeapCapacity);
	} else {
		if (local_memory_budget < EstimatedHeapDeviceBytes(ShaderRecompiler::IR::MinImageHeapCapacity)) {
			return budget;
		}
		budget.heap_budget_cap_bytes = local_memory_budget / HeapBudgetDivisor;
		while (selected > ShaderRecompiler::IR::MinImageHeapCapacity &&
		       EstimatedHeapDeviceBytes(selected) > budget.heap_budget_cap_bytes) {
			selected >>= 1u;
		}
	}
	budget.effective_capacity   = selected;
	budget.directory_buckets    = DirectoryBucketsForCapacity(selected);
	budget.estimated_heap_bytes = EstimatedHeapDeviceBytes(selected);
	return budget;
}

inline void PushJob(std::vector<Job>& jobs, std::vector<uint32_t>& groups, Job job) {
	if (job.end <= job.begin) return;
	job.first_group = static_cast<uint32_t>(groups.size());
	groups.insert(groups.end(), (uint64_t {job.end} - job.begin + GroupProbes - 1u) / GroupProbes,
	              static_cast<uint32_t>(jobs.size()));
	jobs.push_back(job);
}

}

#endif
