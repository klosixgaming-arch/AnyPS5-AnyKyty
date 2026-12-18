#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

namespace LibSceZlib {

class InflateCache {
public:
    static constexpr std::size_t ShardCount = 16;
    static constexpr std::size_t BucketCount = 64;
    static constexpr std::size_t PrefixChunkBytes = 16384;
    static constexpr std::size_t MaxRecordBytes = 65536;
    static constexpr std::size_t MaxEntriesPerShard = 256;
    static constexpr std::size_t MaxBytesPerShard = 2u * 1024u * 1024u;

    enum class LookupStatus {
        Miss,
        Hit,
        ReadError,
    };

    static std::uint64_t HashPrefix(const std::uint8_t* data, std::size_t length) noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ull;
        std::size_t offset = 0;
        while (offset + 8 <= length) {
            std::uint64_t word = 0;
            std::memcpy(&word, data + offset, sizeof(word));
            hash ^= word;
            hash *= 0x100000001b3ull;
            offset += 8;
        }
        while (offset < length) {
            hash ^= data[offset];
            hash *= 0x100000001b3ull;
            ++offset;
        }
        hash ^= hash >> 33;
        hash *= 0xff51afd7ed558ccdull;
        hash ^= hash >> 33;
        hash *= 0xc4ceb9fe1a85ec53ull;
        hash ^= hash >> 33;
        return hash;
    }

    template <typename TEnsureSupplied>
    LookupStatus Lookup(const std::uint8_t* stagedData,
                        std::size_t& stagedSupplied,
                        std::size_t sourceLength,
                        std::size_t destinationLength,
                        std::uint8_t* outputBuffer,
                        std::uint32_t& produced,
                        TEnsureSupplied&& ensureSupplied) {
        if (stagedSupplied == 0 || stagedSupplied > PrefixChunkBytes) {
            return LookupStatus::Miss;
        }
        const std::uint64_t prefixHash = HashPrefix(stagedData, stagedSupplied);
        Shard& shard = shards[prefixHash & (ShardCount - 1)];
        const std::size_t bucket = static_cast<std::size_t>(prefixHash >> 4) & (BucketCount - 1);
        std::lock_guard lock(shard.mutex);
        for (std::int16_t idx = shard.buckets[bucket]; idx >= 0; idx = shard.entries[idx].next) {
            Entry& entry = shard.entries[idx];
            if (entry.prefixHash != prefixHash || entry.compressed.size() > sourceLength) {
                continue;
            }
            const std::size_t headBytes = std::min(entry.compressed.size(), stagedSupplied);
            if (headBytes != 0 && std::memcmp(entry.compressed.data(), stagedData, headBytes) != 0) {
                continue;
            }
            bool matched = true;
            std::size_t compared = headBytes;
            while (compared < entry.compressed.size()) {
                if (compared >= stagedSupplied) {
                    const std::size_t target = std::min(entry.compressed.size(), stagedSupplied + PrefixChunkBytes);
                    if (!ensureSupplied(target)) {
                        return LookupStatus::ReadError;
                    }
                }
                const std::size_t nextLimit = std::min(entry.compressed.size(), stagedSupplied);
                const std::size_t span = nextLimit - compared;
                if (std::memcmp(entry.compressed.data() + compared, stagedData + compared, span) != 0) {
                    matched = false;
                    break;
                }
                compared = nextLimit;
            }
            if (!matched) {
                continue;
            }
            entry.referenced = true;
            if (entry.inflated.size() > destinationLength) {
                return LookupStatus::Miss;
            }
            if (!entry.inflated.empty()) {
                std::memcpy(outputBuffer, entry.inflated.data(), entry.inflated.size());
            }
            produced = static_cast<std::uint32_t>(entry.inflated.size());
            return LookupStatus::Hit;
        }
        return LookupStatus::Miss;
    }

    void Insert(const std::uint8_t* compressedData,
                std::size_t compressedLength,
                const std::uint8_t* inflatedData,
                std::size_t inflatedLength) {
        if (compressedLength == 0 || compressedLength > MaxRecordBytes || inflatedLength > MaxRecordBytes) {
            return;
        }
        const std::size_t prefixLength = std::min(compressedLength, PrefixChunkBytes);
        const std::uint64_t prefixHash = HashPrefix(compressedData, prefixLength);
        const std::size_t cost = compressedLength + inflatedLength;
        Shard& shard = shards[prefixHash & (ShardCount - 1)];
        const std::size_t bucket = static_cast<std::size_t>(prefixHash >> 4) & (BucketCount - 1);
        std::lock_guard lock(shard.mutex);
        for (std::int16_t idx = shard.buckets[bucket]; idx >= 0; idx = shard.entries[idx].next) {
            Entry& existing = shard.entries[idx];
            if (existing.prefixHash == prefixHash &&
                existing.compressed.size() == compressedLength &&
                existing.inflated.size() == inflatedLength &&
                std::memcmp(existing.compressed.data(), compressedData, compressedLength) == 0) {
                existing.referenced = true;
                return;
            }
        }
        while (!shard.clockQueue.empty() &&
               (shard.bytes + cost > MaxBytesPerShard || shard.clockQueue.size() >= MaxEntriesPerShard)) {
            const std::uint16_t victimIdx = shard.clockQueue.front();
            shard.clockQueue.pop_front();
            Entry& victim = shard.entries[victimIdx];
            if (victim.referenced) {
                victim.referenced = false;
                shard.clockQueue.push_back(victimIdx);
                continue;
            }
            const std::size_t victimBucket = static_cast<std::size_t>(victim.prefixHash >> 4) & (BucketCount - 1);
            std::int16_t prevIdx = -1;
            for (std::int16_t cur = shard.buckets[victimBucket]; cur >= 0; cur = shard.entries[cur].next) {
                if (cur == static_cast<std::int16_t>(victimIdx)) {
                    if (prevIdx < 0) {
                        shard.buckets[victimBucket] = victim.next;
                    } else {
                        shard.entries[prevIdx].next = victim.next;
                    }
                    break;
                }
                prevIdx = cur;
            }
            shard.bytes -= victim.compressed.size() + victim.inflated.size();
            std::vector<std::uint8_t>{}.swap(victim.compressed);
            std::vector<std::uint8_t>{}.swap(victim.inflated);
            victim.prefixHash = 0;
            victim.next = -1;
            shard.freeSlots.push_back(victimIdx);
        }
        std::uint16_t slotIdx = 0;
        if (!shard.freeSlots.empty()) {
            slotIdx = shard.freeSlots.back();
            shard.freeSlots.pop_back();
        } else {
            slotIdx = static_cast<std::uint16_t>(shard.entries.size());
            shard.entries.emplace_back();
        }
        Entry& entry = shard.entries[slotIdx];
        entry.prefixHash = prefixHash;
        entry.compressed.assign(compressedData, compressedData + compressedLength);
        entry.inflated.assign(inflatedData, inflatedData + inflatedLength);
        entry.referenced = false;
        entry.next = shard.buckets[bucket];
        shard.buckets[bucket] = static_cast<std::int16_t>(slotIdx);
        shard.clockQueue.push_back(slotIdx);
        shard.bytes += cost;
    }

    void Clear() {
        for (Shard& shard : shards) {
            std::lock_guard lock(shard.mutex);
            shard.buckets.fill(-1);
            shard.clockQueue.clear();
            shard.freeSlots.clear();
            shard.entries.clear();
            shard.bytes = 0;
        }
    }

private:
    struct Entry {
        std::uint64_t prefixHash = 0;
        std::vector<std::uint8_t> compressed;
        std::vector<std::uint8_t> inflated;
        std::int16_t next = -1;
        bool referenced = false;
    };

    struct Shard {
        std::mutex mutex;
        std::array<std::int16_t, BucketCount> buckets;
        std::vector<Entry> entries;
        std::deque<std::uint16_t> clockQueue;
        std::vector<std::uint16_t> freeSlots;
        std::size_t bytes = 0;

        Shard() { buckets.fill(-1); }
    };

    std::array<Shard, ShardCount> shards{};
};

}
