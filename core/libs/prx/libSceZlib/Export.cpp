#include "prx/libSceZlib/include/Api.hpp"
#include "prx/libSceZlib/include/InflateCache.hpp"
#include "prx/libc/include/General.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/general/VabiMacros.hpp"
#include "prx/libkernel/Time/include/TimedWait.hpp"
#include "zlib.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {

static_assert(sizeof(std::uint32_t) == 4 && sizeof(std::uint64_t) == 8 && sizeof(std::int32_t) == 4);

constexpr std::int32_t NOT_FOUND = static_cast<std::int32_t>(0x81120002);
constexpr std::int32_t NOT_INITIALIZED = static_cast<std::int32_t>(0x81120032);
constexpr std::int32_t ALREADY_INITIALIZED = static_cast<std::int32_t>(0x81120033);
constexpr std::int32_t TIMED_OUT = static_cast<std::int32_t>(0x81120027);
constexpr std::int32_t NO_SPACE = static_cast<std::int32_t>(0x8112001C);
constexpr std::int32_t INVALID_ARGUMENT = static_cast<std::int32_t>(0x81120016);
constexpr std::int32_t FATAL = static_cast<std::int32_t>(0x811200FF);

struct InflateResult {
    std::uint32_t produced;
    std::int32_t status;
};

struct InflateDecoder {
    z_stream stream{};
    bool active = false;
    std::array<Bytef, 16384> inputBuffer{};
    std::array<Bytef, 65536> outputBuffer{};
    std::vector<Bytef> stagingBuffer{};

    ~InflateDecoder() { Destroy(); }

    z_stream& Acquire() {
        stream.next_in = nullptr;
        stream.avail_in = 0;
        stream.next_out = nullptr;
        stream.avail_out = 0;
        if (!active) {
            stream.zalloc = nullptr;
            stream.zfree = nullptr;
            stream.opaque = nullptr;
            if (inflateInit(&stream) != Z_OK) {
                stream = {};
                throw std::runtime_error("sceZlibInflate: decoder initialization failed");
            }
            active = true;
        } else if (inflateReset(&stream) != Z_OK) {
            inflateEnd(&stream);
            stream = {};
            if (inflateInit(&stream) != Z_OK) {
                active = false;
                stream = {};
                throw std::runtime_error("sceZlibInflate: decoder initialization failed");
            }
        }
        return stream;
    }

    void Destroy() {
        stagingBuffer.clear();
        stagingBuffer.shrink_to_fit();
        if (!active) return;
        inflateEnd(&stream);
        active = false;
        stream = {};
    }
};

struct CompletedQueue {
    std::vector<std::uint64_t> entries;
    std::size_t head = 0;
    std::size_t count = 0;

    bool Empty() const { return count == 0; }

    std::uint64_t Front() const { return entries[head]; }

    void PushBack(std::uint64_t id) {
        if (count == entries.size()) {
            const std::size_t newCapacity = entries.empty() ? 64 : entries.size() * 2;
            std::vector<std::uint64_t> grown(newCapacity);
            if (count != 0) {
                const std::size_t tail = entries.size() - head;
                const std::size_t first = std::min(count, tail);
                std::copy_n(entries.data() + head, first, grown.data());
                if (count > first) {
                    std::copy_n(entries.data(), count - first, grown.data() + first);
                }
            }
            entries = std::move(grown);
            head = 0;
        }
        const std::size_t mask = entries.size() - 1;
        entries[(head + count) & mask] = id;
        ++count;
    }

    void PopBack() { --count; }

    void PopFront() {
        if (count == 0) return;
        head = (head + 1) & (entries.size() - 1);
        --count;
        if (count == 0) head = 0;
    }

    void Clear() {
        head = 0;
        count = 0;
    }
};

std::mutex serviceMutex;
bool initialized = false;
std::uint64_t nextId = 1;
std::uint64_t resultsBaseId = 1;
std::uint64_t session = 0;
std::vector<InflateResult> results;
CompletedQueue completed;
InflateDecoder decoder;
LibSceZlib::InflateCache inflateCache;
TimedWait::Condition completion;

} // namespace

extern "C" {

std::int32_t APS5_VABI sceZlibInitialize(const void* buffer, std::uint64_t length) {
    std::lock_guard lock(serviceMutex);
    if (initialized) return ALREADY_INITIALIZED;
    if ((buffer == nullptr) != (length == 0)) return INVALID_ARGUMENT;
    if (buffer) throw std::runtime_error("sceZlibInitialize: work memory registration is not implemented");
    resultsBaseId = nextId;
    initialized = true;
    return 0;
}

std::int32_t APS5_VABI sceZlibFinalize() {
    std::lock_guard lock(serviceMutex);
    if (!initialized) return NOT_INITIALIZED;
    results.clear();
    resultsBaseId = nextId;
    completed.Clear();
    decoder.Destroy();
    inflateCache.Clear();
    initialized = false;
    ++session;
    completion.NotifyAll();
    return 0;
}

std::int32_t APS5_VABI sceZlibInflate(const void* source, std::uint32_t sourceLength, void* destination, std::uint32_t destinationLength, std::uint64_t* requestId) {
    std::lock_guard lock(serviceMutex);
    if (!initialized) return NOT_INITIALIZED;
    if (!source || !sourceLength || !destination || !requestId || !destinationLength ||
        destinationLength > 65536 || destinationLength % 2048 != 0) return INVALID_ARGUMENT;
    if (reinterpret_cast<std::uintptr_t>(destination) % 2048 != 0) return INVALID_ARGUMENT;
    if (nextId == std::numeric_limits<std::uint64_t>::max()) throw std::runtime_error("sceZlibInflate: request IDs exhausted");
    const auto sourceAddress = reinterpret_cast<std::uintptr_t>(source);
    if (sourceLength > std::numeric_limits<std::uintptr_t>::max() - sourceAddress) return INVALID_ARGUMENT;
    const auto maxStaging = std::min<std::uint32_t>(sourceLength, LibSceZlib::InflateCache::MaxRecordBytes);
    decoder.stagingBuffer.resize(maxStaging);
    auto copyGuestTo = [&](Bytef* dst, std::uint32_t offset, std::uint32_t count) -> bool {
        const int savedErrno = errno;
        const bool copied = GuestCopyIn_nid_no_patch(dst, reinterpret_cast<const void*>(sourceAddress + offset), count);
        errno = savedErrno;
        return copied;
    };
    const auto firstChunk = std::min<std::uint32_t>(sourceLength, LibSceZlib::InflateCache::PrefixChunkBytes);
    if (!copyGuestTo(decoder.stagingBuffer.data(), 0, firstChunk)) {
        return INVALID_ARGUMENT;
    }
    std::size_t stagedSupplied = firstChunk;
    std::uint32_t produced = 0;
    std::int32_t status = FATAL;
    const auto lookupStatus = inflateCache.Lookup(
        decoder.stagingBuffer.data(), stagedSupplied, sourceLength, destinationLength,
        decoder.outputBuffer.data(), produced, [&](std::size_t needed) {
            while (stagedSupplied < needed) {
                const auto chunk = static_cast<std::uint32_t>(
                    std::min<std::size_t>(needed - stagedSupplied, decoder.inputBuffer.size()));
                if (!copyGuestTo(decoder.stagingBuffer.data() + stagedSupplied,
                                 static_cast<std::uint32_t>(stagedSupplied), chunk)) {
                    return false;
                }
                stagedSupplied += chunk;
            }
            return true;
        });
    if (lookupStatus == LibSceZlib::InflateCache::LookupStatus::ReadError) {
        return INVALID_ARGUMENT;
    }
    if (lookupStatus == LibSceZlib::InflateCache::LookupStatus::Hit) {
        status = 0;
    } else {
        z_stream& stream = decoder.Acquire();
        stream.next_out = decoder.outputBuffer.data();
        stream.avail_out = destinationLength;
        std::size_t stagedConsumed = 0;
        std::uint32_t supplied = 0;
        bool invalidInput = false;
        auto supplyNext = [&]() -> bool {
            if (stagedConsumed < stagedSupplied) {
                const auto chunk = static_cast<std::uint32_t>(
                    std::min<std::size_t>(stagedSupplied - stagedConsumed, decoder.inputBuffer.size()));
                stream.next_in = decoder.stagingBuffer.data() + stagedConsumed;
                stream.avail_in = chunk;
                stagedConsumed += chunk;
                supplied += chunk;
                return true;
            }
            if (supplied < sourceLength) {
                const auto chunk = std::min<std::uint32_t>(sourceLength - supplied, decoder.inputBuffer.size());
                Bytef* target = (supplied + chunk <= decoder.stagingBuffer.size())
                    ? (decoder.stagingBuffer.data() + supplied)
                    : decoder.inputBuffer.data();
                if (!copyGuestTo(target, supplied, chunk)) {
                    invalidInput = true;
                    return false;
                }
                if (target != decoder.inputBuffer.data()) {
                    stagedSupplied += chunk;
                    stagedConsumed += chunk;
                }
                stream.next_in = target;
                stream.avail_in = chunk;
                supplied += chunk;
                return true;
            }
            return true;
        };
        int decoded = Z_BUF_ERROR;
        for (;;) {
            if (stream.avail_in == 0 && supplied < sourceLength && !supplyNext()) {
                break;
            }
            const auto previousInput = stream.total_in;
            const auto previousOutput = stream.total_out;
            const int flush = (supplied == sourceLength) ? Z_FINISH : Z_NO_FLUSH;
            decoded = inflate(&stream, flush);
            if (decoded == Z_STREAM_END) break;
            if (decoded != Z_OK && decoded != Z_BUF_ERROR) break;
            if (stream.avail_out == 0) break;
            if (stream.total_in == previousInput && stream.total_out == previousOutput) break;
        }
        produced = static_cast<std::uint32_t>(stream.total_out);
        if (decoded == Z_STREAM_END) {
            status = 0;
        } else if ((decoded == Z_OK || decoded == Z_BUF_ERROR) && stream.avail_out == 0) {
            Bytef scratch = 0;
            stream.next_out = &scratch;
            stream.avail_out = 1;
            status = FATAL;
            for (;;) {
                const auto previousProbeIn = stream.total_in;
                const int probeDecoded = inflate(&stream, supplied == sourceLength ? Z_FINISH : Z_NO_FLUSH);
                if (stream.avail_out == 0) { status = NO_SPACE; break; }
                if (probeDecoded == Z_STREAM_END) { status = 0; break; }
                if (probeDecoded != Z_OK && probeDecoded != Z_BUF_ERROR) break;
                if (stream.avail_in == 0 && supplied < sourceLength) {
                    if (!supplyNext()) break;
                } else if (stream.total_in == previousProbeIn) {
                    break;
                }
            }
        } else {
            status = FATAL;
        }
        if (invalidInput) return INVALID_ARGUMENT;
        if (status == 0 && stream.total_in > 0 && stream.total_in <= decoder.stagingBuffer.size() &&
            produced <= LibSceZlib::InflateCache::MaxRecordBytes) {
            inflateCache.Insert(decoder.stagingBuffer.data(), static_cast<std::size_t>(stream.total_in),
                                decoder.outputBuffer.data(), produced);
        }
    }
    const auto idAddress = reinterpret_cast<std::uintptr_t>(requestId);
    if (sizeof(*requestId) > std::numeric_limits<std::uintptr_t>::max() - idAddress) return INVALID_ARGUMENT;
    const int savedErrno = errno;
    const GuestArena::HostWrite guardId(requestId, sizeof(*requestId));
    const bool writableId = guardId.Open() && GuestWritable_nid_no_patch(requestId, sizeof(*requestId));
    errno = savedErrno;
    if (!writableId) return INVALID_ARGUMENT;
    const bool copiedOutput = GuestCopyOut_nid_no_patch(destination, decoder.outputBuffer.data(), produced);
    errno = savedErrno;
    if (!copiedOutput) return INVALID_ARGUMENT;
    const std::uint64_t id = nextId;
    results.push_back(InflateResult{produced, status});
    bool pushedCompleted = false;
    const auto discard = [&] {
        if (pushedCompleted) completed.PopBack();
        results.pop_back();
    };
    const int savedIdErrno = errno;
    bool copiedId;
    try {
        completed.PushBack(id);
        pushedCompleted = true;
        copiedId = GuestCopyOut_nid_no_patch(requestId, &id, sizeof(id));
    } catch (...) {
        discard();
        errno = savedIdErrno;
        throw;
    }
    errno = savedIdErrno;
    if (!copiedId) {
        discard();
        return INVALID_ARGUMENT;
    }
    ++nextId;
    completion.NotifyOne();
    return 0;
}

std::int32_t APS5_VABI sceZlibWaitForDone(std::uint64_t* requestId, std::uint32_t* timeout) {
    std::unique_lock lock(serviceMutex);
    if (!initialized) return NOT_INITIALIZED;
    if (!requestId) return INVALID_ARGUMENT;
    std::uint32_t timeoutMicros = 0;
    if (timeout) {
        const int savedErrno = errno;
        const bool copied = GuestCopyIn_nid_no_patch(&timeoutMicros, timeout, sizeof(timeoutMicros));
        errno = savedErrno;
        if (!copied) return INVALID_ARGUMENT;
    }
    const std::uint64_t waitSession = session;
    const auto finished = [waitSession] { return !completed.Empty() || session != waitSession; };
    if (!timeout) completion.Wait(lock, finished);
    else if (!completion.WaitUntil(lock, TimedWait::DeadlineNanos(timeoutMicros), finished)) return TIMED_OUT;
    if (session != waitSession) throw std::runtime_error("sceZlibWaitForDone: finalization during a wait semantics unknown");
    const int savedErrno = errno;
    const GuestArena::HostWrite guard(requestId, sizeof(*requestId));
    const std::uint64_t finishedId = completed.Front();
    const bool copied = guard.Open() && GuestWritable_nid_no_patch(requestId, sizeof(*requestId)) &&
        GuestCopyOut_nid_no_patch(requestId, &finishedId, sizeof(*requestId));
    errno = savedErrno;
    if (!copied) {
        completion.NotifyOne();
        return INVALID_ARGUMENT;
    }
    completed.PopFront();
    return 0;
}

std::int32_t APS5_VABI sceZlibGetResult(std::uint64_t requestId, std::uint32_t* destinationLength, std::int32_t* status) {
    std::lock_guard lock(serviceMutex);
    if (!initialized) return NOT_INITIALIZED;
    if (!destinationLength || !status) return INVALID_ARGUMENT;
    if (requestId < resultsBaseId || requestId - resultsBaseId >= results.size()) return NOT_FOUND;
    const auto& entry = results[static_cast<std::size_t>(requestId - resultsBaseId)];
    const int savedErrno = errno;
    const GuestArena::HostWrite guardLength(destinationLength, sizeof(entry.produced));
    const GuestArena::HostWrite guardStatus(status, sizeof(entry.status));
    if (!guardLength.Open() || !guardStatus.Open() ||
        !GuestWritable_nid_no_patch(destinationLength, sizeof(entry.produced)) ||
        !GuestWritable_nid_no_patch(status, sizeof(entry.status))) {
        errno = savedErrno;
        return INVALID_ARGUMENT;
    }
    const bool copiedLength = GuestCopyOut_nid_no_patch(destinationLength, &entry.produced, sizeof(entry.produced));
    const bool copiedStatus = GuestCopyOut_nid_no_patch(status, &entry.status, sizeof(entry.status));
    errno = savedErrno;
    if (!copiedLength || !copiedStatus) return INVALID_ARGUMENT;
    return 0;
}

}
