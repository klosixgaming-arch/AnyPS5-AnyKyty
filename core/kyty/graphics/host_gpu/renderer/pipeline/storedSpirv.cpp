#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreTypes.h"

#include "common/logging/log.h"

#include <fmt/format.h>
#include <xxhash.h>
#include <zstd.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <memory>

namespace Libs::Graphics {

namespace {

constexpr uint32_t SpirvMagic        = 0x07230203u;
constexpr uint32_t SpirvHeaderWords  = 5;
constexpr uint32_t OpEntryPoint      = 15;
constexpr uint32_t OpTypeInt         = 21;
constexpr uint32_t OpConstant        = 43;
constexpr uint32_t OpConstantNull    = 46;
constexpr uint32_t OpDecorate        = 71;
constexpr uint32_t OpSelect          = 169;
constexpr uint32_t OpINotEqual       = 171;
constexpr uint32_t OpBitwiseAnd      = 199;
constexpr uint32_t DecorationSet     = 34;
constexpr uint32_t ExecutionFragment = 4;

template <typename Visit>
bool ForEachInstruction(std::span<const uint32_t> code, Visit&& visit) {
	if (code.size() < SpirvHeaderWords || code[0] != SpirvMagic) return false;
	for (size_t at = SpirvHeaderWords; at < code.size();) {
		const uint32_t count = code[at] >> 16u;
		if (count == 0 || at + count > code.size()) return false;
		visit(at, code[at] & 0xffffu, count);
		at += count;
	}
	return true;
}

}

std::vector<uint32_t> FragmentStageSpirv(std::span<const uint32_t> code) {
	bool                fragment = false;
	std::vector<size_t> decorate_offsets;
	if (!ForEachInstruction(code, [&](size_t at, uint32_t opcode, uint32_t count) {
		    if (opcode == OpEntryPoint && count > 1 && code[at + 1] == ExecutionFragment) {
			    fragment = true;
		    } else if (opcode == OpDecorate && count == 4 && code[at + 2] == DecorationSet &&
		               code[at + 3] == PreRasterizationDescriptorSet) {
			    decorate_offsets.push_back(at + 3);
		    }
	    }) ||
	    !fragment) {
		return {};
	}
	std::vector<uint32_t> moved(code.begin(), code.end());
	for (const size_t offset: decorate_offsets) {
		moved[offset] = FragmentDescriptorSet;
	}
	return moved;
}

namespace {

constexpr uint32_t CachedBoundLimit = 131072u;

struct ActiveMaskScratch {
	struct BinaryOperands {
		uint32_t first  = 0;
		uint32_t second = 0;
	};
	struct SelectInfo {
		uint32_t condition = 0;
		uint32_t on_true   = 0;
	};

	std::vector<uint32_t>                    nonzero_of;
	std::vector<uint32_t>                    nonzero_gen;
	std::vector<SelectInfo>                  select_def;
	std::vector<uint32_t>                    select_gen;
	std::vector<BinaryOperands>              and_def;
	std::vector<uint32_t>                    and_gen;
	std::vector<std::pair<size_t, uint32_t>> matches;
	uint32_t                                 gen = 0;

	void Prepare(uint32_t bound) {
		matches.clear();
		if (nonzero_of.size() < bound) {
			nonzero_of.resize(bound);
			nonzero_gen.resize(bound, 0u);
			select_def.resize(bound);
			select_gen.resize(bound, 0u);
			and_def.resize(bound);
			and_gen.resize(bound, 0u);
		}
		if (++gen == 0u) {
			std::fill(nonzero_gen.begin(), nonzero_gen.end(), 0u);
			std::fill(select_gen.begin(), select_gen.end(), 0u);
			std::fill(and_gen.begin(), and_gen.end(), 0u);
			gen = 1u;
		}
	}
};

}

std::vector<uint32_t> SimplifyRedundantActiveMaskSelectSpirv(std::span<const uint32_t> code) {
	if (code.size() < SpirvHeaderWords || code[0] != SpirvMagic) return {};
	const uint32_t bound = code[3];
	if (bound == 0 || bound > (1u << 24u)) return {};

	ActiveMaskScratch local_scratch;
	auto&             scratch = [&]() -> ActiveMaskScratch& {
		if (bound <= CachedBoundLimit) {
			thread_local ActiveMaskScratch cached;
			return cached;
		}
		return local_scratch;
	}();
	scratch.Prepare(bound);
	const uint32_t gen         = scratch.gen;
	auto&          nonzero_of  = scratch.nonzero_of;
	auto&          nonzero_gen = scratch.nonzero_gen;
	auto&          select_def  = scratch.select_def;
	auto&          select_gen  = scratch.select_gen;
	auto&          and_def     = scratch.and_def;
	auto&          and_gen     = scratch.and_gen;
	auto&          matches     = scratch.matches;

	uint32_t                 u32_type = 0;
	std::array<uint32_t, 4>  zero_ids {};
	size_t                   zero_count = 0;
	std::vector<uint32_t>    zero_overflow;
	const auto is_zero_id = [&](uint32_t id) {
		for (size_t i = 0; i < zero_count; ++i) {
			if (zero_ids[i] == id) return true;
		}
		for (const uint32_t extra: zero_overflow) {
			if (extra == id) return true;
		}
		return false;
	};
	const auto add_zero_id = [&](uint32_t id) {
		if (is_zero_id(id)) return;
		if (zero_count < zero_ids.size()) {
			zero_ids[zero_count++] = id;
		} else {
			zero_overflow.push_back(id);
		}
	};

	const bool valid = ForEachInstruction(code, [&](size_t at, uint32_t opcode, uint32_t count) {
		if (opcode == OpTypeInt && count == 4 && code[at + 2] == 32 && code[at + 3] == 0) {
			if (u32_type == 0) u32_type = code[at + 1];
			return;
		}
		if (u32_type == 0) return;
		if (opcode == OpConstant && count == 4 && code[at + 1] == u32_type && code[at + 3] == 0) {
			const uint32_t id = code[at + 2];
			if (id < bound) add_zero_id(id);
			return;
		}
		if (opcode == OpConstantNull && count == 3 && code[at + 1] == u32_type) {
			const uint32_t id = code[at + 2];
			if (id < bound) add_zero_id(id);
			return;
		}
		if (opcode == OpINotEqual && count == 5) {
			const uint32_t id = code[at + 2];
			const uint32_t a  = code[at + 3];
			const uint32_t b  = code[at + 4];
			if (id < bound && a < bound && b < bound) {
				if (is_zero_id(a) && !is_zero_id(b)) {
					nonzero_of[id]  = b;
					nonzero_gen[id] = gen;
				} else if (is_zero_id(b) && !is_zero_id(a)) {
					nonzero_of[id]  = a;
					nonzero_gen[id] = gen;
				}
			}
			return;
		}
		if (opcode == OpBitwiseAnd && count == 5 && code[at + 1] == u32_type) {
			const uint32_t id = code[at + 2];
			const uint32_t a  = code[at + 3];
			const uint32_t b  = code[at + 4];
			if (id < bound && a < bound && b < bound) {
				and_def[id] = {a, b};
				and_gen[id] = gen;
			}
			return;
		}
		if (opcode == OpSelect && count == 6 && code[at + 1] == u32_type) {
			const uint32_t id   = code[at + 2];
			const uint32_t cond = code[at + 3];
			const uint32_t obj1 = code[at + 4];
			const uint32_t obj2 = code[at + 5];
			if (id >= bound || cond >= bound || obj1 >= bound || obj2 >= bound) return;
			if (obj2 != 0 && nonzero_gen[cond] == gen && nonzero_of[cond] == obj2 && and_gen[obj1] == gen) {
				const auto& ab   = and_def[obj1];
				uint32_t    mask = 0;
				if (ab.first == obj2) {
					mask = ab.second;
				} else if (ab.second == obj2) {
					mask = ab.first;
				}
				if (mask != 0 && mask < bound) {
					if (select_gen[mask] == gen && select_def[mask].condition == cond &&
					    select_def[mask].on_true != 0) {
						mask = select_def[mask].on_true;
					}
					matches.emplace_back(at, mask);
					and_def[id] = {obj2, mask};
					and_gen[id] = gen;
					return;
				}
			}
			select_def[id] = {cond, obj1};
			select_gen[id] = gen;
		}
	});
	if (!valid || matches.empty()) return {};

	std::vector<uint32_t> rewritten;
	rewritten.reserve(code.size() - matches.size());
	size_t copy_pos = 0;
	for (const auto& [match_at, mask]: matches) {
		rewritten.insert(rewritten.end(), code.begin() + static_cast<std::ptrdiff_t>(copy_pos),
		                 code.begin() + static_cast<std::ptrdiff_t>(match_at));
		rewritten.push_back((5u << 16u) | OpBitwiseAnd);
		rewritten.push_back(u32_type);
		rewritten.push_back(code[match_at + 2]);
		rewritten.push_back(code[match_at + 5]);
		rewritten.push_back(mask);
		copy_pos = match_at + 6u;
	}
	rewritten.insert(rewritten.end(), code.begin() + static_cast<std::ptrdiff_t>(copy_pos), code.end());
	return rewritten;
}

bool SplitDescriptorSets(const GraphicContext& graphics) {
	return graphics.pipeline_library_enabled;
}

vk::ShaderModule CompileStageSPV(std::span<const uint32_t> code, vk::Device device, bool split) {
	const auto                    simplified = SimplifyRedundantActiveMaskSelectSpirv(code);
	const std::span<const uint32_t> active = simplified.empty() ? code : std::span<const uint32_t>(simplified);
	if (!split) return CompileSPV(active, device);
	const auto fragment = FragmentStageSpirv(active);
	return CompileSPV(fragment.empty() ? active : std::span<const uint32_t>(fragment), device);
}

namespace {

#if defined(_WIN32)
bool OverlappedIo(void* raw_handle, uint64_t offset, void* data, size_t size, bool write) {
	if (size == 0u) return true;
	const auto handle = static_cast<HANDLE>(raw_handle);
	if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return false;
	const HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (event == nullptr) return false;
	struct EventGuard {
		HANDLE h;
		~EventGuard() { CloseHandle(h); }
	} guard {event};
	auto* bytes = static_cast<uint8_t*>(data);
	for (size_t done = 0; done < size;) {
		if (done != 0 && !ResetEvent(event)) return false;
		const uint64_t pos   = offset + done;
		const DWORD    chunk = static_cast<DWORD>(std::min<size_t>(size - done, 0x40000000u));
		OVERLAPPED     ov {};
		ov.Offset     = static_cast<DWORD>(pos & 0xffffffffu);
		ov.OffsetHigh = static_cast<DWORD>(pos >> 32u);
		ov.hEvent     = event;
		DWORD transferred = 0;
		const BOOL ok = write ? WriteFile(handle, bytes + done, chunk, nullptr, &ov)
		                      : ReadFile(handle, bytes + done, chunk, nullptr, &ov);
		if (!ok && GetLastError() != ERROR_IO_PENDING) return false;
		if (!GetOverlappedResult(handle, &ov, &transferred, TRUE)) return false;
		if (transferred == 0) return false;
		done += static_cast<size_t>(transferred);
	}
	return true;
}
#endif

}

#if defined(_WIN32)
std::shared_ptr<const StoreFile> StoreFile::Open(const std::filesystem::path& path) {
	const HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ,
	                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
	                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
	if (handle == INVALID_HANDLE_VALUE) return nullptr;
	return std::make_shared<StoreFile>(static_cast<void*>(handle));
}

StoreFile::~StoreFile() {
	if (m_handle != nullptr && m_handle != INVALID_HANDLE_VALUE) {
		CloseHandle(static_cast<HANDLE>(m_handle));
		m_handle = nullptr;
	}
}

bool StoreFile::Read(uint64_t offset, std::span<uint8_t> bytes) const {
	return OverlappedIo(m_handle, offset, bytes.data(), bytes.size(), false);
}
#else
std::shared_ptr<const StoreFile> StoreFile::Open(const std::filesystem::path& path) {
	const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0) return nullptr;
	return std::make_shared<StoreFile>(fd);
}

StoreFile::~StoreFile() {
	if (m_fd >= 0) {
		close(m_fd);
		m_fd = -1;
	}
}

bool StoreFile::Read(uint64_t offset, std::span<uint8_t> bytes) const {
	if (m_fd < 0) return false;
	for (size_t done = 0; done < bytes.size();) {
		const auto read = pread(m_fd, bytes.data() + done, bytes.size() - done, static_cast<off_t>(offset + done));
		if (read < 0 && errno == EINTR) continue;
		if (read <= 0) return false;
		done += static_cast<size_t>(read);
	}
	return true;
}
#endif

namespace {

constexpr uint64_t SpillAlignment = 4096;

struct ZstdDCtxDeleter {
	void operator()(ZSTD_DCtx* ctx) const noexcept { ZSTD_freeDCtx(ctx); }
};

struct ZstdCCtxDeleter {
	void operator()(ZSTD_CCtx* ctx) const noexcept { ZSTD_freeCCtx(ctx); }
};

bool DecodeSpilled(std::span<const uint8_t> frame, uint64_t checksum, bool, std::vector<uint32_t>& spirv) {
	if (XXH3_64bits(frame.data(), frame.size()) != checksum) return false;
	const auto size = ZSTD_getFrameContentSize(frame.data(), frame.size());
	if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size % sizeof(uint32_t) != 0) return false;
	spirv.resize(size / sizeof(uint32_t));
	thread_local std::unique_ptr<ZSTD_DCtx, ZstdDCtxDeleter> dctx(ZSTD_createDCtx());
	const auto written = dctx != nullptr
	                         ? ZSTD_decompressDCtx(dctx.get(), spirv.data(), size, frame.data(), frame.size())
	                         : ZSTD_decompress(spirv.data(), size, frame.data(), frame.size());
	return !ZSTD_isError(written) && written == size;
}

}

#if defined(__linux__)
std::shared_ptr<SpirvSpill> SpirvSpill::Open(const std::filesystem::path& directory) {
	const int fd = open(directory.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
	if (fd < 0) return nullptr;
	return std::make_shared<SpirvSpill>(fd);
}

SpirvSpill::~SpirvSpill() {
	if (m_fd >= 0) close(m_fd);
}

std::shared_ptr<StoredSpirv> SpirvSpill::Keep(std::span<const uint32_t> spirv, bool split) {
	if (spirv.empty()) return nullptr;
	std::vector<uint8_t> frame(ZSTD_compressBound(spirv.size_bytes()));
	thread_local std::unique_ptr<ZSTD_CCtx, ZstdCCtxDeleter> cctx(ZSTD_createCCtx());
	const auto size =
	    cctx != nullptr
	        ? ZSTD_compressCCtx(cctx.get(), frame.data(), frame.size(), spirv.data(), spirv.size_bytes(), 1)
	        : ZSTD_compress(frame.data(), frame.size(), spirv.data(), spirv.size_bytes(), 1);
	if (ZSTD_isError(size) || size > UINT32_MAX) return nullptr;
	const auto reserved = (size + SpillAlignment - 1) / SpillAlignment * SpillAlignment;
	const auto offset   = m_end.fetch_add(reserved, std::memory_order_relaxed);
	for (size_t done = 0; done < size;) {
		const auto written = pwrite(m_fd, frame.data() + done, size - done, static_cast<off_t>(offset + done));
		if (written < 0 && errno == EINTR) continue;
		if (written <= 0) return nullptr;
		done += static_cast<size_t>(written);
	}
	static_cast<void>(sync_file_range(m_fd, static_cast<off_t>(offset), static_cast<off_t>(size),
	                                  SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER));
	static_cast<void>(posix_fadvise(m_fd, static_cast<off_t>(offset), static_cast<off_t>(reserved), POSIX_FADV_DONTNEED));
	return std::make_shared<StoredSpirv>(shared_from_this(), offset, static_cast<uint32_t>(size),
	                                     XXH3_64bits(frame.data(), size), &DecodeSpilled, split);
}

bool SpirvSpill::Read(uint64_t offset, std::span<uint8_t> bytes) const {
	for (size_t done = 0; done < bytes.size();) {
		const auto read = pread(m_fd, bytes.data() + done, bytes.size() - done, static_cast<off_t>(offset + done));
		if (read < 0 && errno == EINTR) continue;
		if (read <= 0) return false;
		done += static_cast<size_t>(read);
	}
	const auto reserved = (bytes.size() + SpillAlignment - 1) / SpillAlignment * SpillAlignment;
	static_cast<void>(posix_fadvise(m_fd, static_cast<off_t>(offset), static_cast<off_t>(reserved), POSIX_FADV_DONTNEED));
	return true;
}
#elif defined(_WIN32)
std::shared_ptr<SpirvSpill> SpirvSpill::Open(const std::filesystem::path& directory) {
	if (directory.empty()) return nullptr;
	static std::atomic<uint64_t> sequence {0};
	const auto                   pid = static_cast<uint64_t>(GetCurrentProcessId());
	std::error_code              ec;
	if (!std::filesystem::is_directory(directory, ec)) {
		return nullptr;
	}
	for (uint32_t attempt = 0; attempt < 16u; ++attempt) {
		const auto id   = sequence.fetch_add(1u, std::memory_order_relaxed);
		const auto tick = static_cast<uint64_t>(GetTickCount64());
		const auto path = directory / fmt::format("kyty-spirv-spill-{}-{}-{}.tmp", pid, tick, id);
		const HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
		                                  FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED,
		                                  nullptr);
		if (handle != INVALID_HANDLE_VALUE) {
			return std::make_shared<SpirvSpill>(static_cast<void*>(handle));
		}
		if (GetLastError() != ERROR_FILE_EXISTS) {
			return nullptr;
		}
	}
	return nullptr;
}

SpirvSpill::~SpirvSpill() {
	if (m_handle != nullptr && m_handle != INVALID_HANDLE_VALUE) {
		CloseHandle(static_cast<HANDLE>(m_handle));
		m_handle = nullptr;
	}
}

std::shared_ptr<StoredSpirv> SpirvSpill::Keep(std::span<const uint32_t> spirv, bool split) {
	if (spirv.empty() || m_handle == nullptr || m_handle == INVALID_HANDLE_VALUE) return nullptr;
	std::vector<uint8_t> frame(ZSTD_compressBound(spirv.size_bytes()));
	thread_local std::unique_ptr<ZSTD_CCtx, ZstdCCtxDeleter> cctx(ZSTD_createCCtx());
	const auto size =
	    cctx != nullptr
	        ? ZSTD_compressCCtx(cctx.get(), frame.data(), frame.size(), spirv.data(), spirv.size_bytes(), 1)
	        : ZSTD_compress(frame.data(), frame.size(), spirv.data(), spirv.size_bytes(), 1);
	if (ZSTD_isError(size) || size > UINT32_MAX) return nullptr;
	const auto reserved = (size + SpillAlignment - 1) / SpillAlignment * SpillAlignment;
	const auto offset   = m_end.fetch_add(reserved, std::memory_order_relaxed);
	if (!OverlappedIo(m_handle, offset, frame.data(), size, true)) {
		return nullptr;
	}
	return std::make_shared<StoredSpirv>(shared_from_this(), offset, static_cast<uint32_t>(size),
	                                     XXH3_64bits(frame.data(), size), &DecodeSpilled, split);
}

bool SpirvSpill::Read(uint64_t offset, std::span<uint8_t> bytes) const {
	return OverlappedIo(m_handle, offset, bytes.data(), bytes.size(), false);
}
#else
std::shared_ptr<SpirvSpill> SpirvSpill::Open(const std::filesystem::path&) {
	return nullptr;
}

SpirvSpill::~SpirvSpill() = default;

std::shared_ptr<StoredSpirv> SpirvSpill::Keep(std::span<const uint32_t>, bool) {
	return nullptr;
}

bool SpirvSpill::Read(uint64_t, std::span<uint8_t>) const {
	return false;
}
#endif

vk::ShaderModule StoredSpirv::Acquire(vk::Device device) {
	std::scoped_lock lock(m_mutex);
	if (m_users != 0) {
		m_users++;
		return m_module;
	}
	std::vector<uint8_t>  frame(m_size);
	std::vector<uint32_t> spirv;
	const bool read = m_spill != nullptr ? m_spill->Read(m_offset, frame) : m_file != nullptr && m_file->Read(m_offset, frame);
	if (m_decode == nullptr || !read || !m_decode(frame, m_checksum, m_plain, spirv)) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: the stored module at offset {} could not be read again from the shader store\n", m_offset));
		return nullptr;
	}
	m_module = CompileStageSPV(spirv, device, m_split);
	if (m_module) m_users = 1;
	return m_module;
}

void StoredSpirv::Release(vk::Device device) {
	std::scoped_lock lock(m_mutex);
	if (m_users == 0 || --m_users != 0) return;
	device.destroyShaderModule(m_module, nullptr);
	m_module = nullptr;
}

uint32_t StoredSpirv::Users() const {
	std::scoped_lock lock(m_mutex);
	return m_users;
}

bool HasShaderModule(const ShaderModule& module) {
	return module.module || module.stored != nullptr;
}

vk::ShaderModule AcquireShaderModule(vk::Device device, const ShaderModule& module) {
	if (module.module || module.stored == nullptr) return module.module;
	return module.stored->Acquire(device);
}

void ReleaseShaderModule(vk::Device device, const ShaderModule& module) {
	if (!module.module && module.stored != nullptr) module.stored->Release(device);
}

}
