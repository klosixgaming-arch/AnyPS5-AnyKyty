#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/storedSpirv.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <mutex>
#include <ranges>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <xxhash.h>
#if defined(ANYPS5_KYTY)
#include <fstream>
#include "kytyShaderStoreStamp.h"

#include <cstdlib>
#endif
#include <zstd.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace Libs::Graphics {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

constexpr uint64_t StructuredJumpTablesStampMask = 0x534a5431ull;

#if defined(ANYPS5_KYTY)
uint64_t ShaderStoreBuildStamp() {
	static const uint64_t stamp = [] {
		if (const char* value = std::getenv("KYTY_SHADER_CACHE_STAMP"); value != nullptr) {
			char*      end    = nullptr;
			const auto parsed = std::strtoull(value, &end, 0);
			if (end != value && *end == '\0') {
				return static_cast<uint64_t>(parsed);
			}
		}
		return static_cast<uint64_t>(KYTY_SHADER_STORE_STAMP);
	}();
	return stamp ^ (ShaderRecompiler::StructuredJumpTablesEnabled() ? StructuredJumpTablesStampMask : 0ull);
}
#else
uint64_t ShaderStoreBuildStamp() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	std::array<wchar_t, 32768> name {};
	GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
	const std::filesystem::path path = name.data();
#elif defined(__APPLE__)
	std::array<char, 4096> name {};
	auto size = static_cast<uint32_t>(name.size());
	_NSGetExecutablePath(name.data(), &size);
	const std::filesystem::path path = name.data();
#else
	const std::filesystem::path path = "/proc/self/exe";
#endif
	std::error_code error;
	const auto      time  = std::filesystem::last_write_time(path, error).time_since_epoch().count();
	const uint64_t  stamp = error ? 0ull : static_cast<uint64_t>(time);
	return stamp ^ (ShaderRecompiler::StructuredJumpTablesEnabled() ? StructuredJumpTablesStampMask : 0ull);
}
#endif

std::string StoreMismatch(std::span<const uint8_t> bytes, std::span<const uint8_t> header, uint64_t current_stamp) {
	uint64_t stamp = 0;
	if (ReadStoreHeaderStamp(bytes, stamp) && stamp != current_stamp) {
		return fmt::format("it was written by another build (stamp {:016x}, this build {:016x})", stamp,
		                   current_stamp);
	}
	if (bytes.size() < header.size()) {
		return fmt::format("its header is truncated ({} of {} bytes)", bytes.size(), header.size());
	}
	std::string diff;
	if (FormatStoreHeaderDiff(bytes.first(header.size()), header, diff) && !diff.empty()) {
		return fmt::format("header profile differs: {}", diff);
	}
	return "its header was written for another device, other shader settings or another store layout";
}

std::filesystem::path SelectShaderStorePath(const std::filesystem::path& path, std::span<const uint8_t> header,
                                            uint64_t current_stamp) {
	static_cast<void>(current_stamp);
	if (path.empty() || header.size() < sizeof(uint64_t)) return path;
	if (!Common::File::IsFileExisting(path)) return path;
	Common::File file;
	if (!file.Open(path, Common::File::Mode::Read)) return path;
	std::vector<uint8_t> head(std::min<uint64_t>(file.Size(), header.size()));
	uint32_t             read = 0;
	if (!head.empty()) file.Read(head.data(), static_cast<uint32_t>(head.size()), &read);
	file.Close();
	head.resize(read);
	if (head.size() == header.size() && std::ranges::equal(head, header)) return path;
	if (head.size() < sizeof(uint64_t)) return path;
	const auto profile_hash = XXH3_64bits(header.data(), header.size());
	return path.parent_path() /
	       Common::PathFromUtf8(fmt::format("{}.{:016x}{}", Common::PathToString(path.stem()), profile_hash,
	                                        Common::PathToString(path.extension())));
}

size_t PruneOldShaderStores(const std::filesystem::path& base_path, const std::filesystem::path& active_path,
                            size_t max_keep) {
	if (base_path.empty() || max_keep == 0) return 0;
	const auto dir    = base_path.parent_path().empty() ? std::filesystem::path(".") : base_path.parent_path();
	const auto prefix = Common::PathToString(base_path.stem()) + ".";
	const auto ext    = Common::PathToString(base_path.extension());
	if (ext.empty()) return 0;

	const auto is_hex16 = [](std::string_view text) {
		return text.size() == 16 &&
		       std::ranges::all_of(text, [](unsigned char c) { return std::isxdigit(c) != 0; });
	};
	struct StoreEntry {
		std::filesystem::path           path;
		std::filesystem::file_time_type mtime;
	};
	const auto base_name   = Common::PathToString(base_path.filename());
	const auto active_name = active_path.empty() ? std::string {} : Common::PathToString(active_path.filename());
	const auto active_dir  = active_path.parent_path().empty() ? std::filesystem::path(".") : active_path.parent_path();
	const auto normalize_dir = [](const std::filesystem::path& p) {
		std::error_code ec;
		const auto      canon = std::filesystem::weakly_canonical(p, ec);
		return (ec ? p : canon).lexically_normal();
	};
	const auto norm_dir        = normalize_dir(dir);
	const auto norm_active_dir = active_name.empty() ? std::filesystem::path {} : normalize_dir(active_dir);
	std::error_code eq_ec;
	const bool active_in_dir =
	    !active_name.empty() &&
	    (norm_active_dir == norm_dir || (std::filesystem::equivalent(active_dir, dir, eq_ec) && !eq_ec));
	std::error_code          error;
	std::vector<StoreEntry>  siblings;
	size_t                   kept_pinned = 0;
	if (std::filesystem::is_regular_file(base_path, error) && !error) ++kept_pinned;
	error.clear();
	if (active_in_dir && active_name != base_name) ++kept_pinned;

	for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
		std::error_code entry_ec;
		if (!it->is_regular_file(entry_ec) || entry_ec) continue;
		const auto name = Common::PathToString(it->path().filename());
		if (!name.starts_with(prefix) || !name.ends_with(ext)) continue;
		if (name.size() != prefix.size() + 16 + ext.size()) continue;
		const std::string_view hash_part(name.data() + prefix.size(), 16);
		if (!is_hex16(hash_part)) continue;
		if (name == base_name || (active_in_dir && name == active_name)) continue;
		const auto path  = it->path();
		const auto mtime = it->last_write_time(entry_ec);
		if (entry_ec) continue;
		siblings.push_back({path, mtime});
	}
	std::ranges::sort(siblings, [](const StoreEntry& a, const StoreEntry& b) { return a.mtime > b.mtime; });
	const size_t keep_siblings = max_keep > kept_pinned ? max_keep - kept_pinned : 0;
	size_t       removed       = 0;
	for (size_t i = keep_siblings; i < siblings.size(); ++i) {
		std::error_code rm_ec;
		if (std::filesystem::remove(siblings[i].path, rm_ec) && !rm_ec) ++removed;
		rm_ec.clear();
		auto idx_path = siblings[i].path;
		idx_path += ".idx";
		std::filesystem::remove(idx_path, rm_ec);
	}
	return removed;
}

struct PipelineCache::StoreRecord {
	StoreRecordKind                    type = StoreRecordKind::Module;
	ProgramKey                         key;
	ShaderRecompiler::IR::ResourcePlan plan;
	std::vector<uint8_t>               plan_bytes;
	bool                               plan_loaded = false;
	bool                               incompatible = false;
	ShaderModule                       module;
	uint32_t                           table_cursor = 0;
	GraphicsPipelineKey                pipeline {};
	uint64_t                           layout_key = 0;
	ShaderTessellationInputInfo        layout;
	uint64_t                           frame_offset = 0;
	uint32_t                           frame_size = 0;
	uint64_t                           frame_checksum = 0;
	uint32_t                           plain_spirv_words = 0;
};

namespace {

constexpr uint64_t StoreIndexMagic     = 0x325844495354594Bull;
constexpr size_t   StoreIndexTailBytes = 4096;
constexpr size_t   IndexChunkEntries   = 256;

struct StoreIndexHeader {
	uint64_t magic = StoreIndexMagic;
	uint64_t store_kept_bytes = 0;
	uint64_t tail_checksum = 0;
	uint32_t header_size = 0;
	uint32_t total_entries = 0;
	uint32_t chunk_count = 0;
};

struct StoreIndexChunkDesc {
	uint32_t entry_count = 0;
	uint32_t compressed_size = 0;
	uint32_t raw_size = 0;
	uint64_t checksum = 0;
};

struct StoreIndexEntry {
	StoreRecordKind             type = StoreRecordKind::Module;
	bool                        has_plan = false;
	uint64_t                    frame_offset = 0;
	uint32_t                    frame_size = 0;
	uint64_t                    frame_checksum = 0;
	uint32_t                    spirv_words = 0;
	uint32_t                    plain_spirv_words = 0;
	uint32_t                    mesh_shared_bytes = 0;
	std::vector<uint8_t>        module_meta;
	GraphicsPipelineKey         pipeline {};
	uint64_t                    layout_key = 0;
	ShaderTessellationInputInfo layout;
};

std::filesystem::path StoreIndexPath(const std::filesystem::path& store_path) {
	auto index_path = store_path;
	index_path += ".idx";
	return index_path;
}

bool ReadFileRange(Common::File& file, uint64_t offset, uint64_t size, std::vector<uint8_t>& out) {
	out.resize(size);
	if (!file.Seek(offset)) return false;
	uint64_t done = 0;
	while (done < size) {
		const auto part = static_cast<uint32_t>(std::min<uint64_t>(size - done, 1u << 30u));
		uint32_t   read = 0;
		file.Read(out.data() + done, part, &read);
		if (read != part) return false;
		done += read;
	}
	return true;
}

bool ComputeStoreTailChecksum(const StoreFile& store_file, uint64_t kept_bytes, uint64_t& checksum) {
	const auto tail_len = static_cast<size_t>(std::min<uint64_t>(kept_bytes, StoreIndexTailBytes));
	if (tail_len == 0) {
		checksum = 0;
		return true;
	}
	std::vector<uint8_t> tail(tail_len);
	if (!store_file.Read(kept_bytes - tail_len, tail)) return false;
	checksum = XXH3_64bits(tail.data(), tail.size());
	return true;
}

struct SeenProgramHash {
	size_t operator()(const ShaderProgramKey& key) const { return key.hash; }
};

using SeenProgramSet = std::unordered_set<ShaderProgramKey, SeenProgramHash>;

void MakeModuleIndexEntry(const ShaderProgramKey& key, const ShaderModule& module,
                          const std::vector<uint8_t>& plan_bytes, bool include_plan, uint64_t frame_offset,
                          uint32_t frame_size, uint64_t frame_checksum, uint32_t plain_spirv_words,
                          StoreIndexEntry& out) {
	out.type              = StoreRecordKind::Module;
	out.has_plan          = include_plan;
	out.frame_offset      = frame_offset;
	out.frame_size        = frame_size;
	out.frame_checksum    = frame_checksum;
	out.spirv_words       = module.spirv_words;
	out.plain_spirv_words = plain_spirv_words;
	out.mesh_shared_bytes = module.mesh_shared_bytes;
	const std::span<const uint8_t> empty_plan;
	if (!EncodeStoreModuleMeta(key, module, include_plan ? std::span<const uint8_t>(plan_bytes) : empty_plan,
	                           out.module_meta)) {
		out.module_meta.clear();
	}
}

bool CompressIndexChunk(std::span<const StoreIndexEntry> entries, StoreIndexChunkDesc& desc,
                        std::vector<uint8_t>& compressed) {
	Writer payload;
	for (const auto& entry: entries) {
		IoAll(payload, entry.type);
		switch (entry.type) {
			case StoreRecordKind::Module:
				IoAll(payload, entry.has_plan, entry.frame_offset, entry.frame_size, entry.frame_checksum,
				      entry.spirv_words, entry.plain_spirv_words, entry.mesh_shared_bytes, entry.module_meta);
				break;
			case StoreRecordKind::TableModule:
				IoAll(payload, entry.frame_offset, entry.frame_size);
				break;
			case StoreRecordKind::GraphicsPipeline:
			case StoreRecordKind::NativeGraphicsPipeline:
				payload.Raw(&entry.pipeline, sizeof(entry.pipeline));
				break;
			case StoreRecordKind::TessellationLayout:
				IoAll(payload, entry.layout_key, entry.layout);
				break;
		}
	}
	compressed.resize(ZSTD_compressBound(payload.bytes.size()));
	const auto compressed_size =
	    ZSTD_compress(compressed.data(), compressed.size(), payload.bytes.data(), payload.bytes.size(), 1);
	if (ZSTD_isError(compressed_size)) return false;
	compressed.resize(compressed_size);
	desc = {.entry_count     = static_cast<uint32_t>(entries.size()),
	        .compressed_size = static_cast<uint32_t>(compressed.size()),
	        .raw_size        = static_cast<uint32_t>(payload.bytes.size()),
	        .checksum        = XXH3_64bits(compressed.data(), compressed.size())};
	return true;
}

void WriteStoreIndexChunks(const std::filesystem::path& store_path, const StoreFile& store_file, uint64_t kept_bytes,
                           std::span<const uint8_t> header, std::span<const StoreIndexChunkDesc> descs,
                           std::span<const std::span<const uint8_t>> chunks) {
	uint64_t tail_checksum = 0;
	if (!ComputeStoreTailChecksum(store_file, kept_bytes, tail_checksum)) return;
	uint32_t total_entries = 0;
	for (const auto& desc: descs) total_entries += desc.entry_count;

	StoreIndexHeader index_header;
	index_header.store_kept_bytes = kept_bytes;
	index_header.tail_checksum    = tail_checksum;
	index_header.header_size      = static_cast<uint32_t>(header.size());
	index_header.total_entries    = total_entries;
	index_header.chunk_count      = static_cast<uint32_t>(descs.size());

	const auto index_path = StoreIndexPath(store_path);
	auto       temp_path  = index_path;
	temp_path += fmt::format(".{}.tmp", std::chrono::steady_clock::now().time_since_epoch().count());
	Common::File file;
	bool         ok        = file.Create(temp_path);
	const auto   write_all = [&](const void* data, size_t size) {
		const auto* ptr = static_cast<const uint8_t*>(data);
		size_t      pos = 0;
		while (ok && pos < size) {
			const auto part    = static_cast<uint32_t>(std::min<size_t>(size - pos, 1u << 28u));
			uint32_t   written = 0;
			file.Write(ptr + pos, part, &written);
			ok = written == part;
			pos += written;
		}
	};
	write_all(&index_header, sizeof(index_header));
	write_all(header.data(), header.size());
	if (!descs.empty()) write_all(descs.data(), descs.size() * sizeof(StoreIndexChunkDesc));
	for (const auto& chunk: chunks) write_all(chunk.data(), chunk.size());
	if (ok) ok = file.Flush();
	file.Close();
	std::error_code error;
	if (ok) {
		std::filesystem::rename(temp_path, index_path, error);
		ok = !error;
	}
	if (!ok) std::filesystem::remove(temp_path, error);
}

bool CompressIndexEntries(std::span<const StoreIndexEntry> entries, std::vector<StoreIndexChunkDesc>& descs,
                          std::vector<std::vector<uint8_t>>& chunks) {
	const size_t chunk_count = (entries.size() + IndexChunkEntries - 1) / IndexChunkEntries;
	descs.resize(chunk_count);
	chunks.resize(chunk_count);
	if (chunk_count == 0) return true;
	std::vector<uint8_t> chunk_ok(chunk_count, 0);
	const auto           threads = Common::ParallelThreads();
	Common::ParallelFor(chunk_count, [&](size_t c) {
		const size_t begin = c * IndexChunkEntries;
		const size_t end   = std::min(begin + IndexChunkEntries, entries.size());
		if (CompressIndexChunk(entries.subspan(begin, end - begin), descs[c], chunks[c])) {
			chunk_ok[c] = 1;
		}
	}, threads);
	return std::ranges::all_of(chunk_ok, [](uint8_t ok) { return ok != 0; });
}

void WriteStoreIndexFile(const std::filesystem::path& store_path, const StoreFile& store_file, uint64_t kept_bytes,
                         std::span<const uint8_t> header, std::span<const StoreIndexEntry> entries) {
	std::vector<StoreIndexChunkDesc>  descs;
	std::vector<std::vector<uint8_t>> chunks;
	if (!CompressIndexEntries(entries, descs, chunks)) return;
	std::vector<std::span<const uint8_t>> views;
	views.reserve(chunks.size());
	for (const auto& chunk: chunks) views.emplace_back(chunk);
	WriteStoreIndexChunks(store_path, store_file, kept_bytes, header, descs, views);
}

bool BuildStoreIndexEntryFromRaw(std::span<const uint8_t> raw, uint64_t frame_offset, uint32_t frame_size,
                                 uint64_t frame_checksum, SeenProgramSet& seen_programs, StoreIndexEntry& out) {
	DecodedStoreRecord   decoded;
	std::vector<uint8_t> plan;
	if (!DecodeStoreRawRecord(raw, decoded, &plan, false)) return false;
	switch (decoded.kind) {
		case StoreRecordKind::Module: {
			decoded.module.spirv_words = static_cast<uint32_t>(decoded.spirv.size());
			if (decoded.module.info.stage == ShaderType::Mesh) {
				decoded.module.mesh_shared_bytes = ShaderRecompiler::Spirv::MeshWorkgroupBytes(decoded.spirv);
			}
			const bool include_plan = seen_programs.insert(decoded.key).second;
			MakeModuleIndexEntry(decoded.key, decoded.module, plan, include_plan, frame_offset, frame_size,
			                     frame_checksum, static_cast<uint32_t>(decoded.plain_spirv.size()), out);
			return true;
		}
		case StoreRecordKind::TableModule:
			out.type         = StoreRecordKind::TableModule;
			out.frame_offset = frame_offset;
			out.frame_size   = frame_size;
			return true;
		case StoreRecordKind::GraphicsPipeline:
		case StoreRecordKind::NativeGraphicsPipeline:
			out.type     = decoded.kind;
			out.pipeline = decoded.pipeline;
			return true;
		case StoreRecordKind::TessellationLayout:
			out.type       = decoded.kind;
			out.layout_key = decoded.layout_key;
			out.layout     = decoded.layout;
			return true;
	}
	return false;
}

struct ParsedIndexFile {
	uint64_t                         kept_bytes = 0;
	uint32_t                         total_entries = 0;
	std::vector<uint8_t>             bytes;
	std::vector<StoreIndexChunkDesc> descs;
	std::vector<size_t>              chunk_offsets;
	std::vector<size_t>              entry_offsets;
};

bool OpenStoreIndexFile(const std::filesystem::path& store_path, const StoreFile& store_file, uint64_t store_size,
                        std::span<const uint8_t> header, ParsedIndexFile& out) {
	const auto index_path = StoreIndexPath(store_path);
	if (!Common::File::IsFileExisting(index_path)) return false;
	Common::File file;
	if (!file.Open(index_path, Common::File::Mode::Read)) return false;
	const auto index_size = file.Size();
	if (index_size < sizeof(StoreIndexHeader) + header.size()) return false;
	if (!ReadFileRange(file, 0, index_size, out.bytes)) return false;
	file.Close();

	StoreIndexHeader index_header {};
	std::memcpy(&index_header, out.bytes.data(), sizeof(index_header));
	const size_t desc_offset = sizeof(StoreIndexHeader) + index_header.header_size;
	const size_t desc_bytes  = static_cast<size_t>(index_header.chunk_count) * sizeof(StoreIndexChunkDesc);
	if (index_header.magic != StoreIndexMagic || index_header.header_size != header.size() ||
	    index_header.store_kept_bytes < header.size() || index_header.store_kept_bytes > store_size ||
	    desc_offset + desc_bytes > out.bytes.size()) {
		return false;
	}
	const auto stored_header = std::span<const uint8_t>(out.bytes).subspan(sizeof(StoreIndexHeader), header.size());
	if (!std::ranges::equal(stored_header, header)) return false;
	uint64_t actual_tail = 0;
	if (!ComputeStoreTailChecksum(store_file, index_header.store_kept_bytes, actual_tail) ||
	    actual_tail != index_header.tail_checksum) {
		return false;
	}
	out.descs.resize(index_header.chunk_count);
	if (desc_bytes != 0) std::memcpy(out.descs.data(), out.bytes.data() + desc_offset, desc_bytes);
	out.chunk_offsets.resize(index_header.chunk_count);
	out.entry_offsets.resize(index_header.chunk_count);
	size_t data_pos  = desc_offset + desc_bytes;
	size_t entry_pos = 0;
	for (size_t c = 0; c < out.descs.size(); ++c) {
		out.chunk_offsets[c] = data_pos;
		out.entry_offsets[c] = entry_pos;
		data_pos += out.descs[c].compressed_size;
		entry_pos += out.descs[c].entry_count;
		if (data_pos > out.bytes.size()) return false;
	}
	if (data_pos != out.bytes.size() || entry_pos != index_header.total_entries) return false;
	out.kept_bytes    = index_header.store_kept_bytes;
	out.total_entries = index_header.total_entries;
	return true;
}

void AppendStoreIndexEntries(const std::filesystem::path& store_path, const StoreFile& store_file, uint64_t kept_bytes,
                             std::span<const uint8_t> header, const ParsedIndexFile& existing,
                             std::span<const StoreIndexEntry> delta_entries) {
	std::vector<StoreIndexChunkDesc>  delta_descs;
	std::vector<std::vector<uint8_t>> delta_chunks;
	if (!CompressIndexEntries(delta_entries, delta_descs, delta_chunks)) return;
	std::vector<StoreIndexChunkDesc> all_descs;
	all_descs.reserve(existing.descs.size() + delta_descs.size());
	all_descs.insert(all_descs.end(), existing.descs.begin(), existing.descs.end());
	all_descs.insert(all_descs.end(), delta_descs.begin(), delta_descs.end());
	std::vector<std::span<const uint8_t>> all_chunks;
	all_chunks.reserve(existing.descs.size() + delta_chunks.size());
	for (size_t c = 0; c < existing.descs.size(); ++c) {
		all_chunks.push_back(
		    std::span<const uint8_t>(existing.bytes).subspan(existing.chunk_offsets[c], existing.descs[c].compressed_size));
	}
	for (const auto& chunk: delta_chunks) all_chunks.emplace_back(chunk);
	WriteStoreIndexChunks(store_path, store_file, kept_bytes, header, all_descs, all_chunks);
}

}

struct ShaderStoreWriter::IndexState {
	std::filesystem::path             path;
	std::vector<uint8_t>              header;
	uint64_t                          base_kept     = 0;
	uint64_t                          written_bytes = 0;
	bool                              write_failed  = false;
	bool                              base_loaded   = false;
	std::vector<StoreIndexChunkDesc>  base_descs;
	std::vector<std::vector<uint8_t>> base_chunks;
	SeenProgramSet                    seen_programs;
	std::vector<StoreIndexEntry>      pending_entries;
	std::vector<StoreIndexChunkDesc>      new_descs;
	std::vector<std::vector<uint8_t>>     new_chunks;
	std::chrono::steady_clock::time_point last_flush = std::chrono::steady_clock::now();
};

void ShaderStoreWriter::WriteCombinedIndex(ShaderStoreWriter::IndexState& index) {
	if (index.write_failed || (index.pending_entries.empty() && index.new_chunks.empty())) {
		return;
	}
	const auto store_file = StoreFile::Open(index.path);
	if (store_file == nullptr) {
		return;
	}
	if (!index.base_loaded && index.base_kept > index.header.size()) {
		ParsedIndexFile existing;
		if (!OpenStoreIndexFile(index.path, *store_file, index.written_bytes, index.header, existing) ||
		    existing.kept_bytes != index.base_kept) {
			return;
		}
		index.base_descs = std::move(existing.descs);
		index.base_chunks.reserve(index.base_descs.size());
		for (size_t c = 0; c < index.base_descs.size(); ++c) {
			const auto span = std::span<const uint8_t>(existing.bytes)
			                      .subspan(existing.chunk_offsets[c], index.base_descs[c].compressed_size);
			index.base_chunks.emplace_back(span.begin(), span.end());
		}
		index.base_loaded = true;
	}
	StoreIndexChunkDesc  tail_desc;
	std::vector<uint8_t> tail_chunk;
	const bool           has_tail = !index.pending_entries.empty();
	if (has_tail && !CompressIndexChunk(index.pending_entries, tail_desc, tail_chunk)) {
		return;
	}
	std::vector<StoreIndexChunkDesc>      all_descs;
	std::vector<std::span<const uint8_t>> all_chunks;
	const size_t total_chunks = index.base_descs.size() + index.new_descs.size() + (has_tail ? 1u : 0u);
	all_descs.reserve(total_chunks);
	all_chunks.reserve(total_chunks);
	for (size_t i = 0; i < index.base_descs.size(); ++i) {
		all_descs.push_back(index.base_descs[i]);
		all_chunks.emplace_back(index.base_chunks[i]);
	}
	for (size_t i = 0; i < index.new_descs.size(); ++i) {
		all_descs.push_back(index.new_descs[i]);
		all_chunks.emplace_back(index.new_chunks[i]);
	}
	if (has_tail) {
		all_descs.push_back(tail_desc);
		all_chunks.emplace_back(tail_chunk);
	}
	WriteStoreIndexChunks(index.path, *store_file, index.written_bytes, index.header, all_descs, all_chunks);
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

ShaderStoreWriter::~ShaderStoreWriter() {
	Finish();
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		if (m_finished) return;
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept) {
	m_index.reset();
	{
		std::scoped_lock lock(m_mutex);
		m_finished = false;
	}
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		std::error_code error;
		std::filesystem::remove(StoreIndexPath(path), error);
		if (m_file.Create(path)) {
			uint32_t written = 0;
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()), &written);
			if (written == header.size()) {
				m_index                = std::make_unique<IndexState>();
				m_index->path          = path;
				m_index->header.assign(header.begin(), header.end());
				m_index->base_kept     = header.size();
				m_index->written_bytes = header.size();
			} else {
				m_file.Close();
			}
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		if (m_file.Truncate(kept) && m_file.Seek(kept)) {
			m_index                = std::make_unique<IndexState>();
			m_index->path          = path;
			m_index->header.assign(header.begin(), header.end());
			m_index->base_kept     = kept;
			m_index->written_bytes = kept;
		} else {
			m_file.Close();
		}
	}
	m_open.store(!m_file.IsInvalid(), std::memory_order_release);
}

void ShaderStoreWriter::SeedSeenPrograms(std::vector<ShaderProgramKey>&& keys) {
	Post([this, keys = std::move(keys)] {
		if (!m_index) return;
		m_index->seen_programs.reserve(m_index->seen_programs.size() + keys.size());
		for (const auto& key: keys) {
			m_index->seen_programs.insert(key);
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	MemoryTelemetry::PipelineBytes queued(record.capacity());
	Post([this, record = std::move(record), queued = std::move(queued)] {
		if (!m_index || m_index->write_failed) return;
		std::vector<uint8_t>           bytes;
		uint64_t                       frame_checksum = 0;
		const bool                     encoded        = EncodeStoreFrame(record, bytes, &frame_checksum);
		MemoryTelemetry::PipelineBytes compressed(bytes.capacity());
		EXIT_IF(!encoded);
		const auto total_size = static_cast<uint32_t>(bytes.size());
		uint32_t   written    = 0;
		m_file.Write(bytes.data(), total_size, &written);
		if (written != total_size) {
			m_index->write_failed = true;
			return;
		}
		const uint64_t frame_offset = m_index->written_bytes;
		m_index->written_bytes += total_size;
		StoreIndexEntry entry;
		if (!BuildStoreIndexEntryFromRaw(record, frame_offset, total_size, frame_checksum, m_index->seen_programs, entry)) {
			m_index->write_failed = true;
			return;
		}
		m_index->pending_entries.push_back(std::move(entry));
		if (m_index->pending_entries.size() >= IndexChunkEntries) {
			StoreIndexChunkDesc  desc;
			std::vector<uint8_t> chunk;
			if (!CompressIndexChunk(m_index->pending_entries, desc, chunk)) {
				m_index->write_failed = true;
				return;
			}
			m_index->new_descs.push_back(desc);
			m_index->new_chunks.push_back(std::move(chunk));
			m_index->pending_entries.clear();
			m_file.Flush();
			m_index->last_flush = std::chrono::steady_clock::now();
		} else {
			const auto now = std::chrono::steady_clock::now();
			if (now - m_index->last_flush >= std::chrono::seconds(5)) {
				bool queue_empty = false;
				{
					std::scoped_lock lock(m_mutex);
					queue_empty = m_jobs.empty();
				}
				if (queue_empty) {
					m_file.Flush();
					m_index->last_flush = now;
				}
			}
		}
	});
}

void ShaderStoreWriter::CheckpointIndex() {
	Post([this] {
		if (!m_index || m_index->write_failed || m_file.IsInvalid()) return;
		if (m_index->pending_entries.empty() && m_index->new_chunks.empty()) return;
		if (!m_file.Flush()) return;
		m_index->last_flush = std::chrono::steady_clock::now();
		WriteCombinedIndex(*m_index);
	});
}

void ShaderStoreWriter::Finish() {
	m_open.store(false, std::memory_order_release);
	{
		std::scoped_lock lock(m_mutex);
		m_finished = true;
	}
	m_thread = {};
	if (!m_index) {
		m_file.Close();
		return;
	}
	const auto index = std::move(m_index);
	if (m_file.IsInvalid()) {
		return;
	}
	if (!index->write_failed && !index->pending_entries.empty()) {
		StoreIndexChunkDesc  desc;
		std::vector<uint8_t> chunk;
		if (CompressIndexChunk(index->pending_entries, desc, chunk)) {
			index->new_descs.push_back(desc);
			index->new_chunks.push_back(std::move(chunk));
			index->pending_entries.clear();
		}
	}
	m_file.Flush();
	m_file.Close();
	WriteCombinedIndex(*index);
}

size_t PipelineCache::RestoreStoreRecords(std::span<const uint8_t> bytes, std::span<const uint8_t> header) {
	AssumeProgramsConfined();
	if (bytes.size() < header.size() || !std::ranges::equal(bytes.first(header.size()), header)) {
		return 0;
	}
	auto records = bytes.subspan(header.size());
	constexpr size_t RestoreBatchSize = 4096;
	const auto threads = Common::ParallelThreads();
	std::vector<std::span<const uint8_t>> frames;
	std::vector<StoreRecord> loaded;
	std::vector<uint8_t> read;
	while (!records.empty()) {
		frames.clear();
		for (auto rest = records; frames.size() < RestoreBatchSize;) {
			std::span<const uint8_t> frame;
			if (!NextStoreFrame(rest, frame)) {
				break;
			}
			frames.push_back(frame);
			rest = rest.subspan(frame.size());
		}
		if (frames.empty()) break;
		loaded.resize(frames.size());
		read.resize(frames.size());
		Common::ParallelFor(frames.size(), [&](size_t i) {
			const auto offset = static_cast<uint64_t>(frames[i].data() - bytes.data());
			read[i] = ReadRecord(frames[i], offset, loaded[i]) ? 1 : 0;
		}, threads);
		size_t kept = 0;
		while (kept < frames.size() && read[kept] != 0 && AddRecord(loaded[kept])) {
			records = records.subspan(frames[kept].size());
			kept++;
		}
		for (size_t i = kept + 1; i < frames.size(); i++) {
			const auto& entry = loaded[i];
			if (read[i] != 0 && !entry.incompatible &&
			    (entry.type == StoreRecordKind::Module || entry.type == StoreRecordKind::TableModule)) {
				DestroyModule(entry.module);
			}
		}
		Common::ParallelFor(loaded.size(), [&](size_t i) {
			[[maybe_unused]] const auto released = std::move(loaded[i]);
		}, threads);
		if (kept != frames.size()) break;
		loaded.clear();
	}
	return bytes.size() - records.size();
}

size_t PipelineCache::RestoreShaderStore(const std::filesystem::path& path, std::span<const uint8_t> header,
                                         uint64_t stamp, bool& used_index, bool& read_failed,
                                         std::string& mismatch_reason) {
	AssumeProgramsConfined();
	used_index      = false;
	read_failed     = false;
	mismatch_reason = {};
	if (!Common::File::IsFileExisting(path)) return 0;
	Common::File file;
	if (!file.Open(path, Common::File::Mode::Read)) {
		read_failed = true;
		return 0;
	}
	const auto file_size = file.Size();
	std::vector<uint8_t> head;
	if (!ReadFileRange(file, 0, std::min<uint64_t>(file_size, header.size()), head)) {
		file.Close();
		read_failed = true;
		return 0;
	}
	if (head.size() < header.size() || !std::ranges::equal(head, header)) {
		file.Close();
		mismatch_reason = StoreMismatch(head, header, stamp);
		return 0;
	}
	m_store_file = StoreFile::Open(path);
	if (m_store_file == nullptr) {
		file.Close();
		read_failed = true;
		return 0;
	}

	const auto threads = Common::ParallelThreads();
	const bool split   = SplitDescriptorSets(m_graphics);
	const auto collect_entry = [](const StoreRecord& record, bool include_plan, StoreIndexEntry& out) {
		switch (record.type) {
			case StoreRecordKind::Module:
				MakeModuleIndexEntry(record.key, record.module, record.plan_bytes, include_plan, record.frame_offset,
				                     record.frame_size, record.frame_checksum, record.plain_spirv_words, out);
				break;
			case StoreRecordKind::TableModule:
				out.type         = StoreRecordKind::TableModule;
				out.frame_offset = record.frame_offset;
				out.frame_size   = record.frame_size;
				break;
			case StoreRecordKind::GraphicsPipeline:
			case StoreRecordKind::NativeGraphicsPipeline:
				out.type     = record.type;
				out.pipeline = record.pipeline;
				break;
			case StoreRecordKind::TessellationLayout:
				out.type       = StoreRecordKind::TessellationLayout;
				out.layout_key = record.layout_key;
				out.layout     = record.layout;
				break;
		}
	};
	SeenProgramSet seen_programs;
	const auto restore_span = [&](std::span<const uint8_t> span, uint64_t base_offset,
	                              std::vector<StoreIndexEntry>* index_entries) -> size_t {
		AssumeProgramsConfined();
		auto records = span;
		constexpr size_t RestoreBatchSize = 4096;
		std::vector<std::span<const uint8_t>> frames;
		std::vector<StoreRecord>              loaded;
		std::vector<uint8_t>                  ok;
		std::vector<uint8_t>                  include_plan;
		std::vector<StoreIndexEntry>          batch_entries;
		if (index_entries != nullptr && span.size() > (1u << 20u) && seen_programs.empty()) {
			seen_programs.reserve(4096);
		}
		while (!records.empty()) {
			frames.clear();
			for (auto rest = records; frames.size() < RestoreBatchSize;) {
				std::span<const uint8_t> frame;
				if (!NextStoreFrame(rest, frame)) break;
				frames.push_back(frame);
				rest = rest.subspan(frame.size());
			}
			if (frames.empty()) break;
			loaded.resize(frames.size());
			ok.resize(frames.size());
			Common::ParallelFor(frames.size(), [&](size_t i) {
				const auto offset = base_offset + static_cast<uint64_t>(frames[i].data() - span.data());
				ok[i] = ReadRecord(frames[i], offset, loaded[i]) ? 1 : 0;
			}, threads);
			if (index_entries != nullptr) {
				include_plan.assign(frames.size(), 0);
				batch_entries.resize(frames.size());
				for (size_t i = 0; i < frames.size(); ++i) {
					if (ok[i] == 0) break;
					if (!loaded[i].incompatible && loaded[i].type == StoreRecordKind::Module) {
						include_plan[i] = seen_programs.insert(loaded[i].key).second ? 1 : 0;
					}
				}
				Common::ParallelFor(frames.size(), [&](size_t i) {
					if (ok[i] != 0 && !loaded[i].incompatible) {
						collect_entry(loaded[i], include_plan[i] != 0, batch_entries[i]);
					}
				}, threads);
			}
			size_t kept = 0;
			while (kept < frames.size() && ok[kept] != 0 && AddRecord(loaded[kept])) {
				if (index_entries != nullptr && !loaded[kept].incompatible) {
					index_entries->push_back(std::move(batch_entries[kept]));
				}
				records = records.subspan(frames[kept].size());
				kept++;
			}
			for (size_t i = kept + 1; i < frames.size(); i++) {
				const auto& entry = loaded[i];
				if (ok[i] != 0 && !entry.incompatible &&
				    (entry.type == StoreRecordKind::Module || entry.type == StoreRecordKind::TableModule)) {
					DestroyModule(entry.module);
				}
			}
			Common::ParallelFor(loaded.size(), [&](size_t i) {
				[[maybe_unused]] const auto released = std::move(loaded[i]);
			}, threads);
			if (kept != frames.size()) break;
			loaded.clear();
		}
		return span.size() - records.size();
	};

	ParsedIndexFile parsed_index;
	if (OpenStoreIndexFile(path, *m_store_file, file_size, header, parsed_index)) {
		std::vector<StoreRecord> loaded(parsed_index.total_entries);
		std::vector<uint8_t>     ok(parsed_index.total_entries, 0);
		std::vector<uint8_t>     chunk_ok(parsed_index.descs.size(), 0);
		const bool               native_rt = RayTracing::NativeTraversals();
		const auto               rt_emu    = Config::RayTracingEmulation();
		const auto               rt_oracle = Config::RayTracingOracle();
		std::atomic_size_t       next_chunk {0};
		std::atomic_bool         decode_failed {false};
		std::atomic_size_t       approx_programs {0};
		std::atomic_size_t       approx_pipelines {0};
		const auto               decode_chunk = [&](size_t c, ZSTD_DCtx* dctx, std::vector<uint8_t>& raw,
		                              size_t& local_programs, size_t& local_pipelines) -> bool {
			const auto& desc = parsed_index.descs[c];
			const auto  compressed =
			    std::span<const uint8_t>(parsed_index.bytes).subspan(parsed_index.chunk_offsets[c], desc.compressed_size);
			if (XXH3_64bits(compressed.data(), compressed.size()) != desc.checksum) return false;
			constexpr uint32_t MaxIndexChunkRawSize = 64u << 20;
			if (desc.raw_size > MaxIndexChunkRawSize) return false;
			const auto content_size = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
			if (content_size == ZSTD_CONTENTSIZE_ERROR) return false;
			if (content_size != ZSTD_CONTENTSIZE_UNKNOWN && content_size != desc.raw_size) return false;
			raw.resize(desc.raw_size);
			const auto decoded = dctx != nullptr
			                         ? ZSTD_decompressDCtx(dctx, raw.data(), raw.size(), compressed.data(), compressed.size())
			                         : ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size());
			if (ZSTD_isError(decoded) || decoded != raw.size()) return false;
			Reader       reader {raw};
			const size_t base = parsed_index.entry_offsets[c];
			for (uint32_t j = 0; j < desc.entry_count; ++j) {
				auto&           record = loaded[base + j];
				StoreRecordKind type   = StoreRecordKind::Module;
				IoAll(reader, type);
				if (!reader.ok) return false;
				record.type = type;
				switch (type) {
					case StoreRecordKind::Module: {
						bool     has_plan          = false;
						uint64_t frame_offset      = 0;
						uint32_t frame_size        = 0;
						uint64_t frame_checksum    = 0;
						uint32_t spirv_words       = 0;
						uint32_t plain_spirv_words = 0;
						uint32_t mesh_shared_bytes = 0;
						uint32_t meta_size         = 0;
						IoAll(reader, has_plan, frame_offset, frame_size, frame_checksum, spirv_words,
						      plain_spirv_words, mesh_shared_bytes, meta_size);
						const auto meta_count = reader.Count(meta_size, 1);
						if (!reader.ok || meta_count > reader.bytes.size()) return false;
						const auto module_meta = reader.bytes.first(meta_count);
						reader.bytes           = reader.bytes.subspan(meta_count);
						auto& module           = record.module;
						if (!DecodeStoreModuleMeta(module_meta, has_plan, record.key, module, record.plan,
						                           record.plan_loaded)) {
							return false;
						}
						const auto& info      = module.info.info;
						const bool  legacy_rt = module.bvh == ShaderBvh::None && (info.bvh || info.bvh8 || info.ray_query);
						if (GpuBreadcrumbs::NeedsBvhPaths(module) || legacy_rt ||
						    module.rt_mode !=
						        RayTracingModuleMode(module.bvh, module.info.stage, native_rt && !module.guest_traversal,
						                             rt_emu, rt_oracle) ||
						    ShaderRecompiler::MarkedProgram(record.key.hash)) {
							record.incompatible = true;
							ok[base + j]        = 1;
							break;
						}
						const std::array<const ShaderModule*, 1> stages {&module};
						if (!SampledDescriptorBudgetFits(stages)) return false;
						if (has_plan) ++local_programs;
						module.spirv_words       = spirv_words;
						module.mesh_shared_bytes = mesh_shared_bytes;
						module.stored            = std::make_shared<StoredSpirv>(
                            m_store_file, frame_offset, frame_size, frame_checksum, false, &DecodeStoredSpirv, split);
						if (plain_spirv_words != 0) {
							auto plain             = std::make_shared<ShaderModule>();
							plain->id              = module.id ^ PlainModuleIdXor;
							plain->bvh_paths       = module.bvh_paths;
							plain->info            = module.info;
							plain->specialization  = module.specialization;
							plain->function_code   = module.function_code;
							plain->vertex_formats  = module.vertex_formats;
							plain->rect_parameters = module.rect_parameters;
							plain->spirv_words     = plain_spirv_words;
							plain->stored          = std::make_shared<StoredSpirv>(
                                m_store_file, frame_offset, frame_size, frame_checksum, true, &DecodeStoredSpirv, split);
							module.plain = std::move(plain);
						}
						ok[base + j] = 1;
						break;
					}
					case StoreRecordKind::TableModule: {
						uint64_t frame_offset = 0;
						uint32_t frame_size   = 0;
						IoAll(reader, frame_offset, frame_size);
						if (!reader.ok) return false;
						std::vector<uint8_t> frame_bytes(frame_size);
						if (!m_store_file->Read(frame_offset, frame_bytes) ||
						    !ReadRecord(frame_bytes, frame_offset, record)) {
							return false;
						}
						ok[base + j] = 1;
						break;
					}
					case StoreRecordKind::GraphicsPipeline:
					case StoreRecordKind::NativeGraphicsPipeline:
						reader.Raw(&record.pipeline, sizeof(record.pipeline));
						if (!reader.ok) return false;
						if (type == StoreRecordKind::GraphicsPipeline) ++local_pipelines;
						ok[base + j] = 1;
						break;
					case StoreRecordKind::TessellationLayout:
						IoAll(reader, record.layout_key, record.layout);
						if (!reader.ok) return false;
						ok[base + j] = 1;
						break;
					default: return false;
				}
			}
			if (!reader.bytes.empty()) return false;
			chunk_ok[c] = 1;
			return true;
		};
		const auto worker = [&] {
			const std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
			std::vector<uint8_t>                                       raw;
			size_t                                                     local_programs  = 0;
			size_t                                                     local_pipelines = 0;
			while (!decode_failed.load(std::memory_order_relaxed)) {
				const size_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
				if (c >= parsed_index.descs.size()) break;
				if (!decode_chunk(c, dctx.get(), raw, local_programs, local_pipelines)) {
					decode_failed.store(true, std::memory_order_relaxed);
					break;
				}
			}
			approx_programs.fetch_add(local_programs, std::memory_order_relaxed);
			approx_pipelines.fetch_add(local_pipelines, std::memory_order_relaxed);
		};
		if (!parsed_index.descs.empty()) {
			const size_t               worker_count = std::min<size_t>(parsed_index.descs.size(), threads);
			std::vector<std::jthread>  helpers;
			helpers.reserve(worker_count - 1);
			for (size_t t = 1; t < worker_count; ++t) helpers.emplace_back(worker);
			worker();
		}
		bool all_ok = std::ranges::all_of(chunk_ok, [](uint8_t v) { return v != 0; });
		size_t added = 0;
		if (all_ok) {
			m_program_cache.reserve(m_program_cache.size() + approx_programs.load(std::memory_order_relaxed));
			m_graphics_pipelines.reserve(m_graphics_pipelines.size() + approx_pipelines.load(std::memory_order_relaxed));
			for (; added < loaded.size(); ++added) {
				if (ok[added] == 0 || !AddRecord(loaded[added])) {
					all_ok = false;
					break;
				}
			}
		}
		if (all_ok) {
			used_index                        = true;
			size_t                       kept = static_cast<size_t>(parsed_index.kept_bytes);
			size_t                       delta_kept = 0;
			std::vector<StoreIndexEntry> delta_entries;
			if (file_size > parsed_index.kept_bytes) {
				std::vector<uint8_t> delta;
				if (ReadFileRange(file, parsed_index.kept_bytes, file_size - parsed_index.kept_bytes, delta)) {
					seen_programs.reserve(m_program_cache.size());
					for (const auto& program_key: m_program_cache | std::views::keys) {
						seen_programs.insert(program_key);
					}
					delta_kept = restore_span(delta, parsed_index.kept_bytes, &delta_entries);
					kept += delta_kept;
				} else {
					read_failed = true;
				}
			}
			file.Close();
			if (delta_kept != 0) {
				AppendStoreIndexEntries(path, *m_store_file, kept, header, parsed_index, delta_entries);
			}
			return kept;
		}
		for (size_t i = added; i < loaded.size(); ++i) {
			if (ok[i] != 0 && loaded[i].type == StoreRecordKind::TableModule && !loaded[i].incompatible) {
				DestroyModule(loaded[i].module);
			}
		}
		for (auto& variants: m_table_programs | std::views::values) {
			for (auto& variant: variants) {
				if (variant.module) DestroyModule(*variant.module);
			}
		}
		m_program_cache.clear();
		m_generic_graphics_stages.clear();
		m_has_generic_graphics.store(false, std::memory_order_relaxed);
		m_exact_misses.Clear();
		m_table_programs.clear();
		m_graphics_pipelines.clear();
		m_native_graphics_pipelines.clear();
		m_tess_layouts.clear();
	}

	constexpr uint64_t StreamChunkBytes = 64ull << 20u;
	std::vector<StoreIndexEntry> index_entries;
	size_t                       kept = header.size();
	bool                         stream_read_failed = false;
	if (file_size > header.size()) {
		if (!file.Seek(header.size())) {
			file.Close();
			m_store_file.reset();
			read_failed = true;
			return 0;
		}
		std::mutex              io_mutex;
		std::condition_variable io_cv;
		std::vector<uint8_t>    ready_chunk;
		std::vector<uint8_t>    free_chunk;
		bool                    has_ready  = false;
		bool                    io_done    = false;
		bool                    io_error   = false;
		bool                    io_cancel  = false;
		std::jthread reader([&] {
			uint64_t pos = header.size();
			while (pos < file_size) {
				std::vector<uint8_t> buf;
				{
					std::unique_lock lock(io_mutex);
					io_cv.wait(lock, [&] { return io_cancel || !has_ready; });
					if (io_cancel) break;
					buf = std::move(free_chunk);
				}
				const auto want = static_cast<uint32_t>(std::min<uint64_t>(file_size - pos, StreamChunkBytes));
				buf.resize(want);
				uint32_t got = 0;
				file.Read(buf.data(), want, &got);
				if (got != want) {
					std::scoped_lock lock(io_mutex);
					io_error = true;
					io_done  = true;
					io_cv.notify_all();
					return;
				}
				pos += want;
				{
					std::scoped_lock lock(io_mutex);
					ready_chunk = std::move(buf);
					has_ready   = true;
				}
				io_cv.notify_all();
			}
			std::scoped_lock lock(io_mutex);
			io_done = true;
			io_cv.notify_all();
		});
		std::vector<uint8_t> work;
		std::vector<uint8_t> tail;
		uint64_t             work_offset = header.size();
		for (;;) {
			std::vector<uint8_t> next;
			bool                 finished = false;
			{
				std::unique_lock lock(io_mutex);
				io_cv.wait(lock, [&] { return has_ready || io_done; });
				if (io_error) {
					stream_read_failed = true;
					break;
				}
				if (has_ready) {
					next      = std::move(ready_chunk);
					has_ready = false;
					io_cv.notify_all();
				} else {
					finished = true;
				}
			}
			if (finished) break;
			if (tail.empty()) {
				work.swap(next);
			} else {
				work.resize(tail.size() + next.size());
				std::memcpy(work.data(), tail.data(), tail.size());
				std::memcpy(work.data() + tail.size(), next.data(), next.size());
				tail.clear();
			}
			{
				std::scoped_lock lock(io_mutex);
				if (free_chunk.capacity() < next.capacity()) free_chunk = std::move(next);
			}
			const auto consumed = restore_span(work, work_offset, &index_entries);
			kept += consumed;
			const auto                remaining_span = std::span<const uint8_t>(work).subspan(consumed);
			std::span<const uint8_t>  failed_frame;
			if (NextStoreFrame(remaining_span, failed_frame)) {
				std::scoped_lock lock(io_mutex);
				io_cancel = true;
				io_cv.notify_all();
				break;
			}
			work_offset += consumed;
			tail.assign(remaining_span.begin(), remaining_span.end());
		}
		if (stream_read_failed) {
			std::scoped_lock lock(io_mutex);
			io_cancel = true;
			io_cv.notify_all();
		}
	}
	file.Close();
	if (stream_read_failed) {
		for (auto& variants: m_table_programs | std::views::values) {
			for (auto& variant: variants) {
				if (variant.module) DestroyModule(*variant.module);
			}
		}
		m_program_cache.clear();
		m_generic_graphics_stages.clear();
		m_has_generic_graphics.store(false, std::memory_order_relaxed);
		m_exact_misses.Clear();
		m_table_programs.clear();
		m_graphics_pipelines.clear();
		m_native_graphics_pipelines.clear();
		m_tess_layouts.clear();
		m_store_file.reset();
		read_failed = true;
		return 0;
	}
	if (kept > header.size()) {
		WriteStoreIndexFile(path, *m_store_file, kept, header, index_entries);
	}
	return kept;
}

static bool DecodeStoredTableSpirv(std::span<const uint8_t> frame_bytes, uint64_t checksum, bool plain,
                                   std::vector<uint32_t>& spirv) {
	DecodedStoreRecord decoded;
	if (!DecodeStoreRecord(frame_bytes, decoded) || decoded.kind != StoreRecordKind::TableModule ||
	    decoded.checksum != checksum) {
		return false;
	}
	spirv = std::move(plain ? decoded.plain_spirv : decoded.spirv);
	return !spirv.empty();
}

static uint32_t StoredRayTracingMode(const ShaderModule& module) {
	return RayTracingModuleMode(module.bvh, module.info.stage, RayTracing::NativeTraversals() && !module.guest_traversal,
	                            Config::RayTracingEmulation(), Config::RayTracingOracle());
}

bool PipelineCache::ReadRecord(std::span<const uint8_t> frame_bytes, uint64_t offset, StoreRecord& record) const {
	DecodedStoreRecord   decoded;
	std::vector<uint8_t> plan_bytes;
	if (!DecodeStoreRecord(frame_bytes, decoded, &plan_bytes)) {
		return false;
	}
	record.type           = decoded.kind;
	record.frame_offset   = offset;
	record.frame_size     = static_cast<uint32_t>(frame_bytes.size());
	record.frame_checksum = decoded.checksum;
	switch (record.type) {
		case StoreRecordKind::Module: {
			record.key               = std::move(decoded.key);
			record.module            = std::move(decoded.module);
			record.plan              = std::move(decoded.plan);
			record.plan_loaded       = decoded.plan_loaded;
			record.plan_bytes        = std::move(plan_bytes);
			auto&       module       = record.module;
			const auto& spirv        = decoded.spirv;
			const auto& plain_spirv  = decoded.plain_spirv;
			const auto& info         = module.info.info;
			const bool legacy_rt = module.bvh == ShaderBvh::None && (info.bvh || info.bvh8 || info.ray_query);
			if (GpuBreadcrumbs::NeedsBvhPaths(module) || legacy_rt || module.rt_mode != StoredRayTracingMode(module) ||
			    ShaderRecompiler::MarkedProgram(record.key.hash)) {
				record.incompatible = true;
				return true;
			}
			const std::array<const ShaderModule*, 1> stages {&module};
			if (!SampledDescriptorBudgetFits(stages)) return false;
			module.spirv_words       = static_cast<uint32_t>(spirv.size());
			record.plain_spirv_words = static_cast<uint32_t>(plain_spirv.size());
			if (m_graphics.fn_get_shader_info != nullptr && module.info.stage == ShaderType::Mesh) {
				module.mesh_shared_bytes = ShaderRecompiler::Spirv::MeshWorkgroupBytes(spirv);
			}
			if (m_store_file != nullptr) {
				const auto size = static_cast<uint32_t>(frame_bytes.size());
				module.stored = std::make_shared<StoredSpirv>(m_store_file, offset, size, decoded.checksum, false,
				                                              &DecodeStoredSpirv, SplitDescriptorSets(m_graphics));
				if (!plain_spirv.empty()) {
					auto plain             = std::make_shared<ShaderModule>();
					plain->id              = module.id ^ PlainModuleIdXor;
					plain->bvh_paths       = module.bvh_paths;
					plain->info            = module.info;
					plain->specialization  = module.specialization;
					plain->function_code   = module.function_code;
					plain->vertex_formats  = module.vertex_formats;
					plain->rect_parameters = module.rect_parameters;
					plain->spirv_words     = static_cast<uint32_t>(plain_spirv.size());
					plain->stored = std::make_shared<StoredSpirv>(m_store_file, offset, size, decoded.checksum, true,
					                                              &DecodeStoredSpirv, SplitDescriptorSets(m_graphics));
					module.plain  = std::move(plain);
				}
				return true;
			}
			module.module = CompileStageSPV(spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
			if (!plain_spirv.empty()) {
				module.plain = MakePlainModule(module, plain_spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
				if (module.plain == nullptr) {
					m_graphics.device.destroyShaderModule(module.module, nullptr);
					return false;
				}
			}
			return true;
		}
		case StoreRecordKind::TableModule: {
			record.key              = std::move(decoded.key);
			record.table_cursor     = decoded.table_cursor;
			record.module           = std::move(decoded.module);
			auto&       module      = record.module;
			const auto& spirv       = decoded.spirv;
			const auto& plain_spirv = decoded.plain_spirv;
			if (ShaderRecompiler::MarkedProgram(record.key.hash)) {
				record.incompatible = true;
				return true;
			}
			const std::array<const ShaderModule*, 1> stages {&module};
			if (!SampledDescriptorBudgetFits(stages)) return false;
			module.spirv_words = static_cast<uint32_t>(spirv.size());
			if (m_store_file != nullptr) {
				const auto size = static_cast<uint32_t>(frame_bytes.size());
				module.stored   = std::make_shared<StoredSpirv>(m_store_file, offset, size, decoded.checksum, false,
				                                                &DecodeStoredTableSpirv, SplitDescriptorSets(m_graphics));
				if (!plain_spirv.empty()) {
					auto plain             = std::make_shared<ShaderModule>();
					plain->id              = module.id ^ PlainModuleIdXor;
					plain->bvh_paths       = module.bvh_paths;
					plain->info            = module.info;
					plain->specialization  = module.specialization;
					plain->function_code   = module.function_code;
					plain->vertex_formats  = module.vertex_formats;
					plain->rect_parameters = module.rect_parameters;
					plain->spirv_words     = static_cast<uint32_t>(plain_spirv.size());
					plain->stored          = std::make_shared<StoredSpirv>(
					    m_store_file, offset, size, decoded.checksum, true, &DecodeStoredTableSpirv,
					    SplitDescriptorSets(m_graphics));
					module.plain = std::move(plain);
				}
				return true;
			}
			module.module = CompileStageSPV(spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
			if (module.module == nullptr) return false;
			if (!plain_spirv.empty()) {
				module.plain = MakePlainModule(module, plain_spirv, m_graphics.device, SplitDescriptorSets(m_graphics));
				if (module.plain == nullptr) {
					DestroyModule(module);
					return false;
				}
			}
			return true;
		}
		case StoreRecordKind::GraphicsPipeline:
		case StoreRecordKind::NativeGraphicsPipeline: {
			record.pipeline = decoded.pipeline;
			return true;
		}
		case StoreRecordKind::TessellationLayout: {
			record.layout_key = decoded.layout_key;
			record.layout     = decoded.layout;
			return true;
		}
		default: return false;
	}
}

bool PipelineCache::AddRecord(StoreRecord& record) {
	switch (record.type) {
		case StoreRecordKind::Module: {
			if (record.incompatible) return true;
			const auto [program, inserted] = m_program_cache.try_emplace(std::move(record.key));
			if (inserted) {
				if (!record.plan_loaded) {
					m_program_cache.erase(program);
					DestroyModule(record.module);
					return false;
				}
				program->second.resource_plan =
				    std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(record.plan));
			}
			program->second.modules.push_back(std::move(record.module));
			program->second.modules.back().plan      = program->second.resource_plan.get();
			program->second.modules.back().held_plan = program->second.resource_plan;
			if (program->second.modules.back().info.bindings.generic_graphics) {
				m_has_generic_graphics.store(true, std::memory_order_relaxed);
				const auto cursor = ShaderRecompiler::IR::PushData::GraphicsStageCursor(program->first.stage);
				if (std::ranges::find(program->first.static_state, GenericGraphicsKey) !=
				        program->first.static_state.end() &&
				    program->second.GenericModule(cursor) != nullptr) {
					m_generic_graphics_stages.insert({program->first.stage, program->first.hash});
				}
			}
			break;
		}
		case StoreRecordKind::TableModule: {
			if (record.incompatible) return true;
			auto& variants = m_table_programs[std::move(record.key)];
			if (std::ranges::any_of(variants, [&](const TableVariant& variant) {
				    return variant.push_data_cursor == record.table_cursor &&
				           variant.specialization == record.module.specialization;
			    })) {
				DestroyModule(record.module);
				break;
			}
			auto& variant = variants.emplace_back();
			variant.specialization = record.module.specialization;
			variant.push_data_cursor = record.table_cursor;
			variant.done = true;
			variant.module = std::move(record.module);
			break;
		}
		case StoreRecordKind::GraphicsPipeline: {
			m_graphics_pipelines.try_emplace(record.pipeline);
			m_exact_misses.Invalidate();
			break;
		}
		case StoreRecordKind::NativeGraphicsPipeline: {
			m_native_graphics_pipelines.try_emplace(record.pipeline);
			break;
		}
		case StoreRecordKind::TessellationLayout: {
			m_tess_layouts.try_emplace(record.layout_key, record.layout);
			break;
		}
	}
	return true;
}

void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv,
                                const std::vector<uint32_t>& plain_spirv) {
	if (!m_store || ShaderRecompiler::MarkedProgram(key.hash)) {
		return;
	}
	std::vector<uint8_t> record;
	if (EncodeModuleRecord(key.stage, key.hash, key.user_data_count, key.static_state,
	                       *program.resource_plan, module, spirv, plain_spirv, record)) {
		m_store.Append(std::move(record));
	}
}

void PipelineCache::StoreTableModule(const ProgramKey& key, uint32_t cursor, const ShaderModule& module,
                                     const std::vector<uint32_t>& spirv, const std::vector<uint32_t>& plain_spirv) {
	if (!m_store || ShaderRecompiler::MarkedProgram(key.hash)) return;
	std::vector<uint8_t> record;
	if (EncodeTableModuleRecord(key, cursor, module, spirv, plain_spirv, record)) {
		m_store.Append(std::move(record));
	}
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key) {
	if (!m_store) {
		return;
	}
	std::vector<uint8_t> record;
	if (EncodePipelineRecord(key, false, record)) {
		m_store.Append(std::move(record));
	}
}

void PipelineCache::StoreNativePipeline(const GraphicsPipelineKey& key,
                                        const std::array<const ShaderModule*, 4>& stages) {
	if (!m_store || !ValidNativeGraphicsStages(key, stages)) return;
	std::vector<uint8_t> record;
	if (EncodePipelineRecord(key, true, record)) {
		m_store.Append(std::move(record));
	}
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	RecordLayout(key, layout);
	if (!m_store) {
		return;
	}
	std::vector<uint8_t> record;
	if (EncodeLayoutRecord(key, layout, record)) {
		m_store.Append(std::move(record));
	}
}

std::vector<PipelineCache::ProgramKey> PipelineCache::RestoredProgramKeys() {
	AssumeProgramsConfined();
	std::vector<ProgramKey> keys;
	keys.reserve(m_program_cache.size());
	for (const auto& key: m_program_cache | std::views::keys) {
		keys.push_back(key);
	}
	return keys;
}

#if defined(ANYPS5_KYTY)
std::vector<uint8_t> ComputeShaderStoreHeader(const GraphicContext& graphics) {
	return StoreHeader(graphics, ShaderStoreBuildStamp());
}

#endif

}
