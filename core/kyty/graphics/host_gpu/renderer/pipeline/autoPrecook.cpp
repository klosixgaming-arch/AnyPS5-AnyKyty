#include "graphics/host_gpu/renderer/pipeline/autoPrecook.h"

#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/stringUtils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr std::string_view ReceiptHeader      = "# kyty auto precook v1";
constexpr std::string_view StaleComputeHeader = "# kyty stale compute v1";
constexpr std::string_view ManifestHeader     = "# kyty pipeline manifest v";
constexpr std::string_view CreationMagic("1234\x18\0\0\0", 8);
constexpr std::string_view FooterMagic("barefoot", 8);
constexpr size_t           MinHeaderSize = 96;
constexpr size_t           FooterSize    = 48;
constexpr size_t           MaxLeafWords  = 4096;
constexpr uint32_t         EndProgram    = 0xbf810000u;
constexpr uint64_t         MaxExhaustiveRawBytes = 64ull << 20u;

uint16_t ReadU16(const uint8_t* ptr) {
	uint16_t value = 0;
	std::memcpy(&value, ptr, sizeof(value));
	return value;
}

uint32_t ReadU32(const uint8_t* ptr) {
	uint32_t value = 0;
	std::memcpy(&value, ptr, sizeof(value));
	return value;
}

int64_t ReadI64(const uint8_t* ptr) {
	int64_t value = 0;
	std::memcpy(&value, ptr, sizeof(value));
	return value;
}

bool ParseRecipeHeader(std::span<const uint8_t> data, size_t header_at, size_t header_size, ComputeHeader& out) {
	if (header_size < MinHeaderSize || header_size > data.size() - header_at) {
		return false;
	}
	const size_t  end       = header_at + header_size;
	const int64_t reg_delta = ReadI64(data.data() + header_at + 32);
	const int64_t sp_delta  = ReadI64(data.data() + header_at + 40);
	if (reg_delta < static_cast<int64_t>(MinHeaderSize - 32u) ||
	    reg_delta > static_cast<int64_t>(header_size - 32u) ||
	    sp_delta < static_cast<int64_t>(MinHeaderSize - 40u) ||
	    sp_delta > static_cast<int64_t>(header_size - 40u)) {
		return false;
	}
	const size_t count     = data[header_at + 92];
	const size_t min_off   = header_at + MinHeaderSize;
	const size_t registers = header_at + 32u + static_cast<size_t>(reg_delta);
	const size_t specials  = header_at + 40u + static_cast<size_t>(sp_delta);
	if (count > (end - min_off) / 8u || registers > end - 8u * count || end - specials < 20u) {
		return false;
	}

	bool     has_x = false, has_y = false, has_z = false, has_rsrc1 = false, has_rsrc2 = false, has_20c = false;
	uint32_t gx = 0, gy = 0, gz = 0, rsrc1 = 0, rsrc2 = 0, reg_20c = 0, reg_20d = 1;
	for (size_t i = 0; i < count; ++i) {
		const uint32_t key = ReadU32(data.data() + registers + i * 8u);
		const uint32_t val = ReadU32(data.data() + registers + i * 8u + 4u);
		switch (key) {
			case 0x207u: gx = val; has_x = true; break;
			case 0x208u: gy = val; has_y = true; break;
			case 0x209u: gz = val; has_z = true; break;
			case 0x20Cu: reg_20c = val; has_20c = true; break;
			case 0x20Du: reg_20d = val; break;
			case 0x212u: rsrc1 = val; has_rsrc1 = true; break;
			case 0x213u: rsrc2 = val; has_rsrc2 = true; break;
			default: break;
		}
	}
	if (!has_x || !has_y || !has_z || !has_rsrc1 || !has_rsrc2 || !has_20c || reg_20c != 0u ||
	    (reg_20d & 0xffu) != 0u) {
		return false;
	}
	if (gx == 0u || gy == 0u || gz == 0u || static_cast<uint64_t>(gx) * gy > 1024u ||
	    static_cast<uint64_t>(gx) * gy * gz > 1024u) {
		return false;
	}
	out.threads[0] = gx;
	out.threads[1] = gy;
	out.threads[2] = gz;
	out.rsrc1      = rsrc1;
	out.rsrc2      = rsrc2;
	out.modifier   = ReadU32(data.data() + specials + 16u);
	out.scratch    = ReadU16(data.data() + header_at + 84u);
	return true;
}

}

bool WriteAtomicBytes(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
	if (path.empty() || bytes.size() > std::numeric_limits<uint32_t>::max()) {
		return false;
	}
	const auto parent = path.parent_path();
	if (!parent.empty() && !Common::File::CreateDirectories(parent)) {
		return false;
	}
	static std::atomic<uint64_t> temp_counter {0};
	const uint64_t               seq   = temp_counter.fetch_add(1, std::memory_order_relaxed);
	const auto                   ticks = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
	auto temporary = path;
	temporary += fmt::format(".tmp.{:x}.{:x}", seq, ticks);
	{
		Common::File file;
		if (!file.Create(temporary)) {
			return false;
		}
		uint32_t written = 0;
		if (!bytes.empty()) {
			file.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &written);
		}
		const bool ok = written == bytes.size() && file.Flush();
		file.Close();
		if (!ok) {
			std::error_code ec;
			std::filesystem::remove(temporary, ec);
			return false;
		}
	}
	std::error_code error;
	std::filesystem::rename(temporary, path, error);
	if (error) {
		std::filesystem::remove(temporary, error);
		return false;
	}
	return true;
}

std::filesystem::path AutoPrecookReceiptPath(const std::filesystem::path& cache_dir, const std::string& stem) {
	return cache_dir / (stem + ".autoprecook");
}

std::optional<AutoPrecookReceipt> ReadAutoPrecookReceipt(const std::filesystem::path& path) {
	std::ifstream file(path);
	if (!file) {
		return std::nullopt;
	}
	std::string line;
	if (!std::getline(file, line)) {
		return std::nullopt;
	}
	if (!line.empty() && line.back() == '\r') {
		line.pop_back();
	}
	if (line != ReceiptHeader) {
		return std::nullopt;
	}
	AutoPrecookReceipt receipt;
	bool               has_version = false;
	bool               has_root    = false;
	while (std::getline(file, line)) {
		if (!line.empty() && line.back() == '\r') {
			line.pop_back();
		}
		const auto eq = line.find('=');
		if (eq == std::string::npos) {
			continue;
		}
		const std::string_view key(line.data(), eq);
		const std::string_view value(line.data() + eq + 1, line.size() - eq - 1);
		if (key == "version") {
			uint64_t parsed = 0;
			if (!ManifestText::ParseNumber(value, parsed) || parsed == 0 ||
			    parsed > std::numeric_limits<uint32_t>::max()) {
				return std::nullopt;
			}
			receipt.version = static_cast<uint32_t>(parsed);
			has_version     = true;
		} else if (key == "root") {
			receipt.root = std::string(value);
			has_root     = true;
		} else if (key == "programs") {
			uint64_t parsed = 0;
			if (ManifestText::ParseNumber(value, parsed)) receipt.programs = parsed;
		} else if (key == "compute_modules") {
			uint64_t parsed = 0;
			if (ManifestText::ParseNumber(value, parsed)) receipt.compute_modules = parsed;
		}
	}
	if (!has_version || !has_root) {
		return std::nullopt;
	}
	return receipt;
}

bool WriteAutoPrecookReceipt(const std::filesystem::path& path, const AutoPrecookReceipt& receipt) {
	const std::string text = fmt::format("{}\nversion={}\nroot={}\nprograms={}\ncompute_modules={}\n",
	                                     ReceiptHeader, receipt.version, receipt.root, receipt.programs,
	                                     receipt.compute_modules);
	return WriteAtomicBytes(path, {reinterpret_cast<const uint8_t*>(text.data()), text.size()});
}

bool AutoPrecookReceiptMatches(const AutoPrecookReceipt& receipt, const std::string& canonical_root) {
	return receipt.version == AutoPrecookReceipt::CurrentVersion && !canonical_root.empty() &&
	       receipt.root == canonical_root;
}

bool HasValidManifestHeader(const std::filesystem::path& path) {
	if (path.empty()) {
		return false;
	}
	std::error_code ec;
	if (!std::filesystem::is_regular_file(path, ec) || ec) {
		return false;
	}
	const uint64_t size = std::filesystem::file_size(path, ec);
	if (ec || size == 0) {
		return false;
	}
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return false;
	}
	std::string line;
	for (uint32_t skipped = 0; skipped < 16u && std::getline(file, line); ++skipped) {
		if (!line.empty() && line.back() == '\r') {
			line.pop_back();
		}
		if (line.empty()) {
			continue;
		}
		uint64_t format = 0;
		return std::string_view(line).starts_with(ManifestHeader) &&
		       ManifestText::ParseNumber(std::string_view(line).substr(ManifestHeader.size()), format) &&
		       format == ManifestFormat;
	}
	return false;
}

bool ShouldWriteAutoPrecookReceipt(bool wrote_manifest, uint64_t files_scanned, uint64_t skipped_media,
                                   uint64_t read_failures) {
	return wrote_manifest && read_failures == 0 && (files_scanned > 0 || skipped_media > 0);
}

bool IsAutoPrecookNeeded(const std::filesystem::path&           cache_dir, const std::string& stem,
                         const std::filesystem::path&           app_root,
                         std::span<const std::filesystem::path> manifest_dirs) {
	if (!Config::AutoPrecookEnabled() || !Config::PipelineManifestEnabled() || !Config::ShaderCacheEnabled() ||
	    Config::PipelineManifestRecord() || stem.empty() || app_root.empty()) {
		return false;
	}
	std::error_code error;
	const auto      canonical_root = std::filesystem::canonical(app_root, error);
	if (error || !std::filesystem::is_directory(canonical_root, error)) {
		return false;
	}
	const auto has_manifest_in = [&](const std::filesystem::path& folder) {
		if (folder.empty()) return false;
		return HasValidManifestHeader(folder / (stem + ".compute.kpm")) ||
		       HasValidManifestHeader(folder / (stem + ".shared.kpm"));
	};
	if (has_manifest_in(cache_dir)) {
		return false;
	}
	for (const auto& folder: manifest_dirs) {
		if (has_manifest_in(folder)) {
			return false;
		}
	}
	const auto is_nonempty_file = [](const std::filesystem::path& p) {
		std::error_code ec;
		return std::filesystem::is_regular_file(p, ec) && !ec && std::filesystem::file_size(p, ec) > 0 && !ec;
	};
	if (HasValidManifestHeader(cache_dir / (stem + ".kpm")) && is_nonempty_file(cache_dir / (stem + ".code"))) {
		return false;
	}
	const auto receipt = ReadAutoPrecookReceipt(AutoPrecookReceiptPath(cache_dir, stem));
	if (receipt && AutoPrecookReceiptMatches(*receipt, Common::PathToString(canonical_root))) {
		return false;
	}
	return true;
}

AutoPrecookFileTier ClassifyAutoPrecookRawFile(const std::filesystem::path& path, uint64_t file_size) {
	auto lower = [](std::string text) {
		std::ranges::transform(text, text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		return text;
	};
	const std::string name = lower(Common::PathToString(path.filename()));
	const std::string ext  = lower(Common::PathToString(path.extension()));

	constexpr std::array<std::string_view, 30> MediaExtensions {
	    ".bk2", ".bik", ".mp4",  ".m4v",  ".mov",  ".webm", ".mkv", ".avi",  ".pam",  ".usm",
	    ".wem", ".bnk", ".bank", ".awb",  ".acb",  ".ogg",  ".wav", ".mp3",  ".flac", ".at9",
	    ".opus", ".ttf", ".otf", ".png",  ".jpg",  ".jpeg", ".webp", ".bmp", ".tga",  ".dds",
	};
	if (ext == ".ress" || ext == ".resource" || std::ranges::find(MediaExtensions, ext) != MediaExtensions.end()) {
		return AutoPrecookFileTier::SkipMedia;
	}
	constexpr std::array<std::string_view, 9> ShaderExtensions {
	    ".prx", ".sprx", ".elf", ".cache", ".fxc", ".pso", ".cso", ".shb", ".sb",
	};
	if (name == "eboot.bin" || name.find("shader") != std::string::npos ||
	    std::ranges::find(ShaderExtensions, ext) != ShaderExtensions.end() ||
	    file_size <= MaxExhaustiveRawBytes) {
		return AutoPrecookFileTier::Exhaustive;
	}
	return AutoPrecookFileTier::StridedProbe;
}

namespace {

uint8_t UnrealChunkPriorityTier(std::string_view lower, uint8_t container_tier = 255u) {
	size_t search_from = 0;
	while (true) {
		const auto chunk_pos = lower.find("chunk", search_from);
		if (chunk_pos == std::string_view::npos) {
			return container_tier < 255u ? container_tier : 1u;
		}
		size_t digits_at = chunk_pos + 5u;
		if (digits_at >= lower.size() || !std::isdigit(static_cast<unsigned char>(lower[digits_at]))) {
			search_from = digits_at;
			continue;
		}
		uint64_t chunk_index = 0;
		while (digits_at < lower.size() && std::isdigit(static_cast<unsigned char>(lower[digits_at]))) {
			chunk_index = chunk_index * 10u + static_cast<uint64_t>(lower[digits_at] - '0');
			if (chunk_index >= 253u) {
				return 254u;
			}
			++digits_at;
		}
		return static_cast<uint8_t>(1u + chunk_index);
	}
}

std::string LowerBasename(std::string_view entry_name) {
	const auto slash = entry_name.find_last_of("/\\");
	const auto name  = slash == std::string_view::npos ? entry_name : entry_name.substr(slash + 1u);
	std::string lower;
	lower.reserve(name.size());
	for (unsigned char c: name) {
		lower.push_back(static_cast<char>(std::tolower(c)));
	}
	return lower;
}

}

uint8_t UnrealArchivePriorityTier(std::string_view entry_name, uint8_t container_tier) {
	const std::string lower = LowerBasename(entry_name);
	if (!lower.ends_with(".ushaderbytecode") && !lower.ends_with(".pak") &&
	    !lower.ends_with(".utoc") && !lower.ends_with(".ucas")) {
		return 255u;
	}
	if (lower.find("shaderarchive-global") != std::string::npos || lower.starts_with("global-") ||
	    lower.starts_with("global_") || lower == "global.pak" || lower == "global.utoc" || lower == "global.ucas") {
		return 0u;
	}
	return UnrealChunkPriorityTier(lower, container_tier);
}

uint8_t UnrealIoStorePriorityTier(std::string_view entry_name) {
	const std::string lower = LowerBasename(entry_name);
	if (!lower.ends_with(".utoc") && !lower.ends_with(".ucas")) {
		return 255u;
	}
	if (lower == "global.utoc" || lower == "global.ucas" || lower.starts_with("global-") ||
	    lower.starts_with("global_") || lower.find("shaderarchive-global") != std::string::npos) {
		return 0u;
	}
	return UnrealChunkPriorityTier(lower);
}

std::filesystem::path StaleComputePath(const std::filesystem::path& cache_dir, const std::string& stem) {
	return cache_dir / (stem + ".stale");
}

std::unordered_set<uint64_t> ReadStaleComputeIdentities(const std::filesystem::path& path, uint64_t build_stamp) {
	std::unordered_set<uint64_t> identities;
	std::ifstream                file(path);
	if (!file) {
		return identities;
	}
	std::string line;
	if (!std::getline(file, line)) {
		return identities;
	}
	if (!line.empty() && line.back() == '\r') line.pop_back();
	if (line != StaleComputeHeader) {
		return identities;
	}
	if (!std::getline(file, line)) {
		return identities;
	}
	if (!line.empty() && line.back() == '\r') line.pop_back();
	const std::string_view stamp_prefix = "stamp=";
	if (!std::string_view(line).starts_with(stamp_prefix)) {
		return identities;
	}
	uint64_t file_stamp = 0;
	if (!ManifestText::ParseNumber(std::string_view(line).substr(stamp_prefix.size()), file_stamp, 16) ||
	    file_stamp != build_stamp) {
		return identities;
	}
	while (std::getline(file, line)) {
		if (!line.empty() && line.back() == '\r') line.pop_back();
		if (line.empty()) continue;
		uint64_t id = 0;
		if (ManifestText::ParseNumber(line, id, 16)) {
			identities.insert(id);
		}
	}
	return identities;
}

bool WriteStaleComputeIdentities(const std::filesystem::path& path, uint64_t build_stamp,
                                 const std::unordered_set<uint64_t>& identities) {
	std::vector<uint64_t> sorted(identities.begin(), identities.end());
	std::ranges::sort(sorted);
	std::string text = fmt::format("{}\nstamp={:016x}\n", StaleComputeHeader, build_stamp);
	text.reserve(text.size() + sorted.size() * 17u);
	for (const auto id: sorted) {
		fmt::format_to(std::back_inserter(text), "{:016x}\n", id);
	}
	return WriteAtomicBytes(path, {reinterpret_cast<const uint8_t*>(text.data()), text.size()});
}

void ExtractComputeRecipesFromBytes(std::span<const uint8_t> data, std::vector<ExtractedComputeRecipe>& out) {
	const std::string_view text(reinterpret_cast<const char*>(data.data()), data.size());
	for (size_t at = text.find(CreationMagic); at != std::string_view::npos; at = text.find(CreationMagic, at + 8u)) {
		if (data.size() - at < MinHeaderSize) {
			break;
		}
		const uint32_t header_size = ReadU32(data.data() + at + 64u);
		const uint32_t code_size   = ReadU32(data.data() + at + 68u);
		if (header_size < MinHeaderSize || header_size > data.size() - at || code_size < FooterSize ||
		    code_size > data.size() - at - header_size) {
			continue;
		}
		const size_t code_at   = at + header_size;
		const size_t footer_at = code_at + code_size - FooterSize;
		if (std::memcmp(data.data() + footer_at, FooterMagic.data(), FooterMagic.size()) != 0) {
			continue;
		}
		const uint32_t version  = ReadU32(data.data() + footer_at + 16u);
		const uint32_t length   = ReadU32(data.data() + footer_at + 20u);
		const uint32_t constants = ReadU32(data.data() + footer_at + 24u);
		const uint32_t metadata = ReadU32(data.data() + footer_at + 28u);
		const uint64_t words_size = ((uint64_t {length} + 15u) & ~15ull) + constants;
		if (version != 1u || length == 0u || (words_size % 4u) != 0u) {
			continue;
		}
		const uint64_t padded_total = ((words_size + 15u) & ~15ull) + ((uint64_t {metadata} + 15u) & ~15ull);
		if (padded_total != code_size - FooterSize) {
			continue;
		}
		const uint8_t stage = data[at + 90u];
		if (stage != 0u) {
			continue;
		}
		ComputeHeader header {};
		if (!ParseRecipeHeader(data, at, header_size, header)) {
			continue;
		}
		const uint64_t hash = XXH3_64bits(data.data() + code_at, static_cast<size_t>(words_size));
		out.push_back({.code_hash = hash, .header = header});
	}
}

bool IsLeafFunctionCode(std::span<const uint32_t> words) {
	if (words.empty() || words.size() > MaxLeafWords) {
		return false;
	}
	return std::ranges::find(words, EndProgram) == words.end();
}

bool WriteManifestAtomic(const std::filesystem::path& path, const PipelineManifest& manifest) {
	const auto bytes = SaveManifest(manifest);
	return WriteAtomicBytes(path, bytes);
}

bool WriteComputeManifestAtomic(const std::filesystem::path& path, const std::vector<ManifestModule>& modules) {
	PipelineManifest manifest;
	manifest.modules = modules;
	return WriteManifestAtomic(path, manifest);
}

}
