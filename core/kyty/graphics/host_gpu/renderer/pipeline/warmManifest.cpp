#include "graphics/host_gpu/renderer/pipeline/warmManifest.h"

#include "common/common.h"

#include <fmt/format.h>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr std::array<char, 8> WarmMagic {'K', 'Y', 'T', 'Y', 'W', 'M', '0', '1'};
constexpr uint32_t            MaxWarmEntries         = 4'000'000u;
constexpr uint64_t            MinPipelineBinaryBytes = 84u;
constexpr auto                StaleTmpAge            = std::chrono::seconds(60);

struct WarmHeader {
	std::array<char, 8> magic {};
	uint64_t            identity        = 0;
	uint64_t            device_key_hash = 0;
	uint32_t            entry_count     = 0;
	uint32_t            reserved        = 0;
};
static_assert(sizeof(WarmHeader) == 32u);

std::atomic<uint64_t> g_temp_seq {0};

uint64_t CurrentProcessId() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint64_t>(_getpid());
#else
	return static_cast<uint64_t>(getpid());
#endif
}

bool EntryLess(const WarmManifest::Entry& a, const WarmManifest::Entry& b) {
	if (a.kind != b.kind) return a.kind < b.kind;
	return a.key < b.key;
}

bool ParseHex64(std::string_view text, uint64_t& out) {
	if (text.size() != 16u) return false;
	for (const char c: text) {
		const bool lower_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
		if (!lower_hex) return false;
	}
	uint64_t value = 0;
	const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
	if (ec != std::errc {} || ptr != text.data() + text.size()) return false;
	out = value;
	return true;
}

void ScanPresentBinaries(const std::filesystem::path& binary_dir, uint64_t device_key_hash,
                         std::unordered_set<uint64_t>& out) {
	const std::string expected_prefix = fmt::format("{:016x}-", device_key_hash);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const std::wstring pattern = (binary_dir / fmt::format("{:016x}-*.bin", device_key_hash)).native();
	WIN32_FIND_DATAW   data {};
	HANDLE             handle = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &data, FindExSearchNameMatch,
	                                             nullptr, FIND_FIRST_EX_LARGE_FETCH);
	if (handle == INVALID_HANDLE_VALUE) {
		return;
	}
	do {
		if ((data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
		uint64_t size = (uint64_t {data.nFileSizeHigh} << 32u) | uint64_t {data.nFileSizeLow};
		if (size == 0 && (data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
			std::error_code sz_ec;
			const auto      target_path = binary_dir / data.cFileName;
			if (!std::filesystem::is_regular_file(target_path, sz_ec) || sz_ec) continue;
			size = std::filesystem::file_size(target_path, sz_ec);
			if (sz_ec) continue;
		}
		if (size < MinPipelineBinaryBytes) continue;
		std::array<char, 37> ascii {};
		size_t               len = 0;
		bool                 ok  = true;
		for (; data.cFileName[len] != L'\0'; ++len) {
			if (len >= ascii.size() || data.cFileName[len] > 0x7fu) {
				ok = false;
				break;
			}
			ascii[len] = static_cast<char>(data.cFileName[len]);
		}
		if (!ok || len != 37u) continue;
		const std::string_view name(ascii.data(), ascii.size());
		if (!name.starts_with(expected_prefix) || !name.ends_with(".bin")) continue;
		uint64_t pipeline_hash = 0;
		if (ParseHex64(name.substr(17u, 16u), pipeline_hash)) {
			out.insert(pipeline_hash);
		}
	} while (FindNextFileW(handle, &data) != 0);
	FindClose(handle);
#else
	DIR* dir = opendir(binary_dir.c_str());
	if (dir == nullptr) {
		return;
	}
	const int dfd = dirfd(dir);
	while (const dirent* ent = readdir(dir)) {
		if (ent->d_type != DT_REG && ent->d_type != DT_LNK && ent->d_type != DT_UNKNOWN) continue;
		const std::string_view name(ent->d_name);
		if (name.size() != 37u || !name.starts_with(expected_prefix) || !name.ends_with(".bin")) continue;
		uint64_t pipeline_hash = 0;
		if (!ParseHex64(name.substr(17u, 16u), pipeline_hash)) continue;
		struct stat st {};
		if (dfd >= 0 && fstatat(dfd, ent->d_name, &st, 0) == 0 && S_ISREG(st.st_mode) &&
		    static_cast<uint64_t>(st.st_size) >= MinPipelineBinaryBytes) {
			out.insert(pipeline_hash);
		}
	}
	closedir(dir);
#endif
}

bool ValidEntry(const WarmManifest::Entry& entry) {
	if (entry.binary_hash_a == 0) return false;
	for (const uint8_t byte: entry.reserved) {
		if (byte != 0) return false;
	}
	switch (static_cast<WarmEntryKind>(entry.kind)) {
		case WarmEntryKind::Compute:
		case WarmEntryKind::GraphicsWhole:
		case WarmEntryKind::StageLibrary: return entry.binary_hash_b == 0;
		case WarmEntryKind::GraphicsLibPair: return entry.binary_hash_b != 0;
		case WarmEntryKind::None:
		default: return false;
	}
}

std::string LowerTrimmed(std::string_view value) {
	while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) value.remove_prefix(1);
	while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.remove_suffix(1);
	std::string out(value.size(), '\0');
	std::ranges::transform(value, out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return out;
}

}

size_t WarmManifest::RecordKeyHash::operator()(const RecordKey& k) const noexcept {
	const uint64_t mixed = k.key ^ (static_cast<uint64_t>(k.kind) * 0x9E3779B97F4A7C15ull);
	return static_cast<size_t>(mixed ^ (mixed >> 32u));
}

WarmManifestMode ParseWarmManifestMode(std::string_view value) {
	const auto lower = LowerTrimmed(value);
	if (lower.empty() || lower == "1" || lower == "on" || lower == "true" || lower == "yes") {
		return WarmManifestMode::On;
	}
	if (lower == "0" || lower == "off" || lower == "false" || lower == "no") {
		return WarmManifestMode::Off;
	}
	if (lower == "verify") {
		return WarmManifestMode::Verify;
	}
	return WarmManifestMode::On;
}

WarmManifestMode ConfiguredWarmManifestMode() {
	const char* value = std::getenv("KYTY_WARM_MANIFEST");
	if (value == nullptr) return WarmManifestMode::On;
	const auto lower = LowerTrimmed(value);
	if (lower.empty() || lower == "1" || lower == "on" || lower == "true" || lower == "yes" ||
	    lower == "0" || lower == "off" || lower == "false" || lower == "no" || lower == "verify") {
		return ParseWarmManifestMode(lower);
	}
	std::fprintf(stderr, "Pipeline warm manifest: unrecognized KYTY_WARM_MANIFEST='%s'; using 'on'\n", value);
	return WarmManifestMode::On;
}

uint64_t ComputeWarmManifestIdentity(const WarmManifestIdentityInputs& inputs) {
	XXH3_state_t* state = XXH3_createState();
	if (state == nullptr) return 0;
	XXH3_64bits_reset(state);
	constexpr std::string_view Tag = "kyty-warm-v1";
	XXH3_64bits_update(state, Tag.data(), Tag.size());
	const uint64_t header_len = inputs.store_header.size();
	XXH3_64bits_update(state, &header_len, sizeof(header_len));
	if (!inputs.store_header.empty()) {
		XXH3_64bits_update(state, inputs.store_header.data(), inputs.store_header.size());
	}
	const uint64_t flags = (inputs.split_descriptor_sets ? 1ull << 0u : 0ull) |
	                       (inputs.gpl_enabled ? 1ull << 1u : 0ull) |
	                       (inputs.mesh_shader_enabled ? 1ull << 2u : 0ull) |
	                       (inputs.native_ray_tracing ? 1ull << 3u : 0ull) |
	                       (inputs.rt_emulation ? 1ull << 4u : 0ull) |
	                       (inputs.breadcrumbs_per_op ? 1ull << 5u : 0ull) |
	                       (inputs.vulkan_validation ? 1ull << 6u : 0ull);
	const std::array<uint64_t, 4> words {
	    inputs.device_key_hash,
	    flags,
	    inputs.rt_oracle,
	    inputs.table_xpr,
	};
	XXH3_64bits_update(state, words.data(), sizeof(words));
	const uint64_t digest = XXH3_64bits_digest(state);
	XXH3_freeState(state);
	return digest;
}

uint64_t StageLibraryWarmKey(uint64_t pipeline_key_hash, bool native) {
	const std::array<uint64_t, 2> raw {pipeline_key_hash, native ? 1ull : 0ull};
	return XXH3_64bits(raw.data(), sizeof(raw));
}

bool WarmManifest::Open(const std::filesystem::path& cache_dir, const std::string& stem, uint64_t identity,
                        uint64_t device_key_hash, const std::filesystem::path& binary_dir, WarmManifestMode mode,
                        uint64_t trial_seed) {
	m_open            = false;
	m_mode            = mode;
	m_cache_dir       = cache_dir;
	m_stem            = stem;
	m_identity        = identity;
	m_device_key_hash = device_key_hash;
	m_loaded.clear();
	m_present_bins.clear();
	m_trial_keys.clear();
	m_invalidated.store(false, std::memory_order_relaxed);
	m_skipped.store(0, std::memory_order_relaxed);
	m_trial_passed.store(0, std::memory_order_relaxed);
	m_trial_failed.store(0, std::memory_order_relaxed);
	{
		std::scoped_lock lock(m_mutex);
		m_recorded.clear();
		m_dirty_gen = 0;
		m_saved_gen = 0;
	}
	if (mode == WarmManifestMode::Off || cache_dir.empty() || stem.empty() || identity == 0 || device_key_hash == 0 ||
	    binary_dir.empty()) {
		return false;
	}
	m_path = cache_dir / fmt::format("{}.warm-v1-{:016x}.bin", stem, identity);
	m_open = true;

	std::error_code ec;
	if (!std::filesystem::is_regular_file(m_path, ec) || ec) {
		return false;
	}
	const uint64_t file_size = std::filesystem::file_size(m_path, ec);
	if (ec || file_size < sizeof(WarmHeader) + sizeof(uint64_t) ||
	    file_size > sizeof(WarmHeader) + sizeof(uint64_t) + uint64_t {MaxWarmEntries} * sizeof(Entry)) {
		return false;
	}
	std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
	{
		std::ifstream in(m_path, std::ios::binary);
		if (!in || !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
			return false;
		}
	}
	WarmHeader header {};
	std::memcpy(&header, bytes.data(), sizeof(header));
	if (header.magic != WarmMagic || header.identity != identity || header.device_key_hash != device_key_hash ||
	    header.reserved != 0 || header.entry_count > MaxWarmEntries) {
		return false;
	}
	const uint64_t expected_size =
	    sizeof(WarmHeader) + uint64_t {header.entry_count} * sizeof(Entry) + sizeof(uint64_t);
	if (file_size != expected_size) {
		return false;
	}
	uint64_t stored_checksum = 0;
	std::memcpy(&stored_checksum, bytes.data() + bytes.size() - sizeof(uint64_t), sizeof(uint64_t));
	const uint64_t computed_checksum = XXH3_64bits(bytes.data(), bytes.size() - sizeof(uint64_t));
	if (stored_checksum != computed_checksum) {
		return false;
	}

	std::vector<Entry> parsed(header.entry_count);
	if (header.entry_count != 0) {
		std::memcpy(parsed.data(), bytes.data() + sizeof(WarmHeader),
		            static_cast<size_t>(header.entry_count) * sizeof(Entry));
	}
	for (size_t i = 0; i < parsed.size(); ++i) {
		if (!ValidEntry(parsed[i])) return false;
		if (i > 0 && !EntryLess(parsed[i - 1], parsed[i])) return false;
	}

	if (!parsed.empty()) {
		m_present_bins.reserve(parsed.size());
		ScanPresentBinaries(binary_dir, device_key_hash, m_present_bins);
	}

	m_loaded = std::move(parsed);
	if (m_mode == WarmManifestMode::On && !m_loaded.empty()) {
		const size_t   n     = m_loaded.size();
		const size_t   count = std::min<size_t>(MaxTrialEntries, n);
		const uint64_t seed  = trial_seed != 0
		                           ? trial_seed
		                           : static_cast<uint64_t>(
		                                 std::chrono::steady_clock::now().time_since_epoch().count());
		const size_t   start = static_cast<size_t>(seed % n);
		for (size_t k = 0; k < count; ++k) {
			const size_t idx = (start + (k * n) / count) % n;
			m_trial_keys.insert({m_loaded[idx].key, m_loaded[idx].kind});
		}
	}
	return !m_loaded.empty();
}

const WarmManifest::Entry* WarmManifest::FindLoaded(WarmEntryKind kind, uint64_t key) const {
	Entry probe {};
	probe.kind = static_cast<uint8_t>(kind);
	probe.key  = key;
	const auto it = std::lower_bound(m_loaded.begin(), m_loaded.end(), probe, EntryLess);
	if (it == m_loaded.end() || it->kind != probe.kind || it->key != probe.key) {
		return nullptr;
	}
	return &*it;
}

bool WarmManifest::BinaryPresent(uint64_t hash) const {
	return hash != 0 && m_present_bins.contains(hash);
}

WarmCheckResult WarmManifest::Check(WarmEntryKind kind, uint64_t key) const {
	if (!m_open || m_mode == WarmManifestMode::Off || m_invalidated.load(std::memory_order_acquire) ||
	    m_loaded.empty()) {
		return {};
	}
	const Entry* entry = FindLoaded(kind, key);
	if (entry == nullptr) return {};
	if (!BinaryPresent(entry->binary_hash_a)) return {};
	if (entry->binary_hash_b != 0 && !BinaryPresent(entry->binary_hash_b)) return {};
	if (m_mode == WarmManifestMode::Verify || m_trial_keys.contains({entry->key, entry->kind})) {
		return {.decision      = WarmDecision::Verify,
		        .kind          = kind,
		        .binary_hash_a = entry->binary_hash_a,
		        .binary_hash_b = entry->binary_hash_b};
	}
	m_skipped.fetch_add(1, std::memory_order_relaxed);
	return {.decision      = WarmDecision::Skip,
	        .kind          = kind,
	        .binary_hash_a = entry->binary_hash_a,
	        .binary_hash_b = entry->binary_hash_b};
}

WarmCheckResult WarmManifest::CheckGraphics(uint64_t pipeline_key_hash) const {
	if (const auto whole = Check(WarmEntryKind::GraphicsWhole, pipeline_key_hash);
	    whole.decision != WarmDecision::Miss) {
		return whole;
	}
	return Check(WarmEntryKind::GraphicsLibPair, pipeline_key_hash);
}

bool WarmManifest::RecordVerification(WarmEntryKind kind, uint64_t key, uint64_t actual_hash_a, uint64_t actual_hash_b,
                                      bool on_disk) {
	if (!m_open || m_mode == WarmManifestMode::Off) return false;
	const Entry* entry = FindLoaded(kind, key);
	if (entry == nullptr) return false;
	const bool ok = on_disk && actual_hash_a == entry->binary_hash_a && actual_hash_b == entry->binary_hash_b;
	if (ok) {
		m_trial_passed.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	m_trial_failed.fetch_add(1, std::memory_order_relaxed);
	m_invalidated.store(true, std::memory_order_release);
	{
		std::scoped_lock lock(m_mutex);
		++m_dirty_gen;
	}
	return false;
}

void WarmManifest::Note(WarmEntryKind kind, uint64_t key, uint64_t binary_hash_a, uint64_t binary_hash_b) {
	if (!m_open || m_mode == WarmManifestMode::Off || binary_hash_a == 0) return;
	if (kind == WarmEntryKind::GraphicsLibPair && binary_hash_b == 0) return;
	if (kind != WarmEntryKind::GraphicsLibPair) binary_hash_b = 0;

	if (!m_invalidated.load(std::memory_order_acquire)) {
		if (const Entry* existing = FindLoaded(kind, key);
		    existing != nullptr && existing->binary_hash_a == binary_hash_a &&
		    existing->binary_hash_b == binary_hash_b && BinaryPresent(binary_hash_a) &&
		    (binary_hash_b == 0 || BinaryPresent(binary_hash_b))) {
			return;
		}
	}
	std::scoped_lock lock(m_mutex);
	const RecordKey  rk {key, static_cast<uint8_t>(kind)};
	const auto       it = m_recorded.find(rk);
	if (it != m_recorded.end() && it->second.a == binary_hash_a && it->second.b == binary_hash_b) {
		return;
	}
	m_recorded[rk] = {binary_hash_a, binary_hash_b};
	++m_dirty_gen;
}

bool WarmManifest::Save() {
	std::scoped_lock   save_lock(m_save_mutex);
	std::vector<Entry> merged;
	uint64_t           snapshot_gen = 0;
	{
		std::scoped_lock lock(m_mutex);
		if (!m_open || m_mode == WarmManifestMode::Off || m_dirty_gen == m_saved_gen) {
			return false;
		}
		snapshot_gen = m_dirty_gen;
		std::unordered_map<RecordKey, BinaryPair, RecordKeyHash> combined;
		if (!m_invalidated.load(std::memory_order_acquire)) {
			combined.reserve(m_loaded.size() + m_recorded.size());
			for (const auto& entry: m_loaded) {
				if (BinaryPresent(entry.binary_hash_a) &&
				    (entry.binary_hash_b == 0 || BinaryPresent(entry.binary_hash_b))) {
					combined[{entry.key, entry.kind}] = {entry.binary_hash_a, entry.binary_hash_b};
				}
			}
		} else {
			combined.reserve(m_recorded.size());
		}
		for (const auto& [rk, pair]: m_recorded) {
			combined[rk] = pair;
		}
		for (const auto& [rk, pair]: combined) {
			if (static_cast<WarmEntryKind>(rk.kind) == WarmEntryKind::GraphicsLibPair &&
			    combined.contains({rk.key, static_cast<uint8_t>(WarmEntryKind::GraphicsWhole)})) {
				continue;
			}
			Entry out {};
			out.key           = rk.key;
			out.binary_hash_a = pair.a;
			out.binary_hash_b = pair.b;
			out.kind          = rk.kind;
			if (ValidEntry(out)) merged.push_back(out);
		}
	}
	std::sort(merged.begin(), merged.end(), EntryLess);
	if (merged.size() > MaxWarmEntries) {
		merged.resize(MaxWarmEntries);
	}

	WarmHeader header {};
	header.magic           = WarmMagic;
	header.identity        = m_identity;
	header.device_key_hash = m_device_key_hash;
	header.entry_count     = static_cast<uint32_t>(merged.size());

	const size_t         body_bytes = sizeof(WarmHeader) + merged.size() * sizeof(Entry);
	std::vector<uint8_t> buffer(body_bytes + sizeof(uint64_t));
	std::memcpy(buffer.data(), &header, sizeof(header));
	if (!merged.empty()) {
		std::memcpy(buffer.data() + sizeof(WarmHeader), merged.data(), merged.size() * sizeof(Entry));
	}
	const uint64_t checksum = XXH3_64bits(buffer.data(), body_bytes);
	std::memcpy(buffer.data() + body_bytes, &checksum, sizeof(checksum));

	std::error_code ec;
	std::filesystem::create_directories(m_path.parent_path(), ec);
	auto temp = m_path;
	temp += fmt::format(".tmp.{}.{}", CurrentProcessId(), g_temp_seq.fetch_add(1, std::memory_order_relaxed));
	bool ok = false;
	{
		std::ofstream out(temp, std::ios::binary | std::ios::trunc);
		if (out) {
			out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
			out.flush();
			out.close();
			ok = static_cast<bool>(out);
		}
	}
	if (ok) {
		std::filesystem::rename(temp, m_path, ec);
		ok = !ec;
	}
	if (!ok) {
		std::error_code rm_ec;
		std::filesystem::remove(temp, rm_ec);
		return false;
	}
	{
		std::scoped_lock lock(m_mutex);
		if (snapshot_gen > m_saved_gen) m_saved_gen = snapshot_gen;
	}
	PruneOldFiles();
	return true;
}

void WarmManifest::PruneOldFiles() const {
	if (m_cache_dir.empty() || m_stem.empty()) return;
	const std::string prefix = m_stem + ".warm-v1-";
	const auto        now    = std::filesystem::file_time_type::clock::now();
	struct Candidate {
		std::filesystem::path           path;
		std::filesystem::file_time_type mtime;
	};
	std::vector<Candidate> files;
	std::error_code        ec;
	for (std::filesystem::directory_iterator it(m_cache_dir, ec), end; !ec && it != end; it.increment(ec)) {
		std::error_code item_ec;
		if (!it->is_regular_file(item_ec) || item_ec) continue;
		const auto name = it->path().filename().string();
		if (!name.starts_with(prefix)) continue;
		const auto mtime = it->last_write_time(item_ec);
		if (item_ec) continue;
		if (name.find(".bin.tmp.") != std::string::npos) {
			if (now - mtime >= StaleTmpAge) {
				std::error_code rm_ec;
				std::filesystem::remove(it->path(), rm_ec);
			}
			continue;
		}
		if (!name.ends_with(".bin")) continue;
		files.push_back({it->path(), mtime});
	}
	if (files.size() <= MaxKeptFiles) return;
	std::sort(files.begin(), files.end(), [](const Candidate& a, const Candidate& b) { return a.mtime > b.mtime; });
	for (size_t i = MaxKeptFiles; i < files.size(); ++i) {
		if (files[i].path.filename() == m_path.filename()) continue;
		std::error_code rm_ec;
		std::filesystem::remove(files[i].path, rm_ec);
	}
}

WarmManifestStats WarmManifest::Stats() const {
	size_t recorded_count = 0;
	{
		std::scoped_lock lock(m_mutex);
		recorded_count = m_recorded.size();
	}
	return {
	    .loaded_entries = m_loaded.size(),
	    .present_bins   = m_present_bins.size(),
	    .trial_selected = m_trial_keys.size(),
	    .skipped        = m_skipped.load(std::memory_order_relaxed),
	    .trial_passed   = m_trial_passed.load(std::memory_order_relaxed),
	    .trial_failed   = m_trial_failed.load(std::memory_order_relaxed),
	    .recorded       = recorded_count,
	    .invalidated    = m_invalidated.load(std::memory_order_acquire),
	};
}

}
