#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_WARMMANIFEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_WARMMANIFEST_H_

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

enum class WarmManifestMode : uint8_t {
	Off    = 0,
	On     = 1,
	Verify = 2,
};

enum class WarmEntryKind : uint8_t {
	None            = 0,
	Compute         = 1,
	GraphicsWhole   = 2,
	GraphicsLibPair = 3,
	StageLibrary    = 4,
};

enum class WarmDecision : uint8_t {
	Miss   = 0,
	Skip   = 1,
	Verify = 2,
};

struct WarmCheckResult {
	WarmDecision  decision      = WarmDecision::Miss;
	WarmEntryKind kind          = WarmEntryKind::None;
	uint64_t      binary_hash_a = 0;
	uint64_t      binary_hash_b = 0;
};

struct WarmManifestStats {
	uint64_t loaded_entries = 0;
	uint64_t present_bins   = 0;
	uint64_t trial_selected = 0;
	uint64_t skipped        = 0;
	uint64_t trial_passed   = 0;
	uint64_t trial_failed   = 0;
	uint64_t recorded       = 0;
	bool     invalidated    = false;
};

struct WarmManifestIdentityInputs {
	std::span<const uint8_t> store_header;
	uint64_t                 device_key_hash       = 0;
	bool                     split_descriptor_sets = false;
	bool                     gpl_enabled           = false;
	bool                     mesh_shader_enabled   = false;
	bool                     native_ray_tracing    = false;
	bool                     rt_emulation          = false;
	bool                     breadcrumbs_per_op    = false;
	bool                     vulkan_validation     = false;
	uint32_t                 rt_oracle             = 0;
	uint32_t                 table_xpr             = 0;
};

[[nodiscard]] WarmManifestMode ParseWarmManifestMode(std::string_view value);
[[nodiscard]] WarmManifestMode ConfiguredWarmManifestMode();
[[nodiscard]] uint64_t         ComputeWarmManifestIdentity(const WarmManifestIdentityInputs& inputs);
[[nodiscard]] uint64_t         StageLibraryWarmKey(uint64_t pipeline_key_hash, bool native);

class WarmManifest {
public:
	static constexpr size_t MaxTrialEntries = 64u;
	static constexpr size_t MaxKeptFiles    = 4u;

	struct Entry {
		uint64_t key           = 0;
		uint64_t binary_hash_a = 0;
		uint64_t binary_hash_b = 0;
		uint8_t  kind          = 0;
		uint8_t  reserved[7] {};
	};
	static_assert(sizeof(Entry) == 32u);

	WarmManifest() = default;

	bool Open(const std::filesystem::path& cache_dir, const std::string& stem, uint64_t identity,
	          uint64_t device_key_hash, const std::filesystem::path& binary_dir, WarmManifestMode mode,
	          uint64_t trial_seed = 0);

	[[nodiscard]] bool Active() const noexcept {
		return m_open && m_mode != WarmManifestMode::Off;
	}
	[[nodiscard]] WarmManifestMode Mode() const noexcept {
		return m_mode;
	}
	[[nodiscard]] const std::filesystem::path& Path() const noexcept {
		return m_path;
	}

	[[nodiscard]] WarmCheckResult Check(WarmEntryKind kind, uint64_t key) const;
	[[nodiscard]] WarmCheckResult CheckGraphics(uint64_t pipeline_key_hash) const;

	bool RecordVerification(WarmEntryKind kind, uint64_t key, uint64_t actual_hash_a, uint64_t actual_hash_b,
	                        bool on_disk);
	void Note(WarmEntryKind kind, uint64_t key, uint64_t binary_hash_a, uint64_t binary_hash_b = 0);

	bool                          Save();
	[[nodiscard]] WarmManifestStats Stats() const;

private:
	struct RecordKey {
		uint64_t key  = 0;
		uint8_t  kind = 0;

		bool operator==(const RecordKey&) const = default;
	};

	struct RecordKeyHash {
		size_t operator()(const RecordKey& k) const noexcept;
	};

	struct BinaryPair {
		uint64_t a = 0;
		uint64_t b = 0;
	};

	[[nodiscard]] const Entry* FindLoaded(WarmEntryKind kind, uint64_t key) const;
	[[nodiscard]] bool         BinaryPresent(uint64_t hash) const;
	void                       PruneOldFiles() const;

	bool                          m_open            = false;
	WarmManifestMode              m_mode            = WarmManifestMode::Off;
	std::filesystem::path         m_cache_dir;
	std::string                   m_stem;
	std::filesystem::path         m_path;
	uint64_t                      m_identity        = 0;
	uint64_t                      m_device_key_hash = 0;
	std::vector<Entry>            m_loaded;
	std::unordered_set<uint64_t>  m_present_bins;
	std::unordered_set<RecordKey, RecordKeyHash> m_trial_keys;

	mutable std::atomic<bool>     m_invalidated {false};
	mutable std::atomic<uint64_t> m_skipped {0};
	std::atomic<uint64_t>         m_trial_passed {0};
	std::atomic<uint64_t>         m_trial_failed {0};

	mutable std::mutex                                     m_save_mutex;
	mutable std::mutex                                     m_mutex;
	std::unordered_map<RecordKey, BinaryPair, RecordKeyHash> m_recorded;
	uint64_t                                               m_dirty_gen = 0;
	uint64_t                                               m_saved_gen = 0;
};

}

#endif
