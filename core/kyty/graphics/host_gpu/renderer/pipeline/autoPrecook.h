#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_AUTOPRECOOK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_AUTOPRECOOK_H_

#include "ComputePrepare.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

enum class AutoPrecookFileTier : uint8_t {
	SkipMedia,
	Exhaustive,
	StridedProbe,
};

struct ExtractedComputeRecipe {
	uint64_t      code_hash = 0;
	ComputeHeader header {};
};

struct AutoPrecookReceipt {
	static constexpr uint32_t CurrentVersion = 1;

	uint32_t    version         = CurrentVersion;
	std::string root;
	uint64_t    programs        = 0;
	uint64_t    compute_modules = 0;
};

[[nodiscard]] std::filesystem::path AutoPrecookReceiptPath(const std::filesystem::path& cache_dir,
                                                           const std::string&           stem);

[[nodiscard]] std::optional<AutoPrecookReceipt> ReadAutoPrecookReceipt(const std::filesystem::path& path);
bool WriteAutoPrecookReceipt(const std::filesystem::path& path, const AutoPrecookReceipt& receipt);
[[nodiscard]] bool AutoPrecookReceiptMatches(const AutoPrecookReceipt& receipt, const std::string& canonical_root);

[[nodiscard]] bool HasValidManifestHeader(const std::filesystem::path& path);

[[nodiscard]] bool IsAutoPrecookNeeded(const std::filesystem::path&           cache_dir, const std::string& stem,
                                       const std::filesystem::path&           app_root,
                                       std::span<const std::filesystem::path> manifest_dirs = {});

[[nodiscard]] bool ShouldWriteAutoPrecookReceipt(bool wrote_manifest, uint64_t files_scanned,
                                                 uint64_t skipped_media, uint64_t read_failures);

[[nodiscard]] AutoPrecookFileTier ClassifyAutoPrecookRawFile(const std::filesystem::path& path, uint64_t file_size);

struct AutoPrecookArchiveOrder {
	uint8_t  tier        = 255u;
	uint32_t entry_idx   = UINT32_MAX;
	uint32_t entry_count = 0u;
};

[[nodiscard]] inline bool BetterArchiveOrder(const AutoPrecookArchiveOrder& candidate,
                                             const AutoPrecookArchiveOrder& current) {
	return candidate.tier != current.tier ? candidate.tier < current.tier : candidate.entry_idx < current.entry_idx;
}

[[nodiscard]] uint8_t UnrealArchivePriorityTier(std::string_view entry_name, uint8_t container_tier = 255u);
[[nodiscard]] uint8_t UnrealIoStorePriorityTier(std::string_view entry_name);

[[nodiscard]] inline uint32_t ResolveProgramUseRank(bool has_listed_rank, uint32_t listed_rank, bool is_mapped,
                                                    uint8_t archive_tier, uint32_t mapped_rank,
                                                    uint32_t archive_rank_base, uint32_t no_rank) {
	if (has_listed_rank) return listed_rank;
	if (is_mapped) return mapped_rank;
	if (archive_tier < 255u) return archive_rank_base + archive_tier;
	return no_rank;
}

[[nodiscard]] std::filesystem::path StaleComputePath(const std::filesystem::path& cache_dir, const std::string& stem);
[[nodiscard]] std::unordered_set<uint64_t> ReadStaleComputeIdentities(const std::filesystem::path& path,
                                                                      uint64_t                     build_stamp);
bool WriteStaleComputeIdentities(const std::filesystem::path& path, uint64_t build_stamp,
                                 const std::unordered_set<uint64_t>& identities);

void ExtractComputeRecipesFromBytes(std::span<const uint8_t> data, std::vector<ExtractedComputeRecipe>& out);

[[nodiscard]] bool IsLeafFunctionCode(std::span<const uint32_t> words);

bool WriteAtomicBytes(const std::filesystem::path& path, std::span<const uint8_t> bytes);
bool WriteManifestAtomic(const std::filesystem::path& path, const PipelineManifest& manifest);
bool WriteComputeManifestAtomic(const std::filesystem::path& path, const std::vector<ManifestModule>& modules);

}

#endif
