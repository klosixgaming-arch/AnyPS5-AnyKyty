#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_AUTOPRECOOK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_AUTOPRECOOK_H_

#include "ComputePrepare.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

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

[[nodiscard]] bool IsAutoPrecookNeeded(const std::filesystem::path& cache_dir, const std::string& stem,
                                       const std::filesystem::path& app_root);

void ExtractComputeRecipesFromBytes(std::span<const uint8_t> data, std::vector<ExtractedComputeRecipe>& out);

[[nodiscard]] bool IsLeafFunctionCode(std::span<const uint32_t> words);

bool WriteComputeManifestAtomic(const std::filesystem::path& path, const std::vector<ManifestModule>& modules);

}

#endif
