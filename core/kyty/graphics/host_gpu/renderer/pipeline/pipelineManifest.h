#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINEMANIFEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINEMANIFEST_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace Libs::Graphics {

namespace ManifestText {

inline bool ParseNumber(std::string_view text, uint64_t& value, int base = 10) {
	if (text.empty()) return false;
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
	return error == std::errc() && end == text.data() + text.size();
}

inline std::vector<std::string_view> Split(std::string_view text, char separator) {
	std::vector<std::string_view> parts;
	for (size_t start = 0;;) {
		const auto end = text.find(separator, start);
		parts.push_back(text.substr(start, end == std::string_view::npos ? end : end - start));
		if (end == std::string_view::npos) return parts;
		start = end + 1;
	}
}

}

inline constexpr uint32_t ManifestFormat = 1;

struct ManifestModule {
	ShaderType stage = ShaderType::Unknown;
	uint64_t code_hash        = 0;
	uint64_t back_hash        = 0;
	uint32_t user_data_count  = 0;
	uint32_t push_data_cursor = 0;
	bool runtime_buffers      = false;
	bool runtime_samplers     = false;
	bool generic_graphics     = false;
	std::variant<ShaderVertexInputInfo, ShaderPixelInputInfo, ShaderComputeInputInfo> input;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t> function_code;
	bool from_assets = false;
	bool from_compute_manifest = false;

	[[nodiscard]] uint64_t ProgramHash() const;
};

struct ManifestPipeline {
	static constexpr uint32_t NoStage = UINT32_MAX;

	std::array<uint32_t, 4> stages {NoStage, NoStage, NoStage, NoStage};
	bool plain_pixel = false;
	GraphicsPipelineKey key {};
	ManifestFloatModes  float_modes {};
	bool from_assets = false;
	bool pre_rasterization_library = false;
};

struct PipelineManifest {
	std::vector<ManifestModule>                                   modules;
	std::vector<ManifestPipeline>                                 pipelines;
	std::vector<std::pair<uint64_t, ShaderTessellationInputInfo>> tessellation_layouts;
};

bool WriteShaderInventory(const std::filesystem::path& root, std::span<const std::filesystem::path> images,
                          std::ostream& code_store,
                          std::ostream& creation_records, std::ostream& shipped_recipes, std::ostream& report,
                          uint32_t threads = 0, std::ostream* shader_order = nullptr);

[[nodiscard]] std::optional<ShaderRecompiler::ShaderSource> PrepareManifestShader(
    const ManifestModule& record, std::span<const uint32_t> code,
    const ShaderRecompiler::CompileOptions& options, std::string& refusal);
[[nodiscard]] bool AdaptComputeSpecialization(const ShaderRecompiler::IR::ResourcePlan& plan,
                                              ShaderRecompiler::IR::ResourceSpecialization& specialization);
[[nodiscard]] bool ResolveManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::Program& program,
                                                 const ShaderRecompiler::IR::ResourcePlan& plan,
                                                 ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                                 std::string& refusal, bool* adapted = nullptr);
[[nodiscard]] bool ManifestGuestTraversalWorthRetrying(std::string_view refusal);
void FinishManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::ResourcePlan& plan,
                                  bool runtime_stride, ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                  ShaderRecompiler::IR::ResourceSpecialization* addressed = nullptr);
void NormalizeManifestSpecialization(const ManifestModule& record, const ShaderRecompiler::IR::ResourcePlan& plan,
                                     bool runtime_stride, ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                     ShaderRecompiler::IR::ResourceSpecialization* addressed = nullptr);

void NormalizeManifestInput(ManifestModule& module);

[[nodiscard]] std::vector<uint8_t> SaveManifest(const PipelineManifest& manifest);
bool LoadManifest(std::span<const uint8_t> bytes, PipelineManifest& manifest,
                  uint32_t* skipped = nullptr, std::vector<std::string>* unlinked = nullptr);

[[nodiscard]] uint64_t ManifestModuleIdentity(const ManifestModule&     module,
                                              std::span<const uint32_t> static_state);
[[nodiscard]] uint64_t ManifestPipelineIdentity(const ManifestPipeline& pipeline);
[[nodiscard]] bool           ManifestHasGenericForm(const ManifestModule& module);
[[nodiscard]] ManifestModule ManifestGenericForm(const ManifestModule& module);
[[nodiscard]] bool           ManifestServedByGenericForm(const ManifestModule& module);
void MergeLoadedManifest(PipelineManifest& all, std::unordered_map<uint64_t, uint32_t>& module_index,
                         std::unordered_map<uint64_t, uint32_t>& pipeline_index, std::unordered_set<uint32_t>& mixed_float_modes,
                         PipelineManifest& loaded, bool generic_forms, const std::function<void(ManifestModule&)>& host_input,
                         std::vector<uint32_t>* exact_map = nullptr, std::vector<uint32_t>* generic_map = nullptr);
size_t PruneStaleComputeModules(PipelineManifest& manifest, const std::unordered_set<uint64_t>& stale_identities,
                                const std::function<void(ManifestModule&)>& set_host_input = {});
[[nodiscard]] ManifestFloatModes ReadManifestFloatModes(const HW::Shader&             shaders,
                                                        const std::array<uint64_t, 4>& stage_ids);

struct ComputeRecipeVariant {
	ShaderComputeInputInfo                       input {};
	ShaderRecompiler::IR::ResourceSpecialization specialization;
};

[[nodiscard]] std::vector<ComputeRecipeVariant> SynthesizeComputeVariants(
    const ShaderComputeInputInfo&             base_input,
    const ShaderRecompiler::IR::Program&      program,
    const ShaderRecompiler::IR::ResourcePlan& plan,
    std::span<const ManifestModule>           recorded);

}

#endif
