#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::printf("FAILED: %s\n", what);
		g_failures++;
	}
}

constexpr ManifestFloatMode Mode(uint8_t float_mode, bool ieee, bool dx10_clamp) {
	return {.float_mode = float_mode, .ieee = ieee, .dx10_clamp = dx10_clamp, .recorded = true};
}

PipelineManifest DrawManifest() {
	PipelineManifest manifest;
	ManifestModule   vertex {.stage = ShaderType::Vertex, .code_hash = 0x1111222233334444ull};
	vertex.input.emplace<ShaderVertexInputInfo>().logical_stage = ShaderType::Vertex;
	ManifestModule pixel {.stage = ShaderType::Pixel, .code_hash = 0x5555666677778888ull};
	pixel.input.emplace<ShaderPixelInputInfo>();
	manifest.modules = {vertex, pixel};
	ManifestPipeline pipeline;
	pipeline.stages         = {0, ManifestPipeline::NoStage, ManifestPipeline::NoStage, 1};
	pipeline.float_modes[0] = Mode(0xc0, false, true);
	pipeline.float_modes[3] = Mode(0xf0, true, false);
	manifest.pipelines      = {pipeline};
	return manifest;
}

std::string Text(std::span<const uint8_t> bytes) {
	return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

std::vector<uint8_t> Bytes(std::string_view text) {
	return {text.begin(), text.end()};
}

std::string Replace(std::string text, std::string_view from, std::string_view to) {
	const auto at = text.find(from);
	if (at != std::string::npos) {
		text.replace(at, from.size(), to);
	}
	return text;
}

void GenericGraphicsRecipes() {
	auto manifest = DrawManifest();
	for (auto& module: manifest.modules) module.generic_graphics = true;
	const auto text = Text(SaveManifest(manifest));
	PipelineManifest loaded;
	uint32_t skipped = 0;
	Check(LoadManifest(Bytes(text), loaded, &skipped) && skipped == 0 && loaded.modules.size() == 2 &&
	      loaded.pipelines.size() == 1, "generic graphics signatures round trip");
	for (auto& module: loaded.modules) {
		Check(module.generic_graphics, "generic mode retained");
		const auto generic = ManifestModuleIdentity(module, {});
		module.generic_graphics = false;
		Check(generic != ManifestModuleIdentity(module, {}), "exact and generic identities differ");
	}
	for (const auto invalid: {" gg rb", " gg rs", " gg sb=-", " gg si=-", " gg ss=-"}) {
		Check(LoadManifest(Bytes(Replace(text, " gg", invalid)), loaded, &skipped) && skipped != 0 &&
		      loaded.pipelines.empty(), "an incompatible generic stage cannot link a pipeline");
	}
}

void RoundTrip() {
	const auto text = Text(SaveManifest(DrawManifest()));
	Check(text.find(" fv=c0.0.1") != std::string::npos, "the vertex stage's float mode is written");
	Check(text.find(" fp=f0.1.0") != std::string::npos, "the pixel stage's float mode is written");
	Check(text.find(" fh=") == std::string::npos && text.find(" fd=") == std::string::npos,
	      "stages without a module write no float mode");
	PipelineManifest loaded;
	uint32_t         skipped = 0;
	Check(LoadManifest(Bytes(text), loaded, &skipped), "the manifest loads");
	Check(skipped == 0 && loaded.pipelines.size() == 1, "the pipeline loads");
	if (loaded.pipelines.size() == 1) {
		const auto& modes = loaded.pipelines[0].float_modes;
		Check(modes[0] == Mode(0xc0, false, true), "the vertex stage's float mode reads back");
		Check(modes[3] == Mode(0xf0, true, false), "the pixel stage's float mode reads back");
		Check(!modes[1].recorded && !modes[2].recorded, "unrecorded stages stay unrecorded");
	}
	Check(Text(SaveManifest(loaded)) == text, "the manifest writes back the same");
}

void OlderManifest() {
	const auto text = Replace(Text(SaveManifest(DrawManifest())), " fv=c0.0.1 fp=f0.1.0", "");
	Check(text.find(" fv=") == std::string::npos, "the older line has no float modes");
	PipelineManifest loaded;
	uint32_t         skipped = 0;
	Check(LoadManifest(Bytes(text), loaded, &skipped), "a manifest without float modes loads");
	Check(skipped == 0 && loaded.pipelines.size() == 1, "its pipeline loads");
	if (loaded.pipelines.size() == 1) {
		for (const auto& mode: loaded.pipelines[0].float_modes) {
			Check(!mode.recorded, "its float modes are not recorded");
		}
	}
}

void OlderGraphicsCursors() {
	const auto canonical = Text(SaveManifest(DrawManifest()));
	auto older = Replace(canonical, " cur=33", " cur=11");
	older = Replace(older, " cur=19", "");
	Check(older != canonical, "the older draw uses different graphics cursors");
	PipelineManifest loaded;
	uint32_t skipped = 0;
	Check(LoadManifest(Bytes(older), loaded, &skipped) && skipped == 0, "the older draw loads");
	for (const auto& module: loaded.modules) {
		Check(module.push_data_cursor == ShaderRecompiler::IR::PushData::GraphicsStageCursor(module.stage),
		      "an older cursor selects the current stage window");
	}
	Check(Text(SaveManifest(loaded)) == canonical, "the older pipeline keeps its canonical stage references");
}

void BadFloatModes() {
	const auto text = Text(SaveManifest(DrawManifest()));
	for (const auto& [from, to]: {std::pair {" fp=f0.1.0", " fp=f0.1.0 fh=c0.0.0"},
	                             std::pair {" fp=f0.1.0", " fp=100.1.0"},
	                             std::pair {" fp=f0.1.0", " fp=f0.2.0"},
	                             std::pair {" fp=f0.1.0", " fp=f0.1"}}) {
		PipelineManifest loaded;
		uint32_t         skipped = 0;
		Check(LoadManifest(Bytes(Replace(text, from, to)), loaded, &skipped), "the manifest loads");
		Check(skipped == 1 && loaded.pipelines.empty(), "a pipeline with a bad float mode is left out");
	}
}

void LargeImageSpecialization() {
	PipelineManifest manifest;
	ManifestModule module {.stage = ShaderType::Compute, .code_hash = 0x1212121212121212ull};
	module.input.emplace<ShaderComputeInputInfo>();
	module.specialization.images.resize(65537);
	module.specialization.images.back().heap = true;
	module.specialization.images.back().indirect_mapping_offset = 262238;
	manifest.modules.push_back(std::move(module));

	const auto bytes = SaveManifest(manifest);
	PipelineManifest loaded;
	uint32_t skipped = 0;
	Check(LoadManifest(bytes, loaded, &skipped), "a long image specialization manifest loads");
	Check(skipped == 0 && loaded.modules.size() == 1, "the long image specialization is accepted");
	if (loaded.modules.size() == 1) {
		Check(SaveManifest(loaded) == bytes, "image specialization order and fields round-trip");
	}
}

void StageRegisters() {
	HW::Shader shaders;
	shaders.SetGsShaderResource1({.float_mode = 0xc0, .dx10_clamp = true});
	shaders.SetHsShaderResource1({.float_mode = 0x30, .ieee_mode = true});
	shaders.SetPsShaderResource1({.float_mode = 0xf0, .dx10_clamp = true, .ieee_mode = true});
	const auto draw = ReadManifestFloatModes(shaders, {1, 0, 0, 2});
	Check(draw[0] == Mode(0xc0, false, true), "a vertex stage reads SPI_SHADER_PGM_RSRC1_GS");
	Check(!draw[1].recorded && !draw[2].recorded, "absent stages read nothing");
	Check(draw[3] == Mode(0xf0, true, true), "a pixel stage reads SPI_SHADER_PGM_RSRC1_PS");
	const auto tessellation = ReadManifestFloatModes(shaders, {1, 2, 3, 0});
	Check(tessellation[0] == Mode(0x30, true, false), "a local stage reads SPI_SHADER_PGM_RSRC1_HS");
	Check(tessellation[1] == Mode(0x30, true, false), "a hull stage reads SPI_SHADER_PGM_RSRC1_HS");
	Check(tessellation[2] == Mode(0xc0, false, true),
	      "an evaluation stage reads SPI_SHADER_PGM_RSRC1_GS");
	Check(!tessellation[3].recorded, "a draw without a pixel stage reads no pixel float mode");
}

void MixedManifestRoundTripDeterminism() {
	auto manifest = DrawManifest();
	ManifestModule compute {.stage = ShaderType::Compute, .code_hash = 0x9988776655443322ull};
	compute.input.emplace<ShaderComputeInputInfo>();
	compute.specialization.images.resize(2);
	compute.specialization.images[0].table_capacity = ShaderRecompiler::IR::RuntimeTableCapacity;
	compute.specialization.images[1].heap           = true;
	manifest.modules.push_back(compute);

	const auto first_bytes = SaveManifest(manifest);
	PipelineManifest loaded_a;
	PipelineManifest loaded_b;
	uint32_t skipped_a = 0;
	uint32_t skipped_b = 0;
	Check(LoadManifest(first_bytes, loaded_a, &skipped_a) && skipped_a == 0 && loaded_a.modules.size() == 3 &&
	          loaded_a.pipelines.size() == 1,
	      "mixed graphics and compute manifest loads cleanly across repeated passes");
	const auto canonical = SaveManifest(loaded_a);
	Check(LoadManifest(canonical, loaded_b, &skipped_b) && skipped_b == 0 && SaveManifest(loaded_b) == canonical,
	      "mixed manifest serialization is byte-for-byte deterministic");
}

}

int main() {
	GenericGraphicsRecipes();
	RoundTrip();
	OlderManifest();
	OlderGraphicsCursors();
	BadFloatModes();
	LargeImageSpecialization();
	StageRegisters();
	MixedManifestRoundTripDeterminism();
	if (g_failures != 0) {
		std::printf("kyty_shim_manifest_float_modes: %d check(s) FAILED\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_manifest_float_modes: ok\n");
	return 0;
}
