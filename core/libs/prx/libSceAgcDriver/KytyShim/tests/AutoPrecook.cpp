#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "graphics/host_gpu/renderer/pipeline/autoPrecook.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <xxhash.h>

namespace {

using namespace Libs::Graphics;
namespace fs = std::filesystem;

void Check(bool ok, const char* what) {
	if (!ok) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		std::exit(1);
	}
}

void WriteU16(std::vector<uint8_t>& buf, size_t off, uint16_t val) {
	std::memcpy(buf.data() + off, &val, sizeof(val));
}

void WriteU32(std::vector<uint8_t>& buf, size_t off, uint32_t val) {
	std::memcpy(buf.data() + off, &val, sizeof(val));
}

void WriteI64(std::vector<uint8_t>& buf, size_t off, int64_t val) {
	std::memcpy(buf.data() + off, &val, sizeof(val));
}

std::vector<uint8_t> MakeSyntheticCreationRecord(uint8_t stage, uint32_t gx, uint32_t gy, uint32_t gz,
                                                 uint32_t rsrc1, uint32_t rsrc2, uint32_t reg20c,
                                                 uint32_t modifier, uint16_t scratch, uint64_t* out_hash = nullptr,
                                                 uint32_t reg20d = 0u) {
	constexpr size_t RegCount   = 7;
	constexpr size_t RegOffset  = 96;
	constexpr size_t SpecOffset = RegOffset + RegCount * 8;
	constexpr size_t HeaderSize = SpecOffset + 20;
	constexpr size_t CodeWords  = 4;
	constexpr size_t CodeBytes  = CodeWords * 4;
	constexpr size_t FooterSize = 48;
	constexpr size_t CodeSize   = CodeBytes + FooterSize;
	std::vector<uint8_t> buf(HeaderSize + CodeSize, 0);
	std::memcpy(buf.data(), "1234\x18\0\0\0", 8);
	WriteI64(buf, 32, static_cast<int64_t>(RegOffset) - 32);
	WriteI64(buf, 40, static_cast<int64_t>(SpecOffset) - 40);
	WriteU32(buf, 64, static_cast<uint32_t>(HeaderSize));
	WriteU32(buf, 68, static_cast<uint32_t>(CodeSize));
	WriteU16(buf, 84, scratch);
	buf[90] = stage;
	buf[92] = static_cast<uint8_t>(RegCount);
	const std::array<std::pair<uint32_t, uint32_t>, RegCount> regs {{
	    {0x207u, gx}, {0x208u, gy}, {0x209u, gz}, {0x20Cu, reg20c}, {0x20Du, reg20d}, {0x212u, rsrc1}, {0x213u, rsrc2},
	}};
	for (size_t i = 0; i < regs.size(); ++i) {
		WriteU32(buf, RegOffset + i * 8, regs[i].first);
		WriteU32(buf, RegOffset + i * 8 + 4, regs[i].second);
	}
	WriteU32(buf, SpecOffset + 16, modifier);
	const std::array<uint32_t, CodeWords> code {0xbf800000u, 0xbf800000u, 0xbf800000u, 0xbf810000u};
	std::memcpy(buf.data() + HeaderSize, code.data(), CodeBytes);
	const size_t footer = HeaderSize + CodeBytes;
	std::memcpy(buf.data() + footer, "barefoot", 8);
	WriteU32(buf, footer + 16, 1u);
	WriteU32(buf, footer + 20, static_cast<uint32_t>(CodeBytes));
	WriteU32(buf, footer + 24, 0u);
	WriteU32(buf, footer + 28, 0u);
	if (out_hash != nullptr) *out_hash = XXH3_64bits(code.data(), CodeBytes);
	return buf;
}

void TestExtractComputeRecipes() {
	uint64_t hash = 0;
	auto valid = MakeSyntheticCreationRecord(0, 64, 1, 1, 0x00010000u, 0x0000008eu, 0u, 1u << 15u, 4u, &hash);
	std::vector<ExtractedComputeRecipe> out;
	ExtractComputeRecipesFromBytes(valid, out);
	Check(out.size() == 1, "valid compute creation header extracted");
	Check(out[0].code_hash == hash, "extracted code hash matches XXH3");
	Check(out[0].header.threads[0] == 64 && out[0].header.threads[1] == 1 && out[0].header.threads[2] == 1,
	      "extracted thread dimensions match");
	Check(out[0].header.rsrc1 == 0x00010000u && out[0].header.rsrc2 == 0x0000008eu, "extracted rsrc registers match");
	Check(out[0].header.modifier == (1u << 15u) && out[0].header.scratch == 4u, "extracted modifier and scratch match");

	out.clear();
	auto pixel = MakeSyntheticCreationRecord(1, 64, 1, 1, 0, 0, 0, 0, 0);
	ExtractComputeRecipesFromBytes(pixel, out);
	Check(out.empty(), "non-compute creation header ignored");

	auto bad_20c = MakeSyntheticCreationRecord(0, 64, 1, 1, 0, 0, 1u, 0, 0);
	ExtractComputeRecipesFromBytes(bad_20c, out);
	Check(out.empty(), "compute creation header with nonzero 0x20C ignored");

	auto bad_20d = MakeSyntheticCreationRecord(0, 64, 1, 1, 0, 0, 0u, 0, 0, nullptr, 1u);
	ExtractComputeRecipesFromBytes(bad_20d, out);
	Check(out.empty(), "compute creation header with nonzero 0x20D low byte ignored");

	auto too_big = MakeSyntheticCreationRecord(0, 64, 64, 1, 0, 0, 0, 0, 0);
	ExtractComputeRecipesFromBytes(too_big, out);
	Check(out.empty(), "compute creation header exceeding 1024 threads ignored");

	auto overflow_off = MakeSyntheticCreationRecord(0, 64, 1, 1, 0x00010000u, 0x0000008eu, 0u, 0u, 0u);
	WriteI64(overflow_off, 32, INT64_MAX);
	ExtractComputeRecipesFromBytes(overflow_off, out);
	Check(out.empty(), "compute creation header with overflowing reg offset ignored");

	auto neg_off = MakeSyntheticCreationRecord(0, 64, 1, 1, 0x00010000u, 0x0000008eu, 0u, 0u, 0u);
	WriteI64(neg_off, 40, INT64_MIN);
	ExtractComputeRecipesFromBytes(neg_off, out);
	Check(out.empty(), "compute creation header with negative special offset ignored");
}

void TestLeafFunctions() {
	const std::vector<uint32_t> leaf {0xbf800000u, 0xbe802000u};
	Check(IsLeafFunctionCode(leaf), "short function without s_endpgm is a leaf");
	const std::vector<uint32_t> prog {0xbf800000u, 0xbf810000u};
	Check(!IsLeafFunctionCode(prog), "program containing s_endpgm is not a leaf");
	std::vector<uint32_t> huge(4097, 0xbf800000u);
	Check(!IsLeafFunctionCode(huge), "oversized function is not a leaf");
}

void TestReceiptAndNeeded(const fs::path& dir) {
	const fs::path cache_dir = dir / "cache";
	const fs::path app_dir   = dir / "app0";
	fs::create_directories(cache_dir);
	fs::create_directories(app_dir);
	const std::string stem = "PPSA99999_01.000.000";

	Config::ConfigOptions opts;
	opts.shader_cache_enabled      = true;
	opts.auto_precook_enabled      = true;
	opts.pipeline_manifest_enabled = true;
	opts.pipeline_manifest_record  = false;
	Config::Load(opts);

	Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir), "fresh cache dir needs auto precook");
	Check(!IsAutoPrecookNeeded(cache_dir, stem, dir / "missing"), "missing app0 does not need auto precook");

	opts.auto_precook_enabled = false;
	Config::Load(opts);
	Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir), "KYTY_AUTO_PRECOOK=0 disables auto precook");
	opts.auto_precook_enabled = true;
	Config::Load(opts);

	const fs::path receipt_path = AutoPrecookReceiptPath(cache_dir, stem);
	AutoPrecookReceipt receipt;
	receipt.root            = fs::canonical(app_dir).string();
	receipt.programs        = 42;
	receipt.compute_modules = 7;
	Check(WriteAutoPrecookReceipt(receipt_path, receipt), "receipt written atomically");
	const auto read = ReadAutoPrecookReceipt(receipt_path);
	Check(read.has_value() && read->programs == 42 && read->compute_modules == 7, "receipt round-trips");
	Check(AutoPrecookReceiptMatches(*read, receipt.root), "matching canonical root accepted");
	Check(!AutoPrecookReceiptMatches(*read, "/other/path"), "different root rejected");
	Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir), "matching receipt skips auto precook");

	fs::remove(receipt_path);
	Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir), "removing receipt re-enables auto precook");
	{
		std::ofstream out(cache_dir / (stem + ".compute.kpm"));
		out << "# kyty pipeline manifest v1\n";
	}
	Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir), "existing compute.kpm skips auto precook");
	fs::remove(cache_dir / (stem + ".compute.kpm"));

	for (const char* suffix: {".compute.kpm", ".shared.kpm"}) {
		const fs::path target = cache_dir / (stem + suffix);
		{ std::ofstream out(target, std::ios::binary | std::ios::trunc); }
		Check(!HasValidManifestHeader(target), (std::string("zero-byte ") + suffix + " header rejected").c_str());
		Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir),
		      (std::string("zero-byte ") + suffix + " does not suppress auto precook").c_str());
		{ std::ofstream out(target, std::ios::binary | std::ios::trunc); out << "not a manifest\n"; }
		Check(!HasValidManifestHeader(target), (std::string("garbage ") + suffix + " header rejected").c_str());
		Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir),
		      (std::string("garbage ") + suffix + " does not suppress auto precook").c_str());
		{ std::ofstream out(target, std::ios::binary | std::ios::trunc); out << "# kyty pipeline manifest v999\n"; }
		Check(!HasValidManifestHeader(target), (std::string("wrong-version ") + suffix + " header rejected").c_str());
		Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir),
		      (std::string("wrong-version ") + suffix + " does not suppress auto precook").c_str());
		fs::remove(target);
	}

	{
		const std::string canon_root = fs::canonical(app_dir).string();
		{
			std::ofstream out(receipt_path, std::ios::binary | std::ios::trunc);
			out << "# kyty auto precook v1\nversion=4294967297\nroot=" << canon_root << "\n";
		}
		Check(!ReadAutoPrecookReceipt(receipt_path).has_value(), "version=4294967297 receipt rejected");
		Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir), "version=4294967297 receipt does not suppress auto precook");
		{
			std::ofstream out(receipt_path, std::ios::binary | std::ios::trunc);
			out << "# kyty auto precook v1\nversion=0\nroot=" << canon_root << "\n";
		}
		Check(!ReadAutoPrecookReceipt(receipt_path).has_value(), "version=0 receipt rejected");
		Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir), "version=0 receipt does not suppress auto precook");
		fs::remove(receipt_path);
	}

	Check(!ShouldWriteAutoPrecookReceipt(true, 10, 0, 1), "read_failures prevents receipt write");
	Check(!ShouldWriteAutoPrecookReceipt(false, 10, 0, 0), "failed manifest write prevents receipt write");
	Check(!ShouldWriteAutoPrecookReceipt(true, 0, 0, 0), "empty scan prevents receipt write");
	Check(ShouldWriteAutoPrecookReceipt(true, 10, 0, 0), "clean scan with files allows receipt write");
	Check(ShouldWriteAutoPrecookReceipt(true, 0, 3, 0), "clean scan with skipped media allows receipt write");

	{
		const fs::path packaged_path = cache_dir / (stem + ".compute.kpm");
		PipelineManifest packaged;
		ManifestModule   gfx_mod;
		gfx_mod.stage     = ShaderType::Vertex;
		gfx_mod.code_hash = 0x5555ull;
		gfx_mod.input     = ShaderVertexInputInfo {};
		packaged.modules.push_back(gfx_mod);
		ManifestPipeline gfx_pipe;
		gfx_pipe.stages[0] = 0u;
		packaged.pipelines.push_back(gfx_pipe);
		Check(WriteManifestAtomic(packaged_path, packaged), "packaged-only manifest persisted atomically");
		Check(HasValidManifestHeader(packaged_path), "persisted packaged-only manifest has valid header");
		Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir), "persisted packaged-only manifest skips Run 2 rescan");
		std::vector<uint8_t> raw;
		{
			std::ifstream in(packaged_path, std::ios::binary);
			raw.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
		}
		PipelineManifest reloaded;
		uint32_t         skipped = 0;
		Check(LoadManifest(raw, reloaded, &skipped) && skipped == 0 && reloaded.modules.size() == 1 &&
		          reloaded.pipelines.size() == 1 && reloaded.modules[0].code_hash == 0x5555ull,
		      "persisted packaged-only manifest round-trips modules and pipelines");
		fs::remove(packaged_path);
	}

	const fs::path asset_dir = dir / "assets";
	fs::create_directories(asset_dir);
	{
		std::ofstream out(asset_dir / (stem + ".shared.kpm"), std::ios::binary | std::ios::trunc);
		out << "garbage";
	}
	const std::array<fs::path, 2> manifest_dirs {asset_dir, cache_dir};
	Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir, manifest_dirs),
	      "corrupt shared.kpm in asset folder does not suppress auto precook");
	{
		std::ofstream out(asset_dir / (stem + ".shared.kpm"));
		out << "# kyty pipeline manifest v1\n";
	}
	Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir, manifest_dirs),
	      "shipped shared.kpm in asset folder skips auto precook");

	fs::remove(asset_dir / (stem + ".shared.kpm"));
	{
		std::ofstream out(cache_dir / (stem + ".code"), std::ios::binary);
		out << "partial";
	}
	Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir, manifest_dirs),
	      "partial .code without .kpm still needs auto precook");
	{
		std::ofstream out(cache_dir / (stem + ".kpm"), std::ios::binary);
	}
	Check(IsAutoPrecookNeeded(cache_dir, stem, app_dir, manifest_dirs),
	      "empty .kpm does not suppress auto precook");
	{
		std::ofstream out(cache_dir / (stem + ".kpm"), std::ios::binary);
		out << "# kyty pipeline manifest v1\n";
	}
	Check(!IsAutoPrecookNeeded(cache_dir, stem, app_dir, manifest_dirs),
	      "existing warm non-empty .kpm and .code skip auto precook on upgrade");
	fs::remove(cache_dir / (stem + ".kpm"));
	fs::remove(cache_dir / (stem + ".code"));

	Check(ClassifyAutoPrecookRawFile("eboot.bin", 200ull << 20u) == AutoPrecookFileTier::Exhaustive,
	      "eboot.bin classified as exhaustive");
	Check(ClassifyAutoPrecookRawFile("shaders.rpf", 250ull << 20u) == AutoPrecookFileTier::Exhaustive,
	      "shaders.rpf classified as exhaustive");
	Check(ClassifyAutoPrecookRawFile("shaderps5_final.cache", 200ull << 20u) == AutoPrecookFileTier::Exhaustive,
	      "shader cache classified as exhaustive");
	Check(ClassifyAutoPrecookRawFile("small_data.bin", 32ull << 20u) == AutoPrecookFileTier::Exhaustive,
	      "small raw file classified as exhaustive");
	Check(ClassifyAutoPrecookRawFile("levels_concat.rpf", 190ull << 30u) == AutoPrecookFileTier::StridedProbe,
	      "huge non-shader archive classified as strided probe");
	Check(ClassifyAutoPrecookRawFile("resources.assets.resS", 2ull << 30u) == AutoPrecookFileTier::SkipMedia,
	      "Unity .resS classified as media skip");
	Check(ClassifyAutoPrecookRawFile("intro.bk2", 2ull << 30u) == AutoPrecookFileTier::SkipMedia,
	      "Bink video classified as media skip");
	Check(UnrealArchivePriorityTier("game/content/shaderarchive-global-sf_ps5.ushaderbytecode") == 0u,
	      "Unreal global shader archive gets priority tier 0");
	Check(UnrealArchivePriorityTier("game/content/shaderarchive-game_chunk0-sf_ps5.ushaderbytecode") == 1u,
	      "Unreal chunk0 shader archive gets priority tier 1");
	Check(UnrealArchivePriorityTier("game/content/shaderarchive-game-sf_ps5.ushaderbytecode") == 1u,
	      "Unreal unchunked shader archive gets priority tier 1");
	Check(UnrealArchivePriorityTier("shaderarchive-game_chunk1-sf_ps5.ushaderbytecode") == 2u,
	      "Unreal chunk1 shader archive gets priority tier 2");
	Check(UnrealArchivePriorityTier("shaderarchive-game_chunk2-sf_ps5.ushaderbytecode") == 3u,
	      "Unreal chunk2 shader archive gets priority tier 3");
	Check(UnrealArchivePriorityTier("shaderarchive-game_chunk999-sf_ps5.ushaderbytecode") == 254u,
	      "Unreal high chunk index clamps to tier 254");
	Check(UnrealArchivePriorityTier("content/movies/intro.bk2") == 255u,
	      "non-archive entry gets priority tier 255");
	Check(UnrealArchivePriorityTier("Content/Chunks/ShaderArchive-Game_Chunk2-SF_PS5.ushaderbytecode") == 3u,
	      "directory containing chunks must not shadow chunk index in basename");
	Check(UnrealArchivePriorityTier("Content\\Chunks\\ShaderArchive-Game_Chunk2-SF_PS5.ushaderbytecode") == 3u,
	      "backslash directory containing chunks must not shadow chunk index in basename");
	Check(UnrealArchivePriorityTier("Content/Chunks/ShaderArchive-Chunks_Chunk2-SF_PS5.ushaderbytecode") == 3u,
	      "non-digit chunk substring in basename must not shadow later chunk index");
	Check(UnrealArchivePriorityTier("Content/Global-Assets/ShaderArchive-Game_Chunk2-SF_PS5.ushaderbytecode") == 3u,
	      "global- prefix on directory must not promote chunk archive to tier 0");
	Check(UnrealArchivePriorityTier("Content/Paks/global.utoc") == 0u,
	      "IoStore global.utoc gets priority tier 0");
	Check(UnrealArchivePriorityTier("Content/Paks/global.ucas") == 0u,
	      "IoStore global.ucas gets priority tier 0");
	Check(UnrealArchivePriorityTier("Content/Paks/pakchunk0-ps5.pak") == 1u,
	      "Unreal pakchunk0 .pak gets priority tier 1");
	Check(UnrealArchivePriorityTier("Content/Paks/pakchunk2-ps5.utoc") == 3u,
	      "Unreal pakchunk2 .utoc gets priority tier 3");
	Check(UnrealArchivePriorityTier("Content/Paks/pakchunk5-ps5.ucas") == 6u,
	      "Unreal pakchunk5 .ucas gets priority tier 6");
	Check(UnrealArchivePriorityTier("Content/Paks/base.pak") == 1u,
	      "Unreal unchunked .pak gets priority tier 1");
	Check(UnrealArchivePriorityTier("ShaderArchive-Game-SF_PS5.ushaderbytecode",
	                                UnrealArchivePriorityTier("Content/Paks/pakchunk2-ps5.pak")) == 3u,
	      "unchunked inner shader archive inherits outer pak chunk tier");
	Check(UnrealArchivePriorityTier("ShaderArchive-Global-SF_PS5.ushaderbytecode",
	                                UnrealArchivePriorityTier("Content/Paks/pakchunk2-ps5.pak")) == 0u,
	      "explicit global inner shader archive keeps tier 0 inside chunked pak");
	Check(UnrealArchivePriorityTier("ShaderArchive-Game_Chunk0-SF_PS5.ushaderbytecode",
	                                UnrealArchivePriorityTier("Content/Paks/pakchunk2-ps5.pak")) == 1u,
	      "explicit chunk0 inner shader archive keeps tier 1 inside chunked pak");
	Check(PipelineCache::MappedRank < PipelineCache::ArchiveRankBase,
	      "MappedRank must sort before ArchiveRankBase");
	Check(PipelineCache::ArchiveRankBase + 254u < PipelineCache::NoRank,
	      "highest archive tier must sort before NoRank");
	Check(ResolveProgramUseRank(false, 0u, false, 0u, PipelineCache::MappedRank,
	                            PipelineCache::ArchiveRankBase, PipelineCache::NoRank) ==
	          PipelineCache::ArchiveRankBase,
	      "tier 0 resolves to ArchiveRankBase + 0");
	Check(ResolveProgramUseRank(false, 0u, false, 3u, PipelineCache::MappedRank,
	                            PipelineCache::ArchiveRankBase, PipelineCache::NoRank) ==
	          PipelineCache::ArchiveRankBase + 3u,
	      "tier 3 resolves to ArchiveRankBase + 3");
	Check(ResolveProgramUseRank(false, 0u, false, 255u, PipelineCache::MappedRank,
	                            PipelineCache::ArchiveRankBase, PipelineCache::NoRank) ==
	          PipelineCache::NoRank,
	      "tier 255 resolves to NoRank");
	Check(ResolveProgramUseRank(false, 0u, true, 3u, PipelineCache::MappedRank,
	                            PipelineCache::ArchiveRankBase, PipelineCache::NoRank) ==
	          PipelineCache::MappedRank,
	      "mapped shader promotes archive tier rank to MappedRank");
	Check(ResolveProgramUseRank(true, 7u, true, 3u, PipelineCache::MappedRank,
	                            PipelineCache::ArchiveRankBase, PipelineCache::NoRank) == 7u,
	      "listed use-order rank wins over MappedRank and archive tier");
	Check(PipelineCache::ArchiveRankBase + 3u > PipelineCache::MappedRank,
	      "unmapped archive tier rank remains above MappedRank promotion threshold");
	Check(UnrealIoStorePriorityTier("paks/global.utoc") == 0u,
	      "IoStore global.utoc gets priority tier 0");
	Check(UnrealIoStorePriorityTier("paks/pakchunk0-ps5.utoc") == 1u,
	      "IoStore pakchunk0-ps5.utoc gets priority tier 1");
	Check(UnrealIoStorePriorityTier("paks/pakchunk2-ps5.ucas") == 3u,
	      "IoStore pakchunk2-ps5.ucas gets priority tier 3");
	Check(UnrealIoStorePriorityTier("paks/pakchunk0-ps5.pak") == 255u,
	      "non-IoStore file gets IoStore priority tier 255");
	Check(BetterArchiveOrder({0u, 50u, 100u}, {1u, 0u, 100u}),
	      "tier 0 beats tier 1 even with higher entry index");
	Check(BetterArchiveOrder({1u, 0u, 100u}, {1u, 10u, 100u}),
	      "earlier entry index beats later entry index within same tier");
	Check(BetterArchiveOrder({1u, 99u, 100u}, {2u, 0u, 100u}),
	      "tier 1 beats tier 2");
	Check(BetterArchiveOrder({2u, 0u, 100u}, {255u, 0u, 100u}),
	      "archived entry beats non-archive tier 255");

	const fs::path stale_path = StaleComputePath(cache_dir, stem);
	const std::unordered_set<uint64_t> stale_ids {0x1111111111111111ull, 0xabcdef0123456789ull};
	Check(WriteStaleComputeIdentities(stale_path, 0x4242424242424242ull, stale_ids),
	      "stale compute sidecar written atomically");
	const auto loaded_stale = ReadStaleComputeIdentities(stale_path, 0x4242424242424242ull);
	Check(loaded_stale == stale_ids, "stale compute sidecar round-trips on matching stamp");
	Check(ReadStaleComputeIdentities(stale_path, 0x9999999999999999ull).empty(),
	      "stale compute sidecar expires on different build stamp");

	PipelineManifest prune_manifest;
	ManifestModule   stale_cs;
	stale_cs.stage     = ShaderType::Compute;
	stale_cs.code_hash = 0x1111ull;
	stale_cs.input     = ShaderComputeInputInfo {};
	stale_cs.specialization.buffers.resize(1);
	ManifestModule keep_vs;
	keep_vs.stage     = ShaderType::Vertex;
	keep_vs.code_hash = 0x2222ull;
	keep_vs.input     = ShaderVertexInputInfo {};
	keep_vs.specialization.buffers.resize(2);
	keep_vs.function_code = {0xbf810000u};
	prune_manifest.modules.push_back(stale_cs);
	prune_manifest.modules.push_back(keep_vs);
	ManifestPipeline pipe;
	pipe.stages[0] = 1u;
	prune_manifest.pipelines.push_back(pipe);

	const std::unordered_set<uint64_t> non_matching_stale {0xdeadbeefcafebabeull};
	Check(PruneStaleComputeModules(prune_manifest, non_matching_stale) == 0u,
	      "non-matching stale set prunes zero modules");
	Check(prune_manifest.modules.size() == 2u && prune_manifest.modules[1].specialization.buffers.size() == 2u &&
	          prune_manifest.modules[1].function_code.size() == 1u,
	      "pruning zero modules leaves specializations and function code intact");

	std::vector<uint32_t> cs_static;
	BuildStageStaticKey(std::get<ShaderComputeInputInfo>(prune_manifest.modules[0].input), cs_static);
	const uint64_t stale_id = ManifestModuleIdentity(prune_manifest.modules[0], cs_static);
	const std::unordered_set<uint64_t> matching_stale {stale_id};
	Check(PruneStaleComputeModules(prune_manifest, matching_stale) == 1u, "matching stale compute module pruned");
	Check(prune_manifest.modules.size() == 1u && prune_manifest.modules[0].code_hash == 0x2222ull &&
	          prune_manifest.pipelines[0].stages[0] == 0u &&
	          prune_manifest.modules[0].specialization.buffers.size() == 2u &&
	          prune_manifest.modules[0].function_code.size() == 1u,
	      "pruning remaps pipeline stage indices and preserves kept module fields");
}

void TestSpecializationAdaptation() {
	ManifestModule record;
	record.stage = ShaderType::Compute;

	ShaderRecompiler::IR::Program      program;
	ShaderRecompiler::IR::ResourcePlan plan;
	plan.stage = ShaderType::Compute;
	program.info.buffers.resize(2);
	plan.info.buffers.resize(2);
	plan.info.buffers[1].formatted = true;
	program.info.images.resize(1);
	plan.info.images.resize(1);

	ShaderRecompiler::IR::ResourceSpecialization spec;
	spec.buffers.resize(1);
	spec.images.resize(1);
	spec.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
	spec.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim3D;

	std::string refusal;
	bool        adapted = false;
	Check(ResolveManifestSpecialization(record, program, plan, spec, refusal, &adapted),
	      "compute buffer root-count drift adapts");
	Check(adapted, "adaptation flag set");
	Check(spec.buffers.size() == 2, "buffer specialization resized to plan");
	Check(spec.buffers[1].descriptor_format == Prospero::BufferFormat::k32Float, "new formatted buffer defaulted");
	Check(spec.images[0].numeric_class == Prospero::TextureNumericClass::Uint &&
	          spec.images[0].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D,
	      "existing image specializations preserved on buffer-only drift");

	ShaderRecompiler::IR::ResourceSpecialization corrupt;
	corrupt.buffers.resize(1);
	corrupt.buffers[0].indirect_root = 99u;
	corrupt.images.resize(1);
	adapted = false;
	Check(!ResolveManifestSpecialization(record, program, plan, corrupt, refusal, &adapted),
	      "corrupt indirect_root still rejected");
	Check(!adapted && refusal == "specialization_does_not_fit", "corrupt recipe keeps specialization_does_not_fit");

	Check(!ManifestGuestTraversalWorthRetrying("specialization_does_not_fit"), "skip traversal retry on spec mismatch");
	Check(!ManifestGuestTraversalWorthRetrying("function_code_does_not_fit"), "skip traversal retry on function mismatch");
	Check(!ManifestGuestTraversalWorthRetrying("calls_2"), "skip traversal retry on unresolved calls");
	Check(ManifestGuestTraversalWorthRetrying("build_refused"), "allow traversal retry on build refusal");

	{
		ShaderRecompiler::IR::Program      img_prog;
		ShaderRecompiler::IR::ResourcePlan img_plan;
		img_plan.stage = ShaderType::Compute;
		img_prog.info.buffers.resize(2);
		img_plan.info.buffers.resize(2);
		img_plan.info.buffers[0].formatted = true;
		img_plan.info.buffers[1].formatted = true;
		img_plan.info.buffers[1].atomic    = true;
		img_prog.info.images.resize(2);
		img_plan.info.images.resize(2);
		img_plan.info.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim3D;
		img_plan.info.images[1].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
		img_plan.info.images[1].numeric_class = Prospero::TextureNumericClass::Sint;

		ShaderRecompiler::IR::ResourceSpecialization drift_spec;
		drift_spec.buffers.resize(1);
		drift_spec.buffers[0].descriptor_format = Prospero::BufferFormat::k16_16Float;
		drift_spec.images.resize(1);
		drift_spec.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
		drift_spec.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim3D;

		bool adapted_img = false;
		Check(ResolveManifestSpecialization(record, img_prog, img_plan, drift_spec, refusal, &adapted_img) &&
		          adapted_img,
		      "compute image-count drift adapts");
		Check(drift_spec.buffers[0].descriptor_format == Prospero::BufferFormat::k16_16Float,
		      "compatible recorded buffer format preserved on image drift");
		Check(drift_spec.buffers[1].descriptor_format == Prospero::BufferFormat::k32UInt,
		      "new atomic formatted buffer derives k32UInt");
		Check(drift_spec.images[0].numeric_class == Prospero::TextureNumericClass::Uint &&
		          drift_spec.images[0].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D,
		      "compatible recorded image metadata preserved on image drift");
		Check(drift_spec.images[1].numeric_class == Prospero::TextureNumericClass::Sint &&
		          drift_spec.images[1].dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray,
		      "new image derives numeric class and dimension from resource plan");
	}
	{
		ShaderRecompiler::IR::Program      depth_prog;
		ShaderRecompiler::IR::ResourcePlan depth_plan;
		depth_plan.stage = ShaderType::Compute;
		depth_prog.info.images.resize(1);
		depth_plan.info.images.resize(1);
		depth_plan.info.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		depth_plan.info.images[0].depth_compare = true;

		ShaderRecompiler::IR::ResourceSpecialization bad_depth;
		bad_depth.images.resize(1);
		bad_depth.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		bad_depth.images[0].numeric_class = Prospero::TextureNumericClass::Uint;
		bad_depth.samplers.resize(1);

		bool adapted_depth = false;
		Check(ResolveManifestSpecialization(record, depth_prog, depth_plan, bad_depth, refusal, &adapted_depth) &&
		          adapted_depth,
		      "depth-compare mismatch adapts");
		Check(bad_depth.images[0].numeric_class == Prospero::TextureNumericClass::Float,
		      "incompatible uint depth-compare image replaced with float");
	}
	{
		ShaderRecompiler::IR::Program      heap_prog;
		ShaderRecompiler::IR::ResourcePlan heap_plan;
		heap_plan.stage = ShaderType::Compute;
		heap_prog.info.buffers.resize(2);
		heap_plan.info.buffers.resize(2);
		heap_prog.info.images.resize(1);
		heap_plan.info.images.resize(1);
		heap_plan.info.images[0].dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
		heap_plan.info.images[0].cube      = true;

		ShaderRecompiler::IR::ResourceSpecialization heap_spec;
		heap_spec.buffers.resize(1);
		heap_spec.images.resize(1);
		heap_spec.images[0].dimension     = ShaderRecompiler::Decoder::ImageDimension::Dim2DArray;
		heap_spec.images[0].numeric_class = Prospero::TextureNumericClass::Float;
		heap_spec.images[0].heap          = true;
		heap_spec.images[0].cube          = false;

		bool adapted_heap = false;
		Check(ResolveManifestSpecialization(record, heap_prog, heap_plan, heap_spec, refusal, &adapted_heap) &&
		          adapted_heap,
		      "compute cube heap root adapts on buffer drift");
		Check(heap_spec.buffers.size() == 2 && heap_spec.images[0].heap,
		      "cube heap root preserved across adaptation");
	}
	{
		ShaderRecompiler::IR::Program      rt_prog;
		ShaderRecompiler::IR::ResourcePlan rt_plan;
		rt_plan.stage = ShaderType::Compute;
		rt_plan.descriptor_sources.resize(1);
		rt_plan.descriptor_sources[0].dword_count = 4u;
		rt_prog.info.buffers.resize(2);
		rt_plan.info.buffers.resize(2);
		rt_plan.info.buffers[0].source    = 0u;
		rt_plan.info.buffers[0].formatted = true;
		rt_plan.info.buffers[1].source    = 0u;
		rt_plan.buffer_vector_access      = {true, true};
		ShaderRecompiler::IR::MemoryInfo mem;
		mem.kind      = ShaderRecompiler::IR::ResourceKind::Buffer;
		mem.resource  = 0u;
		mem.formatted = true;
		mem.typed     = false;
		rt_plan.memory_info.push_back(mem);

		ShaderRecompiler::IR::ResourceSpecialization rt_spec;
		rt_spec.buffers.resize(1);
		rt_spec.buffers[0].descriptor_format = Prospero::BufferFormat::k32Float;

		bool adapted_rt = false;
		Check(ResolveManifestSpecialization(record, rt_prog, rt_plan, rt_spec, refusal, &adapted_rt) && adapted_rt,
		      "runtime-addressed formatted compute buffer adapts after normalization");
		Check(rt_spec.buffers.size() == 2 &&
		          rt_spec.buffers[0].descriptor_format == Prospero::BufferFormat::kInvalid &&
		          (rt_spec.buffers[0].packed_stride & ShaderRecompiler::IR::RuntimeBufferFormat) != 0u,
		      "adapted direct formatted compute buffer uses runtime buffer format");
	}
}

void TestStoreSelectionAndPruning(const fs::path& dir) {
	const fs::path store_dir = dir / "stores";
	fs::create_directories(store_dir);
	const fs::path base = store_dir / "PPSA99999.shaders";

	std::vector<uint8_t> old_header(24, 0x11);
	std::vector<uint8_t> new_header(24, 0x22);
	{
		std::ofstream out(base, std::ios::binary);
		out.write(reinterpret_cast<const char*>(old_header.data()), static_cast<std::streamsize>(old_header.size()));
	}
	const fs::path selected = SelectShaderStorePath(base, new_header, 0x2222222222222222ull);
	Check(selected != base, "different build stamp preserves existing base store");
	Check(selected == SelectShaderStorePath(base, new_header, 0x2222222222222222ull),
	      "store path selection is deterministic");
	Check(base == SelectShaderStorePath(base, old_header, 0x1111111111111111ull),
	      "matching stamp and profile reuses base store");

	const std::array<const char*, 4> names {
	    "PPSA99999.0000000000000001.shaders",
	    "PPSA99999.0000000000000002.shaders",
	    "PPSA99999.0000000000000003.shaders",
	    "PPSA99999.0000000000000004.shaders",
	};
	auto base_time = fs::file_time_type::clock::now() - std::chrono::hours(4);
	for (size_t i = 0; i < names.size(); ++i) {
		const fs::path p   = store_dir / names[i];
		const fs::path idx = fs::path(p.string() + ".idx");
		{ std::ofstream out(p, std::ios::binary); out << "s"; }
		{ std::ofstream out(idx, std::ios::binary); out << "i"; }
		fs::last_write_time(p, base_time + std::chrono::minutes(static_cast<int>(i * 10)));
	}
	const fs::path active = store_dir / names[0];
	const size_t removed  = PruneOldShaderStores(base, active, 3);
	Check(removed == 2, "older sibling stores pruned beyond max_keep=3");
	Check(fs::exists(base), "base store preserved");
	Check(fs::exists(active), "active store preserved");
	Check(fs::exists(store_dir / names[3]), "newest sibling store preserved");
	Check(!fs::exists(store_dir / names[1]), "oldest unpinned sibling removed");
	Check(!fs::exists(fs::path((store_dir / names[1]).string() + ".idx")), "stale index removed with sibling");

	const fs::path uncreated_active = store_dir / "PPSA99999.0000000000000099.shaders";
	const size_t   removed_pre      = PruneOldShaderStores(base, uncreated_active, 3);
	Check(removed_pre == 1, "uncreated active store reserves its slot during pre-open pruning");
	Check(fs::exists(base), "base store still preserved");
	Check(fs::exists(store_dir / names[3]), "newest remaining sibling preserved");
	Check(!fs::exists(store_dir / names[0]), "older sibling evicted to reserve slot for uncreated active store");

	const fs::path prev_cwd = fs::current_path();
	const fs::path rel_dir  = dir / "rel_prune";
	fs::create_directories(rel_dir);
	fs::current_path(rel_dir);
	{
		const fs::path rel_base   = "PPSA88888.shaders";
		const fs::path rel_active = "PPSA88888.000000000000000a.shaders";
		const fs::path rel_old    = "PPSA88888.000000000000000b.shaders";
		{ std::ofstream out(rel_base, std::ios::binary); out << "b"; }
		{ std::ofstream out(rel_active, std::ios::binary); out << "a"; }
		{ std::ofstream out(rel_old, std::ios::binary); out << "o"; }
		fs::last_write_time(rel_active, base_time);
		fs::last_write_time(rel_old, base_time + std::chrono::minutes(10));
		const size_t rel_removed = PruneOldShaderStores(rel_base, rel_active, 2);
		Check(rel_removed == 1, "relative bare-filename prune removes older sibling");
		Check(fs::exists(rel_base), "relative base store preserved");
		Check(fs::exists(rel_active), "relative active store preserved even when older than sibling");
		Check(!fs::exists(rel_old), "relative unpinned sibling removed");

		{ std::ofstream out(rel_old, std::ios::binary); out << "o"; }
		fs::last_write_time(rel_old, base_time + std::chrono::minutes(10));
		const size_t dot_removed = PruneOldShaderStores(rel_base, "./PPSA88888.000000000000000a.shaders", 2);
		Check(dot_removed == 1 && fs::exists(rel_active) && !fs::exists(rel_old),
		      "dot-prefixed active path stays pinned against relative base");

		{ std::ofstream out(rel_old, std::ios::binary); out << "o"; }
		fs::last_write_time(rel_old, base_time + std::chrono::minutes(10));
		const size_t abs_removed = PruneOldShaderStores(rel_base, fs::absolute(rel_active), 2);
		Check(abs_removed == 1 && fs::exists(rel_active) && !fs::exists(rel_old),
		      "absolute active path stays pinned against relative base");
		Check(WriteStaleComputeIdentities("rel_test.stale", 0x1234ull, {0x99ull}),
		      "WriteStaleComputeIdentities succeeds with bare relative filename");
		Check(ReadStaleComputeIdentities("rel_test.stale", 0x1234ull).contains(0x99ull),
		      "ReadStaleComputeIdentities round-trips bare relative filename");
	}
	fs::current_path(prev_cwd);
}

void TestStoreWriterCheckpoint(const fs::path& dir) {
	const fs::path store_path = dir / "checkpoint.shaders";
	const fs::path idx_path   = fs::path(store_path.string() + ".idx");
	std::vector<uint8_t> header(16, 0xAB);

	auto make_layout_record = [](uint64_t key) {
		std::vector<uint8_t> rec;
		ShaderTessellationInputInfo layout {};
		Check(EncodeLayoutRecord(key, layout, rec), "EncodeLayoutRecord succeeds");
		return rec;
	};

	ShaderStoreWriter writer;
	writer.Open(store_path, header, 0);
	Check(static_cast<bool>(writer), "ShaderStoreWriter opened");
	writer.Append(make_layout_record(1));
	writer.CheckpointIndex();
	bool seen_checkpoint = false;
	for (int i = 0; i < 100; ++i) {
		if (fs::exists(idx_path) && fs::file_size(idx_path) > 0) {
			seen_checkpoint = true;
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	Check(seen_checkpoint, "CheckpointIndex writes .shaders.idx while writer remains open");
	uint64_t magic = 0;
	{
		std::ifstream in(idx_path, std::ios::binary);
		in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	}
	Check(magic == 0x325844495354594Bull, "checkpoint index has valid StoreIndexMagic");
	writer.Append(make_layout_record(2));
	writer.Finish();
	Check(fs::exists(idx_path), "final index exists after Finish");
}

void AppendBytes(std::vector<uint8_t>& out, const void* src, size_t len) {
	const auto* bytes = static_cast<const uint8_t*>(src);
	out.insert(out.end(), bytes, bytes + len);
}

template <typename T>
void AppendPod(std::vector<uint8_t>& out, const T& val) {
	AppendBytes(out, &val, sizeof(T));
}

void AppendPakString(std::vector<uint8_t>& out, std::string_view s) {
	const int32_t len = static_cast<int32_t>(s.size() + 1u);
	AppendPod(out, len);
	AppendBytes(out, s.data(), s.size());
	out.push_back(0);
}

void AppendInlinePakEntry(std::vector<uint8_t>& pak, std::span<const uint8_t> payload, uint8_t flags = 0u) {
	AppendPod<uint64_t>(pak, 0u);
	AppendPod<uint64_t>(pak, payload.size());
	AppendPod<uint64_t>(pak, payload.size());
	AppendPod<uint32_t>(pak, 0u);
	pak.insert(pak.end(), 20u, 0u);
	AppendPod<uint8_t>(pak, flags);
	AppendPod<uint32_t>(pak, 0u);
	AppendBytes(pak, payload.data(), payload.size());
}

void AppendPakFooter(std::vector<uint8_t>& pak, uint32_t version, uint64_t index_offset, uint64_t index_size,
                     bool has_frozen_byte, uint8_t frozen_index) {
	pak.insert(pak.end(), 16u, 0u);
	AppendPod<uint8_t>(pak, 0u);
	AppendPod<uint32_t>(pak, 0x5A6F12E1u);
	AppendPod<uint32_t>(pak, version);
	AppendPod<uint64_t>(pak, index_offset);
	AppendPod<uint64_t>(pak, index_size);
	pak.insert(pak.end(), 20u, 0u);
	if (has_frozen_byte) {
		AppendPod<uint8_t>(pak, frozen_index);
	}
	std::array<uint8_t, 160> methods {};
	std::memcpy(methods.data(), "Zlib", 4);
	AppendBytes(pak, methods.data(), methods.size());
}

void WriteLegacyPakFile(const fs::path& path, uint32_t version, bool has_frozen_byte,
                        std::string_view entry_name, std::span<const uint8_t> payload) {
	std::vector<uint8_t> pak;
	const uint64_t       entry_offset = pak.size();
	AppendInlinePakEntry(pak, payload);
	const uint64_t       index_offset = pak.size();
	std::vector<uint8_t> index;
	AppendPakString(index, "../../../");
	AppendPod<uint32_t>(index, 1u);
	AppendPakString(index, entry_name);
	AppendPod<uint64_t>(index, entry_offset);
	AppendPod<uint64_t>(index, payload.size());
	AppendPod<uint64_t>(index, payload.size());
	AppendPod<uint32_t>(index, 0u);
	index.insert(index.end(), 20u, 0u);
	AppendPod<uint8_t>(index, 0u);
	AppendPod<uint32_t>(index, 0u);
	AppendBytes(pak, index.data(), index.size());
	AppendPakFooter(pak, version, index_offset, index.size(), has_frozen_byte, 0u);
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(pak.data()), static_cast<std::streamsize>(pak.size()));
}

std::vector<uint8_t> MakeSyntheticUassetHeader(std::string_view export_class) {
	std::vector<uint8_t> buf;
	AppendPod<uint32_t>(buf, 0x9E2A83C1u);
	AppendPod<int32_t>(buf, -7);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	const size_t total_hdr_pos = buf.size();
	AppendPod<int32_t>(buf, 0);
	AppendPakString(buf, "None");
	AppendPod<uint32_t>(buf, 0xA0002000u);
	AppendPod<int32_t>(buf, 3);
	const size_t name_off_pos = buf.size();
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 1);
	const size_t exp_off_pos = buf.size();
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 1);
	const size_t imp_off_pos = buf.size();
	AppendPod<int32_t>(buf, 0);
	if (buf.size() < 96u) {
		buf.resize(96u, 0u);
	}
	const int32_t name_off = static_cast<int32_t>(buf.size());
	WriteU32(buf, name_off_pos, static_cast<uint32_t>(name_off));
	for (std::string_view nm: {std::string_view {"/Script/Engine"}, std::string_view {"Class"}, export_class}) {
		AppendPakString(buf, nm);
		AppendPod<uint32_t>(buf, 0u);
	}
	const int32_t imp_off = static_cast<int32_t>(buf.size());
	WriteU32(buf, imp_off_pos, static_cast<uint32_t>(imp_off));
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 1);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 0);
	AppendPod<int32_t>(buf, 2);
	AppendPod<int32_t>(buf, 0);
	const int32_t exp_off = static_cast<int32_t>(buf.size());
	WriteU32(buf, exp_off_pos, static_cast<uint32_t>(exp_off));
	AppendPod<int32_t>(buf, -1);
	buf.resize(buf.size() + 32u, 0u);
	WriteU32(buf, total_hdr_pos, static_cast<uint32_t>(buf.size()));
	return buf;
}

void WriteLegacyMultiEntryPak(const fs::path& path,
                              std::span<const std::pair<std::string, std::vector<uint8_t>>> entries) {
	std::vector<uint8_t> pak;
	std::vector<uint64_t> offsets;
	offsets.reserve(entries.size());
	for (const auto& [name, payload]: entries) {
		(void)name;
		offsets.push_back(pak.size());
		AppendPod<uint64_t>(pak, 0u);
		AppendPod<uint64_t>(pak, payload.size());
		AppendPod<uint64_t>(pak, payload.size());
		AppendPod<uint32_t>(pak, 0u);
		pak.insert(pak.end(), 20u, 0u);
		AppendPod<uint8_t>(pak, 0u);
		AppendPod<uint32_t>(pak, 0u);
		AppendBytes(pak, payload.data(), payload.size());
	}
	const uint64_t       index_offset = pak.size();
	std::vector<uint8_t> index;
	AppendPakString(index, "../../../");
	AppendPod<uint32_t>(index, static_cast<uint32_t>(entries.size()));
	for (size_t i = 0; i < entries.size(); ++i) {
		AppendPakString(index, entries[i].first);
		AppendPod<uint64_t>(index, offsets[i]);
		AppendPod<uint64_t>(index, entries[i].second.size());
		AppendPod<uint64_t>(index, entries[i].second.size());
		AppendPod<uint32_t>(index, 0u);
		index.insert(index.end(), 20u, 0u);
		AppendPod<uint8_t>(index, 0u);
		AppendPod<uint32_t>(index, 0u);
	}
	AppendBytes(pak, index.data(), index.size());
	pak.insert(pak.end(), 16u, 0u);
	AppendPod<uint8_t>(pak, 0u);
	AppendPod<uint32_t>(pak, 0x5A6F12E1u);
	AppendPod<uint32_t>(pak, 7u);
	AppendPod<uint64_t>(pak, index_offset);
	AppendPod<uint64_t>(pak, index.size());
	pak.insert(pak.end(), 20u, 0u);
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(pak.data()), static_cast<std::streamsize>(pak.size()));
}

void WriteFrozenV9PakFile(const fs::path& path, std::span<const uint8_t> valid_payload,
                          std::span<const uint8_t> skipped_payload, bool corrupt_ptr) {
	std::vector<uint8_t> pak;
	const uint64_t       off_valid = pak.size();
	AppendInlinePakEntry(pak, valid_payload, 0u);
	const uint64_t off_enc = pak.size();
	AppendInlinePakEntry(pak, skipped_payload, 1u);
	const uint64_t off_del = pak.size();
	AppendInlinePakEntry(pak, skipped_payload, 2u);
	const uint64_t off_unalloc = pak.size();
	AppendInlinePakEntry(pak, skipped_payload, 0u);

	std::vector<uint8_t> idx(0x60u, 0u);
	const auto           patch_relptr = [&](size_t field_pos, size_t target_pos) {
		const int64_t delta = static_cast<int64_t>(target_pos) - static_cast<int64_t>(field_pos);
		const int64_t raw   = (delta << 1) | 1;
		WriteI64(idx, field_pos, raw);
	};
	const auto append_utf16 = [&](size_t field_pos, std::string_view s) {
		const size_t at = idx.size();
		for (char ch: s) {
			const uint16_t u = static_cast<uint8_t>(ch);
			AppendPod(idx, u);
		}
		AppendPod<uint16_t>(idx, 0u);
		patch_relptr(field_pos, at);
		const int32_t count = static_cast<int32_t>(s.size() + 1u);
		WriteU32(idx, field_pos + 8u, static_cast<uint32_t>(count));
		WriteU32(idx, field_pos + 12u, static_cast<uint32_t>(count));
	};

	append_utf16(0x00u, "../../../");
	while ((idx.size() & 7u) != 0u) idx.push_back(0u);
	const size_t ent_pos = idx.size();
	idx.resize(ent_pos + 4u * 80u, 0u);
	patch_relptr(0x10u, ent_pos);
	WriteU32(idx, 0x18u, 4u);
	WriteU32(idx, 0x1Cu, 4u);

	struct FrozenSpec {
		uint64_t off;
		uint64_t sz;
		uint8_t  flags;
	};
	const std::array<FrozenSpec, 4> specs {{
	    {off_valid, valid_payload.size(), 0u},
	    {off_enc, skipped_payload.size(), 1u},
	    {off_del, skipped_payload.size(), 2u},
	    {off_unalloc, skipped_payload.size(), 0u},
	}};
	for (size_t i = 0; i < specs.size(); ++i) {
		const size_t ep = ent_pos + i * 80u;
		WriteI64(idx, ep + 0x00u, static_cast<int64_t>(specs[i].off));
		WriteI64(idx, ep + 0x08u, static_cast<int64_t>(specs[i].sz));
		WriteI64(idx, ep + 0x10u, static_cast<int64_t>(specs[i].sz));
		idx[ep + 0x48u] = specs[i].flags;
	}

	const size_t dir_pos = idx.size();
	idx.resize(dir_pos + 2u * 80u, 0u);
	patch_relptr(0x20u, dir_pos);
	WriteU32(idx, 0x28u, 2u);
	WriteU32(idx, 0x2Cu, 2u);

	const size_t dir_bits_pos = idx.size();
	AppendPod<uint32_t>(idx, 0x00000001u);
	patch_relptr(0x30u, dir_bits_pos);
	WriteU32(idx, 0x38u, 2u);
	WriteU32(idx, 0x3Cu, 32u);

	append_utf16(dir_pos, "Engine/");
	while ((idx.size() & 7u) != 0u) idx.push_back(0u);
	const size_t files_pos = idx.size();
	idx.resize(files_pos + 4u * 32u, 0u);
	patch_relptr(dir_pos + 0x10u, files_pos);
	WriteU32(idx, dir_pos + 0x18u, 4u);
	WriteU32(idx, dir_pos + 0x1Cu, 4u);

	const size_t file_bits_pos = idx.size();
	AppendPod<uint32_t>(idx, 0x00000007u);
	patch_relptr(dir_pos + 0x20u, file_bits_pos);
	WriteU32(idx, dir_pos + 0x28u, 4u);
	WriteU32(idx, dir_pos + 0x2Cu, 32u);

	const std::array<const char*, 4> names {
	    "GlobalShaderCache-SF_PS5.bin",
	    "Encrypted.bin",
	    "Deleted.bin",
	    "Unallocated.bin",
	};
	for (size_t i = 0; i < names.size(); ++i) {
		const size_t fp_pos = files_pos + i * 32u;
		append_utf16(fp_pos, names[i]);
		WriteU32(idx, fp_pos + 0x10u, static_cast<uint32_t>(i));
	}
	if (corrupt_ptr) {
		WriteI64(idx, 0x20u, (int64_t {1} << 40) | 1);
	}

	const uint64_t index_offset = pak.size();
	AppendBytes(pak, idx.data(), idx.size());
	AppendPakFooter(pak, 9u, index_offset, idx.size(), true, 1u);
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(pak.data()), static_cast<std::streamsize>(pak.size()));
}

void TestUnrealPakV8AndV9(const fs::path& dir) {
	const auto valid_rec = MakeSyntheticCreationRecord(0, 64, 1, 1, 0x00010000u, 0x0000008eu, 0u, 0u, 0u);
	const auto other_rec = MakeSyntheticCreationRecord(0, 32, 2, 1, 0x00020000u, 0x0000008eu, 0u, 0u, 0u);

	const auto run_inventory = [](const fs::path& root) {
		std::ostringstream code;
		std::ostringstream records;
		std::ostringstream recipes;
		std::ostringstream report;
		const bool         ok = WriteShaderInventory(root, {}, code, records, recipes, report, 1u);
		Check(ok, "WriteShaderInventory succeeds");
		return std::tuple {code.str(), records.str(), report.str()};
	};

	const fs::path dir_v8 = dir / "pak_v8";
	fs::create_directories(dir_v8);
	WriteLegacyPakFile(dir_v8 / "test-ps5.pak", 8u, false, "Engine/GlobalShaderCache-SF_PS5.bin", valid_rec);
	{
		const auto [code, records, report] = run_inventory(dir_v8);
		Check(!code.empty() && !records.empty(), "PAK v8 extracts shader code and creation header");
		Check(report.find("\"unresolved_containers\":0") != std::string::npos, "PAK v8 has zero unresolved containers");
		Check(report.find("\"shader_programs\":1") != std::string::npos, "PAK v8 extracts one shader program");
		Check(report.find("\"creation_records\":1") != std::string::npos, "PAK v8 extracts one creation record");
	}

	const fs::path dir_v9_leg = dir / "pak_v9_legacy";
	fs::create_directories(dir_v9_leg);
	WriteLegacyPakFile(dir_v9_leg / "test-ps5.pak", 9u, true, "Engine/GlobalShaderCache-SF_PS5.bin", valid_rec);
	{
		const auto [code, records, report] = run_inventory(dir_v9_leg);
		Check(!code.empty() && !records.empty(), "PAK v9 bFrozenIndex=0 extracts shader code and creation header");
		Check(report.find("\"unresolved_containers\":0") != std::string::npos,
		      "PAK v9 bFrozenIndex=0 has zero unresolved containers");
		Check(report.find("\"shader_programs\":1") != std::string::npos,
		      "PAK v9 bFrozenIndex=0 extracts one shader program");
	}

	const fs::path dir_v9_frozen = dir / "pak_v9_frozen";
	fs::create_directories(dir_v9_frozen);
	WriteFrozenV9PakFile(dir_v9_frozen / "test-ps5.pak", valid_rec, other_rec, false);
	{
		const auto [code, records, report] = run_inventory(dir_v9_frozen);
		Check(!code.empty() && !records.empty(), "PAK v9 bFrozenIndex=1 extracts valid shader");
		Check(report.find("\"unresolved_containers\":0") != std::string::npos,
		      "PAK v9 bFrozenIndex=1 has zero unresolved containers");
		Check(report.find("\"shader_programs\":1") != std::string::npos &&
		          report.find("\"creation_records\":1") != std::string::npos,
		      "PAK v9 bFrozenIndex=1 skips encrypted, deleted, and unallocated entries");
	}

	const fs::path dir_v9_corrupt = dir / "pak_v9_corrupt";
	fs::create_directories(dir_v9_corrupt);
	WriteFrozenV9PakFile(dir_v9_corrupt / "test-ps5.pak", valid_rec, other_rec, true);
	{
		const auto [code, records, report] = run_inventory(dir_v9_corrupt);
		Check(report.find("\"unresolved_containers\":1") != std::string::npos,
		      "corrupt PAK v9 frozen index is rejected safely without crashing");
	}
}

void TestUnrealLargeInlineUexp(const fs::path& dir) {
	constexpr size_t LargeSize = (1u << 20u) + 4096u;
	auto make_large_blob = [&](uint32_t gx, uint32_t rsrc1) {
		auto rec = MakeSyntheticCreationRecord(0, gx, 1, 1, rsrc1, 0x0000008eu, 0u, 0u, 0u);
		std::vector<uint8_t> blob(LargeSize, 0u);
		std::memcpy(blob.data() + 128u, rec.data(), rec.size());
		return blob;
	};
	const std::vector<std::pair<std::string, std::vector<uint8_t>>> entries {
	    {"Game/Levels/Map01.umap", {0x01, 0x02, 0x03, 0x04}},
	    {"Game/Levels/Map01.uexp", make_large_blob(64, 0x00010000u)},
	    {"Game/Materials/Master.uasset", MakeSyntheticUassetHeader("Material")},
	    {"Game/Materials/Master.uexp", make_large_blob(32, 0x00020000u)},
	    {"Game/Textures/BigTex.uasset", MakeSyntheticUassetHeader("Texture2D")},
	    {"Game/Textures/BigTex.uexp", make_large_blob(16, 0x00030000u)},
	};
	const fs::path root = dir / "pak_large_uexp";
	fs::create_directories(root);
	WriteLegacyMultiEntryPak(root / "test-ps5.pak", entries);
	std::ostringstream code;
	std::ostringstream records;
	std::ostringstream recipes;
	std::ostringstream report;
	Check(WriteShaderInventory(root, {}, code, records, recipes, report, 1u), "WriteShaderInventory succeeds");
	const std::string rep = report.str();
	Check(rep.find("\"unresolved_containers\":0") != std::string::npos, "large uexp pak has zero unresolved containers");
	Check(rep.find("\"creation_records\":2") != std::string::npos,
	      "large sibling-umap and Material uexp scanned while large Texture2D uexp skipped");
}

}

extern "C" int RunKytyAutoPrecookTest() {
	Config::Initialize();
	const fs::path temp = fs::temp_directory_path() / "kyty_shim_auto_precook_test";
	std::error_code ec;
	fs::remove_all(temp, ec);
	fs::create_directories(temp);

	TestExtractComputeRecipes();
	TestLeafFunctions();
	TestReceiptAndNeeded(temp);
	TestSpecializationAdaptation();
	TestStoreSelectionAndPruning(temp);
	TestStoreWriterCheckpoint(temp);
	TestUnrealPakV8AndV9(temp);
	TestUnrealLargeInlineUexp(temp);

	fs::remove_all(temp, ec);
	Config::Shutdown();
	std::printf("kyty_shim_auto_precook: ok\n");
	return 0;
}
