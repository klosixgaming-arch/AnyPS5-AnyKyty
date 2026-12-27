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

	const fs::path asset_dir = dir / "assets";
	fs::create_directories(asset_dir);
	{
		std::ofstream out(asset_dir / (stem + ".shared.kpm"));
		out << "# kyty pipeline manifest v1\n";
	}
	const std::array<fs::path, 2> manifest_dirs {asset_dir, cache_dir};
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

	fs::remove_all(temp, ec);
	Config::Shutdown();
	std::printf("kyty_shim_auto_precook: ok\n");
	return 0;
}
