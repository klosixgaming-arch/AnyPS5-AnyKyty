#include "graphics/host_gpu/renderer/pipeline/warmManifest.h"

#include <fmt/format.h>
#include <xxhash.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& label) {
	if (!ok) {
		std::fprintf(stderr, "FAILED: %s\n", label.c_str());
		++g_failures;
	}
}

void WriteBin(const fs::path& dir, uint64_t device, uint64_t hash, size_t size = 128) {
	fs::create_directories(dir);
	const auto path = dir / fmt::format("{:016x}-{:016x}.bin", device, hash);
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	std::string   payload(size, 'X');
	out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

void TestModeAndIdentity() {
	using namespace Libs::Graphics;
	Check(ParseWarmManifestMode("") == WarmManifestMode::On, "empty mode defaults on");
	Check(ParseWarmManifestMode("1") == WarmManifestMode::On, "1 mode is on");
	Check(ParseWarmManifestMode("ON") == WarmManifestMode::On, "ON mode is on");
	Check(ParseWarmManifestMode("0") == WarmManifestMode::Off, "0 mode is off");
	Check(ParseWarmManifestMode("false") == WarmManifestMode::Off, "false mode is off");
	Check(ParseWarmManifestMode("verify") == WarmManifestMode::Verify, "verify mode parsed");
	Check(ParseWarmManifestMode("VERIFY") == WarmManifestMode::Verify, "VERIFY mode parsed");

	const std::array<uint8_t, 8> hdr_a {1, 2, 3, 4, 5, 6, 7, 8};
	const std::array<uint8_t, 8> hdr_b {1, 2, 3, 4, 5, 6, 7, 9};
	WarmManifestIdentityInputs   in {};
	in.store_header        = hdr_a;
	in.device_key_hash     = 0x1122334455667788ull;
	in.gpl_enabled         = true;
	in.mesh_shader_enabled = true;
	const uint64_t id_a    = ComputeWarmManifestIdentity(in);
	Check(id_a != 0, "identity non-zero");
	in.store_header = hdr_b;
	Check(ComputeWarmManifestIdentity(in) != id_a, "store header change changes identity");
	in.store_header = hdr_a;
	in.gpl_enabled  = false;
	Check(ComputeWarmManifestIdentity(in) != id_a, "gpl toggle changes identity");
	in.gpl_enabled  = true;
	in.table_xpr    = 2u;
	Check(ComputeWarmManifestIdentity(in) != id_a, "table_xpr change changes identity");
	in.table_xpr          = 0u;
	in.vulkan_validation  = true;
	Check(ComputeWarmManifestIdentity(in) != id_a, "vulkan_validation toggle changes identity");
	in.vulkan_validation = false;

	Check(StageLibraryWarmKey(0x1234ull, false) != StageLibraryWarmKey(0x1234ull, true),
	      "stage library warm key distinguishes native flag");
}

void TestRoundTripSkipAndTrial(const fs::path& root) {
	using namespace Libs::Graphics;
	const fs::path cache_dir = root / "cache";
	const fs::path bin_dir   = cache_dir / "PPSA00001_01.000.000.compute-v1";
	const uint64_t dev       = 0xabcdef0123456789ull;
	const uint64_t identity  = 0x0fedcba987654321ull;
	const std::string stem   = "PPSA00001_01.000.000";

	for (uint64_t i = 1; i <= 200; ++i) {
		WriteBin(bin_dir, dev, 0x10000ull + i);
	}
	WriteBin(bin_dir, dev, 0x20001ull);
	WriteBin(bin_dir, dev, 0x30001ull);
	WriteBin(bin_dir, dev, 0x30002ull);
	WriteBin(bin_dir, dev, 0x40001ull);

	WarmManifest writer;
	Check(!writer.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 1),
	      "first open reports no existing warm manifest");
	for (uint64_t i = 1; i <= 200; ++i) {
		writer.Note(WarmEntryKind::Compute, i, 0x10000ull + i);
	}
	writer.Note(WarmEntryKind::GraphicsLibPair, 500u, 0x30001ull, 0x30002ull);
	writer.Note(WarmEntryKind::GraphicsWhole, 500u, 0x20001ull);
	writer.Note(WarmEntryKind::GraphicsLibPair, 501u, 0x30001ull, 0x30002ull);
	writer.Note(WarmEntryKind::StageLibrary, 600u, 0x40001ull);
	Check(writer.Save(), "warm manifest saved atomically");
	Check(!writer.Save(), "second save without edits is no-op");

	WarmManifest reader;
	Check(reader.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 1),
	      "second open loads saved warm manifest");
	const auto st = reader.Stats();
	Check(st.loaded_entries == 203u, "whole supersedes lib pair for key 500 (200+1+1+1=203)");
	Check(st.trial_selected == WarmManifest::MaxTrialEntries, "64 trial entries selected");

	uint64_t skips   = 0;
	uint64_t verifies = 0;
	for (uint64_t i = 1; i <= 200; ++i) {
		const auto res = reader.Check(WarmEntryKind::Compute, i);
		if (res.decision == WarmDecision::Skip) {
			++skips;
		} else if (res.decision == WarmDecision::Verify) {
			++verifies;
			Check(reader.RecordVerification(WarmEntryKind::Compute, i, res.binary_hash_a, 0, true),
			      "matching trial entry passes");
		} else {
			Check(false, "present compute entry unexpectedly missed");
		}
	}
	Check(skips > 130u && verifies > 0u, "most entries skipped while trial subset verified");

	const auto g500 = reader.CheckGraphics(500u);
	Check(g500.decision != WarmDecision::Miss && g500.kind == WarmEntryKind::GraphicsWhole &&
	          g500.binary_hash_a == 0x20001ull,
	      "CheckGraphics prefers whole binary for key 500");
	const auto g501 = reader.CheckGraphics(501u);
	Check(g501.decision != WarmDecision::Miss && g501.kind == WarmEntryKind::GraphicsLibPair &&
	          g501.binary_hash_a == 0x30001ull && g501.binary_hash_b == 0x30002ull,
	      "CheckGraphics returns lib pair for key 501");

	fs::remove(bin_dir / fmt::format("{:016x}-{:016x}.bin", dev, 0x30002ull));
	WarmManifest missing_bin;
	Check(missing_bin.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 1),
	      "manifest still opens after deleting one .bin");
	Check(missing_bin.CheckGraphics(501u).decision == WarmDecision::Miss,
	      "deleted second lib .bin causes Miss");

	WarmManifest verify_mode;
	Check(verify_mode.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::Verify, 1),
	      "verify mode opens manifest");
	const auto v1 = verify_mode.Check(WarmEntryKind::Compute, 1u);
	Check(v1.decision == WarmDecision::Verify, "verify mode forces Verify on every present entry");
	Check(!verify_mode.RecordVerification(WarmEntryKind::Compute, 1u, 0xdeadbeefull, 0, true),
	      "mismatched hash fails trial");
	Check(verify_mode.Stats().invalidated, "trial mismatch invalidates warm manifest");
	Check(verify_mode.Check(WarmEntryKind::Compute, 2u).decision == WarmDecision::Miss,
	      "after invalidation all subsequent checks return Miss");

	WarmManifest wrong_id;
	Check(!wrong_id.Open(cache_dir, stem, identity ^ 1ull, dev, bin_dir, WarmManifestMode::On, 1),
	      "different identity does not load previous file");

	{
		std::fstream corrupt(writer.Path(), std::ios::binary | std::ios::in | std::ios::out);
		corrupt.seekp(40);
		char byte = 0;
		corrupt.read(&byte, 1);
		corrupt.seekp(40);
		byte ^= 0x55;
		corrupt.write(&byte, 1);
	}
	WarmManifest damaged;
	Check(!damaged.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 1),
	      "checksum rejects corrupted warm manifest");
}

void TestPruningAndConcurrency(const fs::path& root) {
	using namespace Libs::Graphics;
	const fs::path    cache_dir = root / "prune";
	const fs::path    bin_dir   = cache_dir / "bins";
	const uint64_t    dev       = 0x1111222233334444ull;
	const std::string stem      = "PPSA99999_01.000.000";
	WriteBin(bin_dir, dev, 0x7777ull);

	const auto base_time = fs::file_time_type::clock::now() - std::chrono::seconds(60);
	for (uint64_t id = 1; id <= 7; ++id) {
		WarmManifest wm;
		wm.Open(cache_dir, stem, id, dev, bin_dir, WarmManifestMode::On, 1);
		wm.Note(WarmEntryKind::Compute, id, 0x7777ull);
		Check(wm.Save(), "saved prune test manifest");
		std::error_code ts_ec;
		fs::last_write_time(wm.Path(), base_time + std::chrono::seconds(id), ts_ec);
	}
	size_t count = 0;
	for (const auto& entry: fs::directory_iterator(cache_dir)) {
		if (entry.is_regular_file() && entry.path().extension() == ".bin") ++count;
	}
	Check(count <= WarmManifest::MaxKeptFiles, "old warm manifest files pruned to cap");

	WarmManifest concurrent;
	Check(concurrent.Open(cache_dir, stem, 7u, dev, bin_dir, WarmManifestMode::On, 1),
	      "latest warm manifest survived pruning");
	std::vector<std::jthread> workers;
	for (uint64_t t = 0; t < 4; ++t) {
		workers.emplace_back([&, t] {
			for (uint64_t i = 0; i < 128; ++i) {
				static_cast<void>(concurrent.Check(WarmEntryKind::Compute, 7u));
				concurrent.Note(WarmEntryKind::Compute, 1000u + t * 256u + i, 0x7777ull);
				if ((i & 31u) == 31u) static_cast<void>(concurrent.Save());
			}
		});
	}
	workers.clear();
	static_cast<void>(concurrent.Save());
	WarmManifest reload;
	Check(reload.Open(cache_dir, stem, 7u, dev, bin_dir, WarmManifestMode::On, 1),
	      "reloaded manifest after concurrent Note and Save");
	Check(reload.Stats().loaded_entries == 1u + 4u * 128u,
	      "no concurrent Note entries lost across overlapping Save calls");
}

void TestEdgeCasesAndHardening(const fs::path& root) {
	using namespace Libs::Graphics;
	const fs::path    cache_dir = root / "edge";
	const fs::path    bin_dir   = cache_dir / "bins";
	const uint64_t    dev       = 0x123456789abcdef0ull;
	const uint64_t    identity  = 0x0fedcba987654321ull;
	const std::string stem      = "PPSA88888_01.000.000";
	WriteBin(bin_dir, dev, 0x1001ull, 128);
	WriteBin(bin_dir, dev, 0x1002ull, 1);
	WriteBin(bin_dir, dev, 0x1003ull, 83);
	WriteBin(bin_dir, dev, 0x1004ull, 84);
	{
		std::ofstream upper(bin_dir / fmt::format("{:016x}-ABCDEF0123456789.bin", dev),
		                    std::ios::binary | std::ios::trunc);
		std::string   payload(128, 'U');
		upper.write(payload.data(), static_cast<std::streamsize>(payload.size()));
	}
	const fs::path sym_src = cache_dir / "sym_target.bin";
	{
		std::ofstream target(sym_src, std::ios::binary | std::ios::trunc);
		std::string   payload(128, 'S');
		target.write(payload.data(), static_cast<std::streamsize>(payload.size()));
	}
	std::error_code sym_ec;
	fs::create_symlink(sym_src, bin_dir / fmt::format("{:016x}-{:016x}.bin", dev, 0x1005ull), sym_ec);
	const bool has_symlink = !sym_ec;
#if !defined(_WIN32)
	Check(has_symlink, "created symlinked binary");
#endif

	WarmManifest writer;
	Check(!writer.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 1),
	      "edge manifest initially absent");
	for (uint64_t i = 1; i <= 64; ++i) {
		writer.Note(WarmEntryKind::Compute, i, 0x1001ull);
	}
	for (uint64_t i = 65; i <= 96; ++i) {
		writer.Note(WarmEntryKind::GraphicsWhole, i, 0x1001ull);
	}
	writer.Note(WarmEntryKind::Compute, 200u, 0x1002ull);
	writer.Note(WarmEntryKind::Compute, 201u, 0x1003ull);
	writer.Note(WarmEntryKind::Compute, 202u, 0x1004ull);
	writer.Note(WarmEntryKind::Compute, 203u, 0xabcdef0123456789ull);
	if (has_symlink) {
		writer.Note(WarmEntryKind::Compute, 204u, 0x1005ull);
	}
	Check(writer.Save(), "saved edge manifest");

	WarmManifest reader;
	Check(reader.Open(cache_dir, stem, identity, dev, bin_dir, WarmManifestMode::On, 17),
	      "opened edge manifest");
	size_t gfx_verified = 0;
	for (uint64_t i = 65; i <= 96; ++i) {
		if (reader.Check(WarmEntryKind::GraphicsWhole, i).decision == WarmDecision::Verify) {
			++gfx_verified;
		}
	}
	Check(gfx_verified > 0u, "N=96 trial sampling includes graphics entries at index >= 64");
	Check(reader.Check(WarmEntryKind::Compute, 200u).decision == WarmDecision::Miss,
	      "1-byte binary rejected by ScanPresentBinaries");
	Check(reader.Check(WarmEntryKind::Compute, 201u).decision == WarmDecision::Miss,
	      "83-byte binary rejected by ScanPresentBinaries");
	Check(reader.Check(WarmEntryKind::Compute, 202u).decision != WarmDecision::Miss,
	      "84-byte header-sized binary accepted by ScanPresentBinaries");
	Check(reader.Check(WarmEntryKind::Compute, 203u).decision == WarmDecision::Miss,
	      "uppercase hex binary rejected by ScanPresentBinaries");
	if (has_symlink) {
		Check(reader.Check(WarmEntryKind::Compute, 204u).decision != WarmDecision::Miss,
		      "symlinked binary accepted by ScanPresentBinaries");
	}

	const fs::path stale_tmp = cache_dir / fmt::format("{}.warm-v1-{:016x}.bin.tmp.123.0", stem, identity);
	const fs::path fresh_tmp = cache_dir / fmt::format("{}.warm-v1-{:016x}.bin.tmp.123.1", stem, identity);
	{
		std::ofstream a(stale_tmp);
		a << "old";
		std::ofstream b(fresh_tmp);
		b << "new";
	}
	std::error_code ts_ec;
	fs::last_write_time(stale_tmp, fs::file_time_type::clock::now() - std::chrono::seconds(120), ts_ec);
	reader.Note(WarmEntryKind::Compute, 300u, 0x1001ull);
	Check(reader.Save(), "saved manifest triggering tmp pruning");
	Check(!fs::exists(stale_tmp), "stale orphaned .bin.tmp.* removed by PruneOldFiles");
	Check(fs::exists(fresh_tmp), "fresh .bin.tmp.* preserved by PruneOldFiles");

	const fs::path reserved_dir = root / "reserved";
	const fs::path reserved_bin = reserved_dir / "bins";
	WriteBin(reserved_bin, dev, 0x1001ull, 128);
	WarmManifest res_writer;
	res_writer.Open(reserved_dir, stem, identity, dev, reserved_bin, WarmManifestMode::On, 1);
	res_writer.Note(WarmEntryKind::Compute, 1u, 0x1001ull);
	Check(res_writer.Save(), "saved reserved test manifest");
	std::vector<uint8_t> bytes;
	{
		std::ifstream in(res_writer.Path(), std::ios::binary | std::ios::ate);
		bytes.resize(static_cast<size_t>(in.tellg()));
		in.seekg(0);
		in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	}
	bytes[32 + 25] = 0xAB;
	const uint64_t new_sum = XXH3_64bits(bytes.data(), bytes.size() - 8);
	std::memcpy(bytes.data() + bytes.size() - 8, &new_sum, 8);
	{
		std::ofstream out(res_writer.Path(), std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	}
	WarmManifest res_reader;
	Check(!res_reader.Open(reserved_dir, stem, identity, dev, reserved_bin, WarmManifestMode::On, 1),
	      "non-zero Entry::reserved byte rejected even with valid checksum");
}

}

int main() {
	const auto unique = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
	const fs::path root = fs::temp_directory_path() / ("kyty_warm_manifest_test_" + unique);
	std::error_code ec;
	fs::create_directories(root, ec);

	TestModeAndIdentity();
	TestRoundTripSkipAndTrial(root);
	TestPruningAndConcurrency(root);
	TestEdgeCasesAndHardening(root);

	fs::remove_all(root, ec);
	if (g_failures != 0) {
		std::fprintf(stderr, "kyty_shim_warm_manifest: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_warm_manifest: ok\n");
	return 0;
}
